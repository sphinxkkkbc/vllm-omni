# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in native submission for the CosyVoice3 FlashInfer sampler."""

from pathlib import Path

import torch
from vllm.logger import init_logger
from vllm.v1.worker.gpu.input_batch import post_update

logger = init_logger(__name__)


def _plain_graph(graph) -> bool:
    # These checks mirror the Python-only work in CUDAGraph.replay(). Fall
    # back on unknown PyTorch layouts, lazy instantiation or Python hooks.
    return (
        type(graph) is torch.cuda.CUDAGraph
        and getattr(graph, "_has_graph_exec", False)
        and getattr(graph, "_tracker", True) is None
        and not getattr(getattr(graph, "_retained", None), "sync_before_fire", True)
        and not getattr(graph, "_replay_start_hooks", True)
        and not getattr(graph, "_replay_end_hooks", True)
    )


def can_replay_decode(inputs, backbone) -> bool:
    return (
        _plain_graph(inputs)
        and _plain_graph(backbone)
        and not getattr(torch.cuda.graphs, "_global_replay_start_hooks", True)
        and not getattr(torch.cuda.graphs, "_global_replay_end_hooks", True)
        and not torch.cuda.is_current_stream_capturing()
    )


class _Batch:
    """One exact live row count. No padded rows may consume RNG draws."""

    def __init__(self, sampler, n, stream, pool, extension, *, native_tail):
        from flashinfer.sampling import top_k_top_p_sampling_from_logits

        self.extension = extension
        self.logits = sampler.logits[:n]
        device = self.logits.device
        self.rng = torch.zeros(2, dtype=torch.int64, device=device)
        self.mapping = sampler.mapping[:n]
        self.positions = sampler.positions[:n]
        # Pure decode always advances one position. Do not capture a rotating
        # prefill length or a scheduler-owned query_start_loc buffer.
        self.offsets = torch.arange(n + 1, dtype=torch.int32, device=device)
        self.ones = sampler.ones[:n]
        requests = sampler.base_sampler.req_states

        def sample():
            k, p = sampler._process(n, True)
            ids = top_k_top_p_sampling_from_logits(
                self.logits, k, p, deterministic=True, seed=self.rng[:1], offset=self.rng[1:]
            )
            return ids.to(torch.int64).view(n, 1)

        def update(counts, offsets):
            post_update(
                self.mapping,
                requests.num_computed_tokens.gpu,
                requests.last_sampled_tokens,
                sampler.penalties_state.output_bin_counts,
                self.sampled,
                counts,
                sampler.zeros[:n],
                offsets,
                requests.all_token_ids.gpu,
                requests.total_len.gpu,
            )

        # Measure the installed FlashInfer path's reservation with a private
        # generator; neither warm-up nor capture advances the serving RNG.
        probe = torch.Generator(device=device)
        self.logits.zero_()
        k, p = sampler._process(n, True)
        start = probe.get_offset()
        top_k_top_p_sampling_from_logits(self.logits, k, p, deterministic=True, generator=probe)
        self.increment = probe.get_offset() - start
        if self.increment <= 0 or self.increment % 4:
            raise RuntimeError("Unsupported FlashInfer RNG reservation")
        sample()
        self.graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(self.graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
            self.sampled = sample()
        self.graph.instantiate()
        self.handle = self.graph.raw_cuda_graph_exec()

        # Negative slots are upstream's no-op rows. Warm-up cannot mutate
        # a live request or increment its penalty bins.
        self.mapping.fill_(-1)
        update(self.ones, self.offsets)
        self.update = torch.cuda.CUDAGraph(keep_graph=native_tail)
        with torch.cuda.graph(self.update, stream=stream, capture_error_mode="thread_local"):
            update(self.ones, self.offsets)
        if native_tail:
            self.update.instantiate()
            self.update_handle = self.update.raw_cuda_graph_exec()
            self.mixed_offsets = self.offsets.clone()
            self.mixed_counts = self.ones.clone()
            update(self.mixed_counts, self.mixed_offsets)
            self.mixed_update = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(self.mixed_update, stream=stream, capture_error_mode="thread_local"):
                update(self.mixed_counts, self.mixed_offsets)
            self.mixed_update.instantiate()
            self.mixed_handle = self.mixed_update.raw_cuda_graph_exec()
        self.mapping.zero_()

    def draw(self, logits):
        return self.extension.draw(self.handle, logits, self.logits, self.rng, self.sampled, self.increment)

    def draw_hidden(self, hidden, weight, batch, prepared):
        return self.extension.draw_hidden(
            self.handle,
            hidden,
            weight,
            batch.logits_indices,
            batch.idx_mapping,
            batch.positions,
            self.mapping,
            self.positions,
            self.logits,
            self.rng,
            self.sampled,
            self.increment,
            prepared,
        )

    def submit_tail(self, hidden, sampler, batch):
        decode = not batch.has_prefill and batch.num_tokens == batch.num_reqs
        graph = getattr(batch, "prepared", None)
        prepared = decode and graph is not None and graph.sampler is sampler
        mixed = None
        if not decode:
            mixed = (
                batch.seq_lens,
                sampler.base_sampler.req_states.prefill_len.gpu,
                batch.query_start_loc,
                self.mixed_offsets,
            )
        return self.extension.submit_tail(
            self.handle,
            hidden,
            sampler.native_head.weight,
            batch.logits_indices,
            batch.idx_mapping,
            batch.positions,
            self.mapping,
            self.positions,
            self.logits,
            self.rng,
            self.sampled,
            self.increment,
            prepared,
            self.update_handle if decode else self.mixed_handle,
            self.ones if decode else self.mixed_counts,
            mixed,
        )


def _load_extension():
    from torch.utils.cpp_extension import load

    return load(
        name="omni_cv3_native_sampling",
        sources=[str(Path(__file__).with_suffix(".cpp"))],
        extra_cflags=["-O2"],
        with_cuda=True,
    )


class NativeSampling:
    def __init__(self, sampler, *, native_tail=False):
        extension = _load_extension()
        self.replay_decode = extension.replay_decode
        self.native_tail = native_tail
        device = sampler.logits.device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        self.batches = {}
        with torch.cuda.stream(stream):
            pool = torch.cuda.graph_pool_handle()
            # Bound capture time. Larger shapes retain the stock sampler graph.
            for n in range(min(32, sampler.limit), 0, -1):
                self.batches[n] = _Batch(sampler, n, stream, pool, extension, native_tail=native_tail)
        torch.cuda.current_stream(device).wait_stream(stream)
        logger.info("Captured native CosyVoice3 sampling for %d live batch sizes", len(self.batches))
