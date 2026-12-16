# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in MRv2 graph for CosyVoice3 standard sampling (cosyvoice3_sampler_graph)."""

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p, flashinfer_sample
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature, gumbel_sample
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState, apply_logit_bias
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState, apply_penalties
from vllm.v1.worker.gpu.sample.sampler import Sampler

from vllm_omni.utils.device_copy import DeviceStager
from vllm_omni.worker_v2.omni_sampler import OmniSampler, OmniSamplingOutput, StagedSamplerOutput

logger = init_logger(__name__)


def _bucket(rows: int, limit: int) -> int:
    return min(1 << (rows - 1).bit_length(), limit)


class _PackedField:
    """One scalar array in the sampler's shared admission upload.

    Stock processors populate .np and call copy_to_uva during their staging
    pass. None consumes these scalars until sampling. Both eager and captured
    sampling read the same device slice after the enclosing pass commits it.
    """

    def __init__(self, src, host, device):
        self.np = host.view(src.np.dtype).reshape(src.np.shape)
        self.np[...] = src.np
        self.cpu = torch.from_numpy(self.np)
        self.dtype = src.gpu.dtype
        self.gpu = device.view(self.dtype).view_as(src.gpu)

    def copy_to_uva(self, n=None):
        return self.gpu if n is None else self.gpu[:n]


class CosyVoice3Sampler(OmniSampler):
    """Capture preprocessing and position-seeded draws. FlashInfer draws only on real rows.

    The optional native step can project the unmodified talker hidden states.
    The runner retains ownership of grammar, output ordering and post_update.
    The sampler's request slots can be reordered or reused between two replays.
    """

    supports_static_decode_inputs = True
    supports_async_sampling = True
    native_head: torch.nn.Linear | None = None

    @staticmethod
    def supports(base: Sampler) -> bool:
        return (
            type(base) is Sampler
            and base.req_states.device.type == "cuda"
            and torch.version.hip is None
            and not base.compute_nans
            and not base.return_sampling_mask
            and base.trace_replay_state is None
            and not base.thinking_budget_state.enabled
            and [type(p) for p in base.logits_processors] == [LogitBiasState, PenaltiesState, BadWordsState]
        )

    def __init__(self, base: Sampler, limit: int):
        super().__init__(base)
        self.limit = limit
        self.native = None
        states = base.sampling_states
        self.eligible = np.zeros(states.max_num_reqs, dtype=bool)
        self.graphs = {}
        device = base.req_states.device
        self.logits = torch.zeros((limit, states.vocab_size), device=device, dtype=torch.float32)
        self.mapping = torch.zeros(limit, device=device, dtype=torch.int64)
        self.positions = torch.zeros_like(self.mapping)
        self.zeros = torch.zeros(max(limit, states.max_num_reqs), device=device, dtype=torch.int32)
        self.ones = torch.ones(limit, device=device, dtype=torch.int32)
        bias, penalties, bad = base.logits_processors
        # Pack the eager-only scalars too. A fallback must see a slot's latest
        # values even when the preceding admission only ran the graph.
        fields = (
            (states, ("temperature", "seeds", "top_k", "top_p", "min_p")),
            (
                bias,
                (
                    "min_lens",
                    "num_stop_token_ids",
                    "num_allowed_token_ids",
                    "num_logit_bias",
                    "restore_when_all_masked",
                ),
            ),
            (penalties, ("repetition_penalty", "frequency_penalty", "presence_penalty")),
            (bad, ("num_bad_words",)),
        )
        # Keep int64 seeds exact and every field naturally aligned, including
        # for odd slot capacities. Only the host staging ring rotates.
        size = sum((getattr(owner, name).np.nbytes + 7) // 8 * 8 for owner, names in fields for name in names)
        self._host_params = np.zeros(size, dtype=np.uint8)
        self._stage_params = DeviceStager(dtype=torch.uint8, capacity=size)
        self._params = torch.zeros(size, device=device, dtype=torch.uint8)
        self.buffers = {}
        offset = 0
        for owner, names in fields:
            for name in names:
                src = getattr(owner, name)
                end = offset + src.np.nbytes
                field = _PackedField(src, self._host_params[offset:end], self._params[offset:end])
                setattr(owner, name, field)
                self.buffers[name.removesuffix("_penalty")] = field.gpu
                offset = (end + 7) // 8 * 8
        self.buffers["repetition"].fill_(1)
        self.buffers["temperature"].fill_(1)
        self.buffers["top_k"].fill_(min(20, states.vocab_size))
        self.buffers["top_p"].fill_(0.8)
        self._capture(device)

    def _process(self, rows: int, flash: bool):
        logits = self.logits[:rows]
        idx = self.mapping[:rows]
        buf = self.buffers
        bias, penalties, _ = self.base_sampler.logits_processors
        # No allowlist or user logit bias in this fast path. Keep min_tokens
        # masking, including the per-request EOS list, before applying penalties.
        apply_logit_bias(
            logits,
            idx,
            self.positions[:rows],
            self.zeros,
            bias.allowed_token_ids.gpu,
            self.zeros,
            bias.logit_bias_token_ids.gpu,
            bias.logit_bias.gpu,
            buf["min_lens"],
            buf["num_stop_token_ids"],
            self.zeros,
            bias.stop_token_ids.gpu,
        )
        # Single sample per request: no draft history inside this step.
        apply_penalties(
            logits,
            idx,
            self.zeros,
            self.zeros,
            buf["repetition"],
            buf["frequency"],
            buf["presence"],
            penalties.prompt_bin_mask,
            penalties.output_bin_counts,
        )
        apply_temperature(logits, idx, buf["temperature"])
        k, p = buf["top_k"][idx], buf["top_p"][idx]
        if flash:
            return k, p
        masked = apply_top_k_top_p(logits, k, p, has_topp_only_rows=False)
        return gumbel_sample(
            masked,
            idx,
            buf["temperature"],
            buf["seeds"],
            self.positions[:rows],
            apply_temperature=False,
            is_drafting=False,
            use_fp64=self.base_sampler.use_fp64_gumbel,
        )

    def _capture(self, device):
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        pool = torch.cuda.graph_pool_handle()
        with torch.cuda.stream(stream):
            # vLLM grows its Triton top-k scratch buffer on demand. Capture
            # largest first so smaller replays never reference a retired buffer.
            sizes = sorted({_bucket(n, self.limit) for n in range(1, self.limit + 1)}, reverse=True)
            for rows in sizes:
                for flash in [False, True] if self.base_sampler.use_flashinfer else [False]:
                    for _ in range(2):
                        self.logits.zero_()
                        self._process(rows, flash)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
                        out = self._process(rows, flash)
                    self.graphs[rows, flash] = graph, out
        torch.cuda.current_stream(device).wait_stream(stream)
        logger.info("CosyVoice3 standard sampler graphs captured for rows %s", list(self.graphs))

    def apply_staged_writes(self):
        base = self.base_sampler
        base.apply_staged_writes()
        self._params.copy_(self._stage_params(self._host_params, self._params.device), non_blocking=True)
        states = base.sampling_states
        bias, _, bad = base.logits_processors
        self.eligible[:] = (
            (states.temperature.np > 0)
            & (states.min_p.np == 0)
            & (states.top_k.np < states.vocab_size)
            & (states.top_p.np < 1)
            & (bias.num_allowed_token_ids.np == 0)
            & (bias.num_logit_bias.np == 0)
            & (bias.restore_when_all_masked.np == 0)
            & (bad.num_bad_words.np == 0)
        )

    def stage_sampling_rows(self, idx: torch.Tensor, positions: torch.Tensor) -> None:
        """Prepare only row metadata. Logits and RNG depend on the live forward."""
        n = idx.shape[0]
        rows = _bucket(n, self.limit)
        self.mapping[:n].copy_(idx)
        if n < rows:
            # Padded rows only read a valid slot. Gumbel uses stateless
            # seed/position pairs and never advances the real row's RNG.
            self.mapping[n:rows].copy_(idx[:1].expand(rows - n))
        self.positions[:n].copy_(positions)

    def enable_native_step(self, head: torch.nn.Module) -> None:
        if (
            type(head) is torch.nn.Linear
            and head.bias is None
            and head.out_features == self.logits.shape[1]
            and head.weight.device == self.logits.device
            and not head._forward_hooks
            and not head._forward_pre_hooks
        ):
            self.native_head = head
            logger.info("Enabled native CosyVoice3 speech projection and sampling")

    def _eligible_rows(self, input_batch: InputBatch) -> bool:
        base = self.base_sampler
        n = input_batch.num_reqs
        ids = input_batch.idx_mapping_np
        return (
            0 < n <= self.limit
            and not input_batch.num_draft_tokens
            and input_batch.expanded_idx_mapping is input_batch.idx_mapping
            and not (ids < 0).any()
            and self.eligible[ids].all()
            and base.get_logprobs_dims(ids) is None
        )

    def _eligible(self, input_batch: InputBatch) -> bool:
        return self._eligible_rows(input_batch) and not torch.cuda.is_current_stream_capturing()

    def native_rows_eligible(self, input_batch: InputBatch) -> bool:
        return self._eligible_rows(input_batch) and not self.base_sampler.sampling_states.any_explicit_seed(
            input_batch.idx_mapping_np
        )

    def native_batch(self, hidden: torch.Tensor, input_batch: InputBatch):
        """Check eligibility before consuming conditioning or reserving RNG."""
        head = self.native_head
        n = input_batch.num_reqs
        if (
            head is None
            or self.native is None
            or n not in self.native.batches
            or hidden.ndim != 2
            or hidden.shape[1] != head.in_features
            or hidden.dtype != head.weight.dtype
            or input_batch.logits_indices.shape != (n,)
            or (not getattr(input_batch, "native_rows_ready", False) and not self.native_rows_eligible(input_batch))
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        return self.native.batches[n]

    def sample_raw_hidden(self, hidden: torch.Tensor, input_batch: InputBatch) -> OmniSamplingOutput | None:
        """make_omni_output only attaches conditioning; it never changes the talker hidden states."""
        native = self.native_batch(hidden, input_batch)
        if native is None:
            return None
        head = self.native_head
        assert head is not None
        n = input_batch.num_reqs
        decode = not input_batch.has_prefill and input_batch.num_tokens == n
        prepared = getattr(input_batch, "prepared", None)
        staged = decode and prepared is not None and prepared.sampler is self
        sampled, snapshot = native.draw_hidden(hidden, head.weight, input_batch, staged)
        count, rejected = self._counts(input_batch, decode)
        result = StagedSamplerOutput(
            sampled,
            None,
            None,
            count,
            rejected,
            sampled_token_ids_cpu=snapshot,
            decode_update=native.update if decode else None,
            from_hidden=True,
        )
        return OmniSamplingOutput(result, count, rejected)

    def _counts(self, input_batch: InputBatch, decode: bool) -> tuple[torch.Tensor, torch.Tensor]:
        n = input_batch.num_reqs
        if decode:
            # No partial prefills or drafts. post_update only reads these.
            return self.ones[:n], self.zeros[:n]
        return get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(n),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.base_sampler.req_states.prefill_len.gpu,
        )

    def __call__(self, logits: torch.Tensor, input_batch: InputBatch) -> SamplerOutput:
        base = self.base_sampler
        n = input_batch.num_reqs
        ids = input_batch.idx_mapping_np
        if logits.shape != (n, self.logits.shape[1]) or not self._eligible(input_batch):
            return base(logits, input_batch)
        rows = _bucket(n, self.limit)
        flash = base.use_flashinfer and not base.sampling_states.any_explicit_seed(ids)
        graph, out = self.graphs[rows, flash]
        idx = input_batch.idx_mapping
        decode = not input_batch.has_prefill and input_batch.num_tokens == n
        prepared = getattr(input_batch, "prepared", None)
        if not decode or prepared is None or prepared.sampler is not self:
            self.stage_sampling_rows(
                idx, input_batch.positions[:n] if decode else input_batch.positions[input_batch.logits_indices]
            )
        native = self.native.batches.get(n) if flash and self.native is not None else None
        if native is not None:
            sampled, snapshot = native.draw(logits)
        else:
            self.logits[:n].copy_(logits)
            graph.replay()
        if native is None and flash:
            # Preserve FlashInfer RNG consumption for non-power-of-two batches.
            k, p = out
            sampled = flashinfer_sample(self.logits[:n], k[:n], p[:n]).to(torch.int64)
        elif native is None:
            # The runner copies tokens asynchronously. A later bucket can
            # overwrite a shared graph pool even before that copy finishes.
            sampled = out[:n].clone()
        count, rejected = self._counts(input_batch, decode)
        if native is not None:
            return StagedSamplerOutput(
                sampled,
                None,
                None,
                count,
                rejected,
                sampled_token_ids_cpu=snapshot,
                decode_update=native.update if decode else None,
            )
        return SamplerOutput(sampled.view(-1, 1), None, None, count, rejected)
