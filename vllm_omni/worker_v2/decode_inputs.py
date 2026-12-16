# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-token input preparation for opted-in MRv2 AR stages."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm import envs
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    combine_sampled_and_draft_tokens,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
)
from vllm.v1.worker.gpu.model_runner import BatchReqState, sort_batch_req_ids

from vllm_omni.utils.device_copy import DeviceStager

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.states import RequestState


@dataclass(slots=True, kw_only=True)
class DecodeBatch(InputBatch):
    """Only batches with a decode graph have KV and embedding buffers prepared."""

    prepared: DecodeGraph | None = None
    prefill_ranges: list[tuple[int, int]] | None = None
    native_rows_ready: bool = False


def scheduled_rows(output: SchedulerOutput, requests: RequestState) -> tuple[BatchReqState, np.ndarray]:
    """Gather single-token sampler rows without advancing any worker state."""
    tokens = output.num_scheduled_tokens
    ids = sort_batch_req_ids(tokens, {}, 1)
    n = len(ids)
    scheduled = np.fromiter(map(tokens.__getitem__, ids), dtype=np.int32, count=n)
    cached = output.scheduled_cached_reqs
    new = output.scheduled_new_reqs
    if not new and ids == cached.req_ids:
        slots = np.fromiter(map(requests.req_id_to_index.__getitem__, ids), dtype=np.intp, count=n)
        prefill = requests.prefill_len.np[slots]
        computed = np.array(cached.num_computed_tokens, dtype=np.int32)
    else:
        # New rows (including resumed prompts) have no slot until admission.
        # Keep the old slot of a replaced request out of this batch entirely.
        counts = dict(zip(cached.req_ids, cached.num_computed_tokens))
        counts.update((r.req_id, r.num_computed_tokens) for r in new)
        computed = np.fromiter(map(counts.__getitem__, ids), dtype=np.int32, count=n)
        lengths = {r.req_id: len(r.prefill_token_ids) for r in new}
        slots = np.full(n, -1, dtype=np.intp)
        prefill = np.empty(n, dtype=np.int32)
        for i, req_id in enumerate(ids):
            if req_id in lengths:
                prefill[i] = lengths[req_id]
            else:
                slots[i] = requests.req_id_to_index[req_id]
                prefill[i] = requests.prefill_len.np[slots[i]]
    done = np.minimum(computed, prefill)
    prefilling = done < prefill
    has_prefill = bool(prefilling.any())
    extends = prefilling & (scheduled == 1) & (done > 0) if has_prefill else None
    state = BatchReqState(
        req_ids=ids,
        num_scheduled_tokens=scheduled,
        num_tokens=output.total_num_scheduled_tokens,
        num_draft_tokens_np=None,
        idx_mapping_np=slots,
        prefill_len_np=prefill,
        num_computed_prefill_tokens_np=done,
        is_prefilling_np=prefilling,
        has_prefill=has_prefill,
        max_seq_len_np=None,
        prefill_runs_as_decode_np=extends,
        decode_graph_eligible=extends is None or bool((extends | ~prefilling).all()),
    )
    return state, computed


@dataclass(slots=True)
class PreparedInputs:
    """One RPC's host layout. Device views are only written by submit()."""

    output: SchedulerOutput
    state: BatchReqState
    desc: BatchExecutionDescriptor
    batch: DecodeBatch
    offsets: np.ndarray | None

    def bind(self, output: SchedulerOutput, requests: RequestState) -> bool:
        if self.output is not output:
            return False
        batch = self.batch
        slots = batch.idx_mapping_np
        if output.scheduled_new_reqs or output.finished_req_ids or output.preempted_req_ids:
            batch.native_rows_ready = False
            slots[:] = np.fromiter(map(requests.req_id_to_index.__getitem__, batch.req_ids), dtype=np.intp)
            if not np.array_equal(requests.prefill_len.np[slots], batch.prefill_len_np):
                return False
        return np.array_equal(requests.num_computed_tokens_np[slots], batch.num_computed_tokens_np)

    def submit(self, buffers, requests: RequestState) -> DecodeBatch:
        batch = self.batch
        if batch.prepared is not None:
            batch.prepared.replay(batch.idx_mapping_np)
            return batch

        # Mixed batches keep the upstream kernels and live request pointers.
        # Only the row layout and constant one-logit inputs were prepared early.
        assert self.offsets is not None
        if envs.VLLM_MOE_SKIP_PADDING:
            batch.is_padding[: batch.num_tokens].fill_(False)
            batch.is_padding[batch.num_tokens :].fill_(True)
        mapping = batch.idx_mapping
        async_tensor_h2d(batch.idx_mapping_np, out=mapping)
        async_tensor_h2d(self.offsets, out=buffers.query_start_loc)
        computed = requests.num_computed_tokens.gpu
        prepare_prefill_inputs(
            buffers.input_ids,
            requests.next_prefill_tokens,
            mapping,
            batch.query_start_loc,
            requests.all_token_ids.gpu,
            requests.prefill_len.gpu,
            computed,
        )
        prepare_pos_seq_lens(mapping, batch.query_start_loc, computed, buffers.positions, buffers.seq_lens)
        batch.logits_indices = combine_sampled_and_draft_tokens(
            buffers.input_ids,
            mapping,
            requests.last_sampled_tokens,
            batch.query_start_loc,
            batch.seq_lens,
            requests.prefill_len.gpu,
            requests.draft_tokens,
            batch.cu_num_logits,
            batch.num_reqs,
            1,
        )
        return batch


class DecodeSchedule:
    """Host snapshot of just the two inputs to the decode prefix.

    This is a prediction, not a scheduler decision. Reordering, replacing a
    slot or growing a KV table must be visible before the next replay.
    """

    def __init__(self, capacity: int, block_counts: np.ndarray):
        self.rows = np.zeros((1 + block_counts.shape[0], capacity), dtype=np.int32)
        self._key: tuple[bytes, bytes] | None = None
        self._next_counts: np.ndarray | None = None
        self._next_upper: torch.Tensor | None = None

    def predict_lengths(self, batch: InputBatch) -> None:
        # No speculative rows: the current scheduled prefix normally advances
        # by exactly its query length. Only the scheduler can confirm that.
        counts = batch.num_computed_tokens_np + batch.num_scheduled_tokens
        upper = np.zeros(self.rows.shape[1], dtype=np.int32)
        np.add(counts, 1, out=upper[: len(counts)])
        self._next_counts = counts
        self._next_upper = torch.from_numpy(upper)

    def predicted_upper(self, counts: np.ndarray, padded: int) -> torch.Tensor | None:
        if self._next_upper is not None and np.array_equal(self._next_counts, counts):
            return self._next_upper if padded == self.rows.shape[1] else self._next_upper[:padded]
        return None

    def update(self, slots: np.ndarray, block_counts: np.ndarray) -> bool:
        key = (slots.tobytes(), block_counts.tobytes())
        if key == self._key:
            return False
        self.rows[0, : len(slots)] = slots
        self.rows[1:] = block_counts
        self._key = key
        return True


@triton.jit
def _decode_inputs(
    slots,
    mapping,
    computed,
    last_tokens,
    ids,
    positions,
    lengths,
    offsets,
    padding,
    n,
    capacity,
    padded_tokens,
    BLOCK: tl.constexpr,  # noqa: N803
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < n
    slot = tl.load(slots + i, mask=live, other=0)
    pos = tl.load(computed + slot, mask=live, other=-1)
    token = tl.load(last_tokens + slot, mask=live, other=0)
    tl.store(mapping + i, slot, mask=live)
    tl.store(ids + i, token, mask=live)
    tl.store(positions + i, pos, mask=live)
    tl.store(lengths + i, pos + 1, mask=i < capacity)
    tl.store(offsets + i, tl.minimum(i, n), mask=i <= capacity)
    if padding is not None:
        tl.store(padding + i, i >= n, mask=i < padded_tokens)


class DecodeInputs:
    """Only immutable row metadata is shared across steps. Slots are always fresh."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.slots = DeviceStager(dtype=torch.int64)
        self.offsets_np = np.arange(capacity + 1, dtype=np.int32)
        self.offsets = torch.arange(capacity + 1, device=device, dtype=torch.int32)
        self.indices = torch.arange(capacity, device=device, dtype=torch.int64)
        self.zeros = torch.zeros(capacity, device=device, dtype=torch.int32)
        self.graph: DecodeGraph | None = None

    def _launch(self, n, tokens, slots, mapping, buffers, computed, last_tokens):
        _decode_inputs[(triton.cdiv(max(self.capacity + 1, tokens), 128),)](
            slots,
            mapping,
            computed,
            last_tokens,
            buffers.input_ids,
            buffers.positions,
            buffers.seq_lens,
            buffers.query_start_loc,
            buffers.is_padding if envs.VLLM_MOE_SKIP_PADDING else None,
            n,
            self.capacity,
            tokens,
            BLOCK=128,
        )

    def prepare_inputs(self, state, desc, buffers, requests, structured: bool, *, replay: bool = False) -> InputBatch:
        n = len(state.req_ids)
        padded = desc.num_reqs or n
        tokens = max(n, desc.num_tokens)
        graph = self.graph if replay else None
        computed = requests.num_computed_tokens_np[state.idx_mapping_np]
        upper = None
        if graph is not None and tokens <= self.capacity and n in graph.graphs:
            mapping = graph.replay(state.idx_mapping_np)
            upper = graph.schedule.predicted_upper(computed, padded)
        else:
            graph = None
            slots = self.slots(state.idx_mapping_np, self.indices.device)
            mapping = torch.empty_like(self.indices[:n])
            self._launch(
                n, tokens, slots, mapping, buffers, requests.num_computed_tokens.gpu, requests.last_sampled_tokens
            )
        return self._layout(state, desc, buffers, structured, mapping, graph, computed, upper)

    def plan(self, output, state, desc, buffers, computed) -> PreparedInputs | None:
        graph = self.graph
        n = len(state.req_ids)
        if graph is None or n > self.capacity:
            return None
        offsets = None
        mapping = graph.mapping[:n]
        if state.has_prefill:
            offsets = np.empty(self.capacity + 1, dtype=np.int32)
            offsets[0] = 0
            np.cumsum(state.num_scheduled_tokens, out=offsets[1 : n + 1])
            offsets[n + 1 :] = state.num_tokens
            graph = None
        elif (
            state.num_tokens != n
            or n not in graph.graphs
            or desc.num_tokens > self.capacity
            or output.scheduled_encoder_inputs
        ):
            return None
        batch = self._layout(state, desc, buffers, False, mapping, graph, computed, None, offsets)
        return PreparedInputs(output, state, desc, batch, offsets)

    def _layout(self, state, desc, buffers, structured, mapping, graph, computed, upper, query=None) -> DecodeBatch:
        n = len(state.req_ids)
        padded = desc.num_reqs or n
        tokens = max(state.num_tokens, desc.num_tokens)
        if upper is None:
            lengths = np.zeros(padded, dtype=np.int32)
            np.add(computed, state.num_scheduled_tokens, out=lengths[:n])
            upper = torch.from_numpy(lengths)
        offsets = self.offsets_np[: n + 1]
        ranges = None
        if query is None:
            query = offsets if padded == n else np.minimum(self.offsets_np[: padded + 1], n)
        else:
            starts = query[:n]
            counts = np.minimum(state.prefill_len_np - state.num_computed_prefill_tokens_np, state.num_scheduled_tokens)
            ranges = list(zip(starts.tolist(), (starts + counts).tolist()))
            query = query[: padded + 1]
        return DecodeBatch(
            prepared=graph,
            prefill_ranges=ranges,
            req_ids=state.req_ids,
            num_reqs=n,
            num_reqs_after_padding=padded,
            idx_mapping=mapping,
            idx_mapping_np=state.idx_mapping_np,
            expanded_idx_mapping=mapping,
            expanded_local_pos=self.zeros[:n],
            num_scheduled_tokens=state.num_scheduled_tokens,
            num_tokens=state.num_tokens,
            num_tokens_after_padding=tokens,
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
            query_start_loc=buffers.query_start_loc[: padded + 1],
            query_start_loc_np=query,
            seq_lens=buffers.seq_lens[:padded],
            seq_lens_cpu_upper_bound=upper,
            dcp_local_seq_lens=None,
            num_computed_tokens_np=computed,
            prefill_len_np=state.prefill_len_np,
            num_computed_prefill_tokens_np=state.num_computed_prefill_tokens_np,
            is_prefilling_np=state.is_prefilling_np,
            has_prefill=state.has_prefill,
            prefill_runs_as_decode_np=state.prefill_runs_as_decode_np,
            decode_graph_eligible=state.decode_graph_eligible,
            max_seq_len_np=state.max_seq_len_np,
            input_ids=buffers.input_ids[:tokens],
            positions=buffers.positions[:tokens],
            is_padding=buffers.is_padding[:tokens],
            logits_indices=self.indices[:n],
            cu_num_logits=self.offsets[: n + 1],
            cu_num_logits_np=offsets,
            has_structured_output_reqs=structured,
            prompt_lens=None,
        )


class DecodeGraph:
    """Capture input, KV and embedding writes into the existing FULL buffers.

    The scheduler's row order and block counts are the only host inputs. Keep
    them at fixed device addresses; token IDs, positions and KV block contents
    are read live, in stream order after post_update and staged writes.
    """

    def __init__(self, inputs, buffers, requests, tables, embeddings, embed, *, sampler=None):
        device = inputs.indices.device
        capacity = inputs.capacity
        self.sampler = sampler
        self.tables = tables
        self.embeddings = embeddings
        self.schedule = DecodeSchedule(capacity, tables.num_blocks.np)
        self.stage = DeviceStager(dtype=torch.int32, capacity=self.schedule.rows.size)
        self.header = torch.zeros(self.schedule.rows.shape, dtype=torch.int32, device=device)
        self.mapping = torch.empty_like(inputs.indices)
        self.graphs = {}

        # Upstream's table contents are stable, but num_blocks.gpu normally
        # rotates through a UVA pool. Only the capture view uses our header.
        capture_tables = copy(tables)
        capture_tables.num_blocks = copy(tables.num_blocks)
        capture_tables.num_blocks.gpu = self.header[1:]

        def prepare(n, computed, last_tokens):
            mapping = self.mapping[:n]
            inputs._launch(n, capacity, self.header[0], mapping, buffers, computed, last_tokens)
            # Always clear through capacity, including stale rows from a larger
            # preceding mixed prefill. The runner slices to the actual bucket.
            capture_tables.gather_block_tables(mapping, capacity, num_computed_tokens=computed)
            capture_tables.compute_slot_mappings(mapping, buffers.query_start_loc, buffers.positions, capacity)
            if sampler is not None:
                sampler.stage_sampling_rows(mapping, buffers.positions[:n])
            return embed(buffers.input_ids[:n], embeddings[:n])

        # Bound the number of graphs independently of the maximum batch size.
        # Larger off-bucket batches continue to use the fused eager preparation.
        limit = capacity if sampler is None else min(capacity, sampler.limit)
        sizes = set(range(1, min(limit, 32) + 1)) | {limit}
        sizes.update(1 << i for i in range(limit.bit_length()))
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            zeros = torch.zeros_like(requests.num_computed_tokens.gpu)
            tokens = torch.zeros_like(requests.last_sampled_tokens)
            pool = torch.cuda.graph_pool_handle()
            for n in sorted(sizes, reverse=True):
                # Warm up with valid dummy positions and speech IDs, never
                # uninitialized request state from a previous profile pass.
                if not prepare(n, zeros, tokens):
                    break
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream, pool=pool, capture_error_mode="thread_local"):
                    prepare(n, requests.num_computed_tokens.gpu, requests.last_sampled_tokens)
                self.graphs[n] = graph
        torch.cuda.current_stream(device).wait_stream(stream)

    def prepare_next(self, batch: InputBatch, *, predict_lengths: bool = True) -> None:
        if batch.num_reqs in self.graphs and not batch.num_draft_tokens:
            if predict_lengths:
                self.schedule.predict_lengths(batch)
            if batch.has_prefill:
                self.stage_schedule(batch.idx_mapping_np)

    def stage_schedule(self, slots: np.ndarray) -> None:
        if self.schedule.update(slots, self.tables.num_blocks.np):
            self.header.copy_(self.stage(self.schedule.rows, self.header.device), non_blocking=True)

    def replay(self, slots: np.ndarray, *, backbone=None) -> torch.Tensor:
        self.stage_schedule(slots)
        n = len(slots)
        if backbone is None:
            self.graphs[n].replay()
        else:
            # The caller resolved every fallback before staging. Never retry a
            # failed pair: the input graph may already be in flight.
            self.sampler.native.replay_decode(self.graphs[n], backbone)
        # Replay bypasses the host bookkeeping in gather_block_tables. The
        # next, possibly smaller eager or mixed batch must clear these rows.
        self.tables._num_dirty_rows = n
        return self.mapping[:n]

    def attention(self, batch):
        return (
            tuple(table[: batch.num_reqs_after_padding] for table in self.tables.input_block_tables),
            self.tables.slot_mappings[:, : batch.num_tokens_after_padding],
        )
