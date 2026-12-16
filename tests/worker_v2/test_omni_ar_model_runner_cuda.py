# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA coverage for MRV2 AR output transfer."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

import vllm_omni.worker_v2.omni_ar_model_runner as omni_ar_model_runner
from tests.helpers.mark import hardware_test
from vllm_omni.worker_v2.omni_ar_model_runner import OmniAsyncOutput

pytestmark = pytest.mark.core_model


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_scheduled_mixed_inputs_read_live_tokens_and_rebound_slots():
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_omni.worker_v2.decode_inputs import DecodeInputs, scheduled_rows

    device = torch.device("cuda", 0)
    computed = torch.tensor([0, 3, 6, 2], dtype=torch.int32, device=device)
    prefill = torch.tensor([0, 7, 4, 2], dtype=torch.int32, device=device)
    requests = SimpleNamespace(
        req_id_to_index={"old": 1, "b": 2, "c": 3},
        num_computed_tokens=SimpleNamespace(gpu=computed),
        num_computed_tokens_np=computed.cpu().numpy(),
        prefill_len=SimpleNamespace(gpu=prefill, np=prefill.cpu().numpy()),
        all_token_ids=SimpleNamespace(gpu=torch.arange(48, dtype=torch.int32, device=device).view(4, 12)),
        next_prefill_tokens=torch.zeros((1, 4), dtype=torch.int32, device=device),
        last_sampled_tokens=torch.zeros((4, 1), dtype=torch.int64, device=device),
        draft_tokens=torch.empty((4, 0), dtype=torch.int64, device=device),
    )
    output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="a", num_computed_tokens=2, prefill_token_ids=list(range(7)))],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["b", "c"], num_computed_tokens=[7, 3]),
        num_scheduled_tokens={"a": 3, "c": 1, "b": 1},
        total_num_scheduled_tokens=5,
        scheduled_spec_decode_tokens={},
        has_structured_output_requests=False,
        finished_req_ids={"old"},
        preempted_req_ids=None,
    )
    desc = SimpleNamespace(num_tokens=8, num_reqs=4)
    inputs = DecodeInputs(4, device)
    inputs.graph = SimpleNamespace(mapping=torch.full((4,), 99, device=device))
    buffers = InputBuffers(4, 8, device)
    state, counts = scheduled_rows(output, requests)
    plan = inputs.plan(output, state, desc, buffers, counts)
    assert inputs.graph.mapping.tolist() == [99] * 4
    requests.req_id_to_index["a"] = requests.req_id_to_index.pop("old")
    requests.num_computed_tokens_np[:] = [0, 2, 7, 3]
    computed.copy_(torch.from_numpy(requests.num_computed_tokens_np))
    requests.last_sampled_tokens[2:] = torch.tensor([[71], [52]], device=device)
    requests.num_computed_prefill_tokens = np.minimum(requests.num_computed_tokens_np, requests.prefill_len.np)
    runner = SimpleNamespace(
        device=device,
        input_buffers=InputBuffers(4, 8, device),
        max_num_reqs=4,
        req_states=requests,
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
        model_config=SimpleNamespace(rswa_window=None),
        fast_prefill=None,
        pcp_manager=None,
        use_pp=False,
        decode_query_len=1,
    )
    ref_state, _ = GPUModelRunner.gather_batch_req_state(runner, output, False)
    ref = GPUModelRunner.prepare_inputs(runner, output, ref_state, desc, 0)
    next_tokens = requests.next_prefill_tokens.clone()
    requests.next_prefill_tokens.zero_()
    assert plan.bind(output, requests)
    batch = plan.submit(buffers, requests)
    assert batch.input_ids[:5].tolist() == [52, 71, 14, 15, 16]
    torch.testing.assert_close(requests.next_prefill_tokens, next_tokens)
    for field in (
        "idx_mapping",
        "input_ids",
        "positions",
        "seq_lens",
        "query_start_loc",
        "logits_indices",
        "cu_num_logits",
        "expanded_local_pos",
        "is_padding",
        "seq_lens_cpu_upper_bound",
    ):
        torch.testing.assert_close(getattr(batch, field), getattr(ref, field))


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("padding", [True, False])
@pytest.mark.parametrize("capture", [True, False, "native"])
@torch.inference_mode()
def test_single_token_decode_matches_upstream(monkeypatch, padding, capture):
    from vllm import envs
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_omni.worker_v2.decode_inputs import DecodeGraph, DecodeInputs

    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", padding)
    device = torch.device("cuda", 0)
    computed = torch.tensor([4, 10, 7, 2], dtype=torch.int32, device=device)
    requests = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=computed),
        num_computed_tokens_np=computed.cpu().numpy() + 1,
        prefill_len=SimpleNamespace(gpu=torch.ones_like(computed)),
        last_sampled_tokens=torch.arange(11, 15, device=device).view(-1, 1),
        draft_tokens=torch.empty((4, 0), dtype=torch.int64, device=device),
    )
    runner = SimpleNamespace(
        max_num_reqs=4,
        device=device,
        input_buffers=InputBuffers(4, 8, device),
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
        model_config=SimpleNamespace(rswa_window=None),
        req_states=requests,
        fast_prefill=None,
        pcp_manager=None,
    )
    scheduler = SimpleNamespace(
        scheduled_spec_decode_tokens={}, has_structured_output_requests=False, scheduled_encoder_inputs={}
    )
    fast = DecodeInputs(4, device)
    buffers = InputBuffers(4, 8, device)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens=4, num_reqs=4)
    if capture:
        tables = BlockTables([4], 4, 8, [5], device)
        runner.block_tables = tables
        tables.block_tables[0].gpu.copy_(torch.arange(1, 21, device=device).view(4, 5))
        tables.num_blocks.np[:] = 3
        weight = torch.randn(32, 16, device=device)
        embeddings = torch.empty(8, 16, device=device)

        def embed(ids, target):
            torch.index_select(weight, 0, ids, out=target)
            return True

        fast.graph = DecodeGraph(fast, buffers, requests, tables, embeddings, embed)
        fast.graph.stage_schedule(np.array([3, 0, 2]))
    if capture == "native":
        from vllm_omni.model_executor.models.cosyvoice3.native_sampling import _load_extension

        ar = object.__new__(omni_ar_model_runner.OmniARModelRunner)
        ar.device, ar.req_states, ar.model_config = device, requests, runner.model_config
        ar.sampler = fast.graph.sampler = SimpleNamespace(native=_load_extension())
        ar.model_state = SimpleNamespace(run_preprocess=lambda *args: None)
        ar.eplb = SimpleNamespace(prepare_forward=lambda *args: None)
        ar.kv_connector = SimpleNamespace(pre_forward=lambda *args: None)
        hidden = torch.empty_like(embeddings)
        ar.cudagraph_manager = SimpleNamespace(graphs={}, hidden_states=hidden)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        backbones = []
        for scale in (2, 3):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                torch.mul(embeddings, scale, out=hidden)
                hidden[:4, 0].copy_(buffers.positions[:4])
            backbones.append(graph)
        torch.cuda.current_stream().wait_stream(stream)
    for step, slots in enumerate(([2, 0, 3], [3], [0, 3, 1, 2], [0, 3, 1, 2], [2, 1, 3, 0])):
        n = len(slots)
        state = SimpleNamespace(
            req_ids=list(map(str, slots)),
            num_tokens=n,
            idx_mapping_np=np.array(slots),
            num_scheduled_tokens=np.ones(n, dtype=np.int32),
            prefill_len_np=np.ones(n, dtype=np.int32),
            num_computed_prefill_tokens_np=np.ones(n, dtype=np.int32),
            is_prefilling_np=np.zeros(n, dtype=bool),
            has_prefill=False,
            prefill_runs_as_decode_np=None,
            decode_graph_eligible=True,
            max_seq_len_np=None,
        )
        if capture:
            if step == 3:
                tables.num_blocks.np[0, 1] = 4
                tables.block_tables[0].gpu[1, 3] = 42
                computed[1] = 12
                requests.num_computed_tokens_np[1] = 12
            requests.last_sampled_tokens.add_(1)
            tables.num_blocks.copy_to_uva()
        reference = GPUModelRunner.prepare_inputs(runner, scheduler, state, desc, 0)
        if capture:
            # Upstream only writes the valid prefix of a live KV row. Restore
            # the same initial contents for replay after request reordering.
            initial_table = tables.input_block_tables[0].clone()
            ref_tables, ref_slots = GPUModelRunner.prepare_attn(runner, reference)
            expected_tables = ref_tables[0].clone()
            expected_slots = ref_slots.clone()
            tables.input_block_tables[0].copy_(initial_table)
            tables.slot_mappings.fill_(-99)
            embeddings.zero_()
        if capture == "native":
            plan = fast.plan(scheduler, state, desc, buffers, requests.num_computed_tokens_np[slots])
            backbone = backbones[step % 2]
            ar.cudagraph_manager.graphs[desc] = backbone
            if step == 0:
                hook = backbone.register_replay_start_hook(lambda graph: None)
                assert ar._replay_native_decode(plan) is None
                hook.remove()
                with torch.cuda.stream(stream):
                    assert ar._replay_native_decode(plan) is None
                assert not embeddings.count_nonzero().item()
            result = ar._replay_native_decode(plan)
            assert result.shape == (4, 16) and result.data_ptr() == hidden.data_ptr()
            torch.testing.assert_close(result[:n, 0], reference.positions[:n].float())
            torch.testing.assert_close(result[:n, 1:], weight[reference.input_ids[:n], 1:] * (2 + step % 2))
            actual = plan.batch
        else:
            actual = fast.prepare_inputs(state, desc, buffers, requests, False, replay=capture)
        if capture:
            assert actual.prepared is fast.graph
            assert tables._num_dirty_rows == n
            actual_tables, actual_slots = actual.prepared.attention(actual)
            torch.testing.assert_close(actual_tables[0], expected_tables)
            if step >= 3:
                assert actual_tables[0][slots.index(1), 3].item() == 42
            torch.testing.assert_close(actual_slots, expected_slots)
            torch.testing.assert_close(embeddings[:n], weight[reference.input_ids[:n]])
            fast.graph.prepare_next(actual)
        for field in (
            "idx_mapping",
            "input_ids",
            "positions",
            "seq_lens",
            "seq_lens_cpu_upper_bound",
            "query_start_loc",
            "logits_indices",
            "cu_num_logits",
            "expanded_local_pos",
            "is_padding",
        ):
            torch.testing.assert_close(getattr(actual, field), getattr(reference, field))
        np.testing.assert_array_equal(actual.query_start_loc_np, reference.query_start_loc_np)
        assert actual.expanded_idx_mapping is actual.idx_mapping
    if capture:
        tables.gather_block_tables(actual.idx_mapping[:1], 1)
        assert not tables.input_block_tables[0][1:].count_nonzero().item()


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_chunked_fixed_token_scores_are_copied_from_cuda() -> None:
    device = torch.device("cuda")
    hidden = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [2.0, 3.0, 1.0], [4.0, 5.0, 6.0]], device=device)
    worker = PromptLogprobsWorker(1, device)
    worker.add_request(
        "req", 0, SamplingParams(prompt_logprob_token_ids=np.array([[2, 0], [2, 0]]), prompt_logprob_start=1)
    )
    batch = SimpleNamespace(
        req_ids=["req"],
        idx_mapping_np=np.array([0]),
        num_computed_prefill_tokens_np=np.array([0]),
        num_scheduled_tokens=np.array([2]),
        prefill_len_np=np.array([4]),
        query_start_loc_np=np.array([0, 2]),
    )
    assert worker.compute_prompt_token_id_logprobs(lambda hidden: hidden, hidden[:2], batch, np.array([4])) == {}
    batch.num_computed_prefill_tokens_np = np.array([2])
    scores = worker.compute_prompt_token_id_logprobs(lambda hidden: hidden, hidden[2:], batch, np.array([4]))
    mro = omni_ar_model_runner.OmniModelRunnerOutput(
        req_ids=["req"],
        sampled_token_ids=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict=scores,
    )
    num_sampled = torch.tensor([1], device=device, dtype=torch.int32)
    sampler_output = SamplerOutput(
        torch.tensor([[1]], device=device), None, None, num_sampled, torch.zeros_like(num_sampled)
    )
    output = OmniAsyncOutput(
        model_runner_output=mro,
        sampler_output=sampler_output,
        num_sampled_tokens=num_sampled,
        main_stream=torch.cuda.current_stream(),
        copy_stream=torch.cuda.Stream(),
    ).get_output()

    expected = hidden[1:3].log_softmax(dim=-1)[:, [2, 0]].cpu()
    assert output.prompt_token_id_logprobs_dict["req"].device.type == "cpu"
    torch.testing.assert_close(output.prompt_token_id_logprobs_dict["req"], expected)
