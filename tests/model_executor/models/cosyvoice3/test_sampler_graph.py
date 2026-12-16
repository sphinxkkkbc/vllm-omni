# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.cosyvoice3 import sampler as mod

pytestmark = [pytest.mark.core_model]


def test_buckets():
    assert [mod._bucket(i, 6) for i in range(1, 7)] == [1, 2, 4, 4, 6, 6]
    assert mod._bucket(25, 32) == 32


def _fixture(monkeypatch, device, flash=False):
    def state(value):
        data = torch.tensor([value] * 4, device=device)
        return SimpleNamespace(gpu=data, np=data.cpu().numpy())

    bias = SimpleNamespace(
        **{
            k: state(0)
            for k in (
                "min_lens",
                "num_stop_token_ids",
                "num_allowed_token_ids",
                "num_logit_bias",
                "restore_when_all_masked",
            )
        }
    )
    for key in ("stop_token_ids", "allowed_token_ids", "logit_bias_token_ids", "logit_bias"):
        setattr(
            bias,
            key,
            SimpleNamespace(
                gpu=torch.zeros((4, 32), dtype=torch.float if key == "logit_bias" else torch.int32, device=device)
            ),
        )
    pen = SimpleNamespace(
        repetition_penalty=state(1.21),
        presence_penalty=state(0.0),
        frequency_penalty=state(0.0),
        prompt_bin_mask=torch.zeros(4, 212, dtype=torch.int32, device=device),
        output_bin_counts=torch.zeros(4, 6761, dtype=torch.int32, device=device),
    )
    states = SimpleNamespace(
        max_num_reqs=4,
        vocab_size=6761,
        temperature=state(0.7),
        top_k=state(20),
        top_p=state(0.8),
        min_p=state(0.0),
        seeds=state(42),
        any_explicit_seed=lambda ids: True,
    )
    base = Mock(
        req_states=SimpleNamespace(device=device, prefill_len=state(1)),
        sampling_states=states,
        penalties_state=pen,
        logits_processors=[bias, pen, SimpleNamespace(num_bad_words=state(0))],
        use_fp64_gumbel=False,
        use_flashinfer=flash,
    )
    base.get_logprobs_dims.return_value = None
    if device.type == "cpu":
        monkeypatch.setattr(mod.CosyVoice3Sampler, "_capture", lambda *args: None)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    wrapper = mod.CosyVoice3Sampler(base, 4)
    wrapper.apply_staged_writes()
    idx = torch.tensor([3, 0, 2], device=device)
    batch = SimpleNamespace(
        num_reqs=3,
        num_tokens=3,
        has_prefill=False,
        num_draft_tokens=0,
        idx_mapping=idx,
        expanded_idx_mapping=idx,
        idx_mapping_np=idx.cpu().numpy(),
        positions=torch.arange(3, device=device),
        logits_indices=torch.arange(3, device=device),
        seq_lens=torch.ones(3, dtype=torch.int32, device=device),
        cu_num_logits=torch.arange(4, dtype=torch.int32, device=device),
    )
    return wrapper, batch, torch.randn(3, 6761, device=device)


def test_slot_refresh_and_fallback(monkeypatch):
    s, b, x = _fixture(monkeypatch, torch.device("cpu"))
    original = s.buffers["temperature"]
    temp = s.base_sampler.sampling_states.temperature
    temp.np[:] = [0.1, 0.2, 0.3, 0.0]
    s.sampling_states.min_p.np[0] = 0.125
    s.logits_processors[0].num_logit_bias.np[2] = 1
    s.apply_staged_writes()
    assert s.buffers["temperature"] is original
    torch.testing.assert_close(original, torch.tensor([0.1, 0.2, 0.3, 0.0]))
    assert s.eligible.tolist() == [False, True, False, False]
    assert s.sampling_states.min_p.gpu[0].item() == 0.125
    assert s.logits_processors[0].num_logit_bias.gpu[2].item() == 1
    assert s(x, b) is s.base_sampler.return_value
    temp.np[3] = 0.9
    s.sampling_states.min_p.np[0] = 0
    s.logits_processors[0].num_logit_bias.np[2] = 0
    s.apply_staged_writes()
    assert s.eligible.all()
    assert s.logits_processors[0].num_logit_bias.gpu[2].item() == 0
    b.num_draft_tokens = 1
    assert s(x, b) is s.base_sampler.return_value
    b.num_draft_tokens = 0
    s.base_sampler.get_logprobs_dims.return_value = (1, 0)
    assert s(x, b) is s.base_sampler.return_value


def test_mixed_graph_keeps_prefill_counts_and_exact_seeds(monkeypatch):
    s, b, x = _fixture(monkeypatch, torch.device("cpu"))
    b.has_prefill = True
    b.num_tokens = 6
    b.positions = torch.tensor([7, 0, 1, 2, 3, 10])
    b.logits_indices = torch.tensor([0, 4, 5])
    s.sampling_states.seeds.np[3] = 2**62 + 1
    s.apply_staged_writes()
    assert s.buffers["seeds"][3].item() == 2**62 + 1
    s.graphs[4, False] = (Mock(), torch.arange(4))

    def count(valid, *args):
        valid[1] = 0
        return valid, torch.zeros_like(valid)

    monkeypatch.setattr(mod, "get_num_sampled_and_rejected", count)
    assert s(x, b).num_sampled.tolist() == [1, 0, 1]
    assert s.positions[:3].tolist() == [7, 3, 10]
    b.has_prefill = False
    b.num_tokens = 3
    assert s(x, b).num_sampled.tolist() == [1, 1, 1]


@pytest.mark.parametrize("flash", [False, True])
def test_replay_real_rows_and_ownership(monkeypatch, flash):
    s, b, x = _fixture(monkeypatch, torch.device("cpu"))
    s.base_sampler.use_flashinfer = True
    s.sampling_states.any_explicit_seed = lambda ids: not flash
    tokens = torch.arange(4)
    graph = Mock()
    s.graphs[4, flash] = (graph, (tokens, tokens) if flash else tokens)
    monkeypatch.setattr(mod, "flashinfer_sample", lambda logits, k, p: k.clone())
    monkeypatch.setattr(mod, "get_num_sampled_and_rejected", lambda n, *args: (n, n * 0))
    out = s(x, b)
    graph.replay.assert_called_once()
    assert s.mapping.tolist() == [3, 0, 2, 3]
    tokens.fill_(-1)
    assert out.sampled_token_ids.tolist() == [[0], [1], [2]]
    assert out.num_sampled.tolist() == [1, 1, 1]


def test_prepared_decode_is_replaced_by_next_mixed_batch(monkeypatch, mocker):
    s, b, x = _fixture(monkeypatch, torch.device("cpu"))
    s.graphs[4, False] = (mocker.Mock(), torch.arange(4))
    s.stage_sampling_rows(b.idx_mapping, b.positions)
    b.prepared = SimpleNamespace(sampler=s)
    stage = mocker.spy(s, "stage_sampling_rows")
    s(x, b)
    stage.assert_not_called()
    assert s.mapping.tolist() == [3, 0, 2, 3]
    assert s.positions[:3].tolist() == [0, 1, 2]
    b.has_prefill = True
    b.idx_mapping.copy_(torch.tensor([0, 2, 3]))
    b.idx_mapping_np = b.idx_mapping.numpy()
    b.positions = torch.tensor([10, 6, 7, 8])
    b.logits_indices = torch.tensor([0, 2, 3])
    monkeypatch.setattr(mod, "get_num_sampled_and_rejected", lambda n, *args: (n, n * 0))
    s(x, b)
    assert s.mapping.tolist() == [0, 2, 3, 0]
    assert s.positions[:3].tolist() == [10, 7, 8]


@pytest.mark.nvidia_only
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_seeded_graph_matches_eager(monkeypatch):
    s, b, x = _fixture(monkeypatch, torch.device("cuda"))
    assert set(s.graphs) == {(1, False), (2, False), (4, False)}
    for i in range(3):
        b.idx_mapping.copy_(b.idx_mapping.roll(1))
        b.idx_mapping_np = b.idx_mapping.cpu().numpy()
        b.positions.add_(1)
        s.penalties_state.output_bin_counts[:, 0] = i
        actual = s(x, b)
        idx = b.idx_mapping
        scores = x.clone()
        zeros = torch.zeros_like(idx, dtype=torch.int32)
        mod.apply_penalties(
            scores,
            idx,
            zeros,
            zeros,
            s.buffers["repetition"],
            s.buffers["frequency"],
            s.buffers["presence"],
            s.penalties_state.prompt_bin_mask,
            s.penalties_state.output_bin_counts,
        )
        mod.apply_temperature(scores, idx, s.buffers["temperature"])
        expected, _ = mod.Sampler._sample_random(
            s.base_sampler,
            scores,
            idx,
            b.idx_mapping_np,
            b.positions,
            s.buffers["top_k"][idx],
            s.buffers["top_p"][idx],
            False,
            False,
        )
        torch.testing.assert_close(actual.sampled_token_ids[:, 0], expected)


def test_standard_registration_is_opt_in(monkeypatch):
    from vllm_omni.model_executor.models.cosyvoice3.cosyvoice3 import CosyVoice3Model

    model = SimpleNamespace(
        model_stage="cosyvoice3_talker",
        config=SimpleNamespace(cosyvoice3_sampling_mode="standard"),
        _dspark_config=None,
        _max_num_seqs=6,
    )
    base = SimpleNamespace(penalties_state=None)
    create = Mock()
    create.supports.return_value = True
    monkeypatch.setattr(mod, "CosyVoice3Sampler", create)
    assert CosyVoice3Model.mrv2_custom_sampler(model, base) is None
    model._sampler_graph = True
    assert CosyVoice3Model.mrv2_custom_sampler(model, base) == (create.return_value, None)
    create.assert_called_once_with(base, 6)


@pytest.mark.nvidia_only
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_graph_inputs_to_flashinfer(monkeypatch):
    s, b, x = _fixture(monkeypatch, torch.device("cuda"), flash=True)
    s.sampling_states.any_explicit_seed = lambda ids: False
    bias = s.logits_processors[0]
    bias.min_lens.np[3] = 2
    bias.num_stop_token_ids.np[3] = 1
    bias.stop_token_ids.gpu[3, 0] = 5
    s.sampling_states.top_k.np[3] = 7
    s.apply_staged_writes()

    def draw(scores, k, p):
        assert scores.shape == x.shape
        assert k.tolist() == [7, 20, 20]
        expected = x / 0.7
        expected[0, 5] = -torch.inf
        torch.testing.assert_close(scores, expected)
        return scores.argmax(-1)

    monkeypatch.setattr(mod, "flashinfer_sample", draw)
    s(x, b)


def test_native_step_falls_back_before_rng_reservation(monkeypatch):
    sampler, batch, _ = _fixture(monkeypatch, torch.device("cpu"), flash=True)
    head = torch.nn.Linear(8, 6761, bias=False)
    sampler.enable_native_step(torch.nn.Linear(8, 6761))
    assert sampler.native_head is None
    sampler.enable_native_step(head)
    draw = Mock()
    sampler.native = SimpleNamespace(batches={3: draw})
    hidden = torch.randn(3, 8)
    assert sampler.sample_raw_hidden(hidden, batch) is None  # explicit seed
    sampler.sampling_states.any_explicit_seed = lambda ids: False
    sampler.base_sampler.get_logprobs_dims.return_value = (1, 0)
    assert sampler.sample_raw_hidden(hidden, batch) is None
    sampler.base_sampler.get_logprobs_dims.return_value = None
    batch.num_draft_tokens = 1
    assert sampler.sample_raw_hidden(hidden, batch) is None
    batch.num_draft_tokens = 0
    sampler.eligible[0] = False
    assert sampler.sample_raw_hidden(hidden, batch) is None
    draw.draw_hidden.assert_not_called()
    sampler.eligible[0] = True
    batch.native_rows_ready = sampler.native_rows_eligible(batch)
    assert batch.native_rows_ready
    assert sampler.native_batch(hidden, batch) is draw
    assert sampler.native_batch(hidden.double(), batch) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert sampler.native_batch(hidden, batch) is None


@pytest.mark.nvidia_only
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("from_hidden,native_tail", [(False, False), (True, False), (True, True)])
@torch.inference_mode()
def test_native_sampling_matches_flashinfer_across_replays(monkeypatch, from_hidden, native_tail):
    from vllm.v1.worker.gpu.input_batch import post_update

    from vllm_omni.model_executor.models.cosyvoice3.native_sampling import NativeSampling
    from vllm_omni.worker_v2.omni_ar_model_runner import OmniAsyncOutput, OmniModelRunnerOutput, _NativeTokenOutput
    from vllm_omni.worker_v2.omni_sampler import StagedSamplerOutput

    device = torch.device("cuda")
    sampler, batch, logits = _fixture(monkeypatch, device, flash=True)
    head = torch.nn.Linear(128, logits.shape[1], bias=False, device=device, dtype=torch.bfloat16)
    hidden = torch.randn((8, 128), device=device, dtype=head.weight.dtype)
    if from_hidden:
        sampler.enable_native_step(head)
    sampler.sampling_states.any_explicit_seed = lambda ids: False
    sampler.sampling_states.top_k.np[:] = [3, 17, 5, 20]
    sampler.apply_staged_writes()
    requests = sampler.base_sampler.req_states
    requests.prefill_len.gpu[0] = 4
    requests.num_computed_tokens = SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int32, device=device))
    requests.total_len = SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int32, device=device))
    requests.last_sampled_tokens = torch.zeros((4, 1), dtype=torch.int64, device=device)
    requests.all_token_ids = SimpleNamespace(gpu=torch.zeros((4, 32), dtype=torch.int32, device=device))
    state = (
        requests.num_computed_tokens.gpu,
        requests.last_sampled_tokens,
        sampler.penalties_state.output_bin_counts,
        requests.all_token_ids.gpu,
        requests.total_len.gpu,
    )
    batches = [
        ([3, 0, 2], True),
        ([2], False),
        ([2, 3, 0], False),
        ([1, 0, 3], False),
        ([0, 1, 2], True),
        ([3, 1], False),
    ]

    copy_stream = torch.cuda.Stream()
    deferred = []

    def run(native):
        sampler.native = native
        outputs = []
        for step, (ids, prefill) in enumerate(batches):
            n = len(ids)
            idx = torch.tensor(ids, device=device)
            batch.idx_mapping = batch.expanded_idx_mapping = idx
            batch.idx_mapping_np = idx.cpu().numpy()
            batch.has_prefill = prefill
            batch.num_tokens = n + int(prefill)
            batch.num_reqs = n
            batch.cu_num_logits = torch.arange(n + 1, device=device, dtype=torch.int32)
            batch.seq_lens = torch.full((n,), 2 if prefill else 6, device=device, dtype=torch.int32)
            offsets = torch.tensor([0, 1, 3, 4], device=device, dtype=torch.int32) if prefill else batch.cu_num_logits
            if prefill:
                lengths = [4, 1, 1, 1] if not step else [1, 1, 4, 1]
                requests.prefill_len.gpu = torch.tensor(lengths, dtype=torch.int32, device=device)
                if step:
                    offsets = torch.tensor([0, 2, 3, 4], device=device, dtype=torch.int32)
            batch.query_start_loc = offsets
            batch.positions = torch.arange(batch.num_tokens, device=device)
            batch.logits_indices = offsets[1:].long() - 1
            if from_hidden and native is not None:
                if not prefill and n == 3:
                    sampler.stage_sampling_rows(idx, batch.positions)
                    batch.prepared = SimpleNamespace(sampler=sampler)
                else:
                    batch.prepared = None
                if native_tail:
                    executable = sampler.native_batch(hidden, batch)
                    result = executable.submit_tail(hidden, sampler, batch)
                    deferred.append(
                        _NativeTokenOutput(
                            OmniModelRunnerOutput(req_ids=[str(i) for i in ids]), result, None, batch, None, None
                        )
                    )
                    outputs.append(result)
                    continue
                output = sampler.sample_raw_hidden(hidden, batch)
                assert output is not None
                result = output.sampler_output
            else:
                scores = head(hidden[batch.logits_indices]) if from_hidden else logits[:n]
                result = sampler(scores, batch)
            assert isinstance(result, StagedSamplerOutput) == (native is not None)
            if native is not None:
                deferred.append(
                    OmniAsyncOutput(
                        model_runner_output=OmniModelRunnerOutput(
                            req_ids=[str(i) for i in ids], sampled_token_ids=None, prompt_logprobs_dict={}
                        ),
                        sampler_output=result,
                        num_sampled_tokens=result.num_sampled,
                        main_stream=torch.cuda.current_stream(),
                        copy_stream=copy_stream,
                    )
                )
            if native is not None and not prefill:
                result.decode_update.replay()
            else:
                if native is not None:
                    assert result.decode_update is None
                post_update(
                    idx,
                    *state[:3],
                    result.sampled_token_ids,
                    result.num_sampled,
                    result.num_rejected,
                    offsets,
                    *state[3:],
                )
            outputs.append(result)
        return outputs

    with torch.random.fork_rng(devices=[torch.accelerator.current_device_index()]):
        start = torch.Generator(device=device).manual_seed(2**63 + 77).get_state()
        torch.cuda.set_rng_state(start)
        native = NativeSampling(sampler, native_tail=native_tail)
        assert torch.equal(start, torch.cuda.get_rng_state())
        assert all(t.count_nonzero().item() == 0 for t in state)
        expected = run(None)
        expected_state = [t.clone() for t in state]
        expected_rng = torch.cuda.get_rng_state()
        for tensor in state:
            tensor.zero_()
        torch.cuda.set_rng_state(start)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            actual = run(native)
        # Only the consumer's event fences the host data. No device-wide wait.
        for ref, output in zip(expected, deferred, strict=True):
            materialized = output.get_output()
            counts = ref.num_sampled.tolist()
            assert materialized.sampled_token_ids == [
                row[:count] for row, count in zip(ref.sampled_token_ids.tolist(), counts, strict=True)
            ]
        torch.cuda.current_stream().wait_stream(stream)
        assert torch.equal(expected_rng, torch.cuda.get_rng_state())
        assert actual[0].num_sampled.tolist() == [1, 0, 1]
        assert actual[4].num_sampled.tolist() == [1, 1, 0]
        # Read after reusing the three-row executable, including its graph pool.
        for ref, result in zip(expected, actual, strict=True):
            assert torch.equal(result.sampled_token_ids, ref.sampled_token_ids)
            if not native_tail:
                assert result.sampled_token_ids_cpu.is_pinned()
                assert torch.equal(result.sampled_token_ids_cpu, ref.sampled_token_ids.cpu())
            assert torch.equal(result.num_sampled, ref.num_sampled)
        for ref, value in zip(expected_state, state, strict=True):
            assert torch.equal(ref, value)
        sampler.sampling_states.any_explicit_seed = lambda ids: True
        assert not isinstance(sampler(logits[:2], batch), StagedSamplerOutput)
