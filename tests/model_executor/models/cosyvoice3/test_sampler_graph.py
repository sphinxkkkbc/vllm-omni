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


def test_decode_is_replaced_by_next_mixed_batch(monkeypatch, mocker):
    s, b, x = _fixture(monkeypatch, torch.device("cpu"))
    s.graphs[4, False] = (mocker.Mock(), torch.arange(4))
    s(x, b)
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
