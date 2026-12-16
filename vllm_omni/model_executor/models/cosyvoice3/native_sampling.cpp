// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;

// Both graphs belong to their Python capture owners. Keep PyTorch's replay
// prologues (including generator state) and the caller's current stream.
static void replay_decode(at::cuda::CUDAGraph& inputs, at::cuda::CUDAGraph& backbone) {
  inputs.replay();
  backbone.replay();
}

// This graph contains no PyTorch RNG operators: FlashInfer consumes the two
// explicit device scalars. Its Python owner keeps the executable and all graph
// buffers alive. All work, including the snapshot, runs on the caller's stream.
static std::pair<at::Tensor, at::Tensor> draw(
    uintptr_t graph_exec, const at::Tensor& input, at::Tensor logits,
    at::Tensor rng, const at::Tensor& sampled, uint64_t increment) {
  TORCH_CHECK(graph_exec && input.is_cuda() && input.dim() == 2 &&
                  input.sizes() == logits.sizes() && logits.device() == input.device() &&
                  rng.device() == input.device() && rng.scalar_type() == at::kLong &&
                  rng.numel() == 2 && sampled.device() == input.device() &&
                  sampled.numel() == input.size(0) && sampled.scalar_type() == at::kLong,
              "Invalid CosyVoice3 sampler graph inputs");
  const c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  auto gen = at::cuda::detail::getDefaultCUDAGenerator(input.get_device());
  const auto host = at::TensorOptions().device(at::kCPU).dtype(at::kLong).pinned_memory(true);
  auto scalars = at::empty({2}, host);
  auto snapshot = at::empty(sampled.sizes(), host);
  {
    std::lock_guard<std::mutex> lock(gen.mutex());
    const auto state = gen.get<at::CUDAGeneratorImpl>()->philox_engine_inputs(increment);
    auto* dst = scalars.data_ptr<int64_t>();
    std::memcpy(dst, &state.first, sizeof(uint64_t));
    std::memcpy(dst + 1, &state.second, sizeof(uint64_t));
  }
  // ATen records the pinned allocator event for both nonblocking transfers.
  // No raw host pointer is retained when this function returns.
  rng.copy_(scalars, true);
  logits.copy_(input, true);
  C10_CUDA_CHECK(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph_exec), stream.stream()));
  snapshot.copy_(sampled, true);
  // A subsequent replay can reuse the graph pool before the consumer runs.
  return {sampled.clone(), std::move(snapshot)};
}

// The standard talker's speech head is a bias-free nn.Linear. Use the same
// ATen projection and dtype as compute_logits, including its rounding before
// the FP32 copy. No Python dispatch between the first gather and the snapshot.
static std::pair<at::Tensor, at::Tensor> draw_hidden(
    uintptr_t graph_exec, const at::Tensor& hidden, const at::Tensor& weight,
    const at::Tensor& indices, const at::Tensor& slots, const at::Tensor& positions,
    at::Tensor mapping, at::Tensor sample_positions, at::Tensor logits,
    at::Tensor rng, const at::Tensor& sampled, uint64_t increment, bool prepared) {
  const auto n = logits.size(0);
  TORCH_CHECK(hidden.is_cuda() && hidden.dim() == 2 && hidden.size(0) >= n &&
                  hidden.device() == logits.device() && weight.device() == hidden.device() &&
                  indices.device() == hidden.device() && indices.dim() == 1 &&
                  indices.numel() == n && slots.sizes() == mapping.sizes() &&
                  slots.numel() == n && sample_positions.numel() == n,
              "Invalid CosyVoice3 speech head inputs");
  const c10::cuda::CUDAGuard guard(hidden.device());
  at::Tensor rows;
  if (prepared) {
    // DecodeGraph has already copied the slots and positions. Its logits
    // indices are arange(n); exclude graph padding from the projection.
    rows = hidden.narrow(0, 0, n);
  } else {
    mapping.copy_(slots, true);
    at::index_select_out(sample_positions, positions, 0, indices);
    rows = at::index_select(hidden, 0, indices);
  }
  return draw(graph_exec, at::linear(rows, weight), logits, rng, sampled, increment);
}

// One event and private snapshots per submitted batch. A later replay may
// already have overwritten all graph-owned buffers when the consumer runs.
struct TokenSnapshot {
  c10::cuda::CUDAEvent ready{cudaEventDisableTiming | cudaEventBlockingSync};
  at::Tensor tokens, host_tokens, counts, host_counts;

  std::vector<std::vector<int64_t>> read() const {
    ready.synchronize();
    const auto* ids = host_tokens.data_ptr<int64_t>();
    const auto* keep = host_counts.defined() ? host_counts.data_ptr<int32_t>() : nullptr;
    std::vector<std::vector<int64_t>> rows(host_tokens.numel());
    for (size_t i = 0; i < rows.size(); ++i) {
      if (!keep || keep[i]) rows[i].push_back(ids[i]);
    }
    return rows;
  }
};

// seq_lens, rotating prefill lengths, live and graph-owned query offsets.
using MixedInputs = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

static std::unique_ptr<TokenSnapshot> submit_tail(
    uintptr_t graph_exec, const at::Tensor& hidden, const at::Tensor& weight,
    const at::Tensor& indices, const at::Tensor& slots, const at::Tensor& positions,
    at::Tensor mapping, at::Tensor sample_positions, at::Tensor logits,
    at::Tensor rng, const at::Tensor& sampled, uint64_t increment, bool prepared,
    uintptr_t update_exec, at::Tensor counts, const std::optional<MixedInputs>& mixed) {
  const auto n = logits.size(0);
  TORCH_CHECK(update_exec && counts.device() == hidden.device() &&
                  counts.scalar_type() == at::kInt && counts.numel() == n,
              "Invalid CosyVoice3 update graph");
  const c10::cuda::CUDAGuard guard(hidden.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  auto result = std::make_unique<TokenSnapshot>();
  if (mixed) {
    const auto& [seq_lens, prefill, query, offsets] = *mixed;
    TORCH_CHECK(!prepared && seq_lens.numel() >= n && query.numel() >= n + 1 &&
                    offsets.numel() == n + 1 && slots.numel() == n,
                "Invalid CosyVoice3 mixed batch");
    // One logit per row and no drafts: a partial prefill keeps zero tokens
    // and rejects zero. Every row advances by its own live query length.
    offsets.copy_(query.narrow(0, 0, n + 1), true);
    at::ge_out(counts, seq_lens.narrow(0, 0, n), at::index_select(prefill, 0, slots));
    result->counts = counts.clone();
    result->host_counts = at::empty({n}, at::TensorOptions().device(at::kCPU)
                                            .dtype(at::kInt).pinned_memory(true));
    result->host_counts.copy_(counts, true);
  } else {
    result->counts = counts;  // immutable decode ones
  }
  std::tie(result->tokens, result->host_tokens) =
      draw_hidden(graph_exec, hidden, weight, indices, slots, positions, mapping,
                  sample_positions, logits, rng, sampled, increment, prepared);
  result->ready.record(stream);
  C10_CUDA_CHECK(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(update_exec), stream.stream()));
  return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("replay_decode", &replay_decode, py::call_guard<py::gil_scoped_release>());
  m.def("draw", &draw, py::call_guard<py::gil_scoped_release>());
  m.def("draw_hidden", &draw_hidden, py::call_guard<py::gil_scoped_release>());
  py::class_<TokenSnapshot>(m, "TokenSnapshot")
      .def_readonly("sampled_token_ids", &TokenSnapshot::tokens)
      .def_readonly("num_sampled", &TokenSnapshot::counts)
      .def("synchronize", [](const TokenSnapshot& s) { s.ready.synchronize(); },
           py::call_guard<py::gil_scoped_release>())
      .def("read", &TokenSnapshot::read, py::call_guard<py::gil_scoped_release>());
  m.def("submit_tail", &submit_tail, py::call_guard<py::gil_scoped_release>());
}
