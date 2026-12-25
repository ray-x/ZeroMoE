#include <tuple>
#include <algorithm>
#include "mtp_graph_runtime.hpp"
#include "live_telemetry.hpp"
#include "nvtx_range.hpp"
#include <cuda_runtime.h>

#if defined(ZEROMOE_USE_GGML_CUDA)
#include <climits>
#include <chrono>
#include <limits>

namespace zeromoe::graph {

MtpGraphState::~MtpGraphState() {
  if (sched) {
    ggml_backend_sched_synchronize(sched);
    zeromoe::live::release(sched);
    ggml_backend_sched_free(sched);
    sched = nullptr;
  }
  for (auto buffer : host_buffers)
    if (buffer) ggml_backend_buffer_free(buffer);
  host_buffers.clear();
  dense.free_buffer();
  expert.free_buffer();
  state.free_buffer();
  if (weight_ctx) ggml_free(weight_ctx);
  if (state_ctx) ggml_free(state_ctx);
  auto cuda_backend = cuda;
  auto cpu_backend = cpu;
  release_core();
  if (cuda_backend) ggml_backend_free(cuda_backend);
  if (cpu_backend) ggml_backend_free(cpu_backend);
}

ggml_context *MtpGraphState::make_context(size_t bytes) {
  void *storage = alloc_host(bytes);
  return storage ? ggml_init({bytes, storage, true}) : nullptr;
}

std::unique_ptr<MtpGraphRuntime> MtpGraphRuntime::create(
    MtpGraphShape shape, size_t device_budget, const Builder &build,
    std::string &error) {
  error.clear();
  if (!shape.embedding || !shape.hidden || !shape.vocab ||
      shape.embedding > INT_MAX || shape.hidden > INT_MAX ||
      shape.vocab > INT_MAX || shape.capacity <= 0 || !device_budget) {
    error = "invalid draft graph shape or memory budget";
    return nullptr;
  }
  const auto setup_started = std::chrono::steady_clock::now();
  auto result = std::unique_ptr<MtpGraphRuntime>(new MtpGraphRuntime(shape));
  const auto measure_build_started = std::chrono::steady_clock::now();
  auto measured = build(error);
  const double measure_build_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - measure_build_started).count();
  if (!measured) {
    if (error.empty()) error = "draft measurement graph construction failed";
    return nullptr;
  }
  ++result->build_count_;
  const auto complete = [](const MtpGraphState &g) {
    return g.graph && g.sched && g.cuda && g.cpu && g.embedding && g.hidden &&
           g.final_streams && g.logits && g.prepare_position && g.bindings_valid;
  };
  if (!complete(*measured)) {
    error = "draft graph builder returned incomplete bindings";
    return nullptr;
  }
  if (measured->allocate_to_measure) {
    // One build: allocate the scheduler workspace on this build and admit by the sizes it really took. (After
    // ggml_backend_sched_reserve_size neither the scheduler nor the graph can be reused, ggml aborts in
    // ggml_backend_sched_alloc_graph, so measuring first meant discarding the build and uploading the weights again.)
    result->state_ = std::move(measured);
    auto &g = *result->state_;
    const int64_t rows = static_cast<int64_t>(shape.tokens);
    if (g.kv_capacity < shape.capacity || g.embedding->type != GGML_TYPE_F32 ||
        g.hidden->type != GGML_TYPE_F32 || g.final_streams->type != GGML_TYPE_F32 ||
        g.logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(g.final_streams) ||
        !ggml_is_contiguous(g.logits) ||
        ggml_nelements(g.embedding) != static_cast<int64_t>(shape.embedding) * rows ||
        ggml_nelements(g.hidden) != static_cast<int64_t>(shape.hidden) * rows ||
        ggml_nelements(g.final_streams) != static_cast<int64_t>(shape.hidden) * rows ||
        ggml_nelements(g.logits) != static_cast<int64_t>(g.logit_token_ids.empty() ? shape.vocab : g.logit_token_ids.size()) * rows) {
      error = "draft graph shape or placement does not match the requested shape";
      return nullptr;
    }
    if (g.device_weight_bytes > device_budget || g.device_state_bytes > device_budget - g.device_weight_bytes) {
      error = "draft weights and KV exceed device budget";
      return nullptr;
    }
    const size_t scratch_bytes = (shape.hidden + shape.vocab) * static_cast<size_t>(shape.tokens) * sizeof(float);
    const auto scheduler_alloc_started = std::chrono::steady_clock::now();
    if (!ggml_backend_sched_alloc_graph(g.sched, g.graph)) {
      error = "draft scheduler graph allocation failed";
      return nullptr;
    }
    const double scheduler_alloc_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - scheduler_alloc_started).count();
    const size_t actual_device = ggml_backend_sched_get_buffer_size(g.sched, g.cuda);
    zeromoe::live::claim(g.sched, g.device, zeromoe::live::Region::Draft, actual_device);
    const size_t actual_host = ggml_backend_sched_get_buffer_size(g.sched, g.cpu);
    if (actual_device > device_budget - g.device_weight_bytes - g.device_state_bytes) {
      error = "draft scheduler workspace exceeds device budget after allocation";
      return nullptr;
    }
    // Exact footprint of the draft on the device (weights + KV/state + the
    // scheduler's captured-graph workspace), for sizing its reservation.
    // Always report the draft's real footprint against its reservation, and warn
    // when the budget is materially larger than the need: the budget is only an
    // admission bound (weights + state <= budget), so an over-sized constant is
    // otherwise invisible even though it is charged against the decode hot set.
    {
        size_t free_b = 0, total_b = 0;
        const bool info = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
        const size_t need = g.device_weight_bytes + g.device_state_bytes + actual_device;
        LOG_INFO("[MTP-VRAM] weights=%.1f MB state=%.1f MB device_ws=%.1f MB "
                 "total=%.1f MB budget=%.1f MB free=%zu MB\n",
                 g.device_weight_bytes / 1e6, g.device_state_bytes / 1e6,
                 actual_device / 1e6, need / 1e6, device_budget / 1e6,
                 info ? free_b >> 20 : 0);
        if (device_budget > need && device_budget - need > 512ull << 20) {
            LOG_WARN("[MTP-VRAM] reservation is %.1f MB larger than the measured draft "
                     "footprint (%.1f MB); the surplus is charged against the decode hot set\n",
                     (device_budget - need) / 1e6, need / 1e6);
        }
        cudaGetLastError();
    }
    if (actual_host > std::numeric_limits<size_t>::max() - scratch_bytes ||
        !MemoryGuard::try_reserve_host_bytes(actual_host + scratch_bytes)) {
      error = "host budget refused draft scheduler workspace";
      return nullptr;
    }
    result->workspace_reservation_ = actual_host + scratch_bytes;
    result->memory_ = {g.device_weight_bytes, g.device_state_bytes, actual_device, actual_host};
    result->memory_.scheduler_alloc_ms = scheduler_alloc_ms;
    result->hidden_scratch_.resize(shape.hidden * static_cast<size_t>(shape.tokens));
    result->logits_scratch_.resize(shape.vocab * static_cast<size_t>(shape.tokens));
    result->pin_logits_scratch();
    g.ready = true;
    const auto reset_started = std::chrono::steady_clock::now();
    if (!result->reset(error)) return nullptr;
    result->memory_.measure_build_ms = measure_build_ms;
    result->memory_.execution_build_ms = 0.0;
    result->memory_.reset_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - reset_started).count();
    result->memory_.total_setup_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - setup_started).count();
    return result;
  }
  size_t workspace[2] = {};
  ggml_backend_sched_reserve_size(measured->sched, measured->graph, workspace);
  result->memory_ = {measured->device_weight_bytes, measured->device_state_bytes,
                     workspace[0], workspace[1]};
  const auto &m = result->memory_;
  if (m.weights > device_budget || m.state > device_budget - m.weights ||
      m.device_workspace > device_budget - m.weights - m.state) {
    error = "draft weights, KV and measured workspace exceed device budget";
    return nullptr;
  }
  // reserve_size mutates scheduler graph splitting. Neither that scheduler
  // nor its graph is reused for execution (see the Qwen target incident).
  measured.reset();
  const auto execution_build_started = std::chrono::steady_clock::now();
  result->state_ = build(error);
  const double execution_build_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - execution_build_started).count();
  if (!result->state_) {
    if (error.empty()) error = "draft execution graph construction failed";
    return nullptr;
  }
  ++result->build_count_;
  auto &g = *result->state_;
  if (!complete(g) || g.device_weight_bytes != m.weights ||
      g.device_state_bytes != m.state || g.kv_capacity < shape.capacity ||
      g.embedding->type != GGML_TYPE_F32 || g.hidden->type != GGML_TYPE_F32 ||
      g.final_streams->type != GGML_TYPE_F32 || g.logits->type != GGML_TYPE_F32 ||
      !ggml_is_contiguous(g.final_streams) || !ggml_is_contiguous(g.logits) ||
      ggml_nelements(g.embedding) != static_cast<int64_t>(shape.embedding) ||
      ggml_nelements(g.hidden) != static_cast<int64_t>(shape.hidden) ||
      ggml_nelements(g.final_streams) != static_cast<int64_t>(shape.hidden) ||
      ggml_nelements(g.logits) != static_cast<int64_t>(g.logit_token_ids.empty() ? shape.vocab : g.logit_token_ids.size())) {
    error = "draft graph shape or placement changed between measure and build";
    return nullptr;
  }
  size_t free_bytes = 0, total_bytes = 0;
  if (cudaSetDevice(g.device) != cudaSuccess ||
      cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
      m.device_workspace > free_bytes) {
    error = "insufficient free device memory for draft workspace";
    return nullptr;
  }
  const size_t scratch_bytes = (shape.hidden + shape.vocab) * sizeof(float);
  if (m.host_workspace > std::numeric_limits<size_t>::max() - scratch_bytes) {
    error = "draft host workspace accounting overflow";
    return nullptr;
  }
  if (!MemoryGuard::try_reserve_host_bytes(m.host_workspace + scratch_bytes)) {
    error = "host budget refused draft scheduler workspace";
    return nullptr;
  }
  result->workspace_reservation_ = m.host_workspace + scratch_bytes;
  const auto scheduler_alloc_started = std::chrono::steady_clock::now();
  if (!ggml_backend_sched_alloc_graph(g.sched, g.graph)) {
    error = "draft scheduler graph allocation failed";
    return nullptr;
  }
  result->memory_.scheduler_alloc_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - scheduler_alloc_started).count();
  const size_t actual_device = ggml_backend_sched_get_buffer_size(g.sched, g.cuda);
  const size_t actual_host = ggml_backend_sched_get_buffer_size(g.sched, g.cpu);
  // reserve_size estimates cross-backend copies slightly low (e.g. when a node
  // is forced onto the other backend). The allocation already succeeded, so
  // reconcile the admitted figures with what is really resident and refuse only
  // if that exceeds the device budget or the host guard.
  if (actual_device > m.device_workspace || actual_host > m.host_workspace) {
    if (actual_device > device_budget - m.weights - m.state) {
      error = "draft scheduler workspace exceeds device budget after allocation";
      return nullptr;
    }
    const size_t extra_host = actual_host > m.host_workspace
        ? actual_host - m.host_workspace : 0;
    if (extra_host && !MemoryGuard::try_reserve_host_bytes(extra_host)) {
      error = "host budget refused draft scheduler workspace growth";
      return nullptr;
    }
    result->workspace_reservation_ += extra_host;
    result->memory_.device_workspace = std::max(actual_device, m.device_workspace);
    result->memory_.host_workspace = std::max(actual_host, m.host_workspace);
  }
  result->hidden_scratch_.resize(shape.hidden * static_cast<size_t>(shape.tokens));
  result->logits_scratch_.resize(shape.vocab * static_cast<size_t>(shape.tokens));
  result->pin_logits_scratch();
  g.ready = true;
  const auto reset_started = std::chrono::steady_clock::now();
  if (!result->reset(error)) return nullptr;
  result->memory_.measure_build_ms = measure_build_ms;
  result->memory_.execution_build_ms = execution_build_ms;
  result->memory_.reset_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - reset_started).count();
  result->memory_.total_setup_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - setup_started).count();
  return result;
}

MtpGraphRuntime::~MtpGraphRuntime() {
  state_.reset();
  std::vector<float>().swap(hidden_scratch_);
  if (logits_pinned_) cudaHostUnregister(logits_scratch_.data());
  std::vector<float>().swap(logits_scratch_);
  MemoryGuard::release_host_bytes(workspace_reservation_);
}

void MtpGraphRuntime::pin_logits_scratch() {
  // Best effort: an unpinned buffer only costs speed.
  logits_pinned_ = cudaHostRegister(logits_scratch_.data(), logits_scratch_.size() * sizeof(float),
                                    cudaHostRegisterPortable) == cudaSuccess;
}

bool MtpGraphRuntime::replay(const MtpGraphRequest &r, std::string &error) {
  error = cursor_.validate(r);
  if (!error.empty()) return false;
  auto &g = *state_;
  if (!g.bindings_valid()) {
    error = "draft borrowed weight bindings changed; rebuild required";
    cursor_.poison();
    has_output_ = false;
    return false;
  }
  error = g.prepare_position(r.position, r.n_tokens);
  if (!error.empty()) return false;
  const size_t built_rows = static_cast<size_t>(cursor_.shape().tokens);
  const size_t rows_now = static_cast<size_t>(r.n_tokens);
  if (rows_now == 0 || built_rows < rows_now ||
      r.embedding.size() % rows_now != 0 || r.hidden.size() % rows_now != 0) {
    error = "draft request rows do not divide its buffers";
    return false;
  }
  const size_t emb_row = r.embedding.size() / rows_now;
  const size_t hid_row = r.hidden.size() / rows_now;
  // The graph always computes `built_rows` rows, so pad the unused backend rows
  // with the last real row: the next replay overwrites those K/V slots before
  // anything reads them, but every kernel argument stays in bounds.
  for (const auto &[src, row, dst] :
       {std::tuple<std::span<const float>, size_t, std::vector<float> *>{
            r.embedding, emb_row, &embed_pad_},
        std::tuple<std::span<const float>, size_t, std::vector<float> *>{
            r.hidden, hid_row, &hidden_pad_}}) {
    dst->assign(built_rows * row, 0.0f);
    for (size_t t = 0; t < rows_now; ++t)
      std::copy_n(src.begin() + t * row, row, dst->begin() + t * row);
    for (size_t t = rows_now; t < built_rows; ++t)
      std::copy_n(dst->begin() + (rows_now - 1) * row, row, dst->begin() + t * row);
  }
  ggml_backend_tensor_set(g.embedding, embed_pad_.data(), 0,
                          embed_pad_.size() * sizeof(float));
  ggml_backend_tensor_set(g.hidden, hidden_pad_.data(), 0,
                          hidden_pad_.size() * sizeof(float));
  has_output_ = false;
  if (ggml_backend_sched_graph_compute(g.sched, g.graph) != GGML_STATUS_SUCCESS) {
    error = "draft graph execution failed; reset required";
    cursor_.poison();
    return false;
  }
  ggml_backend_sched_synchronize(g.sched);
  const size_t rows = static_cast<size_t>(r.n_tokens);
  // The graph is built for `built_rows` rows and always produces that many, so
  // the per-row head width comes from the BUILT row count, not this request's.
  ggml_backend_tensor_get(g.final_streams, hidden_scratch_.data(), 0,
                          r.next_hidden.size() * sizeof(float));
  // < vocab when the draft head is a token subset; one scored set per row.
  const size_t scored = static_cast<size_t>(ggml_nelements(g.logits)) / built_rows;
  const int topk_k = g.logits_topk_k;
  const size_t topk_n = static_cast<size_t>(std::max(topk_k, 0)) * rows;
  { ZE_NVTX("dr.get_logits");
  if (topk_k > 0 && g.logits_topk_idx && g.logits_topk_val) {
    logits_scratch_.resize(topk_n);
    ggml_backend_tensor_get(g.logits_topk_val, logits_scratch_.data(), 0,
                            topk_n * sizeof(float));
  } else {
    ggml_backend_tensor_get(g.logits, logits_scratch_.data(), 0,
                            scored * rows * sizeof(float));
  } }
  ZE_NVTX("dr.post");
  // Integer exponent test: vectorises, unlike std::all_of(std::isfinite) over 248k floats.
  const auto all_finite = [](const float *x, size_t n) {
    uint32_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
      uint32_t b;
      std::memcpy(&b, x + i, sizeof(b));
      bad |= static_cast<uint32_t>(((b >> 23) & 0xffu) == 0xffu);
    }
    return bad == 0;
  };
  if (!all_finite(hidden_scratch_.data(), r.next_hidden.size()) ||
      !all_finite(logits_scratch_.data(), topk_k > 0 ? topk_n : scored * rows)) {
    error = "draft graph produced non-finite output; reset required";
    cursor_.poison();
    return false;
  }
  std::copy_n(hidden_scratch_.begin(), r.next_hidden.size(), r.next_hidden.begin());
  if (topk_k > 0 && g.logits_topk_idx && g.logits_topk_val) {
    std::vector<int32_t> ids(topk_n);
    ggml_backend_tensor_get(g.logits_topk_idx, ids.data(), 0,
                            topk_n * sizeof(int32_t));
    const size_t vocab = cursor_.shape().vocab;
    if (topk_buf_ != r.logits.data()) {
      std::fill(r.logits.begin(), r.logits.end(),
                -std::numeric_limits<float>::infinity());
    } else {
      for (int t = 0; t < prev_topk_rows_; ++t)
        for (int i = 0; i < prev_topk_k_; ++i) {
          const int32_t s_id = prev_topk_ids_[size_t(i) + size_t(t) * prev_topk_k_];
          if (s_id >= 0 && size_t(s_id) < vocab)
            r.logits[size_t(s_id) + size_t(t) * vocab] =
                -std::numeric_limits<float>::infinity();
        }
    }
    support_.assign(rows, {});
    std::vector<int32_t> written(topk_n, -1);
    for (size_t t = 0; t < rows; ++t) {
      support_[t].reserve(size_t(topk_k));
      for (int i = 0; i < topk_k; ++i) {
        const int32_t sub = ids[size_t(i) + t * size_t(topk_k)];
        // With graph_mtp_draft_vocab empty the head scores the whole
        // vocabulary, so the top-k index is already the token id.
        int32_t id = -1;
        if (g.logit_token_ids.empty()) {
          if (sub < 0 || size_t(sub) >= vocab) continue;
          id = sub;
        } else {
          if (sub < 0 || size_t(sub) >= g.logit_token_ids.size()) continue;
          id = g.logit_token_ids[size_t(sub)];
        }
        if (id < 0 || size_t(id) >= vocab) continue;
        r.logits[size_t(id) + t * vocab] = logits_scratch_[size_t(i) + t * size_t(topk_k)];
        support_[t].push_back(id);
        written[size_t(i) + t * size_t(topk_k)] = id;
      }
    }
    // Remember the REAL token ids written, so the next replay clears them.
    prev_topk_ids_.swap(written);
    prev_topk_k_ = topk_k;
    prev_topk_rows_ = int(rows);
    topk_buf_ = r.logits.data();
  } else if (g.logit_token_ids.empty()) {
    std::copy_n(logits_scratch_.begin(), r.logits.size(), r.logits.begin());
  } else {
    std::fill(r.logits.begin(), r.logits.end(), -std::numeric_limits<float>::infinity());
    const size_t vocab = cursor_.shape().vocab;
    for (size_t t = 0; t < rows; ++t)
      for (size_t i = 0; i < scored; ++i)
        r.logits[static_cast<size_t>(g.logit_token_ids[i]) + t * vocab] =
            logits_scratch_[i + t * scored];
  }
  cursor_.commit(r.n_tokens);
  ++replay_count_;
  has_output_ = true;
  return true;
}

bool MtpGraphRuntime::reset(std::string &error) {
  error.clear();
  auto &g = *state_;
  ggml_backend_sched_synchronize(g.sched);
  if (!g.bindings_valid()) {
    error = "draft bindings changed; reset cannot replace a graph rebuild";
    return false;
  }
  if (g.state.buffer) ggml_backend_buffer_clear(g.state.buffer, 0);
  cursor_.reset();
  g.window_start = 0;
  has_output_ = false;
  return true;
}

bool MtpGraphRuntime::skip_to(int position, std::string &error) {
  error = cursor_.skip_to(position);
  if (!error.empty()) return false;
  state_->window_start = position;
  has_output_ = false;
  return true;
}

bool MtpGraphRuntime::rewind(int position, std::string &error) {
  error = cursor_.rewind(position);
  if (!error.empty()) return false;
  ggml_backend_sched_synchronize(state_->sched);
  has_output_ = false;
  return true;
}

bool MtpGraphRuntime::read_diagnostic(
    const std::string &name, std::span<float> output, std::string &error) const {
  error.clear();
  auto it = state_->diagnostics.find(name);
  if (!has_output_ || cursor_.poisoned() || it == state_->diagnostics.end()) {
    error = "draft diagnostic unavailable before successful replay or unknown name";
    return false;
  }
  auto *t = it->second;
  if (t->type != GGML_TYPE_F32 ||
      ggml_nelements(t) != static_cast<int64_t>(output.size())) {
    error = "draft diagnostic shape/type mismatch";
    return false;
  }
  ggml_backend_tensor_get(t, output.data(), 0, output.size_bytes());
  return true;
}

bool MtpGraphRuntime::read_ids(
    const std::string &name, std::span<int32_t> output, std::string &error) const {
  error.clear();
  auto it = state_->diagnostics.find(name);
  if (!has_output_ || cursor_.poisoned() || it == state_->diagnostics.end() ||
      it->second->type != GGML_TYPE_I32 ||
      ggml_nelements(it->second) != static_cast<int64_t>(output.size())) {
    error = "draft ID diagnostic unavailable or shape/type mismatch";
    return false;
  }
  ggml_backend_tensor_get(it->second, output.data(), 0, output.size_bytes());
  return true;
}

} // namespace zeromoe::graph
#endif
