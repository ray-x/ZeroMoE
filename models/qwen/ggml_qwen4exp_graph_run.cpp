// Qwen4Exp full graph: Prefill and decode execution of the built graph.
//
// Split out of the former single-file ggml_qwen4exp_graph.cpp; shared
// declarations live in ggml_qwen4exp_graph_internal.hpp.

#include "ggml_qwen4exp_graph_internal.hpp"
#if defined(__GNUC__) && !defined(_WIN32)
extern "C" void zeromoe_ggml_cuda_set_graphs_disabled(int) __attribute__((weak));
extern "C" void zeromoe_ggml_sched_set_ring_copies(int) __attribute__((weak));
extern "C" void zeromoe_ggml_sched_set_ring_copy_override(
    bool (*)(ggml_backend_t, const ggml_tensor *, ggml_tensor *, void *),
    void *) __attribute__((weak));
extern "C" void ggml_backend_sched_ring_release(void) __attribute__((weak));
#endif
#include "full_graph_boundary_probe.hpp"
#include "tensor_trace.hpp"
#include "nvtx_range.hpp"
#include <cmath>

#if defined(ZEROMOE_USE_GGML_CUDA)

using namespace qwen4exp_graph;

static bool copy_prefill_resident_plane(ggml_backend_t backend,
                                        const ggml_tensor *input,
                                        ggml_tensor *destination,
                                        void *context) {
  auto &g = *static_cast<FullGraph *>(context);
  const auto it = g.prefill_resident_planes.find(input);
  if (it == g.prefill_resident_planes.end())
    return false;
  const auto &plane = it->second;
  const auto stream = zeromoe_ggml_backend_cuda_get_stream(backend);
  const size_t stride = input->nb[2];
  auto *dst = static_cast<char *>(destination->data);
  size_t h2d_bytes = 0;
  size_t d2d_bytes = 0;
  std::vector<void *> destinations;
  std::vector<const void *> sources;
  std::vector<size_t> sizes;
  std::vector<cudaMemcpyKind> kinds;
  for (size_t begin = 0; begin < plane.row_by_expert.size();) {
    const int row = plane.row_by_expert[begin];
    size_t end = begin + 1;
    while (end < plane.row_by_expert.size() &&
           plane.row_by_expert[end] ==
               (row < 0 ? -1 : row + static_cast<int>(end - begin)))
      ++end;
    const bool resident = row >= 0;
    const char *src = resident
        ? static_cast<const char *>(plane.weights->data) + row * stride
        : static_cast<const char *>(input->data) + begin * stride;
    const size_t bytes = (end - begin) * stride;
    destinations.push_back(dst + begin * stride);
    sources.push_back(src);
    sizes.push_back(bytes);
    kinds.push_back(resident ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice);
    (resident ? d2d_bytes : h2d_bytes) += bytes;
    begin = end;
  }
  bool submitted = false;
#if CUDART_VERSION >= 13000
  // The runs have disjoint destinations and both sources survive the graph.
  // Stream ordering preserves the ring's existing producer and reuse events.
  cudaMemcpyAttributes attributes{};
  attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  size_t attribute_index = 0;
  submitted = cudaMemcpyBatchAsync(destinations.data(), sources.data(),
                                  sizes.data(), sizes.size(), &attributes,
                                  &attribute_index, 1, stream) == cudaSuccess;
#endif
  if (!submitted) {
    for (size_t i = 0; i < sizes.size(); ++i) {
      if (cudaMemcpyAsync(destinations[i], sources[i], sizes[i], kinds[i],
                          stream) != cudaSuccess)
        return false;
    }
  }
  g.prefill_resident_h2d_bytes += h2d_bytes;
  g.prefill_resident_d2d_bytes += d2d_bytes;
  return true;
}

bool qwen4exp_full_graph_decode_run(StreamingEngine &engine,
                                    float *hidden_states, int pos_base,
                                    const int *token_ids, float *logits,
                                    int vocab) {
  if (!full_graph_decode_enabled_for_engine(engine) || !hidden_states ||
      pos_base < 0 ||
      !g_graph || !g_graph->ready || !g_graph->decode_mode ||
      g_graph->engine != &engine || g_graph->S != 1 ||
      pos_base >= g_graph->kv_capacity ||
      ((logits == nullptr) != (vocab <= 0)))
    return false;
  FullGraph &g = *g_graph;
  const bool standard_qwen = engine.family_ops.family == ModelFamily::Qwen;
  if (!standard_qwen &&
      engine.hc_stream_elems() < static_cast<size_t>(g.D) * g.HC)
    return false;
  if (has_ple_layer(engine.model_file.architecture_config) &&
      (!g.ple_embedding || !token_ids))
    return false;
  // Validate the optional output before submitting the graph.  If this
  // check were left until after compute, a malformed logits destination
  // could advance device KV/GDN state and then fall back to the layered path
  // with stale host state.
  if (logits && (!g.logits || ggml_nelements(g.logits) < vocab))
    return false;
  if (g.ranged() && !g.range_last() && logits)
    return false;   // a range that ends before the head has no logits

  // Token-boundary attribution (diagnostic): host positions split the work the
  // layer-breakdown calls "gap" into input prep, pre-submit bookkeeping,
  // replay submission, the synchronize, and the two post-sync readbacks.
  const bool boundary_diag = g.decode_markers_enabled;
  const auto t_entry = std::chrono::steady_clock::now();

  const float *graph_input = standard_qwen
                                 ? hidden_states
                                 : engine.hc_stream_data();
  std::memcpy(g.input->data, graph_input,
              static_cast<size_t>(g.D) * g.HC * sizeof(float));
  auto *positions = static_cast<int32_t *>(g.positions->data);
  if (g.position_ids_per_token == 4) {
    positions[0] = pos_base;
    positions[1] = pos_base;
    positions[2] = pos_base;
    positions[3] = 0;
  } else {
    positions[0] = pos_base;
  }
  auto *mask = static_cast<ggml_fp16_t *>(g.attn_mask->data);
  const int visible = std::clamp(pos_base + 1, 0, g.kv_capacity);
  std::fill_n(mask, visible, ggml_fp32_to_fp16(0.0f));
  std::fill_n(mask + visible, g.kv_capacity - visible, ggml_fp32_to_fp16(-INFINITY));
  auto *indices = static_cast<int32_t *>(g.decode_indices->data);
  // See build_graph()'s initial decode_indices fill for why this must be
  // h * kv_capacity + pos_base, not pos_base * Hkv + h.
  for (int h = 0; h < g.Hkv; ++h)
    indices[h] = h * g.kv_capacity + pos_base;
  if (!qsa_decode_inputs(g, pos_base))
    return false;
  const auto t_prep = std::chrono::steady_clock::now();

  if (g.layer_timing_enabled) {
    std::fill(g.layer_timing_cpu_ms.begin(), g.layer_timing_cpu_ms.end(), 0.0);
    g.layer_timing_op_ms.clear();
    g.layer_timing_t0.clear();
    g.layer_timing_gap_ms_total = 0.0;
    g.layer_timing_gap_count = 0;
    g.layer_timing_have_last_ask_false = false;
  }
  if (!qwen4exp_stage_layer13_before_graph(g, pos_base)) {
    LOG_WARN("[OPTION-B-STAGE] declining graph replay because the Layer-13 "
             "staging proof could not be queued\n");
    return false;
  }
  const unsigned int lane_epoch = EarlyReadyLane::advance_epoch();
  for (auto &entry : g.early_ready) {
    entry.second->expected_pos = pos_base;
    entry.second->residency_ready = false;
    entry.second->reset_for_call(lane_epoch);
  }
  const auto t_pre = std::chrono::steady_clock::now();
  const auto start = std::chrono::steady_clock::now();
  const auto submit_start = start;
  // Device position of the replay start, for the marker-based split below.
  cudaStream_t marker_stream = nullptr;
  if (boundary_diag && g.decode_submit_event) {
    marker_stream = zeromoe_ggml_backend_cuda_get_stream(g.cuda_raw);
    if (!marker_stream ||
        cudaEventRecord(g.decode_submit_event, marker_stream) != cudaSuccess)
      marker_stream = nullptr;
  }
  {
    ZE_NVTX("dec.submit");
    if (ggml_backend_sched_graph_compute_async(g.sched, g.graph) !=
        GGML_STATUS_SUCCESS)
      return false;
  }
  const auto submit_end = std::chrono::steady_clock::now();
  if (g.stage_enabled && g.stage_compute_end_event) {
    cudaStream_t graph_stream =
        zeromoe_ggml_backend_cuda_get_stream(g.cuda_raw);
    if (!graph_stream ||
        cudaEventRecord(g.stage_compute_end_event, graph_stream) !=
            cudaSuccess)
      return false;
  }
  {
    ZE_NVTX("dec.sync");
    ggml_backend_sched_synchronize(g.sched);
  }
  const auto sync_end = std::chrono::steady_clock::now();
  // Device-side positions from the token-boundary markers (see
  // Qwen4ExpMarkerContext): the span the device was actually busy between the
  // replay launch and the LM-head input, and the LM head itself. The rest of
  // the host-measured synchronize is then drain/API overhead, not compute.
  float dev_submit_to_lm_ms = -1.0f;
  float dev_lm_head_ms = -1.0f;
  float dev_graph_end_ms = -1.0f;
  if (marker_stream && g.decode_sync_event) {
    cudaEvent_t lm_event = nullptr, logits_event = nullptr, end_event = nullptr;
    for (const auto &marker : g.decode_markers) {
      if (marker->slot == 0) lm_event = marker->event;
      if (marker->slot == 1) logits_event = marker->event;
      if (marker->slot == 2) end_event = marker->event;
    }
    if (lm_event && logits_event) {
      if (cudaEventElapsedTime(&dev_submit_to_lm_ms, g.decode_submit_event,
                               lm_event) != cudaSuccess)
        dev_submit_to_lm_ms = -1.0f;
      if (cudaEventElapsedTime(&dev_lm_head_ms, lm_event, logits_event) !=
          cudaSuccess)
        dev_lm_head_ms = -1.0f;
    }
    if (end_event &&
        cudaEventElapsedTime(&dev_graph_end_ms, g.decode_submit_event,
                             end_event) != cudaSuccess)
      dev_graph_end_ms = -1.0f;
  }
  // Profiler-free split of the decode forward: submit (host) against sync
  // (device drain). Logged as medians every 32 tokens.
  {
    static std::vector<double> submit_samples, sync_samples;
    const auto to_ms = [](const auto &a, const auto &b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (submit_samples.size() < 4096) {
      submit_samples.push_back(to_ms(submit_start, submit_end));
      sync_samples.push_back(to_ms(submit_end, sync_end));
    }
    if (submit_samples.size() % 32 == 0 && !submit_samples.empty()) {
      auto med = [](std::vector<double> v) {
        const size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        return v[mid];
      };
      LOG_INFO("[QWEN4EXP-DECODE-TIME] n=%zu submit_med=%.2fms sync_med=%.2fms\n",
               submit_samples.size(), med(submit_samples), med(sync_samples));
    }
  }
  qwen_probe_dump(g);
  if (!dump_full_graph_boundary_taps(g)) {
    LOG_ERROR("[GGML-QWEN-FULL] boundary probe dump failed after decode\n");
    return false;
  }
  for (const auto &entry : g.early_ready) {
    if (entry.second->stage_source)
      entry.second->stage_source->token_complete(entry.second->calls);
    if (entry.second->stage_target) {
      auto &early = *entry.second;
      early.stage_target->verify(early.input, early.weights, early.ids, early.stage_ids);
    }
  }
  if (!g.early_ready.empty() &&
      Logger::instance().would_log(LogLevel::DEBUG)) {
    std::ostringstream route_records;
    if (!g.early_ready_route_masks_logged) {
      for (int layer = 0; layer < g.n_layers; ++layer) {
        const auto entry = g.early_ready.find(layer);
        if (entry == g.early_ready.end()) continue;
        const auto &mask = entry->second->cold_mask;
        route_records << "[EARLY-READY-ROUTE] {\"kind\":\"layer\",\"layer\":"
                      << layer << ",\"expert_bytes\":"
                      << entry->second->expert_bytes << ",\"cold_mask\":[";
        for (size_t e = 0; e < mask.size(); ++e)
          route_records << (e ? "," : "") << int(mask[e]);
        route_records << "]}\n";
      }
      g.early_ready_route_masks_logged = true;
    }
    for (int layer = 0; layer < g.n_layers; ++layer) {
      const auto entry = g.early_ready.find(layer);
      if (entry == g.early_ready.end()) continue;
      const auto &early = *entry->second;
      route_records << "[EARLY-READY-ROUTE] {\"position\":" << pos_base
                    << ",\"layer\":" << layer << ",\"ids\":[";
      for (int k = 0; k < early.k; ++k)
        route_records << (k ? "," : "") << early.ids[k];
      route_records << "],\"cold\":[";
      for (int k = 0; k < early.k; ++k)
        route_records << (k ? "," : "")
                      << int(early.cold_mask[early.ids[k]]);
      route_records << "],\"epoch\":" << early.calls << ",\"stage_ids\":[";
      if (early.stage_target)
        for (int k = 0; k < early.k; ++k)
          route_records << (k ? "," : "") << early.stage_ids[k];
      route_records << "],\"prediction_layer\":" << early.prediction_layer
                    << ",\"prediction\":[";
      if (early.prediction) {
        std::vector<int32_t> ids(early.k);
        ggml_backend_tensor_get(early.prediction, ids.data(), 0,
                                ids.size() * sizeof(int32_t));
        for (int k = 0; k < early.k; ++k)
          route_records << (k ? "," : "") << ids[k];
      }
      route_records << "]}\n";
    }
    const std::string records = route_records.str();
    if (!records.empty()) LOG_DEBUG("%s", records.c_str());
  }
  for (const auto &entry : g.early_ready) {
    const auto &early = *entry.second;
    if (!early.completed) {
      size_t cold_experts = 0;
      for (uint8_t cold : early.cold_mask)
        cold_experts += cold != 0;
      LOG_ERROR("[QWEN4EXP-EARLY-READY] scheduler did not complete lane "
                "layer=%d calls=%llu early_calls=%llu cold_experts=%zu "
                "all_hot_skips=%llu residency_ready=%d pos=%d\n",
                entry.first, static_cast<unsigned long long>(early.calls),
                static_cast<unsigned long long>(early.early_calls),
                cold_experts,
                static_cast<unsigned long long>(early.all_hot_skips),
                early.residency_ready ? 1 : 0, early.expected_pos);
      return false;
    }
    if (early.calls % 32 == 0)
      LOG_INFO("[OPTION-B-EARLY-READY] calls=%llu early=%llu gpu_pending=%llu wait=%.2fus cpu=%.2fus layer=%d all_hot=%llu skipped=%llu uploads=%llu staged=%llu gated=%u "
               "med_wait=%.2fus med_cpu=%.2fus med_gap=%.2fus gap_max=%.2fus\n",
               (unsigned long long)early.calls,
               (unsigned long long)early.early_calls,
               (unsigned long long)early.gpu_pending,
               double(early.wait_us) / early.calls,
               double(early.compute_us) / early.calls, entry.first,
               (unsigned long long)early.all_hot_visits,
               (unsigned long long)early.all_hot_skips,
               (unsigned long long)early.output_uploads,
               (unsigned long long)early.staged_routes, early.gate_token,
               double(early.median_wait_us()),
               double(early.median_cpu_us()),
               double(early.median_gap_us()),
               double(early.gap_max_us));
    if (early.calls % 32 == 0 && early.stage_target) {
      const auto &pool = *early.stage_target;
      const auto pt = pool.timing();
      const auto wt = pool.service
                          ? pool.service->stats()
                          : Qwen4ExpStageWorkService::Stats{};
      LOG_INFO("[OPTION-B-STAGE-PREDICT] layer=%d requested=%llu dropped=%llu "
               "predicted=%llu uploaded=%llu late=%llu verified=%llu max_delta=%.9g "
               "expected_max=%.9g actual_max=%.9g dma_avg=%.3fms "
               "worker_queue_avg=%.3fms worker_run_avg=%.3fms\n", entry.first,
               (unsigned long long)pool.requests.load(),
               (unsigned long long)pool.dropped.load(),
               (unsigned long long)pool.predicted.load(),
               (unsigned long long)pool.uploaded.load(),
               (unsigned long long)pool.late.load(),
               (unsigned long long)pool.verified, pool.verify_max_delta,
               pool.verify_expected_max_abs, pool.verify_actual_max_abs,
               pt.dma_completed ? pt.dma_ms_total / pt.dma_completed : 0.0,
               wt.completed ? wt.queue_ms_total / wt.completed : 0.0,
               wt.completed ? wt.run_ms_total / wt.completed : 0.0);
    }
  }
  // Per-token attribution from the per-layer medians: pre-fork wait, cold lane
  // CPU, and the host gap (merge + next submission + the token boundary).
  // These are plain host timestamps, so they are not distorted by nsys.
  {
    double sum_wait = 0.0, sum_cpu = 0.0, sum_gap = 0.0;
    int layers = 0;
    for (const auto &entry : g.early_ready) {
      const auto &early = *entry.second;
      if (early.calls == 0) continue;
      sum_wait += double(early.median_wait_us());
      sum_cpu += double(early.median_cpu_us());
      sum_gap += double(early.median_gap_us());
      ++layers;
    }
    if (layers > 0)
      LOG_INFO("[QWEN4EXP-LAYER-BREAKDOWN] layers=%d per_token wait=%.2fms cpu=%.2fms gap=%.2fms total=%.2fms\n",
               layers, sum_wait / 1000.0, sum_cpu / 1000.0, sum_gap / 1000.0,
               (sum_wait + sum_cpu + sum_gap) / 1000.0);
  }
  double host_node_callback_span_ms = 0.0;
  double host_node_callback_total_ms = 0.0;
  double host_node_callback_guard_wait_ms = 0.0;
  double host_node_callback_body_ms = 0.0;
  if (!g.host_node_contexts.empty()) {
    float d2h_ms = 0.0f;
    float h2d_ms = 0.0f;
    double cpu_ms = 0.0;
    bool all_ok = true;
    for (const auto &host_node : g.host_node_contexts) {
      if (!host_node)
        continue;
      float node_d2h = 0.0f;
      float node_h2d = 0.0f;
      float node_callback_span = 0.0f;
      if (cudaEventElapsedTime(&node_d2h, host_node->d2h_start,
                               host_node->d2h_end) != cudaSuccess ||
          cudaEventElapsedTime(&node_h2d, host_node->h2d_start,
                               host_node->h2d_end) != cudaSuccess) {
        LOG_WARN("[QWEN4EXP-HOST-NODE] event timing unavailable at pos=%d\n",
                 pos_base);
      } else {
        d2h_ms += node_d2h;
        h2d_ms += node_h2d;
      }
      if (cudaEventElapsedTime(&node_callback_span, host_node->d2h_end,
                               host_node->h2d_start) == cudaSuccess)
        host_node_callback_span_ms += node_callback_span;
      cpu_ms += host_node->last_cpu_ms.load(std::memory_order_acquire);
      host_node_callback_total_ms +=
          host_node->last_callback_total_ms.load(std::memory_order_acquire);
      host_node_callback_guard_wait_ms +=
          host_node->last_callback_guard_wait_ms.load(
              std::memory_order_acquire);
      host_node_callback_body_ms +=
          host_node->last_callback_body_ms.load(std::memory_order_acquire);
      all_ok = all_ok && host_node->last_ok.load(std::memory_order_acquire);
      if (host_node->transport_diag && host_node->host_output_gpu_check) {
        const size_t n = host_node->output_bytes / sizeof(float);
        const uint64_t cpu_hash =
            host_node->last_cpu_hash.load(std::memory_order_acquire);
        const uint64_t gpu_hash =
            qwen4exp_fnv64(host_node->host_output_gpu_check,
                           host_node->output_bytes);
        host_node->last_gpu_hash.store(gpu_hash, std::memory_order_release);
        float max_abs_delta = 0.0f;
        double sum_delta = 0.0;
        for (size_t i = 0; i < n; ++i) {
          max_abs_delta = std::max(
              max_abs_delta,
              std::abs(host_node->host_output[i] -
                        host_node->host_output_gpu_check[i]));
          sum_delta += static_cast<double>(host_node->host_output_gpu_check[i]) -
                       static_cast<double>(host_node->host_output[i]);
        }
        LOG_INFO("[QWEN4EXP-HOST-NODE-DIAG] layer=%d "
                 "cpu_pre_h2d_fnv64=0x%016llx "
                 "gpu_post_h2d_fnv64=0x%016llx hash_match=%d "
                 "max_abs_delta=%.9g sum_delta=%.9g bytes=%zu\n",
                 host_node->layer_index,
                 static_cast<unsigned long long>(cpu_hash),
                 static_cast<unsigned long long>(gpu_hash),
                 host_node->last_cpu_hash_valid.load(
                         std::memory_order_acquire) &&
                         cpu_hash == gpu_hash
                     ? 1
                     : 0,
                 max_abs_delta, sum_delta, host_node->output_bytes);
      }
    }
    const double scheduler_gate_wait_ms =
        qwen4exp_host_node_gate_wait_ms_since_last();
    const double ordinary_cpu_wait_ms =
        qwen4exp_host_node_ordinary_cpu_wait_ms_since_last();
    const double cpu_split_enter_wait_ms =
        qwen4exp_cpu_split_enter_wait_ms_since_last();
    LOG_INFO("[QWEN4EXP-HOST-NODE-TIME] pos=%d nodes=%zu D2H=%.3fms "
             "CPU=%.3fms H2D=%.3fms callback_total=%.3fms "
             "callback_span=%.3fms callback_guard_wait=%.3fms "
             "callback_body=%.3fms "
             "scheduler_gate_wait=%.3fms ordinary_cpu_wait=%.3fms "
             "cpu_split_enter_wait=%.3fms "
             "callback_ok=%d\n",
             pos_base, g.host_node_contexts.size(), d2h_ms, cpu_ms, h2d_ms,
             host_node_callback_total_ms, host_node_callback_span_ms,
             host_node_callback_guard_wait_ms, host_node_callback_body_ms,
             scheduler_gate_wait_ms,
             ordinary_cpu_wait_ms, cpu_split_enter_wait_ms, all_ok ? 1 : 0);
    if (!all_ok)
      return false;
  }
  // GPU-staging D2H/gather/H2D breakdown -- the events were already created
  // and recorded at enqueue time (qwen4exp_cuda_gpu_stage_node_enqueue) but
  // never queried anywhere; add that here, mirroring the host-node ledger
  // immediately above, so a real per-op breakdown exists instead of only
  // the callback body's own wall-clock (available at DEBUG verbosity).
  if (!g.gpu_stage_contexts.empty()) {
    float d2h_ms = 0.0f;
    float h2d_ms = 0.0f;
    float callback_span_ms = 0.0f;
    double callback_body_ms = 0.0;
    bool all_ok = true;
    for (const auto &stage_ctx : g.gpu_stage_contexts) {
      if (!stage_ctx)
        continue;
      float node_d2h = 0.0f;
      float node_h2d = 0.0f;
      float node_callback_span = 0.0f;
      // NOTE: cudaEventElapsedTime reliably fails with cudaErrorInvalidValue
      // here on every REPLAY token (never on the first/capture token, and
      // forcing cudaEventSynchronize first does not help) -- a real CUDA
      // Graphs limitation, not a race: events recorded as NODES inside a
      // captured graph are not reliably re-queryable for elapsed time
      // across multiple cudaGraphLaunch replays via this API. D2H/H2D stay
      // unmeasured; callback_body (host-side chrono, not CUDA-event-based)
      // is unaffected and remains the reliable number.
      const cudaError_t err_d2h = cudaEventElapsedTime(
          &node_d2h, stage_ctx->d2h_start, stage_ctx->d2h_end);
      const cudaError_t err_h2d = cudaEventElapsedTime(
          &node_h2d, stage_ctx->h2d_start, stage_ctx->h2d_end);
      if (err_d2h != cudaSuccess || err_h2d != cudaSuccess) {
        LOG_WARN("[QWEN4EXP-GPU-STAGE] event timing unavailable at pos=%d "
                 "d2h_err=%s h2d_err=%s\n",
                 pos_base, cudaGetErrorString(err_d2h),
                 cudaGetErrorString(err_h2d));
      } else {
        d2h_ms += node_d2h;
        h2d_ms += node_h2d;
      }
      if (cudaEventElapsedTime(&node_callback_span, stage_ctx->d2h_end,
                               stage_ctx->h2d_start) == cudaSuccess)
        callback_span_ms += node_callback_span;
      callback_body_ms +=
          stage_ctx->last_callback_ms.load(std::memory_order_acquire);
      all_ok = all_ok && stage_ctx->last_ok.load(std::memory_order_acquire);
    }
    LOG_DEBUG("[QWEN4EXP-GPU-STAGE-TIME] pos=%d layers=%zu D2H=%.3fms "
             "callback_span=%.3fms callback_body=%.3fms H2D=%.3fms "
             "total=%.3fms ok=%d\n",
             pos_base, g.gpu_stage_contexts.size(), d2h_ms, callback_span_ms,
             callback_body_ms, h2d_ms, d2h_ms + callback_span_ms + h2d_ms,
             all_ok ? 1 : 0);
  }
  if (g.stage_enabled && !g.stage_slots.empty()) {
    float h2d_ms = 0.0f, wait_ms = 0.0f, d2d_ms = 0.0f, compute_ms = 0.0f;
    cudaSetDevice(g.device);
    const ExpertLocation *first_slot = g.stage_slots.front();
    const ExpertLocation *last_slot = g.stage_slots.back();
    cudaEventElapsedTime(&h2d_ms, first_slot->upload_start_event,
                         last_slot->upload_event);
    // This brackets the actual device-side stream fence.  The previous
    // single-slot probe measured upload completion -> wait completion, which
    // excluded the stall when the compute stream arrived before the DMA.
    cudaEventElapsedTime(&wait_ms, g.stage_wait_start_event,
                         g.stage_wait_done_event);
    cudaEventElapsedTime(&d2d_ms, g.stage_d2d_start_event,
                         g.stage_d2d_end_event);
    cudaEventElapsedTime(&compute_ms, g.stage_compute_start_event,
                         g.stage_compute_end_event);
    LOG_INFO("[OPTION-B-STAGE-TIME] pos=%d layer=%d staged=%zu H2D=%.3fms "
             "wait=%.3fms D2D=%.3fms graph_cuda=%.3fms\n",
             pos_base, g.stage_layer, g.stage_slots.size(), h2d_ms, wait_ms,
             d2d_ms, compute_ms);
    for (ExpertLocation *slot : g.stage_slots)
      g.engine->gpu->topology.complete_active_layer_upload_after_compute(slot);
    g.stage_slots.clear();
    g.stage_slot = nullptr;
  }
  // Standard Qwen's full decode graph also computes and returns next-token
  // logits. The host hidden row is not consumed by the next step (the next
  // token embedding replaces it), and reading it back adds a synchronous
  // device-to-host transfer every token. Preserve it for graph modes whose
  // host path consumes hidden states, speculative decoding, or diagnostics.
  if (g.ranged() && !g.range_last()) {
    // A pipeline node that stops before the head: its output streams are the next node's input. They go back into
    // hc_stream_buf, the same buffer a node reads its input from, and nothing else is produced.
    ggml_backend_tensor_get(g.final_streams, engine.hc_stream_data(), 0,
                            static_cast<size_t>(g.D) * g.HC * sizeof(float));
    g.decode_last_pos = pos_base;
    g.decode_host_state_dirty = false;
    // The PLE n-gram window advances once per decoded token on whichever node owns the PLE layer (the early return
    // must not skip it, or the next step hashes a stale window).
    if (has_ple_layer(engine.model_file.architecture_config)) {
      auto &hist = engine.qwen4exp_ple_tok_hist;
      hist.push_back(token_ids[0]);
      const int keep = std::max(
          0, engine.model_file.architecture_config.ple_ngram_size - 1);
      if (static_cast<int>(hist.size()) > keep)
        hist.erase(hist.begin(), hist.end() - keep);
      engine.qwen4exp_ple_next_pos = pos_base + 1;
    }
    return true;
  }
  const bool need_host_hidden =
      !standard_qwen || !logits || engine.mtp_enabled ||
      trace_gate("HIDDEN") ||
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP");
  const auto t_hidden_start = std::chrono::steady_clock::now();
  if (need_host_hidden)
    ggml_backend_tensor_get(g.output, hidden_states, 0,
                            static_cast<size_t>(g.D) * sizeof(float));
  const auto t_after_hidden = std::chrono::steady_clock::now();
  if (g.stage_enabled) {
    double l1 = 0.0;
    bool finite = true;
    for (int i = 0; i < g.D; ++i) {
      finite = finite && std::isfinite(hidden_states[i]);
      l1 += std::abs(static_cast<double>(hidden_states[i]));
    }
    LOG_INFO("[OPTION-B-STAGE-VERIFY] pos=%d output_finite=%d output_l1=%.6e\n",
             pos_base, finite ? 1 : 0, l1);
    if (!finite)
      return false;
  }
  const auto t_logits_start = std::chrono::steady_clock::now();
  if (logits) {
    ggml_backend_tensor_get(g.logits, logits, 0,
                            static_cast<size_t>(vocab) * sizeof(float));
  }
  const auto t_after_logits = std::chrono::steady_clock::now();
  if (engine.qwen4exp_wide_export && !standard_qwen) {
    const size_t wide_n = static_cast<size_t>(g.D) * g.HC;
    if (!g.final_streams || !ggml_is_contiguous(g.final_streams) ||
        static_cast<size_t>(ggml_nelements(g.final_streams)) != wide_n) {
      LOG_ERROR("[QWEN-MTP-EXPORT] decode graph has no contiguous wide "
                "residual of %zu floats\n", wide_n);
      return false;
    }
    engine.qwen4exp_wide_out.resize(wide_n);
    ggml_backend_tensor_get(g.final_streams, engine.qwen4exp_wide_out.data(), 0,
                            wide_n * sizeof(float));
  }
  qsa_decode_done(g, pos_base);
  g.decode_last_pos = pos_base;
  g.decode_host_state_dirty = prefill_state_handoff_enabled();

  // The PLE hash window is host metadata, not numerical recurrent state. Keep
  // it current so a later graph disable/capacity growth can seed the layered
  // path without changing the token-context semantics.
  if (has_ple_layer(engine.model_file.architecture_config)) {
    auto &hist = engine.qwen4exp_ple_tok_hist;
    hist.push_back(token_ids[0]);
    const int keep = std::max(
        0, engine.model_file.architecture_config.ple_ngram_size - 1);
    if (static_cast<int>(hist.size()) > keep)
      hist.erase(hist.begin(), hist.end() - keep);
    engine.qwen4exp_ple_next_pos = pos_base + 1;
  }
  const auto t_before_promo = std::chrono::steady_clock::now();
  qwen4exp_promotion_step(g, 1);
  const auto t_after_promo = std::chrono::steady_clock::now();
  engine.qwen4exp_full_graph_output_ready = true;
  engine.qwen4exp_full_graph_logits_ready = logits != nullptr;
  const double ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start)
                         .count();
  // Avoid a synchronous log for every generated token during normal
  // inference; DEBUG layer timing retains this total.
  if (env_layer_timing_enabled()) {
    LOG_DEBUG("[GGML-QWEN-FULL-DECODE-TIME] pos=%d total=%.3f ms\n", pos_base,
             ms);
  }
  // Per-layer/per-op CPU timing follows DEBUG verbosity and is emitted every
  // 10 tokens (not every token) to avoid log spam; see
  // memory: full-graph-per-layer-timing-instrumentation-plan.md for why
  // this exists and what it answers that nsys/DEBUG counters cannot.
  if (g.layer_timing_enabled &&
      ++g.layer_timing_tokens_since_emit >= 10) {
    g.layer_timing_tokens_since_emit = 0;
    double total_cpu_ms = 0.0;
    std::string per_layer;
    for (size_t l = 0; l < g.layer_timing_cpu_ms.size(); ++l) {
      const double lms = g.layer_timing_cpu_ms[l];
      total_cpu_ms += lms;
      if (lms > 0.01) {
        per_layer += " L" + std::to_string(l) + "=" +
                    std::to_string(static_cast<int>(lms * 100) / 100.0);
      }
    }
    LOG_DEBUG("[GGML-QWEN-FULL-LAYER-TIMING] pos=%d cpu_total=%.3fms "
             "gap_total=%.3fms (n=%ld gaps, dispatch/barrier/scheduling "
             "overhead BETWEEN CPU nodes, invisible to any op-bracket "
             "timing)%s\n",
             pos_base, total_cpu_ms, g.layer_timing_gap_ms_total,
             g.layer_timing_gap_count, per_layer.c_str());
    for (const auto &[stem, oms] : g.layer_timing_op_ms) {
      LOG_DEBUG("[GGML-QWEN-FULL-LAYER-TIMING]   op=%s cpu=%.3fms\n",
               stem.c_str(), oms);
    }
  }
  // Token-boundary attribution (diagnostic, env-gated): hosts positions on the
  // left, device marker spans on the right. "prep" is the per-token input/mask/
  // index setup, "pre" the Layer-13 staging proof plus early-ready reset,
  // "submit" the replay submission, "sync" the scheduler synchronize, and the
  // two D2H readbacks after it. "tail" is the remaining bookkeeping.
  if (boundary_diag) {
    // Per-layer chronology from the 100+4*l markers, sampled once per 32 tokens
    // so the 192 cudaEventElapsedTime calls do not perturb the measurement.
    static std::vector<double> layer_attn_s, layer_hc_s, layer_moe_s,
        layer_gap_s, layer_total_s;
    static size_t layer_samples = 0;
    ++layer_samples;
    if (g.decode_markers.size() > 48 && layer_samples % 32 == 0) {
      std::vector<std::pair<int, cudaEvent_t>> seq;
      seq.reserve(g.decode_markers.size());
      for (const auto &marker : g.decode_markers)
        if (marker->slot >= 100 && marker->event)
          seq.emplace_back(marker->slot, marker->event);
      std::sort(seq.begin(), seq.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });
      double attn = 0.0, hc = 0.0, moe = 0.0, gap = 0.0, total = 0.0;
      for (size_t i = 0; i + 1 < seq.size(); ++i) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, seq[i].second, seq[i + 1].second) !=
            cudaSuccess)
          continue;
        const int phase = seq[i].first % 4;
        if (phase == 0) attn += ms;        // layer start -> post-attention
        else if (phase == 1) hc += ms;     // post-attention -> MoE fork input
        else if (phase == 2) moe += ms;    // MoE fork -> layer output
        else gap += ms;                    // layer output -> next layer start
        total += ms;
      }
      layer_attn_s.push_back(attn);
      layer_hc_s.push_back(hc);
      layer_moe_s.push_back(moe);
      layer_gap_s.push_back(gap);
      layer_total_s.push_back(total);
      auto layer_med = [](std::vector<double> v) {
        if (v.empty()) return -1.0;
        const size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        return v[mid];
      };
      LOG_INFO("[QWEN4EXP-DECODE-LAYER-BREAKDOWN] n=%zu layers=%zu "
               "attn=%.3fms hc=%.3fms moe=%.3fms layer_gap=%.3fms "
               "total=%.3fms (per token)\n",
               layer_attn_s.size(), seq.size() / 4, layer_med(layer_attn_s),
               layer_med(layer_hc_s), layer_med(layer_moe_s),
               layer_med(layer_gap_s), layer_med(layer_total_s));
    }
    static std::vector<double> prep_s, pre_s, submit_h_s, dev_to_lm_s,
        lm_head_s, sync_s, hidden_s, logits_s, promo_s, tail_s, dev_end_s;
    const auto to_ms = [](const auto &a, const auto &b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_end = std::chrono::steady_clock::now();
    if (prep_s.size() < 4096) {
      prep_s.push_back(to_ms(t_entry, t_prep));
      pre_s.push_back(to_ms(t_prep, t_pre));
      submit_h_s.push_back(to_ms(submit_start, submit_end));
      dev_to_lm_s.push_back(dev_submit_to_lm_ms);
      lm_head_s.push_back(dev_lm_head_ms);
      sync_s.push_back(to_ms(submit_end, sync_end));
      hidden_s.push_back(to_ms(t_hidden_start, t_after_hidden));
      logits_s.push_back(to_ms(t_logits_start, t_after_logits));
      promo_s.push_back(to_ms(t_before_promo, t_after_promo));
      tail_s.push_back(to_ms(t_after_promo, t_end));
      dev_end_s.push_back(dev_graph_end_ms);
    }
    if (prep_s.size() % 32 == 0 && !prep_s.empty()) {
      auto med = [](std::vector<double> v) {
        if (v.empty())
          return -1.0;
        const size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        return v[mid];
      };
      LOG_INFO("[QWEN4EXP-TOKEN-BOUNDARY] n=%zu prep=%.3fms pre=%.3fms "
               "submit_host=%.3fms sync=%.3fms hidden_d2h=%.3fms "
               "logits_d2h=%.3fms promo=%.3fms tail=%.3fms "
               "dev_submit_to_lm=%.3fms dev_lm_head=%.3fms "
               "dev_graph_end=%.3fms drain_minus_lm=%.3fms\n",
               prep_s.size(), med(prep_s), med(pre_s), med(submit_h_s),
               med(sync_s), med(hidden_s), med(logits_s), med(promo_s),
               med(tail_s), med(dev_to_lm_s), med(lm_head_s), med(dev_end_s),
               med(sync_s) - med(lm_head_s));
    }
  }
  return true;
}

bool qwen4exp_full_graph_run(StreamingEngine &engine, float *hidden_states,
                             int S, int pos_base, const int *token_ids) {
  // Prefill-only while recurrent and dense KV state writeback is validated.
  if (!full_graph_enabled_for_engine(engine) || !hidden_states || S <= 1 ||
      pos_base < 0 || !g_graph ||
      !g_graph->ready || g_graph->engine != &engine || g_graph->S != S ||
      g_graph->pos_base != pos_base || g_graph->decode_mode)
    return false;
  FullGraph &g = *g_graph;
  const bool standard_qwen = engine.family_ops.family == ModelFamily::Qwen;
  const auto reset_host_recurrent_state = [&]() {
    for (auto &history : engine.qwen4exp_conv_history)
      std::fill(history.begin(), history.end(), 0.0f);
    for (auto &state : engine.qwen4exp_recur_state)
      std::fill(state.begin(), state.end(), 0.0f);
  };
  auto fail = [&](const char *why) {
    if (g.prefill_device_state_inputs)
      reset_host_recurrent_state();
    LOG_WARN("[GGML-QWEN-FULL] execution declined: %s\n", why);
    return false;
  };
  if (engine.qwen4exp_full_graph_logits_target && g.logits &&
      engine.qwen4exp_full_graph_logits_target_size < g.logits->ne[0]) {
    LOG_ERROR("[GGML-QWEN-FULL] prefill logits shape mismatch: target=%d "
              "graph=[%lld,%lld] model_vocab=%d\n",
              engine.qwen4exp_full_graph_logits_target_size,
              static_cast<long long>(g.logits->ne[0]),
              static_cast<long long>(g.logits->ne[1]),
              engine.model_file.architecture_config.vocab);
    return fail("prefill last-token logits destination too small");
  }
  LOG_INFO(
      "[GGML-QWEN-FULL] execute candidate S=%d gdn=%zu kv=%zu ple_layer=%d\n",
      S, g.gdn_layers.size(), g.kv_layers.size(), g.ple_layer);

  // A fresh position-zero graph starts a new recurrent/KV stream.  This is
  // the same reset boundary used by the established Qwen attention path.
  // A later batch of a chunked prompt continues the recurrent state, the dense KV rows and the PLE window.
  if (pos_base == 0) {
    if (!g.prefill_device_state_inputs)
      reset_host_recurrent_state();
    std::fill(engine.qwen4exp_ple_tok_hist.begin(),
              engine.qwen4exp_ple_tok_hist.end(),
              static_cast<int32_t>(
                  engine.model_file.architecture_config.ple_eos_token_id));
    engine.qwen4exp_ple_next_pos = 0;
  }
  for (const auto &pk : g.prev_kv_inputs) {
    if (pk.layer < 0 || pk.layer >= static_cast<int>(engine.Kc.size()) || !engine.Kc[pk.layer] ||
        !engine.Vc[pk.layer])
      return fail("dense KV cache of the earlier batches is not allocated");
    const size_t n = static_cast<size_t>(pos_base) * g.Hkv * g.hd * sizeof(float);
    std::memcpy(pk.k, engine.Kc[pk.layer], n);
    std::memcpy(pk.v, engine.Vc[pk.layer], n);
  }

  if (!prefill_state_carry_load(g, pos_base))
    return fail("recurrent state of the earlier chunks is not available");
  if (!qsa_prefill_inputs(g, pos_base))
    return fail("sparse-attention keys of the earlier chunks are not available");
  for (size_t i = 0; i < g.gdn_layers.size(); ++i) {
    const int l = g.gdn_layers[i];
    if (!g.prefill_device_state_inputs &&
        (i >= g.gdn_state_inputs.size() || i >= g.gdn_hist_inputs.size()))
      return fail("GDN input bookkeeping mismatch");
    const size_t state_n = static_cast<size_t>(g.gdn_hd) * g.gdn_hd * g.Hv_gdn;
    const size_t hist_n = static_cast<size_t>(g.d_conv - 1) * g.conv_dim;
    if (l < 0 || l >= static_cast<int>(engine.qwen4exp_recur_state.size()) ||
        l >= static_cast<int>(engine.qwen4exp_conv_history.size()) ||
        engine.qwen4exp_recur_state[l].size() != state_n ||
        engine.qwen4exp_conv_history[l].size() != hist_n)
      return fail("GDN state/history size mismatch");
    if (!g.prefill_device_state_inputs) {
      // The host state is in the legacy layout; the scan op takes the native (transposed) one. A first batch starts from
      // zeros, where the layout does not matter; a later batch of a chunked prompt needs the transposition.
      gdn_state_transpose_host(g.gdn_state_inputs[i], engine.qwen4exp_recur_state[l].data(), g.gdn_hd, g.Hv_gdn);
      std::memcpy(g.gdn_hist_inputs[i], engine.qwen4exp_conv_history[l].data(),
                  hist_n * sizeof(float));
    }
  }
  if (g.ple_layer >= 0 && g.ple_hist_input) {
    const auto &c = engine.model_file.architecture_config;
    // The engine keeps PLE history in the conv layout [HC*D, hist].  The
    // PLE embedding uses [n_heads, embd_per_layer], but those are not the
    // storage dimensions of the causal-convolution state.
    const size_t hist_n = static_cast<size_t>(c.ple_conv_kernel - 1) *
                          c.ple_ngram_size * g.HC * g.D;
    if (g.ple_layer >=
            static_cast<int>(engine.qwen4exp_ple_conv_history.size()) ||
        engine.qwen4exp_ple_conv_history[g.ple_layer].size() != hist_n)
      return fail("PLE history size mismatch");
    std::memcpy(g.ple_hist_input,
                engine.qwen4exp_ple_conv_history[g.ple_layer].data(),
                hist_n * sizeof(float));
  } else if (has_ple_layer(engine.model_file.architecture_config)) {
    return fail("PLE graph input is missing");
  }
  const float *prefill_input =
      standard_qwen ? hidden_states : engine.hc_stream_data();
  if (g.host_inputs.empty() ||
      (!standard_qwen &&
       engine.hc_stream_elems() < static_cast<size_t>(g.D) * g.HC * S))
    return fail(standard_qwen ? "standard Qwen prefill input is missing"
                              : "expanded HC input is missing or too small");
  // The graph input may already alias this buffer (build_graph binds the
  // aligned HC stream directly); only copy for a distinct staging buffer.
  if (g.host_inputs[0] != static_cast<const void *>(prefill_input))
    std::memcpy(g.host_inputs[0], prefill_input,
                static_cast<size_t>(g.D) * g.HC * S * sizeof(float));

  // Real-hardware incident (2026-09-09, GLM5NEXT side): a 480-token prompt
  // crashed the whole machine (hard reboot required, no surviving kernel/
  // OOM log -- this box has no persistent journald storage) with the last
  // surviving application-log line printed just before this exact kind of
  // compute call. Every OTHER host allocation on this path (arena prep,
  // expert source, graph context) goes through MemoryGuard::try_reserve_
  // host_bytes first; this compute call did not. Re-check REAL, fresh
  // MemAvailable (not the background watchdog's own possibly-500ms-stale
  // allocation_blocked() flag) immediately before committing to it -- a
  // large gap can open between prepare()'s own admission checks and this
  // moment (preload alone can take minutes). Not a confirmed fix for
  // whatever the real mechanism was (no kernel evidence survived to
  // confirm it), just a cheap, additional, defense-in-depth backstop,
  // applied identically to qwen4exp's own graph for the same reason.
  {
    const long avail_mb = MemoryGuard::read_available_mb();
    constexpr long kMinComputeHeadroomMb =
        10240; // 10 GiB, per explicit user instruction after the 2026-09-09
               // crash
    if (avail_mb >= 0 && avail_mb < kMinComputeHeadroomMb) {
      LOG_ERROR("[GGML-QWEN-FULL] refusing graph compute: MemAvailable=%ld MiB "
                "< %ld MiB safety floor -- falling back to the legacy path\n",
                avail_mb, kMinComputeHeadroomMb);
      return fail("host memory safety floor");
    }
  }

#if defined(__GNUC__) && !defined(_WIN32)
  // Prefill host expert copies go through the scheduler's device ring (patch
  // host-node/0004; bit-exact). The ring rewrites the prefill graph's copies on
  // every execution, so that graph is not captured; a one-shot prefill graph
  // gains nothing from capture anyway. Decode stays captured.
  if (zeromoe_ggml_sched_set_ring_copies)
    zeromoe_ggml_sched_set_ring_copies(1);
  if (zeromoe_ggml_cuda_set_graphs_disabled)
    zeromoe_ggml_cuda_set_graphs_disabled(g.decode_mode ? 0 : 1);
  if (!g.prefill_resident_planes.empty()) {
    if (!zeromoe_ggml_sched_set_ring_copy_override)
      return fail("patched scheduler resident ring hook unavailable");
    g.prefill_resident_h2d_bytes = 0;
    g.prefill_resident_d2d_bytes = 0;
    zeromoe_ggml_sched_set_ring_copy_override(copy_prefill_resident_plane, &g);
  }
#endif
  const auto t_compute_start = std::chrono::steady_clock::now();
  ggml_status st = ggml_backend_sched_graph_compute_async(g.sched, g.graph);
#if defined(__GNUC__) && !defined(_WIN32)
  if (!g.prefill_resident_planes.empty())
    zeromoe_ggml_sched_set_ring_copy_override(nullptr, nullptr);
#endif
  const auto t_submit_end = std::chrono::steady_clock::now();
  if (st != GGML_STATUS_SUCCESS) {
    LOG_ERROR("[GGML-QWEN-FULL] graph compute failed: status=%d\n", (int)st);
    return fail("scheduler compute failed");
  }
  ggml_backend_sched_synchronize(g.sched);
  if (!g.prefill_resident_planes.empty()) {
    size_t expected = 0;
    for (const auto &[input, plane] : g.prefill_resident_planes)
      expected += ggml_nbytes(plane.weights);
    if (g.prefill_resident_d2d_bytes != expected)
      return fail("resident prefill ring copied an unexpected number of bytes");
    LOG_INFO("[PREFILL-RESIDENT-RING] planes=%zu h2d_bytes=%zu d2d_bytes=%zu\n",
             g.prefill_resident_planes.size(), g.prefill_resident_h2d_bytes,
             g.prefill_resident_d2d_bytes);
  }
  if (!qsa_prefill_save(g, pos_base))
    return fail("sparse-attention key readback failed");
  if (!g.decode_mode && !prefill_state_carry_save(g, pos_base + S))
    return fail("could not keep the recurrent state for the next chunk");
  qwen_probe_dump(g);
  if (!dump_full_graph_boundary_taps(g))
    return fail("boundary probe dump failed");
  const auto t_sync_end = std::chrono::steady_clock::now();
#if defined(__GNUC__) && !defined(_WIN32)
  // Prefill-only: drop the host->device ring so the decode admission keeps its
  // full expert budget.
  if (!g.decode_mode && ggml_backend_sched_ring_release)
    ggml_backend_sched_ring_release();
#endif
  if (g.ranged() && !g.range_last()) {
    // Boundary for the next node: all S rows of streams, in hc_stream_buf (sized D*HC*S, like the input). The state
    // export below (KV, GDN, PLE history) still runs: decode needs this node's state.
    ggml_backend_tensor_get(g.final_streams, engine.hc_stream_data(), 0,
                            static_cast<size_t>(g.D) * g.HC * S * sizeof(float));
  } else {
    // The host hidden state is only consumed by paths that hand the residual
    // back to the layered executor (hc_collapse_output), by MTP, or by the
    // diagnostics. For a plain Qwen4Exp graph prefill the next token's input is
    // engine.hc_stream_buf and the prompt's logits come from the graph's own LM
    // head, so this 160 MB (D*S) readback is dead weight -- it measured 26.6 ms
    // of the prefill tail (output_get in [GGML-QWEN-FULL-TIME]).
    const bool prefill_need_host_hidden =
        standard_qwen || engine.mtp_enabled || engine.qwen4exp_wide_export ||
        trace_gate("HIDDEN") ||
        zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP");
    if (prefill_need_host_hidden)
      ggml_backend_tensor_get(g.output, hidden_states, 0,
                              static_cast<size_t>(g.D) * S * sizeof(float));
  }
  if (engine.qwen4exp_wide_export &&
      engine.family_ops.family != ModelFamily::Qwen) {
    const size_t wide_n = static_cast<size_t>(g.D) * g.HC * S;
    if (!g.final_streams || !ggml_is_contiguous(g.final_streams) ||
        static_cast<size_t>(ggml_nelements(g.final_streams)) != wide_n) {
      LOG_ERROR("[QWEN-MTP-EXPORT] prefill graph has no contiguous wide "
                "residual of %zu floats\n", wide_n);
      return false;
    }
    if (pos_base == 0) engine.qwen4exp_wide_prompt.clear();
    const size_t before = engine.qwen4exp_wide_prompt.size();
    if (before != static_cast<size_t>(pos_base) * g.D * g.HC) {
      LOG_ERROR("[QWEN-MTP-EXPORT] prefill batch at pos %d does not continue "
                "the exported rows (%zu floats held)\n", pos_base, before);
      return false;
    }
    engine.qwen4exp_wide_prompt.resize(before + wide_n);
    ggml_backend_tensor_get(g.final_streams,
                            engine.qwen4exp_wide_prompt.data() + before, 0,
                            wide_n * sizeof(float));
    if (const char *diag =
            zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_WIDE_EXPORT_DIAG");
        diag && diag[0]) {
      const auto layout = [&](const char *name, const ggml_tensor *tensor) {
        if (!tensor)
          return;
        ggml_backend_t backend =
            g.sched ? ggml_backend_sched_get_tensor_backend(
                          g.sched, const_cast<ggml_tensor *>(tensor))
                    : nullptr;
        ggml_backend_buffer_t buffer = tensor->buffer;
        if (!buffer && tensor->view_src)
          buffer = tensor->view_src->buffer;
        void *base = buffer ? ggml_backend_buffer_get_base(buffer) : nullptr;
        LOG_INFO("[QWEN4EXP-WIDE-EXPORT-LAYOUT] name=%s op=%s type=%s "
                 "backend=%s ne=[%lld,%lld,%lld,%lld] "
                 "nb=[%zu,%zu,%zu,%zu] nbytes=%zu data=%p buffer=%p "
                 "base=%p buffer_bytes=%zu\n",
                 name, ggml_op_name(tensor->op), ggml_type_name(tensor->type),
                 backend ? ggml_backend_name(backend) : "none",
                 (long long)tensor->ne[0], (long long)tensor->ne[1],
                 (long long)tensor->ne[2], (long long)tensor->ne[3],
                 tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3],
                 ggml_nbytes(tensor), tensor->data, buffer, base,
                 buffer ? ggml_backend_buffer_get_size(buffer) : 0);
      };
      layout("final_streams", g.final_streams);
      layout("output", g.output);
      const size_t width = static_cast<size_t>(g.D) * g.HC;
      size_t bad_count = 0;
      int first_bad_row = -1;
      size_t first_bad_col = 0;
      float first_bad_value = 0.0f;
      for (int row = 0; row < S; ++row) {
        const float *values = engine.qwen4exp_wide_prompt.data() + before +
                              static_cast<size_t>(row) * width;
        for (size_t col = 0; col < width; ++col) {
          if (std::isfinite(values[col]))
            continue;
          ++bad_count;
          if (first_bad_row < 0) {
            first_bad_row = row;
            first_bad_col = col;
            first_bad_value = values[col];
          }
        }
      }
      LOG_INFO("[QWEN4EXP-WIDE-EXPORT-DIAG] pos=%d rows=%d width=%zu "
               "nonfinite=%zu first_row=%d first_col=%zu value=%g\n",
               pos_base, S, width, bad_count, first_bad_row,
               first_bad_col, first_bad_value);
    }
  }
  if (g.logits && engine.qwen4exp_full_graph_logits_target) {
    // Standard Qwen builds logits for every prompt row; Qwen4Exp builds them
    // for the last row only. Read the last column that actually exists.
    const size_t last_column =
        static_cast<size_t>(std::max<int64_t>(g.logits->ne[1], 1) - 1);
    ggml_backend_tensor_get(g.logits,
                            engine.qwen4exp_full_graph_logits_target,
                            last_column * g.logits->nb[1],
                            static_cast<size_t>(g.logits->ne[0]) * sizeof(float));
    engine.qwen4exp_full_graph_logits_ready = true;
  }
  const auto t_output_end = std::chrono::steady_clock::now();


  g.prefill_host_state_deferred =
      prefill_state_handoff_enabled() &&
      qwen4exp_full_graph_decode_enabled() && !engine.prompt_cache &&
      !engine.mtp_enabled && engine.qwen4exp_gpu_stage_layers.empty() &&
      prepare_prefill_state_handoff(g);
  if (g.prefill_host_state_deferred) {
    LOG_INFO("[GGML-QWEN-FULL-STATE-HANDOFF] deferred GDN host readback; "
             "retaining %.3f GiB prefill workspace for decode\n",
             static_cast<double>(g.graph_bytes) / (1024.0 * 1024.0 * 1024.0));
  } else if (!sync_prefill_recurrent_state_to_host(g)) {
    return fail("GDN host state readback failed");
  }
  for (size_t i = 0; i < g.kv_layers.size(); ++i) {
    const int l = g.kv_layers[i];
    if (l < 0 || l >= static_cast<int>(engine.Kc.size()) ||
        l >= static_cast<int>(engine.Vc.size()) || !engine.Kc[l] ||
        !engine.Vc[l])
      return fail("dense KV cache is not allocated");
    const size_t kv_n = static_cast<size_t>(g.S) * g.Hkv * g.hd;
    const size_t row = static_cast<size_t>(g.Hkv) * g.hd;
    // Fast path: the batch's rows land contiguously in the cache, so the D2H
    // can target the cache directly. The old path allocated two kv_n-sized
    // temp vectors per layer, copied device->temp, then memcpy'd row by row
    // (15,639 tiny copies per layer, ~1.5 GB of extra host traffic per
    // prefill) -- measured as the whole 300 ms state_cache_get.
    if (pos_base >= 0 && pos_base + g.S <= engine.max_t) {
      ggml_backend_tensor_get(g.kv_k[i],
                              engine.Kc[l] + static_cast<size_t>(pos_base) * row,
                              0, kv_n * sizeof(float));
      ggml_backend_tensor_get(g.kv_v[i],
                              engine.Vc[l] + static_cast<size_t>(pos_base) * row,
                              0, kv_n * sizeof(float));
      continue;
    }
    std::vector<float> k(kv_n), v(kv_n);
    ggml_backend_tensor_get(g.kv_k[i], k.data(), 0, kv_n * sizeof(float));
    ggml_backend_tensor_get(g.kv_v[i], v.data(), 0, kv_n * sizeof(float));
    for (int s = 0; s < g.S && s + pos_base < engine.max_t; ++s) {
      std::memcpy(engine.Kc[l] + static_cast<size_t>(s + pos_base) * row,
                  k.data() + static_cast<size_t>(s) * row, row * sizeof(float));
      std::memcpy(engine.Vc[l] + static_cast<size_t>(s + pos_base) * row,
                  v.data() + static_cast<size_t>(s) * row, row * sizeof(float));
    }
  }
  if (g.ple_layer >= 0 && g.ple_hist_out) {
    const auto &c = engine.model_file.architecture_config;
    const size_t hist_n = static_cast<size_t>(c.ple_conv_kernel - 1) *
                          c.ple_ngram_size * g.HC * g.D;
    auto &dst = engine.qwen4exp_ple_conv_history[g.ple_layer];
    ggml_backend_tensor_get(g.ple_hist_out, dst.data(), 0,
                            hist_n * sizeof(float));
    // Prefill is the only place where the full S>1 PLE graph writes the
    // recurrent convolution history.  Keep a diagnostic copy of that exact
    // post-compute state so it can be compared with llama.cpp's prefill cache
    // without disturbing the state owner or adding a graph node.
    if (!g.decode_mode) {
    }
    engine.qwen4exp_ple_tok_hist.clear();
    const int keep = std::max(0, c.ple_ngram_size - 1);
    const int start = std::max(0, S - keep);
    for (int i = start; i < S; ++i)
      engine.qwen4exp_ple_tok_hist.push_back(token_ids[i]);
    engine.qwen4exp_ple_next_pos = pos_base + S;
  }
  const auto t_state_end = std::chrono::steady_clock::now();
  const auto ms = [](const auto &a, const auto &b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  LOG_INFO(
      "[GGML-QWEN-FULL-TIME] submit=%.3f ms sync=%.3f ms output_get=%.3f ms "
      "state_cache_get=%.3f ms total=%.3f ms\n",
      ms(t_compute_start, t_submit_end), ms(t_submit_end, t_sync_end),
      ms(t_sync_end, t_output_end), ms(t_output_end, t_state_end),
      ms(t_compute_start, t_state_end));
  engine.qwen4exp_full_graph_output_ready = true;
  g_qwen4exp_cont_engine = &engine;
  g_qwen4exp_cont_total = pos_base + S;
  return true;
}

#endif // ZEROMOE_USE_GGML_CUDA
