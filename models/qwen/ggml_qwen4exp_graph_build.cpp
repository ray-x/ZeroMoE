// Qwen4Exp full graph: Whole-model graph construction and prefill->decode state hand-off.
//
// Split out of the former single-file ggml_qwen4exp_graph.cpp; shared
// declarations live in ggml_qwen4exp_graph_internal.hpp.

#include <algorithm>
#include "ggml_qwen4exp_graph_internal.hpp"

#include <map>
#include <mutex>
#include "graph_settings_global.hpp"
#include "zm_hc.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)

using namespace qwen4exp_graph;

namespace qwen4exp_graph {

// Qwen3.5/Qwen3.6 MoE uses the same GDN/full-attention and routed expert
// operators as Qwen4Exp, but has the standard transformer residual layout:
// attention norm -> attention -> residual -> FFN norm -> MoE -> residual.
// Keep the operator implementation shared while making this family-specific
// block explicit; Qwen's CUDA path must not inherit Qwen4Exp's HC/PLE graph.
static ggml_tensor *build_qwen35moe_graph_layer(FullGraph &g,
                                                ggml_tensor *res,
                                                int layer) {
  if (!g.engine || !res || layer < 0 || layer >= g.n_layers)
    return nullptr;

  const bool decode = g.decode_mode;
  const auto &c = g.engine->model_file.architecture_config;
  const std::string p = "blk." + std::to_string(layer) + ".";
  auto probe = [&](const char *label, ggml_tensor *value) {
    if (!value || !g.graph ||
        !zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP"))
      return;
    const std::string name = "qwen35_" + std::string(label) + "_" +
                             std::to_string(layer);
    ggml_set_name(value, name.c_str());
    ggml_set_output(value);
    ggml_build_forward_expand(g.graph, value);
    g.gdn_probe_taps.emplace_back(layer, label, value);
  };
  ggml_tensor *attn_norm = resident_tensor(g, g.ctx, p + "attn_norm.weight");
  if (!attn_norm)
    return nullptr;
  ggml_tensor *attn_in = ggml_mul(
      g.ctx, ggml_rms_norm(g.ctx, res, c.eps), attn_norm);
  if (!attn_in)
    return nullptr;

  ggml_tensor *attn_out = nullptr;
  if (qwen35moe_is_gdn_layer(c, layer)) {
    ggml_tensor *qkv = resident_tensor(g, g.ctx, p + "attn_qkv.weight");
    ggml_tensor *gate = resident_tensor(g, g.ctx, p + "attn_gate.weight");
    ggml_tensor *alpha = resident_tensor(g, g.ctx, p + "ssm_alpha.weight");
    ggml_tensor *beta = resident_tensor(g, g.ctx, p + "ssm_beta.weight");
    ggml_tensor *dt = resident_tensor(g, g.ctx, p + "ssm_dt.bias");
    ggml_tensor *a = resident_tensor(g, g.ctx, p + "ssm_a");
    ggml_tensor *conv = resident_tensor(g, g.ctx, p + "ssm_conv1d.weight");
    ggml_tensor *norm = resident_tensor(g, g.ctx, p + "ssm_norm.weight");
    ggml_tensor *out = resident_tensor(g, g.ctx, p + "ssm_out.weight");
    if (!qkv || !gate || !alpha || !beta || !dt || !a || !conv || !norm ||
        !out)
      return nullptr;

    const int hist = g.d_conv - 1;
    ggml_tensor *hist_in = nullptr;
    ggml_tensor *state_in = nullptr;
    if (decode || g.prefill_device_state_inputs) {
      hist_in = new_device_state_tensor(
          g, GGML_TYPE_F32, {hist, g.conv_dim, 1},
          "qwen35_gdn_history", layer);
      state_in = new_device_state_tensor(
          g, GGML_TYPE_F32, {g.gdn_hd, g.gdn_hd, g.Hv_gdn, 1},
          "qwen35_gdn_state", layer);
      if (!hist_in || !state_in)
        return nullptr;
      g.gdn_hist_storage.push_back(hist_in);
      g.gdn_state_storage.push_back(state_in);
    } else {
      hist_in = host_input(
          g, g.ctx, GGML_TYPE_F32, {hist, g.conv_dim, 1},
          static_cast<size_t>(hist) * g.conv_dim * sizeof(float),
          "qwen35_prefill_gdn_history");
      state_in = host_input(
          g, g.ctx, GGML_TYPE_F32,
          {g.gdn_hd, g.gdn_hd, g.Hv_gdn, 1},
          static_cast<size_t>(g.gdn_hd) * g.gdn_hd * g.Hv_gdn * sizeof(float),
          "qwen35_prefill_gdn_state");
      if (!hist_in || !state_in)
        return nullptr;
      g.gdn_hist_inputs.push_back(static_cast<float *>(hist_in->data));
      g.gdn_state_inputs.push_back(static_cast<float *>(state_in->data));
    }

    ggml_tensor *state_out = nullptr;
    ggml_tensor *hist_out = nullptr;
    attn_out = build_gdn(g, g.ctx, attn_in, layer, qkv, gate, alpha, beta,
                         dt, a, conv, norm, out, hist_in, state_in,
                         &state_out, &hist_out);
    if (!attn_out || !state_out || !hist_out)
      return nullptr;
    if (decode) {
      const int64_t state_elements =
          static_cast<int64_t>(g.gdn_hd) * g.gdn_hd * g.Hv_gdn;
      const size_t state_row = ggml_row_size(GGML_TYPE_F32, state_elements);
      ggml_tensor *state_cache_view = ggml_view_3d(
          g.ctx, g.gdn_state_storage.back(), state_elements, 1, 1, state_row,
          state_row, 0);
      ggml_tensor *state_update =
          ggml_cpy(g.ctx, state_out, state_cache_view);
      if (!state_update)
        return nullptr;
      g.gdn_state_updates.push_back(state_update);
      // Put the state-cache CPY directly after GDN's output views. ggml-cuda
      // can then fuse the snapshot write into GATED_DELTA_NET instead of
      // materializing the 2 MiB state tensor and copying it back every token.
      ggml_build_forward_expand(g.graph, state_update);
      g.gdn_hist_updates.push_back(
          ggml_cpy(g.ctx, hist_out, g.gdn_hist_storage.back()));
    } else {
      g.gdn_state_out.push_back(state_out);
      g.gdn_hist_out.push_back(hist_out);
    }
    g.gdn_layers.push_back(layer);
  } else {
    ggml_tensor *wq = dense_weight(g, g.ctx, layer, "attn_q.weight");
    ggml_tensor *wk = dense_weight(g, g.ctx, layer, "attn_k.weight");
    ggml_tensor *wv = dense_weight(g, g.ctx, layer, "attn_v.weight");
    ggml_tensor *wqn = dense_weight(g, g.ctx, layer, "attn_q_norm.weight");
    ggml_tensor *wkn = dense_weight(g, g.ctx, layer, "attn_k_norm.weight");
    ggml_tensor *wo = dense_weight(g, g.ctx, layer, "attn_output.weight");
    if (!wq || !wk || !wv || !wqn || !wkn || !wo)
      return nullptr;
    if (decode) {
      // F16 KV: flash-attention already consumes F32 KV only after casting the
      // whole capacity to F16 every token. Storing F16 rounds each value once
      // at write time with the same F32->F16 conversion, so attention sees
      // identical inputs, while the cache halves in size and the per-token
      // full-capacity cast disappears.
      ggml_tensor *k_cache = new_device_state_tensor(
          g, qwen4exp_decode_kv_type(), {g.hd, g.kv_capacity * g.Hkv},
          "qwen35_decode_kv_k", layer);
      ggml_tensor *v_cache = new_device_state_tensor(
          g, qwen4exp_decode_kv_type(), {g.hd, g.kv_capacity * g.Hkv},
          "qwen35_decode_kv_v", layer);
      if (!k_cache || !v_cache)
        return nullptr;
      g.kv_state_k.push_back(k_cache);
      g.kv_state_v.push_back(v_cache);
      attn_out = build_full_attention_decode(
          g, g.ctx, attn_in, layer, wq, wk, wv, wqn, wkn, wo, k_cache, v_cache);
    } else {
      ggml_tensor *k_cache = nullptr;
      ggml_tensor *v_cache = nullptr;
      attn_out = build_full_attention(g, g.ctx, attn_in, layer, wq, wk, wv,
                                      wqn, wkn, wo, &k_cache, &v_cache);
      if (!k_cache || !v_cache)
        return nullptr;
      g.kv_k.push_back(k_cache);
      g.kv_v.push_back(v_cache);
    }
    if (!attn_out)
      return nullptr;
    g.kv_layers.push_back(layer);
  }
  probe("attn_output", attn_out);

  const bool probe_dump =
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP") &&
      qwen_probe_dump_enabled_for_layer(layer);
  const bool routes_dump =
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_ROUTES_DIR");
  if (probe_dump || routes_dump) {
    ggml_tensor *tap_attn = ggml_cont(g.ctx, attn_out);
    if (!tap_attn)
      return nullptr;
    ggml_set_name(tap_attn,
                  ("qwen35_attn_out_" + std::to_string(layer)).c_str());
    ggml_set_output(tap_attn);
    ggml_build_forward_expand(g.graph, tap_attn);
  }

  res = ggml_add(g.ctx, res, attn_out);
  ggml_tensor *ffn_norm =
      resident_tensor(g, g.ctx, p + "post_attention_norm.weight");
  if (!ffn_norm)
    return nullptr;
  ggml_tensor *ffn_in =
      ggml_mul(g.ctx, ggml_rms_norm(g.ctx, res, c.eps), ffn_norm);
  ggml_tensor *router = resident_tensor(g, g.ctx, p + "ffn_gate_inp.weight");
  ggml_tensor *bias = nullptr;
  if (!ffn_in || !router)
    return nullptr;

  if (zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP") ||
        zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_ROUTES_DIR")) {
    ggml_tensor *tap_x = ggml_cont(g.ctx, ffn_in);
    ggml_tensor *tap_logits = ggml_mul_mat(g.ctx, router, ffn_in);
    ggml_tensor *tap_probs = tap_logits ? ggml_soft_max(g.ctx, tap_logits)
                                        : nullptr;
    if (!tap_x || !tap_logits || !tap_probs)
      return nullptr;
    ggml_set_name(tap_x, ("qwen35_ffn_input_" + std::to_string(layer)).c_str());
    ggml_set_name(tap_logits,
                  ("qwen35_router_logits_" + std::to_string(layer)).c_str());
    ggml_set_name(tap_probs,
                  ("qwen35_router_probs_" + std::to_string(layer)).c_str());
    ggml_set_output(tap_x);
    ggml_set_output(tap_logits);
    ggml_set_output(tap_probs);
    ggml_build_forward_expand(g.graph, tap_x);
    ggml_build_forward_expand(g.graph, tap_logits);
    ggml_build_forward_expand(g.graph, tap_probs);
    g.probe_taps.emplace_back(layer, tap_x, tap_probs);
    g.router_logits_taps.emplace_back(layer, tap_logits);
  }

  SplitExpertWeight gate =
      expert_weight_split(g, g.ctx, layer, "ffn_gate_exps.weight");
  SplitExpertWeight up =
      expert_weight_split(g, g.ctx, layer, "ffn_up_exps.weight");
  SplitExpertWeight down =
      expert_weight_split(g, g.ctx, layer, "ffn_down_exps.weight");
  if (!gate.cpu || !up.cpu || !down.cpu)
    return nullptr;
  // Qwen full graphs consume either the whole-layer VRAM block/partial
  // gate-up arena or a complete, fully preloaded DDR layer arena (pinned and
  // aliased, not re-fetched per node; prefill copies the experts a batch uses
  // across under prefill_op_offload). The DDR case is what a usage-ranked
  // VRAM budget plus a DDR tail (Ornith 122B) relies on: without it, the
  // first DDR-resident layer fails here and the model can never build a
  // prefill graph even though every expert is resident and preloaded.
  const bool projections_graph_visible =
      graph_expert_projection_resident(g, layer, "ffn_gate_exps.weight") &&
      graph_expert_projection_resident(g, layer, "ffn_up_exps.weight") &&
      graph_expert_projection_resident(g, layer, "ffn_down_exps.weight");
  const bool ddr_layer_ready =
      g.engine && g.engine->graph_ram_layer_ready(layer);
  if (g.engine->family_ops.family == ModelFamily::Qwen &&
      !projections_graph_visible && !ddr_layer_ready)
    return nullptr;
  const bool split = gate.gpu && up.gpu && down.gpu;
  const std::vector<int> *split_ids = nullptr;
  if (split) {
    const auto ids = g.split_gpu_expert_ids.find(layer);
    if (ids != g.split_gpu_expert_ids.end() && !ids->second.empty())
      split_ids = &ids->second;
  }
  const bool probe_moe =
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP") != nullptr ||
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_ROUTES_DIR") != nullptr;
  ggml_tensor *route_ids = nullptr;
  ggml_tensor *route_weights = nullptr;
  ggml_tensor *usage_ids = nullptr;
  ggml_tensor *moe = build_moe(
      g, g.ctx, ffn_in, layer, router, bias, gate.cpu, up.cpu, down.cpu,
      split ? gate.gpu : nullptr, split ? up.gpu : nullptr,
      split ? down.gpu : nullptr, split_ids, nullptr,
      (probe_moe || g.usage_tap_enabled) ? &route_ids : nullptr,
      probe_moe ? &route_weights : nullptr);
  if (g.usage_tap_enabled && route_ids && g.usage_track_ids) {
    // Same disjoint per-layer slice the Qwen4Exp branch writes inline: no
    // dependency chain between layers, so the tap cannot serialise the graph.
    const int64_t per_layer = static_cast<int64_t>(c.topk) * (g.S > 0 ? g.S : 1);
    ggml_tensor *ids_cont = ggml_cont(g.ctx, route_ids);
    ggml_tensor *ids_flat = ids_cont
        ? ggml_reshape_1d(g.ctx, ids_cont, per_layer)
        : nullptr;
    ggml_tensor *ids_dst = ids_flat
        ? ggml_view_1d(g.ctx, g.usage_track_ids, per_layer,
                       static_cast<size_t>(layer) * per_layer * sizeof(int32_t))
        : nullptr;
    ggml_tensor *ids_write =
        ids_dst ? ggml_cpy(g.ctx, ids_flat, ids_dst) : nullptr;
    if (!ids_write)
      return nullptr;
    ggml_build_forward_expand(g.graph, ids_write);
  }
  if (!moe)
    return nullptr;
  probe("moe_routed", moe);
  if (probe_moe && route_ids)
    probe("route_ids", ggml_cast(g.ctx, route_ids, GGML_TYPE_F32));
  if (probe_moe && route_weights)
    probe("route_weights", route_weights);

  if (c.n_expert_shared > 0) {
    ggml_tensor *shared_gate =
        resident_tensor(g, g.ctx, p + "ffn_gate_shexp.weight");
    ggml_tensor *shared_up =
        resident_tensor(g, g.ctx, p + "ffn_up_shexp.weight");
    ggml_tensor *shared_down =
        resident_tensor(g, g.ctx, p + "ffn_down_shexp.weight");
    ggml_tensor *shared_scalar =
        resident_tensor(g, g.ctx, p + "ffn_gate_inp_shexp.weight");
    if (!shared_gate || !shared_up || !shared_down)
      return nullptr;
    ggml_tensor *shared = build_shared(g, g.ctx, ffn_in, layer, shared_gate,
                                       shared_up, shared_down, shared_scalar);
    if (!shared)
      return nullptr;
    probe("moe_shared", shared);
    moe = ggml_add(g.ctx, moe, shared);
  }
  probe("moe_combined", moe);
  ggml_tensor *post_moe = ggml_add(g.ctx, res, moe);
  probe("post_moe", post_moe);
  return post_moe;
}

// Diagnostic token-boundary marker (env: ZEROMOE_QWEN4EXP_DECODE_MARKERS=1).
// A one-element CPY node whose only purpose is to position a cudaEventRecord
// inside the decode graph's CUDA split: the ggml-cuda host-node weak hook
// consumes it instead of copying (see Qwen4ExpMarkerContext). Expanding it at
// the point of interest (before the LM head, after the logits matmul) keeps it
// in graph order at that boundary. No value is copied, so numerics are
// unchanged; unset env makes this a no-op.
bool build_decode_timing_marker(FullGraph &g, ggml_tensor *src,
                                const char *name, int slot) {
  if (!g.decode_markers_enabled)
    return true;
  if (!g.ctx || !src)
    return false;
  auto marker_ctx = std::make_unique<Qwen4ExpMarkerContext>();
  marker_ctx->name = name;
  marker_ctx->slot = slot;
  if (cudaEventCreate(&marker_ctx->event) != cudaSuccess) {
    LOG_WARN("[QWEN4EXP-TOKEN-MARKER] cudaEventCreate failed for %s\n", name);
    return false;
  }
  ggml_tensor *one = ggml_view_1d(g.ctx, src, 1, 0);
  ggml_tensor *dst = one ? ggml_new_tensor_1d(g.ctx, one->type, 1) : nullptr;
  ggml_tensor *marker = dst ? ggml_cpy(g.ctx, one, dst) : nullptr;
  if (!marker) {
    LOG_WARN("[QWEN4EXP-TOKEN-MARKER] node construction failed for %s\n", name);
    return false;
  }
  marker->extra = marker_ctx.get();
  ggml_set_name(marker, name);
  if (g.sched) {
    ggml_backend_sched_set_tensor_backend(g.sched, one, g.cuda);
    ggml_backend_sched_set_tensor_backend(g.sched, dst, g.cuda);
    ggml_backend_sched_set_tensor_backend(g.sched, marker, g.cuda);
  }
  ggml_set_output(marker);
  ggml_build_forward_expand(g.graph, marker);
  g.decode_markers.push_back(std::move(marker_ctx));
  return true;
}

// Size check against the prefill batch: the scheduler workspace is reserved in one
// piece and scales with the prompt. With the GDN snapshots expanded in layer
// order, measured no-probe reserves are 0.55 / 0.73 / 1.02 GiB at S=64 / 512 /
// 1088. Refuse an oversized batch and suggest the size that fits. Called before
// anything is built for the batch (embedding rows, mask and nodes grow with it)
// and again before the reserve.
bool prefill_batch_fits(const FullGraph &g) {
  if (g.decode_mode || g.S <= 1)
    return true;
  size_t free_b = 0, total_b = 0;
  int prev_device = -1;
  cudaGetDevice(&prev_device);
  cudaSetDevice(g.device);
  const cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
  if (prev_device >= 0)
    cudaSetDevice(prev_device);
  if (err != cudaSuccess)
    return true; // the reserve check reports the failure
  // The decode graph is built right after prefill; its workspace is ~0.12 GiB, and the allocator admission floor
  // is 1 GiB, so that much stays out of what the prefill batch may use. (6 GiB here refused even a 16-token
  // batch on configs that keep many expert layers resident.)
  // The graph's recurrent snapshots are now copied beside each GDN layer,
  // so the old per-token estimate substantially overstated its buffer.
  // This padded estimate gates the allocation; the scheduler's no-allocation
  // sizing API is not safe to call before reserve on this GGML revision.
  const bool oo = g_qwen4exp_prefill_op_offload;
  const double fixed = prefill_fixed_bytes(oo), per_token = prefill_per_token_bytes(oo);
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0, kMiB = 1024.0 * 1024.0;
  const double need = static_cast<double>(estimate_prefill_workspace_bytes(g.S, oo));
  const double host_avail = std::max(0.0, (double)MemoryGuard::read_available_mb() * kMiB);
  const double host_need = 20.0 * kGiB + 1.2 * kMiB * g.S;
  int fit = g.S;
  if (need > (double)free_b)
    fit = (int)std::max(0.0, ((double)free_b / 1.05 - fixed) / per_token);
  if (host_avail > 0 && host_avail < host_need)
    fit = 0;
  if (fit < g.S) {
    fit = (int)(fit * 0.9) / 8 * 8; // headroom: later batches see slightly less free memory than this one
    g_qwen4exp_suggested_batch = fit >= 8 ? fit : 0;
    LOG_ERROR("[GGML-QWEN-FULL] refusing graph allocator reserve before any allocation: a batch of %d tokens "
              "needs ~%.2f GiB of device workspace and %.1f GiB of host memory; %.2f GiB VRAM free, %.1f GiB "
              "host available%s\n",
              g.S, need / kGiB, host_need / kGiB, (double)free_b / kGiB, host_avail / kGiB,
              g_qwen4exp_suggested_batch > 0
                  ? ("; a batch of " + std::to_string(g_qwen4exp_suggested_batch) + " tokens fits").c_str()
                  : "");
    return false;
  }
  g_qwen4exp_suggested_batch = 0;
  return true;
}

// Dual-card row split of the LM head. Each output row keeps its own weight row
// and its own dot product (the two matvecs are independent row ranges, merged by
// a concat), so the logits are bit-identical to the single-card projection.
// ZEROMOE_ROWSPLIT_HEAD gates it; needs the second backend bound.
static ggml_tensor *zm_split_head_projection(FullGraph &g, ggml_tensor *w, ggml_tensor *x) {
  if (!std::getenv("ZEROMOE_ROWSPLIT_HEAD") || !g.gpu1 || !w || !x || !w->data) return nullptr;
  const int64_t N = w->ne[1];
  if (N < 16384) return nullptr;
  const int64_t cut = N * 9 / 20;             // ~45% on device 0 (5060 Ti)
  if (cut <= 0 || cut >= N) return nullptr;

  // One-time peer copy of rows [cut, N) into a buffer on the second device.
  // The BUFFER is cached (session lifetime); the ggml tensor is rebuilt in this
  // graph's context every time - caching the tensor itself left a dangling
  // descriptor on the next rebuild (w1=[0,0] -> ggml_can_mul_mat assert).
  struct Cached { ggml_backend_buffer_t buf; void * base; };
  static std::mutex mu;
  static std::map<const void *, Cached> cached;
  ggml_backend_buffer_t buf = nullptr;
  void * base = nullptr;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cached.find(w->data);
    if (it != cached.end()) { buf = it->second.buf; base = it->second.base; }
  }
  if (!buf) {
    const size_t row_bytes = w->nb[1];
    const size_t bytes = row_bytes * (size_t) (N - cut);
    buf = ggml_backend_alloc_buffer(g.gpu1, bytes);
    if (!buf) {
      LOG_WARN("[ROWSPLIT] second-device buffer allocation failed (%.1f MB)\n", bytes / 1e6);
      return nullptr;
    }
    base = ggml_backend_buffer_get_base(buf);
    const char *src = static_cast<const char *>(w->data) + row_bytes * (size_t) cut;
    if (cudaMemcpyPeer(base, g.gpu1_device, src, g.device, bytes) != cudaSuccess) {
      cudaGetLastError();
      LOG_WARN("[ROWSPLIT] peer copy failed, staying single-card\n");
      ggml_backend_buffer_free(buf);
      return nullptr;
    }
    { std::lock_guard<std::mutex> lk(mu); cached[w->data] = Cached{buf, base}; }
    LOG_INFO("[ROWSPLIT] head rows [%lld,%lld) on device %d (%.1f MB)\n",
             (long long) cut, (long long) N, g.gpu1_device, bytes / 1e6);
  }
  ggml_tensor *w1 = ggml_new_tensor_2d(g.ctx, w->type, w->ne[0], N - cut);
  if (!w1 || ggml_backend_tensor_alloc(buf, w1, base) != GGML_STATUS_SUCCESS) {
    LOG_WARN("[ROWSPLIT] second-device tensor bind failed\n");
    return nullptr;
  }
  ggml_set_name(w1, "qwen_lm_head_rows_gpu1");

  ggml_tensor *w0 = ggml_view_2d(g.ctx, w, w->ne[0], cut, w->nb[1], 0);
  ggml_tensor *y0 = ggml_mul_mat(g.ctx, w0, x);
  ggml_tensor *y1 = ggml_mul_mat(g.ctx, w1, x);
  ggml_tensor *cat = ggml_concat(g.ctx, y0, y1, 0);
  if (!w0 || !y0 || !y1 || !cat) return nullptr;
  ggml_backend_sched_set_tensor_backend(g.sched, w1, g.gpu1);
  ggml_backend_sched_set_tensor_backend(g.sched, y1, g.gpu1);
  ggml_backend_sched_set_tensor_backend(g.sched, cat, g.cuda);
  ggml_set_name(cat, "qwen_logits_rowsplit");
  return cat;
}

// Optional MTP target-head subset (mtp_target_head_subset). The decode window
// reads only the device top-k support of its logits and rebuilds the floored
// full-vocabulary row from it (see qwen4exp_full_graph_window_run), so scoring
// just the draft vocabulary removed by the support file is enough: one ~400 MB
// head matvec becomes ~67 MB per window. Requires the device top-k path, a
// verify window (S >= 2), and the same vocab file the draft head uses.
static bool zm_target_head_subset_wanted(FullGraph &g) {
  if (!g.decode_mode || g.S < 2 || !g.engine || !(g.engine->mtp_enabled || g.engine->dflash2_enabled))
    return false;
  const auto &tun = zeromoe::graphsettings::active_settings().tun;
  return tun.mtp_target_head_subset.value != 0 &&
         tun.decode_topk.value > 0 &&
         !tun.mtp_draft_vocab.value.empty();
}

// Reads (and caches) the u32 token-id file shared with the draft head.
static const std::vector<int32_t> *zm_target_head_subset_ids(FullGraph &g) {
  const std::string path =
      zeromoe::graphsettings::active_settings().tun.mtp_draft_vocab.value;
  static std::mutex mu;
  static std::map<std::string, std::vector<int32_t>> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(path);
  if (it != cache.end()) return &it->second;
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const std::streamsize bytes =
      in.good() ? static_cast<std::streamsize>(in.tellg()) : -1;
  if (bytes <= 0 || bytes % 4 != 0) {
    LOG_WARN("[QWEN4EXP-TARGET-HEAD] unreadable support file %s; full head\n",
             path.c_str());
    return nullptr;
  }
  std::vector<uint32_t> raw(static_cast<size_t>(bytes) / 4);
  in.seekg(0);
  in.read(reinterpret_cast<char *>(raw.data()), bytes);
  const uint64_t vocab = g.engine->model_file.architecture_config.vocab;
  std::vector<bool> seen(static_cast<size_t>(vocab), false);
  std::vector<int32_t> ids;
  ids.reserve(raw.size());
  for (uint32_t v : raw) {
    if (v >= vocab || seen[v]) {
      LOG_WARN("[QWEN4EXP-TARGET-HEAD] support file %s has an out-of-range or "
               "duplicate id; full head\n", path.c_str());
      return nullptr;
    }
    seen[v] = true;
    ids.push_back(static_cast<int32_t>(v));
  }
  auto [ins, _] = cache.emplace(path, std::move(ids));
  return &ins->second;
}

// Gathers the support rows of `output.weight` into a device buffer once
// (cached for the session, like the head row split) and returns the compact
// head projection ready to be sampled through the token ids in
// g.head_subset_ids. Any failure returns null so the caller keeps the full head.
static ggml_tensor *zm_subset_head_projection(FullGraph &g, ggml_tensor *out_weight,
                                              ggml_tensor *x) {
  const std::vector<int32_t> *ids_v = zm_target_head_subset_ids(g);
  if (!ids_v || ids_v->empty() || !g.cuda || !x || !out_weight)
    return nullptr;
  const QuantizedTensor *q = resident(*g.engine, "output.weight");
  if (!q || !q->host_ptr || q->meta.shape.size() != 2)
    return nullptr;
  const size_t rows = static_cast<size_t>(q->meta.shape[1]);
  const int64_t n_sub = static_cast<int64_t>(ids_v->size());
  if (rows == 0 || n_sub <= 0 || static_cast<uint64_t>(n_sub) >= rows ||
      q->meta.size_bytes % rows != 0)
    return nullptr;
  const size_t row_bytes = q->meta.size_bytes / rows;

  struct Cached {
    ggml_backend_buffer_t buf = nullptr;
    void *base = nullptr;
    int64_t rows = 0;
  };
  static std::mutex mu;
  static std::map<const uint8_t *, Cached> cache;  // keyed by the host weight
  Cached c;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(q->host_ptr);
    if (it != cache.end() && it->second.rows == n_sub) c = it->second;
  }
  if (!c.buf) {
    const auto t0 = std::chrono::steady_clock::now();
    const size_t bytes = row_bytes * static_cast<size_t>(n_sub);
    c.buf = ggml_backend_alloc_buffer(g.cuda, bytes);
    if (!c.buf) {
      LOG_WARN("[QWEN4EXP-TARGET-HEAD] support-row buffer allocation failed "
               "(%.1f MB); full head\n", bytes / 1e6);
      return nullptr;
    }
    c.base = ggml_backend_buffer_get_base(c.buf);
    std::vector<uint8_t> staged(bytes);
    for (int64_t i = 0; i < n_sub; ++i)
      std::memcpy(staged.data() + static_cast<size_t>(i) * row_bytes,
                  q->host_ptr + static_cast<size_t>((*ids_v)[size_t(i)]) * row_bytes,
                  row_bytes);
    if (cudaMemcpy(c.base, staged.data(), bytes, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
      cudaGetLastError();
      ggml_backend_buffer_free(c.buf);
      LOG_WARN("[QWEN4EXP-TARGET-HEAD] support-row upload failed; full head\n");
      return nullptr;
    }
    c.rows = n_sub;
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    {
      std::lock_guard<std::mutex> lk(mu);
      cache[q->host_ptr] = c;
    }
    LOG_INFO("[QWEN4EXP-TARGET-HEAD] decode head scores %lld of %zu tokens "
             "(%.1f MB, upload %.1f ms)\n", (long long)n_sub, rows,
             static_cast<double>(bytes) / 1e6, ms);
  }
  ggml_tensor *w_sub = ggml_new_tensor_2d(g.ctx,
                                          static_cast<ggml_type>(q->meta.type),
                                          q->meta.shape[0], n_sub);
  if (!w_sub || ggml_backend_tensor_alloc(c.buf, w_sub, c.base) !=
                    GGML_STATUS_SUCCESS) {
    LOG_WARN("[QWEN4EXP-TARGET-HEAD] support-row tensor bind failed; full head\n");
    return nullptr;
  }
  ggml_set_name(w_sub, "qwen_lm_head_support_rows");
  ggml_tensor *compact = ggml_mul_mat(g.ctx, w_sub, x);
  if (!compact) return nullptr;
  LOG_INFO("[QWEN4EXP-TARGET-HEAD] build: decode=%d S=%d rows=%lld logits=[%lld,%lld]\n",
           g.decode_mode ? 1 : 0, g.S, (long long)n_sub,
           (long long)compact->ne[0], (long long)compact->ne[1]);
  if (g.sched) ggml_backend_sched_set_tensor_backend(g.sched, w_sub, g.cuda);
  g.head_subset_ids = *ids_v;
  // Diagnostic A/B: score the same rows through the full head in this same
  // graph, so the window readback can compare them value for value (same
  // inputs, same window - no draft-dependent context drift).
  if (zeromoe::graphcfg::env("ZEROMOE_TARGET_HEAD_SUBSET_VERIFY") != nullptr) {
    ggml_tensor *full = ggml_mul_mat(g.ctx, out_weight, x);
    if (full) {
      ggml_set_name(full, "qwen_lm_head_full_verify");
      ggml_set_output(full);
      ggml_build_forward_expand(g.graph, full);
      g.head_verify_logits = full;
    }
  }
  return compact;
}

bool build_graph(FullGraph &g, const std::vector<float> *ple_embedding) {
  g_qwen4exp_build_graph_retry_smaller_expert_layers = false;
  g.head_subset_ids.clear();
  // Decode token-boundary markers are diagnostic-only and opt-in.
  g.decode_markers_enabled =
      g.decode_mode &&
      zeromoe::graphcfg::flag_on("ZEROMOE_QWEN4EXP_DECODE_MARKERS");
  if (g.decode_markers_enabled && !g.decode_submit_event) {
    if (cudaEventCreate(&g.decode_submit_event) != cudaSuccess ||
        cudaEventCreate(&g.decode_sync_event) != cudaSuccess) {
      LOG_WARN("[QWEN4EXP-TOKEN-MARKER] host event creation failed; markers "
               "disabled for this graph\n");
      g.decode_markers_enabled = false;
    }
  }
  // The fused hyper-connection op runs in prefill too (bit-exact, +5.7% 16K prefill).
  zeromoe::graph::ZmHcScope zm_hc_scope(true);
  // Timing split (2026-09-17): full-graph decode's FIRST call pays a real
  // ~5.3s one-time cost, invisible in any --ngen 400 average (6000/400=
  // 15ms/token) but a genuine multi-second latency cliff for interactive
  // use (every new conversation/context reset pays it). See memory:
  // full-graph-decode-graph-construction-5s-latency.md. This split isolates
  // OUR host-side node-construction C++ (this function's own body) from
  // ggml's own ggml_backend_sched_alloc_graph() call below, since the fix
  // differs completely depending on which one dominates.
  const auto t_build_graph_start = std::chrono::steady_clock::now();
  g.dense_upload_ms_total = 0.0;
  g.expert_upload_ms_total = 0.0;
  g.expert_upload_calls = 0;
  g.expert_weight_meta_ms_total = 0.0;
  g.expert_weight_source_ms_total = 0.0;
  g.expert_weight_host_bind_ms_total = 0.0;
  g.expert_weight_device_bind_ms_total = 0.0;
  g.expert_weight_load_ms_total = 0.0;
  g.expert_weight_split_ms_total = 0.0;
  g.expert_vram_stage_alloc_ms_total = 0.0;
  g.expert_vram_file_read_ms_total = 0.0;
  g.expert_vram_file_read_bytes = 0;
  g.expert_vram_file_read_calls = 0;
  g.expert_weight_host_bind_calls = 0;
  g.expert_weight_device_bind_calls = 0;
  g.attn_construction_ms_total = 0.0;
  g.moe_construction_ms_total = 0.0;
  g.moe_weight_lookup_ms_total = 0.0;
  const auto &c = g.engine->model_file.architecture_config;
  ggml_init_params ip = {};
  ip.mem_size = kTensorContextBytes;
  ip.no_alloc = true;
  if (!MemoryGuard::try_reserve_host_bytes(kTensorContextBytes)) {
    LOG_WARN("[GGML-QWEN-FULL-MEM] host graph context refused: %.2f MiB "
             "(reserved=%.2f GiB, budget=%.2f GB)\n",
             (double)kTensorContextBytes / (1024.0 * 1024.0),
             (double)MemoryGuard::reserved_host_bytes() / 1.0e9,
             (double)MemoryGuard::host_budget_bytes() / 1.0e9);
    return false;
  }
  g.context_reservation_bytes = kTensorContextBytes;
  g.ctx = ggml_init(ip);
  if (!g.ctx) {
    MemoryGuard::release_host_bytes(g.context_reservation_bytes);
    g.context_reservation_bytes = 0;
    return false;
  }
  g.graph = ggml_new_graph_custom(g.ctx, kGraphSize, false);
  if (!g.graph)
    return false;

  if (g.engine->family_ops.family == ModelFamily::Qwen) {
    // Standard Qwen uses one [D,S] residual stream. Keeping HC=1 as an
    // explicit graph dimension here turns qkv projections into [*,1,S],
    // which breaks the prefill GDN history concat against its [hist,conv]
    // state. Match llama.cpp's [D,S] graph layout for this family.
    g.input = host_input(g, g.ctx, GGML_TYPE_F32, {g.D, g.S},
                         static_cast<size_t>(g.D) * g.S * sizeof(float),
                         "qwen_full_input");
  } else {
    // Qwen4Exp: the expanded HC input already lives in a 64-byte aligned
    // buffer (engine.hc_stream_aligned, filled by hc_expand_embedding and
    // updated by the PLE pass). Bind the graph input straight to it instead of
    // allocating a staging buffer and memcpy'ing D*HC*S floats (640 MB at
    // S=15639) on every prefill -- that copy measured 151 ms of the prefill
    // wall. Falls back to the staging buffer if the aligned home is absent.
    const size_t in_bytes =
        static_cast<size_t>(g.D) * g.HC * g.S * sizeof(float);
    ggml_tensor *aliased = nullptr;
    if (g.engine->hc_stream_elems() >=
        static_cast<size_t>(g.D) * g.HC * g.S) {
      ggml_tensor *t =
          ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, g.D, g.HC, g.S);
      void *p = g.engine->hc_stream_data();
      if (t && g.bind_host(t, p, in_bytes, GGML_BACKEND_BUFFER_USAGE_COMPUTE)) {
        ggml_set_input(t);
        ggml_set_name(t, "qwen_full_input");
        g.host_inputs.push_back(p);
        aliased = t;
      }
    }
    g.input = aliased ? aliased
                      : host_input(g, g.ctx, GGML_TYPE_F32, {g.D, g.HC, g.S},
                                   in_bytes, "qwen_full_input");
  }
  g.position_ids_per_token =
      g.engine->family_ops.family == ModelFamily::Qwen &&
              g.engine->model_file.architecture_config.rope_sections.size() == 4
          ? 4
          : 1;
  const size_t position_count =
      static_cast<size_t>(g.S) * g.position_ids_per_token;
  g.positions = host_input(g, g.ctx, GGML_TYPE_I32,
                           {static_cast<int64_t>(position_count)},
                           position_count * sizeof(int32_t),
                           "qwen_full_positions");
  if (g.decode_mode) {
    g.attn_mask = host_input(
        g, g.ctx, GGML_TYPE_F16, {g.kv_capacity, g.S},
        static_cast<size_t>(g.kv_capacity) * g.S * sizeof(ggml_fp16_t),
        "qwen_full_decode_mask");
    g.decode_indices = host_input(
        g, g.ctx, GGML_TYPE_I32, {static_cast<int64_t>(g.Hkv) * g.S},
        static_cast<size_t>(g.Hkv) * g.S * sizeof(int32_t),
        "qwen_full_decode_kv_indices");
  } else {
    const int64_t kv_len = (int64_t)g.pos_base + g.S;
    // ggml's flash-attention enables its GQA batch optimisation only when
    // K->ne[1] % 256 == 0 (ggml_cuda_get_best_fattn_kernel). Padding the
    // attention operands (never the token batch, which would advance the GDN
    // state) to a 256 multiple is output-preserving: every padded column is
    // -inf in the mask, so exp(-inf) = 0 contributes exactly nothing.
    int64_t kv_pad = (kv_len + 255) / 256 * 256;
    if (kv_pad < kv_len) kv_pad = kv_len;
    g.attn_kv_pad = kv_pad;
    g.attn_mask = host_input(
        g, g.ctx, GGML_TYPE_F16, {kv_pad, g.S},
        static_cast<size_t>(kv_pad) * g.S * sizeof(ggml_fp16_t),
        "qwen_full_causal_mask");
  }
  if (!g.input || !g.positions || !g.attn_mask ||
      (g.decode_mode && !g.decode_indices))
    return false;
  auto *pos = static_cast<int32_t *>(g.positions->data);
  auto *mask = static_cast<ggml_fp16_t *>(g.attn_mask->data);
  for (int i = 0; i < g.S; ++i) {
    const int position = g.decode_mode ? i : g.pos_base + i;
    if (g.position_ids_per_token == 4) {
      pos[i] = position;
      pos[g.S + i] = position;
      pos[2 * g.S + i] = position;
      pos[3 * g.S + i] = 0;
    } else {
      pos[i] = position;
    }
  }
  if (g.decode_mode) {
    std::fill_n(mask, static_cast<size_t>(g.kv_capacity) * g.S, ggml_fp32_to_fp16(0.0f));
    auto *indices = static_cast<int32_t *>(g.decode_indices->data);
    // k_cache/v_cache are [hd, kv_capacity * Hkv]; the later
    // ggml_reshape_4d(..., hd, kv_capacity, Hkv, 1) makes kv_capacity the
    // FASTER-varying of the two combined dims, so a flat row index r
    // decomposes as (head = r / kv_capacity, pos = r % kv_capacity) --
    // head is the outer index, position the inner one. Must write
    // h * kv_capacity + pos, not pos * Hkv + h (this is the pos_base=0
    // case of that same formula).
    for (int t = 0; t < g.S; ++t)
      for (int h = 0; h < g.Hkv; ++h)
        indices[t * g.Hkv + h] = h * g.kv_capacity + t;
  } else {
    // S rows of kv_pad entries, tens of millions late in a long prompt: fill each
    // row's two runs instead of converting element by element
    const int kv_pad = static_cast<int>(g.attn_kv_pad);
    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f), drop = ggml_fp32_to_fp16(-INFINITY);
    for (int q = 0; q < g.S; ++q) {
      ggml_fp16_t *row = mask + static_cast<size_t>(q) * kv_pad;
      const int visible = std::clamp(g.pos_base + q + 1, 0, kv_pad);
      std::fill_n(row, visible, keep);
      std::fill_n(row + visible, kv_pad - visible, drop);
    }
  }

  ggml_tensor *res = g.input;
  if (graph_match_llama_cpp_topology(g)) {
    // The scheduler normally starts directly on the first GPU-weighted
    // operation because g.input is already a CPU buffer.  An explicit CPU
    // CONT makes the initial CPU->GPU handoff visible as the same leading
    // CPU/GPU split that llama.cpp has around model.input_embed/hc_init.
    res = ggml_cont(g.ctx, res);
    if (!res)
      return false;
    ggml_set_name(res, "qwen_full_llama_cpp_cpu_prologue");
    g.topology_cpu_prologue = res;
    if (g.sched) {
      // In host-node mode every CPU MoE boundary is represented by a
      // CUDA-owned CPY marker. Keep the initial contiguous handoff on the
      // same CUDA split as those markers; otherwise this topology node leaves
      // a second scheduler split in the graph. Host-node mode uses the fixed
      // CUDA prologue assignment; ordinary mode keeps the CPU assignment.
      ggml_backend_sched_set_tensor_backend(
          g.sched, res,
          env_qwen4exp_host_node_enabled()
              ? g.cuda
              : g.cpu);
    }
  }
  // Decode-only router-usage tap (see Qwen4ExpUsageTrackContext's own
  // comment). Every layer that goes through build_moe() below appends its
  // real routed ids into g.usage_track_ids via an ordinary ggml_concat node;
  // a single flush marker after the loop reads the whole buffer once.
  // Decode always; prefill only when a prefill survey target is configured
  // (capture_prefill_usage is derived from prefill_pin_file being set and
  // usage stats not frozen). Without the prefill leg there is no way to
  // produce a genuine prefill histogram: route_freq_prefill only ever saw
  // the layered dispatcher, so a graph-only model's prefill_pin_file could
  // only be a copy of the combined decode file.
  const bool usage_track_enabled =
      g.engine->qwen4exp_track_router_usage &&
      (g.decode_mode || (g.engine->capture_prefill_usage && g.S > 1));
  // Expert promotion reads the same ids tap, but straight from the device after each run (no host
  // callback): it needs the routed ids of every layer and token, nothing else.
  const bool promo_tap = g.decode_mode && g.engine->qwen4exp_expert_promotion > 0;
  const bool ids_tap = usage_track_enabled || promo_tap;
  g.usage_tap_enabled = usage_track_enabled;
  // One preallocated [topk*n_layers, S] id buffer; each layer writes its own
  // slice with an INDEPENDENT ggml_cpy below. Accumulating with a chain of
  // ggml_concat nodes instead made every layer's write depend on the previous
  // layer's concat, which put 48 serialised extra nodes per token on the decode
  // critical path (the promotion A/B measured the whole tap at ~7.9 ms/token
  // while the promotions it enables only recover ~3.5 ms).
  const int64_t ids_total = static_cast<int64_t>(c.topk) * g.n_layers *
                            (g.S > 0 ? g.S : 1);
  if (ids_tap) {
    g.usage_track_ids = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, ids_total);
    if (!g.usage_track_ids) {
      LOG_WARN("[QWEN4EXP-USAGE-TRACK] id buffer construction failed; "
               "router-id tap disabled for this graph\n");
    } else if (g.sched) {
      ggml_backend_sched_set_tensor_backend(g.sched, g.usage_track_ids, g.cuda);
    }
  }
  for (int l = g.layer_lo; l < g.range_end(); ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    if (!build_decode_timing_marker(g, res, "qwen_layer_in", 100 + 4 * l))
      return false;
    if (g.engine->family_ops.family == ModelFamily::Qwen) {
      if (const char *probe_dir =
              zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP");
          probe_dir && probe_dir[0]) {
        ggml_tensor *layer_input = ggml_cont(g.ctx, res);
        if (!layer_input)
          return false;
        ggml_set_name(layer_input, ("qwen35_layer_input_" +
                                    std::to_string(l)).c_str());
        ggml_set_output(layer_input);
        ggml_build_forward_expand(g.graph, layer_input);
        g.layer_input_taps.emplace_back(l, layer_input);
      }
      res = build_qwen35moe_graph_layer(g, res, l);
      if (!res)
        return false;
      continue;
    }
    if (qwen4exp_is_ple_layer(c, l)) {
      if (!ple_embedding)
        return false;
      g.ple_embedding =
          host_input(g, g.ctx, GGML_TYPE_F32,
                     {c.ple_n_embd_per_layer * c.ple_n_heads, g.S},
                     static_cast<size_t>(c.ple_n_embd_per_layer) *
                         c.ple_n_heads * g.S * sizeof(float),
                     "qwen_full_ple_embedding");
      if (!g.ple_embedding)
        return false;
      std::memcpy(g.ple_embedding->data, ple_embedding->data(),
                  ple_embedding->size() * sizeof(float));
      g.ple_layer = l;
      // PLE graph is constructed below with the same equations as llama.cpp's
      // build_ple.  The input embedding is host gathered, while its learned
      // projections and the rest of the operation stay in this graph.
      ggml_tensor *ple_key = resident_tensor(g, g.ctx, p + "ple_key.weight");
      ggml_tensor *ple_value =
          resident_tensor(g, g.ctx, p + "ple_value.weight");
      ggml_tensor *ple_nk =
          resident_tensor(g, g.ctx, p + "ple_norm_key.weight");
      ggml_tensor *ple_nq =
          resident_tensor(g, g.ctx, p + "ple_norm_query.weight");
      ggml_tensor *ple_nc =
          resident_tensor(g, g.ctx, p + "ple_norm_conv.weight");
      ggml_tensor *ple_conv =
          resident_tensor(g, g.ctx, p + "ple_conv1d.weight");
      if (!ple_key || !ple_value || !ple_nk || !ple_nq || !ple_nc || !ple_conv)
        return false;
      ggml_tensor *pk = ggml_mul_mat(g.ctx, ple_key, g.ple_embedding);
      ggml_tensor *pv = ggml_mul_mat(g.ctx, ple_value, g.ple_embedding);
      auto group_norm = [&](ggml_tensor *x, ggml_tensor *w) {
        x = ggml_reshape_3d(g.ctx, x, g.D, g.HC, g.S);
        x = ggml_rms_norm(g.ctx, x, c.eps);
        x = ggml_reshape_2d(g.ctx, x, g.D * g.HC, g.S);
        x = ggml_mul(g.ctx, x, w);
        return ggml_reshape_3d(g.ctx, x, g.D, g.HC, g.S);
      };
      pk = group_norm(pk, ple_nk);
      ggml_tensor *pq = group_norm(res, ple_nq);
      ggml_tensor *score =
          ggml_scale(g.ctx, ggml_sum_rows(g.ctx, ggml_mul(g.ctx, pk, pq)),
                     1.0f / std::sqrt(static_cast<float>(g.D)));
      ggml_tensor *gate = ggml_sigmoid(
          g.ctx,
          ggml_mul(g.ctx, ggml_sgn(g.ctx, score),
                   ggml_sqrt(g.ctx, ggml_clamp(g.ctx, ggml_abs(g.ctx, score),
                                               1e-6f, INFINITY))));
      ggml_tensor *v3 = ggml_repeat_4d(
          g.ctx, ggml_reshape_3d(g.ctx, pv, g.D, 1, g.S), g.D, g.HC, g.S, 1);
      ggml_tensor *gated = ggml_mul(g.ctx, v3, gate);
      ggml_tensor *ple_conv_grouped =
          ggml_reshape_3d(g.ctx, gated, g.D, g.HC, g.S);
      ggml_tensor *ple_conv_rms =
          ggml_rms_norm(g.ctx, ple_conv_grouped, c.eps);
      ple_conv_rms =
          ggml_reshape_2d(g.ctx, ple_conv_rms, g.D * g.HC, g.S);
      ggml_tensor *normed = ggml_mul(g.ctx, ple_conv_rms, ple_nc);

      const int hist = (c.ple_conv_kernel - 1) * c.ple_ngram_size;
      ggml_tensor *ph = nullptr;
      if (g.decode_mode) {
        ph = new_device_state_tensor(
            g, GGML_TYPE_F32, {hist, g.D * g.HC, 1},
            "qwen_full_decode_ple_history", l);
        g.ple_hist_storage = ph;
      } else {
        ph = host_input(
            g, g.ctx, GGML_TYPE_F32, {hist, g.D * g.HC, 1},
            static_cast<size_t>(hist) * g.D * g.HC * sizeof(float),
            "qwen_full_ple_history");
      }
      if (!ph)
        return false;
      if (!g.decode_mode)
        g.ple_hist_input = static_cast<float *>(ph->data);
      if (!g.decode_mode &&
          l < static_cast<int>(g.engine->qwen4exp_ple_conv_history.size())) {
        auto &h = g.engine->qwen4exp_ple_conv_history[l];
        if (h.size() == static_cast<size_t>(hist) * g.D * g.HC)
          std::memcpy(ph->data, h.data(), h.size() * sizeof(float));
      }
      ggml_tensor *padded =
          ggml_concat(g.ctx, ph, ggml_transpose(g.ctx, normed), 0);
      ggml_tensor *conv_out = nullptr;
      for (int k = 0; k < c.ple_conv_kernel; ++k) {
        const int start = hist - (c.ple_conv_kernel - 1 - k) * c.ple_ngram_size;
        ggml_tensor *shifted = ggml_cont(
            g.ctx,
            ggml_transpose(g.ctx,
                           ggml_view_3d(g.ctx, padded, g.S, g.D * g.HC, 1,
                                        padded->nb[1], padded->nb[2],
                                        ggml_row_size(padded->type, start))));
        ggml_tensor *wk = ggml_cont(
            g.ctx, ggml_view_2d(g.ctx, ple_conv, 1, g.D * g.HC, ple_conv->nb[1],
                                static_cast<size_t>(k) * ple_conv->nb[0]));
        wk = ggml_reshape_1d(g.ctx, wk, g.D * g.HC);
        if (wk->type != GGML_TYPE_F32)
          wk = ggml_cast(g.ctx, wk, GGML_TYPE_F32);
        ggml_tensor *term = ggml_mul(g.ctx, shifted, wk);
        conv_out = conv_out ? ggml_add(g.ctx, conv_out, term) : term;
      }
      ggml_tensor *ple_conv_raw = conv_out;
      conv_out =
          ggml_reshape_3d(g.ctx, ggml_silu(g.ctx, conv_out), g.D, g.HC, g.S);
      res = ggml_add(g.ctx, res, ggml_add(g.ctx, gated, conv_out));
      if (g.decode_mode && g.S > 1) {
        ggml_set_output(padded);
        ggml_build_forward_expand(g.graph, padded);
        g.window_ple_padded = padded;
      }
      g.ple_hist_out = ggml_cont(
          g.ctx, ggml_view_3d(g.ctx, padded, hist, g.D * g.HC, 1, padded->nb[1],
                              padded->nb[2], ggml_row_size(padded->type, g.S)));
      if (g.decode_mode) {
        g.ple_hist_update =
            ggml_cpy(g.ctx, g.ple_hist_out, g.ple_hist_storage);
      }
    }

    const auto t_attn_start = std::chrono::steady_clock::now();
    ggml_tensor *inject = nullptr;
    // Declared here (not inside the guarded block below) because the FFN
    // section further down reassigns these same four names to its own
    // hc_ffn_* weights -- must stay in scope across the
    // phase2_suffix_skip_attn guard.
    ggml_tensor *hn = nullptr, *hdn = nullptr, *hup = nullptr, *hinj = nullptr;
  // either form of each projection pair, as llama.cpp loads it: merged [a | b]
  // (one matmul) when the file has it, else the two separate weights
  auto has = [&](const char *stem) {
    return g.engine->model_file.tensors.count(p + stem) != 0;
  };
  const bool hc_attn_merged = has("hc_attn_down_inject.weight");
  hn = resident_tensor(g, g.ctx, p + "hc_attn_norm.weight");
  hdn = resident_tensor(g, g.ctx, p + (hc_attn_merged ? "hc_attn_down_inject.weight" : "hc_attn_down.weight"));
  hup = resident_tensor(g, g.ctx, p + "hc_attn_up.weight");
  hinj = hc_attn_merged ? nullptr : resident_tensor(g, g.ctx, p + "hc_attn_inject.weight");
  if (!hn || !hdn || !hup || (!hc_attn_merged && !hinj))
    return false;
  ggml_tensor *attn_in =
      hc_mix(g, g.ctx, res, hn, hdn, hup, hinj, &inject);
  // DFlash2 drafter taps (ZEROMOE_DFLASH2_TAPS=20,24,28,32,36): the HC-mixed
  // layer input (attn_in). llama.cpp's qwen4exp graph publishes
  // hc_stream_mean(res_hc) instead; on the conv fixture (RTX 5060 Ti, greedy
  // K=2, identical target text) attn_in lifts tokens/round 2.02 -> 2.28 and
  // tok/s 117.3 -> 133.8, matching Basalt's tokens/round (2026-12-11).
  // spec_type = "dflash2" sets engine->dflash2_tap_layers from the draft; the
  // env list stays for the acceptance probe.
  static const std::vector<int> env_tap_layers = [] {
      std::vector<int> v;
      const char *s = std::getenv("ZEROMOE_DFLASH2_TAPS");
      if (!s) return v;
      std::string cur;
      for (const char *q = s; ; ++q) {
        if (*q == ',' || *q == '\0') {
          if (!cur.empty()) v.push_back(std::atoi(cur.c_str()));
          cur.clear();
          if (*q == '\0') break;
        } else {
          cur.push_back(*q);
        }
      }
      return v;
  }();
  const std::vector<int> &tap_layers =
      g.engine->dflash2_tap_layers.empty() ? env_tap_layers : g.engine->dflash2_tap_layers;
  if (!tap_layers.empty() && res) {
    if (std::find(tap_layers.begin(), tap_layers.end(), l) != tap_layers.end()) {
      ggml_tensor *tap =
          ggml_cont(g.ctx, ggml_reshape_2d(g.ctx, ggml_cont(g.ctx, attn_in), g.D, g.S));
      ggml_set_name(tap, ("qwen_dflash2_tap_" + std::to_string(l)).c_str());
      ggml_set_output(tap);
      ggml_build_forward_expand(g.graph, tap);
      g.dflash2_taps.emplace_back(l, tap);
      if (g.dflash2_taps.size() == 1)
        LOG_INFO("[DFLASH2-TAP] layer=%d attn_in ne=[%lld,%lld,%lld]\n", l,
                 (long long)tap->ne[0], (long long)tap->ne[1],
                 (long long)tap->ne[2]);
    }
  }
  ggml_tensor *attn_out = nullptr;
  if (qwen4exp_is_gdn_layer(c, l)) {
    const bool qkvz_merged = has("attn_qkv_gate.weight");
    const bool ba_merged = has("ssm_beta_alpha.weight");
    ggml_tensor *qkv = resident_tensor(g, g.ctx, p + (qkvz_merged ? "attn_qkv_gate.weight" : "attn_qkv.weight"));
    ggml_tensor *zg = qkvz_merged ? nullptr : resident_tensor(g, g.ctx, p + "attn_gate.weight");
    ggml_tensor *al = ba_merged ? nullptr : resident_tensor(g, g.ctx, p + "ssm_alpha.weight");
    ggml_tensor *be = resident_tensor(g, g.ctx, p + (ba_merged ? "ssm_beta_alpha.weight" : "ssm_beta.weight"));
    ggml_tensor *dt = resident_tensor(g, g.ctx, p + "ssm_dt.bias");
    ggml_tensor *aa = resident_tensor(g, g.ctx, p + "ssm_a");
    ggml_tensor *cv = resident_tensor(g, g.ctx, p + "ssm_conv1d.weight");
    ggml_tensor *nm = resident_tensor(g, g.ctx, p + "ssm_norm.weight");
    ggml_tensor *oo = resident_tensor(g, g.ctx, p + "ssm_out.weight");
    if (!qkv || (!qkvz_merged && !zg) || (!ba_merged && !al) || !be || !dt || !aa || !cv || !nm || !oo)
      return false;
    const int hist = g.d_conv - 1;
    ggml_tensor *hi = nullptr;
    ggml_tensor *si = nullptr;
    if (g.decode_mode || g.prefill_device_state_inputs) {
      hi = new_device_state_tensor(g, GGML_TYPE_F32, {hist, g.conv_dim, 1},
                                    "qwen_full_decode_gdn_history", l);
      si = new_device_state_tensor(
          g, GGML_TYPE_F32, {g.gdn_hd, g.gdn_hd, g.Hv_gdn, 1},
          "qwen_full_decode_gdn_state", l);
      g.gdn_hist_storage.push_back(hi);
      g.gdn_state_storage.push_back(si);
    } else {
      hi = host_input(
          g, g.ctx, GGML_TYPE_F32, {hist, g.conv_dim, 1},
          static_cast<size_t>(hist) * g.conv_dim * sizeof(float),
          "qwen_full_gdn_history");
      si = host_input(
          g, g.ctx, GGML_TYPE_F32, {g.gdn_hd, g.gdn_hd, g.Hv_gdn, 1},
          static_cast<size_t>(g.gdn_hd) * g.gdn_hd * g.Hv_gdn *
              sizeof(float),
          "qwen_full_gdn_state");
    }
    if (!hi || !si)
      return false;
    if (g.decode_mode) {
      g.gdn_hist_updates.push_back(nullptr);
      g.gdn_state_updates.push_back(nullptr);
    } else if (!g.prefill_device_state_inputs) {
      g.gdn_hist_inputs.push_back(static_cast<float *>(hi->data));
      g.gdn_state_inputs.push_back(static_cast<float *>(si->data));
      if (l < static_cast<int>(g.engine->qwen4exp_conv_history.size()) &&
          g.engine->qwen4exp_conv_history[l].size() ==
              static_cast<size_t>(hist) * g.conv_dim)
        std::memcpy(hi->data, g.engine->qwen4exp_conv_history[l].data(),
                    static_cast<size_t>(hist) * g.conv_dim * sizeof(float));
      if (l < static_cast<int>(g.engine->qwen4exp_recur_state.size()) &&
          g.engine->qwen4exp_recur_state[l].size() ==
              static_cast<size_t>(g.gdn_hd) * g.gdn_hd * g.Hv_gdn)
        // qwen4exp_recur_state is host-legacy layout; si->data feeds the
        // ggml op directly and needs native layout. See
        // gdn_state_transpose_host.
        gdn_state_transpose_host(static_cast<float *>(si->data),
                                 g.engine->qwen4exp_recur_state[l].data(),
                                 g.gdn_hd, g.Hv_gdn);
    }
    ggml_tensor *so = nullptr, *ho = nullptr;
    attn_out = build_gdn(g, g.ctx, attn_in, l, qkv, zg, al, be, dt, aa, cv,
                         nm, oo, hi, si, &so, &ho);
    if (g.decode_mode) {
      g.gdn_state_updates.back() =
          ggml_cpy(g.ctx, so, g.gdn_state_storage.back());
      g.gdn_hist_updates.back() =
          ggml_cpy(g.ctx, ho, g.gdn_hist_storage.back());
      // Expand the two state copies HERE, not with the batch of state updates
      // after the layer loop: expanded at the end they became a ~96-node tail
      // that could only run after the logits matmul (measured 0.85 ms/token of
      // device work between the logits marker and the graph-end marker). Here
      // they sit inside the layer and overlap the next layer's compute.
      if (g.gdn_state_updates.back())
        ggml_build_forward_expand(g.graph, g.gdn_state_updates.back());
      if (g.gdn_hist_updates.back())
        ggml_build_forward_expand(g.graph, g.gdn_hist_updates.back());
    } else {
      g.gdn_state_out.push_back(so);
      g.gdn_hist_out.push_back(ho);
    }
    g.gdn_layers.push_back(l);
  } else {
    ggml_tensor *wq = dense_weight(g, g.ctx, l, "attn_q.weight");
    ggml_tensor *wk = dense_weight(g, g.ctx, l, "attn_k.weight");
    ggml_tensor *wv = dense_weight(g, g.ctx, l, "attn_v.weight");
    ggml_tensor *wqn = dense_weight(g, g.ctx, l, "attn_q_norm.weight");
    ggml_tensor *wkn = dense_weight(g, g.ctx, l, "attn_k_norm.weight");
    ggml_tensor *wo = dense_weight(g, g.ctx, l, "attn_output.weight");
    if (!wq || !wk || !wv || !wqn || !wkn || !wo)
      return false;
    if (g.decode_mode) {
      ggml_tensor *k_cache = new_device_state_tensor(
          g, qwen4exp_decode_kv_type(), {g.hd, g.kv_capacity * g.Hkv},
          "qwen_full_decode_kv_k", l);
      ggml_tensor *v_cache = new_device_state_tensor(
          g, qwen4exp_decode_kv_type(), {g.hd, g.kv_capacity * g.Hkv},
          "qwen_full_decode_kv_v", l);
      if (!k_cache || !v_cache)
        return false;
      g.kv_state_k.push_back(k_cache);
      g.kv_state_v.push_back(v_cache);
      attn_out = build_full_attention_decode(
          g, g.ctx, attn_in, l, wq, wk, wv, wqn, wkn, wo, k_cache, v_cache);
    } else {
      ggml_tensor *k_cache = nullptr;
      ggml_tensor *v_cache = nullptr;
      attn_out = build_full_attention(g, g.ctx, attn_in, l, wq, wk, wv, wqn,
                                      wkn, wo, &k_cache, &v_cache);
      if (!k_cache || !v_cache)
        return false;
      g.kv_k.push_back(k_cache);
      g.kv_v.push_back(v_cache);
    }
    g.kv_layers.push_back(l);
  }
  res = hc_combine(g, g.ctx, res, attn_out, inject);
  // Per-layer decode chronology (diagnostic): 100 + 3*l + {0 after attention,
  // 1 at the MoE fork input, 2 at the layer output}. Reading the event deltas
  // after the synchronize splits the per-layer device time into attention,
  // hyper-connection mix, MoE (which waits on the cold lane) and the idle gap
  // between layers.
  if (!build_decode_timing_marker(g, res, "qwen_layer_post_attn", 101 + 4 * l))
    return false;
  g.attn_construction_ms_total += std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t_attn_start).count();

    const auto t_moe_start = std::chrono::steady_clock::now();
    inject = nullptr;
    const bool hc_ffn_merged = has("hc_ffn_down_inject.weight");
    hn = resident_tensor(g, g.ctx, p + "hc_ffn_norm.weight");
    hdn = resident_tensor(g, g.ctx, p + (hc_ffn_merged ? "hc_ffn_down_inject.weight" : "hc_ffn_down.weight"));
    hup = resident_tensor(g, g.ctx, p + "hc_ffn_up.weight");
    hinj = hc_ffn_merged ? nullptr : resident_tensor(g, g.ctx, p + "hc_ffn_inject.weight");
    if (!hn || !hdn || !hup || (!hc_ffn_merged && !hinj))
      return false;
    ggml_tensor *ffn_in =
        hc_mix(g, g.ctx, res, hn, hdn, hup, hinj, &inject);
    if (!ffn_in)
      return false;
    // MTP later consumes the exported per-token wide residuals from prefill.
    // On sm_86, a minimal output tap at the first layer's FFN input makes the
    // wide export finite; without it, all 38x8192 exported values were NaN.
    // Keep the existing tensor alive through graph completion without adding
    // any arithmetic or a copy.
    if (!g.decode_mode && g.S > 1 && l == 0 &&
        g.engine->qwen4exp_wide_export) {
      ggml_set_output(ffn_in);
      ggml_build_forward_expand(g.graph, ffn_in);
    }
    if (!build_decode_timing_marker(g, ffn_in, "qwen_layer_moe_fork", 102 + 4 * l))
      return false;
    ggml_tensor *router = resident_tensor(g, g.ctx, p + "ffn_gate_inp.weight");
    ggml_tensor *bias = resident_tensor(g, g.ctx, p + "exp_probs_b.bias");
    if (!router)
      return false;
    const bool probe_dump =
        zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP") &&
        qwen_probe_dump_enabled_for_layer(l);
    const bool routes_dump =
        zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_ROUTES_DIR");
    if (probe_dump || routes_dump) {
      ggml_tensor *tap_x = ggml_cont(g.ctx, ffn_in);
      ggml_tensor *tap_p = ggml_soft_max(g.ctx, ggml_mul_mat(g.ctx, router, ffn_in));
      ggml_set_output(tap_x);
      ggml_set_output(tap_p);
      ggml_build_forward_expand(g.graph, tap_x);
      ggml_build_forward_expand(g.graph, tap_p);
      g.probe_taps.emplace_back(l, tap_x, tap_p);
    }

    // The per-expert split path still needs separate gate/up tensors because
    // its two branches have different expert-axis remaps.  For ordinary
    // whole-layer CPU/GPU placement, prefer the adjacent gate+up view: on
    // graph-RAM layers this is zero-copy and reduces three routed matmuls to
    // two, matching llama.cpp's reference graph.
    const auto split_it = g.split_gpu_expert_ids.find(l);
    const bool split_planned =
        (g.S == 1 || g.decode_mode) && split_it != g.split_gpu_expert_ids.end() &&
        !split_it->second.empty();
    ggml_tensor *moe = nullptr;

      ggml_tensor *layer_ids_for_usage = nullptr;
    ggml_tensor **ids_out_param =
        ids_tap ? &layer_ids_for_usage : nullptr;
    if (!moe) {
      const auto t_wlookup_start = std::chrono::steady_clock::now();
      SplitExpertWeight ge =
          expert_weight_split(g, g.ctx, l, "ffn_gate_exps.weight");
      SplitExpertWeight ue =
          expert_weight_split(g, g.ctx, l, "ffn_up_exps.weight");
      SplitExpertWeight de =
          expert_weight_split(g, g.ctx, l, "ffn_down_exps.weight");
      g.moe_weight_lookup_ms_total +=
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t_wlookup_start)
              .count();
      if (!ge.cpu || !ue.cpu || !de.cpu) {
        LOG_ERROR("[GGML-QWEN-FULL-ARENA-BIND-FAIL] expert-weight "
                  "layer=%d gate=%p up=%p down=%p\n",
                  l, static_cast<void *>(ge.cpu), static_cast<void *>(ue.cpu),
                  static_cast<void *>(de.cpu));
        return false;
      }
      // v1 scope: uniform M across gate/up/down for a layer -- only treat
      // this as a real split if ALL THREE projections' gpu tensor succeeded
      // (expert_weight_split() already falls back to null on any failure).
      const bool split_ok = ge.gpu && ue.gpu && de.gpu;
      const std::vector<int> *split_ids =
          split_ok ? &g.split_gpu_expert_ids.at(l) : nullptr;
      moe = build_moe(g, g.ctx, ffn_in, l, router, bias, ge.cpu, ue.cpu,
                  de.cpu, split_ok ? ge.gpu : nullptr,
                  split_ok ? ue.gpu : nullptr,
                  split_ok ? de.gpu : nullptr, split_ids, nullptr,
                  ids_out_param, nullptr);
    }
    if (ids_tap && layer_ids_for_usage && g.usage_track_ids) {
      // Disjoint write: this layer's [topk, S] ids go into its own slice of the
      // preallocated buffer, with no dependency on any other layer's node.
      ggml_tensor *ids_cont = ggml_cont(g.ctx, layer_ids_for_usage);
      ggml_tensor *ids_flat = ids_cont
          ? ggml_reshape_1d(g.ctx, ids_cont,
                            static_cast<int64_t>(c.topk) * (g.S > 0 ? g.S : 1))
          : nullptr;
      const int64_t per_layer = static_cast<int64_t>(c.topk) * (g.S > 0 ? g.S : 1);
      ggml_tensor *ids_dst = ids_flat
          ? ggml_view_1d(g.ctx, g.usage_track_ids, per_layer,
                         static_cast<size_t>(l) * per_layer * sizeof(int32_t))
          : nullptr;
      ggml_tensor *ids_write =
          ids_dst ? ggml_cpy(g.ctx, ids_flat, ids_dst) : nullptr;
      if (!ids_write)
        return false;
      // The write is a sibling of the buffer, not an ancestor of it, so it has
      // to be expanded explicitly or the slice would never be populated.
      ggml_build_forward_expand(g.graph, ids_write);
    }
    ggml_tensor *sg =
        resident_tensor(g, g.ctx, p + "ffn_gate_inp_shexp.weight");
    ggml_tensor *sge = resident_tensor(g, g.ctx, p + "ffn_gate_shexp.weight");
    ggml_tensor *sup = resident_tensor(g, g.ctx, p + "ffn_up_shexp.weight");
    ggml_tensor *sdo = resident_tensor(g, g.ctx, p + "ffn_down_shexp.weight");
    if (sge && sup && sdo) {
      const auto early = g.early_ready.find(l);
      ggml_tensor *shared =
          build_shared(g, g.ctx,
                       early != g.early_ready.end() ? early->second->gpu_input : ffn_in,
                       l, sge, sup, sdo, sg);
      // ZEROMOE_SHARED_AFTER_MOE: leave the shared expert to the final add, so
      // it lands after the routed MUL_MAT_ID in the graph and ggml-cuda's
      // shared-expert fusion (gate+up folded into the routed launch) can match.
      if (early != g.early_ready.end() && !std::getenv("ZEROMOE_SHARED_AFTER_MOE"))
        ggml_build_forward_expand(g.graph, shared);
      moe = ggml_add(g.ctx, moe, shared);
    }
    const auto early_output = g.early_ready.find(l);
    if (early_output != g.early_ready.end() && early_output->second->cpu_marker) {
      // The private GPU leaf is filled by the CPU hook. Preserve the explicit
      // fork -> hot/shared -> CPU -> merge order; its upload joins this stream.
      ggml_build_forward_expand(g.graph, early_output->second->cpu_marker);
      // The consumer-side handshake joins the split after the lane marker, so
      // the spin cannot run ahead of the lane it waits for.
      if (early_output->second->lane_wait_node)
        ggml_build_forward_expand(g.graph, early_output->second->lane_wait_node);
    }
    res = hc_combine(g, g.ctx, res, moe, inject);
    if (!build_decode_timing_marker(g, res, "qwen_layer_out", 103 + 4 * l))
      return false;
    g.moe_construction_ms_total += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_moe_start).count();
  }

  if (!g.decode_mode && g.S > 1) {
    LOG_DEBUG("[QWEN4EXP-SPLIT-PREFILL] hot/cold split applied to %d/%d "
             "layer(s), %d token(s) per layer%s\n",
             g.prefill_split_layers, g.n_layers, g.prefill_split_tokens,
             g.prefill_split_layers == g.n_layers
                 ? " (every layer, every token: GPU hot + CPU cold summed)"
                 : " (the rest ran CPU-only for this batch)");
  }
  // Decode-only router-usage tap: one flush marker for the whole graph,
  // built once here after every layer has appended into g.usage_track_ids
  // (see the per-layer ggml_concat block above and
  // Qwen4ExpUsageTrackContext's own comment). A construction failure here
  // is non-fatal -- it just means this session's usage histogram stays
  // incomplete, never that decode itself should fail.
  if (promo_tap && !usage_track_enabled && g.usage_track_ids) {
    // Promotion telemetry only: keep the concatenated ids as a graph output and read them after the run.
    ggml_set_output(g.usage_track_ids);
    ggml_build_forward_expand(g.graph, g.usage_track_ids);
  }
  if (usage_track_enabled && g.usage_track_ids) {
    const int usage_tokens = (g.decode_mode || g.S < 1) ? 1 : g.S;
    const int total_ids = c.topk * g.n_layers * usage_tokens;
    auto usage_ctx = std::make_unique<Qwen4ExpUsageTrackContext>();
    usage_ctx->engine = g.engine;
    usage_ctx->n_layers = g.n_layers;
    usage_ctx->n_experts = c.n_experts;
    usage_ctx->topk = c.topk;
    usage_ctx->n_tokens = usage_tokens;
    usage_ctx->prefill = !g.decode_mode;
    usage_ctx->ids_bytes = static_cast<size_t>(total_ids) * sizeof(int32_t);
    usage_ctx->hot_mask.assign(g.n_layers, {});
    for (const auto &[layer, ids] : g.split_gpu_expert_ids) {
      if (layer < 0 || layer >= g.n_layers)
        continue;
      usage_ctx->hot_mask[layer].assign(c.n_experts, 0);
      for (int e : ids)
        if (e >= 0 && e < c.n_experts)
          usage_ctx->hot_mask[layer][e] = 1;
    }
    usage_ctx->host_ids = static_cast<int32_t *>(
        alloc_registered_host(g, usage_ctx->ids_bytes));
    if (usage_ctx->host_ids) {
      std::fill_n(usage_ctx->host_ids, total_ids, 0);
      ggml_tensor *usage_dummy_dst =
          ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, total_ids);
      ggml_tensor *usage_marker =
          usage_dummy_dst ? ggml_cpy(g.ctx, g.usage_track_ids, usage_dummy_dst)
                          : nullptr;
      if (usage_marker) {
        usage_marker->extra = usage_ctx.get();
        ggml_set_name(usage_marker, "qwen_usage_track_flush_marker");
        if (g.sched) {
          ggml_backend_sched_set_tensor_backend(g.sched, usage_dummy_dst,
                                                g.cuda);
          ggml_backend_sched_set_tensor_backend(g.sched, usage_marker, g.cuda);
        }
        ggml_set_output(usage_marker);
        ggml_build_forward_expand(g.graph, usage_marker);
        g.usage_track_context = std::move(usage_ctx);
        LOG_INFO("[QWEN4EXP-USAGE-TRACK] flush marker captured: phase=%s "
                 "n_layers=%d topk=%d tokens=%d total_ids=%d\n",
                 g.decode_mode ? "decode" : "prefill", g.n_layers, c.topk,
                 usage_tokens, total_ids);
      } else {
        LOG_WARN("[QWEN4EXP-USAGE-TRACK] marker construction failed; usage "
                 "tracking disabled for this graph\n");
      }
    } else {
      LOG_WARN("[QWEN4EXP-USAGE-TRACK] pinned host buffer allocation "
               "failed; usage tracking disabled for this graph\n");
    }
  }

  if (g.engine->family_ops.family == ModelFamily::Qwen) {
    // Standard Qwen output has one residual stream; the LM-head norm is
    // applied for logits while `output` remains the final hidden state.
    g.final_streams = res;
    g.output = res;
    ggml_set_output(g.output);
    ggml_build_forward_expand(g.graph, g.output);
    if (!build_decode_timing_marker(g, g.output, "qwen_lm_head_in", 0))
      return false;
    ggml_tensor *out_norm =
        resident_tensor(g, g.ctx, "output_norm.weight");
    ggml_tensor *out_weight = resident_tensor(g, g.ctx, "output.weight");
    if (!out_norm || !out_weight)
      return false;
    // A prefill batch only ever reads the logits of its last token (decode windows read every column), so project just that
    // one: the 248,320-wide head for all S tokens cost ~1 MiB of logits per token of workspace (forcing the hot expert arena
    // out of VRAM for long prompts) and ~1.3 GFLOP per token.
    ggml_tensor *lm_src = g.output;
    if (!g.decode_mode && g.S > 1 && g.output->ne[1] == g.S && g.output->ne[2] == 1 && g.output->ne[3] == 1)
      lm_src = ggml_view_2d(g.ctx, g.output, g.output->ne[0], 1, g.output->nb[1],
                            static_cast<size_t>(g.S - 1) * g.output->nb[1]);
    ggml_tensor *lm_in = ggml_mul(
        g.ctx,
        ggml_rms_norm(g.ctx, lm_src,
                      g.engine->model_file.architecture_config.eps),
        out_norm);
    g.logits = zm_target_head_subset_wanted(g)
                   ? zm_subset_head_projection(g, out_weight, lm_in)
                   : nullptr;
    if (!g.logits) {
      g.head_subset_ids.clear();
      g.logits = zm_split_head_projection(g, out_weight, lm_in);
      if (!g.logits) g.logits = ggml_mul_mat(g.ctx, out_weight, lm_in);
    }
    ggml_set_output(g.logits);
    ggml_build_forward_expand(g.graph, g.logits);
    if (!build_decode_timing_marker(g, g.logits, "qwen_logits_ready", 1))
      return false;
  } else if (!g.range_last()) {
    // A range that stops before the last layer ends here: its streams are the next node's input. No head, no collapse.
    g.final_streams = res;
    ggml_set_output(g.final_streams);
    ggml_build_forward_expand(g.graph, g.final_streams);
  } else {
    ggml_tensor *on = resident_tensor(g, g.ctx, "output_hc_norm.weight");
    ggml_tensor *od = resident_tensor(g, g.ctx, "output_hc_down.weight");
    ggml_tensor *ou = resident_tensor(g, g.ctx, "output_hc_up.weight");
    if (!on || !od || !ou)
      return false;
    g.final_streams = res;
    g.output = hc_mix(g, g.ctx, res, on, od, ou, nullptr, nullptr);
    if (!g.decode_mode || g.engine->qwen4exp_wide_export) {
      ggml_set_output(g.final_streams);
      ggml_build_forward_expand(g.graph, g.final_streams);
    }
    ggml_set_output(g.output);
    ggml_build_forward_expand(g.graph, g.output);
    if (g.decode_mode &&
        !build_decode_timing_marker(g, g.output, "qwen_lm_head_in", 0))
      return false;
    if (g.decode_mode || qwen4exp_full_graph_decode_enabled()) {
      ggml_tensor *lm_in = g.decode_mode
                               ? g.output
                               : ggml_view_2d(g.ctx, g.output, g.D, 1,
                                              g.output->nb[1],
                                              (g.S - 1) * g.output->nb[1]);
      ggml_tensor *out_norm =
          resident_tensor(g, g.ctx, "output_norm.weight");
      if (out_norm) {
        lm_in = ggml_mul(
            g.ctx,
            ggml_rms_norm(g.ctx, lm_in,
                          g.engine->model_file.architecture_config.eps),
            out_norm);
      }
      // DFlash2 gold-context check: the exact input of the target's LM head.
      // qwen4exp's final mixer already normed g.output (no output_norm.weight),
      // so head_in is g.output as-is in that case, for every position.
      if (std::getenv("ZEROMOE_DFLASH2_TAPS")) {
        ggml_tensor *hn = g.output;
        if (out_norm)
          hn = ggml_mul(g.ctx,
                        ggml_rms_norm(g.ctx, hn,
                                      g.engine->model_file.architecture_config.eps),
                        out_norm);
        ggml_set_name(hn, "qwen_dflash2_head_in");
        ggml_set_output(hn);
        ggml_build_forward_expand(g.graph, hn);
        g.dflash2_head_in = hn;
      }
      ggml_tensor *out_weight =
          resident_tensor(g, g.ctx, "output.weight");
      if (!out_weight)
        return false;
      g.logits = zm_target_head_subset_wanted(g)
                     ? zm_subset_head_projection(g, out_weight, lm_in)
                     : nullptr;
      if (!g.logits) {
        g.head_subset_ids.clear();
        g.logits = zm_split_head_projection(g, out_weight, lm_in);
        if (!g.logits) g.logits = ggml_mul_mat(g.ctx, out_weight, lm_in);
      }
      ggml_set_output(g.logits);
      ggml_build_forward_expand(g.graph, g.logits);
      // DFlash2 gold reference: the target's own argmax per projected position.
      if (std::getenv("ZEROMOE_DFLASH2_TAPS")) {
        g.dflash2_argmax = ggml_argmax(g.ctx, g.logits);
        ggml_set_output(g.dflash2_argmax);
        ggml_build_forward_expand(g.graph, g.dflash2_argmax);
      }
      if (g.decode_mode &&
          !build_decode_timing_marker(g, g.logits, "qwen_logits_ready", 1))
        return false;
      // Optional device top-k of the decode logits (graph_decode_topk).
      // 2-D top_k gives ids for every row; values come from a 3-D
      // [1, V*rows] reshape so get_rows' batch dims line up (2-D ids).
      g.logits_topk_idx = g.logits_topk_val = g.logits_topk_offsets = nullptr;
      g.logits_topk_k = 0;
      if (const long k = zeromoe::graphsettings::active_settings().tun.decode_topk.value;
          g.decode_mode && k > 0 && k <= g.logits->ne[0] &&
          g.logits->ne[1] == g.S && g.logits->ne[2] == 1 &&
          g.logits->ne[3] == 1) {
        const int64_t V = g.logits->ne[0];
        const int K = static_cast<int>(k);
        const int rows = static_cast<int>(g.S);
        ggml_tensor *idx = ggml_top_k(g.ctx, g.logits, K);
        ggml_tensor *f3 = ggml_reshape_3d(g.ctx, g.logits, 1, V, rows);
        ggml_tensor *vals = ggml_get_rows(g.ctx, f3, idx);
        if (!f3 || !vals) {
          LOG_WARN("[QWEN4EXP-TOPK] node construction failed\n");
        } else {
          ggml_set_output(idx);
          ggml_set_output(vals);
          ggml_build_forward_expand(g.graph, idx);
          ggml_build_forward_expand(g.graph, vals);
          g.logits_topk_idx = idx;
          g.logits_topk_val = vals;
          g.logits_topk_k = K;
          LOG_INFO("[QWEN4EXP-TOPK] device top-k: k=%d rows=%d\n", K, rows);
        }
      }
    }
  }
  if (!g.decode_mode) {
    qsa_mark_prefill_outputs(g);
    for (ggml_tensor *t : g.kv_k) {
      ggml_set_output(t);
      ggml_build_forward_expand(g.graph, t);
    }
    for (ggml_tensor *t : g.kv_v) {
      ggml_set_output(t);
      ggml_build_forward_expand(g.graph, t);
    }
    for (ggml_tensor *t : g.gdn_state_out) {
      ggml_set_output(t);
      ggml_build_forward_expand(g.graph, t);
    }
    for (ggml_tensor *t : g.gdn_hist_out) {
      ggml_set_output(t);
      ggml_build_forward_expand(g.graph, t);
    }
    if (g.ple_hist_out) {
      ggml_set_output(g.ple_hist_out);
      ggml_build_forward_expand(g.graph, g.ple_hist_out);
    }
  } else {
    // State copies are graph nodes, but are intentionally not graph outputs:
    // decode keeps GDN/KV/PLE state on the CUDA backend between submissions.
    for (size_t i = 0; i < g.gdn_state_updates.size(); ++i) {
      ggml_tensor *t = g.gdn_state_updates[i];
      if (t) {
        ggml_build_forward_expand(g.graph, t);
      }
    }
    for (size_t i = 0; i < g.gdn_hist_updates.size(); ++i) {
      ggml_tensor *t = g.gdn_hist_updates[i];
      if (t) {
        ggml_build_forward_expand(g.graph, t);
      }
    }
    if (g.ple_hist_update)
      ggml_build_forward_expand(g.graph, g.ple_hist_update);
    // Last node of the decode graph: the marker's event is the device-side end
    // of the token (see Qwen4ExpMarkerContext / the token-boundary log). Anchor
    // it on the last state update so it is ordered after every real node.
    ggml_tensor *end_anchor = g.output;
    for (ggml_tensor *t : g.gdn_state_updates)
      if (t)
        end_anchor = t;
    for (ggml_tensor *t : g.gdn_hist_updates)
      if (t)
        end_anchor = t;
    if (g.ple_hist_update)
      end_anchor = g.ple_hist_update;
    if (!build_decode_timing_marker(g, end_anchor, "qwen_graph_end", 2))
      return false;
  }
  // Real, measured incident (2026-09-09): ggml_backend_sched_alloc_graph's
  // internal ggml_gallocr_reserve_n_impl did not fail gracefully on a real
  // cudaMalloc OOM on llama.cpp's older ggml fork -- it logged "cudaMalloc
  // failed: out of memory" and then segfaulted the whole process (exit 139)
  // instead of returning a checkable failure, at the exact point where
  // main.cpp's own fallback VRAM cache reservation (a fixed 4GB, unaware of
  // device_expert_layers' own VRAM use) left the scheduler's own reserve()
  // short by ~1.8GB. main.cpp now sizes that fallback cache against real
  // free VRAM and this family's own device_expert_layers estimate -- THAT
  // was the actual root cause and is already fixed there. This check stays
  // as a second, independent line of defense: refuse to even attempt the
  // allocator call when real free VRAM is below a floor, and decline to the
  // legacy path instead of risking the same crash again.
  //
  // 2026-09-15: tried twice to replace this flat constant with something
  // smarter -- both reverted, see below -- then settled on this smaller,
  // still-flat, but now EVIDENCE-BACKED value instead of an arbitrary one.
  // (1) Lowering 2 GiB -> 512 MiB: crashed at device_expert_layers=24
  // (needed >=650.24 MiB there -- the exact size of the single buffer
  // ggml_gallocr_reserve_n_impl tried and failed to cudaMalloc). (2)
  // Querying the REAL requirement via ggml_backend_sched_reserve_size() (a
  // safe, no_alloc=true measure pass that cannot itself OOM) reported
  // 0.640 GiB at N=22 -- consistent with N=24's 0.635 GiB failure point
  // above, i.e. the real requirement is roughly STABLE around ~0.64 GiB,
  // not scaling dramatically with layer count as first assumed from just
  // those two data points. But reusing that measure call's split_graph
  // pass on the SAME g.graph object that a real
  // ggml_backend_sched_alloc_graph() call re-splits moments later leaves
  // something behind that a plain ggml_backend_sched_reset() in between
  // does NOT fully clear: real-hardware repro, twice, with and without that
  // reset -- a hard `GGML_ASSERT(src0->type == src1->type)` abort inside
  // ggml_cuda_op_concat on the FIRST real graph compute afterward (prefill,
  // S=7). Do not retry live-measuring this way without either a genuinely
  // separate measure-graph object (llama.cpp's own convention -- never
  // reuse/re-split the exact cgraph that will actually execute) or a
  // from-scratch ggml_backend_sched for the real run after measuring on a
  // throwaway one.
  //
  // Given the two real measurements above both land at ~0.63-0.64 GiB,
  // 1 GiB keeps a real ~1.5-1.6x margin over observed need (vs 2 GiB's
  // ~3.1x, which cost every device_expert_layers config ~1 GiB of pure
  // waste) while recovering enough headroom for device_expert_layers=22
  // to fit (was declining with only 1.83 GiB free). Re-widen if a real
  // OOM/crash resurfaces at some untested N; don't lower below ~0.8 GiB
  // without a fresh measurement -- these two points aren't enough to prove
  // it never goes higher for a different N or model.
  {
    // The scheduler allocator is not a safe place to discover that a static
    // model weight lost its external binding: on older ggml-cuda revisions it
    // will reinterpret the whole unbound expert subtree as a CUDA workspace
    // and attempt an allocation roughly equal to the complete MoE payload
    // (~86 GiB for this model), then may crash instead of returning failure.
    // This can surface only after repeated prompt graph rebuilds, when a
    // stale backend assignment or buffer view is carried across teardown.
    int unbound_static_weights = 0;
    int misplaced_host_weights = 0;
    size_t unbound_static_bytes = 0;
    // GGML may wrap a resident weight in more than one view (for example
    // view -> contiguous -> reshaped for PLE convolution).  The outer view
    // does not necessarily carry the backend buffer itself; walk the full
    // chain before classifying a static tensor as unbound.  A one-hop check
    // falsely rejected these valid weights and sent every build to fallback.
    auto view_buffer = [](ggml_tensor *tensor) -> ggml_backend_buffer_t {
      for (int depth = 0; tensor && depth < 32; ++depth) {
        if (tensor->buffer)
          return tensor->buffer;
        tensor = tensor->view_src;
      }
      return nullptr;
    };
    for (int i = 0; i < ggml_graph_n_nodes(g.graph); ++i) {
      ggml_tensor *node = ggml_graph_node(g.graph, i);
      if (!node)
        continue;
      for (int j = 0; j < GGML_MAX_SRC; ++j) {
        ggml_tensor *src = node->src[j];
        if (!src)
          continue;
        const char *name = ggml_get_name(src);
        const std::string tensor_name = name ? name : "";
        // Operation results can inherit a source weight's display name
        // (the PLE path produces names such as "...weight (cont)" and
        // "...weight (reshaped)").  They are activation/intermediate
        // tensors, not static model-storage leaves, and are expected to be
        // allocated by the graph allocator.  Only GGML_OP_NONE tensors can
        // represent a missing pre-bound model weight here.
        if (src->op != GGML_OP_NONE)
          continue;
        const bool named_static_weight =
            tensor_name.find(".weight") != std::string::npos ||
            tensor_name.find(".bias") != std::string::npos ||
            tensor_name.find("_exps") != std::string::npos;
        if (!named_static_weight)
          continue;
        ggml_backend_buffer_t buffer = view_buffer(src);
        if (!buffer) {
          ++unbound_static_weights;
          if (unbound_static_bytes <= SIZE_MAX - ggml_nbytes(src))
            unbound_static_bytes += ggml_nbytes(src);
          if (unbound_static_weights <= 8)
            LOG_ERROR(
                "[GGML-QWEN-FULL] refusing graph allocation: unbound static "
                "weight name=%s bytes=%zu\n",
                tensor_name.c_str(), ggml_nbytes(src));
          continue;
        }
        if (ggml_backend_buffer_is_host(buffer) &&
            ggml_backend_sched_get_tensor_backend(g.sched, src) == g.cuda &&
            tensor_name.find("_exps") != std::string::npos) {
          ++misplaced_host_weights;
          if (misplaced_host_weights <= 8)
            LOG_ERROR(
                "[GGML-QWEN-FULL] refusing graph allocation: host expert "
                "weight assigned to CUDA name=%s\n",
                tensor_name.c_str());
        }
      }
    }
    if (unbound_static_weights > 0 || misplaced_host_weights > 0) {
      LOG_ERROR(
          "[GGML-QWEN-FULL] static binding validation failed: unbound=%d "
          "(%.2f GiB), misplaced_host_experts=%d; skipping unsafe allocator "
          "reserve\n",
          unbound_static_weights,
          static_cast<double>(unbound_static_bytes) /
              (1024.0 * 1024.0 * 1024.0),
          misplaced_host_weights);
      return false;
    }

    size_t free_b = 0, total_b = 0;
    int prev_device = -1;
    cudaGetDevice(&prev_device);
    cudaSetDevice(g.device);
    const cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
    if (prev_device >= 0)
      cudaSetDevice(prev_device);
    const long floor_mib = zeromoe::graphsettings::active_settings().tun.alloc_floor_mib.value;
    size_t kMinGraphAllocHeadroomBytes =
        floor_mib > 0 ? static_cast<size_t>(floor_mib) * 1024ull * 1024ull
                      : 1ull * 1024ull * 1024ull * 1024ull;
    if (!prefill_batch_fits(g))
      return false;
    if (err != cudaSuccess || free_b < kMinGraphAllocHeadroomBytes) {
      LOG_ERROR(
          "[GGML-QWEN-FULL] refusing graph allocator reserve: device %d "
          "free=%.2f GiB "
          "< %.2f GiB safety floor (device expert arena + dense arena already "
          "committed %.2f GiB) -- falling back to the legacy path\n",
          g.device,
          err == cudaSuccess
              ? static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0)
              : -1.0,
          static_cast<double>(kMinGraphAllocHeadroomBytes) /
              (1024.0 * 1024.0 * 1024.0),
          static_cast<double>(g.expert.capacity +
                              g.dense.capacity) /
              (1024.0 * 1024.0 * 1024.0));
      // Signal to a caller that wants one: THIS specific failure (scheduler
      // admission floor, not some other construction error) may be fixed by
      // shrinking device_expert_layers and rebuilding from scratch -- see
      // this flag's own comment for why init_device_expert_arena's existing
      // allow_layer_clamp retry doesn't already cover it (that check runs
      // BEFORE the scheduler's own workspace is known to be needed).
      if (err == cudaSuccess && g.device_expert_layers > 0 &&
          g.engine->family_ops.family != ModelFamily::Qwen)
        g_qwen4exp_build_graph_retry_smaller_expert_layers = true;
      return false;
    }
  }
  const double t_construction_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() -
                                       t_build_graph_start)
                                       .count();
  const auto t_alloc_start = std::chrono::steady_clock::now();
  for (const auto &entry : g.early_ready) {
    if (!entry.second->stage_target) continue;
    const auto producer = g.early_ready.find(entry.first - 1);
    GGML_ASSERT(producer != g.early_ready.end() && producer->second->prediction_marker &&
                producer->second->prediction_layer == entry.first);
    producer->second->stage_source = entry.second->stage_target;
  }
  if (!ggml_backend_sched_alloc_graph(g.sched, g.graph)) {
    size_t free_b = 0, total_b = 0;
    int prev_device = -1;
    cudaGetDevice(&prev_device);
    cudaSetDevice(g.device);
    const cudaError_t mem_err = cudaMemGetInfo(&free_b, &total_b);
    if (prev_device >= 0)
      cudaSetDevice(prev_device);
    LOG_ERROR("[GGML-QWEN-FULL] sched_alloc_graph failed: S=%d copies=%d "
              "free=%.2f/%.2f GiB\n",
              g.S, ggml_backend_sched_get_n_copies(g.sched),
              mem_err == cudaSuccess ? (double)free_b / (1 << 30) : -1.0,
              (double)total_b / (1 << 30));
    return false;
  }
  const double t_alloc_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() -
                                t_alloc_start)
                                .count();
  LOG_INFO("[GGML-QWEN-FULL-BUILD-TIME] node_construction=%.1fms "
           "(of which dense_cudaMemcpy=%.1fms/%d tensors, "
           "expert_cudaMemcpy=%.1fms/%ld calls, attn_block=%.1fms, "
           "moe_block=%.1fms [weight_lookup=%.1fms]) sched_alloc_graph=%.1fms\n",
           t_construction_ms, g.dense_upload_ms_total,
           g.dense.tensors, g.expert_upload_ms_total,
           g.expert_upload_calls, g.attn_construction_ms_total,
           g.moe_construction_ms_total, g.moe_weight_lookup_ms_total,
           t_alloc_ms);
  LOG_INFO("[GGML-QWEN-FULL-BUILD-WEIGHTS] split_calls=%.1fms "
           "load_full_weight=%.1fms metadata=%.1fms "
           "ram_source=%.1fms host_bind=%.1fms/%ld tensors "
           "device_bind=%.1fms/%ld tensors (H2D is reported above) "
           "vram_stage_alloc=%.1fms vram_file_read=%.1fms/%ld calls/%.2f GiB\n",
           g.expert_weight_split_ms_total,
           g.expert_weight_load_ms_total,
           g.expert_weight_meta_ms_total, g.expert_weight_source_ms_total,
           g.expert_weight_host_bind_ms_total,
           g.expert_weight_host_bind_calls,
           g.expert_weight_device_bind_ms_total,
           g.expert_weight_device_bind_calls,
           g.expert_vram_stage_alloc_ms_total,
           g.expert_vram_file_read_ms_total,
           g.expert_vram_file_read_calls,
           static_cast<double>(g.expert_vram_file_read_bytes) / (1024.0 * 1024.0 * 1024.0));
  g.graph_bytes = ggml_backend_sched_get_buffer_size(g.sched, g.cuda);
  dump_qwen_moe_layout(g);

  // The graph is only useful for performance if the scheduler keeps most of
  // the dependency chain on CUDA.  A high split count can otherwise hide a
  // CPU fallback for an op or a view/copy boundary, which recreates the
  // per-layer host orchestration that this graph is meant to remove.
  int cuda_nodes = 0;
  int cpu_nodes = 0;
  int other_nodes = 0;
  int backend_transitions = 0;
  ggml_backend_t previous_backend = nullptr;
  std::unordered_map<std::string, int> non_cuda_ops;
  for (int i = 0; i < ggml_graph_n_nodes(g.graph); ++i) {
    ggml_tensor *node = ggml_graph_node(g.graph, i);
    ggml_backend_t backend =
        ggml_backend_sched_get_tensor_backend(g.sched, node);
    if (backend == g.cuda) {
      ++cuda_nodes;
    } else if (backend == g.cpu) {
      ++cpu_nodes;
      ++non_cuda_ops[ggml_op_name(node->op)];
    } else {
      ++other_nodes;
      ++non_cuda_ops[backend ? ggml_backend_name(backend) : "NULL"];
    }
    if (previous_backend && backend != previous_backend)
      ++backend_transitions;
    previous_backend = backend;
  }
  LOG_INFO("[GGML-QWEN-FULL] scheduler nodes cuda=%d cpu=%d other=%d "
           "transitions=%d\n",
           cuda_nodes, cpu_nodes, other_nodes, backend_transitions);
  if (!non_cuda_ops.empty()) {
    std::string detail;
    for (const auto &entry : non_cuda_ops) {
      if (!detail.empty())
        detail += ", ";
      detail += entry.first + "=" + std::to_string(entry.second);
    }
    LOG_INFO("[GGML-QWEN-FULL] non-CUDA node ops: %s\n", detail.c_str());
  }
  LOG_INFO("[GGML-QWEN-FULL] graph built layers=%d nodes=%d splits=%d "
           "workspace=%.2f GiB\n",
           g.n_layers, ggml_graph_n_nodes(g.graph),
           ggml_backend_sched_get_n_splits(g.sched),
           static_cast<double>(g.graph_bytes) / (1024.0 * 1024.0 * 1024.0));
  const FullGraph &dense_arena_owner =
      g.dense_source_graph ? *g.dense_source_graph : g;
  LOG_INFO(
      "[GGML-QWEN-FULL] dense device arena used=%.2f/%.2f GiB; %d tensors\n",
      static_cast<double>(dense_arena_owner.dense.used) /
          (1024.0 * 1024.0 * 1024.0),
      static_cast<double>(dense_arena_owner.dense.capacity) /
          (1024.0 * 1024.0 * 1024.0),
      g.dense.tensors);
  if (g.device_expert_layers > 0) {
    const FullGraph &expert_arena_owner =
        g.expert_source_graph ? *g.expert_source_graph : g;
    const int resident_layers = device_expert_resident_layer_count(g);
    const int complete_records = resident_layers * c.n_experts;
    LOG_INFO(
        "[GGML-QWEN-FULL] device expert arena used=%.2f/%.2f GiB; "
        "%d complete layer(s), %d expert records, all 3 projections resident\n",
        static_cast<double>(expert_arena_owner.expert.used) /
            (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(expert_arena_owner.expert.capacity) /
            (1024.0 * 1024.0 * 1024.0),
        resident_layers, complete_records);
  }
  LOG_INFO(
      "[GGML-QWEN-FULL] host expert source=%.2f GiB graph-owned DDR copy; "
      "%.2f GiB aliased from preloaded DDR arena (%zu projection views)\n",
      static_cast<double>(g.host_weight_bytes) / (1024.0 * 1024.0 * 1024.0),
      static_cast<double>(g.host_ram_alias_bytes) / (1024.0 * 1024.0 * 1024.0),
      g.host_ram_alias_tensors);
  if (g.host_weight_bytes > 0) {
    LOG_INFO("[GGML-QWEN-FULL] host expert source pinned=%.2f GiB; "
             "pin failures=%zu\n",
             static_cast<double>(g.host_pinned_bytes) /
                 (1024.0 * 1024.0 * 1024.0),
             g.host_pin_failures);
  }
  LOG_INFO("[GGML-QWEN-FULL-MEM] host ledger=%.2f/%.2f GB; graph source="
           "%.2f GiB + context=%.2f MiB + owned-extra=%.2f MiB; device "
           "workspace=%.2f GiB (GPU, outside host_ram_gb)\n",
           (double)MemoryGuard::reserved_host_bytes() / 1.0e9,
           (double)MemoryGuard::host_budget_bytes() / 1.0e9,
           (double)g.host_weight_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)g.context_reservation_bytes / (1024.0 * 1024.0),
           (double)(g.host_weight_bytes > g.host_reservation_bytes
                        ? g.host_weight_bytes - g.host_reservation_bytes
                        : 0) /
               (1024.0 * 1024.0),
           (double)g.graph_bytes / (1024.0 * 1024.0 * 1024.0));
  if (Logger::instance().would_log(LogLevel::DEBUG)) {
    // Which operations make up the graph (kernel launches dominate a window's host time).
    std::map<std::string, int> ops;
    const int nn = ggml_graph_n_nodes(g.graph);
    int views = 0;
    for (int i = 0; i < nn; ++i) {
      ggml_tensor *n = ggml_graph_node(g.graph, i);
      if (n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW ||
          n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE) { ++views; continue; }
      ++ops[std::string(ggml_op_name(n->op)) + (n->op == GGML_OP_UNARY ? std::string("/") + ggml_unary_op_name(ggml_get_unary_op(n)) : std::string())];
    }
    std::vector<std::pair<int, std::string>> sorted;
    for (const auto &kv : ops) sorted.emplace_back(kv.second, kv.first);
    std::sort(sorted.rbegin(), sorted.rend());
    std::string line;
    for (size_t i = 0; i < sorted.size() && i < 16; ++i) line += " " + sorted[i].second + "=" + std::to_string(sorted[i].first);
    LOG_DEBUG("[GRAPH-OPS] %s S=%d: %d nodes (%d view-only):%s\n", g.decode_mode ? "decode" : "prefill", g.S, nn, views, line.c_str());
  }
  g.ready = true;
  return true;
}

namespace {
struct PrefillStateCarry {
  void *data = nullptr;
  size_t capacity = 0;
  int pos_end = -1;
  const StreamingEngine *engine = nullptr;
} g_state_carry;

// Pairs every recurrent input of a prefill graph with the output that continues it, in carry-buffer order.
bool recurrent_state_pairs(const FullGraph &g, std::vector<std::pair<ggml_tensor *, ggml_tensor *>> &pairs,
                           size_t &bytes) {
  const size_t n = g.gdn_layers.size();
  if (g.gdn_hist_storage.size() != n || g.gdn_state_storage.size() != n || g.gdn_hist_out.size() != n ||
      g.gdn_state_out.size() != n)
    return false;
  bytes = 0;
  for (size_t i = 0; i < n; ++i) {
    pairs.emplace_back(g.gdn_hist_storage[i], g.gdn_hist_out[i]);
    pairs.emplace_back(g.gdn_state_storage[i], g.gdn_state_out[i]);
  }
  for (const auto &[in, out] : pairs) {
    if (!in || !out || !in->data || !out->data || !ggml_is_contiguous(in) || !ggml_is_contiguous(out) ||
        ggml_nbytes(in) != ggml_nbytes(out))
      return false;
    bytes += ggml_nbytes(in);
  }
  return true;
}
} // namespace

bool prefill_state_carry_load(FullGraph &g, int pos_base) {
  if (!g.prefill_device_state_inputs)
    return true;
  std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs;
  size_t bytes = 0;
  // Outputs are only allocated once the graph is; the inputs alone decide the zero start.
  if (pos_base != 0) {
    if (!recurrent_state_pairs(g, pairs, bytes) || g_state_carry.engine != g.engine ||
        g_state_carry.pos_end != pos_base || g_state_carry.capacity < bytes) {
      LOG_ERROR("[GGML-QWEN-FULL] no recurrent state for a prefill chunk at position %d (held: %d)\n", pos_base,
                g_state_carry.pos_end);
      return false;
    }
  }
  cudaError_t err = cudaSetDevice(g.device);
  size_t offset = 0;
  if (pos_base == 0) {
    for (const auto *tensors : {&g.gdn_hist_storage, &g.gdn_state_storage})
      for (ggml_tensor *in : *tensors)
        if (err == cudaSuccess)
          err = cudaMemset(in->data, 0, ggml_nbytes(in));
  } else {
    for (const auto &[in, out] : pairs) {
      if (err == cudaSuccess)
        err = cudaMemcpy(in->data, static_cast<const char *>(g_state_carry.data) + offset, ggml_nbytes(in),
                         cudaMemcpyDefault);
      offset += ggml_nbytes(in);
    }
  }
  if (err == cudaSuccess)
    err = cudaDeviceSynchronize();
  return err == cudaSuccess;
}

bool prefill_state_carry_save(FullGraph &g, int pos_end) {
  if (!g.prefill_device_state_inputs)
    return true;
  g_state_carry.pos_end = -1;
  std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs;
  size_t bytes = 0;
  if (!recurrent_state_pairs(g, pairs, bytes) || cudaSetDevice(g.device) != cudaSuccess)
    return false;
  if (g_state_carry.capacity < bytes) {
    prefill_state_carry_release();
    if (cudaMalloc(&g_state_carry.data, bytes) != cudaSuccess)
      return false;
    g_state_carry.capacity = bytes;
  }
  size_t offset = 0;
  for (const auto &[in, out] : pairs) {
    if (cudaMemcpy(static_cast<char *>(g_state_carry.data) + offset, out->data, ggml_nbytes(out), cudaMemcpyDefault) !=
        cudaSuccess)
      return false;
    offset += ggml_nbytes(out);
  }
  if (cudaDeviceSynchronize() != cudaSuccess)
    return false;
  g_state_carry.pos_end = pos_end;
  g_state_carry.engine = g.engine;
  return true;
}

void prefill_state_carry_release() {
  if (g_state_carry.data)
    cudaFree(g_state_carry.data);
  g_state_carry = {};
}

bool sync_prefill_recurrent_state_to_host(FullGraph &g) {
  if (g.decode_mode || !g.ready || !g.engine)
    return false;
  StreamingEngine &engine = *g.engine;
  const size_t state_n = static_cast<size_t>(g.gdn_hd) * g.gdn_hd * g.Hv_gdn;
  const size_t hist_n = static_cast<size_t>(g.d_conv - 1) * g.conv_dim;
  std::vector<float> native_state(state_n);
  for (size_t index = 0; index < g.gdn_layers.size(); ++index) {
    const int layer = g.gdn_layers[index];
    if (index >= g.gdn_state_out.size() || index >= g.gdn_hist_out.size() ||
        layer < 0 ||
        layer >= static_cast<int>(engine.qwen4exp_recur_state.size()) ||
        layer >= static_cast<int>(engine.qwen4exp_conv_history.size()) ||
        engine.qwen4exp_recur_state[layer].size() != state_n ||
        engine.qwen4exp_conv_history[layer].size() != hist_n)
      return false;
    ggml_backend_tensor_get(g.gdn_state_out[index], native_state.data(), 0,
                            state_n * sizeof(float));
    gdn_state_transpose_host(engine.qwen4exp_recur_state[layer].data(),
                             native_state.data(), g.gdn_hd, g.Hv_gdn);
    ggml_backend_tensor_get(g.gdn_hist_out[index],
                            engine.qwen4exp_conv_history[layer].data(), 0,
                            hist_n * sizeof(float));
  }
  g.prefill_host_state_deferred = false;
  return true;
}

bool sync_decode_state_to_host(FullGraph &g) {
  if (!g.decode_mode || !g.ready || !g.engine)
    return true;
  StreamingEngine &engine = *g.engine;
  const size_t state_n = static_cast<size_t>(g.gdn_hd) * g.gdn_hd * g.Hv_gdn;
  const size_t hist_n = static_cast<size_t>(g.d_conv - 1) * g.conv_dim;
  for (size_t i = 0; i < g.gdn_layers.size(); ++i) {
    const int l = g.gdn_layers[i];
    if (i >= g.gdn_state_storage.size() || i >= g.gdn_hist_storage.size() ||
        l < 0 || l >= static_cast<int>(engine.qwen4exp_recur_state.size()) ||
        l >= static_cast<int>(engine.qwen4exp_conv_history.size()) ||
        engine.qwen4exp_recur_state[l].size() != state_n ||
        engine.qwen4exp_conv_history[l].size() != hist_n)
      return false;
    // gdn_state_storage is native layout (it feeds the decode self-loop
    // directly); qwen4exp_recur_state is host-legacy layout for legacy CPU
    // consumption. See gdn_state_transpose_host.
    std::vector<float> native_state(state_n);
    ggml_backend_tensor_get(g.gdn_state_storage[i], native_state.data(), 0,
                            state_n * sizeof(float));
    gdn_state_transpose_host(engine.qwen4exp_recur_state[l].data(),
                             native_state.data(), g.gdn_hd, g.Hv_gdn);
    ggml_backend_tensor_get(g.gdn_hist_storage[i],
                            engine.qwen4exp_conv_history[l].data(), 0,
                            hist_n * sizeof(float));
  }
  const size_t row = static_cast<size_t>(g.Hkv) * g.hd;
  const int rows = std::min(std::max(0, g.decode_last_pos + 1), g.kv_capacity);
  const size_t kv_device_head_stride =
      static_cast<size_t>(g.kv_capacity) * g.hd;
  // Decode KV is stored F16; the legacy host attention cache is F32.
  const bool kv_f16 = !g.kv_state_k.empty() &&
                      g.kv_state_k.front()->type == GGML_TYPE_F16;
  const size_t kv_elem_bytes = kv_f16 ? sizeof(ggml_fp16_t) : sizeof(float);
  const size_t kv_head_bytes = static_cast<size_t>(rows) * g.hd * kv_elem_bytes;
  for (size_t i = 0; i < g.kv_layers.size(); ++i) {
    const int l = g.kv_layers[i];
    if (i >= g.kv_state_k.size() || i >= g.kv_state_v.size() || l < 0 ||
        l >= static_cast<int>(engine.Kc.size()) ||
        l >= static_cast<int>(engine.Vc.size()) || !engine.Kc[l] ||
        !engine.Vc[l])
      return false;
    if (kv_head_bytes > 0) {
      // Device KV state is head-major [head, position, head_dim], while the
      // host attention cache is position-major [position, head, head_dim].
      // Unpack each head's prefix instead of copying a flattened prefix with
      // the wrong head/position order.
      std::vector<float> head_rows(static_cast<size_t>(rows) * g.hd);
      std::vector<ggml_fp16_t> head_rows_f16;
      if (kv_f16)
        head_rows_f16.resize(static_cast<size_t>(rows) * g.hd);
      const int64_t head_elems = static_cast<int64_t>(rows) * g.hd;
      auto read_head = [&](ggml_tensor *src, int h, float *dst) {
        const size_t byte_offset =
            static_cast<size_t>(h) * kv_device_head_stride * kv_elem_bytes;
        if (kv_f16) {
          ggml_backend_tensor_get(src, head_rows_f16.data(), byte_offset,
                                  kv_head_bytes);
          ggml_fp16_to_fp32_row(head_rows_f16.data(), dst, head_elems);
        } else {
          ggml_backend_tensor_get(src, dst, byte_offset, kv_head_bytes);
        }
      };
      for (int h = 0; h < g.Hkv; ++h) {
        read_head(g.kv_state_k[i], h, head_rows.data());
        for (int p = 0; p < rows; ++p)
          std::memcpy(engine.Kc[l] + static_cast<size_t>(p) * row +
                          static_cast<size_t>(h) * g.hd,
                      head_rows.data() + static_cast<size_t>(p) * g.hd,
                      static_cast<size_t>(g.hd) * sizeof(float));
        read_head(g.kv_state_v[i], h, head_rows.data());
        for (int p = 0; p < rows; ++p)
          std::memcpy(engine.Vc[l] + static_cast<size_t>(p) * row +
                          static_cast<size_t>(h) * g.hd,
                      head_rows.data() + static_cast<size_t>(p) * g.hd,
                      static_cast<size_t>(g.hd) * sizeof(float));
      }
    }
  }
  if (g.ple_layer >= 0 && g.ple_hist_storage) {
    const auto &c = engine.model_file.architecture_config;
    const size_t ple_n = static_cast<size_t>(c.ple_conv_kernel - 1) *
                         c.ple_ngram_size * g.HC * g.D;
    if (g.ple_layer >= static_cast<int>(engine.qwen4exp_ple_conv_history.size()) ||
        engine.qwen4exp_ple_conv_history[g.ple_layer].size() != ple_n)
      return false;
    ggml_backend_tensor_get(g.ple_hist_storage,
                            engine.qwen4exp_ple_conv_history[g.ple_layer].data(),
                            0, ple_n * sizeof(float));
  }
  g.decode_host_state_dirty = false;
  return true;
}

// Build the state-address table used when the next decode graph follows a
// completed full-graph prefill.  GDN and PLE recurrent outputs have identical
// shapes in the prefill and decode graphs, so their already-computed CUDA
// storage can be bound directly.  Prefill KV outputs cover only S rows while
// decode allocates the full context capacity; reserve null entries for those
// tensors so new_device_state_tensor() allocates them normally.
bool prepare_prefill_state_handoff(FullGraph &source) {
  source.state_handoff_ready = false;
  source.state_handoff_addrs.clear();
  source.state_handoff_buffers.clear();
  source.state_handoff_cursor = 0;
  source.state_handoff_tensors.clear();
  if (source.decode_mode || !source.sched || !source.graph ||
      source.gdn_layers.empty())
    return false;

  const auto &c = source.engine->model_file.architecture_config;
  size_t gdn_index = 0;
  size_t kv_index = 0;
  size_t compatible = 0;
  size_t expected = 0;
  auto add = [&](ggml_tensor *t, bool compatible_shape) {
    ggml_backend_buffer_t buffer = nullptr;
    for (ggml_tensor *storage = t; storage; storage = storage->view_src) {
      if (storage->buffer) {
        buffer = storage->buffer;
        break;
      }
    }
    if (compatible_shape)
      ++expected;
    if (compatible_shape && t && t->data && buffer &&
        ggml_is_contiguous(t) && !ggml_backend_buffer_is_host(buffer)) {
      source.state_handoff_addrs.push_back(t->data);
      source.state_handoff_buffers.push_back(buffer);
      ++compatible;
    } else {
      source.state_handoff_addrs.push_back(nullptr);
      source.state_handoff_buffers.push_back(nullptr);
    }
  };

  for (int layer = 0; layer < source.n_layers; ++layer) {
    if (layer == source.ple_layer)
      add(source.ple_hist_out, true);
    if (qwen4exp_is_gdn_layer(c, layer)) {
      if (gdn_index >= source.gdn_state_out.size() ||
          gdn_index >= source.gdn_hist_out.size())
        return false;
      add(source.gdn_hist_out[gdn_index], true);
      add(source.gdn_state_out[gdn_index], true);
      ++gdn_index;
    } else {
      // Decode KV tensors are larger than prefill KV tensors.  Keep the
      // source position in the table, but force private decode allocation.
      if (kv_index >= source.kv_k.size() || kv_index >= source.kv_v.size())
        return false;
      add(nullptr, false);
      add(nullptr, false);
      ++kv_index;
    }
  }
  if (compatible == 0 || compatible != expected ||
      source.state_handoff_addrs.size() !=
                              source.state_handoff_buffers.size()) {
    source.state_handoff_addrs.clear();
    source.state_handoff_buffers.clear();
    LOG_WARN("[GGML-QWEN-FULL-STATE-HANDOFF] unavailable: %zu/%zu "
             "recurrent/PLE tensors have contiguous device storage; "
             "using host readback\n", compatible, expected);
    return false;
  }
  source.state_handoff_ready = true;
  LOG_INFO("[GGML-QWEN-FULL-DECODE] prefill state handoff: %zu/%zu "
           "recurrent/PLE tensors alias the completed prefill graph; KV "
           "state remains decode-owned\n",
           compatible, source.state_handoff_addrs.size());
  return true;
}

} // namespace qwen4exp_graph

#endif // ZEROMOE_USE_GGML_CUDA
