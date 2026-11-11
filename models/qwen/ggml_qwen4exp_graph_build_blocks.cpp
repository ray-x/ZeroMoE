// Qwen4Exp full graph: Graph building blocks: hyper-connection mix/combine, shared expert, GDN,
// full attention (prefill / decode), PLE embedding.
//
// Split out of the former single-file ggml_qwen4exp_graph.cpp; shared
// declarations live in ggml_qwen4exp_graph_internal.hpp.

#include "ggml_qwen4exp_graph_internal.hpp"
#include "full_graph_boundary_probe.hpp"

#include <cstdlib>
#include <map>

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "qwen4exp_graph_ops.hpp"

using namespace qwen4exp_graph;

namespace qwen4exp_graph {

ggml_tensor *hc_mix(FullGraph &g, ggml_context *ctx, ggml_tensor *x,
                    ggml_tensor *norm, ggml_tensor *down, ggml_tensor *up,
                    ggml_tensor *inject, ggml_tensor **inject_out) {
  return qwen4exp_ops::hc_mix(
      {g.D, g.HC, g.S, g.engine->model_file.architecture_config.eps},
      ctx, x, norm, down, up, inject, inject_out);
}

ggml_tensor *hc_combine(FullGraph &g, ggml_context *ctx, ggml_tensor *residual,
                        ggml_tensor *block, ggml_tensor *inject) {
  return qwen4exp_ops::hc_combine(
      {g.D, g.HC, g.S, g.engine->model_file.architecture_config.eps},
      ctx, residual, block, inject);
}

ggml_tensor *build_shared(FullGraph &g, ggml_context *ctx, ggml_tensor *cur,
                          int layer, ggml_tensor *gate, ggml_tensor *up,
                          ggml_tensor *down, ggml_tensor *scalar_gate) {
  (void)g;
  (void)layer;
  return qwen4exp_ops::shared_expert(ctx, cur, gate, up, down, scalar_gate);
}

// ggml-cuda's gated_delta_net kernel reads AND writes its per-head recurrent
// state in one fixed physical layout: M[col][i] = S[i][col] (col=v slower,
// i=k faster; see ggml-cuda/gated_delta_net.cu's own comment). This is the
// only layout the op ever accepts as input, so any device-resident state
// that round-trips straight back into the op (the full-graph decode
// self-loop) must stay in this "native" layout untouched.
//
// This codebase's own legacy CPU step (qwen4exp_gdn_delta_step) uses the
// opposite convention, st[k*hd+v] (k slower, v faster) -- i.e. exactly the
// per-head TRANSPOSE of the native layout. Converting between the two is a
// per-head square-matrix transpose, which is its own inverse, so the same
// helper handles both directions: legacy-in-for-native-consumption and
// native-out-for-legacy-consumption.
void gdn_state_transpose_host(float *dst, const float *src, int hd, int Hv) {
  for (int h = 0; h < Hv; ++h) {
    const float *s = src + static_cast<size_t>(h) * hd * hd;
    float *d = dst + static_cast<size_t>(h) * hd * hd;
    for (int a = 0; a < hd; ++a)
      for (int b = 0; b < hd; ++b)
        d[a * hd + b] = s[b * hd + a];
  }
}

ggml_tensor *build_gdn(FullGraph &g, ggml_context *ctx, ggml_tensor *cur,
                       int layer, ggml_tensor *w_qkv, ggml_tensor *w_gate,
                       ggml_tensor *w_alpha, ggml_tensor *w_beta,
                       ggml_tensor *w_dt, ggml_tensor *w_a, ggml_tensor *w_conv,
                       ggml_tensor *w_norm, ggml_tensor *w_out,
                       ggml_tensor *hist_in, ggml_tensor *state_in,
                       ggml_tensor **state_out, ggml_tensor **hist_out) {
  const bool qkv_cast_f32 =
      !g.decode_mode &&
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_GDN_QKV_CAST_F32");
  ggml_tensor *qkv_weight = w_qkv;
  if (qkv_cast_f32) {
    ggml_tensor *row_ids_f32 =
        ggml_arange(ctx, 0.0f, static_cast<float>(w_qkv->ne[1]), 1.0f);
    ggml_tensor *row_ids = row_ids_f32
                               ? ggml_cast(ctx, row_ids_f32, GGML_TYPE_I32)
                               : nullptr;
    if (!row_ids)
      return nullptr;
    qkv_weight = ggml_get_rows(ctx, w_qkv, row_ids);
  }
  if (!qkv_weight)
    return nullptr;
  ggml_tensor *qkv = ggml_mul_mat(ctx, qkv_weight, cur);
  if (qkv_cast_f32 && !ggml_prec_set_acc(qkv, GGML_PREC_F32))
    return nullptr;
  // The Qwen4Exp CUDA MMQ Q5_K path quantizes prefill activations to Q8.
  // An opt-in F32 precision request routes this one projection through the
  // CUDA backend's F32 cuBLAS path; keep the default fast MMQ path unchanged.
  const char *qkv_cpu_prefill =
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_GDN_QKV_CPU_PREFILL");
  const char *qkv_cpu_max_layer =
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_GDN_QKV_CPU_PREFILL_MAX_LAYER");
  const bool qkv_cpu_selected =
      !qkv_cast_f32 && !g.decode_mode && qkv_cpu_prefill && g.sched &&
      g.cpu &&
      (!qkv_cpu_max_layer || layer <= std::atoi(qkv_cpu_max_layer));
  if (qkv_cpu_selected) {
    ggml_backend_sched_set_tensor_backend(g.sched, qkv, g.cpu);
  } else {
    const char *qkv_cublas_f32 =
        zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_GDN_QKV_CUBLAS_F32");
    const char *qkv_cublas_max_layer =
        zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_GDN_QKV_CUBLAS_F32_MAX_LAYER");
    if (!qkv_cast_f32 && qkv_cublas_f32 &&
        (!qkv_cublas_max_layer || layer <= std::atoi(qkv_cublas_max_layer))) {
      ggml_mul_mat_set_prec(qkv, GGML_PREC_F32);
    }
  }
  auto diag = [&](const char *label, ggml_tensor *value) {
    if (!value || !g.graph || !qwen_probe_dump_enabled_for_layer(layer))
      return;
    const std::string name = "qwen35_" + std::string(label) + "_" +
                             std::to_string(layer);
    ggml_set_name(value, name.c_str());
    ggml_set_output(value);
    ggml_build_forward_expand(g.graph, value);
    g.gdn_probe_taps.emplace_back(layer, label, value);
  };
  diag("gdn_input", cur);
  // These snapshots are deliberately taken before and inside the GDN node.
  // The existing attention-output dump only tells us that the discrepancy is
  // present after the recurrent block; these boundaries separate qkv GEMM,
  // convolution, GDN/state update, and the final output projection.
  diag("gdn_qkv", qkv);
  ggml_tensor *z = ggml_mul_mat(ctx, w_gate, cur);
  diag("gdn_z", z);
  ggml_tensor *alpha = ggml_mul_mat(ctx, w_alpha, cur);
  diag("gdn_alpha", alpha);
  ggml_tensor *beta_raw = ggml_mul_mat(ctx, w_beta, cur);
  diag("gdn_beta_raw", beta_raw);
  ggml_tensor *glog =
      ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, w_dt)), w_a);
  diag("gdn_decay", glog);
  ggml_tensor *beta = ggml_sigmoid(ctx, beta_raw);
  diag("gdn_beta", beta);

  // Materialize the transpose first so the concat sees two contiguous inputs.
  // Concatenating the *view* (ggml_concat(hist, transpose(qkv), 0)) made the
  // generic concat_non_cont kernel walk the transposed source with a stride,
  // which measured 6.4 ms per layer (235 ms over 37 calls) for ~384 MB.
  ggml_tensor *qkv_t = ggml_cont(ctx, ggml_transpose(ctx, qkv));
  if (!qkv_t)
    return nullptr;
  ggml_tensor *conv_in = ggml_concat(ctx, hist_in, qkv_t, 0);
  if (!conv_in)
    return nullptr;
  diag("gdn_conv_in", conv_in);
  ggml_tensor *conv = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, w_conv));
  diag("gdn_conv", conv);
  const size_t row = ggml_row_size(GGML_TYPE_F32, g.conv_dim);
  ggml_tensor *q =
      ggml_view_4d(ctx, conv, g.gdn_hd, g.Hk_gdn, g.S, 1,
                   ggml_row_size(GGML_TYPE_F32, g.gdn_hd), row, row * g.S, 0);
  ggml_tensor *k =
      ggml_view_4d(ctx, conv, g.gdn_hd, g.Hk_gdn, g.S, 1,
                   ggml_row_size(GGML_TYPE_F32, g.gdn_hd), row, row * g.S,
                   ggml_row_size(GGML_TYPE_F32, g.key_dim));
  ggml_tensor *v =
      ggml_view_4d(ctx, conv, g.gdn_hd, g.Hv_gdn, g.S, 1,
                   ggml_row_size(GGML_TYPE_F32, g.gdn_hd), row, row * g.S,
                   ggml_row_size(GGML_TYPE_F32, 2 * g.key_dim));
  // Match llama.cpp's build_gdn_l2_norm op sequence. The mathematically
  // equivalent GGML_OP_L2_NORM has a different reduction/rounding path and
  // introduces a small Q/K drift before the routed expert matmuls.
  const float eps = g.engine->model_file.architecture_config.eps;
  const float q_norm_n = static_cast<float>(q->ne[0]);
  const float k_norm_n = static_cast<float>(k->ne[0]);
  q = ggml_scale(ctx, ggml_rms_norm(ctx, q, eps / q_norm_n),
                 1.0f / std::sqrt(q_norm_n));
  k = ggml_scale(ctx, ggml_rms_norm(ctx, k, eps / k_norm_n),
                 1.0f / std::sqrt(k_norm_n));
  diag("gdn_q_norm", q);
  diag("gdn_k_norm", k);
  diag("gdn_v", v);
  glog = ggml_reshape_4d(ctx, glog, 1, g.Hv_gdn, g.S, 1);
  beta = ggml_reshape_4d(ctx, beta, 1, g.Hv_gdn, g.S, 1);
  diag("gdn_state_in", state_in);
  const size_t hd_row = ggml_row_size(GGML_TYPE_F32, g.gdn_hd);
  const size_t value_row = ggml_row_size(GGML_TYPE_F32, g.value_dim);
  const size_t state_row = ggml_row_size(GGML_TYPE_F32, g.gdn_hd * g.gdn_hd);
  ggml_tensor *gdn = nullptr;
  ggml_tensor *core = nullptr;
  ggml_tensor *state_raw = nullptr;
  if (g.decode_mode && g.S > 1) {
    // Decode window: S chained single-token ops, exactly what S ordinary
    // decode steps compute, keeping each intermediate state so a prefix of the
    // window can be committed without replaying it.
    auto token_view = [&](ggml_tensor *t, int i) {
      return ggml_view_4d(ctx, t, t->ne[0], t->ne[1], 1, 1, t->nb[1], t->nb[2],
                          t->nb[3], static_cast<size_t>(i) * t->nb[2]);
    };
    ggml_tensor *prev = state_in;
    std::vector<ggml_tensor *> snaps;
    for (int i = 0; i < g.S; ++i) {
      ggml_tensor *one = ggml_gated_delta_net(
          ctx, token_view(q, i), token_view(k, i), token_view(v, i),
          token_view(glog, i), token_view(beta, i), prev, 1);
      ggml_tensor *core_i = ggml_cont(
          ctx, ggml_view_4d(ctx, one, g.gdn_hd, g.Hv_gdn, 1, 1, hd_row,
                            value_row, value_row, 0));
      core = core ? ggml_concat(ctx, core, core_i, 2) : core_i;
      state_raw = ggml_view_4d(ctx, one, g.gdn_hd, g.gdn_hd, g.Hv_gdn, 1, hd_row,
                               state_row, state_row * g.Hv_gdn,
                               static_cast<size_t>(g.value_dim) * sizeof(float));
      if (i + 1 < g.S) {
        ggml_set_output(one);
        ggml_build_forward_expand(g.graph, one);
        snaps.push_back(state_raw);
      }
      prev = state_raw;
    }
    g.window_gdn_states.push_back(std::move(snaps));
    ggml_set_output(conv_in);
    ggml_build_forward_expand(g.graph, conv_in);
    g.window_conv_in.push_back(conv_in);
    gdn = core;
  } else {
    gdn = ggml_gated_delta_net(ctx, q, k, v, glog, beta, state_in, 1);
    core = ggml_view_4d(ctx, gdn, g.gdn_hd, g.Hv_gdn, g.S, 1, hd_row,
                        value_row, value_row * g.S, 0);
    state_raw = ggml_view_4d(
        ctx, gdn, g.gdn_hd, g.gdn_hd, g.Hv_gdn, 1, hd_row, state_row,
        state_row * g.Hv_gdn,
        static_cast<size_t>(g.value_dim) * g.S * sizeof(float));
  }
  diag("gdn_output", gdn);
  diag("gdn_core", core);
  // *state_out is kept in the op's own NATIVE layout (ne[0]=k, ne[1]=v; see
  // the gdn_state_transpose_host comment above) because the full-graph
  // decode self-loop feeds this same tensor straight back into
  // ggml_gated_delta_net as next-token's state_in with no host round trip.
  // Any host-facing consumer (legacy CPU decode, cross-request state
  // persistence) must convert with gdn_state_transpose_host at the host
  // boundary instead of receiving a transposed tensor from here -- a
  // transpose baked in here only benefits the host path and silently
  // breaks the device-resident self-loop instead (this was the actual bug:
  // wrong values from the second decode token onward).
  // Qwen's decode graph can feed this contiguous snapshot view directly to a
  // cache CPY. ggml-cuda recognizes the GATED_DELTA_NET -> VIEW -> CPY pattern
  // and writes the recurrent snapshot into the persistent state buffer from
  // the GDN kernel. Wrapping it in CONT forces an extra full-state D2D copy
  // and prevents that fusion. Keep the historical materialization for the
  // Qwen4Exp/HC path, which also exposes this state to host consumers.
  // Qwen decode feeds this view directly into the persistent cache copy so
  // GGML can fuse GDN -> VIEW -> CPY. Prefill must own only the small final
  // state snapshot: keeping this view as a graph output retains the full
  // sequence-sized GDN result until the late output roots are expanded.
  *state_out = g.engine->family_ops.family == ModelFamily::Qwen &&
                       g.decode_mode
                   ? state_raw
                   : ggml_cont(ctx, state_raw);
  diag("gdn_state_out", *state_out);
  zeromoe::graph::capture_full_graph_boundary(g, layer, "gdn_state_out",
                                              *state_out);
  ggml_tensor *norm = ggml_mul(
      ctx,
      ggml_rms_norm(ctx, core, g.engine->model_file.architecture_config.eps),
      w_norm);
  diag("gdn_norm", norm);
  ggml_tensor *z4 = ggml_reshape_4d(ctx, z, g.gdn_hd, g.Hv_gdn, g.S, 1);
  // Qwen3.5's GatedDeltaNet output uses SiLU(z); Qwen4Exp uses sigmoid(z).
  // The recurrent-state and projection math remains shared between families.
  ggml_tensor *z_gate =
      g.engine->family_ops.family == ModelFamily::Qwen
          ? ggml_silu(ctx, z4)
          : ggml_sigmoid(ctx, z4);
  ggml_tensor *gated = ggml_mul(ctx, norm, z_gate);
  diag("gdn_gated", gated);
  ggml_tensor *out_input = ggml_reshape_2d(ctx, gated, g.value_dim, g.S);
  ggml_tensor *out = ggml_mul_mat(ctx, w_out, out_input);
  diag("gdn_output_projection", out);
  ggml_tensor *history_view =
      ggml_view_3d(ctx, conv_in, g.d_conv - 1, g.conv_dim, 1,
                   conv_in->nb[1], conv_in->nb[2],
                   ggml_row_size(conv_in->type, g.S));
  // Qwen cache writeback copies this strided history view directly into its
  // persistent CUDA state tensor, matching llama.cpp's build_conv_state path.
  // CONT followed by CPY materializes the same 96 KiB history twice per GDN
  // layer and decode token.
  *hist_out = g.engine->family_ops.family == ModelFamily::Qwen &&
                      g.decode_mode
                  ? history_view
                  : ggml_cont(ctx, history_view);
  // Prefill exports one short recurrent snapshot per layer. Expand its copies
  // now, while this layer is being built, instead of appending all snapshots
  // after the final logits root. In particular, hist_out is a small CONT of a
  // tail view into conv_in; delaying that CONT keeps every layer's full prompt
  // QKV/conv concatenation live until graph end.
  if (!g.decode_mode && g.graph) {
    for (ggml_tensor *snapshot : {*hist_out, *state_out}) {
      if (!snapshot)
        return nullptr;
      ggml_set_output(snapshot);
      ggml_build_forward_expand(g.graph, snapshot);
    }
  }
  zeromoe::graph::capture_full_graph_boundary(g, layer, "gdn_hist_out",
                                              *hist_out);
  (void)layer;
  return out;
}

ggml_tensor *build_full_attention(FullGraph &g, ggml_context *ctx,
                                  ggml_tensor *cur, int layer, ggml_tensor *w_q,
                                  ggml_tensor *w_k, ggml_tensor *w_v,
                                  ggml_tensor *w_qn, ggml_tensor *w_kn,
                                  ggml_tensor *w_o, ggml_tensor **k_cache,
                                  ggml_tensor **v_cache) {
  ggml_tensor *qfull = ggml_mul_mat(ctx, w_q, cur);
  auto diag = [&](const char *label, ggml_tensor *value) {
    if (!value || !g.graph || !qwen_probe_dump_enabled_for_layer(layer))
      return;
    const std::string name = "qwen35_" + std::string(label) + "_" +
                             std::to_string(layer);
    ggml_set_name(value, name.c_str());
    ggml_set_output(value);
    ggml_build_forward_expand(g.graph, value);
    g.gdn_probe_taps.emplace_back(layer, label, value);
  };
  diag("full_qg_proj", qfull);
  ggml_tensor *q =
      ggml_view_3d(ctx, qfull, g.hd, g.H, g.S, sizeof(float) * g.hd * 2,
                   sizeof(float) * g.hd * 2 * g.H, 0);
  diag("full_q_view", q);
  q = ggml_mul(
      ctx, ggml_rms_norm(ctx, q, g.engine->model_file.architecture_config.eps),
      w_qn);
  diag("full_q_norm", q);
  ggml_tensor *k =
      ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_k, cur), g.hd, g.Hkv, g.S);
  k = ggml_mul(
      ctx, ggml_rms_norm(ctx, k, g.engine->model_file.architecture_config.eps),
      w_kn);
  diag("full_k_norm", k);
  ggml_tensor *v =
      ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_v, cur), g.hd, g.Hkv, g.S);
  diag("full_v", v);
  const int n_rot = g.engine->model_file.architecture_config.rope_n_rot > 0
                        ? g.engine->model_file.architecture_config.rope_n_rot
                        : g.hd;
  // Qwen3.5/3.6 uses IMRoPE with model-provided sections and four position
  // lanes, even for text-only inputs. The section pattern changes which head
  // dimensions rotate together; collapsing it to NEOX produced a measurable
  // divergence at the first full-attention layer. Qwen4Exp retains its
  // separate NEOX path. Use the checkpoint's rope.freq_base (10,000,000),
  // rather than ggml_rope()'s generic 10,000 default.
  const float rope_freq_base =
      g.engine->model_file.get_config_float("rope.freq_base", 10000.0f);
  const auto &rope_c = g.engine->model_file.architecture_config;
  if (g.position_ids_per_token == 4) {
    if (rope_c.rope_sections.size() != 4)
      return nullptr;
    int sections[GGML_MROPE_SECTIONS];
    for (size_t i = 0; i < GGML_MROPE_SECTIONS; ++i)
      sections[i] = static_cast<int>(rope_c.rope_sections[i]);
    q = ggml_rope_multi(ctx, q, g.positions, nullptr, n_rot, sections,
                        GGML_ROPE_TYPE_IMROPE, rope_c.rope_n_ctx_orig,
                        rope_freq_base, rope_c.rope_freq_scale,
                        rope_c.rope_ext_factor, rope_c.rope_attn_factor,
                        32.0f, 1.0f);
    k = ggml_rope_multi(ctx, k, g.positions, nullptr, n_rot, sections,
                        GGML_ROPE_TYPE_IMROPE, rope_c.rope_n_ctx_orig,
                        rope_freq_base, rope_c.rope_freq_scale,
                        rope_c.rope_ext_factor, rope_c.rope_attn_factor,
                        32.0f, 1.0f);
  } else {
    q = ggml_rope_ext(ctx, q, g.positions, nullptr, n_rot,
                      GGML_ROPE_TYPE_NEOX, rope_c.rope_n_ctx_orig,
                      rope_freq_base, rope_c.rope_freq_scale,
                      rope_c.rope_ext_factor, rope_c.rope_attn_factor, 32.0f,
                      1.0f);
    k = ggml_rope_ext(ctx, k, g.positions, nullptr, n_rot,
                      GGML_ROPE_TYPE_NEOX, rope_c.rope_n_ctx_orig,
                      rope_freq_base, rope_c.rope_freq_scale,
                      rope_c.rope_ext_factor, rope_c.rope_attn_factor, 32.0f,
                      1.0f);
  }
  diag("full_q_rope", q);
  diag("full_k_rope", k);
  // The host dense KV cache stores the same normalized and rotated K/V values
  // that llama.cpp's graph writes to its cache.  Keep these F32 tensors before the
  // layout-only permute/cast used by flash attention.
  if (k_cache)
    *k_cache = k;
  if (v_cache)
    *v_cache = v;
  if (g.pos_base > 0) {
    // Chunked prefill: the earlier batches' K/V (already normalized and rotated, as stored in the dense cache) precede
    // this batch's along the sequence axis; the mask is offset by pos_base.
    const size_t bytes = (size_t)g.hd * g.Hkv * g.pos_base * sizeof(float);
    ggml_tensor *pk = host_input(g, ctx, GGML_TYPE_F32, {g.hd, g.Hkv, g.pos_base}, bytes,
                                 ("qwen_prev_k_" + std::to_string(layer)).c_str());
    ggml_tensor *pv = host_input(g, ctx, GGML_TYPE_F32, {g.hd, g.Hkv, g.pos_base}, bytes,
                                 ("qwen_prev_v_" + std::to_string(layer)).c_str());
    if (!pk || !pv)
      return nullptr;
    g.prev_kv_inputs.push_back({layer, static_cast<float *>(pk->data), static_cast<float *>(pv->data)});
    k = ggml_concat(ctx, pk, k, 2);
    v = ggml_concat(ctx, pv, v, 2);
  }
  if (!g.decode_mode && g.attn_kv_pad > k->ne[2]) {
    const int64_t pad = g.attn_kv_pad - k->ne[2];
    k = ggml_pad(ctx, k, 0, 0, pad, 0);
    v = ggml_pad(ctx, v, 0, 0, pad, 0);
  }
  q = ggml_permute(ctx, q, 0, 2, 1, 3);
  k = ggml_permute(ctx, k, 0, 2, 1, 3);
  v = ggml_permute(ctx, v, 0, 2, 1, 3);
  // The CUDA MMA flash-attention implementation intentionally consumes Q as
  // F32 and converts/loads K and V as F16.  Casting Q to F16 selects the MMA
  // path and then trips its Q-type assertion during graph execution.
  //
  // Opt-in int8 K/V (ZEROMOE_QWEN4EXP_PREFILL_KV_Q8=1): ggml's flash-attn has
  // native Q8_0 K/V vector kernels (fattn.cu: ggml_cuda_fattn_kv_type_supported)
  // and Speedy's same-box reference runs --kv int8, so this is the like-for-like
  // dtype. It is a NUMERICS change: attention over a quantised K/V produces
  // different logits, so it cannot reproduce the F16 reference hashes.
  static const bool kv_q8 =
      !g.decode_mode &&
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PREFILL_KV_Q8") != nullptr;
  if (kv_q8) {
    ggml_tensor *kq = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, k->ne[0], k->ne[1], k->ne[2]);
    ggml_tensor *vq = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, v->ne[0], v->ne[1], v->ne[2]);
    if (!kq || !vq || !ggml_cpy(ctx, k, kq) || !ggml_cpy(ctx, v, vq))
      return nullptr;
    k = kq;
    v = vq;
  } else {
    if (k->type == GGML_TYPE_F32)
      k = ggml_cast(ctx, k, GGML_TYPE_F16);
    if (v->type == GGML_TYPE_F32)
      v = ggml_cast(ctx, v, GGML_TYPE_F16);
  }
  ggml_tensor *attn = ggml_flash_attn_ext(
      ctx, q, k, v, g.attn_mask, 1.0f / std::sqrt(static_cast<float>(g.hd)),
      0.0f, 0.0f);
  diag("full_attn", attn);
  ggml_tensor *gate =
      ggml_view_3d(ctx, qfull, g.hd, g.H, g.S, sizeof(float) * g.hd * 2,
                   sizeof(float) * g.hd * 2 * g.H, sizeof(float) * g.hd);
  gate = ggml_reshape_3d(ctx, ggml_cont_2d(ctx, gate, g.H * g.hd, g.S), g.hd,
                         g.H, g.S);
  diag("full_gate", gate);
  ggml_tensor *gate_sigmoid = ggml_sigmoid(ctx, gate);
  diag("full_gate_sigmoid", gate_sigmoid);
  attn = ggml_mul(ctx, attn, gate_sigmoid);
  diag("full_attn_gated", attn);
  attn = ggml_reshape_2d(ctx, attn, g.H * g.hd, g.S);
  (void)layer;
  ggml_tensor *out = ggml_mul_mat(ctx, w_o, attn);
  diag("full_output_projection", out);
  return out;
}

// Decode variant of build_full_attention().  K/V are appended directly to a
// device-resident cache with one set_rows node.  The graph therefore carries
// the cache update, attention, and output projection in the same scheduler
// submission; no host K/V readback is needed between tokens.
namespace {
// One device tensor holding the [q|k|v] weight rows back to back, so the decode
// layer issues a single matvec instead of three. Cached per layer: the graph is
// rebuilt per prompt shape and the copy must not repeat.
struct FusedQkv {
  ggml_backend_buffer_t buffer = nullptr;
  ggml_tensor *host_tensor = nullptr;  // metadata only (bound on use)
  void *data = nullptr;
  int64_t rows_q = 0, rows_k = 0, cols = 0;
};
FusedQkv *fused_qkv_get(FullGraph &g, int layer, ggml_tensor *w_q,
                        ggml_tensor *w_k, ggml_tensor *w_v) {
  static std::map<int, FusedQkv> cache;
  auto it = cache.find(layer);
  if (it != cache.end())
    return it->second.data ? &it->second : nullptr;
  FusedQkv f;
  if (!w_q || !w_k || !w_v || !w_q->data || !w_k->data || !w_v->data)
    return nullptr;
  if (w_q->type != w_k->type || w_q->type != w_v->type)
    return nullptr;
  if (w_q->ne[1] < 1 || w_k->ne[1] != w_v->ne[1] || w_k->ne[0] != w_q->ne[0])
    return nullptr;
  const size_t bytes_q = ggml_nbytes(w_q), bytes_k = ggml_nbytes(w_k),
               bytes_v = ggml_nbytes(w_v);
  const size_t total = bytes_q + bytes_k + bytes_v;
  f.buffer = ggml_backend_alloc_buffer(g.cuda, total + 4096);
  if (!f.buffer)
    return nullptr;
  auto *base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(f.buffer));
  cudaError_t err = cudaMemcpyAsync(base, w_q->data, bytes_q,
                                    cudaMemcpyDeviceToDevice, nullptr);
  if (err == cudaSuccess)
    err = cudaMemcpyAsync(base + bytes_q, w_k->data, bytes_k,
                          cudaMemcpyDeviceToDevice, nullptr);
  if (err == cudaSuccess)
    err = cudaMemcpyAsync(base + bytes_q + bytes_k, w_v->data, bytes_v,
                          cudaMemcpyDeviceToDevice, nullptr);
  if (err == cudaSuccess)
    err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    ggml_backend_buffer_free(f.buffer);
    return nullptr;
  }
  f.data = base;
  f.rows_q = w_q->ne[1];
  f.rows_k = w_k->ne[1];
  f.cols = w_q->ne[0];
  cache.emplace(layer, f);
  return &cache[layer];
}
} // namespace

ggml_tensor *build_full_attention_decode(
    FullGraph &g, ggml_context *ctx, ggml_tensor *cur, int layer,
    ggml_tensor *w_q, ggml_tensor *w_k, ggml_tensor *w_v, ggml_tensor *w_qn,
    ggml_tensor *w_kn, ggml_tensor *w_o, ggml_tensor *k_storage,
    ggml_tensor *v_storage) {
  const auto &rope_c = g.engine->model_file.architecture_config;
  (void)layer;
  qwen4exp_ops::AttentionShape attention{
      g.H,
      g.Hkv,
      g.hd,
      g.kv_capacity,
      rope_c.rope_n_rot > 0 ? rope_c.rope_n_rot : g.hd,
      rope_c.rope_n_ctx_orig,
      rope_c.eps,
      g.engine->model_file.get_config_float("rope.freq_base", 10000.0f),
      rope_c.rope_freq_scale,
      rope_c.rope_ext_factor,
      rope_c.rope_attn_factor};
  if (g.position_ids_per_token == 4) {
    if (rope_c.rope_sections.size() != GGML_MROPE_SECTIONS)
      return nullptr;
    attention.rope_mode = GGML_ROPE_TYPE_IMROPE;
    for (size_t i = 0; i < GGML_MROPE_SECTIONS; ++i)
      attention.rope_sections[i] = static_cast<int>(rope_c.rope_sections[i]);
  }
  auto diag = [&](const char *label, ggml_tensor *value) {
    if (!value || !g.graph || !qwen_probe_dump_enabled_for_layer(layer))
      return;
    const std::string name = "qwen35_" + std::string(label) + "_" +
                             std::to_string(layer);
    ggml_set_name(value, name.c_str());
    ggml_set_output(value);
    ggml_build_forward_expand(g.graph, value);
    g.gdn_probe_taps.emplace_back(layer, label, value);
  };
  ggml_tensor *w_qkv = nullptr;
  int qkv_q_rows = 0, qkv_k_rows = 0;
  if (zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_FUSE_QKV") != nullptr) {
    if (auto *f = fused_qkv_get(g, layer, w_q, w_k, w_v)) {
      w_qkv = ggml_new_tensor_2d(ctx, w_q->type, f->cols,
                                 f->rows_q + 2 * f->rows_k);
      if (w_qkv &&
          ggml_backend_tensor_alloc(f->buffer, w_qkv, f->data) ==
              GGML_STATUS_SUCCESS) {
        ggml_set_name(w_qkv, ("qwen_fused_qkv_l" + std::to_string(layer)).c_str());
        qkv_q_rows = static_cast<int>(f->rows_q);
        qkv_k_rows = static_cast<int>(f->rows_k);
        LOG_INFO("[QWEN4EXP-FUSE-QKV] layer=%d rows=%lld+%lld+%lld cols=%lld\n",
                 layer, (long long)f->rows_q, (long long)f->rows_k,
                 (long long)f->rows_k, (long long)f->cols);
      } else {
        w_qkv = nullptr;
      }
    }
  }
  return qwen4exp_ops::attention_decode(
      attention, ctx, cur, w_q, w_k, w_v, w_qn, w_kn, w_o, k_storage,
      v_storage, g.positions, g.decode_indices, g.attn_mask, nullptr, diag,
      g.S, w_qkv, qkv_q_rows, qkv_k_rows);
}

bool prepare_ple_embedding(FullGraph &g, std::vector<float> &embedding, int S,
                           int pos_base, const int *token_ids) {
  const auto &c = g.engine->model_file.architecture_config;
  if (!has_ple_layer(c) || !token_ids ||
      (pos_base != 0 && g.decode_mode && S != g.S))
    return !has_ple_layer(c);
  const GGUFTensor *table =
      model_tensor(*g.engine, "per_layer_token_embd.weight");
  if (!table || table->shape.size() != 2)
    return false;
  const int row_dim = static_cast<int>(table->shape[0]);
  const int rb = row_bytes(table->type, row_dim);
  if (rb <= 0 || row_dim != c.ple_n_embd_per_layer)
    return false;

  std::vector<int32_t> rows(static_cast<size_t>(S) * c.ple_n_heads);
  const int64_t eos = c.ple_eos_token_id;
  for (int i = 0; i < S; ++i) {
    int64_t ctx[8] = {};
    if (c.ple_ngram_size > 8)
      return false;
    ctx[0] = token_ids[i];
    bool cut = false;
    for (int s = 1; s < c.ple_ngram_size; ++s) {
      {
        const int j = i - s;
        const int64_t pos = pos_base + i;
        if (j >= 0) {
          ctx[s] = token_ids[j];
        } else if (g.decode_mode ? g.engine->qwen4exp_ple_next_pos == pos_base
                                 : (pos_base > 0 &&
                                    g.engine->qwen4exp_ple_next_pos == pos_base)) {
          // The tokens before this batch / window are the previous n-gram window.
          const auto &history = g.engine->qwen4exp_ple_tok_hist;
          const int64_t back = s - i;
          ctx[s] = back > 0 && back <= static_cast<int64_t>(history.size())
                       ? history[history.size() - static_cast<size_t>(back)]
                       : eos;
        } else {
          ctx[s] = eos;
        }
        (void)pos;
      }
      if (cut || ctx[s] == eos) {
        ctx[s] = eos;
        cut = true;
      }
    }
    for (int n = 2; n <= c.ple_ngram_size; ++n) {
      int base = (n - 2) * c.ple_heads_per_ngram;
      for (int h = 0; h < c.ple_heads_per_ngram; ++h) {
        int hi = base + h;
        rows[static_cast<size_t>(i) * c.ple_n_heads + hi] =
            static_cast<int32_t>(
                ple_ngram_row(ctx, n, c.ple_layer_multipliers.data(),
                              c.ple_head_vocab_sizes[static_cast<size_t>(hi)],
                              c.ple_head_offsets[static_cast<size_t>(hi)]));
      }
    }
  }

  std::unordered_map<int32_t, std::vector<float>> cache;
  void *raw_mem = nullptr;
  if (posix_memalign(&raw_mem, 4096, static_cast<size_t>(rb)) != 0 ||
      !raw_mem)
    return false;
  std::unique_ptr<uint8_t, decltype(&std::free)> raw_guard(
      static_cast<uint8_t *>(raw_mem), &std::free);
  auto *raw = raw_guard.get();
  const int fd = g.engine->model_file.fd_for_tensor(*table);
  for (int32_t r : rows) {
    if (cache.count(r))
      continue;
    const ssize_t got = direct_io::pread_direct_aware(
        fd, g.engine->model_file.direct_io_active_for(*table),
        g.engine->model_file.direct_io_alignment, raw, static_cast<size_t>(rb),
        table->offset + static_cast<uint64_t>(r) * static_cast<size_t>(rb));
    if (got != static_cast<ssize_t>(rb))
      return false;
    std::vector<float> row(static_cast<size_t>(row_dim));
    if (!dequant_row(table->type, raw, row.data(), row_dim))
      return false;
    cache.emplace(r, std::move(row));
  }
  embedding.resize(static_cast<size_t>(S) * c.ple_n_heads * row_dim);
  for (int i = 0; i < S; ++i) {
    for (int h = 0; h < c.ple_n_heads; ++h) {
      const auto &row =
          cache.at(rows[static_cast<size_t>(i) * c.ple_n_heads + h]);
      std::memcpy(embedding.data() +
                      (static_cast<size_t>(i) * c.ple_n_heads + h) * row_dim,
                  row.data(), static_cast<size_t>(row_dim) * sizeof(float));
    }
  }
  return true;
}

} // namespace qwen4exp_graph

#endif // ZEROMOE_USE_GGML_CUDA
