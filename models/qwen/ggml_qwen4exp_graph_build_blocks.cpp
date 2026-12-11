// Qwen4Exp full graph: Graph building blocks: hyper-connection mix/combine, shared expert, GDN,
// full attention (prefill / decode), PLE embedding.
//
// Split out of the former single-file ggml_qwen4exp_graph.cpp; shared
// declarations live in ggml_qwen4exp_graph_internal.hpp.

#include "ggml_qwen4exp_graph_internal.hpp"

#include <map>
#include <mutex>
#include <atomic>
#include <fcntl.h>
#include "full_graph_boundary_probe.hpp"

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
  // Without w_gate, w_qkv is the merged [qkv | gate] weight; without w_alpha,
  // w_beta is the merged [beta | alpha] weight.
  ggml_tensor *qkv = ggml_mul_mat(ctx, w_qkv, cur);
  ggml_tensor *merged_z = nullptr;
  if (!w_gate) {
    const int64_t n_qkv = 2 * g.key_dim + g.value_dim;
    merged_z = qwen4exp_ops::output_rows(ctx, qkv, n_qkv, qkv->ne[0] - n_qkv);
    qkv = qwen4exp_ops::output_rows(ctx, qkv, 0, n_qkv);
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
  ggml_tensor *z = w_gate ? ggml_mul_mat(ctx, w_gate, cur) : merged_z;
  diag("gdn_z", z);
  ggml_tensor *alpha = nullptr, *beta_raw = nullptr;
  if (w_alpha) {
    alpha = ggml_mul_mat(ctx, w_alpha, cur);
    beta_raw = ggml_mul_mat(ctx, w_beta, cur);
  } else {
    ggml_tensor *both = ggml_mul_mat(ctx, w_beta, cur);
    const int64_t half = both->ne[0] / 2;
    beta_raw = qwen4exp_ops::output_rows(ctx, both, 0, half);
    alpha = qwen4exp_ops::output_rows(ctx, both, half, half);
  }
  diag("gdn_alpha", alpha);
  diag("gdn_beta_raw", beta_raw);
  ggml_tensor *glog =
      ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, w_dt)), w_a);
  diag("gdn_decay", glog);
  ggml_tensor *beta = ggml_sigmoid(ctx, beta_raw);
  diag("gdn_beta", beta);
  // GDN sub-phase split (ZEROMOE_QWEN4EXP_DECODE_MARKERS=1): 4 extra marker
  // nodes per GDN layer at slots 1000+5*layer+k so the attention phase can be
  // attributed to projections / conv+norm / recurrent core / output projection.
  const int gdn_slot = 1000 + 6 * layer;
  const bool gdn_split = g.decode_mode && g.decode_markers_enabled;
  if (gdn_split &&
      !build_decode_timing_marker(g, beta, "gdn_sub_proj", gdn_slot + 0))
    return nullptr;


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
  if (gdn_split &&
      !build_decode_timing_marker(g, conv_in, "gdn_sub_prep", gdn_slot + 1))
    return nullptr;
  ggml_tensor *conv = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, w_conv));
  diag("gdn_conv", conv);
  if (gdn_split &&
      !build_decode_timing_marker(g, conv, "gdn_sub_conv", gdn_slot + 2))
    return nullptr;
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
  // Q and K are adjacent head ranges of the same conv row (q at 0, k at
  // key_dim) and normalize with the same width and eps, so one RMS norm over
  // the [q|k] view replaces two norms plus two scales. Per-row math and
  // rounding are unchanged (same kernel, same reduction over gdn_hd), it only
  // drops two dependency-chained launches per GDN layer.
  if (q_norm_n == k_norm_n) {
    ggml_tensor *qk_all =
        ggml_view_4d(ctx, conv, g.gdn_hd, 2 * g.Hk_gdn, g.S, 1,
                     ggml_row_size(GGML_TYPE_F32, g.gdn_hd), row, row * g.S, 0);
    ggml_tensor *qk = ggml_scale(ctx, ggml_rms_norm(ctx, qk_all, eps / q_norm_n),
                                 1.0f / std::sqrt(q_norm_n));
    const size_t qk_head = ggml_row_size(GGML_TYPE_F32, g.gdn_hd);
    q = ggml_view_4d(ctx, qk, g.gdn_hd, g.Hk_gdn, g.S, 1, qk_head, qk->nb[2],
                     qk->nb[3], 0);
    k = ggml_view_4d(ctx, qk, g.gdn_hd, g.Hk_gdn, g.S, 1, qk_head, qk->nb[2],
                     qk->nb[3], qk_head * static_cast<size_t>(g.Hk_gdn));
  } else {
    q = ggml_scale(ctx, ggml_rms_norm(ctx, q, eps / q_norm_n),
                   1.0f / std::sqrt(q_norm_n));
    k = ggml_scale(ctx, ggml_rms_norm(ctx, k, eps / k_norm_n),
                   1.0f / std::sqrt(k_norm_n));
  }
  diag("gdn_q_norm", q);
  diag("gdn_k_norm", k);
  diag("gdn_v", v);
  if (gdn_split &&
      !build_decode_timing_marker(g, k, "gdn_sub_norm", gdn_slot + 3))
    return nullptr;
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
  if (gdn_split &&
      !build_decode_timing_marker(g, core, "gdn_sub_core", gdn_slot + 4))
    return nullptr;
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
  // Qwen4Exp decode does the same: its only decode consumer is that cache CPY
  // (host readers see prefill graphs only); the CONT cost 30 x 2 MiB of extra
  // D2D per token.
  *state_out = g.decode_mode ? state_raw : ggml_cont(ctx, state_raw);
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
  if (gdn_split &&
      !build_decode_timing_marker(g, out, "gdn_sub_out", gdn_slot + 5))
    return nullptr;
  ggml_tensor *history_view =
      ggml_view_3d(ctx, conv_in, g.d_conv - 1, g.conv_dim, 1,
                   conv_in->nb[1], conv_in->nb[2],
                   ggml_row_size(conv_in->type, g.S));
  // Qwen cache writeback copies this strided history view directly into its
  // persistent CUDA state tensor, matching llama.cpp's build_conv_state path.
  // CONT followed by CPY materializes the same 96 KiB history twice per GDN
  // layer and decode token.
  *hist_out = g.decode_mode ? history_view : ggml_cont(ctx, history_view);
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
  ggml_tensor *mask = g.attn_mask;
  int n_kv_max = 0;
  if (qsa_layer(*g.engine, layer) && !qsa_build(g, ctx, cur, layer, k->ne[2], &mask, &n_kv_max))
    return nullptr;
  q = ggml_permute(ctx, q, 0, 2, 1, 3);
  k = ggml_permute(ctx, k, 0, 2, 1, 3);
  v = ggml_permute(ctx, v, 0, 2, 1, 3);
  // The CUDA MMA flash-attention implementation intentionally consumes Q as
  // F32 and converts/loads K and V as F16.  Casting Q to F16 selects the MMA
  // path and then trips its Q-type assertion during graph execution.
  if (k->type == GGML_TYPE_F32)
    k = ggml_cast(ctx, k, GGML_TYPE_F16);
  if (v->type == GGML_TYPE_F32)
    v = ggml_cast(ctx, v, GGML_TYPE_F16);
  ggml_tensor *attn = ggml_flash_attn_ext(
      ctx, q, k, v, mask, 1.0f / std::sqrt(static_cast<float>(g.hd)),
      0.0f, 0.0f);
  if (n_kv_max > 0)
    ggml_flash_attn_ext_set_n_kv_max(attn, n_kv_max);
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
// QKV fusion for the full-attention layers: q, k and v read the same input, so
// one [q|k|v] weight turns three projection matvecs into one (build_gdn's own
// pattern). The merged block is copied once from the three resident weights and
// reused by every graph rebuild; each output row keeps its own dot product, so
// the logits stay bit-identical. ZEROMOE_QKV_FUSED gates it for same-binary A/B.
static ggml_tensor *merged_qkv_weight(FullGraph &g, ggml_context *ctx, int layer,
                                      ggml_tensor *w_q, ggml_tensor *w_k,
                                      ggml_tensor *w_v) {
  if (std::getenv("ZEROMOE_NO_QKV_FUSED")) return nullptr;
  if (!w_q || !w_k || !w_v || !w_q->data || !w_k->data || !w_v->data) return nullptr;
  if (w_q->type != w_k->type || w_q->type != w_v->type) return nullptr;
  if (w_q->ne[0] != w_k->ne[0] || w_q->ne[0] != w_v->ne[0]) return nullptr;
  // q carries its output gate too ([q | gate], 2*H*hd rows); the attention view
  // takes the first H*hd as q. k and v are Hkv*hd rows each.
  if (w_q->ne[1] < int64_t(g.H) * g.hd ||
      w_k->ne[1] != int64_t(g.Hkv) * g.hd ||
      w_v->ne[1] != int64_t(g.Hkv) * g.hd)
    return nullptr;  // not the separate q/k/v layout (e.g. a fused-tensor model)
  const int64_t rows = w_q->ne[1] + w_k->ne[1] + w_v->ne[1];
  static std::mutex bufs_mu;
  static std::map<int, ggml_backend_buffer_t> bufs;
  ggml_backend_buffer_t buf = nullptr;
  {
    std::lock_guard<std::mutex> lk(bufs_mu);
    auto &slot = bufs[layer];
    if (!slot) {
      ggml_tensor *probe = ggml_new_tensor_2d(ctx, w_q->type, w_q->ne[0], rows);
      if (!probe) return nullptr;
      slot = ggml_backend_alloc_buffer(g.cuda, ggml_nbytes(probe));
      if (!slot) return nullptr;
      auto *base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(slot));
      const size_t bq = ggml_nbytes(w_q), bk = ggml_nbytes(w_k);
      const bool ok =
          cudaMemcpy(base, w_q->data, bq, cudaMemcpyDeviceToDevice) == cudaSuccess &&
          cudaMemcpy(base + bq, w_k->data, bk, cudaMemcpyDeviceToDevice) == cudaSuccess &&
          cudaMemcpy(base + bq + bk, w_v->data, ggml_nbytes(w_v),
                     cudaMemcpyDeviceToDevice) == cudaSuccess;
      if (!ok) {
        cudaGetLastError();
        ggml_backend_buffer_free(slot);
        slot = nullptr;
        return nullptr;
      }
      LOG_INFO("[QKV-FUSED] layer=%d merged %lldx%lld (%lld+%lld+%lld rows)\n", layer,
               (long long) w_q->ne[0], (long long) rows, (long long) w_q->ne[1],
               (long long) w_k->ne[1], (long long) w_v->ne[1]);
    }
    buf = slot;
  }
  ggml_tensor *merged = ggml_new_tensor_2d(ctx, w_q->type, w_q->ne[0], rows);
  if (!merged) return nullptr;
  if (ggml_backend_tensor_alloc(buf, merged, ggml_backend_buffer_get_base(buf)) !=
      GGML_STATUS_SUCCESS)
    return nullptr;
  ggml_backend_sched_set_tensor_backend(g.sched, merged, g.cuda);
  ggml_set_name(merged, ("qwen35_qkv_merged_l" + std::to_string(layer)).c_str());
  return merged;
}

// Second-device copy of the row range [cut, N) of a weight, for the dual-card
// row split. The backend buffer is cached for the session; the tensor is bound
// fresh in each graph context (caching the tensor dangles on rebuild).
static ggml_tensor *zm_split_weight_hi(FullGraph &g, ggml_tensor *w, int64_t cut) {
  if (!g.gpu1 || !w || !w->data) return nullptr;
  const int64_t N = w->ne[1];
  if (cut <= 0 || cut >= N) return nullptr;
  struct Cached { ggml_backend_buffer_t buf = nullptr; void * base = nullptr; };
  static std::mutex mu;
  static std::map<std::pair<const void *, int64_t>, Cached> cached;
  ggml_backend_buffer_t buf = nullptr;
  void * base = nullptr;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cached.find({w->data, cut});
    if (it != cached.end()) { buf = it->second.buf; base = it->second.base; }
  }
  if (!buf) {
    const size_t bytes = w->nb[1] * (size_t) (N - cut);
    buf = ggml_backend_alloc_buffer(g.gpu1, bytes);
    if (!buf) return nullptr;
    base = ggml_backend_buffer_get_base(buf);
    const char *src = static_cast<const char *>(w->data) + w->nb[1] * (size_t) cut;
    if (cudaMemcpyPeer(base, g.gpu1_device, src, g.device, bytes) != cudaSuccess) {
      cudaGetLastError();
      ggml_backend_buffer_free(buf);
      return nullptr;
    }
    { std::lock_guard<std::mutex> lk(mu); cached[{w->data, cut}] = Cached{buf, base}; }
    LOG_INFO("[ROWSPLIT] weight rows [%lld,%lld) on device %d (%.1f MB)\n",
             (long long) cut, (long long) N, g.gpu1_device, bytes / 1e6);
  }
  ggml_tensor *hi = ggml_new_tensor_2d(g.ctx, w->type, w->ne[0], N - cut);
  if (!hi || ggml_backend_tensor_alloc(buf, hi, base) != GGML_STATUS_SUCCESS) return nullptr;
  ggml_backend_sched_set_tensor_backend(g.sched, hi, g.gpu1);
  return hi;
}

ggml_tensor *build_full_attention_decode(
    FullGraph &g, ggml_context *ctx, ggml_tensor *cur, int layer,
    ggml_tensor *w_q, ggml_tensor *w_k, ggml_tensor *w_v, ggml_tensor *w_qn,
    ggml_tensor *w_kn, ggml_tensor *w_o, ggml_tensor *k_storage,
    ggml_tensor *v_storage) {
  const auto &rope_c = g.engine->model_file.architecture_config;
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
  ggml_tensor *mask = g.attn_mask;
  int n_kv_max = 0;
  if (qsa_layer(*g.engine, layer) && !qsa_build(g, ctx, cur, layer, g.kv_capacity, &mask, &n_kv_max))
    return nullptr;
  ggml_tensor *w_qkv = merged_qkv_weight(g, ctx, layer, w_q, w_k, w_v);
  ggml_tensor *w_qkv_hi = nullptr;
  int64_t qkv_cut = 0;
  if (w_qkv && std::getenv("ZEROMOE_ROWSPLIT_QKV")) {
    qkv_cut = w_qkv->ne[1] * 9 / 20;
    w_qkv_hi = zm_split_weight_hi(g, w_qkv, qkv_cut);
    if (w_qkv_hi)
      ggml_backend_sched_set_tensor_backend(g.sched, w_qkv, g.cuda);
  }
  return qwen4exp_ops::attention_decode(
      attention, ctx, cur, w_q, w_k, w_v, w_qn, w_kn, w_o, k_storage,
      v_storage, g.positions, g.decode_indices, mask, nullptr, diag,
      g.S, n_kv_max, w_qkv, w_qkv_hi, qkv_cut);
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

  // A prompt needs ple_n_heads rows per token from a table too large to count on
  // the page cache, and one blocking read per row costs a full device round trip
  // each. Request every row first so the reads overlap, then read and dequantize
  // them on the OpenMP team.
  std::unordered_map<int32_t, size_t> slot_of;
  std::vector<int32_t> unique;
  slot_of.reserve(rows.size());
  for (int32_t r : rows)
    if (slot_of.emplace(r, unique.size()).second)
      unique.push_back(r);
  const int fd = g.engine->model_file.fd_for_tensor(*table);
  const bool direct = g.engine->model_file.direct_io_active_for(*table);
  const auto row_offset = [&](int32_t r) {
    return table->offset + static_cast<uint64_t>(r) * static_cast<size_t>(rb);
  };
  if (!direct)
    for (int32_t r : unique)
      (void)posix_fadvise(fd, static_cast<off_t>(row_offset(r)), rb, POSIX_FADV_WILLNEED);

  std::vector<float> values(unique.size() * static_cast<size_t>(row_dim));
  std::atomic<bool> ok{true};
  // A verify window needs 16 PLE rows per token (up to 128 at S=8). Forking an
  // OpenMP team for that small gather leaves its workers competing with the
  // graph's CPU-split expert nodes: at S=5 (80 rows) prepare went 0.11 -> 3.07
  // ms per window. Keep every decode gather serial (~0.1 ms per 64 rows);
  // prefill batches still get the parallel path.
#pragma omp parallel if (!g.decode_mode && unique.size() > 64)
  {
    void *raw_mem = nullptr;
    if (posix_memalign(&raw_mem, 4096, static_cast<size_t>(rb)) != 0)
      raw_mem = nullptr;
    auto *raw = static_cast<uint8_t *>(raw_mem);
#pragma omp for schedule(dynamic, 16)
    for (int64_t i = 0; i < static_cast<int64_t>(unique.size()); ++i) {
      if (!raw ||
          direct_io::pread_direct_aware(fd, direct, g.engine->model_file.direct_io_alignment, raw,
                                        static_cast<size_t>(rb), row_offset(unique[i])) != static_cast<ssize_t>(rb) ||
          !dequant_row(table->type, raw, values.data() + static_cast<size_t>(i) * row_dim, row_dim))
        ok.store(false, std::memory_order_relaxed);
    }
    std::free(raw_mem);
  }
  if (!ok.load())
    return false;
  embedding.resize(static_cast<size_t>(S) * c.ple_n_heads * row_dim);
  for (size_t i = 0; i < rows.size(); ++i)
    std::memcpy(embedding.data() + i * row_dim, values.data() + slot_of.at(rows[i]) * row_dim,
                static_cast<size_t>(row_dim) * sizeof(float));
  return true;
}

} // namespace qwen4exp_graph

#endif // ZEROMOE_USE_GGML_CUDA
