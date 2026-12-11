#pragma once

#include <vector>
#include <array>
#include <functional>

#include "ggml.h"
#include "zm_hc.hpp"

#include <cmath>

namespace qwen4exp_ops {

struct HcShape {
  int D, HC, S;
  float eps;
};

// Rows [first, first + n) of a [n_out, S] projection, contiguous. llama.cpp keeps
// pairs of projections that read the same input as one [a | b] weight: one matmul,
// then the two row blocks of its output.
inline ggml_tensor *output_rows(ggml_context *ctx, ggml_tensor *out, int64_t first,
                                int64_t n) {
  ggml_tensor *view = ggml_view_2d(ctx, out, n, out->ne[1], out->nb[1], first * out->nb[0]);
  return ggml_is_contiguous(view) ? view : ggml_cont(ctx, view);
}

inline ggml_tensor *hc_mix(const HcShape &g, ggml_context *ctx, ggml_tensor *x,
                          ggml_tensor *norm, ggml_tensor *down, ggml_tensor *up,
                          ggml_tensor *inject, ggml_tensor **inject_out) {
  ggml_tensor *xn = ggml_rms_norm(ctx, x, g.eps);
  // Multiply while the tensor is still [D, HC, S] and RESHAPE afterwards. The
  // old order (reshape to [D*HC, S] then multiply) put a RESHAPE node between
  // the RMS_NORM and its MUL, which is exactly the pair ggml's
  // ggml_cuda_can_fuse({RMS_NORM, MUL}) matches -- so the fused
  // rms_norm+mul kernel never engaged and every layer paid a separate
  // rms_norm_f32 launch (800 calls, 155 ms) plus its k_bin_bcast multiply.
  // Element (d, hc, s) is scaled by norm[d + D*hc] in both orders.
  ggml_tensor *norm_dhc = norm;
  if (norm && ggml_is_contiguous(norm) && norm->buffer && norm->data &&
      norm->ne[0] == (int64_t) g.D * g.HC && norm->ne[1] == 1 &&
      norm->ne[2] == 1 && norm->ne[3] == 1) {
    // A 4-D ALIAS of the same bytes, not a reshape: a reshape/view would add a
    // node between RMS_NORM and MUL, and ggml's fusion matcher requires those
    // two op nodes to be adjacent. The alias is a leaf, so the pair stays adjacent and the fused
    // rms_norm+mul kernel engages.
    ggml_tensor *alias = ggml_new_tensor_4d(ctx, norm->type, g.D, g.HC, 1, 1);
    if (alias &&
        ggml_backend_tensor_alloc(norm->buffer, alias, norm->data) ==
            GGML_STATUS_SUCCESS) {
      ggml_set_name(alias, "hc_norm_dhc");
      norm_dhc = alias;
    }
  }
  xn = ggml_mul(ctx, xn, norm_dhc);
  xn = ggml_reshape_2d(ctx, xn, g.D * g.HC, g.S);
  // merged hc_*_down_inject weight: the hc_down rows, then HC hc_inject rows
  const bool merged = !inject && down->ne[1] == up->ne[0] + g.HC;
  ggml_tensor *lo = ggml_mul_mat(ctx, down, xn);
  ggml_tensor *merged_inject = nullptr;
  if (merged) {
    merged_inject = output_rows(ctx, lo, up->ne[0], g.HC);
    lo = output_rows(ctx, lo, 0, up->ne[0]);
  }
  lo = ggml_silu(ctx, ggml_scale(ctx, lo, 1.0f / static_cast<float>(g.HC)));
  ggml_tensor *gate_logits = ggml_mul_mat(ctx, up, lo);
  ggml_tensor *mixed;
  if (zeromoe::graph::zm_hc_enabled() && ggml_is_contiguous(xn) && ggml_is_contiguous(gate_logits) &&
      xn->type == GGML_TYPE_F32 && gate_logits->type == GGML_TYPE_F32 && xn->ne[0] == (int64_t)g.D * g.HC &&
      gate_logits->ne[0] == xn->ne[0] && xn->ne[1] == g.S && gate_logits->ne[1] == g.S && xn->ne[2] == 1 &&
      xn->ne[3] == 1) {
    const int64_t ne[GGML_MAX_DIMS] = {g.D, g.S, 1, 1};
    mixed = zeromoe::graph::zm_hc_node(ctx, 1, ne, g.D, g.HC, 1.0f / static_cast<float>(g.HC), xn, gate_logits,
                                       nullptr);
  } else {
  ggml_tensor *gate = ggml_sigmoid(ctx, gate_logits);
  ggml_tensor *gated = ggml_mul(ctx, xn, gate);
  ggml_tensor *g3 = ggml_reshape_3d(ctx, gated, g.D, g.HC, g.S);
  mixed = ggml_cont(
      ctx, ggml_view_2d(ctx, g3, g.D, g.S,
                       ggml_row_size(g3->type, g.D) * g.HC, 0));
  for (int h = 1; h < g.HC; ++h) {
    ggml_tensor *s = ggml_view_2d(
        ctx, g3, g.D, g.S, ggml_row_size(g3->type, g.D) * g.HC,
        ggml_row_size(g3->type, g.D) * h);
    mixed = ggml_add(ctx, mixed, s);
  }
  mixed = ggml_scale(ctx, mixed, 1.0f / static_cast<float>(g.HC));
  }
  if (inject_out)
    *inject_out = merged ? merged_inject : inject ? ggml_mul_mat(ctx, inject, xn) : nullptr;
  return mixed;
}

inline ggml_tensor *hc_combine(const HcShape &g, ggml_context *ctx,
                              ggml_tensor *residual, ggml_tensor *block,
                              ggml_tensor *inject) {
  if (zeromoe::graph::zm_hc_enabled() && ggml_is_contiguous(residual) && ggml_is_contiguous(block) &&
      ggml_is_contiguous(inject) && residual->type == GGML_TYPE_F32 && block->type == GGML_TYPE_F32 &&
      inject->type == GGML_TYPE_F32 && residual->ne[0] == g.D && residual->ne[1] == g.HC && residual->ne[2] == g.S &&
      residual->ne[3] == 1 && ggml_nelements(block) == (int64_t)g.D * g.S &&
      ggml_nelements(inject) == (int64_t)g.HC * g.S)
    return zeromoe::graph::zm_hc_node(ctx, 0, residual->ne, g.D, g.HC, 1.0f / g.HC, residual, block, inject);
  ggml_tensor *w = ggml_scale(
      ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 1.0f / g.HC)), 2.0f);
  w = ggml_reshape_3d(ctx, w, 1, g.HC, g.S);
  ggml_tensor *b = ggml_reshape_3d(ctx, block, g.D, 1, g.S);
  b = ggml_repeat_4d(ctx, b, g.D, g.HC, g.S, 1);
  return ggml_add(ctx, residual, ggml_mul(ctx, b, w));
}

inline ggml_tensor *shared_expert(ggml_context *ctx, ggml_tensor *cur,
                                 ggml_tensor *gate, ggml_tensor *up,
                                 ggml_tensor *down, ggml_tensor *scalar_gate) {
  if (!gate || !up || !down) return nullptr;
  ggml_tensor *gate_out = ggml_mul_mat(ctx, gate, cur);
  ggml_tensor *up_out = ggml_mul_mat(ctx, up, cur);
  ggml_tensor *act = ggml_swiglu_split(ctx, gate_out, up_out);
  ggml_tensor *out = ggml_mul_mat(ctx, down, act);
  if (scalar_gate) {
    ggml_tensor *sg = ggml_sigmoid(ctx, ggml_mul_mat(ctx, scalar_gate, cur));
    out = ggml_mul(ctx, out, sg);
  }
  return out;
}

struct AttentionShape {
  int H, Hkv, hd, capacity, n_rot, original_context;
  float eps, freq_base, freq_scale, ext_factor, attn_factor;
  int rope_mode = GGML_ROPE_TYPE_NEOX;
  std::array<int, GGML_MROPE_SECTIONS> rope_sections{};
};

inline ggml_tensor *attention_decode(
    const AttentionShape &g, ggml_context *ctx, ggml_tensor *cur,
    ggml_tensor *w_q, ggml_tensor *w_k, ggml_tensor *w_v, ggml_tensor *w_qn,
    ggml_tensor *w_kn, ggml_tensor *w_o, ggml_tensor *k_storage,
    ggml_tensor *v_storage, ggml_tensor *positions, ggml_tensor *indices,
    ggml_tensor *mask, std::vector<ggml_tensor *> *norm_nodes = nullptr,
    const std::function<void(const char *, ggml_tensor *)> &probe = {},
    int n_tokens = 1, int n_kv_max = 0, ggml_tensor *w_qkv = nullptr,
    ggml_tensor *w_qkv_hi = nullptr, int64_t qkv_cut = 0) {
  // n_tokens > 1 is a decode window: positions has n entries, indices has
  // Hkv * n rows (token-major), mask is [capacity, n] with causal rows.
  const int n = n_tokens;
  auto diag = [&](const char *name, ggml_tensor *tensor) {
    if (probe && tensor)
      probe(name, tensor);
  };
  ggml_tensor *qfull = nullptr;
  ggml_tensor *k = nullptr;
  ggml_tensor *v = nullptr;
  if (w_qkv) {
    // Merged [q | k | v] weight: one projection launch, rows split out exactly
    // like build_gdn does for its fused attn_qkv_gate. Every output row keeps
    // its own weight row and dot product, so the result is bit-identical.
    ggml_tensor *qkv = nullptr;
    if (w_qkv_hi && qkv_cut > 0 && qkv_cut < w_qkv->ne[1]) {
      // Row split: each output row keeps its own weight row and dot product, so
      // the concatenation is bit-identical to the single-card projection.
      ggml_tensor *lo = ggml_view_2d(ctx, w_qkv, w_qkv->ne[0], qkv_cut, w_qkv->nb[1], 0);
      ggml_tensor *y_lo = ggml_mul_mat(ctx, lo, cur);
      ggml_tensor *y_hi = ggml_mul_mat(ctx, w_qkv_hi, cur);
      qkv = ggml_concat(ctx, y_lo, y_hi, 0);
    } else {
      qkv = ggml_mul_mat(ctx, w_qkv, cur);
    }
    const int64_t kv_rows = int64_t(g.Hkv) * g.hd;
    const int64_t q_rows = w_qkv->ne[1] - 2 * kv_rows;  // q plus its output gate
    qfull = output_rows(ctx, qkv, 0, q_rows);
    k = ggml_reshape_3d(ctx, output_rows(ctx, qkv, q_rows, kv_rows), g.hd, g.Hkv, n);
    v = ggml_reshape_3d(ctx, output_rows(ctx, qkv, q_rows + kv_rows, kv_rows),
                        g.hd, g.Hkv, n);
  } else {
    qfull = ggml_mul_mat(ctx, w_q, cur);
    k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_k, cur), g.hd, g.Hkv, n);
    v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_v, cur), g.hd, g.Hkv, n);
  }
  diag("full_qg_proj", qfull);
  ggml_tensor *q = ggml_view_3d(ctx, qfull, g.hd, g.H, n,
                               sizeof(float) * g.hd * 2,
                               sizeof(float) * g.hd * 2 * g.H, 0);
  diag("full_q_view", q);
  ggml_tensor *q_rms = ggml_rms_norm(ctx, q, g.eps);
  q = ggml_mul(ctx, q_rms, w_qn);
  diag("full_q_norm", q);
  ggml_tensor *k_rms = ggml_rms_norm(ctx, k, g.eps);
  k = ggml_mul(ctx, k_rms, w_kn);
  diag("full_k_norm", k);
  if (norm_nodes) norm_nodes->insert(norm_nodes->end(), {q_rms, k_rms});
  diag("full_v", v);
  if (g.rope_mode == GGML_ROPE_TYPE_IMROPE ||
      g.rope_mode == GGML_ROPE_TYPE_MROPE) {
    auto sections = g.rope_sections;
    q = ggml_rope_multi(ctx, q, positions, nullptr, g.n_rot,
                        sections.data(), g.rope_mode,
                        g.original_context, g.freq_base, g.freq_scale,
                        g.ext_factor, g.attn_factor, 32.0f, 1.0f);
    k = ggml_rope_multi(ctx, k, positions, nullptr, g.n_rot,
                        sections.data(), g.rope_mode,
                        g.original_context, g.freq_base, g.freq_scale,
                        g.ext_factor, g.attn_factor, 32.0f, 1.0f);
  } else {
    q = ggml_rope_ext(ctx, q, positions, nullptr, g.n_rot, g.rope_mode,
                      g.original_context, g.freq_base, g.freq_scale,
                      g.ext_factor, g.attn_factor, 32.0f, 1.0f);
    k = ggml_rope_ext(ctx, k, positions, nullptr, g.n_rot, g.rope_mode,
                      g.original_context, g.freq_base, g.freq_scale,
                      g.ext_factor, g.attn_factor, 32.0f, 1.0f);
  }
  diag("full_q_rope", q);
  diag("full_k_rope", k);
  ggml_tensor *k2 = ggml_reshape_2d(ctx, k, g.hd, g.Hkv * n);
  ggml_tensor *v2 = ggml_reshape_2d(ctx, v, g.hd, g.Hkv * n);
  ggml_tensor *kset = ggml_set_rows(ctx, k_storage, k2, indices);
  ggml_tensor *vset = ggml_set_rows(ctx, v_storage, v2, indices);
  ggml_tensor *kcache = ggml_reshape_4d(
      ctx, kset, g.hd, g.capacity, g.Hkv, 1);
  ggml_tensor *vcache = ggml_reshape_4d(
      ctx, vset, g.hd, g.capacity, g.Hkv, 1);
  q = ggml_permute(ctx, q, 0, 2, 1, 3);
  if (kcache->type == GGML_TYPE_F32)
    kcache = ggml_cast(ctx, kcache, GGML_TYPE_F16);
  if (vcache->type == GGML_TYPE_F32)
    vcache = ggml_cast(ctx, vcache, GGML_TYPE_F16);
  ggml_tensor *attn = ggml_flash_attn_ext(
      ctx, q, kcache, vcache, mask,
      1.0f / std::sqrt(static_cast<float>(g.hd)), 0.0f, 0.0f);
  if (n_kv_max > 0)  // sparse attention: the mask's finite entries are the cells to read
    ggml_flash_attn_ext_set_n_kv_max(attn, n_kv_max);
  diag("full_attn", attn);
  ggml_tensor *gate = ggml_view_3d(
      ctx, qfull, g.hd, g.H, n, sizeof(float) * g.hd * 2,
      sizeof(float) * g.hd * 2 * g.H, sizeof(float) * g.hd);
  gate = ggml_reshape_3d(ctx, ggml_cont_2d(ctx, gate, g.H * g.hd, n),
                         g.hd, g.H, n);
  diag("full_gate", gate);
  ggml_tensor *gate_sigmoid = ggml_sigmoid(ctx, gate);
  diag("full_gate_sigmoid", gate_sigmoid);
  attn = ggml_mul(ctx, attn, gate_sigmoid);
  diag("full_attn_gated", attn);
  attn = ggml_reshape_2d(ctx, attn, g.H * g.hd, n);
  ggml_tensor *out = ggml_mul_mat(ctx, w_o, attn);
  diag("full_output_projection", out);
  return out;
}

} // namespace qwen4exp_ops
