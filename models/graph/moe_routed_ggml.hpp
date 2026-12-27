#pragma once

// ggml building blocks for routed-MoE layers, shared by every model's graph
// builder: router -> top-k ids -> normalised weights, one expert FFN over a set
// of expert tensors, and the weighted sum over the top-k axis.
//
// The model-specific parts (which expert tensors a branch uses, residency maps,
// miss nodes, tracing) stay in the caller; this header only owns the op
// sequences that used to be copied into each builder. Node creation order is
// part of the contract: callers compare logits byte-for-byte across refactors.

#include "ggml.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace moe_routed {

enum class Gating { Softmax, Sigmoid, SqrtSoftplus };

struct RouterSpec {
  Gating gating = Gating::Softmax;
  int n_experts = 0;
  int topk = 0;
  int n_tokens = 1;
  int n_groups = 0;
  int n_groups_used = 0;
  bool weights_norm = false;  // divide by the sum of the selected weights
  float weights_scale = 0.0f; // 0 or 1 = no scaling
  float weights_norm_epsilon = 0.0f; // positive: add epsilon instead of F16 clamp
};

// Optional node handles for teacher-forced router boundary traces. Passing a
// null pointer leaves the graph and its execution unchanged.
struct RouterGateNodes {
  ggml_tensor *logits = nullptr;
  ggml_tensor *probs = nullptr;
};

struct RouteWeightNodes {
  ggml_tensor *probs3 = nullptr;
  ggml_tensor *picked = nullptr;
  ggml_tensor *weights2 = nullptr;
  ggml_tensor *sum = nullptr;
  ggml_tensor *sum_clamped = nullptr;
  ggml_tensor *normalized = nullptr;
  ggml_tensor *scaled = nullptr;
  ggml_tensor *weights3 = nullptr;
};

// Router probabilities [n_experts, n_tokens] from the router matmul.
inline ggml_tensor *gate_probs(ggml_context *ctx, const RouterSpec &spec,
                               ggml_tensor *router, ggml_tensor *cur,
                               RouterGateNodes *nodes = nullptr) {
  ggml_tensor *logits = ggml_mul_mat(ctx, router, cur);
  if (nodes)
    nodes->logits = logits;
  ggml_tensor *probs = nullptr;
  switch (spec.gating) {
  case Gating::Sigmoid:
    probs = ggml_sigmoid(ctx, logits);
    break;
  case Gating::SqrtSoftplus:
    probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits));
    break;
  case Gating::Softmax:
  default:
    probs = ggml_soft_max(ctx, logits);
    break;
  }
  if (nodes)
    nodes->probs = probs;
  return probs;
}

// Top-k expert ids [topk, n_tokens] of probs (+ optional selection bias).
inline ggml_tensor *select_ids(ggml_context *ctx, const RouterSpec &spec,
                               ggml_tensor *probs, ggml_tensor *selection_bias) {
  ggml_tensor *selection =
      selection_bias ? ggml_add(ctx, probs, selection_bias) : probs;
  if (spec.n_groups > 1 && spec.n_groups_used > 0 &&
      spec.n_groups_used < spec.n_groups &&
      spec.n_experts % spec.n_groups == 0) {
    const int experts_per_group = spec.n_experts / spec.n_groups;
    ggml_tensor *groups = ggml_reshape_3d(
        ctx, selection, experts_per_group, spec.n_groups, spec.n_tokens);
    ggml_tensor *top2_ids = ggml_argsort_top_k(ctx, groups, 2);
    ggml_tensor *group_rows = ggml_reshape_4d(
        ctx, groups, 1, experts_per_group, spec.n_groups, spec.n_tokens);
    ggml_tensor *top2 = ggml_get_rows(ctx, group_rows, top2_ids);
    ggml_tensor *scores = ggml_reshape_3d(
        ctx, top2, top2->ne[1], top2->ne[2], top2->ne[3]);
    scores = ggml_sum_rows(ctx, scores);
    scores = ggml_reshape_2d(ctx, scores, spec.n_groups, spec.n_tokens);
    ggml_tensor *group_ids =
        ggml_argsort_top_k(ctx, scores, spec.n_groups_used);
    ggml_tensor *selected = ggml_get_rows(ctx, groups, group_ids);
    selection = ggml_set_rows(
        ctx, ggml_fill(ctx, groups, -INFINITY), selected, group_ids);
    selection =
        ggml_reshape_2d(ctx, selection, spec.n_experts, spec.n_tokens);
  }
  return ggml_argsort_top_k(ctx, selection, spec.topk);
}

// Router weights [1, topk, n_tokens] of the selected experts, normalised and
// scaled per the spec.
inline ggml_tensor *route_weights(ggml_context *ctx, const RouterSpec &spec,
                                  ggml_tensor *probs, ggml_tensor *ids,
                                  RouteWeightNodes *nodes = nullptr) {
  ggml_tensor *probs3 =
      ggml_reshape_3d(ctx, probs, 1, spec.n_experts, spec.n_tokens);
  if (nodes)
    nodes->probs3 = probs3;
  ggml_tensor *picked = ggml_get_rows(ctx, probs3, ids);
  if (nodes)
    nodes->picked = picked;
  ggml_tensor *w2 = ggml_reshape_2d(ctx, picked, spec.topk, spec.n_tokens);
  if (nodes)
    nodes->weights2 = w2;
  if (spec.weights_norm) {
    ggml_tensor *sum = ggml_sum_rows(ctx, w2);
    if (nodes)
      nodes->sum = sum;
    sum = spec.weights_norm_epsilon > 0.0f
              ? ggml_scale_bias(ctx, sum, 1.0f, spec.weights_norm_epsilon)
              : ggml_clamp(ctx, sum, 6.103515625e-5f, INFINITY);
    if (nodes)
      nodes->sum_clamped = sum;
    w2 = ggml_div(ctx, w2, sum);
    if (nodes)
      nodes->normalized = w2;
  }
  if (spec.weights_scale != 0.0f && spec.weights_scale != 1.0f) {
    w2 = ggml_scale(ctx, w2, spec.weights_scale);
    if (nodes)
      nodes->scaled = w2;
  }
  ggml_tensor *weights3 =
      ggml_reshape_3d(ctx, w2, 1, spec.topk, spec.n_tokens);
  if (nodes)
    nodes->weights3 = weights3;
  return weights3;
}

// One routed branch's expert tensors. Either gate_up (gate rows then up rows
// per expert) or both gate and up must be set. A model whose experts have no
// gate matrix sets `relu2_clamp` > 0 and leaves gate null: its activation is
// relu_clamp_sqr() of the up projection.
struct ExpertWeights {
  ggml_tensor *gate_up = nullptr;
  ggml_tensor *gate = nullptr;
  ggml_tensor *up = nullptr;
  ggml_tensor *down = nullptr;
  float relu2_clamp = 0.0f;
  bool cpu_graph =
      false;  // the graph runs on the CPU backend only: activations may use CPU-only operations
  bool gateless() const { return relu2_clamp > 0.0f && !gate_up && !gate; }
  bool valid() const { return down && (gate_up || (up && (gate || gateless()))); }
};

// relu(c * tanh(x / c))^2, in llama.cpp's operation order (src/models/nemochonk.cpp).
inline ggml_tensor *relu_clamp_sqr(ggml_context *ctx, ggml_tensor *x, float c) {
  ggml_tensor *t = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f / c)), c);
  return ggml_sqr(ctx, ggml_relu(ctx, t));
}

// The same function for a CPU graph, bitwise equal to the operations above. ggml runs tanh on one
// thread, which costs as much as a third of the experts' matrix products; this runs on all threads
// and skips tanh where relu returns 0.
inline void relu_clamp_sqr_kernel(ggml_tensor *dst, const ggml_tensor *src, int ith, int nth,
                                  void *userdata) {
  const float c = std::bit_cast<float>(uint32_t(reinterpret_cast<uintptr_t>(userdata)));
  const float inverse = 1.0f / c;
  const int64_t n = src->ne[0], first = n * ith / nth, last = n * (ith + 1) / nth;
  for (int64_t row = 0; row < ggml_nrows(src); ++row) {
    const int64_t i1 = row % src->ne[1], i2 = row / src->ne[1] % src->ne[2],
                  i3 = row / src->ne[1] / src->ne[2];
    const auto *x = reinterpret_cast<const float *>(
        static_cast<const char *>(src->data) + i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3]);
    auto *y = reinterpret_cast<float *>(static_cast<char *>(dst->data) + i1 * dst->nb[1] +
                                        i2 * dst->nb[2] + i3 * dst->nb[3]);
    for (int64_t i = first; i < last; ++i) {
      const float v = x[i] * inverse;
      const float r = v > 0.0f ? std::tanh(v) * c : 0.0f;
      y[i] = r * r;
    }
  }
}

inline ggml_tensor *relu_clamp_sqr_cpu(ggml_context *ctx, ggml_tensor *x, float c) {
  return ggml_map_custom1(ctx, x, relu_clamp_sqr_kernel, GGML_N_TASKS_MAX,
                          reinterpret_cast<void *>(uintptr_t(std::bit_cast<uint32_t>(c))));
}

struct FfnNodes {
  ggml_tensor *gate_up = nullptr;  // only on the merged path
  ggml_tensor *gate = nullptr;
  ggml_tensor *up = nullptr;
  ggml_tensor *act = nullptr;
  ggml_tensor *down = nullptr;  // [D, topk, n_tokens], not yet weighted
};

inline ggml_tensor *situ(ggml_context *ctx, ggml_tensor *gate, ggml_tensor *up,
                         float beta, float linear_beta) {
  ggml_tensor *act =
      ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gate, 1.0f / beta)), beta);
  act = ggml_mul(ctx, act, ggml_sigmoid(ctx, gate));
  if (linear_beta > 0.0f)
    up = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f / linear_beta)),
                    linear_beta);
  return ggml_mul(ctx, act, up);
}

// ggml 1.2.0 rejects ggml_mul_mat_id on types that carry a tensor-level scale (NVFP4, F8_E4M3) unless the scale is
// passed to ggml_mul_mat_id_ext. These graphs apply the GGUF's per-expert `.scale` themselves after the product
// (scale_expert_projection, indexed by the original expert ids, which can differ from the placement-local ids), so
// they pass a unit scale: the product is unchanged (x * 1.0f is exact) and so is the operation order.
inline ggml_tensor *mul_mat_id_any(ggml_context *ctx, ggml_tensor *as, ggml_tensor *b, ggml_tensor *ids) {
  if (!ggml_needs_scale(as->type)) return ggml_mul_mat_id(ctx, as, b, ids);
  return ggml_mul_mat_id_ext(ctx, as, b, ids, ggml_arange(ctx, 1.0f, 2.0f, 1.0f), nullptr);
}

// Scale IDs refer to the original expert numbering, which may differ from
// the placement-local IDs used by the matrix multiplications.
inline ggml_tensor *scale_expert_projection(ggml_context *ctx, ggml_tensor *value,
                                             ggml_tensor *scale, ggml_tensor *ids,
                                             int64_t n_tokens) {
  if (!scale) return value;
  ggml_tensor *s = ggml_reshape_3d(ctx, scale, 1, scale->ne[0], 1);
  s = ggml_repeat_4d(ctx, s, 1, scale->ne[0], n_tokens, 1);
  return ggml_mul(ctx, value, ggml_get_rows(ctx, s, ids));
}

inline FfnNodes expert_ffn_situ(ggml_context *ctx, const ExpertWeights &w,
                                 ggml_tensor *input3, ggml_tensor *projection_ids,
                                 ggml_tensor *scale_ids, ggml_tensor *gate_up_scale,
                                 ggml_tensor *down_scale, float beta,
                                 float linear_beta) {
  FfnNodes n;
  n.gate_up = mul_mat_id_any(ctx, w.gate_up, input3, projection_ids);
  if (w.gate_up->type == GGML_TYPE_NVFP4)
    ggml_prec_set_acc(n.gate_up, GGML_PREC_BF16);
  n.gate_up = scale_expert_projection(ctx, n.gate_up, gate_up_scale, scale_ids,
                                      input3->ne[2]);
  const int64_t half = n.gate_up->ne[0] / 2;
  n.gate = ggml_view_3d(ctx, n.gate_up, half, n.gate_up->ne[1],
                        n.gate_up->ne[2], n.gate_up->nb[1], n.gate_up->nb[2], 0);
  n.up = ggml_view_3d(ctx, n.gate_up, half, n.gate_up->ne[1],
                      n.gate_up->ne[2], n.gate_up->nb[1], n.gate_up->nb[2],
                      static_cast<size_t>(half) * n.gate_up->nb[0]);
  // The pinned ggml CPU scale kernel requires contiguous input, whereas the
  // merged projection's split views have a gap between expert rows.
  ggml_tensor *gate = ggml_is_contiguous(n.gate) ? n.gate : ggml_cont(ctx, n.gate);
  ggml_tensor *up = ggml_is_contiguous(n.up) ? n.up : ggml_cont(ctx, n.up);
  n.act = situ(ctx, gate, up, beta, linear_beta);
  n.down = mul_mat_id_any(ctx, w.down, n.act, projection_ids);
  if (w.down->type == GGML_TYPE_NVFP4)
    ggml_prec_set_acc(n.down, GGML_PREC_BF16);
  n.down = scale_expert_projection(ctx, n.down, down_scale, scale_ids, input3->ne[2]);
  return n;
}

// gate/up -> SwiGLU -> down for the experts named by `ids` ([topk, n_tokens]).
// `input3` is [D, 1, n_tokens]. `clamp` > 1e-6 applies the model's SwiGLU
// clamp: `clamp_fused` clamps gate/up before the activation, otherwise the
// activation output is clamped. `clamp_single_op` computes the clamp_fused form
// with one GGML_GLU_OP_SWIGLU_CLAMP node instead of clamp, clamp, silu, mul
// (the CUDA kernel applies the same fminf/fmaxf, silu and product per element,
// so results are bitwise equal for finite values; one pass instead of four).
inline FfnNodes expert_ffn_with_projection_ids(
    ggml_context *ctx, const ExpertWeights &w, ggml_tensor *input3,
    ggml_tensor *gate_ids, ggml_tensor *up_ids, ggml_tensor *down_ids,
    float clamp = 0.0f, bool clamp_fused = false,
    bool fuse_gate_up_pair = false, bool clamp_single_op = false) {
  FfnNodes n;
  if (w.gateless()) {
    n.up = mul_mat_id_any(ctx, w.up, input3, up_ids ? up_ids : gate_ids);
    n.act = w.cpu_graph ? relu_clamp_sqr_cpu(ctx, n.up, w.relu2_clamp)
                        : relu_clamp_sqr(ctx, n.up, w.relu2_clamp);
    n.down = mul_mat_id_any(ctx, w.down, n.act, down_ids ? down_ids : gate_ids);
    return n;
  }
  if (fuse_gate_up_pair && !w.gate_up) {
    n.gate_up = ggml_mul_mat_id_pair(ctx, w.gate, w.up, input3, gate_ids);
    const int64_t tokens = input3->ne[2];
    n.gate = ggml_view_3d(ctx, n.gate_up, n.gate_up->ne[0], n.gate_up->ne[1],
                          tokens, n.gate_up->nb[1], n.gate_up->nb[2], 0);
    n.up = ggml_view_3d(ctx, n.gate_up, n.gate_up->ne[0], n.gate_up->ne[1],
                        tokens, n.gate_up->nb[1], n.gate_up->nb[2],
                        static_cast<size_t>(tokens) * n.gate_up->nb[2]);
  } else if (w.gate_up) {
    // One routed matmul for the adjacent gate+up planes, then zero-copy views.
    n.gate_up = mul_mat_id_any(ctx, w.gate_up, input3, gate_ids);
    const int64_t half = n.gate_up->ne[0] / 2;
    n.gate = ggml_view_3d(ctx, n.gate_up, half, n.gate_up->ne[1],
                          n.gate_up->ne[2], n.gate_up->nb[1], n.gate_up->nb[2],
                          0);
    n.up = ggml_view_3d(ctx, n.gate_up, half, n.gate_up->ne[1],
                        n.gate_up->ne[2], n.gate_up->nb[1], n.gate_up->nb[2],
                        static_cast<size_t>(half) * n.gate_up->nb[0]);
  } else {
    n.up = mul_mat_id_any(ctx, w.up, input3,
                           up_ids ? up_ids : gate_ids);
    n.gate = mul_mat_id_any(ctx, w.gate, input3, gate_ids);
  }
  if (clamp > 1e-6f && clamp_fused && clamp_single_op) {
    n.act = ggml_swiglu_clamp(ctx, n.gate, n.up, clamp);
  } else if (clamp > 1e-6f && clamp_fused) {
    ggml_tensor *up_c = ggml_clamp(ctx, n.up, -clamp, clamp);
    ggml_tensor *gate_c = ggml_clamp(ctx, n.gate, -INFINITY, clamp);
    n.act = ggml_mul(ctx, ggml_silu(ctx, gate_c), up_c);
  } else {
    n.act = ggml_swiglu_split(ctx, n.gate, n.up);
    if (clamp > 1e-6f)
      n.act = ggml_clamp(ctx, n.act, -clamp, clamp);
  }
  n.down = mul_mat_id_any(ctx, w.down, n.act,
                           down_ids ? down_ids : gate_ids);
  return n;
}

inline FfnNodes expert_ffn_with_down_ids(
    ggml_context *ctx, const ExpertWeights &w, ggml_tensor *input3,
    ggml_tensor *ids, ggml_tensor *down_ids, float clamp = 0.0f,
    bool clamp_fused = false) {
  return expert_ffn_with_projection_ids(ctx, w, input3, ids, ids, down_ids,
                                        clamp, clamp_fused);
}

inline FfnNodes expert_ffn(ggml_context *ctx, const ExpertWeights &w,
                           ggml_tensor *input3, ggml_tensor *ids,
                           float clamp = 0.0f, bool clamp_fused = false,
                           bool fuse_gate_up_pair = false,
                           bool clamp_single_op = false) {
  return expert_ffn_with_projection_ids(ctx, w, input3, ids, ids, ids, clamp,
                                        clamp_fused, fuse_gate_up_pair,
                                        clamp_single_op);
}

// Sum over the top-k axis of `experts` ([D, topk, n_tokens]) -> [D, n_tokens].
inline ggml_tensor *sum_topk(ggml_context *ctx, ggml_tensor *experts, int64_t d,
                             int64_t n_tokens, int topk) {
  ggml_tensor *out =
      ggml_view_2d(ctx, experts, d, n_tokens, experts->nb[2], 0);
  // Keep the first expert as a VIEW when topk > 1. ggml-cuda recognizes
  // MUL(expert_outputs, router_weights) -> expert views -> ADD reduction as
  // one weighted-MoE reduction kernel. Materializing view 0 with CONT inserts
  // a node between the MUL and view/add chain, disables that fusion, and
  // launches one small broadcast-add kernel for each remaining top-k route.
  // This matches llama.cpp's build_moe_ffn aggregation order.
  if (topk <= 1)
    return ggml_cont(ctx, out);
  for (int k = 1; k < topk; ++k)
    out = ggml_add(ctx, out,
                   ggml_view_2d(ctx, experts, d, n_tokens, experts->nb[2],
                                static_cast<size_t>(k) * experts->nb[1]));
  return out;
}

}  // namespace moe_routed
