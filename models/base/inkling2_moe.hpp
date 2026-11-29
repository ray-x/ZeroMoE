#pragma once

#include "moe_routed_ggml.hpp"

namespace inkling2 {

struct MoeResult {
  ggml_tensor *output = nullptr;
  ggml_tensor *logits = nullptr;
  ggml_tensor *probabilities = nullptr;
  ggml_tensor *ids = nullptr;
  ggml_tensor *weights = nullptr;
  moe_routed::FfnNodes ffn;
};

inline MoeResult route(ggml_context *ctx, ggml_cgraph *graph, ggml_tensor *input,
                        ggml_tensor *router, ggml_tensor *selection_bias,
                        int n_experts, int topk, int tokens, float weights_scale) {
  MoeResult out;
  moe_routed::RouterSpec spec;
  spec.gating = moe_routed::Gating::Sigmoid;
  spec.n_experts = n_experts; spec.topk = topk; spec.n_tokens = tokens;
  spec.weights_norm = true; spec.weights_norm_epsilon = 1e-20f;
  spec.weights_scale = weights_scale;
  moe_routed::RouterGateNodes gate;
  out.probabilities = moe_routed::gate_probs(ctx, spec, router, input, &gate);
  out.logits = gate.logits;
  ggml_prec_set_acc(out.logits, GGML_PREC_F32);
  out.ids = moe_routed::select_ids(ctx, spec, out.probabilities, selection_bias);
  out.weights = moe_routed::route_weights(ctx, spec, out.probabilities, out.ids);
  ggml_build_forward_expand(graph, out.weights);
  return out;
}

inline MoeResult moe(ggml_context *ctx, ggml_cgraph *graph, ggml_tensor *input,
                      ggml_tensor *router, ggml_tensor *selection_bias,
                      const moe_routed::ExpertWeights &experts,
                      ggml_tensor *gate_scale, ggml_tensor *down_scale,
                      int n_experts, int topk, int tokens, float weights_scale,
                      float beta, float linear_beta) {
  auto out = route(ctx, graph, input, router, selection_bias, n_experts,
                   topk, tokens, weights_scale);
  ggml_tensor *x = ggml_reshape_3d(ctx, input, input->ne[0], 1, tokens);
  out.ffn = moe_routed::expert_ffn_situ(ctx, experts, x, out.ids, out.ids,
                                        gate_scale, down_scale, beta, linear_beta);
  ggml_tensor *weighted = ggml_mul(ctx, out.ffn.down, out.weights);
  out.output = moe_routed::sum_topk(ctx, weighted, input->ne[0], tokens, topk);
  return out;
}

} // namespace inkling2
