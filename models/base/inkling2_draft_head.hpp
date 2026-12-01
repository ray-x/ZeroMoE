#pragma once

#include "inkling2_draft_weights.hpp"

namespace inkling2 {

struct SmallDraftHeadStep {
  ggml_tensor *state;
  ggml_tensor *logits;
  ggml_tensor *token;
  ggml_tensor *margin;  // top1 - top2 logit, a confidence proxy for the slot
};

// llama.cpp d01a4ebff, src/models/dspark.cpp: inkling2_head_step.
// With an unfused vocabulary projection, evaluate the base and recurrent
// correction independently before adding them, as in the reference.
inline SmallDraftHeadStep small_draft_head_step(
    ggml_context *ctx, const SmallDraftWeights &weights, ggml_tensor *output_weight,
    ggml_tensor *fold, ggml_tensor *fold_bias,
    ggml_tensor *state, ggml_tensor *previous_token, ggml_tensor *context,
    ggml_tensor *hidden, ggml_tensor *base_logits, int vocab, float softcap) {
  constexpr int rank = SmallDraftCheckpoint::markov_rank;
  auto *embedding = ggml_get_rows(ctx, weights.at("markov_head.markov_w1.weight"),
                                  previous_token);
  auto *features = ggml_concat(ctx, hidden, context, 0);
  auto *joint = ggml_concat(ctx, ggml_concat(ctx, state, embedding, 0), features, 0);
  joint = ggml_add(ctx, ggml_mul_mat(ctx, weights.at("markov_head.rnn_proj.weight"), joint),
                   ggml_cast(ctx, weights.at("markov_head.rnn_proj.bias"), GGML_TYPE_F32));
  const auto project = [&](int part) {
    return ggml_cont(ctx, ggml_view_2d(ctx, joint, rank, joint->ne[1],
                                      joint->nb[1], part * rank * joint->nb[0]));
  };
  auto *gate = ggml_sigmoid(ctx, project(0));
  auto *candidate = ggml_tanh(ctx, project(1));
  state = ggml_add(ctx, candidate, ggml_mul(ctx, gate, ggml_sub(ctx, state, candidate)));
  // lm_head * (hidden_out * tanh(...) + bias) is folded once into
  // (lm_head * hidden_out) * tanh(...) + lm_head * bias. The per-step Markov
  // correction then reads a [vocab, rank] matrix instead of the [vocab, hidden]
  // head: 200k x 256 instead of 200k x 4608 per draft step.
  auto *latent = ggml_tanh(ctx, project(2));
  auto *bias = ggml_add(ctx, ggml_mul_mat(ctx, fold, latent), fold_bias);
  ggml_prec_set_acc(bias, GGML_PREC_F32);
  auto *base = base_logits;
  if (!base) {
    base = ggml_mul_mat(ctx, output_weight, hidden);
    ggml_prec_set_acc(base, GGML_PREC_F32);
  }
  auto *logits = ggml_add(ctx, base, bias);
  logits = ggml_cont(ctx, ggml_view_2d(ctx, logits, vocab, hidden->ne[1], logits->nb[1], 0));
  if (softcap > 0)
    logits = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, logits, 1.0f / softcap)), softcap);
  // Confidence proxy: the gap between the two best draft logits. This does not
  // alter the proposal (argmax) and only reads the distribution already built.
  auto *columns = ggml_reshape_3d(ctx, logits, 1, vocab, logits->ne[1]);
  auto *top = ggml_top_k(ctx, logits, 2);
  auto *values = ggml_get_rows(ctx, columns, top);
  auto *flat = ggml_cont_1d(ctx, values, 2);
  auto *order = ggml_argsort(ctx, flat, GGML_SORT_ORDER_DESC);
  auto *sorted = ggml_get_rows(ctx, ggml_reshape_3d(ctx, flat, 1, 2, 1), order);
  auto *margin = ggml_sub(ctx, ggml_reshape_1d(ctx, ggml_view_1d(ctx, sorted, 1, 0), 1),
                          ggml_reshape_1d(ctx, ggml_view_1d(ctx, sorted, 1,
                                                            sorted->nb[1]), 1));
  return {state, logits, ggml_argmax(ctx, logits), margin};
}

// Slot zero supplies the anchor. Slots one through seven each predict a
// token and condition the next slot on that token's Markov embedding.
struct SmallDraftProposals {
  ggml_tensor *tokens;
  ggml_tensor *margins;  // [block_size - 1]
};

inline SmallDraftProposals small_draft_greedy_proposals(
    ggml_context *ctx, const SmallDraftWeights &weights, ggml_tensor *output_weight,
    ggml_tensor *fold, ggml_tensor *fold_bias,
    ggml_tensor *anchor_id, ggml_tensor *context, ggml_tensor *block_hidden,
    int vocab, float softcap, int steps) {
  auto *state = ggml_fill(ctx, ggml_new_tensor_2d(
      ctx, GGML_TYPE_F32, SmallDraftCheckpoint::markov_rank, 1), 0.0f);
  auto *previous = anchor_id;
  ggml_tensor *proposals = nullptr;
  ggml_tensor *margins = nullptr;
  // The seven base logits use block-hidden rows 1..steps, which are already
  // known, so one M=steps matmul replaces seven M=1 GEMVs (one weight read
  // instead of seven). The recurrent correction chain stays sequential.
  auto *hidden_rows = ggml_view_2d(ctx, block_hidden, block_hidden->ne[0], steps,
                                   block_hidden->nb[1], block_hidden->nb[1]);
  auto *bases = ggml_mul_mat(ctx, output_weight, hidden_rows);
  ggml_prec_set_acc(bases, GGML_PREC_F32);
  for (int i = 1; i <= steps; ++i) {
    auto *hidden = ggml_view_2d(ctx, block_hidden, block_hidden->ne[0], 1,
                               block_hidden->nb[1], i * block_hidden->nb[1]);
    auto *base = ggml_view_2d(ctx, bases, bases->ne[0], 1, bases->nb[1],
                              size_t(i - 1) * bases->nb[1]);
    auto step = small_draft_head_step(ctx, weights, output_weight, fold, fold_bias,
                                      state, previous, context, hidden, base, vocab, softcap);
    state = step.state;
    previous = step.token;
    proposals = proposals ? ggml_concat(ctx, proposals, previous, 0) : previous;
    margins = margins ? ggml_concat(ctx, margins, step.margin, 0) : step.margin;
  }
  return {proposals, margins};
}

} // namespace inkling2
