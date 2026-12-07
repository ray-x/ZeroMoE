#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace inkling2 {

inline ggml_tensor *token_input(ggml_context *ctx, ggml_tensor *embeddings,
                                 ggml_tensor *weight, float eps) {
  return ggml_mul(ctx, ggml_rms_norm(ctx, embeddings, eps), weight);
}

inline ggml_tensor *position_scale(ggml_context *ctx, ggml_tensor *positions,
                                    int64_t tokens, int floor, float alpha) {
  ggml_tensor *tau = ggml_scale_bias(ctx, ggml_cast(ctx, positions, GGML_TYPE_F32), 1.0f, 1.0f);
  tau = ggml_log(ctx, ggml_clamp(ctx, ggml_scale(ctx, tau, 1.0f / floor), 1.0f, INFINITY));
  return ggml_reshape_3d(ctx, ggml_scale_bias(ctx, tau, alpha, 1.0f), 1, 1, tokens);
}

// llama.cpp's sequence: x*min(1, t/|x|) = t*x/max(|x|, t), and l2_norm(x, t) = x/max(|x|, t).
// The op order in this file matches llama.cpp so ggml-cuda can fuse the chains.
inline ggml_tensor *clip(ggml_context *ctx, ggml_tensor *cur,
                         ggml_tensor *scale, float threshold) {
  if (scale) cur = ggml_mul(ctx, cur, scale);
  return ggml_scale(ctx, ggml_l2_norm(ctx, cur, threshold), threshold);
}

// Normalized state stacks of one graph, so each block is normalized and copied once.
using MixCache = std::map<std::vector<ggml_tensor *>, ggml_tensor *>;

// The normalized states of list, last first: [norm(l_n-1), ..., norm(l_0)].
inline ggml_tensor *mix_stack(ggml_context *ctx, const std::vector<ggml_tensor *> &list,
                              int64_t hidden, int64_t tokens, MixCache &cache) {
  const auto it = cache.find(list);
  if (it != cache.end()) return it->second;
  // The linear concat is kept: a balanced-tree version measured 1,620.41 vs
  // 1,620.64 tok/s prefill and 47.10 vs 47.05 decode (neutral) on the 5060 Ti.
  ggml_tensor *res = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, list.back(), hidden, 1, tokens), 1e-6f);
  if (list.size() > 1)
    res = ggml_concat(ctx, res, mix_stack(ctx, {list.begin(), list.end() - 1}, hidden, tokens, cache), 1);
  return cache[list] = res;
}

// Attention over the depth: mixes the earlier block outputs and cur with learned
// queries. The result is [queries, hidden, tokens].
inline ggml_tensor *mix(ggml_context *ctx, const std::vector<ggml_tensor *> &blocks,
                        ggml_tensor *cur, ggml_tensor *query, int64_t hidden,
                        int64_t tokens, MixCache *cache = nullptr) {
  MixCache local;
  if (!cache) cache = &local;
  ggml_tensor *states = mix_stack(ctx, {cur}, hidden, tokens, *cache);
  if (!blocks.empty())
    states = ggml_concat(ctx, mix_stack(ctx, blocks, hidden, tokens, *cache), states, 1);
  // one token needs no copy of the queries
  ggml_tensor *queries = tokens == 1 ? query :
      ggml_repeat(ctx, query, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, query->ne[1], tokens));
  ggml_tensor *scores = ggml_mul_mat(ctx, states, queries);
  scores = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt(float(hidden)), 0.0f);
  return ggml_mul_mat(ctx, scores, ggml_cont(ctx, ggml_transpose(ctx, states)));
}

// Row `query` of a mix() result as [hidden, tokens].
inline ggml_tensor *mix_row(ggml_context *ctx, ggml_tensor *mixed, int64_t query,
                            int64_t hidden, int64_t tokens) {
  ggml_tensor *row = ggml_view_3d(ctx, mixed, 1, hidden, tokens, mixed->nb[1],
                                  mixed->nb[2], query * mixed->nb[0]);
  return ggml_reshape_2d(ctx, ggml_cont(ctx, row), hidden, tokens);
}

inline ggml_tensor *control(ggml_context *ctx, ggml_tensor *cur, ggml_tensor *message,
                            ggml_tensor *down, ggml_tensor *gain_weight,
                            ggml_tensor *forget_weight) {
  const int64_t hidden = cur->ne[0], tokens = cur->ne[1];
  // cur and message as two rows of one rms_norm, then side by side
  ggml_tensor *gate = ggml_concat(ctx, ggml_reshape_3d(ctx, cur, hidden, 1, tokens),
                                  ggml_reshape_3d(ctx, message, hidden, 1, tokens), 1);
  gate = ggml_reshape_2d(ctx, ggml_rms_norm(ctx, gate, 1e-6f), 2 * hidden, tokens);
  gate = ggml_mul_mat(ctx, down, gate);
  ggml_tensor *gain = ggml_tanh(ctx, ggml_mul_mat(ctx, gain_weight, gate));
  ggml_tensor *forget = ggml_tanh(ctx, ggml_mul_mat(ctx, forget_weight, gate));
  return ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, forget, cur)),
                  ggml_mul(ctx, gain, message));
}

// Graph-order hooks of a convolution. `expand` places a tensor in the graph now;
// `store` writes the new state right after the concat. Both keep the conv ops
// consecutive, which the fused CUDA kernel needs.
struct ConvOrder {
  std::function<void(ggml_tensor *)> expand;
  std::function<void(ggml_tensor *)> store;
};

struct ConvResult {
  ggml_tensor *output;
  ggml_tensor *last;
};

inline ConvResult convolve(ggml_context *ctx, ggml_tensor *cur, ggml_tensor *weight,
                           ggml_tensor *dynamic, ggml_tensor *history,
                           int64_t offset, int64_t seq_tokens, int64_t n_seqs,
                           const ConvOrder &order = {}) {
  const int64_t width = weight->ne[0], channels = cur->ne[0];
  const int64_t tokens = seq_tokens * n_seqs;
  if (dynamic && order.expand) order.expand(dynamic);
  ggml_tensor *past = ggml_view_3d(ctx, history, width - 1, channels, n_seqs,
                                   history->nb[1], history->nb[2], offset * history->nb[1]);
  ggml_tensor *x = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, channels, seq_tokens, n_seqs));
  x = ggml_concat(ctx, past, x, 0);
  ggml_tensor *last = ggml_view_3d(ctx, x, width - 1, channels, n_seqs,
                                   x->nb[1], x->nb[2], seq_tokens * x->nb[0]);
  if (order.store) order.store(last);
  ggml_tensor *out = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, weight), channels, tokens);
  if (dynamic) {
    const int64_t heads = dynamic->ne[0] / width;
    dynamic = ggml_reshape_3d(ctx, dynamic, width, heads, tokens);
    for (int64_t lag = 0; lag < width; ++lag) {
      ggml_tensor *tap = ggml_view_3d(ctx, dynamic, 1, heads, tokens,
                                      dynamic->nb[1], dynamic->nb[2], lag * dynamic->nb[0]);
      ggml_tensor *window = ggml_view_3d(ctx, x, seq_tokens, channels, n_seqs,
                                         x->nb[1], x->nb[2], (width - 1 - lag) * x->nb[0]);
      window = ggml_cont(ctx, ggml_transpose(ctx, window));
      window = ggml_reshape_3d(ctx, window, channels / heads, heads, tokens);
      ggml_tensor *term = ggml_reshape_2d(ctx, ggml_mul(ctx, window, tap), channels, tokens);
      out = ggml_add(ctx, out, term);
    }
  }
  out = ggml_scale(ctx, ggml_add(ctx, cur, out),
                   1.0f / std::sqrt(float((dynamic ? 2 : 1) * width + 1)));
  if (order.expand) order.expand(out);
  return {out, last};
}

inline ggml_tensor *relative_bias(ggml_context *ctx, ggml_tensor *bias,
                                  ggml_tensor *relative, ggml_tensor *sinks,
                                  ggml_tensor *positions, int64_t heads,
                                  int64_t tokens, int64_t streams) {
  ggml_tensor *table = ggml_mul_mat(ctx, ggml_pad(ctx, bias, 0, 1, 0, 0), relative);
  table = ggml_sub(ctx, table, ggml_reshape_3d(ctx, sinks, 1, heads, tokens));
  table = ggml_cont(ctx, ggml_permute(ctx, table, 1, 0, 2, 3));
  ggml_tensor *gathered = ggml_get_rows(ctx, table, positions);
  gathered = ggml_reshape_4d(ctx, gathered, heads, positions->ne[0], tokens / streams, streams);
  return ggml_cont(ctx, ggml_permute(ctx, gathered, 2, 0, 1, 3));
}

struct LoopStackResult {
  ggml_tensor *output;
  std::vector<ggml_tensor *> blocks;
};

using LayerBuilder = std::function<ggml_tensor *(
    int, int, ggml_tensor *, std::vector<ggml_tensor *> &, ggml_tensor *)>;
using MessageQuery = std::function<ggml_tensor *(int)>;

inline LoopStackResult build_loop_stack(ggml_context *ctx, ggml_tensor *input,
                                        int layers, int start, int end, int passes,
                                        int64_t hidden, int64_t tokens,
                                        const LayerBuilder &layer,
                                        const MessageQuery &query,
                                        MixCache *cache = nullptr) {
  std::vector<ggml_tensor *> blocks;
  ggml_tensor *cur = input;
  for (int l = 0; l < start; ++l)
    cur = layer(l, l, cur, blocks, nullptr);
  ggml_tensor *prelude = cur;
  const auto prelude_blocks = blocks;
  for (int pass = 0; pass < passes; ++pass) {
    // the bank of the previous pass: its blocks after the first core block, and its output
    std::vector<ggml_tensor *> bank;
    ggml_tensor *bank_out = nullptr;
    if (pass > 0) {
      if (blocks.size() <= prelude_blocks.size())
        throw std::logic_error("Inkling loop core did not produce its first block");
      bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
      bank_out = cur;
      cur = prelude;
      blocks = prelude_blocks;
    }
    for (int l = start; l < end; ++l) {
      const int slot = pass == 0 ? l : layers + (pass - 1) * (end - start) + l - start;
      ggml_tensor *messages = pass == 0 ? nullptr :
          mix(ctx, bank, bank_out, query(l), hidden, tokens, cache);
      cur = layer(slot, l, cur, blocks, messages);
    }
  }
  for (int l = end; l < layers; ++l)
    cur = layer(l, l, cur, blocks, nullptr);
  return {cur, std::move(blocks)};
}

inline ggml_tensor *output_logits(ggml_context *ctx, ggml_tensor *cur,
                                   const std::vector<ggml_tensor *> &blocks,
                                   ggml_tensor *query, ggml_tensor *norm_weight,
                                   ggml_tensor *head, int64_t hidden,
                                   int64_t tokens, int64_t vocab, float eps,
                                   float softcap, bool last_only = false) {
  cur = ggml_reshape_2d(ctx, mix(ctx, blocks, cur, query, hidden, tokens), hidden, tokens);
  cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), norm_weight);
  if (last_only)
    cur = ggml_view_2d(ctx, cur, hidden, 1, cur->nb[1], (tokens - 1) * cur->nb[1]);
  cur = ggml_mul_mat(ctx, head, cur);
  ggml_prec_set_acc(cur, GGML_PREC_F32);
  if (softcap != 0.0f)
    cur = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f / softcap)), softcap);
  return ggml_cont(ctx, ggml_view_2d(ctx, cur, vocab, cur->ne[1], cur->nb[1], 0));
}

} // namespace inkling2
