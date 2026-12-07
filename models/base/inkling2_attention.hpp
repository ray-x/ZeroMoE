#pragma once

#include "inkling2_graph_ops.hpp"

namespace inkling2 {

struct AttentionNodes {
  ggml_tensor *bias = nullptr;
  ggml_tensor *mask = nullptr;
  ggml_tensor *output = nullptr;
};

inline ggml_tensor *attention(ggml_context *ctx, ggml_cgraph *graph,
                               ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                               ggml_tensor *relative, ggml_tensor *sink_logits,
                               ggml_tensor *relative_table, ggml_tensor *query_positions,
                               ggml_tensor *relative_positions, ggml_tensor *mask,
                               ggml_tensor *key_cache,
                               ggml_tensor *value_cache, ggml_tensor *indices,
                               int heads, int kv_heads, int head_dim,
                               int capacity, int tokens, AttentionNodes *nodes = nullptr,
                               int active_capacity = 0, int64_t key_offset = 0,
                               int relative_extent = 0, int sliding_window = 0,
                               bool derive_mask = false,
                               bool capture_materialized_mask = false) {
  if (active_capacity == 0) active_capacity = capacity;
  if (active_capacity < 1 || active_capacity > capacity ||
      key_offset < 0 || key_offset > capacity - active_capacity)
    throw std::invalid_argument("invalid active KV capacity or key window");
  ggml_tensor *krows = ggml_reshape_2d(ctx, ggml_cont(ctx, k), head_dim, int64_t(kv_heads) * tokens);
  ggml_tensor *vrows = ggml_reshape_2d(ctx, ggml_cont(ctx, v), head_dim, int64_t(kv_heads) * tokens);
  ggml_tensor *keys = ggml_set_rows(ctx, key_cache, krows, indices);
  ggml_tensor *values = ggml_set_rows(ctx, value_cache, vrows, indices);
  ggml_build_forward_expand(graph, q);
  ggml_build_forward_expand(graph, v);
  ggml_build_forward_expand(graph, k);
  ggml_build_forward_expand(graph, keys);
  ggml_build_forward_expand(graph, values);
  ggml_tensor *bias = nullptr;
  ggml_tensor *table = ggml_mul_mat(ctx, ggml_pad(ctx, relative_table, 0, 1, 0, 0), relative);
  ggml_tensor *head_mask = nullptr;
  if (derive_mask) {
    if (relative_extent <= 0 || sliding_window < 0)
      throw std::invalid_argument("invalid Inkling relative-mask extent or window");
    // Prefill uses a compact descriptor; Flash Attention derives relative rows
    // and causal/window visibility while loading each K/V tile.
    head_mask = ggml_inkling_rel_mask_derived(
        ctx, table, sink_logits, query_positions, heads, tokens, active_capacity,
        key_offset, relative_extent, sliding_window);
    if (capture_materialized_mask) {
      if (!relative_positions || !mask)
        throw std::invalid_argument("Inkling mask trace requires materialized inputs");
      if (nodes)
        nodes->mask = ggml_inkling_rel_mask(ctx, table, sink_logits,
                                            relative_positions, mask, heads,
                                            tokens, active_capacity);
    } else if (nodes) {
      nodes->mask = nullptr;
    }
  } else {
    if (!relative_positions || !mask)
      throw std::invalid_argument("Inkling decode/verify requires materialized mask inputs");
    head_mask = ggml_inkling_rel_mask(ctx, table, sink_logits, relative_positions,
                                      mask, heads, tokens, active_capacity);
    if (nodes) nodes->mask = head_mask;
  }
  if (nodes) nodes->bias = bias;
  ggml_tensor *sinks = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads), 0.0f);
  const size_t kv_head_stride = keys->nb[1] * size_t(capacity);
  const size_t value_head_stride = values->nb[1] * size_t(capacity);
  // The sliding-window slots read only the last `active_capacity` keys, starting
  // at row key_offset, so the keys stay in position order and out-of-window rows
  // are never touched.
  ggml_tensor *kc = ggml_view_4d(ctx, keys, head_dim, active_capacity, kv_heads, 1,
                                 keys->nb[1], kv_head_stride, kv_head_stride * kv_heads,
                                 key_offset * keys->nb[1]);
  ggml_tensor *vc = ggml_view_4d(ctx, values, head_dim, active_capacity, kv_heads, 1,
                                 values->nb[1], value_head_stride, value_head_stride * kv_heads,
                                 key_offset * values->nb[1]);
  q = ggml_permute(ctx, q, 0, 2, 1, 3);
  ggml_tensor *out = ggml_flash_attn_ext(ctx, q, kc, vc, head_mask,
                                          1.0f / std::sqrt(float(head_dim)), 0.0f, 0.0f);
  ggml_flash_attn_ext_add_sinks(out, sinks);
  ggml_prec_set_acc(out, GGML_PREC_F32);
  out = ggml_reshape_2d(ctx, out, int64_t(head_dim) * heads, tokens);
  if (nodes) nodes->output = out;
  return out;
}

} // namespace inkling2
