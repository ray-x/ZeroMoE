#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

// DeepSeek V4.1 long-prefill row pruning, following Basalt's
// src/models/deepseek41/prefill.cpp and prefill_plan.hpp.
//
// The first ratio-1 layer is eligible only when it is the last layer to
// own compressed rows and no Engram layer sits at or after it. Every
// later layer then reads old positions through that layer's compressed
// rows. The cutoff includes each later layer's raw sliding window: the
// last prompt token retains the full-read math even though rows before
// the cutoff skip the later layers.
inline int dsv41_prompt_skip_layer(
    int n_layers, std::span<const int64_t> compress_ratios,
    std::span<const int64_t> engram_layers) {
  if (n_layers <= 0 || compress_ratios.size() < static_cast<size_t>(n_layers))
    return -1;
  int skip = -1;
  for (int layer = 0; layer < n_layers && skip < 0; ++layer)
    if (compress_ratios[static_cast<size_t>(layer)] == 1) skip = layer;
  if (skip <= 0) return -1;
  for (int layer = skip; layer < n_layers; ++layer)
    if (compress_ratios[static_cast<size_t>(layer)] != 1) return -1;
  for (int64_t layer : engram_layers)
    if (layer >= skip) return -1;
  return skip;
}

inline int64_t dsv41_prompt_skip_far_below(
    int64_t stop, int n_layers, int skip_layer, int window) {
  return stop - static_cast<int64_t>(n_layers - skip_layer) * (window - 1) - window;
}

// Rows [0, local_cut) of this chunk may stop at the skip layer's
// compressor. prompt_end is the absolute position after the last prompt
// token (Basalt's pos0 + n + rows_after). Zero/negative means unknown and
// conservatively disables pruning. The return value is clamped to the
// chunk: zero preserves the ordinary full graph, n_tokens means every row
// is far. The caller decides how to satisfy its per-chunk output contract.
inline int dsv41_prompt_skip_local_cut(
    int pos_base, int n_tokens, int64_t prompt_end, int n_layers,
    std::span<const int64_t> compress_ratios,
    std::span<const int64_t> engram_layers, int window) {
  if (pos_base < 0 || n_tokens <= 0 || prompt_end <= 0 || window <= 0) return 0;
  const int skip = dsv41_prompt_skip_layer(n_layers, compress_ratios, engram_layers);
  if (skip < 0) return 0;
  const int64_t cut = dsv41_prompt_skip_far_below(prompt_end, n_layers, skip, window) - pos_base;
  return static_cast<int>(std::clamp<int64_t>(cut, 0, n_tokens));
}
