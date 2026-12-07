#pragma once

#include "inkling2_spec.hpp"

#include <limits>
#include <span>

namespace inkling2 {

inline bool attention_indices(int position, int tokens, int capacity, int kv_heads,
                              std::span<int32_t> indices) {
  if (position < 0 || tokens <= 0 || capacity <= 0 || tokens > capacity ||
      position > capacity - tokens || kv_heads <= 0 ||
      int64_t(capacity) * kv_heads > std::numeric_limits<int32_t>::max() ||
      indices.size() != size_t(tokens) * kv_heads)
    return false;
  for (int t = 0; t < tokens; ++t)
    for (int h = 0; h < kv_heads; ++h)
      indices[size_t(t) * kv_heads + h] = h * capacity + position + t;
  return true;
}

inline bool attention_inputs(int position, int tokens, int capacity, int window,
                             int extent, int kv_heads, std::span<int32_t> indices,
                             std::span<int32_t> relative, std::span<float> mask,
                             int active_capacity = 0) {
  if (active_capacity == 0) active_capacity = capacity;
  if (position < 0 || tokens <= 0 || capacity <= 0 || tokens > capacity ||
      position > capacity - tokens || window < 0 || extent <= 0 || kv_heads <= 0 ||
      active_capacity <= 0 || active_capacity > capacity || tokens > active_capacity ||
      position > active_capacity - tokens ||
      int64_t(capacity) * kv_heads > std::numeric_limits<int32_t>::max() ||
      indices.size() != size_t(tokens) * kv_heads ||
      relative.size() != size_t(tokens) * active_capacity || mask.size() != relative.size())
    return false;
  for (int t = 0; t < tokens; ++t) {
    const int query = position + t;
    for (int h = 0; h < kv_heads; ++h)
      indices[size_t(t) * kv_heads + h] = h * capacity + query;
    for (int key = 0; key < active_capacity; ++key) {
      const size_t idx = size_t(t) * active_capacity + key;
      relative[idx] = inkling2_relative_position(query, key, extent);
      const bool visible = key <= query && (window == 0 || query - key < window);
      mask[idx] = visible ? 0.0f : -std::numeric_limits<float>::infinity();
    }
  }
  return true;
}

// Sliding-window form of attention_inputs. The sliding-window slots keep the
// whole cache (keys at their absolute position) but read only the last
// `cells` rows, starting at `key_offset`, and mask/relative-bias only that
// window. That is the same live key set and the same key order the reference
// uses for its rolled sliding-window cache, so nothing is reordered: the
// out-of-window keys are simply not touched.
inline bool attention_inputs_swa(int position, int tokens, int capacity, int window,
                                 int kv_heads, std::span<int32_t> indices,
                                 std::span<int32_t> relative, std::span<float> mask,
                                 int cells, int key_offset) {
  if (position < 0 || tokens <= 0 || capacity <= 0 || window <= 0 || kv_heads <= 0 ||
      // The window must reach the newest key and stay inside the cache; older
      // keys than the window are masked, so a wider window is allowed.
      cells <= 0 || key_offset < 0 || int64_t(key_offset) + cells > capacity ||
      int64_t(key_offset) + cells < int64_t(position) + tokens ||
      int64_t(capacity) * kv_heads > std::numeric_limits<int32_t>::max() ||
      indices.size() != size_t(tokens) * kv_heads ||
      relative.size() != size_t(tokens) * cells || mask.size() != relative.size())
    return false;
  for (int t = 0; t < tokens; ++t) {
    const int query = position + t;
    for (int h = 0; h < kv_heads; ++h)
      indices[size_t(t) * kv_heads + h] = h * capacity + query;
    for (int cell = 0; cell < cells; ++cell) {
      const size_t idx = size_t(t) * cells + cell;
      const int64_t key = int64_t(key_offset) + cell;
      relative[idx] = inkling2_relative_position(query, key, window);
      const bool visible = key <= query && query - key < window;
      mask[idx] = visible ? 0.0f : -std::numeric_limits<float>::infinity();
    }
  }
  return true;
}

} // namespace inkling2
