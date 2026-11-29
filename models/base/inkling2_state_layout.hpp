#pragma once

#include "inkling2_spec.hpp"

#include <limits>

namespace inkling2 {

struct StateLayout {
  std::vector<int> physical_by_slot;
  size_t kv_bytes = 0;
  size_t conv_bytes = 0;
  size_t conv_channels = 0;
};

inline bool state_layout(const ArchitectureConfig &c, int capacity, StateLayout &out) {
  out = {};
  if (capacity <= 0 || c.n_layers <= 0 || c.head_dim <= 0 || c.hidden <= 0 ||
      c.inkling_shortconv_cache < 2 || c.inkling_loop_count <= 0 ||
      c.inkling_kv_head_counts.size() != size_t(c.n_layers))
    return false;
  const bool linear = c.inkling_loop_start == 0 && c.inkling_loop_end == 0 &&
                      c.inkling_loop_count == 1;
  if (!linear && (c.inkling_loop_start <= 0 || c.inkling_loop_end <= c.inkling_loop_start ||
                  c.inkling_loop_end > c.n_layers))
    return false;
  const int width = c.inkling_loop_end - c.inkling_loop_start;
  const int64_t n_slots = int64_t(c.n_layers) + int64_t(c.inkling_loop_count - 1) * width;
  if (n_slots > 512) return false;
  for (int l = 0; l < c.n_layers; ++l) out.physical_by_slot.push_back(l);
  for (int pass = 1; pass < c.inkling_loop_count; ++pass)
    for (int l = c.inkling_loop_start; l < c.inkling_loop_end; ++l)
      out.physical_by_slot.push_back(l);
  auto multiply = [](size_t a, size_t b, size_t &result) {
    if (b && a > std::numeric_limits<size_t>::max() / b) return false;
    result = a * b;
    return true;
  };
  for (int l : out.physical_by_slot) {
    const int64_t heads = c.inkling_kv_head_counts[l];
    if (heads <= 0 || heads > std::numeric_limits<int32_t>::max() / capacity)
      return false;
    size_t width_bytes, kv_bytes, channels;
    if (!multiply(size_t(heads), size_t(c.head_dim), width_bytes) ||
        !multiply(width_bytes, 2, channels) ||
        channels > std::numeric_limits<size_t>::max() - 2 * size_t(c.hidden) ||
        !multiply(width_bytes, size_t(capacity), kv_bytes) ||
        !multiply(kv_bytes, 4, kv_bytes) ||
        out.kv_bytes > std::numeric_limits<size_t>::max() - kv_bytes)
      return false;
    out.conv_channels = std::max(out.conv_channels, channels + 2 * size_t(c.hidden));
    out.kv_bytes += kv_bytes;
  }
  size_t cells;
  if (!multiply(out.conv_channels, size_t(c.inkling_shortconv_cache - 1), cells) ||
      !multiply(cells, sizeof(float), cells) ||
      !multiply(cells, size_t(n_slots), out.conv_bytes))
    return false;
  return true;
}

} // namespace inkling2
