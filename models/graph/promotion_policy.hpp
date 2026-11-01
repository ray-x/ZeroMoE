#pragma once
// Pure policy for run-time expert promotion into a fixed pool of VRAM cache slots (GLM graph, promote_budget).
// No CUDA, no ggml: unit-tested by tests/test_promotion_policy.cpp.

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace zeromoe::graph {

// Slot a new expert goes to, from one layer's per-slot tables. owner: -2 not ours (static hot expert), -1 free, >= 0 the expert
// held or being copied in; last_use: step of the last route; prior: usage-ranking count of the held expert; busy: copy in flight.
// A free slot first; otherwise the least recently used idle slot (ties: lowest usage prior) that has not been touched in the last
// `min_age` steps. Returns -1 when nothing can be replaced.
inline int pick_slot(const std::vector<int32_t> &owner, const std::vector<uint64_t> &last_use,
                     const std::vector<uint32_t> &prior, const std::vector<uint8_t> &busy, uint64_t clock,
                     uint64_t min_age) {
  for (size_t i = 0; i < owner.size(); ++i)
    if (owner[i] == -1) return (int)i;
  int best = -1;
  for (size_t i = 0; i < owner.size(); ++i) {
    if (owner[i] < 0 || busy[i] || last_use[i] + min_age > clock) continue;
    if (best < 0 || last_use[i] < last_use[(size_t)best] ||
        (last_use[i] == last_use[(size_t)best] && prior[i] < prior[(size_t)best]))
      best = (int)i;
  }
  return best;
}

// Orders one pass's cold experts (expert, times routed this pass) most-likely-needed first: routed most often, then the
// higher usage prior, then the lower expert id (deterministic).
inline void order_candidates(std::vector<std::pair<int32_t, int>> &c, const std::vector<uint32_t> &prior) {
  std::stable_sort(c.begin(), c.end(), [&prior](const auto &a, const auto &b) {
    if (a.second != b.second) return a.second > b.second;
    const uint32_t pa = prior[(size_t)a.first], pb = prior[(size_t)b.first];
    if (pa != pb) return pa > pb;
    return a.first < b.first;
  });
}

}  // namespace zeromoe::graph
