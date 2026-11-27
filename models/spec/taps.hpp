// taps.hpp -- hidden-state taps a target model publishes for a speculative drafter. Model-neutral: any family's graph reads the
// TapRequest, appends the requested layers' hidden states (in `layers` order) and fills Taps; the drafter (models/spec/drafter.hpp)
// consumes them through the loop in core/cluster_range_net.cpp. There is exactly one tap mechanism: do not add a second one per family.
#pragma once

#include <vector>

namespace zeromoe::spec {

// What the drafter needs from the target, set once when the drafter's metadata is loaded.
struct TapRequest {
  std::vector<int> layers;  // target layers whose hidden state is tapped
  int window = 0;           // prefill positions kept (the drafter's ring length)
  bool active() const { return !layers.empty(); }
};

// What the target publishes (all widths are the target's hidden size, n_embd).
struct Taps {
  std::vector<float> decode;  // [tap][n_embd] of the last decoded position
  int decode_pos = -1;        // that position
  std::vector<float> prefill; // [row][tap][n_embd] of the last prefill's final `prefill_rows` positions
  int prefill_pos0 = -1;      // position of row 0
  int prefill_rows = 0;
};

}  // namespace zeromoe::spec
