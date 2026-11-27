// drafter.hpp -- the interface of a speculative drafter that is fed hidden-state taps of the target model.
//
// A drafter proposes a block of tokens for the positions after an anchor token. DeepSeek's DSpark (models/deepseek/dspark_draft.hpp) is the
// implementation today; the loop that uses a drafter (models/spec/pipeline.hpp, core/cluster_range_net.cpp) only sees this interface.
//
// Data flow, per committed position: the target publishes taps (models/spec/taps.hpp: the hidden state at `tap_layers()`, concatenated),
// the caller injects them with inject(), then asks draft(anchor_token, anchor_pos) for the next block.
#pragma once

#include <cstdint>
#include <vector>

namespace zeromoe::spec {

// One block of proposals.
struct DraftBlock {
  std::vector<int32_t> tokens;    // block_size() proposed tokens; slot 0 predicts the token after the anchor
  std::vector<float> confidence;  // per slot, in [0, 1]
  double ms = 0.0;                // wall time of this draft() call
};

class Drafter {
 public:
  virtual ~Drafter() = default;

  virtual int block_size() const = 0;  // tokens proposed per draft() call
  virtual int window() const = 0;      // positions of target features the drafter keeps (its ring length)
  virtual int n_embd() const = 0;      // width of one tap
  virtual int n_taps() const = 0;      // taps per position
  virtual const std::vector<int> &tap_layers() const = 0;  // target layers whose hidden states feed the drafter, in tap order

  // One committed position's taps: n_taps() * n_embd() floats, tap 0 first. Returns false on a device/graph failure.
  virtual bool inject(const float *taps, int pos, double *ms = nullptr) = 0;
  // Forget the injected positions (a new request).
  virtual void reset() = 0;
  // Propose a block after `anchor_token` at `anchor_pos`. Positions before the anchor must have been injected.
  virtual bool draft(int anchor_token, int anchor_pos, DraftBlock &out) = 0;
  // Optional: keep the drafter's device at working clocks for about `microseconds` (see the implementation).
  virtual void keep_warm(int /*microseconds*/) {}
};

}  // namespace zeromoe::spec
