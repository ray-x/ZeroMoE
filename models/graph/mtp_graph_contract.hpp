#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <string>

namespace zeromoe::graph {

struct MtpGraphShape {
  size_t embedding = 0;
  size_t hidden = 0;
  size_t vocab = 0;
  int capacity = 0;
  // Rows one replay may append. 1 is the classic single-token draft step; >1
  // lets a catch-up row and the next proposal share one submission.
  int tokens = 1;
};

struct MtpGraphRequest {
  int position = 0;
  int n_tokens = 1;
  std::span<const float> embedding;
  std::span<const float> hidden;
  std::span<float> next_hidden;
  std::span<float> logits;
};

// Submission failures may already have changed device KV. Only reset makes
// that session reusable; malformed requests rejected before submission do not.
class MtpGraphCursor {
 public:
  explicit MtpGraphCursor(MtpGraphShape shape) : shape_(shape) {}

  std::string validate(const MtpGraphRequest &r) const {
    if (!shape_.embedding || !shape_.hidden || !shape_.vocab ||
        shape_.capacity <= 0)
      return "invalid draft graph shape";
    if (poisoned_) return "draft graph requires reset after execution failure";
    const int n = r.n_tokens;
    if (n < 1 || n > shape_.tokens)
      return "draft graph batch size outside the built shape";
    if (r.position != next_position_)
      return "draft graph accepts only the next sequential position";
    if (r.position < 0 || r.position + n > shape_.capacity)
      return "draft graph context capacity exceeded";
    const size_t rows = static_cast<size_t>(n);
    if (r.embedding.size() != shape_.embedding * rows ||
        r.hidden.size() != shape_.hidden * rows ||
        r.next_hidden.size() != shape_.hidden * rows ||
        r.logits.size() != shape_.vocab * rows)
      return "draft graph input/output shape mismatch";
    const std::less<const float *> before;
    if (before(r.next_hidden.data(), r.logits.data() + r.logits.size()) &&
        before(r.logits.data(), r.next_hidden.data() + r.next_hidden.size()))
      return "draft graph output buffers overlap";
    const auto finite = [](float v) { return std::isfinite(v); };
    for (size_t i = 0; i < r.embedding.size(); ++i)
      if (!finite(r.embedding[i]))
        return "non-finite draft graph input at position " +
               std::to_string(r.position) + ": embedding[" +
               std::to_string(i) + "]";
    for (size_t i = 0; i < r.hidden.size(); ++i)
      if (!finite(r.hidden[i]))
        return "non-finite draft graph input at position " +
               std::to_string(r.position) + ": hidden[" +
               std::to_string(i) + "]";
    return {};
  }

  void commit(int n = 1) { next_position_ += n; }
  // Logical rollback of the draft's attention K/V. Valid because the draft
  // owns only K/V at fixed addresses: rows at or beyond the cursor are masked
  // and overwritten by the next append, so no other state can diverge.
  // Never moves forward, and never un-poisons (a failed submission may have
  // left K/V in an unknown partial state; only reset recovers that).
  std::string rewind(int position) {
    if (poisoned_) return "draft graph requires reset after execution failure";
    if (position < window_start_ || position > next_position_)
      return "draft rewind target outside the committed prefix";
    next_position_ = position;
    return {};
  }
  // Start the draft's K/V at `position`: on an empty session instead of 0, or in a live session at or after
  // next_position() (the driver paused the draft and resumes it on recent rows only). Rows below `position` were never
  // written or are stale, so the graph must mask them (window_start()). Rewinds below it are rejected.
  std::string skip_to(int position) {
    if (poisoned_) return "draft graph requires reset after execution failure";
    if (position < next_position_ || position < 0 || position >= shape_.capacity)
      return "draft skip target invalid or behind the session";
    next_position_ = position;
    window_start_ = position;
    return {};
  }
  int window_start() const { return window_start_; }
  void poison() { poisoned_ = true; }
  void reset() { next_position_ = 0; window_start_ = 0; poisoned_ = false; }
  int next_position() const { return next_position_; }
  bool poisoned() const { return poisoned_; }
  const MtpGraphShape &shape() const { return shape_; }

 private:
  MtpGraphShape shape_;
  int next_position_ = 0;
  int window_start_ = 0;
  bool poisoned_ = false;
};

} // namespace zeromoe::graph
