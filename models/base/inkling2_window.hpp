// inkling2_window.hpp -- how many rows a DSpark verify pass should hold, and whether to draft at all.
//
// A verify pass costs more the more rows it holds (eight rows read most of the routed experts), and a draft costs
// time even when it is rejected, so a fixed eight-row round loses to plain decoding when few drafts are accepted.
// Each round the policy picks the verify size that maximises expected tokens per millisecond:
//
//   E[tokens | k drafts verified] = 1 + sum_{i<=k} prod_{j<=i} a_j,   a_j = P(draft j accepted | draft j-1 was)
//   rate(rows = k + 1)            = E / (draft_ms + cost(rows))
//   rate(plain)                   = 1 / cost(1)
//
// a_j is learned online from the draft head's own confidence (bucketed), cost(rows) from measured rounds. When the
// best drafted rate stays below plain, drafting is skipped and only probed now and then.
#pragma once

#include <algorithm>
#include <array>
#include <vector>

namespace inkling2 {

class WindowPolicy {
 public:
  explicit WindowPolicy(int block) : block_(block) {
    for (int r : {2, 3, 4, 6})
      if (r < block) sizes_.push_back(r);
    sizes_.push_back(block);
    cost_.assign(size_t(block) + 1, -1.0);
    seen_.assign(size_t(block) + 1, 0);
  }

  // The verify sizes above one row (one row is the plain step).
  const std::vector<int> &sizes() const { return sizes_; }

  // Whether this round should run the draft. While drafting does not pay, one round in kProbeEvery does anyway.
  bool should_draft() {
    if (!skipping_) {
      // keep the plain-step cost fresh: it is the yardstick every drafted round is judged against
      if (++since_plain_ < kPlainRefresh) return true;
      since_plain_ = 0;
      return false;
    }
    if (++since_probe_ < probe_every_) return false;
    since_probe_ = 0;
    probing_ = true;
    return true;
  }

  // Drafted tokens to ask for this round. Drafting a long chain costs time per token, so once recent rounds never
  // wanted more than kNarrowRows rows only kNarrowRows - 1 tokens are drafted, with a full-width round every
  // kRecheck rounds to notice when longer windows would pay again.
  int horizon() const {
    if (!narrow_) return block_ - 1;
    return since_wide_ >= kRecheck ? block_ - 1 : kNarrowRows - 1;
  }

  // Rows for this round given the draft's per-token confidence (conf.size() == the horizon). 1 means a plain step.
  int choose(const std::vector<float> &conf) {
    if (cost_[size_t(block_)] < 0) return block_;  // measure the full block first
    if (cost_[1] < 0) return 1;                    // then the plain step
    const int usable = int(conf.size());
    std::vector<double> expected(size_t(usable) + 1, 1.0);
    double prefix = 1.0;
    for (int k = 1; k <= usable; ++k) {
      prefix *= accept(conf[size_t(k - 1)]);
      expected[size_t(k)] = expected[size_t(k - 1)] + prefix;
    }
    const double plain = 1.0 / cost(1);
    double best = plain;
    int rows = 1;
    const double draft_ms = draft_cost(usable);
    for (int r : sizes_) {
      if (r - 1 > usable) break;
      const double rate = expected[size_t(r - 1)] / (draft_ms + cost(r));
      if (rate > best) {
        best = rate;
        rows = r;
      }
    }
    // A drafted round that ends up plain still paid for its draft; a drafted window's rate already includes it.
    last_gain_ = rows == 1 ? cost(1) / (draft_ms + cost(1)) : best / plain;
    // A probe whose prediction says "plain" would verify one row and learn nothing, so the estimate could never
    // recover from being too pessimistic. Verify a few rows so the acceptance statistics move.
    if (probing_ && rows == 1 && usable >= kProbeRows - 1) rows = kProbeRows;
    probing_ = false;
    return rows;
  }

  // After a round: `round_ms` is the verify plus state update time for `rows`, `hits` the accepted drafts.
  void observe(int rows, int hits, double round_ms, double draft_ms, bool drafted, const std::vector<float> &conf) {
    // The first round of a size also builds its graph; the second replaces it instead of blending with it.
    double &c = cost_[size_t(rows)];
    const bool warm_up = seen_[size_t(rows)] == 0;
    const double keep = rows == 1 ? 0.5 : 0.8;
    c = c < 0 || seen_[size_t(rows)] == 1 ? round_ms : keep * c + (1.0 - keep) * round_ms;
    seen_[size_t(rows)] = std::min(seen_[size_t(rows)] + 1, 2);
    if (!drafted) return;
    const int wide = int(conf.size()) >= block_ - 1 ? 0 : 1;
    double &d = draft_ms_[wide];
    d = d < 0 ? draft_ms : 0.8 * d + 0.2 * draft_ms;
    if (!narrow_) {
      narrow_streak_ = rows <= kNarrowRows ? narrow_streak_ + 1 : 0;
      if (narrow_streak_ >= kNarrowStreak) {
        narrow_ = true;
        since_wide_ = 0;
      }
    } else if (!wide) {
      if (rows > kNarrowRows) {
        narrow_ = false;
        narrow_streak_ = 0;
      }
      since_wide_ = 0;
    } else {
      ++since_wide_;
    }
    // drafts past the first miss were never compared, so they carry no evidence
    for (int i = 0; i + 1 < rows && i <= hits; ++i) {
      Bucket &b = buckets_[bucket(conf[size_t(i)])];
      b.trials += 1;
      b.hits += i < hits ? 1 : 0;
      if (b.trials > 400) {
        b.trials *= 0.5;
        b.hits *= 0.5;
      }
    }
    if (skipping_) {
      // a probe stands alone: resume on one good prediction, otherwise probe less often
      if (last_gain_ >= kResume) {
        skipping_ = false;
        gain_ = last_gain_;
        probe_every_ = kProbeEvery;
      } else {
        probe_every_ = std::min(probe_every_ * 2, kProbeMax);
      }
      return;
    }
    if (!warm_up) gain_ = 0.6 * gain_ + 0.4 * last_gain_;
    if (gain_ < kStop) {
      skipping_ = true;
      since_probe_ = 0;
    }
  }

  bool skipping() const { return skipping_; }
  double gain() const { return gain_; }
  double cost(int rows) const {
    if (cost_[size_t(rows)] >= 0) return cost_[size_t(rows)];
    int lo = rows, hi = rows;
    while (lo > 1 && cost_[size_t(lo)] < 0) --lo;
    while (hi < block_ && cost_[size_t(hi)] < 0) ++hi;
    const bool has_lo = cost_[size_t(lo)] >= 0, has_hi = cost_[size_t(hi)] >= 0;
    if (has_lo && has_hi) {
      const double t = double(rows - lo) / double(hi - lo);
      return cost_[size_t(lo)] + t * (cost_[size_t(hi)] - cost_[size_t(lo)]);
    }
    if (has_lo) return cost_[size_t(lo)];
    if (has_hi) return cost_[size_t(hi)];
    return 20.0;  // nothing measured yet
  }
  double acceptance(float confidence) const { return accept(confidence); }

 private:
  static constexpr int kBuckets = 8;
  static constexpr int kProbeEvery = 6, kProbeMax = 24;
  static constexpr int kNarrowRows = 4, kNarrowStreak = 16, kRecheck = 24, kPlainRefresh = 24, kProbeRows = 3;
  static constexpr double kStop = 0.95, kResume = 1.05;  // hysteresis on the drafted-to-plain rate ratio
  struct Bucket {
    double hits = 0, trials = 0;
  };

  static size_t bucket(float p) { return size_t(std::clamp(int(p * kBuckets), 0, kBuckets - 1)); }
  double accept(float p) const {
    const Bucket &b = buckets_[bucket(p)];
    const double prior = 0.7 * (double(bucket(p)) + 0.5) / kBuckets;  // the head is overconfident
    constexpr double strength = 3.0;
    return (b.hits + strength * prior) / (b.trials + strength);
  }

  int block_;
  std::vector<int> sizes_;
  std::vector<double> cost_;  // ms per verify-and-update round by rows, -1 until measured
  std::vector<int> seen_;     // rounds observed per row count, capped at 2
  std::array<Bucket, kBuckets> buckets_{};
  double draft_cost(int tokens) const {
    const double full = draft_ms_[0] < 0 ? 4.0 : draft_ms_[0];
    if (tokens >= block_ - 1) return full;
    return draft_ms_[1] < 0 ? 0.6 * full : draft_ms_[1];
  }
  double draft_ms_[2] = {-1.0, -1.0};  // measured draft ms: full width, narrow
  bool narrow_ = false;
  int narrow_streak_ = 0, since_wide_ = 0, since_plain_ = 0;
  double gain_ = 1.2, last_gain_ = 1.2;
  bool skipping_ = false;
  int since_probe_ = 0, probe_every_ = kProbeEvery;
  bool probing_ = false;
};

}  // namespace inkling2
