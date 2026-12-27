// window_policy.hpp -- how many rows a speculative verify pass should hold, and whether to draft at all. Model-neutral:
// Inkling's DSpark loop and the shared MTP driver (models/graph/mtp_speculation.hpp) use it.
//
// A verify pass costs more the more rows it holds (each row routes to its own experts), and a draft costs time even
// when it is rejected, so a fixed window loses to plain decoding when few drafts are accepted. Each round the policy
// picks the verify size that maximises expected tokens per millisecond:
//
//   E[tokens | k drafts verified] = 1 + sum_{i<=k} prod_{j<=i} a_j,   a_j = P(draft j accepted | draft j-1 was)
//   rate(rows = k + 1)            = E / (draft_ms + cost(rows))
//   rate(plain)                   = 1 / cost(1)
//
// a_j is learned online from the draft's own confidence (bucketed), cost(rows) from measured rounds. When the best
// drafted rate stays below plain, drafting is skipped and only probed now and then.
//
// Two kinds of target:
//  * Cheap switching (switch_ms == 0, Inkling): the plain graph and every verify graph are resident. Any round may be
//    plain; the plain cost is refreshed every kPlainRefresh rounds and a probe is a single drafted round.
//  * Expensive switching (switch_ms > 0, GLM5NEXT: one decode graph at a time, a width change rebuilds it): rounds
//    never flip between plain and drafted one at a time. The plain cost is measured once in a short plain stretch,
//    and probes are runs of kProbeRun drafted rounds spaced so their switches cost at most ~kProbeOverhead of decode.
//    The switch time is learned from the first round after each switch (excluded from the per-size costs).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace zeromoe::spec {

class WindowPolicy {
 public:
  struct Options {
    int block = 8;               // the widest verify pass (anchor + drafts)
    std::vector<int> sizes;      // verify sizes > 1, ascending; empty = {2, 3, 4, 6} below block, then block
    bool plain = true;           // a one-row plain step is available
    double switch_ms = 0.0;      // > 0: moving between the plain graph and a verify graph rebuilds (initial estimate)
    int probe_max = 24;          // cheap switching: the most plain rounds between two probes
    // Cheap switching: one slow round says nothing about the draft (the first one after a prompt
    // often is), and a probe whose drafts were all right resumes drafting if it paid off, whatever
    // the confidence predicted.
    bool patient = false;
    // One slow round (a graph build, the first round after a long prompt) raises the learned cost
    // of its size by a few percent only, and a size that has not run for a while is tried again on
    // a confident draft. Without this one outlier can price the drafted windows out, and rounds
    // that never verify never correct the estimate.
    bool robust_costs = false;
    double gain_keep =
        0.7;  // weight of the past in the running gain that decides whether to keep drafting
    int measure_rounds =
        1;  // full-width rounds before their cost is believed (2: the first also builds the graph)
    // Every size is resident, there is no plain step, and the draft makes one token at a time:
    // decide token by token (extend(), choose()) instead of drafting a full window first.
    bool stepwise = false;
  };

  // Inkling's DSpark: every size resident, cheap switching.
  explicit WindowPolicy(int block) : WindowPolicy(Options{block, {}, true, 0.0}) {}

  explicit WindowPolicy(const Options &o)
      : block_(o.block),
        plain_(o.plain),
        switch_ms_(o.switch_ms),
        probe_max_(o.probe_max),
        patient_(o.patient),
        robust_costs_(o.robust_costs),
        measure_rounds_(o.measure_rounds),
        gain_keep_(o.gain_keep),
        stepwise_(o.stepwise) {
    if (o.sizes.empty()) {
      for (int r : {2, 3, 4, 6})
        if (r < block_) sizes_.push_back(r);
      sizes_.push_back(block_);
    } else {
      for (int r : o.sizes)
        if (r > 1 && r <= block_ && (sizes_.empty() || r > sizes_.back())) sizes_.push_back(r);
      if (sizes_.empty() || sizes_.back() != block_) sizes_.push_back(block_);
    }
    cost_.assign(size_t(block_) + 1, -1.0);
    seen_.assign(size_t(block_) + 1, 0);
    warm_.assign(size_t(block_) + 1, 0);
    age_.assign(size_t(block_) + 1, 0);
    kept_.assign(size_t(block_) + 1, Bucket{});
  }

  // The verify sizes above one row (one row is the plain step).
  const std::vector<int> &sizes() const { return sizes_; }
  bool expensive_switch() const { return switch_ms_ > 0.0; }

  // Whether this round should run the draft. While drafting does not pay, probes run anyway.
  bool should_draft() {
    if (!plain_) return true;
    if (expensive_switch()) return should_draft_expensive();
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
    if (stepwise_) return block_ - 1;
    if (!narrow_ || block_ <= kNarrowRows) return block_ - 1;
    return since_wide_ >= kRecheck ? block_ - 1 : kNarrowRows - 1;
  }

  // stepwise: whether to draft one more token after those in `conf`. It is worth its chance of
  // being kept times the time a token takes at the present speed; it costs a draft step and a
  // verified row. Always true for the other policies.
  bool extend(const std::vector<float> &conf) const {
    if (!stepwise_) return true;
    const int n = int(conf.size());
    if (n >= block_ - 1) return false;
    if (n == 0) return true;
    if (const int rows = size_to_measure(); rows > 0) return n < rows - 1;
    double chance = kept_[size_t(n + 1)].trials > 0
                        ? (kept_[size_t(n + 1)].hits + 1.0) / (kept_[size_t(n + 1)].trials + 2.0)
                        : 0.5;
    for (const float c : conf) chance *= accept(c);
    return chance >
           tokens_ / ms_ * (std::max(0.0, step_ms_) + std::max(0.0, cost(n + 2) - cost(n + 1)));
  }

  // Rows for this round given the draft's per-token confidence (conf.size() == the drafted tokens). 1 = a plain step.
  int choose(const std::vector<float> &conf) {
    const int usable = int(conf.size());
    if (stepwise_) return choose_stepwise(conf);
    if (seen_[size_t(block_)] < measure_rounds_ && usable >= block_ - 1)
      return block_;  // measure the full block first
    if (plain_ && !expensive_switch() && cost_[1] < 0) return 1;           // then the plain step
    std::vector<double> expected(size_t(usable) + 1, 1.0);
    double prefix = 1.0;
    for (int k = 1; k <= usable; ++k) {
      prefix *= accept(conf[size_t(k - 1)]);
      expected[size_t(k)] = expected[size_t(k - 1)] + prefix;
    }
    const double draft_ms = draft_cost(usable);
    const bool have_plain = plain_ && cost_[1] >= 0;
    const double plain = have_plain ? 1.0 / cost(1) : 0.0;
    // With expensive switching a drafted round never turns plain on its own: the run-level decision below does that.
    const bool round_may_be_plain = plain_ && !expensive_switch();
    double best = round_may_be_plain ? plain : 0.0;
    int rows = round_may_be_plain ? 1 : sizes_.front();
    for (int r : sizes_) {
      if (r - 1 > usable) break;
      const double rate = expected[size_t(r - 1)] / (draft_ms + cost(r));
      if (rate > best) {
        best = rate;
        rows = r;
      }
    }
    if (rows - 1 > usable) rows = 1;  // nothing drafted that fits a verify size
    if (robust_costs_ && rows == 1 && usable >= sizes_.front() - 1 && conf[0] >= kSureDraft &&
        ++since_verify_ >= kSureRecheck)
      rows = sizes_.front();  // the costs may be out of date
    if (rows > 1) since_verify_ = 0;
    // A drafted round that ends up plain still paid for its draft; a drafted window's rate already includes it.
    if (have_plain) last_gain_ = rows == 1 ? cost(1) / (draft_ms + cost(1)) : best / plain;
    // A probe whose prediction says "plain" would verify one row and learn nothing, so the estimate could never
    // recover from being too pessimistic. Verify a few rows so the acceptance statistics move.
    if (probing_ && rows == 1 && usable >= std::min(kProbeRows, block_) - 1)
      rows = std::min(kProbeRows, block_);
    if (!expensive_switch()) probing_ = false;
    return rows;
  }

  // After a round: `round_ms` is the verify plus state update time for `rows`, `hits` the accepted
  // drafts. `switched`: this round also moved between the plain graph and a verify graph (its time
  // includes the rebuild). `steps`: draft passes inside draft_ms (a round may start with a draft
  // made by the last one).
  void observe(int rows, int hits, double round_ms, double draft_ms, bool drafted,
               const std::vector<float> &conf, bool switched = false, int steps = 0) {
    if (stepwise_) return observe_stepwise(rows, hits, round_ms, draft_ms, conf, steps);
    // Before this round's own time enters the cost.
    const double usual = patient_ && seen_[size_t(rows)] == 2 ? kSlowRound * cost_[size_t(rows)] : round_ms;
    if (switched && expensive_switch()) {
      // The rebuild is learned separately; the round's own cost comes from the rounds that did not switch.
      const double base = cost_[size_t(rows)] >= 0 ? cost_[size_t(rows)] : round_ms * 0.5;
      const double s = std::max(0.0, round_ms - base);
      switch_ms_ = seen_switch_++ == 0 ? std::max(s, 1.0) : std::max(1.0, 0.7 * switch_ms_ + 0.3 * s);
    } else {
      // The first round of a size also builds its graph; the second replaces it instead of blending with it.
      double &c = cost_[size_t(rows)];
      const double keep = rows == 1 ? 0.5 : 0.8;
      const double most = skipping_ && rows > 1
                              ? 1.0
                              : kRobustRise;  // a lone probe may lower the cost, not raise it
      const double ms =
          robust_costs_ && seen_[size_t(rows)] == 2 ? std::min(round_ms, most * c) : round_ms;
      c = c < 0 || seen_[size_t(rows)] == 1 ? round_ms : keep * c + (1.0 - keep) * ms;
      seen_[size_t(rows)] = std::min(seen_[size_t(rows)] + 1, 2);
    }
    const bool warm_up = seen_[size_t(rows)] <= 1;
    if (!drafted) {
      if (expensive_switch() && skipping_) ++plain_rounds_;
      return;
    }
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
    for (int i = 0; i + 1 < rows && i <= hits && i < int(conf.size()); ++i) {
      Bucket &b = buckets_[bucket(conf[size_t(i)])];
      b.trials += 1;
      b.hits += i < hits ? 1 : 0;
      if (b.trials > 400) {
        b.trials *= 0.5;
        b.hits *= 0.5;
      }
    }
    if (!plain_) return;
    if (expensive_switch()) {
      if (!switched) observe_expensive(hits + 1, draft_ms + round_ms);
      return;
    }
    if (skipping_) {
      // a probe stands alone: resume on one good prediction, otherwise probe less often
      const double paid = patient_ && hits > 0 && hits == rows - 1 && cost_[1] > 0
                              ? double(hits + 1) * cost_[1] / (draft_ms + std::min(round_ms, usual))
                              : 0.0;
      if (robust_costs_) {
        // One round wins or loses outright, so resume on the average of the probes and look again
        // soon after a good one. A lone window is slower than one in a run of windows; its learned
        // cost says what resuming would cost.
        const double ms = draft_ms + std::min(round_ms, cost(rows));
        const double measured =
            cost_[1] > 0 && ms > 0 ? double(hits + 1) * cost_[1] / ms : last_gain_;
        gain_ = 0.7 * gain_ + 0.3 * measured;
        skipping_ = gain_ < 1.0;
        probe_every_ = measured > 1.0 ? kProbeEvery : std::min(probe_every_ * 2, probe_max_);
      } else if (last_gain_ >= kResume || paid >= kResume) {
        skipping_ = false;
        // One good round only: the next bad one stops again.
        gain_ = last_gain_ >= kResume ? last_gain_ : kResume;
        probe_every_ = kProbeEvery;
      } else {
        probe_every_ = std::min(probe_every_ * 2, probe_max_);
      }
      return;
    }
    // Keep drafting on what the rounds delivered, not on what the confidence buckets predicted: the buckets size the
    // window, but a draft whose predictions run optimistic (prose) would otherwise never stop. A drafted round's
    // measured gain is its tokens per ms against the plain step's.
    const double ms = draft_ms + std::min(round_ms, usual);
    const double measured = drafted && cost_[1] > 0 && ms > 0
                                ? double(hits + 1) * cost_[1] / ms
                                : last_gain_;
    if (!warm_up) gain_ = gain_keep_ * gain_ + (1.0 - gain_keep_) * measured;
    if (gain_ < kStop) {
      skipping_ = true;
      since_probe_ = 0;
    }
  }

  // New text may suit the draft better than the last: probe soon, whatever earlier probes found.
  // stepwise: a new request also builds its graphs again, and their first runs are slow.
  void expect_change() {
    probe_every_ = kProbeEvery;
    std::fill(warm_.begin(), warm_.end(), 0);
  }

  bool skipping() const { return skipping_; }
  double gain() const { return gain_; }
  double switch_ms() const { return switch_ms_; }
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
  static constexpr int kProbeEvery = 6;
  static constexpr int kNarrowRows = 4, kNarrowStreak = 16, kRecheck = 24, kPlainRefresh = 24,
                       kProbeRows = 3, kSureRecheck = 12;
  static constexpr double kSlowRound = 1.25;
  static constexpr double kRobustRise =
      1.1;  // robust_costs: a round enters the cost of its size as at most this much slower
  static constexpr float kSureDraft = 0.8f;
  static constexpr double kStop = 0.95, kResume = 1.05;  // hysteresis on the drafted-to-plain rate ratio
  // Expensive switching: drafted rounds before the one-off plain measurement, its length, a probe's length, the
  // share of decode time the probes' switches may cost, and the cap on the plain stretch between probes.
  static constexpr int kWarmRounds = 8, kPlainMeasure = 8, kProbeRun = 6, kPlainMax = 2048;
  static constexpr double kProbeOverhead = 0.03;
  // stepwise: a graph's first rounds are slow and not timed, so many rounds are timed before the
  // first choice, and a size that has not run for so long runs again
  static constexpr int kWarm = 2, kTimed = 2, kStale = 256;
  struct Bucket {
    double hits = 0, trials = 0;
    void add(bool hit) {
      if ((trials += 1) > 400) {
        trials *= 0.5;
        hits *= 0.5;
      }
      hits += hit ? 1 : 0;
    }
  };

  // stepwise: the size that has to run next so that its cost is known, or 0.
  int size_to_measure() const {
    for (int r : sizes_)
      if (seen_[size_t(r)] < kTimed) return r;
    for (int r : sizes_)
      if (age_[size_t(r)] >= kStale) return r;
    return 0;
  }

  int choose_stepwise(const std::vector<float> &conf) {
    const int drafted = int(conf.size());
    if (const int rows = size_to_measure(); rows > 0 && drafted >= rows - 1) return rows;
    double tokens = 1.0, chance = 1.0, best = -1.0e9;
    int rows = 1;
    for (int k = 1; k <= drafted; ++k) {
      chance *= accept(conf[size_t(k - 1)]);
      tokens += chance;
      const double value = tokens - tokens_ / ms_ * cost(k + 1);
      if (value > best) {
        best = value;
        rows = k + 1;
      }
    }
    return rows;
  }

  void observe_stepwise(int rows, int hits, double round_ms, double draft_ms,
                        const std::vector<float> &conf, int steps) {
    const auto learn = [](double &mean, double ms) {
      mean = mean < 0 ? ms : 0.9 * mean + 0.1 * std::min(ms, 1.5 * mean);
    };
    for (int &age : age_) ++age;
    age_[size_t(rows)] = 0;
    if (warm_[size_t(rows)] >= kWarm) {
      learn(cost_[size_t(rows)], round_ms);
      seen_[size_t(rows)] = std::min(seen_[size_t(rows)] + 1, kTimed);
      if (steps > 0) learn(step_ms_, draft_ms / steps);
      tokens_ = 0.98 * tokens_ + hits + 1;
      ms_ = 0.98 * ms_ + round_ms + draft_ms;
    } else {
      ++warm_[size_t(rows)];
    }
    for (int i = 0; i + 1 < rows && i <= hits && i < int(conf.size());
         ++i) {  // drafts past the first miss were never compared
      buckets_[bucket(conf[size_t(i)])].add(i < hits);
      kept_[size_t(i + 1)].add(i < hits);
    }
  }

  // Expensive switching: drafted run -> (once) plain measurement -> decide; plain stretch -> probe run -> decide.
  // Decisions use measured rates (tokens * plain cost / ms of draft and verify), not the per-round prediction.
  bool should_draft_expensive() {
    if (!skipping_) {
      // After the warm drafted rounds, measure the plain cost once (its two switches are paid once per policy).
      if (cost_[1] < 0 && drafted_rounds_ >= kWarmRounds) {
        skipping_ = true;
        measuring_plain_ = true;
        plain_rounds_ = 0;
        return false;
      }
      return true;
    }
    if (measuring_plain_) {
      if (plain_rounds_ < kPlainMeasure) return false;
      measuring_plain_ = false;
      return decide_after_run();
    }
    if (probing_) {
      if (run_rounds_ < kProbeRun) return true;
      probing_ = false;
      return decide_after_run();
    }
    if (plain_rounds_ < plain_until_probe_) return false;
    probing_ = true;
    run_rounds_ = 0;
    run_tokens_ = run_ms_ = 0.0;
    return true;
  }

  // End of a drafted run (the warm run or a probe): keep drafting when it beat plain, otherwise go plain and probe
  // again later (twice as late after each failed probe).
  bool decide_after_run() {
    const double g = run_ms_ > 0 && cost_[1] > 0 ? run_tokens_ * cost_[1] / run_ms_ : 0.0;
    run_tokens_ = run_ms_ = 0.0;
    run_rounds_ = 0;
    if (g >= kResume) {
      skipping_ = false;
      gain_ = g;
      plain_until_probe_ = probe_spacing();
      return true;
    }
    plain_rounds_ = 0;
    plain_until_probe_ = had_failed_probe_ ? std::min(plain_until_probe_ * 2, kPlainMax) : probe_spacing();
    had_failed_probe_ = true;
    return false;
  }

  void observe_expensive(int tokens, double ms) {
    ++drafted_rounds_;
    ++run_rounds_;
    run_tokens_ += tokens;
    run_ms_ += ms;
    if (cost_[1] <= 0 || ms <= 0 || skipping_) return;  // no yardstick yet, or a probe (decided at its end)
    const double g = tokens * cost_[1] / ms;
    gain_ = run_rounds_ <= 1 ? g : 0.8 * gain_ + 0.2 * g;
    if (gain_ < kStop && run_rounds_ >= kProbeRun) {
      had_failed_probe_ = false;
      skipping_ = true;
      plain_rounds_ = 0;
      plain_until_probe_ = probe_spacing();
      run_tokens_ = run_ms_ = 0.0;
      run_rounds_ = 0;
    }
  }

  // Plain rounds between probes so that a probe's two switches cost about kProbeOverhead of the decode time.
  int probe_spacing() const {
    const double plain = cost_[1] > 0 ? cost_[1] : 20.0;
    const int n = int(std::ceil(2.0 * switch_ms_ / (kProbeOverhead * plain)));
    return std::clamp(n, 32, kPlainMax);
  }

  static size_t bucket(float p) { return size_t(std::clamp(int(p * kBuckets), 0, kBuckets - 1)); }
  double accept(float p) const {
    const Bucket &b = buckets_[bucket(p)];
    const double prior = 0.7 * (double(bucket(p)) + 0.5) / kBuckets;  // the head is overconfident
    constexpr double strength = 3.0;
    return (b.hits + strength * prior) / (b.trials + strength);
  }
  double draft_cost(int tokens) const {
    const double full = draft_ms_[0] < 0 ? 4.0 : draft_ms_[0];
    if (tokens >= block_ - 1) return full;
    return draft_ms_[1] < 0 ? 0.6 * full : draft_ms_[1];
  }

  int block_;
  bool plain_;
  double switch_ms_;
  int probe_max_;
  bool patient_;
  bool robust_costs_;
  int measure_rounds_;
  double gain_keep_;
  bool stepwise_;
  // stepwise
  std::vector<int> warm_,
      age_;                   // by size: rounds in this request (up to kWarm), rounds since it ran
  std::vector<Bucket> kept_;  // by draft position: accepted, of those the target compared
  double step_ms_ = -1.0;     // one draft pass
  double tokens_ = 1.0, ms_ = 10.0;  // recent rounds, for the present speed
  std::vector<int> sizes_;
  std::vector<double> cost_;  // ms per verify-and-update round by rows, -1 until measured
  std::vector<int> seen_;     // rounds observed per row count, capped at 2
  std::array<Bucket, kBuckets> buckets_{};
  double draft_ms_[2] = {-1.0, -1.0};  // measured draft ms: full width, narrow
  bool narrow_ = false;
  int narrow_streak_ = 0, since_wide_ = 0, since_plain_ = 0, since_verify_ = 0;
  double gain_ = 1.2, last_gain_ = 1.2;
  bool skipping_ = false;
  int since_probe_ = 0, probe_every_ = kProbeEvery;
  bool probing_ = false;
  // expensive switching
  bool measuring_plain_ = false, had_failed_probe_ = false;
  int drafted_rounds_ = 0, run_rounds_ = 0, plain_rounds_ = 0, plain_until_probe_ = 64, seen_switch_ = 0;
  double run_tokens_ = 0.0, run_ms_ = 0.0;
};

}  // namespace zeromoe::spec
