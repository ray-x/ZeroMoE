// pipeline.hpp -- the pipelined two-host speculative decode loop, shared by every model family.
//
// While the worker (the node that owns the LM head) computes position p, this node runs its own layers for a guess
// of the token at p + 1 (a draft: GLM's NextN, DeepSeek's DSpark, ...). When the kept token at p + 1 equals the guess,
// that boundary goes out at once, so the two layer ranges overlap; otherwise the guessed pass is undone (the family
// rewinds its decode position / state) and p + 1 is computed again with the kept token. The worker only ever sees
// kept tokens, so the output equals plain decode. Per step:
//
//   [pass(cur) if not ready] -> submit(cur) -> guess(p + 1) -> snapshot -> pass(guess, p + 1) -> collect
//   -> kept = keep(step, predicted) -> observe -> hit: swap boundaries | miss: on_miss(p + 1)
//
// Model-specific work lives in the hooks; this file knows nothing about the network protocol or a model's state.
#pragma once

#include <chrono>
#include <expected>
#include <functional>
#include <string>
#include <vector>

namespace zeromoe::spec {

struct PipelineHooks {
  // Runs this node's layers for `token` at `pos` into boundary slot `slot` (0 = current, 1 = speculative).
  std::function<std::expected<void, std::string>(int token, int pos, int slot)> pass;
  // Sends slot 0's boundary for `token` to the worker (non-blocking).
  std::function<std::expected<void, std::string>(int token)> submit;
  // Waits for the worker's answer to the oldest submitted step; returns its predicted next token.
  std::function<std::expected<int, std::string>()> collect;
  // The guess for position `pos`, made after the step for pos - 1 was submitted (the newest collected answer is the
  // previous step's). -1 = no guess. Not called for the first step, whose guess is PipelineStart::first_guess.
  std::function<std::expected<int, std::string>(int pos)> guess;
  // The token kept at the position after step `step` (0-based): the worker's prediction, or a forced token.
  std::function<int(int step, int predicted)> keep;
  // Optional: before the speculative pass (save state the pass changes), after a kept token is known, on a miss
  // (restore that state and rewind the decode position to `pos`).
  std::function<void()> snapshot;
  std::function<void(int pos, int kept)> observe;
  std::function<void(int pos)> on_miss;
  // Hit: slot 1 becomes slot 0 (swap the boundary buffers).
  std::function<void()> swap_slots;
  // Optional per-step report (the caller's log line): step, position computed, hit, redo/spec/wait/step ms.
  std::function<void(long step, int pos, bool hit, double redo_ms, double spec_ms, double wait_ms, double step_ms)>
      observe_step;
};

struct PipelineStart {
  int pos = 0;          // position of the first decode token
  int token = -1;       // the first decode token (the prefill's prediction, or a forced token)
  int first_guess = -1; // guess for pos + 1 that arrived with the prefill result
  int tokens = 0;       // decode steps to run
  int warm_skip = 2;    // steps excluded from the per-token averages (graph build, first-touch)
};

struct PipelineStats {
  long hits = 0, misses = 0, steps = 0, warm_steps = 0;
  double warm_ms = 0, warm_redo = 0, warm_spec = 0, warm_wait = 0, wall_ms = 0;
  double acceptance() const { return hits + misses ? (double)hits / (double)(hits + misses) : 0.0; }
  double warm_ms_per_token() const { return warm_steps ? warm_ms / (double)warm_steps : 0.0; }
};

// Runs start.tokens decode steps; `generated` receives the worker's predictions (one per step, after whatever the
// caller put there). Returns the stats, or the first hook error.
inline std::expected<PipelineStats, std::string> run_pipeline(const PipelineStart &start, const PipelineHooks &h,
                                                              std::vector<int> &generated) {
  using Clock = std::chrono::steady_clock;
  auto ms_since = [](Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
  };
  PipelineStats st;
  int pos = start.pos, cur = start.token, guess = start.first_guess;
  bool cur_ready = false, have_guess = true;
  const auto t_dec = Clock::now();
  for (int step = 0; step < start.tokens; ++step) {
    const auto t_step = Clock::now();
    double redo_ms = 0, spec_ms = 0, wait_ms = 0;
    if (!cur_ready) {
      const auto t0 = Clock::now();
      if (auto r = h.pass(cur, pos, 0); !r) return std::unexpected("pipe pass: " + r.error());
      redo_ms = ms_since(t0);
    }
    if (auto r = h.submit(cur); !r) return std::unexpected("pipe submit: " + r.error());
    const auto t_spec = Clock::now();
    if (!have_guess) {
      auto g = h.guess(pos + 1);
      if (!g) return std::unexpected("pipe guess: " + g.error());
      guess = *g;
    }
    const bool spec = step + 1 < start.tokens && guess >= 0;
    if (spec && h.snapshot) h.snapshot();
    if (spec)
      if (auto r = h.pass(guess, pos + 1, 1); !r) return std::unexpected("pipe spec pass: " + r.error());
    spec_ms = ms_since(t_spec);
    const auto t_wait = Clock::now();
    auto predicted = h.collect();
    if (!predicted) return std::unexpected("pipe collect: " + predicted.error());
    wait_ms = ms_since(t_wait);
    generated.push_back(*predicted);
    const int kept = h.keep(step, *predicted);
    if (h.observe) h.observe(pos + 1, kept);
    const bool hit = spec && kept == guess;
    if (hit) {
      ++st.hits;
      h.swap_slots();
      cur_ready = true;
    } else {
      if (spec) {
        ++st.misses;
        if (h.on_miss) h.on_miss(pos + 1);
      }
      cur_ready = false;
    }
    ++pos;
    cur = kept;
    have_guess = false;
    const double step_ms = ms_since(t_step);
    if (step >= start.warm_skip) {
      st.warm_ms += step_ms;
      st.warm_redo += redo_ms;
      st.warm_spec += spec_ms;
      st.warm_wait += wait_ms;
      ++st.warm_steps;
    }
    ++st.steps;
    if (h.observe_step) h.observe_step(step, pos - 1, hit, redo_ms, spec_ms, wait_ms, step_ms);
  }
  st.wall_ms = ms_since(t_dec);
  return st;
}

}  // namespace zeromoe::spec
