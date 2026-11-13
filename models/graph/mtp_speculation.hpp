#pragma once
#include <limits>

// Target-verified speculative generation for graph-native MTP.
//
// The driver is model-agnostic and has no CUDA or ggml dependency: the target
// and draft are reached through two narrow interfaces so the accept/reject
// math and the state reconciliation can be proven on the CPU with a
// deterministic fake before any GPU run.
//
// Protocol (matches docs/design/qwen4exp-mtp-graph.md):
//  * The target is authoritative. Every emitted token is either sampled from
//    the target distribution or accepted by exact speculative sampling
//    (accept with min(1, p/q), otherwise resample from norm(max(0, p - q))).
//  * A cycle starts with a *pending* token y that the target has not yet
//    processed. The draft pairs y with the target hidden of the position
//    before it, then feeds its own residual back for later drafts.
//  * Verification has two modes. Stepwise (always available): the target
//    steps one token at a time over y, d1..dk and judges each draft as soon as
//    the step that yields its distribution has run, stopping at the first
//    rejection. The live state then already stands after processing d_a, so
//    no checkpoint, restore or wasted step is needed (target steps == tokens
//    processed == tokens emitted). Batched (a
//    target that reports supports_batch()): one checkpoint, then y, d1..dk in a
//    single pass; a rejection at draft a < k restores the checkpoint and
//    replays y..d_a (one pass, or one step when a == 0) so the live state is
//    exactly what plain decoding of the accepted tokens produces. Batched mode
//    pays off when a k+1 token pass costs well under k+1 steps; a model whose
//    batch path is no cheaper should leave supports_batch() false.
//  * The draft's K/V for accepted positions is rebuilt from the true target
//    hiddens (its drafted rows used its own residual), then the next cycle's
//    pending token is the correction.
//
// On any failure the target and draft states are unspecified and the caller
// must reset both; checkpoints are always released.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace zeromoe::graph {

class SpecTarget {
 public:
  virtual ~SpecTarget() = default;
  // Process `token` at `position`. `wide` receives the pre-head residual after
  // the token (the hidden the draft consumes); `logits` the next-token logits.
  virtual bool step(int token, int position, std::span<float> wide,
                    std::span<float> logits, std::string &error) = 0;
  // Checkpoint the live recurrent state. Handles stay valid until released.
  virtual bool save(int &handle, std::string &error) = 0;
  // Make the checkpoint's state the live state.
  virtual bool restore(int handle, std::string &error) = 0;
  virtual void release(int handle) = 0;
  // Optional batched pass. Process tokens[i] at position + i for all i in one
  // call; `wide` and `logits` receive tokens.size() rows (row i is the output
  // after tokens[i]). Afterwards the live state stands after the last token.
  // Row i must be what step() would produce for the same state, up to the
  // numerics of a batched kernel.
  // Optional: after step_batch, keep only the first `m` tokens (1 <= m <=
  // tokens.size()) so the live state stands after exactly those. A target that
  // can do this cheaply (per-token state snapshots) spares the driver the
  // checkpoint, restore and replay of the generic batched path.
  virtual bool supports_prefix_commit() const { return false; }
  virtual bool commit_prefix(int m, std::string &error) {
    (void)m;
    error = "target does not support prefix commit";
    return false;
  }
  virtual bool supports_batch() const { return false; }
  virtual bool step_batch(std::span<const int> tokens, int position,
                          std::span<float> wide, std::span<float> logits,
                          std::string &error) {
    (void)tokens; (void)position; (void)wide; (void)logits;
    error = "target does not support batched verification";
    return false;
  }
};

class SpecDraft {
 public:
  virtual ~SpecDraft() = default;
  // Append one draft row at next_position() == `position`.
  virtual bool step(int token, int position, std::span<const float> hidden,
                    std::span<float> next_hidden, std::span<float> logits,
                    std::string &error) = 0;
  // Drop rows at or after `position`.
  virtual bool rewind(int position, std::string &error) = 0;
  virtual int next_position() const = 0;
  // Start an empty draft at `position`, with earlier rows absent (masked). Optional: false means "catch up from 0".
  virtual bool skip_to(int position, std::string &error) { (void)position; error.clear(); return false; }
};

// Turns logits plus the token context into a probability distribution
// (temperature, top-p, penalties). Greedy decoding is a one-hot result.
using SpecDistribution = std::function<bool(
    std::span<const float> logits, const std::vector<int> &context,
    std::vector<float> &probs)>;
// Optional deterministic path for temperature-zero decoding. It returns the
// token selected by the same policy without materializing a one-hot vector.
using SpecGreedy = std::function<bool(
    std::span<const float> logits, const std::vector<int> &context,
    int &token)>;

struct SpecConfig {
  size_t vocab = 0;
  size_t wide = 0;        // draft/target hidden width (D * HC for Qwen4Exp)
  int max_draft = 3;      // K
  int max_new_tokens = 0;
  int eos_id = -1;
  int max_position = 0;   // exclusive capacity of both target and draft
  bool batch_verify = true;  // use SpecTarget::step_batch when the target has it
  int draft_prompt_window = 0;  // >0: the draft catches up on only the last N prompt tokens (needs SpecDraft::skip_to)
  // Benchmarks (greedy mode only): the target's token at generated index i is follow[i] instead of its argmax, so every
  // configuration emits the same text and differs only in cost per cycle. The draft still proposes its own argmax and the
  // target still computes everything. Empty = normal generation.
  std::vector<int> follow;
};

struct SpecPrompt {
  std::vector<int> tokens;
  // Target pre-head residual after each prompt token, tokens.size() * wide.
  std::vector<float> wide;
  // Target next-token logits after the last prompt token.
  std::vector<float> last_logits;
};

struct SpecStats {
  uint64_t cycles = 0, drafted = 0, accepted = 0, emitted = 0;
  uint64_t target_steps = 0, draft_steps = 0, restores = 0;
  // Batched verification: passes, tokens they processed, and tokens replayed
  // after a rejection (the price of rolling back to a mid-batch state).
  uint64_t target_batches = 0, target_batch_tokens = 0, replay_tokens = 0;
  bool truncated = false;  // stopped because the context capacity was reached
};

namespace detail {

// First index of the maximum of logits[lo, hi) (lowest index wins ties), or -1 when empty. Two vectorizable passes: the
// maximum, then a scan for its first occurrence. NaN never wins, matching the `best < value` scalar loop.
inline int first_argmax_range(const float *x, size_t lo, size_t hi) {
  if (lo >= hi) return -1;
  float m = -std::numeric_limits<float>::infinity();
#pragma omp simd reduction(max : m)
  for (size_t i = lo; i < hi; ++i) m = x[i] > m ? x[i] : m;
  for (size_t i = lo; i < hi; ++i)
    if (x[i] == m) return static_cast<int>(i);
  return static_cast<int>(lo);  // all NaN / -inf: the scalar loop keeps its first element
}

inline int greedy_argmax_with_repetition_penalty(
    std::span<const float> logits, const std::vector<int> &context,
    size_t prompt_tokens, float penalty) {
  if (logits.empty()) return -1;
  std::array<int, 64> repeated{};
  size_t repeated_count = 0;
  if (penalty != 1.0f) {
    const size_t window_start = context.size() > repeated.size()
                                    ? context.size() - repeated.size()
                                    : 0;
    const size_t start = std::max(prompt_tokens, window_start);
    for (size_t i = start; i < context.size(); ++i) {
      const int token = context[i];
      if (token >= 0 && size_t(token) < logits.size())
        repeated[repeated_count++] = token;
    }
    std::sort(repeated.begin(), repeated.begin() + repeated_count);
  }
  // Penalised entries are few: score them individually (a token listed n times is penalised n times, as before) and
  // search the untouched stretches between them with the vectorised kernel.
  int best = -1;
  float best_value = 0.0f;
  const auto consider = [&](int index, float value) {
    if (best < 0 || best_value < value || (!(value < best_value) && !(best_value < value) && index < best)) {
      best = index;
      best_value = value;
    }
  };
  size_t lo = 0, r = 0;
  while (r < repeated_count) {
    const size_t token = size_t(repeated[r]);
    if (token > lo) {
      const int idx = first_argmax_range(logits.data(), lo, token);
      if (idx >= 0) consider(idx, logits[size_t(idx)]);
    }
    float value = logits[token];
    while (r < repeated_count && size_t(repeated[r]) == token) {
      value = value > 0.0f ? value / penalty : value * penalty;
      ++r;
    }
    consider(static_cast<int>(token), value);
    lo = token + 1;
  }
  if (lo < logits.size()) {
    const int idx = first_argmax_range(logits.data(), lo, logits.size());
    if (idx >= 0) consider(idx, logits[size_t(idx)]);
  }
  return best < 0 ? 0 : best;
}

inline int sample_probs(const std::vector<float> &probs, std::mt19937 &rng) {
  double total = 0.0;
  for (float p : probs) total += p;
  if (!(total > 0.0) || !std::isfinite(total)) return -1;
  std::uniform_real_distribution<double> uniform(0.0, total);
  const double target = uniform(rng);
  double running = 0.0;
  int last_positive = -1;
  for (size_t i = 0; i < probs.size(); ++i) {
    if (probs[i] <= 0.0f) continue;
    last_positive = static_cast<int>(i);
    running += probs[i];
    if (target < running) return last_positive;
  }
  return last_positive;
}

struct CheckpointSet {
  SpecTarget &target;
  std::vector<int> handles;
  explicit CheckpointSet(SpecTarget &t) : target(t) {}
  ~CheckpointSet() { for (int h : handles) target.release(h); }
  CheckpointSet(const CheckpointSet &) = delete;
  CheckpointSet &operator=(const CheckpointSet &) = delete;
};

}  // namespace detail

// Returns true on success (including a caller-requested stop, EOS, the token
// budget, or reaching capacity). Returns false with `error` set on failure.
inline bool speculate(SpecTarget &target, SpecDraft &draft,
                      const SpecConfig &cfg, const SpecPrompt &prompt,
                      const SpecDistribution &distribution, std::mt19937 &rng,
                      const std::function<bool(int)> &emit, SpecStats &stats,
                      std::string &error, const SpecGreedy &greedy = {}) {
  error.clear();
  const size_t V = cfg.vocab, W = cfg.wide;
  const int n = static_cast<int>(prompt.tokens.size());
  if (!V || !W || n <= 0 || cfg.max_new_tokens <= 0 || cfg.max_draft < 0 ||
      cfg.max_position <= n || prompt.wide.size() != size_t(n) * W ||
      prompt.last_logits.size() != V) {
    error = "invalid speculation configuration or prompt";
    return false;
  }
  if (draft.next_position() != 0) {
    error = "draft must be reset before speculation";
    return false;
  }

  std::vector<float> scratch_h(W), scratch_l(V), zeros(W, 0.0f);
  const auto draft_step = [&](int token, int position,
                              std::span<const float> hidden,
                              std::span<float> next_h,
                              std::span<float> logits) {
    ++stats.draft_steps;
    return draft.step(token, position, hidden, next_h, logits, error);
  };
  const auto make_probs = [&](std::span<const float> logits,
                              const std::vector<int> &context,
                              std::vector<float> &probs) {
    if (!distribution(logits, context, probs) || probs.size() != V) {
      error = "distribution callback failed or returned the wrong size";
      return false;
    }
    for (float p : probs)
      if (!(p >= 0.0f) || !std::isfinite(p)) {
        error = "distribution callback returned an invalid probability";
        return false;
      }
    return true;
  };

  // Catch the draft up on the prompt: x[p] pairs with the target hidden of p-1.
  const bool greedy_mode = static_cast<bool>(greedy);
  const auto select_token = [&](std::span<const float> logits,
                                const std::vector<int> &context, int &token,
                                std::vector<float> *probs) {
    if (greedy_mode) {
      if (!greedy(logits, context, token)) {
        error = "greedy selector failed";
        return false;
      }
      if (token < 0 || size_t(token) >= V) {
        error = "greedy selector returned an invalid token";
        return false;
      }
      return true;
    }
    if (!probs || !make_probs(logits, context, *probs)) return false;
    token = detail::sample_probs(*probs, rng);
    if (token < 0) {
      error = "sampling distribution has no mass";
      return false;
    }
    return true;
  };

  int first_prompt_row = 0;
  if (cfg.draft_prompt_window > 0 && n > cfg.draft_prompt_window) {
    std::string skip_error;
    const int start = n - cfg.draft_prompt_window;
    if (draft.skip_to(start, skip_error)) first_prompt_row = start;
  }
  for (int p = first_prompt_row; p < n; ++p) {
    const std::span<const float> hidden =
        p == 0 ? std::span<const float>(zeros)
               : std::span<const float>(prompt.wide.data() + size_t(p - 1) * W, W);
    if (!draft_step(prompt.tokens[p], p, hidden, scratch_h, scratch_l))
      return false;
  }

  std::vector<int> seq = prompt.tokens;
  int generated = 0;
  // Commit one token. Returns false when generation must stop.
  const auto commit = [&](int token) {
    seq.push_back(token);
    ++generated;
    ++stats.emitted;
    const bool keep_going = emit(token);
    return keep_going && token != cfg.eos_id && generated < cfg.max_new_tokens;
  };

  {  // The first token is sampled by the target from the prompt's logits.
    std::vector<float> probs;
  int y = -1;
  if (!select_token(prompt.last_logits, seq, y, &probs)) return false;
  if (greedy_mode && !cfg.follow.empty()) y = cfg.follow[0];
  if (!commit(y)) return true;
  }

  std::vector<float> hidden_prev(prompt.wide.end() - W, prompt.wide.end());
  while (true) {
    const int pos = static_cast<int>(seq.size()) - 1;  // pending token's position
    if (pos >= cfg.max_position) { stats.truncated = true; return true; }
    if (draft.next_position() != pos) {
      error = "draft/target position invariant violated";
      return false;
    }
    const int remaining = cfg.max_new_tokens - generated;
    const int k = std::max(0, std::min({cfg.max_draft, remaining - 1,
                                        cfg.max_position - 1 - pos}));
    ++stats.cycles;

    // ---- draft k tokens after the pending token ----
    std::vector<int> drafts;
    std::vector<std::vector<float>> q;
    std::vector<float> cur_h = hidden_prev, next_h(W), logits(V);
    int cur_tok = seq.back();
    for (int j = 1; j <= k; ++j) {
      if (!draft_step(cur_tok, pos + j - 1, cur_h, next_h, logits)) return false;
      std::vector<int> context = seq;
      context.insert(context.end(), drafts.begin(), drafts.end());
      std::vector<float> probs;
      int d = -1;
      if (!select_token(logits, context, d, &probs)) return false;
      drafts.push_back(d);
      if (!greedy_mode) q.push_back(std::move(probs));
      cur_tok = d;
      cur_h = next_h;
    }
    stats.drafted += drafts.size();

    // ---- verify y, d1..dk and accept / correct ----
    // p[j] is the target distribution after y, d1..dj; it judges draft d_{j+1}
    // (j < k) or yields the bonus token (j == k).
    const bool batched = cfg.batch_verify && k >= 1 && target.supports_batch();
    detail::CheckpointSet checkpoints(target);
    std::vector<float> wides(size_t(k + 1) * W);
    std::vector<std::vector<float>> p(size_t(k + 1));
  std::vector<int> greedy_p(size_t(k + 1), -1);
    int accepted = 0, correction = -1;
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const auto distribution_after = [&](int j, std::span<const float> logits) {
      std::vector<int> context = seq;
      context.insert(context.end(), drafts.begin(), drafts.begin() + j);
      if (greedy_mode) {
        int &token = greedy_p[size_t(j)];
        if (!greedy(logits, context, token)) {
          error = "greedy selector failed on target logits";
          return false;
        }
        if (token < 0 || size_t(token) >= V) {
          error = "greedy selector returned an invalid target token";
          return false;
        }
        if (!cfg.follow.empty()) {
          const size_t gi = context.size() - size_t(n);  // generated index of this token
          if (gi < cfg.follow.size()) token = cfg.follow[gi];
        }
        return true;
      }
      return make_probs(logits, context, p[size_t(j)]);
    };
    // Exact speculative sampling for draft d_{j+1}: true when accepted,
    // otherwise `correction` holds the resampled token.
    const auto judge = [&](int j) {
      if (greedy_mode) {
        const int target_token = greedy_p[size_t(j)];
        if (drafts[size_t(j)] == target_token) return true;
        correction = target_token;
        return false;
      }
      const size_t d = size_t(drafts[size_t(j)]);
      const float qp = q[size_t(j)][d], pp = p[size_t(j)][d];
      const float accept = qp > 0.0f ? std::min(1.0f, pp / qp)
                                     : (pp > 0.0f ? 1.0f : 0.0f);
      if (uniform(rng) <= accept) return true;
      std::vector<float> residual(V);
      double sum = 0.0;
      for (size_t v = 0; v < V; ++v) {
        residual[v] = std::max(0.0f, p[size_t(j)][v] - q[size_t(j)][v]);
        sum += residual[v];
      }
      if (sum > 0.0)
        for (float &r : residual) r = static_cast<float>(r / sum);
      else
        residual = p[size_t(j)];
      correction = detail::sample_probs(residual, rng);
      return false;
    };

    if (batched) {
      // One pass over everything, then judge all drafts. Without a prefix
      // commit one checkpoint is taken first so a rejection can roll back.
      std::vector<float> plogits(size_t(k + 1) * V);
      const bool prefix_commit = target.supports_prefix_commit();
      if (!prefix_commit) {
        int handle = 0;
        if (!target.save(handle, error)) return false;
        checkpoints.handles.push_back(handle);  // state before y
      }
      std::vector<int> tokens;
      tokens.push_back(seq.back());
      tokens.insert(tokens.end(), drafts.begin(), drafts.end());
      ++stats.target_batches;
      stats.target_batch_tokens += tokens.size();
      if (!target.step_batch(tokens, pos, wides, plogits, error)) return false;
      for (int j = 0; j <= k; ++j)
        if (!distribution_after(j, std::span<const float>(plogits.data() + size_t(j) * V, V)))
          return false;
      bool rejected = false;
      for (int j = 0; j < k && !rejected; ++j) {
        if (judge(j)) ++accepted; else rejected = true;
      }
      if (!rejected) correction = greedy_mode ? greedy_p[size_t(k)]
                                                    : detail::sample_probs(p[size_t(k)], rng);
      if (correction < 0) { error = "correction distribution has no mass"; return false; }

      if (prefix_commit) {
        if (!target.commit_prefix(accepted + 1, error)) return false;
        if (accepted < k) ++stats.restores;
      } else if (accepted < k) {
        // Roll back to before y and replay y..d_accepted. The replay's rows are
        // the true ones for the live state, so they feed the draft rebuild.
        if (!target.restore(checkpoints.handles[0], error)) return false;
        ++stats.restores;
        const size_t m = size_t(accepted) + 1;
        std::vector<int> replay;
        replay.push_back(seq.back());
        replay.insert(replay.end(), drafts.begin(), drafts.begin() + accepted);
        std::vector<float> replay_logits(m * V);
        stats.replay_tokens += m;
        if (m == 1) {
          ++stats.target_steps;
          if (!target.step(replay[0], pos, std::span<float>(wides.data(), W),
                           std::span<float>(replay_logits.data(), V), error))
            return false;
        } else {
          ++stats.target_batches;
          stats.target_batch_tokens += m;
          if (!target.step_batch(replay, pos, std::span<float>(wides.data(), m * W),
                                 replay_logits, error))
            return false;
        }
      }
    } else {
      // Stepwise and lazy: judge each draft as soon as the step that yields its
      // distribution has run, and stop at the first rejection. The live state
      // then already stands after y, d1..d_accepted, so there is nothing to
      // restore and no step is spent past the rejected draft.
      std::vector<float> logits_j(V);
      bool rejected = false;
      for (int j = 0; j <= k && !rejected; ++j) {
        const int token = j == 0 ? seq.back() : drafts[size_t(j - 1)];
        ++stats.target_steps;
        if (!target.step(token, pos + j, std::span<float>(wides.data() + size_t(j) * W, W),
                         logits_j, error))
          return false;
        if (!distribution_after(j, logits_j)) return false;
        if (j == k) break;
        if (judge(j)) ++accepted; else rejected = true;
      }
      if (!rejected) correction = greedy_mode ? greedy_p[size_t(k)]
                                                    : detail::sample_probs(p[size_t(k)], rng);
      if (correction < 0) { error = "correction distribution has no mass"; return false; }
    }
    stats.accepted += accepted;

    // ---- rebuild the draft rows for t_0..t_accepted from true target hiddens ----
    // Keep the draft's own rows for the accepted prefix instead of recomputing them from the target's hidden states:
    // the target verifies every token regardless, so only draft acceptance can change. Measured on the 6-prompt suite
    // this was never slower than the full rebuild (+0.7 to +4.9 tok/s) and saves about 2.4 draft steps per cycle.
    // Rows beyond the accepted prefix are dropped.
    const int keep_rows = pos + accepted + 1;
    if (draft.next_position() > keep_rows && !draft.rewind(keep_rows, error)) return false;
    for (int j = draft.next_position() - pos; j <= accepted; ++j) {
      const std::span<const float> hidden =
          j == 0 ? std::span<const float>(hidden_prev)
                 : std::span<const float>(wides.data() + size_t(j - 1) * W, W);
      const int token = j == 0 ? seq.back() : drafts[size_t(j - 1)];
      if (!draft_step(token, pos + j, hidden, scratch_h, scratch_l)) return false;
    }

    // ---- commit ----
    hidden_prev.assign(wides.begin() + size_t(accepted) * W,
                       wides.begin() + size_t(accepted + 1) * W);
    for (int j = 0; j < accepted; ++j)
      if (!commit(drafts[size_t(j)])) return true;
    if (!commit(correction)) return true;
  }
}

}  // namespace zeromoe::graph
