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
//  * The draft keeps its own K/V rows for the accepted prefix (the target
//    verifies every token, so only acceptance depends on them) and drops the
//    rows past it; the next cycle's pending token is the correction.
//
// On any failure the target and draft states are unspecified and the caller
// must reset both; checkpoints are always released.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "window_policy.hpp"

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
  // Optional: the next step_batch carries `rows` tokens; a target with several
  // resident window widths can switch to the narrowest that holds them.
  virtual bool prepare_rows(int rows, std::string &error) { (void)rows; error.clear(); return true; }
  // Optional device support of the last verification row (top-k ids). When set,
  // the sampler can skip its full-vocabulary top-k scan.
  virtual const std::vector<int> *last_logits_support(int row) const {
    (void) row;
    return nullptr;
  }
  virtual bool commit_prefix(int m, std::string &error) {
    (void)m;
    error = "target does not support prefix commit";
    return false;
  }
  // Optional: how many times the target moved between its one-token graph and a verify graph (a rebuild for a target
  // that holds one graph at a time). The window policy learns the switch cost from the rounds where this changed.
  virtual uint64_t mode_switches() const { return 0; }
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
  // Append several consecutive rows in one submission. Rows are causal: row i
  // attends to the K/V row i-1 written by the same replay. The default steps
  // them one at a time, so a draft that cannot batch stays correct.
  virtual bool step_rows(std::span<const int> tokens, int position,
                         std::span<const float> hidden,
                         std::span<float> next_hidden, std::span<float> logits,
                         std::string &error) {
    const size_t n = tokens.size();
    if (n == 0) { error = "empty draft batch"; return false; }
    const size_t w = next_hidden.size() / n;
    const size_t v = logits.size() / n;
    for (size_t i = 0; i < n; ++i)
      if (!step(tokens[i], position + static_cast<int>(i),
                hidden.subspan(i * w, w), next_hidden.subspan(i * w, w),
                logits.subspan(i * v, v), error))
        return false;
    return true;
  }
  virtual int max_rows() const { return 1; }
  // Support of the last draft step (device top-k), or null when unavailable.
  virtual const std::vector<int> *last_support(int row) const {
    (void) row;
    return nullptr;
  }
  // Drop rows at or after `position`.
  virtual bool rewind(int position, std::string &error) = 0;
  virtual int next_position() const = 0;
  // Start the draft at `position` (>= next_position()), with earlier rows absent (masked). Optional: false means
  // "catch up row by row".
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
// Returns the support of the most recent SpecDistribution call: the token ids
// with non-zero probability. Speculative sampling only ever touches those, so
// the residual max(0, p - q) and the draws can run over the union instead of
// the full vocabulary. An empty or oversized support means "use the dense
// array". Ascending order and the same summation order keep it bit-identical.
using SpecSupport = std::function<bool(std::vector<int> &support)>;

struct SpecConfig {
  size_t vocab = 0;
  size_t wide = 0;        // draft/target hidden width (D * HC for Qwen4Exp)
  int max_draft = 3;      // K
  int max_new_tokens = 0;
  int eos_id = -1;
  int max_position = 0;   // exclusive capacity of both target and draft
  bool batch_verify = true;  // use SpecTarget::step_batch when the target has it
  int draft_prompt_window = 0;
  // >0 (sampled only): stop drafting once the product of the proposals' draft
  // probabilities q(d) drops below this; the round verifies fewer rows.
  float draft_gate = 0.0f;  // >0: the draft catches up on only the last N prompt tokens (needs SpecDraft::skip_to)
  // Benchmarks (greedy mode only): the target's token at generated index i is follow[i] instead of its argmax, so every
  // configuration emits the same text and differs only in cost per cycle. The draft still proposes its own argmax and the
  // target still computes everything. Empty = normal generation.
  std::vector<int> follow;
  // Optional window policy (models/spec/window_policy.hpp): per round it picks how many drafts to verify and whether
  // to draft at all. While it skips drafting the draft is paused; it resumes on the last `resume_window` positions
  // (SpecDraft::skip_to) or, without skip_to, catches up every paused position. Null: always draft max_draft.
  zeromoe::spec::WindowPolicy *policy = nullptr;
  int resume_window = 16;
  bool batch_prompt = false;  // the draft reads the prompt, and the tokens of a pause,
                              // SpecDraft::max_rows() at a time
};

struct SpecPrompt {
  std::vector<int> tokens;
  // Target pre-head residual after each prompt token, tokens.size() * wide.
  std::vector<float> wide;
  // Target next-token logits after the last prompt token.
  std::vector<float> last_logits;
};

struct SpecStats {
  // Per draft position (1 = the draft right after the pending token): how many were judged by the target
  // (a rejection ends the cycle, so later positions are judged less often) and how many were accepted.
  std::array<uint64_t, 16> judged_at{}, accepted_at{};
  uint64_t cycles = 0, drafted = 0, accepted = 0, emitted = 0;
  uint64_t target_steps = 0, draft_steps = 0, restores = 0;
  // Batched verification: passes, tokens they processed, and tokens replayed
  // after a rejection (the price of rolling back to a mid-batch state).
  uint64_t target_batches = 0, target_batch_tokens = 0, replay_tokens = 0;
  uint64_t gated_rounds = 0;  // rounds that stopped drafting at the draft gate
  uint64_t plain_rounds = 0;  // window policy: rounds without a draft (plain decoding)
  uint64_t mode_switches = 0; // window policy: rounds in which the target changed between plain and verify graphs
  bool truncated = false;  // stopped because the context capacity was reached
};

namespace detail {

// Support of the distribution call in progress (set by speculate around each
// target row). Null means "no device support": the sampler scans the row.
inline thread_local const std::vector<int> *g_input_support = nullptr;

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

// Softmax probability of `token` under `logits`: the draft's confidence in a greedy proposal (the window policy's input).
inline float softmax_prob(std::span<const float> logits, int token) {
  if (logits.empty() || token < 0 || size_t(token) >= logits.size()) return 0.0f;
  float m = -std::numeric_limits<float>::infinity();
#pragma omp simd reduction(max : m)
  for (size_t i = 0; i < logits.size(); ++i) m = logits[i] > m ? logits[i] : m;
  if (!std::isfinite(m)) return 0.0f;
  // std::exp does not vectorize here: 0.98 ms for 248K tokens, once per draft. This one takes 0.08
  // ms, within 0.1%.
  float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
  for (size_t i = 0; i < logits.size(); ++i) {
    float x = (logits[i] - m) * 1.44269504f;  // log2 of the ratio to the largest
    x = x > -60.0f ? x : -60.0f;
    const int32_t whole = int32_t(x);
    const float f = x - float(whole);  // in (-1, 0]
    const float p =
        1.0f +
        f * (0.6931472f + f * (0.2402265f + f * (0.0555041f + f * (0.0096181f + f * 0.0013333f))));
    sum += p * std::bit_cast<float>((whole + 127) << 23);
  }
  return sum > 0.0f ? std::exp(logits[size_t(token)] - m) / sum : 0.0f;
}

// Same over the draft's device top-k support only (ids into `logits`): cheap on a 248K vocabulary. It ignores the tail
// mass, so it reads high; the window policy calibrates confidence buckets against measured acceptance anyway.
inline float softmax_prob_support(std::span<const float> logits, int token, const std::vector<int> *support) {
  if (!support || support->empty()) return softmax_prob(logits, token);
  float m = -std::numeric_limits<float>::infinity();
  for (int id : *support)
    if (id >= 0 && size_t(id) < logits.size()) m = std::max(m, logits[size_t(id)]);
  if (!std::isfinite(m) || token < 0 || size_t(token) >= logits.size()) return 0.0f;
  float sum = 0.0f;
  bool in = false;
  for (int id : *support)
    if (id >= 0 && size_t(id) < logits.size()) {
      sum += std::exp(logits[size_t(id)] - m);
      in = in || id == token;
    }
  return in && sum > 0.0f ? std::exp(logits[size_t(token)] - m) / sum : 0.0f;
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

struct SpecTiming {
  double residual = 0.0, sample = 0.0, select = 0.0, context = 0.0;
  double emit = 0.0, ctx = 0.0, samp2 = 0.0;
  // Cycle phase attribution: pre = loop top -> draft loop done (resizes,
  // bookkeeping), accept = verify returned -> loop end (accept/residual/commit).
  double pre = 0.0, accept = 0.0, probs = 0.0, judge = 0.0;
};
inline SpecTiming &spec_timing() {
  static SpecTiming t;
  return t;
}

// Draws from `probs` using only `ids` (the non-zero support), in ascending id
// order. Identical to sample_probs over the dense array: the zeros contribute
// nothing to the accumulated sum, so both the total and the scan order match.
inline int sample_sparse(const std::vector<float> &probs,
                         std::vector<int> ids, std::mt19937 &rng) {
  if (ids.empty()) return sample_probs(probs, rng);
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  double total = 0.0;
  for (int id : ids) total += probs[size_t(id)];
  if (!(total > 0.0) || !std::isfinite(total)) return -1;
  std::uniform_real_distribution<double> uniform(0.0, total);
  const double target = uniform(rng);
  double running = 0.0;
  int last_positive = -1;
  for (int id : ids) {
    if (probs[size_t(id)] <= 0.0f) continue;
    last_positive = id;
    running += probs[size_t(id)];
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
                      std::string &error, const SpecGreedy &greedy = {},
                      const SpecSupport &support = {}) {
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
                              std::vector<float> &probs,
                              std::vector<int> *support_out = nullptr) {
    if (!distribution(logits, context, probs) || probs.size() != V) {
      error = "distribution callback failed or returned the wrong size";
      return false;
    }
    if (support_out) {
      support_out->clear();
      if (support) {
        if (!support(*support_out) || support_out->size() > 4096) {
          support_out->clear();
        } else {
          // The sampler reports candidates in logit order; the residual's
          // set_union and the ascending draws below both need id order.
          std::sort(support_out->begin(), support_out->end());
        }
      }
    }
    // Validation: a full-vocabulary scan costs ~1 MB of reads per call and is
    // charged three times per window. When the sampler reports its candidate
    // support, checking exactly those ids is equivalent for every use below
    // (the draw, the residual and the support-only math touch nothing else).
    const bool support_only = support_out && !support_out->empty();
    if (support_only) {
      for (int id : *support_out) {
        const float p = probs[size_t(id)];
        if (!(p >= 0.0f) || !std::isfinite(p)) {
          error = "distribution callback returned an invalid probability";
          return false;
        }
      }
    } else {
      for (float p : probs)
        if (!(p >= 0.0f) || !std::isfinite(p)) {
          error = "distribution callback returned an invalid probability";
          return false;
        }
    }
    return true;
  };

  // Catch the draft up on the prompt: x[p] pairs with the target hidden of p-1.
  const bool greedy_mode = static_cast<bool>(greedy);
  const auto select_token = [&](std::span<const float> logits,
                                const std::vector<int> &context, int &token,
                                std::vector<float> *probs,
                                std::vector<int> *probs_support = nullptr) {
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
    if (!probs || !make_probs(logits, context, *probs, probs_support))
      return false;
    token = (probs_support && !probs_support->empty())
                ? detail::sample_sparse(*probs, *probs_support, rng)
                : detail::sample_probs(*probs, rng);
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
  int prompt_row = first_prompt_row;
  if (cfg.batch_prompt && draft.max_rows() > 1) {
    const int rows = draft.max_rows();
    std::vector<float> rows_h(size_t(rows) * W), rows_l(size_t(rows) * V);
    prompt_row =
        std::max(prompt_row,
                 1);  // row 0 has no previous hidden state: the loop below handles a short prompt
    if (first_prompt_row == 0 && !draft_step(prompt.tokens[0], 0, zeros, scratch_h, scratch_l))
      return false;
    for (; prompt_row + rows <= n; prompt_row += rows)
      if (!draft.step_rows(
              std::span<const int>(prompt.tokens).subspan(size_t(prompt_row), size_t(rows)),
              prompt_row,
              std::span<const float>(prompt.wide)
                  .subspan(size_t(prompt_row - 1) * W, size_t(rows) * W),
              rows_h, rows_l, error))
        return false;
  }
  for (int p = prompt_row; p < n; ++p) {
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
    const auto t0 = std::chrono::steady_clock::now();
    const bool keep_going = emit(token);
    detail::spec_timing().emit += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return keep_going && token != cfg.eos_id && generated < cfg.max_new_tokens;
  };

  std::vector<float> initial_probs;
  {  // The first token is sampled by the target from the prompt's logits.
    int y = -1;
    if (!select_token(prompt.last_logits, seq, y, &initial_probs)) return false;
    if (greedy_mode && !cfg.follow.empty()) y = cfg.follow[0];
    if (!commit(y)) return true;
  }

  std::vector<float> hidden_prev(prompt.wide.end() - W, prompt.wide.end());
  // Keep the large vocabulary/window buffers alive across MTP cycles. A Qwen4
  // cycle otherwise allocates several 248K-float rows even though its fixed
  // draft depth and verify width do not change.
  std::vector<int> drafts, context, tokens, replay;
  std::vector<float> cur_h(W), wides, plogits, logits_j(V), replay_logits, residual(V);
  // A catch-up row and the next cycle's first proposal can share one draft
  // submission; the proposal's token is selected here and consumed below.
  int prefetched = -1;
  // Sampled mode: the proposal distribution of the prefetched draft token, so
  // the batched catch-up can serve the next cycle's q draw too.
  std::vector<float> prefetched_q;
  std::vector<int> prefetched_q_support;
  std::vector<float> prefetched_h;
  std::vector<int> batch_tokens;
  std::vector<float> batch_hidden, batch_logits;
  std::vector<std::vector<float>> q, p;
  std::vector<std::vector<int>> q_support, p_support;
  std::vector<std::pair<int, float>> sp_residual;
  std::vector<int> greedy_p;
  // Window policy state: the draft's confidence per proposal this round, the prefetched proposal's confidence, and
  // while the draft is paused the target's wide rows from position paused_from on (the rows a resume needs).
  zeromoe::spec::WindowPolicy *const policy = cfg.policy;
  std::vector<float> conf;
  float prefetched_conf = 1.0f;
  bool draft_paused = false;
  int paused_from = -1;
  std::vector<float> paused_wides;
  while (true) {
    const int pos = static_cast<int>(seq.size()) - 1;  // pending token's position
    if (pos >= cfg.max_position) { stats.truncated = true; return true; }
    const auto t_cycle0 = std::chrono::steady_clock::now();
    const uint64_t switches0 = target.mode_switches(), steps0 = stats.draft_steps;
    const bool drafting = policy ? policy->should_draft() : true;
    conf.clear();
    if (!drafting && !draft_paused) {
      // Pause: drop the pending token's prefetched row; keep the wide row of pos - 1 for the resume.
      if (draft.next_position() > pos && !draft.rewind(pos, error)) return false;
      prefetched = -1;
      draft_paused = true;
      paused_from = pos - 1;
      paused_wides.assign(hidden_prev.begin(), hidden_prev.end());
    } else if (drafting && draft_paused) {
      // Resume: the draft needs the rows (seq[p], wide[p - 1]) for p in [start, pos). Recent rows are enough for a
      // draft that can start a fresh window; otherwise every paused position is caught up.
      int start = draft.next_position();
      const int window_start = std::max(start, pos - std::max(1, cfg.resume_window));
      if (window_start > start) {
        std::string skip_error;
        if (draft.skip_to(window_start, skip_error)) start = window_start;
      }
      const int batch = cfg.batch_prompt ? std::max(1, draft.max_rows()) : 1;
      for (int p2 = start; p2 < pos;) {
        const int row = p2 - 1 - paused_from, rows = std::min(batch, pos - p2);
        if (row < 0 || size_t(row + rows) * W > paused_wides.size()) {
          error = "paused draft is missing its resume rows";
          return false;
        }
        const std::span<const float> hidden(paused_wides.data() + size_t(row) * W,
                                            size_t(rows) * W);
        if (rows == 1) {
          if (!draft_step(seq[size_t(p2)], p2, hidden, scratch_h, scratch_l)) return false;
        } else {
          batch_hidden.resize(size_t(rows) * W);
          batch_logits.resize(size_t(rows) * V);
          ++stats.draft_steps;
          if (!draft.step_rows(std::span<const int>(seq.data() + p2, size_t(rows)), p2, hidden,
                               batch_hidden, batch_logits, error))
            return false;
        }
        p2 += rows;
      }
      draft_paused = false;
      paused_wides.clear();
    }
    // The policy judges what drafting costs from round to round, without the replay that ends a
    // pause.
    const auto t_draft0 = cfg.batch_prompt ? std::chrono::steady_clock::now() : t_cycle0;
    if (!draft_paused && draft.next_position() != pos) {
      // A batched catch-up may already have appended the pending token's row;
      // its proposal is then `prefetched` and consumed below, so the cursor
      // sitting exactly one position ahead is expected.
      if (!(prefetched >= 0 && draft.next_position() == pos + 1)) {
        error = "draft/target position invariant violated";
        return false;
      }
    }
    const int remaining = cfg.max_new_tokens - generated;
    int k = std::max(0, std::min({cfg.max_draft, remaining - 1,
                                  cfg.max_position - 1 - pos}));
    if (!drafting) k = 0;
    else if (policy) k = std::min(k, policy->horizon());
    ++stats.cycles;

    // ---- draft k tokens after the pending token ----
    drafts.clear();
    q.resize(static_cast<size_t>(k));
    p.resize(static_cast<size_t>(k + 1));
    q_support.resize(static_cast<size_t>(k));
    p_support.resize(static_cast<size_t>(k + 1));
    greedy_p.resize(static_cast<size_t>(k + 1));
    std::fill(greedy_p.begin(), greedy_p.end(), -1);
    cur_h.assign(hidden_prev.begin(), hidden_prev.end());
    int cur_tok = seq.back();
    double draft_conf = 1.0;  // product of q(d) over this round's proposals
    for (int j = 1; j <= k; ++j) {
      if (j > 1 && policy && !policy->extend(conf)) {
        k = j - 1;
        break;
      }
      if (j > 1 && cfg.draft_gate > 0.0f && !greedy_mode && draft_conf < cfg.draft_gate) {
        k = j - 1;
        ++stats.gated_rounds;
        break;
      }
      if (j == 1 && prefetched >= 0) {
        // Already appended (and selected) by the previous cycle's batch.
        drafts.push_back(prefetched);
        cur_tok = prefetched;
        cur_h = prefetched_h;
        if (!greedy_mode) {
          q[0] = prefetched_q;
          q_support[0] = prefetched_q_support;
        }
        prefetched = -1;
        if (!greedy_mode && size_t(cur_tok) < q[0].size()) draft_conf *= q[0][size_t(cur_tok)];
        if (policy) conf.push_back(prefetched_conf);
        continue;
      }
      if (!draft_step(cur_tok, pos + j - 1, cur_h, scratch_h, scratch_l)) return false;
      const auto t_ctx = std::chrono::steady_clock::now();
      context.assign(seq.begin(), seq.end());
      context.insert(context.end(), drafts.begin(), drafts.end());
      detail::spec_timing().ctx += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_ctx).count();
      int d = -1;
      std::vector<float> *q_probs = greedy_mode ? nullptr : &q[size_t(j - 1)];
      if (q_probs) detail::g_input_support = draft.last_support(0);
      bool selected = false;
      selected = select_token(scratch_l, context, d, q_probs,
                                q_probs ? &q_support[size_t(j - 1)] : nullptr);
      detail::g_input_support = nullptr;
      if (!selected) return false;
      drafts.push_back(d);
      cur_tok = d;
      cur_h.assign(scratch_h.begin(), scratch_h.end());
      if (q_probs && size_t(d) < q_probs->size()) draft_conf *= (*q_probs)[size_t(d)];
      if (policy)
        conf.push_back(q_probs ? (size_t(d) < q_probs->size() ? (*q_probs)[size_t(d)] : 0.0f)
                               : detail::softmax_prob_support(scratch_l, d, draft.last_support(0)));
    }
    if (int(drafts.size()) < k) k = int(drafts.size());
    if (policy && drafting) {
      // Verify only as many drafts as pay; the draft rows past them are dropped by the rewind below.
      const int rows = policy->choose(conf);
      if (rows - 1 < k) {
        k = std::max(0, rows - 1);
        drafts.resize(size_t(k));
        conf.resize(size_t(k));
      }
    }
    const auto t_drafted = std::chrono::steady_clock::now();
    const int steps = int(stats.draft_steps - steps0);
    q.resize(static_cast<size_t>(k));
    p.resize(static_cast<size_t>(k + 1));
    q_support.resize(static_cast<size_t>(k));
    p_support.resize(static_cast<size_t>(k + 1));
    greedy_p.resize(static_cast<size_t>(k + 1));
    stats.drafted += drafts.size();
    detail::spec_timing().pre += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_cycle0).count();

    // ---- verify y, d1..dk and accept / correct ----
    // p[j] is the target distribution after y, d1..dj; it judges draft d_{j+1}
    // (j < k) or yields the bonus token (j == k).
    const bool batched = cfg.batch_verify && k >= 1 && target.supports_batch();
    detail::CheckpointSet checkpoints(target);
    wides.resize(size_t(k + 1) * W);
    int accepted = 0, correction = -1;
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    auto t_after_verify = std::chrono::steady_clock::now();  // replaced after a real verify
    const auto distribution_after = [&](int j, std::span<const float> logits) {
      context.assign(seq.begin(), seq.end());
      context.insert(context.end(), drafts.begin(), drafts.begin() + j);
      detail::g_input_support = target.last_logits_support(j);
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
        detail::g_input_support = nullptr;
        return true;
      }
      const bool ok =
          make_probs(logits, context, p[size_t(j)], &p_support[size_t(j)]);
      detail::g_input_support = nullptr;
      return ok;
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
      const auto t_res = std::chrono::steady_clock::now();
      // Sparse residual: p and q are zero outside their support, so
      // max(0, p - q) is zero there too. Ascending-id sums and the same
      // normalize-then-scan order keep the draw bit-identical to the dense pass.
      const auto &p_sup = p_support[size_t(j)];
      const auto &q_sup = q_support[size_t(j)];
      if (V > 4096 && !p_sup.empty() && !q_sup.empty()) {
        std::vector<int> union_ids;
        std::set_union(p_sup.begin(), p_sup.end(), q_sup.begin(), q_sup.end(),
                       std::back_inserter(union_ids));
        sp_residual.clear();
        double sum = 0.0;
        for (int id : union_ids) {
          const float r = std::max(0.0f, p[size_t(j)][size_t(id)] -
                                             q[size_t(j)][size_t(id)]);
          if (r > 0.0f) {
            sp_residual.emplace_back(id, r);
            sum += r;
          }
        }
        if (!(sum > 0.0)) {
          correction = detail::sample_sparse(p[size_t(j)], p_sup, rng);
        } else {
          double total = 0.0;
          for (auto &[id, r] : sp_residual) {
            r = static_cast<float>(r / sum);
            total += r;
          }
          if (!(total > 0.0) || !std::isfinite(total)) {
            correction = -1;
          } else {
            std::uniform_real_distribution<double> draw(0.0, total);
            const double target = draw(rng);
            double running = 0.0;
            correction = -1;
            for (const auto &[id, r] : sp_residual) {
              if (r <= 0.0f) continue;
              correction = id;
              running += r;
              if (target < running) break;
            }
          }
        }
      } else {
      residual.resize(V);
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
      }
      const auto t_res_done = std::chrono::steady_clock::now();
      {
        auto &tm = detail::spec_timing();
        tm.residual += std::chrono::duration<double, std::milli>(t_res_done - t_res).count();
        tm.sample += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_res_done).count();
      }
      return false;
    };

    // Bonus token from p[k]; uses its support when available (same draw).
    const auto sample_bonus = [&]() -> int {
      const auto &sup = p_support[size_t(k)];
      return (V > 4096 && !sup.empty())
                 ? detail::sample_sparse(p[size_t(k)], sup, rng)
                 : detail::sample_probs(p[size_t(k)], rng);
    };
    if (batched) {
      // One pass over everything, then judge all drafts. Without a prefix
      // commit one checkpoint is taken first so a rejection can roll back.
      plogits.resize(size_t(k + 1) * V);
      const bool prefix_commit = target.supports_prefix_commit();
      if (!prefix_commit) {
        int handle = 0;
        if (!target.save(handle, error)) return false;
        checkpoints.handles.push_back(handle);  // state before y
      }
      tokens.clear();
      tokens.push_back(seq.back());
      tokens.insert(tokens.end(), drafts.begin(), drafts.end());
      ++stats.target_batches;
      stats.target_batch_tokens += tokens.size();
      if (!target.prepare_rows(int(tokens.size()), error)) return false;
      if (!target.step_batch(tokens, pos, wides, plogits, error)) return false;
      t_after_verify = std::chrono::steady_clock::now();
      {
        const auto t_pb = std::chrono::steady_clock::now();
        for (int j = 0; j <= k; ++j)
          if (!distribution_after(j, std::span<const float>(plogits.data() + size_t(j) * V, V)))
            return false;
        detail::spec_timing().probs += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pb).count();
      }
      bool rejected = false;
      {
        const auto t_j = std::chrono::steady_clock::now();
        for (int j = 0; j < k && !rejected; ++j) {
          const bool accepted_j = judge(j);
          ++stats.judged_at[size_t(std::min(j, 15))];
          if (accepted_j) { ++accepted; ++stats.accepted_at[size_t(std::min(j, 15))]; } else rejected = true;
        }
        detail::spec_timing().judge += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_j).count();
      }
      if (!rejected) {
        if (greedy_mode) {
          correction = greedy_p[size_t(k)];
        } else {
          const auto t0 = std::chrono::steady_clock::now();
          correction = sample_bonus();
          detail::spec_timing().samp2 += std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t0).count();
        }
      }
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
        replay.clear();
        replay.push_back(seq.back());
        replay.insert(replay.end(), drafts.begin(), drafts.begin() + accepted);
        replay_logits.resize(m * V);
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
      bool rejected = false;
      for (int j = 0; j <= k && !rejected; ++j) {
        const int token = j == 0 ? seq.back() : drafts[size_t(j - 1)];
        ++stats.target_steps;
        if (!target.step(token, pos + j, std::span<float>(wides.data() + size_t(j) * W, W),
                         logits_j, error))
          return false;
        if (!distribution_after(j, logits_j)) return false;
        if (j == k) break;
        const bool accepted_j = judge(j);
        ++stats.judged_at[size_t(std::min(j, 15))];
        if (accepted_j) { ++accepted; ++stats.accepted_at[size_t(std::min(j, 15))]; } else rejected = true;
      }
      if (!rejected) {
        if (greedy_mode) {
          correction = greedy_p[size_t(k)];
        } else {
          const auto t0 = std::chrono::steady_clock::now();
          correction = sample_bonus();
          detail::spec_timing().samp2 += std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t0).count();
        }
      }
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
    const int first_row = draft_paused ? accepted + 2 : draft.next_position() - pos;  // paused: no rows to build
    const int rows = accepted + 2 - first_row;   // catch-ups + the next proposal
    // first_row == 0 means there is no catch-up row to append and row 0's hidden
    // is `hidden_prev`, not wides[0]; only the 1.. rows map onto wides rows
    // first_row-1 .. accepted. Batching the 0 form read wides[-1].
    // Sampled mode batches too (the q draw moves to the same RNG position, so
    // the sampled stream is identical).
    // Any rebuild whose rows fit the draft graph batches in one submission:
    // 2 rows at depth 1, up to 3 at depth 2 (two catch-ups + the proposal).
    if (first_row >= 1 && rows >= 2 &&
        rows <= draft.max_rows()) {
      // Row 0 advances the draft's K/V past the last accepted token; row 1 is
      // the next cycle's first proposal (the correction token is already
      // known). One causal 2-row submission replaces two host round trips.
      batch_tokens.resize(size_t(rows));
      for (int r = 0; r < rows; ++r) {
        const int j = first_row + r;
        batch_tokens[size_t(r)] = j <= accepted ? drafts[size_t(j - 1)] : correction;
      }
      // step_rows writes every row of both buffers, so sizing (not zeroing) is
      // enough; assigning 0 here memset 8 MB per window for nothing.
      batch_hidden.resize(size_t(rows) * W);
      batch_logits.resize(size_t(rows) * V);
      const std::span<const float> hidden_rows(wides.data() + size_t(first_row - 1) * W,
                                               size_t(rows) * W);
      if (!draft.step_rows(batch_tokens, pos + first_row, hidden_rows,
                           batch_hidden, batch_logits, error))
        return false;
      std::vector<int> next_context(seq.begin(), seq.end());
      next_context.insert(next_context.end(), drafts.begin(),
                          drafts.begin() + accepted);
      next_context.push_back(correction);
      int d = -1;
      const std::span<const float> row_logits(batch_logits.data() + size_t(rows - 1) * V, V);
      if (!greedy_mode) {
        // Same q draw, same RNG position as the single-row path: the token and
        // its distribution move from the next cycle's start to here.
        detail::g_input_support = draft.last_support(rows - 1);
        // The sampler clears its own previous support, so a 1 MB memset per
        // window is not needed; only the size has to be right once.
        if (prefetched_q.size() != size_t(V)) prefetched_q.assign(size_t(V), 0.0f);
        prefetched_q_support.clear();
        const bool ok = select_token(row_logits, next_context, d, &prefetched_q,
                                     &prefetched_q_support);
        detail::g_input_support = nullptr;
        if (!ok) return false;
      } else if (!select_token(row_logits, next_context, d, nullptr)) {
        return false;
      }
      prefetched = d;
      if (policy)
        prefetched_conf = greedy_mode ? detail::softmax_prob_support(row_logits, d, draft.last_support(rows - 1))
                                      : (size_t(d) < prefetched_q.size() ? prefetched_q[size_t(d)] : 0.0f);
      prefetched_h.assign(batch_hidden.begin() + size_t(rows - 1) * W,
                          batch_hidden.end());
    } else {
      prefetched = -1;
      for (int j = first_row; j <= accepted; ++j) {
        const std::span<const float> hidden =
            j == 0 ? std::span<const float>(hidden_prev)
                   : std::span<const float>(wides.data() + size_t(j - 1) * W, W);
        const int token = j == 0 ? seq.back() : drafts[size_t(j - 1)];
        if (!draft_step(token, pos + j, hidden, scratch_h, scratch_l)) return false;
      }
    }

    // ---- commit ----
    hidden_prev.assign(wides.begin() + size_t(accepted) * W,
                       wides.begin() + size_t(accepted + 1) * W);
    if (draft_paused) paused_wides.insert(paused_wides.end(), hidden_prev.begin(), hidden_prev.end());
    if (policy) {
      const auto t_end = std::chrono::steady_clock::now();
      const bool switched = target.mode_switches() != switches0;
      if (switched) ++stats.mode_switches;
      if (!drafting) ++stats.plain_rounds;
      policy->observe(drafting ? k + 1 : 1, accepted,
                      std::chrono::duration<double, std::milli>(t_end - t_drafted).count(),
                      std::chrono::duration<double, std::milli>(t_drafted - t_draft0).count(),
                      drafting, conf, switched, steps);
    }
    for (int j = 0; j < accepted; ++j)
      if (!commit(drafts[size_t(j)])) return true;
    if (!commit(correction)) return true;
    detail::spec_timing().accept += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_after_verify).count();
  }
}

}  // namespace zeromoe::graph
