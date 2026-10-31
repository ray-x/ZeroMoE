#pragma once

// Target-verified speculation for a *block* drafter (DFlash2): one forward pass
// of the draft proposes the tokens that follow the pending token, instead of
// the autoregressive per-token SpecDraft of mtp_speculation.hpp. Like that
// driver it has no CUDA/ggml dependency so the accept/reject maths and the
// feature bookkeeping can be proven on the CPU with a deterministic fake.
//
// Protocol:
//  * The target is authoritative; every emitted token is sampled from the
//    target distribution or accepted by exact speculative sampling. A block
//    proposal is a point mass (the draft's chosen path), so the accept
//    probability is the target's probability of the proposed token and a
//    rejection resamples from the target distribution with that token removed.
//  * A cycle starts with a pending token y the target has not processed. The
//    draft has consumed the target feature row of every position before y
//    (inject), proposes k tokens after y, then the target steps y, d1..dk one
//    token at a time, judging each draft as soon as the distribution that
//    scores it exists and stopping at the first rejection. The live state then
//    already stands after the accepted prefix.
//  * The target feature rows of the processed positions (y .. d_accepted) are
//    injected, and the correction becomes the next pending token.
// On any failure target and draft states are unspecified and the caller must
// reset both.

#include "mtp_speculation.hpp"

namespace zeromoe::graph {

class BlockDraft {
 public:
  virtual ~BlockDraft() = default;
  // Make `n` consecutive target feature rows (n * features_width floats) the
  // draft's context for positions first .. first+n-1. `first` must equal
  // injected(); rows past the live prefix are never left behind.
  virtual bool inject(int first, int n, std::span<const float> features, std::string &error) = 0;
  // Positions [0, injected()) hold their target features.
  virtual int injected() const = 0;
  // Propose `k` tokens that follow `anchor`, which sits at `position` ==
  // injected() and has not been processed by the target.
  virtual bool propose(int anchor, int position, int k, std::vector<int> &tokens,
                       std::string &error) = 0;
};

inline bool speculate_block(SpecTarget &target, BlockDraft &draft, const SpecConfig &cfg,
                            const SpecPrompt &prompt, const SpecDistribution &distribution,
                            std::mt19937 &rng, const std::function<bool(int)> &emit,
                            SpecStats &stats, std::string &error,
                            const SpecGreedy &greedy = {}) {
  error.clear();
  const size_t V = cfg.vocab, W = cfg.wide;
  const int n = static_cast<int>(prompt.tokens.size());
  if (!V || !W || n <= 0 || cfg.max_new_tokens <= 0 || cfg.max_draft < 1 ||
      cfg.max_position <= n || prompt.wide.size() != size_t(n) * W ||
      prompt.last_logits.size() != V) {
    error = "invalid block speculation configuration or prompt";
    return false;
  }
  if (draft.injected() != 0) {
    error = "draft must be reset before speculation";
    return false;
  }
  const bool greedy_mode = static_cast<bool>(greedy);
  const auto make_probs = [&](std::span<const float> logits, const std::vector<int> &context,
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
  const auto select_token = [&](std::span<const float> logits, const std::vector<int> &context,
                                int &token) {
    if (greedy_mode) {
      if (!greedy(logits, context, token) || token < 0 || size_t(token) >= V) {
        error = "greedy selector failed";
        return false;
      }
      return true;
    }
    std::vector<float> probs;
    if (!make_probs(logits, context, probs)) return false;
    token = detail::sample_probs(probs, rng);
    if (token < 0) {
      error = "sampling distribution has no mass";
      return false;
    }
    return true;
  };

  if (!draft.inject(0, n, prompt.wide, error)) return false;

  std::vector<int> seq = prompt.tokens;
  int generated = 0;
  const auto commit = [&](int token) {
    seq.push_back(token);
    ++generated;
    ++stats.emitted;
    const bool keep_going = emit(token);
    return keep_going && token != cfg.eos_id && generated < cfg.max_new_tokens;
  };
  {
    int y = -1;
    if (!select_token(prompt.last_logits, seq, y)) return false;
    if (!commit(y)) return true;
  }

  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  while (true) {
    const int pos = static_cast<int>(seq.size()) - 1;  // pending token's position
    if (pos >= cfg.max_position) { stats.truncated = true; return true; }
    if (draft.injected() != pos) {
      error = "draft/target position invariant violated";
      return false;
    }
    const int remaining = cfg.max_new_tokens - generated;
    const int k = std::max(0, std::min({cfg.max_draft, remaining - 1, cfg.max_position - 1 - pos}));
    ++stats.cycles;

    std::vector<int> drafts;
    if (k > 0) {
      ++stats.draft_steps;
      if (!draft.propose(seq.back(), pos, k, drafts, error)) return false;
      if (drafts.size() != size_t(k)) {
        error = "block draft returned the wrong number of tokens";
        return false;
      }
      for (int d : drafts)
        if (d < 0 || size_t(d) >= V) {
          error = "block draft returned an invalid token";
          return false;
        }
    }
    stats.drafted += drafts.size();

    // Judge the distribution after y, d1..dj: draft d_{j+1} (j < k) or the bonus token (j == k).
    std::vector<float> wides(size_t(k + 1) * W);
    int accepted = 0, correction = -1;
    bool rejected = false;
    const auto judge = [&](int j, std::span<const float> logits) {
      std::vector<int> context = seq;
      context.insert(context.end(), drafts.begin(), drafts.begin() + j);
      if (j == k) return select_token(logits, context, correction);  // bonus token after the whole block
      const int d = drafts[size_t(j)];
      ++stats.judged_at[size_t(std::min(j, 15))];
      if (greedy_mode) {
        int target_token = -1;
        if (!greedy(logits, context, target_token) || target_token < 0 || size_t(target_token) >= V) {
          error = "greedy selector failed on target logits";
          return false;
        }
        if (target_token == d) { ++accepted; ++stats.accepted_at[size_t(std::min(j, 15))]; return true; }
        correction = target_token;
        rejected = true;
        return true;
      }
      std::vector<float> p;
      if (!make_probs(logits, context, p)) return false;
      if (uniform(rng) <= p[size_t(d)]) { ++accepted; ++stats.accepted_at[size_t(std::min(j, 15))]; return true; }
      p[size_t(d)] = 0.0f;
      double sum = 0.0;
      for (float v : p) sum += v;
      if (sum > 0.0)
        for (float &v : p) v = static_cast<float>(v / sum);
      correction = detail::sample_probs(p, rng);
      rejected = true;
      return true;
    };

    const bool batched = cfg.batch_verify && k >= 1 && target.supports_batch() &&
                         target.supports_prefix_commit();
    if (batched) {
      // One pass over y, d1..dk, then judge; the target keeps only the accepted prefix.
      std::vector<int> tokens;
      tokens.push_back(seq.back());
      tokens.insert(tokens.end(), drafts.begin(), drafts.end());
      std::vector<float> plogits(size_t(k + 1) * V);
      ++stats.target_batches;
      stats.target_batch_tokens += tokens.size();
      if (!target.step_batch(tokens, pos, wides, plogits, error)) return false;
      for (int j = 0; j <= k && !rejected; ++j)
        if (!judge(j, std::span<const float>(plogits.data() + size_t(j) * V, V))) return false;
      if (correction < 0) { error = "correction distribution has no mass"; return false; }
      if (!target.commit_prefix(accepted + 1, error)) return false;
      if (accepted < k) ++stats.restores;
    } else {
      // Stepwise: the live state already stands after the accepted prefix, nothing to restore.
      std::vector<float> logits(V);
      for (int j = 0; j <= k && !rejected; ++j) {
        const int token = j == 0 ? seq.back() : drafts[size_t(j - 1)];
        ++stats.target_steps;
        if (!target.step(token, pos + j, std::span<float>(wides.data() + size_t(j) * W, W), logits,
                         error))
          return false;
        if (!judge(j, logits)) return false;
      }
    }
    if (correction < 0) { error = "correction distribution has no mass"; return false; }
    stats.accepted += accepted;

    // The processed positions pos .. pos+accepted now have their true features.
    if (!draft.inject(pos, accepted + 1,
                      std::span<const float>(wides.data(), size_t(accepted + 1) * W), error))
      return false;
    for (int j = 0; j < accepted; ++j)
      if (!commit(drafts[size_t(j)])) return true;
    if (!commit(correction)) return true;
  }
}

}  // namespace zeromoe::graph
