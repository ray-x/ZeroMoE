// dsv41_verify_driver.cpp -- diagnostic driver for DeepSeek-V4.1 multi-token decode (verify) passes.
//
// With ZEROMOE_DSV41_VERIFY_N=n (2..8) and a teacher-forced token file (ZEROMOE_TEACHER_FORCE_TOKEN_FILE), the
// decode after prefill runs in verify passes of n tokens instead of single steps. The forced tokens play the role of
// a draft: a pass at position pos feeds tokens f[i..i+n-1]; row t predicts the token after input t. Acceptance
// (ZEROMOE_DSV41_VERIFY_ACCEPT):
//   greedy (default) -- keep input 0 plus the leading drafts the pass itself predicted (row t-1 == f[i+t]);
//   all              -- keep all n (the verify cost without rejections);
//   cycle            -- keep 1 + (pass % n), a fixed rollback pattern for state checks.
// Each committed row's argmax is compared with the forced next token, the same disagreement count a teacher-forced
// plain decode reports. With cluster_split_layer > 0 the pass runs as two layer ranges in this process.
#include "generation_loop.hpp"
#include "ggml_deepseek_v41_graph.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int dsv41_verify_selftest_tokens() {
  const char *v = std::getenv("ZEROMOE_DSV41_VERIFY_N");
  if (!v || !v[0]) return 0;
  const int n = std::atoi(v);
  return n >= 2 && n <= 8 ? n : 0;
}

bool dsv41_verify_selftest(StreamingEngine &e, int pos0, const std::vector<int> &forced, int max_new) {
  const int n = dsv41_verify_selftest_tokens();
  const auto &c = e.model_file.architecture_config;
  const int D = c.hidden, HC = c.hc_mult, V = c.vocab, NL = c.n_layers;
  const int split = e.cluster_split_layer > 0 && e.cluster_split_layer < NL ? e.cluster_split_layer : 0;
  const char *mode_env = std::getenv("ZEROMOE_DSV41_VERIFY_ACCEPT");
  const std::string mode = mode_env && mode_env[0] ? mode_env : "greedy";
  const int total = std::min<int>((int)forced.size(), max_new);
  if (n < 2 || total < n + 1 || HC <= 1) {
    LOG_ERROR("[DSV41-VERIFY] needs ZEROMOE_DSV41_VERIFY_N in [2,8] and at least n+1 forced tokens (have %d)\n", total);
    return false;
  }
  const bool ok_prepare = split ? deepseek_v41_verify_prepare(e, 0, split, n) && deepseek_v41_verify_prepare(e, split, NL, n)
                                : deepseek_v41_verify_prepare(e, 0, NL, n);
  if (!ok_prepare) {
    LOG_ERROR("[DSV41-VERIFY] verify graph S=%d could not be built\n", n);
    return false;
  }
  std::vector<float> hidden((size_t)D * n), logits((size_t)V * n), boundary((size_t)D * HC * n), carry((size_t)HC * n),
      streams_out((size_t)D * HC * n), carry_out((size_t)HC * n);
  int i = 0, pos = pos0, passes = 0, committed = 0, disagree = 0, accepted_drafts = 0, offered_drafts = 0;
  double compute_ms = 0.0, wall_ms = 0.0, warm_compute_ms = 0.0, warm_wall_ms = 0.0;
  int warm_committed = 0;
  // The last row of a pass needs the forced token after it to be checked.
  while (i + n < total) {
    const auto t0 = std::chrono::steady_clock::now();
    const int *ids = forced.data() + i;
    for (int t = 0; t < n; ++t) embed_token(e, ids[t], D, hidden.data() + (size_t)t * D);
    hc_expand_embedding(e, hidden.data(), n, D);  // streams [D, HC, n]; carry e0 per token
    double ms_a = 0.0, ms_b = 0.0;
    bool ok = false;
    if (split) {
      DsvRangeIO a;
      a.streams_in = e.hc_stream_data();
      a.carry_in = e.hc_pending_pre_mix.data();
      a.streams_out = boundary.data();
      a.carry_out = carry.data();
      DsvRangeIO b;
      b.streams_in = boundary.data();
      b.carry_in = carry.data();
      b.streams_out = streams_out.data();
      b.carry_out = carry_out.data();
      b.hidden = hidden.data();
      b.logits = logits.data();
      b.vocab = V;
      ok = deepseek_v41_verify_run(e, 0, split, pos, n, ids, a, &ms_a) &&
           deepseek_v41_verify_run(e, split, NL, pos, n, ids, b, &ms_b);
    } else {
      DsvRangeIO io;
      io.streams_in = e.hc_stream_data();
      io.carry_in = e.hc_pending_pre_mix.data();
      io.streams_out = streams_out.data();
      io.carry_out = carry_out.data();
      io.hidden = hidden.data();
      io.logits = logits.data();
      io.vocab = V;
      ok = deepseek_v41_verify_run(e, 0, NL, pos, n, ids, io, &ms_a);
    }
    if (!ok) {
      LOG_ERROR("[DSV41-VERIFY] pass at pos=%d failed\n", pos);
      return false;
    }
    std::vector<int> pred((size_t)n);
    for (int t = 0; t < n; ++t) {
      const float *row = logits.data() + (size_t)t * V;
      pred[(size_t)t] = (int)(std::max_element(row, row + V) - row);
    }
    int accepted = n;
    if (mode == "cycle") {
      accepted = 1 + passes % n;
    } else if (mode != "all") {
      accepted = 1;
      while (accepted < n && pred[(size_t)accepted - 1] == ids[accepted]) ++accepted;
    }
    offered_drafts += n - 1;
    accepted_drafts += accepted - 1;
    int pass_disagree = 0;
    for (int t = 0; t < accepted; ++t) {
      const int want = forced[(size_t)i + t + 1];
      if (pred[(size_t)t] == want) continue;
      ++pass_disagree;
      const float *row = logits.data() + (size_t)t * V;
      LOG_INFO("[DSV41-VERIFY-DISAGREE] pos=%d row=%d predicted=%d (%.4f) forced=%d (%.4f) margin=%.4f\n",
               pos + t, t, pred[(size_t)t], row[pred[(size_t)t]], want, row[want], row[pred[(size_t)t]] - row[want]);
    }
    const bool committed_ok = split ? deepseek_v41_verify_commit(e, 0, split, n, accepted) &&
                                          deepseek_v41_verify_commit(e, split, NL, n, accepted)
                                    : deepseek_v41_verify_commit(e, 0, NL, n, accepted);
    if (!committed_ok) {
      LOG_ERROR("[DSV41-VERIFY] commit at pos=%d failed\n", pos);
      return false;
    }
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    LOG_INFO("[DSV41-VERIFY-PASS] pass=%d pos=%d n=%d accepted=%d disagree=%d compute_ms=%.3f%s wall_ms=%.3f\n",
             passes, pos, n, accepted, pass_disagree, ms_a + ms_b,
             split ? (" (A " + std::to_string(ms_a) + " B " + std::to_string(ms_b) + ")").c_str() : "", wall);
    if (passes > 0) {  // the first pass includes graph warm-up
      warm_compute_ms += ms_a + ms_b;
      warm_wall_ms += wall;
      warm_committed += accepted;
    }
    compute_ms += ms_a + ms_b;
    wall_ms += wall;
    disagree += pass_disagree;
    committed += accepted;
    i += accepted;
    pos += accepted;
    ++passes;
  }
  const int warm = std::max(1, passes - 1);
  LOG_INFO("[DSV41-VERIFY-SUMMARY] n=%d accept=%s split=%d passes=%d committed=%d disagree=%d "
           "draft_accept=%d/%d warm_compute_ms_per_pass=%.3f warm_wall_ms_per_pass=%.3f "
           "warm_tokens_per_pass=%.3f warm_tok_s=%.2f\n",
           n, mode.c_str(), split, passes, committed, disagree, accepted_drafts, offered_drafts,
           warm_compute_ms / warm, warm_wall_ms / warm, (double)warm_committed / warm,
           warm_wall_ms > 0 ? 1000.0 * warm_committed / warm_wall_ms : 0.0);
  (void)compute_ms;
  (void)wall_ms;
  return true;
}
