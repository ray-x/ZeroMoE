// CPU-only proof of the block-draft speculation driver (no CUDA, no ggml).
//
//   c++ -std=c++23 -O2 -Imodels/graph tests/test_block_speculation.cpp -o /tmp/zeromoe-block-spec
//
// The fake target carries a hash chain as its state, so a wrong accept/reject or
// a mis-positioned feature row changes every later logit and is caught by
// comparing against plain one-token-at-a-time decoding.

#include "block_speculation.hpp"

#include <algorithm>
#include <cstdio>
#include <map>

using namespace zeromoe::graph;

namespace {

constexpr size_t W = 3;  // features per position: hash, position, token

uint32_t mix(uint32_t a, uint32_t b, uint32_t c = 0) {
  uint32_t x = a * 2654435761u ^ (b + 0x9e3779b9u) * 40503u ^ (c + 77u) * 2246822519u;
  x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
  return x;
}

void model_logits(uint32_t h, size_t V, std::span<float> out) {
  const size_t preferred = mix(h, 1) % V;
  for (size_t v = 0; v < V; ++v) {
    float l = (mix(h, uint32_t(v) + 100) % 1000) / 500.0f;
    if (v == preferred) l += 3.0f;
    out[v] = l;
  }
}

uint32_t advance(uint32_t h, int token, int position) {
  return mix(h, uint32_t(token), uint32_t(position)) & 0xFFFFFF;
}

bool g_batched = false;

struct FakeTarget : SpecTarget {
  size_t V;
  uint32_t h = 12345;
  int steps = 0, batches = 0;
  std::vector<uint32_t> window_states;
  explicit FakeTarget(size_t vocab) : V(vocab) {}
  bool supports_batch() const override { return g_batched; }
  bool supports_prefix_commit() const override { return g_batched; }
  bool step_batch(std::span<const int> tokens, int position, std::span<float> wide,
                  std::span<float> logits, std::string &error) override {
    ++batches;
    window_states.clear();
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (!step(tokens[i], position + int(i), wide.subspan(i * W, W), logits.subspan(i * V, V), error))
        return false;
      window_states.push_back(h);
    }
    return true;
  }
  bool commit_prefix(int m, std::string &error) override {
    if (m < 1 || m > int(window_states.size())) { error = "bad prefix"; return false; }
    h = window_states[size_t(m - 1)];
    return true;
  }
  bool step(int token, int position, std::span<float> wide, std::span<float> logits,
            std::string &) override {
    ++steps;
    h = advance(h, token, position);
    wide[0] = float(h); wide[1] = float(position); wide[2] = float(token);
    model_logits(h, V, logits);
    return true;
  }
  bool save(int &, std::string &error) override { error = "unused"; return false; }
  bool restore(int, std::string &error) override { error = "unused"; return false; }
  void release(int) override {}
};

// Proposes by rolling the true model forward from the last injected feature row
// and corrupting every `wrong_every`-th proposal, so both full and partial
// acceptance are exercised. Checks every injected row against the truth.
struct FakeBlockDraft : BlockDraft {
  size_t V;
  int wrong_every;
  std::vector<std::array<float, W>> rows;
  bool bad_row = false;
  int proposals = 0;
  FakeBlockDraft(size_t vocab, int wrong) : V(vocab), wrong_every(wrong) {}
  bool inject(int first, int n, std::span<const float> f, std::string &error) override {
    if (first != int(rows.size()) || f.size() != size_t(n) * W) {
      error = "inject position or size mismatch";
      return false;
    }
    for (int i = 0; i < n; ++i) {
      std::array<float, W> row{f[size_t(i) * W], f[size_t(i) * W + 1], f[size_t(i) * W + 2]};
      if (int(row[1]) != first + i) bad_row = true;
      rows.push_back(row);
    }
    return true;
  }
  int injected() const override { return int(rows.size()); }
  bool propose(int anchor, int position, int k, std::vector<int> &tokens,
               std::string &error) override {
    if (position != int(rows.size())) { error = "propose position gap"; return false; }
    uint32_t h = rows.empty() ? 12345u : uint32_t(rows.back()[0]);
    int token = anchor;
    std::vector<float> logits(V);
    tokens.clear();
    for (int j = 0; j < k; ++j) {
      h = advance(h, token, position + j);
      model_logits(h, V, logits);
      token = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
      if (wrong_every > 0 && ++proposals % wrong_every == 0) token = int(mix(h, 7) % V);
      tokens.push_back(token);
    }
    return true;
  }
};

SpecDistribution greedy_distribution() {
  return [](std::span<const float> logits, const std::vector<int> &, std::vector<float> &probs) {
    probs.assign(logits.size(), 0.0f);
    probs[size_t(std::max_element(logits.begin(), logits.end()) - logits.begin())] = 1.0f;
    return true;
  };
}

SpecGreedy greedy_selector() {
  return [](std::span<const float> logits, const std::vector<int> &, int &token) {
    token = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    return true;
  };
}

int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

std::vector<int> plain_decode(size_t V, const std::vector<int> &prompt, int max_new, int eos) {
  FakeTarget t(V);
  std::vector<float> wide(W), logits(V);
  std::string e;
  for (size_t i = 0; i < prompt.size(); ++i) t.step(prompt[i], int(i), wide, logits, e);
  std::vector<int> out;
  while (int(out.size()) < max_new) {
    const int tok = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    out.push_back(tok);
    if (tok == eos) break;
    t.step(tok, int(prompt.size() + out.size() - 1), wide, logits, e);
  }
  return out;
}

bool run(size_t V, int max_draft, int wrong_every, int max_new, int eos, bool use_greedy_selector,
         std::vector<int> *result, SpecStats *stats_out = nullptr, bool *bad = nullptr) {
  const std::vector<int> prompt{5, 9, 2, 11};
  FakeTarget target(V);
  std::vector<float> wide(W), logits(V);
  SpecPrompt p;
  p.tokens = prompt;
  std::string e;
  for (size_t i = 0; i < prompt.size(); ++i) {
    target.step(prompt[i], int(i), wide, logits, e);
    p.wide.insert(p.wide.end(), wide.begin(), wide.end());
  }
  p.last_logits = logits;
  target.steps = 0;
  FakeBlockDraft draft(V, wrong_every);
  const SpecConfig cfg{V, W, max_draft, max_new, eos, 1000};
  std::mt19937 rng(1);
  SpecStats stats;
  std::vector<int> out;
  const bool ok = speculate_block(
      target, draft, cfg, p, greedy_distribution(), rng,
      [&](int t) { out.push_back(t); return true; }, stats, e,
      use_greedy_selector ? greedy_selector() : SpecGreedy{});
  if (!ok) std::fprintf(stderr, "speculate_block failed: %s\n", e.c_str());
  *result = out;
  if (stats_out) *stats_out = stats;
  if (bad) *bad = draft.bad_row;
  return ok;
}

}  // namespace

int main() {
  const size_t V = 64;
  for (bool batched : {false, true})
  for (int k : {1, 3, 7})
    for (int wrong : {0, 2, 3, 5})
      for (bool sel : {true, false}) {
        g_batched = batched;
        std::vector<int> got;
        SpecStats stats;
        bool bad = false;
        CHECK(run(V, k, wrong, 40, -1, sel, &got, &stats, &bad));
        CHECK(!bad);
        CHECK(got == plain_decode(V, {5, 9, 2, 11}, 40, -1));
        CHECK(stats.emitted == 40);
        // Stepwise verification never takes more target steps than emitted tokens; a batched pass
        // takes at most one pass per cycle.
        CHECK(batched ? stats.target_batches <= stats.cycles : stats.target_steps <= stats.emitted);
        if (wrong == 0) CHECK(stats.accepted == stats.drafted);
      }
  g_batched = false;
  {  // EOS inside an accepted block ends generation at the same token as plain decoding
    const auto full = plain_decode(V, {5, 9, 2, 11}, 40, -1);
    const int eos = full[5];
    std::vector<int> got;
    CHECK(run(V, 4, 0, 40, eos, true, &got));
    CHECK(got == plain_decode(V, {5, 9, 2, 11}, 40, eos));
  }
  {  // token budget smaller than a block
    std::vector<int> got;
    CHECK(run(V, 7, 0, 3, -1, true, &got));
    CHECK(got == plain_decode(V, {5, 9, 2, 11}, 3, -1));
  }
  if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
  std::puts("block speculation: all checks passed");
  return 0;
}
