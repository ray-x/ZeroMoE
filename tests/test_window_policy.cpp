// Window policy: expensive switching goes plain when drafting loses and keeps drafting when it wins.
#include "window_policy.hpp"
#include <cstdio>
#include <random>
using zeromoe::spec::WindowPolicy;
static int run(double verify_ms, double plain_ms, int hits) {
  WindowPolicy p(WindowPolicy::Options{3, {3}, true, 150.0});
  int plain = 0;
  for (int r = 0; r < 400; ++r) {
    if (!p.should_draft()) { p.observe(1, 0, plain_ms, 0, false, {}); ++plain; continue; }
    std::vector<float> conf{0.8f, 0.7f};
    const int rows = p.choose(conf);
    p.observe(rows, rows > 1 ? hits : 0, verify_ms, 5.0, true, conf);
  }
  return plain;
}
// Cheap switching, drafts never accepted: how many of 960 rounds still draft, and how soon after new text.
static void probes(int probe_max, int &drafted, int &wait) {
  WindowPolicy::Options o;
  o.block = 8;
  o.probe_max = probe_max;
  WindowPolicy p(o);
  auto round = [&] {
    if (!p.should_draft()) { p.observe(1, 0, 25, 0, false, {}); return false; }
    const std::vector<float> conf(7, 0.3f);
    const int rows = p.choose(conf);
    p.observe(rows, 0, 25 + 7 * (rows - 1), 11, true, conf);
    return true;
  };
  drafted = 0;
  for (int r = 0; r < 960; ++r) drafted += round();
  p.expect_change();
  for (wait = 1; wait < 960 && !round(); ++wait) {}
}
// A draft that is always right, but whose first round takes `slow` times as long: rounds without a draft, of 150.
static int slow_start(double slow, bool patient) {
  WindowPolicy::Options o;
  o.block = 8;
  o.probe_max = 96;
  o.patient = patient;
  WindowPolicy p(o);
  const auto ms = [](int rows) {
    const double measured[] = {0, 25, 32, 42, 52, 57, 62, 68, 73};
    return measured[rows];
  };
  for (int k = 0; k < 2; ++k)
    for (int rows : {1, 2, 3, 4, 6, 8}) p.observe(rows, 0, ms(rows), 0, false, {});
  // Confidences of a MiniCPM5 run whose drafts were all right.
  const std::vector<std::vector<float>> log{{.93f, .78f, .72f, .55f, .40f, .39f, .25f},
                                            {.95f, .94f, .75f, .57f, .44f, .95f, .62f},
                                            {.94f, .97f, .99f, .99f, .96f, .68f, .65f},
                                            {.99f, .99f, .99f, .94f, .90f, .98f, .97f}};
  int plain = 0;
  size_t round = 0;
  for (int r = 0; r < 150; ++r) {
    if (!p.should_draft()) { p.observe(1, 0, ms(1), 0, false, {}); ++plain; continue; }
    const std::vector<float> &conf = log[std::min(round, log.size() - 1)];
    const int rows = p.choose(conf);
    p.observe(rows, rows - 1, ms(rows) * (round == 0 ? slow : 1), 12.6, true, conf);
    ++round;
  }
  return plain;
}
// Windows of 2 tokens that pay (83 ms against 52), with slow rounds in the middle: windows run in
// the 100 rounds after them.
static int after_outlier(double slow_ms, bool robust) {
  WindowPolicy::Options o;
  o.block = 2;
  o.sizes = {2};
  o.measure_rounds = 2;
  o.gain_keep = 0.98;
  o.patient = o.robust_costs = robust;
  WindowPolicy p(o);
  int windows = 0;
  for (int r = 0; r < 200; ++r) {
    if (!p.should_draft()) {
      p.observe(1, 0, 52, 0, false, {});
      continue;
    }
    std::vector<float> conf{0.95f};
    const int rows = p.choose(conf);
    conf.resize(size_t(rows - 1));
    p.observe(rows, rows > 1 && r % 8 ? 1 : 0,
              rows == 1            ? 52
              : r >= 98 && r < 101 ? slow_ms
                                   : 83,
              3.6, true, conf);
    windows += r >= 101 && rows > 1;
  }
  return windows;
}
// Token by token: `easy` is the share of tokens the draft is sure about (right 95 of 100 times), it
// guesses the others (40 of 100). Tokens per ms with a fixed number of drafts, or (0) with the
// policy's choice. Step times: Qwen4-35B on an RTX 3090.
static double stepwise(double easy, int fixed) {
  WindowPolicy::Options o;
  o.block = 4;
  o.sizes = {2, 3, 4};
  o.plain = false;
  o.stepwise = true;
  WindowPolicy p(o);
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(0, 1);
  const double verify[] = {0, 8, 8.6, 9.2, 9.7}, draft_step = 2.3;
  double ms = 0, tokens = 0;
  int since[5] = {};
  for (int r = 0; r < 20000; ++r) {
    if (r % 130 == 0) {  // a new request: every graph starts slowly
      p.expect_change();
      std::fill(since, since + 5, 0);
    }
    std::vector<float> conf;
    std::vector<bool> right;
    while (int(conf.size()) < 3) {
      if (fixed ? int(conf.size()) >= fixed : !conf.empty() && !p.extend(conf)) break;
      const bool sure = u(rng) < easy;
      conf.push_back(sure ? 0.97f : 0.45f);
      right.push_back(u(rng) < (sure ? 0.95 : 0.40));
    }
    const double draft_ms = draft_step * double(conf.size());
    const int rows = fixed ? fixed + 1 : p.choose(conf);
    int hits = 0;
    while (hits < rows - 1 && right[size_t(hits)]) ++hits;
    const double noise =
        (r % 50 ? 1.0 + 0.1 * (u(rng) - 0.5) : 3.0) * (since[rows]++ < 2 ? 1.7 : 1.0);
    const int steps = int(conf.size());
    conf.resize(size_t(rows - 1));
    if (!fixed) p.observe(rows, hits, verify[rows] * noise, draft_ms, true, conf, false, steps);
    ms += verify[rows] * noise + draft_ms;
    tokens += hits + 1;
  }
  return tokens / ms;
}
int main() {
  for (const double easy : {0.95, 0.7, 0.4, 0.1}) {
    const double one = stepwise(easy, 1), two = stepwise(easy, 2), three = stepwise(easy, 3),
                 own = stepwise(easy, 0);
    std::printf("sure of %.0f%%: 1, 2, 3 drafts %.1f %.1f %.1f tok/s, chosen per step %.1f\n",
                100 * easy, 1e3 * one, 1e3 * two, 1e3 * three, 1e3 * own);
    if (own < 0.99 * std::max({one, two, three})) {
      std::printf("window policy: FAIL\n");
      return 1;
    }
  }
  const int stuck = after_outlier(300, false), robust = after_outlier(300, true);
  std::printf("windows after slow rounds: %d, robust %d of 100\n", stuck, robust);
  if (stuck > 30 || robust < 85) {
    std::printf("window policy: FAIL\n");
    return 1;
  }
  const int hasty = slow_start(4, false), patient = slow_start(4, true), smooth = slow_start(1, true);
  std::printf("right draft, slow first round: %d plain rounds, patient %d; normal first round %d\n", hasty, patient, smooth);
  if (patient > smooth + 8 || patient * 2 > hasty) { std::printf("window policy: FAIL\n"); return 1; }
  int often = 0, rare = 0, wait_often = 0, wait_rare = 0;
  probes(24, often, wait_often);
  probes(96, rare, wait_rare);
  std::printf("losing draft: %d probes at 24, %d at 96; next probe after new text: %d, %d\n", often, rare, wait_often,
              wait_rare);
  if (rare * 2 >= often || wait_often > 6 || wait_rare > 6) { std::printf("window policy: FAIL\n"); return 1; }
  const int lose = run(165, 60, 1), win = run(80, 60, 2);
  std::printf("plain rounds: losing %d, winning %d\n", lose, win);
  if (lose < 300 || win > 40) { std::printf("window policy: FAIL\n"); return 1; }
  std::printf("window policy: PASS\n");
  return 0;
}
