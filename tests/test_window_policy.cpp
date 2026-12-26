// Window policy: expensive switching goes plain when drafting loses and keeps drafting when it wins.
#include "window_policy.hpp"
#include <cstdio>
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
// Windows of 2 tokens that pay (83 ms against 52), with slow rounds in the middle: windows run in the 100 rounds after them.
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
    if (!p.should_draft()) { p.observe(1, 0, 52, 0, false, {}); continue; }
    std::vector<float> conf{0.95f};
    const int rows = p.choose(conf);
    conf.resize(size_t(rows - 1));
    p.observe(rows, rows > 1 && r % 8 ? 1 : 0, rows == 1 ? 52 : r >= 98 && r < 101 ? slow_ms : 83, 3.6, true, conf);
    windows += r >= 101 && rows > 1;
  }
  return windows;
}
// Tokens drafted per round once the costs are known.
static double drafts_per_round(float confidence, bool right) {
  WindowPolicy::Options o;
  o.block = 4;
  o.sizes = {2, 3, 4};
  o.measure_rounds = 2;
  o.patient = o.robust_costs = true;
  WindowPolicy p(o);
  const double ms[] = {0, 50, 83, 116, 149};
  int drafted = 0, rounds = 0;
  for (int r = 0; r < 200; ++r) {
    if (!p.should_draft()) { p.observe(1, 0, ms[1], 0, false, {}); continue; }
    std::vector<float> conf;
    while (conf.size() < 3 && (conf.empty() || p.extend(conf))) conf.push_back(confidence);
    if (r >= 20) { drafted += int(conf.size()); ++rounds; }
    const int rows = p.choose(conf);
    const double draft_ms = 3.6 * double(conf.size());
    conf.resize(size_t(rows - 1));
    p.observe(rows, right ? rows - 1 : 0, ms[rows], draft_ms, true, conf);
  }
  return rounds ? double(drafted) / rounds : 0.0;
}
// The first two rounds of the widest window take 200 ms, later ones 139, and every draft is right: tokens per round later on.
static double slow_first_wide() {
  WindowPolicy::Options o;
  o.block = 4;
  o.sizes = {2, 3, 4};
  o.measure_rounds = 2;
  o.gain_keep = 0.95;
  o.patient = o.robust_costs = true;
  WindowPolicy p(o);
  const double ms[] = {0, 55, 90, 115, 139};
  int wide = 0, tokens = 0, rounds = 0;
  for (int r = 0; r < 400; ++r) {
    if (!p.should_draft()) { p.observe(1, 0, ms[1], 0, false, {}); continue; }
    std::vector<float> conf;
    while (conf.size() < 3 && (conf.empty() || p.extend(conf))) conf.push_back(0.97f);
    const int rows = p.choose(conf);
    const double draft_ms = 3.6 * double(conf.size());
    conf.resize(size_t(rows - 1));
    p.observe(rows, rows - 1, rows == 4 && ++wide <= 2 ? 200 : ms[rows], draft_ms, true, conf);
    if (r >= 200) { tokens += rows; ++rounds; }
  }
  return rounds ? double(tokens) / rounds : 0.0;
}
int main() {
  const double later = slow_first_wide();
  std::printf("tokens per round after slow first wide windows: %.2f\n", later);
  if (later < 3.5) { std::printf("window policy: FAIL\n"); return 1; }
  const int stuck = after_outlier(300, false), robust = after_outlier(300, true);
  const double sure = drafts_per_round(0.99f, true), unsure = drafts_per_round(0.3f, false);
  std::printf("windows after slow rounds: %d, robust %d of 100; drafts per round: right %.2f, wrong %.2f\n", stuck, robust, sure, unsure);
  if (stuck > 30 || robust < 85 || sure < 2.5 || unsure > 1.5) { std::printf("window policy: FAIL\n"); return 1; }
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
