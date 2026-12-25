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
int main() {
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
