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
int main() {
  const int lose = run(165, 60, 1), win = run(80, 60, 2);
  std::printf("plain rounds: losing %d, winning %d\n", lose, win);
  if (lose < 300 || win > 40) { std::printf("window policy: FAIL\n"); return 1; }
  std::printf("window policy: PASS\n");
  return 0;
}
