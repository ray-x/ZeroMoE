#include "promotion_policy.hpp"
#include <cstdio>
#include <cstdlib>

using namespace zeromoe::graph;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

int main() {
  struct { std::vector<int32_t> owner; std::vector<uint64_t> last_use; std::vector<uint32_t> prior; std::vector<uint8_t> busy; } s;
  s.owner = {-2, 7, 8, 9, -1};
  s.last_use = {0, 10, 4, 6, 0};
  s.prior = {0, 5, 5, 1, 0};
  s.busy = {0, 0, 0, 0, 0};
  const auto pick = [&](uint64_t clock, uint64_t age) { return pick_slot(s.owner, s.last_use, s.prior, s.busy, clock, age); };
  // A free slot wins over any eviction.
  CHECK(pick(12, 4) == 4);
  s.owner[4] = 3;
  s.last_use[4] = 11;
  // Slot 2 (use 4) is the least recently used idle dynamic slot; slot 0 is static and never chosen.
  CHECK(pick(12, 4) == 2);
  // Busy slots are skipped.
  s.busy[2] = 1;
  CHECK(pick(12, 4) == 3);
  // Equal recency: the lower usage prior goes first.
  s.busy[2] = 0;
  s.last_use[2] = 6;
  CHECK(pick(12, 4) == 3);
  // Recently touched slots are kept (min age): at clock 8 slots 2 and 3 (use 6) are too young.
  CHECK(pick(8, 4) == -1);
  // Nothing to replace when every slot is static.
  s.owner = {-2, -2};
  s.last_use = {0, 0};
  s.prior = {0, 0};
  s.busy = {0, 0};
  CHECK(pick(100, 4) == -1);

  std::vector<uint32_t> prior(10, 0);
  prior[2] = 50;
  prior[5] = 90;
  std::vector<std::pair<int32_t, int>> c = {{2, 1}, {5, 1}, {7, 3}, {1, 1}, {9, 1}};
  order_candidates(c, prior);
  // Routed 3x first; then by prior (5, then 2); unranked ties by expert id.
  CHECK(c[0].first == 7 && c[1].first == 5 && c[2].first == 2 && c[3].first == 1 && c[4].first == 9);
  std::puts("promotion policy: PASS");
  return 0;
}
