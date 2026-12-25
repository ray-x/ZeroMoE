#include "mlx_slot_cache.hpp"
#include "mlx_usage.hpp"

#include <cstdio>
#include <filesystem>
#include <random>
#include <set>
#include <string>

using namespace zeromoe::mlx;

int main() {
  int failures = 0;
  auto check = [&](bool ok, const char *what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
  };
  {
    SlotCache c(3, 0);
    check(c.acquire(1, {{10, 1}, {11, 1}}).size() == 2, "cold misses");
    c.acquire(1, {{12, 1}});
    c.acquire(1, {{10, 1}});
    const auto load = c.acquire(2, {{10, 1}});  // same expert id, other layer
    check(load.size() == 1 && c.find(1, 11) < 0 && c.find(1, 10) >= 0, "LRU evicts the oldest");
    check(c.hits == 1 && c.misses == 4 && c.evictions == 1, "counters");
  }
  {
    SlotCache c(2, 100);
    c.acquire(1, {{1, 5}});
    c.acquire(1, {{2, 1}});
    c.acquire(1, {{3, 1}});
    check(c.find(1, 1) >= 0 && c.find(1, 2) < 0, "use count protects an entry");
  }
  {
    SlotCache c(2, 0);
    check(c.warm(1, 7) >= 0 && c.warm(1, 8) >= 0 && c.warm(1, 9) < 0, "warm fills free slots only");
    c.acquire(1, {{9, 1}});
    check(c.find(1, 7) >= 0 && c.find(1, 8) < 0, "the least expected warm entry goes first");
  }
  // Random batches: every requested expert gets its own slot, and no two residents share one.
  std::mt19937 rng(1);
  SlotCache c(24, 8);
  for (int step = 0; step < 5000; ++step) {
    const int layer = int(rng() % 4);
    std::set<int> ids;
    while (ids.size() < 1 + rng() % 24) ids.insert(int(rng() % 40));
    std::vector<SlotCache::Use> uses;
    for (int e : ids) uses.push_back({e, 1 + int(rng() % 5)});
    c.acquire(layer, uses);
    std::set<int> used;
    for (int e : ids) used.insert(c.find(layer, e));
    std::set<int> all;
    size_t resident = 0;
    for (int l = 0; l < 4; ++l)
      for (int e = 0; e < 40; ++e)
        if (const int s = c.find(l, e); s >= 0) { all.insert(s); ++resident; }
    if (used.count(-1) || used.size() != ids.size() || all.size() != resident || resident != c.resident() ||
        *all.rbegin() >= 24) { check(false, "slot invariants"); break; }
  }
  bool threw = false;
  try { SlotCache(1, 0).acquire(0, {{1, 1}, {2, 1}}); } catch (const std::exception &) { threw = true; }
  check(threw, "oversized batch is refused");
  {
    const std::string path = std::filesystem::temp_directory_path() /
                             ("zeromoe_usage_test_" + std::to_string(rng()) + ".txt");
    std::string error;
    check(write_usage(path, {{0, 5}, {9, 0}, {0, 7}}, error), "usage file is written");
    check(read_usage(path, 0, 3, 2) ==
              std::vector<std::pair<int, int>>{{1, 0}, {2, 1}, {0, 1}},
          "usage comes back most used first");
    bool refused = false;
    try { read_usage(path, 0, 2, 2); } catch (const std::exception &) { refused = true; }
    check(refused, "usage of a larger model is refused");
    std::filesystem::remove(path);
  }
  if (!failures) std::puts("PASS: MLX expert slot cache");
  return failures ? 1 : 0;
}
