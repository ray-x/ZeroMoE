// miss_balance.hpp: which worker a missed expert goes to, for machines we do not own. No GPU
// needed.
#include "miss_balance.hpp"

#include <cstdio>
#include <cstdlib>

using zeromoe::graph::MissBalance;

static void check(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAILED: %s\n", what);
    std::exit(1);
  }
}

// How many of `misses` experts of 7.6 MB in one layer go to the CPU.
static int cpu_share(MissBalance m, int gpus, int misses) {
  const size_t bytes = 7'600'000;
  int cpu = 0;
  for (int i = 0; i < misses; ++i) {
    const int best = m.best_gpu((size_t)gpus, [](size_t d) { return (int)d; }, bytes, 0.0);
    if (m.cpu_is_first(best, (size_t)gpus, bytes, 0.0)) {
      m.give_cpu(bytes, 0.0);
      ++cpu;
    } else
      m.give_gpu(best, bytes, 0.0);
  }
  return cpu;
}

using zeromoe::graph::moe_cache_cpu_share;

int main() {
  const size_t bytes = 7'600'000;
  MissBalance pcie3;  // one PCIe 3.0 x16 GPU, a 6-core CPU
  pcie3.set_gpu(0, 12.3);
  pcie3.set_cpu(0.86, bytes);
  check(cpu_share(pcie3, 1, 1) == 0,
        "a single miss is copied when the link is faster than the CPU");
  check(cpu_share(pcie3, 1, 2) == 1, "the second miss does not wait for the link");
  check(cpu_share(pcie3, 1, 5) == 2, "five misses are shared by speed");
  MissBalance two = pcie3;
  two.set_gpu(1, 6.9);
  check(cpu_share(two, 2, 2) == 0 && cpu_share(two, 2, 4) == 1,
        "a second GPU takes work from the CPU");
  MissBalance pcie4 = pcie3;
  pcie4.set_gpu(0, 25.0);
  check(cpu_share(pcie4, 1, 3) == 0 && cpu_share(pcie4, 1, 10) == 2,
        "PCIe 4.0 x16: only layers with many misses use the CPU");
  MissBalance pcie5;
  pcie5.set_gpu(0, 50.0);
  pcie5.set_cpu(0.86, bytes);
  check(cpu_share(pcie5, 1, 5) == 0 && cpu_share(pcie5, 1, 10) == 1,
        "a PCIe 5.0 x16 link takes the first five misses");
  MissBalance slot_x4;
  slot_x4.set_gpu(0, 3.2);
  slot_x4.set_cpu(0.4, bytes);
  check(cpu_share(slot_x4, 1, 4) == 4, "a x4 slot with a fast CPU: the CPU takes them");
  MissBalance no_kernel;
  no_kernel.set_gpu(0, 3.2);
  check(cpu_share(no_kernel, 1, 6) == 0, "no CPU kernel: everything is copied");
  for (int i = 0; i < 500; ++i) pcie3.learn_cpu(1.72, bytes);
  check(pcie3.cpu_ms(bytes) > 1.7 && cpu_share(pcie3, 1, 2) == 0,
        "finished jobs correct a CPU rate that was too good");
  moe_cache_cpu_share() = 0.5;
  check(cpu_share(slot_x4, 1, 4) == 2 && cpu_share(pcie5, 1, 10) == 5,
        "a share of one half: every second miss, whatever the speeds");
  moe_cache_cpu_share() = 0.9;
  check(cpu_share(pcie5, 1, 1) == 1 && cpu_share(pcie5, 1, 10) == 9,
        "a share of 0.9: a single miss runs on the CPU, nine of ten");
  moe_cache_cpu_share() = 0.0;
  check(cpu_share(slot_x4, 1, 4) == 0, "a share of 0: everything is copied");
  moe_cache_cpu_share() = 1.0;
  check(cpu_share(pcie5, 1, 5) == 5 && cpu_share(no_kernel, 1, 6) == 0,
        "a share of 1: the CPU takes all it can compute");
  std::puts("miss balance: PASS");
}
