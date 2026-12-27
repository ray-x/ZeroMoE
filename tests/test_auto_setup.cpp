#include "core/auto_setup.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace zeromoe::autosetup;

static void check(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
  }
}

int main() {
  const Model iq1m{132.2, 8.6, 240, 7.9, 3840.0}, iq1s{97.7, 6.36, 240, 7.9, 3840.0};
  const Machine two{{{1, 16.67, 6.9}, {0, 25.32, 12.3}}, 128.9, 10};

  Plan p = make_deepseek41_plan(two, iq1m, {124.5, 16384});
  check(p.ok && p.gpus.size() == 2 && p.gpus[0].device == 0 && p.gpus[0].dense && !p.gpus[1].dense,
        "dense layers on the larger GPU");
  check(p.miss_device == 0 && p.pin_device == 1,
        "misses to the faster link, hottest pins to the other GPU");
  check(p.full_residency && p.dynamic_slots > 1500 && p.dynamic_slots < 1800,
        "UD-IQ1_M: all experts in memory, half the cache evictable");
  check(p.host_ram_gb == 124.5, "the user's RAM limit is kept");
  p = make_deepseek41_plan(two, iq1s, {0.0, 16384});
  check(p.full_residency && std::fabs(p.host_ram_gb - 120.9) < 0.01,
        "without a limit some RAM stays free");

  check(!make_deepseek41_plan({two.gpus, 128.9, 10, 8.5}, iq1s, {0.0, 16384}).cpu_shares_misses,
        "two links: two misses of a layer are both copied");
  check(!make_deepseek41_plan({{{0, 25.32, 25.0}}, 128.9, 10, 8.5}, iq1s, {0.0, 16384})
             .cpu_shares_misses,
        "one PCIe 4.0 link: two copies are done before one CPU expert");
  check(make_deepseek41_plan({{{0, 25.32, 6.3}}, 128.9, 10, 8.5}, iq1s, {0.0, 16384})
            .cpu_shares_misses,
        "PCIe 4.0 x4: the CPU helps");
  check(make_deepseek41_plan({{{0, 25.32, 12.3}}, 128.9, 10, 8.5}, iq1s, {0.0, 16384})
            .cpu_shares_misses,
        "one PCIe 3.0 link: the CPU helps");
  check(
      !make_deepseek41_plan({{{0, 25.32, 12.3}}, 128.9, 10}, iq1s, {0.0, 16384}).cpu_shares_misses,
      "no CPU kernel: copy");
  p = make_deepseek41_plan({{{0, 25.32, 24.0}}, 128.9, 20}, iq1m, {0.0, 16384});
  check(p.ok && p.miss_device == -1 && p.pin_device == -1, "one GPU needs no split");
  check(p.dynamic_slots == (int)(0.88 * (int)(p.gpus[0].cache_gb * 1000.0 / 8.6)),
        "a small cache is mostly evictable");
  p = make_deepseek41_plan({{{0, 25.32, 24.0}}, 66.0, 20}, iq1m, {0.0, 16384});
  check(p.ok && !p.full_residency, "64 GB of RAM: some experts stay on storage");
  p = make_deepseek41_plan({{{0, 8.5, 45.0}}, 128.9, 16}, iq1m, {0.0, 16384});
  check(!p.ok && !p.why_not.empty(), "an 8 GB GPU is refused with a reason");
  p = make_deepseek41_plan({{{0, 25.32, 12.0}, {1, 11.5, 12.5, false}}, 128.9, 10}, iq1m,
                           {0.0, 16384});
  check(p.gpus.size() == 1 && p.gpus[0].device == 0, "a GPU without kernels is left out");
  p = make_deepseek41_plan({{{0, 25.32, 6.0}, {1, 25.32, 24.0}}, 128.9, 10}, iq1m, {0.0, 16384});
  check(p.gpus[0].device == 1, "equal GPUs: the faster link gets the dense layers");
  const double at16 = make_deepseek41_plan(two, iq1m, {0.0, 16384}).gpus[0].reserve_gb;
  check(make_deepseek41_plan(two, iq1m, {0.0, 262144}).gpus[0].reserve_gb > at16 + 0.9,
        "a long context reserves its KV");
  check(!make_deepseek41_plan({{}, 128.9, 10}, iq1m, {}).ok, "no GPU, no plan");
  const Model qwen{70.0, 2.9, 768, 4.1, 0.0};
  OneGpuPlan q = make_one_gpu_plan(two, qwen, {});
  check(q.ok && q.device == 0 && q.cache_gb > 15.0 && q.host_ram_gb == q.needed_ram_gb &&
            q.host_ram_gb > 91.0 && q.host_ram_gb < 95.0,
        "one GPU: the larger one, RAM for the experts");
  check(make_one_gpu_plan(two, qwen, {0.0, 0, 1.9}).host_ram_gb > q.host_ram_gb + 1.8,
        "one GPU: a draft model needs RAM too");
  check(make_one_gpu_plan(two, qwen, {60.0, 0}).host_ram_gb == 60.0,
        "one GPU: the user's RAM limit is kept");
  check(q.pool_gib == 0.0 && q.other_caches.size() == 1 && q.other_caches[0].first == 1,
        "one GPU: the pool sizes itself, the second GPU holds experts");
  check(make_one_gpu_plan(two, qwen, {60.0, 0}).pool_gib < 41.0,
        "one GPU: the RAM pool stays inside the user's limit");
  check(!make_one_gpu_plan({{{0, 4.0, 12.0}}, 64.0, 8}, qwen, {}).ok,
        "one GPU: too small for the dense layers");
  // Does the whole model fit? Qwen4-35B UD-IQ4_NL does on the RTX 3090, also with its draft; the
  // usual model does on no GPU.
  const Model qwen35b{18.8, 1.8, 328, 2.5, 0.0};
  check(gpu_for_whole_model(two, qwen35b) == 0 && gpu_for_whole_model(two, qwen35b, 2.0) == 0,
        "whole model: on the RTX 3090, with a draft too");
  check(gpu_for_whole_model({{{1, 16.67, 6.9}}, 128.9, 10}, qwen35b) == -1,
        "whole model: not on the RTX 5060 Ti");
  check(gpu_for_whole_model({{{0, 25.32, 12.3, false}}, 128.9, 10}, qwen35b) == -1,
        "whole model: not on a GPU without kernels");
  check(gpu_for_whole_model(two, qwen) == -1 && gpu_for_whole_model(two, iq1s) == -1,
        "whole model: Qwen 3.8 and DeepSeek V4.1 are too large");
  // GLM-5.3 Flash with its MTP draft (docs/models/glm53-flash.md): 8 of 288 experts per step, 4.4
  // GB of VRAM.
  const Model glm{79.7, 6.5, 336, 9.0, 0.0};
  check(draft_experts_on_cpu({4.4, 8, 0.35}, glm, 17.0, 12.3, 0.09).on_cpu,
        "draft: a fast CPU takes the experts");
  check(!draft_experts_on_cpu({4.4, 8, 2.8}, glm, 2.1, 12.3, 0.09).on_cpu,
        "draft: a weak CPU does not");
  check(!draft_experts_on_cpu({4.4, 8, 0.35}, glm, 17.0, 12.3, 0.01).on_cpu,
        "draft: nor when the freed VRAM adds few hits");
  check(!draft_experts_on_cpu({4.4, 8, 0.0}, glm, 17.0, 12.3, 0.09).on_cpu,
        "draft: nor without a CPU kernel for the format");
  check(std::fabs(hit_share({1, 6, 3}, 1) - 0.6) < 1e-9 && hit_share({1, 6, 3}, 9) == 1.0 &&
            hit_share({}, 3) == 0.0,
        "hit share of the most used experts");
  std::puts("automatic setup: PASS");
}
