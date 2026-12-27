#pragma once
// Automatic setup (docs/design/automatic-setup.md): what a start without [[gpus]] uses. The
// planning is pure, so tests can describe machines nobody here owns; auto_setup.cpp reads the real
// machine and model.

#include "miss_balance.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

struct EngineConfig;

namespace zeromoe::autosetup {

struct Gpu {
  int device = -1;
  double vram_gb = 0.0;    // decimal GB, total
  double copy_gbps = 0.0;  // RAM to this GPU, measured
  bool usable = true;      // new enough for the engine's kernels
};

struct Machine {
  std::vector<Gpu> gpus;
  double ram_available_gb = 0.0;  // decimal GB
  int cpu_threads = 1;            // what the engine may use for compute
  double cpu_gbps =
      0.0;  // expert weights the CPU works through per second, measured; 0 = no kernel for them
  double cpu_group_gbps = 0.0;  // the same with several experts in one operation, as most graphs
                                // run them; 0 = not measured
};

struct Model {
  double expert_gb = 0.0;     // all routed experts
  double expert_mb = 0.0;     // average size of one
  int experts_per_token = 0;  // routed experts used for one token, all layers
  double dense_gb = 0.0;      // everything else that lives on the first GPU
  double kv_bytes_per_token = 0.0;
  double cpu_copies_gb = 0.0;  // faster RAM copies of all routed experts for the CPU
                               // (cpu_expert_copies.hpp); 0 = the format has none
};

struct Limits {
  double host_ram_gb = 0.0;  // the user's RAM limit; 0 = automatic
  int context = 0;
  double draft_gb = 0.0;     // draft model for speculative decoding
  double process_gb = 16.0;  // RAM of the process besides a graph's expert pool
};

struct GpuPlan {
  int device = -1;
  bool dense = false;       // holds the dense layers, KV and graphs besides experts
  double reserve_gb = 0.0;  // VRAM the expert cache leaves free (moe_cache_reserve_gb)
  double cache_gb = 0.0;    // estimate of the expert cache
};

struct Plan {
  bool ok = false;
  std::string why_not;
  std::vector<GpuPlan> gpus;  // the dense GPU first
  double host_ram_gb = 0.0;
  double pinned_ram_gb = 0.0;
  double request_headroom_gb = 0.0;
  bool full_residency = false;  // every expert fits in VRAM + RAM
  int dynamic_slots = 0;        // evictable part of the expert cache; the rest is pinned
  int miss_device = -1;         // missed experts are copied to this GPU
  int pin_device = -1;          // the hottest pinned experts live here
  bool cpu_shares_misses =
      false;  // the CPU may compute missed experts; how many a layer has decides (miss_balance.hpp)
};

// The GPU that can hold the whole model beside its KV cache, graphs and draft, or -1: the first
// question of every setup. A model that fits runs with whole layers on that GPU. Most supported
// models are larger than any GPU: their most used experts go to VRAM and the others stay in RAM. An
// estimate; the engine's own plan counts exactly before it places anything.
inline int gpu_for_whole_model(const Machine &machine, const Model &model, double draft_gb = 0.0) {
  constexpr double kKvAndGraphsGb = 1.5;
  const Gpu *best = nullptr;
  for (const Gpu &g : machine.gpus)
    if (g.usable && model.expert_gb + model.dense_gb + draft_gb + kKvAndGraphsGb <= g.vram_gb &&
        (!best || g.vram_gb > best->vram_gb))
      best = &g;
  return best ? best->device : -1;
}

// Measured on DeepSeek V4.1 Flash 1214 with 16K context (RTX 3090 + RTX 5060 Ti, 2026-12-26).
inline constexpr double kDenseGpuReserveGb =
    3.2;  // KV, graphs, prefill workspace and 2 GiB of slack
inline constexpr double kExpertGpuReserveGb = 2.5;
inline constexpr double kHostFixedGb = 9.0;  // host memory besides experts and request buffers
inline constexpr double kRequestHeadroomGb = 4.0;
inline constexpr double kRamReserveGb = 8.0;  // left to the system when no limit is given
inline constexpr double kFitMarginGb =
    2.0;  // the engine's own plan counts exactly; this one must not promise too much

inline Plan make_deepseek41_plan(const Machine &machine, const Model &model, const Limits &limits) {
  Plan plan;
  std::vector<Gpu> gpus;
  for (const Gpu &g : machine.gpus)
    if (g.usable) gpus.push_back(g);
  if (gpus.empty()) {
    plan.why_not = "no usable GPU";
    return plan;
  }
  if (model.expert_mb <= 0.0 || model.experts_per_token <= 0) {
    plan.why_not = "the model has no routed experts";
    return plan;
  }

  // The dense layers go to the GPU with the most memory; between equals, to the one with the faster
  // link.
  const auto core = std::max_element(gpus.begin(), gpus.end(), [](const Gpu &a, const Gpu &b) {
    return a.vram_gb != b.vram_gb ? a.vram_gb < b.vram_gb : a.copy_gbps < b.copy_gbps;
  });
  std::rotate(gpus.begin(), core, core + 1);
  const double kv_gb = model.kv_bytes_per_token * std::max(0, limits.context - 16384) / 1.0e9;
  double cache_gb = 0.0;
  for (size_t i = 0; i < gpus.size(); ++i) {
    GpuPlan g;
    g.device = gpus[i].device;
    g.dense = i == 0;
    g.reserve_gb = g.dense ? kDenseGpuReserveGb + kv_gb : kExpertGpuReserveGb;
    g.cache_gb = std::max(0.0, gpus[i].vram_gb - g.reserve_gb - (g.dense ? model.dense_gb : 0.0));
    cache_gb += g.cache_gb;
    plan.gpus.push_back(g);
  }
  if (plan.gpus.front().cache_gb <= 0.0 && gpus.size() == 1) {
    plan.why_not = "the dense layers and graphs do not fit on the GPU";
    return plan;
  }

  // Missed experts go to the fastest link; the other GPU keeps the hottest ones, so neither waits
  // for the other.
  const auto fastest = std::max_element(gpus.begin(), gpus.end(), [](const Gpu &a, const Gpu &b) {
    return a.copy_gbps < b.copy_gbps;
  });
  if (gpus.size() > 1) {
    plan.miss_device = fastest->device;
    const auto other = std::find_if(gpus.begin(), gpus.end(),
                                    [&](const Gpu &g) { return g.device != plan.miss_device; });
    plan.pin_device = other->device;
  }

  // Evictable slots for about seven tokens of routed experts; a small cache is mostly evictable.
  const int slots = (int)(cache_gb * 1000.0 / model.expert_mb);
  plan.dynamic_slots = std::min((int)(0.88 * slots), 7 * model.experts_per_token);

  plan.host_ram_gb = limits.host_ram_gb > 0.0
                         ? limits.host_ram_gb
                         : std::max(0.0, machine.ram_available_gb - kRamReserveGb);
  plan.request_headroom_gb = kRequestHeadroomGb;
  plan.pinned_ram_gb = std::max(0.0, plan.host_ram_gb - kHostFixedGb + 0.5);
  const double ram_for_experts =
      plan.host_ram_gb - kHostFixedGb - kRequestHeadroomGb - kFitMarginGb;
  plan.full_residency = plan.dynamic_slots >= 2 && ram_for_experts > 0.0 &&
                        ram_for_experts + cache_gb >= model.expert_gb;
  // 95% of the layers miss at most two experts, and a ready CPU lane costs about 1%: it is only
  // worth it when the CPU would take the second miss. Measured on V4.1 IQ1_S (2026-12-27): RTX 3090
  // +11%, with an RTX 5060 Ti beside it -1%.
  graph::MissBalance balance;
  constexpr size_t kExpert = 5'000'000;  // only the ratio of the rates matters
  for (size_t i = 0; i < gpus.size(); ++i) balance.set_gpu((int)i, gpus[i].copy_gbps);
  if (machine.cpu_gbps > 0.0) balance.set_cpu((double)kExpert / machine.cpu_gbps / 1.0e6, kExpert);
  plan.cpu_shares_misses = plan.full_residency && balance.cpu_helps(gpus.size(), 2, kExpert);
  plan.ok = true;
  return plan;
}

// One GPU holds the dense layers and the hottest experts; the CPU computes the rest from RAM.
struct OneGpuPlan {
  bool ok = false;
  std::string why_not;
  int device = -1;
  double cache_gb = 0.0;
  double host_ram_gb = 0.0;
  double needed_ram_gb = 0.0;  // to keep every expert in RAM
  double pool_gib = 0.0;       // RAM pool of the graph under the user's limit; 0 = sizes itself
  std::vector<std::pair<int, double>> other_caches;  // device, GB: GPUs that only hold experts
};
inline constexpr double kSecondGpuReserveGb = 2.6;  // graphs on a GPU that only holds experts
inline constexpr double kMimoReserveGb =
    4.9;  // first GPU at a 2,048-token context, 4,096-token prompt batches (MiMo V2.6 Flash)
inline constexpr double kRamFloorGb =
    13.7;  // the memory guard keeps 10 GiB of the limit free; 3 GB for buffers
inline constexpr double kHybridReserveGb =
    5.4;  // room for 2,048-token prompt batches and their read-ahead (GLM 5.3 Flash)

inline OneGpuPlan make_one_gpu_plan(const Machine &machine, const Model &model,
                                    const Limits &limits) {
  OneGpuPlan plan;
  const Gpu *best = nullptr;
  for (const Gpu &g : machine.gpus)
    if (g.usable && (!best || g.vram_gb > best->vram_gb ||
                     (g.vram_gb == best->vram_gb && g.copy_gbps > best->copy_gbps)))
      best = &g;
  if (!best) {
    plan.why_not = "no usable GPU";
    return plan;
  }
  plan.device = best->device;
  const double free_gb = best->vram_gb - model.dense_gb - 1.0;  // 1 GB: driver and smallest graphs
  if (free_gb <= 0.0) {
    plan.why_not = "the dense layers do not fit on the GPU";
    return plan;
  }
  plan.cache_gb = std::max(0.0, best->vram_gb - model.dense_gb - kHybridReserveGb);
  const double most = std::max(0.0, machine.ram_available_gb - kRamReserveGb);
  // The dense weights are in RAM twice while loading (measured with Qwen 3.8 Flash).
  plan.needed_ram_gb = model.expert_gb + 2.0 * model.dense_gb + limits.draft_gb + kRamFloorGb;
  if (model.expert_gb > 0.0)
    plan.needed_ram_gb +=
        model.cpu_copies_gb *
        std::max(0.0, 1.0 - plan.cache_gb / model.expert_gb);  // those outside VRAM
  plan.host_ram_gb =
      limits.host_ram_gb > 0.0 ? limits.host_ram_gb : std::min(most, plan.needed_ram_gb);
  if (limits.host_ram_gb > 0.0)
    plan.pool_gib = std::max(
        1.0,
        (std::min(limits.host_ram_gb, model.expert_gb + limits.process_gb) - limits.process_gb) /
            1.073741824);
  for (const Gpu &g : machine.gpus)
    if (g.usable && g.device != best->device && g.vram_gb > 2.0 * kExpertGpuReserveGb)
      plan.other_caches.emplace_back(g.device, g.vram_gb - kSecondGpuReserveGb);
  plan.ok = true;
  return plan;
}

// The routed experts of an MTP draft: on the CPU every draft step takes longer, but the VRAM they
// leave holds more of the model's own experts. Which is better depends on the CPU, the PCIe link
// and how evenly the model uses its experts.
struct DraftExperts {
  double total_gb = 0.0;  // all of them
  int per_step = 0;       // used by one draft step
  double cpu_ms = 0.0;    // one of them on the CPU, measured; 0 = no CPU kernel for the format
};
struct DraftChoice {
  bool on_cpu = false;
  double cost_ms = 0.0, gain_ms = 0.0;  // per token, of running them on the CPU
};
inline constexpr double kDraftSplitMs =
    0.5;  // handing a draft step from the GPU to the CPU and back

// `more_hits`: the share of the model's routed experts that the freed VRAM finds on the GPU in
// addition. A draft step yields about one token. A missed expert is computed on the CPU or copied
// to the GPU, both at the same time.
inline DraftChoice draft_experts_on_cpu(const DraftExperts &draft, const Model &model,
                                        double cpu_gbps, double copy_gbps, double more_hits) {
  DraftChoice c;
  if (draft.cpu_ms <= 0.0 || draft.total_gb <= 0.0) return c;
  const double rate = std::max(0.0, cpu_gbps) + std::max(0.0, copy_gbps);
  c.cost_ms = draft.per_step * draft.cpu_ms + kDraftSplitMs;
  c.gain_ms = rate > 0.0 ? more_hits * model.experts_per_token * model.expert_mb / rate : 0.0;
  c.on_cpu = c.gain_ms > c.cost_ms;
  return c;
}

// The share of all routes that the `slots` most used experts take. `counts`: uses per expert, in
// any order.
inline double hit_share(std::vector<double> counts, double slots) {
  std::sort(counts.begin(), counts.end(), std::greater<>());
  double all = 0.0, held = 0.0;
  for (size_t i = 0; i < counts.size(); ++i) {
    all += counts[i];
    if ((double)i < slots) held += counts[i];
  }
  return all > 0.0 ? held / all : 0.0;
}

// Fills `config` for this model and machine before its keys are read, so every key the user writes
// still wins. `gpus` limits the GPUs (empty = all). Returns false when the model family has no
// automatic setup yet; the config is then unchanged.
bool apply_defaults(EngineConfig &config, const std::string &model_path,
                    const std::vector<int> &gpus);
// The part that depends on the RAM limit and the context, once those are known.
void finish(EngineConfig &config);
// Turns speculative decoding on for `spec_draft_model` with the method the draft file is made for,
// unless spec_type says otherwise.
void choose_draft(EngineConfig &config);
// What the model family and the thread count decide in every setup, automatic or not. Call it last.
void settle(EngineConfig &config);

}  // namespace zeromoe::autosetup
