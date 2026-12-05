#pragma once

#include "mlx_config.hpp"
#include "mlx_ops.hpp"
#include "mlx_tokenizer.hpp"
#include "mlx_weights.hpp"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace zeromoe::mlx {

struct MlxSessionOptions {
  int context_size = 2048;
  // 0 selects a cache sized from the live MLX device budget.
  size_t expert_cache_bytes = 0;
  int preload_experts_per_layer = 0;
  std::string expert_store;
  // Usage file in the project's "layer expert count" format. When set, the
  // top experts are preloaded into the unified-memory expert cache at load.
  std::string usage_file;
  // Tier 2 prewarm, as a fraction of the cache. Mirrors
  // pin_vram_lru_fraction; these entries stay evictable.
  double usage_preload_fraction = 0.0;
  // LFRU: one cache hit is worth this many accesses of recency. 64 is the
  // project default; long mixed sessions can use a larger value.
  uint64_t expert_evict_freq_bonus = 64;
  // CUDA-compatible VRAM residency policy. Tier 1 pins the usage-ranked hot
  // set; pinned entries are excluded from LFRU eviction.
  int pinned_experts = 1024;
  int pin_topk_per_layer = 0;
  std::string pin_strategy = "per_layer_topk";
  int pin_global_floor_per_layer = 1;
  int pin_threshold = 8;
  bool expert_repin = false;
  int expert_repin_swaps = 4;
  int expert_repin_min_hits = 2;
  // Overlap the next layers' predicted expert reads (previous decode token's
  // routes) with GPU work. Window = visits to stay ahead by.
  bool expert_prefetch = true;
  int expert_prefetch_window = 4;
  int flash_prefill_min_tokens = 128;
  // Fraction of the device's recommended working set the runtime may plan
  // for.  The rest is left to macOS and the page cache.
  float memory_fraction = 0.92f;
  bool verbose = true;
};

struct MlxMemoryPlan {
  size_t device_total = 0;
  size_t recommended_working_set = 0;
  size_t budget = 0;
  size_t dense_bytes = 0;
  size_t state_bytes = 0;
  size_t workspace_bytes = 0;
  size_t expert_cache_bytes = 0;
  int preload_experts_per_layer = 0;
  std::string expert_store;
  size_t expert_bytes_on_disk = 0;
};

struct MlxSamplingOptions {
  float temperature = 0.0f;
  float top_p = 1.0f;
  uint64_t seed = 0;
};

class MlxInkling2 {
public:
  MlxInkling2();
  ~MlxInkling2();
  MlxInkling2(const MlxInkling2 &) = delete;
  MlxInkling2 &operator=(const MlxInkling2 &) = delete;

  bool load(const std::string &model_dir, const MlxSessionOptions &options,
            std::string &error);

  // Runs one contiguous batch.  `tokens` must continue at position().
  bool forward(const std::vector<int> &tokens, std::vector<float> &logits,
               std::string &error);
  void reset();

  int sample(const std::vector<float> &logits,
             const MlxSamplingOptions &options) const;

  // Writes the accumulated per-(layer, expert) route histogram in the shared
  // "layer expert count" format (RouteUsage::dump in core/route_usage.hpp).
  bool dump_usage(const std::string &path, std::string &error) const;
  // Preloads the highest-count experts from a usage file until the expert
  // cache reaches `fraction` of its capacity.
  bool preload_usage(const std::string &path, double fraction,
                     std::string &error);

  int position() const { return position_; }
  const MlxConfig &config() const { return config_; }
  const MlxTokenizer &tokenizer() const { return tokenizer_; }
  const MlxMemoryPlan &plan() const { return plan_; }

  struct Stats {
    uint64_t expert_hits = 0;
    uint64_t expert_misses = 0;
    uint64_t expert_evictions = 0;
    size_t resident_expert_bytes = 0;
    size_t resident_experts = 0;
    size_t pinned_experts = 0;
    uint64_t pin_evictions = 0;
    uint64_t prefetch_added = 0;
    uint64_t prefetch_used = 0;
    uint64_t prefetch_dropped = 0;
    uint64_t prefetch_jobs = 0;
    double prefetch_seconds = 0.0;
    double expert_load_seconds = 0.0;
    double expert_raw_seconds = 0.0;
    double expert_copy_seconds = 0.0;
    double route_wait_seconds = 0.0;
    double host_dispatch_seconds = 0.0;
  };
  Stats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  MlxConfig config_;
  MlxTokenizer tokenizer_;
  MlxMemoryPlan plan_;
  int position_ = 0;
};

} // namespace zeromoe::mlx
