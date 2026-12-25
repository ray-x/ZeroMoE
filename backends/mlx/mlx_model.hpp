#pragma once

#include "mlx_tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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
  // LFRU: one cache hit is worth this many accesses of recency. Unset uses the
  // family's default (Inkling 2: 64, MiniCPM5: 4).
  std::optional<uint64_t> expert_evict_freq_bonus;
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
  // Total memory plan in bytes; 0 uses memory_fraction. MiniCPM5 only: a model
  // that does not fit keeps part of its experts and reads the rest on demand.
  size_t memory_bytes = 0;
  int prefill_chunk = 256;
  // Start the next greedy token on the GPU before the caller asks for it.
  // MiniCPM5 only, and only while every expert is resident.
  bool lookahead = false;
  // DSpark draft for speculative decoding (MiniCPM5): a .gguf file or a
  // directory with config.json and model.safetensors. Empty: none.
  std::string draft_path;
  bool verbose = true;
  // Directory for per-forward boundary tensors (parity checks); MiniCPM5 only.
  std::string trace_dir;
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

// Fills the device figures and the budget: what the options ask for, otherwise
// a share of what the device recommends and other programs leave available.
// `available` is 0 when unknown; the budget is 0 on MLX's CPU build.
MlxMemoryPlan memory_budget(const MlxSessionOptions &options, size_t &available);

struct MlxSamplingOptions {
  float temperature = 0.0f;
  float top_p = 1.0f;
  uint64_t seed = 0;
};

struct MlxPromptOptions {
  bool chat = false;
  // Inkling 2 only.
  float reasoning_effort = 0.9f;
  // MiniCPM5 only.
  std::string system;
  bool thinking = true;
};

// One loaded model family behind the zeromoe_mlx entry point.
class MlxModel {
public:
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

  struct DraftStats {
    uint64_t steps = 0;    // target passes
    uint64_t rounds = 0;   // passes the draft ran for
    uint64_t verified = 0; // draft tokens the target checked
    uint64_t accepted = 0;
    double draft_seconds = 0.0, verify_seconds = 0.0;
  };

  virtual ~MlxModel() = default;
  virtual bool load(const std::string &model_dir,
                    const MlxSessionOptions &options, std::string &error) = 0;
  // Runs one contiguous batch and returns the last token's logits.
  virtual bool forward(const std::vector<int> &tokens,
                       std::vector<float> &logits, std::string &error) = 0;
  // Processes `token`, the last one produced, and appends at least one new
  // token. Speculative decoding may append several; each is what sample() would
  // have picked from the target's own logits.
  virtual bool step(int token, const MlxSamplingOptions &sampling,
                    std::vector<int> &next, std::string &error) {
    std::vector<float> logits;
    if (!forward({token}, logits, error))
      return false;
    next.push_back(sample(logits, sampling));
    return true;
  }
  virtual DraftStats draft_stats() const { return {}; }
  // Largest batch to pass to forward(), given the requested prefill chunk.
  virtual int prefill_batch(int requested) const { return requested; }
  virtual void reset() = 0;
  virtual const MlxTokenizer &tokenizer() const = 0;
  virtual std::vector<int> prompt_tokens(const std::string &text,
                                         const MlxPromptOptions &options) const = 0;
  virtual bool is_eos(int id) const = 0;
  virtual Stats stats() const { return {}; }
  virtual bool dump_usage(const std::string &, std::string &error) const {
    error = "this model records no expert usage";
    return false;
  }

  int sample(const std::vector<float> &logits,
             const MlxSamplingOptions &options);

private:
  std::optional<std::mt19937_64> rng_;
};

// Selects the family from config.json's model_type; null with `error` set when
// the directory is unreadable or the type is not supported.
std::unique_ptr<MlxModel> create_mlx_model(const std::string &model_dir,
                                           std::string &error);

} // namespace zeromoe::mlx
