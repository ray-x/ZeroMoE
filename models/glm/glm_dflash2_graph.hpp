#pragma once

#include "block_speculation.hpp"
#include "safetensors_adapter.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

class StreamingEngine;

namespace glm_dflash2 {

// Everything the DFlash2 graph needs. Checkpoint geometry (layer count, head
// counts, FFN width, convolution groups, selector rank, feature fan-in) is read
// from the tensors; the remaining fields come from the checkpoint's config.json
// when one is supplied and otherwise from the documented DFlash defaults below,
// which are listed in `assumed` so a run never silently depends on a guess.
struct Config {
  int hidden = 0, n_layers = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, ffn = 0;
  int conv_kernel = 2, conv_group = 0, selector_rank = 0, selector_top_k = 16;
  int vocab = 0;
  int block_size = 8;
  int mask_token_id = -1;
  std::vector<int> target_layers;  // ascending: trunk layers whose outputs feed `fc`
  float eps = 1e-5f, rope_theta = 1.0e4f;
  bool rope_neox = true;
  std::vector<std::string> assumed;  // fields that did not come from the checkpoint or its config
};

// Fills `out` from the safetensors tensors and the optional config. `trunk_layers`
// and `trunk_vocab` come from the target and are validated against the checkpoint.
bool resolve_config(const SafetensorsModelInfo &model, const Dflash2ConfigJson &json,
                    int trunk_layers, int trunk_vocab, Config &out, std::string &error);

struct Options {
  int device = 0;
  int capacity = 0;  // largest position the draft may see (exclusive)
  size_t device_budget = 0;
};

struct Memory {
  size_t weights = 0, state = 0, device_workspace = 0, host_workspace = 0;
  double setup_ms = 0.0;
};

// Embedding lookup of the target's token_embd (hidden floats).
using EmbedFn = std::function<bool(int token, float *out)>;

class Runtime final : public zeromoe::graph::BlockDraft {
 public:
  // `owner` supplies the target's resident output.weight (LM head); it is only
  // borrowed. The checkpoint is read from `path` (a .safetensors file).
  static std::unique_ptr<Runtime> create(std::shared_ptr<StreamingEngine> owner,
                                         const std::string &path, const Config &config,
                                         const Options &options, EmbedFn embed,
                                         std::string &error);
  ~Runtime() override;
  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;

  bool inject(int first, int n, std::span<const float> features, std::string &error) override;
  int injected() const override { return injected_; }
  bool propose(int anchor, int position, int k, std::vector<int> &tokens,
               std::string &error) override;
  bool reset(std::string &error);
  const Memory &memory() const { return memory_; }
  const Config &config() const { return config_; }
  // Block-pass tensors of the last propose(), for numerical tests.
  bool read_hidden(std::span<float> out) const;

  struct Impl;

 private:
  Runtime() = default;
  std::unique_ptr<Impl> impl_;
  Config config_;
  Memory memory_;
  int injected_ = 0;
};

}  // namespace glm_dflash2
