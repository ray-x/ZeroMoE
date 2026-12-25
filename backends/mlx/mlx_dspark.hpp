#pragma once

#include "mlx_ops.hpp"

#include <string>
#include <vector>

namespace zeromoe::mlx {

// DSpark draft for a dense Qwen3-style backbone (config "Qwen3DSparkModel", or
// GGUF architecture "dflash"). Reads hidden states of a few target layers as
// attention context and proposes a block of tokens in one pass; a Markov head
// ties each proposal to the one before and a confidence head rates it.
// Embedding and output head belong to the target.
class MlxDSpark {
public:
  // A directory with config.json and model.safetensors, or a .gguf file.
  void load(const std::string &path, int context, int hidden, int vocab,
            int target_layers); // throws std::runtime_error
  // Bytes load() will keep, known before the target is loaded.
  static size_t planned_bytes(const std::string &path);

  int block() const { return block_; }
  // Target layers (0-based) whose output feeds the draft.
  const std::vector<int> &taps() const { return taps_; }

  void reset();
  // Taps of the tokens at `at`, `at` + 1, ...: [1, n, taps * hidden].
  void inject(const mx::array &taps, int at);
  struct Proposal {
    mx::array tokens = empty_array();     // [block], uint32
    mx::array confidence = empty_array(); // [block], acceptance probability
  };
  // Block after `anchor`, the token at position `at` that the target has not
  // processed yet. Everything before it must have been injected. Lazy.
  Proposal propose(int anchor, int at, const MlxQuantizedWeight &embedding,
                   const MlxQuantizedWeight &head) const;
  std::vector<mx::array> state() const;

private:
  struct Layer {
    mx::array attn_norm = empty_array(), ffn_norm = empty_array();
    mx::array q_norm = empty_array(), k_norm = empty_array();
    MlxQuantizedWeight q, k, v, o, gate, up, down;
    mx::array keys = empty_array(), values = empty_array();
  };
  mx::array heads(const mx::array &x, int count) const;
  mx::array rope(const mx::array &x, int at) const;

  int hidden_ = 0, heads_ = 0, kv_heads_ = 0, head_dim_ = 0, block_ = 0;
  int context_ = 0, mask_ = 0;
  float eps_ = 0, theta_ = 0;
  std::vector<int> taps_;
  std::vector<Layer> layers_;
  MlxQuantizedWeight fuse_, markov_in_, markov_out_;
  mx::array fuse_norm_ = empty_array(), norm_ = empty_array();
  mx::array confidence_ = empty_array(), confidence_bias_ = empty_array();
};

} // namespace zeromoe::mlx
