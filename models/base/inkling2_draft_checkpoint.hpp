#pragma once

#include "safetensors_adapter.hpp"

#include <array>
#include <initializer_list>
#include <stdexcept>

namespace inkling2 {

// Inkling 2 Small's standalone DSpark checkpoint. Layer 48 is the
// target's final normalized output, not an input to a transformer layer.
struct SmallDraftCheckpoint {
  static constexpr int hidden = 4608;
  static constexpr int intermediate = 18432;
  static constexpr int layers = 5;
  static constexpr int block_size = 8;
  static constexpr int markov_rank = 256;
  static constexpr std::array target_layers{5, 11, 17, 23, 29, 35, 41, 48};

  static SafetensorsModelInfo load(const std::string &path) {
    SafetensorsModelInfo model;
    if (!SafetensorsAdapter::parse_file(path, model))
      throw std::runtime_error("cannot read Inkling Small draft checkpoint: " + path);
    const auto require = [&](const std::string &name, std::initializer_list<int64_t> shape) {
      const auto it = model.tensors.find(name);
      size_t bytes = 2;
      for (const auto dim : shape) bytes *= dim;
      if (it == model.tensors.end() || it->second.dtype != "BF16" ||
          it->second.shape != std::vector<int64_t>(shape) ||
          it->second.length != bytes)
        throw std::runtime_error("invalid Inkling Small draft tensor: " + name);
    };
    require("fuse_weight", {layers + 1, target_layers.size()});
    require("mask_embed", {hidden});
    require("norm.weight", {hidden});
    for (int layer = 0; layer < layers; ++layer) {
      const auto prefix = "layers." + std::to_string(layer) + ".";
      for (const auto *name : {"dflare_norm", "input_layernorm", "post_attention_layernorm"})
        require(prefix + name + ".weight", {hidden});
      for (const auto *name : {"q_norm", "k_norm", "k_norm_ctx"})
        require(prefix + "self_attn." + name + ".weight", {128});
      require(prefix + "self_attn.q_proj.weight", {6144, hidden});
      require(prefix + "self_attn.o_proj.weight", {hidden, 6144});
      for (const auto *name : {"k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"})
        require(prefix + "self_attn." + name + ".weight", {1024, hidden});
      require(prefix + "mlp.gate_proj.weight", {intermediate, hidden});
      require(prefix + "mlp.up_proj.weight", {intermediate, hidden});
      require(prefix + "mlp.down_proj.weight", {hidden, intermediate});
    }
    require("markov_head.dflare_norm.weight", {hidden});
    require("markov_head.hidden_out.weight", {hidden, markov_rank});
    require("markov_head.hidden_out.bias", {hidden});
    require("markov_head.markov_w1.weight", {201024, markov_rank});
    require("markov_head.rnn_proj.weight", {3 * markov_rank, 2 * hidden + 2 * markov_rank});
    require("markov_head.rnn_proj.bias", {3 * markov_rank});
    if (model.tensors.size() != 84)
      throw std::runtime_error("unexpected tensors in Inkling Small draft checkpoint");
    return model;
  }
};

} // namespace inkling2
