#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace zeromoe::mlx {

struct QuantSpec {
  int group_size = 64;
  int bits = 4;
  std::string mode = "affine";

  bool operator==(const QuantSpec &other) const {
    return group_size == other.group_size && bits == other.bits &&
           mode == other.mode;
  }
};

struct MlxLoopConfig {
  int core_start = 0;
  int core_end = 0;
  int num_passes = 0;
  int gate_rank = 0;
  bool varying = false;
};

struct MlxTextConfig {
  int hidden_size = 2304;
  int num_hidden_layers = 24;
  int vocab_size = 201024;
  int unpadded_vocab_size = 200058;
  int num_attention_heads = 24;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int swa_num_attention_heads = 24;
  int swa_num_key_value_heads = 8;
  int swa_head_dim = 128;
  int sliding_window_size = 1024;
  int d_rel = 16;
  int rel_extent = 1024;
  int sconv_kernel_size = 4;
  int n_layers_per_attn_res_block = 6;
  int n_routed_experts = 128;
  int num_experts_per_tok = 8;
  int intermediate_size = 1152;
  int log_scaling_n_floor = 8192;
  float log_scaling_alpha = 0.1f;
  float rms_norm_eps = 1e-6f;
  float qk_l2_clip_threshold = 22.627416997969522f;
  float rel_l2_clip_threshold = 8.0f;
  float mlp_gate_softcap = 4.0f;
  float mlp_up_softcap = 25.0f;
  float route_scale = 8.0f;
  float final_logit_softcapping = 30.0f;
  bool use_value_norm_no_gamma = true;
  bool attn_res_normalize_values = true;
  std::vector<int> local_layer_ids;
  MlxLoopConfig loop;

  bool is_sliding(int layer) const;
  int loop_visits() const;
};

struct MlxConfig {
  std::string model_dir;
  std::string model_type;
  MlxTextConfig text;
  std::unordered_map<std::string, QuantSpec> quant;
  int eos_token_id = 200006;
  int image_token_id = 200054;
  bool has_vision = false;
  bool has_mtp = false;
  bool load(const std::string &dir, std::string &error);
  QuantSpec quant_for(const std::string &tensor_name) const;
};

} // namespace zeromoe::mlx
