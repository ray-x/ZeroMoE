#include "mlx_config.hpp"

#include "mlx_json.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace zeromoe::mlx {
namespace {

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return {};
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

int first_int(const json::Value *v, int fallback) {
  if (!v)
    return fallback;
  if (v->type == json::Type::Array && !v->array_value.empty())
    return json::int_or(&v->array_value.front(), fallback);
  return json::int_or(v, fallback);
}

} // namespace

bool MlxTextConfig::is_sliding(int layer) const {
  if (layer < 0)
    return false;
  if (!local_layer_ids.empty()) {
    return std::find(local_layer_ids.begin(), local_layer_ids.end(), layer) !=
           local_layer_ids.end();
  }
  return (layer + 1) % 6 != 0;
}

int MlxTextConfig::loop_visits() const {
  if (loop.num_passes <= 0 || loop.core_end <= loop.core_start)
    return num_hidden_layers;
  return num_hidden_layers +
         (loop.num_passes - 1) * (loop.core_end - loop.core_start);
}

bool MlxConfig::load(const std::string &dir, std::string &error) {
  model_dir = dir;
  const std::string path =
      dir + (dir.empty() || dir.back() == '/' ? "" : "/") + "config.json";
  const std::string config_text = read_file(path);
  if (config_text.empty()) {
    error = "cannot read config.json";
    return false;
  }
  json::Value root;
  try {
    root = json::Parser(config_text).parse();
  } catch (const std::exception &e) {
    error = std::string("config.json: ") + e.what();
    return false;
  }
  if (!root.is_object()) {
    error = "config.json root is not an object";
    return false;
  }
  model_type = root.find("model_type") &&
                       root.find("model_type")->type == json::Type::String
                   ? root.find("model_type")->string_value
                   : std::string{};
  if (model_type != "inkling2_loop" &&
      model_type != "inkling2_loop_text" && model_type != "inkling2") {
    error = "unsupported MLX model_type '" + model_type + "'";
    return false;
  }

  const json::Value *text_config = root.find("text_config");
  if (!text_config || !text_config->is_object())
    text_config = &root;
  const json::Value *t = text_config;
  auto geti = [&](const char *name, int fallback) {
    return json::int_or(t->find(name), fallback);
  };
  auto getf = [&](const char *name, float fallback) {
    return json::float_or(t->find(name), fallback);
  };
  auto getb = [&](const char *name, bool fallback) {
    return json::bool_or(t->find(name), fallback);
  };

  text.hidden_size = geti("hidden_size", text.hidden_size);
  text.num_hidden_layers = geti("num_hidden_layers", text.num_hidden_layers);
  text.vocab_size = geti("vocab_size", text.vocab_size);
  text.unpadded_vocab_size =
      geti("unpadded_vocab_size", text.unpadded_vocab_size);
  text.num_attention_heads =
      geti("num_attention_heads", text.num_attention_heads);
  text.num_key_value_heads =
      geti("num_key_value_heads", text.num_key_value_heads);
  text.head_dim = geti("head_dim", text.head_dim);
  text.swa_num_attention_heads =
      geti("swa_num_attention_heads", text.num_attention_heads);
  text.swa_num_key_value_heads =
      geti("swa_num_key_value_heads", text.num_key_value_heads);
  text.swa_head_dim = geti("swa_head_dim", text.head_dim);
  text.sliding_window_size =
      geti("sliding_window_size", text.sliding_window_size);
  text.d_rel = geti("d_rel", text.d_rel);
  text.rel_extent = geti("rel_extent", text.rel_extent);
  text.sconv_kernel_size =
      geti("sconv_kernel_size", text.sconv_kernel_size);
  text.n_layers_per_attn_res_block =
      geti("n_layers_per_attn_res_block", text.n_layers_per_attn_res_block);
  text.n_routed_experts = geti("n_routed_experts", text.n_routed_experts);
  text.num_experts_per_tok =
      geti("num_experts_per_tok", text.num_experts_per_tok);
  text.intermediate_size = geti("intermediate_size", text.intermediate_size);
  text.log_scaling_n_floor =
      geti("log_scaling_n_floor", text.log_scaling_n_floor);
  text.log_scaling_alpha = getf("log_scaling_alpha", text.log_scaling_alpha);
  text.rms_norm_eps = getf("rms_norm_eps", text.rms_norm_eps);
  text.qk_l2_clip_threshold =
      getf("qk_l2_clip_threshold", text.qk_l2_clip_threshold);
  text.rel_l2_clip_threshold =
      getf("rel_l2_clip_threshold", text.rel_l2_clip_threshold);
  text.mlp_gate_softcap = getf("mlp_gate_softcap", text.mlp_gate_softcap);
  text.mlp_up_softcap = getf("mlp_up_softcap", text.mlp_up_softcap);
  text.route_scale = getf("route_scale", text.route_scale);
  text.final_logit_softcapping =
      getf("final_logit_softcapping", text.final_logit_softcapping);
  text.use_value_norm_no_gamma =
      getb("use_value_norm_no_gamma", text.use_value_norm_no_gamma);
  text.attn_res_normalize_values =
      getb("attn_res_normalize_values", text.attn_res_normalize_values);

  const auto local = json::int_array(t->find("local_layer_ids"));
  text.local_layer_ids.clear();
  for (const int64_t v : local)
    text.local_layer_ids.push_back(static_cast<int>(v));

  const json::Value *loop = t->find("loop_config");
  if (loop && loop->is_object()) {
    text.loop.core_start = json::int_or(loop->find("core_start"), 0);
    text.loop.core_end = json::int_or(loop->find("core_end"), 0);
    text.loop.num_passes = json::int_or(loop->find("num_passes"), 0);
    text.loop.gate_rank = json::int_or(loop->find("gate_rank"), 0);
    text.loop.varying = json::bool_or(loop->find("is_varloop"), false);
  }

  eos_token_id = first_int(root.find("eos_token_id"), eos_token_id);
  image_token_id = json::int_or(root.find("image_token_id"), image_token_id);
  has_vision = root.find("vision_config") != nullptr;
  has_mtp = root.find("mtp_config") != nullptr;

  const json::Value *q = root.find("quantization_config");
  if (!q || !q->is_object())
    q = root.find("quantization");
  QuantSpec base;
  if (q && q->is_object()) {
    base.bits = json::int_or(q->find("bits"), base.bits);
    base.group_size = json::int_or(q->find("group_size"), base.group_size);
    const json::Value *mode = q->find("mode");
    if (mode && mode->type == json::Type::String)
      base.mode = mode->string_value;
    for (const auto &kv : q->object_value) {
      if (!kv.second.is_object())
        continue;
      QuantSpec spec = base;
      spec.bits = json::int_or(kv.second.find("bits"), spec.bits);
      spec.group_size =
          json::int_or(kv.second.find("group_size"), spec.group_size);
      const json::Value *m = kv.second.find("mode");
      if (m && m->type == json::Type::String)
        spec.mode = m->string_value;
      quant[kv.first] = spec;
    }
  }
  return true;
}

QuantSpec MlxConfig::quant_for(const std::string &tensor_name) const {
  std::string key = tensor_name;
  auto strip = [&](const char *suffix) {
    const std::string s(suffix);
    if (key.size() >= s.size() &&
        key.compare(key.size() - s.size(), s.size(), s) == 0)
      key.resize(key.size() - s.size());
  };
  strip(".weight");
  strip(".scales");
  strip(".biases");
  auto it = quant.find(key);
  if (it != quant.end())
    return it->second;
  return QuantSpec{};
}

} // namespace zeromoe::mlx
