#include "mlx_config.hpp"
#include "mlx_weights.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {
const char *model_dir() {
  const char *env = std::getenv("ZEROMOE_MLX_MODEL");
  return env ? env : "/Users/rayxu/.lmstudio/models/mlx-community/Inkling-2-Mini-oQ4e-mtp";
}
} // namespace

int main() {
  const std::string dir = model_dir();
  std::cerr << "step config\n";
  zeromoe::mlx::MlxConfig config;
  std::string error;
  if (!config.load(dir, error)) {
    std::cerr << "SKIP: cannot load config: " << error << "\n";
    return 0;
  }
  if (config.model_type != "inkling2_loop") {
    std::cerr << "FAIL: unexpected model_type " << config.model_type << "\n";
    return 1;
  }
  if (config.text.hidden_size != 2304 ||
      config.text.num_hidden_layers != 24 ||
      config.text.n_routed_experts != 128 ||
      config.text.num_experts_per_tok != 8 ||
      config.text.loop.core_start != 6 ||
      config.text.loop.core_end != 18 ||
      config.text.loop.num_passes != 3) {
    std::cerr << "FAIL: unexpected Inkling 2 Mini geometry\n";
    return 1;
  }
  const auto w13 = config.quant_for(
      "model.layers.0.mlp.experts.w13.weight");
  if (w13.mode != "nvfp4" || w13.group_size != 16 || w13.bits != 4) {
    std::cerr << "FAIL: w13 should be nvfp4/g16/b4\n";
    return 1;
  }
  const auto o = config.quant_for("model.layers.0.attn.o_proj.weight");
  if (o.mode != "affine" || o.group_size != 64 || o.bits != 8) {
    std::cerr << "FAIL: o_proj should be affine/g64/b8\n";
    return 1;
  }

  std::cerr << "step store\n";
  zeromoe::mlx::MlxTensorStore store;
  if (!store.open(dir, error)) {
    std::cerr << "FAIL: " << error << "\n";
    return 1;
  }
  const auto *norm = store.find("model.embed_norm.weight");
  if (!norm || norm->shape.size() != 1 || norm->shape[0] != 2304 ||
      norm->dtype != "BF16") {
    std::cerr << "FAIL: embed_norm metadata\n";
    return 1;
  }
  std::cerr << "step load norm\n";
  auto array = store.load("model.embed_norm.weight");
  std::cerr << "loaded norm\n";
  if (array.shape(0) != 2304 || array.nbytes() != 4608) {
    std::cerr << "FAIL: embed_norm load\n";
    return 1;
  }
  std::cerr << "step expert scale\n";
  auto expert_scale =
      store.load_rows("model.layers.0.mlp.experts.w13.global_scale", 0, 1);
  if (expert_scale.size() != 1 || expert_scale.dtype() != mx::float32) {
    std::cerr << "FAIL: expert scale row load\n";
    return 1;
  }
  std::cout << "PASS: MLX config and safetensors index\n";
  return 0;
}
