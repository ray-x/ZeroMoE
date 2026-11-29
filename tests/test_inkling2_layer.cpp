#include "inkling2_layer.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
  ggml_context *ctx = ggml_init({8 << 20, nullptr, true});
  ggml_backend_t cpu = ggml_backend_cpu_init();
  if (!ctx || !cpu) throw std::runtime_error("ggml initialization failed");
  ggml_backend_cpu_set_n_threads(cpu, 1);
  auto *graph = ggml_new_graph(ctx);
  auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1);
  auto *history = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 8, 1);
  auto *matrix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
  auto *rel_matrix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1);
  auto *qclip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1);
  auto *relclip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
  auto *weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
  auto *norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
  auto *res_query = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
  inkling2::LayerWeights w;
  w.q = w.k = w.v = w.output = w.gate = matrix;
  w.q_clip = qclip; w.relative = w.sink = rel_matrix; w.relative_clip = relclip;
  w.k_conv = w.v_conv = w.attn_conv = w.ffn_conv = weight;
  w.attn_norm = w.ffn_norm = norm; w.ffn_res_query = res_query;
  inkling2::LayerConfig config;
  config.physical = 0; config.heads = config.kv_heads = 1; config.head_dim = 2;
  config.res_block_size = 1; config.hidden = 2; config.tokens = 1;
  config.sliding = true; config.eps = 1e-6f; config.qk_clip = config.relative_clip = 4;
  std::vector<int64_t> stores;
  std::vector<std::string> traces;
  inkling2::LayerHooks hooks;
  hooks.store_conv = [&](ggml_tensor *last, int64_t offset) {
    stores.push_back(offset);
    auto *dst = ggml_view_3d(ctx, history, 1, last->ne[1], 1,
                             history->nb[1], history->nb[2], offset * history->nb[1]);
    ggml_build_forward_expand(graph, ggml_cpy(ctx, last, dst));
  };
  hooks.attention = [&](ggml_tensor *q, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *) {
    return ggml_scale(ctx, ggml_reshape_2d(ctx, q, 2, 1), 0);
  };
  hooks.moe = [](ggml_tensor *x) { return x; };
  hooks.trace = [&](const char *name, ggml_tensor *) { traces.emplace_back(name); };
  std::vector<ggml_tensor *> blocks;
  auto *out = inkling2::layer(ctx, input, blocks, nullptr, history, nullptr, config, w, hooks);
  ggml_build_forward_expand(graph, out);
  auto *attn_query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 3);
  auto *messages = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 4, 1);
  auto *ctrl_down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1);
  auto *ctrl_up = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 2);
  auto *tau = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, 1);
  auto full_w = w;
  full_w.attn_res_query = attn_query;
  full_w.q_norm = full_w.k_norm = full_w.v_norm = norm;
  full_w.k_conv_proj = full_w.v_conv_proj = matrix;
  for (int i = 0; i < 4; ++i) {
    full_w.control.down[i] = ctrl_down;
    full_w.control.gain[i] = full_w.control.forget[i] = ctrl_up;
  }
  auto full_config = config;
  full_config.physical = 1; full_config.res_block_size = 2; full_config.sliding = false;
  std::vector<ggml_tensor *> full_blocks{input};
  auto *full_out = inkling2::layer(ctx, input, full_blocks, messages, history, tau,
                                    full_config, full_w, hooks);
  ggml_build_forward_expand(graph, full_out);
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
  if (!buffer) throw std::runtime_error("ggml allocation failed");
  ggml_backend_buffer_clear(buffer, 0);
  const float in[] = {1, 2}, ones[] = {1, 1};
  const float one = 1;
  ggml_backend_tensor_set(input, in, 0, sizeof(in));
  ggml_backend_tensor_set(norm, ones, 0, sizeof(ones));
  ggml_backend_tensor_set(tau, &one, 0, sizeof(one));
  if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("layer graph compute failed");
  float result[2];
  float full_result[2];
  ggml_backend_tensor_get(out, result, 0, sizeof(result));
  ggml_backend_tensor_get(full_out, full_result, 0, sizeof(full_result));
  const float first_norm = 1.0f / std::sqrt(2.5f + 1e-6f);
  const float mixed_norm = std::sqrt(0.25f * first_norm * first_norm * 2.5f + 1e-6f);
  for (int i = 0; i < 2; ++i) {
    const float expected = in[i] * first_norm * 0.5f / mixed_norm / std::sqrt(3.0f);
    if (std::abs(result[i] - expected) > 1e-5f)
      throw std::runtime_error("layer residual or normalized MoE input mismatch");
    const float full_norm = std::sqrt(first_norm * first_norm * 2.5f + 1e-6f);
    const float expected_full = in[i] + in[i] * first_norm / full_norm / std::sqrt(3.0f);
    if (std::abs(full_result[i] - expected_full) > 1e-5f)
      throw std::runtime_error("full attention loop control or residual mismatch");
  }
  if (stores != std::vector<int64_t>{0, 2, 4, 6, 0, 2, 4, 6} || blocks.size() != 1 ||
      full_blocks.size() != 1 || traces.size() != 34)
    throw std::runtime_error("layer state or trace sequence mismatch");
  ggml_backend_buffer_free(buffer);
  ggml_backend_free(cpu);
  ggml_free(ctx);
  std::puts("PASS: Inkling layer boundaries and convolution state writes");
}
