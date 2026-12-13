#include "inkling2_attention.hpp"
#include "inkling2_mask.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
  ggml_context *ctx = ggml_init({8 << 20, nullptr, true});
  ggml_backend_t cpu = ggml_backend_cpu_init();
  if (!ctx || !cpu) throw std::runtime_error("ggml initialization failed");
  ggml_backend_cpu_set_n_threads(cpu, 1);
  ggml_cgraph *graph = ggml_new_graph(ctx);
  auto *q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 2);
  auto *k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 1, 2);
  auto *v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 1, 2);
  auto *relative = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 2, 2);
  auto *sinks = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
  auto *table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 4);
  auto *distances = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 2);
  auto *mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 2, 1, 1);
  auto *kc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, 4);
  auto *vc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, 4);
  auto *indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
  auto *out = inkling2::attention(ctx, graph, q, k, v, relative, sinks, table,
                                   nullptr, distances, mask, kc, vc, indices, 2, 1, 4, 4, 2);
  ggml_build_forward_expand(graph, out);
  ggml_cgraph *decode_graph = ggml_new_graph(ctx);
  auto *dq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 1);
  auto *dk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 1, 1);
  auto *dv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 1, 1);
  auto *dr = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 2, 1);
  auto *ds = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1);
  auto *dp = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 1);
  auto *dm = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 1, 1, 1);
  auto *di = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
  auto *decode = inkling2::attention(ctx, decode_graph, dq, dk, dv, dr, ds, table,
                                      nullptr, dp, dm, kc, vc, di, 2, 1, 4, 4, 1);
  ggml_build_forward_expand(decode_graph, decode);
  ggml_cgraph *active_graph = ggml_new_graph(ctx);
  auto *ak = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 2);
  auto *av = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 2);
  auto *ak_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, 16);
  auto *av_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, 16);
  auto *active_indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
  auto *active_out = inkling2::attention(ctx, active_graph, q, ak, av, relative, sinks,
      table, nullptr, distances, mask, ak_cache, av_cache, active_indices, 2, 2, 4, 8, 2, nullptr, 4);
  ggml_build_forward_expand(active_graph, active_out);
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
  if (!buffer) throw std::runtime_error("ggml allocation failed");
  ggml_backend_buffer_clear(buffer, 0);
  const float values[] = {1, 2, 0, 0, 3, 4, 0, 0};
  const int index[] = {0, 1};
  const int positions[] = {0, 4, 4, 4, 1, 0, 4, 4};
  const float inf = -std::numeric_limits<float>::infinity();
  const float causal[] = {0, inf, inf, inf, 0, 0, inf, inf};
  ggml_backend_tensor_set(v, values, 0, sizeof(values));
  ggml_backend_tensor_set(indices, index, 0, sizeof(index));
  ggml_backend_tensor_set(distances, positions, 0, sizeof(positions));
  ggml_backend_tensor_set(mask, causal, 0, sizeof(causal));
  if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("attention graph compute failed");
  float result[16];
  ggml_backend_tensor_get(out, result, 0, sizeof(result));
  const float expected[] = {.5f, 1, 0, 0, .5f, 1, 0, 0, 4.0f / 3, 2, 0, 0, 4.0f / 3, 2, 0, 0};
  for (int i = 0; i < 16; ++i)
    if (!std::isfinite(result[i]) || std::abs(result[i] - expected[i]) > 1e-5f)
      throw std::runtime_error("attention cache, mask, or sink mismatch");
  const float next_v[] = {5, 6, 0, 0}, decode_mask[] = {0, 0, 0, inf};
  const int decode_index[] = {2}, decode_pos[] = {2, 1, 0, 4};
  ggml_backend_tensor_set(dv, next_v, 0, sizeof(next_v));
  ggml_backend_tensor_set(di, decode_index, 0, sizeof(decode_index));
  ggml_backend_tensor_set(dp, decode_pos, 0, sizeof(decode_pos));
  ggml_backend_tensor_set(dm, decode_mask, 0, sizeof(decode_mask));
  if (ggml_backend_graph_compute(cpu, decode_graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("decode attention graph compute failed");
  float decoded[8];
  ggml_backend_tensor_get(decode, decoded, 0, sizeof(decoded));
  const float decode_expected[] = {2.25f, 3.0f, 0, 0, 2.25f, 3.0f, 0, 0};
  for (int i = 0; i < 8; ++i)
    if (std::abs(decoded[i] - decode_expected[i]) > 1e-5f)
      throw std::runtime_error("attention prefill-to-decode KV handoff mismatch");
  const float active_values[] = {1, 2, 0, 0, 10, 20, 0, 0, 3, 4, 0, 0, 30, 40, 0, 0};
  const int active_index[] = {0, 8, 1, 9};
  ggml_backend_tensor_set(av, active_values, 0, sizeof(active_values));
  ggml_backend_tensor_set(active_indices, active_index, 0, sizeof(active_index));
  if (ggml_backend_graph_compute(cpu, active_graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("active KV attention graph compute failed");
  float active_result[16];
  ggml_backend_tensor_get(active_out, active_result, 0, sizeof(active_result));
  const float active_expected[] = {.5f, 1, 0, 0, 5, 10, 0, 0, 4.0f / 3, 2, 0, 0, 40.0f / 3, 20, 0, 0};
  for (int i = 0; i < 16; ++i)
    if (!std::isfinite(active_result[i]) || std::abs(active_result[i] - active_expected[i]) > 1e-5f)
      throw std::runtime_error("active KV window did not preserve physical head stride");
  // Fused-mask oracle: the current four-pass path (project, subtract sinks,
  // gather, add mask, cast to F16) must match mask_build_reference bit for bit,
  // which is the contract the fused kernel will have to meet. It runs in its own
  // context because it allocates its own tensors after the shared buffer exists.
  {
    const int64_t extent = 3, heads = 2, tokens = 2, cells = 2;
    ggml_context *mctx = ggml_init({1 << 20, nullptr, true});
    if (!mctx) throw std::runtime_error("fused-mask context allocation failed");
    auto *bias = ggml_new_tensor_2d(mctx, GGML_TYPE_F32, 1, extent);
    auto *rel = ggml_new_tensor_3d(mctx, GGML_TYPE_F32, 1, heads, tokens);
    auto *snk = ggml_new_tensor_2d(mctx, GGML_TYPE_F32, heads, tokens);
    auto *pos = ggml_new_tensor_2d(mctx, GGML_TYPE_I32, cells, tokens);
    auto *msk = ggml_new_tensor_2d(mctx, GGML_TYPE_F32, cells, tokens);
    auto *projected = inkling2::relative_bias(mctx, bias, rel, snk, pos, heads, tokens, 1);
    auto *masked = ggml_cast(mctx, ggml_add(mctx, projected, msk), GGML_TYPE_F16);
    auto *mask_graph = ggml_new_graph(mctx);
    ggml_build_forward_expand(mask_graph, masked);
    ggml_backend_buffer_t mask_buffer = ggml_backend_alloc_ctx_tensors(mctx, cpu);
    if (!mask_buffer) throw std::runtime_error("fused-mask allocation failed");
    const float bias_values[] = {1.5f, -2.25f, 0.75f};
    const float rel_values[] = {0.5f, -1.0f, 0.25f, 2.0f};
    const float sink_values[] = {0.125f, -0.5f, 0.375f, 0.625f};
    const float inf = -std::numeric_limits<float>::infinity();
    const int mask_positions[] = {0, 1, 2, 3};
    const float mask_values[] = {0, inf, 0, inf};
    ggml_backend_tensor_set(bias, bias_values, 0, sizeof(bias_values));
    ggml_backend_tensor_set(rel, rel_values, 0, sizeof(rel_values));
    ggml_backend_tensor_set(snk, sink_values, 0, sizeof(sink_values));
    ggml_backend_tensor_set(pos, mask_positions, 0, sizeof(mask_positions));
    ggml_backend_tensor_set(msk, mask_values, 0, sizeof(mask_values));
    if (ggml_backend_graph_compute(cpu, mask_graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("fused-mask reference graph compute failed");
    const size_t halves = size_t(cells * tokens * heads);
    std::vector<uint16_t> actual(halves), expected(halves);
    ggml_backend_tensor_get(masked, actual.data(), 0, halves * sizeof(uint16_t));
    std::vector<float> table(size_t((extent + 1) * heads * tokens), 0.0f);
    for (int64_t t = 0; t < tokens; ++t)
      for (int64_t h = 0; h < heads; ++h)
        for (int64_t d = 0; d < extent; ++d)
          table[size_t(d + (extent + 1) * (h + heads * t))] = bias_values[d] * rel_values[h + heads * t];
    inkling2::mask_build_reference(table.data(), extent + 1, sink_values, mask_positions,
                                   mask_values, cells, tokens, heads, expected.data());
    if (actual != expected) throw std::runtime_error("fused-mask oracle differs from the graph path");
    ggml_backend_buffer_free(mask_buffer);
    ggml_free(mctx);
  }
  ggml_backend_buffer_free(buffer);
  ggml_backend_free(cpu);
  ggml_free(ctx);
  std::puts("PASS: Inkling attention cache, relative mask and sink");
}
