#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

static void check_case(ggml_backend_t gpu, int tokens, int mask_heads) {
  constexpr int d = 128, kv = 256, heads = 4, kv_heads = 2;
  ggml_context *ctx = ggml_init({8 << 20, nullptr, true});
  if (!ctx) throw std::runtime_error("context allocation failed");
  auto *q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, tokens, heads, 1);
  auto *k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kv, kv_heads, 1);
  auto *v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, kv, kv_heads, 1);
  auto *mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, tokens, mask_heads, 1);
  auto *sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
  auto *out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt(float(d)), 0, 0);
  ggml_flash_attn_ext_add_sinks(out, sinks);
  if (!ggml_backend_supports_op(gpu, out))
    throw std::runtime_error("CUDA backend rejected attention mask");
  auto *graph = ggml_new_graph(ctx);
  ggml_build_forward_expand(graph, out);
  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
  if (!buf) throw std::runtime_error("backend buffer allocation failed");
  std::vector<float> qv(size_t(d) * tokens * heads, 0.0f), sink_values(heads, 0.0f);
  std::vector<ggml_fp16_t> keys(size_t(d) * kv * kv_heads, ggml_fp32_to_fp16(0.0f));
  std::vector<ggml_fp16_t> values(keys.size()), mv(size_t(kv) * tokens * mask_heads);
  for (int h = 0; h < kv_heads; ++h)
    for (int j = 0; j < kv; ++j)
      for (int c = 0; c < d; ++c)
        values[(size_t(h) * kv + j) * d + c] = ggml_fp32_to_fp16(0.1f * (j % 7) + h * 0.2f);
  for (int h = 0; h < mask_heads; ++h)
    for (int t = 0; t < tokens; ++t)
      for (int j = 0; j < kv; ++j)
        mv[(size_t(h) * tokens + t) * kv + j] = ggml_fp32_to_fp16(
            j >= 8 + t ? -std::numeric_limits<float>::infinity() : -0.5f * h - 0.125f * (j % 4));
  ggml_backend_tensor_set(q, qv.data(), 0, qv.size() * sizeof(float));
  ggml_backend_tensor_set(k, keys.data(), 0, keys.size() * sizeof(ggml_fp16_t));
  ggml_backend_tensor_set(v, values.data(), 0, values.size() * sizeof(ggml_fp16_t));
  ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(ggml_fp16_t));
  ggml_backend_tensor_set(sinks, sink_values.data(), 0, sink_values.size() * sizeof(float));
  if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("CUDA attention graph failed");
  std::vector<float> actual(size_t(d) * tokens * heads);
  ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));
  for (int t = 0; t < tokens; ++t)
    for (int h = 0; h < heads; ++h) {
      float denominator = 1.0f, numerator = 0.0f;
      for (int j = 0; j < kv && j < 8 + t; ++j) {
        float p = std::exp(ggml_fp16_to_fp32(mv[(size_t(h % mask_heads) * tokens + t) * kv + j]));
        float value = ggml_fp16_to_fp32(values[(size_t(h / 2) * kv + j) * d]);
        denominator += p;
        numerator += p * value;
      }
      const float expected = numerator / denominator;
      for (int c = 0; c < d; ++c) {
        const float got = actual[(size_t(t) * heads + h) * d + c];
        if (!std::isfinite(got) || std::abs(got - expected) > 2e-3f)
          throw std::runtime_error("per-head CUDA attention differs from scalar reference");
      }
    }
  ggml_backend_buffer_free(buf);
  ggml_free(ctx);
}

int main() {
  try {
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (!gpu) throw std::runtime_error("CUDA backend initialization failed");
    for (int tokens : {1, 16, 1024})
      for (int mask_heads : {1, 2, 4})
        check_case(gpu, tokens, mask_heads);
    ggml_backend_free(gpu);
    std::puts("PASS: per-head and shared CUDA attention masks");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
