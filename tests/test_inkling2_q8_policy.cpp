#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

int main() {
  try {
    constexpr int width = 1024, rows = 256;
    ggml_context *ctx = ggml_init({8 << 20, nullptr, true});
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (!ctx || !gpu) throw std::runtime_error("initialization failed");
    auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, width, rows);
    std::vector<float> raw(size_t(width) * rows);
    for (size_t i = 0; i < raw.size(); ++i)
      raw[i] = 0.4f + float(int((i * 13) % 97) - 48) / 37.0f;
    std::vector<uint8_t> quantized(ggml_nbytes(w));
    if (ggml_quantize_chunk(GGML_TYPE_Q5_K, raw.data(), quantized.data(), 0, rows,
                            width, nullptr) != quantized.size())
      throw std::runtime_error("weight quantization failed");
    std::vector<float> dequantized(raw.size());
    const auto *traits = ggml_get_type_traits(GGML_TYPE_Q5_K);
    for (int r = 0; r < rows; ++r)
      traits->to_float(quantized.data() + r * ggml_row_size(GGML_TYPE_Q5_K, width),
                       dequantized.data() + size_t(r) * width, width);

    auto *graph = ggml_new_graph(ctx);
    struct Case { int tokens; ggml_tensor *input, *normal, *marked; };
    std::vector<Case> cases;
    for (int tokens : {1, 12}) {
      auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
      auto *normal = ggml_mul_mat(ctx, w, input);
      auto *marked = ggml_mul_mat(ctx, w, input);
      if (!zeromoe_ggml_set_reference_q8(marked))
        throw std::runtime_error("Q8 reference policy rejected");
      ggml_build_forward_expand(graph, normal);
      ggml_build_forward_expand(graph, marked);
      cases.push_back({tokens, input, normal, marked});
    }
    if (zeromoe_ggml_set_reference_q8(cases.front().input))
      throw std::runtime_error("policy accepted a non-matmul node");
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buffer) throw std::runtime_error("allocation failed");
    ggml_backend_tensor_set(w, quantized.data(), 0, quantized.size());
    std::vector<std::vector<float>> inputs;
    for (const auto &c : cases) {
      inputs.emplace_back(size_t(width) * c.tokens);
      auto &x = inputs.back();
      for (size_t i = 0; i < x.size(); ++i)
        x[i] = float(int((i * 19) % 113) - 56) / 61.0f;
      ggml_backend_tensor_set(c.input, x.data(), 0, x.size() * sizeof(float));
    }
    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("graph execution failed");
    for (size_t ci = 0; ci < cases.size(); ++ci) {
      const auto &c = cases[ci];
      std::vector<float> normal(size_t(rows) * c.tokens), marked(normal.size());
      ggml_backend_tensor_get(c.normal, normal.data(), 0, normal.size() * sizeof(float));
      ggml_backend_tensor_get(c.marked, marked.data(), 0, marked.size() * sizeof(float));
      if (c.tokens == 1 && normal != marked)
        throw std::runtime_error("single-token Q5_K matvec unexpectedly changed");
      if (c.tokens > 1 && normal == marked)
        throw std::runtime_error("reference Q8 correction was not applied");
      double max_error = 0;
      for (int t = 0; t < c.tokens; ++t) {
        std::vector<float> qx(width);
        for (int k = 0; k < width; k += 32) {
          float amax = 0;
          for (int j = 0; j < 32; ++j)
            amax = std::max(amax, std::abs(inputs[ci][size_t(t) * width + k + j]));
          const float d = amax / 127.0f;
          for (int j = 0; j < 32; ++j)
            qx[k + j] = d == 0 ? 0 : d * std::round(inputs[ci][size_t(t) * width + k + j] / d);
        }
        for (int r = 0; r < rows; ++r) {
          double expected = 0;
          for (int k = 0; k < width; ++k)
            expected += double(dequantized[size_t(r) * width + k]) * qx[k];
          max_error = std::max(max_error, std::abs(marked[size_t(t) * rows + r] - expected));
        }
      }
      if (max_error > 0.15)
        throw std::runtime_error("reference Q8 output differs from quantized-input dot product");
      std::printf("PASS: %d-token Q8 correction, max error %.6g\n", c.tokens, max_error);
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(gpu);
    ggml_free(ctx);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
