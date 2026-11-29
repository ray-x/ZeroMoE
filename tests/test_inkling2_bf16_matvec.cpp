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
    constexpr int cols = 2304, rows = 32, tokens = 2;
    ggml_context *ctx = ggml_init({4 << 20, nullptr, true});
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (!ctx || !gpu) throw std::runtime_error("initialization failed");
    auto *weights = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, cols, rows);
    auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, tokens);
    auto *output = ggml_mul_mat(ctx, weights, input);
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buffer) throw std::runtime_error("allocation failed");
    std::vector<ggml_bf16_t> w(size_t(cols) * rows);
    std::vector<float> x(size_t(cols) * tokens);
    for (size_t i = 0; i < w.size(); ++i)
      w[i] = ggml_fp32_to_bf16(float(int(i % 37) - 18) / 32.0f);
    for (size_t i = 0; i < x.size(); ++i)
      x[i] = float(int((i * 13) % 97) - 48) / 73.0f;
    ggml_backend_tensor_set(weights, w.data(), 0, w.size() * sizeof(w[0]));
    ggml_backend_tensor_set(input, x.data(), 0, x.size() * sizeof(x[0]));
    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("graph execution failed");
    std::vector<float> actual(size_t(rows) * tokens);
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double max_error = 0;
    for (int t = 0; t < tokens; ++t)
      for (int r = 0; r < rows; ++r) {
        double expected = 0;
        for (int k = 0; k < cols; ++k)
          expected += double(ggml_bf16_to_fp32(w[size_t(r) * cols + k])) *
                      x[size_t(t) * cols + k];
        max_error = std::max(max_error, std::abs(actual[size_t(t) * rows + r] - expected));
      }
    if (max_error > 1e-4) throw std::runtime_error("BF16 projection lost input precision");
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(gpu);
    ggml_free(ctx);
    std::printf("PASS: BF16 projection max absolute error %.9g\n", max_error);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
