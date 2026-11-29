#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

int main() {
  try {
    constexpr int width = 2304, rows = 256;
    ggml_context *ctx = ggml_init({8 << 20, nullptr, true});
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (!ctx || !gpu) throw std::runtime_error("initialization failed");
    auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, width, rows);
    auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
    auto *normal = ggml_mul_mat(ctx, w, x);
    auto *f32 = ggml_mul_mat(ctx, w, x);
    auto *q8 = ggml_mul_mat(ctx, w, x);
    if (!ggml_prec_set_acc(f32, GGML_PREC_F32) ||
        !ggml_prec_set_acc(q8, GGML_PREC_F32) ||
        !ggml_prec_set_src(q8, GGML_PREC_Q8, 1))
      throw std::runtime_error("precision policy rejected");
    auto *graph = ggml_new_graph(ctx);
    for (auto *t : {normal, f32, q8}) ggml_build_forward_expand(graph, t);
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buffer) throw std::runtime_error("allocation failed");
    std::vector<float> raw(size_t(width) * rows), input(width);
    for (size_t i = 0; i < raw.size(); ++i)
      raw[i] = float(int((i * 13) % 97) - 48) / 37.0f;
    for (size_t i = 0; i < input.size(); ++i)
      input[i] = float(int((i * 19) % 113) - 56) / 61.0f;
    std::vector<uint8_t> quantized(ggml_nbytes(w));
    if (ggml_quantize_chunk(GGML_TYPE_Q5_K, raw.data(), quantized.data(), 0, rows,
                            width, nullptr) != quantized.size())
      throw std::runtime_error("quantization failed");
    ggml_backend_tensor_set(w, quantized.data(), 0, quantized.size());
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("graph execution failed");
    std::vector<float> a(rows), b(rows), c(rows);
    ggml_backend_tensor_get(normal, a.data(), 0, a.size() * sizeof(float));
    ggml_backend_tensor_get(f32, b.data(), 0, b.size() * sizeof(float));
    ggml_backend_tensor_get(q8, c.data(), 0, c.size() * sizeof(float));
    if (a != c || a == b)
      throw std::runtime_error("explicit Q8 and F32 source precision were not distinguished");
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(gpu);
    ggml_free(ctx);
    std::puts("PASS: Q8 source policy preserves F32 accumulator and existing F32-source path");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
