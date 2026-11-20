// GPU-only timing of DeepSeek V4.1's decode attention projections (S = 1):
// the engine's native kernels vs ggml MUL_MAT on the ggml CUDA backend, same
// shapes, same quantized weights, same device. No model, no MoE, no offload.
//   nvcc -O3 -std=c++17 -arch=sm_86 -I$GGML/include -o /tmp/proj_bench \
//     tests/dsv41_proj_kernel_bench.cu kernels/quant/kquant_matmul.cu kernels/quant/q8_0_matmul.cu \
//     -L$GGML_BUILD/src -L$GGML_BUILD/src/ggml-cuda -lggml -lggml-base -lggml-cuda
// ggml time = one graph holding kReps independent copies of the op, divided
// by kReps, so per-graph host overhead is amortized like in a decode graph.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

extern "C" void launch_q5_K_matmul_stream(float*, const float*, const void*, int, int, int, cudaStream_t);
extern "C" void launch_q5_K_lane8_cta_reference(float*, const float*, const void*, int, int, int, cudaStream_t);
extern "C" bool launch_q5_K_matmul_grouped_stream(float*, const float*, const void*, int, size_t, int, int, cudaStream_t);
extern "C" void launch_q5_K_lane8_grouped_cta_reference(float*, const float*, const void*, int, size_t, int, int, cudaStream_t);
extern "C" void launch_q8_0_matmul_stream(float*, const float*, const void*, int, int, int, cudaStream_t);

constexpr int kReps = 64;

struct Shape { const char* name; ggml_type type; int I, O, groups; };

static std::vector<uint8_t> make_weights(ggml_type t, int I, int rows, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<float> f((size_t)I * rows);
  for (auto& v : f) v = nd(rng);
  std::vector<uint8_t> q(ggml_row_size(t, I) * rows);
  if (t == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t*)q.data(), (int64_t)f.size());
  else ggml_quantize_chunk(t, f.data(), q.data(), 0, rows, I, nullptr);
  return q;
}

static double ggml_us(ggml_backend_t be, const Shape& sh, const std::vector<uint8_t>& w, const std::vector<float>& x) {
  ggml_init_params ip{ggml_tensor_overhead() * (kReps * 2 + 8) + ggml_graph_overhead_custom(4096, false), nullptr, true};
  ggml_context* ctx = ggml_init(ip);
  const int G = sh.groups;
  ggml_tensor* W = ggml_new_tensor_3d(ctx, sh.type, sh.I, sh.O, G);
  ggml_tensor* X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, sh.I, 1, G);
  ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
  for (int r = 0; r < kReps; ++r) ggml_build_forward_expand(gf, ggml_mul_mat(ctx, W, X));
  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
  ggml_backend_tensor_set(W, w.data(), 0, w.size());
  ggml_backend_tensor_set(X, x.data(), 0, x.size() * 4);
  for (int i = 0; i < 5; ++i) ggml_backend_graph_compute(be, gf);
  ggml_backend_synchronize(be);
  const int iters = 20;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(be, gf);
  ggml_backend_synchronize(be);
  double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  ggml_backend_buffer_free(buf);
  ggml_free(ctx);
  return us / iters / kReps;
}

template <class F> static double native_us(F launch) {
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  for (int i = 0; i < 10; ++i) launch();
  cudaEventRecord(e0);
  for (int i = 0; i < 200; ++i) launch();
  cudaEventRecord(e1); cudaEventSynchronize(e1);
  float ms; cudaEventElapsedTime(&ms, e0, e1);
  return ms * 1000.0 / 200;
}

int main() {
  ggml_backend_t be = ggml_backend_cuda_init(0);
  cudaSetDevice(0);
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  const Shape shapes[] = {
      {"attn_q_a        Q8_0 5120->1280", GGML_TYPE_Q8_0, 5120, 1280, 1},
      {"attn_q_b        Q5_K 1280->32768", GGML_TYPE_Q5_K, 1280, 32768, 1},
      {"attn_kv         Q8_0 5120->512", GGML_TYPE_Q8_0, 5120, 512, 1},
      {"attn_output_a   Q5_K 8x(4096->1024)", GGML_TYPE_Q5_K, 4096, 1024, 8},
      {"attn_output_b   Q5_K 8192->5120", GGML_TYPE_Q5_K, 8192, 5120, 1},
      {"compressor kv   BF16 5120->512", GGML_TYPE_BF16, 5120, 512, 1},
      {"indexer.attn_q_b BF16 1280->4096", GGML_TYPE_BF16, 1280, 4096, 1},
      {"indexer.proj    BF16 5120->32", GGML_TYPE_BF16, 5120, 32, 1},
      {"output (head)   Q5_K 5120->129280", GGML_TYPE_Q5_K, 5120, 129280, 1},
  };
  printf("%-38s %10s %12s %12s %10s\n", "projection", "MB", "native old", "native new", "ggml");
  for (const Shape& sh : shapes) {
    auto w = make_weights(sh.type, sh.I, sh.O * sh.groups, rng);
    std::vector<float> x((size_t)sh.I * sh.groups);
    for (auto& v : x) v = nd(rng);
    void* dw; float *dx, *dy;
    cudaMalloc(&dw, w.size()); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, (size_t)sh.O * sh.groups * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    double old_us = -1, new_us = -1;
    const size_t stride = ggml_row_size(sh.type, sh.I) * sh.O;
    if (sh.type == GGML_TYPE_Q5_K && sh.groups == 1) {
      old_us = native_us([&] { launch_q5_K_lane8_cta_reference(dy, dx, dw, 1, sh.I, sh.O, 0); });
      new_us = native_us([&] { launch_q5_K_matmul_stream(dy, dx, dw, 1, sh.I, sh.O, 0); });
    } else if (sh.type == GGML_TYPE_Q5_K) {
      old_us = native_us([&] { launch_q5_K_lane8_grouped_cta_reference(dy, dx, dw, sh.groups, stride, sh.I, sh.O, 0); });
      new_us = native_us([&] { launch_q5_K_matmul_grouped_stream(dy, dx, dw, sh.groups, stride, sh.I, sh.O, 0); });
    } else if (sh.type == GGML_TYPE_Q8_0) {
      old_us = new_us = native_us([&] { launch_q8_0_matmul_stream(dy, dx, dw, 1, sh.I, sh.O, 0); });
    }
    cudaDeviceSynchronize();
    const double g = ggml_us(be, sh, w, x);
    auto fmt = [](double v) { static char b[2][16]; static int k; k ^= 1; if (v < 0) snprintf(b[k], 16, "-"); else snprintf(b[k], 16, "%.1f us", v); return b[k]; };
    printf("%-38s %10.1f %12s %12s %7.1f us\n", sh.name, w.size() / 1e6, fmt(old_us), fmt(new_us), g);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
  }
  ggml_backend_free(be);
  return 0;
}
