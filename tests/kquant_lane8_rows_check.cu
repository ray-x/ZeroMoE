// Bitwise check of the warp-per-row Q5_K lane8 kernels against the original
// one-CTA-per-row kernels, at DeepSeek V4.1's decode shapes, plus timing.
//   nvcc -O3 -std=c++17 -arch=sm_86 -o /tmp/lane8_check \
//     tests/kquant_lane8_rows_check.cu kernels/quant/kquant_matmul.cu
//   /tmp/lane8_check     # exits non-zero on any bitwise difference
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
extern "C" void launch_q5_K_matmul_stream(float*, const float*, const void*, int, int, int, cudaStream_t);
extern "C" bool launch_q5_K_matmul_grouped_stream(float*, const float*, const void*, int, size_t, int, int, cudaStream_t);
extern "C" void launch_q5_K_lane8_cta_reference(float*, const float*, const void*, int, int, int, cudaStream_t);
extern "C" void launch_q5_K_lane8_grouped_cta_reference(float*, const float*, const void*, int, size_t, int, int, cudaStream_t);
constexpr size_t kBlock = 176;  // block_q5_K
static void fill_q5k(std::vector<uint8_t>& w, size_t blocks, std::mt19937& rng) {
  w.resize(blocks * kBlock);
  for (auto& b : w) b = (uint8_t)rng();
  std::normal_distribution<float> nd(0.f, 1.f);
  for (size_t i = 0; i < blocks; ++i) {
    __half d = __float2half(0.01f * nd(rng)), m = __float2half(0.01f * nd(rng));
    std::memcpy(&w[i * kBlock], &d, 2); std::memcpy(&w[i * kBlock + 2], &m, 2);
  }
}
int main() {
  std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 1.f);
  long total = 0, bad = 0;
  struct Shape { int S, I, O; };
  // plain: attn_q_b (1024 -> 32768), plus wider rows (bpr 8, 16, 20, 32) and S > 1
  for (Shape sh : {Shape{1, 1024, 32768}, {1, 1024, 5120}, {1, 2048, 1000}, {1, 4096, 4096},
                   {1, 5120, 777}, {1, 8192, 4096}, {3, 1024, 513}, {4, 4096, 1024}}) {
    std::vector<uint8_t> w; fill_q5k(w, (size_t)sh.O * (sh.I / 256), rng);
    std::vector<float> x((size_t)sh.S * sh.I); for (auto& v : x) v = nd(rng);
    void* dw; float *dx, *y1, *y2;
    cudaMalloc(&dw, w.size()); cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&y1, (size_t)sh.S * sh.O * 4); cudaMalloc(&y2, (size_t)sh.S * sh.O * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    launch_q5_K_lane8_cta_reference(y1, dx, dw, sh.S, sh.I, sh.O, 0);
    launch_q5_K_matmul_stream(y2, dx, dw, sh.S, sh.I, sh.O, 0);
    std::vector<float> a((size_t)sh.S * sh.O), b(a.size());
    cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost);
    long d = 0; for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], 4) != 0;
    total += a.size(); bad += d;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float ms[2];
    for (int k = 0; k < 2; ++k) {
      for (int i = 0; i < 10; ++i) k ? launch_q5_K_matmul_stream(y2, dx, dw, sh.S, sh.I, sh.O, 0) : launch_q5_K_lane8_cta_reference(y1, dx, dw, sh.S, sh.I, sh.O, 0);
      cudaEventRecord(e0);
      for (int i = 0; i < 100; ++i) k ? launch_q5_K_matmul_stream(y2, dx, dw, sh.S, sh.I, sh.O, 0) : launch_q5_K_lane8_cta_reference(y1, dx, dw, sh.S, sh.I, sh.O, 0);
      cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms[k], e0, e1);
    }
    printf("plain S=%d I=%d O=%d diffs=%ld  cta %.1f us  rows %.1f us  (%.0f GB/s)\n", sh.S, sh.I, sh.O, d,
           ms[0] * 10, ms[1] * 10, w.size() / (ms[1] * 10 * 1e3));
    cudaFree(dw); cudaFree(dx); cudaFree(y1); cudaFree(y2);
  }
  // grouped: DeepSeek out-projection A (8 groups x 4096 -> 1024), and a narrower case
  for (Shape sh : {Shape{8, 4096, 1024}, {8, 1024, 300}, {3, 8192, 512}}) {
    const int groups = sh.S; const size_t stride = (size_t)sh.O * (sh.I / 256) * kBlock;
    std::vector<uint8_t> w; fill_q5k(w, (size_t)groups * sh.O * (sh.I / 256), rng);
    std::vector<float> x((size_t)groups * sh.I); for (auto& v : x) v = nd(rng);
    void* dw; float *dx, *y1, *y2;
    cudaMalloc(&dw, w.size()); cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&y1, (size_t)groups * sh.O * 4); cudaMalloc(&y2, (size_t)groups * sh.O * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    launch_q5_K_lane8_grouped_cta_reference(y1, dx, dw, groups, stride, sh.I, sh.O, 0);
    if (!launch_q5_K_matmul_grouped_stream(y2, dx, dw, groups, stride, sh.I, sh.O, 0)) { printf("declined\n"); return 2; }
    std::vector<float> a((size_t)groups * sh.O), b(a.size());
    cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost);
    long d = 0; for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], 4) != 0;
    total += a.size(); bad += d;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float ms[2];
    for (int k = 0; k < 2; ++k) {
      for (int i = 0; i < 10; ++i) k ? (void)launch_q5_K_matmul_grouped_stream(y2, dx, dw, groups, stride, sh.I, sh.O, 0) : launch_q5_K_lane8_grouped_cta_reference(y1, dx, dw, groups, stride, sh.I, sh.O, 0);
      cudaEventRecord(e0);
      for (int i = 0; i < 100; ++i) k ? (void)launch_q5_K_matmul_grouped_stream(y2, dx, dw, groups, stride, sh.I, sh.O, 0) : launch_q5_K_lane8_grouped_cta_reference(y1, dx, dw, groups, stride, sh.I, sh.O, 0);
      cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms[k], e0, e1);
    }
    printf("grouped G=%d I=%d O=%d diffs=%ld  cta %.1f us  rows %.1f us  (%.0f GB/s)\n", groups, sh.I, sh.O, d,
           ms[0] * 10, ms[1] * 10, w.size() / (ms[1] * 10 * 1e3));
    cudaFree(dw); cudaFree(dx); cudaFree(y1); cudaFree(y2);
  }
  printf("compared %ld outputs, %ld bitwise differences\n", total, bad);
  return bad ? 1 : 0;
}
