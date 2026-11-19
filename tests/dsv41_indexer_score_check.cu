// Bitwise check of the tiled DeepSeek-V4.1 indexer block-score kernel against
// the original one-thread-per-block kernel, at the model's shape (64 heads,
// key length 128), plus a timing line for the decode shape. Build and run:
//   nvcc -O3 -std=c++17 -arch=sm_86 -o /tmp/dsv41_is_check \
//     tests/dsv41_indexer_score_check.cu kernels/models/dsv41_indexer_score.cu
//   /tmp/dsv41_is_check     # exits non-zero on any bitwise difference
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
extern "C" bool launch_dsv41_indexer_score(const float*, const float*, const float*, int, int, int, float, float*, cudaStream_t);
extern "C" bool launch_dsv41_indexer_score_reference(const float*, const float*, const float*, int, int, int, float, float*, cudaStream_t);
int main() {
  const int heads = 64, klen = 128, max_visible = 4100;
  std::mt19937 rng(11); std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> iq(heads * klen), iw(heads), keys((size_t)max_visible * klen);
  float *dq, *dw, *dk, *o1, *o2;
  cudaMalloc(&dq, iq.size() * 4); cudaMalloc(&dw, heads * 4); cudaMalloc(&dk, keys.size() * 4);
  cudaMalloc(&o1, max_visible * 4); cudaMalloc(&o2, max_visible * 4);
  const float scale = 1.0f / std::sqrt((float)(klen * heads));
  long total = 0, bad = 0;
  for (int visible : {1, 5, 31, 32, 33, 64, 236, 250, 257, 1000, 4100})
  for (int rep = 0; rep < 4; ++rep) {
    for (auto &x : iq) x = nd(rng);
    for (auto &x : iw) x = nd(rng) * 0.1f;
    for (size_t i = 0; i < (size_t)visible * klen; ++i) keys[i] = nd(rng);
    cudaMemcpy(dq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, iw.data(), heads * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, keys.data(), (size_t)visible * klen * 4, cudaMemcpyHostToDevice);
    if (!launch_dsv41_indexer_score_reference(dq, dw, dk, visible, heads, klen, scale, o1, 0) ||
        !launch_dsv41_indexer_score(dq, dw, dk, visible, heads, klen, scale, o2, 0)) { printf("launch declined\n"); return 2; }
    std::vector<float> a(visible), b(visible);
    cudaMemcpy(a.data(), o1, visible * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), o2, visible * 4, cudaMemcpyDeviceToHost);
    for (int i = 0; i < visible; ++i) { ++total; if (std::memcmp(&a[i], &b[i], 4)) ++bad; }
  }
  printf("compared %ld scores, %ld bitwise differences\n", total, bad);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  for (int visible : {250, 1000, 4100}) {
    float ms[2];
    for (int k = 0; k < 2; ++k) {
      auto run = [&] { return k ? launch_dsv41_indexer_score(dq, dw, dk, visible, heads, klen, scale, o2, 0)
                                : launch_dsv41_indexer_score_reference(dq, dw, dk, visible, heads, klen, scale, o1, 0); };
      for (int i = 0; i < 20; ++i) run();
      cudaEventRecord(e0);
      for (int i = 0; i < 200; ++i) run();
      cudaEventRecord(e1); cudaEventSynchronize(e1);
      cudaEventElapsedTime(&ms[k], e0, e1);
    }
    printf("visible=%d reference %.1f us, tiled %.1f us\n", visible, ms[0] * 5, ms[1] * 5);
  }
  return bad ? 1 : 0;
}
