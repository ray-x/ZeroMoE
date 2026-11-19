// Bitwise check of the head-grouped DeepSeek-V4.1 head attention against the
// original one-block-per-head kernel, at the model's shapes (H=64, qh=512,
// window 128, up to 512 selected compressed rows, with and without sinks),
// plus a timing line for the decode shape. Build and run (needs a CUDA GPU):
//   nvcc -O3 -std=c++17 -arch=sm_86 -o /tmp/dsv41_ha_check \
//     tests/dsv41_head_attention_check.cu kernels/models/dsv41_head_attention.cu
//   /tmp/dsv41_ha_check     # exits non-zero on any bitwise difference
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
extern "C" bool launch_dsv41_head_attention_grouped(const float*, const float*, const float*, const int*, int, const float*, int, int, int, int, int, float, float*, cudaStream_t);
extern "C" void launch_dsv41_head_attention_reference(const float*, const float*, const float*, const int*, int, const float*, int, int, int, int, int, float, float*, cudaStream_t);
int main() {
  const int H = 64, qh = 512, window = 128, comp_rows = 1100;
  std::mt19937 rng(3); std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> q(H * qh), win(window * qh), comp((size_t)comp_rows * qh), sinks(H);
  float *dq, *dw, *dc, *ds, *o1, *o2; int *dsel;
  cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dw, win.size() * 4); cudaMalloc(&dc, comp.size() * 4);
  cudaMalloc(&ds, H * 4); cudaMalloc(&o1, H * qh * 4); cudaMalloc(&o2, H * qh * 4); cudaMalloc(&dsel, 1024 * 4);
  long total = 0, bad = 0; int cases = 0;
  for (int pos : {0, 5, 127, 128, 959, 1022, 3000})
  for (int nsel : {0, 1, 37, 200, 512})
  for (int use_sink : {0, 1}) {
    for (auto &x : q) x = nd(rng); for (auto &x : win) x = nd(rng);
    for (auto &x : comp) x = nd(rng); for (auto &x : sinks) x = nd(rng);
    std::vector<int> sel(nsel);
    for (int i = 0; i < nsel; ++i) sel[i] = (int)(rng() % comp_rows);
    const int past = std::min(pos + 1, window);
    cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, win.data(), win.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dc, comp.data(), comp.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, sinks.data(), H * 4, cudaMemcpyHostToDevice);
    if (nsel) cudaMemcpy(dsel, sel.data(), nsel * 4, cudaMemcpyHostToDevice);
    const float scale = 1.0f / sqrtf((float)qh);
    launch_dsv41_head_attention_reference(dq, dw, dc, dsel, nsel, use_sink ? ds : nullptr, pos, past, window, qh, H, scale, o1, 0);
    if (!launch_dsv41_head_attention_grouped(dq, dw, dc, dsel, nsel, use_sink ? ds : nullptr, pos, past, window, qh, H, scale, o2, 0)) { printf("grouped declined\n"); return 2; }
    std::vector<float> a(H * qh), b(H * qh);
    cudaMemcpy(a.data(), o1, a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), o2, b.size() * 4, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < a.size(); ++i) { ++total; bad += memcmp(&a[i], &b[i], 4) != 0; }
    ++cases;
  }
  // timing at the decode shape: past 128 + 512 selected
  int nsel = 512, pos = 1000, past = 128; cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  float t_ref = 0, t_grp = 0, ms;
  for (int it = 0; it < 200; ++it) {
    cudaEventRecord(e0); launch_dsv41_head_attention_reference(dq, dw, dc, dsel, nsel, ds, pos, past, window, qh, H, 0.04f, o1, 0); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); if (it >= 20) t_ref += ms;
    cudaEventRecord(e0); launch_dsv41_head_attention_grouped(dq, dw, dc, dsel, nsel, ds, pos, past, window, qh, H, 0.04f, o2, 0); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); if (it >= 20) t_grp += ms;
  }
  printf("cases=%d values=%ld bitwise_diff=%ld err=%s\n", cases, total, bad, cudaGetErrorString(cudaGetLastError()));
  printf("n=640: reference %.1f us, grouped %.1f us\n", t_ref / 180 * 1000, t_grp / 180 * 1000);
  return bad != 0;
}
