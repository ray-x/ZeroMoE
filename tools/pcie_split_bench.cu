// pcie_split_bench.cu -- how long do concurrent pinned host-to-device copies take when a transfer is split between two GPUs?
//
// graph_prefill_split is the core GPU's share of each layer's cold experts in GLM's prefill prefetch ring; both GPUs copy
// at once. This measures the same pattern in isolation: `total` bytes from one pinned buffer, a fraction r to the core
// GPU and 1 - r to the second GPU, each on its own stream. The best r finishes both copies together. Build and run:
//
//   nvcc -O2 -o pcie_split_bench tools/pcie_split_bench.cu
//   ./pcie_split_bench <core_device> <second_device> [total_mib=1024] [reps=8]
//
// It prints each GPU's single-device bandwidth, the link-balanced share, and the copy time at a sweep of ratios.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(call)                                                                                  \
  do {                                                                                            \
    cudaError_t e_ = (call);                                                                      \
    if (e_ != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));            \
      std::exit(1);                                                                               \
    }                                                                                             \
  } while (0)

struct Gpu {
  int dev = 0;
  void *buf = nullptr;
  cudaStream_t stream = nullptr;
};

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Copies bytes0 to gpu0 and bytes1 to gpu1 concurrently; returns the wall time in ms until both finish.
static double run_once(Gpu *g, const char *host, size_t bytes0, size_t bytes1) {
  const double t0 = now_ms();
  if (bytes0) {
    CK(cudaSetDevice(g[0].dev));
    CK(cudaMemcpyAsync(g[0].buf, host, bytes0, cudaMemcpyHostToDevice, g[0].stream));
  }
  if (bytes1) {
    CK(cudaSetDevice(g[1].dev));
    CK(cudaMemcpyAsync(g[1].buf, host + bytes0, bytes1, cudaMemcpyHostToDevice, g[1].stream));
  }
  for (int i = 0; i < 2; ++i) {
    CK(cudaSetDevice(g[i].dev));
    CK(cudaStreamSynchronize(g[i].stream));
  }
  return now_ms() - t0;
}

static double median_ms(Gpu *g, const char *host, size_t b0, size_t b1, int reps) {
  std::vector<double> t;
  for (int i = 0; i < reps; ++i) t.push_back(run_once(g, host, b0, b1));
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <core_device> <second_device> [total_mib=1024] [reps=8]\n", argv[0]);
    return 2;
  }
  Gpu g[2];
  g[0].dev = std::atoi(argv[1]);
  g[1].dev = std::atoi(argv[2]);
  const size_t total = static_cast<size_t>(argc > 3 ? std::atoi(argv[3]) : 1024) << 20;
  const int reps = argc > 4 ? std::atoi(argv[4]) : 8;
  char *host = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void **>(&host), total, cudaHostAllocPortable));
  for (size_t i = 0; i < total; i += 4096) host[i] = static_cast<char>(i);  // fault the pages in
  for (int i = 0; i < 2; ++i) {
    CK(cudaSetDevice(g[i].dev));
    CK(cudaMalloc(&g[i].buf, total));
    CK(cudaStreamCreate(&g[i].stream));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, g[i].dev));
    std::printf("device %d: %s\n", g[i].dev, prop.name);
  }
  // Warm up (wakes the links out of their idle power state), then each GPU alone.
  for (int i = 0; i < 3; ++i) run_once(g, host, total / 2, total / 2);
  const double alone0 = median_ms(g, host, total, 0, reps), alone1 = median_ms(g, host, 0, total, reps);
  const double bw0 = total / 1e6 / alone0, bw1 = total / 1e6 / alone1;  // GB/s
  const double balanced0 = bw0 / (bw0 + bw1);
  std::printf("alone: core %.2f GB/s, second %.2f GB/s -> link-balanced core share %.3f\n", bw0, bw1, balanced0);
  std::printf("%-12s %-12s %-14s\n", "core share", "time (ms)", "total GB/s");
  double best_ms = 1e30, best_r = 0;
  std::vector<double> ratios = {0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.63, 0.70, 0.80};
  ratios.push_back(balanced0);
  std::sort(ratios.begin(), ratios.end());
  for (double r : ratios) {
    const size_t b0 = static_cast<size_t>(total * r) & ~size_t(255);
    const double ms = median_ms(g, host, b0, total - b0, reps);
    std::printf("%-12.3f %-12.2f %-14.2f%s\n", r, ms, total / 1e6 / ms, r == balanced0 ? "  <- link-balanced" : "");
    if (ms < best_ms) best_ms = ms, best_r = r;
  }
  const size_t b63 = static_cast<size_t>(total * 0.63) & ~size_t(255);
  const double ms63 = median_ms(g, host, b63, total - b63, reps);
  std::printf("best core share %.3f (%.2f ms); the 0.63 default takes %.2f ms (%.2fx)\n", best_r, best_ms, ms63,
              ms63 / best_ms);
  return 0;
}
