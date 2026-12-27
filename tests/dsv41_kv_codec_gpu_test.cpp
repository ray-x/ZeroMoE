// GPU kernel (kernels/models/dsv41_kv_codec.cu) against the host codec, on every visible device.
#include "dsv41_kv_codec.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <random>
#include <vector>

int main() {
  using namespace zeromoe::dsv41;
  int devices = 0, bad = 0;
  cudaGetDeviceCount(&devices);
  std::mt19937 rng(5);
  std::normal_distribution<float> n(0.0f, 1.0f);
  for (int dev = 0; dev < devices; ++dev) {
    cudaSetDevice(dev);
    for (int fmt = 1; fmt < kKvFormats; ++fmt)
      for (int d : {128, 512})
        for (int rows : {1, 65, 3000}) {
          std::vector<float> x((size_t)d * rows), gpu(x.size()), host(x.size());
          for (int r = 0; r < rows; ++r)
            for (int i = 0; i < d; ++i)
              x[(size_t)r * d + i] = r == 1 ? 0.0f : n(rng) * (r % 2 ? 0.02f : 7.0f);
          float *src = nullptr, *dst = nullptr;
          cudaMalloc(&src, x.size() * 4);
          cudaMalloc(&dst, x.size() * 4);
          cudaMemcpy(src, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
          const bool ok = dsv41_kv_roundtrip_launch(dst, src, d, rows, fmt, nullptr) &&
                          cudaDeviceSynchronize() == cudaSuccess;
          cudaMemcpy(gpu.data(), dst, x.size() * 4, cudaMemcpyDeviceToHost);
          cudaFree(src);
          cudaFree(dst);
          double err = 0, ref = 0;
          size_t exact = 0;
          for (int r = 0; r < rows; ++r)
            kv_roundtrip_row(&x[(size_t)r * d], &host[(size_t)r * d], d, (KvFormat)fmt);
          for (size_t i = 0; i < x.size(); ++i) {
            err += (double)(gpu[i] - host[i]) * (gpu[i] - host[i]);
            ref += (double)host[i] * host[i];
            exact += gpu[i] == host[i];
          }
          const double rel = std::sqrt(err / ref);
          const bool pass = ok && rel < 1e-3;
          bad += !pass;
          std::printf("dev %d format %d d %d rows %d: relative RMS %.2e, exact %.3f%% %s\n", dev,
                      fmt, d, rows, rel, 100.0 * exact / x.size(), pass ? "ok" : "FAIL");
        }
  }
  std::puts(bad || !devices ? "dsv41 kv codec gpu: FAIL" : "dsv41 kv codec gpu: PASS");
  return bad || !devices;
}
