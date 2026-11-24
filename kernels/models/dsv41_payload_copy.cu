// dsv41_payload_copy.cu -- see models/deepseek/dsv41_payload_copy.h.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>

#include "dsv41_payload_copy.h"

namespace {
__global__ void dsv41_copy_mapped_kernel(const float *src, float *dst, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = src[i];
}
}  // namespace

extern "C" bool dsv41_copy_mapped_launch(const float *mapped_src, float *dst, size_t n, void *stream) {
  if (!n) return true;
  const int threads = 256;
  const int blocks = (int)std::min<size_t>(256, (n + threads - 1) / threads);
  dsv41_copy_mapped_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(mapped_src, dst, n);
  return cudaGetLastError() == cudaSuccess;
}
