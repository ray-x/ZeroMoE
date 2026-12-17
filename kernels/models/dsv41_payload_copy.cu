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

__global__ void dsv41_copy_to_mapped_kernel(const float *src, float *dst, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = src[i];
}

__global__ void dsv41_lane_merge_kernel(const float *gpu, float *dst, const volatile float *lane, unsigned *flag,
                                        size_t n) {
  __shared__ int ready;
  if (threadIdx.x == 0) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    ready = 0;
    for (;;) {
      unsigned v;
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
      if (v) { ready = 1; break; }
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      if (t - t0 > 30ull * 1000000000ull) {
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(flag + 1), "r"(1u) : "memory");
        break;
      }
      __nanosleep(256);
    }
  }
  __syncthreads();
  const bool add = ready != 0;
  for (size_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = add ? gpu[i] + lane[i] : gpu[i];
  __syncthreads();
  if (threadIdx.x == 0 && add) asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(flag), "r"(0u) : "memory");
}
}  // namespace

extern "C" bool dsv41_lane_merge_launch(const float *gpu, float *dst, const float *mapped_lane, unsigned *mapped_flag,
                                        size_t n, void *stream) {
  dsv41_lane_merge_kernel<<<1, 512, 0, static_cast<cudaStream_t>(stream)>>>(gpu, dst, mapped_lane, mapped_flag, n);
  return cudaGetLastError() == cudaSuccess;
}

extern "C" bool dsv41_copy_mapped_launch(const float *mapped_src, float *dst, size_t n, void *stream) {
  if (!n) return true;
  const int threads = 256;
  const int blocks = (int)std::min<size_t>(256, (n + threads - 1) / threads);
  dsv41_copy_mapped_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(mapped_src, dst, n);
  return cudaGetLastError() == cudaSuccess;
}

extern "C" bool dsv41_copy_device_to_mapped_launch(const float *src, float *mapped_dst, size_t n, void *stream) {
  if (!n) return true;
  const int threads = 256;
  const int blocks = (int)std::min<size_t>(256, (n + threads - 1) / threads);
  dsv41_copy_to_mapped_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(src, mapped_dst, n);
  return cudaGetLastError() == cudaSuccess;
}
