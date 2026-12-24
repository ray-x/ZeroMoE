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

// Host-visible flag accesses. The scoped memory model and nanosleep start with Volta (7.0); Pascal gets the same
// ordering from a volatile access and a system fence.
static __device__ __forceinline__ unsigned flag_load_acquire(unsigned *flag) {
#if __CUDA_ARCH__ >= 700
  unsigned v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
#else
  const unsigned v = *(volatile unsigned *)flag;
  __threadfence_system();
#endif
  return v;
}
static __device__ __forceinline__ void flag_store_relaxed(unsigned *flag, unsigned v) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(flag), "r"(v) : "memory");
#else
  *(volatile unsigned *)flag = v;
#endif
}

__global__ void dsv41_lane_merge_kernel(const float *gpu, float *dst, const volatile float *lane, unsigned *flag,
                                        size_t n) {
  __shared__ int ready;
  if (threadIdx.x == 0) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    ready = 0;
    for (;;) {
      if (flag_load_acquire(flag)) { ready = 1; break; }
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      if (t - t0 > 30ull * 1000000000ull) {
        flag_store_relaxed(flag + 1, 1u);
        break;
      }
#if __CUDA_ARCH__ >= 700
      __nanosleep(256);
#endif
    }
  }
  __syncthreads();
  const bool add = ready != 0;
  for (size_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = add ? gpu[i] + lane[i] : gpu[i];
  __syncthreads();
  if (threadIdx.x == 0 && add) flag_store_relaxed(flag, 0u);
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
