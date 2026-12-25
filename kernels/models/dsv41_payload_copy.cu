// dsv41_payload_copy.cu -- see models/deepseek/dsv41_payload_copy.h.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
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
// Prefill attention mask [padded, S] (see ggml_deepseek_v41_graph.cpp, the host fill this replaces): 0 where query
// pos_base + q may see key k, -inf elsewhere. Raw keys [raw_prefix, raw_end) hold absolute positions raw_start + k -
// raw_prefix (causal, sliding window, floor); compressed keys [nraw, key_count) are visible by block count.
__global__ void dsv41_attention_mask_kernel(float *dst, int padded, int S, int pos_base, int raw_prefix, int raw_start,
                                            int raw_end, int nraw, int key_count, int window, int ratio,
                                            long long raw_floor) {
  const size_t n = (size_t)padded * S;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const int qpos = (int)(i / padded);
    const int kpos = (int)(i % padded);
    const int aq = pos_base + qpos;
    bool visible = false;
    if (kpos >= raw_prefix && kpos < raw_end) {
      const int ak = raw_start + kpos - raw_prefix;
      const long long lo = raw_floor > (long long)(aq - window + 1) ? raw_floor : (long long)(aq - window + 1);
      visible = ak <= aq && (long long)ak >= lo;
    } else if (kpos >= nraw && kpos < key_count) {
      visible = (kpos - nraw) < (aq + 1) / (ratio > 1 ? ratio : 1);
    }
    dst[i] = visible ? 0.0f : -INFINITY;
  }
}

// Indexer causal mask [score_rows, S]: compressed block k is visible to token t when k < min(ncompressed,
// (pos_base + t + 1) / ratio).
__global__ void dsv41_indexer_causal_kernel(float *dst, int score_rows, int S, int pos_base, int ncompressed,
                                            int ratio) {
  const size_t n = (size_t)score_rows * S;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(i / score_rows);
    const int kpos = (int)(i % score_rows);
    const int visible_blocks = (pos_base + t + 1) / ratio;
    dst[i] = kpos < (ncompressed < visible_blocks ? ncompressed : visible_blocks) ? 0.0f : -INFINITY;
  }
}
}  // namespace

extern "C" bool dsv41_attention_mask_launch(float *dst, int padded, int S, int pos_base, int raw_prefix, int raw_start,
                                            int raw_end, int nraw, int key_count, int window, int ratio,
                                            long long raw_floor, void *stream) {
  const size_t n = (size_t)padded * S;
  if (!n) return true;
  const int threads = 256;
  const int blocks = (int)std::min<size_t>(65535, (n + threads - 1) / threads);
  dsv41_attention_mask_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      dst, padded, S, pos_base, raw_prefix, raw_start, raw_end, nraw, key_count, window, ratio, raw_floor);
  return cudaGetLastError() == cudaSuccess;
}

extern "C" bool dsv41_indexer_causal_launch(float *dst, int score_rows, int S, int pos_base, int ncompressed, int ratio,
                                            void *stream) {
  const size_t n = (size_t)score_rows * S;
  if (!n || ratio < 1) return n == 0;
  const int threads = 256;
  const int blocks = (int)std::min<size_t>(65535, (n + threads - 1) / threads);
  dsv41_indexer_causal_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      dst, score_rows, S, pos_base, ncompressed, ratio);
  return cudaGetLastError() == cudaSuccess;
}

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
