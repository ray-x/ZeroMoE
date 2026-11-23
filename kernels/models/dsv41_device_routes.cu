// dsv41_device_routes.cu -- DeepSeek-V4.1 decode expert routing on the device (no host split per layer).
//
// The GPU router's top-k ids are mapped to cache slots through two device tables:
//   fwd[layer * n_experts + expert] = (pool << 24) | slot, or -1        (forward: where the expert was last placed)
//   tag[pool][slot]                 = layer * n_experts + expert, or -1  (reverse: who occupies the slot now)
// A route is a hit only when both agree, so a forward entry left stale by an eviction becomes a miss by itself.
// Misses are posted to a request ring in mapped host memory; one thread spins until the host miss server has
// uploaded the experts and rewritten both tables, then the tables are read again. The output is the payload the
// host routes node used to produce: per pool, topk slot ids (as float, -1 = not this pool) then topk weights.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

#include "dsv41_device_routes.h"

namespace {

__device__ __forceinline__ int ld_volatile(const int *p) { return *reinterpret_cast<const volatile int *>(p); }

__global__ void dsv41_route_map_kernel(const int32_t *ids, const float *weights, int n_routes, int topk, int layer,
                                       int n_experts, const int32_t *fwd, const Dsv41RouteTags tags, int n_pools,
                                       Dsv41MissRing *ring, int32_t *seq_counter, Dsv41UseLog *use_log,
                                       unsigned long long *use_counter, float *out, int width) {
  __shared__ int miss_n;
  __shared__ int need_retry;
  __shared__ unsigned long long use_base;
  const int t = threadIdx.x;
  if (t == 0) {
    miss_n = 0;
    need_retry = 0;
    use_base = atomicAdd(use_counter, (unsigned long long)n_routes);
  }
  __syncthreads();
  if (t < n_routes)
    use_log->keys[(use_base + t) & (DSV41_USE_LOG_SIZE - 1)] = layer * n_experts + ids[t];
  __threadfence_system();
  __syncthreads();
  if (t == 0) *reinterpret_cast<volatile long long *>(&use_log->head) = (long long)(use_base + n_routes);
  int pool = -1, slot = -1, expert = -1;
  if (t < n_routes) {
    expert = ids[t];
    const int key = layer * n_experts + expert;
    const int code = ld_volatile(fwd + key);
    if (code >= 0) {
      const int b = code >> 24, s = code & 0xffffff;
      if (b < n_pools && ld_volatile(tags.tag[b] + s) == key) { pool = b; slot = s; }
    }
    if (pool < 0) atomicAdd(&miss_n, 1);
  }
  __syncthreads();
  if (miss_n > 0) {
    if (t < n_routes && t < DSV41_MISS_RING_MAX) {
      ring->experts[t] = expert;
      ring->miss[t] = pool < 0 ? 1 : 0;
    }
    __syncthreads();
    if (t == 0) {
      const int seq = atomicAdd(seq_counter, 1) + 1;
      ring->layer = layer;
      ring->n = n_routes < DSV41_MISS_RING_MAX ? n_routes : DSV41_MISS_RING_MAX;
      __threadfence_system();
      *reinterpret_cast<volatile int *>(&ring->seq) = seq;
      __threadfence_system();
      while (*reinterpret_cast<volatile int *>(&ring->done) != seq) {
      }
      __threadfence_system();
    }
    __syncthreads();
    if (t < n_routes && pool < 0) {
      const int key = layer * n_experts + expert;
      const int code = ld_volatile(fwd + key);
      if (code >= 0) {
        const int b = code >> 24, s = code & 0xffffff;
        if (b < n_pools && ld_volatile(tags.tag[b] + s) == key) { pool = b; slot = s; }
      }
      if (pool < 0) need_retry = 1;
    }
    __syncthreads();
    if (t == 0 && need_retry) atomicAdd(&ring->unresolved, 1);
  }
  if (t < n_routes) {
    const int tok = t / topk, k = t % topk;
    float *row = out + (size_t)tok * width;
    const float w = weights[t];
    for (int b = 0; b < n_pools; ++b) {
      row[b * 2 * topk + k] = b == pool ? (float)slot : -1.0f;
      row[b * 2 * topk + topk + k] = b == pool ? w : 0.0f;
    }
  }
}

}  // namespace

extern "C" bool dsv41_route_map_launch(const int32_t *ids, const float *weights, int n_routes, int topk, int layer,
                                       int n_experts, const int32_t *fwd, Dsv41RouteTags tags, int n_pools,
                                       Dsv41MissRing *ring_device, int32_t *seq_counter, Dsv41UseLog *use_log_device,
                                       unsigned long long *use_counter, float *out, int width, void *stream) {
  if (n_routes <= 0 || n_routes > DSV41_MISS_RING_MAX || n_pools <= 0 || n_pools > DSV41_ROUTE_MAX_POOLS) return false;
  dsv41_route_map_kernel<<<1, DSV41_MISS_RING_MAX, 0, static_cast<cudaStream_t>(stream)>>>(
      ids, weights, n_routes, topk, layer, n_experts, fwd, tags, n_pools, ring_device, seq_counter, use_log_device,
      use_counter, out, width);
  return cudaGetLastError() == cudaSuccess;
}

// Copies n floats from mapped pinned host memory into device memory with a kernel (no copy engine): used for the
// prefill route payload, which must not queue behind the next layer's expert prefetch on the copy engine.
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
