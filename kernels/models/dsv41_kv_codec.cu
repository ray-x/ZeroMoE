// Encode -> decode of DeepSeek V4.1 attention keys (models/deepseek/dsv41_kv_codec.hpp): one thread
// per group of 128 values.
#include "dsv41_kv_codec.hpp"

#include <cuda_runtime.h>

using zeromoe::dsv41::kKvGroup;
using zeromoe::dsv41::KvFormat;

namespace {
__global__ void dsv41_kv_roundtrip(float *dst, const float *src, int d, long long groups,
                                   int per_row, int format) {
  const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= groups) return;
  const int g = (int)(k % per_row) * kKvGroup;
  const long long at = k / per_row * d + g;
  zeromoe::dsv41::kv_roundtrip_group(src + at, dst + at, d - g < kKvGroup ? d - g : kKvGroup,
                                     static_cast<KvFormat>(format));
}
}  // namespace

bool dsv41_kv_roundtrip_launch(float *dst, const float *src, int d, long long rows, int format,
                               void *stream) {
  if (!dst || !src || rows <= 0 || format < 0 || format >= zeromoe::dsv41::kKvFormats ||
      !zeromoe::dsv41::kv_format_supports(static_cast<KvFormat>(format), d))
    return false;
  constexpr int threads = 64;
  const int per_row = (d + kKvGroup - 1) / kKvGroup;
  const long long groups = rows * per_row;
  dsv41_kv_roundtrip<<<(unsigned)((groups + threads - 1) / threads), threads, 0,
                       static_cast<cudaStream_t>(stream)>>>(dst, src, d, groups, per_row, format);
  return cudaGetLastError() == cudaSuccess;
}
