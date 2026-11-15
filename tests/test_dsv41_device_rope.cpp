// Same-input device-context epilogue vs the unchanged host inverse RoPE.
#include "rope.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" void launch_dsv41_rope_apply(float *, const float *, const float *,
    int, int, int, int, int, cudaStream_t);

struct DeviceBuffer {
  float *data = nullptr;
  explicit DeviceBuffer(size_t bytes) { cudaMalloc(&data, bytes); }
  ~DeviceBuffer() { if (data) cudaFree(data); }
};

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("SKIP: CUDA device required");
    return 77;
  }
  unsigned random = 123456789;
  size_t cases = 0, elements = 0;
  for (int rope : {32, 64, 128, 512})
  for (int heads : {1, 8, 64})
  for (float theta : {10000.0f, 160000.0f})
  for (int mode = 0; mode < 3; ++mode)
  for (int pos : {0, 1, 2, 3, 16, 959, 4096, 131071}) {
    constexpr int nope = 448;
    const int width = nope + rope;
    const size_t count = static_cast<size_t>(heads) * width;
    std::vector<float> input(count), reference, actual(count);
    for (auto &v : input) {
      random ^= random << 13; random ^= random >> 17; random ^= random << 5;
      v = (float(random % 200001) - 100000.0f) / 10000.0f;
    }
    // Signed zeros and tiny finite values exercise the real IEEE boundary.
    const float edge[] = {0.0f, -0.0f, 1.0e-30f, -1.0e-30f, 1.0f, -1.0f};
    for (int j = 0; j < 6; ++j) input[nope + j] = edge[j];
    reference = input;
    const float ext = mode ? 1.0f : 0.0f;
    const float freq = mode == 1 ? 1.0f / 16.0f : mode == 2 ? 0.125f : 1.0f;
    const int original_context = mode == 1 ? 65536 : 4096;
    const bool v4 = mode != 2;
    std::vector<float> cos(rope / 2), sin(rope / 2);
    rope_yarn_inverse_table(cos.data(), sin.data(), rope, pos, theta,
        ext, freq, 1.0f, 1.0f, original_context, v4);
    for (int h = 0; h < heads; ++h)
      rope_yarn_inplace_inverse(reference.data() + h * width + nope,
          rope, pos, theta, ext, freq, 1.0f, 1.0f, original_context, v4);
    DeviceBuffer values(count * sizeof(float)), table(rope * sizeof(float));
    if (!values.data || !table.data) return 2;
    if (cudaMemcpy(values.data, input.data(), count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(table.data, cos.data(), cos.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(table.data + rope / 2, sin.data(), sin.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
      return 2;
    launch_dsv41_rope_apply(values.data, table.data, table.data + rope / 2,
                            heads, width, nope, rope, 1, nullptr);
    if (cudaMemcpy(actual.data(), values.data, count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
      return 2;
    if (std::memcmp(reference.data(), actual.data(), count * sizeof(float))) {
      for (size_t i = 0; i < count; ++i)
        if (std::memcmp(&reference[i], &actual[i], sizeof(float))) {
          std::fprintf(stderr, "FAIL rope=%d heads=%d mode=%d pos=%d element=%zu host=%.9g device=%.9g\n",
                       rope, heads, mode, pos, i, reference[i], actual[i]);
          break;
        }
      return 1;
    }
    ++cases; elements += count;
  }
  std::printf("PASS: %zu same-input cases, %zu elements bit-identical to host inverse RoPE\n", cases, elements);
  return 0;
}
