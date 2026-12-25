#include "mlx_delta_net.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace zeromoe::mlx {
namespace {

// One SIMD group owns one state row; its 32 threads split the columns.
const char *const kSource = R"(
  constexpr int N = D / 32;
  const uint lane = thread_index_in_simdgroup;
  const uint row = threadgroup_position_in_grid.x;
  const uint head = threadgroup_position_in_grid.y;
  const uint tokens = qkv_shape[0], columns = qkv_shape[1], heads = state_shape[0];
  const uint first = lane * N;
  float s[N];
  const device float *old = state + (head * D + row) * D + first;
  for (int j = 0; j < N; ++j)
    s[j] = old[j];
  const device float *qt = qkv + (head % KEY_HEADS) * D + first;
  const device float *kt = qt + KEY_HEADS * D;
  const device float *vt = qkv + (2 * KEY_HEADS + head) * D + row;
  for (uint t = 0; t < tokens; ++t) {
    const float decay = exp(gate[t * heads + head]);
    float sk = 0;
    for (int j = 0; j < N; ++j) {
      s[j] *= decay;
      sk += s[j] * kt[j];
    }
    const float d = (*vt - simd_sum(sk)) *
                    beta[t * heads + head];
    float y = 0;
    for (int j = 0; j < N; ++j) {
      s[j] += kt[j] * d;
      y += s[j] * qt[j];
    }
    y = simd_sum(y);
    if (lane == 0)
      out[(t * heads + head) * D + row] = y * (1.0f / sqrt(float(D)));
    qt += columns;
    kt += columns;
    vt += columns;
  }
  device float *kept = next + (head * D + row) * D + first;
  for (int j = 0; j < N; ++j)
    kept[j] = s[j];
)";

std::pair<mx::array, mx::array> on_cpu(std::vector<mx::array> in, int key_heads) {
  for (mx::array &a : in)
    a = mx::contiguous(a);
  mx::eval(in);
  const size_t tokens = size_t(in[0].shape(0)), columns = size_t(in[0].shape(1));
  const size_t heads = size_t(in[3].shape(0)), width = size_t(in[3].shape(1));
  const size_t keys = size_t(key_heads);
  std::vector<float> s(in[3].data<float>(), in[3].data<float>() + in[3].size());
  std::vector<float> out(tokens * heads * width);
  for (size_t h = 0; h < heads; ++h)
    for (size_t r = 0; r < width; ++r) {
      float *row = s.data() + (h * width + r) * width;
      for (size_t t = 0; t < tokens; ++t) {
        const float *at = in[0].data<float>() + t * columns;
        const float *qt = at + h % keys * width, *kt = qt + keys * width;
        const float decay = std::exp(in[1].data<float>()[t * heads + h]);
        float sk = 0, y = 0;
        for (size_t j = 0; j < width; ++j)
          sk += (row[j] *= decay) * kt[j];
        const float d = (at[(2 * keys + h) * width + r] - sk) *
                        in[2].data<float>()[t * heads + h];
        for (size_t j = 0; j < width; ++j)
          y += (row[j] += kt[j] * d) * qt[j];
        out[(t * heads + h) * width + r] = y / std::sqrt(float(width));
      }
    }
  return {mx::array(out.begin(), shape_of({int64_t(tokens), int64_t(heads), int64_t(width)}),
                    mx::float32),
          mx::array(s.begin(), in[3].shape(), mx::float32)};
}

} // namespace

std::pair<mx::array, mx::array>
gated_delta_net(const mx::array &qkv, int key_heads, const mx::array &gate,
                const mx::array &beta, const mx::array &state) {
  const int heads = state.shape(0), width = state.shape(1);
  if (width % 32 != 0 || heads % key_heads != 0 ||
      qkv.shape(1) != (2 * key_heads + heads) * width)
    throw std::runtime_error("unsupported shape for the delta net");
  if (mx::default_device().type != mx::Device::gpu)
    return on_cpu({qkv, gate, beta, state}, key_heads);
  static const mx::fast::CustomKernelFunction kernel =
      mx::fast::metal_kernel("zeromoe_gated_delta_net", {"qkv", "gate", "beta", "state"},
                             {"out", "next"}, kSource);
  std::vector<mx::array> r = kernel(
      {qkv, gate, beta, state}, {mx::Shape{qkv.shape(0), heads, width}, state.shape()},
      {mx::float32, mx::float32}, std::make_tuple(32 * width, heads, 1),
      std::make_tuple(32, 1, 1), {{"D", width}, {"KEY_HEADS", key_heads}}, std::nullopt,
      false, {});
  return {r[0], r[1]};
}

} // namespace zeromoe::mlx
