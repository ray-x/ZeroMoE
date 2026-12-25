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
  const uint tokens = q_shape[0], heads = v_shape[1], key_heads = q_shape[1];
  const uint first = lane * N;
  float s[N];
  const device float *old = state + (head * D + row) * D + first;
  for (int j = 0; j < N; ++j)
    s[j] = old[j];
  const device float *qt = q + (head % key_heads) * D + first;
  const device float *kt = k + (head % key_heads) * D + first;
  for (uint t = 0; t < tokens; ++t) {
    const float decay = exp(gate[t * heads + head]);
    float sk = 0;
    for (int j = 0; j < N; ++j) {
      s[j] *= decay;
      sk += s[j] * kt[j];
    }
    const float d = (v[(t * heads + head) * D + row] - simd_sum(sk)) *
                    beta[t * heads + head];
    float y = 0;
    for (int j = 0; j < N; ++j) {
      s[j] += kt[j] * d;
      y += s[j] * qt[j];
    }
    y = simd_sum(y);
    if (lane == 0)
      out[(t * heads + head) * D + row] = y * (1.0f / sqrt(float(D)));
    qt += key_heads * D;
    kt += key_heads * D;
  }
  device float *kept = next + (head * D + row) * D + first;
  for (int j = 0; j < N; ++j)
    kept[j] = s[j];
)";

std::pair<mx::array, mx::array> on_cpu(std::vector<mx::array> in) {
  for (mx::array &a : in)
    a = mx::contiguous(a);
  mx::eval(in);
  const int tokens = in[2].shape(0), heads = in[2].shape(1), width = in[2].shape(2);
  const int key_heads = in[0].shape(1);
  const auto at = [](int a, int b, int n) { return size_t(a) * size_t(n) + size_t(b); };
  std::vector<float> s(in[5].data<float>(), in[5].data<float>() + in[5].size());
  std::vector<float> out(in[2].size());
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < width; ++r) {
      float *row = s.data() + at(int(at(h, r, width)), 0, width);
      for (int t = 0; t < tokens; ++t) {
        const size_t th = at(t, h, heads);
        const size_t kh = at(t, h % key_heads, key_heads) * size_t(width);
        const float *qt = in[0].data<float>() + kh, *kt = in[1].data<float>() + kh;
        const float decay = std::exp(in[3].data<float>()[th]);
        float sk = 0, y = 0;
        for (int j = 0; j < width; ++j)
          sk += (row[j] *= decay) * kt[j];
        const float d = (in[2].data<float>()[th * size_t(width) + size_t(r)] - sk) *
                        in[4].data<float>()[th];
        for (int j = 0; j < width; ++j)
          y += (row[j] += kt[j] * d) * qt[j];
        out[th * size_t(width) + size_t(r)] = y / std::sqrt(float(width));
      }
    }
  return {mx::array(out.begin(), in[2].shape(), mx::float32),
          mx::array(s.begin(), in[5].shape(), mx::float32)};
}

} // namespace

std::pair<mx::array, mx::array>
gated_delta_net(const mx::array &q, const mx::array &k, const mx::array &v,
                const mx::array &gate, const mx::array &beta,
                const mx::array &state) {
  const int heads = v.shape(1), width = v.shape(2);
  if (width % 32 != 0 || heads % q.shape(1) != 0 || q.shape() != k.shape())
    throw std::runtime_error("unsupported shape for the delta net");
  if (mx::default_device().type != mx::Device::gpu)
    return on_cpu({q, k, v, gate, beta, state});
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "zeromoe_gated_delta_net", {"q", "k", "v", "gate", "beta", "state"},
      {"out", "next"}, kSource);
  std::vector<mx::array> r =
      kernel({q, k, v, gate, beta, state}, {v.shape(), state.shape()},
             {mx::float32, mx::float32}, std::make_tuple(32 * width, heads, 1),
             std::make_tuple(32, 1, 1), {{"D", width}}, std::nullopt, false, {});
  return {r[0], r[1]};
}

} // namespace zeromoe::mlx
