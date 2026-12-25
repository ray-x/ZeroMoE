#include "mlx_qwen4_ops.hpp"

#include <cmath>
#include <functional>
#include <map>
#include <string>

namespace zeromoe::mlx {
namespace {

const char *const kNorm = R"(
  constexpr int N = D / 256;
  const uint i = thread_position_in_threadgroup.x * N;
  const uint at = threadgroup_position_in_grid.x * D;
  threadgroup float parts[8];
  float v[N], sum = 0;
  for (int j = 0; j < N; ++j) {
    v[j] = h[at + i + j];
    sum += v[j] * v[j];
  }
  parts[simdgroup_index_in_threadgroup] = simd_sum(sum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0;
  for (int j = 0; j < 8; ++j)
    sum += parts[j];
  const float scale = rsqrt(sum / D + eps);
  const uint w = (threadgroup_position_in_grid.x % S) * D + i;
  for (int j = 0; j < N; ++j)
    out[at + i + j] = half(v[j] * scale * weight[w + j]);
)";

const char *const kMean = R"(
  const uint d = thread_position_in_grid.x, at = thread_position_in_grid.y * (S * D) + d;
  float sum = 0;
  for (uint s = 0; s < S; ++s)
    sum += float(x[at + s * D]) / (1.0f + exp(-float(gate[at + s * D])));
  out[thread_position_in_grid.y * D + d] = half(sum * (1.0f / S));
)";

const char *const kConvolve = R"(
  constexpr int N = D / 32;
  const int t = threadgroup_position_in_grid.y, tokens = mixed_shape[0];
  const int group = threadgroup_position_in_grid.x, columns = mixed_shape[1];
  const int c = group * D + thread_index_in_simdgroup * N;
  float y[N], sum = 0;
  for (int j = 0; j < N; ++j) {
    y[j] = 0;
    for (int i = 0; i < TAPS; ++i) {
      const int from = t + i - (TAPS - 1);
      const float v = from < 0 ? history[(t + i) * C + c + j]
                               : float(mixed[from * columns + c + j]);
      y[j] += v * weight[i * C + c + j];
    }
    y[j] = y[j] / (1.0f + exp(-y[j]));
    sum += y[j] * y[j];
  }
  float scale = 1;
  if (group < 2 * KEY_HEADS)
    scale = rsqrt(simd_sum(sum) / D + eps / D) * (1.0f / sqrt(float(D)));
  for (int j = 0; j < N; ++j)
    out[t * C + c + j] = y[j] * scale;
  if (t == 0)
    for (int r = 0; r < TAPS - 1; ++r) {
      const int from = tokens - (TAPS - 1) + r;
      for (int j = 0; j < N; ++j)
        next[r * C + c + j] = from < 0 ? history[(tokens + r) * C + c + j]
                                       : float(mixed[from * columns + c + j]);
    }
)";

const char *const kRoute = R"(
  const uint t = thread_position_in_grid.x, n = scores_shape[1] - 1;
  const device float *row = scores + t * (n + 1);
  float best[K];
  uint id[K];
  for (uint k = 0; k < K; ++k) {
    best[k] = -INFINITY;
    id[k] = 0;
  }
  for (uint e = 0; e < n; ++e) {
    const float v = row[e];
    if (!(v > best[K - 1]))
      continue;
    uint k = K - 1;
    for (; k > 0 && v > best[k - 1]; --k) {
      best[k] = best[k - 1];
      id[k] = id[k - 1];
    }
    best[k] = v;
    id[k] = e;
  }
  float p[K], sum = 0;
  for (uint k = 0; k < K; ++k)
    sum += p[k] = exp(best[k] - best[0]);
  for (uint k = 0; k < K; ++k) {
    ids[t * K + k] = id[k];
    weights[t * K + k] = p[k] / sum;
  }
  shared[t] = 1.0f / (1.0f + exp(-row[n]));
)";

const char *const kAdd = R"(
  const uint d = thread_position_in_grid.x, t = thread_position_in_grid.y;
#ifdef EXPERTS
  float v = float(extra[t * D + d]) * shared[t];
  for (uint k = 0; k < K; ++k)
    v += block[(t * K + k) * D + d] * weights[t * K + k];
#else
  const float v = block[t * D + d];
#endif
  const uint columns = low_shape[1];
  for (uint s = 0; s < S; ++s) {
    const float inject = float(low[t * columns + columns - S + s]) * (1.0f / S);
    const uint at = (t * S + s) * D + d;
    out[at] = h[at] + v * (2.0f / (1.0f + exp(-inject)));
  }
)";

mx::array sigmoid_product(const mx::array &x) { return mx::multiply(x, mx::sigmoid(x)); }

mx::array rows(const mx::array &a, int from, int to) {
  return mx::slice(a, mx::Shape{from, 0}, mx::Shape{to, a.shape(1)});
}
mx::array columns(const mx::array &a, int from, int to) {
  return mx::slice(a, mx::Shape{0, from}, mx::Shape{a.shape(0), to});
}

} // namespace

bool Qwen4Ops::use_plain() const {
  return plain || mx::default_device().type != mx::Device::gpu;
}

mx::array Qwen4Ops::stream_norm(const mx::array &h, const mx::array &weight) const {
  const mx::Shape flat{h.shape(0), streams * width};
  if (use_plain() || width % 256 != 0)
    return mx::astype(mx::reshape(mx::multiply(mx::fast::rms_norm(h, std::nullopt, eps),
                                               weight), flat),
                      mx::float16);
  static const auto kernel = mx::fast::metal_kernel(
      "zeromoe_stream_norm", {"h", "weight", "eps"}, {"out"}, kNorm);
  return kernel({h, weight, mx::array(eps)}, {flat}, {mx::float16},
                std::make_tuple(256 * h.shape(0) * streams, 1, 1),
                std::make_tuple(256, 1, 1), {{"S", streams}, {"D", width}}, std::nullopt,
                false, {})[0];
}

mx::array Qwen4Ops::stream_mean(const mx::array &x, const mx::array &gate) const {
  const int n = x.shape(0);
  if (use_plain()) {
    const auto wide = [](const mx::array &a) { return mx::astype(a, mx::float32); };
    return mx::astype(
        mx::multiply(mx::sum(mx::reshape(mx::multiply(wide(x), mx::sigmoid(wide(gate))),
                                         {n, streams, width}), 1),
                     mx::array(1.0f / float(streams))),
        mx::float16);
  }
  static const auto kernel =
      mx::fast::metal_kernel("zeromoe_stream_mean", {"x", "gate"}, {"out"}, kMean);
  return kernel({x, gate}, {mx::Shape{n, width}}, {mx::float16}, std::make_tuple(width, n, 1),
                std::make_tuple(256, 1, 1), {{"S", streams}, {"D", width}}, std::nullopt,
                false, {})[0];
}

std::pair<mx::array, mx::array> Qwen4Ops::convolve(const mx::array &history,
                                                   const mx::array &mixed,
                                                   const mx::array &kernel) const {
  const int n = mixed.shape(0), taps = kernel.shape(0), c = kernel.shape(1);
  if (use_plain() || state % 32 != 0) {
    const mx::array all = mx::concatenate(
        {history, mx::astype(columns(mixed, 0, c), mx::float32)}, 0);
    mx::array sum = mx::multiply(rows(all, 0, n), rows(kernel, 0, 1));
    for (int i = 1; i < taps; ++i)
      sum = mx::add(sum, mx::multiply(rows(all, i, i + n), rows(kernel, i, i + 1)));
    sum = sigmoid_product(sum);
    const int keys = 2 * key_heads * state;
    const mx::array unit = mx::multiply(
        mx::fast::rms_norm(mx::reshape(columns(sum, 0, keys), {n, 2 * key_heads, state}),
                           std::nullopt, eps / float(state)),
        mx::array(1.0f / std::sqrt(float(state))));
    return {mx::concatenate({mx::reshape(unit, {n, keys}), columns(sum, keys, c)}, 1),
            mx::contiguous(rows(all, n, all.shape(0)))};
  }
  static const auto fn = mx::fast::metal_kernel(
      "zeromoe_qkv_convolution", {"history", "mixed", "weight", "eps"}, {"out", "next"},
      kConvolve);
  const auto r = fn({history, mixed, kernel, mx::array(eps)},
                    {mx::Shape{n, c}, history.shape()}, {mx::float32, mx::float32},
                    std::make_tuple(32 * (c / state), n, 1), std::make_tuple(32, 1, 1),
                    {{"C", c}, {"D", state}, {"TAPS", taps}, {"KEY_HEADS", key_heads}},
                    std::nullopt, false, {});
  return {r[0], r[1]};
}

Qwen4Ops::Route Qwen4Ops::route(const mx::array &scores) const {
  const int n = scores.shape(0), experts = scores.shape(1) - 1;
  if (use_plain()) {
    const mx::array p = mx::softmax(columns(scores, 0, experts), -1, true);
    const mx::array ids =
        columns(mx::argpartition(mx::negative(p), topk - 1, -1), 0, topk);
    const mx::array picked = mx::take_along_axis(p, ids, -1);
    return {mx::astype(ids, mx::uint32),
            mx::divide(picked, mx::maximum(mx::sum(picked, -1, true), mx::array(1e-12f))),
            mx::sigmoid(columns(scores, experts, experts + 1))};
  }
  static const auto kernel = mx::fast::metal_kernel(
      "zeromoe_route", {"scores"}, {"ids", "weights", "shared"}, kRoute);
  const auto r = kernel({scores}, {mx::Shape{n, topk}, mx::Shape{n, topk}, mx::Shape{n, 1}},
                        {mx::uint32, mx::float32, mx::float32}, std::make_tuple(n, 1, 1),
                        std::make_tuple(1, 1, 1), {{"K", topk}}, std::nullopt, false, {});
  return {r[0], r[1], r[2]};
}

mx::array Qwen4Ops::add(const mx::array &h, const mx::array &out, const mx::array &low) const {
  const int n = h.shape(0);
  if (use_plain()) {
    const mx::array inject = mx::multiply(
        mx::astype(columns(low, low.shape(1) - streams, low.shape(1)), mx::float32),
        mx::array(1.0f / float(streams)));
    const mx::array w = mx::multiply(mx::sigmoid(inject), mx::array(2.0f));
    return mx::add(h, mx::multiply(mx::expand_dims(mx::astype(out, mx::float32), 1),
                                   mx::expand_dims(w, -1)));
  }
  static const auto kernel =
      mx::fast::metal_kernel("zeromoe_stream_add", {"h", "block", "low"}, {"out"}, kAdd);
  return kernel({h, out, low}, {h.shape()}, {mx::float32}, std::make_tuple(width, n, 1),
                std::make_tuple(256, 1, 1), {{"S", streams}, {"D", width}}, std::nullopt,
                false, {})[0];
}

mx::array Qwen4Ops::add_experts(const mx::array &h, const mx::array &routed,
                                const Route &route, const mx::array &shared,
                                const mx::array &low) const {
  const int n = h.shape(0);
  if (use_plain())
    return add(h,
               mx::add(mx::sum(mx::multiply(mx::reshape(routed, {n, topk, width}),
                                            mx::expand_dims(route.weights, -1)), 1),
                       mx::multiply(mx::astype(shared, mx::float32), route.shared)),
               low);
  static const auto kernel = mx::fast::metal_kernel(
      "zeromoe_stream_add_experts", {"h", "block", "low", "weights", "extra", "shared"},
      {"out"}, kAdd, "#define EXPERTS\n");
  return kernel({h, routed, low, route.weights, shared, route.shared}, {h.shape()},
                {mx::float32}, std::make_tuple(width, n, 1), std::make_tuple(256, 1, 1),
                {{"S", streams}, {"D", width}, {"K", topk}}, std::nullopt, false, {})[0];
}

std::vector<mx::array> fused(ArrayFunction f, const std::vector<mx::array> &in) {
  if (mx::default_device().type != mx::Device::gpu)
    return f(in);
  static std::map<ArrayFunction,
                  std::function<std::vector<mx::array>(const std::vector<mx::array> &)>>
      made;
  auto it = made.find(f);
  if (it == made.end())
    it = made.emplace(f, mx::compile(f)).first;
  return it->second(in);
}

} // namespace zeromoe::mlx
