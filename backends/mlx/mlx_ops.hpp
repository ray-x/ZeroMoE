#pragma once

#include "mlx/mlx.h"

#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace zeromoe::mlx {

inline mx::Shape shape_of(std::initializer_list<int64_t> dims) {
  mx::Shape out;
  out.reserve(dims.size());
  for (const int64_t d : dims)
    out.push_back(static_cast<mx::ShapeElem>(d));
  return out;
}

inline mx::Shape shape_of(const std::vector<int64_t> &dims) {
  mx::Shape out;
  out.reserve(dims.size());
  for (const int64_t d : dims)
    out.push_back(static_cast<mx::ShapeElem>(d));
  return out;
}

inline mx::array empty_array() { return mx::array(0.0f, mx::float32); }

inline mx::array astype(const mx::array &a, mx::Dtype dtype) {
  return mx::astype(a, dtype);
}

inline mx::array rms_norm(const mx::array &x,
                          const std::optional<mx::array> &weight, float eps) {
  return mx::fast::rms_norm(x, weight, eps);
}

// Slice one axis with unit stride and return a contiguous array.  The
// quantized kernels and the per-expert split benefit from contiguous rows;
// the explicit copy keeps the result out of later fused graphs.
inline mx::array slice_axis(const mx::array &a, int axis, int start, int stop) {
  std::vector<int> lo(static_cast<size_t>(a.ndim()), 0);
  std::vector<int> hi;
  hi.reserve(static_cast<size_t>(a.ndim()));
  for (int i = 0; i < static_cast<int>(a.ndim()); ++i)
    hi.push_back(static_cast<int>(a.shape(i)));
  const int normal_axis = axis < 0 ? axis + static_cast<int>(a.ndim()) : axis;
  lo[static_cast<size_t>(normal_axis)] = start;
  hi[static_cast<size_t>(normal_axis)] = stop;
  std::vector<int> strides(static_cast<size_t>(a.ndim()), 1);
  mx::Shape start_shape;
  mx::Shape stop_shape;
  mx::Shape stride_shape;
  for (size_t i = 0; i < lo.size(); ++i) {
    start_shape.push_back(lo[i]);
    stop_shape.push_back(hi[i]);
    stride_shape.push_back(strides[i]);
  }
  auto out = mx::slice(a, start_shape, stop_shape, stride_shape);
  return mx::contiguous(out);
}

struct MlxQuantizedWeight {
  mx::array weight = empty_array();
  mx::array scales = empty_array();
  mx::array biases = empty_array();
  bool has_biases = false;
  int rows = 0;
  int in_dims = 0;
  int group_size = 64;
  int bits = 4;
  std::string mode = "affine";

  MlxQuantizedWeight() = default;

  MlxQuantizedWeight(mx::array w, mx::array s, mx::array b, int r, int in,
                     int g, int bs, std::string m)
      : weight(std::move(w)), scales(std::move(s)), biases(std::move(b)),
        has_biases(biases.ndim() > 0), rows(r), in_dims(in), group_size(g),
        bits(bs), mode(std::move(m)) {}

  bool valid() const { return rows > 0 && weight.size() != 0; }

  MlxQuantizedWeight slice_rows(int begin, int end) const {
    MlxQuantizedWeight out = *this;
    out.weight = slice_axis(weight, 0, begin, end);
    out.scales = slice_axis(scales, 0, begin, end);
    if (has_biases)
      out.biases = slice_axis(biases, 0, begin, end);
    out.rows = end - begin;
    return out;
  }
};

inline mx::array qmatmul(const mx::array &x, const MlxQuantizedWeight &q) {
  return mx::quantized_matmul(
      x, q.weight, q.scales,
      q.has_biases ? std::optional<mx::array>(q.biases) : std::nullopt,
      /*transpose=*/true, q.group_size, q.bits, q.mode);
}

// The window_size parameter was added in front of mask_mode in newer MLX.
template <class A>
mx::array scaled_attention(const A &q, const A &k, const A &v, float scale,
                           const std::string &mode,
                           const std::optional<A> &mask = std::nullopt) {
  if constexpr (requires {
                  mx::fast::scaled_dot_product_attention(q, k, v, scale, mode, mask);
                })
    return mx::fast::scaled_dot_product_attention(q, k, v, scale, mode, mask);
  else
    return mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, mode, mask);
}

} // namespace zeromoe::mlx
