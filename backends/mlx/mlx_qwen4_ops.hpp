#pragma once

#include "mlx_ops.hpp"

#include <utility>
#include <vector>

namespace zeromoe::mlx {

// Stages of a Qwen4 block, each one Metal kernel instead of 4 to 15 MLX
// operations: a token takes thousands of small dispatches otherwise, which cost
// more than the matrix products. T tokens, S streams of width D.
struct Qwen4Ops {
  int streams, width, key_heads, state, topk;
  float eps;
  bool plain = false; // MLX operations only; always so on MLX's CPU device

  // RMS norm per stream, times weight [S, D]. [T, S, D] -> float16 [T, S * D].
  mx::array stream_norm(const mx::array &h, const mx::array &weight) const;
  // Mean over the streams of x * sigmoid(gate). -> float16 [T, D].
  mx::array stream_mean(const mx::array &x, const mx::array &gate) const;
  // Causal depthwise convolution of the first C columns of `mixed` over time,
  // SiLU, then unit length for the query and key heads.
  // history [taps - 1, C], kernel [taps, C]. Returns [T, C] and the new history.
  std::pair<mx::array, mx::array> convolve(const mx::array &history,
                                           const mx::array &mixed,
                                           const mx::array &kernel) const;
  struct Route {
    mx::array ids, weights, shared; // [T, k] uint32, [T, k], [T, 1]
  };
  // scores [T, experts + 1]: router logits, then the shared expert's gate logit.
  Route route(const mx::array &scores) const;
  // h + out * 2 sigmoid(inject / S) per stream; `low` [T, rank + S] ends with
  // the inject logits.
  mx::array add(const mx::array &h, const mx::array &out, const mx::array &low) const;
  // The same with out = sum over k of routed [T * k, D] * weights + shared
  // expert output * its gate.
  mx::array add_experts(const mx::array &h, const mx::array &routed, const Route &route,
                        const mx::array &shared, const mx::array &low) const;

private:
  bool use_plain() const;
};

// Calls f, on the GPU with its element-wise operations fused.
using ArrayFunction = std::vector<mx::array> (*)(const std::vector<mx::array> &);
std::vector<mx::array> fused(ArrayFunction f, const std::vector<mx::array> &in);

} // namespace zeromoe::mlx
