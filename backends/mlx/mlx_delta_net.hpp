#pragma once

#include "mlx_ops.hpp"

#include <utility>

namespace zeromoe::mlx {

// Gated delta net (ggml_gated_delta_net). With D the head width, for each token
// and value head h, on the state S[h] of D x D:
//   S *= exp(gate);  S += beta * (v - S k) k^T;  out = S q / sqrt(D)
//   q, k   [tokens, key heads, D]; value head h uses key head h % key heads
//   v      [tokens, heads, D],  gate, beta  [tokens, heads]
//   state  [heads, D, D], rows along v
// All float32. Returns out [tokens, heads, D] and the state after the last token.
std::pair<mx::array, mx::array>
gated_delta_net(const mx::array &q, const mx::array &k, const mx::array &v,
                const mx::array &gate, const mx::array &beta,
                const mx::array &state);

} // namespace zeromoe::mlx
