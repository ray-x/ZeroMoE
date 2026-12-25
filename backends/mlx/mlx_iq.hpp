#pragma once

#include "mlx_ops.hpp"

#include <cstddef>
#include <cstdint>

namespace zeromoe::mlx {

// Matrices in ggml's IQ formats, used as stored in the GGUF file. MLX has no
// such type, and converting to its 2- or 3-bit one would lose precision or
// enlarge the experts by half.
enum class IqType {
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ2_S = 22,
  IQ1_M = 29
};

bool is_iq_type(uint32_t ggml_type);
size_t iq_row_bytes(IqType type, int columns); // columns: a multiple of 256

// Decodes `columns` values, the reference for the Metal kernel.
void iq_decode_row(IqType type, const uint8_t *src, float *dst, int columns);

// Products of stacked matrices with chosen rows of x. For each i:
//   out[place[i]] = A[which[i]] * x[token[i]], and with `second` given
//   out[place[i]] = silu(A[which[i]] * x[token[i]]) * (B[which[i]] * x[token[i]])
// Equal neighbours in `which` share the decoding, so sort it for large batches.
//   first, second  [n, rows, iq_row_bytes(columns)], uint8, same type
//   x              [tokens, columns], half or float32
//   token, which, place  [pairs], uint32; place is a permutation
// Returns [pairs, rows], float32. Lazy on the GPU; on MLX's CPU device the
// inputs are evaluated and decoded on the spot.
mx::array iq_products(IqType type, const mx::array &first,
                      const std::optional<mx::array> &second, const mx::array &x,
                      const mx::array &token, const mx::array &which,
                      const mx::array &place);

} // namespace zeromoe::mlx
