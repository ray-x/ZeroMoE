#pragma once

#include "mlx_ops.hpp"

#include <cstddef>
#include <cstdint>

namespace zeromoe::mlx {

// Matrices in ggml's IQ formats, used as stored in the GGUF file. MLX has no
// such type, and converting to its 2- or 3-bit one would lose precision or
// enlarge the experts by half.
enum class IqType { IQ2_XXS = 16, IQ2_XS = 17, IQ1_S = 19, IQ1_M = 29 };

bool is_iq_type(uint32_t ggml_type);
size_t iq_row_bytes(IqType type, int columns); // columns: a multiple of 256

// Decodes `columns` values, the reference for the Metal kernel.
void iq_decode_row(IqType type, const uint8_t *src, float *dst, int columns);

// For each pair p: out[p] = matrices[which[p]] * x[token[p]].
//   matrices  [n, rows, iq_row_bytes(columns)], uint8
//   x         [tokens, columns], converted to float32
//   token, which  [pairs], uint32
// Returns [pairs, rows], float32. Lazy on the GPU; on MLX's CPU device the
// indices and matrices are evaluated and decoded on the spot.
mx::array iq_gather_mm(IqType type, const mx::array &matrices,
                       const mx::array &x, const mx::array &token,
                       const mx::array &which);

} // namespace zeromoe::mlx
