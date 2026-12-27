#pragma once

// A CPU copy of IQ2_XXS / IQ2_S rows that needs no codebook lookup.
//
// Both types store the magnitude of 8 weights as an index into a codebook. The lookup (one scalar load per 8 weights) is
// most of the cost of their dot product. But every codebook entry is one of three magnitudes (8, 25, 43), so a weight is
// one sign bit and two magnitude bits. This copy keeps those as bit planes, which AVX-512 uses directly as masks, next to
// the block's original scales. It holds the same numbers: the dot product is bit-identical to ggml's (AVX2 and AVX-512
// kernels), tests/test_iq2_planes.cpp. 112 bytes for 256 weights, 3.5 bits per weight.

#include <cstddef>
#include <cstdint>

#include "ggml.h"

namespace zeromoe::iq2planes {

struct Block {            // 256 weights
  uint64_t negative[4];   // sign
  uint64_t mid[4];        // magnitude 25 instead of 8
  uint64_t high[4];       // magnitude 43
  uint8_t scales[8];      // 16 four-bit scales, one per 16 weights, low nibble first
  float d;                // the block's scale
};
static_assert(sizeof(Block) == 108 || sizeof(Block) == 112);

// This type has such a copy, and this CPU has the instructions (AVX-512 BW, VL, VNNI).
bool supported(ggml_type type);

constexpr size_t row_bytes(int64_t n) { return static_cast<size_t>(n / 256) * sizeof(Block); }

// `n` weights (a multiple of 256) from ggml's layout to this one.
void convert(ggml_type type, const void *src, Block *dst, int64_t n);

// out[r] = dot product of row r (row_bytes(n) apart) with one activation row quantized to Q8_K, for `rows` rows.
void dot(int n, float *out, const Block *weights, const void *q8k, int rows);

// ggml's quantize_row_q8_K with AVX-512, the same bytes.
void quantize_q8k(const float *x, void *q8k, int64_t n);

}  // namespace zeromoe::iq2planes
