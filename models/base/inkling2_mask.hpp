#pragma once

#include "ggml.h"

#include <cstdint>

namespace inkling2 {

// Host reference for the fused relative-bias mask builder.
//
// The graph currently builds the per-head attention mask in four passes: project
// the relative table (`mul_mat`), subtract the per-query sinks, make the result
// batch-contiguous (`cont(permute)`), gather one row per (key, query) pair,
// add the causal/sliding-window mask and cast to F16. A fused kernel can do the
// last four in one pass - read the projected table, subtract the sink, add the
// mask, write F16 - which removes the permute copy and the F32 intermediate.
//
// This function is the exact specification of that kernel, element for element
// and in the same order: (table - sink) + mask, then round to F16. It exists so
// the fused kernel can be checked bit for bit against the current path (see
// tests/test_inkling2_attention.cpp) instead of against a tolerance.
//
// Layouts (GGML, fastest dimension first):
//   table     [rows, heads, tokens]   projected bias, row index = distance
//   sinks     [heads, tokens]
//   positions [cells, tokens]         row index per (key cell, query)
//   mask      [cells, tokens]         0 or -inf
//   out       [cells, tokens, heads]  F16
inline void mask_build_reference(const float * table, int64_t rows,
                                 const float * sinks, const int32_t * positions,
                                 const float * mask, int64_t cells, int64_t tokens,
                                 int64_t heads, uint16_t * out) {
  for (int64_t token = 0; token < tokens; ++token) {
    for (int64_t head = 0; head < heads; ++head) {
      const float sink = sinks[head + heads * token];
      for (int64_t cell = 0; cell < cells; ++cell) {
        const int64_t distance = positions[cell + cells * token];
        const float bias = table[distance + rows * (head + heads * token)] - sink;
        const float value = bias + mask[cell + cells * token];
        out[cell + cells * (token + tokens * head)] = ggml_fp32_to_fp16(value);
      }
    }
  }
}

} // namespace inkling2
