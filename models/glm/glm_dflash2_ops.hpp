#pragma once

// DFlash2's learned two-tap grouped convolution, as ggml ops. Split out so the
// expression can be checked against a plain loop on the CPU backend
// (tests/test_dflash2_ops.cpp).
//
// hidden [D, B] (contiguous), coeff [2 * taps * groups, B] (the per-token
// kernel_projection output, laid out [side][tap][group]), base [D, taps, 2]
// F32. The group of channel c is c / group_size. out[t] = c0 * x[t] + c1 * x[t-1]
// with c_tap = coeff[side][tap][group(c)] + base[side][tap][c]; the previous-token
// tap sees zeros at t = 0 (the anchor), so it never crosses a block boundary.

#include "ggml.h"

inline ggml_tensor *dflash2_grouped_conv(ggml_context *ctx, ggml_tensor *hidden, ggml_tensor *coeff,
                                         ggml_tensor *base, int side, int B, int group_size,
                                         int kernel) {
  const int64_t gs = group_size, ng = hidden->ne[0] / gs, taps = kernel;
  ggml_tensor *blocks = ggml_reshape_3d(ctx, hidden, gs, ng, B);
  ggml_tensor *delta = ggml_view_4d(ctx, coeff, 1, ng, taps, B, coeff->nb[0], ng * coeff->nb[0],
                                    coeff->nb[1], static_cast<size_t>(side) * taps * ng * coeff->nb[0]);
  delta = ggml_repeat_4d(ctx, delta, gs, ng, taps, B);
  ggml_tensor *base_side = ggml_view_4d(ctx, base, gs, ng, taps, 1, gs * base->nb[0], base->nb[1],
                                        base->nb[2], static_cast<size_t>(side) * base->nb[2]);
  ggml_tensor *coefficients = ggml_add(ctx, delta, base_side);
  ggml_tensor *c0 = ggml_view_3d(ctx, coefficients, gs, ng, B, coefficients->nb[1],
                                 coefficients->nb[3], 0);
  ggml_tensor *c1 = ggml_view_3d(ctx, coefficients, gs, ng, B, coefficients->nb[1],
                                 coefficients->nb[3], coefficients->nb[2]);
  ggml_tensor *first = ggml_view_3d(ctx, blocks, gs, ng, 1, blocks->nb[1], blocks->nb[2], 0);
  ggml_tensor *prior = ggml_view_3d(ctx, blocks, gs, ng, B - 1, blocks->nb[1], blocks->nb[2], 0);
  ggml_tensor *shifted = ggml_concat(ctx, ggml_scale(ctx, first, 0.0f), prior, 2);
  ggml_tensor *out = ggml_add(ctx, ggml_mul(ctx, c0, blocks), ggml_mul(ctx, c1, shifted));
  return ggml_reshape_2d(ctx, out, hidden->ne[0], B);
}
