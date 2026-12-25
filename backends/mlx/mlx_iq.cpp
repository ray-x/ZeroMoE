#include "mlx_iq.hpp"

#include "mlx_iq_grids.hpp"
#include "mlx_parallel.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

namespace zeromoe::mlx {
namespace {

constexpr int kBlock = 256; // values per block, in 8 parts of 32

size_t block_bytes(IqType type) {
  switch (type) {
  case IqType::IQ2_XXS: return 66;
  case IqType::IQ2_XS: return 74;
  case IqType::IQ3_XXS: return 98;
  case IqType::IQ1_S: return 50;
  case IqType::IQ2_S: return 82;
  case IqType::IQ1_M: return 56;
  }
  throw std::runtime_error("unknown IQ type");
}

float half(uint32_t h) {
  const int exponent = (h >> 10) & 31, mantissa = h & 1023;
  const float sign = (h & 0x8000) ? -1.0f : 1.0f;
  return exponent == 0 ? sign * std::ldexp(float(mantissa), -24)
                       : sign * std::ldexp(float(mantissa + 1024), exponent - 25);
}

uint32_t u16(const uint8_t *p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8; }

// Formats that store seven signs of eight: the last one makes the number of
// minus signs even.
uint32_t eighth_sign(uint32_t signs) {
  return signs | uint32_t(__builtin_popcount(signs) & 1) << 7;
}

void iq2_part(uint16_t code, uint32_t signs, float scale, float *dst) {
  static constexpr float kMagnitude[3] = {8, 25, 43};
  for (int j = 0; j < 8; ++j)
    dst[j] = scale * kMagnitude[(code >> (2 * j)) & 3] *
             ((signs >> j) & 1 ? -1.0f : 1.0f);
}

void iq1_part(uint32_t index, float shift, float scale, float *dst) {
  for (int j = 0; j < 8; ++j)
    dst[j] = scale * (float((kIq1Grid[index] >> (2 * j)) & 3) - 1.0f + shift);
}

// Part `s` (32 values) of one block.
void decode_part(IqType type, const uint8_t *b, int s, float *dst) {
  if (type == IqType::IQ2_XXS) {
    const uint8_t *q = b + 2 + 8 * s;
    const uint32_t tail = u16(q + 4) | u16(q + 6) << 16;
    const float scale = half(u16(b)) * (0.5f + float(tail >> 28)) * 0.25f;
    for (int g = 0; g < 4; ++g)
      iq2_part(kIq2xxsGrid[q[g]], eighth_sign((tail >> (7 * g)) & 127), scale,
               dst + 8 * g);
  } else if (type == IqType::IQ2_XS) {
    const uint8_t *q = b + 2 + 8 * s;
    const uint32_t scales = b[66 + s];
    for (int g = 0; g < 4; ++g) {
      const uint32_t v = u16(q + 2 * g);
      const uint32_t n = g < 2 ? scales & 15 : scales >> 4;
      iq2_part(kIq2xsGrid[v & 511], eighth_sign(v >> 9),
               half(u16(b)) * (0.5f + float(n)) * 0.25f, dst + 8 * g);
    }
  } else if (type == IqType::IQ2_S) {
    const uint8_t *q = b + 2 + 4 * s, *signs = b + 34 + 4 * s;
    const uint32_t high = b[66 + s], scales = b[74 + s];
    for (int g = 0; g < 4; ++g) {
      const uint32_t n = g < 2 ? scales & 15 : scales >> 4;
      iq2_part(kIq2sGrid[q[g] | ((high >> (2 * g)) & 3) << 8], signs[g],
               half(u16(b)) * (0.5f + float(n)) * 0.25f, dst + 8 * g);
    }
  } else if (type == IqType::IQ3_XXS) {
    static constexpr float kMagnitude[8] = {4, 12, 20, 28, 36, 44, 52, 62};
    const uint8_t *q = b + 2 + 8 * s, *t = b + 66 + 4 * s;
    const uint32_t tail = u16(t) | u16(t + 2) << 16;
    const float scale = half(u16(b)) * (0.5f + float(tail >> 28)) * 0.5f;
    for (int i = 0; i < 32; ++i) {
      const uint32_t signs = eighth_sign((tail >> (7 * (i / 8))) & 127);
      dst[i] = scale * kMagnitude[(kIq3xxsGrid[q[i / 4]] >> (3 * (i % 4))) & 7] *
               ((signs >> (i % 8)) & 1 ? -1.0f : 1.0f);
    }
  } else if (type == IqType::IQ1_S) {
    const uint8_t *q = b + 2 + 4 * s;
    const uint32_t h = u16(b + 34 + 2 * s);
    const float scale = half(u16(b)) * float(2 * ((h >> 12) & 7) + 1);
    for (int g = 0; g < 4; ++g)
      iq1_part(q[g] | ((h >> (3 * g)) & 7) << 8, h & 0x8000 ? -0.125f : 0.125f,
               scale, dst + 8 * g);
  } else {
    const uint8_t *q = b + 4 * s, *h = b + 32 + 2 * s, *sc = b + 48;
    const float d = half(u16(sc) >> 12 | (u16(sc + 2) >> 12) << 4 |
                         (u16(sc + 4) >> 12) << 8 | (u16(sc + 6) >> 12) << 12);
    const uint32_t steps = u16(sc + 2 * (s / 2)) >> (6 * (s % 2));
    for (int g = 0; g < 4; ++g) {
      const uint32_t n = h[g / 2] >> (4 * (g % 2));
      iq1_part(q[g] | (n & 7) << 8, n & 8 ? -0.125f : 0.125f,
               d * float(2 * ((steps >> (3 * (g / 2))) & 7) + 1), dst + 8 * g);
    }
  }
}

// Code book as one byte per value, eight per entry, four for IQ3_XXS.
mx::array code_book(IqType type) {
  static std::map<int, mx::array> made;
  const bool one_bit = type == IqType::IQ1_S || type == IqType::IQ1_M;
  const int key = one_bit ? int(IqType::IQ1_S) : int(type);
  if (const auto it = made.find(key); it != made.end())
    return it->second;
  std::vector<int8_t> bytes;
  if (type == IqType::IQ3_XXS) {
    for (const uint16_t entry : kIq3xxsGrid)
      for (int j = 0; j < 4; ++j) {
        const int code = (entry >> (3 * j)) & 7;
        bytes.push_back(int8_t(code == 7 ? 62 : 8 * code + 4));
      }
    return made.emplace(key, mx::array(bytes.begin(), shape_of({256, 4}), mx::int8))
        .first->second;
  }
  const uint16_t *grid = one_bit                  ? kIq1Grid
                         : type == IqType::IQ2_S  ? kIq2sGrid
                         : type == IqType::IQ2_XS ? kIq2xsGrid
                                                  : kIq2xxsGrid;
  const int entries = one_bit                  ? 2048
                      : type == IqType::IQ2_S  ? 1024
                      : type == IqType::IQ2_XS ? 512
                                               : 256;
  for (int i = 0; i < entries; ++i)
    for (int j = 0; j < 8; ++j) {
      const int code = (grid[i] >> (2 * j)) & 3;
      bytes.push_back(int8_t(one_bit ? code - 1 : code == 0 ? 8 : code == 1 ? 25 : 43));
    }
  return made.emplace(key, mx::array(bytes.begin(), shape_of({entries, 8}), mx::int8))
      .first->second;
}

// decode(b, s, book, w): the 32 values of part s of block b, without the two
// returned scales, which belong to the first and the last 16 values. Every value
// is exact in half precision.
const char *const kHeader = R"(
inline uint u16(const device uchar *p) { return uint(p[0]) | uint(p[1]) << 8; }

inline uint eighth_sign(uint signs) { return signs | (popcount(signs) & 1) << 7; }

inline void signed_values(char4 first, char4 second, uint signs, thread half4 *w) {
  const uint4 bit = uint4(1, 2, 4, 8);
  const half4 lo = half4(first), hi = half4(second);
  w[0] = select(lo, -lo, (signs & bit) != 0);
  w[1] = select(hi, -hi, ((signs >> 4) & bit) != 0);
}

inline void iq1_values(const device char4 *e, half shift, thread half4 *w) {
  w[0] = half4(e[0]) + shift;
  w[1] = half4(e[1]) + shift;
}

inline float2 decode(const device uchar *b, uint s, const device char4 *book,
                     thread half4 *w) {
#if IQ_TYPE == 16
  const device uchar *q = b + 2 + 8 * s;
  const uint tail = u16(q + 4) | u16(q + 6) << 16;
  for (uint g = 0; g < 4; ++g)
    signed_values(book[2 * uint(q[g])], book[2 * uint(q[g]) + 1],
                  eighth_sign((tail >> (7 * g)) & 127), w + 2 * g);
  return float2(float(as_type<half>(ushort(u16(b)))) * (0.5f + float(tail >> 28)) * 0.25f);
#elif IQ_TYPE == 17
  const device uchar *q = b + 2 + 8 * s;
  const uint scales = b[66 + s];
  for (uint g = 0; g < 4; ++g) {
    const uint v = u16(q + 2 * g), e = 2 * (v & 511);
    signed_values(book[e], book[e + 1], eighth_sign(v >> 9), w + 2 * g);
  }
  return (0.5f + float2(scales & 15, scales >> 4)) *
         float(as_type<half>(ushort(u16(b)))) * 0.25f;
#elif IQ_TYPE == 22
  const device uchar *q = b + 2 + 4 * s, *signs = b + 34 + 4 * s;
  const uint high = b[66 + s], scales = b[74 + s];
  for (uint g = 0; g < 4; ++g) {
    const uint e = 2 * (uint(q[g]) | ((high >> (2 * g)) & 3) << 8);
    signed_values(book[e], book[e + 1], signs[g], w + 2 * g);
  }
  return (0.5f + float2(scales & 15, scales >> 4)) *
         float(as_type<half>(ushort(u16(b)))) * 0.25f;
#elif IQ_TYPE == 18
  const device uchar *q = b + 2 + 8 * s, *t = b + 66 + 4 * s;
  const uint tail = u16(t) | u16(t + 2) << 16;
  for (uint g = 0; g < 4; ++g)
    signed_values(book[q[2 * g]], book[q[2 * g + 1]],
                  eighth_sign((tail >> (7 * g)) & 127), w + 2 * g);
  return float2(float(as_type<half>(ushort(u16(b)))) * (0.5f + float(tail >> 28)) * 0.5f);
#elif IQ_TYPE == 19
  const device uchar *q = b + 2 + 4 * s;
  const uint h = u16(b + 34 + 2 * s);
  const half shift = h & 0x8000 ? -0.125h : 0.125h;
  for (uint g = 0; g < 4; ++g)
    iq1_values(book + 2 * (uint(q[g]) | ((h >> (3 * g)) & 7) << 8), shift, w + 2 * g);
  return float2(float(as_type<half>(ushort(u16(b)))) * float(2 * ((h >> 12) & 7) + 1));
#else
  const device uchar *q = b + 4 * s, *h = b + 32 + 2 * s, *sc = b + 48;
  const uint d = u16(sc) >> 12 | (u16(sc + 2) >> 12) << 4 |
                 (u16(sc + 4) >> 12) << 8 | (u16(sc + 6) >> 12) << 12;
  const uint steps = u16(sc + 2 * (s / 2)) >> (6 * (s % 2));
  for (uint g = 0; g < 4; ++g) {
    const uint n = uint(h[g / 2]) >> (4 * (g % 2));
    iq1_values(book + 2 * (uint(q[g]) | (n & 7) << 8), n & 8 ? -0.125h : 0.125h, w + 2 * g);
  }
  return float2(2 * (steps & 7) + 1, 2 * ((steps >> 3) & 7) + 1) *
         float(as_type<half>(ushort(d)));
#endif
}

inline float part_dot(thread const half4 *w, float2 scale, thread const float4 *y) {
  float4 lo = float4(w[0]) * y[0], hi = float4(w[4]) * y[4];
  for (uint i = 1; i < 4; ++i) {
    lo = fma(float4(w[i]), y[i], lo);
    hi = fma(float4(w[4 + i]), y[4 + i], hi);
  }
  return dot(fma(lo, float4(scale.x), hi * scale.y), float4(1));
}
)";

// One SIMD group computes ROWS * SHARE output rows for up to PAIRS neighbouring
// pairs. Its threads split the columns; when there are fewer than 32 parts,
// SHARE groups of threads take different rows instead of idling.
const char *const kSource = R"(
  const uint lane = thread_index_in_simdgroup % PARTS_AT_ONCE;
  const uint share = thread_index_in_simdgroup / PARTS_AT_ONCE;
  const uint base = threadgroup_position_in_grid.y * PAIRS;
  const uint count = min(uint(PAIRS), uint(which_shape[0]) - base);
  const uint row = threadgroup_position_in_grid.x * ROWS * SHARE;
  const ulong skip = ulong(row + share * ROWS) * ROW_BYTES;
  const device char4 *codes = (const device char4 *)book;
  float2 acc[MATRICES][PAIRS];
  for (uint m = 0; m < MATRICES; ++m)
    for (uint i = 0; i < PAIRS; ++i)
      acc[m][i] = 0;
  // One matrix after the other: both at once need too many registers.
  for (uint job = 0; job < MATRICES * (COLUMNS / 32) / PARTS_AT_ONCE; ++job) {
    const uint m = job / (COLUMNS / 32 / PARTS_AT_ONCE);
    const uint p = (job % (COLUMNS / 32 / PARTS_AT_ONCE)) * PARTS_AT_ONCE + lane;
    const device uchar *stack = m == 0 ? first : second;
    half4 w[ROWS][8];
    float2 scale[ROWS];
    for (uint i = 0; i < count; ++i) {
      const uint id = which[base + i];
      if (i == 0 || id != which[base + i - 1]) {
        const ulong at = ulong(id) * (ulong(OUT) * ROW_BYTES) + skip + (p / 8) * BLOCK_BYTES;
        for (uint r = 0; r < ROWS; ++r)
          scale[r] = decode(stack + at + r * ROW_BYTES, p % 8, codes, w[r]);
      }
      const device vec<T, 4> *in =
          (const device vec<T, 4> *)(x + ulong(token[base + i]) * COLUMNS + 32 * p);
      float4 y[8];
      for (uint k = 0; k < 8; ++k)
        y[k] = float4(in[k]);
      for (uint r = 0; r < ROWS; ++r)
        acc[m][i][r] += part_dot(w[r], scale[r], y);
    }
  }
  for (uint i = 0; i < count; ++i)
    for (uint s = 0; s < SHARE; ++s) {
      const float2 a = simd_sum(share == s ? acc[0][i] : float2(0));
      const float2 b = MATRICES == 2
                           ? simd_sum(share == s ? acc[MATRICES - 1][i] : float2(0))
                           : float2(1);
      if (thread_index_in_simdgroup == 0) {
        const float2 value = MATRICES == 2 ? a / (1.0f + exp(-a)) * b : a;
        device float *to = out + ulong(place[base + i]) * OUT + row + s * ROWS;
        for (uint r = 0; r < ROWS; ++r)
          to[r] = value[r];
      }
    }
)";

mx::array on_cpu(IqType type, std::vector<mx::array> matrices, const mx::array &x,
                 const mx::array &token, const mx::array &which, const mx::array &place) {
  for (mx::array &m : matrices)
    m = mx::contiguous(m);
  const mx::array in = mx::contiguous(mx::astype(x, mx::float32));
  const mx::array t = mx::contiguous(token), w = mx::contiguous(which),
                  to = mx::contiguous(place);
  mx::eval(matrices);
  mx::eval(in, t, w, to);
  const int rows = matrices[0].shape(1), columns = in.shape(1), pairs = int(t.size());
  const size_t row_bytes = size_t(matrices[0].shape(2));
  std::vector<float> out(size_t(pairs) * size_t(rows));
  // By matrix, so that each row is decoded once.
  std::map<uint32_t, std::vector<int>> grouped;
  for (int p = 0; p < pairs; ++p)
    grouped[w.data<uint32_t>()[p]].push_back(p);
  const std::vector<std::pair<uint32_t, std::vector<int>>> users(grouped.begin(),
                                                                 grouped.end());
  parallel_for(users.size(), 8, [&](size_t u) {
    const auto &[matrix, ps] = users[u];
    std::vector<float> v(static_cast<size_t>(columns));
    for (size_t k = 0; k < matrices.size(); ++k)
      for (int r = 0; r < rows; ++r) {
        iq_decode_row(type,
                      matrices[k].data<uint8_t>() +
                          (size_t(matrix) * size_t(rows) + size_t(r)) * row_bytes,
                      v.data(), columns);
        for (const int p : ps) {
          const float *a = in.data<float>() + size_t(t.data<uint32_t>()[p]) * size_t(columns);
          float sum = 0;
          for (int i = 0; i < columns; ++i)
            sum += a[i] * v[size_t(i)];
          float &dst = out[size_t(to.data<uint32_t>()[p]) * size_t(rows) + size_t(r)];
          dst = k == 1 ? dst * sum
                : matrices.size() == 2 ? sum / (1.0f + std::exp(-sum)) : sum;
        }
      }
  });
  return mx::array(out.begin(), shape_of({pairs, rows}), mx::float32);
}

} // namespace

bool is_iq_type(uint32_t t) { return (t >= 16 && t <= 19) || t == 22 || t == 29; }

size_t iq_row_bytes(IqType type, int columns) {
  if (columns <= 0 || columns % kBlock)
    throw std::runtime_error("IQ rows hold a multiple of 256 values");
  return size_t(columns / kBlock) * block_bytes(type);
}

void iq_decode_row(IqType type, const uint8_t *src, float *dst, int columns) {
  const size_t bytes = block_bytes(type);
  for (int at = 0; at < columns; at += kBlock, src += bytes)
    for (int s = 0; s < 8; ++s)
      decode_part(type, src, s, dst + at + 32 * s);
}

mx::array iq_products(IqType type, const mx::array &first,
                      const std::optional<mx::array> &second, const mx::array &x,
                      const mx::array &token, const mx::array &which,
                      const mx::array &place) {
  const int rows = first.shape(1), columns = x.shape(1);
  constexpr int kRows = 2;
  // A single token has no experts in common; then more threads help more.
  const int pairs_at_once = which.size() > 16 ? 8 : 1;
  const int at_once = std::min(32, columns / 32), share = 32 / at_once;
  if (first.ndim() != 3 || x.ndim() != 2 || token.size() != which.size() ||
      place.size() != which.size() || (second && second->shape() != first.shape()) ||
      size_t(first.shape(2)) != iq_row_bytes(type, columns) || 32 % at_once != 0 ||
      rows % (kRows * share) != 0)
    throw std::runtime_error("unsupported shape for an IQ product");
  std::vector<mx::array> matrices{first};
  if (second)
    matrices.push_back(*second);
  if (mx::default_device().type != mx::Device::gpu)
    return on_cpu(type, matrices, x, token, which, place);

  static std::map<int, mx::fast::CustomKernelFunction> kernels;
  auto it = kernels.find(int(type));
  if (it == kernels.end())
    it = kernels
             .emplace(int(type),
                      mx::fast::metal_kernel(
                          "zeromoe_iq_" + std::to_string(int(type)),
                          {"first", "second", "x", "token", "which", "place", "book"},
                          {"out"}, kSource,
                          "#define IQ_TYPE " + std::to_string(int(type)) + "\n" + kHeader))
             .first;
  const int pairs = int(which.size());
  return it->second(
      {first, second ? *second : first, x, token, which, place, code_book(type)},
      {shape_of({pairs, rows})}, {mx::float32},
      std::make_tuple(32 * rows / (kRows * share), (pairs + pairs_at_once - 1) / pairs_at_once, 1),
      std::make_tuple(32, 1, 1),
      {{"T", x.dtype()},
       {"OUT", rows},
       {"COLUMNS", columns},
       {"ROW_BYTES", int(first.shape(2))},
       {"BLOCK_BYTES", int(block_bytes(type))},
       {"ROWS", kRows},
       {"SHARE", share},
       {"PARTS_AT_ONCE", at_once},
       {"PAIRS", pairs_at_once},
       {"MATRICES", int(matrices.size())}},
      std::nullopt, false, {})[0];
}

} // namespace zeromoe::mlx
