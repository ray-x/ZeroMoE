#include "iq2_planes.hpp"

#include "ggml-cpu.h"

#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace zeromoe::iq2planes {
namespace {

// ggml's block layouts (ggml-common.h is private to ggml).
struct RawXxs {
  uint16_t d;
  uint16_t qs[32];
};
struct RawS {
  uint16_t d;
  uint8_t qs[32];
  uint8_t signs[32];
  uint8_t qh[8];
  uint8_t scales[8];
};
struct RawQ8K {
  float d;
  int8_t qs[256];
  int16_t bsums[16];
};
static_assert(sizeof(RawXxs) == 66 && sizeof(RawS) == 82 && sizeof(RawQ8K) == 292);

struct Planes {
  uint8_t mid, high;
};

// Codebook index -> the two magnitude bits of its 8 weights, read back from ggml's own decoder.
template <size_t N>
std::array<Planes, N> read_codebook(ggml_type type) {
  std::array<Planes, N> table{};
  const auto decode = ggml_get_type_traits(type)->to_float;
  float y[256];
  for (size_t index = 0; index < N; ++index) {
    if (type == GGML_TYPE_IQ2_XXS) {
      RawXxs b{};
      b.d = ggml_fp32_to_fp16(8.0f);  // scale 0: a weight is d * 0.5 * 0.25 * magnitude
      b.qs[0] = static_cast<uint16_t>(index);
      decode(&b, y, 256);
    } else {
      RawS b{};
      b.d = ggml_fp32_to_fp16(8.0f);
      b.qs[0] = static_cast<uint8_t>(index & 255);
      b.qh[0] = static_cast<uint8_t>(index >> 8);
      decode(&b, y, 256);
    }
    for (int j = 0; j < 8; ++j) {
      const int magnitude = static_cast<int>(std::lround(std::fabs(y[j])));
      GGML_ASSERT(magnitude == 8 || magnitude == 25 || magnitude == 43);
      table[index].mid |= static_cast<uint8_t>((magnitude == 25) << j);
      table[index].high |= static_cast<uint8_t>((magnitude == 43) << j);
    }
  }
  return table;
}

}  // namespace

bool supported(ggml_type type) {
#if defined(__x86_64__)
  if (type != GGML_TYPE_IQ2_XXS && type != GGML_TYPE_IQ2_S) return false;
  return __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512vnni");
#else
  (void)type;
  return false;
#endif
}

void convert(ggml_type type, const void *src, Block *dst, int64_t n) {
  GGML_ASSERT(n % 256 == 0);
  if (type == GGML_TYPE_IQ2_XXS) {
    static const auto codebook = read_codebook<256>(GGML_TYPE_IQ2_XXS);
    const auto *in = static_cast<const RawXxs *>(src);
    for (int64_t i = 0; i < n / 256; ++i) {
      const RawXxs &b = in[i];
      Block out{};
      auto *negative = reinterpret_cast<uint8_t *>(out.negative),
           *mid = reinterpret_cast<uint8_t *>(out.mid),
           *high = reinterpret_cast<uint8_t *>(out.high);
      for (int part = 0; part < 8;
           ++part) {  // 32 weights: four codebook indices, then four 7-bit sign words and a scale
        uint32_t word[2];
        std::memcpy(word, b.qs + 4 * part, sizeof(word));
        for (int l = 0; l < 4; ++l) {
          const Planes p = codebook[(word[0] >> (8 * l)) & 255];
          const uint32_t s = (word[1] >> (7 * l)) & 127;
          mid[4 * part + l] = p.mid;
          high[4 * part + l] = p.high;
          negative[4 * part + l] = static_cast<uint8_t>(
              s | (__builtin_parity(s) << 7));  // an even number of minus signs
        }
        out.scales[part] = static_cast<uint8_t>((word[1] >> 28) * 0x11);
      }
      out.d = ggml_fp16_to_fp32(b.d);
      dst[i] = out;
    }
    return;
  }
  GGML_ASSERT(type == GGML_TYPE_IQ2_S);
  static const auto codebook = read_codebook<1024>(GGML_TYPE_IQ2_S);
  const auto *in = static_cast<const RawS *>(src);
  for (int64_t i = 0; i < n / 256; ++i) {
    const RawS &b = in[i];
    Block out{};
    auto *mid = reinterpret_cast<uint8_t *>(out.mid), *high = reinterpret_cast<uint8_t *>(out.high);
    for (int k = 0; k < 32; ++k) {
      const Planes p = codebook[b.qs[k] | ((b.qh[k / 4] >> (2 * (k % 4))) & 3) << 8];
      mid[k] = p.mid;
      high[k] = p.high;
    }
    std::memcpy(out.negative, b.signs, 32);
    std::memcpy(out.scales, b.scales, 8);
    out.d = ggml_fp16_to_fp32(b.d);
    dst[i] = out;
  }
}

#if defined(__x86_64__)
#define IQ2P_TARGET \
  __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")))

namespace {

// The order of additions of ggml's hsum_float_8.
IQ2P_TARGET inline float sum8(__m256 x) {
  __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
  r = _mm_add_ps(r, _mm_movehl_ps(r, r));
  return _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
}

// One block, as the 16 sums over 4 neighbouring weights that ggml's kernels also form (there in two
// halves of 8).
IQ2P_TARGET inline __m256i block_sums(const Block &w, const int8_t *q8) {
  const __m512i low = _mm512_set1_epi8(8), mid = _mm512_set1_epi8(25), high = _mm512_set1_epi8(43),
                zero = _mm512_setzero_si512();
  // 16 scales 2s + 1, in bytes; `spread` puts one into each group of four sums, as a 16-bit value
  // in a 32-bit lane.
  const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(w.scales));
  const __m128i nibbles =
      _mm_and_si128(_mm_unpacklo_epi8(packed, _mm_srli_epi16(packed, 4)), _mm_set1_epi8(15));
  const __m512i scales =
      _mm512_broadcast_i32x4(_mm_or_si128(_mm_add_epi8(nibbles, nibbles), _mm_set1_epi8(1)));
  const __m512i lane = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
  const __m512i clear = _mm512_set1_epi32(static_cast<int>(0x80808000u));
  __m512i sum = zero;
  for (int k = 0; k < 4; ++k) {
    const __m512i x = _mm512_loadu_si512(q8 + 64 * k);
    __m512i magnitude = _mm512_mask_mov_epi8(low, w.mid[k], mid);
    magnitude = _mm512_mask_mov_epi8(magnitude, w.high[k], high);
    const __m512i dots =
        _mm512_dpbusd_epi32(zero, magnitude, _mm512_mask_sub_epi8(x, w.negative[k], zero, x));
    const __m512i spread = _mm512_shuffle_epi8(
        scales, _mm512_or_si512(_mm512_add_epi32(lane, _mm512_set1_epi32(4 * k)), clear));
    sum = _mm512_dpwssd_epi32(
        sum, dots, spread);  // |dots| <= 4 * 43 * 127 fits 16 bits; its upper half meets a zero
  }
  return _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64(sum, 1));
}

}  // namespace

IQ2P_TARGET void dot(int n, float *out, const Block *weights, const void *q8k, int rows) {
  const auto *y = static_cast<const RawQ8K *>(q8k);
  const int blocks = n / 256;
  for (int r = 0; r < rows; ++r) {
    const Block *w = weights + static_cast<size_t>(r) * blocks;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < blocks; ++i)
      acc = _mm256_fmadd_ps(_mm256_set1_ps(w[i].d * y[i].d),
                            _mm256_cvtepi32_ps(block_sums(w[i], y[i].qs)), acc);
    out[r] = 0.125f * sum8(acc);
  }
}

IQ2P_TARGET void quantize_q8k(const float *x, void *q8k, int64_t n) {
  auto *y = static_cast<RawQ8K *>(q8k);
  for (int64_t i = 0; i < n / 256; ++i, x += 256) {
    __m512 most = _mm512_setzero_ps();
    for (int j = 0; j < 256; j += 16)
      most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_loadu_ps(x + j)));
    const float amax = _mm512_reduce_max_ps(most);
    if (amax == 0.0f) {
      std::memset(&y[i], 0, sizeof(y[i]));
      continue;
    }
    // The sign of the first value with the largest magnitude decides the sign of the scale.
    float max = amax;
    for (int j = 0; j < 256; j += 16) {
      const __m512 v = _mm512_loadu_ps(x + j);
      const __mmask16 at = _mm512_cmp_ps_mask(_mm512_abs_ps(v), _mm512_set1_ps(amax), _CMP_EQ_OQ);
      if (at) {
        max = x[j + __builtin_ctz(at)];
        break;
      }
    }
    const float iscale = -127.f / max;
    for (int j = 0; j < 256; j += 16) {
      const __m512i v =
          _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_set1_ps(iscale), _mm512_loadu_ps(x + j)));
      const __m512i q = _mm512_min_epi32(v, _mm512_set1_epi32(127));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(y[i].qs + j), _mm512_cvtepi32_epi8(q));
      y[i].bsums[j / 16] = static_cast<int16_t>(_mm512_reduce_add_epi32(q));
    }
    y[i].d = 1 / iscale;
  }
}
#else
void dot(int, float *, const Block *, const void *, int) { GGML_ABORT("iq2planes needs AVX-512"); }
void quantize_q8k(const float *, void *, int64_t) { GGML_ABORT("iq2planes needs AVX-512"); }
#endif

}  // namespace zeromoe::iq2planes
