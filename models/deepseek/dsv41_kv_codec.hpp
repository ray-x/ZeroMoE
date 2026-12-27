#pragma once
// DeepSeek V4.1 attention-state formats: one row in, its encode -> decode result out. Any format
// can be used for any of the three caches (window keys, compressed keys, index keys). The same code
// runs on the host (tests/dsv41_kv_codec_test.cpp) and on the GPU
// (kernels/models/dsv41_kv_codec.cu).
//
// The model's own formats, with the rounding of DeepSeek's inference/kernel.py (act_quant,
// fp4_act_quant):
//   f8_e4m3      window keys: E4M3 codes, one power-of-two scale per 32 values
//   fp4_e4m3     compressed keys: E2M1 codes, one E4M3 scale per 16 values (NVFP4 without its
//   global scale) mxfp4        index keys and index queries: E2M1 codes, one power-of-two scale per
//   32 values
//
// Why FP4 although other 4-bit formats have a lower error on random data: V4.1 was trained for it.
// The technical report (arXiv 2609.19969, section 2.4.4) uses quantization-aware training for the
// FP4 compressed keys and takes over V4's FP4-trained indexer queries and keys; it keeps the window
// in FP8 "due to its sensitivity to quantization". The keys are rounded after RoPE. This holds for
// V4.1 only: do not assume it for another model family without its own source. Packed, compressed
// (288 B) and index (68 B) rows give the report's 890 bytes per token.
//
// Alternatives, not trained for:
//   turboquant4 turboquant5 turboquant6   4, 5 or 6 bits per value plus one F16 norm per 128 values
//                (llama-cpp-turboquant GGML_TYPE_TURBO4_0, _TURBO5_0, _TURBO6_0)
//   iq4_nl       16 fixed levels and one F16 scale per 32 values (ggml's quantize_iq4_nl; beats
//   q4_0 and q4_1)
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__)
#define DSV41_HD __host__ __device__
#else
#define DSV41_HD
#endif

namespace zeromoe::dsv41 {

enum class KvFormat : int { Native = 0, Fp8, Turbo4, Turbo5, Turbo6, IQ4_NL, Fp4E4m3, MxFp4 };
constexpr int kKvFormats = 8;
constexpr int kKvScaleBlock = 32;
constexpr int kKvGroup = 128;  // no format couples values across groups of 128

#define DSV41_KV_FORMAT_NAMES \
  "native, f8_e4m3, turboquant4, turboquant5, turboquant6, iq4_nl, fp4_e4m3, mxfp4"

inline const char *kv_format_name(int f) {
  const char *names[kKvFormats] = {"native",      "f8_e4m3", "turboquant4", "turboquant5",
                                   "turboquant6", "iq4_nl",  "fp4_e4m3",    "mxfp4"};
  return f >= 0 && f < kKvFormats ? names[f] : "?";
}

// Settings name -> KvFormat, -1 when unknown.
inline int kv_format_from_name(const char *name) {
  for (int i = 0; i < kKvFormats; ++i)
    if (!strcmp(name, kv_format_name(i))) return i;
  return -1;
}

DSV41_HD inline bool kv_is_turbo(KvFormat f) {
  return f == KvFormat::Turbo4 || f == KvFormat::Turbo5 || f == KvFormat::Turbo6;
}

DSV41_HD inline bool kv_format_supports(KvFormat f, int d) {
  if (d <= 0) return false;
  if (f == KvFormat::Native) return true;
  return d % (kv_is_turbo(f) ? kKvGroup : kKvScaleBlock) == 0;
}

// Nearest E4M3 value (ties to even code); |v| above 448 saturates.
DSV41_HD inline float kv_e4m3(float v) {
  const float a = fabsf(v);
  if (!(a > 0.0f)) return 0.0f;
  int e = 0;
  (void)frexpf(a, &e);     // a = m * 2^e, m in [0.5, 1)
  int exp = e - 1;         // a in [2^exp, 2^(exp+1))
  if (exp < -6) exp = -6;  // subnormals share the smallest normal step
  const float step = ldexpf(1.0f, exp - 3);
  float q = rintf(a / step) * step;
  if (q > 448.0f) q = 448.0f;
  return copysignf(q, v);
}

// Smallest power of two >= x, x a positive normal number.
DSV41_HD inline float kv_pow2_ceil(float x) {
  int e = 0;
  const float f = frexpf(x, &e);
  return ldexpf(1.0f, f == 0.5f ? e - 1 : e);
}

// Nearest E2M1 value (0 .5 1 1.5 2 3 4 6), ties to the even code; |v| above 6 saturates.
DSV41_HD inline float kv_e2m1(float v) {
  const float a = fabsf(v);
  const float q = a <= 0.25f   ? 0.0f
                  : a < 0.75f  ? 0.5f
                  : a <= 1.25f ? 1.0f
                  : a < 1.75f  ? 1.5f
                  : a <= 2.5f  ? 2.0f
                  : a < 3.5f   ? 3.0f
                  : a <= 5.0f  ? 4.0f
                               : 6.0f;
  return copysignf(q, v);
}

DSV41_HD inline float kv_absmax(const float *in, int n) {
  float m = 0.0f;
  for (int i = 0; i < n; ++i) m = fmaxf(m, fabsf(in[i]));
  return m;
}

// act_quant(x, 32, power-of-two scales); 1e-4 and the two floors below are the reference's.
DSV41_HD inline void kv_f8_block(const float *in, float *out) {
  const float s = kv_pow2_ceil(fmaxf(kv_absmax(in, 32), 1e-4f) * (1.0f / 448.0f));
  for (int i = 0; i < 32; ++i) out[i] = kv_e4m3(in[i] / s) * s;
}

// fp4_act_quant(x, 32, E8M0 scales)
DSV41_HD inline void kv_mxfp4_block(const float *in, float *out) {
  const float s =
      kv_pow2_ceil(fmaxf(kv_absmax(in, 32), 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
  for (int i = 0; i < 32; ++i) out[i] = kv_e2m1(in[i] / s) * s;
}

// fp4_act_quant(x, 16, E4M3 scales), two groups
DSV41_HD inline void kv_fp4_e4m3_block(const float *in, float *out) {
  for (int g = 0; g < 32; g += 16) {
    const float s = kv_e4m3(fmaxf(kv_absmax(in + g, 16), 6.0f / 512.0f) / 6.0f);
    for (int i = g; i < g + 16; ++i) out[i] = kv_e2m1(in[i] / s) * s;
  }
}

// TurboQuant as in llama-cpp-turboquant (ggml/src/ggml-turbo-quant.c): per group of 128,
// the unit vector is rotated by D(s2) H/sqrt(128) D(s1), each value takes one of 16, 32 or 64
// Lloyd-Max levels of N(0, 1/128), and an F16 norm is corrected so that the decoded group keeps its
// length. Sign tables: bit set = -1.
DSV41_HD inline float kv_turbo_sign(int table, int i) {
  const uint64_t bits[2][2] = {{0x42f85949e46a0359ull, 0x49f250a9a4c63bbbull},
                               {0x3f628fdc16acee90ull, 0xbea56562b7a5357aull}};
  return ((bits[table][i >> 6] >> (i & 63)) & 1u) ? -1.0f : 1.0f;
}

// D(s_out) H/sqrt(128) D(s_in), in place; forward is (0, 1), inverse (1, 0).
DSV41_HD inline void kv_turbo_rotate(float *x, int s_in, int s_out) {
  for (int i = 0; i < kKvGroup; ++i) x[i] *= kv_turbo_sign(s_in, i);
  for (int h = 1; h < kKvGroup; h <<= 1)
    for (int i = 0; i < kKvGroup; i += h << 1)
      for (int j = i; j < i + h; ++j) {
        const float a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
  for (int i = 0; i < kKvGroup; ++i) x[i] *= 0.08838834764831845f * kv_turbo_sign(s_out, i);
}

// Magnitudes and the midpoints between them; the levels are symmetric about zero.
DSV41_HD inline float kv_turbo_level(float v, int bits) {
  const float level4[8] = {0.011349f, 0.034299f, 0.058050f, 0.083292f,
                           0.111036f, 0.143016f, 0.182877f, 0.241529f};
  const float mid4[7] = {0.022824f, 0.046174f, 0.070671f, 0.097164f,
                         0.127026f, 0.162947f, 0.212203f};
  const float level5[16] = {0.005827f, 0.017515f, 0.029304f, 0.041269f, 0.053491f, 0.066064f,
                            0.079097f, 0.092730f, 0.107141f, 0.122569f, 0.139353f, 0.158003f,
                            0.179348f, 0.204892f, 0.237892f, 0.288236f};
  const float mid5[15] = {0.011671f, 0.023410f, 0.035287f, 0.047380f, 0.059778f,
                          0.072580f, 0.085914f, 0.099935f, 0.114855f, 0.130961f,
                          0.148678f, 0.168675f, 0.192120f, 0.221392f, 0.263064f};
  const float level6[32] = {
      0.002953f, 0.008863f, 0.014787f, 0.020733f, 0.026710f, 0.032729f, 0.038798f, 0.044929f,
      0.051133f, 0.057422f, 0.063809f, 0.070310f, 0.076940f, 0.083717f, 0.090663f, 0.097801f,
      0.105157f, 0.112765f, 0.120663f, 0.128895f, 0.137517f, 0.146600f, 0.156230f, 0.166522f,
      0.177626f, 0.189753f, 0.203203f, 0.218435f, 0.236198f, 0.257865f, 0.286417f, 0.330935f};
  const float mid6[31] = {
      0.005908f, 0.011825f, 0.017760f, 0.023722f, 0.029719f, 0.035763f, 0.041864f, 0.048031f,
      0.054277f, 0.060616f, 0.067060f, 0.073625f, 0.080329f, 0.087190f, 0.094232f, 0.101479f,
      0.108961f, 0.116714f, 0.124779f, 0.133206f, 0.142059f, 0.151415f, 0.161376f, 0.172074f,
      0.183690f, 0.196478f, 0.210819f, 0.227316f, 0.247031f, 0.272141f, 0.308676f};
  const float *level = bits == 4 ? level4 : bits == 5 ? level5 : level6;
  const float *mid = bits == 4 ? mid4 : bits == 5 ? mid5 : mid6;
  const bool neg = v < 0.0f;
  const float a = fabsf(v);
  int lo = 0, hi = (1 << (bits - 1)) - 1;
  while (lo < hi) {
    const int m = (lo + hi) / 2;
    if (neg ? a > mid[m] : a >= mid[m])
      lo = m + 1;
    else
      hi = m;
  }
  return neg ? -level[lo] : level[lo];
}

// Round to the nearest F16 value (the stored norm).
DSV41_HD inline float kv_f16(float v) {
  if (!(fabsf(v) > 0.0f)) return 0.0f;
  int e = 0;
  (void)frexpf(v, &e);
  const float step = ldexpf(1.0f, (e - 1 < -14 ? -14 : e - 1) - 10);
  return rintf(v / step) * step;
}

DSV41_HD inline void kv_turbo(const float *in, float *out, int bits) {
  float ss = 0.0f;
  for (int i = 0; i < kKvGroup; ++i) ss += in[i] * in[i];
  const float norm = sqrtf(ss), inv = norm > 1e-10f ? 1.0f / norm : 0.0f;
  for (int i = 0; i < kKvGroup; ++i) out[i] = in[i] * inv;
  kv_turbo_rotate(out, 0, 1);
  float rs = 0.0f;
  for (int i = 0; i < kKvGroup; ++i) {
    out[i] = kv_turbo_level(out[i], bits);
    rs += out[i] * out[i];
  }
  const float recon = sqrtf(rs);
  const float stored = kv_f16(recon > 1e-10f ? norm / recon : norm);
  for (int i = 0; i < kKvGroup; ++i) out[i] *= stored;
  kv_turbo_rotate(out, 1, 0);
}

DSV41_HD inline float kv_iq4_nl_level(float v) {
  const float level[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                           1,    13,   25,  38,  53,  69,  89,  113};
  int lo = 0, hi = 15;  // number of midpoints <= v
  while (lo < hi) {
    const int m = (lo + hi) / 2;
    if (v >= 0.5f * (level[m] + level[m + 1]))
      lo = m + 1;
    else
      hi = m;
  }
  return level[lo];
}

// ggml's search: a first scale from the largest value, then 15 more, kept by weighted least squares
// (weight x^2).
DSV41_HD inline void kv_iq4_nl(const float *in, float *out) {
  float amax = 0.0f, top = 0.0f;
  for (int i = 0; i < 32; ++i)
    if (fabsf(in[i]) > amax) {
      amax = fabsf(in[i]);
      top = in[i];
    }
  float scale = 0.0f;
  if (!(amax < 1e-15f)) {
    float best = 0.0f;
    for (int t = 0; t < 16; ++t) {
      const float inv = t == 0 ? 1 / (-top / -127.0f) : (t - 8 + -127.0f) / top;
      float qx = 0.0f, q2 = 0.0f;
      for (int i = 0; i < 32; ++i) {
        const float w = in[i] * in[i], q = kv_iq4_nl_level(inv * in[i]);
        qx += w * q * in[i];
        q2 += w * q * q;
      }
      if (t == 0) {
        scale = q2 > 0 ? qx / q2 : 0.0f;
        best = scale * qx;
      } else if (q2 > 0 && qx * qx > best * q2) {
        scale = qx / q2;
        best = scale * qx;
      }
    }
  }
  const float inv = scale ? 1 / scale : 0.0f, stored = kv_f16(scale);
  for (int i = 0; i < 32; ++i) out[i] = kv_iq4_nl_level(inv * in[i]) * stored;
}

// Up to one group of 128 values (n a multiple of 32; exactly 128 for turboquant). in and out must
// not overlap.
DSV41_HD inline void kv_roundtrip_group(const float *in, float *out, int n, KvFormat f) {
  if (kv_is_turbo(f)) {
    kv_turbo(in, out, 4 + (int)f - (int)KvFormat::Turbo4);
    return;
  }
  if (f == KvFormat::Native) {
    for (int i = 0; i < n; ++i) out[i] = in[i];
    return;
  }
  for (int b = 0; b < n; b += kKvScaleBlock) {
    if (f == KvFormat::Fp4E4m3)
      kv_fp4_e4m3_block(in + b, out + b);
    else if (f == KvFormat::MxFp4)
      kv_mxfp4_block(in + b, out + b);
    else if (f == KvFormat::IQ4_NL)
      kv_iq4_nl(in + b, out + b);
    else
      kv_f8_block(in + b, out + b);
  }
}

DSV41_HD inline void kv_roundtrip_row(const float *in, float *out, int d, KvFormat f) {
  for (int g = 0; g < d; g += kKvGroup)
    kv_roundtrip_group(in + g, out + g, d - g < kKvGroup ? d - g : kKvGroup, f);
}

}  // namespace zeromoe::dsv41

// Device launch (kernels/models/dsv41_kv_codec.cu): rows contiguous rows of d F32 values.
bool dsv41_kv_roundtrip_launch(float *dst, const float *src, int d, long long rows, int format,
                               void *stream);
