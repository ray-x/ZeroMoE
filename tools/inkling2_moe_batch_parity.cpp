// inkling2_moe_batch_parity.cpp -- does mul_mat_id give the same row results
// when the same routes are split into two batches?
//
// This is the gate for a two-phase prefill expert ring: if a 2,048-token
// expert call and two 1,024-token calls produce bit-identical rows, the ring
// can batch experts without changing numerics. Q8_0 is used because its
// blocks can be filled deterministically on the host; the real model's
// IQ3_XXS/NVFP4 kernels use the same per-row route path.

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int64_t D = 2304;
constexpr int64_t F = 1152;
constexpr int64_t E = 128;
constexpr int64_t K = 8;
constexpr int64_t S = 2048;
constexpr int64_t H = S / 2;

void fill_quant(ggml_tensor *t, int seed) {
  const size_t n = ggml_nbytes(t);
  const size_t block = ggml_type_size(t->type);
  std::vector<uint8_t> buf(n);
  for (size_t b = 0; b + block <= n; b += block) {
    for (size_t i = 0; i < block; ++i)
      buf[b + i] = uint8_t((int(seed) + int(b / block) * 37 + int(i) * 11) & 0xff);
    if (t->type == GGML_TYPE_NVFP4) {
      // four UE4M3 scales; 0x38 is 1.0
      for (int i = 0; i < 4; ++i) buf[b + size_t(i)] = 0x38;
    } else {
      // most GGML quant blocks start with an fp16 scale; 0x3c00 is 1.0
      buf[b + 0] = 0x00;
      buf[b + 1] = 0x3c;
    }
  }
  ggml_backend_tensor_set(t, buf.data(), 0, n);
}

void fill_f32(ggml_tensor *t, int seed, int64_t base = 0) {
  const size_t n = size_t(ggml_nelements(t));
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i)
    v[i] = float((int((int64_t(i) + base) * 13 + seed) % 101) - 50) / 50.0f;
  ggml_backend_tensor_set(t, v.data(), 0, n * sizeof(float));
}

void fill_ids(ggml_tensor *t, int64_t tokens, int64_t offset) {
  std::vector<int32_t> v(size_t(K * tokens));
  for (int64_t s = 0; s < tokens; ++s)
    for (int64_t k = 0; k < K; ++k)
      v[size_t(s * K + k)] = int32_t((offset + s * K + k) % E);
  ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(int32_t));
}

double now_s() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}
} // namespace

int main(int argc, char **argv) {
  ggml_type type = GGML_TYPE_Q8_0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--type") == 0 && i + 1 < argc) {
      const char *v = argv[++i];
      if (std::strcmp(v, "q8") == 0) type = GGML_TYPE_Q8_0;
      else if (std::strcmp(v, "iq3") == 0) type = GGML_TYPE_IQ3_XXS;
      else if (std::strcmp(v, "iq2s") == 0) type = GGML_TYPE_IQ2_S;
      else if (std::strcmp(v, "nvfp4") == 0) type = GGML_TYPE_NVFP4;
      else if (std::strcmp(v, "iq4nl") == 0) type = GGML_TYPE_IQ4_NL;
      else { std::fprintf(stderr, "unknown type %s\n", v); return 2; }
    }
  }
  ggml_backend_load_all();
  ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
  if (!dev) { std::fprintf(stderr, "no GPU backend\n"); return 2; }
  ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
  if (!backend) { std::fprintf(stderr, "backend init failed\n"); return 2; }

  ggml_init_params p{};
  p.mem_size = 1024ull * 1024ull * 1024ull;
  p.no_alloc = true;
  ggml_context *ctx = ggml_init(p);
  if (!ctx) return 2;

  ggml_tensor *w = ggml_new_tensor_3d(ctx, type, D, 2 * F, E);
  ggml_tensor *xf = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, S);
  ggml_tensor *xf1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, H);
  ggml_tensor *xf2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, H);
  ggml_tensor *idf = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, S);
  ggml_tensor *id1 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, H);
  ggml_tensor *id2 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, H);

  ggml_cgraph *ga = ggml_new_graph(ctx);
  ggml_tensor *oa = ggml_mul_mat_id(ctx, w, xf, idf);
  ggml_build_forward_expand(ga, oa);

  ggml_cgraph *gb = ggml_new_graph(ctx);
  ggml_tensor *o1 = ggml_mul_mat_id(ctx, w, xf1, id1);
  ggml_tensor *o2 = ggml_mul_mat_id(ctx, w, xf2, id2);
  ggml_build_forward_expand(gb, o1);
  ggml_build_forward_expand(gb, o2);

  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
  if (!buf) { std::fprintf(stderr, "alloc failed\n"); return 2; }
  fill_quant(w, 7);
  fill_f32(xf, 3); fill_f32(xf1, 3); fill_f32(xf2, 3, D * H);
  fill_ids(idf, S, 0); fill_ids(id1, H, 0); fill_ids(id2, H, H * K);

  if (ggml_backend_graph_compute(backend, ga) != GGML_STATUS_SUCCESS) return 2;
  std::vector<float> va(size_t(ggml_nelements(oa)));
  ggml_backend_tensor_get(oa, va.data(), 0, va.size() * sizeof(float));
  if (ggml_backend_graph_compute(backend, gb) != GGML_STATUS_SUCCESS) return 2;
  std::vector<float> v1(size_t(ggml_nelements(o1))), v2(size_t(ggml_nelements(o2)));
  ggml_backend_tensor_get(o1, v1.data(), 0, v1.size() * sizeof(float));
  ggml_backend_tensor_get(o2, v2.data(), 0, v2.size() * sizeof(float));

  // out shape [2F, K, S]: index = row + 2F*(k + K*s)
  int64_t diff = 0;
  double max_abs = 0.0, sum_abs = 0.0;
  for (int64_t s = 0; s < S; ++s) {
    const bool first = s < H;
    const std::vector<float> &v = first ? v1 : v2;
    const int64_t so = first ? s : s - H;
    for (int64_t k = 0; k < K; ++k) {
      for (int64_t row = 0; row < 2 * F; ++row) {
        const float a = va[size_t(row + 2 * F * (k + K * s))];
        const float b = v[size_t(row + 2 * F * (k + K * so))];
        if (a != b) ++diff;
        const double d = std::fabs(double(a) - double(b));
        max_abs = std::max(max_abs, d);
        sum_abs += d;
      }
    }
  }
  const int64_t total = 2 * F * K * S;
  std::printf("type=%s rows=%lld diff=%lld max_abs=%.9g mean_abs=%.9g\n", ggml_type_name(type),
              (long long) total, (long long) diff, max_abs, sum_abs / double(total));
  ggml_backend_buffer_free(buf);
  ggml_free(ctx);
  ggml_backend_free(backend);
  return diff == 0 ? 0 : 1;
}
