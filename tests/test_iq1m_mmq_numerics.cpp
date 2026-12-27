// IQ1_M batched MUL_MAT_ID (MMQ since patches/ggml/0021) against a float64 dequantize-and-multiply
// reference, at the DeepSeek V4.1 Flash expert shapes (gate/up 5120 -> 2304, down 2304 -> 5120), 8
// experts, top-6 routes, 64 tokens (MMQ) and 4 tokens (MMVQ).
//  * EXACT_INPUTS=1: activations that Q8_1 rounding represents exactly; the weights are exact in
//  the int8 tile
//    (8 * (v + delta)), so CUDA must match float64 to ~1e-6 (float accumulation only).
//  * ordinary inputs: reports the CUDA and CPU errors (activation rounding, ~1e-2).
// Also checks the decode-size batch (4 tokens, MMVQ) and that a negative id zeroes its output row.
// Then half of the experts are masked out, as in the extra prefill rounds: masked rows must be
// zero, the others as exact as before.
//   build: cmake --build <build> --target iq1m_mmq_numerics_test; run: [EXACT_INPUTS=1]
//   <build>/iq1m_mmq_numerics_test [q1_0]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Shape { const char *name; int64_t K, N; };

static std::vector<float> run(ggml_backend_t be, ggml_type type, const Shape &s, int64_t experts,
                              const std::vector<uint8_t> &w, const std::vector<int32_t> &ids, int topk,
                              const std::vector<float> &x, int64_t T) {
  ggml_context *ctx = ggml_init({64ull << 20, nullptr, true});
  ggml_tensor *wt = ggml_new_tensor_3d(ctx, type, s.K, s.N, experts);
  ggml_tensor *b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.K, 1, T);
  ggml_tensor *i = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, topk, T);
  ggml_tensor *o = ggml_mul_mat_id(ctx, wt, b, i);
  ggml_cgraph *gr = ggml_new_graph(ctx);
  ggml_build_forward_expand(gr, o);
  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
  ggml_backend_tensor_set(wt, w.data(), 0, w.size());
  ggml_backend_tensor_set(b, x.data(), 0, x.size() * 4);
  ggml_backend_tensor_set(i, ids.data(), 0, ids.size() * 4);
  ggml_backend_graph_compute(be, gr);
  std::vector<float> out(size_t(s.N) * topk * T);
  ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);
  ggml_backend_buffer_free(buf);
  ggml_free(ctx);
  return out;
}

static std::vector<float> reference(const Shape &s, const std::vector<float> &wd, const std::vector<int32_t> &ids, int topk,
                                    const std::vector<float> &x, int64_t T) {
  std::vector<float> out(size_t(s.N) * topk * T, 0.0f);
  for (int64_t t = 0; t < T; ++t)
    for (int k = 0; k < topk; ++k) {
      const int e = ids[size_t(t) * topk + k];
      if (e < 0) continue;
      for (int64_t n = 0; n < s.N; ++n) {
        const float *row = wd.data() + (size_t(e) * s.N + size_t(n)) * s.K;
        double acc = 0;
        for (int64_t c = 0; c < s.K; ++c) acc += double(row[size_t(c)]) * x[size_t(t) * s.K + size_t(c)];
        out[(size_t(t) * topk + k) * s.N + size_t(n)] = float(acc);
      }
    }
  return out;
}

static double rel_l2(const std::vector<float> &a, const std::vector<float> &b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < a.size(); ++i) { d += double(a[i] - b[i]) * (a[i] - b[i]); n += double(b[i]) * b[i]; }
  return std::sqrt(d / (n > 0 ? n : 1));
}

int main(int argc, char **argv) {
  ggml_backend_t cuda = ggml_backend_cuda_init(0), cpu = ggml_backend_cpu_init();
  if (!cuda || !cpu) { std::fprintf(stderr, "no CUDA/CPU backend\n"); return 2; }
  ggml_backend_cpu_set_n_threads(cpu, 8);
  const bool exact = std::getenv("EXACT_INPUTS") != nullptr;
  const ggml_type type =
      argc > 1 && !std::strcmp(argv[1], "q1_0") ? GGML_TYPE_Q1_0 : GGML_TYPE_IQ1_M;
  std::printf("%s\n", ggml_type_name(type));
  const int64_t experts = 8;
  const int topk = 6;
  std::mt19937 rng(11);
  std::normal_distribution<float> g(0.0f, 0.5f), gx(0.0f, 1.0f);
  int failures = 0;
  for (const Shape &s : {Shape{"gate/up 5120->2304", 5120, 2304}, Shape{"down 2304->5120", 2304, 5120}}) {
    std::vector<float> wf(size_t(s.K) * size_t(s.N) * experts), imat(size_t(s.K), 1.0f);
    for (auto &v : wf) v = g(rng);
    ggml_quantize_init(type);
    std::vector<uint8_t> w(ggml_row_size(type, s.K) * size_t(s.N) * experts);
    ggml_quantize_chunk(type, wf.data(), w.data(), 0, s.N * experts, s.K, imat.data());
    std::vector<float> wd(wf.size());  // float dequantization of the quantized weights (the reference's weights)
    const size_t rb = ggml_row_size(type, s.K);
    for (int64_t r = 0; r < s.N * experts; ++r) ggml_get_type_traits(type)->to_float(w.data() + size_t(r) * rb, wd.data() + size_t(r) * s.K, s.K);
    for (int64_t T : {int64_t(4), int64_t(64)}) {
      std::vector<float> x(size_t(s.K) * T);
      for (size_t k = 0; k < x.size(); ++k)
        x[k] = exact ? std::max(-127.0f, std::min(127.0f, (k % 32 == 0) ? 127.0f : std::round(gx(rng) * 40.0f))) : gx(rng);
      std::vector<int32_t> ids(size_t(T) * topk);
      for (int64_t t = 0; t < T; ++t) {
        std::vector<int> perm(experts);
        for (int e = 0; e < experts; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < topk; ++k) ids[size_t(t) * topk + k] = perm[k];
      }
      ids[5] = -1;  // one inactive route (patches 0002/0006): its output row must be zero
      const auto ref = reference(s, wd, ids, topk, x, T);
      const auto gpu = run(cuda, type, s, experts, w, ids, topk, x, T);
      std::vector<int32_t> ids_cpu = ids;
      ids_cpu[5] = ids[4] == 0 ? 1 : 0;  // the stock CPU op has no negative-id skip; give it a valid id
      auto cpuo = run(cpu, type, s, experts, w, ids_cpu, topk, x, T);
      std::fill(cpuo.begin() + 5 * s.N, cpuo.begin() + 6 * s.N, 0.0f);
      bool zero = true;
      for (int64_t n = 0; n < s.N; ++n) zero &= gpu[size_t(5) * s.N + size_t(n)] == 0.0f;
      const double eg = rel_l2(gpu, ref), ec = rel_l2(cpuo, ref);
      std::printf("%-20s T=%-4lld CUDA %.3e  CPU %.3e  CPU-vs-CUDA %.3e  inactive row zero: %s\n", s.name, (long long)T, eg, ec,
                  rel_l2(cpuo, gpu), zero ? "yes" : "NO");
      std::vector<int32_t> half = ids;
      for (auto &id : half)
        if (id >= experts / 2) id = -1;
      const auto part = run(cuda, type, s, experts, w, half, topk, x, T);
      bool masked_zero = true;
      for (size_t r = 0; r < half.size(); ++r)
        for (size_t n = r * size_t(s.N); half[r] < 0 && n < (r + 1) * size_t(s.N); ++n)
          masked_zero &= part[n] == 0.0f;
      // Masking regroups the rows, which may change the order of the float additions, nothing more.
      const double em = rel_l2(part, reference(s, wd, half, topk, x, T));
      std::printf("%-20s T=%-4lld half of the experts masked: CUDA %.3e  masked rows zero: %s\n",
                  s.name, (long long)T, em, masked_zero ? "yes" : "NO");
      if (!masked_zero || !(em <= (exact ? 1e-5 : 5e-2))) {
        std::printf("   KERNEL ERROR\n");
        ++failures;
      }
      if (!zero || !std::isfinite(eg) || (exact ? eg > 1e-5 : eg > 5e-2)) { std::printf("   KERNEL ERROR\n"); ++failures; }
    }
  }
  std::printf(failures ? "iq1m_mmq_numerics: FAIL\n" : "iq1m_mmq_numerics: PASS\n");
  return failures ? 1 : 0;
}
