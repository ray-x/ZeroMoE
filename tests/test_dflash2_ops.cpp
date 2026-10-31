// CPU proof that dflash2_grouped_conv implements the documented convolution.
//
//   c++ -std=c++23 -O2 -Imodels/glm -I<ggml>/include tests/test_dflash2_ops.cpp \
//       -L<ggml-build>/src -lggml-cpu -lggml-base -o /tmp/zeromoe-dflash2-ops

#include "glm_dflash2_ops.hpp"

#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
  const int D = 64, gs = 16, ng = D / gs, taps = 2, B = 5;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::vector<float> x(D * B), coeff(2 * taps * ng * B), base(D * taps * 2);
  for (auto *v : {&x, &coeff, &base}) for (float &f : *v) f = u(rng);

  int failures = 0;
  for (int side = 0; side < 2; ++side) {
    ggml_init_params params{64u << 20, nullptr, false};
    ggml_context *ctx = ggml_init(params);
    ggml_tensor *hx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, B);
    ggml_tensor *hc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * taps * ng, B);
    ggml_tensor *hb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, taps, 2);
    std::copy(x.begin(), x.end(), static_cast<float *>(hx->data));
    std::copy(coeff.begin(), coeff.end(), static_cast<float *>(hc->data));
    std::copy(base.begin(), base.end(), static_cast<float *>(hb->data));
    ggml_tensor *out = dflash2_grouped_conv(ctx, hx, hc, hb, side, B, gs, taps);
    ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_graph_compute_with_ctx(ctx, graph, 2);
    double worst = 0.0;
    for (int t = 0; t < B; ++t)
      for (int c = 0; c < D; ++c) {
        const int g = c / gs;
        auto tap = [&](int k) {
          return coeff[size_t(t) * 2 * taps * ng + (side * taps + k) * ng + g] +
                 base[size_t(side) * taps * D + size_t(k) * D + c];
        };
        const float prev = t > 0 ? x[size_t(t - 1) * D + c] : 0.0f;
        const float want = tap(0) * x[size_t(t) * D + c] + tap(1) * prev;
        worst = std::max(worst, double(std::fabs(want - static_cast<float *>(out->data)[size_t(t) * D + c])));
      }
    if (!(worst < 1e-5)) { std::fprintf(stderr, "side %d: max error %g\n", side, worst); ++failures; }
    ggml_free(ctx);
  }
  if (failures) return 1;
  std::puts("dflash2 grouped conv: matches the reference loop");
  return 0;
}
