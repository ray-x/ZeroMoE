// The CPU lane's threaded relu(c tanh(x/c))^2 must equal the ggml operations of the reference bit
// for bit.
#include "ggml-cpu.h"
#include "moe_routed_ggml.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

int main() {
  constexpr int64_t kWidth = 7168, kRows = 10, kTokens = 3;
  constexpr float kClamp = 16.0f;
  ggml_context *ctx = ggml_init({64u << 20, nullptr, false});
  ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kWidth, kRows, kTokens);
  auto *data = static_cast<float *>(x->data);
  std::mt19937 rng(5);
  std::normal_distribution<float> wide(0.0f, 20.0f), narrow(0.0f, 0.01f);
  for (int64_t i = 0; i < ggml_nelements(x); ++i) data[i] = i % 3 ? wide(rng) : narrow(rng);
  const float edge[] = {0.0f,
                        -0.0f,
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::denorm_min(),
                        1e30f,
                        -1e30f};
  std::memcpy(data, edge, sizeof edge);
  ggml_tensor *reference = moe_routed::relu_clamp_sqr(ctx, x, kClamp);
  ggml_tensor *threaded = moe_routed::relu_clamp_sqr_cpu(ctx, x, kClamp);
  ggml_cgraph *graph = ggml_new_graph(ctx);
  ggml_build_forward_expand(graph, reference);
  ggml_build_forward_expand(graph, threaded);
  int failures = 0;
  for (int threads : {1, 3, 9}) {
    std::memset(threaded->data, 0x55, ggml_nbytes(threaded));
    if (ggml_graph_compute_with_ctx(ctx, graph, threads) != GGML_STATUS_SUCCESS ||
        std::memcmp(reference->data, threaded->data, ggml_nbytes(reference)) != 0) {
      std::printf("FAIL: %d threads\n", threads);
      ++failures;
    }
  }
  ggml_free(ctx);
  if (!failures) std::puts("PASS: threaded activation is bitwise equal");
  return failures != 0;
}
