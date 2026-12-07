// inkling2_expert_microbench.cpp -- isolate Inkling's routed-expert matmul cost.
//
// Times ggml_mul_mat_id for the real Inkling expert geometry on the CUDA
// backend:
//   gate/up: [D, 2F, E] x [D, S] with ids [K, S]
//   down:    [F, D, E]  x [F, S] with ids [K, S]
//
// for decode (S=1), small prefill (S=64) and prefill (S=1024), with the
// gate/up and down types the UD-IQ3_XXS GGUF actually uses. It also times a
// dense ggml_mul_mat of one expert at the same S, so the routed-vs-dense
// overhead is visible.
//
// Build against the worktree's pinned GGML:
//   g++ -O3 -std=c++17 -I build_ggml_prefill/ggml-src/ggml/include \
//     tools/inkling2_expert_microbench.cpp \
//     -L build_ggml_prefill/ggml-build/src -lggml -lggml-base -lggml-cpu \
//     -L build_ggml_prefill/ggml-build/src/ggml-cuda -lggml-cuda \
//     -lcudart -lcublas -lcublasLt -o build_microbench/inkling2_expert_microbench
//
// Run with LD_LIBRARY_PATH covering the three library directories.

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

constexpr int64_t D = 2304;  // hidden
constexpr int64_t F = 1152;  // expert intermediate
constexpr int64_t E = 128;   // routed experts
constexpr int64_t K = 8;     // top-k

double now_s() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct Result {
  double ms = 0;
  double gbs = 0;
  double tflops = 0;
};

Result time_graph(ggml_backend_t backend, ggml_cgraph *graph, int warmup, int reps,
                  double bytes, double flops) {
  for (int i = 0; i < warmup; ++i) {
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
      return {};
    }
  }
  ggml_backend_synchronize(backend);
  const double t0 = now_s();
  for (int i = 0; i < reps; ++i) {
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
      return {};
    }
  }
  ggml_backend_synchronize(backend);
  const double dt = (now_s() - t0) / reps;
  Result r;
  r.ms = dt * 1e3;
  r.gbs = bytes / dt / 1e9;
  r.tflops = flops / dt / 1e12;
  return r;
}

void fill_ids(ggml_tensor *ids, int64_t s) {
  std::vector<int32_t> v(size_t(K * s));
  for (int64_t t = 0; t < s; ++t) {
    for (int64_t k = 0; k < K; ++k) {
      v[size_t(t * K + k)] = int32_t((t * K + k) % E);
    }
  }
  ggml_backend_tensor_set(ids, v.data(), 0, v.size() * sizeof(int32_t));
}

struct Case {
  const char *gate_up_name;
  ggml_type gate_up_type;
  const char *down_name;
  ggml_type down_type;
};

} // namespace

int main(int argc, char **argv) {
  int device_index = 1; // 5060 Ti when both cards are visible
  int warmup = 5;
  int reps = 20;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device_index = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "usage: %s [--device N] [--reps N] [--warmup N]\n", argv[0]);
      return 2;
    }
  }

  ggml_backend_load_all();
  ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
  if (!dev) {
    std::fprintf(stderr, "no GPU backend registered\n");
    return 2;
  }
  std::printf("device: %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
  ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
  if (!backend) {
    std::fprintf(stderr, "backend init failed; set --device via CUDA_VISIBLE_DEVICES\n");
    return 2;
  }
  (void) device_index;

  const Case cases[] = {
      {"IQ3_XXS", GGML_TYPE_IQ3_XXS, "NVFP4", GGML_TYPE_NVFP4},
      {"IQ2_S",   GGML_TYPE_IQ2_S,   "IQ4_NL", GGML_TYPE_IQ4_NL},
      {"Q8_0",    GGML_TYPE_Q8_0,    "Q8_0",  GGML_TYPE_Q8_0},
      {"NVFP4",   GGML_TYPE_NVFP4,   "NVFP4", GGML_TYPE_NVFP4},
  };
  const int64_t sizes[] = {1, 64, 1024, 2048, 4096, 8192};

  std::printf("%-8s %-8s %6s %10s %10s %10s %10s %10s\n",
              "gate_up", "down", "S", "routed_ms", "routed_GB/s", "routed_TF/s",
              "dense_ms", "dense_TF/s");

  for (const Case &c : cases) {
    for (int64_t s : sizes) {
      ggml_init_params params{};
      params.mem_size = 1024ull * 1024ull * 1024ull;
      params.mem_buffer = nullptr;
      params.no_alloc = true;
      ggml_context *ctx = ggml_init(params);
      if (!ctx) return 2;

      ggml_tensor *gu_w = ggml_new_tensor_3d(ctx, c.gate_up_type, D, 2 * F, E);
      ggml_tensor *dn_w = ggml_new_tensor_3d(ctx, c.down_type, F, D, E);
      // mul_mat_id requires b 3D: [ne0, 1, n_tokens], ids [k, n_tokens].
      ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, s);
      ggml_tensor *y = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, F, 1, s);
      ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, s);

      ggml_cgraph *graph = ggml_new_graph(ctx);
      ggml_tensor *gu = ggml_mul_mat_id(ctx, gu_w, x, ids);
      ggml_tensor *dn = ggml_mul_mat_id(ctx, dn_w, y, ids);
      ggml_build_forward_expand(graph, gu);
      ggml_build_forward_expand(graph, dn);

      if (!ggml_backend_dev_supports_op(dev, gu) || !ggml_backend_dev_supports_op(dev, dn)) {
        std::printf("%-8s %-8s %6lld %10s %10s %10s %10s %10s\n", c.gate_up_name, c.down_name,
                    (long long) s, "unsupported", "-", "-", "-", "-");
        ggml_free(ctx);
        continue;
      }

      ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
      if (!buf) {
        std::fprintf(stderr, "allocation failed at S=%lld\n", (long long) s);
        ggml_free(ctx);
        return 2;
      }
      ggml_backend_buffer_clear(buf, 0);
      fill_ids(ids, s);

      const int64_t routes = K * s;
      const int64_t distinct = std::min<int64_t>(E, routes);
      const double gu_per_expert = double(ggml_nbytes(gu_w)) / E;
      const double dn_per_expert = double(ggml_nbytes(dn_w)) / E;
      const double routed_bytes = distinct * (gu_per_expert + dn_per_expert);
      const double routed_flops = double(routes) *
          (2.0 * D * 2.0 * F + 2.0 * F * D);
      const int r = (s == 1) ? std::max(reps, 100) : reps;
      Result routed = time_graph(backend, graph, warmup, r, routed_bytes, routed_flops);

      // Dense reference: one expert for every token, no routing.
      ggml_init_params dp{};
      dp.mem_size = 512ull * 1024ull * 1024ull;
      dp.no_alloc = true;
      ggml_context *dctx = ggml_init(dp);
      ggml_tensor *dgu_w = ggml_new_tensor_2d(dctx, c.gate_up_type, D, 2 * F);
      ggml_tensor *ddn_w = ggml_new_tensor_2d(dctx, c.down_type, F, D);
      ggml_tensor *dx = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, D, s);
      ggml_tensor *dy = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, F, s);
      ggml_cgraph *dgraph = ggml_new_graph(dctx);
      ggml_tensor *dgu = ggml_mul_mat(dctx, dgu_w, dx);
      ggml_tensor *ddn = ggml_mul_mat(dctx, ddn_w, dy);
      ggml_build_forward_expand(dgraph, dgu);
      ggml_build_forward_expand(dgraph, ddn);
      ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors(dctx, backend);
      if (dbuf) {
        ggml_backend_buffer_clear(dbuf, 0);
        const double dense_bytes = double(ggml_nbytes(dgu_w) + ggml_nbytes(ddn_w));
        const double dense_flops = double(s) * (2.0 * D * 2.0 * F + 2.0 * F * D);
        Result dense = time_graph(backend, dgraph, warmup, r, dense_bytes, dense_flops);
        std::printf("%-8s %-8s %6lld %10.3f %10.1f %10.3f %10.3f %10.3f\n",
                    c.gate_up_name, c.down_name, (long long) s,
                    routed.ms, routed.gbs, routed.tflops, dense.ms, dense.tflops);
      } else {
        std::printf("%-8s %-8s %6lld %10.3f %10.1f %10.3f %10s %10s\n",
                    c.gate_up_name, c.down_name, (long long) s,
                    routed.ms, routed.gbs, routed.tflops, "-", "-");
      }
      ggml_backend_buffer_free(dbuf);
      ggml_free(dctx);
      ggml_backend_buffer_free(buf);
      ggml_free(ctx);
      std::fflush(stdout);
    }
  }

  ggml_backend_free(backend);
  return 0;
}
