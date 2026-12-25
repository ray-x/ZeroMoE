#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "moe_routed_ggml.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr int D = 256, K = 2, E = 2;

std::vector<uint8_t> weights(ggml_type type, float scale, bool poison) {
  std::vector<float> input(size_t(D) * D * E);
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = scale * std::sin(float(i % 991) * 0.13f);
  std::vector<float> importance(D, 1.0f);
  std::vector<uint8_t> out(ggml_row_size(type, D) * D * E);
  ggml_quantize_init(type);
  if (ggml_quantize_chunk(type, input.data(), out.data(), 0, D * E, D,
                          importance.data()) != out.size())
    throw std::runtime_error("quantization failed");
  if (poison) {
    const size_t expert_bytes = out.size() / E;
    const size_t block_bytes = ggml_type_size(type);
    const size_t scale_offset = type == GGML_TYPE_Q2_K ? block_bytes - 4 : 0;
    for (size_t i = expert_bytes; i < out.size(); i += block_bytes) {
      out[i + scale_offset] = 0;
      out[i + scale_offset + 1] = 0x7e;
    }
  }
  return out;
}

bool run(ggml_backend_t backend, ggml_type type, int tokens) {
  ggml_context *ctx = ggml_init({ggml_tensor_overhead() * 128 +
                                  ggml_graph_overhead_custom(128, false) + 4096,
                                  nullptr, true});
  if (!ctx) throw std::runtime_error("context allocation failed");
  auto tensor = [&](ggml_type t) { return ggml_new_tensor_3d(ctx, t, D, D, E); };
  moe_routed::ExpertWeights p0{nullptr, tensor(type), tensor(type), tensor(type)};
  moe_routed::ExpertWeights p1{nullptr, tensor(type), tensor(type), tensor(type)};
  moe_routed::ExpertWeights full{nullptr, tensor(type), tensor(type), tensor(type)};
  auto *input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, tokens);
  auto *ids0 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, tokens);
  auto *ids1 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, tokens);
  auto *ids_ref = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, tokens);
  auto *route_weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, tokens);
  auto f0 = moe_routed::expert_ffn(ctx, p0, input, ids0);
  auto f1 = moe_routed::expert_ffn(ctx, p1, input, ids1);
  auto expected = moe_routed::expert_ffn(ctx, full, input, ids_ref);
  auto *merged = ggml_add(ctx, f0.down, f1.down);
  auto *result = moe_routed::sum_topk(ctx, ggml_mul(ctx, merged, route_weights), D, tokens, K);
  auto *reference = moe_routed::sum_topk(ctx, ggml_mul(ctx, expected.down, route_weights), D, tokens, K);
  auto *graph = ggml_new_graph_custom(ctx, 128, false);
  for (auto *t : {f0.down, f1.down, merged, expected.down, result, reference}) {
    ggml_set_output(t);
    ggml_build_forward_expand(graph, t);
  }
  auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  if (!buffer) throw std::runtime_error("backend allocation failed");
  auto a = weights(type, 0.1f, true);
  auto b = weights(type, 0.07f, true);
  auto both = a;
  const size_t one = a.size() / E;
  std::memcpy(both.data() + one, b.data(), one);
  for (auto *t : {p0.gate, p0.up, p0.down}) ggml_backend_tensor_set(t, a.data(), 0, a.size());
  for (auto *t : {p1.gate, p1.up, p1.down}) ggml_backend_tensor_set(t, b.data(), 0, b.size());
  for (auto *t : {full.gate, full.up, full.down}) ggml_backend_tensor_set(t, both.data(), 0, both.size());
  std::vector<float> x(size_t(D) * tokens), rw(size_t(K) * tokens);
  std::vector<int32_t> i0(size_t(K) * tokens), i1(i0.size()), ir(i0.size());
  for (int t = 0; t < tokens; ++t) {
    for (int d = 0; d < D; ++d) x[size_t(t) * D + d] = std::sin(float(t + d) * 0.1f);
    for (int k = 0; k < K; ++k) {
      const size_t i = size_t(t) * K + k;
      const int owner = (t + k) % E;
      ir[i] = owner;
      i0[i] = owner == 0 ? 0 : -1;
      i1[i] = owner == 1 ? 0 : -1;
      rw[i] = k == 0 ? 0.0f : 0.75f;
    }
  }
  ggml_backend_tensor_set(input, x.data(), 0, x.size() * sizeof(float));
  ggml_backend_tensor_set(ids0, i0.data(), 0, i0.size() * sizeof(int32_t));
  ggml_backend_tensor_set(ids1, i1.data(), 0, i1.size() * sizeof(int32_t));
  ggml_backend_tensor_set(ids_ref, ir.data(), 0, ir.size() * sizeof(int32_t));
  ggml_backend_tensor_set(route_weights, rw.data(), 0, rw.size() * sizeof(float));
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("graph compute failed");
  std::vector<float> pool0(size_t(D) * K * tokens), pool1(pool0.size()), actual(pool0.size()), want(pool0.size());
  ggml_backend_tensor_get(f0.down, pool0.data(), 0, pool0.size() * sizeof(float));
  ggml_backend_tensor_get(f1.down, pool1.data(), 0, pool1.size() * sizeof(float));
  ggml_backend_tensor_get(merged, actual.data(), 0, actual.size() * sizeof(float));
  ggml_backend_tensor_get(expected.down, want.data(), 0, want.size() * sizeof(float));
  bool ok = true, zero_weight_owner_nonzero = false;
  for (size_t i = 0; i < actual.size(); ++i) {
    const size_t route = i / D;
    ok &= std::isfinite(actual[i]) && actual[i] == want[i];
    ok &= i0[route] >= 0 || pool0[i] == 0.0f;
    ok &= i1[route] >= 0 || pool1[i] == 0.0f;
    if (rw[route] == 0.0f && want[i] != 0.0f) zero_weight_owner_nonzero = true;
  }
  std::vector<float> y(size_t(D) * tokens), yr(y.size());
  ggml_backend_tensor_get(result, y.data(), 0, y.size() * sizeof(float));
  ggml_backend_tensor_get(reference, yr.data(), 0, yr.size() * sizeof(float));
  for (size_t i = 0; i < y.size(); ++i) ok &= std::isfinite(y[i]) && y[i] == yr[i];
  ok &= zero_weight_owner_nonzero;
  std::printf("%s tokens=%d inactive/NaN/zero-owner %s\n", ggml_type_name(type), tokens, ok ? "PASS" : "FAIL");
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  return ok;
}

bool run_pruned_batch(ggml_backend_t backend, ggml_type type) {
  constexpr int tokens = 64, retained = 2, prefix = tokens - retained;
  auto *ctx = ggml_init({ggml_tensor_overhead() * 128 +
                         ggml_graph_overhead_custom(128, false) + 4096,
                         nullptr, true});
  if (!ctx) throw std::runtime_error("context allocation failed");
  auto tensor = [&] { return ggml_new_tensor_3d(ctx, type, D, D, E); };
  moe_routed::ExpertWeights w{nullptr, tensor(), tensor(), tensor()};
  auto *input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, tokens);
  auto *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, tokens);
  auto *inactive = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, prefix);
  auto *tail_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, retained);
  auto *tail_input = ggml_cont(ctx, ggml_view_3d(
      ctx, input, D, 1, retained, input->nb[1], input->nb[2], prefix * input->nb[2]));
  auto *padded_input = ggml_pad_ext(ctx, tail_input, 0, 0, 0, 0, prefix, 0, 0, 0);
  auto *padded_ids = ggml_concat(ctx, inactive, tail_ids, 1);
  auto full = moe_routed::expert_ffn(ctx, w, input, ids);
  auto pruned = moe_routed::expert_ffn(ctx, w, padded_input, padded_ids);
  auto *graph = ggml_new_graph_custom(ctx, 128, false);
  for (auto *t : {full.down, pruned.down}) {
    ggml_set_output(t);
    ggml_build_forward_expand(graph, t);
  }
  auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  if (!buffer) throw std::runtime_error("backend allocation failed");
  auto weight = weights(type, 0.1f, false);
  for (auto *t : {w.gate, w.up, w.down})
    ggml_backend_tensor_set(t, weight.data(), 0, weight.size());
  std::vector<float> x(size_t(D) * tokens);
  std::vector<int32_t> routes(size_t(K) * tokens), missing(size_t(K) * prefix, -1);
  for (int t = 0; t < tokens; ++t) {
    for (int d = 0; d < D; ++d) x[size_t(t) * D + d] = std::sin(float(t + d) * 0.1f);
    for (int k = 0; k < K; ++k) routes[size_t(t) * K + k] = (t + k) % E;
  }
  ggml_backend_tensor_set(input, x.data(), 0, x.size() * sizeof(float));
  ggml_backend_tensor_set(ids, routes.data(), 0, routes.size() * sizeof(int32_t));
  ggml_backend_tensor_set(inactive, missing.data(), 0, missing.size() * sizeof(int32_t));
  ggml_backend_tensor_set(tail_ids, routes.data() + size_t(prefix) * K, 0, retained * K * sizeof(int32_t));
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("pruned batch graph compute failed");
  std::vector<float> expected(size_t(D) * K * tokens), actual(expected.size());
  ggml_backend_tensor_get(full.down, expected.data(), 0, expected.size() * sizeof(float));
  ggml_backend_tensor_get(pruned.down, actual.data(), 0, actual.size() * sizeof(float));
  bool ok = true;
  for (size_t i = 0; i < actual.size(); ++i)
    ok &= std::isfinite(actual[i]) && (i < size_t(prefix) * K * D ? actual[i] == 0.0f : actual[i] == expected[i]);
  std::printf("%s padded inactive prefix %s\n", ggml_type_name(type), ok ? "PASS" : "FAIL");
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  return ok;
}
}  // namespace

int main() {
  auto backend = ggml_backend_cuda_init(0);
  if (!backend) throw std::runtime_error("CUDA backend unavailable");
  bool ok = true;
  for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS,
                    GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                    GGML_TYPE_Q2_K})
    for (int tokens : {1, 4, 32, 64, 2688}) ok &= run(backend, type, tokens);
  for (auto type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K})
    ok &= run_pruned_batch(backend, type);
  ggml_backend_free(backend);
  return ok ? 0 : 1;
}
