#include "inkling2_attention.hpp"
#include "inkling2_inputs.hpp"
#include "inkling2_layer.hpp"
#include "inkling2_moe.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
constexpr int D = 2, E = 2, capacity = 8, slots = 8;

// mix() over two blocks against a float reference of its [queries, hidden, tokens]
// result, with the state stacks shared between graphs and without.
void test_depth_mix() {
  constexpr int hidden = 8, tokens = 2, queries = 4, depth = 3;
  ggml_context *ctx = ggml_init({4 << 20, nullptr, true});
  ggml_backend_t cpu = ggml_backend_cpu_init();
  if (!ctx || !cpu) throw std::runtime_error("mix test initialization failed");
  // depth order of the mixed states: block1, block0, cur
  ggml_tensor *rows[depth];
  for (auto &row : rows) row = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, tokens);
  auto *q1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, queries);
  auto *q2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, queries);
  const std::vector<ggml_tensor *> blocks{rows[1], rows[0]};
  inkling2::MixCache cache;
  auto *alone1 = inkling2::mix(ctx, blocks, rows[2], q1, hidden, tokens);
  auto *alone2 = inkling2::mix(ctx, blocks, rows[2], q2, hidden, tokens);
  auto *cached1 = inkling2::mix(ctx, blocks, rows[2], q1, hidden, tokens, &cache);
  auto *cached2 = inkling2::mix(ctx, blocks, rows[2], q2, hidden, tokens, &cache);
  auto *graph = ggml_new_graph(ctx);
  for (auto *output : {alone1, alone2, cached1, cached2})
    ggml_build_forward_expand(graph, output);
  auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
  if (!buffer) throw std::runtime_error("mix test allocation failed");
  std::vector<float> x[depth], query[2];
  for (int n = 0; n < depth; ++n) {
    for (int i = 0; i < hidden * tokens; ++i)
      x[n].push_back(float((i * (n + 2) + n) % 9 - 4) / 3.0f);
    ggml_backend_tensor_set(rows[n], x[n].data(), 0, x[n].size() * sizeof(float));
  }
  for (int i = 0; i < hidden * queries; ++i) {
    query[0].push_back(float(i % 7 - 3) / 5.0f);
    query[1].push_back(float((i * 3) % 11 - 5) / 6.0f);
  }
  ggml_backend_tensor_set(q1, query[0].data(), 0, query[0].size() * sizeof(float));
  ggml_backend_tensor_set(q2, query[1].data(), 0, query[1].size() * sizeof(float));
  if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("mix test graph failed");
  for (int which = 0; which < 2; ++which) {
    std::vector<float> alone(hidden * queries * tokens), cached(alone.size());
    ggml_backend_tensor_get(which ? alone2 : alone1, alone.data(), 0, alone.size() * sizeof(float));
    ggml_backend_tensor_get(which ? cached2 : cached1, cached.data(), 0, cached.size() * sizeof(float));
    if (alone != cached) throw std::runtime_error("cached mix differs from an independent mix");
    for (int t = 0; t < tokens; ++t) {
      float state[depth][hidden];
      for (int n = 0; n < depth; ++n) {
        float sum = 0;
        for (int h = 0; h < hidden; ++h) sum += x[n][t * hidden + h] * x[n][t * hidden + h];
        for (int h = 0; h < hidden; ++h)
          state[n][h] = x[n][t * hidden + h] / std::sqrt(sum / hidden + 1e-6f);
      }
      for (int q = 0; q < queries; ++q) {
        float p[depth], total = 0;
        for (int n = 0; n < depth; ++n) {
          float score = 0;
          for (int h = 0; h < hidden; ++h) score += state[n][h] * query[which][q * hidden + h];
          p[n] = std::exp(score / std::sqrt(float(hidden)));
          total += p[n];
        }
        for (int h = 0; h < hidden; ++h) {
          float expected = 0;
          for (int n = 0; n < depth; ++n) expected += p[n] / total * state[n][h];
          if (std::fabs(alone[q + queries * (h + hidden * t)] - expected) > 1e-5f)
            throw std::runtime_error("depth mix differs from the float reference");
        }
      }
    }
  }
  ggml_backend_buffer_free(buffer);
  ggml_backend_free(cpu);
  ggml_free(ctx);
}

struct TestGraph {
  ggml_cgraph *graph;
  ggml_tensor *input, *indices, *positions, *mask, *logits;
  int tokens;
};

struct Fixture {
  ggml_context *ctx = ggml_init({64 << 20, nullptr, true});
  ggml_backend_t cpu = ggml_backend_cpu_init();
  ggml_backend_buffer_t buffer = nullptr;
  ggml_tensor *identity, *gate, *qclip, *rel, *relclip, *table, *conv;
  ggml_tensor *norm, *query, *query3, *msg_query, *ctrl_down, *ctrl_up, *router;
  ggml_tensor *packed, *down, *scale, *head;
  ggml_tensor *keys[slots], *values[slots], *history[slots];

  Fixture() {
    if (!ctx || !cpu) throw std::runtime_error("ggml initialization failed");
    ggml_backend_cpu_set_n_threads(cpu, 1);
    identity = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
    gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
    qclip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
    rel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
    relclip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
    table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, capacity);
    conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, D);
    norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    query = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    query3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 3);
    msg_query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 4);
    ctrl_down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * D, 1);
    ctrl_up = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, D);
    router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, E);
    packed = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 2 * D, E);
    down = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, D, E);
    scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
    head = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 3);
    for (int i = 0; i < slots; ++i) {
      keys[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D, capacity);
      values[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D, capacity);
      history[i] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 4 * D, 1);
    }
  }

  TestGraph build(int tokens) {
    TestGraph g;
    g.tokens = tokens;
    g.graph = ggml_new_graph_custom(ctx, 8192, false);
    g.input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, tokens);
    g.indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens);
    g.positions = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, capacity, tokens);
    g.mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, capacity, tokens, 1, 1);
    auto *tau = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, tokens), 1.0f);
    inkling2::LayerWeights w;
    w.q = w.k = w.v = w.output = identity;
    w.gate = gate; w.q_clip = qclip; w.relative = w.sink = rel; w.relative_clip = relclip;
    w.k_conv = w.v_conv = w.attn_conv = w.ffn_conv = conv;
    w.attn_norm = w.ffn_norm = norm; w.attn_res_query = w.ffn_res_query = query;
    w.q_norm = w.k_norm = w.v_norm = norm;
    w.k_conv_proj = w.v_conv_proj = gate;
    for (int j = 0; j < 4; ++j) {
      w.control.down[j] = ctrl_down;
      w.control.gain[j] = w.control.forget[j] = ctrl_up;
    }
    inkling2::LayerConfig c;
    c.heads = c.kv_heads = 1; c.head_dim = D; c.res_block_size = 1;
    c.hidden = D; c.tokens = tokens; c.sliding = true;
    c.eps = 1e-6f; c.qk_clip = c.relative_clip = 4;
    moe_routed::ExpertWeights experts;
    experts.gate_up = packed; experts.down = down;
    auto stack = inkling2::build_loop_stack(
        ctx, inkling2::token_input(ctx, g.input, norm, c.eps), 4, 1, 3, 3, D, tokens,
        [&](int slot, int physical, ggml_tensor *x, std::vector<ggml_tensor *> &blocks,
            ggml_tensor *messages) {
          c.physical = physical;
          c.sliding = physical != 2;
          auto weights = w;
          if (physical == 0) weights.attn_res_query = nullptr;
          else if (!c.sliding) weights.attn_res_query = query3;
          inkling2::LayerHooks hooks;
          hooks.store_conv = [&](ggml_tensor *last, int64_t offset) {
            auto *dst = ggml_view_3d(ctx, history[slot], 1, last->ne[1], 1,
                                     history[slot]->nb[1], history[slot]->nb[2],
                                     offset * history[slot]->nb[1]);
            ggml_build_forward_expand(g.graph, ggml_cpy(ctx, last, dst));
          };
          hooks.attention = [&](ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                                ggml_tensor *r, ggml_tensor *sink) {
            return inkling2::attention(ctx, g.graph, q, k, v, r, sink, table,
                                       nullptr, g.positions, g.mask, keys[slot], values[slot],
                                       g.indices, 1, 1, D, capacity, tokens);
          };
          hooks.moe = [&](ggml_tensor *input) {
            return inkling2::moe(ctx, g.graph, input, router, nullptr, experts,
                                 scale, scale, E, 2, tokens, 1, 4, 25).output;
          };
          return inkling2::layer(ctx, x, blocks, messages, history[slot], tau, c, weights, hooks);
        }, [&](int) { return msg_query; });
    g.logits = inkling2::output_logits(ctx, stack.output, stack.blocks, query,
                                       norm, head, D, tokens, 2, c.eps, 3, true);
    ggml_build_forward_expand(g.graph, g.logits);
    return g;
  }

  void allocate() {
    buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buffer) throw std::runtime_error("ggml tensor allocation failed");
    ggml_backend_buffer_clear(buffer, 0);
    const float ident[] = {1, 0, 0, 1}, ones[] = {1, 1};
    const float conv_weights[] = {.1f, .2f, .1f, .2f};
    const float expert_weights[] = {1, 0, 0, 1, 1, 0, 0, 1,
                                     1, 0, 0, 1, 1, 0, 0, 1};
    const float downs[] = {1, 0, 0, 1, 1, 0, 0, 1};
    const float head_weights[] = {1, 0, 0, 1, 1, 1};
    const float ctrl_d[] = {.05f, .1f, .15f, .2f}, ctrl_g[] = {.02f, -.01f};
    ggml_backend_tensor_set(identity, ident, 0, sizeof(ident));
    ggml_backend_tensor_set(qclip, ones, 0, sizeof(ones));
    ggml_backend_tensor_set(relclip, ones, 0, sizeof(float));
    ggml_backend_tensor_set(conv, conv_weights, 0, sizeof(conv_weights));
    ggml_backend_tensor_set(norm, ones, 0, sizeof(ones));
    ggml_backend_tensor_set(router, ident, 0, sizeof(ident));
    ggml_backend_tensor_set(packed, expert_weights, 0, sizeof(expert_weights));
    ggml_backend_tensor_set(down, downs, 0, sizeof(downs));
    ggml_backend_tensor_set(scale, ones, 0, sizeof(ones));
    ggml_backend_tensor_set(head, head_weights, 0, sizeof(head_weights));
    ggml_backend_tensor_set(ctrl_down, ctrl_d, 0, sizeof(ctrl_d));
    ggml_backend_tensor_set(ctrl_up, ctrl_g, 0, sizeof(ctrl_g));
  }

  void clear_state() {
    std::vector<uint8_t> zero_k(ggml_nbytes(keys[0]), 0);
    std::vector<uint8_t> zero_h(ggml_nbytes(history[0]), 0);
    for (int i = 0; i < slots; ++i) {
      ggml_backend_tensor_set(keys[i], zero_k.data(), 0, zero_k.size());
      ggml_backend_tensor_set(values[i], zero_k.data(), 0, zero_k.size());
      ggml_backend_tensor_set(history[i], zero_h.data(), 0, zero_h.size());
    }
  }

  std::vector<float> run(const TestGraph &g, int pos, const float *input) {
    std::vector<int32_t> indices(g.tokens), positions(size_t(g.tokens) * capacity);
    std::vector<float> mask(size_t(g.tokens) * capacity);
    if (!inkling2::attention_inputs(pos, g.tokens, capacity, capacity, capacity, 1,
                                    indices, positions, mask))
      throw std::runtime_error("invalid test input");
    ggml_backend_tensor_set(g.input, input, 0, size_t(g.tokens) * D * sizeof(float));
    ggml_backend_tensor_set(g.indices, indices.data(), 0, indices.size() * sizeof(int32_t));
    ggml_backend_tensor_set(g.positions, positions.data(), 0, positions.size() * sizeof(int32_t));
    ggml_backend_tensor_set(g.mask, mask.data(), 0, mask.size() * sizeof(float));
    if (ggml_backend_graph_compute(cpu, g.graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("graph compute failed");
    std::vector<float> result(2);
    ggml_backend_tensor_get(g.logits, result.data(), 0, result.size() * sizeof(float));
    return result;
  }
  ~Fixture() {
    if (buffer) ggml_backend_buffer_free(buffer);
    if (cpu) ggml_backend_free(cpu);
    if (ctx) ggml_free(ctx);
  }
};
} // namespace

int main() {
  try {
    test_depth_mix();
    Fixture fixture;
    const auto batch = fixture.build(2);
    const auto step = fixture.build(1);
    fixture.allocate();
    const float inputs[] = {1, 2, .5f, 1.5f};
    auto batched = fixture.run(batch, 0, inputs);
    fixture.clear_state();
    fixture.run(step, 0, inputs);
    auto incremental = fixture.run(step, 1, inputs + D);
    for (int i = 0; i < 2; ++i)
      if (!std::isfinite(batched[i]) || std::abs(batched[i] - incremental[i]) > 1e-4f)
        throw std::runtime_error("batched prefill differs from recurrent token steps");
    std::puts("PASS: looped graph batched/step KV and convolution handoff");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
