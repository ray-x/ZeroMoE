// MiniCPM5 MoE full graph. The operation sequence and node order follow llama.cpp a48159cd9
// (src/models/minicpm5-moe.cpp and the build_* helpers in src/llama-graph.cpp); do not reorder or fuse without a
// same-input boundary comparison (tools/compare_minicpm5_trace.py).
#include "minicpm5_graph.hpp"
#include "minicpm5_spec.hpp"

#include "engine.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "cuda_manager.hpp"
#include "dense_host_copies.hpp"
#include "full_graph_boundary_probe.hpp"
#include "ggml_moe_backend.hpp"
#include "live_telemetry.hpp"
#include "moe_routed_config.hpp"

#include "ggml-cuda.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace zeromoe::graph;
constexpr size_t kMetaBytes = 2ull << 20;
constexpr size_t kGraphContextBytes = 16ull << 20;
constexpr int kGraphNodes = 8192;

struct ModelState {
  StreamingEngine *engine = nullptr;
  ggml_backend_t cuda = nullptr;
  ggml_context *ctx = nullptr, *kv_ctx = nullptr;
  ggml_backend_buffer_t weights_buffer = nullptr, kv_buffer = nullptr;
  std::unordered_map<std::string, ggml_tensor *> weights;
  std::vector<ggml_tensor *> k, v;  // per layer, F16 [head_dim * kv heads, capacity]
  int capacity = 0;
  int last_position = -1;
  size_t host_reserved = 0;
  ~ModelState() {
    if (cuda) ggml_backend_synchronize(cuda);
    zeromoe::live::release(kv_buffer);
    zeromoe::live::release(weights_buffer);
    if (kv_buffer) ggml_backend_buffer_free(kv_buffer);
    if (weights_buffer) ggml_backend_buffer_free(weights_buffer);
    if (kv_ctx) ggml_free(kv_ctx);
    if (ctx) ggml_free(ctx);
    MemoryGuard::release_host_bytes(host_reserved);
  }
};

struct MiniCpmGraph : GraphCore {
  int active_kv = 0;
  ggml_tensor *kv_rows = nullptr;    // I64 [S]: cache row of each token
  ggml_tensor *out_ids = nullptr;    // I32 [1]: the row whose logits are computed
  ggml_tensor *prediction = nullptr; // argmax of the logits, decode only
  ~MiniCpmGraph() {
    if (sched) {
      ggml_backend_sched_synchronize(sched);
      zeromoe::live::release(sched);
      ggml_backend_sched_free(sched);
      sched = nullptr;
    }
    if (cpu) ggml_backend_free(cpu);
    release_core();
  }
};

std::unique_ptr<ModelState> model;
std::unique_ptr<MiniCpmGraph> decode, prefill;

int kv_capacity_for(int max_t) { return ((max_t + 255) / 256) * 256; }

int prefill_batch(const StreamingEngine &engine) {
  return engine.prefill_batch_tokens > 0 ? engine.prefill_batch_tokens : minicpm5_default_prefill_batch;
}

ggml_tensor *weight(const std::string &name) {
  const auto it = model->weights.find(name);
  if (it == model->weights.end()) throw std::runtime_error("missing graph weight: " + name);
  return it->second;
}

void create_model(StreamingEngine &engine) {
  const auto &c = engine.model_file.architecture_config;
  auto state = std::make_unique<ModelState>();
  state->engine = &engine;
  state->capacity = kv_capacity_for(engine.max_t);
  state->cuda = static_cast<ggml_backend_t>(ggml_shared_backend(engine.gpu->get_core_device()));
  if (!state->cuda) throw std::runtime_error("CUDA backend unavailable");
  if (!MemoryGuard::try_reserve_host_bytes(2 * kMetaBytes)) throw std::runtime_error("host metadata budget exhausted");
  state->host_reserved = 2 * kMetaBytes;
  state->ctx = ggml_init({kMetaBytes, nullptr, true});
  state->kv_ctx = ggml_init({kMetaBytes, nullptr, true});
  if (!state->ctx || !state->kv_ctx || !engine.model_file.enable_mmap())
    throw std::runtime_error("cannot initialize weight metadata or map the GGUF");
  for (const auto &[name, meta] : engine.model_file.tensors) {
    if (name == "token_embd.weight") continue;  // the embedding lookup runs on the host
    ggml_tensor *t = new_tensor(state->ctx, static_cast<ggml_type>(meta.type),
                                std::vector<int64_t>(meta.shape.begin(), meta.shape.end()));
    if (!t || ggml_nbytes(t) != meta.size_bytes) throw std::runtime_error("invalid graph weight size: " + name);
    ggml_set_name(t, name.c_str());
    state->weights.emplace(name, t);
  }
  state->weights_buffer = ggml_backend_alloc_ctx_tensors(state->ctx, state->cuda);
  if (!state->weights_buffer) throw std::runtime_error("GPU weight allocation failed");
  ggml_backend_buffer_set_usage(state->weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  for (const auto &[name, t] : state->weights) {
    const auto &meta = engine.model_file.tensors.at(name);
    const auto *data = engine.model_file.mmap_bytes(meta, meta.offset, ggml_nbytes(t));
    if (!data) throw std::runtime_error("unmapped graph weight: " + name);
    ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
  }
  const int64_t kv_width = int64_t(c.head_dim) * c.n_head_kv;
  for (int l = 0; l < c.n_layers; ++l) {
    state->k.push_back(ggml_new_tensor_3d(state->kv_ctx, GGML_TYPE_F16, kv_width, state->capacity, 1));
    state->v.push_back(ggml_new_tensor_3d(state->kv_ctx, GGML_TYPE_F16, kv_width, state->capacity, 1));
  }
  state->kv_buffer = ggml_backend_alloc_ctx_tensors(state->kv_ctx, state->cuda);
  if (!state->kv_buffer) throw std::runtime_error("GPU KV allocation failed");
  ggml_backend_buffer_clear(state->kv_buffer, 0);
  LOG_INFO("[MINICPM5-GRAPH] loaded %zu weights (%.2f GiB) on GPU %d, KV capacity=%d (%.2f GiB)\n",
           state->weights.size(), ggml_backend_buffer_get_size(state->weights_buffer) / 1073741824.0,
           engine.gpu->get_core_device(), state->capacity,
           ggml_backend_buffer_get_size(state->kv_buffer) / 1073741824.0);
  if (engine.free_dense_host_copies)
    zeromoe::dense_host::release_dense_host_copies(
        engine, [&](const std::string &name, const QuantizedTensor &) { return state->weights.count(name) != 0; },
        /*mla_host_paths=*/false, "[MINICPM5-GRAPH]");
  model = std::move(state);
  if (auto *live = zeromoe::live::channel()) {  // every expert is resident, in the same buffer as the dense weights
    using namespace zeromoe::live;
    const int gpu = engine.gpu->get_core_device();
    size_t experts = 0;
    for (int l = c.first_dense; l < c.n_layers; ++l) {
      experts += size_t(c.n_experts) * engine.compute_expert_slab_bytes(l);
      for (int e = 0; e < c.n_experts; ++e) live->graph_slot(gpu, l, e, e, SlotState::Ready, kPinned);
    }
    const size_t weights = ggml_backend_buffer_get_size(model->weights_buffer);
    live->claim(model->weights_buffer, gpu, Region::Dense, weights > experts ? weights - experts : 0);
    live->claim(model->kv_buffer, gpu, Region::Context, ggml_backend_buffer_get_size(model->kv_buffer));
  }
}

// llama_graph_context::build_ffn, LLM_FFN_PAR + SILU: up, gate, swiglu_split, down.
ggml_tensor *glu_ffn(ggml_context *ctx, ggml_tensor *cur, const std::string &p, const char *suffix) {
  ggml_tensor *up = ggml_mul_mat(ctx, weight(p + "ffn_up" + suffix), cur);
  ggml_tensor *gate = ggml_mul_mat(ctx, weight(p + "ffn_gate" + suffix), cur);
  return ggml_mul_mat(ctx, weight(p + "ffn_down" + suffix), ggml_swiglu_split(ctx, gate, up));
}

std::unique_ptr<MiniCpmGraph> create_graph(StreamingEngine &engine, int tokens, int active_kv) {
  const auto start = std::chrono::steady_clock::now();
  const auto &c = engine.model_file.architecture_config;
  auto g = std::make_unique<MiniCpmGraph>();
  g->engine = &engine;
  g->S = tokens;
  g->D = c.hidden;
  g->device = engine.gpu->get_core_device();
  g->n_layers = c.n_layers;
  g->cuda = model->cuda;
  g->kv_capacity = model->capacity;
  g->decode_mode = tokens == 1;
  g->active_kv = active_kv;
  g->cpu = ggml_backend_cpu_init();  // the scheduler requires a CPU backend last; no node runs on it
  if (!g->cpu || !MemoryGuard::try_reserve_host_bytes(kGraphContextBytes))
    throw std::runtime_error("graph CPU backend or host budget unavailable");
  g->context_reservation_bytes = kGraphContextBytes;
  g->ctx = ggml_init({kGraphContextBytes, nullptr, true});
  if (!g->ctx) throw std::runtime_error("graph context allocation failed");
  ggml_context *ctx = g->ctx;
  g->graph = ggml_new_graph_custom(ctx, kGraphNodes, false);
  ggml_backend_t backends[] = {g->cuda, g->cpu};
  g->sched = ggml_backend_sched_new(backends, nullptr, 2, kGraphNodes, false, false);
  if (!g->graph || !g->sched) throw std::runtime_error("graph scheduler allocation failed");
  auto input = [&](ggml_type type, std::vector<int64_t> shape, const char *name) {
    auto *t = host_input(*g, ctx, type, shape, 0, name);
    if (!t) throw std::runtime_error(std::string("graph input allocation failed: ") + name);
    return t;
  };
  auto expand = [&](ggml_tensor *t) { ggml_build_forward_expand(g->graph, t); };
  auto tap = [&](int layer, const char *stage, ggml_tensor *t) { capture_full_graph_boundary(*g, layer, stage, t); };

  const int64_t hd = c.head_dim, heads = c.n_heads, kv_heads = c.n_head_kv;
  const float rope_base = engine.model_file.get_config_float("rope.freq_base", 0.0f);
  const int rope_ctx = engine.model_file.get_config_int("context_length", 0);
  g->input = input(GGML_TYPE_F32, {c.hidden, tokens}, "minicpm5_input");
  g->positions = input(GGML_TYPE_I32, {tokens}, "minicpm5_positions");
  g->kv_rows = input(GGML_TYPE_I64, {tokens}, "minicpm5_kv_rows");
  g->attn_mask = input(GGML_TYPE_F16, {active_kv, tokens, 1, 1}, "minicpm5_mask");
  g->out_ids = input(GGML_TYPE_I32, {1}, "minicpm5_out_ids");
  static_cast<int32_t *>(g->out_ids->data)[0] = tokens - 1;

  auto norm = [&](ggml_tensor *x, const std::string &name) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, c.eps), weight(name));
  };
  auto rope = [&](ggml_tensor *x) {
    return ggml_rope_ext(ctx, x, g->positions, nullptr, c.head_dim, GGML_ROPE_TYPE_NEOX, rope_ctx, rope_base, 1.0f,
                         0.0f, 1.0f, 32.0f, 1.0f);
  };

  ggml_tensor *x = g->input;
  int rows = tokens;
  for (int l = 0; l < c.n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    ggml_tensor *residual = x;
    ggml_tensor *cur = norm(x, p + "attn_norm.weight");
    tap(l, "attn_norm", cur);

    ggml_tensor *q = ggml_mul_mat(ctx, weight(p + "attn_q.weight"), cur);
    ggml_tensor *k = ggml_mul_mat(ctx, weight(p + "attn_k.weight"), cur);
    ggml_tensor *v = ggml_mul_mat(ctx, weight(p + "attn_v.weight"), cur);
    q = ggml_reshape_3d(ctx, q, hd, heads, tokens);
    k = ggml_reshape_3d(ctx, k, hd, kv_heads, tokens);
    v = ggml_reshape_3d(ctx, v, hd, kv_heads, tokens);
    ggml_tensor *gate = ggml_mul_mat(ctx, weight(p + "attn_gate.weight"), cur);
    q = rope(q);
    k = rope(k);
    expand(q);
    expand(v);
    expand(k);
    expand(ggml_set_rows(ctx, model->k[l], ggml_view_2d(ctx, k, hd * kv_heads, tokens, k->nb[2], 0), g->kv_rows));
    expand(ggml_set_rows(ctx, model->v[l], ggml_view_2d(ctx, v, hd * kv_heads, tokens, v->nb[2], 0), g->kv_rows));
    auto cached = [&](ggml_tensor *t) {
      ggml_tensor *view = ggml_view_4d(ctx, t, hd, kv_heads, active_kv, 1, ggml_row_size(t->type, hd),
                                       ggml_row_size(t->type, hd * kv_heads), t->nb[2], 0);
      return ggml_permute(ctx, view, 0, 2, 1, 3);
    };
    ggml_tensor *q4 = ggml_permute(ctx, ggml_view_4d(ctx, q, hd, heads, tokens, 1, q->nb[1], q->nb[2],
                                                     q->nb[2] * tokens, 0), 0, 2, 1, 3);
    ggml_tensor *k4 = cached(model->k[l]);
    ggml_tensor *v4 = cached(model->v[l]);
    cur = ggml_flash_attn_ext(ctx, q4, k4, v4, g->attn_mask, 1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
    ggml_prec_set_acc(cur, GGML_PREC_F32);
    cur = ggml_reshape_2d(ctx, cur, hd * heads, tokens);
    expand(cur);
    tap(l, "attn_out", cur);
    cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, gate));
    cur = ggml_mul_mat(ctx, weight(p + "attn_output.weight"), cur);
    if (l == c.n_layers - 1) {
      cur = ggml_get_rows(ctx, cur, g->out_ids);
      residual = ggml_get_rows(ctx, residual, g->out_ids);
      rows = 1;
    }
    ggml_tensor *ffn_in = ggml_add(ctx, cur, residual);
    tap(l, "ffn_inp", ffn_in);
    cur = norm(ffn_in, p + "ffn_norm.weight");
    tap(l, "pre_moe", cur);

    if (l < c.first_dense) {
      cur = glu_ffn(ctx, cur, p, ".weight");
    } else {
      const moe_routed::RouterSpec spec = moe_routed::router_spec(c, rows);
      moe_routed::RouterGateNodes gates;
      ggml_tensor *probs = moe_routed::gate_probs(ctx, spec, weight(p + "ffn_gate_inp.weight"), cur, &gates);
      ggml_tensor *ids = moe_routed::select_ids(ctx, spec, probs, weight(p + "exp_probs_b.bias"));
      ggml_tensor *weights = moe_routed::route_weights(ctx, spec, probs, ids);
      expand(weights);  // early, so that the CUDA top-k MoE fusion applies
      expand(cur);
      tap(l, "router_logits", gates.logits);
      tap(l, "router_probs", gates.probs);
      tap(l, "router_ids", ids);
      tap(l, "router_weights", weights);
      moe_routed::ExpertWeights experts;
      experts.gate = weight(p + "ffn_gate_exps.weight");
      experts.up = weight(p + "ffn_up_exps.weight");
      experts.down = weight(p + "ffn_down_exps.weight");
      auto ffn = moe_routed::expert_ffn(ctx, experts, ggml_reshape_3d(ctx, cur, c.hidden, 1, rows), ids);
      ggml_tensor *weighted = ggml_mul(ctx, ffn.down, weights);
      // All views first, then the additions: llama.cpp's order.
      std::vector<ggml_tensor *> parts(c.topk);
      for (int i = 0; i < c.topk; ++i) {
        parts[i] = ggml_view_2d(ctx, weighted, c.hidden, rows, weighted->nb[2], size_t(i) * weighted->nb[1]);
        expand(parts[i]);
      }
      ggml_tensor *moe = parts[0];
      for (int i = 1; i < c.topk; ++i) {
        moe = ggml_add(ctx, moe, parts[i]);
        expand(moe);
      }
      if (c.topk == 1) moe = ggml_cont(ctx, moe);
      tap(l, "moe_out", moe);
      cur = c.n_expert_shared > 0 ? ggml_add(ctx, moe, glu_ffn(ctx, cur, p, "_shexp.weight")) : moe;
    }
    tap(l, "ffn_out", cur);
    x = ggml_add(ctx, cur, ffn_in);
    tap(l, "layer_out", x);
  }
  g->output = x;
  ggml_set_output(g->output);
  ggml_tensor *final_norm = norm(x, "output_norm.weight");
  tap(-1, "output_norm", final_norm);
  g->logits = ggml_mul_mat(ctx, weight("output.weight"), final_norm);
  ggml_set_output(g->logits);
  expand(g->logits);
  if (tokens == 1) {
    g->prediction = ggml_argmax(ctx, g->logits);
    ggml_set_output(g->prediction);
    expand(g->prediction);
  }
  for (int i = 0; i < ggml_graph_n_nodes(g->graph); ++i) {
    ggml_tensor *node = ggml_graph_node(g->graph, i);
    if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
        node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE)
      continue;
    if (!ggml_backend_supports_op(g->cuda, node))
      throw std::runtime_error(std::string("CUDA does not support graph op: ") + ggml_op_name(node->op));
    ggml_backend_sched_set_tensor_backend(g->sched, node, g->cuda);
  }
  if (!ggml_backend_sched_alloc_graph(g->sched, g->graph)) throw std::runtime_error("graph scheduler allocation failed");
  zeromoe::live::claim(g->sched, g->device, tokens == 1 ? zeromoe::live::Region::Graph : zeromoe::live::Region::PrefillGraph,
                       ggml_backend_sched_get_buffer_size(g->sched, g->cuda));
  g->ready = true;
  LOG_INFO("[MINICPM5-GRAPH] built S=%d active_kv=%d nodes=%d splits=%d workspace_bytes=%zu build_ms=%.1f\n", tokens,
           active_kv, ggml_graph_n_nodes(g->graph), ggml_backend_sched_get_n_splits(g->sched),
           ggml_backend_sched_get_buffer_size(g->sched, g->cuda),
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  return g;
}

void set_inputs(MiniCpmGraph &g, int position) {
  auto *pos = static_cast<int32_t *>(g.positions->data);
  auto *cells = static_cast<int64_t *>(g.kv_rows->data);
  auto *mask = static_cast<ggml_fp16_t *>(g.attn_mask->data);
  const ggml_fp16_t visible = ggml_fp32_to_fp16(0.0f), hidden = ggml_fp32_to_fp16(-INFINITY);
  for (int t = 0; t < g.S; ++t) {
    pos[t] = position + t;
    cells[t] = position + t;
    auto *row = mask + size_t(t) * g.active_kv;
    std::fill(row, row + position + t + 1, visible);
    std::fill(row + position + t + 1, row + g.active_kv, hidden);
  }
}

bool fail(StreamingEngine &engine, const std::exception &e) {
  engine.qwen4exp_full_graph_failure = std::string("MiniCPM5: ") + e.what();
  LOG_ERROR("[MINICPM5-GRAPH] %s\n", e.what());
  return false;
}
} // namespace
#endif

GraphMemoryPlan minicpm5_plan_decode_memory(const StreamingEngine &engine) {
  GraphMemoryPlan plan;
#if defined(ZEROMOE_USE_GGML_CUDA)
  const auto &c = engine.model_file.architecture_config;
  ArchitectureConfig checked = c;
  plan.fit = GraphMemoryFit::Unsupported;
  if (!configure_minicpm5(engine.model_file, checked, plan.reason)) return plan;
  size_t bytes = 0;
  for (const auto &[name, tensor] : engine.model_file.tensors) {
    if (engine.model_file.direct_io_active_for(tensor)) {
      plan.reason = "the MiniCPM5 graph uploads weights from the mapped GGUF and requires direct_io=false";
      return plan;
    }
    if (name != "token_embd.weight") bytes += size_t(tensor.size_bytes) + 512;
  }
  plan.fit = GraphMemoryFit::Unknown;
  plan.reason.clear();
  if (!engine.gpu || engine.max_t <= 0 || engine.max_t > std::numeric_limits<int>::max() - 255) {
    plan.reason = "CUDA device or valid context capacity is unavailable";
    return plan;
  }
  const size_t kv = size_t(2) * c.n_layers * kv_capacity_for(engine.max_t) * c.n_head_kv * c.head_dim * 2;
  // Workspace: four routed activations of [hidden, topk, batch] F32 bound the prefill graph; plus a fixed reserve.
  const size_t workspace = (512ull << 20) + size_t(4) * c.hidden * c.topk * prefill_batch(engine) * sizeof(float);
  plan.required_device_bytes = bytes + kv + workspace;
  int original = 0;
  size_t total = 0;
  if (cudaGetDevice(&original) != cudaSuccess || cudaSetDevice(engine.gpu->get_core_device()) != cudaSuccess) {
    plan.reason = "cannot select the MiniCPM5 CUDA device";
    return plan;
  }
  const cudaError_t memory = cudaMemGetInfo(&plan.available_device_bytes, &total);
  if (cudaSetDevice(original) != cudaSuccess || memory != cudaSuccess || !plan.available_device_bytes) {
    plan.reason = "cudaMemGetInfo failed for the MiniCPM5 device";
    return plan;
  }
  plan.device_expert_layers = c.n_layers;
  const bool fits = plan.required_device_bytes <= plan.available_device_bytes;
  plan.fit = fits ? GraphMemoryFit::Fits : GraphMemoryFit::Insufficient;
  plan.reason = fits ? "all-device MiniCPM5 graph"
                     : "all-device MiniCPM5 graph: weights, KV and workspace exceed available device memory";
#else
  (void)engine;
  plan.fit = GraphMemoryFit::Unsupported;
  plan.reason = "the MiniCPM5 full graph requires CUDA";
#endif
  return plan;
}

bool minicpm5_graph_prepare(StreamingEngine &engine, int tokens, int position) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  try {
    if (tokens <= 0 || position < 0 || tokens > engine.max_t || position > engine.max_t - tokens)
      throw std::runtime_error("invalid graph request shape");
    if (!model || model->engine != &engine) {
      minicpm5_graph_shutdown();
      create_model(engine);
    }
    auto &graph = tokens == 1 ? decode : prefill;
    const int active_kv = minicpm5_active_kv(int64_t(position) + tokens, model->capacity);
    if (!graph || graph->S != tokens || graph->active_kv != active_kv) {
      graph.reset();
      graph = create_graph(engine, tokens, active_kv);
    }
    return true;
  } catch (const std::exception &e) {
    return fail(engine, e);
  }
#else
  (void)engine; (void)tokens; (void)position;
  return false;
#endif
}

bool minicpm5_graph_run(StreamingEngine &engine, float *hidden, int tokens, int position, float *logits, int vocab) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  if (!hidden || !minicpm5_graph_prepare(engine, tokens, position)) return false;
  try {
    // The mask hides every cell after the current position, so a reused prefix or a rewind needs no clearing.
    if (position > model->last_position + 1) throw std::runtime_error("non-contiguous graph state position");
    auto &g = *(tokens == 1 ? decode : prefill);
    set_inputs(g, position);
    const size_t row = size_t(g.D) * sizeof(float);
    std::memcpy(g.input->data, hidden, row * tokens);
    if (ggml_backend_sched_graph_compute(g.sched, g.graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("graph execution failed");
    if (!g.boundary_taps.empty()) {
      const std::string dir = std::string(std::getenv("ZEROMOE_FULL_GRAPH_PROBE_DIR")) + "/pos-" + std::to_string(position);
      if (!dump_full_graph_boundary_taps(g, dir.c_str())) throw std::runtime_error("graph trace dump failed");
    }
    if (logits && g.prediction && engine.full_graph_argmax_target) {
      ggml_backend_tensor_get(g.prediction, engine.full_graph_argmax_target, 0, sizeof(int32_t));
      engine.full_graph_argmax_ready = true;
    } else if (logits) {
      if (vocab != engine.model_file.architecture_config.vocab)
        throw std::runtime_error("logit buffer has wrong vocabulary size");
      ggml_backend_tensor_get(g.logits, logits, 0, size_t(vocab) * sizeof(float));
      engine.qwen4exp_full_graph_logits_ready = true;
    }
    ggml_backend_tensor_get(g.output, reinterpret_cast<char *>(hidden) + row * (tokens - 1), 0, row);
    model->last_position = position + tokens - 1;
    engine.full_graph_output_ready = true;
    return true;
  } catch (const std::exception &e) {
    return fail(engine, e);
  }
#else
  (void)engine; (void)hidden; (void)tokens; (void)position; (void)logits; (void)vocab;
  return false;
#endif
}

void minicpm5_graph_shutdown() {
#if defined(ZEROMOE_USE_GGML_CUDA)
  decode.reset();
  prefill.reset();
  model.reset();
#endif
}
