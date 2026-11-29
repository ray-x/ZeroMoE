#include "inkling2_graph.hpp"
#include "inkling2_graph_cache.hpp"

#include "engine.hpp"
#include "cuda_manager.hpp"
#include "full_graph_boundary_probe.hpp"
#include "ggml_moe_backend.hpp"
#include "inkling2_attention.hpp"
#include "inkling2_inputs.hpp"
#include "inkling2_layer.hpp"
#include "inkling2_moe.hpp"
#include "inkling2_state_layout.hpp"
#include "layer_plan.hpp"

#include "ggml-cuda.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#if defined(ZEROMOE_USE_GGML_CUDA)
namespace {
using namespace zeromoe::graph;
constexpr size_t kMetaBytes = 16ull << 20;
constexpr size_t kGraphContextBytes = 64ull << 20;
constexpr int kGraphNodes = 65536;

struct ModelState {
  StreamingEngine *engine = nullptr;
  ggml_backend_t cuda = nullptr;
  ggml_context *ctx = nullptr;
  KvCache kv;
  StateSet conv;
  inkling2::StateLayout layout;
  std::vector<ggml_backend_buffer_t> weights_buffers;
  std::unordered_map<std::string, ggml_tensor *> weights;
  int capacity = 0;
  int swa_ring = 0;  // rows per KV head for the sliding-window slots
  int last_position = -1;
  size_t host_reserved = 0;
  ~ModelState() {
    if (cuda) ggml_backend_synchronize(cuda);
    if (kv.buffer) ggml_backend_buffer_free(kv.buffer);
    if (conv.buffer) ggml_backend_buffer_free(conv.buffer);
    for (auto *b : weights_buffers) ggml_backend_buffer_free(b);
    if (ctx) ggml_free(ctx);
    MemoryGuard::release_host_bytes(host_reserved);
  }
};

struct InklingGraph : GraphCore {
  ModelState *model = nullptr;
  int active_kv = 0;
  int swa_cells = 0;
  int swa_key_offset = 0;
  ggml_tensor *full_mask = nullptr, *swa_mask = nullptr;
  ggml_tensor *full_positions = nullptr, *swa_positions = nullptr;
  std::unordered_map<int, ggml_tensor *> kv_indices;  // absolute key positions
  bool owns_cpu = false;
  ~InklingGraph() {
    if (sched) {
      ggml_backend_sched_synchronize(sched);
      ggml_backend_sched_free(sched);
      sched = nullptr;
    }
    if (owns_cpu && cpu) ggml_backend_free(cpu);
    release_core();
  }
};

std::unique_ptr<ModelState> model;
std::unique_ptr<InklingGraph> decode, prefill;

ggml_tensor *weight(ModelState &m, const std::string &name) {
  const auto it = m.weights.find(name);
  if (it == m.weights.end()) throw std::runtime_error("missing graph weight: " + name);
  return it->second;
}

bool create_model(StreamingEngine &engine) {
  const auto &c = engine.model_file.architecture_config;
  auto state = std::make_unique<ModelState>();
  state->engine = &engine;
  if (engine.max_t <= 0 || engine.max_t > std::numeric_limits<int>::max() - 255)
    throw std::runtime_error("invalid KV capacity");
  state->capacity = ((engine.max_t + 255) / 256) * 256;
  // Sliding-window slots only read the last window-plus-batch keys, the span
  // the reference's rolled iswa cache holds. A context no longer than that is
  // unchanged, because the window then covers every key.
  const int batch = std::max(1, engine.prefill_batch_tokens > 0
                                    ? engine.prefill_batch_tokens
                                    : inkling2_default_prefill_batch);
  state->swa_ring = std::min(state->capacity,
                             ((c.sliding_window + batch + 255) / 256) * 256);
  // ZEROMOE_INKLING_SWA_RING=0 widens the sliding-window read back to the whole
  // active span (the pre-window behaviour, for A/B runs).
  if (const char *ring = std::getenv("ZEROMOE_INKLING_SWA_RING");
      ring && *ring == '0')
    state->swa_ring = state->capacity;
  if (!inkling2::state_layout(c, state->capacity, state->layout))
    throw std::runtime_error("invalid recurrent state layout");
  state->cuda = static_cast<ggml_backend_t>(ggml_shared_backend(engine.gpu->get_core_device()));
  if (!state->cuda) throw std::runtime_error("CUDA backend unavailable");
  if (!MemoryGuard::try_reserve_host_bytes(kMetaBytes))
    throw std::runtime_error("host metadata budget exhausted");
  state->host_reserved = kMetaBytes;
  state->ctx = ggml_init({kMetaBytes, nullptr, true});
  for (const auto &entry : engine.model_file.tensors)
    if (engine.model_file.direct_io_active_for(entry.second))
      throw std::runtime_error("Inkling graph requires direct_io=false for its mapped expert source");
  if (!state->ctx || !engine.model_file.enable_mmap())
    throw std::runtime_error("cannot initialize weight metadata or map GGUF");
  for (const auto &[name, meta] : engine.model_file.tensors) {
    if (name == "token_embd.weight") continue;
    std::vector<int64_t> shape(meta.shape.begin(), meta.shape.end());
    ggml_tensor *t = new_tensor(state->ctx, static_cast<ggml_type>(meta.type), shape);
    if (!t || ggml_nbytes(t) != meta.size_bytes)
      throw std::runtime_error("invalid graph weight size: " + name);
    const auto *data = engine.model_file.mmap_bytes(meta, meta.offset, ggml_nbytes(t));
    if (!data) throw std::runtime_error("unmapped graph weight: " + name);
    const size_t alloc_bytes = ggml_backend_buft_get_alloc_size(
        ggml_backend_get_default_buffer_type(state->cuda), t);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_buffer(state->cuda, alloc_bytes);
    if (!buffer) throw std::runtime_error("GPU graph weight allocation failed: " + name);
    state->weights_buffers.push_back(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (ggml_backend_tensor_alloc(buffer, t, ggml_backend_buffer_get_base(buffer)) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("GPU graph weight binding failed: " + name);
    ggml_set_name(t, name.c_str());
    ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
    state->weights.emplace(name, t);
  }
  std::vector<KvLayerSpec> kv;
  std::vector<StateSpec> conv;
  for (size_t slot = 0; slot < state->layout.physical_by_slot.size(); ++slot) {
    const int physical = state->layout.physical_by_slot[slot];
    kv.push_back({int(c.inkling_kv_head_counts[physical]), c.head_dim, c.head_dim});
    conv.push_back({"inkling_conv_" + std::to_string(slot), GGML_TYPE_F32,
                    {c.inkling_shortconv_cache - 1, int64_t(state->layout.conv_channels), 1},
                    int(slot)});
  }
  if (!allocate_kv_cache(state->ctx, kMetaBytes, state->cuda, kv, state->capacity, &state->kv) ||
      !allocate_state_set(state->ctx, kMetaBytes, state->cuda, conv, &state->conv))
    throw std::runtime_error("GPU KV or convolution state allocation failed");
  LOG_INFO("[INKLING2-GRAPH] loaded %zu weights, %zu virtual state slots, KV capacity=%d\n",
           state->weights.size(), state->layout.physical_by_slot.size(), state->capacity);
  model = std::move(state);
  return true;
}

inkling2::LayerWeights layer_weights(ModelState &m, int layer) {
  const auto &c = m.engine->model_file.architecture_config;
  const std::string p = "blk." + std::to_string(layer) + ".";
  auto w = [&](const char *name) { return weight(m, p + name); };
  inkling2::LayerWeights r;
  r.q=w("attn_q.weight"); r.k=w("attn_k.weight"); r.v=w("attn_v.weight");
  r.output=w("attn_output.weight"); r.gate=w("attn_gate.weight");
  r.q_clip=w("attn_q_clip.weight"); r.relative=w("attn_rel.weight");
  r.relative_clip=w("attn_rel_clip.weight"); r.sink=w("attn_sink_proj.weight");
  r.k_conv=w("attn_k_conv.weight"); r.v_conv=w("attn_v_conv.weight");
  r.attn_conv=w("attn_post_conv.weight"); r.ffn_conv=w("ffn_post_conv.weight");
  r.ffn_norm=w("ffn_norm.weight"); r.ffn_res_query=w("ffn_res_query.weight");
  if (layer > 0) r.attn_res_query=w("attn_res_query.weight");
  if (c.inkling_swa_pattern[layer]) r.attn_norm=w("attn_norm.weight");
  else {
    r.q_norm=w("attn_q_inp_norm.weight"); r.k_norm=w("attn_k_inp_norm.weight");
    r.v_norm=w("attn_v_inp_norm.weight"); r.k_conv_proj=w("attn_k_conv_proj.weight");
    r.v_conv_proj=w("attn_v_conv_proj.weight");
  }
  if (layer >= c.inkling_loop_start && layer < c.inkling_loop_end) {
    const char *names[] = {"q", "k", "v", "ffn"};
    for (int i = 0; i < 4; ++i) {
      const std::string prefix = p + "loop_" + names[i] + "_ctrl_";
      r.control.down[i] = weight(m, prefix + "down.weight");
      r.control.gain[i] = weight(m, prefix + "gain.weight");
      r.control.forget[i] = weight(m, prefix + "forget.weight");
    }
  }
  return r;
}

std::unique_ptr<InklingGraph> create_graph(StreamingEngine &engine, int tokens, int active_kv,
                                           int swa_cells, int swa_key_offset) {
  const auto build_start = std::chrono::steady_clock::now();
  const auto &c = engine.model_file.architecture_config;
  auto g = std::make_unique<InklingGraph>();
  g->engine = &engine; g->model = model.get(); g->S = tokens; g->D = c.hidden;
  g->device = engine.gpu->get_core_device(); g->n_layers = c.n_layers;
  g->cuda = model->cuda; g->kv_capacity = model->capacity; g->decode_mode = tokens == 1;
  g->active_kv = active_kv;
  g->swa_cells = swa_cells;
  g->swa_key_offset = swa_key_offset;
  g->cpu = ggml_backend_cpu_init(); g->owns_cpu = true;
  if (!g->cpu || !MemoryGuard::try_reserve_host_bytes(kGraphContextBytes))
    throw std::runtime_error("graph CPU backend or host budget unavailable");
  ggml_backend_cpu_set_n_threads(g->cpu, engine.omp_max_threads);
  g->context_reservation_bytes = kGraphContextBytes;
  g->ctx = ggml_init({kGraphContextBytes, nullptr, true});
  if (!g->ctx) throw std::runtime_error("graph context allocation failed");
  g->graph = ggml_new_graph_custom(g->ctx, kGraphNodes, false);
  ggml_backend_t backends[] = {g->cuda, g->cpu};
  g->sched = ggml_backend_sched_new(backends, nullptr, 2, kGraphNodes, false, false);
  if (!g->graph || !g->sched) throw std::runtime_error("graph scheduler allocation failed");
  auto input = [&](ggml_type type, std::vector<int64_t> shape, const char *name) {
    auto *t = host_input(*g, g->ctx, type, shape, 0, name);
    if (!t) throw std::runtime_error(std::string("graph input allocation failed: ") + name);
    return t;
  };
  g->input = input(GGML_TYPE_F32, {c.hidden, tokens}, "inkling_input");
  g->positions = input(GGML_TYPE_I32, {tokens}, "inkling_positions");
  g->full_mask = input(GGML_TYPE_F32, {active_kv, tokens}, "inkling_full_mask");
  g->swa_mask = input(GGML_TYPE_F32, {swa_cells, tokens}, "inkling_swa_mask");
  g->full_positions = input(GGML_TYPE_I32, {active_kv, tokens}, "inkling_full_relpos");
  g->swa_positions = input(GGML_TYPE_I32, {swa_cells, tokens}, "inkling_swa_relpos");
  for (int64_t h : c.inkling_kv_head_counts)
    if (!g->kv_indices.count(int(h)))
      g->kv_indices[int(h)] = input(GGML_TYPE_I32, {h * tokens}, "inkling_kv_indices");
  ggml_tensor *tau = inkling2::position_scale(g->ctx, g->positions, tokens,
                                               c.inkling_log_scale_floor, c.inkling_log_scale_alpha);
  capture_full_graph_boundary(*g, -1, "embedding", g->input);
  ggml_tensor *normalized_embedding =
      inkling2::token_input(g->ctx, g->input, weight(*model, "token_embd_norm.weight"), c.eps);
  capture_full_graph_boundary(*g, -1, "embedding_norm", normalized_embedding);
  auto stack = inkling2::build_loop_stack(
      g->ctx, normalized_embedding,
      c.n_layers, c.inkling_loop_start, c.inkling_loop_end, c.inkling_loop_count, c.hidden, tokens,
      [&](int slot, int physical, ggml_tensor *x, std::vector<ggml_tensor *> &blocks, ggml_tensor *messages) {
        const std::string p = "blk." + std::to_string(physical) + ".";
        const int h = int(c.inkling_head_counts[physical]);
        const int kv = int(c.inkling_kv_head_counts[physical]);
        const bool swa = c.inkling_swa_pattern[physical] != 0;
        auto w = layer_weights(*model, physical);
        inkling2::LayerConfig lc;
        lc.physical=physical; lc.heads=h; lc.kv_heads=kv; lc.head_dim=c.head_dim;
        lc.res_block_size=c.inkling_res_block_size; lc.hidden=c.hidden; lc.tokens=tokens;
        lc.sliding=swa; lc.eps=c.eps; lc.qk_clip=c.inkling_qk_clip; lc.relative_clip=c.inkling_relative_clip;
        inkling2::LayerHooks hooks;
        int conv_index = 0;
        hooks.store_conv = [&](ggml_tensor *last, int64_t offset) {
          static const char *names[] = {"conv_k_state", "conv_v_state", "conv_attn_state", "conv_ffn_state"};
          if (conv_index >= 4) throw std::runtime_error("unexpected convolution state count");
          capture_full_graph_boundary(*g, slot, names[conv_index++], last);
          auto *history = model->conv.tensors[size_t(slot)];
          auto *dst = ggml_view_3d(g->ctx, history, c.inkling_shortconv_cache - 1, last->ne[1], 1,
                                   history->nb[1], history->nb[2], offset * history->nb[1]);
          ggml_build_forward_expand(g->graph, ggml_cpy(g->ctx, last, dst));
        };
        hooks.attention = [&](ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                              ggml_tensor *r, ggml_tensor *sink) {
          inkling2::AttentionNodes nodes;
          ggml_tensor *out = inkling2::attention(g->ctx, g->graph, q, k, v, r, sink,
              weight(*model, p + "attn_rel_bias.weight"),
              swa ? g->swa_positions : g->full_positions,
              swa ? g->swa_mask : g->full_mask, model->kv.keys[size_t(slot)],
              model->kv.values[size_t(slot)],
              g->kv_indices.at(kv), h, kv, c.head_dim,
              g->kv_capacity, tokens, &nodes, swa ? g->swa_cells : g->active_kv,
              swa ? g->swa_key_offset : 0, true);
          capture_full_graph_boundary(*g, slot, "attn_bias", nodes.bias);
          capture_full_graph_boundary(*g, slot, "attn_mask", nodes.mask);
          capture_full_graph_boundary(*g, slot, "attn_raw", nodes.output);
          return out;
        };
        hooks.moe = [&](ggml_tensor *cur) {
          moe_routed::ExpertWeights ew;
          ew.gate_up=weight(*model, p + "ffn_gate_up_exps.weight");
          ew.down=weight(*model, p + "ffn_down_exps.weight");
          auto optional = [&](const std::string &name) {
            const auto it = model->weights.find(name);
            return it == model->weights.end() ? nullptr : it->second;
          };
          auto result = inkling2::moe(g->ctx, g->graph, cur, weight(*model, p + "ffn_gate_inp.weight"),
              optional(p + "exp_probs_b.bias"), ew, optional(p + "ffn_gate_up_exps.scale"),
              optional(p + "ffn_down_exps.scale"), c.n_experts, c.topk, tokens,
              c.inkling_expert_weights_scale, c.inkling_situ_beta, c.inkling_situ_linear_beta);
          capture_full_graph_boundary(*g, slot, "router_logits", result.logits);
          capture_full_graph_boundary(*g, slot, "router_probs", result.probabilities);
          capture_full_graph_boundary(*g, slot, "router_ids", result.ids);
          capture_full_graph_boundary(*g, slot, "router_weights", result.weights);
          return result.output;
        };
        hooks.trace = [&](const char *stage, ggml_tensor *tensor) {
          capture_full_graph_boundary(*g, slot, stage, tensor);
        };
        auto *out = inkling2::layer(g->ctx, x, blocks, messages, model->conv.tensors[size_t(slot)],
                                    tau, lc, w, hooks);
        capture_full_graph_boundary(*g, slot, "layer_out", out);
        return out;
      }, [&](int l) { return weight(*model, "blk." + std::to_string(l) + ".loop_msg_query.weight"); });
  g->output = ggml_reshape_2d(g->ctx, inkling2::mix(g->ctx, stack.blocks, stack.output,
      weight(*model, "output_res_query.weight"), c.hidden, tokens), c.hidden, tokens);
  ggml_set_output(g->output);
  ggml_build_forward_expand(g->graph, g->output);
  auto *last = ggml_view_2d(g->ctx, g->output, c.hidden, 1, g->output->nb[1],
                             size_t(tokens - 1) * g->output->nb[1]);
  auto *norm = ggml_mul(g->ctx, ggml_rms_norm(g->ctx, last, c.eps), weight(*model, "output_norm.weight"));
  capture_full_graph_boundary(*g, -1, "output_norm", norm);
  auto *logits = ggml_mul_mat(g->ctx, weight(*model, "output.weight"), norm);
  ggml_prec_set_acc(logits, GGML_PREC_F32);
  ggml_prec_set_src(logits, GGML_PREC_Q8, 1);
  capture_full_graph_boundary(*g, -1, "head_raw", logits);
  if (c.inkling_logit_softcap != 0)
    logits = ggml_scale(g->ctx, ggml_tanh(g->ctx, ggml_scale(g->ctx, logits, 1.0f / c.inkling_logit_softcap)),
                        c.inkling_logit_softcap);
  g->logits = ggml_cont(g->ctx, ggml_view_2d(g->ctx, logits, c.vocab, 1, logits->nb[1], 0));
  capture_full_graph_boundary(*g, -1, "logits", g->logits);
  ggml_set_output(g->logits);
  ggml_build_forward_expand(g->graph, g->logits);
  for (int i = 0; i < ggml_graph_n_nodes(g->graph); ++i) {
    ggml_tensor *node = ggml_graph_node(g->graph, i);
    if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) &&
        node->src[0] && ggml_is_quantized(node->src[0]->type) &&
        !zeromoe_ggml_set_reference_q8(node))
      throw std::runtime_error("cannot set Inkling reference Q8 policy");
    if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
        node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
        node->op == GGML_OP_TRANSPOSE)
      continue;
    if (!ggml_backend_supports_op(g->cuda, node))
      throw std::runtime_error(std::string("CUDA backend does not support graph op: ") +
                               ggml_op_name(node->op));
    ggml_backend_sched_set_tensor_backend(g->sched, node, g->cuda);
  }
  if (!ggml_backend_sched_alloc_graph(g->sched, g->graph))
    throw std::runtime_error("graph scheduler allocation failed");
  g->ready = true;
  const auto build_done = std::chrono::steady_clock::now();
  LOG_INFO("[INKLING2-GRAPH] built S=%d active_kv=%d swa_window=[%d,%d) nodes=%d "
           "workspace_bytes=%zu build_ms=%.1f\n", tokens, active_kv, swa_key_offset,
           swa_key_offset + swa_cells, ggml_graph_n_nodes(g->graph),
           ggml_backend_sched_get_buffer_size(g->sched, g->cuda),
           std::chrono::duration<double, std::milli>(build_done - build_start).count());
  return g;
}

// False when the sliding-window ring is too small for this batch; see
// inkling2_graph_prepare. A ring equal to the cache never evicts, so it always
// passes.
bool graph_ring_check(const StreamingEngine &engine, int tokens) {
  const auto &c = engine.model_file.architecture_config;
  return model->swa_ring < model->capacity &&
         tokens + c.sliding_window > model->swa_ring;
}

bool retain_prefill_for_decode(const InklingGraph &g) {
  const size_t workspace = ggml_backend_sched_get_buffer_size(g.sched, g.cuda);
  const size_t host_bytes = kGraphContextBytes + (8ull << 20) +
                            size_t(g.kv_capacity) * 16;
  if (!MemoryGuard::allocation_allowed(host_bytes))
    return false;
  int original = 0;
  size_t free_bytes = 0, total = 0;
  if (cudaGetDevice(&original) != cudaSuccess || cudaSetDevice(g.device) != cudaSuccess)
    throw std::runtime_error("cannot select CUDA device for graph cache admission");
  const cudaError_t memory_status = cudaMemGetInfo(&free_bytes, &total);
  const cudaError_t restore_status = cudaSetDevice(original);
  if (memory_status != cudaSuccess || restore_status != cudaSuccess)
    throw std::runtime_error("cannot query CUDA memory for graph cache admission");
  return inkling2::can_retain_prefill(free_bytes, workspace);
}

void set_inputs(InklingGraph &g, int position) {
  const auto &c = g.engine->model_file.architecture_config;
  auto *pos = static_cast<int32_t *>(g.positions->data);
  for (int t = 0; t < g.S; ++t) pos[t] = position + t;
  auto full_pos = std::span(static_cast<int32_t *>(g.full_positions->data), size_t(g.active_kv) * g.S);
  auto full_mask = std::span(static_cast<float *>(g.full_mask->data), size_t(g.active_kv) * g.S);
  auto swa_pos = std::span(static_cast<int32_t *>(g.swa_positions->data), size_t(g.swa_cells) * g.S);
  auto swa_mask = std::span(static_cast<float *>(g.swa_mask->data), size_t(g.swa_cells) * g.S);
  for (auto &[h, tensor] : g.kv_indices) {
    auto indices = std::span(static_cast<int32_t *>(tensor->data), size_t(h) * g.S);
    if (!inkling2::attention_inputs(position, g.S, g.kv_capacity, 0, c.inkling_relative_extent,
                                     h, indices, full_pos, full_mask, g.active_kv))
      throw std::runtime_error("invalid full-attention graph inputs");
  }
  for (auto &[h, tensor] : g.kv_indices) {
    auto indices = std::span(static_cast<int32_t *>(tensor->data), size_t(h) * g.S);
    if (!inkling2::attention_inputs_swa(position, g.S, g.kv_capacity, c.sliding_window,
                                        h, indices, swa_pos, swa_mask, g.swa_cells,
                                        g.swa_key_offset))
      throw std::runtime_error("invalid sliding-window graph inputs");
  }
}
} // namespace
#endif

GraphMemoryPlan inkling2_plan_decode_memory(const StreamingEngine &engine) {
  GraphMemoryPlan plan;
#if defined(ZEROMOE_USE_GGML_CUDA)
  const auto &c = engine.model_file.architecture_config;
  std::string reason;
  ArchitectureConfig checked = c;
  if (!configure_inkling2(engine.model_file, checked, reason)) {
    plan.fit = GraphMemoryFit::Unsupported;
    plan.reason = reason;
    return plan;
  }
  if (!engine.gpu || engine.max_t <= 0 ||
      engine.max_t > std::numeric_limits<int>::max() - 255) {
    plan.reason = "CUDA device or valid context capacity is unavailable";
    return plan;
  }
  const int capacity = ((engine.max_t + 255) / 256) * 256;
  inkling2::StateLayout layout;
  if (!inkling2::state_layout(c, capacity, layout)) {
    plan.fit = GraphMemoryFit::Unsupported;
    plan.reason = "invalid KV or convolution state geometry";
    return plan;
  }
  auto add = [](size_t a, size_t b) {
    return b > std::numeric_limits<size_t>::max() - a ? std::numeric_limits<size_t>::max() : a + b;
  };
  auto mul = [](size_t a, size_t b) {
    return a && b > std::numeric_limits<size_t>::max() / a ? std::numeric_limits<size_t>::max() : a * b;
  };
  size_t bytes = 0;
  for (const auto &[name, tensor] : engine.model_file.tensors) {
    if (name == "token_embd.weight") continue;
    if (engine.model_file.direct_io_active_for(tensor)) {
      plan.fit = GraphMemoryFit::Unsupported;
      plan.reason = "Inkling graph requires direct_io=false for its mapped expert source";
      return plan;
    }
    if (!zeromoe::quant::find(static_cast<uint32_t>(tensor.type)) ||
        tensor.shape.empty() || tensor.shape.size() > 4) {
      plan.fit = GraphMemoryFit::Unsupported;
      plan.reason = "unsupported graph weight type or rank: " + name;
      return plan;
    }
    bytes = add(bytes, add(size_t(tensor.size_bytes), 512));
  }
  const size_t max_heads = size_t(*std::max_element(c.inkling_head_counts.begin(), c.inkling_head_counts.end()));
  const size_t workspace = add(inkling2::kGraphWorkspaceReserve,
      mul(mul(mul(size_t(capacity), max_heads), layout.physical_by_slot.size()), 16));
  plan.required_device_bytes = add(add(add(bytes, layout.kv_bytes), layout.conv_bytes), workspace);
  int original = 0;
  size_t total = 0;
  if (cudaGetDevice(&original) != cudaSuccess ||
      cudaSetDevice(engine.gpu->get_core_device()) != cudaSuccess) {
    plan.reason = "cudaMemGetInfo failed for Inkling device";
    return plan;
  }
  const cudaError_t memory_status = cudaMemGetInfo(&plan.available_device_bytes, &total);
  const cudaError_t restore_status = cudaSetDevice(original);
  if (memory_status != cudaSuccess) {
    plan.reason = "cudaMemGetInfo failed for Inkling device";
    return plan;
  }
  if (restore_status != cudaSuccess) {
    plan.reason = "failed to restore CUDA device after memory planning";
    return plan;
  }
  if (!plan.required_device_bytes || !plan.available_device_bytes) {
    plan.reason = "zero graph memory estimate";
    return plan;
  }
  plan.device_expert_layers = c.n_layers;
  if (plan.required_device_bytes > plan.available_device_bytes) {
    plan.fit = GraphMemoryFit::Insufficient;
    plan.reason = "all-device Inkling graph weights, state and workspace exceed available device memory";
  } else {
    plan.fit = GraphMemoryFit::Fits;
    plan.reason = "all-device Inkling graph with conservative decode workspace";
  }
#else
  (void)engine;
  plan.fit = GraphMemoryFit::Unsupported;
  plan.reason = "Inkling full graph requires CUDA";
#endif
  return plan;
}

bool inkling2_graph_prepare(StreamingEngine &engine, int tokens, int position) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  try {
    if (tokens <= 0 || position < 0 || tokens > engine.max_t ||
        position > engine.max_t - tokens)
      throw std::runtime_error("invalid graph request shape");
    if (!model || model->engine != &engine) {
      inkling2_graph_shutdown();
      create_model(engine);
    }
    auto &graph = tokens == 1 ? decode : prefill;
    auto &other = tokens == 1 ? prefill : decode;
    const int64_t written = int64_t(position) + tokens;
    const int64_t padded = std::max<int64_t>(256, ((written + 255) / 256) * 256);
    const int active_kv = int(std::min<int64_t>(model->capacity, padded));
    // Sliding-window slots read the newest `swa_ring` keys, exactly the span the
    // reference's rolled iswa cache holds: `min(ring, max(256, PAD(written)))`
    // rows ending at the newest key. The window start is part of the graph, so
    // it applies to prefill batches; a one-token decode keeps the full span
    // (which is parity-proven) because its start would change every token.
    int swa_cells = active_kv;
    int swa_key_offset = 0;
    if (tokens > 1 && model->swa_ring < model->capacity) {
      const int64_t rows = std::min<int64_t>(model->swa_ring, padded);
      swa_cells = int(std::min<int64_t>(rows, model->capacity));
      swa_key_offset = int(std::max<int64_t>(0, written - swa_cells));
    }
    // The window must hold the whole batch plus the window behind it, else
    // appending the batch would evict keys its own first query still needs.
    if (graph_ring_check(engine, tokens))
      throw std::runtime_error("prefill batch exceeds the sliding-window ring");
    if (!graph || graph->S != tokens || graph->active_kv != active_kv ||
        graph->swa_cells != swa_cells || graph->swa_key_offset != swa_key_offset) {
      graph.reset();
      if (other && (tokens != 1 || !retain_prefill_for_decode(*other))) {
        LOG_INFO("[INKLING2-GRAPH] retiring cached S=%d before building S=%d\n",
                 other->S, tokens);
        other.reset();
      }
      graph = create_graph(engine, tokens, active_kv, swa_cells, swa_key_offset);
    }
    set_inputs(*graph, position);
    return true;
  } catch (const std::exception &e) {
    engine.qwen4exp_full_graph_failure = std::string("Inkling2: ") + e.what();
    LOG_ERROR("[INKLING2-GRAPH] %s\n", e.what());
    return false;
  }
#else
  (void)engine; (void)tokens; (void)position;
  return false;
#endif
}

bool inkling2_graph_run(StreamingEngine &engine, float *hidden, int tokens,
                         int position, float *logits, int vocab) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  if (!hidden || !inkling2_graph_prepare(engine, tokens, position)) return false;
  try {
    if (position == 0) {
      ggml_backend_buffer_clear(model->kv.buffer, 0);
      ggml_backend_buffer_clear(model->conv.buffer, 0);
      model->last_position = -1;
    }
    if (position != model->last_position + 1)
      throw std::runtime_error("non-contiguous graph state position");
    auto &g = *(tokens == 1 ? decode : prefill);
    const size_t bytes = size_t(tokens) * g.D * sizeof(float);
    std::memcpy(g.input->data, hidden, bytes);
    const auto status = ggml_backend_sched_graph_compute(g.sched, g.graph);
    if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("graph execution failed");
    const char *probe_root = std::getenv("ZEROMOE_FULL_GRAPH_PROBE_DIR");
    std::string position_dir;
    if (probe_root && *probe_root && std::getenv("ZEROMOE_INKLING_PROBE_BY_POSITION"))
      position_dir = (std::filesystem::path(probe_root) / ("pos-" + std::to_string(position))).string();
    if (!dump_full_graph_boundary_taps(g, position_dir.empty() ? nullptr : position_dir.c_str()))
      throw std::runtime_error("graph trace dump failed");
    ggml_backend_tensor_get(g.output, hidden, 0, bytes);
    if (logits) {
      if (vocab != engine.model_file.architecture_config.vocab)
        throw std::runtime_error("logit buffer has wrong vocabulary size");
      ggml_backend_tensor_get(g.logits, logits, 0, size_t(vocab) * sizeof(float));
      engine.qwen4exp_full_graph_logits_ready = true;
    }
    model->last_position = position + tokens - 1;
    engine.full_graph_output_ready = true;
    return true;
  } catch (const std::exception &e) {
    engine.qwen4exp_full_graph_failure = std::string("Inkling2: ") + e.what();
    LOG_ERROR("[INKLING2-GRAPH] %s\n", e.what());
    return false;
  }
#else
  (void)engine; (void)hidden; (void)tokens; (void)position; (void)logits; (void)vocab;
  return false;
#endif
}

void inkling2_graph_shutdown() {
#if defined(ZEROMOE_USE_GGML_CUDA)
  decode.reset(); prefill.reset(); model.reset();
#endif
}
