#include "weak_symbol.hpp"
#include "inkling2_residency.hpp"
#include "mmid_route_skip.hpp"
#include "inkling2_graph.hpp"
#include "inkling2_draft_runtime.hpp"
#include "inkling2_dspark.hpp"
#include "inkling2_window.hpp"
#include "spec_tokens.hpp"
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
#include "live_telemetry.hpp"

#include "ggml-cuda.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#if defined(ZEROMOE_USE_GGML_CUDA)
extern "C" int zeromoe_cuda_reference_q8k_available() ZM_WEAK;

namespace {
using namespace zeromoe::graph;
constexpr size_t kMetaBytes = 16ull << 20;
constexpr size_t kGraphContextBytes = 64ull << 20;
constexpr int kGraphNodes = 65536;

struct ResidentLayer {
  ggml_tensor *cpu_ids = nullptr;
  bool cpu_branch_empty = false;
  std::array<ggml_tensor *, 2> ids{};
  std::array<moe_routed::ExpertWeights, 2> experts{};
};

struct ModelState {
  StreamingEngine *engine = nullptr;
  ggml_backend_t cuda = nullptr;
  ggml_context *ctx = nullptr;
  KvCache kv;
  StateSet conv;
  inkling2::StateLayout layout;
  std::vector<ggml_backend_buffer_t> weights_buffers;
  bool mapped_experts = false;
  std::unique_ptr<inkling2::SmallDraftWeights> draft_weights;
  std::unique_ptr<inkling2::SmallDraftRunner> draft_runner;
  ggml_tensor *draft_fold = nullptr;       // (lm_head * hidden_out)^T, [rank, vocab]
  ggml_tensor *draft_fold_bias = nullptr;  // lm_head * hidden_out.bias, [vocab, 1]
  std::string draft_path;
  ggml_backend_t secondary = nullptr;
  std::vector<ResidentLayer> resident;
  std::unordered_map<std::string, ggml_tensor *> weights;
  int capacity = 0;
  int swa_ring = 0;  // rows per KV head for the sliding-window slots
  int last_position = -1;
  size_t host_reserved = 0;
  // DSpark (Inkling 2 Mini): the draft, the conv rows a verify pass produced per slot ([cache - 1 + block, channels];
  // the accepted prefix is copied into `conv` afterwards), and one such copy graph per accepted row count.
  std::unique_ptr<inkling2::DSparkDraft> dspark;
  StateSet conv_stage;
  struct CommitGraph {
    ggml_context *ctx = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ~CommitGraph() {
      if (alloc) ggml_gallocr_free(alloc);
      if (ctx) ggml_free(ctx);
    }
  };
  std::map<int, std::unique_ptr<CommitGraph>> commits;
  ~ModelState() {
    for (const void *key : {static_cast<const void *>(&weights_buffers), static_cast<const void *>(&resident),
                            static_cast<const void *>(&dspark)})
      zeromoe::live::release(key);
    zeromoe::live::release(kv.buffer);
    zeromoe::live::release(conv.buffer);
    zeromoe::live::release(conv_stage.buffer);
    if (cuda) ggml_backend_synchronize(cuda);
    if (secondary) ggml_backend_synchronize(secondary);
    commits.clear();
    dspark.reset();
    if (conv_stage.buffer) ggml_backend_buffer_free(conv_stage.buffer);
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
  int pos_base = 0;
  ggml_tensor *full_mask = nullptr, *swa_mask = nullptr;
  ggml_tensor *full_positions = nullptr, *swa_positions = nullptr;
  std::unordered_map<int, ggml_tensor *> kv_indices;  // absolute key positions
  std::vector<int> tap_layers;
  std::vector<ggml_tensor *> taps;
  ggml_tensor *tap_concat = nullptr;
  bool verify = false;
  ggml_tensor *predictions = nullptr;  // verify: argmax of every row's logits, I32 [S]
  bool owns_cpu = false;
  ~InklingGraph() {
    if (sched) {
      zeromoe::live::release(sched);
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
std::map<int, std::unique_ptr<InklingGraph>> verify;  // by rows: the draft window changes from round to round

ggml_tensor *weight(ModelState &m, const std::string &name) {
  const auto it = m.weights.find(name);
  if (it == m.weights.end()) throw std::runtime_error("missing graph weight: " + name);
  return it->second;
}

int residency_secondary_device(int core) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count != 2 ||
      core < 0 || core >= count)
    throw std::runtime_error("Inkling dual residency requires exactly two visible GPUs");
  return 1 - core;
}

ggml_tensor *resident_tensor(ModelState &state, ggml_backend_t backend,
                             ggml_type type, const std::vector<int64_t> &shape) {
  auto *tensor = new_tensor(state.ctx, type, shape);
  auto *buffer = ggml_backend_alloc_buffer(backend, ggml_backend_buft_get_alloc_size(
      ggml_backend_get_default_buffer_type(backend), tensor));
  if (!buffer) throw std::runtime_error("Inkling resident tensor allocation failed");
  state.weights_buffers.push_back(buffer);
  ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  if (ggml_backend_tensor_alloc(buffer, tensor, ggml_backend_buffer_get_base(buffer)) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("Inkling resident tensor binding failed");
  return tensor;
}

// Weights of both GPUs, the experts among them, and the KV and convolution state. The experts are never replaced.
void publish_placement(const ModelState &state, const inkling2::Residency &plan) {
  auto *live = zeromoe::live::channel();
  if (!live) return;
  using namespace zeromoe::live;
  const auto &c = state.engine->model_file.architecture_config;
  const int core = state.engine->gpu->get_core_device();
  std::array<size_t, 2> dense{}, experts{};
  for (auto *b : state.weights_buffers)
    if (!ggml_backend_buffer_is_host(b))
      dense[state.secondary && ggml_backend_buffer_get_type(b) == ggml_backend_get_default_buffer_type(state.secondary)] +=
          ggml_backend_buffer_get_size(b);
  const auto weight_bytes = [&](int l) {
    size_t n = 0;
    for (const char *name : {".ffn_gate_up_exps.weight", ".ffn_down_exps.weight"}) {
      const auto it = state.weights.find("blk." + std::to_string(l) + name);
      if (it != state.weights.end()) n += ggml_nbytes(it->second);
    }
    return n / size_t(c.n_experts);
  };
  for (int l = 0; l < c.n_layers; ++l) {
    const size_t bytes = weight_bytes(l);
    if (!bytes) continue;
    if (!state.mapped_experts) {
      for (int e = 0; e < c.n_experts; ++e) live->graph_slot(core, l, e, e, SlotState::Ready, kPinned);
      experts[0] += bytes * size_t(c.n_experts);
    } else if (size_t(l) < plan.layers.size()) {
      int slot = 0;
      for (size_t gpu = 0; gpu < 2; ++gpu) {
        for (int e : plan.layers[l][gpu])
          live->graph_slot(gpu == 0 ? core : residency_secondary_device(core), l, slot++, e, SlotState::Ready, kPinned);
        experts[gpu] += bytes * plan.layers[l][gpu].size();
      }
    }
  }
  live->claim(&state.weights_buffers, core, Region::Dense, dense[0] - std::min(dense[0], experts[0]));
  if (state.secondary)
    live->claim(&state.resident, residency_secondary_device(core), Region::Dense, dense[1] - std::min(dense[1], experts[1]));
  live->claim(&state.dspark, core, Region::Draft,
              (state.dspark ? state.dspark->allocated_bytes() : 0) +
                  (state.draft_weights ? state.draft_weights->device_bytes() : 0));
  for (auto *b : {state.kv.buffer, state.conv.buffer, state.conv_stage.buffer})
    if (b) live->claim(b, core, Region::Context, ggml_backend_buffer_get_size(b));
}

void load_resident_experts(ModelState &state, const inkling2::Residency &plan) {
  if (plan.layers.empty()) return;
  auto &engine = *state.engine;
  const int experts = engine.model_file.architecture_config.n_experts;
  if (plan.device_bytes[1]) {
    state.secondary = static_cast<ggml_backend_t>(
        ggml_shared_backend(residency_secondary_device(engine.gpu->get_core_device())));
    if (!state.secondary) throw std::runtime_error("Inkling secondary CUDA backend unavailable");
  }
  if (!mmid_negative_skip_available())
    throw std::runtime_error("Inkling residency requires patched inactive-route skipping");
  state.resident.resize(plan.layers.size());
  std::array<size_t, 2> slots{}, payload{};
  for (size_t l = 0; l < plan.layers.size(); ++l) {
    auto &layer = state.resident[l];
    std::vector<int32_t> cpu(experts);
    for (int i = 0; i < experts; ++i) cpu[i] = i;
    const auto prefix = "blk." + std::to_string(l) + ".";
    for (size_t gpu = 0; gpu < 2; ++gpu) {
      const auto &ids = plan.layers[l][gpu];
      if (ids.empty()) continue;
      auto *backend = gpu == 0 ? state.cuda : state.secondary;
      std::vector<int32_t> remap(experts, -1);
      for (size_t i = 0; i < ids.size(); ++i) {
        remap[ids[i]] = int32_t(i);
        cpu[ids[i]] = -1;
      }
      layer.ids[gpu] = resident_tensor(state, state.cuda, GGML_TYPE_I32, {1, experts});
      ggml_backend_tensor_set(layer.ids[gpu], remap.data(), 0, remap.size() * sizeof(int32_t));
      auto pack = [&](const char *suffix) {
        const auto &meta = engine.model_file.tensors.at(prefix + suffix);
        auto *tensor = resident_tensor(state, backend, static_cast<ggml_type>(meta.type),
            {int64_t(meta.shape[0]), int64_t(meta.shape[1]), int64_t(ids.size())});
        const size_t stride = meta.size_bytes / experts;
        if (ggml_nbytes(tensor) != stride * ids.size())
          throw std::runtime_error("Inkling resident weight stride mismatch");
        for (size_t i = 0; i < ids.size(); ++i) {
          const auto *data = engine.model_file.mmap_bytes(meta, meta.offset + ids[i] * stride, stride);
          if (!data) throw std::runtime_error("unmapped Inkling resident expert");
          ggml_backend_tensor_set(tensor, data, i * stride, stride);
        }
        payload[gpu] += stride * ids.size();
        return tensor;
      };
      layer.experts[gpu].gate_up = pack("ffn_gate_up_exps.weight");
      layer.experts[gpu].down = pack("ffn_down_exps.weight");
      slots[gpu] += ids.size();
    }
    if (layer.ids[0] || layer.ids[1]) {
      layer.cpu_branch_empty = std::all_of(cpu.begin(), cpu.end(), [](int32_t id) { return id < 0; });
      layer.cpu_ids = resident_tensor(state, state.cuda, GGML_TYPE_I32, {1, experts});
      ggml_backend_tensor_set(layer.cpu_ids, cpu.data(), 0, cpu.size() * sizeof(int32_t));
    }
  }
  for (size_t gpu = 0; gpu < 2; ++gpu)
    if (slots[gpu])
      LOG_INFO("[INKLING2-RESIDENCY] device=%d slots=%zu payload_bytes=%zu\n",
               gpu == 0 ? engine.gpu->get_core_device() :
                          residency_secondary_device(engine.gpu->get_core_device()),
               slots[gpu], payload[gpu]);
}

// Fold the Markov correction through the target head once:
//   lm_head * (hidden_out * t + b) = (lm_head * hidden_out) * t + lm_head * b.
// Each draft step then reads a [vocab, rank] matrix instead of the [vocab, hidden]
// head. This mirrors mlx-dspark's inkling Markov fold and is draft-only.
static void ensure_draft_fold(ModelState &state) {
  if (state.draft_fold) return;
  const auto &c = state.engine->model_file.architecture_config;
  const int64_t hidden = c.hidden;
  auto *head = weight(state, "output.weight");
  // The head and the base logits are padded (vocab_size); the final logits are
  // sliced to the unpadded vocabulary after the bias add.
  const int64_t vocab = head->ne[1];
  const int64_t rank = inkling2::SmallDraftCheckpoint::markov_rank;
  auto *ho = state.draft_weights->at("markov_head.hidden_out.weight");
  auto *hb = state.draft_weights->at("markov_head.hidden_out.bias");
  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
      ggml_init({2 << 20, nullptr, true}), ggml_free);
  if (!ctx) throw std::runtime_error("cannot allocate Inkling fold metadata");
  auto *ho_t = ggml_cont(ctx.get(), ggml_transpose(ctx.get(), ho));
  auto *b2 = ggml_reshape_2d(ctx.get(), hb, hidden, 1);
  auto *fold = ggml_mul_mat(ctx.get(), head, ho_t);  // [vocab, rank]
  auto *fb = ggml_mul_mat(ctx.get(), head, b2);      // [vocab, 1]
  auto *graph = ggml_new_graph(ctx.get());
  ggml_set_output(fold);
  ggml_set_output(fb);
  ggml_build_forward_expand(graph, fold);
  ggml_build_forward_expand(graph, fb);
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(
      ggml_gallocr_new(ggml_backend_get_default_buffer_type(state.cuda)),
      ggml_gallocr_free);
  if (!alloc || !ggml_gallocr_alloc_graph(alloc.get(), graph))
    throw std::runtime_error("cannot allocate Inkling fold graph");
  if (ggml_backend_graph_compute(state.cuda, graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("Inkling fold graph failed");
  std::vector<float> folded(size_t(vocab) * rank);
  std::vector<float> bias(size_t(vocab), 0.0f);
  ggml_backend_tensor_get(fold, folded.data(), 0, folded.size() * sizeof(float));
  ggml_backend_tensor_get(fb, bias.data(), 0, bias.size() * sizeof(float));
  // The graph produces [vocab, rank]; the step matmul needs [rank, vocab].
  std::vector<float> transposed(size_t(rank) * vocab);
  for (int64_t r = 0; r < rank; ++r)
    for (int64_t v = 0; v < vocab; ++v)
      transposed[size_t(r) * vocab + size_t(v)] = folded[size_t(v) * rank + size_t(r)];
  alloc.reset();
  ctx.reset();
  state.draft_fold = resident_tensor(state, state.cuda, GGML_TYPE_F32, {rank, vocab});
  state.draft_fold_bias = resident_tensor(state, state.cuda, GGML_TYPE_F32, {vocab, 1});
  ggml_backend_tensor_set(state.draft_fold, transposed.data(), 0,
                          transposed.size() * sizeof(float));
  ggml_backend_tensor_set(state.draft_fold_bias, bias.data(), 0,
                          bias.size() * sizeof(float));
  LOG_INFO("[INKLING-DRAFT] folded Markov correction: [%lld, %lld] (%zu MB)\n",
           (long long) rank, (long long) vocab,
           (size_t(vocab) * rank * sizeof(float)) >> 20);
}

bool create_model(StreamingEngine &engine) {
  const auto &c = engine.model_file.architecture_config;
  auto state = std::make_unique<ModelState>();
  state->engine = &engine;
  state->mapped_experts = inkling2_uses_mapped_experts(engine.model_file);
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
    ggml_set_name(t, name.c_str());
    if (state->mapped_experts && inkling2_is_expert_weight(name)) {
      // The CPU matmul reads selected expert rows from these read-only GGUF pages.
      void *mapped = const_cast<uint8_t *>(data);
      auto *buffer = ggml_backend_cpu_buffer_from_ptr(mapped, ggml_nbytes(t));
      if (!buffer) throw std::runtime_error("cannot wrap mapped expert weight: " + name);
      state->weights_buffers.push_back(buffer);
      ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
      if (ggml_backend_tensor_alloc(buffer, t, mapped) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("cannot bind mapped expert weight: " + name);
      state->weights.emplace(name, t);
      continue;
    }
    const size_t alloc_bytes = ggml_backend_buft_get_alloc_size(
        ggml_backend_get_default_buffer_type(state->cuda), t);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_buffer(state->cuda, alloc_bytes);
    if (!buffer) throw std::runtime_error("GPU graph weight allocation failed: " + name);
    state->weights_buffers.push_back(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (ggml_backend_tensor_alloc(buffer, t, ggml_backend_buffer_get_base(buffer)) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("GPU graph weight binding failed: " + name);
    ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
    state->weights.emplace(name, t);
  }
  const auto residency = inkling2::read_residency(engine.model_file, c, engine.inkling_expert_placement);
  load_resident_experts(*state, residency);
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
  if (!engine.dspark_model_file.tensors.empty()) {
    state->dspark = std::make_unique<inkling2::DSparkDraft>(engine.dspark_model_file, state->cuda,
        weight(*state, "output.weight"), int(c.hidden), state->capacity, engine.dspark_draft_vocab);
    const int visits = int(state->layout.physical_by_slot.size());
    for (int layer : state->dspark->tap_layers())
      if (layer < 0 || layer > visits) throw std::runtime_error("draft target layer outside the model's visits");
    std::vector<StateSpec> stage = conv;
    for (auto &spec : stage) spec.shape[0] += state->dspark->block_size();
    if (!allocate_state_set(state->ctx, kMetaBytes, state->cuda, stage, &state->conv_stage))
      throw std::runtime_error("GPU verification state allocation failed");
    LOG_INFO("[INKLING2-DSPARK] draft loaded: block=%d taps=%zu\n", state->dspark->block_size(),
             state->dspark->tap_layers().size());
  }
  // Load the DSpark draft and fold the Markov correction while the request is
  // still in prefill setup, so the one-time cost is not charged to decode.
  if (const std::string &draft = engine.inkling_draft_checkpoint; !draft.empty() && c.n_layers == 48) {
    state->draft_path = draft;
    state->draft_weights = std::make_unique<inkling2::SmallDraftWeights>(draft, state->cuda);
    ensure_draft_fold(*state);
  }
  publish_placement(*state, residency);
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

// Layer visits the graph publishes: the DSpark draft's when one is loaded, else the request's.
const std::vector<int> &requested_taps(const StreamingEngine &engine) {
  return model->dspark ? model->dspark->tap_layers() : engine.spec_tap_request.layers;
}

std::unique_ptr<InklingGraph> create_graph(StreamingEngine &engine, int tokens, int active_kv,
                                           int swa_cells, int swa_key_offset, bool for_verify,
                                           int pos_base) {
  const auto build_start = std::chrono::steady_clock::now();
  const auto &c = engine.model_file.architecture_config;
  auto g = std::make_unique<InklingGraph>();
  g->engine = &engine; g->model = model.get(); g->S = tokens; g->D = c.hidden;
  g->device = engine.gpu->get_core_device(); g->n_layers = c.n_layers;
  g->cuda = model->cuda; g->kv_capacity = model->capacity; g->decode_mode = tokens == 1;
  g->verify = for_verify;
  g->active_kv = active_kv;
  g->swa_cells = swa_cells;
  g->swa_key_offset = swa_key_offset;
  g->pos_base = pos_base;
  g->cpu = ggml_backend_cpu_init(); g->owns_cpu = true;
  if (!g->cpu || !MemoryGuard::try_reserve_host_bytes(kGraphContextBytes))
    throw std::runtime_error("graph CPU backend or host budget unavailable");
  ggml_backend_cpu_set_n_threads(g->cpu, engine.omp_max_threads);
  g->context_reservation_bytes = kGraphContextBytes;
  g->ctx = ggml_init({kGraphContextBytes, nullptr, true});
  if (!g->ctx) throw std::runtime_error("graph context allocation failed");
  g->graph = ggml_new_graph_custom(g->ctx, kGraphNodes, false);
  std::vector<ggml_backend_t> backends{g->cuda};
  if (model->secondary) backends.push_back(model->secondary);
  backends.push_back(g->cpu);
  g->sched = ggml_backend_sched_new(backends.data(), nullptr, int(backends.size()), kGraphNodes, false, false);
  if (!g->graph || !g->sched) throw std::runtime_error("graph scheduler allocation failed");
  auto input = [&](ggml_type type, std::vector<int64_t> shape, const char *name) {
    auto *t = host_input(*g, g->ctx, type, shape, 0, name);
    if (!t) throw std::runtime_error(std::string("graph input allocation failed: ") + name);
    return t;
  };
  g->input = input(GGML_TYPE_F32, {c.hidden, tokens}, "inkling_input");
  g->positions = input(GGML_TYPE_I32, {tokens}, "inkling_positions");
  const bool derive_prefill_mask = !for_verify && tokens > 1;
  const char *keep_derived_probe =
      std::getenv("ZEROMOE_FULL_GRAPH_PROBE_KEEP_DERIVED_MASK");
  const bool keep_derived_mask_while_probing =
      keep_derived_probe && std::strcmp(keep_derived_probe, "1") == 0;
  bool probe_prefill_mask = false;
  if (derive_prefill_mask && !keep_derived_mask_while_probing)
    for (int layer = 0; layer < c.n_layers; ++layer)
      probe_prefill_mask |= zeromoe::graph::full_graph_boundary_probe_enabled_for_layer(layer);
  if (!derive_prefill_mask || probe_prefill_mask) {
    g->full_mask = input(GGML_TYPE_F32, {active_kv, tokens}, "inkling_full_mask");
    g->swa_mask = input(GGML_TYPE_F32, {swa_cells, tokens}, "inkling_swa_mask");
    g->full_positions = input(GGML_TYPE_I32, {active_kv, tokens}, "inkling_full_relpos");
    g->swa_positions = input(GGML_TYPE_I32, {swa_cells, tokens}, "inkling_swa_relpos");
  }
  for (int64_t h : c.inkling_kv_head_counts)
    if (!g->kv_indices.count(int(h)))
      g->kv_indices[int(h)] = input(GGML_TYPE_I32, {h * tokens}, "inkling_kv_indices");
  ggml_tensor *tau = inkling2::position_scale(g->ctx, g->positions, tokens,
                                               c.inkling_log_scale_floor, c.inkling_log_scale_alpha);
  // computed up front so its nodes never land inside a fused clip chain
  ggml_build_forward_expand(g->graph, tau);
  inkling2::MixCache mix_cache;
  capture_full_graph_boundary(*g, -1, "embedding", g->input);
  ggml_tensor *normalized_embedding =
      inkling2::token_input(g->ctx, g->input, weight(*model, "token_embd_norm.weight"), c.eps);
  capture_full_graph_boundary(*g, -1, "embedding_norm", normalized_embedding);
  std::vector<ggml_backend_t> expert_nodes;
  const auto pin_expert_nodes = [&](ggml_tensor *end, ggml_backend_t backend) {
    expert_nodes.resize(ggml_graph_n_nodes(g->graph), nullptr);
    ggml_build_forward_expand(g->graph, end);
    expert_nodes.resize(ggml_graph_n_nodes(g->graph), backend);
  };
  g->tap_layers = requested_taps(engine);
  g->taps.resize(g->tap_layers.size());
  // Taps count layer visits (a looped core visits its layers once per pass), the last one being the final norm.
  const int visits = int(model->layout.physical_by_slot.size());
  int visit = 0;
  const auto capture_tap = [&](int slot, ggml_tensor *tensor) {
    for (size_t i = 0; i < g->tap_layers.size(); ++i) {
      if (g->tap_layers[i] != slot) continue;
      auto *tap = ggml_dup(g->ctx, tensor);
      ggml_set_output(tap);
      ggml_build_forward_expand(g->graph, tap);
      g->taps[i] = tap;
    }
  };
  auto stack = inkling2::build_loop_stack(
      g->ctx, normalized_embedding,
      c.n_layers, c.inkling_loop_start, c.inkling_loop_end, c.inkling_loop_count, c.hidden, tokens,
      [&](int slot, int physical, ggml_tensor *x, std::vector<ggml_tensor *> &blocks, ggml_tensor *messages) {
        capture_tap(visit++, x);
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
          if (g->verify) {
            // keep every row of this pass; commit_verified() moves the accepted prefix into the history
            ggml_tensor *all = last->view_src;
            auto *stage = model->conv_stage.tensors[size_t(slot)];
            if (!all || all->ne[0] > stage->ne[0] || all->ne[1] != last->ne[1])
              throw std::runtime_error("unexpected convolution layout for verification");
            auto *keep = ggml_view_2d(g->ctx, stage, all->ne[0], all->ne[1], stage->nb[1], offset * stage->nb[1]);
            ggml_build_forward_expand(g->graph, ggml_cpy(g->ctx, all, keep));
            return;
          }
          // one flat row per sequence, the layout the fused conv kernel writes
          auto *dst = ggml_view_2d(g->ctx, history, (c.inkling_shortconv_cache - 1) * last->ne[1], 1,
                                   history->nb[2], offset * history->nb[1]);
          ggml_build_forward_expand(g->graph, ggml_cpy(g->ctx, last, dst));
        };
        hooks.attention = [&](ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                              ggml_tensor *r, ggml_tensor *sink) {
          const bool capture_materialized_mask = derive_prefill_mask &&
              !keep_derived_mask_while_probing &&
              zeromoe::graph::full_graph_boundary_probe_enabled_for_layer(slot);
          // Decouple the prompt-attention tile from the MoE batch. A 2,048-token
          // prefill improves the routed-expert matmul, but the FATTN tile is
          // slower at that width. Slab only the attention calls (the KV writes
          // are disjoint rows), then concatenate the full-width output so the
          // layer's MoE still sees the larger batch.
          static const int attention_slab = [] {
            const char *value = std::getenv("ZEROMOE_INKLING_PREFILL_ATTN_SLAB");
            return value && value[0] ? std::atoi(value) : 0;
          }();
          if (attention_slab > 0 && tokens > attention_slab && derive_prefill_mask) {
            std::vector<ggml_tensor *> parts;
            const int chunk_base = swa ? g->pos_base : 0;
            for (int off = 0; off < tokens; off += attention_slab) {
              const int n = std::min(attention_slab, tokens - off);
              const int slab_base = chunk_base + off;
              const int slab_cells = swa
                  ? std::min(g->kv_capacity,
                             std::min(((c.sliding_window + n + 255) / 256) * 256,
                                      slab_base + n))
                  // Full attention must see exactly the written prefix a same-position
                  // 1,024-token reference batch sees, not the whole 2,048-token graph:
                  // the padded key count changes the stream-k split and the reduction order.
                  : std::min(g->active_kv,
                             ((g->pos_base + off + n + 255) / 256) * 256);
              const int slab_offset = swa ? std::max(0, slab_base + n - slab_cells) : 0;
              auto *qs = ggml_view_3d(g->ctx, q, c.head_dim, h, n,
                                      q->nb[1], q->nb[2], size_t(off) * q->nb[2]);
              auto *ks = ggml_view_3d(g->ctx, k, c.head_dim, kv, n,
                                      k->nb[1], k->nb[2], size_t(off) * k->nb[2]);
              auto *vs = ggml_view_3d(g->ctx, v, c.head_dim, kv, n,
                                      v->nb[1], v->nb[2], size_t(off) * v->nb[2]);
              auto *rs = ggml_view_3d(g->ctx, r, r->ne[0], h, n,
                                      r->nb[1], r->nb[2], size_t(off) * r->nb[2]);
              auto *ss = ggml_view_2d(g->ctx, sink, h, n, sink->nb[1],
                                      size_t(off) * sink->nb[1]);
              auto *indices = ggml_view_1d(g->ctx, g->kv_indices.at(kv),
                                           size_t(n) * kv,
                                           size_t(off) * kv * sizeof(int32_t));
              auto *positions = ggml_view_1d(g->ctx, g->positions, n,
                                             size_t(off) * sizeof(int32_t));
              parts.push_back(inkling2::attention(
                  g->ctx, g->graph, qs, ks, vs, rs, ss,
                  weight(*model, p + "attn_rel_bias.weight"), positions,
                  nullptr, nullptr,
                  model->kv.keys[size_t(slot)], model->kv.values[size_t(slot)],
                  indices, h, kv, c.head_dim, g->kv_capacity, n, nullptr,
                  slab_cells, slab_offset,
                  swa ? c.sliding_window : c.inkling_relative_extent,
                  swa ? c.sliding_window : 0, true, false));
            }
            ggml_tensor *out = parts.front();
            for (size_t i = 1; i < parts.size(); ++i)
              out = ggml_concat(g->ctx, out, parts[i], 1);
            capture_full_graph_boundary(*g, slot, "attn_raw", out);
            return out;
          }
          inkling2::AttentionNodes nodes;
          ggml_tensor *out = inkling2::attention(g->ctx, g->graph, q, k, v, r, sink,
              weight(*model, p + "attn_rel_bias.weight"),
              g->positions,
              (!derive_prefill_mask || capture_materialized_mask)
                  ? (swa ? g->swa_positions : g->full_positions) : nullptr,
              (!derive_prefill_mask || capture_materialized_mask)
                  ? (swa ? g->swa_mask : g->full_mask) : nullptr,
              model->kv.keys[size_t(slot)],
              model->kv.values[size_t(slot)],
              g->kv_indices.at(kv), h, kv, c.head_dim,
              g->kv_capacity, tokens, &nodes, swa ? g->swa_cells : g->active_kv,
              swa ? g->swa_key_offset : 0,
              swa ? c.sliding_window : c.inkling_relative_extent,
              swa ? c.sliding_window : 0, derive_prefill_mask,
              capture_materialized_mask);
          capture_full_graph_boundary(*g, slot, "attn_bias", nodes.bias);
          if (!keep_derived_mask_while_probing || !derive_prefill_mask)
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
          auto *router = weight(*model, p + "ffn_gate_inp.weight");
          auto *bias = optional(p + "exp_probs_b.bias");
          auto *gate_scale = optional(p + "ffn_gate_up_exps.scale");
          auto *down_scale = optional(p + "ffn_down_exps.scale");
          const ResidentLayer *resident = tokens == 1 && !model->resident.empty()
              ? &model->resident[physical] : nullptr;
          inkling2::MoeResult result;
          if (resident && resident->cpu_ids) {
            result = inkling2::route(g->ctx, g->graph, cur, router, bias,
                c.n_experts, c.topk, tokens, c.inkling_expert_weights_scale);
            auto *input = ggml_reshape_3d(g->ctx, cur, c.hidden, 1, tokens);
            const auto project_rows = [&](const moe_routed::ExpertWeights &weights,
                                          ggml_tensor *map, ggml_backend_t backend,
                                          ggml_tensor *rows, ggml_tensor *routes) {
              auto *indices = routes;
              if (routes->ne[1] > 1) {
                // The placement table is shared across token rows.
                auto *contiguous = ggml_is_contiguous(routes) ? routes : ggml_cont(g->ctx, routes);
                indices = ggml_reshape_1d(g->ctx, contiguous, ggml_nelements(routes));
              }
              auto *ids = ggml_reshape_2d(g->ctx, ggml_get_rows(g->ctx, map, indices),
                                         c.topk, routes->ne[1]);
              ggml_build_forward_expand(g->graph, ids);
              auto ffn = moe_routed::expert_ffn_situ(g->ctx, weights, rows, ids,
                  routes, gate_scale, down_scale, c.inkling_situ_beta,
                  c.inkling_situ_linear_beta);
              if (backend != g->cpu) {
                pin_expert_nodes(ffn.gate_up, backend);
                // CPU SiTU keeps the reference rounding before Q8_K.
                pin_expert_nodes(ffn.act, g->cpu);
              }
              pin_expert_nodes(ffn.down, backend);
              const char *owner = backend == g->cpu ? "cpu" : backend == g->cuda ? "cuda0" : "cuda1";
              const std::string gate_stage = std::string("expert_gate_up_") + owner;
              const std::string situ_stage = std::string("expert_situ_") + owner;
              capture_full_graph_boundary(*g, slot, gate_stage.c_str(), ffn.gate_up);
              capture_full_graph_boundary(*g, slot, situ_stage.c_str(), ffn.act);
              return ffn.down;
            };
            const auto project = [&](const moe_routed::ExpertWeights &weights,
                                     ggml_tensor *map, ggml_backend_t backend) {
              return project_rows(weights, map, backend, input, result.ids);
            };
            ggml_tensor *routes = resident->cpu_branch_empty
                ? nullptr : project(ew, resident->cpu_ids, g->cpu);
            for (size_t gpu = 0; gpu < 2; ++gpu) {
              if (!resident->ids[gpu]) continue;
              auto *branch = project(resident->experts[gpu], resident->ids[gpu],
                                     gpu == 0 ? g->cuda : model->secondary);
              routes = routes ? ggml_add(g->ctx, routes, branch) : branch;
            }
            if (!routes) throw std::runtime_error("Inkling residency layer has no expert owner");
            result.output = moe_routed::sum_topk(g->ctx,
                ggml_mul(g->ctx, routes, result.weights), c.hidden, tokens, c.topk);
          } else {
            result = inkling2::moe(g->ctx, g->graph, cur, router, bias,
                ew, gate_scale, down_scale, c.n_experts, c.topk, tokens,
                c.inkling_expert_weights_scale, c.inkling_situ_beta, c.inkling_situ_linear_beta);
            if (model->mapped_experts) pin_expert_nodes(result.ffn.down, g->cpu);
          }
          capture_full_graph_boundary(*g, slot, "router_logits", result.logits);
          capture_full_graph_boundary(*g, slot, "router_probs", result.probabilities);
          capture_full_graph_boundary(*g, slot, "router_ids", result.ids);
          capture_full_graph_boundary(*g, slot, "router_weights", result.weights);
          return result.output;
        };
        hooks.trace = [&](const char *stage, ggml_tensor *tensor) {
          capture_full_graph_boundary(*g, slot, stage, tensor);
        };
        hooks.expand = [&](ggml_tensor *tensor) { ggml_build_forward_expand(g->graph, tensor); };
        hooks.mix_cache = &mix_cache;
        auto *out = inkling2::layer(g->ctx, x, blocks, messages, model->conv.tensors[size_t(slot)],
                                    tau, lc, w, hooks);
        capture_full_graph_boundary(*g, slot, "layer_out", out);
        return out;
      }, [&](int l) { return weight(*model, "blk." + std::to_string(l) + ".loop_msg_query.weight"); },
      &mix_cache);
  g->output = ggml_reshape_2d(g->ctx, inkling2::mix(g->ctx, stack.blocks, stack.output,
      weight(*model, "output_res_query.weight"), c.hidden, tokens, &mix_cache), c.hidden, tokens);
  ggml_set_output(g->output);
  ggml_build_forward_expand(g->graph, g->output);
  if (std::find(g->tap_layers.begin(), g->tap_layers.end(), visits) != g->tap_layers.end()) {
    auto *normalized = ggml_mul(g->ctx, ggml_rms_norm(g->ctx, g->output, c.eps),
                                weight(*model, "output_norm.weight"));
    capture_tap(visits, normalized);
  }
  if (std::find(g->taps.begin(), g->taps.end(), nullptr) != g->taps.end())
    throw std::runtime_error("invalid Inkling speculative target layer");
  if (g->taps.size() > 1) {
    auto *joined = g->taps[0];
    for (size_t i = 1; i < g->taps.size(); ++i)
      joined = ggml_concat(g->ctx, joined, g->taps[i], 0);
    ggml_set_output(joined);
    ggml_build_forward_expand(g->graph, joined);
    g->tap_concat = joined;
  } else if (g->taps.size() == 1) {
    g->tap_concat = g->taps[0];
  }
  // a verify pass needs the next token after every row, other passes after the last one
  auto *last = for_verify ? g->output
                          : ggml_view_2d(g->ctx, g->output, c.hidden, 1, g->output->nb[1],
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
  g->logits = ggml_cont(g->ctx, ggml_view_2d(g->ctx, logits, c.vocab, for_verify ? tokens : 1, logits->nb[1], 0));
  capture_full_graph_boundary(*g, -1, "logits", g->logits);
  if (for_verify) {
    g->predictions = ggml_argmax(g->ctx, g->logits);
    ggml_set_output(g->predictions);
    ggml_build_forward_expand(g->graph, g->predictions);
  } else {
    ggml_set_output(g->logits);
    ggml_build_forward_expand(g->graph, g->logits);
    if (tokens == 1) {  // the greedy DSpark loop reads only this; samplers read the logits
      g->predictions = ggml_argmax(g->ctx, g->logits);
      ggml_set_output(g->predictions);
      ggml_build_forward_expand(g->graph, g->predictions);
    }
  }
  // The reference Q8_K path is a scalar CPU-order emulation kept for bit parity.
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
    const bool expert_projection = size_t(i) < expert_nodes.size() && expert_nodes[i];
    auto *backend = expert_projection ? expert_nodes[i] : g->cuda;
    if (expert_projection && backend != g->cpu && node->op == GGML_OP_MUL_MAT_ID)
      node->op_params[5] = 1;
    if (!ggml_backend_supports_op(backend, node))
      throw std::runtime_error(std::string(ggml_backend_name(backend)) +
                               " does not support graph op: " + ggml_op_name(node->op));
    ggml_backend_sched_set_tensor_backend(g->sched, node, backend);
  }
  if (!ggml_backend_sched_alloc_graph(g->sched, g->graph))
    throw std::runtime_error("graph scheduler allocation failed");
  g->ready = true;
  zeromoe::live::claim(g->sched, engine.gpu->get_core_device(),
                       tokens == 1 || for_verify ? zeromoe::live::Region::Graph : zeromoe::live::Region::PrefillGraph,
                       ggml_backend_sched_get_buffer_size(g->sched, g->cuda));
  LOG_INFO("[INKLING2-GRAPH] built S=%d active_kv=%d swa_window=[%d,%d) nodes=%d "
           "workspace_bytes=%zu build_ms=%.0f\n", tokens, active_kv, swa_key_offset,
           swa_key_offset + swa_cells, ggml_graph_n_nodes(g->graph),
           ggml_backend_sched_get_buffer_size(g->sched, g->cuda),
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build_start).count());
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
  if (g.full_positions && g.full_mask && g.swa_positions && g.swa_mask) {
    auto full_pos = std::span(static_cast<int32_t *>(g.full_positions->data), size_t(g.active_kv) * g.S);
    auto full_mask = std::span(static_cast<float *>(g.full_mask->data), size_t(g.active_kv) * g.S);
    auto swa_pos = std::span(static_cast<int32_t *>(g.swa_positions->data), size_t(g.swa_cells) * g.S);
    auto swa_mask = std::span(static_cast<float *>(g.swa_mask->data), size_t(g.swa_cells) * g.S);
    for (auto &[h, tensor] : g.kv_indices) {
      auto indices = std::span(static_cast<int32_t *>(tensor->data), size_t(h) * g.S);
      if (!inkling2::attention_inputs(position, g.S, g.kv_capacity, 0,
                                      c.inkling_relative_extent, h, indices,
                                      full_pos, full_mask, g.active_kv))
        throw std::runtime_error("invalid full-attention graph inputs");
    }
    for (auto &[h, tensor] : g.kv_indices) {
      auto indices = std::span(static_cast<int32_t *>(tensor->data), size_t(h) * g.S);
      if (!inkling2::attention_inputs_swa(position, g.S, g.kv_capacity, c.sliding_window,
                                          h, indices, swa_pos, swa_mask, g.swa_cells,
                                          g.swa_key_offset))
        throw std::runtime_error("invalid sliding-window graph inputs");
    }
  } else {
    for (auto &[h, tensor] : g.kv_indices) {
      auto indices = std::span(static_cast<int32_t *>(tensor->data), size_t(h) * g.S);
      if (!inkling2::attention_indices(position, g.S, g.kv_capacity, h, indices))
        throw std::runtime_error("invalid Inkling KV row indices");
    }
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
  const bool mapped_experts = inkling2_uses_mapped_experts(engine.model_file);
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
    if (mapped_experts && inkling2_is_expert_weight(name)) {
      if (tensor.offset % 32 != 0) {
        plan.fit = GraphMemoryFit::Unsupported;
        plan.reason = "misaligned mapped expert weight: " + name;
        return plan;
      }
      continue;
    }
    bytes = add(bytes, add(size_t(tensor.size_bytes), 512));
  }
  const size_t max_heads = size_t(*std::max_element(c.inkling_head_counts.begin(), c.inkling_head_counts.end()));
  const size_t workspace = add(inkling2::kGraphWorkspaceReserve,
      mul(mul(mul(size_t(capacity), max_heads), layout.physical_by_slot.size()), 16));
  plan.required_device_bytes = add(add(add(bytes, layout.kv_bytes), layout.conv_bytes), workspace);
  // The opt-in DSpark draft, its folded Markov correction and the draft graph
  // live on the core device after the target graph is built. Reserve them so
  // the planner's Fits verdict covers the whole request.
  if (!engine.inkling_draft_checkpoint.empty())
    plan.required_device_bytes = add(plan.required_device_bytes, 4ull << 30);
  if (!engine.dspark_model_file.tensors.empty()) {
    try {
      plan.required_device_bytes = add(plan.required_device_bytes,
          add(inkling2::DSparkDraft::device_bytes(engine.dspark_model_file, capacity,
                  engine.model_file.tensors.count("output.weight")
                      ? size_t(engine.model_file.tensors.at("output.weight").size_bytes) : 0,
                  engine.dspark_draft_vocab.size()),
              mul(layout.conv_bytes, 8)));
    } catch (const std::exception &error) {
      plan.fit = GraphMemoryFit::Unsupported;
      plan.reason = error.what();
      return plan;
    }
  }
  try {
    const auto residency = inkling2::read_residency(engine.model_file, c, engine.inkling_expert_placement);
    if (!residency.layers.empty() && (!zeromoe_cuda_reference_q8k_available ||
                                      !zeromoe_cuda_reference_q8k_available()))
      throw std::runtime_error("Inkling GPU experts require the GGML CPU-reference Q8_K path");
    plan.required_device_bytes = add(plan.required_device_bytes, residency.device_bytes[0]);
    if (residency.device_bytes[1]) {
      const int secondary = residency_secondary_device(engine.gpu->get_core_device());
      int original = 0;
      size_t free = 0, total = 0;
      if (cudaGetDevice(&original) != cudaSuccess || cudaSetDevice(secondary) != cudaSuccess)
        throw std::runtime_error("cannot select Inkling secondary CUDA device");
      const auto status = cudaMemGetInfo(&free, &total);
      const auto restored = cudaSetDevice(original);
      if (status != cudaSuccess || restored != cudaSuccess || !free)
        throw std::runtime_error("cannot plan Inkling secondary CUDA memory");
      LOG_INFO("[INKLING2-RESIDENCY-PLAN] device=%d required_bytes=%zu available_bytes=%zu\n",
               secondary, residency.device_bytes[1], free);
      if (residency.device_bytes[1] > free) {
        plan.fit = GraphMemoryFit::Insufficient;
        plan.required_device_bytes = residency.device_bytes[1];
        plan.available_device_bytes = free;
        plan.reason = "Inkling expert residency exceeds available secondary GPU memory";
        return plan;
      }
    }
  } catch (const std::exception &error) {
    plan.fit = GraphMemoryFit::Unsupported;
    plan.reason = error.what();
    return plan;
  }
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
  plan.device_expert_layers = mapped_experts ? 0 : c.n_layers;
  const std::string placement = mapped_experts ? "Inkling graph with mmap CPU experts"
                                                : "all-device Inkling graph";
  if (plan.required_device_bytes > plan.available_device_bytes) {
    plan.fit = GraphMemoryFit::Insufficient;
    plan.reason = placement + ": device weights, state and workspace exceed available device memory";
  } else {
    plan.fit = GraphMemoryFit::Fits;
    plan.reason = placement + " with conservative decode workspace";
  }
#else
  (void)engine;
  plan.fit = GraphMemoryFit::Unsupported;
  plan.reason = "Inkling full graph requires CUDA";
#endif
  return plan;
}

static bool inkling2_prepare(StreamingEngine &engine, int tokens, int position, bool for_verify = false) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  try {
    if (tokens <= 0 || position < 0 || tokens > engine.max_t ||
        position > engine.max_t - tokens)
      throw std::runtime_error("invalid graph request shape");
    if (!model || model->engine != &engine) {
      inkling2_graph_shutdown();
      create_model(engine);
    }
    auto &graph = for_verify ? verify[tokens] : tokens == 1 ? decode : prefill;
    auto &other = for_verify || tokens == 1 ? prefill : decode;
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
    // a verify pass moves every step, like a decode step, so it keeps the full span too
    if (!for_verify && tokens > 1 && model->swa_ring < model->capacity) {
      const int64_t rows = std::min<int64_t>(model->swa_ring, padded);
      swa_cells = int(std::min<int64_t>(rows, model->capacity));
      swa_key_offset = int(std::max<int64_t>(0, written - swa_cells));
    }
    // The window must hold the whole batch plus the window behind it, else
    // appending the batch would evict keys its own first query still needs.
    if (!for_verify && graph_ring_check(engine, tokens))
      throw std::runtime_error("prefill batch exceeds the sliding-window ring");
    if (!graph || graph->tap_layers != requested_taps(engine) || graph->S != tokens || graph->active_kv != active_kv ||
        graph->swa_cells != swa_cells || graph->swa_key_offset != swa_key_offset ||
        // A prefill batch bakes its position into the graph (the derived mask and the attention slabs); a verify
        // pass takes its positions, masks and indices from set_inputs, so it is reused at every position.
        (tokens > 1 && !for_verify && graph->pos_base != position)) {
      graph.reset();
      if (other && ((!for_verify && tokens != 1) || !retain_prefill_for_decode(*other))) {
        LOG_INFO("[INKLING2-GRAPH] retiring cached S=%d before building S=%d\n",
                 other->S, tokens);
        other.reset();
      }
      graph = create_graph(engine, tokens, active_kv, swa_cells, swa_key_offset, for_verify, position);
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

bool inkling2_graph_prepare(StreamingEngine &engine, int tokens, int position) {
  return inkling2_prepare(engine, tokens, position);
}

static bool inkling2_run(StreamingEngine &engine, float *hidden, int tokens,
                         int position, float *logits, int vocab) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  if (!hidden || !inkling2_prepare(engine, tokens, position)) return false;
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
    if (!dump_full_graph_boundary_taps(g))
      throw std::runtime_error("graph trace dump failed");
    ggml_backend_tensor_get(g.output, hidden, 0, bytes);
    if (logits && tokens == 1 && engine.full_graph_argmax_target && g.predictions) {
      ggml_backend_tensor_get(g.predictions, engine.full_graph_argmax_target, 0, sizeof(int32_t));
      engine.full_graph_argmax_ready = true;
    } else if (logits) {
      if (vocab != engine.model_file.architecture_config.vocab)
        throw std::runtime_error("logit buffer has wrong vocabulary size");
      ggml_backend_tensor_get(g.logits, logits, 0, size_t(vocab) * sizeof(float));
      engine.qwen4exp_full_graph_logits_ready = true;
    }
    if (model->dspark) {
      std::vector<float> rows(size_t(tokens) * g.taps.size() * g.D);
      ggml_backend_tensor_get(g.tap_concat, rows.data(), 0, rows.size() * sizeof(float));
      model->dspark->inject(rows.data(), position, tokens);
    } else if (!g.taps.empty()) {
      auto &published = engine.spec_taps;
      const size_t rows = tokens == 1 ? 1 : std::clamp(engine.spec_tap_request.window, 1, tokens);
      const size_t width = g.D;
      const size_t first = tokens - rows;
      auto &output = tokens == 1 ? published.decode : published.prefill;
      output.resize(rows * g.taps.size() * width);
      if (g.tap_concat) {
        // One read: rows are [tap0 | tap1 | ...], exactly the feature layout.
        const size_t tap_width = g.taps.size() * width;
        ggml_backend_tensor_get(g.tap_concat, output.data(),
                                first * tap_width * sizeof(float),
                                rows * tap_width * sizeof(float));
      } else {
        std::vector<float> column(rows * width);
        for (size_t tap = 0; tap < g.taps.size(); ++tap) {
          ggml_backend_tensor_get(g.taps[tap], column.data(), first * width * sizeof(float),
                                  column.size() * sizeof(float));
          for (size_t row = 0; row < rows; ++row)
            std::memcpy(output.data() + (row * g.taps.size() + tap) * width,
                        column.data() + row * width, width * sizeof(float));
        }
      }
      if (tokens == 1) {
        published.decode_pos = position;
      } else {
        published.prefill_pos0 = position + static_cast<int>(first);
        published.prefill_rows = static_cast<int>(rows);
      }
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

bool inkling2_graph_run(StreamingEngine &engine, float *hidden, int tokens,
                         int position, float *logits, int vocab) {
  return inkling2_run(engine, hidden, tokens, position, logits, vocab);
}

void inkling2_graph_shutdown() {
#if defined(ZEROMOE_USE_GGML_CUDA)
  decode.reset(); prefill.reset(); verify.clear(); model.reset();
#endif
}

#if defined(ZEROMOE_USE_GGML_CUDA)
namespace {
// Moves the conv rows of the first `rows` positions of the last verify pass into the history.
void commit_verified(int rows) {
  auto &commit = model->commits[rows];
  if (!commit) {
    commit = std::make_unique<ModelState::CommitGraph>();
    const size_t slots = model->conv.tensors.size(), nodes = slots * 4 + 8;
    ggml_init_params params{nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true};
    commit->ctx = ggml_init(params);
    if (!commit->ctx) throw std::runtime_error("state commit context allocation failed");
    commit->graph = ggml_new_graph_custom(commit->ctx, nodes, false);
    for (size_t slot = 0; slot < slots; ++slot) {
      ggml_tensor *history = model->conv.tensors[slot], *stage = model->conv_stage.tensors[slot];
      ggml_tensor *src = ggml_view_2d(commit->ctx, stage, history->ne[0], history->ne[1], stage->nb[1],
                                      size_t(rows) * stage->nb[0]);
      ggml_tensor *dst = ggml_view_2d(commit->ctx, history, history->ne[0], history->ne[1], history->nb[1], 0);
      ggml_build_forward_expand(commit->graph, ggml_cpy(commit->ctx, ggml_cont(commit->ctx, src), dst));
    }
    commit->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(model->cuda));
    if (!commit->alloc || !ggml_gallocr_alloc_graph(commit->alloc, commit->graph))
      throw std::runtime_error("state commit graph allocation failed");
  }
  if (ggml_backend_graph_compute(model->cuda, commit->graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("state commit failed");
}
}  // namespace
#endif

bool inkling2_dspark_loaded(const StreamingEngine &engine) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  return model && model->engine == &engine && model->dspark;
#else
  (void)engine;
  return false;
#endif
}

bool inkling2_dspark_generate(StreamingEngine &engine, int first_token, int position, int max_new_tokens,
                              const std::function<bool(int)> &emit, std::string &error) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  try {
    if (!inkling2_dspark_loaded(engine)) throw std::runtime_error("no draft is loaded");
    if (position != model->last_position + 1) throw std::runtime_error("the prompt state does not end at the anchor");
    const int block = model->dspark->block_size();
    const size_t D = size_t(engine.model_file.architecture_config.hidden);
    std::vector<float> hidden(size_t(block) * D), taps, logits;
    const int vocab = engine.model_file.architecture_config.vocab;
    std::vector<int32_t> predicted(block);
    const auto embed = [&](int token, int row) {
      if (!spec_embed_token(engine, token, hidden.data() + size_t(row) * D))
        throw std::runtime_error("cannot embed token " + std::to_string(token));
    };
    using clock = std::chrono::steady_clock;
    const auto ms = [](clock::time_point a, clock::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    long rounds = 0, drafted = 0, accepted = 0, emitted = 1, skipped = 0;
    double draft_ms = 0, verify_ms = 0, update_ms = 0;
    // Kept across requests: verify cost per size and acceptance by confidence carry over, so a new request does not
    // probe every size again (each probe also builds that size's graph, ~45 ms).
    static std::unique_ptr<inkling2::WindowPolicy> kept_policy;
    static int kept_block = 0;
    if (!kept_policy || kept_block != block) {
      kept_policy = std::make_unique<inkling2::WindowPolicy>(block);
      kept_block = block;
    }
    inkling2::WindowPolicy &policy = *kept_policy;
    struct WidthStats { long rounds = 0, tokens = 0; double ms = 0; };
    std::map<int, WidthStats> rows_used;  // per verify width: rounds, tokens emitted, draft + verify + state time
    int anchor = first_token, pos = position;
    bool running = emit(anchor);
    const auto loop_start = clock::now();
    while (running && emitted < max_new_tokens) {
      if (pos + block > engine.max_t) {
        LOG_WARN("[INKLING2-DSPARK] context is full at position %d; stopping\n", pos);
        break;
      }
      const auto t0 = clock::now();
      embed(anchor, 0);
      // The draft costs time even when rejected: skip it while it has not been paying, and size the verify
      // pass by the draft's confidence (one row is a plain step).
      const bool drafting = policy.should_draft();
      std::vector<int> draft;
      std::vector<float> confidence;
      int rows = 1;
      if (drafting) {
        auto d = model->dspark->draft(hidden.data(), anchor, pos, policy.horizon());
        draft = std::move(d.tokens);
        confidence = std::move(d.confidence);
        rows = policy.choose(confidence);
      } else {
        ++skipped;
      }
      const auto t1 = clock::now();
      for (int i = 0; i + 1 < rows; ++i) embed(draft[i], i + 1);
      int hits = 0;
      clock::time_point t2;
      if (rows == 1) {
        // a plain step: the decode graph writes the conv history itself and injects the draft features
        if (!inkling2_prepare(engine, 1, pos, false)) throw std::runtime_error(engine.qwen4exp_full_graph_failure);
        // greedy: the graph's own argmax, not a full-vocabulary copy and host scan
        if (!inkling2_run(engine, hidden.data(), 1, pos, nullptr, vocab) || !decode || !decode->predictions)
          throw std::runtime_error(engine.qwen4exp_full_graph_failure);
        ggml_backend_tensor_get(decode->predictions, predicted.data(), 0, sizeof(int32_t));
        t2 = clock::now();
      } else {
        if (!inkling2_prepare(engine, rows, pos, true)) throw std::runtime_error(engine.qwen4exp_full_graph_failure);
        InklingGraph &g = *verify.at(rows);
        std::memcpy(g.input->data, hidden.data(), size_t(rows) * D * sizeof(float));
        if (ggml_backend_sched_graph_compute(g.sched, g.graph) != GGML_STATUS_SUCCESS)
          throw std::runtime_error("verification graph failed");
        ggml_backend_tensor_get(g.predictions, predicted.data(), 0, size_t(rows) * sizeof(int32_t));
        taps.resize(size_t(rows) * g.taps.size() * D);
        ggml_backend_tensor_get(g.tap_concat, taps.data(), 0, taps.size() * sizeof(float));
        t2 = clock::now();
        while (hits + 1 < rows && predicted[hits] == draft[hits]) ++hits;
        // the anchor and the accepted drafts are now part of the sequence
        commit_verified(hits + 1);
        model->dspark->inject(taps.data(), pos, hits + 1);
        model->last_position = pos + hits;
      }
      const auto t3 = clock::now();
      ++rounds;
      WidthStats &w = rows_used[rows];
      ++w.rounds;
      w.tokens += hits + 1;
      w.ms += ms(t0, t3);
      drafted += rows - 1;
      accepted += hits;
      policy.observe(rows, hits, ms(t1, t3), ms(t0, t1), drafting, confidence);
      draft_ms += ms(t0, t1);
      verify_ms += ms(t1, t2);
      update_ms += ms(t2, t3);
      for (int i = 0; running && i <= hits && emitted < max_new_tokens; ++i, ++emitted)
        running = emit(i < hits ? draft[i] : predicted[hits]);
      pos += hits + 1;
      anchor = predicted[hits];
    }
    const double seconds = ms(loop_start, clock::now()) / 1000.0;
    const double n = double(std::max(rounds, 1l));
    std::string used;
    // width x rounds (tokens per round, ms per round): shows which widths paid for themselves
    for (const auto &[r, w] : rows_used) {
      char buf[96];
      std::snprintf(buf, sizeof buf, "%dx%ld(%.2f tok, %.2f ms)", r, w.rounds, double(w.tokens) / double(w.rounds),
                    w.ms / double(w.rounds));
      used += (used.empty() ? "" : " ") + std::string(buf);
    }
    LOG_INFO("[INKLING2-DSPARK] tokens=%ld rounds=%ld accepted=%ld/%ld (%.1f%%) draft skipped %ld rounds, rows used %s; "
             "per round: draft=%.2fms verify=%.2fms state=%.2fms; %.2f tok/s\n", emitted, rounds, accepted, drafted,
             drafted ? 100.0 * double(accepted) / double(drafted) : 0.0, skipped, used.c_str(), draft_ms / n,
             verify_ms / n, update_ms / n, seconds > 0 ? double(emitted - 1) / seconds : 0.0);
    return true;
  } catch (const std::exception &e) {
    error = e.what();
    return false;
  }
#else
  (void)engine; (void)first_token; (void)position; (void)max_new_tokens; (void)emit;
  error = "Inkling drafting requires CUDA";
  return false;
#endif
}

InklingDraft inkling2_graph_draft(StreamingEngine &engine, const std::string &path,
                                std::span<const float> anchor, int32_t anchor_id,
                                std::span<const float> features,
                                int32_t first_position, int32_t anchor_position,
                                int max_rows, int n_proposals, bool reset) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  if (!model || model->engine != &engine || !model->mapped_experts)
    throw std::runtime_error("Inkling Small target must be prepared before drafting");
  if (!model->draft_weights || model->draft_path != path) {
    model->draft_runner.reset();
    model->draft_weights.reset();
    model->draft_path = path;
    model->draft_weights = std::make_unique<inkling2::SmallDraftWeights>(path, model->cuda);
  }
  if (!model->draft_runner)
    model->draft_runner = std::make_unique<inkling2::SmallDraftRunner>();
  ensure_draft_fold(*model);
  const auto &config = engine.model_file.architecture_config;
  ggml_tensor *head = weight(*model, "output.weight");
  auto result = model->draft_runner->run(
      model->cuda, *model->draft_weights, weight(*model, "token_embd_norm.weight"),
      head, model->draft_fold, model->draft_fold_bias,
      config.vocab, config.inkling_logit_softcap,
      max_rows, n_proposals, reset, anchor, anchor_id, features, first_position, anchor_position);
  return {{result.tokens.begin(), result.tokens.begin() + result.count},
          {result.margins.begin(), result.margins.begin() + result.count}};
#else
  (void)engine; (void)path; (void)anchor; (void)anchor_id; (void)features;
  (void)first_position; (void)anchor_position; (void)max_rows; (void)n_proposals; (void)reset;
  throw std::runtime_error("Inkling Small drafting requires CUDA");
#endif
}
