// NemoChonk full graph. The operation sequence and node order follow llama.cpp 80ca635e1
// (src/models/nemochonk.cpp and the build_* helpers in src/llama-graph.cpp and
// src/models/delta-net-base.cpp); do not reorder or fuse without a same-input boundary comparison
// (tools/compare_minicpm5_trace.py --layers 52).
#include "nemochonk_graph.hpp"
#include "nemochonk_mtp_graph.hpp"
#include "nemochonk_spec.hpp"

#include "engine.hpp"
#include "graph_settings_global.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "cuda_manager.hpp"
#include "direct_weight_loader.hpp"
#include "full_graph_boundary_probe.hpp"
#include "ggml_expert_copy.hpp"
#include "ggml_moe_backend.hpp"
#include "graph_health.hpp"
#include "graph_route_survey.hpp"
#include "layer_plan.hpp"
#include "live_telemetry.hpp"
#include "moe_ingraph.hpp"
#include "moe_routed_config.hpp"
#include "offload_expert_runtime.hpp"
#include "op_profile.hpp"
#include "phase_expert_swap.hpp"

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
#endif

namespace {
using zeromoe::graphsettings::Family;
const zeromoe::graphsettings::ResolvedSettings &settings() {
  return zeromoe::graphsettings::settings_for(Family::NemoChonk);
}
}  // namespace

int nemochonk_prefill_batch(const StreamingEngine &engine) {
  return int(zeromoe::graphsettings::prefill_chunk_value(
      settings().tun.prefill_chunk, engine.prefill_batch_tokens, nemochonk_default_prefill_batch));
}

#if defined(ZEROMOE_USE_GGML_CUDA)
namespace {
using namespace zeromoe::graph;
constexpr size_t kMetaBytes = 4ull << 20;
constexpr size_t kGraphContextBytes = 48ull << 20;
constexpr int kGraphNodes = 32768;
constexpr double kGiB = 1073741824.0;
constexpr const char *kTag = "[NEMOCHONK-GRAPH]";

int kv_capacity_for(int max_t) { return ((max_t + 255) / 256) * 256; }

// VRAM kept free of hot experts for the two graphs' compute buffers: the prefill graph's largest
// activations are the routed hot branch [ff, topk, batch] and the recurrent convolution's
// [channels, batch] inputs.
size_t workspace_reserve(const ArchitectureConfig &c, const NemoChonkSpec &s, int batch,
                         bool op_offload, size_t layer_expert_bytes) {
  const size_t routed = size_t(4) * c.moe_inter * c.topk * batch * sizeof(float);
  const size_t recurrent = size_t(6) * s.conv_channels() * batch * sizeof(float);
  // An op-offloaded prefill holds full-size copies of one layer's cold expert tensors.
  return (768ull << 20) + routed + recurrent + (op_offload ? layer_expert_bytes : 0);
}

// The experts of each layer that one GPU holds, in contiguous tensors read directly from the model
// file.
struct HotSet {
  struct Layer {
    std::vector<int> experts;  // slot -> expert
    std::vector<int32_t> slot_by_expert;
    ggml_tensor *up = nullptr, *down = nullptr;
  };
  ggml_backend_t backend = nullptr;  // borrowed
  int device = -1;
  ggml_context *ctx = nullptr;
  ggml_backend_buffer_t buffer = nullptr;
  std::vector<Layer> layers;
  size_t experts = 0, bytes = 0;
  bool has(int l, int e) const {
    return size_t(l) < layers.size() && !layers[size_t(l)].slot_by_expert.empty() &&
           layers[size_t(l)].slot_by_expert[size_t(e)] >= 0;
  }
  void release() {
    if (backend) ggml_backend_synchronize(backend);
    zeromoe::live::release(buffer);
    if (buffer) ggml_backend_buffer_free(buffer);
    if (ctx) ggml_free(ctx);
    buffer = nullptr;
    ctx = nullptr;
    layers.clear();
    experts = bytes = 0;
  }
};

// The state that a step overwrites: per recurrent layer, conv F32 [conv-1, channels] and delta F32
// [state, state, groups]. Instances have the same layout, so one copy of the whole buffer replaces
// one by another.
struct RecurrentState {
  ggml_context *ctx = nullptr;
  ggml_backend_buffer_t buffer = nullptr;
  std::vector<ggml_tensor *> conv, delta;
  bool create(ggml_backend_t backend, const NemoChonkSpec &s) {
    ctx = ggml_init({kMetaBytes, nullptr, true});
    if (!ctx) return false;
    conv.assign(s.recurrent.size(), nullptr);
    delta = conv;
    for (size_t l = 0; l < conv.size(); ++l) {
      if (!s.recurrent[l]) continue;
      conv[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.conv - 1, s.conv_channels());
      delta[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.state, s.state, s.groups);
    }
    buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buffer) ggml_backend_buffer_clear(buffer, 0);
    return buffer != nullptr;
  }
  size_t bytes() const { return ggml_backend_buffer_get_size(buffer); }
  void release() {
    zeromoe::live::release(buffer);
    if (buffer) ggml_backend_buffer_free(buffer);
    if (ctx) ggml_free(ctx);
    buffer = nullptr;
    ctx = nullptr;
  }
};

struct ModelState {
  StreamingEngine *engine = nullptr;
  NemoChonkSpec spec;
  ggml_backend_t cuda = nullptr, gpu1 = nullptr;  // borrowed
  ggml_context *ctx = nullptr, *state_ctx = nullptr;
  ggml_backend_buffer_t weights_buffer = nullptr, state_buffer = nullptr;
  std::unordered_map<std::string, ggml_tensor *> weights;
  std::vector<ggml_tensor *> k, v, index_k;  // MQA layers: F16 [dim, capacity]
  RecurrentState live;                       // after the last position
  std::vector<RecurrentState>
      after;  // speculative decoding: after token i of a window, except its last token
  std::unique_ptr<MtpGraphRuntime>
      draft;      // the MTP draft layer; lent to the speculation driver during a request
  HotSet hot[2];  // core GPU, second GPU
  OffloadExpertRuntime offload;
  GpuAssistConfig assist;
  PhaseExpertCache
      phase_cache;  // more hot experts in the VRAM that op-offloaded prefill leaves to decode
  bool phase_unavailable =
      false;             // the extension could not be filled; try again after the next long prompt
  PhaseExpertSwap swap;  // replaces extension experts by the ones decode routes to
  bool balanced_assist = false;  // split cold experts by per-expert cost instead of by slot count
  OpProfile profile;
  int capacity = 0;
  int last_position = -1;
  size_t host_reserved = 0;
  ~ModelState() {
    if (cuda) ggml_backend_synchronize(cuda);
    draft.reset();  // may use the trunk's output head
    for (auto &h : hot) h.release();
    for (auto &r : after) r.release();
    live.release();
    zeromoe::live::release(state_buffer);
    zeromoe::live::release(weights_buffer);
    if (state_buffer) ggml_backend_buffer_free(state_buffer);
    if (weights_buffer) ggml_backend_buffer_free(weights_buffer);
    if (state_ctx) ggml_free(state_ctx);
    if (ctx) ggml_free(ctx);
    MemoryGuard::release_host_bytes(host_reserved);
  }
};

struct NemoGraph : GraphCore {
  int active_kv = 0;
  ggml_tensor *kv_rows = nullptr;             // I64 [S]: cache row of each token
  ggml_tensor *out_ids = nullptr;             // I32: the rows whose logits are computed
  ggml_tensor *prediction = nullptr;          // argmax of the logits, decode only
  zeromoe::ggmlcopy::ExpertCopy expert_copy;  // selective host->GPU copies for op-offloaded prefill
  bool op_offload = false;
  ~NemoGraph() {
    if (sched) {
      ggml_backend_sched_synchronize(sched);
      zeromoe::live::release(sched);
      ggml_backend_sched_free(sched);
      sched = nullptr;
    }
    early_ready.clear();  // lanes reference the offload store and their own CPU pools
    if (cpu) ggml_backend_free(cpu);
    release_core();
  }
};

std::unique_ptr<ModelState> model;
std::unique_ptr<NemoGraph> decode, window, prefill;  // one token, 2-4 tokens, prompt batches
constexpr size_t kWindowGraphBytes = 320ull
                                     << 20;  // workspace and lane buffers of the window graph
constexpr size_t kShortPromptBytes = 256ull
                                     << 20;  // workspace (0.13 GiB at 250 tokens) and scratch of a
                                             // prompt without op offload; 192 MiB failed

void report_finding(const std::string &f) {
  zeromoe::graphsettings::report_preflight("nemochonk", Family::NemoChonk, f);
}

// Up to four tokens run as one decode step (CPU lane, GPU assist, phase cache): the pass that
// verifies speculative drafts.
bool decode_step(int tokens) { return tokens <= 4; }
std::unique_ptr<NemoGraph> &graph_for(int tokens) {
  return tokens == 1 ? decode : decode_step(tokens) ? window : prefill;
}

bool is_expert(const std::string &name) { return name.find("_exps.") != std::string::npos; }

ggml_tensor *weight(const std::string &name) {
  const auto it = model->weights.find(name);
  if (it == model->weights.end()) throw std::runtime_error("missing graph weight: " + name);
  return it->second;
}

const GGUFTensor &expert_meta(const StreamingEngine &e, int l, const char *stem) {
  return e.model_file.tensors.at("blk." + std::to_string(l) + "." + stem);
}

size_t expert_bytes(const StreamingEngine &e, int l) {
  const size_t n = size_t(e.model_file.architecture_config.n_experts);
  return (expert_meta(e, l, "ffn_up_exps.weight").size_bytes +
          expert_meta(e, l, "ffn_down_exps.weight").size_bytes) /
         n;
}

size_t free_vram(int device) {
  int original = 0;
  size_t available = 0, total = 0;
  if (cudaGetDevice(&original) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return 0;
  const cudaError_t status = cudaMemGetInfo(&available, &total);
  cudaSetDevice(original);
  return status == cudaSuccess ? available : 0;
}

bool wants_op_offload(int tokens) {
  const auto &tun = settings().tun;
  return tokens > 1 &&
         (tun.prefill_op_offload.value >= 0 ? tun.prefill_op_offload.value != 0
                                            : tokens >= tun.prefill_offload_min_tokens.value);
}

// Fills `set` with the hottest experts of `ranked` that no other set holds, up to `budget` bytes,
// and uploads them.
void create_hot_set(StreamingEngine &engine, ModelState &m, HotSet &set, ggml_backend_t backend,
                    int device, size_t budget,
                    const std::vector<zeromoe::offload::ExpertKey> &ranked, const HotSet *other) {
  const auto &c = engine.model_file.architecture_config;
  set.backend = backend;
  set.device = device;
  set.layers.assign(size_t(c.n_layers), {});
  size_t used = 0;
  for (const auto &key : ranked) {
    if (!m.spec.moe(key.layer) || (other && other->has(key.layer, key.expert))) continue;
    const size_t bytes = expert_bytes(engine, key.layer);
    if (used + bytes > budget) break;
    used += bytes;
    set.layers[size_t(key.layer)].experts.push_back(key.expert);
  }
  if (!used) return;
  set.ctx = ggml_init({kMetaBytes, nullptr, true});
  if (!set.ctx) throw std::runtime_error("hot expert metadata allocation failed");
  for (int l = 0; l < c.n_layers; ++l) {
    auto &hot = set.layers[size_t(l)];
    if (hot.experts.empty()) continue;
    std::sort(hot.experts.begin(), hot.experts.end());  // file order
    hot.slot_by_expert.assign(size_t(c.n_experts), -1);
    for (size_t i = 0; i < hot.experts.size(); ++i)
      hot.slot_by_expert[size_t(hot.experts[i])] = int32_t(i);
    auto make = [&](const char *stem) {
      const auto &meta = expert_meta(engine, l, stem);
      ggml_tensor *t =
          new_tensor(set.ctx, static_cast<ggml_type>(meta.type),
                     {int64_t(meta.shape[0]), int64_t(meta.shape[1]), int64_t(hot.experts.size())});
      if (!t || t->nb[2] * size_t(c.n_experts) != meta.size_bytes)
        throw std::runtime_error("invalid expert plane size");
      ggml_set_name(
          t, ("blk." + std::to_string(l) + "." + stem + ".hot" + std::to_string(device)).c_str());
      return t;
    };
    hot.up = make("ffn_up_exps.weight");
    hot.down = make("ffn_down_exps.weight");
  }
  set.buffer = ggml_backend_alloc_ctx_tensors(set.ctx, backend);
  if (!set.buffer)
    throw std::runtime_error("hot expert allocation failed on GPU " + std::to_string(device));
  ggml_backend_buffer_set_usage(set.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  auto *live = zeromoe::live::channel();
  DirectWeightLoader loader(engine.model_file.shard_paths);
  for (int l = 0; l < c.n_layers; ++l) {
    auto &hot = set.layers[size_t(l)];
    for (const auto &[tensor, stem] :
         {std::pair{hot.up, "ffn_up_exps.weight"}, {hot.down, "ffn_down_exps.weight"}}) {
      if (!tensor) continue;
      const auto &meta = expert_meta(engine, l, stem);
      for (size_t i = 0; i < hot.experts.size(); ++i)
        loader.add(tensor, i * tensor->nb[2], meta.shard_idx,
                   meta.offset + size_t(hot.experts[i]) * tensor->nb[2], tensor->nb[2]);
    }
    if (live)
      for (int e : hot.experts)
        live->graph_slot(device, l, e, e, zeromoe::live::SlotState::Ready, zeromoe::live::kPinned);
    set.experts += hot.experts.size();
  }
  loader.run();
  set.bytes = used;
}

void create_offload(StreamingEngine &engine, ModelState &m) {
  const auto &c = engine.model_file.architecture_config;
  const auto &tun = settings().tun;
  OffloadProfile prof;
  prof.first_layer = c.first_dense;
  prof.log_tag = "[NEMOCHONK-OFFLOAD]";
  prof.model_shards = engine.model_file.shard_paths;
  prof.gateless_experts = true;
  prof.layer_has_experts = [&m](int l) { return m.spec.moe(l); };
  prof.ddr_gib = tun.offload_ddr_gib.value >= 0 ? tun.offload_ddr_gib.value : auto_ddr_gib();
  prof.pinned_fraction = double(tun.offload_pinned_pct.value) / 100.0;
  prof.byte_capacity = true;
  prof.async_loads = true;
  prof.direct_seed = true;
  prof.seed_unranked = true;
  const int assist_slots = int(tun.gpu_assist_slots.value);
  if (assist_slots > 0 ||
      tun.offload_pin.value) {  // page-locked slots: GPU assist and op-offloaded prefill copies
    prof.pin_for_dma = true;
    prof.pin_fn = [](void *ptr, size_t bytes) {
      if (cudaHostRegister(ptr, bytes, cudaHostRegisterPortable) == cudaSuccess) return true;
      cudaGetLastError();
      return false;
    };
    prof.unpin_fn = [](void *ptr) { cudaHostUnregister(ptr); };
  }
  SeedExclusions excl;
  excl.resident.assign(size_t(c.n_layers), {});
  for (int l = 0; l < c.n_layers; ++l) {
    if (!m.spec.moe(l)) continue;
    excl.resident[size_t(l)].assign(size_t(c.n_experts), 0);
    for (int e = 0; e < c.n_experts; ++e)
      if (m.hot[0].has(l, e) || m.hot[1].has(l, e)) {
        excl.resident[size_t(l)][size_t(e)] = 1;
        ++excl.excluded;
      }
  }
  std::string err;
  if (!m.offload.create(engine, prof, tun.offload_usage_file.value, &excl, &err))
    throw std::runtime_error("offload tier: " + err);
  ExpertCoverage total;
  for (int l = 0; l < c.n_layers; ++l) {
    if (!m.spec.moe(l)) continue;
    const auto one = measure_expert_coverage(
        l, 1, c.n_experts,
        [&](int layer, int e) { return m.hot[0].has(layer, e) || m.hot[1].has(layer, e); },
        [&](int layer, int e) { return m.offload.store().residency().ready({layer, e}); });
    total.total += one.total;
    total.vram += one.vram;
    total.ddr += one.ddr;
    total.duplicated += one.duplicated;
    total.covered += one.covered;
  }
  LOG_INFO("[MOE-COVERAGE] nemochonk %s; DDR capacity=%zu\n", coverage_summary(total).c_str(),
           m.offload.store().capacity());
  report_finding(coverage_finding(total));
  if (const std::string &costs = tun.assist_cost_us.value; !costs.empty()) {
    double us[3] = {0, 0, 0};
    m.balanced_assist = true;
    if (costs != "learn") {
      if (std::sscanf(costs.c_str(), "%lf,%lf,%lf", &us[0], &us[1], &us[2]) != 3 || us[0] <= 0 ||
          us[1] <= 0 || us[2] <= 0)
        throw std::runtime_error("graph_assist_cost_us needs three positive numbers or \"learn\"");
      EarlyReadyLane::balance_set_fixed(us[0], us[1], us[2]);
    }
  }
  m.assist.slots = assist_slots;
  m.assist.device = engine.gpu->get_core_device();
  m.assist.layer_ok = [&m](int l) { return m.spec.moe(l); };
  if (m.gpu1) {
    m.assist.device2 = m.hot[1].device;
    m.assist.slots2 = int(tun.gpu_assist2_slots.value);
  }
}

// The MTP draft layer and the state copies that let a verified window keep only its accepted
// tokens.
void create_draft(StreamingEngine &engine, ModelState &m, int device) {
  int devices = 0;
  cudaGetDeviceCount(&devices);
  nemochonk_mtp::Options options;
  // By default on the second GPU, whose VRAM is worth less: it only holds the experts that rank
  // below the core GPU's.
  options.device = engine.mtp_draft_device >= 0 ? engine.mtp_draft_device
                   : devices > 1                ? (device == 0 ? 1 : 0)
                                                : device;
  options.capacity = m.capacity;
  options.cpu_experts = engine.draft_cpu_experts;
  options.cpu_threads = engine.omp_max_threads;
  if (options.device == device) options.trunk_head = m.weights.at("output.weight");
  std::string error;
  m.draft = nemochonk_mtp::create(engine, options, error);
  if (!m.draft) throw std::runtime_error(error);
  constexpr int kMaxDraft = 3;  // decode_step() runs at most four tokens
  const int drafts = std::clamp(engine.mtp_draft_tokens, 1, kMaxDraft);
  if (drafts != engine.mtp_draft_tokens)
    LOG_WARN("%s spec_draft_n_max=%d: using %d\n", kTag, engine.mtp_draft_tokens, drafts);
  m.after.resize(size_t(drafts));
  for (auto &r : m.after) {
    if (!r.create(m.cuda, m.spec))
      throw std::runtime_error("GPU allocation of the draft verification state failed");
    zeromoe::live::claim(r.buffer, device, zeromoe::live::Region::Draft, r.bytes());
  }
}

void create_model(StreamingEngine &engine) {
  const auto &c = engine.model_file.architecture_config;
  auto state = std::make_unique<ModelState>();
  ModelState &m = *state;
  m.engine = &engine;
  std::string reason;
  ArchitectureConfig checked = c;
  if (!configure_nemochonk(engine.model_file, checked, m.spec, reason))
    throw std::runtime_error(reason);
  const auto &s = m.spec;
  const int device = engine.gpu->get_core_device();
  m.capacity = kv_capacity_for(engine.max_t);
  m.cuda = static_cast<ggml_backend_t>(ggml_shared_backend(device));
  if (!m.cuda) throw std::runtime_error("CUDA backend unavailable");
  if (!MemoryGuard::try_reserve_host_bytes(4 * kMetaBytes))
    throw std::runtime_error("host metadata budget exhausted");
  m.host_reserved = 4 * kMetaBytes;
  m.ctx = ggml_init({kMetaBytes, nullptr, true});
  m.state_ctx = ggml_init({kMetaBytes, nullptr, true});
  if (!m.ctx || !m.state_ctx || !engine.model_file.enable_mmap())
    throw std::runtime_error("cannot initialize weight metadata or map the GGUF");
  for (const auto &[name, meta] : engine.model_file.tensors) {
    if (name == "token_embd.weight" || is_expert(name))
      continue;  // host embedding lookup; experts are placed below
    ggml_tensor *t = new_tensor(m.ctx, static_cast<ggml_type>(meta.type),
                                std::vector<int64_t>(meta.shape.begin(), meta.shape.end()));
    if (!t || ggml_nbytes(t) != meta.size_bytes)
      throw std::runtime_error("invalid graph weight size: " + name);
    ggml_set_name(t, name.c_str());
    m.weights.emplace(name, t);
  }
  m.weights_buffer = ggml_backend_alloc_ctx_tensors(m.ctx, m.cuda);
  if (!m.weights_buffer) throw std::runtime_error("GPU weight allocation failed");
  ggml_backend_buffer_set_usage(m.weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  DirectWeightLoader loader(engine.model_file.shard_paths);
  for (const auto &[name, t] : m.weights) {
    const auto &meta = engine.model_file.tensors.at(name);
    loader.add(t, 0, meta.shard_idx, meta.offset, ggml_nbytes(t));
  }
  loader.run();
  std::vector<ggml_tensor *> none(size_t(c.n_layers), nullptr);
  m.k = m.v = m.index_k = none;
  for (int l = 0; l < c.n_layers; ++l) {
    if (!s.recurrent[size_t(l)]) {
      m.k[l] = ggml_new_tensor_2d(m.state_ctx, GGML_TYPE_F16, c.head_dim, m.capacity);
      m.v[l] = ggml_new_tensor_2d(m.state_ctx, GGML_TYPE_F16, c.head_dim, m.capacity);
      m.index_k[l] = ggml_new_tensor_2d(m.state_ctx, GGML_TYPE_F16, s.indexer_dim, m.capacity);
    }
  }
  m.state_buffer = ggml_backend_alloc_ctx_tensors(m.state_ctx, m.cuda);
  if (!m.state_buffer || !m.live.create(m.cuda, s))
    throw std::runtime_error("GPU KV/recurrent state allocation failed");
  ggml_backend_buffer_clear(m.state_buffer, 0);
  zeromoe::live::claim(m.weights_buffer, device, zeromoe::live::Region::Dense,
                       ggml_backend_buffer_get_size(m.weights_buffer));
  zeromoe::live::claim(m.state_buffer, device, zeromoe::live::Region::Context,
                       ggml_backend_buffer_get_size(m.state_buffer));
  zeromoe::live::claim(m.live.buffer, device, zeromoe::live::Region::Context, m.live.bytes());
  // Before the hot sets: they take the VRAM that is left on each GPU.
  if (engine.mtp_enabled) create_draft(engine, m, device);

  const auto &tun = settings().tun;
  const auto ranked = zeromoe::offload::rank_hottest_first(
      tun.offload_usage_file.value, c.first_dense, c.n_layers - c.first_dense, c.n_experts);
  if (tun.offload_usage_file.value.empty())
    LOG_WARN(
        "%s graph_offload_usage_file is not set: experts are placed in file order, not hottest "
        "first\n",
        kTag);
  else
    report_finding(usage_file_finding(tun.offload_usage_file.value));
  size_t layer_bytes = 0, assist_bytes = 0;
  for (int l = 0; l < c.n_layers; ++l)
    if (s.moe(l))
      layer_bytes = std::max(layer_bytes, expert_bytes(engine, l) * size_t(c.n_experts));
  assist_bytes = layer_bytes / size_t(c.n_experts);
  const int batch = nemochonk_prefill_batch(engine);
  // `gib` < 0 fills the VRAM that the reserve leaves; otherwise it caps the set (0 = no hot experts
  // on this GPU).
  const auto budget = [&](int dev, size_t reserve, double gib) {
    const size_t available = free_vram(dev);
    const size_t room = available > reserve ? available - reserve : 0;
    return gib < 0 ? room : std::min(room, size_t(gib * kGiB));
  };
  create_hot_set(engine, m, m.hot[0], m.cuda, device,
                 budget(device,
                        workspace_reserve(c, s, batch, wants_op_offload(batch), layer_bytes) +
                            assist_bytes * size_t(std::max(0L, tun.gpu_assist_slots.value)),
                        tun.core_hot_gib.value),
                 ranked, nullptr);
  int devices = 0;
  const double second_gib = tun.gpu1_hot_gib.src == zeromoe::graphsettings::Source::Default
                                ? -1.0
                                : tun.gpu1_hot_gib.value;
  if (second_gib != 0.0 && cudaGetDeviceCount(&devices) == cudaSuccess && devices > 1) {
    const int second = device == 0 ? 1 : 0;
    m.gpu1 = static_cast<ggml_backend_t>(ggml_shared_backend(second));
    if (!m.gpu1) throw std::runtime_error("second CUDA backend unavailable");
    create_hot_set(
        engine, m, m.hot[1], m.gpu1, second,
        budget(second,
               (512ull << 20) + size_t(4) * c.moe_inter * c.topk * batch * sizeof(float) +
                   assist_bytes * size_t(std::max(0L, tun.gpu_assist2_slots.value)),
               second_gib),
        ranked, &m.hot[0]);
  }
  LOG_INFO(
      "%s loaded %zu dense weights (%.2f GiB) on GPU %d; KV capacity=%d, KV+state %.2f GiB; hot "
      "experts: GPU %d "
      "%zu (%.2f GiB), GPU %d %zu (%.2f GiB)\n",
      kTag, m.weights.size(), ggml_backend_buffer_get_size(m.weights_buffer) / kGiB, device,
      m.capacity, (ggml_backend_buffer_get_size(m.state_buffer) + m.live.bytes()) / kGiB, device,
      m.hot[0].experts, m.hot[0].bytes / kGiB, m.hot[1].device, m.hot[1].experts,
      m.hot[1].bytes / kGiB);
  create_offload(engine, m);
  GraphRouteSurvey::get().configure(settings().diag.usage_record_file.value, c.n_layers,
                                    c.first_dense, c.n_experts);
  model = std::move(state);
}

// A small constant graph input resident on the GPU (route maps / masks).
ggml_tensor *device_const(NemoGraph &g, ggml_type type, int64_t n_experts, const void *data,
                          size_t bytes, const std::string &name) {
  // a decode step shares one table between its tokens (the lane and the phase cache edit it); a
  // prompt batch has one per token
  ggml_tensor *t = ggml_new_tensor_3d(g.ctx, type, 1, n_experts, g.decode_mode ? 1 : g.S);
  if (!t || ggml_nbytes(t) != bytes) throw std::runtime_error("route map tensor shape mismatch");
  ggml_backend_buffer_t b = ggml_backend_alloc_buffer(g.cuda, bytes);
  if (!b) throw std::runtime_error("route map buffer allocation failed");
  g.host_buffers.push_back(b);
  ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  if (ggml_backend_tensor_alloc(b, t, ggml_backend_buffer_get_base(b)) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("route map tensor placement failed");
  ggml_backend_tensor_set(t, data, 0, bytes);
  ggml_set_name(t, name.c_str());
  return t;
}

// Builds one graph. Tensors created by the methods below run on the core GPU (pin_new); only the
// routed-expert block leaves placement to the shared MoE builder.
struct Builder {
  NemoGraph &g;
  ggml_context *ctx;
  const ArchitectureConfig &c;
  const NemoChonkSpec &s;
  const int64_t S, D;
  ggml_tensor *streams = nullptr;
  ggml_tensor *last_seen = nullptr;  // last context tensor whose backend is decided

  Builder(NemoGraph &graph, const ArchitectureConfig &config)
      : g(graph), ctx(graph.ctx), c(config), s(model->spec), S(graph.S), D(config.hidden) {}

  void expand(ggml_tensor *t) { ggml_build_forward_expand(g.graph, t); }
  void tap(int l, const char *stage, ggml_tensor *t) {
    const size_t taps = g.boundary_taps.size();
    capture_full_graph_boundary(g, l, stage, t);
    // the allocator keeps a view's data only if the tensor that owns it is an output
    if (g.boundary_taps.size() > taps && t->view_src) t->view_src->flags |= GGML_TENSOR_FLAG_OUTPUT;
  }

  // Assigns every compute node created since the last call to the core GPU.
  void pin_new() {
    for (ggml_tensor *t = last_seen ? ggml_get_next_tensor(ctx, last_seen)
                                    : ggml_get_first_tensor(ctx);
         t; t = ggml_get_next_tensor(ctx, t)) {
      last_seen = t;
      if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
          t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)
        continue;
      if (!ggml_backend_supports_op(g.cuda, t))
        throw std::runtime_error(std::string("CUDA does not support graph op: ") +
                                 ggml_op_name(t->op));
      ggml_backend_sched_set_tensor_backend(g.sched, t, g.cuda);
    }
  }
  // Leaves the tensors created since the last pin_new() to the scheduler and the MoE builder.
  void skip_new() {
    for (ggml_tensor *t = last_seen; t; t = ggml_get_next_tensor(ctx, t)) last_seen = t;
  }

  ggml_tensor *rms_norm(ggml_tensor *x, const std::string &name) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, c.eps), weight(name));
  }
  ggml_tensor *layer_norm(ggml_tensor *x, const std::string &name) {
    x = ggml_mul(ctx, ggml_norm(ctx, x, s.norm_eps), weight(name + ".weight"));
    return ggml_add(ctx, x, weight(name + ".bias"));
  }
  ggml_tensor *read(const std::string &w, const std::string &norm) {
    ggml_tensor *sum = ggml_mul_mat(ctx, weight(w), streams);
    return rms_norm(ggml_reshape_2d(ctx, sum, D, S), norm);
  }
  void write(const std::string &mix, const std::string &w, ggml_tensor *update) {
    ggml_tensor *gain = ggml_reshape_2d(ctx, weight(w), 1, s.streams);
    ggml_tensor *u = ggml_reshape_2d(ctx, update, 1, D * S);
    ggml_tensor *mixed = ggml_mul_mat(ctx, weight(mix), streams);
    streams = ggml_add(ctx, mixed, ggml_mul_mat(ctx, gain, u));
  }
  ggml_tensor *ffn(ggml_tensor *x, const std::string &up, const std::string &down) {
    x = moe_routed::relu_clamp_sqr(ctx, ggml_mul_mat(ctx, weight(up), x), s.relu_clamp);
    return ggml_mul_mat(ctx, weight(down), x);
  }
  ggml_tensor *l2_norm(ggml_tensor *x, float eps) {
    const float n = float(x->ne[0]);
    return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps / n), 1.0f / std::sqrt(n));
  }

  ggml_tensor *indexer_mask(ggml_tensor *x, int l) {
    const std::string p = "blk." + std::to_string(l) + ".indexer.";
    const int64_t dim = s.indexer_dim, heads = s.indexer_heads;
    ggml_tensor *k = layer_norm(ggml_mul_mat(ctx, weight(p + "attn_k.weight"), x), p + "k_norm");
    expand(ggml_set_rows(ctx, model->index_k[l], k, g.kv_rows));
    if (g.active_kv <= s.indexer_top_k) return g.attn_mask;  // every cell would be selected
    ggml_tensor *cache = model->index_k[l];
    ggml_tensor *keys = ggml_view_4d(ctx, cache, dim, 1, g.active_kv, 1, cache->nb[1], cache->nb[1],
                                     cache->nb[1] * g.active_kv, 0);
    ggml_tensor *q = ggml_mul_mat(ctx, weight(p + "attn_q_b.weight"), layer_norm(x, p + "q_norm"));
    q = ggml_reshape_4d(ctx, q, dim, heads, S, 1);
    ggml_tensor *w = ggml_scale(ctx, ggml_mul_mat(ctx, weight(p + "proj.weight"), x),
                                1.0f / std::sqrt(float(dim * heads)));
    w = ggml_reshape_4d(ctx, w, heads, S, 1, 1);
    ggml_tensor *scores = nullptr;
    // The CUDA kernel exists for 4, 16, 32 and 64 heads. A score is a sum over heads, so 8 heads
    // are two passes of 4; each pass adds the mask (0 or -inf), which leaves the sum unchanged.
    const int64_t pass = 4;
    for (int64_t h = 0; h < heads; h += pass) {
      ggml_tensor *part = ggml_lightning_indexer(
          ctx, ggml_view_4d(ctx, q, dim, pass, S, 1, q->nb[1], q->nb[2], q->nb[3], h * q->nb[1]),
          keys, ggml_view_4d(ctx, w, pass, S, 1, 1, w->nb[1], w->nb[2], w->nb[3], h * w->nb[0]),
          g.attn_mask);
      scores = scores ? ggml_add(ctx, scores, part) : part;
    }
    ggml_tensor *top = ggml_top_k(ctx, scores, s.indexer_top_k);
    tap(l, "indexer_top_k", top);
    return ggml_top_k_mask(ctx, g.attn_mask,
                           ggml_reshape_4d(ctx, top, top->ne[0], g.attn_mask->ne[1],
                                           g.attn_mask->ne[2], g.attn_mask->ne[3]),
                           nullptr, nullptr, nullptr);
  }

  // Multi-query attention without positional encoding, over the cells the indexer selects.
  ggml_tensor *mqa(ggml_tensor *x, int l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const int64_t hd = c.head_dim, heads = c.n_heads;
    ggml_tensor *q =
        ggml_reshape_3d(ctx, ggml_mul_mat(ctx, weight(p + "attn_q.weight"), x), hd, heads, S);
    ggml_tensor *k =
        ggml_reshape_3d(ctx, ggml_mul_mat(ctx, weight(p + "attn_k.weight"), x), hd, 1, S);
    ggml_tensor *v =
        ggml_reshape_3d(ctx, ggml_mul_mat(ctx, weight(p + "attn_v.weight"), x), hd, 1, S);
    ggml_tensor *mask = indexer_mask(x, l);
    expand(q);
    expand(v);
    expand(k);
    expand(ggml_set_rows(ctx, model->k[l], ggml_reshape_2d(ctx, k, hd, S), g.kv_rows));
    expand(ggml_set_rows(ctx, model->v[l], ggml_reshape_2d(ctx, v, hd, S), g.kv_rows));
    auto cached = [&](ggml_tensor *t) {
      return ggml_permute(ctx,
                          ggml_view_4d(ctx, t, hd, 1, g.active_kv, 1, t->nb[1], t->nb[1],
                                       t->nb[1] * g.active_kv, 0),
                          0, 2, 1, 3);
    };
    ggml_tensor *q4 = ggml_permute(
        ctx, ggml_view_4d(ctx, q, hd, heads, S, 1, q->nb[1], q->nb[2], q->nb[2] * S, 0), 0, 2, 1,
        3);
    ggml_tensor *k4 = cached(model->k[l]);
    ggml_tensor *v4 = cached(model->v[l]);
    ggml_tensor *cur =
        ggml_flash_attn_ext(ctx, q4, k4, v4, mask, 1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
    ggml_prec_set_acc(cur, GGML_PREC_F32);
    cur = ggml_reshape_2d(ctx, cur, hd * heads, S);
    expand(cur);
    return ggml_mul_mat(ctx, weight(p + "attn_output.weight"), cur);
  }

  // Gated delta product: a short convolution over q/k/v, then `householder` delta-net updates per
  // token.
  ggml_tensor *gdp(ggml_tensor *x, int l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const int64_t h = s.groups, d = s.state, v = s.value, r = s.householder,
                  channels = s.conv_channels();
    ggml_tensor *qkv = ggml_concat(ctx, ggml_mul_mat(ctx, weight(p + "attn_q.weight"), x),
                                   ggml_mul_mat(ctx, weight(p + "attn_k.weight"), x), 0);
    qkv = ggml_concat(ctx, qkv, ggml_mul_mat(ctx, weight(p + "attn_v.weight"), x), 0);
    qkv = ggml_reshape_3d(ctx, qkv, channels, S, 1);
    const bool keep_states = decode_step(int(S)) && S > 1 && model->after.size() >= size_t(S - 1);
    ggml_tensor *history = ggml_reshape_3d(ctx, model->live.conv[l], s.conv - 1, channels, 1);
    ggml_tensor *conv = ggml_concat(ctx, history, ggml_transpose(ctx, qkv), 0);
    const auto save_conv =
        [&](int64_t tokens,
            ggml_tensor *to) {  // the convolution inputs that follow `tokens` tokens
          ggml_tensor *tail = ggml_view_3d(ctx, conv, s.conv - 1, channels, 1, conv->nb[1],
                                           conv->nb[2], ggml_row_size(conv->type, tokens));
          expand(ggml_cpy(ctx, tail,
                          ggml_view_2d(ctx, to, (s.conv - 1) * channels, 1, ggml_nbytes(to), 0)));
          return tail;
        };
    ggml_tensor *last = save_conv(S, model->live.conv[l]);
    if (keep_states)
      for (int64_t t = 1; t < S; ++t) save_conv(t, model->after[size_t(t - 1)].conv[l]);
    tap(l, "conv_state", last);
    ggml_tensor *mixed = ggml_silu(ctx, ggml_ssm_conv(ctx, conv, weight(p + "ssm_conv1d.weight")));
    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
      return ggml_view_4d(ctx, mixed, width, h, steps, S, width * mixed->nb[0],
                          width * h * mixed->nb[0], mixed->nb[1], offset * mixed->nb[0]);
    };
    ggml_tensor *q = l2_norm(part(0, d, 1), 1e-6f);
    ggml_tensor *k = l2_norm(part(h * d, d, r), 1e-6f);
    ggml_tensor *value = part(h * d * (1 + r), v, r);
    ggml_tensor *beta = ggml_sigmoid(ctx, ggml_mul_mat(ctx, weight(p + "ssm_beta.weight"), x));
    ggml_tensor *decay =
        ggml_softplus(ctx, ggml_add(ctx, ggml_mul_mat(ctx, weight(p + "ssm_alpha.weight"), x),
                                    weight(p + "ssm_dt.bias")));
    decay = ggml_mul(ctx, decay, weight(p + "ssm_a.weight"));
    if (s.decay_min < 0.0f) decay = ggml_clamp(ctx, decay, s.decay_min, 0.0f);
    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    decay = ggml_pad(ctx, ggml_reshape_3d(ctx, decay, h, 1, S), 0, r - 1, 0, 0);
    value = ggml_pad(ctx, value, d - v, 0, 0, 0);  // the kernel expects a square state
    // One pass over all tokens, or one per token when the state after each token is kept.
    const int64_t per_pass = keep_states ? 1 : S, steps = per_pass * r;
    ggml_tensor *out = nullptr, *next = ggml_reshape_4d(ctx, model->live.delta[l], d, d, h, 1);
    for (int64_t t = 0; t < S; t += per_pass) {
      const auto pass = [&](ggml_tensor *x, int64_t width) {
        x = ggml_reshape_4d(ctx, x, width, h, S * r, 1);
        return per_pass == S ? x
                             : ggml_view_4d(ctx, x, width, h, steps, 1, x->nb[1], x->nb[2],
                                            x->nb[3], t * r * x->nb[2]);
      };
      ggml_tensor *result =
          ggml_gated_delta_net_ext(ctx, pass(q, d), pass(k, d), pass(value, d), pass(decay, 1),
                                   pass(beta, 1), next, nullptr, nullptr, nullptr, nullptr, false);
      const size_t row = ggml_row_size(result->type, d);
      next = ggml_view_4d(ctx, result, d, d, h, 1, row, row * d, row * d * h, row * h * steps);
      ggml_tensor *to = t + per_pass == S ? model->live.delta[l] : model->after[size_t(t)].delta[l];
      ggml_tensor *stored =
          ggml_cpy(ctx, next, ggml_view_2d(ctx, to, d * d * h, 1, ggml_nbytes(to), 0));
      expand(stored);
      // CUDA fuses this copy into the kernel, which then leaves the state part of `result`
      // unwritten: go on from the copy.
      if (t + per_pass < S) next = ggml_reshape_4d(ctx, stored, d, d, h, 1);
      ggml_tensor *part_out =
          ggml_view_3d(ctx, result, v, h, per_pass, row, r * row * h, (r - 1) * row * h);
      part_out = ggml_cont_2d(ctx, part_out, v * h, per_pass);
      out = out ? ggml_concat(ctx, out, part_out, 1) : part_out;
    }
    tap(l, "delta_state", next);
    out = ggml_mul(ctx, out, ggml_silu(ctx, ggml_mul_mat(ctx, weight(p + "attn_gate.weight"), x)));
    out = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, out, v, h, S), c.eps);
    out = ggml_mul(ctx, ggml_reshape_2d(ctx, out, v * h, S), weight(p + "ssm_norm.weight"));
    return ggml_mul_mat(ctx, weight(p + "attn_output.weight"), out);
  }

  // `index` maps expert -> branch-local id; owned experts are the ones the branch computes.
  void branch(MoEBranch &b, int l, const char *tag, const std::vector<int32_t> &index,
              const std::vector<uint8_t> &owned) {
    using zeromoe::quant::takes_mmq;
    const bool mmq =
        takes_mmq(uint32_t(b.weights.up->type)) && takes_mmq(uint32_t(b.weights.down->type));
    const auto map =
        moe_partial::ExpertBranchMap::build(index, g.decode_mode ? 1 : int(S), S == 1, owned,
                                            S > 1 && mmq ? moe_partial::SentinelPolicy::AutoBatched
                                                         : moe_partial::SentinelPolicy::Auto);
    const std::string name = std::string("nemochonk_") + tag + "_" + std::to_string(l);
    b.route_map = device_const(g, GGML_TYPE_I32, c.n_experts, map.route_ids().data(),
                               map.route_ids().size() * sizeof(int32_t), name + "_map");
    b.route_mask = device_const(g, GGML_TYPE_F32, c.n_experts, map.route_mask().data(),
                                map.route_mask().size() * sizeof(float), name + "_mask");
    b.present = true;
  }
  MoEBranch hot_branch(const HotSet &set, int l, const char *tag) {
    MoEBranch b;
    const auto &layer = set.layers.empty() ? HotSet::Layer{} : set.layers[size_t(l)];
    if (layer.experts.empty()) return b;
    b.weights.up = layer.up;
    b.weights.down = layer.down;
    b.weights.relu2_clamp = s.relu_clamp;
    std::vector<uint8_t> owned(size_t(c.n_experts), 0);
    for (int e : layer.experts) owned[size_t(e)] = 1;
    branch(b, l, tag, layer.slot_by_expert, owned);
    return b;
  }

  // x: the normed FFN input (shared expert); routed: the pre-attention shortcut (router and routed
  // experts).
  ggml_tensor *moe(ggml_tensor *x, ggml_tensor *routed, int l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    ggml_tensor *logits = ggml_mul_mat(ctx, weight(p + "ffn_gate_inp.weight"), routed);
    ggml_tensor *latent = ggml_mul_mat(ctx, weight(p + "ffn_latent_down.weight"), routed);
    const moe_routed::RouterSpec router = moe_routed::router_spec(c, int(S));
    ggml_tensor *probs = ggml_sigmoid(ctx, logits);
    ggml_tensor *ids = moe_routed::select_ids(ctx, router, logits,
                                              weight(p + "exp_probs_b.bias"));  // bias on logits
    ggml_tensor *weights = moe_routed::route_weights(ctx, router, probs, ids);
    expand(weights);  // early, so that the CUDA top-k MoE fusion applies
    expand(latent);
    tap(l, "router_probs", probs);
    tap(l, "router_ids", ids);
    tap(l, "router_weights", weights);
    ggml_tensor *shared = ffn(x, p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight");
    pin_new();
    GraphRouteSurvey::get().tap(ctx, g.graph, g.sched, g.cpu, ids, l, S == 1);

    MoEIngraphPlan plan;
    plan.hot = hot_branch(model->hot[0], l, "hot");
    std::vector<uint8_t> in_vram(size_t(c.n_experts), 0), cold(size_t(c.n_experts), 0);
    std::vector<int32_t> identity(size_t(c.n_experts), -1);
    bool any_cold = false;
    for (int e = 0; e < c.n_experts; ++e) {
      in_vram[size_t(e)] = model->hot[0].has(l, e) || model->hot[1].has(l, e);
      cold[size_t(e)] = !in_vram[size_t(e)];
      if (cold[size_t(e)]) {
        identity[size_t(e)] = e;
        any_cold = true;
      }  // the arena is indexed by expert id
    }
    if (any_cold) {
      const auto any_type = [](GGUFType) { return true; };
      plan.cold.weights.up =
          model->offload.plane(*g.engine, ctx, l, "ffn_up_exps.weight", any_type, &g.host_buffers);
      plan.cold.weights.down = model->offload.plane(*g.engine, ctx, l, "ffn_down_exps.weight",
                                                    any_type, &g.host_buffers);
      plan.cold.weights.relu2_clamp = s.relu_clamp;
      if (!plan.cold.weights.valid())
        throw std::runtime_error("cannot map DDR experts of layer " + std::to_string(l));
      branch(plan.cold, l, "cold", identity, cold);
    }
    const bool one = decode_step(int(S));
    plan.spec = moe_block_spec(c);
    plan.spec.d_model = s.latent;
    plan.placement = classify_expert_placement(plan.hot.present, plan.cold.present,
                                               ExpertPlacementClass::StorageBacked,
                                               ExpertPlacementClass::AllVram);
    plan.caps.early_ready = one && settings().tun.early_ready.value != 0 &&
                            ggml_backend_sched_early_cpu_supported &&
                            ggml_backend_sched_early_cpu_supported() == 1;
    plan.caps.gpu_assist = model->assist.slots > 0;
    plan.lane_wanted = plan.cold.present && one && settings().tun.early_ready.value != 0;
    plan.tag = kTag;
    MoEBlockGraph &bg = plan.graph;
    bg.engine = g.engine;
    bg.ctx = ctx;
    bg.graph = g.graph;
    bg.sched = g.sched;
    bg.cuda = g.cuda;
    bg.cpu = g.cpu;
    bg.phase_cache = &model->phase_cache;
    bg.device = g.device;
    bg.decode = one;
    bg.n_tokens = int(S);
    bg.lane_multi_token = one && S > 1;
    bg.name_prefix = "nemochonk";
    bg.pin_prefill_branch_sums = true;
    MoEBlockLayer &bl = plan.layer;
    bl.layer = l;
    bl.input = latent;
    bl.route_ids = ids;
    bl.route_weights = weights;
    MoEBlockHooks &hooks = plan.hooks;
    hooks.adjust_cold_inputs = [&](moe_partial::BranchInputs &in) {
      in.ids = model->offload.miss_node(ctx, l, in.ids, !one, int(S), in_vram);
      return in.ids != nullptr;
    };
    hooks.adopt_lane = [&](std::unique_ptr<EarlyReadyLane> lane) {
      lane->balanced_assist = model->balanced_assist;
      lane->assist_window_ok = S > 1 && layer_experts_take_mmq(*g.engine, l);
      GpuAssistConfig assist = model->assist;
      if (g.engine->mtp_enabled && assist.slots > 0) {
        // Several tokens have several times the cold experts. The one-token and the window graph
        // share the staging ring.
        assist.ring_slots = std::max(assist.slots, int(settings().tun.window_assist_slots.value));
        if (assist.slots2 > 0)
          assist.ring_slots2 =
              std::max(assist.slots2, int(settings().tun.window_assist2_slots.value));
        if (S > 1) {
          assist.slots = assist.ring_slots;
          assist.slots2 = assist.ring_slots2;
        }
      }
      EarlyReadyLane *adopted = model->offload.adopt_lane(l, plan.cold.weights, std::move(lane),
                                                          assist, true, g.early_ready);
      if (adopted) model->swap.bind(model->phase_cache, *adopted, l);
      return adopted;
    };
    // The shared expert does not depend on the routed result: run it while the CPU lane computes.
    hooks.before_marker = [&](EarlyReadyLane &) { expand(shared); };
    const MoEBranch second = hot_branch(model->hot[1], l, "hot1");
    const auto second_gpu = [&](ggml_tensor *sum) -> ggml_tensor * {
      const auto in = moe_partial::make_branch_inputs(ctx, second.route_map, second.route_mask, ids,
                                                      weights, c.topk, int(S));
      ggml_tensor *src =
          ggml_reshape_3d(ctx, plan.adopted ? plan.adopted->gpu_input : latent, s.latent, 1, S);
      ggml_tensor *b = build_routed_branch(plan.spec, bg, bl, src, second.weights, in.ids,
                                           in.weights, model->gpu1);
      if (!b) return nullptr;
      return sum ? ggml_add(ctx, sum, b) : b;
    };
    if (second.present) hooks.extra_branches = second_gpu;
    // The shared block needs a branch on the core GPU or the CPU; a layer may live entirely on the
    // second GPU.
    ggml_tensor *routed_sum = plan.hot.present || plan.cold.present ? build_moe_ingraph(plan).out
                              : second.present                      ? second_gpu(nullptr)
                                                                    : nullptr;
    if (!routed_sum)
      throw std::runtime_error("MoE block construction failed at layer " + std::to_string(l));
    skip_new();
    tap(l, "moe_out", routed_sum);
    ggml_tensor *out = rms_norm(routed_sum, p + "ffn_routed_norm.weight");
    return ggml_add(ctx, shared, ggml_mul_mat(ctx, weight(p + "ffn_latent_up.weight"), out));
  }

  void build() {
    ggml_tensor *flat = ggml_reshape_2d(ctx, g.input, 1, D * S);
    streams = ggml_repeat_4d(ctx, flat, s.streams, D * S, 1, 1);
    for (int l = 0; l < c.n_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      ggml_tensor *cur = read(p + "hc_attn_read.weight", p + "attn_norm.weight");
      ggml_tensor *shortcut =
          s.moe(l) ? read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight") : nullptr;
      expand(cur);
      tap(l, "attn_norm", cur);
      if (shortcut) tap(l, "pre_moe", shortcut);
      cur = s.recurrent[size_t(l)] ? gdp(cur, l) : mqa(cur, l);
      tap(l, "attn_out", cur);
      write(p + "hc_attn_mix.weight", p + "hc_attn_write.weight", cur);
      if (s.ffn[size_t(l)] != NemoChonkFfn::None) {
        cur = read(p + "hc_ffn_read.weight", p + "ffn_norm.weight");
        cur =
            shortcut ? moe(cur, shortcut, l) : ffn(cur, p + "ffn_up.weight", p + "ffn_down.weight");
        tap(l, "ffn_out", cur);
        write(p + "hc_ffn_mix.weight", p + "hc_ffn_write.weight", cur);
      }
      tap(l, "layer_out", streams);
    }
    ggml_tensor *collapsed =
        ggml_reshape_2d(ctx, ggml_mul_mat(ctx, weight("hc_head_read.weight"), streams), D, S);
    ggml_tensor *x = rms_norm(collapsed, "output_norm.weight");
    x = ggml_get_rows(ctx, x, g.out_ids);
    tap(-1, "output_norm", x);
    g.output = collapsed;
    ggml_set_output(g.output);
    g.logits = ggml_mul_mat(ctx, weight("output.weight"), x);
    ggml_set_output(g.logits);
    expand(g.logits);
    if (S == 1) {
      g.prediction = ggml_argmax(ctx, g.logits);
      ggml_set_output(g.prediction);
      expand(g.prediction);
    }
    pin_new();
  }
};

std::unique_ptr<NemoGraph> create_graph(StreamingEngine &engine, int tokens, int active_kv) {
  const auto start = std::chrono::steady_clock::now();
  const auto &c = engine.model_file.architecture_config;
  auto g = std::make_unique<NemoGraph>();
  g->engine = &engine;
  g->S = tokens;
  g->D = c.hidden;
  g->device = engine.gpu->get_core_device();
  g->n_layers = c.n_layers;
  g->cuda = model->cuda;
  g->kv_capacity = model->capacity;
  g->decode_mode = decode_step(tokens);
  g->active_kv = active_kv;
  g->cpu = ggml_backend_cpu_init();
  if (!g->cpu || !MemoryGuard::try_reserve_host_bytes(kGraphContextBytes))
    throw std::runtime_error("graph CPU backend or host budget unavailable");
  g->context_reservation_bytes = kGraphContextBytes;
  ggml_backend_cpu_set_n_threads(g->cpu,
                                 engine.omp_max_threads);  // cold experts run on this backend
  g->ctx = ggml_init({kGraphContextBytes, nullptr, true});
  if (!g->ctx) throw std::runtime_error("graph context allocation failed");
  g->graph = ggml_new_graph_custom(g->ctx, kGraphNodes, false);
  g->op_offload = wants_op_offload(tokens);
  std::vector<ggml_backend_t> backends{g->cuda};
  if (model->gpu1) backends.push_back(model->gpu1);
  backends.push_back(g->cpu);
  g->sched = ggml_backend_sched_new(backends.data(), nullptr, int(backends.size()), kGraphNodes,
                                    false, g->op_offload);
  if (!g->graph || !g->sched) throw std::runtime_error("graph scheduler allocation failed");
  if (g->op_offload && !g->expert_copy.attach(g->sched))
    throw std::runtime_error("op-offloaded prefill needs the selective expert copy");
  auto input = [&](ggml_type type, std::vector<int64_t> shape, const char *name) {
    auto *t = host_input(*g, g->ctx, type, shape, 0, name);
    if (!t) throw std::runtime_error(std::string("graph input allocation failed: ") + name);
    return t;
  };
  g->input = input(GGML_TYPE_F32, {c.hidden, tokens}, "nemochonk_input");
  g->kv_rows = input(GGML_TYPE_I64, {tokens}, "nemochonk_kv_rows");
  g->attn_mask = input(GGML_TYPE_F16, {active_kv, tokens, 1, 1}, "nemochonk_mask");
  // logits: of every token in a decode step (draft verification), of the last one in a prompt batch
  const int rows = decode_step(tokens) ? tokens : 1;
  g->out_ids = input(GGML_TYPE_I32, {rows}, "nemochonk_out_ids");
  for (int i = 0; i < rows; ++i) static_cast<int32_t *>(g->out_ids->data)[i] = tokens - rows + i;
  model->phase_cache.bind(*g);
  Builder(*g, c).build();
  if (!ggml_backend_sched_alloc_graph(g->sched, g->graph))
    throw std::runtime_error("graph scheduler allocation failed");
  const size_t workspace = ggml_backend_sched_get_buffer_size(g->sched, g->cuda);
  zeromoe::live::claim(
      g->sched, g->device,
      tokens == 1 ? zeromoe::live::Region::Graph : zeromoe::live::Region::PrefillGraph, workspace);
  g->ready = true;
  LOG_INFO(
      "%s built S=%d active_kv=%d nodes=%d splits=%d lanes=%zu op_offload=%d workspace: GPU %d "
      "%.3f GiB, GPU1 %.3f GiB, "
      "CPU %.3f GiB; free VRAM now %.2f GiB; build_ms=%.1f\n",
      kTag, tokens, active_kv, ggml_graph_n_nodes(g->graph),
      ggml_backend_sched_get_n_splits(g->sched), g->early_ready.size(), g->op_offload, g->device,
      workspace / kGiB,
      model->gpu1 ? ggml_backend_sched_get_buffer_size(g->sched, model->gpu1) / kGiB : 0.0,
      ggml_backend_sched_get_buffer_size(g->sched, g->cpu) / kGiB, free_vram(g->device) / kGiB,
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  return g;
}

void set_inputs(NemoGraph &g, int position) {
  auto *cells = static_cast<int64_t *>(g.kv_rows->data);
  auto *mask = static_cast<ggml_fp16_t *>(g.attn_mask->data);
  const ggml_fp16_t visible = ggml_fp32_to_fp16(0.0f), hidden = ggml_fp32_to_fp16(-INFINITY);
  for (int t = 0; t < g.S; ++t) {
    cells[t] = position + t;
    auto *row = mask + size_t(t) * g.active_kv;
    std::fill(row, row + position + t + 1, visible);
    std::fill(row + position + t + 1, row + g.active_kv, hidden);
  }
}

PhaseExpertSwap::Lanes no_lanes;
const PhaseExpertSwap::Lanes &lanes_of(const std::unique_ptr<NemoGraph> &g) {
  return g ? g->early_ready : no_lanes;
}

// Periodic decode timing: lane work, waits and store loads per token.
void log_lane_stats(const NemoGraph &g) {
  static int steps = 0;
  static uint64_t baseline = 0;
  if (++steps % 64) return;
  uint64_t calls = 0, split = 0;
  int64_t wait = 0, compute = 0, stall = 0;
  for (const auto &entry : g.early_ready) {
    calls += entry.second->calls;
    split += entry.second->split_runs;
    wait += entry.second->wait_us;
    compute += entry.second->compute_us;
    stall += entry.second->split_stall_us;
  }
  const auto &ct = model->offload.store().counters();
  if (!baseline)
    baseline = ct.loads.load() + 1;
  else
    report_finding(decode_miss_finding(ct.loads.load() + 1, baseline, steps));
  LOG_INFO(
      "[NEMOCHONK-LANE] steps=%d lane calls=%llu split=%llu | totals since graph build: wait=%.1f "
      "compute=%.1f stall=%.1f ms "
      "| store misses=%llu loads=%llu cold_routes=%llu\n",
      steps, (unsigned long long)calls, (unsigned long long)split, wait / 1000.0, compute / 1000.0,
      stall / 1000.0, (unsigned long long)ct.misses.load(), (unsigned long long)ct.loads.load(),
      (unsigned long long)ct.cold_routes.load());
  if (model->swap.active()) {
    const auto &st = model->swap.stats();
    uint64_t routed = 0, cold = 0;
    for (const auto &entry : g.early_ready) {
      routed += entry.second->routed_rows;
      cold += entry.second->cold_rows;
    }
    LOG_INFO(
        "[NEMOCHONK-SWAP] %.1f%% of routed experts outside VRAM since graph build | total "
        "swaps=%llu; uses of extension experts: "
        "%llu, %.1f%% swapped in\n",
        routed ? 100.0 * double(cold) / double(routed) : 0.0, (unsigned long long)st.swaps,
        (unsigned long long)st.uses,
        st.uses ? 100.0 * double(st.uses_swapped) / double(st.uses) : 0.0);
  }
}

bool fail(StreamingEngine &engine, const std::exception &e) {
  engine.qwen4exp_full_graph_failure = std::string("NemoChonk: ") + e.what();
  LOG_ERROR("%s %s\n", kTag, e.what());
  return false;
}
}  // namespace
#endif

GraphMemoryPlan nemochonk_plan_decode_memory(const StreamingEngine &engine) {
  GraphMemoryPlan plan;
#if defined(ZEROMOE_USE_GGML_CUDA)
  const auto &c = engine.model_file.architecture_config;
  ArchitectureConfig checked = c;
  NemoChonkSpec s;
  plan.fit = GraphMemoryFit::Unsupported;
  if (!configure_nemochonk(engine.model_file, checked, s, plan.reason)) return plan;
  size_t bytes = 0;
  for (const auto &[name, tensor] : engine.model_file.tensors) {
    if (name == "token_embd.weight" || is_expert(name)) continue;
    if (engine.model_file.direct_io_active_for(tensor)) {
      plan.reason =
          "the NemoChonk graph uploads weights from the mapped GGUF and requires direct_io=false";
      return plan;
    }
    bytes += size_t(tensor.size_bytes) + 512;
  }
  plan.fit = GraphMemoryFit::Unknown;
  plan.reason.clear();
  if (!engine.gpu || engine.max_t <= 0 || engine.max_t > std::numeric_limits<int>::max() - 255) {
    plan.reason = "CUDA device or valid context capacity is unavailable";
    return plan;
  }
  size_t state = 0;
  for (uint8_t recurrent : s.recurrent)
    state += recurrent
                 ? sizeof(float) * (size_t(s.conv - 1) * s.conv_channels() +
                                    size_t(s.state) * s.state * s.groups)
                 : size_t(2) * kv_capacity_for(engine.max_t) * (2 * c.head_dim + s.indexer_dim);
  size_t layer_bytes = 0;
  for (int l = 0; l < c.n_layers; ++l)
    if (s.moe(l))
      layer_bytes = std::max(layer_bytes, expert_bytes(engine, l) * size_t(c.n_experts));
  const int batch = nemochonk_prefill_batch(engine);
  // Hot experts take whatever is left; the others run from DDR, so they are not part of the
  // requirement.
  plan.required_device_bytes =
      bytes + state + workspace_reserve(c, s, batch, wants_op_offload(batch), layer_bytes);
  plan.available_device_bytes = free_vram(engine.gpu->get_core_device());
  if (!plan.available_device_bytes) {
    plan.reason = "cudaMemGetInfo failed for the NemoChonk device";
    return plan;
  }
  const bool fits = plan.required_device_bytes <= plan.available_device_bytes;
  plan.fit = fits ? GraphMemoryFit::Fits : GraphMemoryFit::Insufficient;
  plan.reason =
      fits ? "dense weights, KV/recurrent state and workspace on the device; routed experts in "
             "VRAM and DDR"
           : "dense weights, KV/recurrent state and workspace exceed available device memory";
#else
  (void)engine;
  plan.fit = GraphMemoryFit::Unsupported;
  plan.reason = "the NemoChonk full graph requires CUDA";
#endif
  return plan;
}

bool nemochonk_graph_prepare(StreamingEngine &engine, int tokens, int position) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  try {
    if (tokens <= 0 || position < 0 || tokens > engine.max_t || position > engine.max_t - tokens)
      throw std::runtime_error("invalid graph request shape");
    if (!model || model->engine != &engine) {
      nemochonk_graph_shutdown();
      create_model(engine);
    }
    auto &graph = graph_for(tokens);
    const int active_kv = nemochonk_active_kv(int64_t(position) + tokens, model->capacity);
    if (!decode_step(tokens))
      window.reset();  // next to both step graphs there is no VRAM left for a prompt batch
    if (const auto phase = phase_cache_options(); phase.bytes) {
      auto &m = *model;
      if (wants_op_offload(tokens)) m.phase_unavailable = false;
      // A short prompt runs next to the cache if its graph still fits; otherwise, like a long one,
      // it takes the cache's VRAM.
      const bool no_room = !decode_step(tokens) && !prefill &&
                           free_vram(engine.gpu->get_core_device()) < kShortPromptBytes;
      if (m.phase_cache.active() && (wants_op_offload(tokens) || no_room)) {
        prefill.reset();  // a short prompt's graph, built while the cache was active, holds it too
        decode.reset();
        window.reset();
        if (!m.phase_cache.release()) throw std::runtime_error("phase cache release failed");
      } else if (decode_step(tokens) && !m.phase_cache.active() && !m.phase_unavailable) {
        prefill.reset();  // return its workspace before the cache takes the free VRAM
        decode.reset();
        window.reset();
        // The configured reserve covers plain decoding; speculative decoding (which owns m.draft
        // while it runs) adds the window graph.
        const size_t reserve = phase.reserve_bytes + (m.after.empty() ? 0 : kWindowGraphBytes);
        m.phase_unavailable = !m.phase_cache.prepare_decode(
            engine, m.offload.store(), m.cuda, engine.gpu->get_core_device(), phase.bytes, reserve,
            settings().tun.offload_usage_file.value, [&](int l, int e) {
              return !m.spec.moe(l) || m.hot[0].has(l, e) || m.hot[1].has(l, e);
            });
        if (engine.qwen4exp_expert_promotion >= 2 && m.assist.slots > 0)
          m.swap.attach(m.phase_cache, engine.model_file.architecture_config.n_layers);
      }
    }
    if (!graph || graph->S != tokens || graph->active_kv != active_kv ||
        graph->placement_generation != model->phase_cache.generation()) {
      graph.reset();
      if (decode_step(tokens))
        prefill.reset();  // its workspace is GiBs of VRAM and decode does not use it
      graph = create_graph(engine, tokens, active_kv);
    }
    return true;
  } catch (const std::exception &e) {
    return fail(engine, e);
  }
#else
  (void)engine;
  (void)tokens;
  (void)position;
  return false;
#endif
}

#if defined(ZEROMOE_USE_GGML_CUDA)
namespace {
// `logits` receives the last `logit_rows` rows.
bool run_graph(StreamingEngine &engine, float *hidden, int tokens, int position, float *logits,
               int vocab, int logit_rows) {
  if (!hidden || !nemochonk_graph_prepare(engine, tokens, position)) return false;
  try {
    // The recurrent state only moves forward: a request continues the last position or starts over.
    if (position == 0) {
      ggml_backend_buffer_clear(model->state_buffer, 0);
      ggml_backend_buffer_clear(model->live.buffer, 0);
    } else if (position != model->last_position + 1) {
      throw std::runtime_error("non-contiguous graph state position");
    }
    model->last_position = -2;  // an aborted run leaves partial state; only a restart may follow it
    auto &g = *graph_for(tokens);
    set_inputs(g, position);
    const size_t row = size_t(g.D) * sizeof(float);
    std::memcpy(g.input->data, hidden, row * tokens);
    for (auto &entry : g.early_ready) {
      entry.second->residency_ready = false;
      entry.second->completed = false;
    }
    g.expert_copy.reset();
    const auto start = std::chrono::steady_clock::now();
    if (tokens == 1 && g.early_ready.empty())
      model->profile.begin(g.sched);  // the lane allows no node callback
    const auto status = ggml_backend_sched_graph_compute(g.sched, g.graph);
    ggml_backend_sched_synchronize(g.sched);
    if (tokens == 1) model->profile.end(g.sched, "[NEMOCHONK-OP-PROFILE]");
    if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("graph execution failed");
    if (!decode_step(tokens)) {
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count();
      const auto &ct = model->offload.store().counters();
      LOG_INFO(
          "[NEMOCHONK-PREFILL] pos=%d S=%d %.1f ms (%.1f tok/s) | store misses=%llu "
          "transient_loads=%llu | expert "
          "copies=%llu (%.2f GiB)\n",
          position, tokens, ms, tokens * 1000.0 / ms, (unsigned long long)ct.misses.load(),
          (unsigned long long)ct.transient_loads.load(),
          (unsigned long long)g.expert_copy.plane_copies, double(g.expert_copy.bytes) / kGiB);
    } else {
      if (tokens > 1)
        LOG_INFO("[NEMOCHONK-WINDOW-TIME] pos=%d tokens=%d total=%.3f ms\n", position, tokens,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                     .count());
      log_lane_stats(g);
      if (!model->swap.after_step(model->phase_cache, g.early_ready,
                                  {&lanes_of(decode), &lanes_of(window)}))
        throw std::runtime_error("expert swap failed");
    }
    if (!g.boundary_taps.empty()) {
      const std::string dir = std::string(std::getenv("ZEROMOE_FULL_GRAPH_PROBE_DIR")) + "/pos-" +
                              std::to_string(position);
      if (!dump_full_graph_boundary_taps(g, dir.c_str()))
        throw std::runtime_error("graph trace dump failed");
    }
    if (logits && g.prediction && engine.full_graph_argmax_target) {
      ggml_backend_tensor_get(g.prediction, engine.full_graph_argmax_target, 0, sizeof(int32_t));
      engine.full_graph_argmax_ready = true;
    } else if (logits) {
      if (vocab != engine.model_file.architecture_config.vocab)
        throw std::runtime_error("logit buffer has wrong vocabulary size");
      const size_t bytes = size_t(vocab) * sizeof(float);
      ggml_backend_tensor_get(g.logits, logits, bytes * size_t(g.logits->ne[1] - logit_rows),
                              bytes * logit_rows);
      engine.qwen4exp_full_graph_logits_ready = true;
    }
    const int first = engine.mtp_enabled
                          ? 0
                          : tokens - 1;  // the draft layer reads the hidden state of every position
    ggml_backend_tensor_get(g.output, reinterpret_cast<char *>(hidden) + row * first, row * first,
                            row * (tokens - first));
    model->last_position = position + tokens - 1;
    engine.full_graph_output_ready = true;
    return true;
  } catch (const std::exception &e) {
    return fail(engine, e);
  }
}
}  // namespace

int nemochonk_window_tokens() { return model ? int(model->after.size()) + 1 : 0; }

bool nemochonk_window_run(StreamingEngine &engine, float *hidden, int position, float *logits) {
  const int tokens = nemochonk_window_tokens();
  return tokens > 1 && run_graph(engine, hidden, tokens, position, logits,
                                 engine.model_file.architecture_config.vocab, tokens);
}

bool nemochonk_window_commit(int position, int keep) {
  const int tokens = nemochonk_window_tokens();
  if (keep < 1 || keep > tokens || model->last_position != position + tokens - 1) return false;
  if (keep == tokens) return true;
  // KV rows are written by position and hidden by the mask, so only the recurrent state goes back.
  auto &m = *model;
  const auto &from = m.after[size_t(keep - 1)];
  if (cudaMemcpyAsync(ggml_backend_buffer_get_base(m.live.buffer),
                      ggml_backend_buffer_get_base(from.buffer), m.live.bytes(),
                      cudaMemcpyDeviceToDevice) != cudaSuccess ||
      cudaStreamSynchronize(nullptr) != cudaSuccess)
    return false;
  m.last_position = position + keep - 1;
  return true;
}

std::unique_ptr<zeromoe::graph::MtpGraphRuntime> &nemochonk_draft() {
  static std::unique_ptr<MtpGraphRuntime> none;
  return model ? model->draft : none;
}
#endif

bool nemochonk_graph_run(StreamingEngine &engine, float *hidden, int tokens, int position,
                         float *logits, int vocab) {
#if defined(ZEROMOE_USE_GGML_CUDA)
  return run_graph(engine, hidden, tokens, position, logits, vocab, 1);
#else
  (void)engine;
  (void)hidden;
  (void)tokens;
  (void)position;
  (void)logits;
  (void)vocab;
  return false;
#endif
}

void nemochonk_graph_shutdown() {
#if defined(ZEROMOE_USE_GGML_CUDA)
  GraphRouteSurvey::get().flush();
  decode.reset();
  window.reset();
  prefill.reset();
  GraphRouteSurvey::get().release_sites();
  if (model) model->offload.store().report("shutdown");
  model.reset();
#endif
}
