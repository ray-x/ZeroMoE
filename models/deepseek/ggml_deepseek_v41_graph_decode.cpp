// Persistent DeepSeek-V4.1 decode graph. MoE weights belong exclusively to
// RAMSafetyManager/GpuTopology: the graph has NO expert source/weight arena.
// Host graph nodes call the existing cache-aware MoE dispatcher, which binds
// live DDR/VRAM slots and holds them through compute. Both GGUF layouts work.
#include "ggml_deepseek_v41_graph.hpp"
#include "graph_config.hpp"
#include "graph_settings_global.hpp"
#include "dsv41_attention.hpp"
#include "dsv41_kv_graph.hpp"
#include "dsv4_compressed_attention.hpp"
#include "glm5next_graph_internal.hpp"
#include "cache_backed_moe.hpp"
#include "ram_manager.hpp"
#include "async_prefetcher.hpp"
#include "scratch_buffers.hpp"
#include "dsv41_trace.hpp"
#include "dsv41_rope.hpp"
#include "layer_plan.hpp"
#include "dense_dispatch.hpp"
#include "moe_router.hpp"
#include "dsv41_engram.hpp"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <map>
#include <stdexcept>

#if defined(ZEROMOE_USE_GGML_CUDA)
namespace {
using namespace glm5next_graph;
constexpr int kDecodeNodes = 32768;
enum DecodeTimer : size_t {
  kAttentionHost,
  kNativeQkv,
  kCacheMoe,
  kHcAndEngram,
  kRouterPilot,
  kLogitsHead,
  kDecodeTimerCount,
};

struct DecodeGraph;
// Offsets (floats) of the graph-computed per-token projections in the
// context node's fourth source; -1 when the host projects it.
struct DecodeSite {
  DecodeGraph *owner;
  int layer;
  int pre_comp_kv = -1, pre_comp_gate = -1, pre_iq = -1, pre_iw = -1;
};
struct DecodeHcSite { DecodeGraph *owner; int layer; int sub_block; };
struct DecodeGraph : FullGraph {
  // GPU hyper-connections: previous FFN pre-gate fed to the first attention
  // collapse (host input), written back to the engine after each token.
  ggml_tensor *hc_carry_in = nullptr;
  RAMSafetyManager *ram = nullptr;
  LockFreePrefetcher *prefetch = nullptr;
  LayerScratch *scratch = nullptr;
  int pos = 0;
  int token = 0;
  bool cache_moe_graph = false;
  std::vector<DecodeSite> sites;
  std::vector<DecodeHcSite> hc_sites;
  std::vector<float> hc_hidden_scratch;
  std::vector<float> logits_normed;
  struct Trace { int layer; const char *label; ggml_tensor *value; };
  std::vector<Trace> traces;
  std::unordered_map<std::string, ggml_tensor *> weights;
  uint64_t runs = 0;
  double warm_compute_ms = 0;
  double first_compute_ms = 0;
  std::array<double, kDecodeTimerCount> node_ms_total{};
  std::array<double, kDecodeTimerCount> warm_node_ms_total{};
  std::array<double, kDecodeTimerCount> first_node_ms{};
  std::vector<std::array<double, 3>> layer_attention_ms;
  std::vector<std::array<double, 3>> layer_moe_ms;
  struct PendingPrefetchSource {
    MoEExpertBlock *block = nullptr;
    cudaEvent_t upload_event = nullptr;
    int gpu_id = -1;
  };
  // RAM source slots remain pinned until their speculative H2D event completes.
  // The target layer has a per-layer dynamic VRAM reserve, so its real route can
  // consume the prefetched slot or evict it after the copy finishes.
  std::vector<PendingPrefetchSource> pending_prefetch_sources;
  struct PrefetchPrediction {
    int source_layer = -1;
    int target_layer = -1;
    ggml_tensor *value = nullptr;
  };
  std::vector<PrefetchPrediction> prefetch_preds;
  uint64_t prefetch_candidates = 0;
  uint64_t prefetch_disk_hints = 0;
  uint64_t prefetch_ram_only = 0;
  uint64_t prefetch_vram_requests = 0;
  uint64_t prefetch_vram_bytes = 0;
  uint64_t prefetch_vram_ready = 0;
  uint64_t prefetch_vram_failures = 0;
  // DSpark feature taps: HC-mean of the residual stream entering each draft target layer.
  struct DsparkTap { int layer; ggml_tensor *value; };
  std::vector<DsparkTap> dspark_taps;
  PerfCounters::Snapshot perf_at_first_run{};
  // Layers [layer_lo, layer_hi) this graph runs (the whole model by default). A range that does not end at the
  // last layer exports its streams and carry instead of building the collapse and the vocabulary head.
  int layer_lo = 0;
  int layer_hi = 0;
  // Raw-SWA layers on the device: one F16 window K cache per layer in a
  // graph-owned CUDA buffer, plus the per-token host inputs (position, ring
  // slot, window mask). The engine's F32 host window (KVc) stays the source
  // of truth across prefill: it is uploaded when decode resumes at a new
  // position and receives each decoded row back after compute.
  std::unordered_map<int, ggml_tensor *> raw_k;
  std::unordered_map<int, ggml_tensor *> raw_ref_k;
  ggml_context *raw_ctx = nullptr;
  ggml_backend_buffer_t raw_buffer = nullptr;
  ggml_tensor *raw_pos = nullptr, *raw_slot = nullptr, *raw_mask = nullptr;
  ggml_tensor *raw_ref_slots = nullptr;
  int raw_ref_rows = 0;
  int raw_window = 0;
  int raw_last_pos = -2;
  std::vector<ggml_fp16_t> raw_stage;
  // Compressed layers on the device. A compressed-KV source layer (owns_kv)
  // keeps its compressed keys (F16), indexer keys (F32) and, for ratio > 1,
  // the pending compressor rows on the device; row `cap` of each cache is a
  // scratch row that incomplete blocks write to, so the graph never changes
  // shape. Every compressed layer attends over one F16 buffer holding its
  // window ring (rows [0, W)) followed by the gathered top-k keys.
  struct CompSource {
    int layer = -1, ratio = 0, cap = 0;
    ggml_tensor *keys = nullptr, *ikeys = nullptr;
    ggml_tensor *pend_kv = nullptr, *pend_score = nullptr;
    ggml_tensor *keys_cur = nullptr, *ikeys_cur = nullptr;  // after this token's commit
    ggml_tensor *commit_row = nullptr, *pend_slot = nullptr, *commit_pos = nullptr,
                *vis_mask = nullptr;
    ggml_tensor *pair_idx = nullptr;  // verify graphs, ratio > 1: I32 [ratio * S]
    int wb_key = -1, wb_ikey = -1, wb_pkv = -1, wb_psc = -1;  // write-back rows
    // Mirrored source (engine.dsv41_mirror_kv_source, outside this range): the rows it committed for this pass's
    // tokens arrive from the previous range; they enter the cache exactly where the owner's commit writes them.
    bool mirrored = false;
    ggml_tensor *mirror_key = nullptr, *mirror_ikey = nullptr;  // F32 [qh, S], [ikd, S]
  };
  std::map<int, CompSource> comp_src;
  std::unordered_map<int, ggml_tensor *> comp_kall;  // per compressed layer
  std::unordered_map<int, ggml_tensor *> sel_of_index, selmask_of_index;
  ggml_tensor *sel_rows = nullptr, *win_mask_f32 = nullptr, *comp_pad_mask = nullptr;
  int comp_topk = 0;
  std::vector<float> comp_stage_f32;
  // Write-back staging: the graph copies every row the host keeps (window rows,
  // committed keys as F16; indexer keys and pending compressor rows as F32) into
  // these two buffers, so the host reads them with two copies per token.
  ggml_tensor *wb16 = nullptr, *wb32 = nullptr;
  std::unordered_map<int, int> wb_win;  // layer -> wb16 row
  // Engram layers on the GPU: per layer, the hashed table rows for this token
  // (host input, filled before compute); projection and gate are graph ops.
  std::vector<std::pair<int, ggml_tensor *>> engram_rows;
  // ---- multi-token decode (verify) graphs, S > 1 ----
  // A verify pass decodes S tokens at positions pos..pos+S-1 in one graph. It
  // never writes the persistent device state: query j attends a per-query copy
  // of the window ring holding the batch rows t <= j (ring_idx), and the
  // compressed/indexer keys of the batch go into per-pass copies. The caller
  // keeps the first `accepted` tokens with verify_commit, which writes their
  // staged rows to the host state and the device copies.
  std::vector<int> tok_buf;           // the S input token ids
  ggml_tensor *ring_idx = nullptr;    // I64 [S, 1, S]: ring row of batch token t in query j's copy
  int state_pos = -1;                 // device attention state holds positions < state_pos
  int verify_pos = -1;                // position of the last uncommitted verify pass (-1: none)
  bool engram_saved = false;          // Engram token history before that pass
  std::vector<int32_t> engram_hist;
  int64_t engram_next_pos = 0;
  ~DecodeGraph() {
    zeromoe::live::release(raw_buffer);
    if (raw_buffer) ggml_backend_buffer_free(raw_buffer);
    if (raw_ctx) ggml_free(raw_ctx);
  }
};
std::unique_ptr<DecodeGraph> decode;
// Split-mode graphs (docs/design/cluster-pipeline.md): one per layer range, built next to each other in one engine.
std::vector<std::unique_ptr<DecodeGraph>> range_graphs;
DecodeGraph *find_range_graph(const StreamingEngine *e, int lo, int hi) {
  if (decode && decode->engine == e && decode->layer_lo == lo && decode->layer_hi == hi)
    return decode.get();
  for (auto &gp : range_graphs)
    if (gp && gp->engine == e && gp->layer_lo == lo && gp->layer_hi == hi) return gp.get();
  return nullptr;
}
StreamingEngine *cache_moe_graph_failed_engine = nullptr;
StreamingEngine *runtime_engine = nullptr;
RAMSafetyManager *runtime_ram = nullptr;
zeromoe::graph::CacheBackedMoeRuntime runtime_moe;
LockFreePrefetcher *runtime_prefetch = nullptr;
LayerScratch *runtime_scratch = nullptr;
std::atomic<uint64_t> g_v41_repin_ns{0};
std::atomic<uint64_t> g_v41_repin_calls{0};

void release_decode_prefetch_sources(DecodeGraph &g) {
  if (g.pending_prefetch_sources.empty()) return;
  if (!g.ram)
    throw std::runtime_error("DeepSeek decode prefetch lost its RAM manager");
  int original_device = -1;
  const bool restore_device = cudaGetDevice(&original_device) == cudaSuccess;
  bool drain_failed = false;
  for (auto &pending : g.pending_prefetch_sources) {
    if (!pending.block) continue;
    cudaError_t status = cudaSuccess;
    if (pending.upload_event) {
      if (pending.gpu_id >= 0 &&
          cudaSetDevice(pending.gpu_id) != cudaSuccess) {
        status = cudaGetLastError();
      } else {
        status = cudaEventQuery(pending.upload_event);
        if (status == cudaErrorNotReady)
          status = cudaEventSynchronize(pending.upload_event);
      }
      if (status != cudaSuccess) {
        cudaGetLastError();
        if (pending.gpu_id >= 0) cudaSetDevice(pending.gpu_id);
        status = cudaDeviceSynchronize();
      }
    }
    if (status != cudaSuccess) {
      LOG_ERROR("[DSV41-DECODE-PREFETCH] could not drain H2D event on GPU %d; retaining its RAM source pin\n",
                pending.gpu_id);
      drain_failed = true;
      continue;
    }
    g.ram->ram_unpin(*pending.block);
    pending.block = nullptr;
  }
  if (restore_device) cudaSetDevice(original_device);
  if (drain_failed)
    throw std::runtime_error("DeepSeek decode speculative H2D did not complete safely");
  g.pending_prefetch_sources.clear();
}

bool v41_grouped_outproj_gpu_enabled() {
  static const bool enabled = [] {
    return zeromoe::graphsettings::active_settings().tun.outproj_gpu.value != 0;
  }();
  return enabled;
}

void mark_trace(DecodeGraph &g, const char *label, int layer,
                ggml_tensor *value) {
  if (!value || g.S > 1 || !dsv41_trace::directory() ||
      (dsv41_trace::selected_layer() >= 0 &&
       dsv41_trace::selected_layer() != layer))
    return;
  g.traces.push_back({layer, label, value});
  ggml_set_output(value);
  ggml_build_forward_expand(g.graph, value);
}

ggml_tensor *weight(DecodeGraph &g, const std::string &name) {
  if (name.find(".ffn_") != std::string::npos)
    throw std::logic_error("MoE weights must use existing cache storage");
  if (auto it = g.weights.find(name); it != g.weights.end())
    return it->second;
  const auto *q = resident(*g.engine, name);
  if (!q || !type_ok(q->meta.type))
    return nullptr;
  std::vector<int64_t> shape(q->meta.shape.begin(), q->meta.shape.end());
  auto *t = new_tensor(g.ctx, static_cast<ggml_type>(q->meta.type), shape);
  if (!t || ggml_nbytes(t) > q->meta.size_bytes)
    return nullptr;
  if (q->device_ptr) {
    // Non-owning CUDA binding, as for GLM's physical expert slot views.
    // The buffer handle identifies the backend; GpuTopology/CudaManager
    // retains ownership of the actual device allocation.
    t->data = q->device_ptr;
    t->buffer = g.dense.buffer;
  } else {
    // This is the first device placement of a dense weight, never a DDR
    // copy. resident_tensor binds the engine's existing host_ptr as source.
    t = resident_tensor(g, g.ctx, name);
    if (!t)
      return nullptr;
  }
  ggml_set_name(t, name.c_str());
  g.weights.emplace(name, t);
  return t;
}

ggml_tensor *prefetch_weight(DecodeGraph &g, const std::string &name) {
  if (auto it = g.weights.find(name); it != g.weights.end())
    return it->second;
  const auto *q = resident(*g.engine, name);
  if (!q || !type_ok(q->meta.type)) return nullptr;
  std::vector<int64_t> shape(q->meta.shape.begin(), q->meta.shape.end());
  ggml_tensor *t = new_tensor(g.ctx, static_cast<ggml_type>(q->meta.type), shape);
  if (!t || ggml_nbytes(t) > q->meta.size_bytes) return nullptr;
  if (q->device_ptr) {
    t->data = q->device_ptr;
    t->buffer = g.dense.buffer;
  } else {
    t = resident_tensor(g, g.ctx, name);
    if (!t) return nullptr;
  }
  ggml_set_name(t, name.c_str());
  g.weights.emplace(name, t);
  return t;
}

bool add_prefetch_prediction(DecodeGraph &g, int source, int target, ggml_tensor *res) {
  auto &c = g.engine->model_file.architecture_config;
  const std::string p = "blk." + std::to_string(target) + ".";
  auto *norm = prefetch_weight(g, p + "ffn_norm.weight");
  auto *router = prefetch_weight(g, p + "ffn_gate_inp.weight");
  auto *bias = prefetch_weight(g, p + "exp_probs_b.bias");
  if (!norm || !router) {
    LOG_WARN("[DSV41-PREDICT] target layer=%d missing router/norm weight; prediction skipped\n",
             target);
    return false;
  }
  auto *hidden = ggml_reshape_2d(g.ctx,
      ggml_view_1d(g.ctx, res, g.D, 0), g.D, 1);
  auto *normed = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, hidden, c.eps), norm);
  auto *logits = ggml_mul_mat(g.ctx, router, normed);
  auto *probs = ggml_sqrt(g.ctx, ggml_softplus(g.ctx, logits));
  if (bias) probs = ggml_add(g.ctx, probs, bias);
  auto *pred = ggml_argmax(g.ctx, probs);
  if (!hidden || !normed || !logits || !probs || !pred) return false;
  for (ggml_tensor *t : {hidden, normed, logits, probs, pred})
    ggml_backend_sched_set_tensor_backend(g.sched, t, g.cuda);
  ggml_set_name(pred, ("dsv41_pred_l" + std::to_string(target)).c_str());
  ggml_set_output(pred);
  ggml_build_forward_expand(g.graph, pred);
  g.prefetch_preds.push_back({source, target, pred});
  return true;
}

void read_prefetch_predictions(DecodeGraph &g, int pos) {
  if (g.prefetch_preds.empty() || !g.engine->dsv41_decode_prefetch_predict) return;
  const auto t0 = std::chrono::steady_clock::now();
  for (const auto &p : g.prefetch_preds) {
    int32_t id = -1;
    ggml_backend_tensor_get(p.value, &id, 0, sizeof(int32_t));
    LOG_INFO("[DSV41-PREDICT] pos=%d source_layer=%d target_layer=%d expert=%d\n",
             pos, p.source_layer, p.target_layer, (int)id);
  }
  const double us = std::chrono::duration<double, std::micro>(
      std::chrono::steady_clock::now() - t0).count();
  LOG_INFO("[DSV41-PREDICT-COST] pos=%d layers=%zu d2h_us=%.1f\n",
           pos, g.prefetch_preds.size(), us);
}

void engram_node(ggml_tensor *dst, const ggml_tensor *a, int ith, int,
                  void *ud) {
  if (ith != 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  auto &s = *static_cast<DecodeSite *>(ud);
  auto &g = *s.owner;
  auto &e = *g.engine;
  std::memcpy(e.hc_stream_data(), a->data, ggml_nbytes(a));
  e.family_ops.layer_input_fn(e, s.layer, 1, g.pos, &g.token);
  std::memcpy(dst->data, e.hc_stream_data(), ggml_nbytes(dst));
  dsv41_trace::save("post-input-hook", s.layer, g.pos,
                    static_cast<const float *>(dst->data), g.D);
  g.node_ms_total[kHcAndEngram] +=
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();
}

void hc_pre_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith != 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  auto &s = *static_cast<DecodeHcSite *>(ud);
  auto &g = *s.owner;
  auto &e = *g.engine;
  const size_t stream_bytes = (size_t)g.D * g.HC * sizeof(float);
  if (!dst->src[0] || !dst->src[0]->data || !e.family_ops.hc_pre_fn ||
      ggml_nbytes(dst->src[0]) != stream_bytes ||
      e.hc_stream_elems() < (size_t)g.D * g.HC)
    throw std::runtime_error("DeepSeek-V4.1 decode HC pre state is not ready");
  std::memcpy(e.hc_stream_data(), dst->src[0]->data, stream_bytes);
  e.family_ops.hc_pre_fn(e, s.layer, s.sub_block,
                         static_cast<float *>(dst->data), 1, g.D);
  const char *label = s.sub_block == 0 ? "hc-attn-pre" : "hc-ffn-pre";
  dsv41_trace::save(label, s.layer, g.pos,
                    static_cast<const float *>(dst->data), g.D);
  g.node_ms_total[kHcAndEngram] +=
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();
}

// Preserve the legacy depth-1 router lookahead inside the full graph. The
// prediction is made from the just-combined stream-0 state and only queues
// cache-miss hints into the existing prefetcher; it never allocates expert
// storage or copies weights into the graph.
void prefetch_next_layer(DecodeGraph &g, int layer, const float *hidden) {
  if (!hidden || !g.ram || !g.prefetch || !g.scratch) return;
  auto &e = *g.engine;
  const auto &c = e.model_file.architecture_config;
  // The pilot looks one layer ahead. Depth 2-3 and separate VRAM/SSD-hint widths were measured on 2026-12-02 and lose to no pilot
  // (docs/experiments/dsv41-ud-single-host-decode-2026-12-02.md), so the shape is fixed.
  constexpr int depth = 1;
  const int target = layer + depth;
  if (target >= g.n_layers) return;
  int k = std::min(pilot_k_for_layer(target), c.topk);
  k = std::min(adaptive_pilot_k_for_layer(target, k), 8);
  const int vram_k = k, n_rank = k;
  auto &scratch = *g.scratch;
  scratch.pilot_pred_count = 0;
  scratch.pilot_pred_layer = -1;
  scratch.pilot_pred_was_hint.fill(false);
  scratch.pilot_pred_was_ram_only.fill(false);
  if (n_rank <= 0 || scratch.pilot_nrm.size() < (size_t)g.D ||
      scratch.pilot_logits.size() < (size_t)c.n_experts)
    return;

  const std::string p = "blk." + std::to_string(target) + ".";
  const auto norm = e.resident_layers.find(p + "ffn_norm.weight");
  const auto router = e.resident_layers.find(p + "ffn_gate_inp.weight");
  if (norm == e.resident_layers.end() || router == e.resident_layers.end() ||
      !norm->second.host_ptr || !router->second.host_ptr)
    return;
  rmsnorm_row(scratch.pilot_nrm.data(), hidden,
              reinterpret_cast<const float *>(norm->second.host_ptr), g.D,
              c.eps);
  dense_proj(e, p + "ffn_gate_inp.weight", scratch.pilot_nrm.data(),
             scratch.pilot_logits.data(), 1, g.D, c.n_experts);
  apply_gating_activation(c.gating_func, scratch.pilot_logits.data(),
                          c.n_experts);
  const auto bias = e.resident_layers.find(p + "exp_probs_b.bias");
  if (bias != e.resident_layers.end() && bias->second.host_ptr &&
      bias->second.meta.type == GGUFType::F32) {
    const auto *b = reinterpret_cast<const float *>(bias->second.host_ptr);
    for (int expert = 0; expert < c.n_experts; ++expert)
      scratch.pilot_logits[(size_t)expert] += b[expert];
  }

  scratch.pilot_pred_count = std::min(n_rank, 8);
  scratch.pilot_pred_layer = target;
  const bool vram_prefetch_enabled = g.ram->vram_cache &&
      zeromoe::graphsettings::active_settings().tun.cache_moe_async_upload.value != 0 &&
      e.dsv41_decode_moe_miss_strategy.load(std::memory_order_relaxed) == 0;
  for (int rank = 0; rank < n_rank; ++rank) {
    int best = 0;
    for (int expert = 1; expert < c.n_experts; ++expert)
      if (scratch.pilot_logits[(size_t)expert] >
          scratch.pilot_logits[(size_t)best])
        best = expert;
    scratch.pilot_logits[(size_t)best] = -2e30f;
    if (rank < 8) scratch.pilot_pred_ids[(size_t)rank] = best;
    ++g.prefetch_candidates;
    const bool in_ram = g.ram->is_ram_resident(target, best);
    const bool in_vram = g.ram->vram_cache &&
        (g.ram->vram_cache->main_layer_has(target, best) ||
         g.ram->vram_cache->active_layer_has(target, best));
    if (rank < 8) {
      scratch.pilot_pred_was_ram_only[(size_t)rank] = in_ram && !in_vram;
      scratch.pilot_pred_was_hint[(size_t)rank] = !in_ram && !in_vram;
    }
    if (!in_ram && !in_vram) {
      ++g.prefetch_disk_hints;
      g.prefetch->push_hint(target, best);
      continue;
    }
    if (rank >= vram_k || !in_ram || in_vram || !vram_prefetch_enabled) continue;

    // Stage a predicted DDR-resident expert to the target layer's dynamic VRAM
    // slots on the copy stream while earlier layers are running. Pin the DDR
    // source until the upload event completes; the target cache node takes
    // its normal compute hold only if the prediction is actually routed.
    ++g.prefetch_ram_only;
    MoEExpertBlock *block = g.ram->get_expert(e, target, best, true);
    if (!block || !block->slab_buffer) {
      if (block) g.ram->ram_unpin(*block);
      ++g.prefetch_vram_failures;
      continue;
    }
    const size_t bytes = block->gate_proj.meta.size_bytes +
                         block->up_proj.meta.size_bytes +
                         block->down_proj.meta.size_bytes;
    auto *topo = g.ram->vram_cache;
    ExpertLocation *loc = nullptr;
    {
      std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
      loc = topo->upload_expert_async(target, best, block->slab_buffer,
                                      bytes, -1, block->slab_pinned, false,
                                      false, UINT32_MAX,
                                      ExpertUploadSource::DecodePrefetch, g.pos);
    }
    if (!loc || !loc->device_ptr) {
      g.ram->ram_unpin(*block);
      ++g.prefetch_vram_failures;
      continue;
    }
    if (loc->upload_ready) {
      g.ram->ram_unpin(*block);
      ++g.prefetch_vram_ready;
      continue;
    }
    if (!loc->upload_event || loc->gpu_id < 0) {
      g.ram->ram_unpin(*block);
      ++g.prefetch_vram_failures;
      continue;
    }
    g.pending_prefetch_sources.push_back(
        {block, loc->upload_event, loc->gpu_id});
    ++g.prefetch_vram_requests;
    g.prefetch_vram_bytes += bytes;
  }
}

void hc_post_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith != 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  auto &s = *static_cast<DecodeHcSite *>(ud);
  auto &g = *s.owner;
  auto &e = *g.engine;
  const size_t stream_elements = (size_t)g.D * g.HC;
  if (!e.family_ops.hc_post_fn || !dst->src[0] || !dst->src[0]->data ||
      !dst->src[1] || !dst->src[1]->data ||
      ggml_nelements(dst->src[0]) != (size_t)g.D ||
      ggml_nelements(dst->src[1]) != stream_elements ||
      e.hc_stream_elems() < stream_elements ||
      g.hc_hidden_scratch.size() < (size_t)g.D)
    throw std::runtime_error("DeepSeek-V4.1 decode HC post state is not ready");
  std::memcpy(e.hc_stream_data(), dst->src[1]->data,
              stream_elements * sizeof(float));
  e.family_ops.hc_post_fn(e, s.layer, s.sub_block,
                          g.hc_hidden_scratch.data(),
                          static_cast<const float *>(dst->src[0]->data), 1,
                          g.D);
  std::memcpy(dst->data, e.hc_stream_data(),
              stream_elements * sizeof(float));
  const char *hidden_label =
      s.sub_block == 0 ? "post-attn" : "post-ffn";
  const char *stream_label =
      s.sub_block == 0 ? "post-attn-streams" : "post-ffn-streams";
  dsv41_trace::save(hidden_label, s.layer, g.pos,
                    g.hc_hidden_scratch.data(), (size_t)g.D);
  dsv41_trace::save(stream_label, s.layer, g.pos, e.hc_stream_data(),
                    stream_elements);
  const auto pilot_start = std::chrono::steady_clock::now();
  if (s.sub_block == 1)
    prefetch_next_layer(g, s.layer, g.hc_hidden_scratch.data());
  const auto finished = std::chrono::steady_clock::now();
  g.node_ms_total[kHcAndEngram] +=
      std::chrono::duration<double, std::milli>(pilot_start - t0).count();
  if (s.sub_block == 1)
    g.node_ms_total[kRouterPilot] +=
        std::chrono::duration<double, std::milli>(finished - pilot_start).count();
}

void final_collapse_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith != 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  auto &g = *static_cast<DecodeGraph *>(ud);
  auto &e = *g.engine;
  if (!dst->src[0] || !dst->src[0]->data ||
      ggml_nelements(dst->src[0]) != (size_t)g.D * g.HC ||
      e.hc_final_pre_mix.size() != (size_t)g.HC)
    throw std::runtime_error("DeepSeek-V4.1 decode final HC mix is not ready");
  const auto *streams = static_cast<const float *>(dst->src[0]->data);
  const float *mix = e.hc_final_pre_mix.data();
  auto *out = static_cast<float *>(dst->data);
  std::fill(out, out + g.D, 0.0f);
  for (int h = 0; h < g.HC; ++h) {
    const float *stream = streams + (size_t)h * g.D;
    const float w = mix[h];
    for (int d = 0; d < g.D; ++d) out[d] += w * stream[d];
  }
  g.node_ms_total[kHcAndEngram] +=
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();
}

// Match the engine's output head: GGML's quantized MUL_MAT rounds the
// activation to Q8, whereas dense_proj consumes F32 activations. Keep this
// node in the scheduler graph and borrow the same persistent dense weights.
void logits_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith != 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  auto &g = *static_cast<DecodeGraph *>(ud);
  auto &e = *g.engine;
  const auto &c = e.model_file.architecture_config;
  const auto *hidden = static_cast<const float *>(dst->src[0]->data);
  rmsnorm_proj(e, "output_norm.weight", hidden, g.logits_normed.data(),
               1, g.D, c.eps);
  dense_proj(e, "output.weight", g.logits_normed.data(),
             static_cast<float *>(dst->data), 1, g.D, c.vocab);
  g.node_ms_total[kLogitsHead] +=
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();
}

void swa_node(ggml_tensor *dst, const ggml_tensor *a, int ith, int,
               void *ud) {
  if (ith != 0) return;
  auto &s = *static_cast<DecodeSite *>(ud);
  auto &g = *s.owner;
  dsv41_trace::save("attn-input", s.layer, g.pos,
                    static_cast<const float *>(a->data), g.D);
  const auto t0 = std::chrono::steady_clock::now();
  g.engine->family_ops.attention_fn(*g.engine, s.layer,
      static_cast<const float *>(a->data), 1, g.pos,
      static_cast<float *>(dst->data));
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  g.node_ms_total[kAttentionHost] += ms;
  g.layer_attention_ms[(size_t)s.layer][0] += ms;
}

void compressed_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith != 0) return;
  const ggml_tensor *query = dst->src[0];
  const ggml_tensor *kv = dst->src[1];
  const ggml_tensor *norm_ql = dst->src[2];
  if (!query || !kv || !norm_ql || !query->data || !kv->data ||
      !norm_ql->data)
    throw std::runtime_error("DeepSeek-V4.1 compressed attention inputs are missing");
  auto &s = *static_cast<DecodeSite *>(ud);
  auto &g = *s.owner;
  auto *in = static_cast<const float *>(norm_ql->data);
  const auto t0 = std::chrono::steady_clock::now();
  deepseek41_attention_projected(*g.engine, s.layer, g.pos, in, in + g.D,
      static_cast<const float *>(query->data),
      static_cast<const float *>(kv->data), static_cast<float *>(dst->data));
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  g.node_ms_total[kAttentionHost] += ms;
  g.layer_attention_ms[(size_t)s.layer][0] += ms;
}

void compressed_context_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith != 0) return;
  const ggml_tensor *query = dst->src[0];
  const ggml_tensor *kv = dst->src[1];
  const ggml_tensor *norm_ql = dst->src[2];
  if (!query || !kv || !norm_ql || !query->data || !kv->data ||
      !norm_ql->data)
    throw std::runtime_error("DeepSeek-V4.1 compressed attention inputs are missing");
  auto &s = *static_cast<DecodeSite *>(ud);
  auto &g = *s.owner;
  auto &e = *g.engine;
  auto *in = static_cast<const float *>(norm_ql->data);
  const auto t0 = std::chrono::steady_clock::now();
  Dsv41PrecomputedProjections pre;
  if (const ggml_tensor *ext = dst->src[3]; ext && ext->data) {
    const auto *base = static_cast<const float *>(ext->data);
    if (s.pre_comp_kv >= 0) pre.compressor_kv = base + s.pre_comp_kv;
    if (s.pre_comp_gate >= 0) pre.compressor_gate = base + s.pre_comp_gate;
    if (s.pre_iq >= 0) pre.indexer_q = base + s.pre_iq;
    if (s.pre_iw >= 0) pre.indexer_w = base + s.pre_iw;
  }
  deepseek41_attention_projected_context(
      *g.engine, s.layer, g.pos, in, in + g.D,
      static_cast<const float *>(query->data),
      static_cast<const float *>(kv->data), static_cast<float *>(dst->data), &pre);
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  g.node_ms_total[kAttentionHost] += ms;
  g.layer_attention_ms[(size_t)s.layer][0] += ms;
  g.layer_attention_ms[(size_t)s.layer][1] += ms;
}

// Preserve the legacy Q2_K F32-activation projection here. ggml-cuda
// quantizes activations for Q2_K MUL_MAT; the accumulated Q/K drift changed
// routes by layer 8. dense_proj reads the engine's resident DDR weight bytes.
// This graph stores only the small projection outputs, never another weight.
void qkv_source_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith != 0) return;
  auto &s = *static_cast<DecodeSite *>(ud);
  auto &g = *s.owner;
  const auto t0 = std::chrono::steady_clock::now();
  auto &e = *g.engine;
  const auto &c = e.model_file.architecture_config;
  const std::string p = "blk." + std::to_string(s.layer) + ".";
  const auto *an = resident(e, p + "attn_norm.weight");
  const auto *qa = resident(e, p + "attn_q_a.weight");
  const auto *qb = resident(e, p + "attn_q_b.weight");
  const auto *kvn = resident(e, p + "attn_kv_a_norm.weight");
  if (!an || !qa || !qb || !kvn || qa->meta.shape.size() < 2 ||
      !an->host_ptr || !qa->host_ptr || !qb->host_ptr || !kvn->host_ptr)
    throw std::runtime_error("missing resident Q-lora projection in V4.1 decode");
  const int ql = static_cast<int>(qa->meta.shape[1]);
  const int qh = c.qk_nope + c.qk_rope;
  const int query_n = g.H * qh;
  const auto *input = static_cast<const float *>(dst->src[0]->data);
  auto *out = static_cast<float *>(dst->data);
  auto *normed = out;
  auto *ql_out = normed + g.D;
  auto *query = ql_out + ql;
  auto *raw_kv = query + query_n;
  dsv41_trace::save("attn-input", s.layer, g.pos, input, g.D);
  // One device pass for the whole Q/KV chain when every weight takes the plain
  // device path (same kernels and order as the host-staged calls below).
  const auto *kvw = resident(e, p + "attn_kv.weight");
  if (e.gpu && e.gpu->device_id == g.device && !cpu_only_mode() &&
      an->device_ptr && qa->device_ptr && qb->device_ptr && kvn->device_ptr &&
      !qa->gpu_fast_ptr && kvw && kvw->device_ptr && !kvw->gpu_fast_ptr &&
      e.gpu->dsv41_qkv_chain_host(
          input, g.D, c.eps, an->device_ptr, qa->meta.type, qa->device_ptr, ql,
          resident(e, p + "attn_q_a_norm.weight") ?
              resident(e, p + "attn_q_a_norm.weight")->device_ptr : nullptr,
          qb->meta.type, qb->device_ptr, query_n, kvw->meta.type,
          kvw->device_ptr, qh, kvn->device_ptr, out)) {
    dsv41_trace::save("attn-norm", s.layer, g.pos, normed, g.D);
    dsv41_trace::save("q-lora", s.layer, g.pos, ql_out, ql);
    dsv41_trace::save("query", s.layer, g.pos, query, (size_t)g.H * qh);
    dsv41_trace::save("raw-kv", s.layer, g.pos, raw_kv, qh);
    g.node_ms_total[kNativeQkv] += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return;
  }
  rmsnorm_proj(e, p + "attn_norm.weight", input, normed, 1, g.D, c.eps);
  dsv41_trace::save("attn-norm", s.layer, g.pos, normed, g.D);
  dense_proj(e, p + "attn_q_a.weight", normed, ql_out, 1, g.D, ql);
  rmsnorm_proj(e, p + "attn_q_a_norm.weight", ql_out, ql_out, 1, ql,
               c.eps);
  dsv41_trace::save("q-lora", s.layer, g.pos, ql_out, ql);
  const auto qbit = g.weights.find(p + "attn_q_b.weight");
  if (!e.gpu || e.gpu->device_id != g.device || qbit == g.weights.end() ||
      !e.gpu->dense_matmul_host(qb->meta.type, qbit->second->data, ql_out,
                                query, 1, ql, query_n))
    throw std::runtime_error("V4.1 Q projection failed in native kernel");
  dsv41_trace::save("query", s.layer, g.pos, query, (size_t)g.H * qh);
  dense_proj(e, p + "attn_kv.weight", normed, raw_kv, 1, g.D, qh);
  rmsnorm_proj(e, p + "attn_kv_a_norm.weight", raw_kv, raw_kv, 1, qh,
               c.eps);
  dsv41_trace::save("raw-kv", s.layer, g.pos, raw_kv, qh);
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  g.node_ms_total[kNativeQkv] += ms;
}

void moe_node(ggml_tensor *dst, const ggml_tensor *a, int ith, int,
               void *ud) {
  if (ith != 0) return;
  auto &s = *static_cast<DecodeSite *>(ud);
  auto &g = *s.owner;
  // No model_tensor(), mmap(), expert_source(), malloc(), or weight copy
  // belongs here. The dispatcher acquires DDR claims/VRAM compute holds and
  // resolves packed or unpacked disk offsets only on a genuine cache miss.
  const auto t0 = std::chrono::steady_clock::now();
  runtime_moe.run(s.layer, static_cast<const float *>(a->data), 1,
                  static_cast<float *>(dst->data), &g.token);
  if (dsv41_trace::enabled(s.layer, g.pos) &&
      (int)g.scratch->tok_topk_ids.size() >=
          g.engine->model_file.architecture_config.topk &&
      (int)g.scratch->tok_topk_weights.size() >=
          g.engine->model_file.architecture_config.topk) {
    const int k = g.engine->model_file.architecture_config.topk;
    std::vector<float> ids((size_t)k);
    for (int i = 0; i < k; ++i)
      ids[(size_t)i] =
          static_cast<float>(g.scratch->tok_topk_ids[(size_t)i]);
    dsv41_trace::save("route-ids", s.layer, g.pos, ids.data(), ids.size());
    dsv41_trace::save("route-weights", s.layer, g.pos,
                      g.scratch->tok_topk_weights.data(), (size_t)k);
  }
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  g.node_ms_total[kCacheMoe] += ms;
  g.layer_moe_ms[(size_t)s.layer][0] += ms;
}

// V4.1 carries the previous FFN pre-mix into attention, and the current
// attention pre-mix into FFN. GLM's immediate per-block collapse is different.
ggml_tensor *hc(DecodeGraph &g, ggml_tensor *res, int layer, bool ffn,
                 ggml_tensor *carry, ggml_tensor **pre,
                 ggml_tensor **post, ggml_tensor **comb) {
  const auto &c = g.engine->model_file.architecture_config;
  const std::string p = "blk." + std::to_string(layer) +
                        (ffn ? ".hc_ffn_" : ".hc_attn_");
  auto *fn = weight(g, p + "fn.weight");
  auto *sc = weight(g, p + "scale.weight");
  auto *ba = weight(g, p + "base.weight");
  if (!fn || !sc || !ba) return nullptr;
  auto *mix = ggml_mul_mat(g.ctx, fn, ggml_rms_norm(g.ctx,
      ggml_reshape_2d(g.ctx, res, g.D * g.HC, 1), c.eps));
  auto affine = [&](int off, int scale_idx) {
    auto *x = ggml_view_2d(g.ctx, mix, g.HC, 1, mix->nb[1],
                           off * sizeof(float));
    auto *s = ggml_view_1d(g.ctx, sc, 1, scale_idx * sizeof(float));
    auto *b = ggml_view_1d(g.ctx, ba, g.HC, off * sizeof(float));
    return ggml_add(g.ctx, ggml_mul(g.ctx, x, s), b);
  };
  *pre = ggml_scale_bias(g.ctx, ggml_sigmoid(g.ctx, affine(0, 0)),
                          1.0f, c.hc_eps);
  *post = ggml_scale(g.ctx, ggml_sigmoid(g.ctx, affine(g.HC, 1)), 2.0f);
  *comb = ggml_dsv4_hc_comb(g.ctx, mix, sc, ba, c.hc_eps,
                            c.hc_sinkhorn_iters);
  return ggml_dsv4_hc_pre(g.ctx, res, carry);
}

// Q/KV projections of one layer as ggml ops (llama.cpp's MUL_MAT, as the
// other model graphs use): attn_norm -> q_a -> q_a_norm -> q_b and
// kv -> kv_a_norm.
struct QkvNodes {
  ggml_tensor *normed = nullptr, *qlr = nullptr, *q = nullptr, *kv = nullptr;
};
bool build_qkv(DecodeGraph &g, ggml_tensor *cur, const std::string &p, QkvNodes &n) {
  const auto &c = g.engine->model_file.architecture_config;
  auto *an = weight(g, p + "attn_norm.weight");
  auto *qaw = weight(g, p + "attn_q_a.weight");
  auto *qan = weight(g, p + "attn_q_a_norm.weight");
  auto *qbw = weight(g, p + "attn_q_b.weight");
  auto *kvw = weight(g, p + "attn_kv.weight");
  auto *kvn = weight(g, p + "attn_kv_a_norm.weight");
  if (!an || !qaw || !qan || !qbw || !kvw || !kvn) return false;
  auto rms = [&](ggml_tensor *x, ggml_tensor *w) {
    return ggml_mul(g.ctx, ggml_rms_norm(g.ctx, x, c.eps), w);
  };
  auto *x = ggml_reshape_2d(g.ctx, ggml_cont(g.ctx, cur), g.D, g.S);
  n.normed = rms(x, an);
  n.qlr = rms(ggml_mul_mat(g.ctx, qaw, n.normed), qan);
  n.q = ggml_mul_mat(g.ctx, qbw, n.qlr);
  n.kv = rms(ggml_mul_mat(g.ctx, kvw, n.normed), kvn);
  return n.normed && n.qlr && n.q && n.kv;
}

// Grouped output projection: attn_output_a per group (a batched MUL_MAT over
// a [group_in, rank, groups] view of the weight), then attn_output_b.
ggml_tensor *build_grouped_outproj(DecodeGraph &g, ggml_tensor *context,
                                   const std::string &p) {
  const auto &c = g.engine->model_file.architecture_config;
  auto *wa = weight(g, p + "attn_output_a.weight");
  auto *wb = weight(g, p + "attn_output_b.weight");
  if (!wa || !wb) return nullptr;
  const int qh = g.qk_nope + g.qk_rope;
  const int groups = std::max(1, c.o_group_count);
  const int rank = c.o_lora_rank;
  const int group_in = (g.H * qh) / groups;
  if (rank <= 0 || group_in * groups != g.H * qh ||
      ggml_nelements(wa) != (int64_t)group_in * rank * groups)
    return nullptr;
  auto *wa3 = ggml_reshape_3d(g.ctx, wa, group_in, rank, groups);
  if (g.S > 1) {
    // Same as the prefill graph: [group_in, groups, S] -> [group_in, S, groups].
    auto *in = ggml_permute(g.ctx, ggml_reshape_3d(g.ctx, ggml_cont(g.ctx, context), group_in, groups, g.S),
                            0, 2, 1, 3);
    auto *ga = ggml_permute(g.ctx, ggml_mul_mat(g.ctx, wa3, in), 0, 2, 1, 3);  // [rank, groups, S]
    return ggml_mul_mat(g.ctx, wb, ggml_cont_2d(g.ctx, ga, (int64_t)rank * groups, g.S));  // [D, S]
  }
  auto *ctx3 = ggml_reshape_3d(g.ctx, ggml_cont(g.ctx, context), group_in, 1, groups);
  auto *ga = ggml_mul_mat(g.ctx, wa3, ctx3);  // [rank, 1, groups]
  auto *out = ggml_mul_mat(g.ctx, wb, ggml_reshape_2d(g.ctx, ga, (int64_t)rank * groups, 1));
  return out ? ggml_reshape_1d(g.ctx, out, g.D) : nullptr;
}

// Attention-state formats (dsv41_kv_codec.hpp), applied where a key is produced.
ggml_tensor *kvq(DecodeGraph &g, ggml_tensor *x, int format) {
  return zeromoe::dsv41::kv_apply(g.ctx, g.sched, g.cuda, x, format);
}

// The model was trained with MXFP4 index queries as well as keys; other index formats keep the
// queries as they are.
ggml_tensor *index_query(DecodeGraph &g, ggml_tensor *iq) {
  const int f = g.engine->dsv41_kv_index_format;
  return f == (int)zeromoe::dsv41::KvFormat::MxFp4 ? kvq(g, iq, f) : iq;
}

// The host attention path keeps F32 keys whatever format is set.
void kv_formats_warn_host_attention(const DecodeGraph &g, int layer) {
  const auto &e = *g.engine;
  if (e.dsv41_kv_window_format || e.dsv41_kv_compressed_format || e.dsv41_kv_index_format)
    LOG_WARN(
        "[DSV41-KV] layer %d uses host attention: its decode keys stay F32, dsv41_kv_*_format is "
        "not applied\n",
        layer);
}

// Raw-SWA attention on the device (V4.1 layers with compress ratio 0):
// RoPE on the 64-dim tail of Q and KV, KV written into the F16 window cache,
// flash attention over the window with the per-head sinks (K == V), and the
// inverse RoPE on the output tail -- the op sequence of llama.cpp's
// deepseek4 build_raw_attention and Betelgeuse's deepseek41 graph.
// Copy one row the host keeps into a write-back staging buffer (see DecodeGraph::wb16).
void wb_stage(DecodeGraph &g, ggml_tensor *src, ggml_tensor *stage, int row) {
  auto *dst = ggml_view_1d(g.ctx, stage, ggml_nelements(src), (size_t)row * stage->nb[1]);
  ggml_build_forward_expand(g.graph, ggml_cpy(g.ctx, src, dst));
}

ggml_tensor *build_raw_swa_attention(DecodeGraph &g, const QkvNodes &n,
                                     const std::string &p, int layer) {
  const auto &c = g.engine->model_file.architecture_config;
  auto it = g.raw_k.find(layer);
  auto *sinks = weight(g, p + "attn_sinks.weight");
  if (it == g.raw_k.end() || !sinks || !g.raw_pos || !g.raw_slot || !g.raw_mask) return nullptr;
  ggml_tensor *k_cache = it->second;  // F16 [qh, window]
  const int qh = g.qk_nope + g.qk_rope;
  const float freq_base = g.engine->model_file.get_config_float("rope.freq_base", 10000.0f);
  auto rope = [&](ggml_tensor *t) {
    t = ggml_rope_ext(g.ctx, t, g.raw_pos, nullptr, g.qk_rope, GGML_ROPE_TYPE_NORMAL, 0,
                      freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_rope_set_offset(t, g.qk_nope);
  };
  auto *q = rope(ggml_reshape_3d(g.ctx, n.q, qh, g.H, 1));
  auto *kv = kvq(g, rope(ggml_reshape_3d(g.ctx, n.kv, qh, 1, 1)), g.engine->dsv41_kv_window_format);
  if (!kv) return nullptr;
  auto *write = ggml_set_rows(g.ctx, k_cache, ggml_reshape_2d(g.ctx, kv, qh, 1), g.raw_slot);
  ggml_build_forward_expand(g.graph, write);
  wb_stage(g, kv, g.wb16, g.wb_win.at(layer));
  auto *attention_keys = write;
  if (g.raw_ref_rows) {
    // Keep the persistent ring compact, but reproduce the reference's
    // absolute key slots and padded FlashAttention extent for this graph.
    auto *ring = ggml_view_2d(g.ctx, write, qh, g.raw_window, write->nb[1], 0);
    attention_keys = ggml_set_rows(g.ctx, g.raw_ref_k.at(layer), ring, g.raw_ref_slots);
  }
  const int64_t nkv = attention_keys->ne[1];
  auto *k = ggml_view_3d(g.ctx, attention_keys, qh, nkv, 1, attention_keys->nb[1],
                         attention_keys->nb[1] * nkv, 0);
  auto *qp = ggml_permute(g.ctx, q, 0, 2, 1, 3);  // [qh, 1 token, H]
  auto *out = ggml_flash_attn_ext(g.ctx, qp, k, k, g.raw_mask, 1.0f / std::sqrt((float)qh), 0.0f, 0.0f);
  ggml_flash_attn_ext_add_sinks(out, sinks);
  ggml_prec_set_acc(out, GGML_PREC_F32);
  if (dsv41_trace::directory() && dsv41_trace::selected_layer() == layer) {
    mark_trace(g, "raw-swa-q-rope", layer, ggml_cont(g.ctx, qp));
    mark_trace(g, "raw-swa-keys", layer, ggml_cast(g.ctx, k, GGML_TYPE_F32));
    mark_trace(g, "raw-swa-mask", layer, ggml_cast(g.ctx, g.raw_mask, GGML_TYPE_F32));
    mark_trace(g, "raw-swa-context", layer, out);
  }
  out = ggml_reshape_3d(g.ctx, out, qh, g.H, 1);
  out = ggml_rope_ext_back(g.ctx, out, g.raw_pos, nullptr, g.qk_rope, GGML_ROPE_TYPE_NORMAL, 0,
                           freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
  out = ggml_rope_set_offset(out, g.qk_nope);
  (void)c;
  return ggml_reshape_1d(g.ctx, out, (int64_t)qh * g.H);
}

// ggml's CUDA flash attention takes head size 512 only with a KV length that
// is a multiple of 256 (else the scheduler runs it on the CPU). KV buffers
// are padded to that; padding rows stay zero and are masked with -inf.
inline int fattn_kv_pad(int n) { return (n + 255) / 256 * 256; }

// RoPE on the tail of every row with the compressed layers' YaRN settings.
ggml_tensor *comp_rope(DecodeGraph &g, ggml_tensor *t, ggml_tensor *pos, int n_offs, bool back) {
  const auto &c = g.engine->model_file.architecture_config;
  const float attn = dsv41_rope::ggml_attn_factor(c.rope_ext_factor, c.rope_freq_scale);
  const float bf = c.rope_ext_factor != 0.0f ? 32.0f : 0.0f;
  const float bs = c.rope_ext_factor != 0.0f ? 1.0f : 0.0f;
  t = back ? ggml_rope_ext_back(g.ctx, t, pos, nullptr, g.qk_rope, GGML_ROPE_TYPE_NORMAL,
                                c.rope_n_ctx_orig, c.dsv4_compress_rope_freq_base,
                                c.rope_freq_scale, c.rope_ext_factor, attn, bf, bs)
           : ggml_rope_ext(g.ctx, t, pos, nullptr, g.qk_rope, GGML_ROPE_TYPE_NORMAL,
                           c.rope_n_ctx_orig, c.dsv4_compress_rope_freq_base,
                           c.rope_freq_scale, c.rope_ext_factor, attn, bf, bs);
  return ggml_rope_set_offset(t, n_offs);
}

// KV-source layer: this token's compressor rows, the pooled latent once a
// block completes, and its indexer key and compressed key (row `cap` when
// the block is still open) -- the owns_kv branch of dsv41_attention_impl.
bool build_comp_commit(DecodeGraph &g, const QkvNodes &n, const std::string &p, int layer) {
  const auto &c = g.engine->model_file.architecture_config;
  auto &cs = g.comp_src.at(layer);
  const int qh = g.qk_nope + g.qk_rope, ikd = c.dsv4_indexer_key_length;
  auto *wkv = weight(g, p + "attn_compressor_kv.weight");
  auto *wnorm = weight(g, p + "attn_compressor_norm.weight");
  auto *wik = weight(g, p + "indexer.attn_k.weight");
  auto *wikn = weight(g, p + "indexer.k_norm.weight");
  if (!wkv || !wnorm || !wik || !wikn) return false;
  auto *ckv = ggml_mul_mat(g.ctx, wkv, n.normed);  // [qh, 1]
  ggml_tensor *latent = nullptr;
  if (cs.ratio == 1) {
    latent = ckv;
  } else {
    auto *wgate = weight(g, p + "attn_compressor_gate.weight");
    if (!wgate) return false;
    auto *cg = ggml_mul_mat(g.ctx, wgate, n.normed);
    auto *pkv = ggml_set_rows(g.ctx, cs.pend_kv, ckv, cs.pend_slot);
    auto *psc = ggml_set_rows(g.ctx, cs.pend_score, cg, cs.pend_slot);
    wb_stage(g, ckv, g.wb32, cs.wb_pkv);
    wb_stage(g, cg, g.wb32, cs.wb_psc);
    // softmax over the ratio slots per dimension, then the weighted sum
    auto *kvT = ggml_cont(g.ctx, ggml_transpose(g.ctx, pkv));  // [ratio, qh]
    auto *w = ggml_soft_max(g.ctx, ggml_cont(g.ctx, ggml_transpose(g.ctx, psc)));
    latent = ggml_sum_rows(g.ctx, ggml_mul(g.ctx, kvT, w));  // [1, qh]
    latent = ggml_reshape_2d(g.ctx, latent, qh, 1);
  }
  latent = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, latent, c.eps), wnorm);
  // indexer key: RoPE-free latent -> attn_k -> k_norm -> RoPE on its tail
  auto *ik = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, ggml_mul_mat(g.ctx, wik, latent), c.eps), wikn);
  ik = kvq(
      g, comp_rope(g, ggml_reshape_3d(g.ctx, ik, ikd, 1, 1), cs.commit_pos, ikd - g.qk_rope, false),
      g.engine->dsv41_kv_index_format);
  if (!ik) return false;
  cs.ikeys_cur = ggml_set_rows(g.ctx, cs.ikeys, ggml_reshape_2d(g.ctx, ik, ikd, 1), cs.commit_row);
  auto *key = kvq(
      g, comp_rope(g, ggml_reshape_3d(g.ctx, latent, qh, 1, 1), cs.commit_pos, g.qk_nope, false),
      g.engine->dsv41_kv_compressed_format);
  if (!key) return false;
  cs.keys_cur = ggml_set_rows(g.ctx, cs.keys, ggml_reshape_2d(g.ctx, key, qh, 1), cs.commit_row);
  ggml_build_forward_expand(g.graph, cs.ikeys_cur);
  ggml_build_forward_expand(g.graph, cs.keys_cur);
  wb_stage(g, ik, g.wb32, cs.wb_ikey);
  wb_stage(g, key, g.wb16, cs.wb_key);
  return true;
}

void wb_stage_n(DecodeGraph &g, ggml_tensor *src, ggml_tensor *stage, int row);

// Mirrored KV source: this token's committed rows come from the range that owns the source (host input) and are
// written, staged and kept as build_comp_commit / build_comp_commit_n write the owner's rows. Ratio 1 only (no
// pending compressor state; dsv41_layer_range.hpp).
void build_comp_mirror(DecodeGraph &g, DecodeGraph::CompSource &cs) {
  if (cs.keys_cur) return;
  auto *keys = cs.keys, *ikeys = cs.ikeys;
  if (g.S > 1) {  // per-pass copies, as build_comp_commit_n
    ikeys = ggml_cpy(g.ctx, cs.ikeys, ggml_dup_tensor(g.ctx, cs.ikeys));
    keys = ggml_cpy(g.ctx, cs.keys, ggml_dup_tensor(g.ctx, cs.keys));
  }
  cs.ikeys_cur = ggml_set_rows(g.ctx, ikeys, cs.mirror_ikey, cs.commit_row);
  cs.keys_cur = ggml_set_rows(g.ctx, keys, cs.mirror_key, cs.commit_row);
  if (g.S == 1) {
    ggml_build_forward_expand(g.graph, cs.ikeys_cur);
    ggml_build_forward_expand(g.graph, cs.keys_cur);
    wb_stage(g, cs.mirror_ikey, g.wb32, cs.wb_ikey);
    wb_stage(g, cs.mirror_key, g.wb16, cs.wb_key);
  } else {
    wb_stage_n(g, cs.mirror_ikey, g.wb32, cs.wb_ikey);
    wb_stage_n(g, cs.mirror_key, g.wb16, cs.wb_key);
  }
}

// Index-source layer: Lightning-indexer scores over the source's visible
// indexer keys, sum_h relu(q_h . k) * w_h * scale, and the top-k blocks
// (shared by the following layers until the next index source).
bool build_indexer(DecodeGraph &g, const QkvNodes &n, const std::string &p, int layer) {
  const auto &c = g.engine->model_file.architecture_config;
  const int ks = g.engine->dsv41_kv_source_for_layer[(size_t)layer];
  auto &cs = g.comp_src.at(ks);
  const int ikd = c.dsv4_indexer_key_length, ih = c.dsv4_indexer_head_count;
  auto *wq = weight(g, p + "indexer.attn_q_b.weight");
  auto *ww = weight(g, p + "indexer.proj.weight");
  if (!wq || !ww || !cs.ikeys_cur) return false;
  auto *iq = ggml_reshape_3d(g.ctx, ggml_mul_mat(g.ctx, wq, n.qlr), ikd, ih, 1);
  iq = index_query(g, comp_rope(g, iq, g.raw_pos, ikd - g.qk_rope, false));
  if (!iq) return false;
  iq = ggml_reshape_2d(g.ctx, iq, ikd, ih);
  auto *iw = ggml_reshape_2d(g.ctx, ggml_mul_mat(g.ctx, ww, n.normed), 1, ih);
  const float scale = 1.0f / std::sqrt(float(ikd * ih));
  const bool reference_indexer = (cs.ratio == 2 ||
      (cs.ratio == 1 && std::getenv("ZEROMOE_DSV41_REFERENCE_RATIO1"))) &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_DECODE_INDEXER") &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_DECODE_COMP_LAYOUT");
  ggml_tensor *sc = nullptr;
  ggml_tensor *sel = nullptr;
  if (reference_indexer) {
    auto *keys = ggml_reshape_3d(g.ctx, ggml_cast(g.ctx, cs.ikeys_cur, GGML_TYPE_F16),
                                 ikd, 1, cs.cap + 1);
    auto *scaled_weights = ggml_scale(g.ctx, ggml_reshape_2d(g.ctx, iw, ih, 1), scale);
    sc = ggml_lightning_indexer(g.ctx, iq, keys, scaled_weights,
                                ggml_cast(g.ctx, cs.vis_mask, GGML_TYPE_F16));
    // The compressed attention layout sorts IDs before gathering the keys.
    sel = ggml_cont(g.ctx, ggml_top_k(g.ctx, sc, g.comp_topk));
  } else {
    sc = ggml_mul_mat(g.ctx, cs.ikeys_cur, iq);
    sc = ggml_mul(g.ctx, ggml_relu(g.ctx, sc), iw);
    sc = ggml_sum_rows(g.ctx, ggml_cont(g.ctx, ggml_transpose(g.ctx, sc)));
    sc = ggml_scale(g.ctx, ggml_reshape_2d(g.ctx, sc, cs.cap + 1, 1), scale);
    sc = ggml_add(g.ctx, sc, cs.vis_mask);
    // Keep the gathered order deterministic, including in the verify path.
    sel = ggml_cont(g.ctx, ggml_argsort_top_k(g.ctx, sc, g.comp_topk));
  }
  if (dsv41_trace::directory() && dsv41_trace::selected_layer() == layer) {
    mark_trace(g, "idx-query", layer, iq);
    mark_trace(g, "idx-keys", layer, ggml_cont(g.ctx, cs.ikeys_cur));
    mark_trace(g, "idx-weights", layer, iw);
    mark_trace(g, "idx-score", layer, sc);
  }
  if (std::getenv("ZEROMOE_DSV41_REFERENCE_SHORT_ATTN") &&
      g.raw_window == 128 && g.comp_topk < 256) {
    auto *order = ggml_argsort(g.ctx, ggml_cast(g.ctx, sel, GGML_TYPE_F32), GGML_SORT_ORDER_ASC);
    sel = ggml_reshape_2d(g.ctx,
        ggml_get_rows(g.ctx, ggml_reshape_3d(g.ctx, sel, 1, g.comp_topk, 1), order),
        g.comp_topk, 1);
  }
  g.sel_of_index[layer] = sel;
  g.selmask_of_index[layer] = ggml_reshape_2d(g.ctx,
      ggml_get_rows(g.ctx, ggml_reshape_2d(g.ctx, cs.vis_mask, 1, cs.cap + 1), sel),
      g.comp_topk, 1);
  return true;
}

// Compressed-layer attention: window K (ring rows) followed by the gathered
// top-k compressed keys in one F16 buffer, flash attention with sinks, and
// the inverse RoPE -- the device form of dsv41_attention_impl's head loop.
ggml_tensor *build_comp_attention(DecodeGraph &g, const QkvNodes &n, const std::string &p, int layer) {
  const int ks = g.engine->dsv41_kv_source_for_layer[(size_t)layer];
  const int is = g.engine->dsv41_index_source_for_layer[(size_t)layer];
  auto &cs = g.comp_src.at(ks);
  auto sel_it = g.sel_of_index.find(is);
  auto *sinks = weight(g, p + "attn_sinks.weight");
  if (sel_it == g.sel_of_index.end() || !sinks || !cs.keys_cur) return nullptr;
  const int qh = g.qk_nope + g.qk_rope, W = g.raw_window, K = g.comp_topk;
  ggml_tensor *kall = g.comp_kall.at(layer);
  auto *q = comp_rope(g, ggml_reshape_3d(g.ctx, n.q, qh, g.H, 1), g.raw_pos, g.qk_nope, false);
  auto *kv =
      kvq(g, comp_rope(g, ggml_reshape_3d(g.ctx, n.kv, qh, 1, 1), g.raw_pos, g.qk_nope, false),
          g.engine->dsv41_kv_window_format);
  if (!kv) return nullptr;
  auto *w1 = ggml_set_rows(g.ctx, kall, ggml_reshape_2d(g.ctx, kv, qh, 1), g.raw_slot);
  wb_stage(g, kv, g.wb16, g.wb_win.at(layer));
  const bool reference_layout = (cs.ratio == 2 ||
      (cs.ratio == 1 && std::getenv("ZEROMOE_DSV41_REFERENCE_RATIO1"))) &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_DECODE_COMP_LAYOUT");
  auto *ids = sel_it->second;
  auto *selected_mask = g.selmask_of_index.at(is);
  ggml_tensor *k = nullptr;
  ggml_tensor *mf = nullptr;
  if (reference_layout) {
    if (!g.raw_ref_rows || !g.raw_ref_slots || !g.raw_mask) {
      LOG_ERROR("[GGML-DSV41-DECODE] reference compressed layout requires the reference raw SWA view\n");
      return nullptr;
    }
    ggml_build_forward_expand(g.graph, w1);
    auto *ring = ggml_view_2d(g.ctx, w1, qh, W, w1->nb[1], 0);
    auto *absolute = ggml_fill(g.ctx, ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16,
                                                       qh, g.raw_ref_rows), 0.0f);
    auto *raw = ggml_set_rows(g.ctx, absolute, ring, g.raw_ref_slots);
    auto *ids_f32 = ggml_reshape_2d(g.ctx, ggml_cast(g.ctx, ids, GGML_TYPE_F32), 1, K);
    auto *order = ggml_argsort(g.ctx, ggml_reshape_1d(g.ctx, ids_f32, K), GGML_SORT_ORDER_ASC);
    ids = ggml_cast(g.ctx, ggml_reshape_1d(g.ctx, ggml_get_rows(g.ctx, ids_f32, order), K), GGML_TYPE_I32);
    selected_mask = ggml_reshape_1d(g.ctx, ggml_get_rows(g.ctx,
        ggml_reshape_2d(g.ctx, selected_mask, 1, K), order), K);
    auto *gathered = ggml_cast(g.ctx, ggml_get_rows(g.ctx, cs.keys_cur, ids), GGML_TYPE_F16);
    k = ggml_concat(g.ctx, raw, gathered, 1);
    mf = ggml_concat(g.ctx, ggml_cast(g.ctx, g.raw_mask, GGML_TYPE_F32), selected_mask, 0);
  } else {
    auto *gathered = ggml_get_rows(g.ctx, cs.keys_cur, ids);
    auto *w2 = ggml_set_rows(g.ctx, w1, gathered, g.sel_rows);
    ggml_build_forward_expand(g.graph, w2);
    const int64_t nkv = kall->ne[1];
    k = ggml_view_3d(g.ctx, w2, qh, nkv, 1, w2->nb[1], w2->nb[1] * nkv, 0);
    mf = ggml_concat(g.ctx, g.win_mask_f32, selected_mask, 0);
    if (g.comp_pad_mask) mf = ggml_concat(g.ctx, mf, g.comp_pad_mask, 0);
  }
  if (!reference_layout && std::getenv("ZEROMOE_DSV41_REFERENCE_SHORT_ATTN") && W == 128 && K < 256) {
    auto *raw = ggml_view_3d(g.ctx, k, qh, W, 1, k->nb[1], k->nb[2], 0);
    auto *comp = ggml_view_3d(g.ctx, k, qh, K, 1, k->nb[1], k->nb[2], W * k->nb[1]);
    auto *raw_pad = ggml_fill(g.ctx, ggml_new_tensor_3d(g.ctx, GGML_TYPE_F16, qh, 256 - W, 1), 0.0f);
    auto *comp_pad = ggml_fill(g.ctx, ggml_new_tensor_3d(g.ctx, GGML_TYPE_F16, qh, 256 - K, 1), 0.0f);
    k = ggml_concat(g.ctx, ggml_concat(g.ctx, raw, raw_pad, 1),
                    ggml_concat(g.ctx, comp, comp_pad, 1), 1);
    auto *raw_mask_pad = ggml_fill(g.ctx, ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 256 - W, 1), -INFINITY);
    auto *comp_mask_pad = ggml_fill(g.ctx, ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 256 - K, 1), -INFINITY);
    mf = ggml_concat(g.ctx, ggml_concat(g.ctx, g.win_mask_f32, raw_mask_pad, 0),
                     ggml_concat(g.ctx, g.selmask_of_index.at(is), comp_mask_pad, 0), 0);
  }
  const bool selected_trace = dsv41_trace::directory() && dsv41_trace::selected_layer() == layer;
  if (selected_trace || (layer == 4 && std::getenv("ZEROMOE_DSV41_TRACE_COMP_DETAIL"))) {
    mark_trace(g, "comp-q-rot", layer, ggml_cont(g.ctx, q));
    mark_trace(g, "comp-kv-rot", layer, ggml_cont(g.ctx, kv));
    mark_trace(g, "comp-all-keys", layer, ggml_cast(g.ctx, k, GGML_TYPE_F32));
    mark_trace(g, "comp-mask", layer, ggml_cont(g.ctx, mf));
    mark_trace(g, "comp-selected-ids", layer, ggml_cast(g.ctx, ids, GGML_TYPE_F32));
  }
  auto *mask = ggml_cast(g.ctx, mf, GGML_TYPE_F16);
  auto *qp = ggml_permute(g.ctx, q, 0, 2, 1, 3);
  auto *out = ggml_flash_attn_ext(g.ctx, qp, k, k, mask, 1.0f / std::sqrt((float)qh), 0.0f, 0.0f);
  ggml_flash_attn_ext_add_sinks(out, sinks);
  ggml_prec_set_acc(out, GGML_PREC_F32);
  out = comp_rope(g, ggml_reshape_3d(g.ctx, out, qh, g.H, 1), g.raw_pos, g.qk_nope, true);
  if (selected_trace || std::getenv("ZEROMOE_DSV41_REFERENCE_SHORT_ATTN"))
    mark_trace(g, "attn-ctx", layer, out);
  return ggml_reshape_1d(g.ctx, out, (int64_t)qh * g.H);
}

// ---- multi-token decode (verify) attention, S > 1 ----
// Each query j (position pos+j) must see exactly the state a sequential S=1
// decode would: the window ring after tokens 0..j were written, and the
// compressed keys committed up to its own position. The persistent device
// state is read only; verify_commit writes the accepted rows afterwards.

// Copy token t's rows [ne0, S] into rows [row*S, row*S+S) of a staging buffer.
void wb_stage_n(DecodeGraph &g, ggml_tensor *src, ggml_tensor *stage, int row) {
  auto *s2 = ggml_reshape_2d(g.ctx, ggml_cont(g.ctx, src), src->ne[0], g.S);
  auto *dst = ggml_view_2d(g.ctx, stage, s2->ne[0], g.S, stage->nb[1], (size_t)row * g.S * stage->nb[1]);
  ggml_build_forward_expand(g.graph, ggml_cpy(g.ctx, s2, dst));
}

// Per-query keys [qh, rows, 1, S]: S copies of `keys` (a ring of W rows first)
// with batch token t's roped key written into copy j for t <= j (ring_idx).
ggml_tensor *verify_window_keys(DecodeGraph &g, ggml_tensor *keys, ggml_tensor *kv) {
  const int qh = g.qk_nope + g.qk_rope;
  auto *base = ggml_repeat_4d(g.ctx, keys, keys->ne[0], keys->ne[1], 1, g.S);
  auto *rows = ggml_repeat_4d(g.ctx, ggml_reshape_4d(g.ctx, ggml_cont(g.ctx, kv), qh, g.S, 1, 1), qh, g.S, 1, g.S);
  return ggml_set_rows(g.ctx, base, rows, g.ring_idx);
}

ggml_tensor *build_raw_swa_attention_n(DecodeGraph &g, const QkvNodes &n, const std::string &p, int layer) {
  auto it = g.raw_k.find(layer);
  auto *sinks = weight(g, p + "attn_sinks.weight");
  if (it == g.raw_k.end() || !sinks || !g.raw_pos || !g.raw_mask || !g.ring_idx) return nullptr;
  const int qh = g.qk_nope + g.qk_rope;
  const float freq_base = g.engine->model_file.get_config_float("rope.freq_base", 10000.0f);
  auto rope = [&](ggml_tensor *t, bool back) {
    t = back ? ggml_rope_ext_back(g.ctx, t, g.raw_pos, nullptr, g.qk_rope, GGML_ROPE_TYPE_NORMAL, 0, freq_base,
                                  1.0f, 0.0f, 1.0f, 0.0f, 0.0f)
             : ggml_rope_ext(g.ctx, t, g.raw_pos, nullptr, g.qk_rope, GGML_ROPE_TYPE_NORMAL, 0, freq_base, 1.0f,
                             0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_rope_set_offset(t, g.qk_nope);
  };
  auto *q = rope(ggml_reshape_3d(g.ctx, n.q, qh, g.H, g.S), false);
  auto *kv = kvq(g, rope(ggml_reshape_3d(g.ctx, n.kv, qh, 1, g.S), false),
                 g.engine->dsv41_kv_window_format);
  if (!kv) return nullptr;
  wb_stage_n(g, kv, g.wb16, g.wb_win.at(layer));
  auto *k = verify_window_keys(g, it->second, kv);                                   // [qh, rows, 1, S]
  auto *qp = ggml_permute(g.ctx, ggml_reshape_4d(g.ctx, q, qh, g.H, 1, g.S), 0, 2, 1, 3);  // [qh, 1, H, S]
  auto *out = ggml_flash_attn_ext(g.ctx, qp, k, k, g.raw_mask, 1.0f / std::sqrt((float)qh), 0.0f, 0.0f);
  ggml_flash_attn_ext_add_sinks(out, sinks);
  ggml_prec_set_acc(out, GGML_PREC_F32);
  out = rope(ggml_reshape_3d(g.ctx, out, qh, g.H, g.S), true);
  return ggml_reshape_2d(g.ctx, out, (int64_t)qh * g.H, g.S);
}

bool build_comp_commit_n(DecodeGraph &g, const QkvNodes &n, const std::string &p, int layer) {
  const auto &c = g.engine->model_file.architecture_config;
  auto &cs = g.comp_src.at(layer);
  const int qh = g.qk_nope + g.qk_rope, ikd = c.dsv4_indexer_key_length, S = g.S;
  auto *wkv = weight(g, p + "attn_compressor_kv.weight");
  auto *wnorm = weight(g, p + "attn_compressor_norm.weight");
  auto *wik = weight(g, p + "indexer.attn_k.weight");
  auto *wikn = weight(g, p + "indexer.k_norm.weight");
  if (!wkv || !wnorm || !wik || !wikn) return false;
  auto *ckv = ggml_mul_mat(g.ctx, wkv, n.normed);  // [qh, S]
  ggml_tensor *latent = ckv;
  if (cs.ratio > 1) {
    auto *wgate = weight(g, p + "attn_compressor_gate.weight");
    if (!wgate || !cs.pair_idx) return false;
    auto *cg = ggml_mul_mat(g.ctx, wgate, n.normed);
    wb_stage_n(g, ckv, g.wb32, cs.wb_pkv);
    wb_stage_n(g, cg, g.wb32, cs.wb_psc);
    // Rows by position: the persistent pending rows (slot p % r for positions
    // before the pass), then the batch rows; pair_idx picks each completing
    // token's r rows in slot order, as the S=1 pending buffer holds them.
    auto *pkv = ggml_get_rows(g.ctx, ggml_concat(g.ctx, cs.pend_kv, ckv, 1), cs.pair_idx);   // [qh, r*S]
    auto *psc = ggml_get_rows(g.ctx, ggml_concat(g.ctx, cs.pend_score, cg, 1), cs.pair_idx);
    auto *kvT = ggml_cont(g.ctx, ggml_permute(g.ctx, ggml_reshape_3d(g.ctx, pkv, qh, cs.ratio, S), 1, 0, 2, 3));
    auto *w = ggml_soft_max(g.ctx,
        ggml_cont(g.ctx, ggml_permute(g.ctx, ggml_reshape_3d(g.ctx, psc, qh, cs.ratio, S), 1, 0, 2, 3)));
    latent = ggml_reshape_2d(g.ctx, ggml_sum_rows(g.ctx, ggml_mul(g.ctx, kvT, w)), qh, S);  // [ratio,qh,S] -> [qh,S]
  }
  latent = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, latent, c.eps), wnorm);
  auto *ik = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, ggml_mul_mat(g.ctx, wik, latent), c.eps), wikn);
  ik = kvq(
      g, comp_rope(g, ggml_reshape_3d(g.ctx, ik, ikd, 1, S), cs.commit_pos, ikd - g.qk_rope, false),
      g.engine->dsv41_kv_index_format);
  if (!ik) return false;
  auto *key = kvq(
      g, comp_rope(g, ggml_reshape_3d(g.ctx, latent, qh, 1, S), cs.commit_pos, g.qk_nope, false),
      g.engine->dsv41_kv_compressed_format);
  if (!key) return false;
  // Per-pass copies: later queries see earlier batch keys; visibility masks
  // keep every query from seeing blocks completed after its own position.
  auto *ikeys = ggml_cpy(g.ctx, cs.ikeys, ggml_dup_tensor(g.ctx, cs.ikeys));
  auto *keys = ggml_cpy(g.ctx, cs.keys, ggml_dup_tensor(g.ctx, cs.keys));
  cs.ikeys_cur = ggml_set_rows(g.ctx, ikeys, ggml_reshape_2d(g.ctx, ik, ikd, S), cs.commit_row);
  cs.keys_cur = ggml_set_rows(g.ctx, keys, ggml_reshape_2d(g.ctx, key, qh, S), cs.commit_row);
  wb_stage_n(g, ik, g.wb32, cs.wb_ikey);
  wb_stage_n(g, key, g.wb16, cs.wb_key);
  return true;
}

bool build_indexer_n(DecodeGraph &g, const QkvNodes &n, const std::string &p, int layer) {
  const auto &c = g.engine->model_file.architecture_config;
  auto &cs = g.comp_src.at(g.engine->dsv41_kv_source_for_layer[(size_t)layer]);
  const int ikd = c.dsv4_indexer_key_length, ih = c.dsv4_indexer_head_count, S = g.S;
  auto *wq = weight(g, p + "indexer.attn_q_b.weight");
  auto *ww = weight(g, p + "indexer.proj.weight");
  if (!wq || !ww || !cs.ikeys_cur) return false;
  auto *iq = index_query(
      g, comp_rope(g, ggml_reshape_3d(g.ctx, ggml_mul_mat(g.ctx, wq, n.qlr), ikd, ih, S), g.raw_pos,
                   ikd - g.qk_rope, false));  // [ikd, ih, S]
  if (!iq) return false;
  auto *iw = ggml_reshape_3d(g.ctx, ggml_mul_mat(g.ctx, ww, n.normed), 1, ih, S);
  auto *sc = ggml_mul_mat(g.ctx, cs.ikeys_cur, ggml_reshape_2d(g.ctx, iq, ikd, (int64_t)ih * S));
  sc = ggml_mul(g.ctx, ggml_relu(g.ctx, ggml_reshape_3d(g.ctx, sc, cs.cap + 1, ih, S)), iw);
  sc = ggml_sum_rows(g.ctx, ggml_cont(g.ctx, ggml_permute(g.ctx, sc, 1, 0, 2, 3)));  // [1, cap+1, S]
  sc = ggml_scale(g.ctx, ggml_reshape_2d(g.ctx, sc, cs.cap + 1, S), 1.0f / std::sqrt((float)(ikd * ih)));
  sc = ggml_add(g.ctx, sc, cs.vis_mask);
  auto *sel = ggml_cont(g.ctx, ggml_argsort_top_k(g.ctx, sc, g.comp_topk));  // I32 [topk, S], fixed order (see the S=1 indexer)
  g.sel_of_index[layer] = sel;
  g.selmask_of_index[layer] = ggml_reshape_2d(g.ctx,
      ggml_get_rows(g.ctx, ggml_reshape_3d(g.ctx, cs.vis_mask, 1, cs.cap + 1, S), sel), g.comp_topk, S);
  return true;
}

ggml_tensor *build_comp_attention_n(DecodeGraph &g, const QkvNodes &n, const std::string &p, int layer) {
  const int ks = g.engine->dsv41_kv_source_for_layer[(size_t)layer];
  const int is = g.engine->dsv41_index_source_for_layer[(size_t)layer];
  auto &cs = g.comp_src.at(ks);
  auto sel_it = g.sel_of_index.find(is);
  auto *sinks = weight(g, p + "attn_sinks.weight");
  if (sel_it == g.sel_of_index.end() || !sinks || !cs.keys_cur) return nullptr;
  const int qh = g.qk_nope + g.qk_rope, K = g.comp_topk, S = g.S;
  ggml_tensor *kall = g.comp_kall.at(layer);
  auto *q = comp_rope(g, ggml_reshape_3d(g.ctx, n.q, qh, g.H, S), g.raw_pos, g.qk_nope, false);
  auto *kv =
      kvq(g, comp_rope(g, ggml_reshape_3d(g.ctx, n.kv, qh, 1, S), g.raw_pos, g.qk_nope, false),
          g.engine->dsv41_kv_window_format);
  if (!kv) return nullptr;
  wb_stage_n(g, kv, g.wb16, g.wb_win.at(layer));
  auto *k = verify_window_keys(g, kall, kv);  // window rows; the scratch row W is overwritten below
  auto *gathered = ggml_get_rows(g.ctx, cs.keys_cur, ggml_reshape_1d(g.ctx, sel_it->second, (int64_t)K * S));
  k = ggml_set_rows(g.ctx, k, ggml_reshape_4d(g.ctx, gathered, qh, K, 1, S), g.sel_rows);
  const int64_t nkv = kall->ne[1];
  auto *mf = ggml_concat(g.ctx, g.win_mask_f32, g.selmask_of_index.at(is), 0);  // [W + K, S]
  if (g.comp_pad_mask) mf = ggml_concat(g.ctx, mf, g.comp_pad_mask, 0);
  auto *mask = ggml_cast(g.ctx, ggml_reshape_4d(g.ctx, mf, nkv, 1, 1, S), GGML_TYPE_F16);
  auto *qp = ggml_permute(g.ctx, ggml_reshape_4d(g.ctx, q, qh, g.H, 1, S), 0, 2, 1, 3);
  auto *out = ggml_flash_attn_ext(g.ctx, qp, k, k, mask, 1.0f / std::sqrt((float)qh), 0.0f, 0.0f);
  ggml_flash_attn_ext_add_sinks(out, sinks);
  ggml_prec_set_acc(out, GGML_PREC_F32);
  out = comp_rope(g, ggml_reshape_3d(g.ctx, out, qh, g.H, S), g.raw_pos, g.qk_nope, true);
  return ggml_reshape_2d(g.ctx, out, (int64_t)qh * g.H, S);
}

ggml_tensor *attention_n(DecodeGraph &g, ggml_tensor *cur, int layer) {
  const auto &c = g.engine->model_file.architecture_config;
  const auto &eng = *g.engine;
  const std::string p = "blk." + std::to_string(layer) + ".";
  QkvNodes n;
  if (!build_qkv(g, cur, p, n)) return nullptr;
  ggml_tensor *context = nullptr;
  if (c.dsv4_compress_ratios[(size_t)layer] == 0) {
    if (g.raw_k.count(layer)) context = build_raw_swa_attention_n(g, n, p, layer);
  } else if (g.comp_kall.count(layer)) {
    if (eng.dsv41_kv_source_for_layer[(size_t)layer] == layer && !build_comp_commit_n(g, n, p, layer))
      return nullptr;
    if (auto &cs = g.comp_src.at(eng.dsv41_kv_source_for_layer[(size_t)layer]); cs.mirrored) build_comp_mirror(g, cs);
    if (eng.dsv41_index_source_for_layer[(size_t)layer] == layer && !build_indexer_n(g, n, p, layer))
      return nullptr;
    context = build_comp_attention_n(g, n, p, layer);
  }
  if (!context) {
    LOG_ERROR("[GGML-DSV41-VERIFY] layer %d has no device attention state; a verify graph needs it on every layer\n",
              layer);
    return nullptr;
  }
  return build_grouped_outproj(g, context, p);
}

ggml_tensor *attention(DecodeGraph &g, ggml_tensor *cur, int layer) {
  if (g.S > 1) return attention_n(g, cur, layer);
  auto *site = &g.sites[layer];
  const auto &c = g.engine->model_file.architecture_config;
  const int ratio = (int)c.dsv4_compress_ratios[(size_t)layer];
  const std::string p = "blk." + std::to_string(layer) + ".";
  const bool ggml_proj = v41_grouped_outproj_gpu_enabled();
  if (ratio == 0) {
    if (ggml_proj && g.raw_k.count(layer)) {
      QkvNodes n;
      if (!build_qkv(g, cur, p, n)) return nullptr;
      mark_trace(g, "attn-input", layer, cur);
      mark_trace(g, "attn-norm", layer, n.normed);
      mark_trace(g, "q-lora", layer, n.qlr);
      mark_trace(g, "query", layer, n.q);
      mark_trace(g, "raw-kv", layer, n.kv);
      auto *context = build_raw_swa_attention(g, n, p, layer);
      auto *out = context ? build_grouped_outproj(g, context, p) : nullptr;
      if (!out) return nullptr;
      if (std::getenv("ZEROMOE_DSV41_TRACE_COMP_DETAIL"))
        mark_trace(g, "attn-ctx", layer, context);
      mark_trace(g, "attn-out-projected", layer, out);
      return out;
    }
    // Host path: dsv4_attention_gguf owns the projections, the window cache
    // and the grouped output projection.
    kv_formats_warn_host_attention(g, layer);
    auto *out = ggml_map_custom1(g.ctx, cur, swa_node, 1, site);
    if (!out) return nullptr;
    ggml_backend_sched_set_tensor_backend(g.sched, out, g.cpu);
    mark_trace(g, "attn-out-projected", layer, out);
    return out;
  }

  if (ggml_proj && g.comp_kall.count(layer)) {
    QkvNodes n;
    if (!build_qkv(g, cur, p, n)) return nullptr;
    mark_trace(g, "attn-input", layer, cur);
    mark_trace(g, "attn-norm", layer, n.normed);
    mark_trace(g, "q-lora", layer, n.qlr);
    mark_trace(g, "query", layer, n.q);
    mark_trace(g, "raw-kv", layer, n.kv);
    const auto &eng = *g.engine;
    if (eng.dsv41_kv_source_for_layer[(size_t)layer] == layer &&
        !build_comp_commit(g, n, p, layer)) return nullptr;
    if (auto &cs = g.comp_src.at(eng.dsv41_kv_source_for_layer[(size_t)layer]); cs.mirrored) build_comp_mirror(g, cs);
    if (eng.dsv41_index_source_for_layer[(size_t)layer] == layer &&
        !build_indexer(g, n, p, layer)) return nullptr;
    auto *context = build_comp_attention(g, n, p, layer);
    auto *out = context ? build_grouped_outproj(g, context, p) : nullptr;
    if (!out) return nullptr;
    mark_trace(g, "attn-out-projected", layer, out);
    return out;
  }

  // Compressed layers: projections on the device, the stateful compressed
  // cache / indexer / head attention in the host context node.
  kv_formats_warn_host_attention(g, layer);
  const auto *qa = resident(*g.engine, p + "attn_q_a.weight");
  if (!qa || qa->meta.shape.size() < 2) return nullptr;
  const int ql = (int)qa->meta.shape[1];
  const int qh = g.qk_nope + g.qk_rope;
  const int query_n = g.H * qh;
  const int64_t qkv_n = (int64_t)g.D + ql + query_n + qh;
  if (!weight(g, p + "attn_q_b.weight")) return nullptr;
  ggml_tensor *qkv = nullptr;
  ggml_tensor *pre = nullptr;  // compressor / indexer projections for the context node
  if (ggml_proj) {
    if (layer == g.layer_hi - 1 || layer == g.n_layers - 1)
      LOG_INFO("[GGML-DSV41-DECODE] compressed-layer projections use ggml MUL_MAT; raw-SWA layers on device: %zu\n",
               g.raw_k.size());
    QkvNodes n;
    if (!build_qkv(g, cur, p, n)) return nullptr;
    qkv = ggml_concat(g.ctx, ggml_concat(g.ctx, ggml_concat(g.ctx, n.normed, n.qlr, 0), n.q, 0), n.kv, 0);
    if (qkv) qkv = ggml_reshape_1d(g.ctx, qkv, qkv_n);
    // Per-token compressor and indexer projections, consumed by the context
    // node instead of projecting on the host.
    const auto &eng = *g.engine;
    const bool owns_kv = layer < (int)eng.dsv41_kv_source_for_layer.size() &&
                         eng.dsv41_kv_source_for_layer[(size_t)layer] == layer;
    const bool owns_index = layer < (int)eng.dsv41_index_source_for_layer.size() &&
                            eng.dsv41_index_source_for_layer[(size_t)layer] == layer;
    std::vector<ggml_tensor *> parts;
    int off = 0;
    auto add = [&](ggml_tensor *t, int &slot) {
      slot = off; off += (int)ggml_nelements(t);
      parts.push_back(ggml_reshape_2d(g.ctx, t, ggml_nelements(t), 1));
    };
    if (owns_kv) {
      if (auto *w = weight(g, p + "attn_compressor_kv.weight"))
        add(ggml_mul_mat(g.ctx, w, n.normed), site->pre_comp_kv);
      if (ratio > 1)
        if (auto *w = weight(g, p + "attn_compressor_gate.weight"))
          add(ggml_mul_mat(g.ctx, w, n.normed), site->pre_comp_gate);
    }
    if (owns_index) {
      auto *wq = weight(g, p + "indexer.attn_q_b.weight");
      auto *ww = weight(g, p + "indexer.proj.weight");
      if (wq && ww) {
        add(ggml_mul_mat(g.ctx, wq, n.qlr), site->pre_iq);
        add(ggml_mul_mat(g.ctx, ww, n.normed), site->pre_iw);
      }
    }
    for (auto *t : parts) pre = pre ? ggml_concat(g.ctx, pre, t, 0) : t;
  } else {
    ggml_tensor *qkv_src[] = {cur};
    qkv = ggml_custom_4d(g.ctx, GGML_TYPE_F32, qkv_n, 1, 1, 1,
                         qkv_src, 1, qkv_source_node, 1, site);
    if (qkv) ggml_backend_sched_set_tensor_backend(g.sched, qkv, g.cpu);
  }
  if (!qkv) return nullptr;
  auto *norm_ql = ggml_view_1d(g.ctx, qkv, (int64_t)g.D + ql, 0);
  auto *query = ggml_view_1d(g.ctx, qkv, query_n,
                             ((size_t)g.D + ql) * sizeof(float));
  auto *kv = ggml_view_1d(g.ctx, qkv, qh,
      ((size_t)g.D + ql + query_n) * sizeof(float));
  ggml_tensor *attn_args[] = {query, kv, norm_ql};
  ggml_tensor *out = nullptr;
  if (ggml_proj) {
    ggml_tensor *ctx_args[] = {query, kv, norm_ql, pre};
    auto *context = ggml_custom_4d(
        g.ctx, GGML_TYPE_F32, g.H * qh, 1, 1, 1, ctx_args, pre ? 4 : 3,
        compressed_context_node, 1, site);
    if (!context) return nullptr;
    ggml_backend_sched_set_tensor_backend(g.sched, context, g.cpu);
    out = build_grouped_outproj(g, context, p);
    if (!out) return nullptr;
    mark_trace(g, "attn-out-projected", layer, out);
    return out;
  }
  out = ggml_custom_4d(g.ctx, GGML_TYPE_F32, g.D, 1, 1, 1,
                       attn_args, 3, compressed_node, 1, site);
  if (!out) return nullptr;
  ggml_backend_sched_set_tensor_backend(g.sched, out, g.cpu);
  mark_trace(g, "attn-out-projected", layer, out);
  return out;
}

bool build(DecodeGraph &g) {
  const auto &c = g.engine->model_file.architecture_config;
  g.layer_attention_ms.assign((size_t)g.n_layers, {});
  g.layer_moe_ms.assign((size_t)g.n_layers, {});
  // Context and scheduler workspace are fixed for S=1, including new turns.
  const size_t context_bytes = 32ull << 20;
  if (!MemoryGuard::try_reserve_host_bytes(context_bytes)) return false;
  g.context_reservation_bytes = context_bytes;
  g.ctx = ggml_init({context_bytes, nullptr, true});
  if (!g.ctx) return false;
  g.graph = ggml_new_graph_custom(g.ctx, kDecodeNodes, false);
  if (!init_dense_arena(g)) return false;
  ggml_backend_t backends[] = {g.cuda, g.cpu, nullptr};
  int backend_count = 2;
  if (g.cache_moe_graph && g.gpu1) {
    backends[1] = g.gpu1;
    backends[2] = g.cpu;
    backend_count = 3;
  }
  // pipeline_parallel=true gives the scheduler per-backend CUDA events.  With
  // parallel=false every CPU/GPU split boundary falls back to a blocking
  // cudaStreamSynchronize before each cross-backend input copy (measured with
  // tools/cuda_sync_shim: 525 of them per decoded token, ~6 ms/token on the
  // 2026-11-08 production decode).  The Qwen decode graph uses the same
  // setting for the same reason; S=1 keeps the four copy buffers tiny.
  g.sched = ggml_backend_sched_new(backends, nullptr, backend_count,
                                   kDecodeNodes, true, true);
  if (!g.sched) return false;
  LOG_INFO("[GGML-DSV41-DECODE] scheduler pipeline_parallel=true copies=%d\n",
           ggml_backend_sched_get_n_copies(g.sched));
  g.input = host_input(g, g.ctx, GGML_TYPE_F32, {g.D, g.HC, g.S},
                        (size_t)g.D * g.HC * g.S * sizeof(float), "dsv41_decode_streams");
  if (!g.input) return false;
  g.hc_hidden_scratch.resize((size_t)g.D);
  g.logits_normed.resize((size_t)g.D);
  // Device attention state (see DecodeGraph::raw_k / comp_src).
  if (v41_grouped_outproj_gpu_enabled() && !cpu_only_mode()) {
    auto &e = *g.engine;
    const int window = e.sliding_window > 0 ? e.sliding_window : e.max_t;
    const int qh = g.qk_nope + g.qk_rope;
    const int ikd = c.dsv4_indexer_key_length;
    const int lo = std::max(0, g.layer_lo), hi = g.layer_hi;
    std::vector<int> raw_layers, comp_layers;
    bool comp_ok = window > 0 && ikd > 0 && c.dsv4_indexer_top_k > 0;
    for (int l = lo; l < hi; ++l) {
      if (l >= (int)e.KVc.size() || !e.KVc[l]) { comp_ok = false; continue; }
      if (c.dsv4_compress_ratios[(size_t)l] == 0) { raw_layers.push_back(l); continue; }
      comp_layers.push_back(l);
      const int ks = l < (int)e.dsv41_kv_source_for_layer.size() ? e.dsv41_kv_source_for_layer[(size_t)l] : -1;
      const int is = l < (int)e.dsv41_index_source_for_layer.size() ? e.dsv41_index_source_for_layer[(size_t)l] : -1;
      const bool ks_here = (ks >= lo && ks < hi) || (ks >= 0 && ks == e.dsv41_mirror_kv_source);
      if (!ks_here || is < lo || is >= hi || ks >= (int)e.dsv41_compressed.size() ||
          !e.dsv41_compressed[(size_t)ks].enabled() ||
          e.dsv41_kv_source_for_layer[(size_t)is] != ks)
        comp_ok = false;
    }
    if (!comp_ok) comp_layers.clear();
    if ((!raw_layers.empty() || !comp_layers.empty()) && window > 0) {
      const size_t raw_tensors = raw_layers.size() * (g.raw_ref_rows ? 2 : 1);
      g.raw_ctx = ggml_init({ggml_tensor_overhead() * (raw_tensors + comp_layers.size() + 64),
                             nullptr, true});
      if (!g.raw_ctx) return false;
      // A verify graph's per-query ring copies send not-yet-visible batch rows
      // to row `window`, so its rings keep at least one masked padding row.
      const int raw_rows = fattn_kv_pad(g.S > 1 ? window + 1 : window);
      for (int l : raw_layers) {
        auto *t = ggml_new_tensor_2d(g.raw_ctx, GGML_TYPE_F16, qh, raw_rows);
        ggml_set_name(t, ("dsv41_raw_k_l" + std::to_string(l)).c_str());
        g.raw_k[l] = t;
        if (g.raw_ref_rows)
          g.raw_ref_k[l] = ggml_new_tensor_2d(g.raw_ctx, GGML_TYPE_F16, qh, g.raw_ref_rows);
      }
      g.comp_topk = c.dsv4_indexer_top_k;
      for (int l : comp_layers) {
        const int ks = e.dsv41_kv_source_for_layer[(size_t)l];
        if (!g.comp_src.count(ks)) {
          const auto &st = e.dsv41_compressed[(size_t)ks];
          DecodeGraph::CompSource cs;
          cs.layer = ks; cs.ratio = st.ratio; cs.cap = st.cache_capacity;
          cs.mirrored = ks < lo || ks >= hi;
          cs.keys = ggml_new_tensor_2d(g.raw_ctx, GGML_TYPE_F16, qh, cs.cap + 1);
          cs.ikeys = ggml_new_tensor_2d(g.raw_ctx, GGML_TYPE_F32, ikd, cs.cap + 1);
          if (cs.ratio > 1) {
            cs.pend_kv = ggml_new_tensor_2d(g.raw_ctx, GGML_TYPE_F32, qh, cs.ratio);
            cs.pend_score = ggml_new_tensor_2d(g.raw_ctx, GGML_TYPE_F32, qh, cs.ratio);
          }
          g.comp_topk = std::min(g.comp_topk, cs.cap + 1);
          g.comp_src[ks] = cs;
        }
      }
      for (int l : comp_layers) {
        auto *t = ggml_new_tensor_2d(g.raw_ctx, GGML_TYPE_F16, qh, fattn_kv_pad(window + g.comp_topk));
        ggml_set_name(t, ("dsv41_comp_kall_l" + std::to_string(l)).c_str());
        g.comp_kall[l] = t;
      }
      {
        int n16 = 0, n32 = 0;
        for (auto &[l, t] : g.raw_k) g.wb_win[l] = n16++;
        for (auto &[l, t] : g.comp_kall) g.wb_win[l] = n16++;
        for (auto &[ks, cs] : g.comp_src) {
          cs.wb_key = n16++;
          cs.wb_ikey = n32++;
          if (cs.pend_kv) { cs.wb_pkv = n32++; cs.wb_psc = n32++; }
        }
        // One staging row per kept row and token (row r of token t at r*S + t).
        g.wb16 = ggml_new_tensor_2d(g.raw_ctx, GGML_TYPE_F16, qh, std::max(n16, 1) * g.S);
        g.wb32 = ggml_new_tensor_2d(g.raw_ctx, GGML_TYPE_F32, std::max(qh, ikd), std::max(n32, 1) * g.S);
      }
      g.raw_buffer = ggml_backend_alloc_ctx_tensors(g.raw_ctx, g.cuda);
      if (!g.raw_buffer) {
        if (g.raw_ref_rows) {
          LOG_ERROR("[GGML-DSV41-DECODE] cannot allocate reference raw attention layout\n");
          return false;
        }
        LOG_WARN("[GGML-DSV41-DECODE] device attention state allocation failed; host attention\n");
        g.raw_k.clear(); g.comp_src.clear(); g.comp_kall.clear();
      } else {
        zeromoe::live::claim(g.raw_buffer, g.device, zeromoe::live::Region::Context, ggml_backend_buffer_get_size(g.raw_buffer));
        ggml_backend_buffer_clear(g.raw_buffer, 0);  // masked rows must not hold NaN
        g.raw_window = window;
        const int S = g.S;
        g.raw_pos = host_input(g, g.ctx, GGML_TYPE_I32, {S}, S * sizeof(int32_t), "dsv41_raw_pos");
        if (S == 1) {
          g.raw_slot = host_input(g, g.ctx, GGML_TYPE_I64, {1}, sizeof(int64_t), "dsv41_raw_slot");
          const int mask_rows = g.raw_ref_rows ? g.raw_ref_rows : raw_rows;
          g.raw_mask = host_input(g, g.ctx, GGML_TYPE_F16, {mask_rows, 1},
                                  (size_t)mask_rows * sizeof(ggml_fp16_t), "dsv41_raw_mask");
          if (g.raw_ref_rows) {
            g.raw_ref_slots = host_input(g, g.ctx, GGML_TYPE_I64, {window},
                                         (size_t)window * sizeof(int64_t), "dsv41_raw_ref_slots");
            if (!g.raw_ref_slots) return false;
            LOG_INFO("[GGML-DSV41-DECODE] reference raw attention rows=%d\n", g.raw_ref_rows);
          }
        } else {
          g.ring_idx = host_input(g, g.ctx, GGML_TYPE_I64, {S, 1, S}, (size_t)S * S * sizeof(int64_t),
                                  "dsv41_ring_idx");
          g.raw_mask = host_input(g, g.ctx, GGML_TYPE_F16, {raw_rows, 1, 1, S},
                                  (size_t)raw_rows * S * sizeof(ggml_fp16_t), "dsv41_raw_mask");
          if (!g.ring_idx) return false;
        }
        if (!g.raw_pos || !g.raw_mask || (S == 1 && !g.raw_slot)) return false;
        for (int t = 0; t < S; ++t)
          for (int i = window; i < raw_rows; ++i)
            static_cast<ggml_fp16_t *>(g.raw_mask->data)[(size_t)t * raw_rows + i] = ggml_fp32_to_fp16(-INFINITY);
        size_t stage = (size_t)window * qh;
        if (!g.comp_kall.empty()) {
          g.win_mask_f32 = host_input(g, g.ctx, GGML_TYPE_F32, {window, S},
                                      (size_t)window * S * sizeof(float), "dsv41_win_mask");
          g.sel_rows = host_input(g, g.ctx, GGML_TYPE_I64, {g.comp_topk},
                                  (size_t)g.comp_topk * sizeof(int64_t), "dsv41_sel_rows");
          if (!g.win_mask_f32 || !g.sel_rows) return false;
          for (int i = 0; i < g.comp_topk; ++i)
            static_cast<int64_t *>(g.sel_rows->data)[i] = window + i;
          const int pad = fattn_kv_pad(window + g.comp_topk) - window - g.comp_topk;
          if (pad > 0) {
            g.comp_pad_mask = host_input(g, g.ctx, GGML_TYPE_F32, {pad, S}, (size_t)pad * S * sizeof(float),
                                         "dsv41_comp_pad_mask");
            if (!g.comp_pad_mask) return false;
            for (int i = 0; i < pad * S; ++i) static_cast<float *>(g.comp_pad_mask->data)[i] = -INFINITY;
          }
          for (auto &[ks, cs] : g.comp_src) {
            const std::string n = std::to_string(ks);
            cs.commit_row = host_input(g, g.ctx, GGML_TYPE_I64, {S}, S * sizeof(int64_t), ("dsv41_commit_row_l" + n).c_str());
            cs.commit_pos = host_input(g, g.ctx, GGML_TYPE_I32, {S}, S * sizeof(int32_t), ("dsv41_commit_pos_l" + n).c_str());
            cs.vis_mask = host_input(g, g.ctx, GGML_TYPE_F32, {cs.cap + 1, S},
                                     (size_t)(cs.cap + 1) * S * sizeof(float), ("dsv41_vis_mask_l" + n).c_str());
            if (cs.mirrored) {
              if (cs.ratio != 1) return false;
              cs.mirror_key = host_input(g, g.ctx, GGML_TYPE_F32, {qh, S}, (size_t)qh * S * sizeof(float),
                                         ("dsv41_mirror_key_l" + n).c_str());
              cs.mirror_ikey = host_input(g, g.ctx, GGML_TYPE_F32, {ikd, S}, (size_t)ikd * S * sizeof(float),
                                          ("dsv41_mirror_ikey_l" + n).c_str());
              if (!cs.mirror_key || !cs.mirror_ikey) return false;
            }
            if (S == 1)
              cs.pend_slot = host_input(g, g.ctx, GGML_TYPE_I64, {1}, sizeof(int64_t), ("dsv41_pend_slot_l" + n).c_str());
            else if (cs.ratio > 1)
              cs.pair_idx = host_input(g, g.ctx, GGML_TYPE_I32, {cs.ratio * S}, (size_t)cs.ratio * S * sizeof(int32_t),
                                       ("dsv41_pair_idx_l" + n).c_str());
            if (!cs.commit_row || !cs.commit_pos || !cs.vis_mask || (S == 1 && !cs.pend_slot) ||
                (S > 1 && cs.ratio > 1 && !cs.pair_idx))
              return false;
            stage = std::max(stage, (size_t)(cs.cap + 1) * std::max(qh, ikd));
          }
        }
        stage = std::max(stage, std::max((size_t)ggml_nelements(g.wb16), (size_t)ggml_nelements(g.wb32)));
        g.raw_stage.resize(stage);
        g.comp_stage_f32.resize(stage);
        LOG_INFO(
            "[DSV41-KV] key formats: window=%s compressed=%s index=%s (encoded and decoded; "
            "buffers stay F16/F32)\n",
            zeromoe::dsv41::kv_format_name(e.dsv41_kv_window_format),
            zeromoe::dsv41::kv_format_name(e.dsv41_kv_compressed_format),
            zeromoe::dsv41::kv_format_name(e.dsv41_kv_index_format));
        LOG_INFO("[GGML-DSV41-DECODE] device attention: raw-SWA layers=%zu compressed layers=%zu "
                 "sources=%zu top_k=%d window=%d (%.1f MiB)\n", g.raw_k.size(), g.comp_kall.size(),
                 g.comp_src.size(), g.comp_topk, window,
                 ggml_backend_buffer_get_size(g.raw_buffer) / 1048576.0);
      }
    }
  }
  if (g.raw_ref_rows && (!g.raw_ref_slots || (g.raw_ref_k.empty() && g.comp_kall.empty()))) {
    LOG_ERROR("[GGML-DSV41-DECODE] reference attention requires device attention and absolute raw slots\n");
    return false;
  }
  g.sites.reserve(g.n_layers);
  for (int l = 0; l < g.n_layers; ++l) g.sites.push_back({&g, l});
  g.hc_sites.reserve((size_t)g.n_layers * 2);
  for (int l = 0; l < g.n_layers; ++l) {
    g.hc_sites.push_back({&g, l, 0});
    g.hc_sites.push_back({&g, l, 1});
  }
  const bool gpu_hc_decode =
      zeromoe::graphsettings::active_settings().tun.decode_gpu_hc.value != 0;
  ggml_tensor *carry = nullptr;
  if (g.S > 1 && (!gpu_hc_decode || (g.raw_k.empty() && g.comp_kall.empty()))) {
    LOG_ERROR("[GGML-DSV41-VERIFY] a verify graph needs GPU hyper-connections and device attention state\n");
    return false;
  }
  if (gpu_hc_decode) {
    g.hc_carry_in = host_input(g, g.ctx, GGML_TYPE_F32, {g.HC, g.S},
                               (size_t)g.HC * g.S * sizeof(float), "dsv41_decode_hc_carry");
    if (!g.hc_carry_in) return false;
    carry = g.hc_carry_in;
    LOG_INFO("[GGML-DSV41-DECODE] hyper-connections on GPU\n");
  }
  // The layer loop runs on the shared interfaces (layer_plan.hpp): DsvAttention and DsvFfn are the blocks,
  // DsvHcPlan is the DeepSeek-V4.1 residual structure (hyper-connection streams with a carried pre-mix, GPU
  // nodes or host nodes, and the engram hook at the start of a layer).
  struct DsvAttention final : zeromoe::graph::AttentionBlock {
    explicit DsvAttention(DecodeGraph &graph) : g(graph) {}
    DecodeGraph &g;
    bool declare_inputs() override { return true; }
    void set_inputs(int) override {}
    ggml_tensor *build(ggml_tensor *cur, int l) override { return attention(g, cur, l); }
  };
  struct DsvFfn final : zeromoe::graph::FfnBlock {
    explicit DsvFfn(DecodeGraph &graph) : g(graph) {}
    DecodeGraph &g;
    ggml_tensor *build(ggml_tensor *cur, int l) override {
      mark_trace(g, "hc-ffn-pre", l, cur);
      ggml_tensor *ffn = nullptr;
      if (g.cache_moe_graph) {
        ffn = v41_build_cache_moe(g, cur, l, g.S > 1 ? g.tok_buf.data() : &g.token, &g.pos);
        if (!ffn) {
          LOG_ERROR("[GGML-DSV41-DECODE] cache-backed MoE graph build failed at layer %d\n", l);
          return nullptr;
        }
      } else {
        if (g.S > 1) return nullptr;  // the host MoE node handles one token
        ffn = ggml_map_custom1(g.ctx, cur, moe_node, 1, &g.sites[l]);
        ggml_backend_sched_set_tensor_backend(g.sched, ffn, g.cpu);
      }
      mark_trace(g, "moe-out", l, ffn);
      return ffn;
    }
  };
  struct DsvHcPlan final : zeromoe::graph::LayerPlan {
    DsvHcPlan(DecodeGraph &graph, const ArchitectureConfig &cfg, DsvAttention &attention, DsvFfn &ffn_block,
              bool gpu, ggml_tensor *carry_in)
        : g(graph), c(cfg), attn(attention), ffn(ffn_block), gpu_hc_decode(gpu), carry(carry_in) {}
    DecodeGraph &g;
    const ArchitectureConfig &c;
    DsvAttention &attn;
    DsvFfn &ffn;
    bool gpu_hc_decode;
    ggml_tensor *carry;  // the pre-mix carried between layers (GPU hyper-connections); read after the loop
    ggml_tensor *build_layer(ggml_tensor *res, int l) override {
    if (MemoryGuard::allocation_blocked()) return nullptr;
    if (g.engine->spec_tap_request.active()) {
      const auto &tl = g.engine->spec_tap_request.layers;
      if (std::find(tl.begin(), tl.end(), l) != tl.end()) {
        // Same reduction as llama.cpp's build_hc_mean: sum the HC streams, scale by 1/HC ([D, S]).
        ggml_tensor *acc = ggml_view_2d(g.ctx, res, g.D, g.S, res->nb[2], 0);
        for (int hcs = 1; hcs < g.HC; ++hcs)
          acc = ggml_add(g.ctx, acc, ggml_view_2d(g.ctx, res, g.D, g.S, res->nb[2],
                                                  (size_t)hcs * res->nb[1]));
        acc = ggml_scale(g.ctx, acc, 1.0f / (float)g.HC);
        ggml_set_output(acc);
        ggml_build_forward_expand(g.graph, acc);
        g.dspark_taps.push_back({l, acc});
      }
    }
    if (g.S == 1 && std::getenv("ZEROMOE_DSV41_TRACE_HC_DETAIL"))
      mark_trace(g, "input-streams", l, ggml_cont(g.ctx, res));
    if (g.S == 1)
      mark_trace(g, "input", l, ggml_view_2d(g.ctx, res, g.D, 1, res->nb[2], 0));
    if (std::find(c.dsv41_engram_layer_ids.begin(),
                  c.dsv41_engram_layer_ids.end(), l) !=
        c.dsv41_engram_layer_ids.end()) {
      if (gpu_hc_decode) {
        const auto &ec = g.engine->model_file.architecture_config;
        const int64_t n = (int64_t)(ec.dsv41_engram_max_ngram_size - 1) *
                          ec.dsv41_engram_n_heads * ec.dsv41_engram_head_dim;
        auto *rows = host_input(g, g.ctx, GGML_TYPE_F32, {n, g.S}, (size_t)n * g.S * sizeof(float),
                                ("dsv41_engram_rows_l" + std::to_string(l)).c_str());
        if (!rows) return nullptr;
        g.engram_rows.emplace_back(l, rows);
        res = v41_build_engram(g, g.ctx, res, l, rows);
        if (!res) return nullptr;
      } else {
        res = ggml_map_custom1(g.ctx, res, engram_node, 1, &g.sites[l]);
        ggml_backend_sched_set_tensor_backend(g.sched, res, g.cpu);
      }
    }
    if (g.S == 1)
      mark_trace(g, "post-input-hook", l, ggml_view_2d(g.ctx, res, g.D, 1, res->nb[2], 0));
    ggml_tensor *cur = nullptr, *attn_out = nullptr;
    ggml_tensor *gpu_post = nullptr, *gpu_comb = nullptr, *gpu_attn_pre = nullptr;
    // GPU hyper-connections (same ops as the prefill trunk): the host nodes
    // below cost ~0.7 ms each x 80 per token on CPU.
    auto gpu_hc = [&](const char *stem, ggml_tensor *input, ggml_tensor *collapse,
                      ggml_tensor **post, ggml_tensor **comb, ggml_tensor **pre)
        -> ggml_tensor * {
      const std::string p = "blk." + std::to_string(l) + ".";
      auto *fn = weight(g, p + stem + "_fn.weight");
      auto *scale = weight(g, p + stem + "_scale.weight");
      auto *base = weight(g, p + stem + "_base.weight");
      if (!fn || !scale || !base) return nullptr;
      return hc_pre(g, g.ctx, input, fn, scale, base, post, comb, pre, collapse);
    };
    if (gpu_hc_decode) {
      cur = gpu_hc("hc_attn", res, carry, &gpu_post, &gpu_comb, &gpu_attn_pre);
      if (!cur) return nullptr;
    } else {
      ggml_tensor *attn_hc_args[] = {res};
      cur = ggml_custom_4d(
          g.ctx, GGML_TYPE_F32, g.D, 1, 1, 1, attn_hc_args, 1,
          hc_pre_node, 1, &g.hc_sites[(size_t)l * 2]);
      if (!cur) return nullptr;
      ggml_backend_sched_set_tensor_backend(g.sched, cur, g.cpu);
    }
    attn_out = attn.build(cur, l);
    if (!attn_out) return nullptr;
    if (gpu_hc_decode) {
      res = hc_post(g, g.ctx, attn_out, res, gpu_post, gpu_comb);
      if (!res) return nullptr;
      if (l == 0 && std::getenv("ZEROMOE_DSV41_TRACE_COMP_DETAIL"))
        mark_trace(g, "hc-attn-post", l, ggml_cont(g.ctx, res));
      cur = gpu_hc("hc_ffn", res, gpu_attn_pre, &gpu_post, &gpu_comb, &carry);
      if (!cur) return nullptr;
    } else {
      ggml_tensor *post_attn_args[] = {attn_out, res};
      res = ggml_custom_4d(
          g.ctx, GGML_TYPE_F32, g.D, g.HC, 1, 1, post_attn_args, 2,
          hc_post_node, 1, &g.hc_sites[(size_t)l * 2]);
      if (!res) return nullptr;
      ggml_backend_sched_set_tensor_backend(g.sched, res, g.cpu);

      ggml_tensor *ffn_hc_args[] = {res};
      cur = ggml_custom_4d(
          g.ctx, GGML_TYPE_F32, g.D, 1, 1, 1, ffn_hc_args, 1,
          hc_pre_node, 1, &g.hc_sites[(size_t)l * 2 + 1]);
      if (!cur) return nullptr;
      ggml_backend_sched_set_tensor_backend(g.sched, cur, g.cpu);
    }
    ggml_tensor *ffn_out = ffn.build(cur, l);
    if (!ffn_out) return nullptr;
    if (gpu_hc_decode) {
      res = hc_post(g, g.ctx, ffn_out, res, gpu_post, gpu_comb);
      if (!res) return nullptr;
      if (g.S == 1 && g.engine->dsv41_decode_prefetch_predict) {
        const int target = l + 1;
        const auto &tl = g.engine->dsv41_decode_prefetch_layers;
        if (target < g.n_layers &&
            std::find(tl.begin(), tl.end(), target) != tl.end()) {
          if (!add_prefetch_prediction(g, l, target, res))
            LOG_WARN("[DSV41-PREDICT] prediction node unavailable source_layer=%d target_layer=%d\n",
                     l, target);
        }
      }
    } else {
      ggml_tensor *post_ffn_args[] = {ffn_out, res};
      res = ggml_custom_4d(
          g.ctx, GGML_TYPE_F32, g.D, g.HC, 1, 1, post_ffn_args, 2,
          hc_post_node, 1, &g.hc_sites[(size_t)l * 2 + 1]);
      if (!res) return nullptr;
      ggml_backend_sched_set_tensor_backend(g.sched, res, g.cpu);
    }
    return res;
    }
  };
  DsvAttention attention_block(g);
  DsvFfn ffn_block(g);
  DsvHcPlan plan(g, c, attention_block, ffn_block, gpu_hc_decode, carry);
  auto *res = g.input;
  if ((g.layer_lo != 0 || g.layer_hi != g.n_layers) && !gpu_hc_decode) {
    LOG_ERROR("[GGML-DSV41-DECODE] a layer range needs GPU hyper-connections (decode_gpu_hc)\n");
    return false;
  }
  for (int l = g.layer_lo; l < g.layer_hi; ++l) {
    res = plan.build_layer(res, l);
    if (!res) return false;
  }
  carry = plan.carry;
  g.final_streams = res;
  if (g.layer_hi != g.n_layers) {
    // Not the last range: no collapse and no head. Export the streams after layer hi-1 and the last FFN
    // pre-gate, which the next range's first attention consumes as its carry.
    g.dsv41_final_pre_mix = carry;
    for (auto *t : {g.final_streams, carry}) {
      ggml_set_output(t);
      ggml_build_forward_expand(g.graph, t);
    }
    if (!graph_alloc_vram_headroom_ok(g, "[GGML-DSV41-DECODE]") ||
        !ggml_backend_sched_alloc_graph(g.sched, g.graph)) return false;
    g.graph_workspace_bytes = ggml_backend_sched_get_buffer_size(g.sched, g.cuda);
    zeromoe::live::claim(g.sched, g.device, g.decode_mode ? zeromoe::live::Region::Graph : zeromoe::live::Region::PrefillGraph,
                         g.graph_workspace_bytes);
    LOG_INFO("[GGML-DSV41-DECODE] built layer range [%d,%d) nodes=%d splits=%d dense=%.3f GiB "
             "workspace=%.3f GiB; boundary export only (no collapse/head)\n", g.layer_lo, g.layer_hi,
             ggml_graph_n_nodes(g.graph), ggml_backend_sched_get_n_splits(g.sched),
             g.dense.used / double(1ull << 30), g.graph_workspace_bytes / double(1ull << 30));
    g.ready = true;
    return true;
  }
  if (gpu_hc_decode) {
    g.output = hc_pre_reference(g.ctx, res, carry);
    g.dsv41_final_pre_mix = carry;
    ggml_set_output(carry);
    ggml_build_forward_expand(g.graph, carry);
  } else {
    ggml_tensor *collapse_args[] = {res};
    g.output = ggml_custom_4d(g.ctx, GGML_TYPE_F32, g.D, 1, 1, 1,
                              collapse_args, 1, final_collapse_node, 1, &g);
    if (g.output) ggml_backend_sched_set_tensor_backend(g.sched, g.output, g.cpu);
  }
  if (!g.output) return false;
  mark_trace(g, "final-hidden", -1, g.output);
  if (!resident(*g.engine, "output_norm.weight") ||
      !resident(*g.engine, "output.weight")) return false;
  auto *out_norm = weight(g, "output_norm.weight");
  auto *out_w = weight(g, "output.weight");
  if (out_norm && out_w && resident(*g.engine, "output.weight")->device_ptr) {
    // Output head as ggml MUL_MAT on the resident weight.
    auto *h = ggml_reshape_2d(g.ctx, ggml_cont(g.ctx, g.output), g.D, g.S);
    g.logits = ggml_mul_mat(g.ctx, out_w,
                            ggml_mul(g.ctx, ggml_rms_norm(g.ctx, h, c.eps), out_norm));
    if (!g.logits) return false;
  } else {
    if (g.S > 1) return false;  // the host head node handles one token
    ggml_tensor *logits_args[] = {g.output};
    g.logits = ggml_custom_4d(g.ctx, GGML_TYPE_F32, c.vocab, 1, 1, 1,
                              logits_args, 1, logits_node, 1, &g);
    if (!g.logits) return false;
    ggml_backend_sched_set_tensor_backend(g.sched, g.logits, g.cpu);
  }
  for (auto *t : {g.final_streams, g.output, g.logits}) {
    ggml_set_output(t);
    ggml_build_forward_expand(g.graph, t);
  }
  // Greedy plain decode reads back only this id (device head only).
  g.greedy_argmax = nullptr;
  if (g.S == 1 && g.logits->op == GGML_OP_MUL_MAT) {
    g.greedy_argmax = ggml_argmax(g.ctx, g.logits);
    ggml_set_output(g.greedy_argmax);
    ggml_build_forward_expand(g.graph, g.greedy_argmax);
  }
  if (!graph_alloc_vram_headroom_ok(g, "[GGML-DSV41-DECODE]") ||
      !ggml_backend_sched_alloc_graph(g.sched, g.graph)) return false;
  g.graph_workspace_bytes = ggml_backend_sched_get_buffer_size(g.sched, g.cuda);
  zeromoe::live::claim(g.sched, g.device, g.decode_mode ? zeromoe::live::Region::Graph : zeromoe::live::Region::PrefillGraph,
                       g.graph_workspace_bytes);
  LOG_INFO("[GGML-DSV41-DECODE] built nodes=%d splits=%d dense=%.3f GiB "
           "dense_capacity=%.3f GiB "
           "workspace=%.3f GiB; graph-owned MoE bytes=0 (existing DDR/VRAM "
           "cache dispatcher)\n", ggml_graph_n_nodes(g.graph),
           ggml_backend_sched_get_n_splits(g.sched), g.dense.used / double(1ull << 30),
           g.dense.capacity / double(1ull << 30),
           g.graph_workspace_bytes / double(1ull << 30));
  if (g.layer_lo != 0)
    LOG_INFO("[GGML-DSV41-DECODE] layer range [%d,%d): last range, collapse and head built\n", g.layer_lo, g.layer_hi);
  g.ready = true;
  return true;
}
} // namespace

bool deepseek_v41_full_graph_decode_enabled() {
  // Decode is on by default.  The typed graph setting full_graph_decode=0
  // opt-out is kept so a run can compare native decode while graph prefill
  // stays enabled.
  return zeromoe::graphsettings::active_settings().tun.full_graph_decode.value != 0;
}

void deepseek_v41_bind_graph_runtime(StreamingEngine &e, RAMSafetyManager &r,
                                     LockFreePrefetcher &p, LayerScratch &s) {
  runtime_moe.bind(e, r, p, s);
  runtime_engine = &e; runtime_ram = &r;
  runtime_prefetch = &p; runtime_scratch = &s;
}

bool deepseek_v41_graph_runtime(StreamingEngine &e, RAMSafetyManager *&ram,
                                LockFreePrefetcher *&prefetch, LayerScratch *&scratch) {
  if (runtime_engine != &e) return false;
  ram = runtime_ram; prefetch = runtime_prefetch; scratch = runtime_scratch;
  return ram && prefetch && scratch;
}

void deepseek_v41_full_graph_moe_forward(StreamingEngine &e, int layer,
                                         const float *input, int S,
                                         int pos_base,
                                         float *output,
                                         const int *token_ids) {
  if (runtime_engine != &e || !runtime_ram || !runtime_prefetch ||
      !runtime_scratch || !input || !output || S <= 0 ||
      runtime_scratch->moe_out.size() < (size_t)S *
          e.model_file.architecture_config.hidden ||
      runtime_scratch->tok_topk_ids.size() < (size_t)S *
          e.model_file.architecture_config.topk)
    throw std::runtime_error("DeepSeek-V4.1 graph MoE runtime is not ready");
  runtime_moe.run(layer, input, S, output, token_ids);
  if (dsv41_trace::enabled(layer, pos_base)) {
    const size_t last = (size_t)(S - 1) * e.model_file.architecture_config.hidden;
    dsv41_trace::save("hc-ffn-pre", layer, pos_base, input + last,
                      e.model_file.architecture_config.hidden);
    dsv41_trace::save("moe-out", layer, pos_base, output + last,
                      e.model_file.architecture_config.hidden);
    const int topk = e.model_file.architecture_config.topk;
    const size_t route = (size_t)(S - 1) * topk;
    std::vector<float> ids((size_t)topk);
    for (int k = 0; k < topk; ++k)
      ids[(size_t)k] =
          static_cast<float>(runtime_scratch->tok_topk_ids[route + k]);
    dsv41_trace::save("route-ids", layer, pos_base, ids.data(), ids.size());
    dsv41_trace::save("route-weights", layer, pos_base,
                      runtime_scratch->tok_topk_weights.data() + route,
                      (size_t)topk);
    if (S > 1) {
      std::vector<float> all_ids((size_t)S * topk);
      for (size_t i = 0; i < all_ids.size(); ++i)
        all_ids[i] =
            static_cast<float>(runtime_scratch->tok_topk_ids[i]);
      dsv41_trace::save("route-ids-seq", layer, pos_base, all_ids.data(),
                        all_ids.size());
      dsv41_trace::save("route-weights-seq", layer, pos_base,
                        runtime_scratch->tok_topk_weights.data(),
                        all_ids.size());
      dsv41_trace::save("moe-out-seq", layer, pos_base, output,
                        (size_t)S * e.model_file.architecture_config.hidden);
    }
  }
}

void deepseek_v41_full_graph_attention_forward(StreamingEngine &e, int layer,
                                               const float *input, int S,
                                               int pos_base, float *output) {
  if (e.family_ops.family != ModelFamily::DeepSeek_V41 ||
      !e.family_ops.attention_fn || !input || !output || S <= 0 ||
      pos_base < 0)
    throw std::runtime_error("DeepSeek-V4.1 graph attention is not ready");
  e.family_ops.attention_fn(e, layer, input, S, pos_base, output);
}

namespace {
// lo/hi select the layer range; hi < 0 means "to the last layer". The full range is the production graph held in
// `decode`; any other range is a split-mode graph held in `range_graphs`.
// Device attention state: set this token's inputs and, when decode does not
// continue from the previous decoded position (new prompt, prefill in
// between), upload the engine's host state (windows, compressed keys,
// indexer keys, pending compressor rows). Called before each compute.
// Engram rows depend only on the token history; fill them before compute in
// layer order, as the per-layer host node did.
void engram_before_compute(DecodeGraph &g, int pos) {
  std::vector<float> rows;
  for (auto &[layer, t] : g.engram_rows) {
    if (!deepseek41_engram_embedding_rows(*g.engine, layer, 1, pos, &g.token, rows) ||
        rows.size() != (size_t)ggml_nelements(t))
      throw std::runtime_error("DeepSeek-V4.1 decode Engram rows unavailable");
    std::memcpy(t->data, rows.data(), rows.size() * sizeof(float));
  }
}

// Per layer, the decode graph whose device attention state matches the
// engine's host state. Each graph keeps its own device copy; another graph
// that advanced the host state of its layers in between forces a full upload.
std::vector<const DecodeGraph *> g_attention_state_owner;
bool owns_attention_state(const DecodeGraph &g) {
  for (int l = g.layer_lo; l < g.layer_hi; ++l)
    if (l >= (int)g_attention_state_owner.size() || g_attention_state_owner[(size_t)l] != &g) return false;
  return true;
}
void claim_attention_state(const DecodeGraph &g) {
  if ((int)g_attention_state_owner.size() < g.n_layers) g_attention_state_owner.resize((size_t)g.n_layers, nullptr);
  for (int l = g.layer_lo; l < g.layer_hi; ++l) g_attention_state_owner[(size_t)l] = &g;
}

// Upload the engine's host attention state (windows, compressed keys, indexer
// keys, pending compressor rows) into this graph's device copy.
// Device attention state of `g` holds positions < this.
int device_state_end(const DecodeGraph &g) { return g.S == 1 ? g.raw_last_pos + 1 : g.state_pos; }
void set_device_state_end(DecodeGraph &g, int end) {
  if (g.S == 1) g.raw_last_pos = end - 1;
  else g.state_pos = end;
}
// Copy the first `bytes` of src's device data into dst's (same GPU). false if either is missing.
bool d2d_prefix(ggml_tensor *dst, const ggml_tensor *src, size_t bytes) {
  if (!dst || !src || !dst->data || !src->data || ggml_nbytes(dst) < bytes || ggml_nbytes(src) < bytes) return false;
  return cudaMemcpy(dst->data, src->data, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess;
}
// When another decode graph of the same layer range owns the device state and is current at `pos`, copy its
// device tensors (window ring, compressed keys, indexer keys, pending rows) instead of re-uploading the host state.
bool transfer_attention_state(DecodeGraph &g, int pos) {
  if (g_attention_state_owner.size() < (size_t)g.layer_hi) return false;
  const DecodeGraph *src = g_attention_state_owner[(size_t)g.layer_lo];
  if (!src || src == &g || src->layer_lo != g.layer_lo || src->layer_hi != g.layer_hi || src->device != g.device ||
      device_state_end(*src) != pos)
    return false;
  for (int l = g.layer_lo; l < g.layer_hi; ++l)
    if (g_attention_state_owner[(size_t)l] != src) return false;
  const int W = g.raw_window, qh = g.qk_nope + g.qk_rope;
  const int ikd = g.engine->model_file.architecture_config.dsv4_indexer_key_length;
  if (src->raw_window != W) return false;
  const size_t ring = (size_t)W * qh * sizeof(ggml_fp16_t);
  for (auto &[layer, t] : g.raw_k) {
    auto it = src->raw_k.find(layer);
    if (it == src->raw_k.end() || !d2d_prefix(t, it->second, ring)) return false;
  }
  for (auto &[layer, t] : g.comp_kall) {
    auto it = src->comp_kall.find(layer);
    if (it == src->comp_kall.end() || !d2d_prefix(t, it->second, ring)) return false;
  }
  for (auto &[ks, cs] : g.comp_src) {
    auto it = src->comp_src.find(ks);
    if (it == src->comp_src.end() || it->second.cap != cs.cap) return false;
    const auto &sc = it->second;
    if (!d2d_prefix(cs.keys, sc.keys, (size_t)cs.cap * qh * sizeof(ggml_fp16_t)) ||
        !d2d_prefix(cs.ikeys, sc.ikeys, (size_t)cs.cap * ikd * sizeof(float)))
      return false;
    if (cs.pend_kv && (!d2d_prefix(cs.pend_kv, sc.pend_kv, (size_t)cs.ratio * qh * sizeof(float)) ||
                       !d2d_prefix(cs.pend_score, sc.pend_score, (size_t)cs.ratio * qh * sizeof(float))))
      return false;
  }
  set_device_state_end(g, pos);
  claim_attention_state(g);
  return true;
}
void upload_attention_state(DecodeGraph &g) {
  auto &e = *g.engine;
  const int W = g.raw_window, qh = g.qk_nope + g.qk_rope;
  const int ikd = e.model_file.architecture_config.dsv4_indexer_key_length;
  for (auto &[layer, t] : g.raw_k) {
    ggml_fp32_to_fp16_row(e.KVc[layer], g.raw_stage.data(), (int64_t)W * qh);
    ggml_backend_tensor_set(t, g.raw_stage.data(), 0, (size_t)W * qh * sizeof(ggml_fp16_t));
  }
  for (auto &[layer, t] : g.comp_kall) {
    ggml_fp32_to_fp16_row(e.KVc[layer], g.raw_stage.data(), (int64_t)W * qh);
    ggml_backend_tensor_set(t, g.raw_stage.data(), 0, (size_t)W * qh * sizeof(ggml_fp16_t));
  }
  for (auto &[ks, cs] : g.comp_src) {
    const auto &st = e.dsv41_compressed[(size_t)ks];
    ggml_fp32_to_fp16_row(st.keys.data(), g.raw_stage.data(), (int64_t)cs.cap * qh);
    ggml_backend_tensor_set(cs.keys, g.raw_stage.data(), 0, (size_t)cs.cap * qh * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(cs.ikeys, st.indexer_keys.data(), 0, (size_t)cs.cap * ikd * sizeof(float));
    if (cs.pend_kv) {
      ggml_backend_tensor_set(cs.pend_kv, st.pending_kv.data(), 0, (size_t)cs.ratio * qh * sizeof(float));
      ggml_backend_tensor_set(cs.pend_score, st.pending_score.data(), 0, (size_t)cs.ratio * qh * sizeof(float));
    }
  }
  claim_attention_state(g);
}

// Mirrored KV source: check this pass's rows (engine.dsv41_mirror_rows, one per token) and copy them into the
// graph's host inputs. A single-token pass also writes them to the host state at once, so the host attention
// path (no device attention state) reads the same cache.
void mirror_before_compute(DecodeGraph &g, int pos, int S) {
  auto &e = *g.engine;
  if (e.dsv41_mirror_kv_source < 0) return;
  const auto &c = e.model_file.architecture_config;
  const int qh = g.qk_nope + g.qk_rope, ikd = c.dsv4_indexer_key_length, rf = e.dsv41_mirror_row_floats();
  if (e.dsv41_mirror_rows.size() != (size_t)S * rf)
    throw std::runtime_error("DeepSeek-V4.1 mirrored KV source: expected " + std::to_string(S) +
                             " rows from the previous range, got " + std::to_string(e.dsv41_mirror_rows.size()) +
                             " floats");
  const float *rows = e.dsv41_mirror_rows.data();
  auto it = g.comp_src.find(e.dsv41_mirror_kv_source);
  if (it != g.comp_src.end() && it->second.mirror_key) {
    auto *key = static_cast<float *>(it->second.mirror_key->data);
    auto *ikey = static_cast<float *>(it->second.mirror_ikey->data);
    for (int t = 0; t < S; ++t) {
      std::memcpy(key + (size_t)t * qh, rows + (size_t)t * rf, (size_t)qh * sizeof(float));
      std::memcpy(ikey + (size_t)t * ikd, rows + (size_t)t * rf + qh, (size_t)ikd * sizeof(float));
    }
  } else if (S > 1) {
    throw std::runtime_error("DeepSeek-V4.1 verify pass over a mirrored KV source needs device attention state");
  }
  if (S == 1) {
    auto &st = e.dsv41_compressed[(size_t)e.dsv41_mirror_kv_source];
    if (st.ratio == 1 && pos < st.cache_capacity) {
      std::memcpy(st.keys.data() + (size_t)pos * qh, rows, (size_t)qh * sizeof(float));
      std::memcpy(st.indexer_keys.data() + (size_t)pos * ikd, rows + qh, (size_t)ikd * sizeof(float));
    }
  }
}

void raw_swa_before_compute(DecodeGraph &g, int pos) {
  engram_before_compute(g, pos);
  mirror_before_compute(g, pos, 1);
  if (g.raw_k.empty() && g.comp_kall.empty()) return;
  auto &e = *g.engine;
  const int W = g.raw_window, qh = g.qk_nope + g.qk_rope;
  *static_cast<int32_t *>(g.raw_pos->data) = pos;
  *static_cast<int64_t *>(g.raw_slot->data) = pos % W;
  auto *mask = static_cast<ggml_fp16_t *>(g.raw_mask->data);
  auto *maskf = g.win_mask_f32 ? static_cast<float *>(g.win_mask_f32->data) : nullptr;
  auto *reference_slots = g.raw_ref_slots ? static_cast<int64_t *>(g.raw_ref_slots->data) : nullptr;
  if (reference_slots) {
    if (pos >= g.raw_ref_rows)
      throw std::runtime_error("DeepSeek reference raw attention position exceeds its graph extent");
    std::fill_n(mask, g.raw_ref_rows, ggml_fp32_to_fp16(-INFINITY));
  }
  for (int slot = 0; slot < W; ++slot) {
    // Slot holds absolute position p with p % W == slot and p <= pos; it is
    // visible when that p is within the window (always once pos >= W - 1).
    const int back = ((pos % W) - slot + W) % W;
    const bool vis = back <= pos;
    if (reference_slots) {
      reference_slots[slot] = vis ? pos - back : slot;
      if (vis) mask[pos - back] = ggml_fp32_to_fp16(0.0f);
    } else {
      mask[slot] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
    }
    if (maskf) maskf[slot] = vis ? 0.0f : -INFINITY;
  }
  for (auto &[ks, cs] : g.comp_src) {
    const int r = cs.ratio, block = pos / r;
    const bool complete = (pos + 1) % r == 0;
    *static_cast<int64_t *>(cs.commit_row->data) = complete && block < cs.cap ? block : cs.cap;
    *static_cast<int64_t *>(cs.pend_slot->data) = pos % r;
    *static_cast<int32_t *>(cs.commit_pos->data) = pos + 1 - r;
    const int visible = std::min(dsv4_completed_compressed_blocks(pos, r), cs.cap);
    auto *vm = static_cast<float *>(cs.vis_mask->data);
    for (int b = 0; b <= cs.cap; ++b) vm[b] = b < visible ? 0.0f : -INFINITY;
  }
  if (g.raw_last_pos + 1 == pos && owns_attention_state(g)) return;
  if (transfer_attention_state(g, pos)) return;
  upload_attention_state(g);
}
// After compute: return this token's rows to the engine's host state so a
// following prefill sees them, and remember the position.
void raw_swa_after_compute(DecodeGraph &g, int pos) {
  if (g.raw_k.empty() && g.comp_kall.empty()) return;
  auto &e = *g.engine;
  const int W = g.raw_window, qh = g.qk_nope + g.qk_rope, slot = pos % W;
  const int ikd = e.model_file.architecture_config.dsv4_indexer_key_length;
  const size_t w32 = (size_t)g.wb32->ne[0];
  ggml_backend_tensor_get(g.wb16, g.raw_stage.data(), 0, ggml_nbytes(g.wb16));
  ggml_backend_tensor_get(g.wb32, g.comp_stage_f32.data(), 0, ggml_nbytes(g.wb32));
  auto row16 = [&](int row, float *dst) {
    ggml_fp16_to_fp32_row(g.raw_stage.data() + (size_t)row * qh, dst, qh);
  };
  auto row32 = [&](int row) { return g.comp_stage_f32.data() + (size_t)row * w32; };
  for (auto &[layer, row] : g.wb_win) row16(row, e.KVc[layer] + (size_t)slot * qh);
  for (auto &[ks, cs] : g.comp_src) {
    auto &st = e.dsv41_compressed[(size_t)ks];
    const int r = cs.ratio, block = pos / r, ps = pos % r;
    if ((pos + 1) % r == 0 && block < cs.cap) {
      row16(cs.wb_key, st.keys.data() + (size_t)block * qh);
      std::memcpy(st.indexer_keys.data() + (size_t)block * ikd, row32(cs.wb_ikey), (size_t)ikd * sizeof(float));
    }
    if (cs.pend_kv) {
      std::memcpy(st.pending_kv.data() + (size_t)ps * qh, row32(cs.wb_pkv), (size_t)qh * sizeof(float));
      std::memcpy(st.pending_score.data() + (size_t)ps * qh, row32(cs.wb_psc), (size_t)qh * sizeof(float));
      st.pending_count = std::max(st.pending_count, ps + 1);
    }
  }
  g.raw_last_pos = pos;
  claim_attention_state(g);
}

// ---- verify (S > 1) runtime ----
// Inputs of a pass over positions pos..pos+S-1. Query j is set up exactly as
// raw_swa_before_compute sets up an S=1 step at position pos+j.
void verify_before_compute(DecodeGraph &g, int pos) {
  auto &e = *g.engine;
  const int S = g.S;
  mirror_before_compute(g, pos, S);
  if (!g.engram_rows.empty()) {
    // The pass advances the Engram token history by S tokens; verify_commit
    // restores it and replays only the accepted ones.
    g.engram_hist = e.dsv41_engram_tok_hist;
    g.engram_next_pos = e.dsv41_engram_next_pos;
    g.engram_saved = true;
    std::vector<float> rows;
    for (auto &[layer, t] : g.engram_rows) {
      if (!deepseek41_engram_embedding_rows(e, layer, S, pos, g.tok_buf.data(), rows) ||
          rows.size() != (size_t)ggml_nelements(t))
        throw std::runtime_error("DeepSeek-V4.1 verify Engram rows unavailable");
      std::memcpy(t->data, rows.data(), rows.size() * sizeof(float));
    }
  }
  const int W = g.raw_window;
  auto *rp = static_cast<int32_t *>(g.raw_pos->data);
  auto *ri = static_cast<int64_t *>(g.ring_idx->data);  // [t, 1, j] -> t + j * S
  const int rows = (int)g.raw_mask->ne[0];
  auto *mask = static_cast<ggml_fp16_t *>(g.raw_mask->data);
  auto *maskf = g.win_mask_f32 ? static_cast<float *>(g.win_mask_f32->data) : nullptr;
  for (int j = 0; j < S; ++j) {
    const int p = pos + j;
    rp[j] = p;
    for (int t = 0; t < S; ++t) ri[(size_t)j * S + t] = t <= j ? (pos + t) % W : W;
    for (int slot = 0; slot < W; ++slot) {
      const int back = ((p % W) - slot + W) % W;
      const bool vis = back <= p;
      mask[(size_t)j * rows + slot] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
      if (maskf) maskf[(size_t)j * W + slot] = vis ? 0.0f : -INFINITY;
    }
  }
  for (auto &[ks, cs] : g.comp_src) {
    const int r = cs.ratio;
    auto *row = static_cast<int64_t *>(cs.commit_row->data);
    auto *cp = static_cast<int32_t *>(cs.commit_pos->data);
    auto *vm = static_cast<float *>(cs.vis_mask->data);
    auto *pair = cs.pair_idx ? static_cast<int32_t *>(cs.pair_idx->data) : nullptr;
    for (int t = 0; t < S; ++t) {
      const int p = pos + t, block = p / r;
      const bool complete = (p + 1) % r == 0;
      row[t] = complete && block < cs.cap ? block : cs.cap;
      cp[t] = p + 1 - r;
      const int visible = std::min(dsv4_completed_compressed_blocks(p, r), cs.cap);
      for (int b = 0; b <= cs.cap; ++b) vm[(size_t)t * (cs.cap + 1) + b] = b < visible ? 0.0f : -INFINITY;
      if (!pair) continue;
      // Rows of [pending (r) | batch (S)]: position q < pos sits in pending
      // slot q % r, position q >= pos in row r + (q - pos).
      for (int i = 0; i < r; ++i) {
        const int q = p - (r - 1) + i;
        pair[(size_t)t * r + i] = !complete ? r + t : q >= pos ? r + (q - pos) : q % r;
      }
    }
  }
  if (g.state_pos != pos || !owns_attention_state(g))
    if (!transfer_attention_state(g, pos)) upload_attention_state(g);
}

// Keep the first `accepted` tokens of the last pass: return their staged rows
// to the engine's host state (as raw_swa_after_compute does for one token) and
// to this graph's device copy. Rejected tokens left no persistent trace.
void verify_commit_graph(DecodeGraph &g, int accepted) {
  auto &e = *g.engine;
  const int S = g.S, pos = g.verify_pos, W = g.raw_window, qh = g.qk_nope + g.qk_rope;
  const int ikd = e.model_file.architecture_config.dsv4_indexer_key_length;
  const size_t w32 = (size_t)g.wb32->ne[0];
  auto row16 = [&](int row, int t) { return g.raw_stage.data() + ((size_t)row * S + t) * qh; };
  auto row32 = [&](int row, int t) { return g.comp_stage_f32.data() + ((size_t)row * S + t) * w32; };
  for (int t = 0; t < accepted; ++t) {
    const int p = pos + t, slot = p % W;
    for (auto &[layer, row] : g.wb_win) {
      ggml_fp16_to_fp32_row(row16(row, t), e.KVc[layer] + (size_t)slot * qh, qh);
      auto it = g.raw_k.find(layer);
      ggml_tensor *ring = it != g.raw_k.end() ? it->second : g.comp_kall.at(layer);
      ggml_backend_tensor_set(ring, row16(row, t), (size_t)slot * ring->nb[1], (size_t)qh * sizeof(ggml_fp16_t));
    }
    for (auto &[ks, cs] : g.comp_src) {
      auto &st = e.dsv41_compressed[(size_t)ks];
      const int r = cs.ratio, block = p / r, ps = p % r;
      if ((p + 1) % r == 0 && block < cs.cap) {
        ggml_fp16_to_fp32_row(row16(cs.wb_key, t), st.keys.data() + (size_t)block * qh, qh);
        std::memcpy(st.indexer_keys.data() + (size_t)block * ikd, row32(cs.wb_ikey, t), (size_t)ikd * sizeof(float));
        ggml_backend_tensor_set(cs.keys, row16(cs.wb_key, t), (size_t)block * cs.keys->nb[1],
                                (size_t)qh * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(cs.ikeys, row32(cs.wb_ikey, t), (size_t)block * cs.ikeys->nb[1],
                                (size_t)ikd * sizeof(float));
      }
      if (cs.pend_kv) {
        std::memcpy(st.pending_kv.data() + (size_t)ps * qh, row32(cs.wb_pkv, t), (size_t)qh * sizeof(float));
        std::memcpy(st.pending_score.data() + (size_t)ps * qh, row32(cs.wb_psc, t), (size_t)qh * sizeof(float));
        st.pending_count = std::max(st.pending_count, ps + 1);
        ggml_backend_tensor_set(cs.pend_kv, row32(cs.wb_pkv, t), (size_t)ps * cs.pend_kv->nb[1],
                                (size_t)qh * sizeof(float));
        ggml_backend_tensor_set(cs.pend_score, row32(cs.wb_psc, t), (size_t)ps * cs.pend_score->nb[1],
                                (size_t)qh * sizeof(float));
      }
    }
  }
  if (g.engram_saved) {
    e.dsv41_engram_tok_hist = g.engram_hist;
    e.dsv41_engram_next_pos = g.engram_next_pos;
    if (!deepseek41_engram_advance(e, accepted, pos, g.tok_buf.data()))
      throw std::runtime_error("DeepSeek-V4.1 verify commit could not advance the Engram history");
    g.engram_saved = false;
  }
  g.state_pos = pos + accepted;
  g.raw_last_pos = pos + accepted - 1;
  g.verify_pos = -1;
  claim_attention_state(g);
}

std::vector<std::unique_ptr<DecodeGraph>> verify_graphs;
DecodeGraph *find_verify_graph(const StreamingEngine *e, int lo, int hi, int S) {
  for (auto &gp : verify_graphs)
    if (gp && gp->engine == e && gp->layer_lo == lo && gp->layer_hi == hi && gp->S == S) return gp.get();
  return nullptr;
}

bool v41_prefill_position_valid(const StreamingEngine &e, int pos) {
  if (pos >= e.dsv41_prefill_resume_floor) return true;
  LOG_ERROR("[DSV41-PROMPT-CLOSURE] position %d is below completed prefill boundary %lld\n",
            pos, (long long)e.dsv41_prefill_resume_floor);
  return false;
}

bool decode_prepare_range(StreamingEngine &e, int lo, int hi, int pos,
                          const int *token_ids, int S = 1) {
  if (!v41_prefill_position_valid(e, pos)) return false;
  if (!deepseek_v41_full_graph_decode_enabled() || !token_ids ||
      e.mtp_enabled || e.family_ops.family != ModelFamily::DeepSeek_V41 ||
      pos < 0 || pos >= e.max_t) return false;
  const bool cache_moe_requested =
      zeromoe::graphsettings::active_settings().tun.cache_moe_decode.value != 0;
  if (cache_moe_requested && cache_moe_graph_failed_engine == &e)
    return false;
  // The caches stay engine-owned, so a new prompt/position does not rebuild
  // either tensor bindings or scheduler workspace. Only input values change.
  const auto &c = e.model_file.architecture_config;
  if (hi < 0) hi = c.n_layers;
  if (lo < 0 || hi > c.n_layers || lo >= hi || S < 1 || S > kV41MaxVerifyTokens) return false;
  if (S > 1 && !cache_moe_requested) return false;  // a verify graph needs the cache-backed MoE graph
  if (c.first_dense != 0 || c.hc_mult <= 1 ||
      c.dsv4_compress_ratios.size() < static_cast<size_t>(c.n_layers))
    return false;
  int reference_rows = 0;
  const auto contains_ratio = [&](int ratio) {
    return std::find(c.dsv4_compress_ratios.begin() + lo, c.dsv4_compress_ratios.begin() + hi, ratio) !=
        c.dsv4_compress_ratios.begin() + hi;
  };
  const bool reference_raw = std::getenv("ZEROMOE_DSV41_REFERENCE_RAW_SWA") && contains_ratio(0);
  const bool reference_ratio1 = std::getenv("ZEROMOE_DSV41_REFERENCE_RATIO1") &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_DECODE_COMP_LAYOUT") && contains_ratio(1);
  if (reference_raw || reference_ratio1) {
    if (S != 1 || e.sliding_window <= 0 || e.sliding_window > 256) {
      LOG_ERROR("[GGML-DSV41-DECODE] reference raw attention requires single-token decode and a window <= 256\n");
      return false;
    }
    reference_rows = fattn_kv_pad(pos + 1);
  }
  const bool full_range = lo == 0 && hi == c.n_layers;
  if (S > 1) {
    if (auto *vg = find_verify_graph(&e, lo, hi, S); vg && vg->ready) return true;
  } else {
    auto *previous = full_range ? decode.get() : find_range_graph(&e, lo, hi);
    if (previous && previous->ready && previous->engine == &e &&
        previous->raw_ref_rows == reference_rows)
      return true;
    if (previous) {
      ggml_backend_sched_synchronize(previous->sched);
      v41_cache_moe_sites_drop(previous);
      for (auto &owner : g_attention_state_owner)
        if (owner == previous) owner = nullptr;
      if (full_range) decode.reset();
      else std::erase_if(range_graphs, [previous](const auto &gp) { return gp.get() == previous; });
    }
  }
  auto g = std::make_unique<DecodeGraph>();
  g->layer_lo = lo; g->layer_hi = hi;
  g->engine = &e;
  g->device = e.gpu_device_id >= 0 ? e.gpu_device_id : 0;
  g->S = S; g->decode_mode = true;
  g->raw_ref_rows = reference_rows;
  g->tok_buf.assign((size_t)S, 0);
  g->D = c.hidden; g->HC = c.hc_mult;
  g->n_layers = c.n_layers;
  g->H = c.n_heads;
  g->qk_nope = c.qk_nope;
  g->qk_rope = c.qk_rope;
  g->cuda = static_cast<ggml_backend_t>(ggml_shared_backend(g->device));
  g->cpu = ggml_backend_cpu_init();
  if (!g->cuda || !g->cpu) return false;
  g->cache_moe_graph = cache_moe_requested;
  if (g->cache_moe_graph) {
    // The sites table is shared by every decode graph of the engine; each graph drops only its own sites.
    if (e.gpu) {
      for (int vi : e.gpu->topology.vault_gpus) {
        const auto &device = e.gpu->topology.devices[(size_t)vi];
        if (device.id != g->device && device.expert_cache_pool &&
            device.expert_cache_size >= e.gpu->topology.expert_slab_size) {
          g->gpu1 = static_cast<ggml_backend_t>(ggml_shared_backend(device.id));
          break;
        }
      }
    }
    if (!g->gpu1 && e.gpu && e.gpu->topology.vault_gpus.size() > 1) {
      LOG_ERROR("[GGML-DSV41-DECODE] second-GPU backend unavailable for cache MoE graph\n");
      return false;
    }
  }
  // One host task calls the existing OpenMP expert/attention code; avoid
  // nesting that work inside a second GGML worker team.
  ggml_backend_cpu_set_n_threads(g->cpu, 1);
  if (!build(*g)) {
    if (g->cache_moe_graph) {
      v41_cache_moe_sites_drop(g.get());
      // A failed verify graph leaves plain decode usable.
      if (S == 1) cache_moe_graph_failed_engine = &e;
    }
    return false;
  }
  if (S > 1) {
    LOG_INFO("[GGML-DSV41-VERIFY] built verify graph S=%d layers [%d,%d) nodes=%d splits=%d workspace=%.3f GiB\n",
             S, lo, hi, ggml_graph_n_nodes(g->graph), ggml_backend_sched_get_n_splits(g->sched),
             g->graph_workspace_bytes / double(1ull << 30));
    verify_graphs.push_back(std::move(g));
  } else if (full_range) {
    decode = std::move(g);
  } else {
    range_graphs.push_back(std::move(g));
  }
  return true;
}
} // namespace

bool deepseek_v41_full_graph_decode_prepare(StreamingEngine &e, int pos,
                                            const int *token_ids) {
  return decode_prepare_range(e, 0, -1, pos, token_ids);
}

bool deepseek_v41_decode_range_prepare(StreamingEngine &e, int lo, int hi, int pos, const int *token_ids) {
  return decode_prepare_range(e, lo, hi, pos, token_ids);
}

void v41_repin_after_pass();
bool deepseek_v41_full_graph_decode_run(StreamingEngine &e, float *hidden,
                                        int pos, const int *ids,
                                        float *logits, int vocab) {
  if (!v41_prefill_position_valid(e, pos)) return false;
  if (!decode || !decode->ready || decode->engine != &e || !hidden || !ids ||
      runtime_engine != &e || !runtime_ram || !runtime_prefetch ||
      !runtime_scratch || pos < 0 || pos >= e.max_t) return false;
  auto &g = *decode;
  if (g.expert.buffer || g.expert.capacity || g.expert_source_base ||
      !g.expert_source_views.empty())
    throw std::logic_error("DeepSeek decode graph allocated duplicate MoE storage");
  if (e.hc_stream_elems() != static_cast<size_t>(g.D * g.HC) ||
      e.hc_pending_pre_mix.size() != static_cast<size_t>(g.HC)) return false;
  g.pos = pos; g.token = *ids;
  g.ram = runtime_ram; g.prefetch = runtime_prefetch; g.scratch = runtime_scratch;
  if (g.pending_prefetch_sources.capacity() < (size_t)g.n_layers * 8)
    g.pending_prefetch_sources.reserve((size_t)g.n_layers * 8);
  if (g.runs == 0) g.perf_at_first_run = perf().snapshot();
  const auto node_ms_before = g.node_ms_total;
  std::memcpy(g.input->data, e.hc_stream_data(), g.D * g.HC * sizeof(float));
  if (g.hc_carry_in)
    std::memcpy(g.hc_carry_in->data, e.hc_pending_pre_mix.data(), g.HC * sizeof(float));
  raw_swa_before_compute(g, pos);
  const auto start = std::chrono::steady_clock::now();
  const bool pin_main = g.S == 1 && g.cache_moe_graph;
  if (pin_main) v41_pin_decode_main_thread(true);
  const auto status = ggml_backend_sched_graph_compute(g.sched, g.graph);
  if (pin_main) v41_pin_decode_main_thread(false);
  if (status == GGML_STATUS_SUCCESS) raw_swa_after_compute(g, pos);
  if (g.cache_moe_graph)
    v41_cache_moe_sites_release_holds();
  release_decode_prefetch_sources(g);
  v41_repin_after_pass();
  if (status != GGML_STATUS_SUCCESS) {
    // Host cache nodes may already have published this token. Replaying a
    // legacy forward would apply state transitions twice: fail the request.
    throw std::runtime_error("DeepSeek-V4.1 decode graph compute failed");
  }
  read_prefetch_predictions(g, pos);
  ggml_backend_tensor_get(g.output, hidden, 0, g.D * sizeof(float));
  ggml_backend_tensor_get(g.final_streams, e.hc_stream_data(), 0,
                           g.D * g.HC * sizeof(float));
  if (g.hc_carry_in && g.dsv41_final_pre_mix) {
    // The last FFN pre-gate is both the next token's attention carry and the
    // final collapse mix, exactly as the host hc_pre_fn leaves them.
    e.hc_final_pre_mix.resize((size_t)g.HC);
    ggml_backend_tensor_get(g.dsv41_final_pre_mix, e.hc_final_pre_mix.data(), 0,
                            g.HC * sizeof(float));
    std::memcpy(e.hc_pending_pre_mix.data(), e.hc_final_pre_mix.data(),
                g.HC * sizeof(float));
  }
  if (!g.dspark_taps.empty()) {
    auto &feat = e.spec_taps.decode;
    feat.resize((size_t)g.D * g.dspark_taps.size());
    // Taps are appended in layer order, which is the draft's `target_layers` order.
    for (size_t k = 0; k < g.dspark_taps.size(); ++k)
      ggml_backend_tensor_get(g.dspark_taps[k].value, feat.data() + k * (size_t)g.D, 0,
                              (size_t)g.D * sizeof(float));
    e.spec_taps.decode_pos = pos;
    if (e.dspark_dump) {
      const int32_t rec[2] = {(int32_t)pos, (int32_t)g.token};
      std::fwrite(rec, sizeof(int32_t), 2, e.dspark_dump.get());
      std::fwrite(feat.data(), sizeof(float), feat.size(), e.dspark_dump.get());
      std::fflush(e.dspark_dump.get());
    }
    static bool logged_tap = false;
    if (!logged_tap) {
      logged_tap = true;
      for (size_t k = 0; k < g.dspark_taps.size(); ++k) {
        const float *v = feat.data() + k * (size_t)g.D;
        double ss = 0.0;
        bool finite = true;
        for (int i = 0; i < g.D; ++i) { finite = finite && std::isfinite(v[i]); ss += (double)v[i] * v[i]; }
        LOG_INFO("[SPEC-TAP] feature tap layer=%d pos=%d l2=%.4f finite=%d\n", g.dspark_taps[k].layer, pos,
                 std::sqrt(ss), finite ? 1 : 0);
      }
    }
  }
  for (const auto &trace : g.traces) {
    if (!dsv41_trace::enabled(trace.layer, pos)) continue;
    const size_t n = (size_t)ggml_nelements(trace.value);
    std::vector<float> values(n);
    ggml_backend_tensor_get(trace.value, values.data(), 0,
                            values.size() * sizeof(float));
    dsv41_trace::save(trace.label, trace.layer, pos, values.data(),
                      values.size());
  }
  if (logits && g.greedy_argmax && e.full_graph_argmax_target) {
    ggml_backend_tensor_get(g.greedy_argmax, e.full_graph_argmax_target, 0, sizeof(int32_t));
    e.full_graph_argmax_ready = true;
  } else if (logits && vocab == g.logits->ne[0]) {
    ggml_backend_tensor_get(g.logits, logits, 0,
                             ggml_nbytes(g.logits));
    e.qwen4exp_full_graph_logits_ready = true;
  }
  e.deepseek_v4_full_graph_output_ready = true;
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count();
  std::array<double, kDecodeTimerCount> node_ms{};
  for (size_t i = 0; i < node_ms.size(); ++i) {
    node_ms[i] = g.node_ms_total[i] - node_ms_before[i];
    if (g.runs == 0) g.first_node_ms[i] = node_ms[i];
    else g.warm_node_ms_total[i] += node_ms[i];
  }
  if (g.runs == 0) g.first_compute_ms = ms;
  else g.warm_compute_ms += ms;
  if (++g.runs <= 2)
    LOG_INFO("[GGML-DSV41-DECODE] run=%llu pos=%d compute=%.3f ms; "
             "persistent bindings and workspace reused; graph-owned MoE bytes=0\n",
             static_cast<unsigned long long>(g.runs), pos, ms);
  if (g.runs <= 2)
    LOG_INFO("[GGML-DSV41-DECODE-NODES] run=%llu attention_host=%.3f ms "
             "native_qkv=%.3f ms cache_moe=%.3f ms hc_engram=%.3f ms "
             "router_pilot=%.3f ms logits_head=%.3f ms\n",
             static_cast<unsigned long long>(g.runs), node_ms[0], node_ms[1],
             node_ms[2], node_ms[3], node_ms[4], node_ms[5]);
  if (e.dsv41_prompt_skip_closure && pos + 1 == e.dsv41_prefill_prompt_end)
    e.dsv41_prefill_resume_floor = e.dsv41_prefill_prompt_end;
  return true;
}

// DSpark taps of the last run, token-major: dst[t][tap][D] for t < S (tap order = target_layers order).
// Returns the number of taps copied (0 if this range has none).
int read_dspark_taps(const DecodeGraph &g, float *dst, int S) {
  if (!dst || g.dspark_taps.empty()) return 0;
  const size_t ntap = g.dspark_taps.size();
  std::vector<float> col((size_t)g.D * S);
  for (size_t k = 0; k < ntap; ++k) {
    ggml_backend_tensor_get(g.dspark_taps[k].value, col.data(), 0, col.size() * sizeof(float));
    for (int t = 0; t < S; ++t)
      std::memcpy(dst + ((size_t)t * ntap + k) * g.D, col.data() + (size_t)t * g.D, (size_t)g.D * sizeof(float));
  }
  return (int)ntap;
}

bool deepseek_v41_decode_range_run(StreamingEngine &e, int lo, int hi, int pos, const int *ids,
                                   const DsvRangeIO &io) {
  if (!v41_prefill_position_valid(e, pos)) return false;
  DecodeGraph *gp = find_range_graph(&e, lo, hi);
  if (!gp || !gp->ready || !ids || !io.streams_in || !io.carry_in || !gp->hc_carry_in ||
      runtime_engine != &e || !runtime_ram || !runtime_prefetch || !runtime_scratch ||
      pos < 0 || pos >= e.max_t) return false;
  auto &g = *gp;
  if (g.expert.buffer || g.expert.capacity || g.expert_source_base || !g.expert_source_views.empty())
    throw std::logic_error("DeepSeek decode graph allocated duplicate MoE storage");
  const bool last = g.layer_hi == g.n_layers;
  g.pos = pos; g.token = *ids;
  g.ram = runtime_ram; g.prefetch = runtime_prefetch; g.scratch = runtime_scratch;
  if (g.pending_prefetch_sources.capacity() < (size_t)g.n_layers * 8)
    g.pending_prefetch_sources.reserve((size_t)g.n_layers * 8);
  const auto node_ms_before = g.node_ms_total;
  std::memcpy(g.input->data, io.streams_in, (size_t)g.D * g.HC * sizeof(float));
  std::memcpy(g.hc_carry_in->data, io.carry_in, (size_t)g.HC * sizeof(float));
  raw_swa_before_compute(g, pos);
  const auto start = std::chrono::steady_clock::now();
  const auto status = ggml_backend_sched_graph_compute(g.sched, g.graph);
  if (status == GGML_STATUS_SUCCESS) raw_swa_after_compute(g, pos);
  if (g.cache_moe_graph) v41_cache_moe_sites_release_holds();
  release_decode_prefetch_sources(g);
  v41_repin_after_pass();
  if (status != GGML_STATUS_SUCCESS)
    throw std::runtime_error("DeepSeek-V4.1 decode range graph compute failed");
  read_prefetch_predictions(g, pos);
  if (io.streams_out)
    ggml_backend_tensor_get(g.final_streams, io.streams_out, 0, (size_t)g.D * g.HC * sizeof(float));
  if (io.carry_out && g.dsv41_final_pre_mix)
    ggml_backend_tensor_get(g.dsv41_final_pre_mix, io.carry_out, 0, (size_t)g.HC * sizeof(float));
  if (last && io.hidden) ggml_backend_tensor_get(g.output, io.hidden, 0, (size_t)g.D * sizeof(float));
  for (const auto &trace : g.traces) {
    if (!dsv41_trace::enabled(trace.layer, pos)) continue;
    std::vector<float> values((size_t)ggml_nelements(trace.value));
    ggml_backend_tensor_get(trace.value, values.data(), 0, values.size() * sizeof(float));
    dsv41_trace::save(trace.label, trace.layer, pos, values.data(), values.size());
  }
  if (last && io.logits && io.vocab == g.logits->ne[0])
    ggml_backend_tensor_get(g.logits, io.logits, 0, ggml_nbytes(g.logits));
  read_dspark_taps(g, io.taps, 1);
  if (!g.dspark_taps.empty()) {  // same publication as deepseek_v41_full_graph_decode_run
    const size_t tap_bytes = (size_t)g.D * g.dspark_taps.size() * sizeof(float);
    e.spec_taps.decode.resize((size_t)g.D * g.dspark_taps.size());
    if (io.taps) {
      std::memcpy(e.spec_taps.decode.data(), io.taps, tap_bytes);
    } else {
      read_dspark_taps(g, e.spec_taps.decode.data(), 1);
    }
    e.spec_taps.decode_pos = pos;
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  if (g.runs == 0) g.first_compute_ms = ms;
  else g.warm_compute_ms += ms;
  for (size_t i = 0; i < g.node_ms_total.size(); ++i) {
    const double delta = g.node_ms_total[i] - node_ms_before[i];
    if (g.runs == 0) g.first_node_ms[i] = delta;
    else g.warm_node_ms_total[i] += delta;
  }
  if (++g.runs <= 2)
    LOG_INFO("[GGML-DSV41-DECODE] range [%d,%d) run=%llu pos=%d compute=%.3f ms\n", g.layer_lo, g.layer_hi,
             static_cast<unsigned long long>(g.runs), pos, ms);
  if (e.dsv41_prompt_skip_closure && g.layer_hi == g.n_layers && pos + 1 == e.dsv41_prefill_prompt_end)
    e.dsv41_prefill_resume_floor = e.dsv41_prefill_prompt_end;
  return true;
}

bool deepseek_v41_export_mirror_rows(const StreamingEngine &e, int pos, int S, std::vector<float> &out) {
  const int src = e.dsv41_export_kv_source;
  if (src < 0) { out.clear(); return true; }
  if (src >= (int)e.dsv41_compressed.size()) return false;
  const auto &st = e.dsv41_compressed[(size_t)src];
  const auto &c = e.model_file.architecture_config;
  const int qh = c.qk_nope + c.qk_rope, ikd = c.dsv4_indexer_key_length, rf = e.dsv41_mirror_row_floats();
  if (st.ratio != 1 || st.key_dim != qh || st.indexer_key_dim != ikd || pos < 0 || S < 1) return false;
  out.assign((size_t)S * rf, 0.0f);
  for (int t = 0; t < S; ++t) {
    const int block = pos + t;  // ratio 1: one committed row per position
    if (block >= st.cache_capacity) continue;
    std::memcpy(out.data() + (size_t)t * rf, st.keys.data() + (size_t)block * qh, (size_t)qh * sizeof(float));
    std::memcpy(out.data() + (size_t)t * rf + qh, st.indexer_keys.data() + (size_t)block * ikd,
                (size_t)ikd * sizeof(float));
  }
  return true;
}

bool deepseek_v41_verify_prepare(StreamingEngine &e, int lo, int hi, int S) {
  static const int no_tokens[kV41MaxVerifyTokens] = {};
  return S > 1 && decode_prepare_range(e, lo, hi, 0, no_tokens, S);
}

bool deepseek_v41_verify_run(StreamingEngine &e, int lo, int hi, int pos, int S, const int *ids,
                             const DsvRangeIO &io, double *compute_ms) {
  if (!v41_prefill_position_valid(e, pos)) return false;
  if (hi < 0) hi = e.model_file.architecture_config.n_layers;
  DecodeGraph *gp = find_verify_graph(&e, lo, hi, S);
  if (!gp || !gp->ready || !ids || !io.streams_in || !io.carry_in || !gp->hc_carry_in ||
      runtime_engine != &e || !runtime_ram || !runtime_prefetch || !runtime_scratch ||
      pos < 0 || pos + S > e.max_t) return false;
  auto &g = *gp;
  if (g.verify_pos >= 0)
    throw std::logic_error("DeepSeek-V4.1 verify pass started before the previous one was committed");
  if (g.expert.buffer || g.expert.capacity || g.expert_source_base || !g.expert_source_views.empty())
    throw std::logic_error("DeepSeek decode graph allocated duplicate MoE storage");
  const bool last = g.layer_hi == g.n_layers;
  g.pos = pos; g.token = ids[0];
  std::copy(ids, ids + S, g.tok_buf.begin());
  if (runtime_scratch->moe_out.size() < (size_t)g.D * S) {
    // A plain step may have sized the shared scratch for one token.
    const auto &c = e.model_file.architecture_config;
    if (!runtime_scratch->resize(kV41MaxVerifyTokens, g.D, c.n_experts, c.moe_inter, c.topk, c.n_expert_shared,
                                 c.dense_inter))
      return false;
  }
  g.ram = runtime_ram; g.prefetch = runtime_prefetch; g.scratch = runtime_scratch;
  std::memcpy(g.input->data, io.streams_in, (size_t)g.D * g.HC * S * sizeof(float));
  std::memcpy(g.hc_carry_in->data, io.carry_in, (size_t)g.HC * S * sizeof(float));
  verify_before_compute(g, pos);
  const auto start = std::chrono::steady_clock::now();
  const auto status = ggml_backend_sched_graph_compute(g.sched, g.graph);
  if (status == GGML_STATUS_SUCCESS) {
    ggml_backend_tensor_get(g.wb16, g.raw_stage.data(), 0, ggml_nbytes(g.wb16));
    ggml_backend_tensor_get(g.wb32, g.comp_stage_f32.data(), 0, ggml_nbytes(g.wb32));
  }
  v41_cache_moe_sites_release_holds();
  v41_repin_after_pass();
  if (status != GGML_STATUS_SUCCESS)
    throw std::runtime_error("DeepSeek-V4.1 verify graph compute failed");
  g.verify_pos = pos;
  if (io.streams_out)
    ggml_backend_tensor_get(g.final_streams, io.streams_out, 0, (size_t)g.D * g.HC * S * sizeof(float));
  if (io.carry_out && g.dsv41_final_pre_mix)
    ggml_backend_tensor_get(g.dsv41_final_pre_mix, io.carry_out, 0, (size_t)g.HC * S * sizeof(float));
  if (last && io.hidden) ggml_backend_tensor_get(g.output, io.hidden, 0, (size_t)g.D * S * sizeof(float));
  if (last && io.logits && io.vocab == g.logits->ne[0])
    ggml_backend_tensor_get(g.logits, io.logits, 0, ggml_nbytes(g.logits));
  read_dspark_taps(g, io.taps, S);
  if (io.mirror_out && e.dsv41_export_kv_source >= 0) {
    // The staged rows of the exported source, as verify_commit_graph keeps them (row `cap`: nothing committed).
    auto it = g.comp_src.find(e.dsv41_export_kv_source);
    if (it == g.comp_src.end() || it->second.mirrored)
      throw std::runtime_error("DeepSeek-V4.1 verify pass cannot export the next range's KV source rows");
    const auto &cs = it->second;
    const int qh = g.qk_nope + g.qk_rope, ikd = e.model_file.architecture_config.dsv4_indexer_key_length;
    const int rf = e.dsv41_mirror_row_floats();
    const size_t w32 = (size_t)g.wb32->ne[0];
    for (int t = 0; t < S; ++t) {
      float *row = io.mirror_out + (size_t)t * rf;
      if (pos + t >= cs.cap || cs.ratio != 1) { std::fill(row, row + rf, 0.0f); continue; }
      ggml_fp16_to_fp32_row(g.raw_stage.data() + ((size_t)cs.wb_key * S + t) * qh, row, qh);
      std::memcpy(row + qh, g.comp_stage_f32.data() + ((size_t)cs.wb_ikey * S + t) * w32, (size_t)ikd * sizeof(float));
    }
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  if (compute_ms) *compute_ms = ms;
  if (++g.runs <= 2)
    LOG_INFO("[GGML-DSV41-VERIFY] S=%d layers [%d,%d) run=%llu pos=%d compute=%.3f ms\n", S, g.layer_lo,
             g.layer_hi, static_cast<unsigned long long>(g.runs), pos, ms);
  return true;
}

// Opt-in gradual re-pinning (config expert_repin = true, expert_repin_swaps 4, expert_repin_min_hits 2): a few swaps
// after each decode/verify pass, while this host waits for the other one. A swap may target a pin on the other GPU
// (async upload from the DDR copy): forced long-document decode 26.7 -> 28.9 tok/s.
void v41_repin_after_pass() {
  if (!runtime_engine || !runtime_engine->expert_repin || !runtime_ram || !runtime_ram->vram_cache) return;
  const int swaps = runtime_engine->expert_repin_swaps;
  const int hits = runtime_engine->expert_repin_min_hits;
  std::function<GpuTopology::HostSrc(int, int)> src;
  if (runtime_engine)
    src = [](int layer, int expert) {
      GpuTopology::HostSrc h;
      MoEExpertBlock *b = runtime_ram->get_expert(*runtime_engine, layer, expert);
      if (b && b->slab_buffer) {
        h.ptr = b->slab_buffer;
        h.bytes = b->gate_proj.meta.size_bytes + b->up_proj.meta.size_bytes + b->down_proj.meta.size_bytes;
        h.pinned = b->slab_pinned;
      }
      return h;
    };
  // Host-side cost between graph passes; nsys shows it only as an untraced CPU gap.
  const auto repin_start = std::chrono::steady_clock::now();
  runtime_ram->vram_cache->repin_step(swaps, (uint32_t)hits, src);
  const uint64_t repin_ns = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - repin_start).count());
  g_v41_repin_ns.fetch_add(repin_ns, std::memory_order_relaxed);
  g_v41_repin_calls.fetch_add(1, std::memory_order_relaxed);
}
bool deepseek_v41_decode_rewind(StreamingEngine &e, int pos) {
  if (!v41_prefill_position_valid(e, pos)) return false;
  bool any = false;
  auto rewind = [&](DecodeGraph *g) {
    if (g && g->engine == &e && g->S == 1 && g->raw_last_pos >= pos) { g->raw_last_pos = pos - 1; any = true; }
  };
  rewind(decode.get());
  for (auto &gp : range_graphs) rewind(gp.get());
  return any;
}
bool deepseek_v41_verify_commit(StreamingEngine &e, int lo, int hi, int S, int accepted) {
  if (hi < 0) hi = e.model_file.architecture_config.n_layers;
  DecodeGraph *gp = find_verify_graph(&e, lo, hi, S);
  if (!gp || gp->verify_pos < 0 || accepted < 1 || accepted > S) return false;
  deepseek_v41_prefill_forget_continuation();  // committed decode rows: the prompt can no longer be continued
  verify_commit_graph(*gp, accepted);
  return true;
}

bool deepseek_v41_split_decode_prepare(StreamingEngine &e, int split_layer, int pos, const int *token_ids) {
  const int n = e.model_file.architecture_config.n_layers;
  return split_layer > 0 && split_layer < n &&
         decode_prepare_range(e, 0, split_layer, pos, token_ids) &&
         decode_prepare_range(e, split_layer, n, pos, token_ids);
}

bool deepseek_v41_split_decode_run(StreamingEngine &e, int split_layer, float *hidden, int pos,
                                   const int *ids, float *logits, int vocab) {
  const auto &c = e.model_file.architecture_config;
  const int n = c.n_layers;
  const size_t streams = (size_t)c.hidden * c.hc_mult, hc = (size_t)c.hc_mult;
  if (split_layer <= 0 || split_layer >= n || !hidden || !ids || e.hc_stream_elems() != streams ||
      e.hc_pending_pre_mix.size() != hc) return false;
  // The boundary that would cross the network: streams + carry, in explicit buffers.
  static thread_local std::vector<float> boundary_streams, boundary_carry;
  boundary_streams.resize(streams);
  boundary_carry.resize(hc);
  DsvRangeIO a;
  a.streams_in = e.hc_stream_data();
  a.carry_in = e.hc_pending_pre_mix.data();
  a.streams_out = boundary_streams.data();
  a.carry_out = boundary_carry.data();
  if (!deepseek_v41_decode_range_run(e, 0, split_layer, pos, ids, a)) return false;
  if (dsv41_trace::enabled(split_layer, pos)) {
    dsv41_trace::save("boundary-streams", split_layer, pos, boundary_streams.data(), streams);
    dsv41_trace::save("boundary-carry", split_layer, pos, boundary_carry.data(), hc);
  }
  e.hc_final_pre_mix.resize(hc);
  DsvRangeIO b;
  b.streams_in = boundary_streams.data();
  b.carry_in = boundary_carry.data();
  b.streams_out = e.hc_stream_data();
  b.carry_out = e.hc_final_pre_mix.data();
  b.hidden = hidden;
  b.logits = logits;
  b.vocab = vocab;
  if (!deepseek_v41_decode_range_run(e, split_layer, n, pos, ids, b)) return false;
  // Same end-of-token state the unsplit run leaves behind.
  std::memcpy(e.hc_pending_pre_mix.data(), e.hc_final_pre_mix.data(), hc * sizeof(float));
  if (logits && vocab == c.vocab) e.qwen4exp_full_graph_logits_ready = true;
  e.deepseek_v4_full_graph_output_ready = true;
  return true;
}

void deepseek_v41_full_graph_decode_shutdown() {
  if (decode) {
    try { release_decode_prefetch_sources(*decode); }
    catch (const std::exception &e) {
      LOG_ERROR("[DSV41-DECODE-PREFETCH] shutdown cleanup failed: %s\n", e.what());
    }
  }
  for (auto &range : range_graphs) {
    if (!range) continue;
    try { release_decode_prefetch_sources(*range); }
    catch (const std::exception &e) {
      LOG_ERROR("[DSV41-DECODE-PREFETCH] range shutdown cleanup failed: %s\n", e.what());
    }
  }
  v41_cache_moe_sites_reset();
  for (const auto &range : range_graphs) {
    if (!range || range->runs == 0) continue;
    const double warm_n = range->runs > 1 ? double(range->runs - 1) : 1.0;
    LOG_INFO("[GGML-DSV41-RANGE-NODES] layers=[%d,%d) runs=%llu first=%.3f warm_mean=%.3f "
             "attention_host=%.3f native_qkv=%.3f cache_moe=%.3f hc_engram=%.3f "
             "router_pilot=%.3f logits_head=%.3f ms/token (node timers may overlap)\n",
             range->layer_lo, range->layer_hi,
             static_cast<unsigned long long>(range->runs), range->first_compute_ms,
             range->warm_compute_ms / warm_n,
             range->warm_node_ms_total[0] / warm_n,
             range->warm_node_ms_total[1] / warm_n,
             range->warm_node_ms_total[2] / warm_n,
             range->warm_node_ms_total[3] / warm_n,
             range->warm_node_ms_total[4] / warm_n,
             range->warm_node_ms_total[5] / warm_n);
  }
  if (decode && decode->runs > 0)
    LOG_INFO("[DSV41-DECODE-VRAM-PREFETCH] predicted=%llu disk_hints=%llu "
             "ram_only=%llu upload_requests=%llu request_bytes=%.3f GB "
             "already_ready=%llu failed=%llu\n",
             static_cast<unsigned long long>(decode->prefetch_candidates),
             static_cast<unsigned long long>(decode->prefetch_disk_hints),
             static_cast<unsigned long long>(decode->prefetch_ram_only),
             static_cast<unsigned long long>(decode->prefetch_vram_requests),
             decode->prefetch_vram_bytes / 1.0e9,
             static_cast<unsigned long long>(decode->prefetch_vram_ready),
             static_cast<unsigned long long>(decode->prefetch_vram_failures));
  {
    // Layer-range (cluster) nodes run range graphs only; count their tokens when there is no full decode graph.
    uint64_t lane_tokens = decode ? decode->runs : 0;
    if (!lane_tokens)
      for (const auto &range : range_graphs)
        if (range) lane_tokens = std::max<uint64_t>(lane_tokens, range->runs);
    v41_decode_lane_stats_log_and_reset(lane_tokens);
    const uint64_t repin_calls =
        g_v41_repin_calls.exchange(0, std::memory_order_relaxed);
    const uint64_t repin_ns =
        g_v41_repin_ns.exchange(0, std::memory_order_relaxed);
    if (repin_calls || repin_ns) {
      const uint64_t repin_swaps =
          runtime_ram && runtime_ram->vram_cache
              ? runtime_ram->vram_cache->repin_swaps_total : 0;
      const uint64_t repin_cross =
          runtime_ram && runtime_ram->vram_cache
              ? runtime_ram->vram_cache->repin_cross_gpu_total : 0;
      LOG_INFO(
          "[DSV41-REPIN] repin_step calls=%llu total=%.3f ms mean=%.1f us/call tokens=%llu "
          "per_token=%.1f us swaps=%llu cross_gpu=%llu released_ddr=%llu\n",
          static_cast<unsigned long long>(repin_calls), static_cast<double>(repin_ns) / 1.0e6,
          repin_calls ? static_cast<double>(repin_ns) / 1.0e3 / repin_calls : 0.0,
          static_cast<unsigned long long>(lane_tokens),
          lane_tokens ? static_cast<double>(repin_ns) / 1.0e3 / lane_tokens : 0.0,
          static_cast<unsigned long long>(repin_swaps),
          static_cast<unsigned long long>(repin_cross),
          static_cast<unsigned long long>(
              runtime_ram && runtime_ram->vram_cache
                  ? runtime_ram->vram_cache->repin_released_backups_total
                  : 0));
    }
  }
  if (decode && decode->runs > 0)
    LOG_INFO("[GGML-DSV41-DECODE] summary runs=%llu first=%.3f ms "
             "warm_mean=%.3f ms (%llu runs); graph-owned MoE bytes=0\n",
             static_cast<unsigned long long>(decode->runs),
             decode->first_compute_ms,
             decode->runs > 1 ? decode->warm_compute_ms / (decode->runs - 1) : 0.0,
             static_cast<unsigned long long>(decode->runs - 1));
  if (decode && decode->runs > 0) {
    // Snapshot deltas exclude startup and prefill. Several subphase timers
    // overlap their enclosing dispatch timers, so report each separately.
    const auto delta = perf().snapshot() - decode->perf_at_first_run;
    const double ms_per_token = 1000.0 / decode->runs;
    LOG_INFO("[GGML-DSV41-DECODE-MOE] ram_get=%.3f ms/token "
             "ram_batch=%.3f ms/token upload_async=%.3f ms/token "
             "active_upload=%.3f ms/token phase3=%.3f ms/token "
             "resolve_location=%.3f ms/token ram_needed=%.3f ms/token "
             "disk_read=%.3f ms/token disk_bytes=%.3f GB "
             "gpu_upload_bytes=%.3f GB cache_misses=%llu\n",
             delta.t_ram_get_expert * ms_per_token,
             delta.t_ram_get_experts_batch * ms_per_token,
             delta.t_upload_expert_async * ms_per_token,
             delta.t_active_layer_upload * ms_per_token,
             delta.t_moe_phase3_dispatch * ms_per_token,
             delta.t_resolve_gpu_loc_total * ms_per_token,
             delta.t_ram_needed_dispatch_total * ms_per_token,
             delta.t_disk_read * ms_per_token,
             delta.bytes_disk_read / 1.0e9,
             delta.bytes_gpu_uploaded / 1.0e9,
             static_cast<unsigned long long>(delta.n_expert_cache_miss));
    const char *names[] = {"attention_host", "native_qkv", "cache_moe",
                           "hc_engram", "router_pilot", "logits_head"};
    for (size_t i = 0; i < decode->warm_node_ms_total.size(); ++i)
      LOG_INFO("[GGML-DSV41-DECODE-NODES] %s first=%.3f ms warm_mean=%.3f "
               "ms per token\n", names[i], decode->first_node_ms[i],
               decode->runs > 1
                   ? decode->warm_node_ms_total[i] / (decode->runs - 1)
                   : 0.0);
    {
      double a0 = 0, a1 = 0, a2 = 0;
      for (const auto &a : decode->layer_attention_ms) {
        a0 += a[0]; a1 += a[1]; a2 += a[2];
      }
      LOG_INFO("[GGML-DSV41-DECODE-NODES] attention split (ms/token over %llu runs): "
               "total=%.3f context_node=%.3f outproj_node=%.3f other(swa/qkv-host)=%.3f\n",
               static_cast<unsigned long long>(decode->runs),
               a0 / decode->runs, a1 / decode->runs, a2 / decode->runs,
               (a0 - a1 - a2) / decode->runs);
    }
    std::vector<std::pair<double, int>> hottest;
    for (size_t l = 0; l < decode->layer_moe_ms.size(); ++l)
      hottest.emplace_back(decode->layer_moe_ms[l][0] / decode->runs,
                           (int)l);
    std::sort(hottest.begin(), hottest.end(), std::greater<>());
    LOG_INFO("[GGML-DSV41-DECODE-NODES] MoE host time per layer (top 5): "
             "L%d=%.3f L%d=%.3f L%d=%.3f L%d=%.3f L%d=%.3f ms\n",
             hottest.size() > 0 ? hottest[0].second : -1,
             hottest.size() > 0 ? hottest[0].first : 0.0,
             hottest.size() > 1 ? hottest[1].second : -1,
             hottest.size() > 1 ? hottest[1].first : 0.0,
             hottest.size() > 2 ? hottest[2].second : -1,
             hottest.size() > 2 ? hottest[2].first : 0.0,
             hottest.size() > 3 ? hottest[3].second : -1,
             hottest.size() > 3 ? hottest[3].first : 0.0,
             hottest.size() > 4 ? hottest[4].second : -1,
             hottest.size() > 4 ? hottest[4].first : 0.0);
  }
  range_graphs.clear();
  verify_graphs.clear();
  g_attention_state_owner.clear();
  decode.reset(); runtime_engine = nullptr; runtime_ram = nullptr;
  runtime_prefetch = nullptr; runtime_scratch = nullptr;
}
void deepseek_v41_decode_forget_attention_state() { g_attention_state_owner.clear(); }
#else
void deepseek_v41_decode_forget_attention_state() {}
bool deepseek_v41_graph_runtime(StreamingEngine &, RAMSafetyManager *&,
                                LockFreePrefetcher *&, LayerScratch *&) { return false; }
bool deepseek_v41_full_graph_decode_enabled() { return false; }
void deepseek_v41_bind_graph_runtime(StreamingEngine &, RAMSafetyManager &,
                                     LockFreePrefetcher &, LayerScratch &) {}
void deepseek_v41_full_graph_moe_forward(StreamingEngine &, int,
                                         const float *, int, int, float *,
                                         const int *) {}
void deepseek_v41_full_graph_attention_forward(StreamingEngine &, int,
                                               const float *, int, int,
                                               float *) {}
bool deepseek_v41_full_graph_decode_prepare(StreamingEngine &, int, const int *) {
  return false;
}
bool deepseek_v41_full_graph_decode_run(StreamingEngine &, float *, int,
                                        const int *, float *, int) { return false; }
void deepseek_v41_full_graph_decode_shutdown() {}
bool deepseek_v41_decode_range_prepare(StreamingEngine &, int, int, int, const int *) { return false; }
bool deepseek_v41_decode_range_run(StreamingEngine &, int, int, int, const int *, const DsvRangeIO &) { return false; }
bool deepseek_v41_split_decode_prepare(StreamingEngine &, int, int, const int *) { return false; }
bool deepseek_v41_split_decode_run(StreamingEngine &, int, float *, int, const int *, float *, int) { return false; }
bool deepseek_v41_verify_prepare(StreamingEngine &, int, int, int) { return false; }
bool deepseek_v41_verify_run(StreamingEngine &, int, int, int, int, const int *, const DsvRangeIO &, double *) {
  return false;
}
bool deepseek_v41_verify_commit(StreamingEngine &, int, int, int, int) { return false; }
bool deepseek_v41_decode_rewind(StreamingEngine &, int) { return false; }
bool deepseek_v41_export_mirror_rows(const StreamingEngine &, int, int, std::vector<float> &) { return false; }
#endif
