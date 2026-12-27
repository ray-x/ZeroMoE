// Qwen4Exp full graph: adaptive expert promotion (docs/design/expert-promotion.md).
//
// After each run (one token of plain decode, or the committed prefix of an MTP window) this reads
// the routed ids of every layer, lets ExpertPromotionPolicy plan promotions, copies the promoted
// experts' planes from the pinned host arena into the victims' device slots on a side stream, and
// rewrites the route tables so the victim is computed on the CPU from the next run on and the
// promoted expert on the GPU once its copy has landed (evict now, resident after the copy).

#include "ggml_qwen4exp_graph_internal.hpp"
#include "graph_settings_global.hpp"
#include "live_telemetry.hpp"
#include "moe_partial_route.hpp"
#include "nvtx_range.hpp"
#include <algorithm>
#include <sstream>

#if defined(ZEROMOE_USE_GGML_CUDA)

using namespace qwen4exp_graph;

namespace {

using zeromoe::graph::ExpertPromotionPolicy;
using zeromoe::graph::PromotionAction;
using zeromoe::graph::PromotionConfig;

bool promotion_streams(FullGraph &g) {
  if (cudaSetDevice(g.device) != cudaSuccess) return false;
  if (!g.promo_stream &&
      cudaStreamCreateWithFlags(&g.promo_stream, cudaStreamNonBlocking) != cudaSuccess)
    return false;
  if (!g.promo_table_stream &&
      cudaStreamCreateWithFlags(&g.promo_table_stream, cudaStreamNonBlocking) != cudaSuccess)
    return false;
  return g.promo_event ||
         cudaEventCreateWithFlags(&g.promo_event, cudaEventDisableTiming) == cudaSuccess;
}

bool promotion_init(FullGraph &g) {
  const auto &c = g.engine->model_file.architecture_config;
  // The tap is one 1-D buffer: layer l's [topk, S] ids sit at ((l * S) + t) * topk (build.cpp), so an S>1 window graph
  // has topk * n_layers * S elements, not a [topk * n_layers, S] matrix.
  if (!g.usage_track_ids || g.usage_track_ids->type != GGML_TYPE_I32 ||
      ggml_nelements(g.usage_track_ids) != static_cast<int64_t>(c.topk) * g.n_layers * std::max(g.S, 1))
    return false;
  std::vector<std::vector<int>> slots(static_cast<size_t>(g.n_layers));
  size_t hot_layers = 0;
  for (const auto &[layer, ids] : g.split_gpu_expert_ids) {
    if (layer < 0 || layer >= g.n_layers) continue;
    const auto it = g.promo_layers.find(layer);
    if (it == g.promo_layers.end()) continue;
    const auto &pl = it->second;
    bool complete = pl.remap_gpu && pl.remap_cpu && pl.mask_gpu && pl.mask_cpu;
    for (const auto &plane : pl.plane)
      complete = complete && plane.dst && plane.dst->data && plane.src && plane.bytes > 0;
    if (!complete) continue;
    slots[static_cast<size_t>(layer)] = ids;
    ++hot_layers;
  }
  if (hot_layers == 0) return false;
  const auto &tun = zeromoe::graphsettings::active_settings().tun;
  PromotionConfig cfg;
  cfg.enabled = g.engine->qwen4exp_expert_promotion >= 2;
  cfg.cap = static_cast<int>(tun.promo_cap.value);
  cfg.burst_extra = static_cast<int>(tun.promo_burst.value);
  cfg.min_misses = static_cast<int>(tun.promo_min_misses.value);
  cfg.freq_weight = static_cast<uint64_t>(tun.promo_freq_weight.value);
  cfg.decay_every = static_cast<uint32_t>(tun.promo_decay_every.value);
  g.promo = std::make_unique<ExpertPromotionPolicy>(cfg, c.n_experts, slots);
  if (!promotion_streams(g)) {
    g.promo.reset();
    return false;
  }
  LOG_INFO("[EXPERT-PROMOTION] %s: %zu layers with hot sets, cap=%d/token burst=+%d for %d tokens, "
           "min_misses=%d, eviction=last_used+%llu*hits\n",
           cfg.enabled ? "promoting" : "observing only (frozen set)", hot_layers, cfg.cap,
           cfg.burst_extra, cfg.burst_tokens, cfg.min_misses,
           static_cast<unsigned long long>(cfg.freq_weight));
  return true;
}

// Slot `slot` of `layer` holds `expert` from now on (or as soon as the copy on promo_stream has
// landed): note it for this graph and for the graph that owns the arena.
void record_slot(FullGraph &g, int layer, int slot, int expert) {
  FullGraph *owner = expert_arena_owner(g);
  for (FullGraph *f : {&g, owner == &g ? nullptr : owner}) {
    if (!f) continue;
    const auto it = f->split_gpu_expert_ids.find(layer);
    if (it != f->split_gpu_expert_ids.end() && static_cast<size_t>(slot) < it->second.size())
      it->second[static_cast<size_t>(slot)] = expert;
  }
}

// Rewrite the four route tables of `layer` from the policy's residency (same encoding as
// build_expert_split_tables) and refresh the early-ready lane's cached and device copies.
void write_tables(FullGraph &g, int layer) {
  const int E = g.engine->model_file.architecture_config.n_experts;
  auto &pl = g.promo_layers.at(layer);
  ZE_NVTX("pt.all");
  std::vector<int32_t> gpu_index(static_cast<size_t>(E), -1), cpu_index(static_cast<size_t>(E), -1);
  { ZE_NVTX("pt.maps");
  for (int e = 0; e < E; ++e) {
    const int s = g.promo->slot_of(layer, e);
    if (s >= 0) gpu_index[static_cast<size_t>(e)] = s;
    else cpu_index[static_cast<size_t>(e)] = e;
  }
  }
  const auto gm = [&]{ ZE_NVTX("pt.build"); return moe_partial::ExpertBranchMap::build(gpu_index, 1, true, {}, moe_partial::SentinelPolicy::Auto); }();
  const auto cm = [&]{ ZE_NVTX("pt.build"); return moe_partial::ExpertBranchMap::build(cpu_index, 1, true, {}, moe_partial::SentinelPolicy::Auto); }();
  std::memcpy(pl.remap_gpu->data, gm.route_ids().data(), gm.route_ids().size() * sizeof(int32_t));
  std::memcpy(pl.remap_cpu->data, cm.route_ids().data(), cm.route_ids().size() * sizeof(int32_t));
  std::memcpy(pl.mask_gpu->data, gm.route_mask().data(), gm.route_mask().size() * sizeof(float));
  std::memcpy(pl.mask_cpu->data, cm.route_mask().data(), cm.route_mask().size() * sizeof(float));
  const auto lane = g.early_ready.find(layer);
  if (lane == g.early_ready.end()) return;
  EarlyReadyLane &early = *lane->second;
  { ZE_NVTX("pt.refresh"); early.refresh_routes(); }
  ZE_NVTX("pt.upload");
  if (early.resident_tables) {
    ggml_tensor *host[4] = {pl.remap_gpu, pl.remap_cpu, pl.mask_gpu, pl.mask_cpu};
    // Four small copies per dirty layer used to be synchronous (ggml_backend_tensor_set, about 18 us each, 2.1 ms per
    // verify cycle across about 28 dirty layers). Queue them on a dedicated stream; promote.cpp synchronises it once
    // per step, after every dirty layer has been written.
    for (int i = 0; i < 4; ++i)
      if (early.gpu_tables[i])
        cudaMemcpyAsync(early.gpu_tables[i]->data, host[i]->data, ggml_nbytes(host[i]), cudaMemcpyHostToDevice,
                        g.promo_table_stream);
  }
}

}  // namespace

namespace {

struct PredictStats {
  uint64_t layers_tokens = 0;      // (layer, token) pairs with a prediction
  uint64_t actual = 0, hit = 0;    // routed experts, and how many the prediction contained
  uint64_t actual_cold = 0, cold_hit = 0;   // routed experts that were not resident, and how many were predicted
  uint64_t predicted_cold = 0, predicted_cold_used = 0;   // predicted non-resident experts, and how many were routed
};
PredictStats g_pred;

}  // namespace

void qwen4exp_publish_placement(const FullGraph &g) {
  using zeromoe::live::SlotState;
  auto *live = zeromoe::live::channel();
  if (!live) return;
  live->graph_clear();
  using zeromoe::live::kPinned;
  // Without promotion the startup set never changes.
  const uint32_t hot_set = g.engine->qwen4exp_expert_promotion >= 2 ? 0 : kPinned;
  const int n_experts = g.engine->model_file.architecture_config.n_experts;
  const int whole = std::clamp(g.device_expert_layers, 0, g.n_layers);
  const int first = g.device_expert_trailing ? g.n_layers - whole : 0;
  for (int l = first; l < first + whole; ++l)
    if (!is_cpu_affinity_layer(l))
      for (int e = 0; e < n_experts; ++e) live->graph_slot(g.device, l, e, e, SlotState::Ready, kPinned);
  for (const auto &[layer, ids] : g.split_gpu_expert_ids)
    for (size_t s = 0; s < ids.size(); ++s)
      live->graph_slot(g.device, layer, static_cast<int>(s), ids[s], SlotState::Ready, hot_set);
  for (const auto &[layer, ids] : g.split_gpu1_expert_ids) {
    const auto it = g.split_gpu_expert_ids.find(layer);
    const size_t base = it == g.split_gpu_expert_ids.end() ? 0 : it->second.size();
    for (size_t s = 0; s < ids.size(); ++s)
      live->graph_slot(g.gpu1_device, layer, static_cast<int>(base + s), ids[s], SlotState::Ready, kPinned);
  }
}

void qwen4exp_promotion_handover(FullGraph &from, FullGraph &to) {
  if (!from.promo) return;  // nothing was swapped yet
  cudaStreamSynchronize(from.promo_stream);
  for (const auto &a : from.promo_pending) from.promo->confirm(a);
  from.promo_pending.clear();
  if (!promotion_streams(to)) return;
  to.promo = std::move(from.promo);
  to.promo_steps = from.promo_steps;
  to.split_gpu_expert_ids = from.split_gpu_expert_ids;
  for (int l = 0; l < to.n_layers; ++l)
    if (to.promo->slots(l) > 0) write_tables(to, l);
  cudaStreamSynchronize(to.promo_table_stream);
}

// Call after a run has completed (device idle) and `tokens` of its tokens are committed.
void qwen4exp_promotion_step(FullGraph &g, int tokens) {
  if (g.engine->qwen4exp_expert_promotion <= 0 || !g.decode_mode || tokens < 1) return;
  ZE_NVTX("promo.step");
  if (!g.promo && !promotion_init(g)) {
    static bool warned = false;
    if (!warned) { warned = true; LOG_WARN("[EXPERT-PROMOTION] unavailable for this graph; static hot set\n"); }
    g.engine->qwen4exp_expert_promotion = 0;
    return;
  }
  ExpertPromotionPolicy &policy = *g.promo;
  const auto &c = g.engine->model_file.architecture_config;
  std::vector<uint8_t> dirty(static_cast<size_t>(g.n_layers), 0);

  // 1. routed ids of the committed tokens, counted against the residency the run actually executed with
  const size_t row = static_cast<size_t>(c.topk) * g.n_layers;
  g.promo_ids_host.resize(row * static_cast<size_t>(g.S));
  { ZE_NVTX("promo.get");
  ggml_backend_tensor_get(g.usage_track_ids, g.promo_ids_host.data(), 0,
                          g.promo_ids_host.size() * sizeof(int32_t)); }
  const int ntok = std::min(tokens, g.S);
  auto *live = zeromoe::live::channel();
  const uint64_t routed_before = policy.stats().routed, misses_before = policy.stats().misses;
  if (live && !live->direct_routes()) live->use_direct_routes();
  { ZE_NVTX("promo.count");
  for (int t = 0; t < ntok; ++t)
    for (int l = 0; l < g.n_layers; ++l) {
      if (policy.slots(l) == 0) continue;
      const int32_t *ids = &g.promo_ids_host[(static_cast<size_t>(l) * g.S + static_cast<size_t>(t)) * c.topk];
      if (Logger::instance().would_log(LogLevel::DEBUG)) {
  std::ostringstream line;
  line << "[PROMO-TRACE] "
       << (g.promo_steps + static_cast<uint64_t>(t)) << ' ' << t << ' ' << l;
  for (int k = 0; k < c.topk; ++k)
    line << ' ' << ids[k] << ':'
         << (ids[k] >= 0 && ids[k] < c.n_experts && policy.resident(l, ids[k]) ? 1 : 0);
  LOG_DEBUG("%s\n", line.str().c_str());
}
      // next-layer prediction (early-ready lane): layer l's lane predicted layer l+1's routing for each of its tokens
      {
        const auto lane = g.early_ready.find(l);
        if (lane != g.early_ready.end() && lane->second->prediction && l + 1 < g.n_layers &&
            lane->second->prediction_layer == l + 1 && policy.slots(l + 1) > 0) {
          const int k = std::min<int>(c.topk, 64);
          std::vector<int32_t> pred(static_cast<size_t>(k) * g.S);
          if (ggml_nbytes(lane->second->prediction) >= pred.size() * sizeof(int32_t)) {
            ggml_backend_tensor_get(lane->second->prediction, pred.data(), 0, pred.size() * sizeof(int32_t));
            const int32_t *mine = &pred[static_cast<size_t>(t) * k];
            const int32_t *actual = &g.promo_ids_host[(static_cast<size_t>(l + 1) * g.S + static_cast<size_t>(t)) * c.topk];
            ++g_pred.layers_tokens;
            for (int i = 0; i < k; ++i) {
              const bool in_pred = std::find(mine, mine + k, actual[i]) != mine + k;
              const bool cold = actual[i] >= 0 && actual[i] < c.n_experts && !policy.resident(l + 1, actual[i]);
              ++g_pred.actual; g_pred.hit += in_pred;
              if (cold) { ++g_pred.actual_cold; g_pred.cold_hit += in_pred; }
            }
            for (int i = 0; i < k; ++i) {
              if (mine[i] < 0 || mine[i] >= c.n_experts || policy.resident(l + 1, mine[i])) continue;
              ++g_pred.predicted_cold;
              g_pred.predicted_cold_used += std::find(actual, actual + c.topk, mine[i]) != actual + c.topk;
            }
          }
        }
      }
      for (int k = 0; k < c.topk; ++k)
        if (ids[k] >= 0 && ids[k] < c.n_experts) {
          policy.note_routed(l, ids[k]);
          if (live) live->route(l, ids[k]);
        }
    }
  }
  if (live) {
    const uint64_t misses = policy.stats().misses - misses_before;
    live->count(policy.stats().routed - routed_before - misses, misses);
  }

  // 2. copies that have landed make their experts resident
  if (!g.promo_pending.empty()) {
    if (cudaEventQuery(g.promo_event) == cudaSuccess) {
      for (const auto &a : g.promo_pending) {
        policy.confirm(a);
        dirty[static_cast<size_t>(a.layer)] = 1;
        if (live) live->graph_slot(g.device, a.layer, a.slot, a.expert_in, zeromoe::live::SlotState::Ready, zeromoe::live::kPromoted);
      }
      if (live) live->header()->promotions.fetch_add(g.promo_pending.size(), std::memory_order_relaxed);
      g.promo_pending.clear();
    } else {
      ++g.promo_late;
    }
  }

  // 3. plan, unless the previous batch of copies is still in flight
  if (g.promo_pending.empty()) {
    std::vector<PromotionAction> actions;
    { ZE_NVTX("promo.plan"); actions = policy.plan(tokens); }
    ZE_NVTX("promo.copy");
    for (const auto &a : actions) {
      auto &pl = g.promo_layers.at(a.layer);
      for (const auto &plane : pl.plane)
        cudaMemcpyAsync(static_cast<uint8_t *>(plane.dst->data) + static_cast<size_t>(a.slot) * plane.bytes,
                        plane.src + static_cast<size_t>(a.expert_in) * plane.stride, plane.bytes,
                        cudaMemcpyHostToDevice, g.promo_stream);
      // The arena outlives this graph. The next one reads from its owner which expert each slot
      // holds.
      record_slot(g, a.layer, a.slot, a.expert_in);
      dirty[static_cast<size_t>(a.layer)] = 1;
      if (live) live->graph_slot(g.device, a.layer, a.slot, a.expert_in, zeromoe::live::SlotState::Uploading, zeromoe::live::kPromoted);
    }
    if (live) live->header()->evictions.fetch_add(actions.size(), std::memory_order_relaxed);
    if (!actions.empty()) {
      cudaEventRecord(g.promo_event, g.promo_stream);
      g.promo_pending = std::move(actions);
    }
  }

  // 4. route tables of every layer whose residency changed
  { ZE_NVTX("promo.tables");
  for (int l = 0; l < g.n_layers; ++l)
    if (dirty[static_cast<size_t>(l)]) write_tables(g, l);
  ZE_NVTX("pt.sync");
  cudaStreamSynchronize(g.promo_table_stream); }

  g.promo_steps += static_cast<uint64_t>(tokens);
  if (g.promo_steps / 100 != (g.promo_steps - static_cast<uint64_t>(tokens)) / 100) {
    const auto &st = policy.stats();
    const double hits = static_cast<double>(st.hits_static + st.hits_promoted);
    LOG_INFO("[EXPERT-PROMOTION] tokens=%llu routed=%llu miss=%.2f%% planned=%llu confirmed=%llu late=%llu | "
             "hits from promoted=%.1f%% wasted=%llu first_use=%.1f tokens\n",
             static_cast<unsigned long long>(g.promo_steps), static_cast<unsigned long long>(st.routed),
             st.routed ? 100.0 * static_cast<double>(st.misses) / static_cast<double>(st.routed) : 0.0,
             static_cast<unsigned long long>(st.planned), static_cast<unsigned long long>(st.confirmed),
             static_cast<unsigned long long>(g.promo_late),
             hits > 0 ? 100.0 * static_cast<double>(st.hits_promoted) / hits : 0.0,
             static_cast<unsigned long long>(st.wasted),
             st.first_use_n ? static_cast<double>(st.first_use_tokens) / static_cast<double>(st.first_use_n) : 0.0);
    if (g_pred.layers_tokens)
      LOG_INFO("[NEXT-LAYER-PREDICTION] samples=%llu recall@%d=%.1f%% | cold experts: recall=%.1f%% (%llu of %llu) "
               "precision=%.1f%% (%llu of %llu predicted cold were used)\n",
               static_cast<unsigned long long>(g_pred.layers_tokens), c.topk,
               100.0 * static_cast<double>(g_pred.hit) / static_cast<double>(g_pred.actual),
               g_pred.actual_cold ? 100.0 * static_cast<double>(g_pred.cold_hit) / static_cast<double>(g_pred.actual_cold) : 0.0,
               static_cast<unsigned long long>(g_pred.cold_hit), static_cast<unsigned long long>(g_pred.actual_cold),
               g_pred.predicted_cold ? 100.0 * static_cast<double>(g_pred.predicted_cold_used) / static_cast<double>(g_pred.predicted_cold) : 0.0,
               static_cast<unsigned long long>(g_pred.predicted_cold_used), static_cast<unsigned long long>(g_pred.predicted_cold));
  }
}

#endif  // ZEROMOE_USE_GGML_CUDA
