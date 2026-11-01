// GLM5Next full graph: run-time promotion of cold experts into free slots of the aliased VRAM cache.
//
// The decode graph reads every expert through a per-layer hot map (cache slot) and a cold map (CPU lane). After each
// decode pass this file copies experts that the CPU lane just had to compute from their pinned DDR copy into a free
// cache slot on a private stream, then moves them from the cold map to the hot map once the copy has finished. The
// tensors never change address: only the route maps and the lane's host route tables are rewritten, between runs.
// A slot is evicted (least recently used) by removing its expert from the hot map before the new copy is queued.

#include "graph_config.hpp"
#include "graph_settings_global.hpp"
#include "ggml_glm5next_graph_impl.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)

using namespace glm5next_graph;

namespace glm5next_graph {

namespace {

constexpr int kVerifyFirst = 8;

void promote_worker_main(FullGraph *g);

// Byte offset and size of the gate/up/down planes inside a cache slot (the layout make_alias_weight addresses).
bool plane_layout(FullGraph &g, int layer, OffloadState &o, size_t stride, size_t off[3], size_t bytes[3]) {
  const size_t n_experts = (size_t)g.engine->model_file.architecture_config.n_experts;
  if (n_experts == 0)
    return false;
  const std::string base = "blk." + std::to_string(layer) + ".";
  const char *stems[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
  size_t at = 0;
  for (int k = 0; k < 3; ++k) {
    const GGUFTensor *t = model_tensor(*g.engine, base + stems[k]);
    if (!t || t->size_bytes % n_experts != 0)
      return false;
    bytes[k] = (size_t)t->size_bytes / n_experts;
    off[k] = at;
    if (o.arena->plane_bytes(layer, k) != bytes[k])
      return false;
    at += bytes[k];
  }
  return at <= stride;
}

bool configure(FullGraph &g, OffloadState &o) {
  const auto &c = g.engine->model_file.architecture_config;
  size_t layers = 0, free_slots = 0;
  for (int layer = c.first_dense; layer < c.n_layers; ++layer) {
    if ((size_t)layer >= g.partial_experts.size())
      break;
    PartialExpertLayer &p = g.partial_experts[(size_t)layer];
    p.dyn_owner.clear();
    if (!p.vram_layer_base || p.vram_layer_slots == 0 || p.vram_slot_by_expert.size() != (size_t)c.n_experts ||
        !offload_layer(layer) || !g.early_ready.count(layer) || !p.hot_map || !p.cold_map)
      continue;
    size_t off[3], bytes[3];
    if (!plane_layout(g, layer, o, p.vram_slot_stride, off, bytes))
      continue;
    p.dyn_owner.assign(p.vram_layer_slots, -1);
    p.dyn_use.assign(p.vram_layer_slots, 0);
    p.dyn_busy.assign(p.vram_layer_slots, 0);
    p.is_cold.assign((size_t)c.n_experts, 0);
    for (int e : p.hot) {
      const int32_t slot = p.vram_slot_by_expert[(size_t)e];
      if (slot >= 0 && (size_t)slot < p.vram_layer_slots)
        p.dyn_owner[(size_t)slot] = -2;
    }
    for (int e : p.cold)
      if (e >= 0 && e < c.n_experts)
        p.is_cold[(size_t)e] = 1;
    ++layers;
    for (int32_t owner : p.dyn_owner)
      free_slots += owner == -1;
  }
  int previous_device = 0;
  cudaGetDevice(&previous_device);
  cudaSetDevice(g.device);
  const bool stream_ok = g.promo_stream ||
                         cudaStreamCreateWithFlags(&g.promo_stream, cudaStreamNonBlocking) == cudaSuccess;
  cudaSetDevice(previous_device);
  if (!stream_ok)
    return false;
  g.promo_worker = std::make_unique<FullGraph::PromoWorker>();
  g.promo_worker->thread = std::thread(promote_worker_main, &g);
  LOG_INFO("[GLM5NEXT-PROMO] enabled: budget=%ld per step, %zu layers, %zu free cache slots (%.2f GiB)\n",
           zeromoe::graphsettings::active_settings().tun.promote_budget.value, layers, free_slots,
           (double)free_slots * (double)(g.partial_experts.empty() ? 0 : g.partial_experts[(size_t)c.first_dense].vram_slot_stride) /
               (1024.0 * 1024.0 * 1024.0));
  return layers > 0 && free_slots > 0;
}

constexpr size_t kChunkBytes = 512 * 1024;

// Copies queued experts one chunk at a time, waiting for each chunk: at most half a MiB of promotion traffic is ever
// ahead of a latency-sensitive copy on the same link.
void promote_worker_main(FullGraph *g) {
  FullGraph::PromoWorker &w = *g->promo_worker;
  cudaSetDevice(g->device);
  for (;;) {
    FullGraph::PromoTask task;
    {
      std::unique_lock<std::mutex> lock(w.m);
      w.cv.wait(lock, [&] { return w.stopping || !w.queue.empty(); });
      if (w.stopping)
        return;
      task = w.queue.front();
      w.queue.pop_front();
    }
    bool ok = true;
    for (int k = 0; k < 3 && ok; ++k)
      for (size_t at = 0; at < task.bytes[k] && ok; at += kChunkBytes) {
        const size_t n = std::min(kChunkBytes, task.bytes[k] - at);
        ok = cudaMemcpyAsync(task.dst + task.off[k] + at, static_cast<const uint8_t *>(task.src[k]) + at, n,
                             cudaMemcpyHostToDevice, g->promo_stream) == cudaSuccess &&
             cudaStreamSynchronize(g->promo_stream) == cudaSuccess;
      }
    std::lock_guard<std::mutex> lock(w.m);
    w.done.push_back({task.layer, task.slot, task.expert, ok});
  }
}

// Compares a freshly published slot against its DDR source (the first few promotions only).
void verify(FullGraph &g, OffloadState &o, const FullGraph::PromoDone &job, const PartialExpertLayer &p) {
  size_t off[3], bytes[3];
  if (!plane_layout(g, job.layer, o, p.vram_slot_stride, off, bytes))
    return;
  bool ok = true;
  for (int k = 0; k < 3 && ok; ++k) {
    std::vector<uint8_t> back(bytes[k]);
    const uint8_t *dev = p.vram_layer_base + (size_t)job.slot * p.vram_slot_stride + off[k];
    ok = cudaMemcpy(back.data(), dev, bytes[k], cudaMemcpyDeviceToHost) == cudaSuccess &&
         std::memcmp(back.data(), o.arena->ptr(job.layer, job.expert, k), bytes[k]) == 0;
  }
  LOG_INFO("[GLM5NEXT-PROMO] verify layer=%d expert=%d slot=%d: %s\n", job.layer, job.expert, job.slot,
           ok ? "slot matches the DDR copy" : "MISMATCH");
  if (!ok)
    g.promo_off = true;
}

}  // namespace

void promote_step(FullGraph &g) {
  const long budget = zeromoe::graphsettings::active_settings().tun.promote_budget.value;
  if (budget <= 0 || g.promo_off || !g.vram_reference_experts || g.partial_experts.empty() ||
      g.early_ready.empty() || !g.decode_mode)
    return;
  OffloadState *o = get_offload(*g.engine);
  if (!o || !o->arena || !o->residency || !o->store)
    return;
  if (!g.promo_configured) {
    g.promo_configured = true;
    if (!configure(g, *o)) {
      g.promo_off = true;
      LOG_WARN("[GLM5NEXT-PROMO] no layer can take promotions (needs free cache slots: lower pinned_vram_capacity); disabled\n");
      return;
    }
  }
  const auto &c = g.engine->model_file.architecture_config;
  const auto step_started = std::chrono::steady_clock::now();
  const uint64_t clock = ++g.promo_clock;
  ++g.promo_steps;
  std::vector<uint8_t> dirty(g.partial_experts.size(), 0);

  // 1. Publish finished copies: the expert moves from the cold map to the hot map.
  std::vector<FullGraph::PromoDone> finished;
  {
    std::lock_guard<std::mutex> lock(g.promo_worker->m);
    finished.swap(g.promo_worker->done);
  }
  for (const FullGraph::PromoDone &job : finished) {
    --g.promo_pending;
    PartialExpertLayer &p = g.partial_experts[(size_t)job.layer];
    p.dyn_busy[(size_t)job.slot] = 0;
    if (!job.ok) {
      LOG_WARN("[GLM5NEXT-PROMO] copy failed: %s; promotion disabled\n", cudaGetErrorString(cudaGetLastError()));
      p.dyn_owner[(size_t)job.slot] = -1;
      p.is_cold[(size_t)job.expert] = 1;
      g.promo_off = true;
      continue;
    }
    const auto cold = std::find(p.cold.begin(), p.cold.end(), job.expert);
    if (cold != p.cold.end())
      p.cold.erase(cold);
    p.hot.push_back(job.expert);
    p.vram_slot_by_expert[(size_t)job.expert] = job.slot;
    p.is_cold[(size_t)job.expert] = 0;
    p.dyn_use[(size_t)job.slot] = clock;
    dirty[(size_t)job.layer] = 1;
    ++g.promo_published;
    if (g.promo_verified < kVerifyFirst) {
      ++g.promo_verified;
      verify(g, *o, job, p);
    }
  }

  // 2. Observe this pass's routes: refresh recency of promoted experts, collect the experts the CPU lane computed.
  std::vector<std::vector<int32_t>> misses(g.partial_experts.size());
  for (auto &[layer, lane] : g.early_ready) {
    if (layer < 0 || (size_t)layer >= g.partial_experts.size() || !lane)
      continue;
    PartialExpertLayer &p = g.partial_experts[(size_t)layer];
    if (p.dyn_owner.empty())
      continue;
    for (int32_t e : lane->last_route_ids) {
      if (e < 0 || e >= c.n_experts)
        continue;
      const int32_t slot = p.vram_slot_by_expert[(size_t)e];
      if (slot >= 0 && (size_t)slot < p.dyn_owner.size() && p.dyn_owner[(size_t)slot] == e) {
        p.dyn_use[(size_t)slot] = clock;
        ++g.promo_dyn_hits;
      } else if (p.is_cold[(size_t)e] == 1) {
        ++g.promo_misses;
        auto &v = misses[(size_t)layer];
        if (std::find(v.begin(), v.end(), e) == v.end())
          v.push_back(e);
      }
    }
  }

  // 3. Queue copies, one expert per layer per round so no layer takes the whole budget; the first layer rotates.
  const int first = c.first_dense;
  const int n_layers = c.n_layers;
  long queued = 0;
  bool progress = true;
  std::vector<size_t> next(g.partial_experts.size(), 0);
  while (queued < budget && progress && !g.promo_off && g.promo_pending < (size_t)(2 * budget)) {
    progress = false;
    for (int i = 0; i < n_layers - first && queued < budget; ++i) {
      const int layer = first + (int)((i + g.promo_steps) % (uint64_t)(n_layers - first));
      auto &cand = misses[(size_t)layer];
      PartialExpertLayer &p = g.partial_experts[(size_t)layer];
      if (p.dyn_owner.empty())
        continue;
      while (next[(size_t)layer] < cand.size()) {
        const int expert = cand[next[(size_t)layer]++];
        if (p.is_cold[(size_t)expert] != 1 || !o->residency->ready({layer, expert}) ||
            !o->store->is_pinned(layer, expert) || !o->arena->ptr(layer, expert, 0)) {
          ++g.promo_skipped;
          continue;
        }
        // A never-used dynamic slot first, else the least recently used idle one that this pass did not touch.
        int slot = -1;
        for (size_t s = 0; s < p.dyn_owner.size(); ++s)
          if (p.dyn_owner[s] == -1) {
            slot = (int)s;
            break;
          }
        int victim = -1;
        if (slot < 0) {
          uint64_t oldest = clock;
          for (size_t s = 0; s < p.dyn_owner.size(); ++s)
            if (p.dyn_owner[s] >= 0 && !p.dyn_busy[s] && p.dyn_use[s] < oldest) {
              oldest = p.dyn_use[s];
              slot = (int)s;
            }
          if (slot < 0)
            break;  // every dynamic slot of this layer is in use or in flight
          victim = p.dyn_owner[(size_t)slot];
        }
        size_t off[3], bytes[3];
        if (!plane_layout(g, layer, *o, p.vram_slot_stride, off, bytes)) {
          g.promo_off = true;
          break;
        }
        uint8_t *dst = p.vram_layer_base + (size_t)slot * p.vram_slot_stride;
        // The victim leaves the hot map first: nothing reads the slot while it is overwritten.
        if (victim >= 0) {
          p.hot.erase(std::find(p.hot.begin(), p.hot.end(), victim));
          p.vram_slot_by_expert[(size_t)victim] = -1;
          p.cold.push_back(victim);
          p.is_cold[(size_t)victim] = 1;
          dirty[(size_t)layer] = 1;
          ++g.promo_evictions;
        }
        FullGraph::PromoTask task;
        task.layer = layer;
        task.slot = slot;
        task.expert = expert;
        task.dst = dst;
        for (int k = 0; k < 3; ++k) {
          task.src[k] = o->arena->ptr(layer, expert, k);
          task.off[k] = off[k];
          task.bytes[k] = bytes[k];
        }
        p.dyn_owner[(size_t)slot] = expert;
        p.dyn_busy[(size_t)slot] = 1;
        p.dyn_use[(size_t)slot] = clock;
        p.is_cold[(size_t)expert] = 2;
        {
          std::lock_guard<std::mutex> lock(g.promo_worker->m);
          g.promo_worker->queue.push_back(task);
        }
        g.promo_worker->cv.notify_one();
        ++g.promo_pending;
        ++g.promo_started;
        ++queued;
        progress = true;
        break;  // one per layer per round
      }
    }
  }

  // 4. Rewrite the maps of every layer whose residency changed.
  for (size_t layer = 0; layer < dirty.size(); ++layer)
    if (dirty[layer] && !refresh_alias_maps(g, (int)layer)) {
      LOG_ERROR("[GLM5NEXT-PROMO] map refresh failed for layer %zu; promotion disabled\n", layer);
      g.promo_off = true;
      g.ready = false;
      return;
    }

  g.promo_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_started).count();
  if (g.promo_steps % 64 == 0) {
    const uint64_t seen = g.promo_dyn_hits + g.promo_misses;
    LOG_INFO("[GLM5NEXT-PROMO] steps=%llu started=%llu published=%llu evictions=%llu skipped=%llu in-flight=%zu host %.2f ms/step | "
             "promoted-expert hits=%llu of %llu routes that were CPU or promoted (%.1f%%)\n",
             (unsigned long long)g.promo_steps, (unsigned long long)g.promo_started,
             (unsigned long long)g.promo_published, (unsigned long long)g.promo_evictions,
             (unsigned long long)g.promo_skipped, g.promo_pending, g.promo_ms / (double)g.promo_steps,
             (unsigned long long)g.promo_dyn_hits,
             (unsigned long long)seen, seen ? 100.0 * (double)g.promo_dyn_hits / (double)seen : 0.0);
  }
}

}  // namespace glm5next_graph

#endif
