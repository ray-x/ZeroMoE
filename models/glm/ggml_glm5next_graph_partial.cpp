// GLM5Next full graph: Partial-layer expert placement: VRAM reference experts, hot1 (GPU1)
// assignment, dynamic upload worker, route tap.
//
// Split out of the former single-file ggml_glm5next_graph.cpp; shared
// declarations live in ggml_glm5next_graph_impl.hpp.

#include "aligned_free.hpp"
#include <cstdio>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <numeric>
#include <unistd.h>
#include "graph_config.hpp"
#include "graph_settings_global.hpp"
#include "ggml_glm5next_graph_impl.hpp"
#include "glm5next_mtp_graph.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)

using namespace glm5next_graph;

#include "aliased_expert_placement.hpp"

namespace glm5next_graph {

static bool configure_ling_vram_reference_experts(FullGraph &g) {
  if (!g.topology || !g.engine)
    return false;
  const auto &c = g.engine->model_file.architecture_config;
  if (c.n_experts <= 0 || c.n_layers <= c.first_dense)
    return false;

  // The prompt ring needs the main GPU's cache VRAM.  Borrow it: copy the
  // cache to host and free its pool before the graph is built, then restore
  // it in FullGraph::destroy after the ring is gone.  This keeps the decode
  // cache at its configured size instead of permanently shrinking it just
  // to make room for the ring.
  if (prefetch_ring_candidate(g.S, g.decode_mode, g.device)) {
    if (g.topology->detach_cache_for_prefill(g.device))
      LOG_INFO("[GGML-LING-CACHE] prefill ring borrows GPU%d expert cache; "
               "it will be restored before decode\n", g.device);
  }

  g.partial_experts.assign((size_t)c.n_layers, {});
  const int gpu1_id = second_gpu_device(g.device);
  const bool have_gpu1 = gpu1_id >= 0 &&
                         ggml_shared_backend(gpu1_id) != nullptr;
  zeromoe::graph::AliasedExpertPlacement aliased;
  zeromoe::graph::AliasedPlacementOptions alias_opt;
  alias_opt.device = g.device;
  alias_opt.alias_primary = true;
  alias_opt.secondary_device = have_gpu1 ? gpu1_id : -1;
  if (!aliased.configure(*g.engine, *g.topology, alias_opt))
    return false;
  const size_t gpu0_records = aliased.primary_records();
  const size_t gpu1_records = aliased.secondary_records();
  const size_t aliased_bytes = aliased.aliased_bytes();
  g.vram_expert_holds.clear();
  for (const auto &h : aliased.holds())
    g.vram_expert_holds.push_back({h.layer, h.expert, h.device_ptr});
  for (int layer = c.first_dense; layer < c.n_layers; ++layer) {
    if ((*g.engine).cluster_layer_outside_range(layer)) continue;  // the other cluster node's layer
    PartialExpertLayer &p = g.partial_experts[(size_t)layer];
    const zeromoe::graph::AliasedLayerPlacement &src = *aliased.layer(layer);
    p.hot = src.primary.experts;
    p.vram_slot_by_expert = src.primary.slot_by_expert;
    p.vram_layer_base = src.primary.base;
    p.vram_layer_slots = src.primary.slots;
    p.vram_slot_stride = src.primary.stride;
    p.hot1 = src.secondary.experts;
    p.hot1_vram_slot_by_expert = src.secondary.slot_by_expert;
    p.hot1_vram_layer_base = src.secondary.base;
    p.hot1_vram_layer_slots = src.secondary.slots;
    p.hot1_vram_slot_stride = src.secondary.stride;
    p.cold = src.cold;
    p.slot_last_use.assign(p.hot.size(), 0);
    p.slot_in_flight.assign(p.hot.size(), 0);
    p.miss_count.assign((size_t)c.n_experts, 0);
    p.expert_in_flight.assign((size_t)c.n_experts, 0);
  }

  g.partial_expert_residency = true;
  g.vram_reference_experts = true;
  g.dynamic_expert_cache = false;
  g.partial_sources_compacted = false;
  g.partial_hot_bytes = 0;
  g.partial_cold_bytes = 0;
  g.partial_hot_records = gpu0_records + gpu1_records;
  g.vram_reference_bytes = aliased_bytes;
  g.partial_usage_file = "<resident-vram-cache>";
  LOG_INFO("[GGML-LING-CACHE] aliases existing VRAM slots: GPU%d=%zu, "
           "GPU%d=%zu (%.2f GiB referenced, no MoE weights copied into "
           "the graph); other experts use the DDR cold path\n",
           g.device, gpu0_records, gpu1_id, gpu1_records,
           (double)aliased_bytes / (1024.0 * 1024.0 * 1024.0));
  if (!g.topology->expert_compact_layout)
    LOG_WARN("[GGML-LING-CACHE] cache is not layer-partitioned; all Ling "
             "experts remain on the DDR cold path\n");
  return true;
}

// ---- CoreEngine hot set -------------------------------------------------------------------------------------------
// Without resident cache slots on the CoreEngine GPU (GLM's legacy pin preload does not run under the graph), the
// graph owns one buffer per layer there and fills it at boot with the hottest experts, in the cache-slot layout
// [gate | up | down] the VRAM-reference branch reads. The plan is made once and kept, so the boot, prompt and decode
// graphs see the same layout.
namespace {
struct CoreHotLayer {
  ggml_backend_buffer_t buf = nullptr;
  uint8_t *base = nullptr;
  size_t stride = 0;
  std::vector<int> experts;
  bool filled = false;
};
std::vector<CoreHotLayer> g_core_hot;
bool g_core_hot_planned = false;
double g_gpu1_hot_resolved_gib = -1.0;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

size_t device_free_bytes(int device) {
  int prev = 0;
  size_t free_b = 0, total_b = 0;
  if (cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
    return 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
    free_b = 0;
  cudaSetDevice(prev);
  return free_b;
}

int tensor_layer(const std::string &name) {
  if (name.rfind("blk.", 0) != 0)
    return -1;
  return std::atoi(name.c_str() + 4);
}

// Bytes of the non-expert weights this node uploads to the CoreEngine GPU (its layers, and the LM head if it owns it).
size_t core_dense_bytes(const StreamingEngine &e) {
  const int n_layers = e.model_file.architecture_config.n_layers;
  const bool owns_head = e.cluster_layer_hi <= 0 || e.cluster_layer_hi >= n_layers;
  size_t total = 0;
  for (const auto &[name, t] : e.resident_layers) {
    if (!t.host_ptr || name.find("_exps") != std::string::npos || name.rfind("token_embd", 0) == 0)
      continue;
    const int layer = tensor_layer(name);
    if (layer >= 0 ? e.cluster_layer_outside_range(layer) : (name.rfind("output", 0) == 0 && !owns_head))
      continue;
    total += (size_t)t.meta.size_bytes;
  }
  return total;
}
size_t core_dense_bytes(const FullGraph &g) { return core_dense_bytes(*g.engine); }

// Explicit value wins (0 disables). Auto: free VRAM - dense weights - the workspace: 2.25 GiB for decode, the graph
// allocator's floor and the runtime, plus the batched prefill graph of one chunk (measured 1.65 GiB flat from 38 to 61
// prompt tokens on a 5060 Ti, plus ~0.85 MiB per token).
double core_hot_budget_gib(const FullGraph &g) {
  const auto &r = zeromoe::graphsettings::active_settings().tun.core_hot_gib;
  if (r.value >= 0.0)
    return r.value;
  const long set_chunk = zeromoe::graphsettings::active_settings().tun.prefill_chunk.value;
  const int chunk = set_chunk > 0 ? (int)set_chunk : glm5next_default_prefill_chunk();
  const double workspace_gib = 2.25 + 1.75 + 0.85 * chunk / 1024.0;
  const double free_gib = (double)device_free_bytes(g.device) / kGiB;
  const double dense_gib = (double)core_dense_bytes(g) / kGiB;
  const double gib = std::max(0.0, free_gib - dense_gib - workspace_gib);
  LOG_INFO("[GGML-GLM5NEXT-CORE-HOT] auto budget %.2f GiB on device %d (free %.2f GiB - dense %.2f GiB - %.2f GiB "
           "workspace for decode and a %d-token prefill chunk)\n", gib, g.device, free_gib, dense_gib, workspace_gib,
           chunk);
  return gib;
}

// Row-compatible slot stride: a multiple of every plane's row size, at most 1/8 over the raw expert record.
size_t core_slot_stride(const StreamingEngine &e, int layer, size_t plane_bytes[3]) {
  const size_t n_experts = (size_t)e.model_file.architecture_config.n_experts;
  size_t lcm_rows = 256, raw = 0;
  int i = 0;
  for (const char *stem : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
    const GGUFTensor *m = model_tensor(e, "blk." + std::to_string(layer) + "." + stem);
    if (!m || m->shape.size() != 3 || n_experts == 0 || m->size_bytes % n_experts != 0)
      return 0;
    plane_bytes[i++] = (size_t)m->size_bytes / n_experts;
    raw += (size_t)m->size_bytes / n_experts;
    lcm_rows = std::lcm(lcm_rows, (size_t)ggml_row_size((ggml_type)m->type, (int64_t)m->shape[0]));
  }
  if (plane_bytes[0] % 2 != 0 || (plane_bytes[0] + plane_bytes[1]) % 2 != 0)
    return 0;
  const size_t stride = (raw + lcm_rows - 1) / lcm_rows * lcm_rows;
  return stride <= raw + raw / 8 ? stride : 0;
}

void plan_core_hot(FullGraph &g) {
  if (g_core_hot_planned)
    return;
  g_core_hot_planned = true;
  const auto &c = g.engine->model_file.architecture_config;
  g_core_hot.assign((size_t)std::max(0, c.n_layers), {});
  auto *backend = static_cast<ggml_backend_t>(ggml_shared_backend(g.device));
  const double gib = core_hot_budget_gib(g);
  if (!backend || gib <= 0.0)
    return;
  std::vector<size_t> stride((size_t)c.n_layers, 0);
  for (int l = c.first_dense; l < c.n_layers; ++l) {
    size_t planes[3] = {};
    if (!g.engine->cluster_layer_outside_range(l))
      stride[(size_t)l] = core_slot_stride(*g.engine, l, planes);
  }
  auto [entries, max_count] = StreamingEngine::load_usage(
      zeromoe::graphsettings::active_settings().tun.offload_usage_file.value);
  (void)max_count;
  std::vector<StreamingEngine::UsageEntry> cand;
  for (const auto &e : entries)
    if (e.layer >= c.first_dense && e.layer < c.n_layers && e.expert >= 0 && e.expert < c.n_experts &&
        e.count > 0 && stride[(size_t)e.layer] > 0)
      cand.push_back(e);
  std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) {
    if (a.count != b.count) return a.count > b.count;
    if (a.layer != b.layer) return a.layer < b.layer;
    return a.expert < b.expert;
  });
  const size_t budget = (size_t)(gib * kGiB);
  size_t used = 0;
  std::vector<std::vector<uint8_t>> taken((size_t)c.n_layers, std::vector<uint8_t>((size_t)c.n_experts, 0));
  for (const auto &e : cand) {
    const size_t s = stride[(size_t)e.layer];
    if (taken[(size_t)e.layer][(size_t)e.expert] || used + s > budget)
      continue;
    taken[(size_t)e.layer][(size_t)e.expert] = 1;
    g_core_hot[(size_t)e.layer].experts.push_back(e.expert);
    used += s;
  }
  size_t experts = 0, bytes = 0;
  for (int l = c.first_dense; l < c.n_layers; ++l) {
    CoreHotLayer &h = g_core_hot[(size_t)l];
    if (h.experts.empty())
      continue;
    std::sort(h.experts.begin(), h.experts.end());
    h.stride = stride[(size_t)l];
    h.buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend),
                                           h.experts.size() * h.stride);
    if (!h.buf) {
      LOG_WARN("[GGML-GLM5NEXT-CORE-HOT] allocation failed at layer %d; later layers keep their experts cold\n", l);
      for (int r = l; r < c.n_layers; ++r)
        g_core_hot[(size_t)r].experts.clear();
      break;
    }
    ggml_backend_buffer_set_usage(h.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    h.base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(h.buf));
    experts += h.experts.size();
    bytes += h.experts.size() * h.stride;
    if (auto *live = zeromoe::live::channel())
      for (int e : h.experts) live->fixed_expert(g.device, l, e, true);
  }
  LOG_INFO("[GGML-GLM5NEXT-CORE-HOT] %zu experts (%.2f GiB) on CoreEngine device %d\n", experts,
           (double)bytes / kGiB, g.device);
}

// Upload the planned experts (DDR pool copy when seeded there, else the model file, 16 reads in flight).
bool fill_core_hot(FullGraph &g) {
  const auto t0 = std::chrono::steady_clock::now();
  size_t layers = 0, bytes = 0;
  OffloadState *off = g_offload.get();
  for (size_t l = 0; l < g_core_hot.size(); ++l) {
    CoreHotLayer &h = g_core_hot[l];
    if (h.experts.empty() || h.filled)
      continue;
    const int layer = (int)l;
    size_t planes[3] = {};
    if (core_slot_stride(*g.engine, layer, planes) != h.stride)
      return false;
    const GGUFTensor *meta[3] = {};
    int i = 0;
    for (const char *stem : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
      meta[i++] = model_tensor(*g.engine, "blk." + std::to_string(layer) + "." + stem);
    ggml_init_params ip = {};
    ip.mem_size = ggml_tensor_overhead() * 2;
    ip.no_alloc = true;
    ggml_context *ctx = ggml_init(ip);
    if (!ctx)
      return false;
    ggml_tensor *t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t)(h.experts.size() * h.stride));
    if (!t || ggml_backend_tensor_alloc(h.buf, t, h.base) != GGML_STATUS_SUCCESS) {
      ggml_free(ctx);
      return false;
    }
    constexpr size_t kBatch = 16;
    std::vector<std::vector<char>> stage(kBatch, std::vector<char>(h.stride, 0));
    bool ok = true;
    for (size_t b0 = 0; b0 < h.experts.size() && ok; b0 += kBatch) {
      const size_t n = std::min(kBatch, h.experts.size() - b0);
      std::vector<std::future<bool>> reads;
      for (size_t j = 0; j < n; ++j)
        reads.push_back(std::async(std::launch::async, [&, j] {
          const int e = h.experts[b0 + j];
          size_t at = 0;
          for (int pl = 0; pl < 3; ++pl) {
            if (off && off->arena && layer >= off->first && off->arena->plane_bytes(layer, pl) == planes[pl] &&
                off->residency->ready({layer, e})) {
              std::memcpy(stage[j].data() + at, off->arena->ptr(layer, e, pl), planes[pl]);
            } else {
              const int fd = g.engine->model_file.fd_for_tensor(*meta[pl]);
              const off_t pos = (off_t)(meta[pl]->offset + (uint64_t)e * planes[pl]);
              if (::pread(fd, stage[j].data() + at, planes[pl], pos) != (ssize_t)planes[pl])
                return false;
              ::posix_fadvise(fd, pos, (off_t)planes[pl], POSIX_FADV_DONTNEED);
            }
            at += planes[pl];
          }
          return true;
        }));
      for (size_t j = 0; j < n; ++j)
        ok = reads[j].get() && ok;
      if (!ok) {
        LOG_ERROR("[GGML-GLM5NEXT-CORE-HOT] short read in layer %d\n", layer);
        break;
      }
      for (size_t j = 0; j < n; ++j)
        ggml_backend_tensor_set(t, stage[j].data(), (b0 + j) * h.stride, h.stride);
    }
    ggml_free(ctx);
    if (!ok)
      return false;
    h.filled = true;
    ++layers;
    bytes += h.experts.size() * h.stride;
  }
  if (layers)
    LOG_INFO("[GGML-GLM5NEXT-CORE-HOT] preloaded %zu layers (%.2f GiB) to device %d at boot in %.1f s\n", layers,
             (double)bytes / kGiB, g.device,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return true;
}
} // namespace

bool core_hot_pending() {
  return std::any_of(g_core_hot.begin(), g_core_hot.end(),
                     [](const CoreHotLayer &h) { return !h.experts.empty() && !h.filled; });
}

void free_core_hot() {
  if (auto *live = zeromoe::live::channel())
    for (size_t l = 0; l < g_core_hot.size(); ++l)
      for (int e : g_core_hot[l].experts) live->fixed_expert(0, (int)l, e, false);
  for (CoreHotLayer &h : g_core_hot)
    if (h.buf)
      ggml_backend_buffer_free(h.buf);
  g_core_hot.clear();
  g_core_hot_planned = false;
  g_gpu1_hot_resolved_gib = -1.0;
}

bool glm_gpu1_hot_requested() {
  const auto &r = zeromoe::graphsettings::active_settings().tun.gpu1_hot_gib;
  return r.value != 0.0 || r.src == zeromoe::graphsettings::Source::Default;
}

// Explicit positive value wins; unset or auto: the second GPU's free VRAM at the first plan - 1 GiB (assist ring,
// graph allocator floor) - the second GPU's workspace in a batched prefill chunk, resolved once.
double glm_gpu1_hot_gib(const FullGraph &g) {
  const auto &r = zeromoe::graphsettings::active_settings().tun.gpu1_hot_gib;
  if (r.value > 0.0)
    return r.value;
  if (!glm_gpu1_hot_requested())
    return 0.0;
  if (g_gpu1_hot_resolved_gib < 0.0) {
    const int dev = second_gpu_device(g.device);
    const double free_gib = (double)device_free_bytes(dev) / kGiB;
    const long set_chunk = zeromoe::graphsettings::active_settings().tun.prefill_chunk.value;
    const int chunk = set_chunk > 0 ? (int)set_chunk : glm5next_default_prefill_chunk();
    // A chunk of >= 64 tokens runs the second GPU's hot branch in prefill: ~2.6-2.7 GB of workspace there, flat
    // from 128 to 256 tokens (measured on a 3090).
    // The prefill workspace grows with the expert size (measured with the 6.3 MiB IQ2_XXS experts; the 9.7 MiB
    // K-quant experts of the GSQ-RCO file ran out of memory with the unscaled reserve), so scale it by the mean expert.
    const auto &cfg = g.engine->model_file.architecture_config;
    double expert_bytes = 0.0;
    for (const auto &entry : g.engine->model_file.tensors)
      if (entry.first.find("_exps") != std::string::npos) expert_bytes += (double)entry.second.size_bytes;
    const double layers = std::max(1, cfg.n_layers - cfg.first_dense);
    const double mean_expert_mib =
        cfg.n_experts > 0 ? expert_bytes / ((double)cfg.n_experts * layers) / (1024.0 * 1024.0) : 6.3;
    double reserve_gib = 1.0 + (chunk >= 64 ? 2.75 * std::max(1.0, mean_expert_mib / 6.3) : 0.0);
    // A speculative draft placed on this GPU (mtp_draft_device) is admitted after the target graph, so its memory
    // is not taken yet at this first plan: keep it free.
    const StreamingEngine &e = *g.engine;
    const char *draft = "no draft";
    if (e.dflash2_enabled && e.mtp_draft_device == dev) {
      reserve_gib += 3.2;  // measured 2.70 GiB of DFlash2 dense weights plus workspace
      draft = "DFlash2 draft";
    } else if (e.has_mtp_model && e.mtp_draft_device == dev) {
      const bool cpu_experts = zeromoe::graphsettings::active_settings().tun.mtp_cpu_experts.value != 0;
      // The draft's own budget plus 0.2 GiB of driver/allocator slack. The IQ2_XXS trunk with the Q4_K draft came to
      // about 1.0 GiB with the experts on the CPU and 5.4 GiB on the GPU, the constants this replaces.
      const size_t budget = glm5next_mtp::draft_budget_bytes(e, std::max(e.max_t, 1), cpu_experts);
      reserve_gib += budget ? (double)budget / kGiB + 0.2 : (cpu_experts ? 1.0 : 5.4);
      draft = cpu_experts ? "MTP draft, experts on the CPU" : "MTP draft, experts on the GPU";
    }
    g_gpu1_hot_resolved_gib = std::max(0.0, free_gib - reserve_gib);
    LOG_INFO("[GGML-GLM5NEXT-GPU1-HOT] auto budget %.2f GiB on device %d (free %.2f GiB - %.2f GiB for the assist "
             "ring, a %d-token prefill chunk and %s)\n", g_gpu1_hot_resolved_gib, dev, free_gib, reserve_gib, chunk,
             draft);
  }
  return g_gpu1_hot_resolved_gib;
}

bool configure_vram_reference_experts(FullGraph &g) {
  if (!g.engine)
    return false;
  if (g.engine->family_ops.family == ModelFamily::BailingMoE3)
    return configure_ling_vram_reference_experts(g);
  if (!g.topology ||
      !glm5next_graph::glm_family(g.engine->family_ops.family))
    return false;
  const auto &c = g.engine->model_file.architecture_config;
  if (c.n_experts <= 0 || c.n_layers <= c.first_dense) {
    LOG_WARN("[GGML-GLM5NEXT-CACHE] VRAM reference mode needs the compact, "
             "layer-partitioned expert cache geometry\n");
    return false;
  }
  if (!g.topology->expert_compact_layout)
    LOG_WARN("[GGML-GLM5NEXT-CACHE] cache is not layer-partitioned; using "
             "DDR references only for the graph hot/cold split\n");

  g.partial_experts.assign((size_t)c.n_layers, {});
  size_t aliased_bytes = 0;
  size_t hot_records = 0;
  std::lock_guard<std::recursive_mutex> lock(g.topology->cache_mutex);
  const bool cache_slots_on_core = std::any_of(
      g.topology->expert_vram_cache.begin(), g.topology->expert_vram_cache.end(),
      [&](const ExpertLocation &loc) { return loc.gpu_id == g.device && loc.upload_ready && loc.device_ptr; });
  if (!cache_slots_on_core)
    plan_core_hot(g);
  for (int layer = c.first_dense; layer < c.n_layers; ++layer) {
    if ((*g.engine).cluster_layer_outside_range(layer)) continue;  // the other cluster node's layer
    const size_t raw_stride = g.engine->compute_expert_slab_bytes(layer);
    if (raw_stride == 0)
      continue;
    // Cache slots are padded (4 KiB, or row alignment inside the full-layer
    // prefix), so the physical slot stride is the slot's own size, not the
    // raw slab size.
    size_t stride = raw_stride;
    for (const ExpertLocation &loc : g.topology->expert_vram_cache) {
      if (g.topology->expert_compact_layout && loc.pool_layer == layer &&
          loc.gpu_id == g.device && loc.device_ptr && loc.size >= raw_stride) {
        stride = loc.size;
        break;
      }
    }
    PartialExpertLayer &p = g.partial_experts[(size_t)layer];
    p.vram_slot_by_expert.assign((size_t)c.n_experts, -1);
    p.vram_slot_stride = stride;

    size_t first_offset = SIZE_MAX;
    size_t slot_count = 0;
    for (const ExpertLocation &loc : g.topology->expert_vram_cache) {
      if (g.topology->expert_compact_layout && loc.pool_layer == layer &&
          loc.gpu_id == g.device &&
          loc.device_ptr && loc.size == stride) {
        first_offset = std::min(first_offset, loc.offset);
        ++slot_count;
      }
    }
    if (slot_count > 0) {
      bool region_valid =
          first_offset != SIZE_MAX && slot_count <= SIZE_MAX / stride &&
          first_offset <= SIZE_MAX - slot_count * stride;
      if (region_valid) {
        p.vram_layer_base = nullptr;
        p.vram_layer_slots = slot_count;
        size_t expected_offset = first_offset;
        for (const ExpertLocation &loc : g.topology->expert_vram_cache) {
          if (!g.topology->expert_compact_layout || loc.pool_layer != layer ||
              loc.gpu_id != g.device || !loc.device_ptr || loc.size != stride)
            continue;
          if (loc.offset < first_offset ||
              (loc.offset - first_offset) % stride != 0 ||
              loc.offset >= first_offset + slot_count * stride ||
              loc.offset > SIZE_MAX - stride) {
            region_valid = false;
            break;
          }
          if (!p.vram_layer_base || loc.offset == first_offset) {
            const size_t delta = loc.offset - first_offset;
            const uintptr_t address =
                reinterpret_cast<uintptr_t>(loc.device_ptr);
            if (address < delta) {
              region_valid = false;
              break;
            }
            p.vram_layer_base = reinterpret_cast<uint8_t *>(address - delta);
          }
          expected_offset = std::max(expected_offset, loc.offset + stride);
        }
        region_valid = region_valid && p.vram_layer_base &&
                       expected_offset == first_offset + slot_count * stride;
      }
      if (!region_valid) {
        LOG_WARN("[GGML-GLM5NEXT-CACHE] invalid VRAM cache geometry for "
                 "layer=%d; graph will leave its experts in the cold DDR "
                 "path\n", layer);
        p.vram_layer_base = nullptr;
        p.vram_layer_slots = 0;
        slot_count = 0;
      }
    }

    for (const ExpertLocation &loc : g.topology->expert_vram_cache) {
      if (!g.topology->expert_compact_layout || loc.pool_layer != layer ||
          loc.gpu_id != g.device ||
          loc.layer_idx != layer || loc.expert_id < 0 ||
          loc.expert_id >= c.n_experts || !loc.upload_ready ||
          !loc.device_ptr || loc.size != stride || !p.vram_layer_base)
        continue;
      const size_t delta = loc.offset - first_offset;
      if (delta % stride != 0 || delta / stride >= slot_count) {
        LOG_WARN("[GGML-GLM5NEXT-CACHE] invalid pinned slot map for "
                 "layer=%d expert=%d; leaving it on the cold DDR path\n",
                 layer, loc.expert_id);
        continue;
      }
      const int expert = loc.expert_id;
      if (p.vram_slot_by_expert[(size_t)expert] >= 0)
        continue;
      p.vram_slot_by_expert[(size_t)expert] = (int32_t)(delta / stride);
      p.hot.push_back(expert);
      g.vram_expert_holds.push_back({layer, expert, loc.device_ptr});
      ++hot_records;
      aliased_bytes += stride;
    }

    if (!cache_slots_on_core && p.hot.empty() && (size_t)layer < g_core_hot.size() &&
        !g_core_hot[(size_t)layer].experts.empty()) {
      const CoreHotLayer &h = g_core_hot[(size_t)layer];
      p.vram_layer_base = h.base;
      p.vram_layer_slots = h.experts.size();
      p.vram_slot_stride = h.stride;
      for (size_t slot = 0; slot < h.experts.size(); ++slot) {
        p.vram_slot_by_expert[(size_t)h.experts[slot]] = (int32_t)slot;
        p.hot.push_back(h.experts[slot]);
      }
      hot_records += h.experts.size();
      aliased_bytes += h.experts.size() * h.stride;
    }

    if (Logger::instance().would_log(LogLevel::DEBUG) && layer < 8) {
      size_t n_pool = 0, n_ready = 0, n_ptr = 0, n_size = 0, n_gpu = 0;
      for (const ExpertLocation &l2 : g.topology->expert_vram_cache) {
        if (l2.pool_layer != layer) continue;
        ++n_pool; n_ready += l2.upload_ready; n_ptr += l2.device_ptr != nullptr;
        n_size += l2.size == stride; n_gpu += l2.gpu_id == g.device;
      }
      LOG_DEBUG("[ALIAS-DEBUG] layer=%d compact=%d stride=%zu slot_count=%zu "
               "base=%d pool=%zu ready=%zu ptr=%zu size_ok=%zu gpu_ok=%zu hot=%zu\n",
               layer, (int)g.topology->expert_compact_layout, stride, slot_count,
               p.vram_layer_base != nullptr, n_pool, n_ready, n_ptr, n_size, n_gpu,
               p.hot.size());
    }
    std::vector<uint8_t> is_hot((size_t)c.n_experts, 0);
    for (int expert : p.hot)
      is_hot[(size_t)expert] = 1;
    for (int expert = 0; expert < c.n_experts; ++expert)
      if (!is_hot[(size_t)expert])
        p.cold.push_back(expert);
    p.slot_last_use.assign(p.hot.size(), 0);
    p.slot_in_flight.assign(p.hot.size(), 0);
    p.miss_count.assign((size_t)c.n_experts, 0);
    p.expert_in_flight.assign((size_t)c.n_experts, 0);
  }

  g.partial_expert_residency = true;
  g.vram_reference_experts = true;
  g.dynamic_expert_cache = false;
  g.partial_sources_compacted = false;
  g.partial_hot_bytes = 0; // aliased memory is not a graph allocation
  g.partial_cold_bytes = 0;
  g.partial_hot_records = hot_records;
  g.vram_reference_bytes = aliased_bytes;
  g.partial_usage_file = "<resident-vram-cache>";
  LOG_INFO("[GGML-GLM5NEXT-CACHE] expert storage aliases: %zu resident VRAM "
           "records (%.2f GiB referenced, not copied); DDR cold experts "
           "use existing graph-RAM slabs where available\n",
           hot_records,
           (double)aliased_bytes / (1024.0 * 1024.0 * 1024.0));
  return true;
}

bool configure_partial_experts_base(FullGraph &g) {
  if (configure_vram_reference_experts(g))
    return true;
  // Ling may use the topology cache and the existing DDR owner, but must not
  // fall through to a graph-owned hot/source arena if that setup is missing.
  if (g.engine &&
      g.engine->family_ops.family == ModelFamily::BailingMoE3)
    return false;
  const double requested_gb =
      zeromoe::graphsettings::active_settings().tun.graph_resident_gb.value;
  if (requested_gb <= 0.0)
    return false;
  const auto &c = g.engine->model_file.architecture_config;
  auto [entries, max_count] =
      StreamingEngine::load_usage(partial_usage_path(g));
  (void)max_count;
  if (entries.empty()) {
    LOG_WARN("[GGML-FULL] partial residency requested but usage file %s is "
             "empty or missing; "
             "keeping all expert weights streamed\n",
             partial_usage_path(g).c_str());
    return false;
  }

  std::vector<std::vector<StreamingEngine::UsageEntry>> by_layer(
      (size_t)std::max(0, c.n_layers));
  for (const auto &e : entries) {
    if (e.layer < c.first_dense || e.layer >= c.n_layers || e.expert < 0 ||
        e.expert >= c.n_experts || e.count == 0)
      continue;
    by_layer[(size_t)e.layer].push_back(e);
  }
  for (auto &v : by_layer) {
    std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
      if (a.count != b.count)
        return a.count > b.count;
      return a.expert < b.expert;
    });
    v.erase(std::unique(v.begin(), v.end(),
                        [](const auto &a, const auto &b) {
                          return a.expert == b.expert;
                        }),
            v.end());
  }

  // All GLM5NEXT/DSV4 expert records in a layer are contiguous and have a
  // uniform byte size.  Use the actual GGUF sizes rather than assuming every
  // model has the same per-expert footprint.
  std::vector<size_t> record_bytes((size_t)std::max(0, c.n_layers), 0);
  for (int l = c.first_dense; l < c.n_layers; ++l) {
    if ((*g.engine).cluster_layer_outside_range(l)) continue;  // the other cluster node's layer
    PackedGateUpMeta packed;
    const GGUFTensor *down = model_tensor(
        *g.engine, "blk." + std::to_string(l) + ".ffn_down_exps.weight");
    size_t gate_up_bytes = 0;
    if (packed_gate_up_meta(*g.engine, l, &packed)) {
      gate_up_bytes = packed.bytes;
    } else {
      const GGUFTensor *gate = model_tensor(
          *g.engine, "blk." + std::to_string(l) + ".ffn_gate_exps.weight");
      const GGUFTensor *up = model_tensor(
          *g.engine, "blk." + std::to_string(l) + ".ffn_up_exps.weight");
      if (gate && up && gate->size_bytes <= SIZE_MAX - up->size_bytes)
        gate_up_bytes = (size_t)gate->size_bytes + (size_t)up->size_bytes;
    }
    if (!down || c.n_experts <= 0 || gate_up_bytes == 0 ||
        gate_up_bytes % (size_t)c.n_experts != 0 ||
        down->size_bytes % (size_t)c.n_experts != 0 ||
        gate_up_bytes / (size_t)c.n_experts >
            SIZE_MAX - (size_t)down->size_bytes / (size_t)c.n_experts)
      continue;
    record_bytes[(size_t)l] = gate_up_bytes / (size_t)c.n_experts +
                              (size_t)down->size_bytes / (size_t)c.n_experts;
  }

  const size_t budget = requested_gb >= (double)SIZE_MAX
                            ? SIZE_MAX
                            : (size_t)(requested_gb * 1024.0 * 1024.0 * 1024.0);
  g.partial_experts.assign((size_t)std::max(0, c.n_layers), {});
  size_t used = 0;
  size_t hot_records = 0;
  size_t max_rank = 0;
  for (int l = c.first_dense; l < c.n_layers; ++l)
    max_rank = std::max(max_rank, by_layer[(size_t)l].size());

  // Select the same rank from each layer before taking the next rank.  This
  // gives every layer a useful hot set and matches the layer-by-layer graph
  // execution order better than consuming the whole budget in a few layers.
  for (size_t rank = 0; rank < max_rank; ++rank) {
    for (int l = c.first_dense; l < c.n_layers; ++l) {
      if ((*g.engine).cluster_layer_outside_range(l)) continue;  // the other cluster node's layer
      if (rank >= by_layer[(size_t)l].size() || record_bytes[(size_t)l] == 0)
        continue;
      const size_t bytes = record_bytes[(size_t)l];
      if (bytes > budget - std::min(used, budget))
        continue;
      g.partial_experts[(size_t)l].hot.push_back(
          by_layer[(size_t)l][rank].expert);
      used += bytes;
      ++hot_records;
    }
  }
  if (hot_records == 0) {
    g.partial_experts.clear();
    LOG_WARN(
        "[GGML-FULL] partial residency budget %.2f GiB was smaller than one "
        "expert record or usage had no compatible layers\n",
        requested_gb);
    return false;
  }

  size_t cold_bytes = 0;
  for (int l = c.first_dense; l < c.n_layers; ++l) {
    if ((*g.engine).cluster_layer_outside_range(l)) continue;  // the other cluster node's layer
    PartialExpertLayer &p = g.partial_experts[(size_t)l];
    if (!p.hot.empty()) {
      std::sort(p.hot.begin(), p.hot.end());
      p.hot.erase(std::unique(p.hot.begin(), p.hot.end()), p.hot.end());
    }
    if (record_bytes[(size_t)l] == 0)
      continue;
    std::vector<uint8_t> is_hot((size_t)c.n_experts, 0);
    for (int e : p.hot)
      is_hot[(size_t)e] = 1;
    for (int e = 0; e < c.n_experts; ++e)
      if (!is_hot[(size_t)e])
        p.cold.push_back(e);
    p.slot_last_use.assign(p.hot.size(), 0);
    p.slot_in_flight.assign(p.hot.size(), 0);
    p.miss_count.assign((size_t)c.n_experts, 0);
    p.expert_in_flight.assign((size_t)c.n_experts, 0);
    for (size_t slot = 0; slot < p.hot.size(); ++slot) {
      const int expert = p.hot[slot];
      const auto usage = std::find_if(
          by_layer[(size_t)l].begin(), by_layer[(size_t)l].end(),
          [expert](const StreamingEngine::UsageEntry &entry) {
            return entry.expert == expert;
          });
      if (usage != by_layer[(size_t)l].end()) {
        const size_t rank = (size_t)std::distance(
            by_layer[(size_t)l].begin(), usage);
        const uint64_t initial =
            by_layer[(size_t)l].size() - std::min(
                rank, by_layer[(size_t)l].size());
        p.slot_last_use[slot] = (int)std::min<uint64_t>(initial, INT_MAX);
        g.dynamic_clock = std::max<uint64_t>(
            g.dynamic_clock, by_layer[(size_t)l].size() + 1);
      }
    }
    cold_bytes += record_bytes[(size_t)l] * p.cold.size();
  }
  g.partial_expert_residency = true;
  g.dynamic_expert_cache = dynamic_cache_enabled();
  g.partial_hot_bytes = used;
  g.partial_cold_bytes = cold_bytes;
  g.partial_hot_records = hot_records;
  g.partial_usage_file = partial_usage_path(g);
  LOG_INFO("[GGML-FULL] partial resident set: %.2f GiB hot, %.2f GiB cold, "
           "%zu hot expert records across %d layers, usage=%s%s\n",
           (double)used / (1024.0 * 1024.0 * 1024.0),
           (double)cold_bytes / (1024.0 * 1024.0 * 1024.0), hot_records,
           c.n_layers - c.first_dense, g.partial_usage_file.c_str(),
           g.dynamic_expert_cache ? ", dynamic LRU enabled" : "");
  return true;
}

// Same hot/cold split for every caller (boot candidate, prompt graph, decode graph) so their layouts compare equal.
bool configure_partial_experts(FullGraph &g) {
  if (!configure_partial_experts_base(g))
    return false;
  if (g.engine->family_ops.family != ModelFamily::BailingMoE3 &&
      g.partial_expert_residency &&
      ggml_shared_backend(second_gpu_device(g.device))) {
    const double gh = glm_gpu1_hot_gib(g);
    if (gh > 0.0)
      assign_gpu1_hot(g, gh);
  }
  return true;
}

ggml_tensor *make_vram_ref_weight(FullGraph &g, ggml_context *ctx, int layer,
                                  const char *stem, int gpu_id) {
  const PartialExpertLayer *p = partial_layer(g, layer);
  if (!p)
    return nullptr;
  const bool on_gpu1 = gpu_id >= 0 && gpu_id != g.device;
  zeromoe::graph::AliasedHotSet set;
  set.experts = on_gpu1 ? p->hot1 : p->hot;
  set.base = on_gpu1 ? p->hot1_vram_layer_base : p->vram_layer_base;
  set.slots = on_gpu1 ? p->hot1_vram_layer_slots : p->vram_layer_slots;
  set.stride = on_gpu1 ? p->hot1_vram_slot_stride : p->vram_slot_stride;
  return zeromoe::graph::make_alias_weight(
      *g.engine, ctx, layer, stem, set,
      on_gpu1 ? g.expert1_buffer : g.expert.buffer, gpu_id, on_gpu1);
}

bool prepare_partial_hot(FullGraph &g, ggml_context *ctx, int layer) {
  PartialExpertLayer *p = partial_layer(g, layer);
  if (!p || p->hot.empty())
    return true;
  if (p->hot_down || p->hot_gate_up || p->hot_gate)
    return true;
  if (g.vram_reference_experts) {
    if (!fill_core_hot(g))  // no-op once the boot preload filled every layer
      return false;
    p->hot_gate = make_vram_ref_weight(g, ctx, layer,
                                       "ffn_gate_exps.weight");
    p->hot_up = make_vram_ref_weight(g, ctx, layer,
                                     "ffn_up_exps.weight");
    p->hot_down = make_vram_ref_weight(g, ctx, layer,
                                       "ffn_down_exps.weight");
    return p->hot_gate && p->hot_up && p->hot_down;
  }
  PackedGateUpMeta packed;
  // The mmap-backed dynamic source intentionally retains gate and up as
  // separate read-only file views.  Keep the hot slots in the same layout so
  // asynchronous promotion can copy each projection directly into its slot;
  // a packed hot tensor cannot be paired with separate cold source tensors.
  if (g.dynamic_expert_cache && g.expert_source_mmap) {
    p->hot_gate = make_hot_weight(g, ctx, layer, "ffn_gate_exps.weight");
    p->hot_up = make_hot_weight(g, ctx, layer, "ffn_up_exps.weight");
    p->hot_down = make_hot_weight(g, ctx, layer, "ffn_down_exps.weight");
    return p->hot_gate && p->hot_up && p->hot_down;
  }
  if (packed_gate_up_meta(*g.engine, layer, &packed)) {
    p->hot_gate_up = make_hot_gate_up(g, ctx, layer);
    p->hot_down = make_hot_weight(g, ctx, layer, "ffn_down_exps.weight");
    return p->hot_gate_up && p->hot_down;
  }
  p->hot_gate = make_hot_weight(g, ctx, layer, "ffn_gate_exps.weight");
  p->hot_up = make_hot_weight(g, ctx, layer, "ffn_up_exps.weight");
  p->hot_down = make_hot_weight(g, ctx, layer, "ffn_down_exps.weight");
  return p->hot_gate && p->hot_up && p->hot_down;
}

static bool layer_experts_take_mmq(FullGraph &g, int layer);

// Decode graphs repeat the route map per token of the window. Prefill stores it once per layer: the rows are equal, and
// make_branch_inputs looks all tokens up in the one row.
static int64_t route_map_rows(const FullGraph &g) { return g.decode_mode ? g.S : 1; }

ggml_tensor *partial_map_hot1(FullGraph &g, ggml_context *ctx, int layer,
                              bool mask) {
  PartialExpertLayer *p = partial_layer(g, layer);
  if (!p)
    return nullptr;
  ggml_tensor *&slot = mask ? p->hot1_mask : p->hot1_map;
  if (slot)
    return slot;
  const size_t n = (size_t)std::max(0, g.engine->model_file.architecture_config.n_experts);
  ggml_tensor *t = ggml_new_tensor_3d(ctx, mask ? GGML_TYPE_F32 : GGML_TYPE_I32, 1,
                                      (int64_t)n, route_map_rows(g));
  if (!t)
    return nullptr;
  std::vector<int32_t> index_of_expert(n, -1);
  std::vector<uint8_t> owned(n, 0);
  const bool ling_vram_alias =
      g.vram_reference_experts && g.engine &&
      g.engine->family_ops.family == ModelFamily::BailingMoE3;
  for (size_t i = 0; i < p->hot1.size(); ++i) {
    const int e = p->hot1[i];
    if (e >= 0 && (size_t)e < n) {
      const int32_t slot =
          ling_vram_alias && (size_t)e < p->hot1_vram_slot_by_expert.size()
              ? p->hot1_vram_slot_by_expert[(size_t)e]
              : (int32_t)i;
      if (slot < 0)
        continue;
      index_of_expert[(size_t)e] = slot;
      owned[(size_t)e] = 1;
    }
  }
  const moe_partial::SentinelPolicy hot1_policy =
      g.S > 1 && layer_experts_take_mmq(g, layer)
          ? moe_partial::SentinelPolicy::AutoBatched
          : moe_partial::SentinelPolicy::Auto;
  moe_partial::ExpertBranchMap branch_map;
  if (ling_vram_alias) {
    zeromoe::graph::AliasedLayerPlacement lp;
    lp.secondary.experts = p->hot1;
    lp.secondary.slot_by_expert = p->hot1_vram_slot_by_expert;
    zeromoe::graph::AliasedMapRequest req;
    req.n_experts = (int)n;
    req.n_tokens = g.S;
    req.decode = g.decode_mode;
    req.policy = hot1_policy;
    zeromoe::graph::build_secondary_map(lp, req, &branch_map);
  } else {
    branch_map = moe_partial::ExpertBranchMap::build(
        index_of_expert, g.S, g.decode_mode && g.S == 1, owned, hot1_policy);
  }
  const void *data = mask ? (const void *)branch_map.route_mask().data()
                          : (const void *)branch_map.route_ids().data();
  if (!arena_alloc(g.scratch.buffer, g.scratch.base, g.scratch.capacity,
                   g.scratch.used, t, data, ggml_nbytes(t)))
    return nullptr;
  ++g.scratch.tensors;
  ggml_set_name(t, (std::string("full_graph_hot1_") + (mask ? "mask_" : "map_") +
                    std::to_string(layer)).c_str());
  slot = t;
  return t;
}

ggml_tensor *hot1_weight(FullGraph &g, ggml_context *ctx, int layer,
                         const char *stem, int plane) {
  PartialExpertLayer *p = partial_layer(g, layer);
  const GGUFTensor *m = model_tensor(*g.engine, "blk." + std::to_string(layer) + "." + stem);
  const size_t n_experts = (size_t)g.engine->model_file.architecture_config.n_experts;
  if (!p || p->hot1.empty() || !m || !type_ok(m->type) || m->shape.size() != 3 ||
      n_experts == 0 || m->size_bytes % n_experts != 0)
    return nullptr;
  const size_t per_expert = (size_t)m->size_bytes / n_experts;
  std::vector<int64_t> shape;
  for (uint64_t d : m->shape)
    shape.push_back((int64_t)d);
  shape[2] = (int64_t)p->hot1.size();
  ggml_tensor *t = new_tensor(ctx, (ggml_type)m->type, shape);
  if (!t || ggml_nbytes(t) != per_expert * p->hot1.size())
    return nullptr;
  const int key = layer * 3 + plane;
  ggml_backend_buffer_t buf = nullptr;
  auto it = g_hot1_buffers.find(key);
  const bool fresh = it == g_hot1_buffers.end();
  if (fresh) {
    buf = ggml_backend_buft_alloc_buffer(
        ggml_backend_get_default_buffer_type(g.gpu1), ggml_nbytes(t) + 4096);
    if (!buf)
      return nullptr;
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    g_hot1_buffers[key] = buf;
  } else {
    buf = it->second;
  }
  if (ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf)) != GGML_STATUS_SUCCESS)
    return nullptr;
  if (fresh) {
    // Read the hot experts 16 at a time (the file is on NVMe: one blocking pread per expert ran at ~0.7 GB/s and made
    // the first decode token take ~20 s), then upload them in order.
    const int fd = g.engine->model_file.fd_for_tensor(*m);
    // Experts already in the DDR pool (seeded for batched prefill) are copied straight from it: no SSD read.
    std::vector<size_t> from_file;
    OffloadState *off = g_offload.get();
    for (size_t j = 0; j < p->hot1.size(); ++j) {
      const int e = p->hot1[j];
      if (off && off->arena && layer >= off->first && off->arena->plane_bytes(layer, plane) == per_expert &&
          off->residency->ready({layer, e})) {
        ggml_backend_tensor_set(t, off->arena->ptr(layer, e, plane), j * per_expert, per_expert);
      } else {
        from_file.push_back(j);
      }
    }
    constexpr size_t kBatch = 16;
    std::vector<std::vector<char>> stage(kBatch, std::vector<char>(per_expert));
    for (size_t base = 0; base < from_file.size(); base += kBatch) {
      const size_t n = std::min(kBatch, from_file.size() - base);
      std::vector<std::future<ssize_t>> reads;
      for (size_t j = 0; j < n; ++j)
        reads.push_back(std::async(std::launch::async, [&, j] {
          return ::pread(fd, stage[j].data(), per_expert,
                         (off_t)(m->offset + (uint64_t)p->hot1[from_file[base + j]] * per_expert));
        }));
      for (size_t j = 0; j < n; ++j) {
        if (reads[j].get() != (ssize_t)per_expert) {
          LOG_ERROR("[GGML-GLM5NEXT-GPU1-HOT] short read layer %d expert %d\n", layer, p->hot1[from_file[base + j]]);
          for (size_t r = j + 1; r < n; ++r) reads[r].wait();
          return nullptr;
        }
      }
      for (size_t j = 0; j < n; ++j) {
        ggml_backend_tensor_set(t, stage[j].data(), from_file[base + j] * per_expert, per_expert);
        ::posix_fadvise(fd, (off_t)(m->offset + (uint64_t)p->hot1[from_file[base + j]] * per_expert), (off_t)per_expert,
                        POSIX_FADV_DONTNEED);
      }
    }
    g.gpu1_bytes += ggml_nbytes(t);
    if (auto *live = zeromoe::live::channel(); live && plane == 2)
      for (int e : p->hot1) live->fixed_expert(second_gpu_device(g.device), layer, e, true);
  }
  ggml_set_name(t, (std::string("blk.") + std::to_string(layer) + "." + stem + ".gpu1_hot").c_str());
  return t;
}

bool prepare_partial_hot1(FullGraph &g, ggml_context *ctx, int layer) {
  PartialExpertLayer *p = partial_layer(g, layer);
  if (!p || p->hot1.empty() || p->hot1_down)
    return true;
  if (g.vram_reference_experts && g.engine &&
      g.engine->family_ops.family == ModelFamily::BailingMoE3) {
    if (!g.gpu1)
      return false;
    const int gpu1_id = second_gpu_device(g.device);
    p->hot1_gate = make_vram_ref_weight(
        g, ctx, layer, "ffn_gate_exps.weight", gpu1_id);
    p->hot1_up = make_vram_ref_weight(
        g, ctx, layer, "ffn_up_exps.weight", gpu1_id);
    p->hot1_down = make_vram_ref_weight(
        g, ctx, layer, "ffn_down_exps.weight", gpu1_id);
    return p->hot1_gate && p->hot1_up && p->hot1_down;
  }
  // Same condition as partial_map: with GPU1 in the graph, prefill or decode, the cold branch does not own these experts.
  if (!g.gpu1)
    return true;
  p->hot1_gate = hot1_weight(g, ctx, layer, "ffn_gate_exps.weight", 0);
  p->hot1_up = hot1_weight(g, ctx, layer, "ffn_up_exps.weight", 1);
  p->hot1_down = hot1_weight(g, ctx, layer, "ffn_down_exps.weight", 2);
  return p->hot1_gate && p->hot1_up && p->hot1_down;
}

// Upload every layer's hot-set planes into the persistent GPU1 buffers at boot, so the first decode graph build finds
// them resident instead of reading them inside the first token.
bool preload_partial_hot1(FullGraph &g) {
  if (!g.partial_expert_residency)
    return true;
  if (!fill_core_hot(g)) {
    LOG_ERROR("[GGML-GLM5NEXT-CORE-HOT] boot preload failed\n");
    return false;
  }
  if (g.vram_reference_experts && g.engine &&
      g.engine->family_ops.family == ModelFamily::BailingMoE3)
    return true;
  auto *backend = static_cast<ggml_backend_t>(ggml_shared_backend(second_gpu_device(g.device)));
  if (!backend)
    return true;
  const auto t0 = std::chrono::steady_clock::now();
  size_t layers = 0;
  for (size_t layer = 0; layer < g.partial_experts.size(); ++layer) {
    if (g.partial_experts[layer].hot1.empty())
      continue;
    ggml_init_params ip = {};
    ip.mem_size = ggml_tensor_overhead() * 8;
    ip.no_alloc = true;
    ggml_context *ctx = ggml_init(ip);
    if (!ctx)
      return false;
    ggml_backend_t saved = g.gpu1;
    g.gpu1 = backend;
    const bool ok = hot1_weight(g, ctx, (int)layer, "ffn_gate_exps.weight", 0) &&
                    hot1_weight(g, ctx, (int)layer, "ffn_up_exps.weight", 1) &&
                    hot1_weight(g, ctx, (int)layer, "ffn_down_exps.weight", 2);
    g.gpu1 = saved;
    ggml_free(ctx);
    if (!ok)
      return false;
    ++layers;
  }
  if (layers)
    LOG_INFO("[GGML-GLM5NEXT-GPU1-HOT] preloaded %zu layers (%.2f GiB) to device %d at boot in %.1f s\n", layers,
             (double)g.gpu1_bytes / (1024.0 * 1024.0 * 1024.0), second_gpu_device(g.device),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return true;
}

// Move the next-hottest cold experts (by usage) into the GPU1 hot set until `gib` of expert bytes is reached.
void assign_gpu1_hot(FullGraph &g, double gib) {
  if (gib <= 0.0 || g.partial_experts.empty())
    return;
  const auto &c = g.engine->model_file.architecture_config;
  const std::string usage_path =
      zeromoe::graphsettings::active_settings().tun.offload_usage_file.value;
  auto [entries, max_count] = StreamingEngine::load_usage(usage_path);
  (void)max_count;
  std::vector<std::vector<uint8_t>> is_cold((size_t)c.n_layers);
  std::vector<size_t> bytes((size_t)c.n_layers, 0);
  for (int l = c.first_dense; l < c.n_layers; ++l) {
    if ((*g.engine).cluster_layer_outside_range(l)) continue;  // the other cluster node's layer
    PartialExpertLayer &p = g.partial_experts[(size_t)l];
    is_cold[(size_t)l].assign((size_t)c.n_experts, 0);
    for (int e : p.cold)
      if (e >= 0 && e < c.n_experts)
        is_cold[(size_t)l][(size_t)e] = 1;
    for (const char *stem : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
      const GGUFTensor *m = model_tensor(*g.engine, "blk." + std::to_string(l) + "." + stem);
      if (m && c.n_experts > 0)
        bytes[(size_t)l] += (size_t)m->size_bytes / (size_t)c.n_experts;
    }
  }
  // ZEROMOE_GLM5NEXT_GPU1_MIN_LAYER=L: the second GPU only holds hot experts of layers >= L. Pair it with a primary-GPU
  // ranking whose counts are zeroed for those layers (and pin_global_floor_per_layer = 0), so each layer's hot set lives on one
  // GPU and its trunk needs no cross-GPU hop. Measured +3% on held-out prompts (docs/ssd-offload/13-...).
  const int gpu1_min_layer = static_cast<int>(zeromoe::graphsettings::active_settings().tun.gpu1_min_layer.value);
  std::vector<StreamingEngine::UsageEntry> cand;
  for (const auto &e : entries)
    if (e.layer >= std::max(c.first_dense, gpu1_min_layer) && e.layer < c.n_layers && e.expert >= 0 &&
        e.expert < c.n_experts && e.count > 0 && !g.engine->cluster_layer_outside_range(e.layer) &&
        is_cold[(size_t)e.layer][(size_t)e.expert])
      cand.push_back(e);
  std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) {
    if (a.count != b.count)
      return a.count > b.count;
    if (a.layer != b.layer)
      return a.layer < b.layer;
    return a.expert < b.expert;
  });
  const size_t budget = (size_t)(gib * 1024.0 * 1024.0 * 1024.0);
  size_t used = 0, taken = 0;
  for (const auto &e : cand) {
    if (used + bytes[(size_t)e.layer] > budget)
      continue;
    PartialExpertLayer &p = g.partial_experts[(size_t)e.layer];
    p.hot1.push_back(e.expert);
    used += bytes[(size_t)e.layer];
    ++taken;
    is_cold[(size_t)e.layer][(size_t)e.expert] = 0;
  }
  for (int l = c.first_dense; l < c.n_layers; ++l) {
    if ((*g.engine).cluster_layer_outside_range(l)) continue;  // the other cluster node's layer
    PartialExpertLayer &p = g.partial_experts[(size_t)l];
    if (p.hot1.empty())
      continue;
    std::sort(p.hot1.begin(), p.hot1.end());
    p.cold.erase(std::remove_if(p.cold.begin(), p.cold.end(),
                                [&](int e) { return !is_cold[(size_t)l][(size_t)e]; }),
                 p.cold.end());
  }
  if (Logger::instance().would_log(LogLevel::DEBUG)) {
    for (int l : {3, 4}) {
      std::string a, b;
      for (int e : g.partial_experts[(size_t)l].hot1) a += std::to_string(e) + ",";
      for (int e : g.partial_experts[(size_t)l].hot) b += std::to_string(e) + ",";
      LOG_DEBUG("[HOT1-DEBUG] layer %d hot1=%s\n[HOT1-DEBUG] layer %d hot=%s cold=%zu\n", l, a.c_str(), l, b.c_str(),
               g.partial_experts[(size_t)l].cold.size());
    }
  }
  LOG_INFO("[GGML-GLM5NEXT-GPU1-HOT] %zu experts (%.2f GiB) assigned to GPU1\n", taken,
           (double)used / (1024.0 * 1024.0 * 1024.0));
}

// Batched (S > 1) negative-id skip is guaranteed only for the quantized expert types that take
// ggml-cuda's MMQ path (patches/ggml/0006). IQ1_M and float experts use other batched paths, so
// those layers keep the valid-dummy-id route for prefill.
static bool layer_experts_take_mmq(FullGraph &g, int layer) {
  return zeromoe::graph::layer_experts_take_mmq(*g.engine, layer);
}

// The hot (trunk-GPU alias) or cold (CPU lane) branch map of one layer, from its current hot/cold lists. Shared by the
// initial graph build and by run-time promotion so both address the cache identically.
static bool build_alias_branch_map(FullGraph &g, PartialExpertLayer *p, int layer, bool hot,
                                   moe_partial::ExpertBranchMap *out) {
  const size_t n = (size_t)std::max(0, g.engine->model_file.architecture_config.n_experts);
  const bool ling_batch = g.engine->family_ops.family == ModelFamily::BailingMoE3;
  const bool allow_batched_negative_skip =
      (!ling_batch || g.S > 64) && layer_experts_take_mmq(g, layer);
  zeromoe::graph::AliasedLayerPlacement lp;
  lp.primary.experts = p->hot;
  lp.primary.slot_by_expert = p->vram_slot_by_expert;
  lp.secondary.experts = p->hot1;
  lp.cold = p->cold;
  zeromoe::graph::AliasedMapRequest req;
  req.n_experts = (int)n;
  req.n_tokens = g.S;
  req.decode = g.decode_mode;
  // Only the cold branch consults RAM readiness (it caches one snapshot per build).
  req.full_ddr_view = !hot && (offload_layer(layer) || partial_layer_ram_ready(g, layer));
  req.secondary_active = g.gpu1 != nullptr;
  req.policy = allow_batched_negative_skip ? moe_partial::SentinelPolicy::AutoBatched
                                           : moe_partial::SentinelPolicy::Auto;
  return hot ? zeromoe::graph::build_primary_map(lp, req, out) : zeromoe::graph::build_cold_map(lp, req, out);
}

ggml_tensor *partial_map(FullGraph &g, ggml_context *ctx, int layer, bool hot,
                         bool mask) {
  PartialExpertLayer *p = partial_layer(g, layer);
  if (!p)
    return nullptr;
  ggml_tensor *&slot = mask ? (hot ? p->hot_mask : p->cold_mask)
                            : (hot ? p->hot_map : p->cold_map);
  if (slot)
    return slot;
  const auto &c = g.engine->model_file.architecture_config;
  const size_t n = (size_t)std::max(0, c.n_experts);
  const ggml_type type = mask ? GGML_TYPE_F32 : GGML_TYPE_I32;
  ggml_tensor *t = ggml_new_tensor_3d(ctx, type, 1, (int64_t)n, route_map_rows(g));
  if (!t)
    return nullptr;
  std::vector<uint8_t> is_hot(n, 0);
  for (int e : p->hot)
    if (e >= 0 && (size_t)e < n)
      is_hot[(size_t)e] = 1;

  // How each expert is addressed inside THIS branch's weight tensor (-1 = the
  // branch does not hold it).  The sentinel for routes it does not own, the
  // 0/1 ownership mask and the per-token repetition all come from
  // moe_partial::ExpertBranchMap, so every model inherits the same default
  // (negative-id skip for single-token decode on a capable ggml, valid dummy id
  // otherwise) -- see include/moe_partial_route.hpp.
  std::vector<int32_t> index_of_expert(n, -1);
  bool use_alias = false;
  if (g.dynamic_expert_cache && !hot) {
    for (size_t expert = 0; expert < n; ++expert)
      if (!is_hot[expert])
        index_of_expert[expert] = (int32_t)expert;
  } else if (g.vram_reference_experts) {
    use_alias = true; // addressing comes from zeromoe::graph::build_*_map below
  } else {
    const auto &ids = hot ? p->hot : p->cold;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] < 0 || (size_t)ids[i] >= n)
        continue;
      index_of_expert[(size_t)ids[i]] = (int32_t)i;
    }
  }
  std::vector<uint8_t> owned(n, 0);
  for (size_t e = 0; e < n; ++e)
    owned[e] = (is_hot[e] != 0) == hot ? 1 : 0;
  if (!hot && !p->hot1.empty()) {
    // hot1 experts left `cold`; decode serves them from GPU1, every other build keeps them here.
    const bool on_gpu1 = g.gpu1 != nullptr;
    for (int e : p->hot1) {
      if (e < 0 || (size_t)e >= n)
        continue;
      if (on_gpu1) {
        owned[(size_t)e] = 0;
      } else {
        index_of_expert[(size_t)e] = e; // full-arena identity view
        owned[(size_t)e] = 1;
      }
    }
  }

  // Keep Ling's short MMQ batches on valid dummy ids: the patched skip
  // regressed the measured two-token prefill (13.2 s vs 1.4 s). Larger
  // batches need the patched path because repeated dummy ids can overrun
  // GGML's per-expert row compaction. Select it from the batch size.
  const bool ling_batch =
      g.engine->family_ops.family == ModelFamily::BailingMoE3;
  const bool allow_batched_negative_skip =
      (!ling_batch || g.S > 64) && layer_experts_take_mmq(g, layer);
  const moe_partial::SentinelPolicy policy =
      allow_batched_negative_skip ? moe_partial::SentinelPolicy::AutoBatched
                                  : moe_partial::SentinelPolicy::Auto;
  moe_partial::ExpertBranchMap branch_map;
  if (use_alias) {
    if (!build_alias_branch_map(g, p, layer, hot, &branch_map))
      return nullptr;
  } else {
    branch_map = moe_partial::ExpertBranchMap::build(
        index_of_expert, g.S, g.decode_mode && g.S == 1, owned, policy);
  }
  static bool logged_inactive = false;
  if (!logged_inactive) {
    logged_inactive = true;
    LOG_INFO("[GGML-GLM5NEXT-FULL] partial-layer inactive route id=%d "
             "(mmid negative-skip %s)\n",
             (int)branch_map.inactive_id(),
             mmid_negative_skip_available() ? "available" : "unavailable");
  }
  const void *data = mask ? (const void *)branch_map.route_mask().data()
                          : (const void *)branch_map.route_ids().data();
  if (!arena_alloc(g.scratch.buffer, g.scratch.base, g.scratch.capacity,
                   g.scratch.used, t, data, ggml_nbytes(t)))
    return nullptr;
  ++g.scratch.tensors;
  ggml_set_name(t, (std::string("full_graph_") + (hot ? "hot_" : "cold_") +
                    (mask ? "mask_" : "map_") + std::to_string(layer))
                       .c_str());
  slot = t;
  return slot;
}

bool upload_partial_maps(FullGraph &g, PartialExpertLayer &p) {
  const auto &c = g.engine->model_file.architecture_config;
  const int layer = (int)(&p - g.partial_experts.data());
  if (c.n_experts <= 0 || g.S <= 0 || !p.hot_map || !p.hot_mask ||
      !p.cold_map || !p.cold_mask)
    return false;
  const size_t n = (size_t)c.n_experts;
  const size_t count = n * (size_t)p.hot_map->ne[2];  // one shared row in prefill graphs
  std::vector<int32_t> hot_slots(n, -1), cold_slots(n, -1);
  for (size_t slot = 0; slot < p.hot.size(); ++slot) {
    const int expert = p.hot[slot];
    if (expert == -1 && g.dynamic_expert_cache)
      continue;
    if (expert < 0 || expert >= c.n_experts)
      return false;
    hot_slots[(size_t)expert] =
        g.vram_reference_experts &&
                (size_t)expert < p.vram_slot_by_expert.size()
            ? p.vram_slot_by_expert[(size_t)expert]
            : (int32_t)slot;
  }
  if (!g.dynamic_expert_cache) {
    for (size_t slot = 0; slot < p.cold.size(); ++slot) {
      const int expert = p.cold[slot];
      if (expert < 0 || expert >= c.n_experts ||
          hot_slots[(size_t)expert] >= 0)
        return false;
      cold_slots[(size_t)expert] =
          g.vram_reference_experts && partial_layer_ram_ready(g, layer)
              ? expert
              : (int32_t)slot;
    }
  }
  // Per-expert addressing for each branch: an expert is held by the hot branch
  // when it has a physical slot, otherwise by the cold branch.  The sentinel and
  // mask semantics come from moe_partial::HotColdSplit (include/moe_partial_route.hpp).
  std::vector<int32_t> hot_index(n, -1), cold_index(n, -1);
  for (size_t expert = 0; expert < n; ++expert) {
    const int32_t hs = hot_slots[expert];
    const int32_t cs = g.dynamic_expert_cache ? (int32_t)expert
                                             : cold_slots[expert];
    if (!g.dynamic_expert_cache && ((hs >= 0) == (cs >= 0)))
      return false;
    if (hs >= 0)
      hot_index[expert] = hs;
    else
      cold_index[expert] = cs;
  }
  moe_partial::HotColdSplit split;
  if (!moe_partial::HotColdSplit::build(hot_index, cold_index, g.S,
                                        g.S == 1, /*exact_partition=*/true,
                                        &split))
    return false;
  const std::vector<int32_t> &hot_map = split.hot().route_ids();
  const std::vector<int32_t> &cold_map = split.cold().route_ids();
  const std::vector<float> &hot_mask = split.hot().route_mask();
  const std::vector<float> &cold_mask = split.cold().route_mask();

  const auto set = [](ggml_tensor *tensor, const void *data, size_t bytes) {
    return tensor && tensor->data && ggml_nbytes(tensor) == bytes &&
           cudaMemcpy(tensor->data, data, bytes, cudaMemcpyHostToDevice) ==
               cudaSuccess;
  };
  if (!set(p.hot_map, hot_map.data(), count * sizeof(int32_t)) ||
      !set(p.hot_mask, hot_mask.data(), count * sizeof(float)) ||
      !set(p.cold_map, cold_map.data(), count * sizeof(int32_t)) ||
      !set(p.cold_mask, cold_mask.data(), count * sizeof(float))) {
    const cudaError_t err = cudaGetLastError();
    LOG_WARN("[GGML-GLM5NEXT-CACHE] route-map upload failed: %s\n",
             cudaGetErrorString(err));
    return false;
  }
  return true;
}

// Re-derives one layer's hot/cold maps from p.hot / p.cold after a run-time residency change, writes them to the
// graph's input tensors and to the layer's CPU-lane route tables. Call between graph runs only.
bool refresh_alias_maps(FullGraph &g, int layer) {
  PartialExpertLayer *p = partial_layer(g, layer);
  if (!p || !g.vram_reference_experts || !p->hot_map || !p->hot_mask || !p->cold_map || !p->cold_mask)
    return false;
  moe_partial::ExpertBranchMap hot_map, cold_map;
  if (!build_alias_branch_map(g, p, layer, true, &hot_map) ||
      !build_alias_branch_map(g, p, layer, false, &cold_map))
    return false;
  const size_t n = (size_t)g.engine->model_file.architecture_config.n_experts;
  const size_t count = n * (size_t)g.S;
  const auto set = [](ggml_tensor *t, const void *data, size_t bytes) {
    return t && t->data && ggml_nbytes(t) == bytes &&
           cudaMemcpy(t->data, data, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
  };
  if (hot_map.route_ids().size() != count || cold_map.route_ids().size() != count ||
      !set(p->hot_map, hot_map.route_ids().data(), count * sizeof(int32_t)) ||
      !set(p->hot_mask, hot_map.route_mask().data(), count * sizeof(float)) ||
      !set(p->cold_map, cold_map.route_ids().data(), count * sizeof(int32_t)) ||
      !set(p->cold_mask, cold_map.route_mask().data(), count * sizeof(float))) {
    LOG_WARN("[GLM5NEXT-PROMO] map upload failed for layer %d: %s\n", layer, cudaGetErrorString(cudaGetLastError()));
    return false;
  }
  auto lane = g.early_ready.find(layer);
  if (lane != g.early_ready.end() && lane->second)
    lane->second->set_routes(cold_map.route_ids().data(), cold_map.route_mask().data());
  return true;
}

bool ensure_dynamic_upload_worker(FullGraph &g) {
  if (g.dynamic_upload)
    return true;
  size_t staging_capacity = 0;
  const auto add_layer = [&](const PartialExpertLayer &p) {
    size_t bytes = 0;
    const auto add_pair = [&](const ggml_tensor *hot,
                              const ggml_tensor *source) -> bool {
      if (!hot || !source || !hot->data || !source->data ||
          hot->nb[2] == 0 || hot->nb[2] != source->nb[2] ||
          hot->nb[2] > SIZE_MAX - bytes)
        return false;
      bytes += hot->nb[2];
      return true;
    };
    bool valid = false;
    if (p.hot_gate_up || p.cold_gate_up) {
      valid = add_pair(p.hot_gate_up, p.cold_gate_up) &&
              add_pair(p.hot_down, p.cold_down);
    } else {
      valid = add_pair(p.hot_gate, p.cold_gate) &&
              add_pair(p.hot_up, p.cold_up) &&
              add_pair(p.hot_down, p.cold_down);
    }
    if (valid)
      staging_capacity = std::max(staging_capacity, bytes);
  };
  for (int layer = 0; layer < (int)g.partial_experts.size(); ++layer)
    if (!g.partial_experts[(size_t)layer].hot.empty())
      add_layer(g.partial_experts[(size_t)layer]);
  if (staging_capacity == 0 ||
      !MemoryGuard::try_reserve_host_bytes(staging_capacity)) {
    LOG_WARN("[GGML-GLM5NEXT-CACHE] async upload staging admission refused "
             "(%.2f MiB)\n",
             (double)staging_capacity / (1024.0 * 1024.0));
    return false;
  }

  auto state = std::make_unique<DynamicUploadState>();
  state->host_reservation_bytes = staging_capacity;
  if (posix_memalign(&state->staging, 4096, staging_capacity) != 0 ||
      !state->staging) {
    MemoryGuard::release_host_bytes(state->host_reservation_bytes);
    state->host_reservation_bytes = 0;
    return false;
  }
  state->staging_capacity = staging_capacity;
  if (cudaSetDevice(g.device) != cudaSuccess ||
      cudaHostRegister(state->staging, state->staging_capacity,
                       cudaHostRegisterPortable) != cudaSuccess) {
    const cudaError_t err = cudaGetLastError();
    LOG_WARN("[GGML-GLM5NEXT-CACHE] pinned upload staging unavailable: %s\n",
             cudaGetErrorString(err));
    zm_aligned_free(state->staging);
    MemoryGuard::release_host_bytes(state->host_reservation_bytes);
    return false;
  }
  if (cudaStreamCreateWithFlags(&state->stream, cudaStreamNonBlocking) !=
      cudaSuccess) {
    const cudaError_t err = cudaGetLastError();
    LOG_WARN("[GGML-GLM5NEXT-CACHE] upload stream creation failed: %s\n",
             cudaGetErrorString(err));
    cudaHostUnregister(state->staging);
    zm_aligned_free(state->staging);
    MemoryGuard::release_host_bytes(state->host_reservation_bytes);
    return false;
  }

  DynamicUploadState *raw = state.get();
  const int device = g.device;
  try {
    state->worker = std::thread([raw, device]() {
      if (cudaSetDevice(device) != cudaSuccess) {
        std::lock_guard<std::mutex> lock(raw->mutex);
        raw->stopping = true;
        return;
      }
      for (;;) {
        DynamicUploadJob job;
        {
          std::unique_lock<std::mutex> lock(raw->mutex);
          raw->cv.wait(lock, [&]() {
            return raw->stopping || !raw->queue.empty();
          });
          if (raw->stopping)
            return;
          job = std::move(raw->queue.front());
          raw->queue.pop_front();
          raw->active = true;
        }

        const auto upload_start = std::chrono::steady_clock::now();
        bool success = true;
        size_t upload_bytes = 0;
        for (const DynamicUploadCopy &copy : job.copies) {
          if (!copy.source || !copy.destination || copy.bytes == 0 ||
              copy.staging_offset > raw->staging_capacity ||
              copy.bytes > raw->staging_capacity - copy.staging_offset ||
              copy.bytes > SIZE_MAX - upload_bytes) {
            success = false;
            break;
          }
          upload_bytes += copy.bytes;
          auto *stage = static_cast<uint8_t *>(raw->staging) +
                        copy.staging_offset;
          std::memcpy(stage, copy.source, copy.bytes);
          if (cudaMemcpyAsync(copy.destination, stage, copy.bytes,
                              cudaMemcpyHostToDevice, raw->stream) !=
              cudaSuccess) {
            success = false;
            break;
          }
        }
        // Some copies may already be queued when a later enqueue fails. The
        // staging buffer must not be reused until every submitted copy has
        // stopped reading from it, even on this error path.
        if (cudaStreamSynchronize(raw->stream) != cudaSuccess)
          success = false;
        if (!success) {
          const cudaError_t err = cudaGetLastError();
          LOG_WARN("[GGML-GLM5NEXT-CACHE] async expert upload failed "
                   "layer=%d expert=%d: %s\n",
                   job.layer, job.incoming_expert, cudaGetErrorString(err));
        }
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() -
                                      upload_start)
                                      .count();
        {
          std::lock_guard<std::mutex> lock(raw->mutex);
          raw->completed.push_back({job.layer, job.hot_slot,
                                    job.incoming_expert, success,
                                    upload_bytes, elapsed_ms});
          raw->active = false;
          if (!success)
            raw->stopping = true;
        }
      }
    });
  } catch (...) {
    cudaStreamDestroy(state->stream);
    cudaHostUnregister(state->staging);
    zm_aligned_free(state->staging);
    MemoryGuard::release_host_bytes(state->host_reservation_bytes);
    return false;
  }
  LOG_INFO("[GGML-GLM5NEXT-CACHE] async H2D worker ready: staging=%.2f MiB "
           "device=%d\n",
           (double)staging_capacity / (1024.0 * 1024.0), g.device);
  g.dynamic_upload = std::move(state);
  return true;
}

bool make_dynamic_upload_job(PartialExpertLayer &p, int layer, int hot_slot,
                             int incoming_expert, int evicted_expert,
                             DynamicUploadJob *job) {
  if (!job || hot_slot < 0 || (size_t)hot_slot >= p.hot.size() ||
      incoming_expert < 0)
    return false;
  job->layer = layer;
  job->hot_slot = hot_slot;
  job->incoming_expert = incoming_expert;
  job->evicted_expert = evicted_expert;
  size_t offset = 0;
  const auto add_pair = [&](ggml_tensor *hot, ggml_tensor *source) -> bool {
    if (!hot || !source || !hot->data || !source->data ||
        hot->nb[2] == 0 || hot->nb[2] != source->nb[2] ||
        incoming_expert >= source->ne[2] || hot_slot >= hot->ne[2] ||
        (size_t)incoming_expert > SIZE_MAX / source->nb[2] ||
        (size_t)hot_slot > SIZE_MAX / hot->nb[2] ||
        hot->nb[2] > SIZE_MAX - offset)
      return false;
    const size_t bytes = hot->nb[2];
    const auto *src = static_cast<const uint8_t *>(source->data) +
                      (size_t)incoming_expert * source->nb[2];
    auto *dst = static_cast<uint8_t *>(hot->data) +
                (size_t)hot_slot * hot->nb[2];
    job->copies.push_back({src, dst, bytes, offset});
    offset += bytes;
    return true;
  };
  if (p.hot_gate_up || p.cold_gate_up) {
    return add_pair(p.hot_gate_up, p.cold_gate_up) &&
           add_pair(p.hot_down, p.cold_down);
  }
  return add_pair(p.hot_gate, p.cold_gate) &&
         add_pair(p.hot_up, p.cold_up) &&
         add_pair(p.hot_down, p.cold_down);
}

bool publish_dynamic_uploads(FullGraph &g) {
  if (!g.dynamic_upload)
    return true;
  std::vector<DynamicUploadResult> completed;
  {
    std::lock_guard<std::mutex> lock(g.dynamic_upload->mutex);
    completed.swap(g.dynamic_upload->completed);
  }
  for (const DynamicUploadResult &result : completed) {
    if (result.layer < 0 ||
        (size_t)result.layer >= g.partial_experts.size())
      continue;
    PartialExpertLayer &p = g.partial_experts[(size_t)result.layer];
    if (result.hot_slot < 0 || (size_t)result.hot_slot >= p.hot.size() ||
        (size_t)result.hot_slot >= p.slot_in_flight.size() ||
        result.incoming_expert < 0 ||
        (size_t)result.incoming_expert >= p.expert_in_flight.size()) {
      g.ready = false;
      return false;
    }
    p.slot_in_flight[(size_t)result.hot_slot] = 0;
    p.expert_in_flight[(size_t)result.incoming_expert] = 0;
    if (!result.success) {
      // The slot was invalidated before the worker started. Keep it empty and
      // let the unchanged full host source serve both the evicted and incoming
      // routes; it can be reused by a later upload.
      continue;
    }
    if (result.elapsed_ms > 0.0 && std::isfinite(result.elapsed_ms)) {
      g.dynamic_upload_ms_per_job =
          g.dynamic_upload_ms_per_job > 0.0
              ? 0.8 * g.dynamic_upload_ms_per_job + 0.2 * result.elapsed_ms
              : result.elapsed_ms;
    }
    if (p.hot[(size_t)result.hot_slot] != -1) {
      LOG_ERROR("[GGML-GLM5NEXT-CACHE] completed upload targeted a live slot "
                "layer=%d slot=%d\n",
                result.layer, result.hot_slot);
      g.ready = false;
      return false;
    }
    const auto cold = std::find(p.cold.begin(), p.cold.end(),
                                result.incoming_expert);
    if (cold == p.cold.end()) {
      LOG_ERROR("[GGML-GLM5NEXT-CACHE] completed expert missing from cold "
                "set layer=%d expert=%d\n",
                result.layer, result.incoming_expert);
      g.ready = false;
      return false;
    }
    p.hot[(size_t)result.hot_slot] = result.incoming_expert;
    p.cold.erase(cold);
    p.slot_last_use[(size_t)result.hot_slot] =
        (int)std::min<uint64_t>(g.dynamic_clock, INT_MAX);
    p.miss_count[(size_t)result.incoming_expert] = 0;
    if (!upload_partial_maps(g, p)) {
      g.ready = false;
      return false;
    }
    ++g.dynamic_promotions;
  }
  return true;
}

RouteTap &route_tap() {
  static RouteTap t = [] {
    RouteTap r;
    const std::string &p = zeromoe::graphsettings::active_settings().tun.route_tap.value;
    if (!p.empty())
      r.path = p;
    return r;
  }();
  return t;
}

void route_tap_flush(RouteTap &t) {
  std::FILE *f = std::fopen(t.path.c_str(), "w");
  if (!f)
    return;
  for (size_t l = 0; l < t.counts.size(); ++l)
    for (size_t e = 0; e < t.counts[l].size(); ++e)
      if (t.counts[l][e])
        std::fprintf(f, "%zu %zu %u\n", l, e, t.counts[l][e]);
  std::fclose(f);
}

void update_partial_routes(FullGraph &g, int pos_base, double compute_ms) {
  if (!g.partial_expert_residency || g.moe_route_ids.empty())
    return;
  const auto &c = g.engine->model_file.architecture_config;
  const uint64_t clock = ++g.dynamic_clock;
  RouteTap &tap = route_tap();
  if (!tap.path.empty() && !tap.loaded) {
    tap.loaded = true;
    tap.counts.assign((size_t)c.n_layers,
                      std::vector<uint32_t>((size_t)c.n_experts, 0));
    if (std::FILE *f = std::fopen(tap.path.c_str(), "r")) {
      unsigned l, e, n;
      while (std::fscanf(f, "%u %u %u", &l, &e, &n) == 3)
        if (l < tap.counts.size() && e < tap.counts[l].size())
          tap.counts[l][e] += n;
      std::fclose(f);
    }
  }
  for (const auto &[layer, route_tensor] : g.moe_route_ids) {
    if (!route_tensor || layer < 0 ||
        (size_t)layer >= g.partial_experts.size())
      continue;
    std::vector<int32_t> route_ids((size_t)c.topk);
    ggml_backend_tensor_get(route_tensor, route_ids.data(), 0,
                            route_ids.size() * sizeof(int32_t));
    PartialExpertLayer &p = g.partial_experts[(size_t)layer];
    for (int32_t expert : route_ids) {
      if (expert < 0 || expert >= c.n_experts)
        continue;
      if (!tap.path.empty() && (size_t)layer < tap.counts.size())
        ++tap.counts[(size_t)layer][(size_t)expert];
      ++p.route_count;
      if ((size_t)expert < p.expert_in_flight.size() &&
          p.expert_in_flight[(size_t)expert]) {
        if (p.miss_count[(size_t)expert] < UINT32_MAX)
          ++p.miss_count[(size_t)expert];
        continue;
      }
      const auto hot = std::find(p.hot.begin(), p.hot.end(), expert);
      if (hot != p.hot.end()) {
        ++p.hot_route_count;
        const size_t slot = (size_t)(hot - p.hot.begin());
        if (slot < p.slot_last_use.size())
          p.slot_last_use[slot] = (int)std::min<uint64_t>(clock, INT_MAX);
        if ((size_t)expert < p.miss_count.size())
          p.miss_count[(size_t)expert] = 0;
      } else if ((size_t)expert < p.miss_count.size() &&
                 p.miss_count[(size_t)expert] < UINT32_MAX) {
        ++p.miss_count[(size_t)expert];
      }
    }
  }

  if (!tap.path.empty() && ++tap.tokens % 25 == 0)
    route_tap_flush(tap);
  if (tap.tokens > 0 && tap.tokens % 100 == 0 && !tap.path.empty()) {
    std::string line;
    for (int l = c.first_dense; l < c.n_layers; ++l) {
      if ((*g.engine).cluster_layer_outside_range(l)) continue;  // the other cluster node's layer
      const PartialExpertLayer &p = g.partial_experts[(size_t)l];
      if (!p.hot.empty() && !p.cold.empty() && p.route_count) {
        char b[64];
        std::snprintf(b, sizeof(b), " L%d=%.1f%%", l,
                      100.0 * (double)p.hot_route_count / (double)p.route_count);
        line += b;
      }
    }
    if (!line.empty())
      LOG_DEBUG("[GLM5NEXT-PARTIAL-HIT] tokens=%d per-layer hot-route hit:%s\n",
               tap.tokens, line.c_str());
  }

  if (g.dynamic_expert_cache) {
    if (compute_ms > 0.0 && std::isfinite(compute_ms)) {
      g.dynamic_compute_ms_ema =
          g.dynamic_compute_ms_ema > 0.0
              ? 0.8 * g.dynamic_compute_ms_ema + 0.2 * compute_ms
              : compute_ms;
    }
    // Publish only at this post-compute boundary. The just-finished token's
    // route statistics then reflect the map it actually executed with.
    if (!publish_dynamic_uploads(g))
      return;
    if (g.dynamic_upload) {
      std::lock_guard<std::mutex> lock(g.dynamic_upload->mutex);
      if (g.dynamic_upload->stopping)
        g.dynamic_upload_disabled = true;
    }
    int budget = -1; // adaptive; fixed share of compute time per upload
    if (!g.dynamic_upload_disabled) {
      if (!ensure_dynamic_upload_worker(g)) {
        g.dynamic_upload_disabled = true;
      } else {
        size_t active_layers = 0;
        for (int layer = c.first_dense; layer < c.n_layers; ++layer) {
          if ((*g.engine).cluster_layer_outside_range(layer)) continue;  // the other cluster node's layer
          const PartialExpertLayer &p = g.partial_experts[(size_t)layer];
          active_layers += !p.hot.empty() && !p.cold.empty();
        }
        if (g.dynamic_upload_ms_per_job <= 0.0) {
          // Neurall-style bootstrap: enqueue one initial candidate per layer,
          // then derive the steady-state budget from observed copy time.
          budget = (int)std::min<size_t>(active_layers, 128);
        } else {
          size_t pending = 0;
          {
            std::lock_guard<std::mutex> lock(g.dynamic_upload->mutex);
            pending = g.dynamic_upload->queue.size() +
                      g.dynamic_upload->completed.size() +
                      (g.dynamic_upload->active ? 1 : 0);
          }
          constexpr double kComputeShareForUploads = 0.25;
          const double affordable =
              kComputeShareForUploads * g.dynamic_compute_ms_ema /
              g.dynamic_upload_ms_per_job;
          const size_t total_budget =
              std::min<size_t>(active_layers,
                               (size_t)std::max(0.0, std::floor(affordable)));
          budget = total_budget > pending
                       ? (int)std::min<size_t>(total_budget - pending, 128)
                       : 0;
        }
      }
    }
    if (budget < 0)
      budget = 0;
    if (budget > 0 && !g.dynamic_upload_disabled) {
      if (!g.dynamic_upload && !ensure_dynamic_upload_worker(g)) {
        g.dynamic_upload_disabled = true;
      } else {
      int scheduled = 0;
      DynamicUploadState &state = *g.dynamic_upload;
      size_t queued = 0;
      {
        std::lock_guard<std::mutex> lock(state.mutex);
        queued = state.queue.size() + (state.active ? 1 : 0);
      }
      const size_t queue_limit = (size_t)std::max(2, budget * 2);
      if (pos_base % 64 == 0) {
        // Why nothing gets promoted: tally the per-layer gates once in a while.
        int no_hot = 0, no_cold = 0, bad_vec = 0, no_cand = 0, ok = 0;
        for (int layer = c.first_dense; layer < c.n_layers; ++layer) {
          if ((*g.engine).cluster_layer_outside_range(layer)) continue;  // the other cluster node's layer
          const PartialExpertLayer &p = g.partial_experts[(size_t)layer];
          if (p.hot.empty()) { ++no_hot; continue; }
          if (p.cold.empty()) { ++no_cold; continue; }
          if (p.slot_last_use.size() != p.hot.size() || p.slot_in_flight.size() != p.hot.size() ||
              p.miss_count.size() != (size_t)c.n_experts || p.expert_in_flight.size() != (size_t)c.n_experts) { ++bad_vec; continue; }
          bool cand = false;
          for (int expert : p.cold)
            if (expert >= 0 && expert < c.n_experts && p.miss_count[(size_t)expert] > 1) { cand = true; break; }
          cand ? ++ok : ++no_cand;
        }
        LOG_INFO("[GGML-GLM5NEXT-CACHE] dynamic gates pos=%d budget=%d queued=%zu: layers without hot=%d, without cold=%d, bad vectors=%d, "
                 "no candidate=%d, candidate available=%d\n", pos_base, budget, queued, no_hot, no_cold, bad_vec, no_cand, ok);
      }
      for (int layer = c.first_dense;
           layer < c.n_layers && scheduled < budget &&
           queued < queue_limit;
           ++layer) {
        PartialExpertLayer &p = g.partial_experts[(size_t)layer];
        if (p.hot.empty() || p.cold.empty() ||
            p.slot_last_use.size() != p.hot.size() ||
            p.slot_in_flight.size() != p.hot.size() ||
            p.miss_count.size() != (size_t)c.n_experts ||
            p.expert_in_flight.size() != (size_t)c.n_experts)
          continue;
        int candidate_index = -1;
        uint32_t candidate_hits = 1; // Ignore one-off routes.
        for (size_t i = 0; i < p.cold.size(); ++i) {
          const int expert = p.cold[i];
          if (expert < 0 || expert >= c.n_experts ||
              p.expert_in_flight[(size_t)expert])
            continue;
          const uint32_t hits = p.miss_count[(size_t)expert];
          if (hits > candidate_hits) {
            candidate_hits = hits;
            candidate_index = (int)i;
          }
        }
        if (candidate_index < 0)
          continue;

        int hot_slot = -1;
        for (size_t i = 0; i < p.hot.size(); ++i) {
          if (p.hot[i] < 0 && !p.slot_in_flight[i]) {
            hot_slot = (int)i;
            break;
          }
        }
        if (hot_slot < 0) {
          int oldest = INT_MAX;
          for (size_t i = 0; i < p.hot.size(); ++i) {
            if (p.slot_in_flight[i] || p.hot[i] < 0)
              continue;
            if (p.slot_last_use[i] < oldest) {
              oldest = p.slot_last_use[i];
              hot_slot = (int)i;
            }
          }
        }
        if (hot_slot < 0)
          continue;

        const int incoming = p.cold[(size_t)candidate_index];
        const int evicted = p.hot[(size_t)hot_slot];
        DynamicUploadJob job;
        if (!make_dynamic_upload_job(p, layer, hot_slot, incoming, evicted,
                                     &job)) {
          LOG_WARN("[GGML-GLM5NEXT-CACHE] unable to form full-source upload "
                   "layer=%d incoming=%d\n",
                   layer, incoming);
          continue;
        }
        if (evicted >= 0 &&
            std::find(p.cold.begin(), p.cold.end(), evicted) == p.cold.end())
          p.cold.push_back(evicted);
        p.hot[(size_t)hot_slot] = -1;
        p.slot_in_flight[(size_t)hot_slot] = 1;
        p.expert_in_flight[(size_t)incoming] = 1;
        if (!upload_partial_maps(g, p)) {
          g.ready = false;
          return;
        }
        {
          std::lock_guard<std::mutex> lock(state.mutex);
          if (state.stopping || state.queue.size() >= queue_limit) {
            p.hot[(size_t)hot_slot] = evicted;
            p.slot_in_flight[(size_t)hot_slot] = 0;
            p.expert_in_flight[(size_t)incoming] = 0;
            if (evicted >= 0)
              p.cold.erase(std::remove(p.cold.begin(), p.cold.end(), evicted),
                           p.cold.end());
            if (!upload_partial_maps(g, p))
              g.ready = false;
            continue;
          }
          state.queue.push_back(std::move(job));
          state.cv.notify_one();
        }
        ++scheduled;
        ++queued;
      }
      if (scheduled > 0)
        LOG_INFO("[GGML-GLM5NEXT-CACHE] pos=%d queued=%d/%d async expert "
                 "uploads\n",
                 pos_base, scheduled, budget);
      }
    }
  }

  if ((pos_base + 1) % 32 == 0) {
    uint64_t routes = 0;
    uint64_t hot_routes = 0;
    for (int layer = c.first_dense; layer < c.n_layers; ++layer) {
      if ((*g.engine).cluster_layer_outside_range(layer)) continue;  // the other cluster node's layer
      const PartialExpertLayer &p = g.partial_experts[(size_t)layer];
      routes += p.route_count;
      hot_routes += p.hot_route_count;
    }
    LOG_INFO("[GGML-GLM5NEXT-CACHE] pos=%d route hit=%.1f%% (%llu/%llu) "
             "dynamic_promotions=%llu h2d_ema=%.3f ms/job "
             "compute_ema=%.3f ms/token\n",
             pos_base,
             routes ? 100.0 * (double)hot_routes / routes : 0.0,
             (unsigned long long)hot_routes,
             (unsigned long long)routes,
             (unsigned long long)g.dynamic_promotions,
             g.dynamic_upload_ms_per_job, g.dynamic_compute_ms_ema);
  }
}

bool hold_graph_vram_experts(FullGraph &g) {
  if (!g.vram_reference_experts || g.vram_expert_holds.empty())
    return true;
  if (!g.topology)
    return false;
  size_t held = 0;
  for (const FullGraph::VramExpertHold &ref : g.vram_expert_holds) {
    if (!g.topology->hold_for_compute(ref.layer, ref.expert,
                                      ref.device_ptr, false)) {
      while (held > 0) {
        const auto &prior = g.vram_expert_holds[--held];
        g.topology->release_hold(prior.layer, prior.expert,
                                 prior.device_ptr, false);
      }
      LOG_ERROR("[GGML-GLM5NEXT-CACHE] unable to hold aliased VRAM expert "
                "layer=%d expert=%d for graph compute\n",
                ref.layer, ref.expert);
      return false;
    }
    ++held;
  }
  return true;
}

void release_graph_vram_experts(FullGraph &g) {
  if (!g.vram_reference_experts || !g.topology)
    return;
  for (auto it = g.vram_expert_holds.rbegin();
       it != g.vram_expert_holds.rend(); ++it)
    g.topology->release_hold(it->layer, it->expert, it->device_ptr, false);
}

ggml_tensor *static_full_weight(FullGraph &g, ggml_context *ctx,
                                const std::string &name) {
  // DSA's attn_k_b and attn_v_b are intentionally absent from the legacy
  // resident manifest because that path builds CPU WUK/WUV caches.  In this
  // graph they are ordinary static weights. Ling's native-cache graph keeps
  // these tensors in resident_layers on the host for the existing MLA path;
  // bind that source directly instead of trying to copy it into the graph's
  // 1 MiB dense marker arena.
  if (g.native_moe_cache) {
    if (ggml_tensor *t = resident_tensor(g, ctx, name))
      return t;
    LOG_WARN("[GGML-LING-HYBRID] static weight is not resident: %s; "
             "trying the legacy graph-owned loader\n",
             name.c_str());
  }
  return load_full_weight(g, ctx, name, false);
}

ggml_tensor *graph_ram_weight(FullGraph &g, ggml_context *ctx, int layer,
                              const char *stem) {
  const auto fail = [&](const char *why) -> ggml_tensor * {
    LOG_WARN(
        "[GGML-GLM5NEXT-FULL] graph RAM weight failed layer=%d stem=%s: %s\n",
        layer, stem ? stem : "<null>", why);
    return nullptr;
  };
  if (!g.engine)
    return fail("no engine");
  if (!g.engine->graph_ram_layer_ready(layer))
    return fail("arena is not ready");
  const auto *arena = g.engine->graph_ram_arena(layer);
  if (!arena || !arena->base || arena->n_experts <= 0)
    return fail("missing arena");

  const std::string name = "blk." + std::to_string(layer) + "." + stem;
  const GGUFTensor *meta = model_tensor(*g.engine, name);
  if (!meta || !type_ok(meta->type) || meta->shape.size() != 3 ||
      meta->size_bytes == 0)
    return fail("missing or unsupported GGUF tensor metadata");

  size_t offset = 0;
  if (std::strcmp(stem, "ffn_up_exps.weight") == 0) {
    offset = arena->gate_bytes;
  } else if (std::strcmp(stem, "ffn_down_exps.weight") == 0) {
    if (arena->gate_bytes > SIZE_MAX - arena->up_bytes)
      return fail("projection offset overflow");
    offset = arena->gate_bytes + arena->up_bytes;
  } else if (std::strcmp(stem, "ffn_gate_exps.weight") != 0) {
    return fail("unknown projection stem");
  }
  // meta->size_bytes is the GGUF tensor's FULL size across every expert in
  // the layer (shape [.., .., n_experts]) -- the arena's stride budget is
  // for ONE expert's slice. Comparing the whole-tensor size against a
  // single-expert budget always fails (a 288-expert tensor is ~288x the
  // per-expert slice) -- this is exactly what made every graph_ram-ready
  // MoE layer decline at build_ffn, real-hardware-confirmed via the
  // "projection does not fit in expert stride" warning firing for all
  // three projections at the very first routed-expert layer. Divide down
  // to the per-expert size (matching how prepare_graph_ram_arenas derived
  // arena->gate_bytes/up_bytes/down_bytes in the first place) before
  // checking it against the remaining per-expert stride.
  if ((size_t)arena->n_experts <= 0 ||
      meta->size_bytes % (size_t)arena->n_experts != 0)
    return fail("tensor size not evenly divisible by expert count");
  const size_t per_expert_bytes = meta->size_bytes / (size_t)arena->n_experts;
  if (offset > arena->stride || per_expert_bytes > arena->stride - offset)
    return fail("projection does not fit in expert stride");

  std::vector<int64_t> shape;
  shape.reserve(meta->shape.size());
  for (uint64_t dim : meta->shape)
    shape.push_back((int64_t)dim);
  ggml_tensor *t = new_tensor(ctx, (ggml_type)meta->type, shape);
  if (!t)
    return fail("GGML tensor creation failed");
  if (ggml_nbytes(t) != meta->size_bytes)
    return fail("GGML tensor size differs from GGUF tensor size");

  // The same host arena is exposed through three GGML buffer handles. Each
  // tensor starts at its projection offset, while nb[2] skips one complete
  // [gate|up|down] expert slice. This is the external-weight layout already
  // used by the regular MoE GGML backend, with ownership retained by the
  // StreamingEngine rather than by the graph.
  ggml_backend_buffer_t buffer =
      ggml_backend_cpu_buffer_from_ptr(arena->base, arena->bytes);
  if (!buffer)
    return fail("CPU external buffer creation failed");
  ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  t->nb[2] = arena->stride;
  t->nb[3] = t->nb[2] * (size_t)t->ne[2];
  t->data = arena->base + offset;
  t->buffer = buffer;
  if (ggml_backend_buffer_init_tensor(buffer, t) != GGML_STATUS_SUCCESS) {
    ggml_backend_buffer_free(buffer);
    return fail("CPU external buffer tensor initialization failed");
  }
  g.host_buffers.push_back(buffer);
  g.host_reference_bytes += meta->size_bytes;
  ggml_set_name(t, (name + ".graph_ram").c_str());
  return t;
}

} // namespace glm5next_graph

// Prompt tokens per batched prefill graph when graph_prefill_chunk is unset (the cluster master chunks by it, and the
// CoreEngine hot set leaves room for it).
int glm5next_default_prefill_chunk() { return 63; }  // < 64: the second GPU needs no prefill workspace (0 MiB at 61 tokens, 2.3-2.6 GB from 64)

// Decode memory plan input: what the graph needs on each GPU before any expert hot set. The hot sets are optional (zero is
// valid, every expert then streams from DDR) and take whatever is left, so this is the floor the model cannot run below.
// Core GPU: dense weights + max(prefill graph, decode graph). The prompt graph and the decode graph are never resident
// together (decode replaces the prompt graph, and the decode state arena only exists from the first decode build), so the
// workspaces do not add: prefill = 1.75 GiB + 0.85 MiB/token of the chunk (measured 1.49 GiB at 128 tokens), decode = 1.5 GiB
// workspace + the decode state arena (measured on host A, single host, the RTX 5060 Ti as CoreEngine: 14.91 GiB peak used with
// 13.01 GiB dense, 0.34 GiB arena and ~0.29 GiB CUDA context, i.e. ~1.3 GiB of decode workspace; 1.5 keeps a margin)
// (init_decode_state_arena: latent KV per owned layer at max_t rounded up to 256, F16, plus the sparse-indexer key caches;
// the indexer term is an upper bound, added for every owned layer that has an indexer projection). These are the
// constants core_hot_budget_gib() uses, but it SUMS prefill and decode on top of the dense weights as a deliberately
// generous reserve for sizing optional hot sets; as a requirement that sum is too strict: on a 2080 Ti (10.24 GiB free,
// dense 6.56 GiB) the auto hot budget is 0 and the engine still runs, with 3.385 GiB free after the graph build.
// Second GPU: glm_gpu1_hot_gib()'s reserve (1 GiB assist ring and allocator floor, plus 2.75 GiB when a chunk reaches its
// hot branch in prefill).
std::vector<Glm5NextDeviceNeed> glm5next_decode_memory_needs(const StreamingEngine &e) {
  using namespace glm5next_graph;
  std::vector<Glm5NextDeviceNeed> out;
  const auto &c = e.model_file.architecture_config;
  const int core = e.gpu_device_id >= 0 ? e.gpu_device_id : 0;
  const long set_chunk = zeromoe::graphsettings::active_settings().tun.prefill_chunk.value;
  const int chunk = set_chunk > 0 ? (int)set_chunk : glm5next_default_prefill_chunk();
  const int64_t cap = e.max_t > 0 ? (((int64_t)e.max_t + 255) & ~(int64_t)255) : 0;
  const bool indexer = c.glm5next_indexer_key_length > 0 && c.glm5next_indexer_kpool > 1 && cap > 0 &&
                       cap % c.glm5next_indexer_kpool == 0;
  size_t kv = 0, owned = 0;
  for (int l = 0; l < c.n_layers; ++l) {
    if (e.cluster_layer_outside_range(l))
      continue;
    ++owned;
    kv += (size_t)cap * (size_t)(c.kv_lora + c.qk_rope) * sizeof(uint16_t);
    if (indexer && model_tensor(e, "blk." + std::to_string(l) + ".indexer.proj.weight"))
      kv += (size_t)(2 * c.glm5next_indexer_key_length) * (size_t)cap * sizeof(float) +
            (size_t)c.glm5next_indexer_key_length * (size_t)(cap / c.glm5next_indexer_kpool) * sizeof(float);
  }
  const size_t dense = core_dense_bytes(e);
  const size_t prefill_graph = (size_t)((1.75 + 0.85 * chunk / 1024.0) * kGiB);
  const size_t decode_graph = kv + (size_t)(1.5 * kGiB);
  Glm5NextDeviceNeed core_need;
  core_need.device = core;
  core_need.required = dense + std::max(prefill_graph, decode_graph);
  core_need.available = device_free_bytes(core);
  char what[256];
  std::snprintf(what, sizeof what, "dense weights %.2f GiB + the larger of the %d-token prefill graph %.2f GiB and the decode graph %.2f GiB (KV/indexer state %.2f GiB for %zu layers at capacity %lld, plus 1.5 GiB workspace)",
                dense / kGiB, chunk, prefill_graph / kGiB, decode_graph / kGiB, kv / kGiB, owned, (long long)cap);
  core_need.what = what;
  out.push_back(core_need);
  int count = 0;
  if (cudaGetDeviceCount(&count) == cudaSuccess && count > 1 && glm_gpu1_hot_requested()) {
    Glm5NextDeviceNeed second;
    second.device = second_gpu_device(core);
    second.required = (size_t)((1.0 + (chunk >= 64 ? 2.75 : 0.0)) * kGiB);
    second.available = device_free_bytes(second.device);
    second.what = chunk >= 64 ? "assist ring and allocator floor 1 GiB + 2.75 GiB prefill workspace"
                              : "assist ring and allocator floor 1 GiB";
    out.push_back(second);
  }
  return out;
}

#endif // ZEROMOE_USE_GGML_CUDA
