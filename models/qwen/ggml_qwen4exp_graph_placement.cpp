// Qwen4Exp full graph: VRAM split between experts and dense state,
// expert-source sizing, and whole-layer placement.
//
// Split out of the former single-file ggml_qwen4exp_graph.cpp; shared
// declarations live in ggml_qwen4exp_graph_internal.hpp.

#include "ggml_qwen4exp_graph_internal.hpp"
#include "remote_expert_lane.hpp"
#include "graph_health.hpp"
#include <fstream>
#include <sstream>

#include <map>
#include <numeric>

#if defined(ZEROMOE_USE_GGML_CUDA)

using namespace qwen4exp_graph;

namespace qwen4exp_graph {

namespace {

constexpr size_t kGiB = 1024ull * 1024ull * 1024ull;

size_t sat_add(size_t a, size_t b) {
  return b > SIZE_MAX - a ? SIZE_MAX : a + b;
}

// Device budget for the decode hot set. The decode graph allocates its F32
// state arena and scheduler workspace after this point; the dense arena is
// either already committed (the retained prefill graph owns it) or must be
// reserved here. `decode_batch` is the wider of the decode window and a
// 1+3 MTP verify window, so a larger batch reduces the expert budget.
struct DecodeHotBudget {
  size_t available_bytes = 0;
  size_t dense_bytes = 0;
  size_t state_bytes = 0;
  size_t workspace_bytes = 0;
  size_t reserve_bytes = 0;
  size_t expert_bytes = 0;
  int decode_batch = 1;
};

bool decode_hot_budget(const StreamingEngine &engine, int kv_capacity,
                       bool dense_committed, DecodeHotBudget &out) {
  out = {};
  out.state_bytes =
      qwen4exp_full_graph_decode_state_bytes(engine, kv_capacity);
  if (out.state_bytes == 0)
    return false;
  if (!dense_committed) {
    const size_t dense = qwen35moe_full_graph_dense_weight_bytes(engine);
    if (dense == 0)
      return false;
    out.dense_bytes = sat_add(dense, sat_add(dense / 100, 1ull << 20));
  }
  const int window = std::clamp(engine.qwen4exp_decode_window, 1, 8);
  // The widest decode graph the engine builds is a 1+3 MTP verify window.
  const int batch = std::max(window, engine.mtp_enabled ? 4 : 1);
  out.decode_batch = batch;
  constexpr size_t kBaseWorkspace = 256ull << 20;
  constexpr size_t kPerTokenWorkspace = 64ull << 20;
  out.workspace_bytes = kBaseWorkspace + static_cast<size_t>(batch) *
                                             kPerTokenWorkspace;
  // Narrower MTP verify graphs (the sampled mtp_gate, and a draft length chosen per step) are built
  // beside the primary window: they share its state and arenas but each owns a scheduler workspace
  // (measured S=2 0.12 GiB, S=3 0.23 GiB on Qwen 3.8 Flash). Without this the draft no longer fits
  // after them.
  if (engine.mtp_enabled && engine.mtp_graph_native &&
      (engine.mtp_gate > 0.0 || engine.mtp_draft_dynamic)) {
    constexpr size_t kSiblingPerToken = 96ull << 20;
    for (int w = 2; w <= std::min(engine.mtp_draft_tokens, 7); ++w)
      out.workspace_bytes = sat_add(out.workspace_bytes, static_cast<size_t>(w) * kSiblingPerToken);
  }
  constexpr size_t kConstruction = 1ull << 30;
  // Match the planner's construction reserve (1 GiB + 256 MiB). The live
  // admission used an extra 256 MiB, which only trimmed more hot experts.
  constexpr size_t kSafety = 256ull << 20;
  out.reserve_bytes = kConstruction + kSafety;
  // Graph-native MTP builds its draft head after the trunk decode graph. Its
  // weights, KV and workspace are a hard 3 GiB budget, so the expert set must
  // leave that much free or the draft build fails after prefill.
  out.reserve_bytes = sat_add(out.reserve_bytes, qwen4exp_mtp_reserve_bytes(engine));
  out.reserve_bytes = out.reserve_bytes > qwen4exp_decode_reserve_trim_bytes() ? out.reserve_bytes - qwen4exp_decode_reserve_trim_bytes() : 0;
  // The decode arenas stay allocated while the next request prefills, so the prefill graph's workspace (a near-constant
  // ~1.7 GiB for short chunks with op offload) has to fit beside them. MTP's draft reserve happened to cover it; plain
  // decode reserved 1.25 GiB, so the hot set filled the card and every prefill evicted soft-tier experts (re-uploaded at
  // the next decode: 17 tok/s requests) until one ran out of memory.
  {
    const bool op_offload = qwen4exp_prefill_op_offload_enabled() && engine.qwen4exp_gpu_stage_layers.empty() &&
                            !engine.qwen4exp_cpu_offload;
    constexpr int kTypicalPrefillChunk = 64;
    // Plus what the plan does not itemize (CUDA/cuBLAS context, retained prefill buffers): measured ~0.35 GiB short with
    // the bare estimate (1.40 GiB free against 1.71 needed, Qwen 3.8 Flash, RTX 3090).
    constexpr size_t kUnplanned = 512ull << 20;
    out.reserve_bytes = std::max(out.reserve_bytes,
                                 estimate_prefill_workspace_bytes(kTypicalPrefillChunk, op_offload) + kUnplanned);
  }

  int active_device = -1;
  if (cudaGetDevice(&active_device) != cudaSuccess)
    active_device = -1;
  size_t min_free_bytes = SIZE_MAX;
  int checked_devices = 0;
  if (engine.gpu) {
    for (const auto &device : engine.gpu->topology.devices) {
      if (device.role == GpuRole::Unused)
        continue;
      if (cudaSetDevice(device.id) != cudaSuccess) {
        if (active_device >= 0)
          cudaSetDevice(active_device);
        return false;
      }
      size_t free_bytes = 0, total_bytes = 0;
      const cudaError_t status = cudaMemGetInfo(&free_bytes, &total_bytes);
      (void)total_bytes;
      if (status != cudaSuccess || free_bytes == 0) {
        if (active_device >= 0)
          cudaSetDevice(active_device);
        return false;
      }
      min_free_bytes = std::min(min_free_bytes, free_bytes);
      ++checked_devices;
    }
  }
  if (active_device >= 0)
    cudaSetDevice(active_device);
  if (checked_devices == 0 || min_free_bytes == SIZE_MAX)
    return false;

  out.available_bytes = min_free_bytes;
  const size_t fixed = sat_add(
      sat_add(out.dense_bytes, out.state_bytes),
      sat_add(out.workspace_bytes, out.reserve_bytes));
  out.expert_bytes =
      min_free_bytes > fixed ? min_free_bytes - fixed : 0;
  return true;
}

size_t selected_hot_bytes(const StreamingEngine &engine,
                          const option_b_global::Result &sel) {
  size_t bytes = 0;
  for (const auto &[layer, ids] : sel.hot) {
    const size_t slab = engine.compute_expert_slab_bytes(layer);
    if (slab == 0 || ids.empty())
      continue;
    if (ids.size() > (SIZE_MAX - bytes) / slab)
      return SIZE_MAX;
    bytes += slab * ids.size();
  }
  return bytes;
}

// Evict the lowest count-per-byte tail until the decode selection fits
// `budget`. Mirrors the prefill phase's admission rule (routing count per
// byte, ties by layer/expert id) so a live graph never over-commits VRAM.
size_t admit_decode_hotset(
    option_b_global::Result &sel,
    const std::vector<StreamingEngine::UsageEntry> &entries,
    const std::vector<int> &live_layers, const StreamingEngine &engine,
    size_t budget, size_t *evicted_out) {
  const int n_experts =
      engine.model_file.architecture_config.n_experts;
  std::map<std::pair<int, int>, uint64_t> counts;
  for (const auto &entry : entries) {
    if (entry.expert < 0 || entry.expert >= n_experts ||
        std::find(live_layers.begin(), live_layers.end(), entry.layer) ==
            live_layers.end())
      continue;
    auto &count = counts[{entry.layer, entry.expert}];
    count = entry.count > UINT64_MAX - count ? UINT64_MAX
                                             : count + entry.count;
  }
  size_t selected_bytes = selected_hot_bytes(engine, sel);
  size_t evicted = 0;
  while (selected_bytes > budget && sel.total_hot > 0) {
    auto victim = sel.hot.end();
    size_t victim_slab = 0;
    uint64_t victim_count = 0;
    for (auto it = sel.hot.begin(); it != sel.hot.end(); ++it) {
      if (it->second.empty())
        continue;
      const size_t slab = engine.compute_expert_slab_bytes(it->first);
      if (slab == 0)
        continue;
      const uint64_t count = counts[{it->first, it->second.back()}];
      const std::pair<int, int> current_key{it->first, it->second.back()};
      const std::pair<int, int> victim_key =
          victim == sel.hot.end()
              ? std::pair<int, int>{-1, -1}
              : std::pair<int, int>{victim->first, victim->second.back()};
      if (victim == sel.hot.end() ||
          static_cast<long double>(count) / slab <
              static_cast<long double>(victim_count) / victim_slab ||
          (static_cast<long double>(count) / slab ==
               static_cast<long double>(victim_count) / victim_slab &&
           current_key > victim_key)) {
        victim = it;
        victim_slab = slab;
        victim_count = count;
      }
    }
    if (victim == sel.hot.end())
      break;
    victim->second.pop_back();
    selected_bytes -= std::min(selected_bytes, victim_slab);
    --sel.total_hot;
    ++evicted;
    if (victim->second.empty())
      sel.hot.erase(victim);
  }
  if (evicted_out)
    *evicted_out = evicted;
  return selected_bytes;
}

} // namespace

// Clamp (or auto-size, when the setting is negative) the global Option-B top-K
// so the decode hot set fits beside the dense arena, F32 KV/GDN/PLE state, the
// decode scheduler workspace and the construction reserve. Both the startup
// memory plan and every later decode graph read the clamped value, so they
// select the same expert set.
void fit_global_hot_set(StreamingEngine &engine) {
  const int configured = engine.qwen4exp_option_b_global_top_k;
  const bool auto_k = engine.qwen4exp_option_b_global_top_k_auto;
  if (configured == 0 && !auto_k)
    return;
  const auto &c = engine.model_file.architecture_config;
  if (c.n_layers <= 0 || c.n_experts <= 0 ||
      engine.qwen4exp_option_b_top_n <= 0)
    return;

  std::vector<int> configured_layers;
  if (engine.qwen4exp_option_b_config_layer >= 0) {
    configured_layers.push_back(engine.qwen4exp_option_b_config_layer);
  } else if (!engine.qwen4exp_option_b_config_layers.empty()) {
    configured_layers = engine.qwen4exp_option_b_config_layers;
  } else if (engine.qwen4exp_option_b_concentrated_only) {
    for (int layer = 0; layer < c.n_layers; ++layer)
      configured_layers.push_back(layer);
  }
  const int device_layers = std::clamp(
      qwen4exp_full_graph_device_expert_layers(), 0, c.n_layers);
  const bool trailing = qwen4exp_full_graph_device_expert_trailing();
  const int first_device = trailing ? c.n_layers - device_layers : 0;
  std::vector<int> live_layers;
  for (int layer : configured_layers) {
    if (layer < 0 || layer >= c.n_layers || is_cpu_affinity_layer(layer))
      continue;
    if (device_layers > 0 && layer >= first_device &&
        layer < first_device + device_layers)
      continue;
    live_layers.push_back(layer);
  }
  if (live_layers.empty())
    return;

  const std::string usage_path = engine.qwen4exp_graph_pin_file.empty()
                                     ? std::string(".zeromoe_usage")
                                     : engine.qwen4exp_graph_pin_file;
  auto [entries, max_count] = StreamingEngine::load_usage(usage_path);
  (void)max_count;
  if (entries.empty()) {
    LOG_WARN("[OPTION-B] auto K: no usage data at %s; keeping requested K=%d\n",
             usage_path.c_str(), configured);
    return;
  }

  DecodeHotBudget budget;
  if (!decode_hot_budget(engine, engine.max_t, /*dense_committed=*/false,
                         budget)) {
    LOG_WARN("[OPTION-B] auto K: CUDA could not price the decode hot-set "
             "budget; keeping requested K=%d\n", configured);
    return;
  }

  const int possible = static_cast<int>(live_layers.size()) * c.n_experts;
  const int upper = configured > 0 ? std::min(configured, possible) : possible;
  auto bytes_at = [&](int k) {
    const auto sel = option_b_global::select(
        entries, live_layers, c.n_layers, c.n_experts, k,
        engine.qwen4exp_option_b_global_floor_per_layer,
        engine.qwen4exp_option_b_top_n);
    return selected_hot_bytes(engine, sel);
  };

  int effective = 0;
  if (budget.expert_bytes > 0 && bytes_at(upper) <= budget.expert_bytes) {
    effective = upper;
  } else if (budget.expert_bytes > 0) {
    int lo = 1, hi = upper;
    while (lo <= hi) {
      const int mid = lo + (hi - lo) / 2;
      if (bytes_at(mid) <= budget.expert_bytes) {
        effective = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    effective = std::max(1, effective);
  } else {
    effective = 1; // still global mode; the memory plan will fail closed
  }

  // Everything fits: use whole layers. A hot set of the same size is slower: every layer keeps its
  // CPU step even without cold experts, and a prompt cannot use the set (Qwen4-35B UD-IQ4_NL, RTX
  // 3090: 112 tok/s against 129, perf-baselines.md).
  if (device_layers == 0 && c.n_layers <= 48 && effective == c.n_layers * c.n_experts &&
      engine.qwen4exp_gpu_stage_layers.empty()) {
    keep_all_expert_layers_on_device(c.n_layers);
    LOG_INFO("[PLAN] all %d expert layers fit in VRAM: the GPU computes every expert\n",
             c.n_layers);
    return;
  }

  engine.qwen4exp_option_b_global_top_k = effective;
  const double kib = 1024.0;
  LOG_INFO("[OPTION-B] auto K: requested=%d effective=%d context=%d "
           "decode_batch=%d available=%.2fGiB dense=%.2f state=%.2f "
           "workspace=%.2f reserve=%.2f expert_budget=%.2f selected=%.2f\n",
           configured, effective, engine.max_t, budget.decode_batch,
           static_cast<double>(budget.available_bytes) / (kib * kib * kib),
           static_cast<double>(budget.dense_bytes) / (kib * kib * kib),
           static_cast<double>(budget.state_bytes) / (kib * kib * kib),
           static_cast<double>(budget.workspace_bytes) / (kib * kib * kib),
           static_cast<double>(budget.reserve_bytes) / (kib * kib * kib),
           static_cast<double>(budget.expert_bytes) / (kib * kib * kib),
           static_cast<double>(bytes_at(effective)) / (kib * kib * kib));
  if (configured > 0 && effective < configured)
    LOG_WARN("[OPTION-B] global top-K reduced %d -> %d for the current "
             "context/batch/hardware; set a smaller K explicitly to silence "
             "this\n", configured, effective);
}

// Per-expert VRAM split planner (qwen4exp_graph_expert_vram_budget_gb).
// Generalizes cpu_affinity_layers/device_expert_layers' whole-layer choice:
// instead of an all-or-nothing residency decision per layer, spend a fixed
// VRAM budget on the globally hottest routed experts (by real usage, same
// ranking data pin_topk_per_layer/global_topn already consult), across any
// layer NOT already claimed by cpu_affinity_layers or device_expert_layers/
// device_expert_partial_gate_up -- those two mechanisms are checked FIRST
// and always win, so this planner never double-places a layer they already
// resolved. Must run before init_device_expert_arena() so the arena can
// size itself for the resulting split_gpu_expert_ids. Option B's batched
// prefill path uses the prefill profile and a workspace-aware hotset cap;
// staging and GPU-1 assignment remain decode-only.
void plan_expert_vram_split(FullGraph &g) {
  g.split_gpu_expert_ids.clear();
  g.split_gpu1_expert_ids.clear();
  if (g.engine && g.engine->family_ops.family == ModelFamily::Qwen &&
      g.engine->cuda_moe_full_graph_decode_required &&
      g.engine->qwen4exp_graph_expert_vram_budget_gb <= 0.0)
    return; // Qwen's layer planner owns placement unless usage hotset is opted in.
  // The usage-ranked byte-budget hotset (below) is planned for BOTH phases:
  // prefill ranks its own histogram, decode ranks its own, and the two share
  // one VRAM window. That is what lets prefill keep a resident MoE instead of
  // running every expert on CPU from DDR. Option B's staging proof stays
  // decode-only (its branch keeps the S==1 gate).
  //
  // Option B is a deterministic usage-driven plan: a static hot set per
  // selected layer, with complementary experts left in the fixed-stride DDR
  // arena.  In concentrated-only mode the selected layers were chosen from
  // the usage histogram by the startup preload pass.  The graph repeats the
  // eligibility checks here because this is the final owner of the CUDA
  // arena layout and must never split a layer already covered by the complete
  // baseline GPU block.
  const int option_layer = g.engine->qwen4exp_option_b_layer;
  const int option_top_n = g.engine->qwen4exp_option_b_top_n;
  const bool option_b_auto =
      g.engine->qwen4exp_option_b_concentrated_only && option_layer < 0;
  const bool option_b_configured =
      option_top_n > 0 &&
      (option_layer >= 0 || option_b_auto ||
       !g.engine->qwen4exp_option_b_layers.empty());
  constexpr int kOptionBPrefillMinTokens = 128;
  const bool option_b_prefill_phase =
      !g.decode_mode && g.S >= kOptionBPrefillMinTokens &&
      option_b_configured &&
      g.engine->qwen4exp_option_b_global_top_k > 0 &&
      !g.engine->qwen4exp_prefill_graph_pin_file.empty();
  // Prefill op-offload already copies the routed expert planes the batch uses
  // to the device through the scheduler's weight copy. A pinned prefill hot
  // arena then duplicates that H2D traffic and takes VRAM from the graph:
  // measured 91.4 -> 79.3 GiB H2D and 1,081.8 -> 1,205.5 tok/s at 15.6K when
  // the hot set was disabled. Skip it whenever op-offload is the expert path.
  const bool prefill_op_offload = qwen4exp_prefill_op_offload_for(*g.engine, g.S) &&
                                  g.engine->qwen4exp_gpu_stage_layers.empty() &&
                                  !g.engine->qwen4exp_cpu_offload;
  if (option_b_prefill_phase && prefill_op_offload) {
    LOG_INFO("[OPTION-B] prefill hot set skipped: op-offload already copies "
             "the routed experts to the device\n");
    return;
  }
  if (option_b_configured) {
    // Batched Option B prefill currently uses the global pool selector only.
    // Its per-layer staging proof and optional second-GPU placement remain
    // single-token/decode strategies.
    const bool global_mode = g.engine->qwen4exp_option_b_global_top_k > 0;
    if (g.S != 1 && !g.decode_mode &&
        (!global_mode || !option_b_prefill_phase))
      return;
    const auto &c = g.engine->model_file.architecture_config;

    const std::string &phase_pin =
        option_b_prefill_phase ? g.engine->qwen4exp_prefill_graph_pin_file
                               : g.engine->qwen4exp_graph_pin_file;
    const std::string path = phase_pin.empty()
                                 ? (g.engine->qwen4exp_graph_pin_file.empty()
                                        ? std::string(".zeromoe_usage")
                                        : g.engine->qwen4exp_graph_pin_file)
                                 : phase_pin;
    auto [entries, maxc] = StreamingEngine::load_usage(path);
    (void)maxc;
    if (entries.empty()) {
      LOG_WARN("[OPTION-B] no usage data at %s; Layer %d remains CPU/DDR\n",
               path.c_str(), option_layer);
      return;
    }

    std::vector<int> option_layers = g.engine->qwen4exp_option_b_layers;
    if (option_layer >= 0)
      option_layers = {option_layer};
    else if (option_layers.empty() && option_b_auto) {
      option_layers.reserve(static_cast<size_t>(c.n_layers));
      for (int layer = 0; layer < c.n_layers; ++layer)
        option_layers.push_back(layer);
    }

    // Global pool mode: one ranking over every eligible layer's experts (the
    // startup pass in main.cpp runs the same helper, so the layer list and the
    // hot sets agree). Per-layer top_n, right-sizing and the coverage gate do
    // not apply; top_n is only a per-layer ceiling.
    option_b_global::Result global_sel;
    if (global_mode) {
      std::vector<int> live_layers;
      for (int layer : option_layers) {
        if (layer < 0 || layer >= c.n_layers || c.n_experts <= 0)
          continue;
        if (is_cpu_affinity_layer(layer) || device_expert_block_covers(g, layer) ||
            gpu1_layer_block_covers(g, layer))
          continue;  // a whole-layer GPU 1 block takes all of its experts there
        live_layers.push_back(layer);
      }

      const int global_top_k = g.engine->qwen4exp_option_b_global_top_k;
      global_sel = option_b_global::select(
          entries, live_layers, c.n_layers, c.n_experts,
          global_top_k,
          g.engine->qwen4exp_option_b_global_floor_per_layer, option_top_n);
      if (option_b_prefill_phase) {
        // The global selector ranks by traffic count. Convert its selected
        // set into a byte-admitted set by evicting the lowest count-per-byte
        // tail first; within each layer the selector already stores experts
        // in descending count order, so each iteration considers one tail
        // candidate per layer.
        constexpr size_t kGiB = 1024ull * 1024ull * 1024ull;
        size_t free_bytes = 0, total_bytes = 0;
        int previous_device = -1;
        cudaGetDevice(&previous_device);
        cudaSetDevice(g.device);
        const cudaError_t mem = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (previous_device >= 0)
          cudaSetDevice(previous_device);
        size_t replaceable_prefill_arena = 0;
        if (g_graph_prefill_arena_owner &&
            g_graph_prefill_arena_owner->engine == g.engine &&
            g_graph_prefill_arena_owner->device == g.device &&
            !g_graph_prefill_arena_owner->expert_source_graph &&
            g_graph_prefill_arena_owner->expert.buffer) {
          // qwen4exp_full_graph_prepare() reuses this buffer only when the
          // selected IDs match exactly. Otherwise it destroys this owner
          // before allocating the newly selected prefill set, so its bytes
          // are reclaimable for admission planning.
          replaceable_prefill_arena =
              g_graph_prefill_arena_owner->expert.capacity;
          if (mem == cudaSuccess &&
              free_bytes <= SIZE_MAX - replaceable_prefill_arena)
            free_bytes += replaceable_prefill_arena;
        }
        size_t fixed_reserve = 5ull * kGiB;
        // Probe outputs are explicit graph roots and increase the allocator
        // footprint. Keep their measured headroom out of the expert budget
        // so a diagnostic parity run does not admit a set the graph cannot
        // reserve.
        constexpr size_t kProbeDumpReserve = 1536ull * 1024ull * 1024ull;
        constexpr size_t kProbeDumpPerTokenReserve = 7ull * 1024ull * 1024ull;
        const bool probe_dump_active =
            zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP") != nullptr;
        if (probe_dump_active)
          fixed_reserve += kProbeDumpReserve;
        const bool prefill_op_offload = qwen4exp_prefill_op_offload_for(*g.engine, g.S) &&
                                        g.engine->qwen4exp_gpu_stage_layers.empty() &&
                                        !g.engine->qwen4exp_cpu_offload;
        size_t workspace =
            estimate_prefill_workspace_bytes(g.S, prefill_op_offload);
        if (probe_dump_active &&
            static_cast<size_t>(g.S) <=
                (SIZE_MAX - workspace) / kProbeDumpPerTokenReserve)
          workspace += static_cast<size_t>(g.S) *
                       kProbeDumpPerTokenReserve;
        else if (probe_dump_active)
          workspace = SIZE_MAX;
        const size_t reserved =
            workspace > SIZE_MAX - fixed_reserve
                ? SIZE_MAX
                : workspace + fixed_reserve;
        const size_t expert_budget =
            mem == cudaSuccess && free_bytes > reserved
                ? free_bytes - reserved
                : 0;
        std::map<std::pair<int, int>, uint64_t> counts;
        uint64_t total_count = 0;
        for (const auto &entry : entries) {
          if (std::find(live_layers.begin(), live_layers.end(), entry.layer) ==
                  live_layers.end() ||
              entry.expert < 0 || entry.expert >= c.n_experts)
            continue;
          auto &count = counts[{entry.layer, entry.expert}];
          count = entry.count > UINT64_MAX - count ? UINT64_MAX
                                                   : count + entry.count;
          total_count = entry.count > UINT64_MAX - total_count
                            ? UINT64_MAX
                            : total_count + entry.count;
        }
        size_t selected_bytes = 0;
        uint64_t covered_count = 0;
        for (const auto &[layer, ids] : global_sel.hot) {
          const size_t slab = g.engine->compute_expert_slab_bytes(layer);
          for (int expert : ids) {
            if (slab == 0 || selected_bytes > SIZE_MAX - slab) {
              selected_bytes = SIZE_MAX;
              continue;
            }
            selected_bytes += slab;
            const uint64_t count = counts[{layer, expert}];
            covered_count = count > UINT64_MAX - covered_count
                                ? UINT64_MAX
                                : covered_count + count;
          }
        }
        size_t evicted = 0;
        while (selected_bytes > expert_budget && global_sel.total_hot > 0) {
          auto victim = global_sel.hot.end();
          size_t victim_slab = 0;
          uint64_t victim_count = 0;
          for (auto it = global_sel.hot.begin(); it != global_sel.hot.end();
               ++it) {
            if (it->second.empty())
              continue;
            const size_t slab =
                g.engine->compute_expert_slab_bytes(it->first);
            const int expert = it->second.back();
            const uint64_t count = counts[{it->first, expert}];
            if (slab == 0)
              continue;
            const std::pair<int, int> current_key{it->first, expert};
            const std::pair<int, int> victim_key =
                victim == global_sel.hot.end()
                    ? std::pair<int, int>{-1, -1}
                    : std::pair<int, int>{victim->first,
                                          victim->second.back()};
            if (victim == global_sel.hot.end() ||
                static_cast<long double>(count) / slab <
                    static_cast<long double>(victim_count) / victim_slab ||
                (static_cast<long double>(count) / slab ==
                     static_cast<long double>(victim_count) / victim_slab &&
                 current_key > victim_key)) {
              victim = it;
              victim_slab = slab;
              victim_count = count;
            }
          }
          if (victim == global_sel.hot.end())
            break;
          covered_count -= std::min(covered_count, victim_count);
          victim->second.pop_back();
          selected_bytes -= std::min(selected_bytes, victim_slab);
          --global_sel.total_hot;
          ++evicted;
          if (victim->second.empty())
            global_sel.hot.erase(victim);
        }
        global_sel.pool_coverage =
            total_count == 0
                ? 0.0
                : static_cast<double>(covered_count) /
                      static_cast<double>(total_count);
        LOG_INFO("[OPTION-B] phase=prefill hotset admission: selected=%zu "
                 "evicted=%zu resident=%.2f GiB budget=%.2f GiB workspace="
                 "%.2f GiB fixed-reserve=%.2f GiB replaceable-prefill-arena="
                 "%.2f GiB source=%s\n",
                 global_sel.total_hot, evicted,
                 static_cast<double>(selected_bytes) / kGiB,
                 static_cast<double>(expert_budget) / kGiB,
                 static_cast<double>(workspace) / kGiB,
                 static_cast<double>(fixed_reserve) / kGiB,
                 static_cast<double>(replaceable_prefill_arena) / kGiB,
                 path.c_str());
        if (global_sel.total_hot == 0) {
          LOG_INFO("[OPTION-B] phase=prefill: no expert hotset fits alongside "
                   "the workspace reserve; using CPU/DDR experts\n");
                    return;
        }
      }
      if (g.decode_mode) {
        // Whole layers (graph_gpu1_whole_layers) are carried by GPU 1: GPU 0 keeps only its hottest expert there (so the layer stays
        // in the split machinery) and the budget that freed is re-spent on the other layers.
        std::vector<char> whole_layer(static_cast<size_t>(c.n_layers), 0);
        std::istringstream wl(zeromoe::graphsettings::active_settings().tun.gpu1_whole_layers.value);
        std::string wtok;
        while (std::getline(wl, wtok, ',')) {
          const int l = std::atoi(wtok.c_str());
          if (!wtok.empty() && l >= 0 && l < c.n_layers) whole_layer[static_cast<size_t>(l)] = 1;
        }
        std::vector<int> live_rest;
        size_t freed = 0, n_whole = 0;
        for (int layer : live_layers) {
          if (whole_layer[static_cast<size_t>(layer)] && global_sel.hot.count(layer) && !global_sel.hot[layer].empty()) {
            freed += global_sel.hot[layer].size() - 1;
            ++n_whole;
          } else {
            live_rest.push_back(layer);
          }
        }
        if (n_whole > 0 && !live_rest.empty()) {
          option_b_global::Result first = std::move(global_sel);
          global_sel = option_b_global::select(
              entries, live_rest, c.n_layers, c.n_experts,
              global_top_k - static_cast<int>(n_whole),  // total stays K: whole layers keep 1 slot each
              g.engine->qwen4exp_option_b_global_floor_per_layer, option_top_n);
          for (int layer : live_layers) {
            if (!whole_layer[static_cast<size_t>(layer)] || !first.hot.count(layer) || first.hot[layer].empty()) continue;
            global_sel.hot[layer] = {first.hot[layer].front()};
            ++global_sel.total_hot;
          }
          LOG_INFO("[OPTION-B] %zu whole layer(s) moved to GPU 1; %zu GPU 0 slot(s) re-spent on the other layers\n", n_whole, freed);
        }
      }
      if (g.decode_mode && !g.expert_source_graph) {
        // The bootstrap decode graph allocates a fresh split arena. Admit it
        // against live free VRAM so a lower free figure than the startup plan
        // saw trims the tail instead of failing the whole graph build.
        DecodeHotBudget budget;
        if (decode_hot_budget(*g.engine, g.kv_capacity,
                              g.dense_source_graph != nullptr, budget)) {
          const size_t requested_bytes =
              selected_hot_bytes(*g.engine, global_sel);
          if (requested_bytes > budget.expert_bytes) {
            size_t evicted = 0;
            const size_t resident = admit_decode_hotset(
                global_sel, entries, live_layers, *g.engine,
                budget.expert_bytes, &evicted);
            LOG_INFO("[OPTION-B] decode hotset admission: selected=%zu "
                     "evicted=%zu resident=%.2f GiB budget=%.2f GiB "
                     "available=%.2f GiB dense=%.2f state=%.2f\n",
                     global_sel.total_hot + evicted, evicted,
                     static_cast<double>(resident) / kGiB,
                     static_cast<double>(budget.expert_bytes) / kGiB,
                     static_cast<double>(budget.available_bytes) / kGiB,
                     static_cast<double>(budget.dense_bytes) / kGiB,
                     static_cast<double>(budget.state_bytes) / kGiB);
          } else if (global_mode && budget.expert_bytes > requested_bytes &&
                     g.engine->qwen4exp_option_b_global_top_k > 0 &&
                     !zeromoe::graphcfg::env(
                         "ZEROMOE_QWEN4EXP_HOTSET_GROW_OFF")) {
            // The startup plan sizes the state from the configured context; the
            // live decode graph may use a much smaller prompt+headroom KV
            // capacity (64K context, 15.6K prompt: 3.11 -> 0.87 GiB). Spend the
            // freed VRAM on more hot experts instead of leaving it idle.
            const int base_k = g.engine->qwen4exp_option_b_global_top_k;
            int grown_k = base_k;
            option_b_global::Result grown = global_sel;
            for (;;) {
              const int next_k = grown_k + 256;
              auto candidate = option_b_global::select(
                  entries, live_layers, c.n_layers, c.n_experts, next_k,
                  g.engine->qwen4exp_option_b_global_floor_per_layer,
                  option_top_n);
              if (candidate.total_hot <= grown.total_hot)
                break;
              if (selected_hot_bytes(*g.engine, candidate) >
                  budget.expert_bytes)
                break;
              grown = std::move(candidate);
              grown_k = next_k;
            }
            if (grown_k > base_k) {
              global_sel = std::move(grown);
              LOG_INFO("[OPTION-B] decode hotset grown: %d -> %d experts "
                       "resident=%.2f GiB budget=%.2f GiB available=%.2f GiB "
                       "state=%.2f GiB\n",
                       base_k, grown_k,
                       static_cast<double>(
                           selected_hot_bytes(*g.engine, global_sel)) / kGiB,
                       static_cast<double>(budget.expert_bytes) / kGiB,
                       static_cast<double>(budget.available_bytes) / kGiB,
                       static_cast<double>(budget.state_bytes) / kGiB);
            }
          }
        }
      }
      LOG_INFO("[OPTION-B] global pool: top-%d over %zu layer(s) -> %zu "
               "expert(s) in %zu layer(s), pooled coverage=%.2f%% phase=%s "
               "source=%s\n",
               global_top_k, live_layers.size(),
               global_sel.total_hot, global_sel.hot.size(),
               global_sel.pool_coverage * 100.0,
               option_b_prefill_phase ? "prefill" : "decode", path.c_str());
      if (!option_b_prefill_phase) {
        // One plan line per placement and the checks that would otherwise stay silent (an empty or missing usage file gives an
        // empty hot pool and the run just gets slower).
        LOG_INFO("[PLAN] qwen4exp-graph: hot pool %zu of %zu experts in VRAM (pooled history coverage %.1f%%); usage file %s\n",
                 global_sel.total_hot, live_layers.size() * static_cast<size_t>(c.n_experts), global_sel.pool_coverage * 100.0,
                 path.empty() ? "<none>" : path.c_str());
        zeromoe::graphsettings::report_preflight("qwen4exp-graph", zeromoe::graphsettings::active_family(),
                                                 zeromoe::graph::usage_file_finding(path));
        zeromoe::graphsettings::report_preflight(
            "qwen4exp-graph", zeromoe::graphsettings::active_family(),
            zeromoe::graph::empty_hot_set_finding(global_sel.total_hot, live_layers.size() * static_cast<size_t>(c.n_experts)));
      }
      // Second GPU: the hottest experts NOT already on GPU 0, by the same survey counts, until graph_gpu1_hot_gib is spent in
      // real bytes (each expert costs its own layer's slab). graph_gpu1_min_layer keeps GPU 1's experts in the later layers only,
      // which bounds the number of per-layer cross-card hops (GLM's recipe does the same).
      qwen4exp_bind_second_gpu(g);
      const double gpu1_gib = g.decode_mode
                                  ? zeromoe::graphsettings::active_settings().tun.gpu1_hot_gib.value
                                  : 0.0;
      const int min_layer = static_cast<int>(zeromoe::graphsettings::active_settings().tun.gpu1_min_layer.value);
      if ((g.gpu1 || g.remote_gpu1) && gpu1_gib > 0.0 && !live_layers.empty()) {
        std::vector<char> live(static_cast<size_t>(c.n_layers), 0);
        for (int layer : live_layers)
          live[static_cast<size_t>(layer)] = 1;
        std::unordered_map<int, std::vector<char>> on_gpu0;
        for (const auto &[layer, ids] : global_sel.hot) {
          auto &mask = on_gpu0[layer];
          mask.assign(static_cast<size_t>(c.n_experts), 0);
          for (int e : ids)
            if (e >= 0 && e < c.n_experts)
              mask[static_cast<size_t>(e)] = 1;
        }
        // Whole layers first: every expert GPU 0 does not hold goes to GPU 1, so those layers have no cold experts.
        std::vector<char> whole(static_cast<size_t>(c.n_layers), 0);
        size_t remaining = static_cast<size_t>(gpu1_gib * 1024.0 * 1024.0 * 1024.0), spent = 0, placed = 0;
        {
          std::istringstream ws(zeromoe::graphsettings::active_settings().tun.gpu1_whole_layers.value);
          std::string tok;
          while (std::getline(ws, tok, ',')) {
            if (tok.empty()) continue;
            const int layer = std::atoi(tok.c_str());
            if (layer < 0 || layer >= c.n_layers || !live[static_cast<size_t>(layer)]) continue;
            const auto it = on_gpu0.find(layer);
            if (it == on_gpu0.end()) continue;  // GPU 0 has no set on this layer (stays on the CPU)
            const size_t cost = g.engine->compute_expert_slab_bytes(layer);
            std::vector<int> rest;
            for (int e = 0; e < c.n_experts; ++e)
              if (!it->second[static_cast<size_t>(e)]) rest.push_back(e);
            if (cost == 0 || cost * rest.size() > remaining) continue;
            remaining -= cost * rest.size();
            spent += cost * rest.size();
            placed += rest.size();
            whole[static_cast<size_t>(layer)] = 1;
            g.split_gpu1_expert_ids[layer] = std::move(rest);
          }
        }
        std::vector<size_t> cand;
        for (size_t i = 0; i < entries.size(); ++i) {
          const auto &e = entries[i];
          if (e.layer >= 0 && e.layer < c.n_layers && whole[static_cast<size_t>(e.layer)]) continue;
          if (e.layer < std::max(0, min_layer) || e.layer >= c.n_layers || !live[static_cast<size_t>(e.layer)] ||
              e.expert < 0 || e.expert >= c.n_experts)
            continue;
          const auto it = on_gpu0.find(e.layer);
          if (it == on_gpu0.end() || it->second[static_cast<size_t>(e.expert)])
            continue;  // GPU 0 has no set on this layer (it stays on the CPU), or already holds this expert
          cand.push_back(i);
        }
        std::stable_sort(cand.begin(), cand.end(), [&](size_t a, size_t b) { return entries[a].count > entries[b].count; });
        for (size_t i : cand) {
          const auto &e = entries[i];
          const size_t cost = g.engine->compute_expert_slab_bytes(e.layer);
          if (cost == 0 || cost > remaining)
            continue;
          g.split_gpu1_expert_ids[e.layer].push_back(e.expert);
          remaining -= cost;
          spent += cost;
          ++placed;
        }
        for (auto &[layer, ids] : g.split_gpu1_expert_ids)
          std::sort(ids.begin(), ids.end());
        LOG_INFO("[OPTION-B] GPU 1 pool: %zu expert(s) in %zu layer(s) from layer %d up, %.2f of %.2f GiB spent\n", placed,
                 g.split_gpu1_expert_ids.size(), std::max(0, min_layer), static_cast<double>(spent) / (1024.0 * 1024.0 * 1024.0),
                 gpu1_gib);
        if (g.remote_gpu1 && !qwen4exp_remote::set_file_path().empty()) {
          std::ofstream sf(qwen4exp_remote::set_file_path());
          for (const auto &[layer, ids] : g.split_gpu1_expert_ids) {
            sf << layer << ":";
            for (int e : ids) sf << ' ' << e;
            sf << '\n';
          }
          LOG_INFO("[OPTION-B] remote expert set written to %s\n", qwen4exp_remote::set_file_path().c_str());
        }
      }
    }

    // Per-layer top-k mode (global_top_k == 0): GPU 1 takes the next n1 experts of each selected layer's own ranking, where n1
    // spreads the graph_gpu1_hot_gib budget evenly over the selected layers. (Global mode derives its GPU 1 set above.)
    int gpu1_per_layer = 0;
    if (!global_mode) {
      qwen4exp_bind_second_gpu(g);
      const double gib = zeromoe::graphsettings::active_settings().tun.gpu1_hot_gib.value;
      if (g.gpu1 && gib > 0.0) {
        size_t slab_sum = 0, slab_n = 0;
        for (int layer : option_layers) {
          if (layer < 0 || layer >= c.n_layers || is_cpu_affinity_layer(layer) ||
              device_expert_block_covers(g, layer) || gpu1_layer_block_covers(g, layer))
            continue;
          const size_t s = g.engine->compute_expert_slab_bytes(layer);
          if (s) { slab_sum += s; ++slab_n; }
        }
        if (slab_n)
          gpu1_per_layer = static_cast<int>(gib * 1024.0 * 1024.0 * 1024.0 / static_cast<double>(slab_sum / slab_n) /
                                            static_cast<double>(slab_n));
      }
    }
    int committed_layers = 0;
    for (int layer : option_layers) {
      if (layer < 0 || layer >= c.n_layers || c.n_experts <= 0) {
        LOG_WARN("[OPTION-B] invalid target layer=%d (layers=%d); skipping\n",
                 layer, c.n_layers);
        continue;
      }
      if (is_cpu_affinity_layer(layer) || device_expert_block_covers(g, layer) ||
          gpu1_layer_block_covers(g, layer))
        continue;

      // Usage files normally contain one row per expert, but aggregate rather
      // than trusting that format. Zero-count experts are included so a
      // top-N request really means N out of the model's complete expert
      // domain, not merely N of the experts seen in an earlier run.
      std::vector<uint64_t> counts(static_cast<size_t>(c.n_experts), 0);
      for (const auto &e : entries) {
        if (e.layer == layer && e.expert >= 0 && e.expert < c.n_experts)
          counts[static_cast<size_t>(e.expert)] += e.count;
      }
      uint64_t total_count = 0;
      for (uint64_t count : counts)
        total_count += count;
      if (total_count == 0)
        continue;

      std::vector<int> ranked(static_cast<size_t>(c.n_experts));
      for (int expert = 0; expert < c.n_experts; ++expert)
        ranked[static_cast<size_t>(expert)] = expert;
      std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
        if (counts[static_cast<size_t>(a)] != counts[static_cast<size_t>(b)])
          return counts[static_cast<size_t>(a)] > counts[static_cast<size_t>(b)];
        return a < b;
      });

      int hot_count = std::min(option_top_n, c.n_experts);
      // top_n is a flat per-model ceiling, but layers differ widely in how
      // concentrated their real routing is -- a layer that already clears
      // min_coverage well before top_n is still charged the full top_n VRAM
      // cost below. When opted in, shrink hot_count to the smallest prefix
      // of THIS layer's own ranking that reaches min_coverage, so VRAM scales
      // with actual per-layer concentration instead of a one-size-fits-all
      // count. Off by default: existing configs keep their exact, previously
      // measured per-layer VRAM cost.
      if (g.engine->qwen4exp_option_b_right_size_top_n && total_count > 0) {
        const double target = g.engine->qwen4exp_option_b_min_coverage;
        uint64_t cum = 0;
        for (int k = 0; k < hot_count; ++k) {
          cum += counts[static_cast<size_t>(ranked[static_cast<size_t>(k)])];
          if (static_cast<double>(cum) / static_cast<double>(total_count) >=
              target) {
            hot_count = k + 1;
            break;
          }
        }
      }
      std::vector<int> hot_ids(ranked.begin(), ranked.begin() + hot_count);
      if (global_mode) {
        const auto it = global_sel.hot.find(layer);
        if (it == global_sel.hot.end()) {
          LOG_INFO("[OPTION-B] Layer %d remains CPU/DDR: no expert of this "
                   "layer made the global top-%d\n",
                   layer, g.engine->qwen4exp_option_b_global_top_k);
          continue;
        }
        hot_ids = it->second;
        hot_count = static_cast<int>(hot_ids.size());
      }
      if (!global_mode && gpu1_per_layer > 0 && !g.engine->qwen4exp_option_b_fill_vram) {
        const int lo = hot_count;
        const int hi = std::min(c.n_experts, hot_count + gpu1_per_layer);
        if (hi > lo) {
          std::vector<int> second(ranked.begin() + lo, ranked.begin() + hi);
          std::sort(second.begin(), second.end());
          g.split_gpu1_expert_ids[layer] = std::move(second);
        }
      }
      uint64_t hot_route_count = 0;
      for (int expert : hot_ids)
        hot_route_count += counts[static_cast<size_t>(expert)];
      if (g.engine->qwen4exp_option_b_fill_vram && !global_mode) {
        // Start with the requested coverage floor, then let the arena
        // planner trim the least-used tail if the remaining VRAM cannot hold
        // every expert from every selected layer.
        hot_ids.insert(hot_ids.end(), ranked.begin() + hot_count,
                       ranked.end());
      }
      const double coverage = static_cast<double>(hot_route_count) /
                              static_cast<double>(total_count);
      if (!global_mode && coverage < g.engine->qwen4exp_option_b_min_coverage) {
        LOG_INFO("[OPTION-B] Layer %d remains CPU/DDR: top-%d coverage=%.2f%% "
                 "is below %.2f%%\n",
                 layer, hot_count, coverage * 100.0,
                 g.engine->qwen4exp_option_b_min_coverage * 100.0);
        g.split_gpu1_expert_ids.erase(layer);  // a layer that stays on the CPU keeps nothing on GPU 1 either
        continue;
      }

      std::vector<int> staged_experts;
      // The staging proof is intentionally still Layer-13-only. Automatic
      // concentrated-layer selection must not silently create active-layer
      // slots or forced routes for every selected layer.
      if (g.decode_mode && layer == option_layer) {
        int stage_seed = g.engine->qwen4exp_option_b_stage_expert;
        const int stage_count = std::min(
            std::max(1, g.engine->qwen4exp_option_b_stage_count), c.topk);
        if (stage_seed >= 0 && stage_seed < c.n_experts) {
          for (int candidate = stage_seed;
               candidate < c.n_experts &&
               static_cast<int>(staged_experts.size()) < stage_count;
               ++candidate) {
            if (std::find(hot_ids.begin(), hot_ids.end(), candidate) !=
                hot_ids.end())
              continue;
            staged_experts.push_back(candidate);
          }
          for (int candidate = 0;
               candidate < stage_seed &&
               static_cast<int>(staged_experts.size()) < stage_count;
               ++candidate) {
            if (std::find(hot_ids.begin(), hot_ids.end(), candidate) !=
                hot_ids.end())
              continue;
            staged_experts.push_back(candidate);
          }
        }
      }
      if (!staged_experts.empty())
        hot_ids.insert(hot_ids.end(), staged_experts.begin(),
                       staged_experts.end());
      if (!staged_experts.empty()) {
        g.stage_experts = staged_experts;
        g.stage_layer = layer;
        g.stage_expert = staged_experts.front();
      }

      const size_t placed_hot = hot_ids.size();
      const size_t per_expert = g.engine->compute_expert_slab_bytes(layer);
      size_t bytes = 0;
      if (per_expert != 0 && hot_ids.size() <= SIZE_MAX / per_expert)
        bytes = per_expert * hot_ids.size();
      g.split_gpu_expert_ids[layer] = std::move(hot_ids);
      ++committed_layers;
      LOG_INFO("[OPTION-B] Layer %d static hot/cold split: hot=%zu cold=%d "
               "staged=%d coverage=%.2f%% threshold=%.2f%% VRAM=%.3f GiB "
               "source=%s\n",
               layer, placed_hot,
               c.n_experts - static_cast<int>(placed_hot) -
                   static_cast<int>(staged_experts.size()),
               static_cast<int>(staged_experts.size()), coverage * 100.0,
               g.engine->qwen4exp_option_b_min_coverage * 100.0,
               static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0),
               path.c_str());
    }
    if (option_b_auto)
      LOG_INFO("[OPTION-B] concentrated-only graph plan committed %d CPU-side "
               "layer(s); baseline GPU block and flat layers were skipped\n",
               committed_layers);
        return;
  }

  const double budget_gb = g.engine->qwen4exp_graph_expert_vram_budget_gb;
  if (budget_gb <= 0.0)
    return; // feature off -- identical to today, zero planning cost

  // Prefill ranks its own routing histogram (prefill_pin_file) so the resident
  // set matches prompt traffic; decode ranks pin_file. Falling back keeps a
  // config without a prefill survey working unchanged.
  const bool prefill_phase = g.S > 1 && !g.decode_mode;
  const std::string &phase_pin =
      prefill_phase ? g.engine->qwen4exp_prefill_graph_pin_file
                    : g.engine->qwen4exp_graph_pin_file;
  const std::string path = phase_pin.empty()
                               ? (g.engine->qwen4exp_graph_pin_file.empty()
                                      ? std::string(".zeromoe_usage")
                                      : g.engine->qwen4exp_graph_pin_file)
                               : phase_pin;
  auto [loaded_entries, maxc] = StreamingEngine::load_usage(path);
  (void)maxc;
  std::vector<StreamingEngine::UsageEntry> entries =
      std::move(loaded_entries);
  if (entries.empty()) {
    LOG_INFO("[GGML-QWEN-FULL-SPLIT] no usage data at %s -- per-expert VRAM "
             "split stays off this run.\n",
             path.c_str());
    return;
  }
  if (!prefill_phase && !g.engine->qwen4exp_prefill_graph_pin_file.empty() &&
      g.engine->qwen4exp_prefill_graph_pin_file != path) {
    // pin_file accumulates BOTH phases (route_freq), and prefill contributes
    // far more selections per request than a short decode does, so ranking
    // decode from it directly under-weights decode's own routing. Subtract the
    // prefill-only histogram to get decode-only counts. An empty difference
    // means the prefill file is not a real prefill survey (e.g. a copy of this
    // same data) -- keep the combined ranking and say so.
    auto [pf_entries, pf_maxc] =
        StreamingEngine::load_usage(g.engine->qwen4exp_prefill_graph_pin_file);
    (void)pf_maxc;
    if (!pf_entries.empty()) {
      std::map<std::pair<int, int>, uint64_t> prefill_counts;
      for (const auto &e : pf_entries)
        prefill_counts[{e.layer, e.expert}] += e.count;
      std::vector<StreamingEngine::UsageEntry> decode_only;
      decode_only.reserve(entries.size());
      uint64_t total_removed = 0;
      for (const auto &e : entries) {
        const auto it = prefill_counts.find({e.layer, e.expert});
        const uint64_t pf = it == prefill_counts.end() ? 0 : it->second;
        total_removed += pf;
        if (e.count > pf)
          decode_only.push_back({e.layer, e.expert, e.count - pf});
      }
      if (!decode_only.empty()) {
        LOG_INFO("[GGML-QWEN-FULL-SPLIT] decode ranking uses decode-only "
                 "counts: %zu of %zu (layer,expert) rows kept after "
                 "subtracting %llu of %llu prefill selections\n",
                 decode_only.size(), entries.size(),
                 static_cast<unsigned long long>(total_removed),
                 static_cast<unsigned long long>(
                     std::accumulate(pf_entries.begin(), pf_entries.end(),
                                     uint64_t{0},
                                     [](uint64_t a, const auto &e) {
                                       return a + e.count;
                                     })));
        entries = std::move(decode_only);
      } else {
        LOG_WARN("[GGML-QWEN-FULL-SPLIT] %s is not a distinct prefill "
                 "survey (decode|prefill difference is empty); ranking decode "
                 "from the combined %s\n",
                 g.engine->qwen4exp_prefill_graph_pin_file.c_str(),
                 path.c_str());
      }
    }
  }

  const auto &c = g.engine->model_file.architecture_config;
  const int n_layers = c.n_layers;
  const int n_experts = c.n_experts;

  // Bounds-check + drop any (layer,expert) already resolved by
  // cpu_affinity_layers/device_expert_layers/device_expert_partial_gate_up --
  // same stale-usage-file tolerance as main.cpp's sanitize_usage_entries.
  std::vector<StreamingEngine::UsageEntry> eligible;
  eligible.reserve(entries.size());
  for (const auto &e : entries) {
    if (e.layer < 0 || e.layer >= n_layers || e.expert < 0 ||
        e.expert >= n_experts)
      continue;
    if (is_cpu_affinity_layer(e.layer))
      continue;
    if (device_expert_block_covers(g, e.layer))
      continue;
    if (g.device_expert_partial_gate_up && e.layer == g.device_expert_layers)
      continue; // boundary layer's own asymmetric gate/up-only residency
    eligible.push_back(e);
  }
  if (eligible.empty()) {
    LOG_INFO("[GGML-QWEN-FULL-SPLIT] no eligible layers (all claimed by "
             "cpu_affinity_layers/device_expert_layers) -- per-expert VRAM "
             "split stays off this run.\n");
    return;
  }

  // Usage snapshots normally contain one row per expert, but merge duplicates
  // before ranking so the actual routed traffic and the reported coverage do
  // not depend on file formatting.
  std::map<std::pair<int, int>, uint64_t> merged_usage;
  for (const auto &entry : eligible) {
    auto &count = merged_usage[{entry.layer, entry.expert}];
    count = entry.count > std::numeric_limits<uint64_t>::max() - count
                ? std::numeric_limits<uint64_t>::max()
                : count + entry.count;
  }
  eligible.clear();
  eligible.reserve(merged_usage.size());
  uint64_t total_usage = 0;
  for (const auto &[key, count] : merged_usage) {
    eligible.push_back({key.first, key.second, count});
    total_usage = count > std::numeric_limits<uint64_t>::max() - total_usage
                      ? std::numeric_limits<uint64_t>::max()
                      : total_usage + count;
  }

  // Single global priority queue over all (layer, expert, count) triples --
  // spends the fixed budget on the model's genuinely hottest experts first,
  // rather than splitting it evenly per layer. Stable tie-break by
  // (layer, expert) for determinism, same reasoning as main.cpp's [PIN]
  // block's own stable_sort.
  std::stable_sort(eligible.begin(), eligible.end(),
                   [](const StreamingEngine::UsageEntry &a,
                      const StreamingEngine::UsageEntry &b) {
                     if (a.count != b.count)
                       return a.count > b.count;
                     if (a.layer != b.layer)
                       return a.layer < b.layer;
                     return a.expert < b.expert;
                   });

  size_t budget_bytes =
      static_cast<size_t>(budget_gb * 1024.0 * 1024.0 * 1024.0);
  if (prefill_phase) {
    // Prefill's own workspace and dense arena need VRAM that decode does not:
    // a prompt batch keeps ~8 MiB/token of device workspace. Cap the prefill
    // hotset by what is actually free after that reservation instead of
    // letting the arena squeeze the batch (the batch size is the prefill
    // throughput knob). Decode then builds the full configured budget.
    size_t free_b = 0, total_b = 0;
    const cudaError_t mem = cudaMemGetInfo(&free_b, &total_b);
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    // Dense graph weights + device state/KV + admission slack.
    constexpr double kPrefillFixedReserve = 5.0 * kGiB;
    // The batch workspace is 2.7 MiB/token with GPU op-offload and 8 MiB/token
    // when the cold experts run on the CPU; budgeting the wrong one either
    // starves the batch or wastes VRAM the hotset could use.
    const bool prefill_op_offload = qwen4exp_prefill_op_offload_for(*g.engine, g.S);
    const double workspace = static_cast<double>(
        estimate_prefill_workspace_bytes(g.S, prefill_op_offload));
    if (mem == cudaSuccess && free_b > 0) {
      const double available =
          static_cast<double>(free_b) - kPrefillFixedReserve - workspace;
      const size_t cap =
          available > 0.0 ? static_cast<size_t>(available) : 0;
      if (cap < budget_bytes) {
        LOG_INFO("[GGML-QWEN-FULL-SPLIT] phase=prefill: capping the resident "
                 "hotset to %.3f GiB (configured %.3f GiB) so a %d-token "
                 "batch keeps its %.3f GiB workspace; decode rebuilds the "
                 "full budget after prefill\n",
                 static_cast<double>(cap) / kGiB, budget_gb, g.S,
                 workspace / kGiB);
        budget_bytes = cap;
      }
    }
  }
  size_t remaining_budget = budget_bytes;
  std::unordered_map<int, std::unordered_set<int>> chosen;
  size_t experts_placed = 0;
  size_t bytes_spent = 0;
  uint64_t hot_usage = 0;
  for (const auto &e : eligible) {
    if (remaining_budget == 0)
      break;
    auto &layer_set = chosen[e.layer];
    if (layer_set.count(e.expert))
      continue; // usage file is expected unique per (layer,expert); don't trust that blindly
    const size_t cost = g.engine->compute_expert_slab_bytes(e.layer);
    if (cost == 0 || cost > remaining_budget)
      continue; // doesn't fit -- skip, keep scanning cheaper/later entries
    layer_set.insert(e.expert);
    remaining_budget -= cost;
    bytes_spent += cost;
    hot_usage = e.count > std::numeric_limits<uint64_t>::max() - hot_usage
                    ? std::numeric_limits<uint64_t>::max()
                    : hot_usage + e.count;
    ++experts_placed;
  }

  for (auto &[layer, ids_set] : chosen) {
    if (ids_set.empty())
      continue;
    std::vector<int> &dst = g.split_gpu_expert_ids[layer];
    dst.assign(ids_set.begin(), ids_set.end());
    std::sort(dst.begin(), dst.end()); // deterministic local-index order
  }

  const double usage_coverage =
      total_usage == 0
          ? 0.0
          : 100.0 * static_cast<double>(hot_usage) /
                static_cast<double>(total_usage);
  LOG_INFO("[GGML-QWEN-FULL-SPLIT] phase=%s histogram=%s budget=%.3f GiB "
           "spent=%.3f GiB across %zu layer(s), %zu expert(s), "
           "usage_coverage=%.2f%%\n",
           prefill_phase ? "prefill" : "decode", path.c_str(),
           static_cast<double>(budget_bytes) / (1024.0 * 1024.0 * 1024.0),
           bytes_spent / (1024.0 * 1024.0 * 1024.0),
           g.split_gpu_expert_ids.size(), experts_placed, usage_coverage);
}

size_t full_expert_source_bytes(const StreamingEngine &engine,
                                int layer_limit)  {
  const auto &c = engine.model_file.architecture_config;
  size_t total = 0;
  const int limit = layer_limit > 0 ? std::min(layer_limit, c.n_layers)
                                    : c.n_layers;
  for (int layer = 0; layer < limit; ++layer) {
    if (engine.qwen_ram_vram_only_layer(layer) || engine.cluster_layer_outside_range(layer))
      continue;
    // When main.cpp prepared a complete graph-RAM arena, the three packed
    // expert planes for this layer are already resident in DDR.  The full
    // graph aliases those bytes below; do not pre-charge or allocate a second
    // graph-owned source set for the same layer.
    if (engine.graph_ram_layer_ready(layer))
      continue;
    for (const char *stem : {"ffn_gate_exps.weight", "ffn_up_exps.weight",
                             "ffn_down_exps.weight"}) {
      const GGUFTensor *m =
          model_tensor(engine, "blk." + std::to_string(layer) + "." + stem);
      if (!m || m->size_bytes == 0)
        return 0;
      if (static_cast<size_t>(m->size_bytes) >
          std::numeric_limits<size_t>::max() - total)
        return 0;
      total += static_cast<size_t>(m->size_bytes);
    }
  }
  return total;
}

// Resolve one packed Qwen expert projection to the complete, preloaded
// graph-RAM arena. This is deliberately Qwen-specific. The arena may use the
// legacy [gate|up|down] per-expert layout or the projection-compact layout
// (three separate expert-axis planes); in both cases this returns a strided
// view without making a graph-owned copy.
bool preloaded_ram_expert_source(FullGraph &g, const std::string &name,
                                 const GGUFTensor &meta, void *&ptr,
                                 size_t &bytes, size_t &expert_stride,
                                 size_t &arena_bytes) {
  const std::string prefix = "blk.";
  if (name.compare(0, prefix.size(), prefix) != 0)
    return false;

  char *end = nullptr;
  const long parsed_layer = std::strtol(name.c_str() + prefix.size(), &end, 10);
  if (end == name.c_str() + prefix.size() || parsed_layer < 0 || *end != '.')
    return false;
  const int layer = static_cast<int>(parsed_layer);
  const std::string suffix(end + 1);
  const auto *arena = g.engine->graph_ram_arena(layer);
  if (!arena)
    return false;
  size_t plane_offset = 0;
  size_t plane_bytes = 0;
  size_t plane_stride = 0;
  if (suffix == "ffn_gate_exps.weight") {
    plane_offset = arena->gate_offset;
    plane_bytes = arena->gate_bytes;
    plane_stride = arena->gate_stride;
  } else if (suffix == "ffn_up_exps.weight") {
    plane_offset = arena->projection_compact ? arena->up_offset
                                             : arena->gate_bytes;
    plane_bytes = arena->up_bytes;
    plane_stride = arena->up_stride;
  } else if (suffix == "ffn_down_exps.weight") {
    plane_offset = arena->projection_compact
                       ? arena->down_offset
                       : arena->gate_bytes + arena->up_bytes;
    plane_bytes = arena->down_bytes;
    plane_stride = arena->down_stride;
  } else {
    return false;
  }

  if (!g.engine->graph_ram_layer_ready(layer))
    return false;
  const int n_experts = g.engine->model_file.architecture_config.n_experts;
  const size_t n_exp = static_cast<size_t>(std::max(0, n_experts));
  if (!arena || !arena->base || n_experts <= 0 ||
      arena->n_experts != n_experts || plane_bytes == 0 ||
      plane_stride == 0 ||
      plane_offset > arena->bytes ||
      plane_bytes > arena->bytes - plane_offset ||
      n_exp > SIZE_MAX / plane_bytes ||
      meta.size_bytes != plane_bytes * n_exp || plane_stride < plane_bytes ||
      static_cast<size_t>(n_experts - 1) >
          (SIZE_MAX - plane_bytes) / plane_stride)
    return false;

  const size_t view_bytes =
      plane_stride * static_cast<size_t>(n_experts - 1) + plane_bytes;
  if (plane_offset > arena->bytes || view_bytes > arena->bytes - plane_offset)
    return false;

  ptr = arena->base + plane_offset;
  bytes = view_bytes;
  expert_stride = plane_stride;
  arena_bytes = arena->bytes;
  return true;
}

int device_expert_resident_layer_count(const FullGraph &g) {
  const auto &c = g.engine->model_file.architecture_config;
  const int limit = std::min(std::max(0, g.device_expert_layers), c.n_layers);
  const int block_start = g.device_expert_trailing ? c.n_layers - limit : 0;
  const int block_end = g.device_expert_trailing ? c.n_layers : limit;
  int count = 0;
  for (int layer = block_start; layer < block_end; ++layer)
    if (!is_cpu_affinity_layer(layer))
      ++count;
  return count;
}

bool init_gpu1_expert_arena(FullGraph &g) {
  if (g.remote_gpu1)
    return true;  // the pool lives in a worker process; nothing to allocate here
  if (g.gpu1_expert_layers <= 0 && g.split_gpu1_expert_ids.empty())
    return true;
  if (!g.gpu1 || g.gpu1_device < 0) {
    LOG_ERROR("[GGML-QWEN-FULL] gpu1_layers=%d requested but no second CUDA device is available; refusing to run on one GPU\n",
              g.gpu1_expert_layers);
    return false;
  }
  const auto &engine = *g.engine;
  const auto &c = engine.model_file.architecture_config;
  const int first = c.n_layers - g.gpu1_expert_layers;
  size_t bytes = 0;
  for (const auto &[layer, ids] : g.split_gpu1_expert_ids)
    bytes += engine.compute_expert_slab_bytes(layer) * ids.size() + 3 * 512;
  for (int layer = first; layer < c.n_layers; ++layer) {
    if (is_cpu_affinity_layer(layer))
      continue;
    for (const char *stem : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
      const GGUFTensor *m = model_tensor(engine, "blk." + std::to_string(layer) + "." + stem);
      if (!m || m->size_bytes == 0 || bytes > SIZE_MAX - static_cast<size_t>(m->size_bytes)) {
        LOG_ERROR("[GGML-QWEN-FULL] gpu1 block: no usable tensor blk.%d.%s\n", layer, stem);
        return false;
      }
      bytes += static_cast<size_t>(m->size_bytes);
    }
  }
  const size_t capacity = bytes + static_cast<size_t>(g.gpu1_expert_layers) * 3 * 512 + (1ull << 20);
  (void)first;
  size_t free_bytes = 0, total_bytes = 0;
  int previous = -1;
  cudaGetDevice(&previous);
  cudaSetDevice(g.gpu1_device);
  const cudaError_t info = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (previous >= 0)
    cudaSetDevice(previous);
  constexpr size_t kFloor = 1ull << 30;  // headroom for the GPU 1 scheduler workspace and activation copies
  if (info != cudaSuccess || free_bytes < capacity + kFloor) {
    LOG_ERROR("[GGML-QWEN-FULL] gpu1 block of %d layers needs %.2f GiB on device %d; %.2f GiB free (floor %.2f GiB)\n",
              g.gpu1_expert_layers, static_cast<double>(capacity) / (1024.0 * 1024.0 * 1024.0), g.gpu1_device,
              info == cudaSuccess ? static_cast<double>(free_bytes) / (1024.0 * 1024.0 * 1024.0) : -1.0,
              static_cast<double>(kFloor) / (1024.0 * 1024.0 * 1024.0));
    return false;
  }
  if (previous >= 0)
    cudaSetDevice(g.gpu1_device);
  g.expert1.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(g.gpu1), capacity);
  if (previous >= 0)
    cudaSetDevice(previous);
  if (!g.expert1.buffer) {
    LOG_ERROR("[GGML-QWEN-FULL] gpu1 expert arena allocation of %.2f GiB failed\n",
              static_cast<double>(capacity) / (1024.0 * 1024.0 * 1024.0));
    return false;
  }
  ggml_backend_buffer_set_usage(g.expert1.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  g.expert1.base = ggml_backend_buffer_get_base(g.expert1.buffer);
  g.expert1.capacity = ggml_backend_buffer_get_size(g.expert1.buffer);
  g.expert1.used = 0;
  LOG_INFO("[GGML-QWEN-FULL] gpu1 expert arena=%.2f GiB on device %d: layers [%d,%d) routed experts\n",
           static_cast<double>(g.expert1.capacity) / (1024.0 * 1024.0 * 1024.0), g.gpu1_device, first, c.n_layers);
  return true;
}

size_t device_expert_bytes(const FullGraph &g) {
  const auto &engine = *g.engine;
  const auto &c = engine.model_file.architecture_config;
  const int limit = std::min(std::max(0, g.device_expert_layers), c.n_layers);
  // Block bounds mirror device_expert_block_covers() exactly: leading mode
  // walks [0,limit), trailing mode walks [n_layers-limit,n_layers). Kept as
  // an explicit loop (not a device_expert_block_covers() call per layer)
  // since this function also needs the leading-only boundary-layer index
  // (`limit`) below, unchanged from before trailing mode existed.
  const int block_start = g.device_expert_trailing ? c.n_layers - limit : 0;
  const int block_end = g.device_expert_trailing ? c.n_layers : limit;
  size_t total = 0;
  for (int layer = block_start; layer < block_end; ++layer) {
    // cpu_affinity_layers wins over the candidate device block in
    // graph_expert_projection_resident(). Do not reserve VRAM for these
    // layers: otherwise a sparse CPU mask inside a wide candidate block
    // inflates the arena and can trigger unnecessary layer clamping/OOM.
    if (is_cpu_affinity_layer(layer))
      continue;
    for (const char *stem : {"ffn_gate_exps.weight", "ffn_up_exps.weight",
                             "ffn_down_exps.weight"}) {
      const GGUFTensor *m =
          model_tensor(engine, "blk." + std::to_string(layer) + "." + stem);
      if (!m || m->size_bytes == 0 ||
          total > SIZE_MAX - static_cast<size_t>(m->size_bytes))
        return 0;
      total += static_cast<size_t>(m->size_bytes);
    }
  }
  // Boundary-layer (partial_gate_up) accounting is leading-only by
  // construction -- device_expert_partial_gate_up is forced off whenever
  // device_expert_trailing is set (see that setter), so limit < c.n_layers
  // here always refers to the leading block's own boundary.
  if (g.device_expert_partial_gate_up && limit < c.n_layers) {
    const int layer = limit;
    for (const char *stem : {"ffn_gate_exps.weight", "ffn_up_exps.weight"}) {
      const GGUFTensor *m =
          model_tensor(engine, "blk." + std::to_string(layer) + "." + stem);
      if (!m || m->size_bytes == 0 ||
          total > SIZE_MAX - static_cast<size_t>(m->size_bytes))
        return 0;
      total += static_cast<size_t>(m->size_bytes);
    }
  }
  // plan_expert_vram_split()'s per-layer split tensors: M hot experts'
  // combined gate+up+down bytes per split layer. These layers are disjoint
  // from the leading-N/boundary accounting above by construction (the
  // planner never places a layer device_expert_layers/
  // device_expert_partial_gate_up already claimed).
  for (const auto &[layer, ids] : g.split_gpu_expert_ids) {
    if (ids.empty())
      continue;
    const size_t per_expert = engine.compute_expert_slab_bytes(layer);
    if (per_expert == 0)
      continue;
    if (ids.size() > SIZE_MAX / per_expert)
      return 0;
    const size_t layer_bytes = per_expert * ids.size();
    if (total > SIZE_MAX - layer_bytes)
      return 0;
    total += layer_bytes;
  }
  // Generalized GPU staging (build_gpu_stage_node): a fixed compact
  // gate+up+down destination per staged host-resident layer, sized for
  // `topk` slots (not n_experts) -- see that function's own comment for
  // why this is safe to size this small. A layer already covered by the
  // static device_expert_layers block doesn't need a separate staging
  // allocation (it's already fully device-resident); skip those to avoid
  // double-counting.
  if (g.decode_mode && engine.qwen4exp_gpu_stage_enabled) {
    for (int layer : engine.qwen4exp_gpu_stage_layers) {
      if (device_expert_block_covers(g, layer))
        continue;
      const size_t per_expert = engine.compute_expert_slab_bytes(layer);
      const size_t topk = static_cast<size_t>(std::max(0, c.topk));
      if (per_expert == 0 || topk == 0 || topk > SIZE_MAX / per_expert)
        continue;
      const size_t layer_bytes = per_expert * topk;
      if (total > SIZE_MAX - layer_bytes)
        return 0;
      total += layer_bytes;
    }
  }
  return total;
}

} // namespace qwen4exp_graph

void qwen4exp_full_graph_fit_global_hot_set(StreamingEngine &engine) {
  qwen4exp_graph::fit_global_hot_set(engine);
}

#endif // ZEROMOE_USE_GGML_CUDA
