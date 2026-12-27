// EngineRunner phases: init_ram_tier.
// Split from the former run_engine() in src/main.cpp; bodies are unchanged except where
// a former local became an EngineRunner member of the same name.
#include "engine_runner.hpp"
#include "graph_config.hpp"
#include "graph_settings_global.hpp"
#include "execution_policy.hpp"
#include "vram_dynamic_slot_plan.hpp"

#include <limits>
#include <set>
#include <unordered_map>

std::expected<void, std::string> EngineRunner::validate_expert_placement() {
  const auto &c = engine.model_file.architecture_config;
  if (c.n_experts <= 0 || cache_layers <= 0 || !ram_mgr.vram_cache)
    return {};

  uint64_t total_slots = 0;
  uint64_t ram_slots = 0;
  uint64_t total_bytes = 0;
  uint64_t ram_bytes = 0;
  int moe_layers = 0;
  auto add_bytes = [](uint64_t &dst, uint64_t count, uint64_t bytes) {
    if (count != 0 && bytes > (std::numeric_limits<uint64_t>::max() - dst) / count)
      dst = std::numeric_limits<uint64_t>::max();
    else
      dst += count * bytes;
  };
  for (int layer = 0; layer < cache_layers; ++layer) {
    if (engine.cluster_layer_outside_range(layer)) continue;
    const size_t bytes = engine.compute_expert_slab_bytes(layer);
    if (bytes == 0)
      continue;
    ++moe_layers;
    total_slots += (uint64_t)c.n_experts;
    const uint64_t layer_ram = (uint64_t)std::min(
        c.n_experts, std::max(0, ram_mgr.cap_for_layer(layer)));
    ram_slots += layer_ram;
    add_bytes(total_bytes, (uint64_t)c.n_experts, (uint64_t)bytes);
    add_bytes(ram_bytes, layer_ram, (uint64_t)bytes);
  }
  if (total_slots == 0)
    return {};

  uint64_t vram_slots = 0;
  uint64_t vram_bytes = 0;
  for (const auto &slot : ram_mgr.vram_cache->expert_vram_cache) {
    if (ram_mgr.vram_cache->expert_size_class_layout) {
      if (slot.pool_id < 0 || slot.size == 0) continue;
    } else if (slot.pool_layer < 0 || slot.pool_layer >= cache_layers || slot.size == 0) {
      continue;
    }
    ++vram_slots;
    if (vram_bytes > std::numeric_limits<uint64_t>::max() - slot.size)
      vram_bytes = std::numeric_limits<uint64_t>::max();
    else
      vram_bytes += (uint64_t)slot.size;
  }
  // Uniform (non-compact) pools do not assign a fixed pool_layer until a
  // slot is populated. Their physical capacity is still exact at this point.
  if (vram_slots == 0 && ram_mgr.vram_cache->expert_vram_cache_cap > 0) {
    vram_slots = (uint64_t)ram_mgr.vram_cache->expert_vram_cache_cap;
    add_bytes(vram_bytes, vram_slots, (uint64_t)expert_slab_bytes);
  }

  const uint64_t max_unique_slots =
      std::min(total_slots, ram_slots + vram_slots);
  const char *placement =
      vram_slots >= total_slots
          ? "all-vram"
          : (vram_slots > 0 && ram_slots > 0
                 ? "mixed-vram-ddr"
                 : (ram_slots > 0 ? "ddr-only" : "storage-backed"));
  const double gib = 1024.0 * 1024.0 * 1024.0;
  engine.moe_placement = {
      .placement = vram_slots >= total_slots
                       ? zeromoe::graph::ExpertPlacementClass::AllVram
                       : (vram_slots > 0 && ram_slots > 0
                              ? zeromoe::graph::ExpertPlacementClass::MixedVramDdr
                              : (ram_slots > 0
                                     ? zeromoe::graph::ExpertPlacementClass::DdrOnly
                                     : zeromoe::graph::ExpertPlacementClass::StorageBacked)),
      .model_slots = total_slots,
      .ddr_slots = ram_slots,
      .vram_slots = vram_slots,
      .model_bytes = total_bytes,
      .ddr_bytes = ram_bytes,
      .vram_bytes = vram_bytes,
      .complete_if_disjoint = max_unique_slots == total_slots,
  };
  const FullGraphModel *graph_model = engine.family_ops.graph_model;
  const bool graph_owns_experts =
      engine.cuda_moe_full_graph_decode_required && graph_model &&
      graph_model->engine_caps(engine).owns_expert_storage;
  const auto capabilities =
      graph_model ? graph_model->moe_execution_capabilities()
                  : zeromoe::graph::MoEExecutionCapabilities{};
  const auto prefill_policy = zeromoe::graph::resolve_execution_policy(
      engine.moe_placement, capabilities, ModelGraphPhase::Prefill);
  const auto decode_policy = zeromoe::graph::resolve_execution_policy(
      engine.moe_placement, capabilities, ModelGraphPhase::Decode);
  engine.moe_prefill_execution = prefill_policy.moe;
  engine.moe_decode_execution = decode_policy.moe;
  const char *placement_scope =
      graph_owns_experts ? "[LEGACY-CACHE-PREFLIGHT]" : "[PLACEMENT-PREFLIGHT]";
  const char *execution_scope =
      graph_owns_experts ? "[LEGACY-EXECUTION-POLICY]" : "[EXECUTION-POLICY]";
  LOG_STREAM_INFO()
      << placement_scope << " class=" << placement
      << " model_experts=" << total_slots << " across " << moe_layers
      << " layer(s), model_bytes=" << (double)total_bytes / gib << " GiB; "
      << "VRAM=" << vram_slots << " slots/" << (double)vram_bytes / gib
      << " GiB; DDR=" << ram_slots << " slots/" << (double)ram_bytes / gib
      << " GiB; maximum disjoint coverage=" << max_unique_slots << "/"
      << total_slots << " ("
      << (100.0 * (double)max_unique_slots / (double)total_slots) << "%)\n";
  LOG_STREAM_INFO() << execution_scope << " prefill="
                    << prefill_policy.reason << "; decode="
                    << decode_policy.reason << "\n";
  if (graph_owns_experts)
    return {};  // the warnings below are about the engine's own cache, which this graph does not
                // use

  const bool mixed = vram_slots > 0 && ram_slots > 0 &&
                     vram_slots < total_slots;
  const bool early_ready_capable =
      graph_mode && graph_model && graph_model->supports_cpu_lane();
  if (mixed && graph_mode && !early_ready_capable) {
    LOG_STREAM_WARN()
        << "[PLACEMENT-WARN] mixed VRAM+DDR experts require concurrent hot-GPU "
           "and cold-CPU/offload execution, but graph model '"
        << (graph_model ? graph_model->name() : "none")
        << "' does not advertise a common early-ready CPU lane. Decode will "
           "serialize branches or use synchronous callbacks; performance may "
           "be far below the model-size target.\n";
  }
  if (max_unique_slots < total_slots) {
    LOG_STREAM_WARN()
        << "[PLACEMENT-WARN] DDR+VRAM can cover at most " << max_unique_slots
        << "/" << total_slots
        << " expert identities even with disjoint tiers; decode-time storage "
           "reads are unavoidable unless budgets or placement change.\n";
  } else if (mixed && !config.pin_global_tiers) {
    LOG_STREAM_WARN()
        << "[PLACEMENT-WARN] DDR+VRAM can cover the model only if their hot "
           "sets are substantially disjoint, but pin_global_tiers=false. "
           "Measure [TIER-OVERLAP]; duplicated identities can turn a nominally "
           "resident model into decode-time storage misses.\n";
  }
  if (ram_slots > 0 && !config.ram_preload_all_experts &&
      config.pin_ram_fraction <= 0.0) {
    LOG_STREAM_WARN()
        << "[PLACEMENT-WARN] the DDR tier has capacity for " << ram_slots
        << " experts, but ram_preload_all_experts=false and "
           "pin_ram_fraction=0; it starts empty and the first requests will "
           "populate it through demand reads.\n";
  }
  if (vram_slots > 0 &&
      (config.pinned_vram_capacity <= 0 ||
       (uint64_t)config.pinned_vram_capacity >= vram_slots)) {
    LOG_STREAM_WARN()
        << "[PLACEMENT-WARN] pinned_vram_capacity="
        << config.pinned_vram_capacity << " for " << vram_slots
        << " physical slots leaves no guaranteed reactive VRAM headroom. "
           "Reserve unpinned slots or use a separate bounded assist ring.\n";
  }
  return {};
}

// Settings the config leaves open: whether to re-pin, and how many dynamic experts keep a DDR copy
// so that the experts, swap buffers and headroom stay under host_ram_gb. Needs the placed VRAM
// cache and the DDR byte budget. This is an estimate: the residency plan in preload_experts()
// counts exactly and calls relax_repin_ddr() if needed.
void EngineRunner::choose_repin_mode() {
  // Strategy test isolation drops the dynamic slots without a write-back and needs a fixed pin set.
  // The default preload (full_moe_residency_auto) relies on its own backup count.
  if (!config.require_full_moe_residency || config.full_moe_residency_auto || !ram_mgr.vram_cache ||
      engine.family_ops.family != ModelFamily::DeepSeek_V41 ||
      !gpu.topology.expert_size_class_layout || config.deepseek_v41_strategy_test_isolation ||
      config.expert_pin_release_prewarm || config.full_moe_vram_decode_dynamic_slots > 0)
    return;
  repin_auto = !config.expert_repin_explicit;
  if (repin_auto) config.expert_repin = engine.expert_repin = true;
  if (!config.expert_repin || config.full_moe_ddr_backup_slots_explicit) return;
  const size_t n_experts = (size_t)engine.model_file.architecture_config.n_experts;
  size_t model_bytes = 0, model_slots = 0, max_slab = 0, reserved_bytes = 0;
  std::unordered_map<int, size_t> pool_min_slab;
  std::set<size_t> slab_sizes;
  for (int layer = 0; layer < (int)engine.layers_experts.size(); ++layer) {
    const size_t slab = engine.compute_expert_slab_bytes(layer);
    const int pool = gpu.topology.expert_pool_for_layer(layer);
    const bool cpu_layer = is_cpu_affinity_layer(layer);  // all of its experts live in DDR
    if (slab == 0 || (pool < 0 && !cpu_layer)) continue;
    model_bytes += slab * n_experts;
    model_slots += n_experts;
    max_slab = std::max(max_slab, slab);
    slab_sizes.insert(slab);
    if (cpu_layer) continue;
    const auto it = pool_min_slab.try_emplace(pool, slab).first;
    it->second = std::min(it->second, slab);
  }
  size_t dynamic_slots = 0, dynamic_bytes = 0, static_slots = 0, static_bytes = 0;
  for (const auto &slot : gpu.topology.expert_vram_cache) {
    if (slot.swap_spare || !pool_min_slab.count(slot.pool_id)) continue;
    (slot.dynamic_reserved ? dynamic_slots : static_slots) += 1;
    (slot.dynamic_reserved ? dynamic_bytes : static_bytes) += pool_min_slab[slot.pool_id];
  }
  // With a partial copy only pins fill the static slots.
  const size_t pins = std::min(static_slots, (size_t)std::max(0, config.pinned_vram_capacity));
  if (static_slots > 0)
    static_bytes = (size_t)((double)static_bytes * (double)pins / (double)static_slots);
  for (size_t slab : slab_sizes) reserved_bytes += slab * (size_t)kFullResidencySwapTokensPerClass;
  reserved_bytes += (size_t)(config.full_moe_host_headroom_gb * 1.0e9);
  config.full_moe_ddr_backup_slots = zeromoe::memory::limit_repin_backups_by_slots(
      zeromoe::memory::repin_ddr_backup_slots(model_bytes, dynamic_bytes + static_bytes,
                                              reserved_bytes, ram_mgr.ram_expert_budget_bytes,
                                              max_slab, (int)dynamic_slots),
      model_slots, dynamic_slots + pins, (size_t)std::max(0, ram_mgr.configured_total_experts),
      (int)dynamic_slots);
  repin_backups_auto = true;
  LOG_STREAM_INFO() << "[REPIN] on: experts " << model_bytes / 1.0e9 << " GB, DDR budget "
                    << ram_mgr.ram_expert_budget_bytes / 1.0e9 << " GB (host_ram_gb "
                    << config.host_ram_gb << ") -> "
                    << (config.full_moe_ddr_backup_slots
                            ? "partial DDR copy, " +
                                  std::to_string(config.full_moe_ddr_backup_slots) + " of " +
                                  std::to_string(dynamic_slots) + " dynamic experts backed"
                            : std::string("full DDR copy"))
                    << "\n";
}

// The residency plan needs `excess` more DDR experts than fit. Give up automatic choices, never
// explicit ones: first DDR backups, then re-pinning itself. Returns true if the plan should be made
// again; nothing is loaded yet.
bool EngineRunner::relax_repin_ddr(size_t excess) {
  if (config.expert_repin && repin_backups_auto && config.full_moe_ddr_backup_slots > 1) {
    const size_t backups = (size_t)config.full_moe_ddr_backup_slots;
    config.full_moe_ddr_backup_slots = (int)(backups - std::clamp<size_t>(excess, 1, backups - 1));
    LOG_INFO("[REPIN] the residency plan needs less DDR: %d dynamic experts backed\n",
             config.full_moe_ddr_backup_slots);
    return true;
  }
  if (!config.expert_repin || !repin_auto) return false;
  LOG_WARN("[REPIN] off: the experts do not fit under host_ram_gb with re-pinning\n");
  config.expert_repin = engine.expert_repin = false;
  if (repin_backups_auto) {
    config.full_moe_ddr_backup_slots = 0;
    ram_mgr.bounded_ddr_backups = false;
    g_bounded_swap_stats.enabled = false;
    ram_mgr.vram_cache->swap_buffer_deficit = nullptr;
    ram_mgr.vram_cache->release_ddr_backup = nullptr;
  }
  return true;
}

std::expected<void, std::string> EngineRunner::init_ram_tier() {
  auto &cfg = engine.model_file.architecture_config;
  // prefetcher.start() moved to AFTER the [PIN] preload block below (see
  // that block's own closing comment for why) -- the worker threads it
  // spawns now claim/populate/publish directly into engine.layers_experts
  // via RAMSafetyManager::claim_or_wait, and [PIN]'s Tier-3 preload writes
  // into that exact same structure; starting the threads only once that
  // preload has fully finished removes any need to reason about ordering
  // between them.
  //
  // Decode thread's OWN io_uring ring for RAMSafetyManager::get_experts_batch's
  // Phase B (the synchronous miss path -- see ram_manager.hpp's
  // decode_uring_ring comment for why this is a separate scope from the
  // prefetcher's rings). Unaffected by the prefetcher.start() move -- [PIN]
  // preload never uses this ring, only engine.load_expert_slab's plain
  // synchronous pread.
  ram_mgr.init_decode_uring(config.io_uring, config.io_uring_workers);

  // extended to a graduated 3-tier scheme (was:
  // a single top-K-pinned VRAM tier only). Read the usage file written
  // by a PREVIOUS run's dump_usage() at shutdown -- this already records
  // EVERY expert ever routed to (StreamingEngine::route_freq is a full
  // n_layers*n_experts histogram, not just a top-K sample), so all the
  // ranking data below has been available all along; what's new is
  // USING more of it. Per layer, ranked by historical selection count:
  //   ranks [0, pin_topk_per_layer)                              -> VRAM,
  //   PINNED ranks [pin_topk_per_layer, +pin_vram_lru_per_layer)         ->
  //   VRAM, unpinned (reactive LRU) ranks [..+pin_vram_lru_per_layer,
  //   +pin_ram_per_layer)       -> host RAM tier
  // First-ever run (no usage file yet) is a silent no-op for all three
  // tiers -- both caches fill reactively exactly as before this feature
  // existed. One-time startup cost (real disk reads), not a per-token one.
  //
  // ram_mgr.slots_per_layer is needed to safely bound the RAM tier
  // preload (it's the real per-layer RAM cache cap get_expert/
  // get_experts_batch scan/evict over -- writing into a slot index at or
  // beyond it would be invisible to every lookup until some UNRELATED
  // later request happens to raise the cap, which never happens once
  // set). Normally only computed per-request (generate_text calls this
  // with the real prompt's max_ctx), so call it once here too with the
  // configured context_size as a representative estimate purely for
  // preload sizing -- idempotent, generate_text's own later call simply
  // recomputes it from the real request.
  if (ram_mgr.vram_cache)
    ram_mgr.calculate_safe_cache_capacity(engine, config.context_size);

  // ram_cache_layer_adaptive: reshapes the uniform slots_per_layer budget
  // calculate_safe_cache_capacity just computed into a per-layer
  // distribution driven by real historical need (see apply_layer_
  // adaptive_capacity's own comment) -- must run AFTER calculate_safe_
  // cache_capacity (needs its slots_per_layer as the total budget to
  // redistribute) and BEFORE the [PIN] block below (Tier 3's ram_cap
  // bound needs the final per-layer caps, via ram_mgr.cap_for_layer).
  // No-op if disabled, or if there's no usage history yet -- see that
  // function's own "first-ever run is identical to disabled" guarantee.
  if (config.ram_cache_layer_adaptive) {
    ram_mgr.apply_layer_adaptive_capacity(config.pin_file, cache_layers,
                                          cfg.n_experts);
  }

  // Prefill sliding-window RAM capacity (2026-08-30, P1+P2) -- must come
  // AFTER both capacity steps above, since the window is a third override
  // tier layered on top of whatever base cap they settled (uniform, or
  // adaptive per-layer). No-op when disabled: sizes the override vector
  // all-zero, which cap_for_layer falls straight through.
  ram_mgr.init_prefill_window(engine, config.prefill_window_cap,
                              config.prefill_window_extra_gb);

  // Optional graph/RAM handoff. A stock GGML graph cannot safely refer to
  // an LRU slot whose slab may be evicted, so only layers whose complete
  // expert set fits the already-calculated RAM capacity are exposed as
  // fixed-stride graph tensors. The remaining layers use the graph's
  // source-backed fallback and retain normal lazy cache behavior.
  if (ram_graph_cache) {
    std::vector<int> graph_ram_full_layers;
    std::vector<int> graph_ram_projection_compact_layers;
    const int n_experts = engine.model_file.architecture_config.n_experts;
    for (int layer = 0; layer < (int)engine.layers_experts.size(); ++layer) {
      if (engine.qwen_ram_vram_only_layer(layer))
        continue;
      const bool qwen_cpu_layer =
          qwen_cpu_ram_cache &&
          (is_cpu_affinity_layer(layer) ||
           engine.qwen4exp_cpu_offload_layer_enabled(layer));
      // A full-graph RAM cache is intentionally complete-model wide,
      // but the Qwen CPU-affinity path only needs fixed-stride arenas
      // for its CPU layers.  `graph_ram_cache` is also true for the
      // Qwen CPU mode, so testing it directly here used to allocate
      // graph arenas for every layer.  That was wasteful and made the
      // source ownership harder to audit; non-CPU Qwen layers already
      // use the ordinary RAM cache.  In either case the bytes are
      // populated by the preload block below, never by GGUF mmap at
      // decode time.
      const bool full_graph_ram_layer =
          graph_mode && graph_ram_cache;
      if (!full_graph_ram_layer && !qwen_cpu_layer)
        continue;
      if (n_experts <= 0 || engine.compute_expert_slab_bytes(layer) == 0 ||
          (int)engine.layers_experts[(size_t)layer].size() < n_experts ||
          ram_mgr.cap_for_layer(layer) < n_experts)
        continue;
      graph_ram_full_layers.push_back(layer);
      // Qwen full-graph CPU layers use compact gate/up/down views; keep the
// duplicate-free arena layout fixed for all supported Qwen graph layers.
      const bool host_node_enabled =
          zeromoe::graphsettings::active_settings().tun.host_node.value != 0;
      // The legacy scheduler CPUOffload path still uses the single-stride
      // runner, so retain its interleaved arena. The opt-in host-node path
      // now supports independent projection strides and can use the compact
      // planes without creating a second copy.
      if (engine.family_ops.family == ModelFamily::Qwen4Exp &&
            (!engine.qwen4exp_cpu_offload_layer_enabled(layer) ||
           host_node_enabled))
        graph_ram_projection_compact_layers.push_back(layer);
    }
    if (!engine.prepare_graph_ram_arenas(
            graph_ram_full_layers, graph_ram_projection_compact_layers)) {
      LOG_STREAM_WARN()
          << "[GRAPH-RAM] no complete layer arena was admitted; "
             "full graph will use its bounded source-backed path\n";
    }
  }

  // prefill->decode retention handoff (2026-08-31). 0 = off (default),
  // in which case eviction_score is byte-identical to its prior form.
  RAMSafetyManager::set_prefill_retention_weight(
      (uint64_t)std::max(0, config.prefill_retention_weight));
  RAMSafetyManager::set_prefill_retention_shape(
      std::max(0, config.prefill_retention_top_n),
      std::max(1, config.prefill_retention_min_demand),
      config.prefill_retention_flat_cut, config.prefill_retention_peaky_cut);

  // vram_evict_demote_to_ram: wired here (after calculate_safe_cache_capacity
  // has set a real ram_mgr.slots_per_layer, and before anything -- including
  // the [PIN] preload block right below -- can trigger a real VRAM eviction)
  // so a demote never runs against an uninitialized RAM-tier cap. See
  // gpu_topology.hpp's on_vram_evict and ram_manager.hpp's demote_from_vram
  // for why this is safe to call from the decode thread only (upload_expert),
  // never the prefetcher thread (upload_expert_async, deliberately left
  // unwired). Captures engine/ram_mgr by reference -- both outlive the
  // GpuTopology instance this callback is attached to (same function scope,
  // torn down together at the end of run_engine).
  choose_repin_mode();
  if (config.require_full_moe_residency && ram_mgr.vram_cache) {
    // Full-residency async swap: VRAM evictions are demoted to DDR through
    // recycled host buffers and promotions release their source DDR slot.
    // Both hooks are no-ops until preload calls init_full_residency_swap().
    ram_mgr.vram_cache->on_vram_evict =
        [this](const VramEvictNotification &info) {
          ram_mgr.demote_vram_to_ddr_async(engine, info);
        };
    ram_mgr.vram_cache->on_vram_promote =
        [this](const VramPromoteNotification &info) -> bool {
          return ram_mgr.finish_vram_promotion(engine, info);
        };
    if (config.full_moe_ddr_backup_slots > 0) {
      ram_mgr.bounded_ddr_backups = true;
      g_bounded_swap_stats.enabled = true;
      ram_mgr.vram_cache->swap_buffer_deficit = [this](int layer) {
        return ram_mgr.swap_buffer_deficit(engine, layer);
      };
      ram_mgr.vram_cache->release_ddr_backup = [this](int layer, int expert) {
        return ram_mgr.release_ddr_backup(engine, layer, expert);
      };
    }
  } else if (config.vram_evict_demote_to_ram && ram_mgr.vram_cache) {
    ram_mgr.vram_cache->on_vram_evict =
        [this](const VramEvictNotification &info) {
          ram_mgr.demote_from_vram(engine, info.old_layer, info.old_expert,
                                   info.device_ptr, info.bytes, info.gpu_id);
        };
  }

  return {};
}
