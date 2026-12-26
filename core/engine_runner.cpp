// EngineRunner phases: apply_engine_config, init_host_and_gpu.
// Split from the former run_engine() in src/main.cpp; bodies are unchanged except where
// a former local became an EngineRunner member of the same name.
#include "engine_runner.hpp"
#include "expert_promotion_mode.hpp"
#include "graph_settings_global.hpp"
#include "dsv41_trace.hpp"
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif

// Default: hold every routed expert in VRAM + host RAM before the first request.
// Runs after load_model() and before the expert caches are sized.
void EngineRunner::apply_expert_preload_default() {
  if (config.cpu_only || gpu.topology.devices.empty() ||
      engine.model_file.architecture_config.n_experts <= 0 ||
      config.deepseek_v41_strategy_test_isolation)
    return;
  if (!config.ram_preload_all_experts) {
    if (config.ram_preload_all_experts_explicit)
      return;
    config.ram_preload_all_experts = true;
    engine.qwen_ram_preload_all_experts = true;
    LOG_INFO("[PRELOAD-DEFAULT] ram_preload_all_experts=true (unset in the config; set it to false to start cold)\n");
  }
  // DeepSeek V4.1 can also keep its evictable VRAM slots filled with experts
  // that have no RAM copy, so capacity is VRAM + RAM. Leave any config that
  // chose its own residency or uses an incompatible tier policy alone.
  if (engine.family_ops.family != ModelFamily::DeepSeek_V41 ||
      config.require_full_moe_residency_explicit || config.require_full_moe_residency ||
      !config.pin_global_tiers || config.pin_strategy != "global_topn" ||
      config.vram_preload_prefix_layers > 0 || config.expert_repin ||
      config.expert_pin_release_prewarm || config.full_moe_vram_decode_dynamic_slots > 0)
    return;
  if (config.full_moe_vram_dynamic_slots <= 0) {
    double slab_sum = 0.0, cache_gb = 0.0;
    int moe_layers = 0;
    for (int layer = 0; layer < (int)engine.layers_experts.size(); ++layer)
      if (const size_t slab = engine.compute_expert_slab_bytes(layer)) {
        slab_sum += (double)slab;
        ++moe_layers;
      }
    for (const auto &g : config.gpus) cache_gb += std::max(0.0, g.moe_cache_gb);
    // Most of the cache should be evictable. One RTX 3090, UD-IQ1_M, 1,903 slots:
    // without a survey 811 / 1200 / 1700 dynamic slots decode at 10.5 / 12.9 /
    // 14.7 tok/s; with one, 964 / 1697 decode at 12.2 / 14.9.
    constexpr double evictable = 0.88;
    const int slots = moe_layers > 0
        ? (int)(evictable * cache_gb * 1.0e9 / (slab_sum / moe_layers)) : 0;
    if (slots < 2) return;
    config.full_moe_vram_dynamic_slots = slots;
  }
  if (config.full_moe_ddr_backup_slots <= 0) config.full_moe_ddr_backup_slots = 1;
  if (config.full_moe_ddr_backup_slots >= config.full_moe_vram_dynamic_slots) return;
  config.require_full_moe_residency = true;
  config.full_moe_residency_auto = true;
  // init_host_and_gpu() already copied these two from the config.
  ram_mgr.move_on_promotion = false;
  gpu.topology.reserve_vram_swap_spares = true;
  LOG_INFO("[PRELOAD-DEFAULT] filling VRAM and host RAM with different experts: dynamic VRAM slots=%d, "
           "RAM backups=%d\n", config.full_moe_vram_dynamic_slots, config.full_moe_ddr_backup_slots);
}

// The VRAM cache cannot run the default plan: undo it before anything is loaded.
void EngineRunner::drop_auto_full_residency(const std::string &why) {
  LOG_WARN("[PRELOAD-DEFAULT] cannot fill the evictable VRAM slots (%s); preloading pinned VRAM experts and host RAM "
           "only\n", why.c_str());
  config.require_full_moe_residency = false;
  config.full_moe_residency_auto = false;
  config.full_moe_ddr_backup_slots = 0;
  ram_mgr.move_on_promotion = config.move_on_promotion;
  ram_mgr.bounded_ddr_backups = false;
  g_bounded_swap_stats.enabled = false;
  gpu.topology.reserve_vram_swap_spares = false;
  if (ram_mgr.vram_cache) {
    ram_mgr.vram_cache->on_vram_evict = nullptr;
    ram_mgr.vram_cache->on_vram_promote = nullptr;
    ram_mgr.vram_cache->swap_buffer_deficit = nullptr;
    ram_mgr.vram_cache->release_ddr_backup = nullptr;
    if (config.vram_evict_demote_to_ram)
      ram_mgr.vram_cache->on_vram_evict = [this](const VramEvictNotification &info) {
        ram_mgr.demote_from_vram(engine, info.old_layer, info.old_expert, info.device_ptr, info.bytes, info.gpu_id);
      };
  }
}

std::expected<void, std::string> EngineRunner::apply_graph_tuning() {
  const FullGraphModel *model = engine.family_ops.graph_model;
  const bool cpu_only = config.cpu_only;
  const bool cuda_moe = !cpu_only && !gpu.topology.devices.empty() &&
                        engine.model_file.architecture_config.n_experts > 0;
  engine.cuda_moe_graph_policy_applies = cuda_moe;
  if (!model) {
    engine.graph_ram_register_default = false;
    if (cuda_moe) {
      const auto arch_it = engine.model_file.kv_string.find("general.architecture");
      const std::string architecture =
          arch_it == engine.model_file.kv_string.end() ? "unknown"
                                                       : arch_it->second;
      return std::unexpected(
          "CUDA MoE architecture '" + architecture +
          "' has no registered FullGraphModel adapter; layered CUDA decode is not a supported onboarding path");
    }
    return {};
  }
  engine.graph_ram_register_default =
      model->engine_caps(engine).ram_cache_with_preload;
  const GraphRuntimeTuning tuning = model->runtime_tuning(engine);
  if (tuning.requires_preloaded_ddr_experts &&
      !config.ram_preload_all_experts) {
    if (config.ram_preload_all_experts_explicit) {
      return std::unexpected(
          std::string(model->name()) +
          " graph decode requires ram_preload_all_experts=true; the explicit false value cannot seed its DDR expert arenas");
    }
    config.ram_preload_all_experts = true;
    engine.qwen_ram_preload_all_experts = true;
    LOG_INFO("[GRAPH-TUNING] %s enabled complete DDR expert preload because its decode graph requires host expert arenas\n",
             model->name());
  }
  if (tuning.default_ram_pin_fraction >= 0.0 &&
      !config.pin_ram_fraction_explicit) {
    config.pin_ram_fraction = tuning.default_ram_pin_fraction;
    LOG_INFO("[GRAPH-TUNING] %s RAM pin fraction defaulted to %.0f%%\n",
             model->name(), 100.0 * config.pin_ram_fraction);
  } else if (tuning.default_ram_pin_fraction > 0.0 &&
             config.pin_ram_fraction < 0.5) {
    LOG_WARN("[GRAPH-TUNING] %s explicitly leaves most DDR expert arenas pageable (pin_ram_fraction=%.2f); expert transfer throughput can be much lower\n",
             model->name(), config.pin_ram_fraction);
  }
  if (tuning.default_ram_pinned_budget_gb >= 0.0 &&
      !config.ram_pinned_budget_gb_explicit) {
    config.ram_pinned_budget_gb = tuning.default_ram_pinned_budget_gb;
    LOG_INFO("[GRAPH-TUNING] %s RAM pin budget defaulted to %.1f GiB\n",
             model->name(), config.ram_pinned_budget_gb);
  } else if (tuning.default_ram_pinned_budget_gb > 0.0 &&
             config.ram_pinned_budget_gb <= 0.0) {
    LOG_WARN("[GRAPH-TUNING] %s has no RAM pin budget; pin_ram_fraction cannot provide pinned expert arenas without ram_pinned_budget_gb\n",
             model->name());
  }
  if (model->graph_only() && model->device_expert_layers(engine) <= 0) {
    LOG_WARN("[GRAPH-TUNING] %s has no VRAM expert layers; all routed experts use DDR execution/transfer\n",
             model->name());
  }
  engine.ram_pinned_budget_bytes = static_cast<size_t>(
      config.ram_pinned_budget_gb * 1024.0 * 1024.0 * 1024.0);
  return {};
}

std::expected<void, std::string>
EngineRunner::resolve_cuda_moe_graph_policy(bool final_placement) {
  if (final_placement) {
    engine.cuda_moe_full_graph_decode_required = false;
    engine.cuda_moe_layered_fallback_reason.clear();
    engine.cuda_moe_graph_memory_plan = "not-applicable";
    engine.cuda_moe_graph_device_expert_layers = 0;
    engine.cuda_moe_graph_device_expert_trailing = false;
  }
  const bool cpu_only = config.cpu_only;
  const bool cuda_moe = !cpu_only && !gpu.topology.devices.empty() &&
                        engine.model_file.architecture_config.n_experts > 0;
  engine.cuda_moe_graph_policy_applies = cuda_moe;
  const FullGraphModel *model = engine.family_ops.graph_model;
  if (!model) {
    if (!cuda_moe)
      return {};
    const auto arch_it = engine.model_file.kv_string.find("general.architecture");
    const std::string architecture =
        arch_it == engine.model_file.kv_string.end() ? "unknown"
                                                     : arch_it->second;
    return std::unexpected(
        "CUDA MoE architecture '" + architecture +
        "' has no registered FullGraphModel adapter; layered CUDA decode is not a supported onboarding path");
  }
  if (!cuda_moe)
    return {};

  model->adjust_decode_plan_inputs(engine);
  const GraphMemoryPlan plan = model->plan_decode_memory(engine);
  switch (plan.fit) {
  case GraphMemoryFit::Fits:
    engine.cuda_moe_graph_memory_plan = "fits";
    break;
  case GraphMemoryFit::Insufficient:
    engine.cuda_moe_graph_memory_plan = "insufficient";
    break;
  case GraphMemoryFit::Unsupported:
    engine.cuda_moe_graph_memory_plan = "unsupported";
    if (plan.reason.empty())
      return std::unexpected(std::string(model->name()) +
                             " planner rejected the model topology without a reason");
    return std::unexpected(std::string(model->name()) +
                           " does not support this model topology: " +
                           plan.reason);
  case GraphMemoryFit::Unknown:
    engine.cuda_moe_graph_memory_plan = "unknown";
    break;
  }
  if (plan.device_expert_layers >= 0) {
    engine.cuda_moe_graph_device_expert_layers = plan.device_expert_layers;
    engine.cuda_moe_graph_device_expert_trailing =
        plan.device_expert_trailing;
  }

  if (plan.fit == GraphMemoryFit::Insufficient) {
    if (plan.reason.empty() || plan.required_device_bytes == 0 ||
        plan.available_device_bytes == 0 ||
        plan.required_device_bytes <= plan.available_device_bytes) {
      return std::unexpected(
          std::string(model->name()) +
          " planner reported insufficient graph memory without a concrete required>available byte plan and reason; refusing layered fallback");
    }
    const bool strict_graph_preflight =
        zeromoe::graphsettings::active_settings().diag.preflight_strict.value != 0;
    const bool cluster_requires_graph = engine.cluster_layer_hi > 0 ||
        engine.cluster_layer_lo != 0 || engine.cluster_split_layer > 0;
    if (model->graph_only() || strict_graph_preflight || cluster_requires_graph) {
      const std::string policy = cluster_requires_graph
          ? " cluster execution requires a graph and cannot fall back"
          : model->graph_only() ? " is graph-only and cannot fall back"
          : " strict graph preflight forbids layered fallback";
      return std::unexpected(
          std::string(model->name()) + policy +
          " for an insufficient full-graph memory plan: " + plan.reason);
    }
    engine.cuda_moe_layered_fallback_reason = plan.reason;
    LOG_WARN("[MOE-GRAPH-POLICY] family=%s policy=memory-fallback memory_plan=insufficient required_vram_bytes=%zu available_vram_bytes=%zu reason=%s\n",
             model->name(), plan.required_device_bytes,
             plan.available_device_bytes, plan.reason.c_str());
    return {};
  }

  if (plan.fit == GraphMemoryFit::Fits &&
      (plan.required_device_bytes == 0 || plan.available_device_bytes == 0 ||
       plan.required_device_bytes > plan.available_device_bytes)) {
    return std::unexpected(
        std::string(model->name()) +
        " planner reported graph memory fits without a valid required<=available byte plan");
  }

  // Unknown is fail-closed. A family may authorize layered execution only
  // when its graph memory planner explicitly reports insufficient capacity.
  engine.cuda_moe_full_graph_decode_required = true;
  if (!model->enabled(engine, ModelGraphPhase::Decode)) {
    return std::unexpected(
        std::string(model->name()) +
        " is a CUDA MoE family, but graph decode is disabled and no memory planner authorized layered fallback");
  }
  LOG_INFO("[MOE-GRAPH-POLICY] family=%s policy=required memory_plan=%s required_vram_bytes=%zu available_vram_bytes=%zu\n",
           model->name(), engine.cuda_moe_graph_memory_plan.c_str(),
           plan.required_device_bytes, plan.available_device_bytes);
  return {};
}

std::expected<void, std::string> EngineRunner::run() {
  if (auto result = apply_engine_config(); !result)
    return result;
  if (auto result = init_host_and_gpu(); !result)
    return result;
  if (auto result = load_model(); !result)
    return result;
  if (auto result = resolve_cuda_moe_graph_policy(); !result)
    return result;
  apply_expert_preload_default();
  if (auto result = apply_graph_tuning(); !result)
    return result;
  if (auto result = resolve_cuda_moe_graph_policy(); !result)
    return result;
  if (auto result = plan_expert_cache(); !result)
    return result;
  if (auto result = setup_vram_expert_cache(); !result)
    return result;
  if (auto result = offload_dense_tensors(); !result)
    return result;
  if (auto result = init_ram_tier(); !result)
    return result;
  if (config.live_telemetry) {
    live_sampler.start(engine, gpu.topology, ram_mgr);
    if (gpu.dense_pool)  // allocated before the channel existed
      zeromoe::live::claim(gpu.dense_pool, gpu.device_id, zeromoe::live::Region::Dense, gpu.dense_pool_cap);
  }
  if (auto result = validate_expert_placement(); !result)
    return result;
  if (const FullGraphModel *model = engine.family_ops.graph_model;
      model && model->plan_decode_memory_after_placement()) {
    if (auto result = resolve_cuda_moe_graph_policy(true); !result)
      return result;
  }
  if (auto result = preload_experts(); !result)
    return result;
  if (auto result = start_workers(); !result)
    return result;
  live_sampler.ready();
  const bool range_driver = !config.cluster_boundary_out.empty() || !config.cluster_boundary_in.empty();
  std::expected<void, std::string> serve_result =
      std::unexpected(std::string("request did not run"));
  try {
    serve_result = !config.cluster_serve.empty()     ? run_net_worker()
                   : !config.cluster_connect.empty() ? run_net_master()
                   : range_driver                    ? run_range_driver()
                   : config.serve_api                ? run_api()
                                                     : run_repl();
  } catch (const std::exception &ex) {
    serve_result = std::unexpected(std::string("request failed: ") + ex.what());
  } catch (...) {
    serve_result = std::unexpected(std::string("request failed: unknown exception"));
  }
  if (!serve_result)
    request_failure = serve_result.error();
  if (auto result = shutdown_and_report(); !result)
    return result;
  return {};
}

std::expected<void, std::string> EngineRunner::apply_engine_config() {
  try {
    dsv41_trace::configure(config.deepseek_trace_dir,
                           config.deepseek_trace_layer,
                           config.deepseek_trace_pos);
  } catch (const std::exception &e) {
    return std::unexpected(e.what());
  }
  if (!config.graph_settings.empty() || !config.graph_cli_settings.empty()) {
#if !defined(ZEROMOE_USE_GGML_CUDA)
    return std::unexpected(
        "graph_* settings require a CUDA build (this binary is CPU-only)");
#endif
    if (config.cpu_only)
      return std::unexpected("graph_* settings require CUDA graph execution, not CPU-only mode");
  }
  try {
    zeromoe::graphsettings::configure_settings(config.graph_settings,
                                               config.graph_cli_settings);
  } catch (const std::exception &e) {
    return std::unexpected(e.what());
  }
  engine.drop_expert_pages = config.drop_pages;
  engine.unpacked_expert_format = config.unpacked_expert_format;
  engine.prefill_warm_via_prefetcher = config.prefill_warm_via_prefetcher;
  engine.qwen_ram_preload_all_experts = config.ram_preload_all_experts;
  engine.qwen4exp_graph_expert_vram_budget_gb =
      config.qwen4exp_graph_expert_vram_budget_gb;
  engine.qwen4exp_graph_pin_file = config.pin_file;
  engine.qwen4exp_prefill_graph_pin_file = config.prefill_pin_file;
  engine.qwen4exp_option_b_layer = config.qwen4exp_option_b_layer;
  engine.qwen4exp_option_b_top_n = config.qwen4exp_option_b_top_n;
  engine.qwen4exp_option_b_min_coverage =
      config.qwen4exp_option_b_min_coverage;
  engine.qwen4exp_option_b_right_size_top_n =
      config.qwen4exp_option_b_right_size_top_n;
  engine.qwen4exp_option_b_global_top_k =
      config.qwen4exp_option_b_global_top_k;
  engine.qwen4exp_option_b_global_top_k_auto =
      config.qwen4exp_option_b_global_top_k_auto;
  engine.prefill_batch_tokens = config.prefill_batch_tokens;
  engine.cluster_split_layer = config.cluster_split_layer;
  engine.cluster_layer_lo = config.cluster_layer_lo;
  engine.dsv41_prompt_skip = config.deepseek_prompt_skip || config.deepseek_prompt_skip_closure;
  engine.dsv41_prompt_skip_closure = config.deepseek_prompt_skip_closure;
  engine.cluster_layer_hi = config.cluster_layer_hi;
  engine.expert_repin = config.expert_repin;
  engine.expert_repin_swaps = config.expert_repin_swaps;
  engine.expert_repin_min_hits = config.expert_repin_min_hits;
  ExpertLocation::freq_bonus_ticks_value = (uint64_t)std::max(0, config.expert_evict_freq_bonus);
  engine.capture_prefill_usage =
      !config.prefill_pin_file.empty() && !config.freeze_usage_stats;
  engine.ignore_eos = config.ignore_eos;
  engine.log_prompts_dir = config.log_prompts_dir;
  engine.qwen4exp_decode_cpu_threads = config.qwen4exp_decode_cpu_threads;
  engine.omp_max_threads = config.omp_max_threads;
  engine.free_dense_host_copies = config.free_dense_host_copies;
  if (engine.omp_max_threads <= 0) {
#ifdef _OPENMP
    engine.omp_max_threads = std::max(1, omp_get_max_threads());
#else
    const unsigned hw = std::thread::hardware_concurrency();
    engine.omp_max_threads = std::max(1, static_cast<int>(hw) - 2);
#endif
  }
  engine.qwen4exp_option_b_global_floor_per_layer =
      config.qwen4exp_option_b_global_floor_per_layer;
  engine.qwen4exp_option_b_config_layer = config.qwen4exp_option_b_layer;
  engine.qwen4exp_option_b_config_layers =
      config.qwen4exp_option_b_selected_layers;
  engine.qwen4exp_option_b_max_layers = config.qwen4exp_option_b_max_layers;
  engine.qwen4exp_option_b_fill_vram = config.qwen4exp_option_b_fill_vram;
  engine.qwen4exp_option_b_concentrated_only =
      config.qwen4exp_option_b_concentrated_only;
  engine.qwen4exp_option_b_stage_expert =
      config.qwen4exp_option_b_stage_expert;
  engine.qwen4exp_option_b_stage_count =
      config.qwen4exp_option_b_stage_count;
  qwen4exp_full_graph_configure(config.qwen4exp_full_graph,
                                config.qwen4exp_full_graph_decode,
                                config.qwen4exp_prefill_state_handoff);
  engine.qwen4exp_sparse_attention = config.qwen4exp_sparse_attention;
  ram_mgr.configured_total_experts =
      std::max(0, config.ram_cache_total_experts);
  // Must be set BEFORE the [PIN] preload block below -- that's where the
  // bulk of the RAM tier's slabs are first allocated, and each slab is
  // pinned exactly once at its own allocation (ensure_slab_capacity).
  // Setting it later would silently leave every preloaded slab pageable.
  engine.ram_pinned_budget_bytes =
      (size_t)(config.ram_pinned_budget_gb * 1024.0 * 1024.0 * 1024.0);
  if (config.ram_pinned_budget_gb > 0.0) {
    LOG_STREAM_INFO()
        << "[CONFIG] RAM slab persistent pin budget: "
        << config.ram_pinned_budget_gb
        << " GB of host_ram_gb=" << config.host_ram_gb
        << " -- slabs are cudaHostRegister'd once at "
           "allocation so upload_expert_active_async's DMA can overlap compute "
           "(see ram_pinned_budget_gb's own comment). Pinned pages are never "
           "reclaimable by the kernel; raise this deliberately, not "
           "wholesale.\n";
    LOG_STREAM_INFO()
        << "[CONFIG] RAM pin eager pre-registration (extends Tier 3's own "
           "ranking-informed preload further down its real candidate list when "
           "budget remains, single-threaded, before any request is timed -- "
           "see "
           "ram_pin_eager_preregister's own comment): "
        << (config.ram_pin_eager_preregister ? "ON" : "off") << "\n";
  }
  const std::string &mode = config.decode_async_prewarm_mode;
  engine.decode_async_prewarm = mode == "sync" || mode == "async";
  engine.decode_async_prewarm_max_batch = config.decode_async_prewarm_max_batch;
  engine.decode_async_prewarm_nonblocking = mode == "async";
  engine.dsv41_miss_upload_device = config.deepseek_miss_upload_device;
  engine.dsv41_decode_upload_eft = config.deepseek_decode_upload_eft;
  engine.dsv41_decode_cpu_reuse_window = config.deepseek_decode_cpu_reuse_window;
  engine.dsv41_decode_cpu_admission = config.deepseek_decode_cpu_admission;
  engine.dsv41_decode_cpu_admission_min_misses =
      config.deepseek_decode_cpu_admission_min_misses;
  engine.dsv41_decode_cpu_admission_copies_per_token =
      config.deepseek_decode_cpu_admission_copies_per_token;
  engine.dsv41_decode_profile_tags = config.deepseek_decode_profile_tags;
  engine.dsv41_decode_cpu_early_submit = config.deepseek_decode_cpu_early_submit;
  engine.dsv41_decode_prefetch_predict = config.deepseek_decode_prefetch_predict;
  engine.dsv41_decode_prefetch_layers = config.deepseek_decode_prefetch_layers;
  engine.dsv41_prefill_expert_rounds = config.deepseek_prefill_expert_rounds;
  engine.dsv41_prefill_helper_slots = config.deepseek_prefill_helper_slots;
  engine.dsv41_kv_window_format = zeromoe::dsv41::kv_format_from_name(config.dsv41_kv_window_format.c_str());
  engine.dsv41_kv_compressed_format = zeromoe::dsv41::kv_format_from_name(config.dsv41_kv_compressed_format.c_str());
  engine.dsv41_kv_index_format = zeromoe::dsv41::kv_format_from_name(config.dsv41_kv_index_format.c_str());
  engine.dsv41_prefill_graph_staging_slots = config.deepseek_prefill_graph_staging_slots;
  engine.dsv41_prefill_graph_attn_sub = config.deepseek_prefill_graph_attn_sub;
  engine.dsv41_prefill_graph_moe_sub = config.deepseek_prefill_graph_moe_sub;
  engine.dsv41_prefill_read_ahead = config.deepseek_prefill_read_ahead;
  engine.dsv41_cpu_lane_threads = config.deepseek_cpu_lane_threads;
  engine.inkling_draft_checkpoint = config.inkling_draft_checkpoint;
  engine.inkling_expert_placement = config.inkling_expert_placement;
  {
    // "auto": split DDR misses between the CPU lane and uploads when the lane is on, else upload every miss.
    const std::string &want = config.deepseek_v41_decode_moe_strategy;
    const bool cpu_lane = zeromoe::graphsettings::active_settings().tun.cache_moe_cpu_cold_decode.value != 0;
    const int strategy = want == "cpu" ? 1 : want == "split" ? 2 : want == "auto" && cpu_lane ? 2 : 0;
    engine.dsv41_decode_moe_miss_strategy.store(strategy, std::memory_order_relaxed);
  }
  engine.dsv41_strategy_test_isolation =
      config.deepseek_v41_strategy_test_isolation;
  engine.cpu_offload_max_experts = config.cpu_offload_max_experts;
  engine.prefill_retention_decay = config.prefill_retention_decay;
  engine.prefill_hint_order_by_earliest_token =
      config.prefill_hint_order_by_earliest_token;
  engine.pilot_widen_all_tokens = config.pilot_widen_all_tokens;
  engine.prefetch_widen_all_tokens = config.prefetch_widen_all_tokens;
  engine.attn_qabsorb_gpu = config.attn_qabsorb_gpu;
  engine.attn_qabsorb_gpu_max_vram_gb = config.attn_qabsorb_gpu_max_vram_gb;
  engine.attn_score_gpu = config.attn_score_gpu;
  engine.qwen4exp_gdn_conv_gpu = config.qwen4exp_gdn_conv_gpu;
  engine.qwen4exp_router_pilot = config.qwen4exp_router_pilot;
  engine.qwen4exp_router_pilot_k = config.qwen4exp_router_pilot_k;
  engine.qwen4exp_router_pilot_prefetch = config.qwen4exp_router_pilot_prefetch;
  engine.qwen4exp_router_pilot_prefetch_k =
      config.qwen4exp_router_pilot_prefetch_k;
  engine.qwen4exp_router_pilot_prefetch_exclude_layers =
      config.qwen4exp_router_pilot_prefetch_exclude_layers;
  engine.qwen4exp_router_pilot_predict_layers =
      config.qwen4exp_router_pilot_predict_layers;
  engine.qwen4exp_router_pilot_skip_fully_cached =
      config.qwen4exp_router_pilot_skip_fully_cached;
  engine.qwen4exp_router_pilot_skip_prefetch_excluded_layers =
      config.qwen4exp_router_pilot_skip_prefetch_excluded_layers;
  engine.qwen4exp_decode_ggml_moe = config.qwen4exp_decode_ggml_moe;
  engine.qwen4exp_decode_device_hc = config.qwen4exp_decode_device_hc;
  engine.qwen4exp_decode_batch_stage = config.qwen4exp_decode_batch_stage;
    engine.qwen4exp_cpu_ggml_moe = config.qwen4exp_cpu_ggml_moe;
  engine.qwen4exp_cpu_strided_grouped =
      config.qwen4exp_cpu_strided_grouped;
  engine.qwen4exp_cpu_fused_grouped = config.qwen4exp_cpu_fused_grouped;
  engine.qwen4exp_cpu_gpu_overlap = config.qwen4exp_cpu_gpu_overlap;
  engine.qwen4exp_cpu_gpu_overlap_max_layers =
      config.qwen4exp_cpu_gpu_overlap_max_layers;
  engine.qwen4exp_cpu_shared_device = config.qwen4exp_cpu_shared_device;
  engine.qwen4exp_cpu_offload = config.qwen4exp_cpu_offload;
  engine.qwen4exp_cpu_offload_layers = config.qwen4exp_cpu_offload_layers;
  std::sort(engine.qwen4exp_cpu_offload_layers.begin(),
            engine.qwen4exp_cpu_offload_layers.end());
  engine.qwen4exp_cpu_offload_layers.erase(
      std::unique(engine.qwen4exp_cpu_offload_layers.begin(),
                  engine.qwen4exp_cpu_offload_layers.end()),
      engine.qwen4exp_cpu_offload_layers.end());
  engine.qwen4exp_cpu_offload_ring_slots =
      config.qwen4exp_cpu_offload_ring_slots;
  engine.qwen4exp_gpu_stage_enabled = config.qwen4exp_gpu_stage_enabled;
  engine.qwen4exp_cold_gpu_assist_slots = config.qwen4exp_cold_gpu_assist_slots;
  engine.qwen4exp_gpu_stage_layers = config.qwen4exp_gpu_stage_layers;
  std::sort(engine.qwen4exp_gpu_stage_layers.begin(),
            engine.qwen4exp_gpu_stage_layers.end());
  engine.qwen4exp_gpu_stage_layers.erase(
      std::unique(engine.qwen4exp_gpu_stage_layers.begin(),
                  engine.qwen4exp_gpu_stage_layers.end()),
      engine.qwen4exp_gpu_stage_layers.end());
  engine.qwen4exp_track_router_usage = config.qwen4exp_track_router_usage;
  LOG_INFO("[CONFIG] qwen4exp_track_router_usage=%s\n",
           engine.qwen4exp_track_router_usage ? "true" : "false");
  {
    const std::string &mode = config.expert_promotion;
    const bool mtp_graph = config.mtp_graph && config.mtp_enabled;
    engine.qwen4exp_expert_promotion = zeromoe::graph::resolve_expert_promotion_mode(mode, mtp_graph);
    static const char *const level_names[] = {"off", "observe", "on"};
    LOG_INFO("[EXPERT-PROMOTION] expert_promotion=%s, graph-native MTP %s -> %s\n", mode.c_str(),
             mtp_graph ? "on" : "off", level_names[engine.qwen4exp_expert_promotion]);
  }
  engine.glm5next_kda_gpu = config.glm5next_kda_gpu;
  engine.glm5next_router_gpu = config.glm5next_router_gpu;
  engine.glm5next_moe_prefill_gpu = config.glm5next_moe_prefill_gpu;
  engine.glm5next_dense_prefill_fusion = config.glm5next_dense_prefill_fusion;
  engine.mtp_enabled = config.mtp_enabled;
  engine.mtp_graph_native = config.mtp_graph && config.mtp_enabled;
  engine.qwen4exp_wide_export = engine.mtp_graph_native;
  engine.mtp_draft_device = config.mtp_draft_device;
  engine.dflash2_config_path = config.dflash2_config_path;
  engine.spec_follow_tokens = config.spec_follow_tokens;
  engine.spec_follow_dump = config.spec_follow_dump;
  engine.mtp_draft_tokens = config.mtp_draft_tokens;
  engine.dflash2_enabled = config.dflash2_enabled;
  engine.dflash2_model_path = config.dflash2_model_path;
  engine.dflash2_vocab = config.dflash2_vocab;
  engine.dflash2_weights = config.dflash2_weights;
  engine.dflash2_gate = config.dflash2_gate;
  engine.mtp_gate = config.mtp_gate;
  engine.prompt_cache = config.prompt_cache;
  return {};
}

std::expected<void, std::string> EngineRunner::init_host_and_gpu() {
  static MemoryGuard g_mem_guard;
  if (config.mem_guard)
    g_mem_guard.start(config.mem_guard_warn_mb, config.mem_guard_stop_mb,
                    config.mem_guard_poll_ms,
                    config.mem_guard_swapout_mib_s);
  // Graph-owned expert arenas and the legacy RAM-tier slabs are allocated by
  // different subsystems.  Configure one process-wide admission ceiling so
  // a graph source allocation cannot silently sit outside host_ram_gb.  For
  // host_ram_gb=0, resolve the same 88%-of-currently-available policy used
  // by RAMSafetyManager; this is only an admission ceiling, while the
  // background watchdog still protects the live low-water mark.
  size_t host_budget_bytes = 0;
  if (config.host_ram_gb > 0.0) {
    const double bytes = config.host_ram_gb * 1.0e9;
    host_budget_bytes = bytes >= (double)SIZE_MAX ? SIZE_MAX : (size_t)bytes;
  } else {
    const long available_mb = MemoryGuard::read_available_mb();
    if (available_mb > 0)
      host_budget_bytes =
          (size_t)((double)available_mb * 1024.0 * 1024.0 * 0.88);
  }
  MemoryGuard::configure_host_budget(host_budget_bytes);
  LOG_STREAM_INFO()
      << "[MEM-GUARD] shared host admission budget: "
      << (host_budget_bytes > 0
              ? std::to_string((double)host_budget_bytes / 1.0e9) + " GB"
              : "unbounded (automatic budget unavailable)")
      << "\n";
  engine.attn_score_gpu_max_vram_gb = config.attn_score_gpu_max_vram_gb;
  engine.attn_score_gpu_max_context = config.attn_score_gpu_max_context;
  engine.dsv4_score_gpu = config.dsv4_score_gpu;
  engine.dsv4_score_gpu_max_vram_gb = config.dsv4_score_gpu_max_vram_gb;
  ram_mgr.configured_ram_gb = config.host_ram_gb;
  ram_mgr.promote_hit_threshold = (uint32_t)config.promote_hit_threshold;
  ram_mgr.reactive_promote_gpu1_every_n = config.reactive_promote_gpu1_every_n;
  ram_mgr.pin_threshold = (uint32_t)std::max(0, config.pin_threshold);
  ram_mgr.expert_fetch_threads = std::max(1, config.expert_fetch_threads);
  ram_mgr.move_on_promotion =
      (config.require_full_moe_residency ||
       config.deepseek_v41_strategy_test_isolation)
          ? false
          : config.move_on_promotion;
  if (config.require_full_moe_residency)
    LOG_INFO("[FULL-RESIDENCY] DDR source copies are retained during VRAM promotion\n");
  else if (config.deepseek_v41_strategy_test_isolation)
    LOG_INFO("[DSV41-STRATEGY] DDR manifest sources are retained during VRAM promotion\n");
  ram_mgr.ram_copy_reclaim_threshold = config.ram_copy_reclaim_threshold;
  ram_mgr.disk_batch_padding = config.disk_batch_padding;
  ram_mgr.disk_batch_padding_target = config.disk_batch_padding_target;
  ram_mgr.disk_batch_padding_evict_dup = config.disk_batch_padding_evict_dup;
  gpu.topology.active_layer_promote_threshold =
      std::max(1, config.active_layer_promote_hit_threshold);

  gpu.topology.speculative_active_layer_fill = config.speculative_promote_to_active_layer;
  gpu.topology.reserve_vram_swap_spares = config.require_full_moe_residency;
  // The CUDA runtime reports all physical adapters, but the TOML's
  // [[gpus]] list is an explicit allocation allow-list. Without passing it
  // into the topology, a GPU omitted from a single-GPU profile was still
  // auto-assigned as an ExpertVault and received a large expert pool.
  gpu.topology.configured_device_ids.clear();
  for (const auto &gc : config.gpus)
    gpu.topology.configured_device_ids.push_back(gc.device_id);
  if (config.dense_gpu_idx >= 0) {
    gpu.device_id = config.gpus[config.dense_gpu_idx].device_id;
    // REAL BUG FIX: gpu.device_id above was being set correctly here,
    // then IMMEDIATELY overwritten by CudaManager::initialize() one
    // line into gpu.initialize() below, with whatever
    // GpuTopology::assign_roles()'s SM-architecture/VRAM auto-detect
    // heuristic picked -- assign_roles() took no parameters and had
    // no way to know a config preference even existed, so a user's
    // explicit role="dense" on the OLDER-architecture GPU was silently
    // discarded every time (confirmed on a real run: TOML said the
    // 3090 was dense/CoreEngine, but "[GPU] Hardware Profile" showed
    // the newer-arch 5060 Ti as CoreEngine instead). Plumbing the same
    // device_id through to forced_core_device_id lets assign_roles()
    // actually honor it.
    gpu.topology.forced_core_device_id =
        config.gpus[config.dense_gpu_idx].device_id;
  }
  if (!gpu.initialize()) {
    return std::unexpected("Failed to initialize GPU subsystem");
  }
  gpu.set_dense_async_copies(config.dense_async_copies);
  gpu.report_vram_usage("after gpu.initialize()");
  engine.gpu = &gpu; // give the forward path access to dense GPU dispatch
  // Captured separately (not read back via engine.gpu) so StreamingEngine's
  // destructor can free its own device-resident buffers (resident_layers'
  // device_ptr, d_Lc/d_Rc/d_Lc_q4/d_Rc_q4, d_hidden) correctly regardless
  // of whether `gpu` (declared before `engine` above) has already been
  // destroyed by the time engine's destructor runs.
  engine.gpu_device_id = gpu.get_core_device();
  return {};
}
