// EngineRunner phases: plan_expert_cache, setup_vram_expert_cache.
// Split from the former run_engine() in src/main.cpp; bodies are unchanged except where
// a former local became an EngineRunner member of the same name.
#include "engine_runner.hpp"
#include "graph_config.hpp"
#include "graph_settings_global.hpp"
#include "ggml_bailingmoe3_graph.hpp"
#include "ggml_mimo2_graph.hpp"
#include <numeric>

// True when the GLM full graph (glm5next implementation) is the active execution path of this engine's family.
static bool glm_graph_in_use(const StreamingEngine &engine) {
  const ModelFamily f = engine.family_ops.family;
  if (f == ModelFamily::GLM5NEXT)
    return glm5next_full_graph_enabled();
  const FullGraphModel *m = engine.family_ops.graph_model;
  return f == ModelFamily::GLM_DSA && m &&
         (m->enabled(engine, ModelGraphPhase::Prefill) || m->enabled(engine, ModelGraphPhase::Decode));
}

// What the family's graph asks of cache sizing (defaults off; see GraphEngineCaps).
static GraphEngineCaps graph_engine_caps(const StreamingEngine &engine) {
  const FullGraphModel *model = engine.family_ops.graph_model;
  return model ? model->engine_caps(engine) : GraphEngineCaps{};
}

std::expected<void, std::string> EngineRunner::plan_expert_cache() {
  // --- Multi-GPU memory planning (from optimize.md) ---
  auto &cfg = engine.model_file.architecture_config;

  // Allocate expert VRAM cache on vault GPU(s)
  // The optional GLM NextN/MTP block is a real streamed MoE layer too.
  // Use the cache topology populated by graph_initializer rather than only
  // the target trunk, so its per-layer geometry is sized consistently.
  cache_layers = static_cast<int>(engine.layers_experts.size());
  expert_layer_slab_bytes.assign((size_t)std::max(0, cache_layers),
                                 0);
  expert_layer_slot_alignments.assign((size_t)std::max(0, cache_layers),
                                      1);
  if (cfg.n_experts > 0 && cfg.moe_inter > 0) {
    // Real per-expert byte size, accounting for each projection's own quant
    // type (e.g. GLM-5.2 UD ships gate/up=Q2_K, down=Q3_K — a flat "2-bit
    // guess" undersizes the slab by ~45% and causes VRAM cache corruption /
    // OOB reads once an expert is promoted). GpuTopology uses ONE uniform
    // slot size for the entire VRAM pool across every layer, but "Dynamic"
    // GGUF quantization (e.g. Unsloth UD) can use a DIFFERENT quant type
    // per layer — so sizing from just the first MoE layer found can still
    // undersize the pool for a later, bigger-quant layer. Scan every MoE
    // layer and take the max.
    for (int l = cfg.first_dense; l < cache_layers; ++l) {
      const size_t raw_layer_bytes = engine.compute_expert_slab_bytes(l);
      // The compact pool is still laid out in byte-addressable VRAM,
      // but 4 KiB region padding keeps every following slot/page base
      // aligned for future direct GPU/file transfers. Explicit
      // full-layer prefix regions additionally need a stride that is a
      // whole number of quantization rows so GGML's MUL_MAT_ID can view
      // the resident slots without a repack. Ordinary compact regions
      // retain the smaller 4 KiB-only layout.
      constexpr size_t COMPACT_REGION_ALIGNMENT = 4096;
      size_t layer_slot_bytes = raw_layer_bytes;
      size_t layer_slot_alignment = 1;
      if (layer_slot_bytes > 0) {
        size_t slot_alignment = COMPACT_REGION_ALIGNMENT;
        // The GLM5NEXT/Ling full graphs alias resident slots as MUL_MAT_ID
        // views for ANY layer with hot experts, so every layer needs a
        // row-aligned slot stride, not just the full-layer prefix.  The
        // DeepSeek cache-backed graph has the same requirement.
        const bool graph_cache_rows =
            graph_engine_caps(engine).aliases_vram_cache;
        const bool dsv41_graph_rows =
            engine.family_ops.family == ModelFamily::DeepSeek_V41 &&
            (zeromoe::graphsettings::active_settings().tun.cache_moe_graph.value != 0 ||
             zeromoe::graphsettings::active_settings().tun.cache_moe_decode.value != 0);
        if (config.vram_cache_full_layer_prefix > l || graph_cache_rows ||
            dsv41_graph_rows) {
          const size_t row_alignment =
              engine.expert_cache_layer_stride_alignment(l);
          if (row_alignment == SIZE_MAX) {
            LOG_STREAM_WARN()
                << "[GPU] Full-layer cache row alignment overflow at layer "
                << l << "; leaving the 4 KiB compact stride\n";
          } else if (row_alignment > 1) {
            // The direct-view path needs row alignment and CUDA's 16-byte
            // base/stride alignment. Do not take the LCM with 4096 here: for
            // IQ formats that can be tens of MiB per expert. The extra
            // 16-byte factor is small and keeps every compact region base
            // valid after the previous layer's slots are laid out.
            constexpr size_t view_alignment = 16;
            const size_t factor =
                view_alignment / std::gcd(row_alignment, view_alignment);
            if (row_alignment > SIZE_MAX / factor) {
              LOG_STREAM_WARN()
                  << "[GPU] Compact layer " << l
                  << " row/16-byte stride alignment overflow; retaining the "
                     "4 KiB region stride\n";
            } else {
              slot_alignment = row_alignment * factor;
            }
          }
        }
        const size_t rem = layer_slot_bytes % slot_alignment;
        if (rem != 0 && layer_slot_bytes <= SIZE_MAX - (slot_alignment - rem)) {
          layer_slot_bytes += slot_alignment - rem;
        }
        layer_slot_alignment = slot_alignment;
      }
      expert_layer_slab_bytes[(size_t)l] = layer_slot_bytes;
      expert_layer_slot_alignments[(size_t)l] = layer_slot_alignment;
      expert_slab_bytes = std::max(expert_slab_bytes, raw_layer_bytes);
    }
    const size_t stride_alignment = engine.expert_cache_stride_alignment();
    const auto largest_layer = std::max_element(expert_layer_slab_bytes.begin(),
                                                expert_layer_slab_bytes.end());
    const size_t max_layer_stride = largest_layer == expert_layer_slab_bytes.end()
                                        ? 0 : *largest_layer;
    const auto &tuning = zeromoe::graphsettings::active_settings().tun;
    const bool dsv41_graph_cache =
        engine.family_ops.family == ModelFamily::DeepSeek_V41 &&
        (tuning.cache_moe_graph.value || tuning.cache_moe_decode.value);
    // A slot shared by all layers must be padded to the row-size LCM of every
    // layer's quant types. On mixed-quant (UD) files that LCM can be
    // gigabytes (DeepSeek V4.1 Flash UD-IQ2_XXS: 22 GB for a 12 MB expert),
    // so check it before any shared pool is sized.
    const bool shared_stride_excessive =
        zeromoe::shared_slot_stride_excessive(expert_slab_bytes,
                                              stride_alignment);
    if (shared_stride_excessive) {
      LOG_STREAM_WARN()
          << "[GPU] Mixed-quant expert rows: a slot shared by all layers would "
             "need "
          << (stride_alignment == SIZE_MAX
                  ? std::string("an overflowing")
                  : std::to_string(zeromoe::padded_slot_stride(
                        expert_slab_bytes, stride_alignment)))
          << " bytes (row LCM " << stride_alignment << ") for a "
          << expert_slab_bytes
          << "-byte expert (limit " << zeromoe::kMaxSharedSlotPaddingFactor
          << "x). DeepSeek sizes its slots per layer; any other pool "
             "allocated at the shared stride wastes this padding per slot\n";
    }
    // Compact graph views use each layer's own row stride. Keep one shared
    // model-wide pool for strategy-isolation runs, which compare miss modes
    // against a fixed shared reserve, unless the shared stride is excessive.
    dsv41_layer_local_staging =
        dsv41_graph_cache && max_layer_stride > 0 &&
        (!config.deepseek_v41_strategy_test_isolation ||
         shared_stride_excessive);
    if (dsv41_layer_local_staging && shared_stride_excessive &&
        config.deepseek_v41_strategy_test_isolation) {
      LOG_STREAM_WARN()
          << "[DSV41-CACHE-GRAPH] deepseek_v41_strategy_test_isolation: the "
             "shared dynamic pool cannot hold this file's mixed-quant layers; "
             "its "
          << config.full_moe_vram_dynamic_slots
          << " dynamic slots are reserved per layer instead\n";
    }
    if (dsv41_layer_local_staging) {
      expert_slab_bytes = max_layer_stride;
      LOG_INFO("[DSV41-CACHE-GRAPH] layer-local staging: max stride=%zu bytes; "
               "model-wide row alignment=%zu bytes\n",
               max_layer_stride, stride_alignment);
    } else if (expert_slab_bytes > 0 &&
        engine.family_ops.family == ModelFamily::GLM_DSA &&
        !glm_graph_in_use(engine)) {
      // GLM_DSA dispatches one layer/expert at a time. It never exposes
      // active-layer slots as a zero-copy GGML MUL_MAT_ID tensor view, so
      // the model-wide LCM of every quantized projection's row size is not
      // required here. On GLM-5.3 UD-IQ2_M that LCM was 216 MB: applying it
      // to 256 active-layer slots requested 55.4 GB on the 3090 and silently
      // removed its promotion pool. 4 KiB slot alignment is sufficient for
      // the layered CUDA execution path; keep row-compatible padding for the
      // graph families below.
      constexpr size_t layered_slot_alignment = 4096;
      const size_t rem = expert_slab_bytes % layered_slot_alignment;
      if (rem != 0 &&
          expert_slab_bytes <= SIZE_MAX - (layered_slot_alignment - rem)) {
        expert_slab_bytes += layered_slot_alignment - rem;
      }
      LOG_STREAM_INFO() << "[GPU] Expert staging/legacy stride: "
                        << expert_slab_bytes
                        << " bytes (GLM_DSA layered path, 4 KiB aligned; "
                        << "skipped graph row alignment " << stride_alignment
                        << ")\n";
    } else if (expert_slab_bytes > 0 && stride_alignment > 1 &&
               stride_alignment != SIZE_MAX) {
      // The direct resident-layer GGML view uses the cache's physical slot
      // stride as quantized tensor nb[2].  Graph families that expose these
      // slots as zero-copy MUL_MAT_ID views need whole-row alignment for every
      // routed projection, including mixed IQ formats.
      const size_t rem = expert_slab_bytes % stride_alignment;
      if (rem != 0)
        expert_slab_bytes += stride_alignment - rem;
      LOG_STREAM_INFO() << "[GPU] Expert staging/legacy stride: "
                        << expert_slab_bytes
                        << " bytes (row-compatible alignment "
                        << stride_alignment
                        << "; compact per-layer VRAM regions use their own 4 "
                           "KiB-padded sizes)\n";
    } else if (stride_alignment == SIZE_MAX) {
      LOG_STREAM_WARN() << "[GPU] Expert cache row alignment overflow; "
                        << "disabling zero-repack stride adjustment\n";
    }
  }
  // MTP never turns the full graph off: speculation is graph-native only (Qwen4Exp graph MTP, the GLM-DSA cluster
  // NextN pipeline); engine_runner_model.cpp refuses MTP for anything else.
  const FullGraphModel *graph_model = engine.family_ops.graph_model;
  // Graph mode owns startup-time resources when either phase is graph-backed.
  // In particular, GLM can intentionally keep batched prefill on the legacy
  // path while using the reusable full graph for single-token decode; still
  // prepare its shared-cache references and reusable host source here.
  graph_mode =
      graph_model != nullptr &&
      (graph_model->enabled(engine, ModelGraphPhase::Prefill) ||
       graph_model->enabled(engine, ModelGraphPhase::Decode));
  // Full-graph host-resident expert layers use fixed-stride DDR arenas when
  // ram_preload_all_experts is enabled. GLM also aliases its usage-ranked
  // resident experts in the existing VRAM cache; other graph families retain
  // their own source-ownership policy behind the explicit environment flag.
  graph_ram_cache =
      graph_mode &&
      (zeromoe::graphsettings::active_settings().tun.full_graph_use_ram_cache.value != 0 ||
       (graph_engine_caps(engine).ram_cache_with_preload &&
        config.ram_preload_all_experts) ||
       (engine.family_ops.family == ModelFamily::Qwen4Exp &&
        config.ram_preload_all_experts));
  // DeepSeek-V4.1 and opt-in Ling graph nodes dispatch MoE through the
  // RAMSafetyManager/GpuTopology caches. They own no second expert arena, so
  // keep the ordinary usage-ranked preload enabled in graph mode.
  graph_uses_native_moe_cache =
      graph_mode &&
      (graph_model->uses_native_moe_cache() ||
       engine.family_ops.family == ModelFamily::DeepSeek_V41);
  // Native-cache graph callbacks use the existing resident dense weights as
  // well. Keep one native device pool for those calls; the graph borrows its
  // device_ptrs instead of making a second copy.
  graph_owns_dense =
      graph_mode && !graph_uses_native_moe_cache;
  glm_graph_aliases_vram_cache =
      graph_mode && graph_engine_caps(engine).aliases_vram_cache;
const bool qwen_hybrid_graph_placement =
    (engine.family_ops.family == ModelFamily::Qwen4Exp &&
     qwen4exp_full_graph_decode_enabled()) ||
    (engine.family_ops.family == ModelFamily::Qwen &&
     engine.cuda_moe_full_graph_decode_required);
const bool keep_qwen_graph_ddr_source =
    graph_mode && graph_model &&
    graph_engine_caps(engine).ram_cache_with_preload &&
    config.ram_preload_all_experts;
if (graph_mode && qwen_hybrid_graph_placement && graph_model) {
    const int n_layers =
        std::max(0, engine.model_file.architecture_config.n_layers);
    const int n_experts =
        std::max(0, engine.model_file.architecture_config.n_experts);
    const int device_layers = std::min(
        std::max(0, graph_model->device_expert_layers(engine)), n_layers);
    if (device_layers > 0) {
      engine.qwen_ram_vram_only_layers.assign((size_t)n_layers, 0);
      const bool trailing = graph_model->device_expert_trailing(engine);
      const int first_layer = trailing ? n_layers - device_layers : 0;
      size_t vram_only_bytes = 0;
      int vram_only_layer_count = 0;
      for (int layer = first_layer; layer < first_layer + device_layers;
           ++layer) {
        if (is_cpu_affinity_layer(layer))
          continue;
        if (!keep_qwen_graph_ddr_source)
          engine.qwen_ram_vram_only_layers[(size_t)layer] = 1;
        ++vram_only_layer_count;
        const size_t expert_bytes = engine.compute_expert_slab_bytes(layer);
        if (n_experts > 0 &&
            expert_bytes <= SIZE_MAX / (size_t)n_experts &&
            vram_only_bytes <=
                SIZE_MAX - expert_bytes * (size_t)n_experts)
          vram_only_bytes += expert_bytes * (size_t)n_experts;
      }
      if (keep_qwen_graph_ddr_source) {
        LOG_INFO("[MOE-OWNERSHIP] full-graph device block [%d,%d) places "
                 "%d layer(s) in VRAM (%.2f GiB); complete DDR graph-RAM "
                 "source retained for offloaded expert paths and DMA\n",
                 first_layer, first_layer + device_layers,
                 vram_only_layer_count,
                 (double)vram_only_bytes / (1024.0 * 1024.0 * 1024.0));
      } else {
        LOG_STREAM_INFO()
            << "[MOE-OWNERSHIP] full-graph device block [" << first_layer
            << ", " << (first_layer + device_layers)
            << ") marks " << vram_only_layer_count
            << " non-CPU-affinity layer(s) as VRAM-only, approximately "
            << (double)vram_only_bytes / (1024.0 * 1024.0 * 1024.0)
            << " GiB; persistent DDR preload/graph-RAM exclusion applies "
               "when those tiers are enabled\n";
      }
    }
  }
  // GLM5NEXT's device-resident expert layers (glm5next_full_graph's own
  // device_expert_layers) were previously invisible to this arena-request
  // loop: only Qwen4Exp populated qwen_ram_vram_only_layers, so GLM always
  // requested a complete host-RAM arena for every non-dense layer even when
  // graph_device_expert_layers asked for some of them to live
  // in VRAM instead. That silently doubled down on host RAM (the graph's
  // per-layer arena reservation is on top of the RAM tier's own preload)
  // and could exhaust the MemoryGuard ledger's watermark headroom for the
  // model's last layer(s) even though real MemAvailable had room to spare --
  // see prepare_expert_source_only's "boot host admission refused" log.
  if (graph_mode && graph_ram_cache && config.ram_preload_all_experts &&
      glm_graph_in_use(engine)) {
    const int n_layers =
        std::max(0, engine.model_file.architecture_config.n_layers);
    const int n_experts =
        std::max(0, engine.model_file.architecture_config.n_experts);
    const int first_dense = engine.model_file.architecture_config.first_dense;
    const int device_layers = std::min(
        std::max(0, glm5next_full_graph_device_expert_layers()),
        std::max(0, n_layers - first_dense));
    if (device_layers > 0) {
      engine.qwen_ram_vram_only_layers.assign((size_t)n_layers, 0);
      size_t vram_only_bytes = 0;
      int vram_only_layer_count = 0;
      for (int layer = first_dense; layer < first_dense + device_layers;
           ++layer) {
        if (is_cpu_affinity_layer(layer))
          continue;
        engine.qwen_ram_vram_only_layers[(size_t)layer] = 1;
        ++vram_only_layer_count;
        const size_t expert_bytes = engine.compute_expert_slab_bytes(layer);
        if (n_experts > 0 &&
            expert_bytes <= SIZE_MAX / (size_t)n_experts &&
            vram_only_bytes <=
                SIZE_MAX - expert_bytes * (size_t)n_experts)
          vram_only_bytes += expert_bytes * (size_t)n_experts;
      }
      LOG_STREAM_INFO()
          << "[MOE-OWNERSHIP] GLM5NEXT full-graph device block ["
          << first_dense << ", " << (first_dense + device_layers)
          << ") excludes " << vram_only_layer_count
          << " non-CPU-affinity layer(s) from persistent DDR preload and"
             " graph-RAM arenas (VRAM-only), approximately "
          << (double)vram_only_bytes / (1024.0 * 1024.0 * 1024.0)
          << " GiB\n";
    }
  }
  // Qwen CPU-affinity layers use the same fixed-stride host-RAM arena as
  // the full graph, but only when the configured RAM preload really owns
  // every expert in those layers. This gives the CPU MUL_MAT_ID graph a
  // stable DDR source without enabling the full-graph cache or changing
  // any other model family's cache policy.
  qwen_cpu_ram_cache =
      !graph_mode && config.qwen4exp_cpu_ggml_moe &&
      engine.family_ops.family == ModelFamily::Qwen4Exp &&
      (!config.cpu_affinity_layers.empty() ||
       (config.qwen4exp_cpu_offload &&
        !config.qwen4exp_cpu_offload_layers.empty())) &&
      config.ram_preload_all_experts;
  ram_graph_cache = graph_ram_cache || qwen_cpu_ram_cache;
  if (engine.family_ops.family == ModelFamily::Qwen4Exp &&
      config.ram_preload_all_experts) {
    LOG_STREAM_INFO()
        << "[CONFIG] Qwen MoE source contract: use the already-preloaded "
           "DDR RAM tier directly; file-backed GGUF expert mmap fallback "
           "is disabled. The PLE table may still be mmap-backed, but MoE "
           "expert planes are not.\n";
  }
  if (engine.mtp_enabled && glm_graph_in_use(engine)) {
    LOG_STREAM_INFO()
        << "[MTP] GLM NextN/MTP runs beside the GLM full graph on this cluster "
           "head node (in-graph NextN block, pipelined two-host decode).\n";
  }
  const auto &active_graph_tuning =
      zeromoe::graphsettings::active_settings().tun;
  const bool dsv41_cache_graph =
      engine.family_ops.family == ModelFamily::DeepSeek_V41 &&
      (active_graph_tuning.cache_moe_graph.value != 0 ||
       active_graph_tuning.cache_moe_decode.value != 0);
  if (dsv41_cache_graph) {
    // DeepSeek's graph builder can bind one compact, row-aligned region per
    // layer. Preserve the layer geometry instead of inflating every slot to
    // the model-wide maximum slab size: the uniform layout wastes substantial
    // VRAM on this checkpoint's mixed-width experts and can make strict
    // DDR+VRAM residency fail despite adequate physical memory. The adapter
    // validates each layer's region before exposing it to MUL_MAT_ID.
    size_t compact_layers = 0;
    size_t compact_bytes = 0;
    for (size_t bytes : expert_layer_slab_bytes) {
      if (bytes == 0) continue;
      ++compact_layers;
      compact_bytes += bytes;
    }
    LOG_INFO("[DSV41-CACHE-GRAPH] compact native VRAM regions: %zu MoE layers, "
             "max_slot=%zu bytes, summed_layer_stride=%zu bytes; "
             "shared dynamic slots=%d; graph-owned expert bytes=0\n",
             compact_layers, expert_slab_bytes, compact_bytes,
             dsv41_layer_local_staging
                 ? 0 : std::max(0, config.full_moe_vram_dynamic_slots));
  }
  return {};
}

std::expected<void, std::string> EngineRunner::setup_vram_expert_cache() {
  auto &cfg = engine.model_file.architecture_config;
  const FullGraphModel *graph_model = engine.family_ops.graph_model;
  if (!graph_mode) {
    gpu.setup_expert_cache(expert_slab_bytes, cfg.n_experts, config,
                           expert_layer_slab_bytes, false, 0, -1, false, 0,
                           expert_layer_slot_alignments);
  } else {
    // 2026-09-09: two real, measured incidents, both from this same
    // decision point.
    //
    // Incident A (why this can never be "skip the cache entirely"): most
    // family full graphs only handle S>1 prefill. GLM5NEXT now also has a
    // reusable S=1 decode graph, but this legacy cache remains the safe
    // fallback if either graph is declined. The old code skipped the legacy
    // cache completely whenever ZEROMOE_FULL_GRAPH_USE_RAM_CACHE was unset,
    // which for
    // qwen4exp/deepseek_v4 (neither of which implement the RAM-arena
    // dedup that env var was designed to gate -- that's GLM5NEXT-only)
    // meant EVERY graph_mode run had zero decode-time GPU cache. Measured
    // on real hardware: decode collapsed to 0.13 tok/s, expert_calls=
    // 0GPU/8160CPU, "CPU fallback cause: 8160 upload-failed" -- there was
    // no cache slot to upload into at all.
    //
    // Incident B (why the cache size can't just be a flat 4GB either):
    // setting ZEROMOE_FULL_GRAPH_USE_RAM_CACHE (the old workaround for
    // Incident A) reinstated a flat 4GB fallback cache regardless of how
    // much VRAM a graph's own device-resident expert arena
    // (device_expert_layers) already committed. At device_expert_layers=
    // 20 on a 24GB card (16.11 GiB device expert arena + 2.92 GiB dense
    // graph arena), the extra flat 4GB starved the graph's own later
    // ggml_gallocr_reserve() call of its last ~1.8GB, which ggml does not
    // handle gracefully -- it aborted the whole process (SIGSEGV).
    //
    // Fix: size the expert cache against REAL current free VRAM on the
    // device the graph will use, minus this family's graph-owned device
    // expert-layer estimate (same expert_slab_bytes/n_experts this cache
    // itself is sized from) and a flat reserve for the
    // graph's dense arena + compute workspace (measured 2.92+1.80 GiB
    // above; kept generous since neither scales down with
    // device_expert_layers). Floored at 0 (never negative) -- a 0-sized
    // cache still means every decode step pays the CPU-fallback cost,
    // but at least never crashes the process fighting the graph for the
    // same VRAM.
    //
    // 2026-09-28: the original fix additionally clamped this to a flat
    // 4GB ceiling ("capped at the original 4GB ceiling, kept generous"),
    // reusing Incident B's pre-fix number as a known-safe value rather
    // than trusting the now-headroom-aware math on its own. That ceiling
    // is vestigial, not a safety requirement: Incident B's real cause was
    // an UNCONDITIONAL flat cache stacked on top of a large already-
    // committed device_expert_layers arena, and headroom_gb below already
    // subtracts that same commitment (plus a 6GB reserve) before this
    // point -- at device_expert_layers=20, the incident's own config,
    // headroom_gb is already small and no fixed ceiling is needed to keep
    // it safe. At low/zero device_expert_layers (e.g. the "dense split"
    // topology, GRAPH_PRELOAD_LAYERS=0), the flat ceiling was the ONLY
    // thing capping this cache -- confirmed on real hardware: it silently
    // discarded ~12 GiB of real, already-computed-safe headroom on a
    // 23.3 GiB-free card (only ~50% VRAM used), while the configured
    // moe_cache_gb (11.5 GiB) sat unreachable behind a stale 4GB cap.
    // Removed; headroom_gb's own subtraction is the real budget now.
    constexpr double kGraphOverheadReserveGb = 6.0;
    constexpr double kBytesPerGb = 1024.0 * 1024.0 * 1024.0;

    const bool glm_shared_expert_cache =
        graph_engine_caps(engine).aliases_vram_cache;
    // GLM's graph aliases the existing cache, so it owns no additional
    // device-resident expert block to reserve ahead of cache sizing.
    const int dev_layers = !glm_shared_expert_cache && graph_model
                               ? graph_model->device_expert_layers(engine)
                               : 0;

    double est_device_expert_gb = 0.0;
    if (dev_layers > 0 && expert_slab_bytes > 0)
      est_device_expert_gb = (double)expert_slab_bytes * (double)cfg.n_experts *
                             (double)dev_layers / kBytesPerGb;

    // Generalized GPU staging (ggml_qwen4exp_graph.cpp's build_gpu_stage_node):
    // a fixed, topk-sized (not n_experts-sized) compact gate+up+down
    // destination per staged host-resident decode layer, bump-allocated
    // from the SAME device_expert_buffer arena the block above estimates --
    // this is a rough pre-estimate only (the real accounting, which
    // correctly excludes layers already covered by dev_layers, lives in
    // device_expert_bytes()); folded in here so this early fallback-cache
    // sizing pass doesn't leave the legacy cache too large and get
    // squeezed out later by the real graph's own allocation, the same
    // class of bug Incident B (this file's own comment above) already
    // documents.
    double est_gpu_stage_gb = 0.0;
    if (engine.qwen4exp_gpu_stage_enabled && expert_slab_bytes > 0 &&
        cfg.topk > 0 && !engine.qwen4exp_gpu_stage_layers.empty())
      est_gpu_stage_gb = (double)expert_slab_bytes * (double)cfg.topk *
                         (double)engine.qwen4exp_gpu_stage_layers.size() /
                         kBytesPerGb;

    // Option B's static hot/cold split (plan_expert_vram_split() in
    // ggml_qwen4exp_graph.cpp) commits its own device-resident expert
    // arena later, using the SAME usage ranking/right-sizing this early
    // pass replicates below -- it was never subtracted from this cache's
    // headroom before. 2026-09-29: removing this file's old flat 4GB
    // fallback-cache ceiling (see Incident B's follow-up comment above)
    // exposed that gap: with device_expert_layers=0 the legacy cache grew
    // to its full configured moe_cache_gb (11.5 GiB) instead of being
    // capped, leaving only ~5.8 GiB free where Option B's committed hot
    // set needed ~12.6 GiB -- a mid-decode cudaMalloc OOM that corrupted
    // output (ggml-cuda's own allocator error prints straight to stdout,
    // bypassing LOG_ERROR, and leaked into the token stream). Reproduced
    // identically on both IQ1_M and Q2_0, so it's this budget gap, not a
    // quant-type issue.
    //
    // Mirrors plan_expert_vram_split()'s own per-layer ranking, coverage
    // check, and qwen4exp_option_b_right_size_top_n shrink (using the same
    // qwen4exp_graph_pin_file usage snapshot, already assigned above) so
    // this estimate matches what that function will actually commit,
    // rather than a flat top_n-for-every-selected-layer upper bound (which
    // overshoots badly: several selected layers never clear
    // qwen4exp_option_b_min_coverage and commit nothing). A first attempt
    // at this fix used that flat bound and it starved the legacy cache to
    // 0 GiB, which hit a separate, pre-existing "0 GiB legacy cache" bug
    // (a CUDA illegal-memory-access abort) -- an accurate estimate avoids
    // exercising that rare path at all. Concentrated-only auto-selection
    // still can't be estimated here (the candidate layer list itself comes
    // from this same usage pass) and contributes 0, same as before this
    // fix.
    double est_option_b_gb = 0.0;
    if (engine.family_ops.family == ModelFamily::Qwen4Exp &&
        config.qwen4exp_option_b_top_n > 0 &&
        (config.qwen4exp_option_b_layer >= 0 ||
         !config.qwen4exp_option_b_selected_layers.empty())) {
      std::vector<int> option_b_layers;
      if (config.qwen4exp_option_b_layer >= 0)
        option_b_layers.push_back(config.qwen4exp_option_b_layer);
      else
        option_b_layers = config.qwen4exp_option_b_selected_layers;
      auto [usage_entries, usage_maxc] =
          StreamingEngine::load_usage(engine.qwen4exp_graph_pin_file);
      (void)usage_maxc;
      if (!usage_entries.empty() && cfg.n_experts > 0) {
        size_t option_b_bytes = 0;
        // Global pool mode: estimate from the same selection the planner will
        // commit (option_b_global::select), not from a per-layer top_n.
        const bool est_global = engine.qwen4exp_option_b_global_top_k > 0;
        if (est_global) {
          std::vector<int> live_layers;
          for (int layer : option_b_layers) {
            if (layer < 0 || layer >= cfg.n_layers ||
                is_cpu_affinity_layer(layer))
              continue;
            if (dev_layers > 0) {
              const bool in_baseline_block =
                  qwen4exp_full_graph_device_expert_trailing()
                      ? layer >= cfg.n_layers - dev_layers
                      : layer < dev_layers;
              if (in_baseline_block)
                continue;
            }
            live_layers.push_back(layer);
          }
          const auto sel = option_b_global::select(
              usage_entries, live_layers, cfg.n_layers, cfg.n_experts,
              engine.qwen4exp_option_b_global_top_k,
              config.qwen4exp_option_b_global_floor_per_layer,
              config.qwen4exp_option_b_top_n);
          for (const auto &[layer, ids] : sel.hot) {
            const size_t expert_bytes = engine.compute_expert_slab_bytes(layer);
            if (expert_bytes > 0 && ids.size() <= SIZE_MAX / expert_bytes)
              option_b_bytes += expert_bytes * ids.size();
          }
        }
        for (int layer : est_global ? std::vector<int>{} : option_b_layers) {
          if (layer < 0 || layer >= cfg.n_layers ||
              is_cpu_affinity_layer(layer))
            continue;
          if (dev_layers > 0) {
            const bool in_baseline_block =
                qwen4exp_full_graph_device_expert_trailing()
                    ? layer >= cfg.n_layers - dev_layers
                    : layer < dev_layers;
            if (in_baseline_block)
              continue;
          }
          std::vector<uint64_t> counts(static_cast<size_t>(cfg.n_experts), 0);
          for (const auto &e : usage_entries) {
            if (e.layer == layer && e.expert >= 0 && e.expert < cfg.n_experts)
              counts[static_cast<size_t>(e.expert)] += e.count;
          }
          uint64_t total_count = 0;
          for (uint64_t count : counts)
            total_count += count;
          if (total_count == 0)
            continue;
          std::vector<int> ranked(static_cast<size_t>(cfg.n_experts));
          for (int expert = 0; expert < cfg.n_experts; ++expert)
            ranked[static_cast<size_t>(expert)] = expert;
          std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
            if (counts[static_cast<size_t>(a)] != counts[static_cast<size_t>(b)])
              return counts[static_cast<size_t>(a)] > counts[static_cast<size_t>(b)];
            return a < b;
          });
          int hot_count = std::min(config.qwen4exp_option_b_top_n, cfg.n_experts);
          if (config.qwen4exp_option_b_right_size_top_n) {
            uint64_t cum = 0;
            for (int k = 0; k < hot_count; ++k) {
              cum += counts[static_cast<size_t>(ranked[static_cast<size_t>(k)])];
              if (static_cast<double>(cum) / static_cast<double>(total_count) >=
                  config.qwen4exp_option_b_min_coverage) {
                hot_count = k + 1;
                break;
              }
            }
          }
          uint64_t hot_route_count = 0;
          for (int k = 0; k < hot_count; ++k)
            hot_route_count +=
                counts[static_cast<size_t>(ranked[static_cast<size_t>(k)])];
          const double coverage = static_cast<double>(hot_route_count) /
                                  static_cast<double>(total_count);
          if (coverage < config.qwen4exp_option_b_min_coverage)
            continue;
          const size_t expert_bytes = engine.compute_expert_slab_bytes(layer);
          if (expert_bytes > 0 &&
              (size_t)hot_count <= SIZE_MAX / expert_bytes)
            option_b_bytes += expert_bytes * (size_t)hot_count;
        }
        est_option_b_gb = (double)option_b_bytes / kBytesPerGb;
      }
    }

    // The GLM graph aliases the existing VRAM cache for expert weights; its
    // dense graph and scheduler workspace are covered by the generic reserve.
    const double graph_overhead_reserve_gb = kGraphOverheadReserveGb;

    // Ground-truth free VRAM right now, same GPU setup_expert_cache is
    // about to target. Single-GPU-vault configs only (the graphs'
    // current real deployment target) -- core_free_vram_bytes() reads
    // the "core" device, which is also the vault/graph device in every
    // config these families ship with today.
    const double free_gb = (double)gpu.core_free_vram_bytes() / kBytesPerGb;
    const double headroom_gb = free_gb - est_device_expert_gb -
                               est_option_b_gb -
                               est_gpu_stage_gb - graph_overhead_reserve_gb;
    const double fallback_gb = std::max(headroom_gb, 0.0);

    // Design policy (2026-10-05): Qwen4Exp has no layered decode. With the
    // full-graph decode enabled the graph reads only its own device arena
    // (Option-B hot experts / resident layers) and computes the rest on the
    // CPU from the DDR arenas, so the legacy VRAM expert cache (pinned + LRU
    // tiers) and the active-layer area are never filled or consulted: a run
    // measured 0 / 4650 slots filled and 0 hits while reserving 6.4 GiB.
    // Disable them whenever the Qwen4Exp decode graph is requested.
    // The explicit qwen4exp_option_b_disable_legacy_cache key stays honoured
    // for runs that still use the older prefill-only graph.
    const bool qwen_full_graph_decode =
        engine.family_ops.family == ModelFamily::Qwen4Exp &&
        qwen4exp_full_graph_decode_enabled();
    const bool graph_owns_expert_storage =
        engine.cuda_moe_full_graph_decode_required &&
        graph_engine_caps(engine).owns_expert_storage;
    const bool option_b_disable_legacy_cache =
        (qwen_full_graph_decode || graph_owns_expert_storage) ||
        (config.qwen4exp_option_b_disable_legacy_cache &&
         config.qwen4exp_option_b_top_n > 0 &&
         engine.family_ops.family == ModelFamily::Qwen4Exp);
    EngineConfig fallback_config = config;
    if (option_b_disable_legacy_cache) {
      for (auto &gc : fallback_config.gpus) {
        if (gc.device_id == gpu.get_core_device())
          gc.moe_cache_gb = 0.0;
      }
      fallback_config.use_active_layer_area = false;
      LOG_INFO("[GPU] Qwen4Exp full graph: legacy VRAM expert cache and "
               "active-layer area disabled (no layered decode); experts "
               "come from the static graph arena or the DDR arenas\n");
    }
    // Allocation keys are decimal GB; the headroom calculation above is
    // GiB. Convert before comparing or the graph cap silently removes an
    // additional ~7% of the cache beyond its intended workspace reserve.
    const double fallback_config_gb = fallback_gb * kBytesPerGb / 1.0e9;
    // The cap is the core GPU's free VRAM minus the graph's reserve: it only bounds the core GPU. Another card keeps its
    // configured size (a 24 GB card next to a 16 GB core was cut to 9.3 GiB by the core's figure).
    bool core_cache_disabled = false;
    for (auto &gc : fallback_config.gpus) {
      if (gc.device_id == gpu.get_core_device()) {
        core_cache_disabled = gc.moe_cache_disabled;
        if (gc.moe_cache_auto && glm_shared_expert_cache && !option_b_disable_legacy_cache) {
          // moe_cache_gb = 0: grow the cache until only what the graph still needs after it is left free. The
          // graph allocates its dense arena and KV/state arena after this point, so reserve both rather than
          // the flat 6 GiB used for other families.
          size_t dense_bytes = 0;
          for (const auto &entry : engine.model_file.tensors) {
            if (entry.first.find("_exps") != std::string::npos ||
                entry.first.rfind("token_embd", 0) == 0)
              continue;
            dense_bytes += entry.second.size_bytes;
          }
          constexpr double kStateGibPer1kCtx = 0.19; // measured: 0.76 GiB at 4096 on the 45-layer GLM-5.3-Flash
          // Device memory taken between this sizing and the dense arena (pinned staging, fast-path copies, CUDA
          // contexts): 0.7 GiB measured, and the dense estimate below is ~0.15 GiB under the arena.
          constexpr double kPreArenaGib = 0.9;
          // Free memory the prefill admission needs after the arena (0.2 GiB + 0.85 MiB/token + 1 GiB margin, a
          // 512-token batch) and the decode state arena plus its workspace need, whichever is larger.
          constexpr double kPrefillFloorGib = 1.8;
          const double state_gb = kStateGibPer1kCtx * std::max(1, engine.max_t) / 1024.0;
          const double dense_gb = (double)dense_bytes / kBytesPerGb;
          // A speculative window of more than 4 tokens needs a larger scheduler workspace on this device (an 8-token DFlash2
          // block ran out of memory with the 4-token margin).
          constexpr double kWindowGibPerExtraToken = 0.3;
          const int window = (engine.mtp_enabled || engine.dflash2_enabled) ? std::max(1, engine.mtp_draft_tokens + 1) : 1;
          const double window_gb = kWindowGibPerExtraToken * std::max(0, window - 4);
          const double margin_gb = std::max(kPrefillFloorGib, state_gb + 0.75) + window_gb;
          const double auto_gb =
              std::max(0.0, free_gb - dense_gb - kPreArenaGib - margin_gb);
          gc.moe_cache_gb = auto_gb * kBytesPerGb / 1.0e9;
          LOG_STREAM_INFO()
              << "[GPU] moe_cache_gb=0 (auto): expert cache grows to " << auto_gb << " GiB = free " << free_gb
              << " - dense ~" << dense_gb << " - pre-arena " << kPreArenaGib << " - graph reserve "
              << margin_gb << " GiB (KV/state ~" << state_gb << ")\n";
        }
      }
      if (gc.device_id == gpu.get_core_device() && gc.moe_cache_gb > fallback_config_gb && !gc.moe_cache_auto)
        gc.moe_cache_gb = fallback_config_gb;
    }
    if (graph_engine_caps(engine).replaces_active_layer_area) {
      // The graph aliases pinned entries in the main cache; the temporary
      // active-layer pool is outside that address space and competes with
      // the shared MoE cache for VRAM.
      fallback_config.use_active_layer_area = false;
      LOG_STREAM_INFO()
          << "[GPU] Active-layer temporary area disabled for the GLM graph; "
             "hot experts alias the main VRAM cache\n";
    }
    LOG_STREAM_INFO()
        << "[GPU] VRAM expert cache capacity: capped at <=" << fallback_gb
        << " GiB/GPU ("
        << (glm_shared_expert_cache ? "aliased by the graph; " : "")
        << "sized from free="
        << free_gb
        << " GiB - graph_expert_layers(" << dev_layers << ")~="
        << est_device_expert_gb
        << " GiB - gpu_stage_layers(" << engine.qwen4exp_gpu_stage_layers.size()
        << ")~=" << est_gpu_stage_gb << " GiB - option_b~=" << est_option_b_gb
        << " GiB - "
        << graph_overhead_reserve_gb << " GiB graph overhead reserve"
        << " -- see this call site's "
           "own comment for the two real incidents this guards against)\n";
    const bool option_b_stage_enabled =
        config.qwen4exp_option_b_stage_expert >= 0;
    if (fallback_gb <= 0.0 && !option_b_stage_enabled) {
      // This graph-only fallback is allowed to have no legacy cache.  Keep
      // the temporary active-layer pool off too; otherwise it would consume
      // another ~0.2 GB after the explicit zero-cache decision and could
      // still starve the resident graph allocator.  This is local to the
      // graph fallback config; normal model/cache policy is unchanged.
      fallback_config.use_active_layer_area = false;
      LOG_WARN(
          "[GPU] Expert cache capacity is 0 GiB -- graph allocations leave "
          "no VRAM headroom after the %.1f GiB overhead reserve; graph "
          "expert references will use DDR, and legacy decode may use CPU if "
          "the reusable graph declines. Lower graph residency if that "
          "fallback matters for this "
          "run.\n",
          graph_overhead_reserve_gb);
    } else if (fallback_gb <= 0.0 && option_b_stage_enabled) {
      // The Layer-13 proof needs one slot per concurrently staged expert.
      // These are small active-layer slabs, not the legacy cache, and fit in
      // the residual headroom even when the generic graph fallback
      // intentionally clamps that cache to zero.
      fallback_config.use_active_layer_area = true;
      fallback_config.active_layer_capacity = std::max(
          1, std::max(fallback_config.active_layer_capacity,
                      config.qwen4exp_option_b_stage_count));
      LOG_INFO("[GPU] Retaining %d active-layer slot(s) for the explicit "
               "Layer-13 staging proof despite zero legacy-cache fallback\n",
               fallback_config.active_layer_capacity);
    }
    const auto &graph_tuning =
        zeromoe::graphsettings::active_settings().tun;
    const bool dsv41_shared_dynamic_pool =
        engine.family_ops.family == ModelFamily::DeepSeek_V41 &&
        (graph_tuning.cache_moe_graph.value != 0 ||
         graph_tuning.cache_moe_decode.value != 0);
    const bool dsv41_size_class_pools = dsv41_shared_dynamic_pool;
    const int compact_shared_dynamic_slots =
        dsv41_size_class_pools ? std::max(0, config.full_moe_vram_dynamic_slots) : 0;
    const int compact_shared_dynamic_gpu_id =
        dsv41_shared_dynamic_pool && config.deepseek_shared_dynamic_split
            ? -2
            : (dsv41_shared_dynamic_pool && gpu.topology.core_gpu >= 0
                   ? gpu.topology.devices[(size_t)gpu.topology.core_gpu].id
                   : -1);
    gpu.setup_expert_cache(expert_slab_bytes, cfg.n_experts, fallback_config,
                           expert_layer_slab_bytes,
                           fallback_gb <= 0.0 ||
                               option_b_disable_legacy_cache || core_cache_disabled,
                           dsv41_shared_dynamic_pool
                               ? compact_shared_dynamic_slots : 0,
                           compact_shared_dynamic_gpu_id,
                           dsv41_size_class_pools,
                           engine.model_file.architecture_config.topk,
                           expert_layer_slot_alignments);
  }
  if (engine.family_ops.family == ModelFamily::DeepSeek_V41) {
    LOG_INFO("[DSV41-CACHE-POLICY] decode_evict_policy=%s freq_cap=%d freq_bonus=%d current_freq_bonus=%d hit_decay_interval=%d cpu_reuse_window=%d cpu_admission=%d min_misses=%d copies_per_token=%d scope=%s\n",
             config.deepseek_decode_evict_policy.c_str(),
             config.deepseek_decode_evict_freq_cap,
             config.deepseek_decode_evict_freq_bonus,
             config.expert_evict_freq_bonus,
             config.expert_hit_decay_interval,
             config.deepseek_decode_cpu_reuse_window,
             config.deepseek_decode_cpu_admission ? 1 : 0,
             config.deepseek_decode_cpu_admission_min_misses,
             config.deepseek_decode_cpu_admission_copies_per_token,
             gpu.topology.expert_size_class_layout
                 ? "size-class decode demand" : "non-size-class (inactive)");
    LOG_INFO("[DSV41-CACHE-POLICY] profile_tags=%d cpu_early_submit=%d prefetch_predict=%d prefetch_layers=%zu\n",
             config.deepseek_decode_profile_tags ? 1 : 0,
             config.deepseek_decode_cpu_early_submit ? 1 : 0,
             config.deepseek_decode_prefetch_predict ? 1 : 0,
             config.deepseek_decode_prefetch_layers.size());
  }
  return {};
}
