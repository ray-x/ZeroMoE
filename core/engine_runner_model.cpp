// EngineRunner phases: load_model.
// Split from the former run_engine() in src/main.cpp; bodies are unchanged except where
// a former local became an EngineRunner member of the same name.
#include <filesystem>
#include "draft_vocab.hpp"
#include "glm_graph_dflash2.hpp"
#include "engine_runner.hpp"
#include "qwen/dflash2_config.hpp"
#include "graph_settings_global.hpp"
#include "ggml_bailingmoe3_graph.hpp"

class GGUFGraphInitializer {
public:
  static bool build_model_graph(StreamingEngine &engine, int max_ctx);
};

std::expected<void, std::string> EngineRunner::load_model() {
  const std::string &model_path = config.model_path;
  int max_ctx = config.context_size;
  if (!engine.model_file.load_header(model_path)) {
    return std::unexpected(
        "Failed to parse GGUF file or map descriptor tree structure");
  }
  if (!config.engram_model_path.empty()) {
    if (detect_model_family(engine.model_file) != ModelFamily::DeepSeek_V41) {
      return std::unexpected(
          "engram_model_path is only supported with general.architecture=deepseek41");
    }
    if (!engine.engram_model_file.load_header(config.engram_model_path)) {
      return std::unexpected(
          "Failed to parse Engram sidecar GGUF (engram_model_path)");
    }
    // Engram sidecars may be emitted without a GGUF architecture tag. Their
    // compatibility is established from the target's layer/hash metadata and
    // the sidecar tensor topology during graph initialization instead.
    engine.has_engram_model = true;
    // Row reads of the sidecar follow direct_io too (deepseek41_engram.cpp reads aligned windows).
    if (config.direct_io)
      engine.engram_model_file.enable_direct_io(4096, true);
    LOG_STREAM_INFO() << "[DSV41-ENGRAM] separate lookup sidecar: "
                      << config.engram_model_path << " ("
                      << engine.engram_model_file.tensors.size()
                      << " table tensor(s); base architecture metadata preserved)\n";
  }
  // DFlash2 drafter self-check (ZEROMOE_DFLASH2_CHECK=<draft.gguf>): parse and
  // validate the block-diffusion drafter's metadata and tensor topology. This is
  // the first step of the DFlash2 onboarding; it allocates nothing.
  if (const char *dflash2_check = std::getenv("ZEROMOE_DFLASH2_CHECK");
      dflash2_check && dflash2_check[0]) {
    GGUFFile dflash2_file;
    if (!dflash2_file.load_header(dflash2_check)) {
      return std::unexpected(std::string("DFLASH2-CHECK: cannot parse ") + dflash2_check);
    }
    zeromoe::dflash2::Config dc;
    std::string dflash2_err;
    if (!zeromoe::dflash2::parse_config(dflash2_file, dc, dflash2_err) ||
        !zeromoe::dflash2::validate_tensors(dflash2_file, dc, dflash2_err)) {
      return std::unexpected("DFLASH2-CHECK: " + dflash2_err);
    }
    std::string taps;
    for (size_t i = 0; i < dc.target_layers.size(); ++i)
      taps += (i ? "," : "") + std::to_string(dc.target_layers[i]);
    LOG_STREAM_INFO() << "[DFLASH2-CHECK] ok: layers=" << dc.n_layer
                      << " embd=" << dc.n_embd << " ffn=" << dc.ffn_len
                      << " heads=" << dc.n_head << "/" << dc.n_head_kv
                      << " hd=" << dc.key_len << " block=" << dc.block_size
                      << " conv=k" << dc.conv_kernel << "/g" << dc.conv_group
                      << " selector=r" << dc.selector_rank << "/k" << dc.selector_top_k
                      << " window=" << dc.swa << " vocab=" << dc.n_vocab
                      << " taps=[" << taps << "] tensors=" << dflash2_file.tensors.size()
                      << "\n";
  }
  if (!config.dspark_model_path.empty() && detect_model_family(engine.model_file) == ModelFamily::Inkling2Loop) {
    // Inkling 2 Mini: the graph loads the draft itself and speculates (greedy requests).
    if (!engine.dspark_model_file.load_header(config.dspark_model_path))
      return std::unexpected("Failed to parse the DSpark draft GGUF (dspark_model_path)");
    // Draft vocabulary: the configured list, "none" for the full head, or by default the list shipped with
    // the source tree (configs/spec/inkling2_draft_vocab.txt, found next to the binary's build directory).
    std::string vocab_path = config.dspark_draft_vocab;
    if (vocab_path.empty()) {
      std::error_code ec;
#if defined(_WIN32)
      const std::filesystem::path exe = _pgmptr ? _pgmptr : "";
#else
      const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
#endif
      const auto shipped = exe.parent_path().parent_path() / "configs/spec/inkling2_draft_vocab.txt";
      if (!ec && std::filesystem::exists(shipped, ec)) vocab_path = shipped.string();
      else LOG_INFO("[INKLING2-DSPARK] no draft vocabulary (shipped list not found at %s); the draft scores every token\n",
                    shipped.string().c_str());
    }
    if (!vocab_path.empty() && vocab_path != "none") {
      // The architecture config is not read yet; the head's rows are the vocabulary.
      const auto head = engine.model_file.tensors.find("output.weight");
      const int vocab = head != engine.model_file.tensors.end() && head->second.shape.size() > 1
                            ? int(head->second.shape[1]) : 0;
      if (std::string err = zeromoe::spec::read_draft_vocab(vocab_path, vocab, engine.dspark_draft_vocab);
          !err.empty())
        return std::unexpected(err);
      LOG_INFO("[INKLING2-DSPARK] draft head scores %zu of %d tokens (%s)\n", engine.dspark_draft_vocab.size(),
               vocab, vocab_path.c_str());
    }
  } else if (!config.dspark_model_path.empty()) {
    if (detect_model_family(engine.model_file) != ModelFamily::DeepSeek_V41) {
      return std::unexpected(
          "dspark_model_path is only supported with general.architecture=deepseek41 or inkling2_loop");
    }
    if (!engine.dspark_model_file.load_header(config.dspark_model_path)) {
      return std::unexpected("Failed to parse the DSpark draft GGUF (dspark_model_path)");
    }
    std::string dspark_err;
    if (!zeromoe::dspark::parse_config(engine.dspark_model_file, engine.dspark_config, dspark_err) ||
        !zeromoe::dspark::validate_tensors(engine.dspark_model_file, engine.dspark_config, dspark_err)) {
      return std::unexpected("Invalid DSpark draft GGUF: " + dspark_err);
    }
    const auto &dc = engine.dspark_config;
    // architecture_config is only filled once the model is initialised; read the
    // target's own GGUF metadata here.
    double target_width = 0, target_blocks = 0;
    if (!zeromoe::dspark::detail::get_num(engine.model_file, "deepseek41.embedding_length", target_width) ||
        !zeromoe::dspark::detail::get_num(engine.model_file, "deepseek41.block_count", target_blocks))
      return std::unexpected("Target GGUF lacks deepseek41.embedding_length / block_count");
    if (dc.n_embd != (int)target_width)
      return std::unexpected("DSpark draft width " + std::to_string(dc.n_embd) +
                             " does not match the target hidden size " +
                             std::to_string((int)target_width));
    for (int l : dc.target_layers)
      if (l < 0 || l >= (int)target_blocks)
        return std::unexpected("DSpark target layer " + std::to_string(l) +
                               " is outside the target's " + std::to_string((int)target_blocks) + " blocks");
    engine.spec_tap_request.layers = dc.target_layers;
    engine.spec_tap_request.window = dc.swa;
    if (!config.dspark_dump_path.empty()) {
      // Header: "DSPK" magic, int32 version 1, int32 n_taps, int32 n_embd; then per decoded
      // token: int32 position, int32 input token id, float32 features[n_taps * n_embd].
      engine.dspark_dump.reset(std::fopen(config.dspark_dump_path.c_str(), "wb"));
      if (!engine.dspark_dump)
        return std::unexpected("Cannot open dspark_dump_path for writing");
      const char magic[4] = {'D', 'S', 'P', 'K'};
      const int32_t hdr[3] = {1, (int32_t)dc.target_layers.size(), (int32_t)dc.n_embd};
      std::fwrite(magic, 1, 4, engine.dspark_dump.get());
      std::fwrite(hdr, sizeof(int32_t), 3, engine.dspark_dump.get());
      std::fflush(engine.dspark_dump.get());
    }
    LOG_STREAM_INFO() << "[DSPARK] draft validated: " << dc.n_layer << " stages, block_size "
                      << dc.block_size << ", taps on target layers";
    for (int l : dc.target_layers) LOG_STREAM_INFO() << " " << l;
    LOG_STREAM_INFO() << ", Markov rank " << dc.markov_rank << " (taps only; speculation not enabled)\n";
  }
  {
    using namespace zeromoe::graphsettings;
    std::vector<Family> families{Family::Other};
    Family active = Family::Other;
    switch (detect_model_family(engine.model_file)) {
    case ModelFamily::Qwen4Exp:
    case ModelFamily::Qwen:
      families.push_back(Family::Qwen);
      active = Family::Qwen;
      break;
    case ModelFamily::MiMo2: families.push_back(Family::MiMo2); active = Family::MiMo2; break;
    case ModelFamily::NemoChonk: families.push_back(Family::NemoChonk); active = Family::NemoChonk; break;
    case ModelFamily::BailingMoE3:
      families.push_back(Family::Ling);
      active = Family::Ling;
      if (!bailingmoe3_native_graph_enabled() || bailingmoe3_hybrid_cuda_graph_enabled())
        families.push_back(Family::Glm);
      break;
    case ModelFamily::GLM5NEXT:
    case ModelFamily::GLM_DSA:
      families.push_back(Family::Glm);
      active = Family::Glm;
      break;
    default: break;
    }
    set_active_family(active);
    // Other is used separately by the shared phase cache, not an adapter.
    std::string error;
    if (!validate_config(config.graph_settings, families, error,
                         config.graph_cli_settings))
      return std::unexpected(error);
  }
  const auto allow_unaligned_direct_io = [](const GGUFFile &file) {
    const auto arch = file.kv_string.find("general.architecture");
    return arch != file.kv_string.end() &&
           (arch->second == "bailingmoe3" || arch->second == "deepseek41");
  };
  // Opt-in only (config.direct_io, default false) -- see GGUFFile::
  // enable_direct_io's aligned-window staging (Ling, DeepSeek V4.1) and per-shard
  // test-read verification before trusting O_DIRECT on any
  // shard. Called right after load_header (all shard fds + KV metadata
  // are populated by then) and before anything starts reading experts.
  if (config.direct_io)
    engine.model_file.enable_direct_io(
        4096, allow_unaligned_direct_io(engine.model_file));
  // Opened AFTER enable_direct_io deliberately: open_mirror matches each
  // shard's O_DIRECT state against the primary's, which isn't decided until
  // the call above has run and verified it per shard.
  if (!config.mirror_model_path.empty()) {
    engine.model_file.open_mirror(config.mirror_model_path);
    if (!config.mirror_coverage_file.empty()) {
      const size_t covered =
          engine.load_mirror_coverage(config.mirror_coverage_file);
      if (covered == 0) {
        // load_mirror_coverage already marked the coverage as configured, so
        // an unreadable/empty list means "nothing covered", never "complete".
        LOG_STREAM_WARN() << "[MIRROR] coverage file '" << config.mirror_coverage_file
                          << "' has no usable entries -- every expert reads from the "
                             "primary only.\n";
      } else {
        LOG_STREAM_INFO() << "[MIRROR] coverage: " << covered
                          << " expert(s) have their down slice on the mirror; all "
                             "others read from the primary only.\n";
      }
    }
  }

  // Optional separate dense GGUF: dense/preloaded tensors read from here,
  // routed experts still stream from model_path. Enables a
  // dense(IQ4_XS)+expert(IQ2_*) mix across two files.
  if (!config.dense_model_path.empty() &&
      config.dense_model_path != model_path) {
    if (!engine.dense_model_file.load_header(config.dense_model_path)) {
      return std::unexpected("Failed to parse dense GGUF (dense_model_path)");
    }
    engine.has_dense_model = true;
    if (config.direct_io)
      engine.dense_model_file.enable_direct_io(
          4096, allow_unaligned_direct_io(engine.dense_model_file));
  }

  // Optional standalone MTP/NextN checkpoint. Load it before build_model_graph
  // so family-specific validation can inspect its metadata and tensors.
  if (!config.mtp_model_path.empty()) {
    if (!engine.mtp_model_file.load_header(config.mtp_model_path)) {
      return std::unexpected("Failed to parse MTP GGUF (mtp_model_path)");
    }
    engine.has_mtp_model = true;
    if (config.direct_io)
      engine.mtp_model_file.enable_direct_io(
          4096, allow_unaligned_direct_io(engine.mtp_model_file));
  }
  // DFlash2 block drafter: validate the draft now (allocates nothing) and take
  // its tap layers, so the graph built below publishes those layer inputs.
  // GLM5NEXT's DFlash2 drafter is a safetensors file, set up after the graph (glm_dflash2_prepare below).
  if (config.dflash2_enabled && detect_model_family(engine.model_file) != ModelFamily::GLM5NEXT) {
    if (config.dflash2_model_path.empty() || config.dflash2_vocab.empty())
      return std::unexpected("spec_type = \"dflash2\" needs spec_draft_model and spec_draft_vocab");
    GGUFFile dflash2_file;
    if (!dflash2_file.load_header(config.dflash2_model_path))
      return std::unexpected("cannot parse DFlash2 draft " + config.dflash2_model_path);
    zeromoe::dflash2::Config dc;
    std::string dflash2_err;
    if (!zeromoe::dflash2::parse_config(dflash2_file, dc, dflash2_err) ||
        !zeromoe::dflash2::validate_tensors(dflash2_file, dc, dflash2_err))
      return std::unexpected("DFlash2 draft: " + dflash2_err);
    engine.dflash2_tap_layers = dc.target_layers;
    std::string taps;
    for (size_t i = 0; i < dc.target_layers.size(); ++i)
      taps += (i ? "," : "") + std::to_string(dc.target_layers[i]);
    LOG_INFO("[DFLASH2] draft %s: block=%d taps=%s verify=%d proposals/round\n",
             config.dflash2_model_path.c_str(), dc.block_size, taps.c_str(),
             config.mtp_draft_tokens);
  }

  if (!tokenizer.load(engine.model_file)) {
    return std::unexpected(
        "Tokenizer vocabulary table completely missing from GGUF metadata");
  }

  if (!GGUFGraphInitializer::build_model_graph(engine, max_ctx)) {
    return std::unexpected(
        "Failure triggered during topological model graph initialization pass");
  }
  if (engine.family_ops.family == ModelFamily::DeepSeek_V4) {
    LOG_STREAM_WARN()
        << "[DEPRECATED] DeepSeek-V4 (GGUF arch \"deepseek4\") is no longer "
           "supported: its full-graph path was removed and only the slow "
           "layer-by-layer path remains, without maintenance. Use DeepSeek-V4.1 "
           "(arch \"deepseek41\").\n";
  }
  if (engine.dflash2_enabled && engine.family_ops.family == ModelFamily::GLM5NEXT) {
    std::string dflash2_error;
    if (!glm_dflash2_prepare(engine, dflash2_error))
      return std::unexpected("DFlash2 setup failed: " + dflash2_error);
  }
  if (config.mtp_enabled && config.mtp_graph && !engine.mtp_enabled &&
      engine.family_ops.family == ModelFamily::GLM5NEXT) {
    return std::unexpected(
        "graph-native GLM MTP was requested but the NextN block failed validation "
        "(check mtp_model_path and the [MTP] log lines); not falling back to layered MTP");
  }
  engine.qwen4exp_full_graph_required =
      engine.family_ops.family == ModelFamily::Qwen4Exp &&
      qwen4exp_full_graph_decode_enabled();
  if (engine.qwen4exp_full_graph_required &&
      !qwen4exp_full_graph_enabled()) {
    return std::unexpected(
        "Qwen4Exp full-graph decode is enabled but full-graph prefill is "
        "disabled; configure both graph phases or explicitly exempt this run");
  }
  // MTP is graph-native only (the layer-by-layer speculators were removed): Qwen4Exp's and GLM5NEXT's graph MTP, and GLM-DSA's
  // NextN block on the cluster node that owns the LM head (the pipelined two-host decode). Anything else is refused
  // here instead of switching the model's graph off.
  if (engine.mtp_enabled) {
    const ModelFamily fam = engine.family_ops.family;
    const int n_layers = engine.model_file.architecture_config.n_layers;
    if (fam == ModelFamily::Qwen4Exp) {
      if (!engine.mtp_graph_native)
        return std::unexpected("Qwen4Exp MTP runs only on the full graph (mtp_graph = true); the layered MTP "
                               "speculator was removed");
    } else if (fam == ModelFamily::GLM5NEXT && engine.mtp_graph_native) {
      // GLM-5.3 Flash: NextN draft from the separate MTP GGUF on the full-graph target (glm_graph_mtp.cpp).
      engine.qwen4exp_wide_export = false;
    } else if (fam == ModelFamily::NemoChonk && engine.mtp_graph_native) {
      engine.qwen4exp_wide_export = false;  // draft layer from the separate MTP GGUF (nemochonk_graph_mtp.cpp)
    } else {
      engine.mtp_graph_native = false;  // Qwen4Exp and GLM5NEXT graph MTP only
      engine.qwen4exp_wide_export = false;
      const bool glm_head_node = fam == ModelFamily::GLM_DSA && engine.cluster_layer_hi > 0 &&
                                 engine.cluster_layer_hi >= n_layers;
      if (!glm_head_node)
        return std::unexpected(
            "spec_type = \"draft-mtp\" is graph-native only: Qwen4Exp, GLM-5.3 Flash and NemoChonk (graph MTP) or GLM-DSA on the cluster node "
            "that owns the LM head (NextN pipeline); this model/topology has no graph MTP");
    }
  }
  if (engine.qwen4exp_full_graph_required) {
    LOG_INFO("[QWEN4EXP-GRAPH-POLICY] full-graph prefill/decode required; "
             "a graph build or replay failure aborts the request\n");
  }
  engine.init_route_freq();

  // Alignment diagnostic. Must come AFTER build_model_graph: it walks every
  // MoE layer, and architecture_config.n_layers is only known as of that
  // call (an earlier placement silently checked zero layers and printed
  // nothing at all). Direct-io/mirror setup has already run by here too, so
  // the report reflects the O_DIRECT state actually in force. Emits to
  // stderr as well as the log -- see the function's own comment for why.
  engine.warn_if_expert_tensors_unaligned();

  // After build_model_graph for the same reason: the pack is checked against the model's expert count and per-layer
  // tensor sizes. Before anything below loads an expert.
  if (config.expert_pack_gate_up.empty() != config.expert_pack_down.empty())
    return std::unexpected("expert_pack_gate_up and expert_pack_down must be set together");
  if (!config.expert_pack_gate_up.empty())
    if (std::string err = engine.open_expert_pack(config.expert_pack_gate_up, config.expert_pack_down,
                                                  config.direct_io);
        !err.empty())
      return std::unexpected("expert pack: " + err);

  // Whole-shard mmap for the prefill expert-streaming path. Enabled here
  // rather than lazily so a failure is visible at startup and simply
  // leaves moe_prefill_stream inert (moe_forward_gguf checks
  // mmap_active()) instead of failing mid-prefill. Deliberately AFTER
  // enable_direct_io: the mapping uses its own non-O_DIRECT fd, and the
  // ordering makes that independence obvious at the call site.
  if (config.moe_prefill_stream) {
    if (!config.moe_prefill_batched && !config.glm5next_moe_prefill_gpu) {
      LOG_WARN("[CONFIG] moe_prefill_stream=true has no effect without "
               "moe_prefill_batched=true (it replaces how that path "
               "acquires weights) -- staying on the cached path.\n");
    } else if (!engine.model_file.enable_mmap()) {
      LOG_WARN("[CONFIG] moe_prefill_stream=true but the shard mmap could "
               "not be established -- staying on the cached path.\n");
    }
  }

  // cpu_affinity_layers (config): must be set before ANYTHING below can
  // dispatch an expert or preload VRAM -- expert_ffn_resolve_gpu_loc,
  // RAMSafetyManager's reactive-hit promotion, Phase 2's prefill warm-up,
  // and the [PIN] preload block right below all consult
  // is_cpu_affinity_layer() (dense_dispatch.hpp). architecture_config.
  // n_layers is only known as of build_model_graph above, so (like the
  // unpacked-format sanity check right below) this is the earliest point
  // it can be set.
  if (!config.cpu_affinity_layers.empty()) {
    set_cpu_affinity_layers(config.cpu_affinity_layers,
                            engine.model_file.architecture_config.n_layers);
  }
  // Same set-once-before-any-dispatch timing as cpu_affinity_layers above
  // -- execution_layer.cpp's pilot loop reads pilot_k_for_layer() on
  // every layer transition starting with the very first prefill token.
  set_prefetch_pilot_k(config.prefetch_pilot_k_per_layer,
                       config.prefetch_pilot_k);
  // prefetch_pilot_k_adaptive (2026-09-13) -- narrows the pilot_k_for_layer
  // ceiling above to each layer's own live most-confident ranks. See
  // PilotKAdaptiveConfig's own comment (dense_dispatch.hpp).
  set_pilot_k_adaptive_config(config.prefetch_pilot_k_adaptive,
                              config.prefetch_pilot_k_adaptive_threshold,
                              config.prefetch_pilot_k_adaptive_min_samples);
  // Same timing/reasoning as the pilot_k call directly above, for
  // EngineConfig::prefetch_pilot_depth / prefetch_pilot_k_depth2.
  set_prefetch_pilot_depth(config.prefetch_pilot_depth,
                           config.prefetch_pilot_k_depth2);
  set_attn_pilot_enabled(config.prefetch_attn_pilot,
                         config.prefetch_attn_pilot_k);
  set_attn_pilot_vram_promote_top_k(config.attn_pilot_vram_promote_top_k);
  set_attn_pilot_vram_promote_dynamic(config.attn_pilot_vram_promote_dynamic);
  // Same timing/reasoning again, for the pilot-driven RAM->VRAM
  // speculative promotion config (ram_vram_promote_top_k/adaptive) --
  // execution_layer.cpp's pilot loop reads this on the very same l+1
  // transition as pilot_k_for_layer above.
  set_ram_vram_promote_config(config.ram_vram_promote_top_k,
                              config.ram_vram_promote_adaptive,
                              config.ram_vram_promote_adaptive_threshold,
                              config.ram_vram_promote_min_samples);
  // Per-layer accuracy veto (2026-08-25) -- layered on top of whichever
  // mode set_ram_vram_promote_config/set_attn_pilot_vram_promote_top_k
  // just configured above, see LayerPromoteGateConfig's own comment
  // (dense_dispatch.hpp).
  set_layer_promote_gate_config(config.ram_vram_promote_layer_gate,
                                config.ram_vram_promote_layer_gate_threshold,
                                config.ram_vram_promote_layer_gate_min_samples,
                                config.ram_vram_promote_layer_gate_top_fraction);
  // Per-layer dynamic WIDTH (2026-08-26) -- graduates the veto above into
  // a smooth per-layer promotion width, see RamVramPromoteConfig's own
  // dynamic_* fields (dense_dispatch.hpp) and EngineConfig::ram_vram_
  // promote_dynamic_layer's own comment.
  set_ram_vram_promote_dynamic_config(
      config.ram_vram_promote_dynamic_layer,
      config.ram_vram_promote_dynamic_threshold_4,
      config.ram_vram_promote_dynamic_threshold_3,
      config.ram_vram_promote_dynamic_threshold_2,
      config.ram_vram_promote_dynamic_threshold_1,
      config.ram_vram_promote_dynamic_k_tier4,
      config.ram_vram_promote_dynamic_k_tier3,
      config.ram_vram_promote_dynamic_k_tier2,
      config.ram_vram_promote_dynamic_k_tier1,
      config.ram_vram_promote_dynamic_k_floor,
      config.ram_vram_promote_dynamic_cold_start_k,
      config.ram_vram_promote_dynamic_min_samples);
  set_gpu1_predict_promote_config(
      config.predict_gpu1_rank_start >= 0, config.predict_gpu1_rank_start,
      config.predict_gpu1_rank_end, config.predict_gpu1_cap_per_layer);
  // Redirect pilot promotion into the active-layer pool instead of the
  // main VRAM cache (2026-08-26) -- see EngineConfig::speculative_promote_
  // to_active_layer's own comment. The dense_dispatch.hpp-side flag
  // (read by execution_layer.cpp's call sites) and the GpuTopology-side
  // flag (gpu.topology.speculative_active_layer_fill, set above --
  // consulted by cleanup_active_layer_area) are deliberately two separate
  // settings from the SAME config value: the former decides which
  // function the pilot loop calls, the latter decides whether cleanup
  // protects a one-layer-ahead entry. Both must agree for the feature to
  // behave correctly, which is why both are set here from the same
  // config.speculative_promote_to_active_layer, not independently.
  set_speculative_promote_to_active_layer(
      config.speculative_promote_to_active_layer);
  set_speculative_active_layer_max_k(config.speculative_active_layer_max_k);
  set_speculative_active_layer_promote_on_confirm(
      config.speculative_active_layer_promote_on_confirm);

  // 2026-08-28: multi-GPU active-layer routing registry -- see
  // EngineConfig::active_layer_routing_policy's own comment for the
  // full design. Built from whichever [[gpus]] entries opted in via
  // active_layer_weight > 0; route_active_layer_gpu_impl/
  // active_layer_multi_gpu_enabled (dense_dispatch.hpp) both correctly
  // degrade to "no routing" when fewer than 2 entries qualify, so this
  // is safe to call unconditionally regardless of whether the feature
  // is actually configured.
  {
    std::vector<ActiveLayerRouteGpu> al_gpus;
    for (auto &gc : config.gpus) {
      if (gc.active_layer_weight > 0)
        al_gpus.push_back({gc.device_id, gc.active_layer_weight});
    }
    set_active_layer_routing_config(config.active_layer_routing_policy,
                                    al_gpus);
  }

  // unpacked_expert_format is an explicit performance contract (single
  // combined DMA per expert) -- validate it holds for the WHOLE model
  // now, before any real generation work (or any expert data read) ever
  // starts, rather than let it fail unpredictably mid-run or silently
  // degrade. architecture_config.n_layers/n_experts is only populated as
  // of build_model_graph above, so this is the earliest point the check
  // can run. See StreamingEngine::sanity_check_unpacked_format for what
  // gets validated and why a violation is fatal rather than a fallback.
  if (engine.unpacked_expert_format && !engine.sanity_check_unpacked_format()) {
    return std::unexpected(
        "unpacked_expert_format=true but the model failed the aligned-unpacked "
        "sanity check -- see the [FATAL] line(s) above for exactly which "
        "layer/expert failed and why. Refusing to start rather than silently "
        "fall back to the slow path this flag exists to avoid.");
  }
  // The other direction of the same mismatch: unpacked_expert_format is
  // OFF, but the model itself is genuinely in the per-expert layout --
  // a real, measured incident (see CLAUDE.md): this silently disables
  // BOTH io_uring Phase B batching and the VRAM-shadow bypass fast path
  // for the entire run with zero visible error, showing up only as 100%
  // "layer-not-packed" on the (easy-to-miss) Decode-thread io_uring
  // batches shutdown line and a disk= figure that exceeds its own
  // containing expert= wall-clock window. Warn-only, not a hard refusal
  // like the block above -- the run can still complete correctly here,
  // just slowly, so there's no contract violation to refuse over.
  if (!engine.unpacked_expert_format && engine.looks_like_unpacked_format()) {
    LOG_STREAM_WARN()
        << "[WARN] This model appears to be in the per-expert (\"unpacked\") "
           "tensor "
           "format (gguf_tool verify would report 'Expert format: per-expert' "
           "for "
           "it), but unpacked_expert_format is not set -- io_uring batching "
           "and the "
           "VRAM-shadow bypass fast path will BOTH be silently disabled for "
           "this "
           "entire run, forcing every dispatch through the slow, unbatched "
           "fallback "
           "path. Set unpacked_expert_format=true in your config to use the "
           "single-DMA fast path this format is built for. See CLAUDE.md.\n";
  }

  return {};
}
