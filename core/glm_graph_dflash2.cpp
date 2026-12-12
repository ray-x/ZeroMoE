#include "glm_graph_dflash2.hpp"

#include "engine.hpp"
#include "full_graph_model.hpp"
#include "graph_settings_global.hpp"
#include "logger.hpp"
#include "mtp_graph_report.hpp"
#include "safetensors_adapter.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "block_speculation.hpp"
#include "glm_dflash2_graph.hpp"
#include "glm_graph_target.hpp"

#include <algorithm>
#include <chrono>
#include <memory>

namespace {

constexpr size_t kDraftBudgetBytes = size_t{6} << 30;  // weights + LM-head copy + K/V + workspaces

bool resolve(StreamingEngine &engine, SafetensorsModelInfo &model, glm_dflash2::Config &config,
             std::string &error) {
  const auto &c = engine.model_file.architecture_config;
  if (engine.family_ops.family != ModelFamily::GLM5NEXT) {
    error = "DFlash2 is implemented for the GLM5NEXT full graph only";
    return false;
  }
  if (engine.dflash2_model_path.empty()) {
    error = "spec_type = \"dflash2\" needs spec_draft_model = <DFlash2 .safetensors>";
    return false;
  }
  if (!SafetensorsAdapter::parse_file(engine.dflash2_model_path, model)) {
    error = "cannot parse DFlash2 safetensors file " + engine.dflash2_model_path;
    return false;
  }
  Dflash2ConfigJson json;
  if (!engine.dflash2_config_path.empty()) {
    json = SafetensorsAdapter::parse_dflash2_config_json(engine.dflash2_config_path);
    if (!json.present) {
      error = "cannot parse DFlash2 config " + engine.dflash2_config_path;
      return false;
    }
  }
  if (c.hidden <= 0 || c.vocab <= 0) {
    error = "target dimensions are not known yet";
    return false;
  }
  if (!glm_dflash2::resolve_config(model, json, c.n_layers, c.vocab, config, error)) return false;
  if (config.hidden != c.hidden) {
    error = "DFlash2 hidden size does not match the target";
    return false;
  }
  return true;
}

}  // namespace

bool glm_dflash2_prepare(StreamingEngine &engine, std::string &error) {
  SafetensorsModelInfo model;
  glm_dflash2::Config config;
  if (!resolve(engine, model, config, error)) return false;
  engine.glm_feature_layers = config.target_layers;
  std::string layers;
  for (int l : config.target_layers) layers += (layers.empty() ? "" : ",") + std::to_string(l);
  LOG_INFO("[DFLASH2] drafter %s: layers=%d heads=%d/%d head_dim=%d ffn=%d conv_group=%d "
           "selector_rank=%d top_k=%d block=%d mask_token=%d feature_layers=[%s]\n",
           engine.dflash2_model_path.c_str(), config.n_layers, config.n_heads, config.n_kv_heads,
           config.head_dim, config.ffn, config.conv_group, config.selector_rank,
           config.selector_top_k, config.block_size, config.mask_token_id, layers.c_str());
  if (!config.assumed.empty()) {
    std::string list;
    for (const auto &a : config.assumed) list += (list.empty() ? "" : "; ") + a;
    LOG_WARN("[DFLASH2] no config supplied for: %s -- the verified output is unaffected, "
             "but draft acceptance depends on these matching the checkpoint "
             "(spec_dflash2_config = <config.json> sets them)\n", list.c_str());
  }
  return true;
}

bool glm_graph_dflash2_run(StreamingEngine &engine, RAMSafetyManager &ram_mgr,
                           LockFreePrefetcher &prefetcher,
                           const std::vector<int> &prompt_ids,
                           const std::vector<float> &prompt_hidden,
                           const std::vector<float> &last_logits, int max_new_tokens,
                           int eos_id, const zeromoe::graph::SpecDistribution &distribution,
                           std::vector<int> &sequence, std::mt19937 &rng, const MtpEmitFn &emit,
                           std::string &error, const zeromoe::graph::SpecGreedy &greedy) {
  using namespace zeromoe::graph;
  error.clear();
  const auto &c = engine.model_file.architecture_config;
  const size_t D = size_t(c.hidden), V = size_t(c.vocab);
  const size_t n = prompt_ids.size();
  const FullGraphModel *graph_model = engine.family_ops.graph_model;
  if (engine.family_ops.family != ModelFamily::GLM5NEXT || !engine.dflash2_enabled ||
      engine.glm_feature_layers.empty() || !graph_model ||
      !graph_model->enabled(engine, ModelGraphPhase::Decode)) {
    error = "graph-native DFlash2 needs GLM5NEXT, spec_type = dflash2 and the full decode graph";
    return false;
  }
  const size_t width = D * engine.glm_feature_layers.size();
  if (n == 0 || sequence != prompt_ids || prompt_hidden.size() != n * D ||
      engine.glm_feature_rows.size() != n * width || max_new_tokens <= 0) {
    error = "graph-native DFlash2 needs the trunk hidden and feature rows of a fresh, fully prefilled prompt";
    return false;
  }

  SafetensorsModelInfo model;
  glm_dflash2::Config config;
  if (!resolve(engine, model, config, error)) return false;

  const int max_draft = std::max(1, std::min(engine.mtp_draft_tokens, config.block_size - 1));
  const int max_position = int(std::min<size_t>(
      size_t(std::max(engine.max_t, 1)), n + size_t(max_new_tokens) + size_t(max_draft) + 2));

  SpecPrompt prompt;
  prompt.tokens = prompt_ids;
  prompt.wide = engine.glm_feature_rows;
  if (last_logits.size() != V || !std::all_of(last_logits.begin(), last_logits.end(),
                                              [](float x) { return std::isfinite(x); })) {
    error = "prompt last-token logits are missing or non-finite";
    return false;
  }
  prompt.last_logits = last_logits;

  // Verify a whole window of tokens per pass when the multi-token decode graph can run (dense
  // attention: the window must end inside the indexer's top_k). Otherwise verify stepwise.
  const bool window_fits = int(n) + max_new_tokens + max_draft + 1 <= c.glm5next_indexer_top_k;
  const bool use_window = zeromoe::graphsettings::active_settings().tun.mtp_window.value != 0 &&
                          max_draft + 1 <= 8 && window_fits;
  const int window = use_window ? max_draft + 1 : 1;
  LOG_INFO("[SPEC] target verification: %s (window=%d, context end %d, indexer top_k %d)\n",
           use_window ? "multi-token window pass" : "stepwise", window,
           int(n) + max_new_tokens + max_draft + 1, c.glm5next_indexer_top_k);
  // The target's decode graph must be resident BEFORE the draft claims device memory: the draft
  // would otherwise starve the decode build's free-VRAM floor and the target would run in a
  // different configuration.
  {
    const int build_token = prompt_ids.back();
    const ModelGraphRequest request{ModelGraphPhase::Decode, 1, int(n), &build_token,
                                    nullptr, nullptr, 0};
    const bool built = use_window ? glm5next_full_graph_window_prepare(engine, int(n), window)
                                  : graph_model->build(engine, request);
    if (!built) {
      error = "target decode graph could not be built before draft admission";
      return false;
    }
  }

  glm_dflash2::Options options;
  options.device = engine.mtp_draft_device >= 0
                       ? engine.mtp_draft_device
                       : (engine.gpu_device_id >= 0 ? engine.gpu_device_id : 0);
  options.capacity = max_position;
  options.device_budget = kDraftBudgetBytes;
  std::shared_ptr<StreamingEngine> borrowed(std::shared_ptr<void>(), &engine);
  auto runtime = glm_dflash2::Runtime::create(
      borrowed, engine.dflash2_model_path, config, options,
      [&engine](int token, float *out) { return spec_embed_token(engine, token, out); }, error);
  if (!runtime) return false;
  if (engine.gpu_device_id >= 0) cudaSetDevice(engine.gpu_device_id);
  const auto &memory = runtime->memory();
  LOG_INFO("[DFLASH2-SETUP] setup_ms=%.2f weights=%zu state=%zu device_workspace=%zu "
           "host_workspace=%zu max_draft=%d\n",
           memory.setup_ms, memory.weights, memory.state, memory.device_workspace,
           memory.host_workspace, max_draft);

  GlmGraphTarget stepwise_target(engine, ram_mgr, prefetcher, GlmGraphTarget::Wide::CapturedFeatures);
  GlmWindowTarget window_target(engine, GlmGraphTarget::Wide::CapturedFeatures, window);
  SpecTarget &target = use_window ? static_cast<SpecTarget &>(window_target)
                                  : static_cast<SpecTarget &>(stepwise_target);
  const SpecConfig spec{V, width, max_draft, max_new_tokens, eos_id, max_position,
                        /*batch_verify=*/true};
  SpecStats stats;
  const bool ok = speculate_block(
      target, *runtime, spec, prompt, distribution, rng,
      [&](int token) { return spec_emit_token(sequence, token, eos_id, emit); }, stats, error,
      greedy);
  spec_dump_tokens(engine.spec_follow_dump, std::vector<int>(sequence.begin() + long(n), sequence.end()));
  mtp_graph_report(stats);
  return ok;
}

#else  // !ZEROMOE_USE_GGML_CUDA

bool glm_dflash2_prepare(StreamingEngine &, std::string &error) {
  error = "DFlash2 requires the CUDA build";
  return false;
}

bool glm_graph_dflash2_run(StreamingEngine &, RAMSafetyManager &, LockFreePrefetcher &,
                           const std::vector<int> &, const std::vector<float> &,
                           const std::vector<float> &, int, int,
                           const zeromoe::graph::SpecDistribution &, std::vector<int> &,
                           std::mt19937 &, const MtpEmitFn &, std::string &error,
                           const zeromoe::graph::SpecGreedy &) {
  error = "graph-native DFlash2 requires the CUDA build";
  return false;
}

#endif
