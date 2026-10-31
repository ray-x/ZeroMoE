#include "glm_graph_mtp.hpp"

#include "engine.hpp"
#include "full_graph_model.hpp"
#include "logger.hpp"
#include "mtp_graph_report.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "glm5next_mtp_graph.hpp"
#include "mtp_graph_draft.hpp"
#include "mtp_graph_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>

extern void layers_forward_gguf(StreamingEngine &engine, RAMSafetyManager &ram_mgr,
                                LockFreePrefetcher &prefetcher, float *hidden_states,
                                int S, int pos_base, const int *token_ids);
extern void hc_expand_embedding(StreamingEngine &engine, const float *hidden_states,
                                int S, int D);
extern void rmsnorm_row(float *out, const float *x, const float *w, int D, float eps);

namespace {

using namespace zeromoe::graph;

constexpr size_t kDraftBudgetBytes = size_t{6} << 30;  // NextN weights + head copy + K/V + workspace

bool all_finite(std::span<const float> v) {
  return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

// output_norm of the trunk's raw (HC-collapsed) hidden row: the input the NextN block consumes.
bool normalized_target_hidden(const StreamingEngine &engine, const float *raw, float *out) {
  const auto &c = engine.model_file.architecture_config;
  auto it = engine.resident_layers.find("output_norm.weight");
  if (it == engine.resident_layers.end() || !it->second.host_ptr) return false;
  rmsnorm_row(out, raw, reinterpret_cast<const float *>(it->second.host_ptr), c.hidden, c.eps);
  return all_finite(std::span<const float>(out, size_t(c.hidden)));
}

// One token through the production full-graph decode path. `wide` is the
// output_norm'd hidden the NextN block consumes; `logits` come from the same
// graph's LM head. Anything that is not the full graph is an error: this path
// never falls back to layered execution. Verification is stepwise, so the
// recurrent KDA state never needs a checkpoint (see speculate()).
class GlmGraphTarget final : public SpecTarget {
 public:
  GlmGraphTarget(StreamingEngine &engine, RAMSafetyManager &ram,
                 LockFreePrefetcher &prefetcher)
      : engine_(engine), ram_(ram), prefetcher_(prefetcher) {}

  bool step(int token, int position, std::span<float> wide, std::span<float> logits,
            std::string &error) override {
    const auto &c = engine_.model_file.architecture_config;
    const size_t D = size_t(c.hidden);
    if (wide.size() != D || logits.size() != size_t(c.vocab)) {
      error = "target step buffers have the wrong size";
      return false;
    }
    hidden_.assign(D, 0.0f);
    if (!spec_embed_token(engine_, token, hidden_.data())) {
      error = "token embedding failed";
      return false;
    }
    if (c.hc_mult > 1) hc_expand_embedding(engine_, hidden_.data(), 1, int(D));
    engine_.glm5next_full_graph_output_ready = false;
    engine_.qwen4exp_full_graph_logits_ready = false;
    engine_.qwen4exp_full_graph_logits_target = logits.data();
    engine_.qwen4exp_full_graph_logits_target_size = c.vocab;
    layers_forward_gguf(engine_, ram_, prefetcher_, hidden_.data(), 1, position, &token);
    engine_.qwen4exp_full_graph_logits_target = nullptr;
    engine_.qwen4exp_full_graph_logits_target_size = 0;
    if (!engine_.qwen4exp_full_graph_failure.empty()) {
      error = engine_.qwen4exp_full_graph_failure;
      return false;
    }
    if (!engine_.glm5next_full_graph_output_ready ||
        !engine_.qwen4exp_full_graph_logits_ready) {
      error = "target step did not execute on the GLM full decode graph";
      return false;
    }
    engine_.glm5next_full_graph_output_ready = false;
    engine_.qwen4exp_full_graph_logits_ready = false;
    if (!normalized_target_hidden(engine_, hidden_.data(), wide.data())) {
      error = "target hidden normalisation failed";
      return false;
    }
    if (!all_finite(wide) || !all_finite(logits)) {
      error = "target step produced non-finite output";
      return false;
    }
    return true;
  }

  bool save(int &, std::string &error) override {
    error = "stepwise GLM verification keeps no target checkpoints";
    return false;
  }
  bool restore(int, std::string &error) override {
    error = "stepwise GLM verification keeps no target checkpoints";
    return false;
  }
  void release(int) override {}

 private:
  StreamingEngine &engine_;
  RAMSafetyManager &ram_;
  LockFreePrefetcher &prefetcher_;
  std::vector<float> hidden_;
};

}  // namespace

bool glm_graph_mtp_run(StreamingEngine &engine, RAMSafetyManager &ram_mgr,
                       LockFreePrefetcher &prefetcher,
                       const std::vector<int> &prompt_ids,
                       const std::vector<float> &prompt_hidden,
                       const std::vector<float> &last_logits, int max_new_tokens,
                       int eos_id, const SpecDistribution &distribution,
                       std::vector<int> &sequence, std::mt19937 &rng,
                       const MtpEmitFn &emit, std::string &error,
                       const SpecGreedy &greedy) {
  error.clear();
  const auto &c = engine.model_file.architecture_config;
  const size_t D = size_t(c.hidden), V = size_t(c.vocab);
  const size_t n = prompt_ids.size();
  const FullGraphModel *graph_model = engine.family_ops.graph_model;
  if (engine.family_ops.family != ModelFamily::GLM5NEXT || !engine.has_mtp_model ||
      !engine.mtp_enabled || !engine.mtp_graph_native || !graph_model ||
      !graph_model->enabled(engine, ModelGraphPhase::Decode)) {
    error = "graph-native GLM MTP needs GLM5NEXT, a separate MTP GGUF, mtp_enabled, "
            "mtp_graph and the full decode graph";
    return false;
  }
  if (n == 0 || sequence != prompt_ids || prompt_hidden.size() != n * D ||
      max_new_tokens <= 0) {
    error = "graph-native GLM MTP needs the trunk hidden rows of a fresh, fully "
            "prefilled prompt";
    return false;
  }

  const int max_draft = std::max(1, engine.mtp_draft_tokens);
  const int max_position = int(std::min<size_t>(
      size_t(std::max(engine.max_t, 1)), n + size_t(max_new_tokens) + size_t(max_draft) + 2));

  SpecPrompt prompt;
  prompt.tokens = prompt_ids;
  prompt.wide.resize(n * D);
  for (size_t i = 0; i < n; ++i)
    if (!normalized_target_hidden(engine, prompt_hidden.data() + i * D,
                                  prompt.wide.data() + i * D)) {
      error = "prompt hidden normalisation failed";
      return false;
    }
  if (last_logits.size() != V || !all_finite(last_logits)) {
    error = "prompt last-token logits are missing or non-finite";
    return false;
  }
  prompt.last_logits = last_logits;

  // The target's decode graph must be resident BEFORE the draft claims device
  // memory: the draft would otherwise starve the decode build's free-VRAM
  // floor and the target would run in a different configuration.
  {
    const int build_token = prompt_ids.back();
    const ModelGraphRequest request{ModelGraphPhase::Decode, 1, int(n), &build_token,
                                    nullptr, nullptr, 0};
    if (!graph_model->build(engine, request)) {
      error = "target decode graph could not be built before draft admission";
      return false;
    }
  }

  glm5next_mtp::Options options;
  options.device = engine.mtp_draft_device >= 0
                       ? engine.mtp_draft_device
                       : (engine.gpu_device_id >= 0 ? engine.gpu_device_id : 0);
  options.capacity = max_position;
  options.device_budget = kDraftBudgetBytes;
  std::shared_ptr<StreamingEngine> borrowed(std::shared_ptr<void>(), &engine);
  const auto setup_started = std::chrono::steady_clock::now();
  auto runtime = glm5next_mtp::create(borrowed, options, error);
  if (!runtime) return false;
  // The draft may live on another GPU; the trunk's calls expect their own device current.
  if (engine.gpu_device_id >= 0) cudaSetDevice(engine.gpu_device_id);
  const auto &memory = runtime->memory();
  LOG_INFO("[GLM-MTP-GRAPH-SETUP] setup_ms=%.2f weights=%zu state=%zu "
           "device_workspace=%zu host_workspace=%zu\n",
           std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - setup_started).count(),
           memory.weights, memory.state, memory.device_workspace, memory.host_workspace);

  GlmGraphTarget target(engine, ram_mgr, prefetcher);
  GraphMtpDraft draft(
      std::move(runtime),
      [&engine](int token, float *out) { return spec_embed_token(engine, token, out); }, D);
  const SpecConfig config{V, D, max_draft, max_new_tokens, eos_id, max_position,
                          /*batch_verify=*/false};
  SpecStats stats;
  const bool ok = speculate(
      target, draft, config, prompt, distribution, rng,
      [&](int token) { return spec_emit_token(sequence, token, eos_id, emit); }, stats,
      error, greedy);
  mtp_graph_report(stats);
  return ok;
}

#else  // !ZEROMOE_USE_GGML_CUDA

bool glm_graph_mtp_run(StreamingEngine &, RAMSafetyManager &, LockFreePrefetcher &,
                       const std::vector<int> &, const std::vector<float> &,
                       const std::vector<float> &, int, int,
                       const zeromoe::graph::SpecDistribution &, std::vector<int> &,
                       std::mt19937 &, const MtpEmitFn &, std::string &error,
                       const zeromoe::graph::SpecGreedy &) {
  error = "graph-native GLM MTP requires the CUDA build";
  return false;
}

#endif
