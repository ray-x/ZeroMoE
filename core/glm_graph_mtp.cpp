#include "glm_graph_mtp.hpp"

#include "engine.hpp"
#include "full_graph_model.hpp"
#include "graph_settings_global.hpp"
#include "logger.hpp"
#include "mtp_graph_report.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "glm5next_mtp_graph.hpp"
#include "glm_graph_target.hpp"
#include "mtp_graph_draft.hpp"
#include "mtp_graph_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <memory>

namespace {

using namespace zeromoe::graph;

}  // namespace

bool glm_graph_mtp_run(StreamingEngine &engine, RAMSafetyManager &ram_mgr,
                       LockFreePrefetcher &prefetcher,
                       const std::vector<int> &prompt_ids,
                       const std::vector<float> &prompt_hidden,
                       const std::vector<float> &last_logits, int max_new_tokens,
                       int eos_id, const SpecDistribution &distribution,
                       std::vector<int> &sequence, std::mt19937 &rng,
                       const MtpEmitFn &emit, std::string &error,
                       const SpecGreedy &greedy, const SpecSupport &support) {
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
    if (!glm_normalized_target_hidden(engine, prompt_hidden.data() + i * D,
                                      prompt.wide.data() + i * D)) {
      error = "prompt hidden normalisation failed";
      return false;
    }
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

  glm5next_mtp::Options options;
  options.device = engine.mtp_draft_device >= 0
                       ? engine.mtp_draft_device
                       : (engine.gpu_device_id >= 0 ? engine.gpu_device_id : 0);
  options.capacity = max_position;
  options.cpu_experts = zeromoe::graphsettings::active_settings().tun.mtp_cpu_experts.value != 0;
  options.cpu_threads = engine.omp_max_threads;
  options.device_budget = glm5next_mtp::draft_budget_bytes(engine, options.capacity, options.cpu_experts);
  if (!options.device_budget) {
    error = "the MTP GGUF is not a valid GLM NextN draft for this trunk";
    return false;
  }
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

  // Times the draft's steps (the shared GraphMtpDraft is left untouched).
  struct TimedDraft final : SpecDraft {
    explicit TimedDraft(SpecDraft &d) : inner(d) {}
    bool step(int token, int position, std::span<const float> hidden, std::span<float> next_hidden,
              std::span<float> logits, std::string &error) override {
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = inner.step(token, position, hidden, next_hidden, logits, error);
      ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ++steps;
      return ok;
    }
    bool rewind(int position, std::string &error) override { return inner.rewind(position, error); }
    int next_position() const override { return inner.next_position(); }
    SpecDraft &inner;
    double ms = 0.0;
    int steps = 0;
  };
  GlmGraphTarget stepwise_target(engine, ram_mgr, prefetcher, GlmGraphTarget::Wide::NormalizedHidden);
  GlmWindowTarget window_target(engine, GlmGraphTarget::Wide::NormalizedHidden, window);
  GlmAdaptiveTarget adaptive_target(stepwise_target, window_target);
  SpecTarget &target = !use_window ? static_cast<SpecTarget &>(stepwise_target)
                       : engine.spec_adaptive ? static_cast<SpecTarget &>(adaptive_target)
                                              : static_cast<SpecTarget &>(window_target);
  // Window verification: one size (the decode graph is rebuilt to change it), plain rounds on the one-token graph
  // at a rebuild per switch. Stepwise verification: plain rounds are the same graph, so switching is free.
  zeromoe::spec::WindowPolicy::Options policy_options;
  policy_options.block = max_draft + 1;
  policy_options.sizes = use_window ? std::vector<int>{window} : std::vector<int>{};
  policy_options.plain = true;
  policy_options.switch_ms = use_window ? 150.0 : 0.0;
  // The policy outlives the request: what it measured (plain step, verify, switch cost, acceptance by confidence)
  // carries over, so later requests start in the better mode instead of paying the learning switches again.
  static std::unique_ptr<zeromoe::spec::WindowPolicy> kept_policy;
  static std::pair<int, bool> kept_key{-1, false};
  if (!kept_policy || kept_key != std::pair<int, bool>{policy_options.block, use_window}) {
    kept_policy = std::make_unique<zeromoe::spec::WindowPolicy>(policy_options);
    kept_key = {policy_options.block, use_window};
  }
  zeromoe::spec::WindowPolicy &policy = *kept_policy;
  GraphMtpDraft draft(
      std::move(runtime),
      [&engine](int token, float *out) { return spec_embed_token(engine, token, out); }, D);
  SpecConfig config{V, D, max_draft, max_new_tokens, eos_id, max_position, /*batch_verify=*/true};
  if (engine.spec_adaptive) config.policy = &policy;
  if (!spec_load_follow(engine.spec_follow_tokens, max_new_tokens, config.follow, error)) return false;
  if (!config.follow.empty())
    LOG_INFO("[GLM-MTP] following %zu given tokens (%s)\n", config.follow.size(), engine.spec_follow_tokens.c_str());
  SpecStats stats;
  TimedDraft timed_draft(draft);
  const auto speculate_started = std::chrono::steady_clock::now();
  const bool ok = speculate(
      target, timed_draft, config, prompt, distribution, rng,
      [&](int token) { return spec_emit_token(sequence, token, eos_id, emit); }, stats,
      error, greedy, support);
  spec_dump_tokens(engine.spec_follow_dump, std::vector<int>(sequence.begin() + long(n), sequence.end()));
  LOG_INFO("[GLM-MTP-PROFILE] speculate=%.1f ms, draft steps=%d total %.1f ms (%.2f ms each)\n",
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - speculate_started).count(),
           timed_draft.steps, timed_draft.ms, timed_draft.steps ? timed_draft.ms / timed_draft.steps : 0.0);
  mtp_graph_report(stats);
  if (engine.spec_adaptive)
    LOG_INFO("[GLM-MTP-POLICY] plain rounds %llu of %llu, graph switches %llu (%.0f ms each), plain step %.1f ms, "
             "%d-row verify %.1f ms, drafting %s\n",
             (unsigned long long)stats.plain_rounds, (unsigned long long)stats.cycles,
             (unsigned long long)stats.mode_switches, policy.switch_ms(), policy.cost(1), window,
             policy.cost(window), policy.skipping() ? "paused" : "on");
  return ok;
}

#else  // !ZEROMOE_USE_GGML_CUDA

bool glm_graph_mtp_run(StreamingEngine &, RAMSafetyManager &, LockFreePrefetcher &,
                       const std::vector<int> &, const std::vector<float> &,
                       const std::vector<float> &, int, int,
                       const zeromoe::graph::SpecDistribution &, std::vector<int> &,
                       std::mt19937 &, const MtpEmitFn &, std::string &error,
                       const zeromoe::graph::SpecGreedy &, const zeromoe::graph::SpecSupport &) {
  error = "graph-native GLM MTP requires the CUDA build";
  return false;
}

#endif
