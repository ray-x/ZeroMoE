#include "nemochonk_graph_mtp.hpp"

#include "engine.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "graph_settings_global.hpp"
#include "logger.hpp"
#include "mtp_graph_draft.hpp"
#include "mtp_graph_report.hpp"
#include "nemochonk_graph.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace {
using namespace zeromoe::graph;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// The draft reads the hidden state after the model's output norm.
class OutputNorm {
 public:
  explicit OutputNorm(StreamingEngine &engine) : eps_(engine.model_file.architecture_config.eps) {
    const auto it = engine.model_file.tensors.find("output_norm.weight");
    const size_t D = size_t(engine.model_file.architecture_config.hidden);
    if (it == engine.model_file.tensors.end() || it->second.type != GGUFType::F32 ||
        it->second.size_bytes != D * sizeof(float))
      return;
    if (const void *data =
            engine.model_file.mmap_bytes(it->second, it->second.offset, D * sizeof(float))) {
      gain_.resize(D);
      std::memcpy(gain_.data(), data, D * sizeof(float));
    }
  }
  bool ready() const { return !gain_.empty(); }
  void apply(const float *in, float *out) const {
    double sum = 0.0;
    for (size_t i = 0; i < gain_.size(); ++i) sum += double(in[i]) * in[i];
    const float scale = 1.0f / std::sqrt(float(sum / double(gain_.size())) + eps_);
    for (size_t i = 0; i < gain_.size(); ++i) out[i] = in[i] * scale * gain_[i];
  }

 private:
  float eps_;
  std::vector<float> gain_;
};

// The full graph: one-token steps, and windows of a fixed number of tokens (a shorter one is padded
// and only its own tokens are kept).
class WindowTarget final : public SpecTarget {
 public:
  WindowTarget(StreamingEngine &engine, const OutputNorm &norm)
      : engine_(engine), norm_(norm), window_(size_t(nemochonk_window_tokens())) {}
  bool supports_batch() const override { return true; }
  bool supports_prefix_commit() const override { return true; }
  bool step(int token, int position, std::span<float> wide, std::span<float> logits,
            std::string &error) override {
    const auto started = Clock::now();
    const auto &c = engine_.model_file.architecture_config;
    hidden_.resize(window_ * size_t(c.hidden));
    if (wide.size() != size_t(c.hidden) || logits.size() != size_t(c.vocab) ||
        !spec_embed_token(engine_, token, hidden_.data())) {
      error = "invalid step buffers or token";
      return false;
    }
    if (!nemochonk_graph_run(engine_, hidden_.data(), 1, position, logits.data(), c.vocab)) {
      error = "decode step failed: " + engine_.qwen4exp_full_graph_failure;
      return false;
    }
    engine_.full_graph_output_ready = engine_.qwen4exp_full_graph_logits_ready =
        false;  // consumed here
    norm_.apply(hidden_.data(), wide.data());
    plain_ms += ms_since(started);
    ++plain_steps;
    return true;
  }
  bool step_batch(std::span<const int> tokens, int position, std::span<float> wide,
                  std::span<float> logits, std::string &error) override {
    const auto started = Clock::now();
    const auto &c = engine_.model_file.architecture_config;
    const size_t D = size_t(c.hidden), V = size_t(c.vocab), n = tokens.size();
    if (!n || n > window_ || wide.size() != n * D || logits.size() != n * V) {
      error = "window buffers have the wrong size";
      return false;
    }
    hidden_.resize(window_ * D);
    logits_.resize(window_ * V);
    for (size_t i = 0; i < window_; ++i)
      if (!spec_embed_token(engine_, tokens[std::min(i, n - 1)], hidden_.data() + i * D)) {
        error = "token embedding failed";
        return false;
      }
    if (!nemochonk_window_run(engine_, hidden_.data(), position, logits_.data())) {
      error = "window step failed: " + engine_.qwen4exp_full_graph_failure;
      return false;
    }
    engine_.full_graph_output_ready = engine_.qwen4exp_full_graph_logits_ready =
        false;  // consumed here
    std::copy_n(logits_.begin(), n * V, logits.begin());
    for (size_t i = 0; i < n; ++i) norm_.apply(hidden_.data() + i * D, wide.data() + i * D);
    if (!std::all_of(wide.begin(), wide.end(), [](float x) { return std::isfinite(x); })) {
      error = "window step produced a non-finite hidden state";
      return false;
    }
    position_ = position;
    ms += ms_since(started);
    ++steps;
    return true;
  }
  bool commit_prefix(int m, std::string &error) override {
    if (nemochonk_window_commit(position_, m)) return true;
    error = "keeping the accepted tokens failed";
    return false;
  }
  bool save(int &, std::string &error) override {
    error = "windows keep no checkpoints";
    return false;
  }
  bool restore(int, std::string &error) override {
    error = "windows keep no checkpoints";
    return false;
  }
  void release(int) override {}
  double ms = 0.0, plain_ms = 0.0;
  int steps = 0, plain_steps = 0;

 private:
  StreamingEngine &engine_;
  const OutputNorm &norm_;
  size_t window_;
  int position_ = 0;
  std::vector<float> hidden_, logits_;
};

// GraphMtpDraft with a timer.
class TimedDraft final : public SpecDraft {
 public:
  explicit TimedDraft(GraphMtpDraft &draft) : draft_(draft) {}
  bool step(int token, int position, std::span<const float> hidden, std::span<float> next_hidden,
            std::span<float> logits, std::string &error) override {
    const auto started = Clock::now();
    const bool ok = draft_.step(token, position, hidden, next_hidden, logits, error);
    ms += ms_since(started);
    ++steps;
    return ok;
  }
  bool step_rows(std::span<const int> tokens, int position, std::span<const float> hidden,
                 std::span<float> next_hidden, std::span<float> logits,
                 std::string &error) override {
    const auto started = Clock::now();
    const bool ok = draft_.step_rows(tokens, position, hidden, next_hidden, logits, error);
    ms += ms_since(started);
    ++steps;
    return ok;
  }
  int max_rows() const override { return draft_.max_rows(); }
  bool rewind(int position, std::string &error) override { return draft_.rewind(position, error); }
  int next_position() const override { return draft_.next_position(); }
  bool skip_to(int position, std::string &error) override {
    return draft_.skip_to(position, error);
  }
  double ms = 0.0;
  int steps = 0;

 private:
  GraphMtpDraft &draft_;
};
}  // namespace

bool nemochonk_graph_mtp_run(StreamingEngine &engine, const std::vector<int> &prompt_ids,
                             const std::vector<float> &prompt_hidden,
                             const std::vector<float> &last_logits, int max_new_tokens, int eos_id,
                             const SpecDistribution &distribution, std::vector<int> &sequence,
                             std::mt19937 &rng, const MtpEmitFn &emit, std::string &error,
                             const SpecGreedy &greedy, const SpecSupport &support) {
  error.clear();
  const auto &c = engine.model_file.architecture_config;
  const size_t D = size_t(c.hidden), V = size_t(c.vocab), n = prompt_ids.size();
  const int window = nemochonk_window_tokens();
  auto &runtime = nemochonk_draft();
  const OutputNorm norm(engine);
  if (window < 2 || !runtime || !norm.ready()) {
    error = "the MTP draft layer is not loaded";
    return false;
  }
  if (!n || sequence != prompt_ids || prompt_hidden.size() != n * D || last_logits.size() != V ||
      max_new_tokens <= 0) {
    error = "speculative decoding needs a fresh, fully prefilled prompt";
    return false;
  }
  SpecPrompt prompt;
  prompt.tokens = prompt_ids;
  prompt.last_logits = last_logits;
  prompt.wide.resize(n * D);
  for (size_t i = 0; i < n; ++i)
    norm.apply(prompt_hidden.data() + i * D, prompt.wide.data() + i * D);
  if (!runtime->reset(error)) return false;

  WindowTarget target(engine, norm);
  GraphMtpDraft graph_draft(
      std::move(runtime),
      [&engine](int token, float *out) { return spec_embed_token(engine, token, out); }, D);
  TimedDraft draft(graph_draft);
  // The last tokens of a window may be padding: keep room for them in the context.
  SpecConfig config{
      V, D, window - 1, max_new_tokens, eos_id, engine.max_t - window, /*batch_verify=*/true};
  using zeromoe::graphsettings::Family;
  config.draft_prompt_window = int(std::max(
      0L, zeromoe::graphsettings::settings_for(Family::NemoChonk).tun.mtp_prompt_window.value));
  // Both graphs are resident, so each round can verify the draft or, when the draft is not
  // confident enough, run one plain step. What the policy has learned about costs and confidence is
  // kept between requests.
  static std::unique_ptr<zeromoe::spec::WindowPolicy> policy;
  static int policy_window = 0;
  if (!policy || policy_window != window) {
    zeromoe::spec::WindowPolicy::Options options;
    options.block = window;
    options.sizes = {window};
    options.measure_rounds = 2;
    options.patient = options.robust_costs =
        true;  // the first window after a long prompt is several times slower
    options.gain_keep =
        0.95;                // a round with one draft wins or loses outright, so judge many of them
    options.probe_max = 48;  // a probe first replays the tokens since the pause through the draft
    policy = std::make_unique<zeromoe::spec::WindowPolicy>(options);
    policy_window = window;
  }
  policy->expect_change();
  config.policy = policy.get();
  config.batch_prompt = true;
  bool ok = spec_load_follow(engine.spec_follow_tokens, max_new_tokens, config.follow, error);
  SpecStats stats;
  const auto started = Clock::now();
  ok = ok && speculate(
                 target, draft, config, prompt, distribution, rng,
                 [&](int token) { return spec_emit_token(sequence, token, eos_id, emit); }, stats,
                 error, greedy, support);
  spec_dump_tokens(engine.spec_follow_dump,
                   std::vector<int>(sequence.begin() + long(n), sequence.end()));
  LOG_INFO(
      "[NEMOCHONK-MTP] %.0f ms for %llu tokens: %d windows of %d tokens at %.2f ms, %d draft steps "
      "at %.2f ms, "
      "%d plain steps at %.2f ms\n",
      ms_since(started), (unsigned long long)stats.emitted, target.steps, window,
      target.steps ? target.ms / target.steps : 0.0, draft.steps,
      draft.steps ? draft.ms / draft.steps : 0.0, target.plain_steps,
      target.plain_steps ? target.plain_ms / target.plain_steps : 0.0);
  mtp_graph_report(stats);
  runtime = graph_draft.release();
  return ok;
}
#else
bool nemochonk_graph_mtp_run(StreamingEngine &, const std::vector<int> &,
                             const std::vector<float> &, const std::vector<float> &, int, int,
                             const zeromoe::graph::SpecDistribution &, std::vector<int> &,
                             std::mt19937 &, const MtpEmitFn &, std::string &error,
                             const zeromoe::graph::SpecGreedy &,
                             const zeromoe::graph::SpecSupport &) {
  error = "speculative decoding requires the CUDA build";
  return false;
}
#endif
