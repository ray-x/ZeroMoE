#pragma once

// Stepwise SpecTarget over the GLM5NEXT full-graph decode path, shared by the
// graph-native MTP and DFlash2 drivers. Each step runs one token through the
// production decode graph (embedding -> HC expand -> layers_forward_gguf with
// the logits destination installed for exactly this call). Anything that is not
// the full graph is an error: there is no layered fallback. The recurrent KDA
// state needs no checkpoint because verification is stepwise (see speculate()).

#include "engine.hpp"
#include "ggml_glm5next_graph.hpp"
#include "mtp_speculation.hpp"
#include "spec_tokens.hpp"

#include <algorithm>
#include <cmath>

extern void layers_forward_gguf(StreamingEngine &engine, RAMSafetyManager &ram_mgr,
                                LockFreePrefetcher &prefetcher, float *hidden_states, int S,
                                int pos_base, const int *token_ids);
extern void hc_expand_embedding(StreamingEngine &engine, const float *hidden_states, int S, int D);
extern void rmsnorm_row(float *out, const float *x, const float *w, int D, float eps);

namespace zeromoe::graph {

// output_norm of the trunk's raw (HC-collapsed) hidden row: the input the NextN block consumes.
inline bool glm_normalized_target_hidden(const StreamingEngine &engine, const float *raw, float *out) {
  const auto &c = engine.model_file.architecture_config;
  auto it = engine.resident_layers.find("output_norm.weight");
  if (it == engine.resident_layers.end() || !it->second.host_ptr) return false;
  rmsnorm_row(out, raw, reinterpret_cast<const float *>(it->second.host_ptr), c.hidden, c.eps);
  return std::all_of(out, out + c.hidden, [](float v) { return std::isfinite(v); });
}

class GlmGraphTarget final : public SpecTarget {
 public:
  // `wide` rows are the output_norm'd hidden (NextN bridge input) by default, or
  // the captured trunk feature row (engine.glm_feature_last) for a block drafter.
  enum class Wide { NormalizedHidden, CapturedFeatures };

  GlmGraphTarget(StreamingEngine &engine, RAMSafetyManager &ram, LockFreePrefetcher &prefetcher,
                 Wide wide)
      : engine_(engine), ram_(ram), prefetcher_(prefetcher), wide_(wide) {}

  bool step(int token, int position, std::span<float> wide, std::span<float> logits,
            std::string &error) override {
    const auto &c = engine_.model_file.architecture_config;
    const size_t D = size_t(c.hidden);
    const size_t width = wide_ == Wide::NormalizedHidden ? D : D * engine_.glm_feature_layers.size();
    if (wide.size() != width || logits.size() != size_t(c.vocab)) {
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
    if (!engine_.glm5next_full_graph_output_ready || !engine_.qwen4exp_full_graph_logits_ready) {
      error = "target step did not execute on the GLM full decode graph";
      return false;
    }
    engine_.glm5next_full_graph_output_ready = false;
    engine_.qwen4exp_full_graph_logits_ready = false;
    if (wide_ == Wide::NormalizedHidden) {
      if (!glm_normalized_target_hidden(engine_, hidden_.data(), wide.data())) {
        error = "target hidden normalisation failed";
        return false;
      }
    } else {
      if (engine_.glm_feature_last.size() != width) {
        error = "decode graph did not export the drafter feature rows";
        return false;
      }
      std::copy(engine_.glm_feature_last.begin(), engine_.glm_feature_last.end(), wide.begin());
    }
    const auto finite = [](std::span<const float> v) {
      return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
    };
    if (!finite(wide) || !finite(logits)) {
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
  Wide wide_;
  std::vector<float> hidden_;
};

// Verifies a whole window of tokens in ONE multi-token pass of the decode graph (built for
// `window` tokens; a short batch is padded with its last token and the padding is discarded).
// The pass keeps the KDA state after every token, so commit_prefix(m) just promotes snapshot m-1
// and a rejection costs a few device copies instead of a restore plus replay.
class GlmWindowTarget final : public SpecTarget {
 public:
  GlmWindowTarget(StreamingEngine &engine, GlmGraphTarget::Wide wide,
                  int window)
      : engine_(engine), wide_(wide), window_(window) {}

  bool supports_batch() const override { return true; }
  bool supports_prefix_commit() const override { return true; }

  bool step(int token, int position, std::span<float> wide, std::span<float> logits,
            std::string &error) override {
    const int tokens[1] = {token};
    return step_batch(std::span<const int>(tokens, 1), position, wide, logits, error) &&
           commit_prefix(1, error);
  }

  bool step_batch(std::span<const int> tokens, int position, std::span<float> wide,
                  std::span<float> logits, std::string &error) override {
    const auto &c = engine_.model_file.architecture_config;
    const size_t D = size_t(c.hidden), V = size_t(c.vocab), n = tokens.size();
    const size_t width = wide_ == GlmGraphTarget::Wide::NormalizedHidden
                             ? D : D * engine_.glm_feature_layers.size();
    if (n == 0 || n > size_t(window_) || wide.size() != n * width || logits.size() != n * V) {
      error = "window step buffers have the wrong size";
      return false;
    }
    padded_.assign(tokens.begin(), tokens.end());
    padded_.resize(size_t(window_), tokens.back());
    hidden_.assign(size_t(window_) * D, 0.0f);
    for (int i = 0; i < window_; ++i)
      if (!spec_embed_token(engine_, padded_[size_t(i)], hidden_.data() + size_t(i) * D)) {
        error = "token embedding failed";
        return false;
      }
    if (c.hc_mult > 1) hc_expand_embedding(engine_, hidden_.data(), window_, int(D));
    if (!glm5next_full_graph_window_prepare(engine_, position, window_)) {
      error = "window decode graph is not ready";
      return false;
    }
    all_logits_.resize(size_t(window_) * V);
    all_features_.assign(size_t(window_) * D * std::max<size_t>(1, engine_.glm_feature_layers.size()), 0.0f);
    if (!glm5next_full_graph_window_run(engine_, position, window_, hidden_.data(), all_logits_.data(),
                                        all_features_.data())) {
      error = "window decode graph execution failed";
      return false;
    }
    std::copy_n(all_logits_.begin(), n * V, logits.begin());
    for (size_t i = 0; i < n; ++i) {
      std::span<float> row = wide.subspan(i * width, width);
      if (wide_ == GlmGraphTarget::Wide::NormalizedHidden) {
        if (!glm_normalized_target_hidden(engine_, hidden_.data() + i * D, row.data())) {
          error = "target hidden normalisation failed";
          return false;
        }
      } else {
        std::copy_n(all_features_.begin() + i * width, width, row.begin());
      }
    }
    const auto finite = [](std::span<const float> v) {
      return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
    };
    if (!finite(wide) || !finite(logits)) {
      error = "window step produced non-finite output";
      return false;
    }
    position_ = position;
    return true;
  }

  bool commit_prefix(int m, std::string &error) override {
    if (glm5next_full_graph_window_commit(engine_, position_, m)) return true;
    error = "window prefix commit failed";
    return false;
  }
  bool save(int &, std::string &error) override {
    error = "window verification commits by prefix and keeps no checkpoints";
    return false;
  }
  bool restore(int, std::string &error) override {
    error = "window verification commits by prefix and keeps no checkpoints";
    return false;
  }
  void release(int) override {}

 private:
  StreamingEngine &engine_;
  GlmGraphTarget::Wide wide_;
  int window_;
  int position_ = 0;
  std::vector<int> padded_;
  std::vector<float> hidden_, all_logits_, all_features_;
};

// Plain rounds on the one-token decode graph, drafted rounds on the window graph. GLM5NEXT holds one decode graph at a
// time, so every change of kind rebuilds it (about 130 ms plus a host sync of the decode state); mode_switches()
// counts them for the window policy, which keeps them rare (models/spec/window_policy.hpp, expensive switching).
// Both kinds verify on the same committed state: the window commit and the one-token step both advance
// decode_last_pos, and a rebuild syncs the live state first.
class GlmAdaptiveTarget final : public SpecTarget {
 public:
  GlmAdaptiveTarget(GlmGraphTarget &plain, GlmWindowTarget &window) : plain_(plain), window_(window) {}

  bool supports_batch() const override { return true; }
  bool supports_prefix_commit() const override { return true; }
  uint64_t mode_switches() const override { return switches_; }

  bool step(int token, int position, std::span<float> wide, std::span<float> logits,
            std::string &error) override {
    note(Kind::Plain);
    return plain_.step(token, position, wide, logits, error);
  }
  bool step_batch(std::span<const int> tokens, int position, std::span<float> wide,
                  std::span<float> logits, std::string &error) override {
    note(Kind::Window);
    return window_.step_batch(tokens, position, wide, logits, error);
  }
  bool commit_prefix(int m, std::string &error) override { return window_.commit_prefix(m, error); }
  bool save(int &, std::string &error) override {
    error = "adaptive GLM verification keeps no checkpoints";
    return false;
  }
  bool restore(int, std::string &error) override {
    error = "adaptive GLM verification keeps no checkpoints";
    return false;
  }
  void release(int) override {}

 private:
  enum class Kind { None, Plain, Window };
  void note(Kind k) {
    if (last_ != Kind::None && last_ != k) ++switches_;
    last_ = k;
  }
  GlmGraphTarget &plain_;
  GlmWindowTarget &window_;
  Kind last_ = Kind::Window;  // speculation starts on the window graph built before draft admission
  uint64_t switches_ = 0;
};

}  // namespace zeromoe::graph
