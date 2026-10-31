#pragma once

// Stepwise SpecTarget over the GLM5NEXT full-graph decode path, shared by the
// graph-native MTP and DFlash2 drivers. Each step runs one token through the
// production decode graph (embedding -> HC expand -> layers_forward_gguf with
// the logits destination installed for exactly this call). Anything that is not
// the full graph is an error: there is no layered fallback. The recurrent KDA
// state needs no checkpoint because verification is stepwise (see speculate()).

#include "engine.hpp"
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

}  // namespace zeromoe::graph
