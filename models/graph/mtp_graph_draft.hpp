#pragma once

// SpecDraft over a graph-native MTP draft runtime (MtpGraphRuntime).
//
// Model independent: the model supplies the runtime (its own graph builder,
// see models/qwen/qwen4exp_mtp_graph.cpp for the Qwen4Exp one) and an
// embedding lookup. Everything else the speculation driver needs from a draft
// (append a row, rewind, report the next position) is the runtime's cursor.

#if defined(ZEROMOE_USE_GGML_CUDA)

#include "mtp_graph_runtime.hpp"
#include "mtp_speculation.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nvtx_range.hpp"

namespace zeromoe::graph {

class GraphMtpDraft final : public SpecDraft {
 public:
  // Writes the embedding of `token` (`embed_width` floats) to `out`.
  using EmbedFn = std::function<bool(int token, float *out)>;

  GraphMtpDraft(std::unique_ptr<MtpGraphRuntime> runtime, EmbedFn embed,
                size_t embed_width)
      : runtime_(std::move(runtime)), embed_(std::move(embed)),
        embed_width_(embed_width), embedding_(embed_width) {}

  bool step(int token, int position, std::span<const float> hidden,
            std::span<float> next_hidden, std::span<float> logits,
            std::string &error) override {
    return step_rows(std::span<const int>(&token, 1), position, hidden,
                     next_hidden, logits, error);
  }

  // Append `tokens.size()` consecutive rows in one submission. The rows are
  // causal: row t+1 attends to row t's K/V written by the same replay.
  bool step_rows(std::span<const int> tokens, int position,
                 std::span<const float> hidden, std::span<float> next_hidden,
                 std::span<float> logits, std::string &error) {
    ZE_NVTX("dr.step");
    const size_t n = tokens.size();
    if (n == 0) {
      error = "draft batch is empty";
      return false;
    }
    embedding_.resize(n * embed_width_);
    for (size_t i = 0; i < n; ++i) {
      if (!embed_(tokens[i], embedding_.data() + i * embed_width_)) {
        error = "draft token embedding failed";
        return false;
      }
    }
    MtpGraphRequest r;
    r.position = position;
    r.n_tokens = static_cast<int>(n);
    r.embedding = embedding_;
    r.hidden = hidden;
    r.next_hidden = next_hidden;
    r.logits = logits;
    return runtime_->replay(r, error);
  }
  int max_rows() const { return runtime_->max_rows(); }
  const std::vector<int> *last_support(int row) const override {
    return runtime_->last_support(row);
  }
  bool rewind(int position, std::string &error) override {
    return runtime_->rewind(position, error);
  }
  int next_position() const override { return runtime_->next_position(); }
  bool skip_to(int position, std::string &error) override { return runtime_->skip_to(position, error); }
  const MtpGraphMemory &memory() const { return runtime_->memory(); }
  // Hands the runtime back (e.g. to keep its uploaded weights for the next request); the draft is unusable after.
  std::unique_ptr<MtpGraphRuntime> release() { return std::move(runtime_); }

 private:
  std::unique_ptr<MtpGraphRuntime> runtime_;
  EmbedFn embed_;
  size_t embed_width_ = 0;
  std::vector<float> embedding_;
};

}  // namespace zeromoe::graph

#endif
