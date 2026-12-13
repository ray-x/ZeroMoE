#pragma once

#include "mtp_graph_contract.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "graph_core.hpp"

#include <functional>
#include <map>

namespace zeromoe::graph {

struct MtpGraphState : GraphCore {
  std::shared_ptr<StreamingEngine> owner;
  ggml_context *weight_ctx = nullptr;
  ggml_context *state_ctx = nullptr;
  ggml_tensor *embedding = nullptr;
  ggml_tensor *hidden = nullptr;
  std::map<std::string, ggml_tensor *> diagnostics;
  // (first position, rows this replay appends)
  std::function<std::string(int, int)> prepare_position;
  int window_start = 0;  // attention mask hides draft rows below this position (skip_to)
  // Builders that can be admitted by allocating once set this: create() then allocates the scheduler
  // workspace on the first build and checks the real sizes, instead of measuring on a throwaway build.
  bool allocate_to_measure = false;
  std::function<bool()> bindings_valid;
  // Empty: logits index = token id over the full vocabulary. Otherwise the draft head scores only these tokens
  // (unique ids, logits[i] is the score of logit_token_ids[i]) and the runtime expands to the full vocabulary with -inf.
  std::vector<int32_t> logit_token_ids;
  // The head tensor is bound to another graph's device buffer (not uploaded into this draft's weights).
  bool head_aliased = false;
  // Optional device top-k of the draft logits: ids [k, rows] over the scored
  // subset and their values [1, k, rows].
  ggml_tensor *logits_topk_idx = nullptr, *logits_topk_val = nullptr;
  int logits_topk_k = 0;
  size_t device_weight_bytes = 0;
  size_t device_state_bytes = 0;

  ~MtpGraphState();
  ggml_context *make_context(size_t bytes);
};

struct MtpGraphMemory {
  size_t weights = 0;
  size_t state = 0;
  size_t device_workspace = 0;
  size_t host_workspace = 0;
  double measure_build_ms = 0.0;
  double execution_build_ms = 0.0;
  double scheduler_alloc_ms = 0.0;
  double reset_ms = 0.0;
  double total_setup_ms = 0.0;
};

class MtpGraphRuntime {
 public:
  using Builder = std::function<std::shared_ptr<MtpGraphState>(std::string &)>;

  static std::unique_ptr<MtpGraphRuntime> create(
      MtpGraphShape shape, size_t device_budget, const Builder &build,
      std::string &error);
  ~MtpGraphRuntime();
  MtpGraphRuntime(const MtpGraphRuntime &) = delete;
  MtpGraphRuntime &operator=(const MtpGraphRuntime &) = delete;

  bool replay(const MtpGraphRequest &request, std::string &error);
  bool reset(std::string &error);
  // Drops draft K/V rows at or after `position` (see MtpGraphCursor::rewind).
  // Invalidates diagnostics from the last replay.
  bool rewind(int position, std::string &error);
  // Begin an empty session at `position`; rows below it stay masked out of the draft's attention.
  bool skip_to(int position, std::string &error);
  bool read_diagnostic(const std::string &name, std::span<float> output,
                       std::string &error) const;
  bool read_ids(const std::string &name, std::span<int32_t> output,
                std::string &error) const;
  // Support (token ids) of the last replay's device top-k, per row; null when
  // the draft graph has no top-k or the row was padded.
  const std::vector<int> *last_support(int row) const {
    if (row < 0 || size_t(row) >= support_.size() || support_[size_t(row)].empty())
      return nullptr;
    return &support_[size_t(row)];
  }
  int next_position() const { return cursor_.next_position(); }
  int max_rows() const { return cursor_.shape().tokens; }
  const MtpGraphMemory &memory() const { return memory_; }
  size_t replay_count() const { return replay_count_; }
  size_t build_count() const { return build_count_; }

 private:
  explicit MtpGraphRuntime(MtpGraphShape shape) : cursor_(shape) {}
  MtpGraphCursor cursor_;
  MtpGraphMemory memory_;
  std::shared_ptr<MtpGraphState> state_;
  std::vector<float> embed_pad_, hidden_pad_;
  std::vector<float> hidden_scratch_, logits_scratch_;
  std::vector<std::vector<int>> support_;
  std::vector<int32_t> prev_topk_ids_;
  int prev_topk_k_ = 0, prev_topk_rows_ = 0;
  const float *topk_buf_ = nullptr;
  bool logits_pinned_ = false;
  void pin_logits_scratch();
  size_t workspace_reservation_ = 0;
  size_t replay_count_ = 0;
  size_t build_count_ = 0;
  bool has_output_ = false;
};

} // namespace zeromoe::graph
#endif
