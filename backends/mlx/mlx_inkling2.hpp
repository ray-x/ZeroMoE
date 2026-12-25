#pragma once

#include "mlx_config.hpp"
#include "mlx_model.hpp"
#include "mlx_ops.hpp"
#include "mlx_tokenizer.hpp"
#include "mlx_weights.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace zeromoe::mlx {

class MlxInkling2 : public MlxModel {
public:
  MlxInkling2();
  ~MlxInkling2() override;
  MlxInkling2(const MlxInkling2 &) = delete;
  MlxInkling2 &operator=(const MlxInkling2 &) = delete;

  bool load(const std::string &model_dir, const MlxSessionOptions &options,
            std::string &error) override;

  // Runs one contiguous batch.  `tokens` must continue at position().
  bool forward(const std::vector<int> &tokens, std::vector<float> &logits,
               std::string &error) override;
  void reset() override;

  // Writes the accumulated per-(layer, expert) route histogram in the shared
  // "layer expert count" format (RouteUsage::dump in core/route_usage.hpp).
  bool dump_usage(const std::string &path, std::string &error) const override;
  // Preloads the highest-count experts from a usage file until the expert
  // cache reaches `fraction` of its capacity.
  bool preload_usage(const std::string &path, double fraction,
                     std::string &error);

  int position() const { return position_; }
  const MlxConfig &config() const { return config_; }
  const MlxTokenizer &tokenizer() const override { return tokenizer_; }
  std::vector<int> prompt_tokens(const std::string &text,
                                 const MlxPromptOptions &options) const override;
  bool is_eos(int id) const override { return id == config_.eos_token_id; }
  const MlxMemoryPlan &plan() const { return plan_; }

  Stats stats() const override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  MlxConfig config_;
  MlxTokenizer tokenizer_;
  MlxMemoryPlan plan_;
  int position_ = 0;
};

} // namespace zeromoe::mlx
