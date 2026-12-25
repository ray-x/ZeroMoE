#pragma once

#include "mlx_model.hpp"

#include <memory>
#include <string>
#include <vector>

namespace zeromoe::mlx {

// MiniCPM5 MoE (model_type "minicpm5_moe") from oMLX oQh checkpoints: affine
// dense layers and Walsh-Hadamard-rotated routed experts with one scale per
// output row (oQh format version 1). Every tensor stays resident and each
// forward is one lazy MLX graph; there is no expert paging path.
class MlxMiniCpm5 : public MlxModel {
public:
  MlxMiniCpm5();
  ~MlxMiniCpm5() override;

  bool load(const std::string &model_dir, const MlxSessionOptions &options,
            std::string &error) override;
  bool forward(const std::vector<int> &tokens, std::vector<float> &logits,
               std::string &error) override;
  void reset() override;
  const MlxTokenizer &tokenizer() const override { return tokenizer_; }
  std::vector<int> prompt_tokens(const std::string &text,
                                 const MlxPromptOptions &options) const override;
  bool is_eos(int id) const override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  MlxTokenizer tokenizer_;
};

} // namespace zeromoe::mlx
