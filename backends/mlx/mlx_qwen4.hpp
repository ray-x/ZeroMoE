#pragma once

#include "mlx_model.hpp"

#include <memory>
#include <string>
#include <vector>

namespace zeromoe::mlx {

// Qwen4 (GGUF architecture "qwen4exp"), text only. The routed experts stay in
// the IQ blocks of the file. Token embeddings and the n-gram table are read
// from the file row by row and never loaded; the n-gram table may be on another
// disk, as the second file of a split GGUF. Stage order follows llama.cpp's
// src/models/qwen4exp.cpp. With the draft "mtp" the file's multi-token
// prediction block guesses ahead and the model checks the guesses.
class MlxQwen4 : public MlxModel {
public:
  // `path`: the first .gguf file or a directory with exactly one model.
  // True when it is a GGUF model; `file` is then its first file.
  static bool find(const std::string &path, std::string &file);

  MlxQwen4();
  ~MlxQwen4() override;
  bool load(const std::string &path, const MlxSessionOptions &options,
            std::string &error) override;
  bool forward(const std::vector<int> &tokens, std::vector<float> &logits,
               std::string &error) override;
  bool step(int token, const MlxSamplingOptions &sampling, std::vector<int> &next,
            std::string &error) override;
  DraftStats draft_stats() const override;
  Stats stats() const override;
  bool dump_usage(const std::string &path, std::string &error) const override;
  int prefill_batch(int) const override;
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
