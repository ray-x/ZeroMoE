// dflash2_draft.hpp -- DFlash 2 block-diffusion drafter (arch "dflash", DFlash2
// variant) as ggml graphs on one CUDA device.
//
// Contract matches models/spec/drafter.hpp, so it can be produced by
// drafter_factory (kind = "dflash2") and consumed by a SpecDraft adapter:
//
//   inject(features, pos): one committed position's target taps (5 x 2048,
//                          concatenated) -> fc -> enc norm -> per-layer K/V rows
//                          written into each layer's sliding ring.
//   draft(anchor, pos):    one block (anchor + mask slots) -> block_size proposed
//                          tokens and a per-slot confidence. The trained block is
//                          anchor + (block_size) mask slots; slot i sits at
//                          pos + i and predicts the token AT pos + i (in-place
//                          denoising), so slot 0 is context and proposals are
//                          slots 1..block_size for positions pos+1..pos+block_size.
//
// See docs/design/dflash2-block-drafter.md for the op sequence this must match
// (llama.cpp src/models/dflash.cpp at 8baabd53).
#pragma once

#include "drafter.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace zeromoe::dflash2 {

using DraftResult = zeromoe::spec::DraftBlock;

class Draft final : public zeromoe::spec::Drafter {
 public:
  // draft_path: the DFlash2 GGUF. target_path: a target GGUF shard holding
  // token_embd.weight and output.weight. device: CUDA ordinal.
  static std::unique_ptr<Draft> load(const std::string &draft_path,
                                     const std::string &target_path, int device,
                                     std::string &err,
                                     const std::string &vocab_path = {},
                                     const std::string &weight_type = "q8_0");
  ~Draft() override;

  int block_size() const override;  // proposals per draft() call = trained block - 1
  int trained_block_size() const;   // slots per pass (anchor + mask slots)
  int window() const override;
  int n_embd() const override;
  int n_taps() const override;
  const std::vector<int> &tap_layers() const override;
  int mask_token() const;

  bool inject(const float *features, int pos, double *ms = nullptr) override;
  void reset() override;
  bool draft(int anchor_token, int anchor_pos, DraftResult &out) override;

  struct Impl;

 private:
  explicit Draft(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zeromoe::dflash2
