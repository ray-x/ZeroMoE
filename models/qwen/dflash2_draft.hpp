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

  // Gold-context check: output_norm -> restricted head -> argmax on an external
  // D-wide hidden state (e.g. the target's own pre-head hidden).
  bool head_argmax(const float *hidden_D, int &token);

  // The last block's post-output_norm hidden, [D, block slots] row-major per
  // slot (slot 0 first). Diagnostic for comparing with the target's own hidden.
  bool last_hidden(std::vector<float> &out);

  // The last block's restricted-head logits, [n_sub, block slots] row-major per
  // slot. Used by the acceptance probe for oracle@k and per-slot ranks.
  bool last_logits(std::vector<float> &out, int &n_sub);

  // Index of a full-vocabulary token in the restricted draft vocabulary, or -1
  // when the token is outside it (the head cannot propose it).
  int sub_index(int token) const;

  struct Impl;

 private:
  explicit Draft(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Teacher-forced acceptance probe (harness for the p2 gate). `taps` holds
// rows * n_taps * n_embd floats, row i being position i's taps. For every
// position it injects the taps, drafts a block from tokens[i] and compares the
// block against tokens[i+1..]. Loads the drafter from ZEROMOE_DFLASH2_DRAFT /
// ZEROMOE_DFLASH2_TARGET (and ZEROMOE_DFLASH2_VOCAB) once.
struct ProbeStats {
  long positions = 0;
  // Prefix-consistent acceptance at depth k: slot k matched AND every earlier
  // slot matched. accepted[k] is the count at depth k (0-based slot index).
  long accepted[8] = {0};
  // Oracle bounds: is the true token of slot k inside the restricted head's top
  // 1 / 4 / 16? topk[k][j] counts slot k with the truth at rank <= {1,4,16}.
  long topk[8][3] = {{0}};
  // Sum of the true token's rank per slot (for a mean-rank diagnostic).
  long rank_sum[8] = {0};
  // Truth outside the restricted draft vocabulary entirely: no candidate set can
  // contain it, so this is a hard ceiling of the vocab restriction.
  long outside[8] = {0};
  double ms_sum = 0.0;  // total draft() wall time, for the per-round cost
  // Accepted chain length (0..block_size) of the block drafted from anchor
  // position i, for every position with a truth; -1 where none was measured.
  // Used to simulate speculative rounds (each round jumps chain + 1).
  std::vector<int> chain_len;
};

// Simulated greedy speculative decoding over positions [first, chain_len.size()):
// each round drafts from the current anchor, accepts min(chain, max_draft)
// proposals plus the target's own token. Returns tokens per round (verify
// pass); rounds_out receives the round count.
double simulate_rounds(const ProbeStats &stats, size_t first, int max_draft,
                       long *rounds_out = nullptr);
bool probe_acceptance(const float *taps, int n_taps, int n_embd,
                      const std::vector<int> &tokens, ProbeStats &stats,
                      std::string &err);

// Gold-context check: apply the drafter's restricted head to the target's own
// pre-head hidden states (head_in, one n_embd row per position) and compare the
// argmax with the next token. A high rate exonerates the head gather and the
// vocabulary mapping, leaving the taps/block as the suspects.
bool probe_gold_head(const float *head_in, int n_embd,
                     const std::vector<int> &tokens, long &matches, long &n,
                     std::string &err);

// Gold reference without the prompt-text confound: compare the drafter's
// restricted head on the target's pre-head hidden against the target's own
// logits argmax for the same position(s).
bool probe_gold_vs_argmax(const float *head_in, size_t head_rows_n, int n_embd,
                          const std::vector<int32_t> &target_argmax,
                          long &matches, long &n, std::string &err);

}  // namespace zeromoe::dflash2
