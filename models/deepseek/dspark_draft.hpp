// dspark_draft.hpp -- the DSpark (DFlash) draft for DeepSeek-V4.1 Flash as ggml graphs on one CUDA device.
//
// Port of tools/dspark_study/draft.py (V4.1 single-pass hyper-connection semantics; upstream llama.cpp
// src/models/dflash.cpp graph_dsv41). The draft keeps every weight resident on its device: the draft GGUF
// (3 DSV4 stages, 128 experts, encoder, Markov and confidence heads) plus a copy of the target's LM head.
// The token embedding stays in host memory (rows are dequantised on the host per pass).
//
//   inject(features, pos): one committed position's target features (taps on target_layers, HC-stream means of
//                          each layer input, concatenated) -> each stage's roped K row in a 128-position ring.
//   draft(anchor, pos):    one block (anchor + mask tokens) -> block_size proposed tokens and confidences.
//
// Rings hold the features of positions < anchor position; the anchor's own features are never needed.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace zeromoe::dspark {

struct DraftResult {
  std::vector<int32_t> tokens;     // block_size proposed tokens (slot 0 predicts the token after the anchor)
  std::vector<float> confidence;   // confidence head per slot (sigmoid)
  double ms = 0.0;                 // graph wall time of this draft() call
};

// Load-time options (the engine's dspark_* config keys; the offline replay tool sets them from its command line).
struct DraftOptions {
  // File of "stage expert" lines: only those experts are kept on the device; others are fetched when routed.
  std::string resident_experts_file;
  // Count the routed experts per stage (Draft::expert_histogram()).
  bool expert_stats = false;
};

class Draft {
 public:
  // draft_path: dflash GGUF. target_path: a target GGUF shard holding token_embd.weight and output.weight
  // (any shard of a split works if it contains both; the other shards are not opened). device: CUDA ordinal.
  static std::unique_ptr<Draft> load(const std::string &draft_path, const std::string &target_path, int device,
                                     std::string &err, const DraftOptions &options = {});
  ~Draft();

  int block_size() const;
  int window() const;            // sliding window (ring length)
  int n_embd() const;
  int n_taps() const;            // number of target layers feeding the draft
  const std::vector<int> &target_layers() const;
  int mask_token() const;

  // features: n_taps * n_embd floats (tap 0 first). Returns false on a CUDA/graph failure.
  bool inject(const float *features, int pos, double *ms = nullptr);
  // Forget the ring (new request).
  void reset();
  bool draft(int anchor_token, int anchor_pos, DraftResult &out);
  // Keep the draft GPU at working clocks for about `microseconds` (one spinning thread on a side stream), so the
  // next draft() after an idle gap does not start at idle clocks. Cheap; call when the target pass starts.
  void keep_warm(int microseconds);
  // Per-stage routed-expert counts (only with DraftOptions::expert_stats / dspark_expert_stats).
  std::vector<std::vector<long>> expert_histogram() const;

  struct Impl;

 private:
  explicit Draft(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zeromoe::dspark
