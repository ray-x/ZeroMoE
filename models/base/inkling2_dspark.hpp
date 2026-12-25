// inkling2_dspark.hpp -- the DSpark (DFlash) draft of Inkling 2 Mini as ggml graphs on the target's CUDA device.
//
// Port of llama.cpp src/models/dspark.cpp graph_dspark and dflash.cpp (commit a105b192) for a draft GGUF with
// per-layer context K/V (blk.N.ctx_mix) and the recurrent Markov head (dflash.has_markov_context).
//
//   inject(taps, pos, n): committed positions' target features (taps on dflash.target_layers, counted in layer
//                         visits) -> each draft layer's K/V rows, and the head's context row per position.
//   draft(embedding, pos): one block (anchor + mask rows) -> block_size - 1 greedy tokens after the anchor.
//
// The target's output head is shared with the draft; the anchor's embedding is passed in by the caller.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"

struct GGUFFile;

namespace inkling2 {

class DSparkDraft {
 public:
  // Loads every draft tensor onto `backend`. `head` is the target's uploaded output.weight. `capacity` is the number
  // of target positions. Throws std::runtime_error on an unsupported or malformed draft.
  // `draft_vocab` (optional): the token ids the draft head scores; the target still verifies every token, so output is
  // unchanged and only acceptance can move.
  DSparkDraft(GGUFFile &file, ggml_backend_t backend, ggml_tensor *head, int hidden, int capacity,
              const std::vector<int32_t> &draft_vocab = {});
  ~DSparkDraft();
  DSparkDraft(const DSparkDraft &) = delete;
  DSparkDraft &operator=(const DSparkDraft &) = delete;

  // Device bytes of the draft's weights and K/V rows (memory planning).
  static size_t device_bytes(const GGUFFile &file, int capacity, size_t head_bytes = 0, size_t draft_vocab = 0);

  size_t allocated_bytes() const;              // device bytes this draft holds
  int block_size() const;                      // anchor + drafted positions
  const std::vector<int> &tap_layers() const;  // target layer visits, in tap order

  // taps: [n][n_taps * hidden], row t for position pos + t.
  void inject(const float *taps, int pos, int n);
  struct Draft {
    std::vector<int> tokens;       // `count` greedy tokens after the anchor
    std::vector<float> confidence; // the draft head's softmax probability of each token
  };
  // `embedding` is the anchor token's target embedding row; positions < anchor_pos must have been injected.
  // `count` limits the sequential token chain (1 .. block_size - 1); the tokens it returns are the same ones a full
  // draft would return, only cheaper.
  Draft draft(const float *embedding, int anchor_token, int anchor_pos, int count);

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace inkling2
