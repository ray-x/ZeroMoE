#pragma once

#include "inkling2_draft_block.hpp"
#include "inkling2_draft_head.hpp"

#include <limits>
#include <span>

namespace inkling2 {

struct SmallDraftResult {
  std::array<int32_t, SmallDraftCheckpoint::block_size - 1> tokens{};
  std::array<float, SmallDraftCheckpoint::block_size - 1> margins{};
  int count = 0;
};

// Persistent BF16 DSpark draft graph. The graph shape is fixed to a padded
// context (`max_rows`, rounded to 8) and the true rows are a prefix, so the
// graph and its allocator are built once per request instead of once per
// block. The markov row is an input gather, not a build-time view. Features
// are uploaded incrementally: only rows appended since the previous call.
class SmallDraftRunner {
 public:
  SmallDraftRunner() = default;
  SmallDraftRunner(const SmallDraftRunner &) = delete;
  SmallDraftRunner &operator=(const SmallDraftRunner &) = delete;
  ~SmallDraftRunner() { reset(); }

  SmallDraftResult run(ggml_backend_t backend, const SmallDraftWeights &weights,
                       ggml_tensor *embedding_norm, ggml_tensor *output_weight,
                       ggml_tensor *fold, ggml_tensor *fold_bias,
                       int vocab, float softcap, int max_rows, int steps, bool reset,
                       std::span<const float> anchor, int32_t anchor_id,
                       std::span<const float> features,
                       int32_t first_position, int32_t anchor_position) {
    constexpr int hidden = SmallDraftCheckpoint::hidden;
    constexpr int width = hidden * SmallDraftCheckpoint::target_layers.size();
    constexpr int block = SmallDraftCheckpoint::block_size;
    const size_t rows = features.size() / width;
    if (steps <= 0) return {};
    steps = std::min(steps, block - 1);
    if (anchor.size() != hidden || anchor_id < 0 || anchor_id >= vocab ||
        !rows || features.size() % width || first_position < 0 ||
        anchor_position < first_position || size_t(anchor_position - first_position) != rows ||
        anchor_position > std::numeric_limits<int32_t>::max() - block)
      throw std::runtime_error("invalid Inkling draft inputs");
    if (max_rows < int(rows)) max_rows = int(rows);
    const int shape_rows = ((max_rows + 7) / 8) * 8;
    if (reset || !ctx_ || backend_ != backend || weights_ != &weights ||
        embedding_norm_ != embedding_norm || output_weight_ != output_weight ||
        fold_ != fold || fold_bias_ != fold_bias ||
        vocab_ != vocab || softcap_ != softcap || rows_ != shape_rows || steps_ != steps)
      build(backend, weights, embedding_norm, output_weight, fold, fold_bias,
            vocab, softcap, shape_rows, steps);

    if (reset || rows < size_t(uploaded_rows_)) {
      const std::vector<float> zeros(size_t(rows_) * width, 0.0f);
      ggml_backend_tensor_set(input_, zeros.data(), 0, zeros.size() * sizeof(float));
      const std::vector<int32_t> positions(size_t(rows_), 0);
      ggml_backend_tensor_set(input_pos_, positions.data(), 0, positions.size() * sizeof(int32_t));
      uploaded_rows_ = 0;
    }
    if (rows > size_t(uploaded_rows_)) {
      ggml_backend_tensor_set(input_, features.data() + size_t(uploaded_rows_) * width,
                              size_t(uploaded_rows_) * width * sizeof(float),
                              (rows - size_t(uploaded_rows_)) * width * sizeof(float));
      std::vector<int32_t> positions(rows - size_t(uploaded_rows_));
      for (size_t i = 0; i < positions.size(); ++i)
        positions[i] = first_position + int32_t(uploaded_rows_ + i);
      ggml_backend_tensor_set(input_pos_, positions.data(),
                              size_t(uploaded_rows_) * sizeof(int32_t),
                              positions.size() * sizeof(int32_t));
      uploaded_rows_ = int(rows);
    }

    const int32_t markov_row = int32_t(rows) - 1;
    ggml_backend_tensor_set(markov_index_, &markov_row, 0, sizeof(markov_row));
    ggml_backend_tensor_set(anchor_input_, anchor.data(), 0, anchor.size_bytes());
    ggml_backend_tensor_set(id_, &anchor_id, 0, sizeof(anchor_id));
    std::array<int32_t, block> block_positions{};
    for (int i = 0; i < block; ++i) block_positions[i] = anchor_position + i;
    ggml_backend_tensor_set(draft_pos_, block_positions.data(), 0, ggml_nbytes(draft_pos_));

    // Visibility: true context rows, then the padding (masked), then the block
    // rows (the draft block is non-causal over its slots, as in the reference).
    const ggml_fp16_t masked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    std::vector<ggml_fp16_t> local(size_t(keys_) * block, masked);
    std::vector<ggml_fp16_t> full(size_t(keys_) * block, masked);
    const size_t first_local = rows > 1024 ? rows - 1024 : 0;
    for (int i = 0; i < block; ++i) {
      std::fill_n(full.data() + size_t(i) * keys_, rows, ggml_fp16_t{});
      std::fill_n(local.data() + size_t(i) * keys_ + first_local, rows - first_local, ggml_fp16_t{});
      std::fill_n(full.data() + size_t(i) * keys_ + rows_, block, ggml_fp16_t{});
      std::fill_n(local.data() + size_t(i) * keys_ + rows_, block, ggml_fp16_t{});
    }
    ggml_backend_tensor_set(local_, local.data(), 0, ggml_nbytes(local_));
    ggml_backend_tensor_set(full_, full.data(), 0, ggml_nbytes(full_));

    if (ggml_backend_graph_compute(backend, graph_) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("Inkling draft graph failed");
    SmallDraftResult result;
    result.count = steps_;
    ggml_backend_tensor_get(tokens_, result.tokens.data(), 0,
                            sizeof(result.tokens[0]) * size_t(steps_));
    ggml_backend_tensor_get(margins_, result.margins.data(), 0,
                            sizeof(result.margins[0]) * size_t(steps_));
    return result;
  }

 private:
  void reset() {
    if (alloc_) { ggml_gallocr_free(alloc_); alloc_ = nullptr; }
    if (ctx_) { ggml_free(ctx_); ctx_ = nullptr; }
    graph_ = nullptr;
    tokens_ = margins_ = nullptr;
    input_ = input_pos_ = anchor_input_ = id_ = draft_pos_ = local_ = full_ = markov_index_ = nullptr;
    rows_ = keys_ = uploaded_rows_ = steps_ = 0;
    backend_ = nullptr;
    weights_ = nullptr;
    fold_ = fold_bias_ = nullptr;
  }

  void build(ggml_backend_t backend, const SmallDraftWeights &weights,
             ggml_tensor *embedding_norm, ggml_tensor *output_weight,
             ggml_tensor *fold, ggml_tensor *fold_bias,
             int vocab, float softcap, int rows, int steps) {
    constexpr int hidden = SmallDraftCheckpoint::hidden;
    constexpr int width = hidden * SmallDraftCheckpoint::target_layers.size();
    constexpr int block = SmallDraftCheckpoint::block_size;
    reset();
    ctx_ = ggml_init({6 << 20, nullptr, true});
    if (!ctx_) throw std::runtime_error("cannot allocate Inkling draft graph metadata");
    auto *g = ctx_;
    rows_ = rows;
    steps_ = steps;
    keys_ = ((rows + block + 255) / 256) * 256;
    input_ = ggml_new_tensor_2d(g, GGML_TYPE_F32, width, rows);
    input_pos_ = ggml_new_tensor_1d(g, GGML_TYPE_I32, rows);
    anchor_input_ = ggml_new_tensor_2d(g, GGML_TYPE_F32, hidden, 1);
    id_ = ggml_new_tensor_1d(g, GGML_TYPE_I32, 1);
    markov_index_ = ggml_new_tensor_1d(g, GGML_TYPE_I32, 1);
    draft_pos_ = ggml_new_tensor_1d(g, GGML_TYPE_I32, block);
    local_ = ggml_new_tensor_2d(g, GGML_TYPE_F16, keys_, block);
    full_ = ggml_new_tensor_2d(g, GGML_TYPE_F16, keys_, block);
    for (auto *t : {input_, input_pos_, anchor_input_, id_, markov_index_, draft_pos_, local_, full_})
      ggml_set_input(t);

    const auto context = small_draft_build_context(g, input_, input_pos_, weights);
    auto *normalized = ggml_mul(g, ggml_rms_norm(g, anchor_input_, small_draft_rms_eps), embedding_norm);
    auto *draft = small_draft_build_block(g, normalized, draft_pos_, local_, full_, context, weights);
    auto *markov = ggml_get_rows(g, context.markov_features, markov_index_);
    auto proposals = small_draft_greedy_proposals(g, weights, output_weight, fold, fold_bias,
                                                  id_, markov, draft, vocab, softcap, steps);
    graph_ = ggml_new_graph(g);
    ggml_set_output(proposals.tokens);
    ggml_set_output(proposals.margins);
    ggml_build_forward_expand(graph_, proposals.tokens);
    ggml_build_forward_expand(graph_, proposals.margins);
    tokens_ = proposals.tokens;
    margins_ = proposals.margins;
    alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!alloc_ || !ggml_gallocr_alloc_graph(alloc_, graph_))
      throw std::runtime_error("cannot allocate Inkling draft graph");
    backend_ = backend;
    weights_ = &weights;
    embedding_norm_ = embedding_norm;
    output_weight_ = output_weight;
    fold_ = fold;
    fold_bias_ = fold_bias;
    vocab_ = vocab;
    softcap_ = softcap;
    uploaded_rows_ = 0;
  }

  ggml_context *ctx_ = nullptr;
  ggml_cgraph *graph_ = nullptr;
  ggml_gallocr_t alloc_ = nullptr;
  ggml_tensor *input_ = nullptr, *input_pos_ = nullptr, *anchor_input_ = nullptr;
  ggml_tensor *id_ = nullptr, *markov_index_ = nullptr, *draft_pos_ = nullptr;
  ggml_tensor *local_ = nullptr, *full_ = nullptr, *tokens_ = nullptr, *margins_ = nullptr;
  int rows_ = 0, keys_ = 0, uploaded_rows_ = 0, steps_ = 0;
  ggml_backend_t backend_ = nullptr;
  const SmallDraftWeights *weights_ = nullptr;
  ggml_tensor *embedding_norm_ = nullptr, *output_weight_ = nullptr;
  ggml_tensor *fold_ = nullptr, *fold_bias_ = nullptr;
  int vocab_ = 0;
  float softcap_ = 0.0f;
};

} // namespace inkling2
