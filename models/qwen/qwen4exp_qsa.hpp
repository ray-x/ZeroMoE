#pragma once
// Qwen4 sparse attention (QSA), after llama.cpp's build_qsa_sel / build_attn_qsa (src/models/qwen4exp.cpp).
//
// A full-attention layer with an indexer caches one raw key per position, k_proj(x). Every complete block of 4 positions
// has one pooled key: the mean of its raw keys, RMS-normed and rotated to the block's first position. A token scores the
// pooled keys of the blocks that end at or before it, keeps the best top_k / 4 and its own incomplete block, and attends
// to those cells only. Up to top_k tokens of context this is dense attention, and no selection is built.
#include <cstdint>

struct StreamingEngine;
struct ggml_context;
struct ggml_tensor;

namespace qwen4exp_graph {

struct FullGraph;

// What a layer's own keys need between runs.
struct QsaPrefillIO {
  int layer = -1;
  ggml_tensor *raw_out = nullptr;   // [dim, S] raw keys of this batch
  ggml_tensor *pool_out = nullptr;  // [dim, n_new] pooled keys of the blocks this batch completes, or null
  float *prev_raw = nullptr;        // raw keys of the block the earlier batches left incomplete
  float *prev_pool = nullptr;       // pooled keys of the earlier complete blocks
};

// The inputs and constants all sparse layers of a graph share: they depend on positions only. Each host input is uploaded
// on every run, so there is one of each per graph.
struct QsaShared {
  bool decode = false, select = false;  // select: false while the context never exceeds top_k
  int n_pool = 0, n_top = 0, n_sel = 0;
  ggml_tensor *pool_mask = nullptr, *tail = nullptr, *visible = nullptr;  // selection, per query
  ggml_tensor *weights = nullptr, *offsets = nullptr, *dump = nullptr;    // selection, constants
  ggml_tensor *write_pos = nullptr, *block_rows = nullptr, *pool_write = nullptr;  // decode: key cache rows
  ggml_tensor *block_pos = nullptr;  // positions of the pooled keys built by this graph
};

bool qsa_layer(const StreamingEngine &engine, int layer);

// Adds the layer's indexer to the graph. *mask receives the attention mask over n_kv cells and *n_kv_max the bound on its
// finite entries per row (0: dense, g.attn_mask). Returns false if this configuration cannot run sparse attention.
bool qsa_build(FullGraph &g, ggml_context *ctx, ggml_tensor *cur, int layer, int64_t n_kv, ggml_tensor **mask,
               int *n_kv_max);
void qsa_mark_prefill_outputs(FullGraph &g);

// Host-side state: before and after a prefill batch at pos_base, and before and after a decode step at pos.
bool qsa_prefill_inputs(FullGraph &g, int pos_base);
bool qsa_prefill_save(FullGraph &g, int pos_base);
bool qsa_decode_inputs(FullGraph &g, int pos);
void qsa_decode_done(FullGraph &g, int pos);
void qsa_release();

}  // namespace qwen4exp_graph
