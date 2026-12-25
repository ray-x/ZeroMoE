#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

struct StreamingEngine;
struct GGUFFile;
struct GGUFTensor;
struct ArchitectureConfig;

struct DSV41EngramTableView {
  const GGUFTensor *tensor = nullptr;
  uint64_t first_row = 0;
  uint64_t row_count = 0;
};

// Resolve either the converted per-layer table naming scheme or the UD
// `per_layer_token_embd.weight` tensor. The latter is sliced using the
// target's Engram layer/count metadata (or its validated hash bucket ranges).
bool deepseek41_engram_resolve_table(const GGUFFile &table_file,
                                     ArchitectureConfig &config,
                                     size_t table_id,
                                     DSV41EngramTableView &view,
                                     std::string &error);

// Gather and dequantize the token-selected Engram rows for one Engram layer.
// The returned row matrix is [n_hash_cols * head_dim, S] in GGML order.
bool deepseek41_engram_embedding_rows(StreamingEngine &engine, int layer_idx,
                                      int S, int pos_base,
                                      const int *token_ids,
                                      std::vector<float> &embedding);
// The same rows written to out, which holds S * deepseek41_engram_row_floats(engine) floats.
bool deepseek41_engram_embedding_rows_into(StreamingEngine &engine, int layer_idx, int S, int pos_base,
                                           const int *token_ids, float *out, size_t out_floats);
// Floats per token of an Engram layer's row matrix (n_hash_cols * head_dim); 0 without Engram metadata.
size_t deepseek41_engram_row_floats(const StreamingEngine &engine);

// Advance the Engram token history by S tokens at pos_base without gathering
// rows: replays the tokens a multi-token decode pass kept after its history
// was restored (see deepseek_v41_verify_commit).
bool deepseek41_engram_advance(StreamingEngine &engine, int S, int pos_base,
                               const int *token_ids);

// Start reading, on a background thread, every Engram row a prompt's prefill
// over layers [layer_lo, layer_hi) will look up, into the shared row cache.
// The rows and their hashes are the ones deepseek41_engram_embedding_rows
// computes for the same prompt from position 0, so results do not change;
// only the reads move off the prefill's critical path. Tables are resolved on
// the calling thread. Returns false (and starts nothing) when there is nothing
// to prefetch: no Engram layer in range, a memory-mapped table, or a row cache
// too small to hold the prompt's rows. The caller must join `worker`.
bool deepseek41_engram_prefetch_prompt(StreamingEngine &engine, int layer_lo,
                                       int layer_hi, std::vector<int> prompt,
                                       std::thread &worker, int first_pos = 0);
