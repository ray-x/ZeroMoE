#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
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

// Advance the Engram token history by S tokens at pos_base without gathering
// rows: replays the tokens a multi-token decode pass kept after its history
// was restored (see deepseek_v41_verify_commit).
bool deepseek41_engram_advance(StreamingEngine &engine, int S, int pos_base,
                               const int *token_ids);
