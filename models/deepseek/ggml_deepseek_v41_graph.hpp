#pragma once

#include <cstdint>
#include <vector>

// Whole-prefill graph for DeepSeek-V4.1-Flash. The graph covers Engram,
// shared ratio-compressed attention, hyper-connections, and routed FFNs.

struct StreamingEngine;
class RAMSafetyManager;
class LockFreePrefetcher;
struct LayerScratch;

// Non-owning access to the runtime already bound by layers_forward_gguf.
bool deepseek_v41_graph_runtime(StreamingEngine &, RAMSafetyManager *&,
                                LockFreePrefetcher *&, LayerScratch *&);
bool deepseek_v41_full_graph_enabled();
bool deepseek_v41_full_graph_decode_enabled();
void deepseek_v41_bind_graph_runtime(StreamingEngine &engine,
                                     RAMSafetyManager &ram,
                                     LockFreePrefetcher &prefetch,
                                     LayerScratch &scratch);
void deepseek_v41_full_graph_moe_forward(StreamingEngine &engine, int layer,
                                         const float *input, int S,
                                         int pos_base,
                                         float *output, const int *token_ids);
void deepseek_v41_full_graph_attention_forward(StreamingEngine &engine,
                                               int layer,
                                               const float *input, int S,
                                               int pos_base, float *output);
bool deepseek_v41_full_graph_decode_prepare(StreamingEngine &engine,
                                            int pos, const int *token_ids);
bool deepseek_v41_full_graph_decode_run(StreamingEngine &engine,
                                        float *hidden, int pos,
                                        const int *token_ids,
                                        float *logits = nullptr, int vocab = 0);
void deepseek_v41_full_graph_decode_shutdown();
// n-token decode graph for speculative verification (ggml_deepseek_v41_graph_batch.cpp).
bool deepseek_v41_batch_decode_prepare(StreamingEngine &engine, int pos,
                                       const int *token_ids);
bool deepseek_v41_batch_decode_run(StreamingEngine &engine, float *hidden,
                                   int pos, const int *token_ids,
                                   float *logits = nullptr, int vocab = 0);
bool deepseek_v41_batch_decode_prepare_n(StreamingEngine &engine, int n, int pos,
                                         const int *token_ids);
bool deepseek_v41_batch_decode_run_n(StreamingEngine &engine, int n, float *hidden,
                                     int pos, const int *token_ids,
                                     float *logits = nullptr, int vocab = 0);
void deepseek_v41_batch_decode_shutdown();

// ---- layer-range decode (two-node pipeline split, docs/design/cluster-pipeline.md) ----------------------------------
// A decode graph over layers [lo, hi). Embedding expansion stays outside; the collapse and the vocabulary head are
// built only when hi == n_layers. The caller owns every buffer, so the same entry points serve the in-process split
// check and, later, a worker that receives the boundary from the network.
struct DsvRangeIO {
  const float *streams_in = nullptr;  // D*HC hyper-connection streams entering layer lo
  const float *carry_in = nullptr;    // HC pre-gate carried into layer lo's attention
  float *streams_out = nullptr;       // D*HC streams after layer hi-1 (may be null)
  float *carry_out = nullptr;         // HC last FFN pre-gate (next range's carry_in / next token's carry; may be null)
  float *hidden = nullptr;            // D collapsed final hidden (last range only; may be null)
  float *logits = nullptr;            // vocab logits (last range only; may be null)
  int vocab = 0;
};
bool deepseek_v41_decode_range_prepare(StreamingEngine &engine, int lo, int hi, int pos, const int *token_ids);
bool deepseek_v41_decode_range_run(StreamingEngine &engine, int lo, int hi, int pos, const int *token_ids,
                                   const DsvRangeIO &io);
// The unsplit decode step expressed as two ranges split at `split_layer`, using the engine's own hc state exactly as
// deepseek_v41_full_graph_decode_run does. Results must equal the unsplit run bit for bit.
bool deepseek_v41_split_decode_prepare(StreamingEngine &engine, int split_layer, int pos, const int *token_ids);
bool deepseek_v41_split_decode_run(StreamingEngine &engine, int split_layer, float *hidden, int pos,
                                   const int *token_ids, float *logits, int vocab);

int deepseek_v41_full_graph_device_expert_layers();
bool deepseek_v41_rebalance_prefill_dynamic_cache(
    StreamingEngine &engine, RAMSafetyManager &ram,
    const std::vector<uint64_t> &prefill_route_counts);
bool deepseek_v41_full_graph_prepare(StreamingEngine &engine, int S,
                                     int pos_base, const int *token_ids);
bool deepseek_v41_full_graph_run(StreamingEngine &engine, float *hidden_states,
                                 int S, int pos_base, const int *token_ids);
void deepseek_v41_full_graph_shutdown();
