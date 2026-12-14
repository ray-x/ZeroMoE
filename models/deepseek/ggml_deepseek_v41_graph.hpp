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
  float *taps = nullptr;   // speculative-drafter taps owned by this range, [token][tap][D] (may be null)
  // Verify passes on the sending range of an adjustable split: the S rows of engine.dsv41_export_kv_source
  // ([token][key | indexer key], engine.dsv41_mirror_row_floats() each) for the next range's mirror (may be null).
  float *mirror_out = nullptr;
};
bool deepseek_v41_decode_range_prepare(StreamingEngine &engine, int lo, int hi, int pos, const int *token_ids);
// Adjustable split, sending range: the committed rows of engine.dsv41_export_kv_source for positions [pos, pos + S)
// from the host state (after a prefill or a single-token step), [token][key | indexer key]. Empty when nothing is
// exported; false if the state cannot provide them.
bool deepseek_v41_export_mirror_rows(const StreamingEngine &engine, int pos, int S, std::vector<float> &out);
bool deepseek_v41_decode_range_run(StreamingEngine &engine, int lo, int hi, int pos, const int *token_ids,
                                   const DsvRangeIO &io);
// The unsplit decode step expressed as two ranges split at `split_layer`, using the engine's own hc state exactly as
// deepseek_v41_full_graph_decode_run does. Results must equal the unsplit run bit for bit.
bool deepseek_v41_split_decode_prepare(StreamingEngine &engine, int split_layer, int pos, const int *token_ids);
bool deepseek_v41_split_decode_run(StreamingEngine &engine, int split_layer, float *hidden, int pos,
                                   const int *token_ids, float *logits, int vocab);
// ---- multi-token decode ("verify") passes, for speculative decoding ----------------------------------------------
// One graph decodes S tokens (2 <= S <= 8) at positions pos..pos+S-1 over layers [lo, hi) (hi < 0: to the last
// layer), on the committed state at `pos`. Every DsvRangeIO buffer holds S tokens (streams D*HC*S, carry HC*S,
// hidden D*S, logits vocab*S, token-major). The pass leaves the persistent attention and Engram state untouched;
// deepseek_v41_verify_commit keeps its first `accepted` tokens (1 <= accepted <= S), and the next pass then starts at
// pos + accepted. A pass must be committed before the next pass of the same graph runs.
bool deepseek_v41_verify_prepare(StreamingEngine &engine, int lo, int hi, int S);
bool deepseek_v41_verify_run(StreamingEngine &engine, int lo, int hi, int pos, int S, const int *token_ids,
                             const DsvRangeIO &io, double *compute_ms = nullptr);
bool deepseek_v41_verify_commit(StreamingEngine &engine, int lo, int hi, int S, int accepted);
// Speculative one-token decode: forget a decoded position `pos` (and later) of the one-token decode graphs, so the
// next step at `pos` continues from the device state of pos - 1 instead of re-uploading it. The rows a step writes are
// indexed by position and rewritten by the redo; the caller restores the Engram token history it saved.
bool deepseek_v41_decode_rewind(StreamingEngine &engine, int pos);
int deepseek_v41_full_graph_device_expert_layers();
bool deepseek_v41_rebalance_prefill_dynamic_cache(
    StreamingEngine &engine, RAMSafetyManager &ram,
    const std::vector<uint64_t> &prefill_route_counts);
// Prefill of S prompt tokens at positions pos_base..pos_base+S-1. pos_base > 0 continues the prompt from the host
// attention state the previous chunk left: it must start where that chunk ended, on a block boundary of every
// compressed layer, with no decode step in between.
bool deepseek_v41_full_graph_prepare(StreamingEngine &engine, int S,
                                     int pos_base, const int *token_ids);
bool deepseek_v41_prefill_continuation_supported(const StreamingEngine &engine);
bool deepseek_v41_prefill_continues_at(const StreamingEngine &engine, int pos_base);
// A decode step changes the host attention state: the next prefill chunk can no longer continue the prompt.
void deepseek_v41_prefill_forget_continuation();
// Prefill rewrote the host attention state: no decode graph's device copy is current any more.
void deepseek_v41_decode_forget_attention_state();
bool deepseek_v41_full_graph_run(StreamingEngine &engine, float *hidden_states,
                                 int S, int pos_base, const int *token_ids);
void deepseek_v41_full_graph_shutdown();
