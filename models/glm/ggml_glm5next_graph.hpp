#pragma once

// Opt-in GLM-5.3-Flash full graph. The prompt graph and reusable one-token
// decode graph are separate static topologies and can independently fall
// back to the established layer-at-a-time implementation.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct StreamingEngine;
class GpuTopology;

// The registered GLM5NEXT graph is the CUDA execution path.
bool glm5next_full_graph_enabled();
// Ling uses the shared KDA/MLA graph; experimental cache-backed native and
// hybrid routes are retired.
bool ling_full_graph_enabled();

// Load the graph's host expert source arena during engine startup.  This is
// independent of prompt length; the graph topology is still built lazily for
// the first prompt, but the 70--78 GiB routed-weight source is loaded once and
// retained for later prompt shapes.
bool glm5next_full_graph_bootstrap(StreamingEngine &engine);

// Supply the engine-owned VRAM expert cache before bootstrap.  GLM graph
// tensors alias its resident slots rather than uploading another expert copy.
void glm5next_full_graph_set_vram_cache(GpuTopology *topology);

// Number of complete MoE layers whose three expert projection tensors are
// placed in the graph's CUDA arena.  Zero leaves all expert weights backed by
// pinned/pageable host memory and lets ggml schedule their copies.
int glm5next_full_graph_device_expert_layers();

// Build or reuse a graph for a position-zero prompt of length S.  Preparation
// is deliberately outside the measured prefill window, like llama.cpp's graph
// construction and static weight upload.
bool glm5next_full_graph_prepare(StreamingEngine &engine, int S,
                                 int pos_base, const int *token_ids);

// Execute the prepared graph for a fresh prompt, write the final [S,D]
// activation into hidden_states, and update the engine's existing KDA/MLA
// state buffers.  false means the caller should use the legacy path.
bool glm5next_full_graph_run(StreamingEngine &engine, float *hidden_states,
                             int S, int pos_base, const int *token_ids);

// The batch size (tokens) the last declined prefill build worked out would fit in memory; 0 = none.
int glm5next_full_graph_suggested_batch();
// Prompt tokens per batched prefill graph when graph_prefill_chunk is unset.
int glm5next_default_prefill_chunk();

// One GPU's floor in the decode memory plan: bytes the graph needs there before any optional expert hot set, against the
// device's free memory at planning time (available == 0: the query failed).
struct Glm5NextDeviceNeed {
  int device = -1;
  size_t required = 0;
  size_t available = 0;
  std::string what;
};
std::vector<Glm5NextDeviceNeed> glm5next_decode_memory_needs(const StreamingEngine &engine);

// Build once at the first decode position (seeding from the host prefill
// state), then reuse the same graph and device KDA/DSA state for consecutive
// decode tokens.
bool glm5next_full_graph_decode_prepare(StreamingEngine &engine, int pos_base,
                                        const int *token_ids);
bool glm5next_full_graph_decode_run(StreamingEngine &engine,
                                    float *hidden_states, int pos_base,
                                    const int *token_ids);

// GLM-DSA NextN draft block (blk.<n_layers>) on the node that owns the LM head (spec_type = "draft-mtp").
// Runs `rows` rows (tokens[i] at position pos0 + i, paired with h_prenorm row i = the trunk's final hidden state
// of position pos0 + i - 1, before output_norm; zeros before position 0), writes their rows into the block's KV cache
// and returns the argmax of the last row's draft logits in *draft. false = no draft (block unavailable).
bool glm5next_nextn_run(StreamingEngine &engine, const int32_t *tokens, const float *h_prenorm, int rows, int pos0,
                        int32_t *draft, double *ms);
void glm5next_nextn_release();
// Pipelined cluster decode: the next decode step may compute position `pos` again (a speculative pass at `pos`
// used a token that was not kept; its KV row is overwritten). false when no decode graph is past `pos`.
bool glm5next_full_graph_decode_rewind(StreamingEngine &engine, int pos);
// Multi-token decode ("window") pass for speculative verification: `window` tokens per pass at
// consecutive positions over the device state of the one-token decode graph. The pass leaves the
// live KDA state untouched and returns one row per token (output hidden [window x D], logits
// [window x V], and the drafter feature rows [window x taps*D] when taps are configured); the
// caller then commits how many leading tokens were accepted. Attention is dense: needs
// pos_base + window <= the indexer top_k. A window graph and the one-token graph replace each other.
bool glm5next_full_graph_window_prepare(StreamingEngine &engine, int pos_base, int window);
bool glm5next_full_graph_window_run(StreamingEngine &engine, int pos_base, int window,
                                    float *hidden_rows, float *logits_rows, float *feature_rows);
// Make the state after the first m (1..window) tokens of the last window pass the live state.
bool glm5next_full_graph_window_commit(StreamingEngine &engine, int pos_base, int m);

// Release scheduler buffers before the shared CUDA backend is torn down.
void glm5next_full_graph_shutdown();
