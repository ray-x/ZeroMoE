#pragma once

struct StreamingEngine;

// Per-token projections the decode graph already computed (ggml MUL_MAT) for
// a compressed layer, so the context node does not project on the host.
// Null members are projected on the host as before.
struct Dsv41PrecomputedProjections {
  const float *compressor_kv = nullptr;    // attn_compressor_kv (owns_kv)
  const float *compressor_gate = nullptr;  // attn_compressor_gate (owns_kv, ratio > 1)
  const float *indexer_q = nullptr;        // indexer.attn_q_b (owns_index), before RoPE
  const float *indexer_w = nullptr;        // indexer.proj (owns_index)
};

// Decode bridge: projections are already normalized and computed by GGML.
// Updates the engine-owned caches and returns the grouped output projection.
void deepseek41_attention_projected(StreamingEngine &engine, int layer,
                                    int pos, const float *normed,
                                    const float *q_lora, const float *query,
                                    const float *raw_kv, float *output);
// Context-only variant for graph backends that provide their own grouped
// output projection. The result is [n_heads * (qk_nope + qk_rope)].
void deepseek41_attention_projected_context(
    StreamingEngine &engine, int layer, int pos, const float *normed,
    const float *q_lora, const float *query, const float *raw_kv,
    float *contexts, const Dsv41PrecomputedProjections *pre = nullptr);
// Device-context variant: leaves the post-RoPE context in the layer's device
// buffer (gpu->dsv41_context_device(layer)) instead of writing `contexts`.
void deepseek41_attention_projected_context_device(
    StreamingEngine &engine, int layer, int pos, const float *normed,
    const float *q_lora, const float *query, const float *raw_kv,
    float *contexts);
