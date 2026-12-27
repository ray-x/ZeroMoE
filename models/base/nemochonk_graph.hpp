#pragma once

#include "full_graph_model.hpp"
#include "mtp_graph_runtime.hpp"

struct StreamingEngine;

// Full graph for NemoChonk (prefill and decode). The graph owns all weights: dense tensors and a
// usage-ranked set of hot experts are in VRAM, every other expert is in the DDR/SSD offload tier.
GraphMemoryPlan nemochonk_plan_decode_memory(const StreamingEngine &engine);
bool nemochonk_graph_prepare(StreamingEngine &engine, int tokens, int position);
// Writes the last row's logits (or its argmax, when the engine asks for that) and, into the last
// row of `hidden`, the collapsed residual streams before the output norm. Earlier hidden rows are
// written only when MTP is enabled.
bool nemochonk_graph_run(StreamingEngine &engine, float *hidden, int tokens, int position,
                         float *logits, int vocab);
int nemochonk_prefill_batch(const StreamingEngine &engine);
void nemochonk_graph_shutdown();

#if defined(ZEROMOE_USE_GGML_CUDA)
// Speculative decoding (spec_type = "draft-mtp"). A window is one decode step over
// nemochonk_window_tokens() tokens; `hidden` (embeddings in, collapsed streams out) and `logits`
// have one row per token. After a run, commit keeps the first `keep`.
int nemochonk_window_tokens();
bool nemochonk_window_run(StreamingEngine &engine, float *hidden, int position, float *logits);
bool nemochonk_window_commit(int position, int keep);
std::unique_ptr<zeromoe::graph::MtpGraphRuntime> &nemochonk_draft();
#endif
