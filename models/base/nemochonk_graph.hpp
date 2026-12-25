#pragma once

#include "full_graph_model.hpp"

struct StreamingEngine;

// Full graph for NemoChonk (prefill and decode). The graph owns all weights: dense tensors and a usage-ranked set of hot
// experts are in VRAM, every other expert is in the DDR/SSD offload tier.
GraphMemoryPlan nemochonk_plan_decode_memory(const StreamingEngine &engine);
bool nemochonk_graph_prepare(StreamingEngine &engine, int tokens, int position);
// Writes the last row's logits (or its argmax, when the engine asks for that) and, into the last row of `hidden`, the
// collapsed residual streams before the output norm. Earlier hidden rows are not written.
bool nemochonk_graph_run(StreamingEngine &engine, float *hidden, int tokens, int position, float *logits, int vocab);
int nemochonk_prefill_batch(const StreamingEngine &engine);
void nemochonk_graph_shutdown();
