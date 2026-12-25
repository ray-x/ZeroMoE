#pragma once

#include "full_graph_model.hpp"

struct StreamingEngine;

// All-on-GPU full graph for MiniCPM5 MoE (prefill and decode).
GraphMemoryPlan minicpm5_plan_decode_memory(const StreamingEngine &engine);
bool minicpm5_graph_prepare(StreamingEngine &engine, int tokens, int position);
// Writes the last row's logits (or its argmax, when the engine asks for that) and, into the last row of `hidden`,
// the last layer's output. Earlier hidden rows are not written: like llama.cpp, the graph drops them in the last layer.
bool minicpm5_graph_run(StreamingEngine &engine, float *hidden, int tokens, int position, float *logits, int vocab);
void minicpm5_graph_shutdown();
