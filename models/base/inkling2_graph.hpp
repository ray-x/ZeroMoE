#pragma once

#include "full_graph_model.hpp"

struct StreamingEngine;

GraphMemoryPlan inkling2_plan_decode_memory(const StreamingEngine &engine);
bool inkling2_graph_prepare(StreamingEngine &engine, int tokens, int position);
bool inkling2_graph_run(StreamingEngine &engine, float *hidden, int tokens,
                         int position, float *logits, int vocab);
void inkling2_graph_shutdown();
