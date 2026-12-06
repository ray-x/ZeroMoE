#pragma once

#include "full_graph_model.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

struct StreamingEngine;

GraphMemoryPlan inkling2_plan_decode_memory(const StreamingEngine &engine);
bool inkling2_graph_prepare(StreamingEngine &engine, int tokens, int position);
bool inkling2_graph_run(StreamingEngine &engine, float *hidden, int tokens,
                         int position, float *logits, int vocab);
void inkling2_graph_shutdown();

// DSpark speculative decoding (Inkling 2 Mini, config dspark_model_path), greedy only. `first_token` is the token
// predicted after the prompt, whose `position` rows the graph already holds. `emit` takes every generated token in
// order, `first_token` included; false stops the request.
bool inkling2_dspark_loaded(const StreamingEngine &engine);
bool inkling2_dspark_generate(StreamingEngine &engine, int first_token, int position, int max_new_tokens,
                              const std::function<bool(int)> &emit, std::string &error);

// Propose a block using the target's uploaded embedding norm and LM head.
// The feature rows must end immediately before the anchor position.
struct InklingDraft {
  std::vector<int32_t> tokens;
  std::vector<float> margins;
};
InklingDraft inkling2_graph_draft(StreamingEngine &engine, const std::string &path,
                                  std::span<const float> anchor, int32_t anchor_id,
                                  std::span<const float> features,
                                  int32_t first_position, int32_t anchor_position,
                                  int max_rows, int n_proposals, bool reset);

