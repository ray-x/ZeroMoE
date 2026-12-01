#pragma once

#include "full_graph_model.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

struct StreamingEngine;

GraphMemoryPlan inkling2_plan_decode_memory(const StreamingEngine &engine);
bool inkling2_graph_prepare(StreamingEngine &engine, int tokens, int position);
bool inkling2_graph_run(StreamingEngine &engine, float *hidden, int tokens,
                         int position, float *logits, int vocab);
void inkling2_graph_shutdown();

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

// Provisional batched greedy verification. Retains the convolution inputs
// for a subsequent prefix commit without advancing the target cursor.
bool inkling2_graph_verify(StreamingEngine &engine, float *hidden, int tokens,
                           int position, std::span<int32_t> next_tokens);

bool inkling2_graph_commit_verified(StreamingEngine &engine, int position, int rows);
