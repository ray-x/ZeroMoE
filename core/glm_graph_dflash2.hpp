#pragma once

#include "mtp_speculation.hpp"
#include "spec_tokens.hpp"

#include <random>
#include <string>
#include <vector>

class StreamingEngine;
class RAMSafetyManager;
class LockFreePrefetcher;

// Resolves the DFlash2 drafter's config (checkpoint tensors + optional config.json)
// against the target and installs engine.glm_feature_layers so the trunk graphs
// export the layer outputs the drafter consumes. Logs every assumed value.
// Called once at startup, before any graph is built. Returns false with `error`
// set when the checkpoint cannot drive this target.
bool glm_dflash2_prepare(StreamingEngine &engine, std::string &error);

// Graph-native DFlash2 generation for GLM5NEXT: the block drafter runs as its own
// ggml graph on the draft device, the trunk stays on the full decode graph and
// verifies every token (stepwise), exactly like glm_graph_mtp_run. Preconditions:
// glm_dflash2_prepare succeeded, `prompt_hidden` holds the trunk's raw hidden row
// of every prompt token and engine.glm_feature_rows the captured feature rows.
bool glm_graph_dflash2_run(StreamingEngine &engine, RAMSafetyManager &ram_mgr,
                           LockFreePrefetcher &prefetcher,
                           const std::vector<int> &prompt_ids,
                           const std::vector<float> &prompt_hidden,
                           const std::vector<float> &last_logits, int max_new_tokens,
                           int eos_id,
                           const zeromoe::graph::SpecDistribution &distribution,
                           std::vector<int> &sequence, std::mt19937 &rng,
                           const MtpEmitFn &emit, std::string &error,
                           const zeromoe::graph::SpecGreedy &greedy = {});
