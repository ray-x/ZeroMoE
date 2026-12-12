#pragma once

#include "mtp_speculation.hpp"
#include "spec_tokens.hpp"

#include <random>
#include <string>
#include <vector>

class StreamingEngine;
class RAMSafetyManager;
class LockFreePrefetcher;

// Graph-native GLM5NEXT MTP generation: the NextN block runs as its own graph
// (glm5next_mtp::create on MtpGraphRuntime), the trunk stays on the full-graph
// decode path and verifies every emitted token (models/graph/mtp_speculation.hpp).
// There is no layered execution and no fallback once generation has started.
//
// Preconditions (checked, never relaxed): GLM5NEXT family, a separate MTP GGUF
// (mtp_model_path) whose NextN block validated, mtp_enabled + mtp_graph_native,
// and a fresh, fully prefilled prompt: `prompt_hidden` holds the trunk's raw
// (pre-output_norm, HC-collapsed) hidden row of every prompt token,
// `sequence == prompt_ids`, and `last_logits` the target's logits after the last prompt token.
//
// `distribution` must be what ordinary decoding samples from. Returns true when
// this path owned generation to completion (including a stop requested by
// `emit`); false with `error` set otherwise, after which target and draft state
// are unspecified and the request must be failed.
bool glm_graph_mtp_run(StreamingEngine &engine, RAMSafetyManager &ram_mgr,
                       LockFreePrefetcher &prefetcher,
                       const std::vector<int> &prompt_ids,
                       const std::vector<float> &prompt_hidden,
                       const std::vector<float> &last_logits, int max_new_tokens,
                       int eos_id,
                       const zeromoe::graph::SpecDistribution &distribution,
                       std::vector<int> &sequence, std::mt19937 &rng,
                       const MtpEmitFn &emit, std::string &error,
                       const zeromoe::graph::SpecGreedy &greedy = {},
                       const zeromoe::graph::SpecSupport &support = {});
