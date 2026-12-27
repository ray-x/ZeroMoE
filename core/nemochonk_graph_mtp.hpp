#pragma once

#include "mtp_speculation.hpp"
#include "spec_tokens.hpp"

#include <random>
#include <string>
#include <vector>

struct StreamingEngine;

// NemoChonk speculative decoding: the MTP draft layer (nemochonk_mtp_graph.hpp) proposes, the full
// graph verifies a window of tokens per step and keeps the accepted ones. Needs a fresh, fully
// prefilled prompt: `prompt_hidden` holds the model's collapsed hidden row (before the output norm)
// of every prompt token, `last_logits` the logits after the last one. `distribution` must be what
// plain decoding samples from. Returns true when generation ran to completion, including a stop
// requested by `emit`; false with `error` set otherwise, and then the request must fail.
bool nemochonk_graph_mtp_run(StreamingEngine &engine, const std::vector<int> &prompt_ids,
                             const std::vector<float> &prompt_hidden,
                             const std::vector<float> &last_logits, int max_new_tokens, int eos_id,
                             const zeromoe::graph::SpecDistribution &distribution,
                             std::vector<int> &sequence, std::mt19937 &rng, const MtpEmitFn &emit,
                             std::string &error, const zeromoe::graph::SpecGreedy &greedy,
                             const zeromoe::graph::SpecSupport &support);
