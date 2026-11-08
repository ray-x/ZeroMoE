#pragma once

// Remote routed-expert lane (docs/design/qwen-expert-split-cluster.md). A CPU custom node that sends this layer's
// routes for the experts owned by a worker process (mask = 1) and returns the worker's weighted partial sum in slot 0 of
// a [D, topk, 1] tensor (other slots zero), to be added to the GPU/CPU branches before the top-k reduction.
//
// Experimental: the endpoint comes from ZEROMOE_REMOTE_EXPERTS=host:port and the set file written for the worker from
// ZEROMOE_REMOTE_EXPERT_SET. Decode (S = 1) only.

#include "ggml.h"

#include <string>
#include <vector>

namespace qwen4exp_remote {

bool enabled();                      // ZEROMOE_REMOTE_EXPERTS is set
std::string set_file_path();         // ZEROMOE_REMOTE_EXPERT_SET (may be empty)

// x [D,1,1] f32, ids [topk,1] i32, w [1,topk,1] f32, mask [1,E,1] f32 (1 = the worker owns the expert).
ggml_tensor *build(ggml_context *ctx, ggml_tensor *x, ggml_tensor *ids, ggml_tensor *w, ggml_tensor *mask, int layer);

}  // namespace qwen4exp_remote
