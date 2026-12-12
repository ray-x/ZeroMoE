#pragma once

#include "mtp_graph_runtime.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
namespace glm5next_mtp {

struct Options {
  int device = 0;
  int capacity = 32;
  size_t device_budget = 0;
  bool diagnostics = false;
  // Run the draft layer's routed experts (96% of its weights) on the CPU, aliasing the resident host copy.
  bool cpu_experts = false;
  int cpu_threads = 0;
};

// Builds the GLM5NEXT NextN block as a standalone graph (one token per replay)
// on the shared MtpGraphRuntime. The owner must hold the target metadata and
// resident output head, plus the resident NextN tensors of the separate MTP
// GGUF (mtp_model_file). Attention is dense over the draft's own latent K/V:
// a draft only proposes, the target verifies, so the sparse indexer is not
// needed for correctness.
//
// Bridge contract (matches glm_mtp_forward): `embedding` is the token
// embedding row, `hidden` the output_norm'd target hidden of the preceding
// position (or the draft's own previous result), `next_hidden` the NextN
// shared-head-norm output and `logits` its vocabulary projection.
std::unique_ptr<zeromoe::graph::MtpGraphRuntime> create(
    std::shared_ptr<StreamingEngine> owner, const Options &options,
    std::string &error);

// Device bytes the draft built by create() needs at `capacity` positions: the NextN block's tensors (without the
// routed experts when they run on the CPU), the copy of the trunk's output.weight, the F16 latent K/V, tensor
// alignment and a workspace cushion. 0 when the trunk/MTP pair is not a valid GLM draft. The single source of truth
// for the draft's admission budget and for the memory the second-GPU plan keeps free for it.
size_t draft_budget_bytes(const StreamingEngine &engine, int capacity, bool cpu_experts);

} // namespace glm5next_mtp
#endif
