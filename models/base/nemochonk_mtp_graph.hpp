#pragma once

#include "mtp_graph_runtime.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
namespace nemochonk_mtp {

struct Options {
  int device = 0;
  int capacity = 0;  // positions
  bool cpu_experts =
      false;  // run the draft layer's routed experts (three quarters of its weights) on the CPU
  int cpu_threads = 0;
  // The trunk's output.weight when it is resident on `device`; the draft then uses it instead of a
  // copy.
  ggml_tensor *trunk_head = nullptr;
};

// True when the engine's MTP GGUF is a draft layer for its NemoChonk trunk; reads metadata only.
bool validate(const StreamingEngine &engine, std::string &reason);

// The draft layer (one MQA + MoE block, one token per replay) as a graph on `device`. `embedding`
// is the token embedding, `hidden` the trunk's normalized final hidden state of the preceding
// position or the draft's own previous `next_hidden`. The indexer is not run: the draft attends to
// the latest indexer.top_k positions, which is what the indexer selects until the context is longer
// than that.
std::unique_ptr<zeromoe::graph::MtpGraphRuntime> create(StreamingEngine &engine,
                                                        const Options &options, std::string &error);

}  // namespace nemochonk_mtp
#endif
