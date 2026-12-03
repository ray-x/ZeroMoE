// drafter_factory.hpp -- builds a Drafter from a kind and paths. The only place that names a concrete drafter.
#pragma once

#include "drafter.hpp"
#include "dspark_draft.hpp"

#include <memory>
#include <string>

namespace zeromoe::spec {

struct DrafterSpec {
  std::string kind = "dspark";    // "dspark": DeepSeek-V4.1 Flash DSpark (DFlash) draft
  std::string draft_path;         // the drafter's GGUF
  std::string target_path;        // a target shard holding token_embd.weight and output.weight (kind-specific use)
  int device = 1;                 // CUDA ordinal the drafter runs on
  std::string resident_experts_file;  // dspark: "stage expert" lines kept resident on the device
  bool expert_stats = false;          // dspark: count routed experts per stage
  bool direct_io = false;             // read the drafter's tensor data with O_DIRECT
};

// nullptr and `err` set on an unknown kind or a load failure.
inline std::unique_ptr<Drafter> make_drafter(const DrafterSpec &spec, std::string &err) {
  if (spec.kind == "dspark") {
    zeromoe::dspark::DraftOptions options;
    options.resident_experts_file = spec.resident_experts_file;
    options.expert_stats = spec.expert_stats;
    options.direct_io = spec.direct_io;
    return zeromoe::dspark::Draft::load(spec.draft_path, spec.target_path, spec.device, err, options);
  }
  err = "unknown drafter kind '" + spec.kind + "'";
  return nullptr;
}

}  // namespace zeromoe::spec
