#pragma once

#include <cstddef>
#include <string>

namespace zeromoe::dense_host {

inline bool dense_host_copy_needed(const std::string &name, size_t bytes,
                                   bool mla_host_paths, bool dsv41_host_paths) {
  if (bytes < (1u << 20)) return true;
  static const char *const kKeep[] = {"norm",     "gate_inp", "engram",     "ple_",    "attn_q_a",
                                      "attn_q_b", "token_embd", "indexer", "hc_"};
  for (const char *k : kKeep)
    if (name.find(k) != std::string::npos) return true;
  if (mla_host_paths)
    for (const char *k : {"attn_kv_a", "attn_k_b", "attn_v_b"})
      if (name.find(k) != std::string::npos) return true;
  if (dsv41_host_paths &&
      (name.find(".attn_") != std::string::npos || name.find(".ffn_") != std::string::npos))
    return true;
  return name.rfind("output", 0) == 0;
}

} // namespace zeromoe::dense_host
