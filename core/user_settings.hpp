// user_settings.hpp -- the settings a person chooses (docs/configuration.md). ZeroMoE works out everything else from the model
// file and the machine; the other keys it knows are for hand-made setups, tests and benchmarks, by habit under [advanced].
#pragma once

#include "retired_settings.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace zeromoe {

inline constexpr const char *kUserSettings[] = {
    // model and machine
    "model_path", "engram_model_path", "context_size", "host_ram_gb", "vram_reserve", "omp_max_threads", "prefill_batch_tokens", "moe_cache_cpu_share",
    "kv_cache_type", "pin_file",
    // speculative decoding
    "spec_draft_model", "spec_type", "spec_draft_n_max", "spec_draft_p_min", "spec_draft_cpu_moe", "spec_draft_device",
    // replies
    "max_new_tokens", "temperature", "top_p", "top_k", "repeat_penalty", "system_prompt", "enable_thinking", "reasoning_effort", "prompt_cache",
    // second host
    "cluster_serve", "cluster_connect",
    // log
    "log_path", "log_level",
};

inline bool is_user_setting(const std::string &name) {
  return std::any_of(std::begin(kUserSettings), std::end(kUserSettings), [&](const char *key) { return name == key; });
}

// Earlier names of user settings; they still work.
inline bool is_old_name(const std::string &name) {
  for (const char *key : {"mtp_draft_device", "dspark_device", "graph_mtp_cpu_experts", "spec_mtp_gate", "spec_dflash2_gate", "dspark_model_path",
                          "inkling_draft_checkpoint", "dspark_draft_vocab", "dspark_master_draft", "cluster_layer_lo", "cluster_layer_hi"})
    if (name == key) return true;
  return false;
}

// The settings in `table` that are not user settings, sorted, separated by ", ".
template <class Table> std::string advanced_settings_in(const Table &table) {
  std::vector<std::string> names;
  for (const auto &[key, value] : table.values)
    if (!is_user_setting(key) && !is_old_name(key) && !is_retired_setting(key)) names.push_back(key);
  std::sort(names.begin(), names.end());
  std::string text;
  for (const auto &name : names) text += (text.empty() ? "" : ", ") + name;
  return text;
}

}  // namespace zeromoe
