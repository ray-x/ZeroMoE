#pragma once

#include <cstdint>
#include <span>
#include <string>

// A range owns its compressed KV and indexer sources. The wire boundary
// carries residual streams and HC gates, not another host's cache history.
inline std::string dsv41_layer_range_error(
    int layers, int lo, int hi, std::span<const int64_t> ratios,
    std::span<const int64_t> kv_sources,
    std::span<const int64_t> index_sources) {
  if (lo < 0 || hi > layers || lo >= hi)
    return "invalid DeepSeek layer range";
  if (ratios.size() < static_cast<size_t>(layers))
    return "DeepSeek compressed-attention topology is incomplete";
  for (int layer = lo; layer < hi; ++layer) {
    if (ratios[layer] == 0) continue;
    for (auto sources : {kv_sources, index_sources}) {
      int owner = -1;
      for (int64_t source : sources)
        if (source >= 0 && source <= layer && source < layers &&
            ratios[source] == ratios[layer])
          owner = static_cast<int>(source);
      if (owner < lo || owner >= hi)
        return "DeepSeek layer " + std::to_string(layer) +
               " depends on compressed KV/indexer source " +
               std::to_string(owner) + " outside its range";
    }
  }
  return {};
}
