#pragma once

#include <cstdint>
#include <span>
#include <string>

// Which DeepSeek V4.1 layer ranges can run on one host.
//
// A compressed layer reads the compressed KV cache of its KV source (the
// nearest earlier same-ratio layer in kv_source_layers) and the top-k block
// selection of its index source. Both normally live in the same range. One
// exception is supported: a ratio-1 KV source in an earlier range. A ratio-1
// source commits exactly one row (compressed key + indexer key) per token and
// keeps no pending compressor state, so the earlier range can send that row
// with the boundary and this range keeps a read-only mirror of the cache (see
// docs/design/cluster-pipeline.md, "Adjustable DeepSeek split"). The index
// source must still be in range: its selection is recomputed per token from
// the indexer query, which needs that layer's weights and hidden state.
struct Dsv41LayerRange {
  std::string error;           // empty: the range can run
  int mirrored_kv_source = -1; // KV source in an earlier range this range mirrors, or -1
};

inline Dsv41LayerRange dsv41_layer_range(
    int layers, int lo, int hi, std::span<const int64_t> ratios,
    std::span<const int64_t> kv_sources,
    std::span<const int64_t> index_sources) {
  Dsv41LayerRange r;
  if (lo < 0 || hi > layers || lo >= hi) {
    r.error = "invalid DeepSeek layer range";
    return r;
  }
  if (ratios.size() < static_cast<size_t>(layers)) {
    r.error = "DeepSeek compressed-attention topology is incomplete";
    return r;
  }
  auto owner_of = [&](std::span<const int64_t> sources, int layer) {
    int owner = -1;
    for (int64_t source : sources)
      if (source >= 0 && source <= layer && source < layers &&
          ratios[source] == ratios[layer])
        owner = static_cast<int>(source);
    return owner;
  };
  for (int layer = lo; layer < hi; ++layer) {
    if (ratios[layer] == 0) continue;
    const int index_owner = owner_of(index_sources, layer);
    if (index_owner < lo || index_owner >= hi) {
      r.error = "DeepSeek layer " + std::to_string(layer) +
                " depends on indexer source " + std::to_string(index_owner) +
                " outside its range";
      return r;
    }
    const int kv_owner = owner_of(kv_sources, layer);
    if (kv_owner >= lo && kv_owner < hi) continue;
    if (kv_owner < 0 || kv_owner >= lo || ratios[kv_owner] != 1) {
      r.error = "DeepSeek layer " + std::to_string(layer) +
                " depends on compressed KV source " + std::to_string(kv_owner) +
                " outside its range (only a ratio-1 source can be mirrored)";
      return r;
    }
    if (r.mirrored_kv_source >= 0 && r.mirrored_kv_source != kv_owner) {
      r.error = "DeepSeek range [" + std::to_string(lo) + "," + std::to_string(hi) +
                ") would mirror two compressed KV sources (" +
                std::to_string(r.mirrored_kv_source) + " and " +
                std::to_string(kv_owner) + ")";
      return r;
    }
    r.mirrored_kv_source = kv_owner;
  }
  return r;
}

inline std::string dsv41_layer_range_error(
    int layers, int lo, int hi, std::span<const int64_t> ratios,
    std::span<const int64_t> kv_sources,
    std::span<const int64_t> index_sources) {
  return dsv41_layer_range(layers, lo, hi, ratios, kv_sources, index_sources).error;
}
