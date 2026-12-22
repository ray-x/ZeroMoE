#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

// DeepSeek V4.1 long-prefill row pruning, following Basalt's
// src/models/deepseek41/prefill.cpp and prefill_plan.hpp.
//
// The first ratio-1 layer is eligible only when it is the last layer to
// own compressed rows and no Engram layer sits at or after it. Every
// later layer then reads old positions through that layer's compressed
// rows. The cutoff includes each later layer's raw sliding window: the
// last prompt token retains the full-read math even though rows before
// the cutoff skip the later layers.
inline int dsv41_prompt_skip_layer(
    int n_layers, std::span<const int64_t> compress_ratios,
    std::span<const int64_t> engram_layers) {
  if (n_layers <= 0 || compress_ratios.size() < static_cast<size_t>(n_layers))
    return -1;
  int skip = -1;
  for (int layer = 0; layer < n_layers && skip < 0; ++layer)
    if (compress_ratios[static_cast<size_t>(layer)] == 1) skip = layer;
  if (skip <= 0) return -1;
  for (int layer = skip; layer < n_layers; ++layer)
    if (compress_ratios[static_cast<size_t>(layer)] != 1) return -1;
  for (int64_t layer : engram_layers)
    if (layer >= skip) return -1;
  return skip;
}

inline int64_t dsv41_prompt_skip_far_below(
    int64_t stop, int n_layers, int skip_layer, int window) {
  return stop - static_cast<int64_t>(n_layers - skip_layer) * (window - 1) - window;
}

// Rows [0, local_cut) of this chunk may stop at the skip layer's
// compressor. prompt_end is the absolute position after the last prompt
// token (Basalt's pos0 + n + rows_after). Zero/negative means unknown and
// conservatively disables pruning. The return value is clamped to the
// chunk: zero preserves the ordinary full graph, n_tokens means every row
// is far. The caller decides how to satisfy its per-chunk output contract.
inline int dsv41_prompt_skip_local_cut(
    int pos_base, int n_tokens, int64_t prompt_end, int n_layers,
    std::span<const int64_t> compress_ratios,
    std::span<const int64_t> engram_layers, int window) {
  if (pos_base < 0 || n_tokens <= 0 || prompt_end <= 0 || window <= 0) return 0;
  const int skip = dsv41_prompt_skip_layer(n_layers, compress_ratios, engram_layers);
  if (skip < 0) return 0;
  const int64_t cut = dsv41_prompt_skip_far_below(prompt_end, n_layers, skip, window) - pos_base;
  return static_cast<int>(std::clamp<int64_t>(cut, 0, n_tokens));
}

// ---- Exact dependency closure ---------------------------------------------------------------------------------------
//
// The uniform cut above runs the same trailing rows through every late layer. The closure below computes, per layer,
// only the rows something still reads, so every row it computes has all of its window keys:
//
//   full(top)   = {N - 1}                                    the output row
//   full(L - 1) covers the window of full(L): first_full(L) - (window - 1)
//               and the last window - 1 rows decode reads from layer L's raw ring
//               and the last tap_window rows when L is a DSpark tap layer (taps read layer L's input)
//   layer C     compresses every row, keeps raw KV from first_full(C) - (window - 1)
//   layer L > C computes raw KV for its input rows full(L - 1) and the full layer for full(L)
//   layers < C  every row
//
// Positions are absolute; dsv41_skip_chunk() clamps them to one prefill chunk and layer range.

struct Dsv41SkipTopology {
  int layer = -1;     // C, the only ratio-1 KV source; -1 when prompt skip cannot apply
  std::string error;  // why not, when layer < 0
};

inline Dsv41SkipTopology dsv41_skip_topology(
    int n_layers, std::span<const int64_t> compress_ratios,
    std::span<const int64_t> kv_sources, std::span<const int64_t> engram_layers,
    int window) {
  Dsv41SkipTopology t;
  if (window <= 1) {
    t.error = "no raw attention window";
    return t;
  }
  const int skip = dsv41_prompt_skip_layer(n_layers, compress_ratios, engram_layers);
  if (skip < 0) {
    t.error = "no ratio-1 tail without Engram layers";
    return t;
  }
  bool owns = false;
  for (int64_t source : kv_sources) {
    if (source == skip) owns = true;
    if (source > skip && source < n_layers) {
      t.error = "layer " + std::to_string(source) + " owns compressed KV after layer " + std::to_string(skip);
      return t;
    }
  }
  if (!owns) {
    t.error = "layer " + std::to_string(skip) + " is not a compressed KV source";
    return t;
  }
  t.layer = skip;
  return t;
}

struct Dsv41SkipRows {
  int64_t raw0 = 0;   // first position whose raw KV (and, below the cut, input) this layer computes
  int64_t full0 = 0;  // first position this layer runs through attention and FFN
};

struct Dsv41SkipPlan {
  int layer = -1;          // C; -1: every layer computes every row
  int64_t prompt_end = 0;  // N
  std::vector<Dsv41SkipRows> rows;  // per layer, absolute positions
  bool active() const { return layer >= 0; }
};

inline int dsv41_skip_tap_rows(int64_t prompt_end, int64_t pos_base, int rows, int window) {
  const int retain = std::max(1, window);
  return static_cast<int>(std::clamp<int64_t>(
      pos_base + rows - std::max<int64_t>(0, prompt_end - retain),
      0, std::min(rows, retain)));
}

inline int dsv41_skip_raw_prefix(int raw_start, int chunk_pos, int window) {
  const int reference_start = std::max(0, chunk_pos - (window - 1));
  return std::max(0, raw_start - reference_start);
}

// `granularity` rounds each first row down to a multiple of itself (absolute positions), top-down, so rounding only
// adds rows. `tap_layers` read their layer's input for the last `tap_window` positions.
inline Dsv41SkipPlan dsv41_skip_plan(const Dsv41SkipTopology &topology, int n_layers,
                                     int64_t prompt_end, int window,
                                     std::span<const int> tap_layers = {},
                                     int tap_window = 0, int granularity = 1) {
  Dsv41SkipPlan p;
  if (n_layers <= 0) return p;
  p.rows.assign(static_cast<size_t>(n_layers), {});
  const int skip = topology.layer;
  if (skip < 0 || skip >= n_layers || prompt_end <= 0 || window <= 1) return p;
  p.layer = skip;
  p.prompt_end = prompt_end;
  const int64_t g = std::max(1, granularity);
  auto round = [&](int64_t pos) { return std::max<int64_t>(0, pos - ((pos % g) + g) % g); };
  auto tapped = [&](int layer) {
    return std::find(tap_layers.begin(), tap_layers.end(), layer) != tap_layers.end();
  };
  const int64_t reach = window - 1;
  int64_t full = round(prompt_end - 1);
  for (int layer = n_layers - 1; layer >= skip; --layer) {
    p.rows[static_cast<size_t>(layer)].full0 = full;
    if (layer == skip) break;
    // Rows layer `layer` needs as input: its queries' windows, decode's window, and its taps.
    int64_t below = std::min(full - reach, prompt_end - reach);
    if (tapped(layer) && tap_window > 0) below = std::min<int64_t>(below, prompt_end - tap_window);
    full = round(below);
    p.rows[static_cast<size_t>(layer)].raw0 = full;
  }
  auto &c = p.rows[static_cast<size_t>(skip)];
  int64_t raw = std::min(c.full0 - reach, prompt_end - reach);
  if (tapped(skip) && tap_window > 0) raw = std::min<int64_t>(raw, prompt_end - tap_window);
  c.raw0 = round(raw);
  return p;
}

// One layer of one prefill chunk, as rows of the chunk [0, S).
struct Dsv41ChunkLayer {
  int raw0 = 0;            // rows [raw0, S) need this layer's input and compute its raw KV
  int full0 = 0;           // rows [full0, S) run attention and FFN; full0 >= raw0
  bool compress = false;   // the cut layer: rows [0, S) still run the compressor and indexer keys
  bool runs(int S) const { return compress || raw0 < S; }
};

struct Dsv41SkipChunk {
  std::vector<Dsv41ChunkLayer> layers;  // [lo, hi)
  int n_run = 0;   // layers [lo, lo + n_run) have work; the rest of the range has none for this chunk
  int out0 = 0;    // first row of the range's output (streams/carry, or hidden at the top)
  bool pruned = false;  // some layer computes fewer than S rows
};

inline Dsv41SkipChunk dsv41_skip_chunk(const Dsv41SkipPlan &plan, int64_t pos_base, int S,
                                       int lo, int hi) {
  Dsv41SkipChunk c;
  if (S <= 0 || lo < 0 || hi <= lo || static_cast<size_t>(hi) > plan.rows.size()) return c;
  auto local = [&](int64_t pos) {
    return static_cast<int>(std::clamp<int64_t>(pos - pos_base, 0, S));
  };
  c.layers.resize(static_cast<size_t>(hi - lo));
  for (int layer = lo; layer < hi; ++layer) {
    auto &l = c.layers[static_cast<size_t>(layer - lo)];
    if (plan.active() && layer >= plan.layer) {
      const auto &r = plan.rows[static_cast<size_t>(layer)];
      l.raw0 = local(r.raw0);
      l.full0 = local(r.full0);
      l.compress = layer == plan.layer;
      c.pruned = c.pruned || l.raw0 > 0 || l.full0 > 0;
    }
    if (l.runs(S)) c.n_run = layer - lo + 1;
  }
  c.out0 = c.layers.back().full0;
  return c;
}

// First row of `layer`'s input inside the chunk: the rows the previous range must hand over at a split.
inline int dsv41_skip_input_row0(const Dsv41SkipPlan &plan, int64_t pos_base, int S, int layer) {
  if (!plan.active() || layer <= plan.layer || static_cast<size_t>(layer) > plan.rows.size()) return 0;
  return static_cast<int>(std::clamp<int64_t>(
      plan.rows[static_cast<size_t>(layer - 1)].full0 - pos_base, 0, S));
}
