#include "dsv41_layer_range.hpp"
#include "dsv41_prompt_skip.hpp"
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::cerr << "failed at line " << __LINE__ << "\n"; return 1; } } while (0)
#include <iostream>
#include <vector>
#include <cmath>
#include <limits>

// A causal shared-KV/window stack checks the closure across real chunk
// boundaries, including intermediate rows retained only for the wire ABI.
bool check_closure_execution(const Dsv41SkipTopology &topology, int N, int chunk_size) {
  constexpr int layers = 40, owner = 20, window = 128;
  const std::vector<int> taps{14, 32, 39};
  const auto plan = dsv41_skip_plan(topology, layers, N, window, taps, 512);
  std::vector<std::vector<double>> reference(layers + 1, std::vector<double>(N));
  for (int p = 0; p < N; ++p) reference[0][p] = (p % 17) / 32.0;
  auto step = [](double input, double sum, double key) {
    return input * 0.5 + sum / 512.0 + key * 0.125;
  };
  for (int l = 0; l < layers; ++l)
    for (int p = 0; p < N; ++p) {
      double sum = 0;
      for (int k = std::max(0, p - window + 1); k <= p; ++k) sum += reference[l][k];
      const int selected = (p * 17 + l * 31) % (p + 1);
      reference[l + 1][p] = step(reference[l][p], sum, l >= owner ? reference[owner][selected] : 0);
    }
  const double poison = std::numeric_limits<double>::quiet_NaN();
  std::vector<std::vector<double>> raw(layers, std::vector<double>(N, poison));
  std::vector<double> keys(N, poison);
  std::vector<std::vector<double>> tap_rows(taps.size(), std::vector<double>(N, poison));
  for (int pos = 0; pos < N; pos += chunk_size) {
    const int S = std::min(chunk_size, N - pos);
    const auto chunk = dsv41_skip_chunk(plan, pos, S, 0, layers);
    std::vector<double> input(reference[0].begin() + pos, reference[0].begin() + pos + S);
    int row0 = 0;
    for (int l = 0; l < layers; ++l) {
      const int count = dsv41_skip_tap_rows(N, pos, S, 512);
      for (size_t k = 0; k < taps.size(); ++k)
        if (l == taps[k]) {
          if (S - row0 < count) return false;
          for (int t = S - count; t < S; ++t) tap_rows[k][pos + t] = input[t];
        }
      for (int t = row0; t < S; ++t) raw[l][pos + t] = input[t];
      if (l == owner)
        for (int t = 0; t < S; ++t) keys[pos + t] = input[t];
      const int full0 = std::max(row0, std::min(chunk.layers[l].full0, S - 2));
      std::vector<double> output(S, poison);
      for (int t = full0; t < S; ++t) {
        const int p = pos + t;
        double sum = 0;
        for (int k = std::max<int64_t>({0, p - window + 1, plan.rows[l].raw0}); k <= p; ++k)
          sum += raw[l][k];
        const int selected = (p * 17 + l * 31) % (p + 1);
        output[t] = step(input[t], sum, l >= owner ? keys[selected] : 0);
        if (p >= plan.rows[l].full0 && output[t] != reference[l + 1][p]) return false;
      }
      input = std::move(output);
      row0 = full0;
    }
    if (pos + S == N && input.back() != reference.back().back()) return false;
  }
  for (int p = 0; p < N; ++p) if (keys[p] != reference[owner][p]) return false;
  for (size_t k = 0; k < taps.size(); ++k)
    for (int p = std::max(0, N - 512); p < N; ++p)
      if (tap_rows[k][p] != reference[taps[k]][p]) return false;
  for (int l = 0; l < layers; ++l)
    for (int p = N - window + 1; p < N; ++p)
      if (raw[l][p] != reference[l][p]) return false;
  return true;
}

int main() {
  std::vector<int64_t> ratios(40, 2);
  ratios[0] = ratios[1] = 0;
  for (int i=20;i<40;++i) ratios[i]=1;
  const std::vector<int64_t> kv{2,8,14,20}, index{2,8,14,20,24,28,32,36};
  auto range = [&](int lo, int hi) { return dsv41_layer_range(40,lo,hi,ratios,kv,index); };
  auto error = [&](int lo, int hi) { return range(lo, hi).error; };
  CHECK(error(0,40).empty() && range(0,40).mirrored_kv_source == -1);
  CHECK(error(0,20).empty() && error(20,40).empty());
  CHECK(range(20,40).mirrored_kv_source == -1);
  // Source-boundary ranges also compose for more than two hosts.
  CHECK(error(0,8).empty() && error(8,20).empty());
  // A split at an index source past 20 mirrors layer 20's ratio-1 KV cache.
  for (int lo : {24, 28, 32, 36}) {
    CHECK(error(lo,40).empty() && range(lo,40).mirrored_kv_source == 20);
    CHECK(error(0,lo).empty() && range(0,lo).mirrored_kv_source == -1);
  }
  CHECK(range(24,32).mirrored_kv_source == 20);
  // Layers 21-23 take their block selection from layer 20's indexer.
  CHECK(!error(22,40).empty());
  // Ratio-2 sources keep pending compressor state: never mirrored.
  CHECK(!error(3,20).empty() && !error(10,20).empty());
  CHECK(!error(-1,20).empty() && !error(20,41).empty() && !error(20,20).empty());
  CHECK(!dsv41_layer_range_error(40,0,40,{},kv,index).empty());
  CHECK(!dsv41_layer_range_error(40,0,40,ratios,kv,{}).empty());

  // Exact DeepSeek V4.1 GGUF topology: raw 0-1, ratio 2 through 19,
  // ratio 1 from 20. Basalt's skip layer is therefore 20 and its cutoff
  // is stop - 20 * 127 - 128 = stop - 2668.
  const std::vector<int64_t> no_engram;
  CHECK(dsv41_prompt_skip_layer(40, ratios, no_engram) == 20);
  CHECK(dsv41_prompt_skip_far_below(8192, 40, 20, 128) == 5524);
  CHECK(dsv41_prompt_skip_local_cut(0, 3072, 8192, 40, ratios, no_engram, 128) == 3072);
  CHECK(dsv41_prompt_skip_local_cut(3072, 3072, 8192, 40, ratios, no_engram, 128) == 2452);
  CHECK(dsv41_prompt_skip_local_cut(6144, 2048, 8192, 40, ratios, no_engram, 128) == 0);
  CHECK(dsv41_prompt_skip_local_cut(0, 3072, 16384, 40, ratios, no_engram, 128) == 3072);
  CHECK(dsv41_prompt_skip_local_cut(13312, 3072, 16384, 40, ratios, no_engram, 128) == 404);
  CHECK(dsv41_prompt_skip_local_cut(0, 959, 0, 40, ratios, no_engram, 128) == 0);
  CHECK(dsv41_prompt_skip_local_cut(0, 959, 959, 40, ratios, no_engram, 128) == 0);
  const std::vector<int64_t> late_engram{20};
  CHECK(dsv41_prompt_skip_layer(40, ratios, late_engram) == -1);
  CHECK(dsv41_prompt_skip_local_cut(0, 3072, 8192, 40, ratios, late_engram, 128) == 0);
  auto wrong_ratio = ratios;
  wrong_ratio[39] = 2;
  CHECK(dsv41_prompt_skip_layer(40, wrong_ratio, no_engram) == -1);

  // Exact closure: layer L runs 1 + 127 * (39 - L) full rows; layer L > 20 needs the full rows of L - 1 as input.
  const std::vector<int64_t> engram{1, 14};
  const auto topo = dsv41_skip_topology(40, ratios, kv, engram, 128);
  CHECK(topo.layer == 20 && topo.error.empty());
  const auto plan = dsv41_skip_plan(topo, 40, 8192, 128);
  CHECK(plan.active() && plan.rows[0].full0 == 0 && plan.rows[19].raw0 == 0);
  // Missing raw keys stay as masked columns so later compressed keys keep
  // their unpruned attention positions, including across chunk boundaries.
  CHECK(dsv41_skip_raw_prefix(0, 0, 128) == 0);
  CHECK(dsv41_skip_raw_prefix(1, 0, 128) == 1);
  CHECK(dsv41_skip_raw_prefix(1, 64, 128) == 1);
  CHECK(dsv41_skip_raw_prefix(900, 1024, 128) == 3);
  CHECK(dsv41_skip_raw_prefix(897, 1024, 128) == 0);
  for (int l = 20; l < 40; ++l) CHECK(plan.rows[l].full0 == 8191 - 127 * (39 - l));
  for (int l = 21; l < 40; ++l) CHECK(plan.rows[l].raw0 == plan.rows[l - 1].full0);
  CHECK(plan.rows[20].full0 == 5778 && plan.rows[20].raw0 == 5651);
  // Every computed row's window keys are computed, and decode at N sees each layer's last 127 raw rows.
  for (int l = 20; l < 40; ++l) {
    CHECK(plan.rows[l].raw0 <= plan.rows[l].full0 - 127);
    CHECK(plan.rows[l].raw0 <= 8192 - 127);
  }
  auto row_layers = [&](const Dsv41SkipChunk &c, int S) {
    int64_t n = 0;
    for (const auto &l : c.layers) n += S - l.full0;
    return n;
  };
  // 8K prompt in chunks of 3072, 3072, 2048 on the range [20, 40).
  const auto c0 = dsv41_skip_chunk(plan, 0, 3072, 20, 40);
  CHECK(c0.pruned && c0.n_run == 1 && c0.layers[0].compress && c0.layers[0].raw0 == 3072 && !c0.layers[1].runs(3072));
  const auto c1 = dsv41_skip_chunk(plan, 3072, 3072, 20, 40);
  CHECK(c1.layers[0].raw0 == 2579 && c1.layers[0].full0 == 2706 && c1.layers[1].raw0 == 2706);
  CHECK(c1.n_run == 4 && c1.layers[3].raw0 == 2960 && c1.layers[3].full0 == 3072);  // layer 23: raw KV only
  const auto c2 = dsv41_skip_chunk(plan, 6144, 2048, 20, 40);
  CHECK(c2.n_run == 20 && c2.out0 == 2047 && c2.layers[19].raw0 == 1920);
  CHECK(row_layers(c2, 2048) == 23433);  // the uniform tail runs 20 * 2048 = 40960
  // Short prompts still prune the top layers.
  const auto short_plan = dsv41_skip_plan(topo, 40, 1338, 128);
  CHECK(row_layers(dsv41_skip_chunk(short_plan, 0, 1338, 20, 40), 1338) == 19038);
  // Split at 24: A prunes layers 21-23 and hands B only the rows layer 24 reads.
  const auto a24 = dsv41_skip_chunk(plan, 6144, 2048, 0, 24);
  CHECK(a24.out0 == plan.rows[23].full0 - 6144 && dsv41_skip_input_row0(plan, 6144, 2048, 24) == a24.out0);
  CHECK(a24.layers[19].full0 == 0 && a24.layers[20].compress);
  CHECK(dsv41_skip_chunk(plan, 6144, 2048, 0, 20).out0 == 0 && !dsv41_skip_chunk(plan, 0, 3072, 0, 20).pruned);
  // A DSpark tap on layer 39 keeps the last 512 positions of its input.
  const std::vector<int> taps{39};
  const auto tapped = dsv41_skip_plan(topo, 40, 8192, 128, taps, 512);
  CHECK(tapped.rows[39].raw0 == 8192 - 512 && tapped.rows[38].full0 == 8192 - 512);
  CHECK(tapped.rows[37].full0 == 8192 - 512 - 127);
  // Granularity only adds rows.
  const auto coarse = dsv41_skip_plan(topo, 40, 8192, 128, {}, 0, 64);
  for (int l = 20; l < 40; ++l)
    CHECK(coarse.rows[l].full0 % 64 == 0 && coarse.rows[l].full0 <= plan.rows[l].full0 &&
          coarse.rows[l].raw0 <= coarse.rows[l].full0 - 127);
  // Disabled: unknown prompt end, a later KV owner, a late Engram layer, no window.
  CHECK(!dsv41_skip_plan(topo, 40, 0, 128).active());
  CHECK(!dsv41_skip_chunk(dsv41_skip_plan(topo, 40, 0, 128), 0, 3072, 20, 40).pruned);
  const std::vector<int64_t> late_kv{2, 8, 14, 20, 30};
  CHECK(dsv41_skip_topology(40, ratios, late_kv, engram, 128).layer == -1);
  CHECK(dsv41_skip_topology(40, ratios, std::vector<int64_t>{2, 8, 14}, engram, 128).layer == -1);
  CHECK(dsv41_skip_topology(40, ratios, kv, late_engram, 128).layer == -1);
  CHECK(dsv41_skip_topology(40, ratios, kv, engram, 0).layer == -1);
  for (int N : {1025, 1338, 2048, 3073, 4096, 8192, 16384})
    for (int chunk_size : {1024, 3072})
      CHECK(check_closure_execution(topo, N, chunk_size));
  std::cout << "DeepSeek range dependency and prompt-skip checks passed\n";
}
