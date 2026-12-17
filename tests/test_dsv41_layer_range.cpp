#include "dsv41_layer_range.hpp"
#include "dsv41_prompt_skip.hpp"
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::cerr << "failed at line " << __LINE__ << "\n"; return 1; } } while (0)
#include <iostream>
#include <vector>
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
  std::cout << "DeepSeek range dependency and prompt-skip checks passed\n";
}
