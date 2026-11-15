#include "dsv41_layer_range.hpp"
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::cerr << "failed at line " << __LINE__ << "\n"; return 1; } } while (0)
#include <iostream>
#include <vector>
int main() {
  std::vector<int64_t> ratios(40, 2);
  ratios[0] = ratios[1] = 0;
  for (int i=20;i<40;++i) ratios[i]=1;
  const std::vector<int64_t> kv{2,8,14,20}, index{2,8,14,20,24,28,32,36};
  auto error = [&](int lo, int hi) { return dsv41_layer_range_error(40,lo,hi,ratios,kv,index); };
  CHECK(error(0,40).empty());
  CHECK(error(0,20).empty() && error(20,40).empty());
  // Source-boundary ranges also compose for more than two hosts.
  CHECK(error(0,8).empty() && error(8,20).empty());
  // Layer 24's own indexer does not make its KV cache independent of 20.
  CHECK(!error(24,40).empty());
  CHECK(!error(3,20).empty());
  CHECK(!error(-1,20).empty() && !error(20,41).empty() && !error(20,20).empty());
  CHECK(!dsv41_layer_range_error(40,0,40,{},kv,index).empty());
  CHECK(!dsv41_layer_range_error(40,0,40,ratios,kv,{}).empty());
  std::cout << "DeepSeek range dependency checks passed\n";
}
