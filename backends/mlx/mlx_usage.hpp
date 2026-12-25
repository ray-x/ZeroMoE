#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace zeromoe::mlx {

// Routed tokens per [layer][expert], stored as "layer expert count" lines.
using ExpertUsage = std::vector<std::vector<uint64_t>>;

// The (layer, expert) pairs of a survey, most used first.
inline std::vector<std::pair<int, int>> read_usage(const std::string &path, int first_layer,
                                                   int layers, int experts) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot read usage file " + path);
  std::vector<std::tuple<uint64_t, int, int>> ranked;
  int layer = 0, expert = 0;
  uint64_t count = 0;
  while (in >> layer >> expert >> count) {
    if (layer < first_layer || layer >= layers || expert < 0 || expert >= experts)
      throw std::runtime_error("usage file does not match this model: " + path);
    ranked.emplace_back(count, layer, expert);
  }
  if (!in.eof() || ranked.empty())
    throw std::runtime_error("malformed usage file " + path);
  std::sort(ranked.rbegin(), ranked.rend());
  std::vector<std::pair<int, int>> order;
  for (const auto &[n, l, e] : ranked)
    order.emplace_back(l, e);
  return order;
}

inline bool write_usage(const std::string &path, const ExpertUsage &usage, std::string &error) {
  std::ofstream out(path);
  for (size_t l = 0; l < usage.size(); ++l)
    for (size_t e = 0; e < usage[l].size(); ++e)
      if (usage[l][e] != 0)
        out << l << ' ' << e << ' ' << usage[l][e] << '\n';
  if (!out.flush()) {
    error = "cannot write usage file " + path;
    return false;
  }
  return true;
}

} // namespace zeromoe::mlx
