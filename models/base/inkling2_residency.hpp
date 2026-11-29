#pragma once

#include "inkling2_spec.hpp"

#include <array>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace inkling2 {

struct Residency {
  // Index zero is the dense device. Index one is the second CUDA device.
  std::vector<std::array<std::vector<int>, 2>> layers;
  std::array<size_t, 2> device_bytes{};
};

inline Residency read_residency(const GGUFFile &file, const ArchitectureConfig &c) {
  Residency plan;
  const char *path = std::getenv("ZEROMOE_INKLING_EXPERT_PLACEMENT");
  if (!path || !*path) return plan;
  if (!inkling2_uses_mapped_experts(file))
    throw std::runtime_error("static residency requires the inkling2 architecture");
  std::ifstream stream(path);
  std::string row;
  const auto strip_cr = [](std::string &line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
  };
  if (!std::getline(stream, row))
    throw std::runtime_error("cannot read Inkling expert placement");
  strip_cr(row);
  if (row != "rank\tlayer\texpert\tdecode_hits\tprefill_hits\theldout_decode_hits\tbytes\tcandidate\tgpu")
    throw std::runtime_error("invalid Inkling expert placement header");
  plan.layers.resize(c.n_layers);
  std::vector<bool> seen(size_t(c.n_layers) * c.n_experts);
  while (std::getline(stream, row)) {
    strip_cr(row);
    std::istringstream line(row);
    std::array<std::string, 9> fields;
    for (auto &field : fields)
      if (!std::getline(line, field, '\t'))
        throw std::runtime_error("incomplete Inkling expert placement row");
    if (line.peek() != EOF || fields[7] != "1")
      throw std::runtime_error("expected only selected Inkling expert placement rows");
    auto number = [](const std::string &field) {
      size_t end = 0;
      const int value = std::stoi(field, &end);
      if (end != field.size()) throw std::runtime_error("invalid Inkling expert placement index");
      return value;
    };
    const int layer = number(fields[1]), expert = number(fields[2]);
    if (layer < 0 || layer >= c.n_layers || expert < 0 || expert >= c.n_experts)
      throw std::runtime_error("Inkling expert placement index out of range");
    const size_t index = size_t(layer) * c.n_experts + expert;
    if (seen[index])
      throw std::runtime_error("duplicate Inkling expert placement");
    seen[index] = true;
    const int device = fields[8] == "RTX 3090" ? 0 : fields[8] == "RTX 2080 Ti" ? 1 : -1;
    if (device < 0) throw std::runtime_error("unknown GPU in Inkling expert placement");
    plan.layers[layer][device].push_back(expert);
    const auto prefix = "blk." + std::to_string(layer) + ".";
    size_t bytes = 0;
    for (const auto *suffix : {"ffn_gate_up_exps.weight", "ffn_down_exps.weight"}) {
      const auto &tensor = file.tensors.at(prefix + suffix);
      if (tensor.type != GGUFType::IQ2_XXS && tensor.type != GGUFType::IQ3_XXS &&
          tensor.type != GGUFType::IQ2_S && tensor.type != GGUFType::IQ4_XS)
        throw std::runtime_error("Inkling CPU-reference CUDA projection does not support " + prefix + suffix);
      bytes += tensor.size_bytes / c.n_experts;
    }
    if (std::to_string(bytes) != fields[6])
      throw std::runtime_error("Inkling placement expert byte count disagrees with GGUF");
    plan.device_bytes[device] += bytes;
  }
  if (!stream.eof() || (!plan.device_bytes[0] && !plan.device_bytes[1]))
    throw std::runtime_error("empty or unreadable Inkling expert placement");
  for (size_t device = 0; device < plan.device_bytes.size(); ++device)
    if (plan.device_bytes[device])
      // CUDA allocation padding, remap tensors, and the decode scheduler.
      plan.device_bytes[device] += 128ull << 20;
  return plan;
}

} // namespace inkling2
