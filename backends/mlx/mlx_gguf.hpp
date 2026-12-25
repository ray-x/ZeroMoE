#pragma once

#include "mlx_ops.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace zeromoe::mlx {

// Minimal GGUF v3 reader for small dense models such as speculative drafts.
// Matrices come back in MLX's quantized layout: Q4_K maps exactly (4-bit codes,
// groups of 32) up to bf16 rounding of its scales; Q6_K has groups MLX lacks and
// is stored again with 8 bits; BF16 and F16 are quantized to 4 bits.
class MlxGguf {
public:
  MlxGguf() = default;
  ~MlxGguf();
  MlxGguf(const MlxGguf &) = delete;
  MlxGguf &operator=(const MlxGguf &) = delete;

  void open(const std::string &path); // throws std::runtime_error
  std::string text(const std::string &key) const;
  double number(const std::string &key, double fallback) const;
  std::vector<int> ints(const std::string &key) const;
  bool has(const std::string &name) const { return tensors_.count(name) != 0; }
  // Row-major shape: {outputs, inputs}.
  std::vector<int> shape(const std::string &name) const;

  mx::array vector(const std::string &name) const; // as float32
  MlxQuantizedWeight matrix(const std::string &name) const;

private:
  struct Tensor {
    std::vector<int> shape; // row-major
    uint32_t type = 0;
    uint64_t offset = 0;
  };
  const Tensor &at(const std::string &name) const;
  std::vector<uint8_t> read(const Tensor &t) const;

  int fd_ = -1;
  uint64_t size_ = 0;
  std::map<std::string, std::string> text_;
  std::map<std::string, double> numbers_;
  std::map<std::string, std::vector<int>> ints_;
  std::map<std::string, Tensor> tensors_;
};

// Affine quantization of a float matrix, with bf16 scales.
MlxQuantizedWeight quantize_matrix(const mx::array &weight, int group_size,
                                   int bits);

} // namespace zeromoe::mlx
