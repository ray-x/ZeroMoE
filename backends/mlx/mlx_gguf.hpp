#pragma once

#include "mlx_ops.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace zeromoe::mlx {

// GGUF v3 reader for speculative drafts and Qwen4. Matrices come back in MLX's
// quantized layout with groups of 32: Q4_K, Q5_K and Q8_0 map exactly up to the
// rounding of their scales to `scales`; Q6_K has groups MLX lacks and is stored
// again with 8 bits; BF16 and F16 are quantized to 4 bits.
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
  std::vector<int64_t> longs(const std::string &key) const;
  // Reads the list from the file again; empty when there is none.
  std::vector<std::string> strings(const std::string &key) const;
  bool has(const std::string &name) const { return tensors_.count(name) != 0; }
  // Row-major shape: {outputs, inputs}.
  std::vector<int> shape(const std::string &name) const;

  mx::array vector(const std::string &name) const; // as float32
  // Stacked matrices, {count, outputs, inputs}, come back as one with
  // count * outputs rows.
  MlxQuantizedWeight matrix(const std::string &name,
                            mx::Dtype scales = mx::bfloat16) const;
  uint32_t type(const std::string &name) const { return at(name).type; }
  size_t bytes(const std::string &name) const { return check(at(name)); }
  std::vector<std::string> names() const;
  // The stored blocks, [..., bytes per row], uint8.
  mx::array blocks(const std::string &name) const;
  // Copies part of a tensor's stored bytes.
  void read_part(const std::string &name, size_t offset, size_t bytes, void *dst) const;
  // Decodes single rows of an IQ4_NL matrix from the file, several at a time.
  // `dst` receives rows.size() * columns floats.
  void read_rows(const std::string &name, const std::vector<int64_t> &rows,
                 float *dst) const;
  // Later reads bypass the file cache (macOS): resident weights would occupy
  // memory twice while loading.
  void skip_file_cache() const;

private:
  struct Tensor {
    std::vector<int> shape; // row-major
    uint32_t type = 0;
    uint64_t offset = 0;
  };
  const Tensor &at(const std::string &name) const;
  size_t check(const Tensor &t) const; // bytes in the file
  std::vector<uint8_t> read(const Tensor &t) const;
  void read_at(uint64_t offset, void *dst, size_t bytes) const;

  int fd_ = -1;
  uint64_t size_ = 0;
  std::map<std::string, std::string> text_;
  std::map<std::string, double> numbers_;
  std::map<std::string, std::vector<int64_t>> ints_;
  std::map<std::string, std::pair<uint64_t, uint64_t>> strings_; // offset, count
  std::map<std::string, Tensor> tensors_;
};

// Affine quantization of a float matrix.
MlxQuantizedWeight quantize_matrix(const mx::array &weight, int group_size,
                                   int bits, mx::Dtype scales = mx::bfloat16);

} // namespace zeromoe::mlx
