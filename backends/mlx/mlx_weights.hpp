#pragma once

#include "mlx_config.hpp"
#include "mlx_ops.hpp"
#include "safetensors_adapter.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace zeromoe::mlx {

// One host slice read from a safetensors tensor, aligned for MLX's vector
// copy paths.  The buffer is owned until it is handed to an mx::array.
struct RawTensor {
  void *data = nullptr;
  size_t bytes = 0;
  std::vector<int64_t> shape;
  std::string dtype;
  bool owned = true;
  RawTensor() = default;
  RawTensor(const RawTensor &) = delete;
  RawTensor &operator=(const RawTensor &) = delete;
  RawTensor(RawTensor &&o) noexcept;
  RawTensor &operator=(RawTensor &&o) noexcept;
  ~RawTensor();
};

// Read-only view over the model directory's safetensors shards.  Tensor
// metadata comes from the existing SafetensorsAdapter; bytes are read with
// pread so an expert slice never materializes the whole stacked tensor.
class MlxTensorStore {
public:
  MlxTensorStore() = default;
  ~MlxTensorStore();
  MlxTensorStore(const MlxTensorStore &) = delete;
  MlxTensorStore &operator=(const MlxTensorStore &) = delete;

  bool open(const std::string &dir, std::string &error);
  const SafetensorsTensorInfo *find(const std::string &name) const;
  bool has(const std::string &name) const { return find(name) != nullptr; }
  size_t tensor_bytes(const std::string &name) const;

  // Load a row range of one tensor into MLX-owned device memory.  Bytes are
  // read from a process-lifetime read-only mmap, so the source pages stay
  // file-backed and can be reclaimed by macOS instead of being copied into a
  // second host buffer.  For a rank-1 tensor row_begin/row_end are ignored
  // when row_end == 0.
  mx::array load_rows(const SafetensorsTensorInfo &info, int64_t row_begin,
                      int64_t row_end) const;
  mx::array load_rows(const std::string &name, int64_t row_begin,
                      int64_t row_end) const;
  // Whole tensor, read by several threads straight into the array's memory.
  mx::array load(const std::string &name) const;

  // With keep = false, macOS does not keep what is read afterwards in its file
  // cache. Weights that stay resident would otherwise occupy memory twice while
  // loading, which swaps on a 16 GiB machine. No effect elsewhere.
  void keep_in_file_cache(bool keep) const;

  // Reads `bytes` at `offset` within one tensor into caller-owned memory. Safe
  // to call from several threads. Goes through the file cache, so macOS keeps
  // recently read experts in otherwise unused RAM.
  void read_into(const SafetensorsTensorInfo &info, uint64_t offset,
                 size_t bytes, void *dst) const;

  // Read rows into an aligned host buffer without creating an MLX array yet.
  RawTensor read_rows_raw(const SafetensorsTensorInfo &info, int64_t row_begin,
                          int64_t row_end) const;
  mx::array to_array(RawTensor &&raw) const;

  MlxQuantizedWeight load_quantized(const std::string &base,
                                    const MlxConfig &config) const;

  const SafetensorsModelInfo &model() const { return model_; }

private:
  struct MappedFile {
    void *base = nullptr;
    size_t size = 0;
    int fd = -1;
  };
  const MappedFile &map_for(const std::string &path) const;

  SafetensorsModelInfo model_;
  mutable std::unordered_map<std::string, MappedFile> maps_;
};

} // namespace zeromoe::mlx
