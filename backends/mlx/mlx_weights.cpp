#include "mlx_weights.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace zeromoe::mlx {
namespace {

mx::Dtype dtype_of(const std::string &name) {
  if (name == "BF16")
    return mx::bfloat16;
  if (name == "F16")
    return mx::float16;
  if (name == "F32")
    return mx::float32;
  if (name == "F64")
    return mx::float64;
  if (name == "U32")
    return mx::uint32;
  if (name == "U16")
    return mx::uint16;
  if (name == "U8")
    return mx::uint8;
  if (name == "I32")
    return mx::int32;
  if (name == "I16")
    return mx::int16;
  if (name == "I8")
    return mx::int8;
  throw std::runtime_error("unsupported safetensors dtype: " + name);
}

void no_delete(void *) {}

} // namespace

MlxTensorStore::~MlxTensorStore() {
  for (auto &entry : maps_) {
    if (entry.second.base && entry.second.base != MAP_FAILED)
      ::munmap(entry.second.base, entry.second.size);
    if (entry.second.fd >= 0)
      ::close(entry.second.fd);
  }
}

bool MlxTensorStore::open(const std::string &dir, std::string &error) {
  model_ = SafetensorsModelInfo{};
  if (!SafetensorsAdapter::parse_directory(dir, model_)) {
    error = "cannot parse .safetensors shards in " + dir;
    return false;
  }
  return true;
}

const SafetensorsTensorInfo *MlxTensorStore::find(const std::string &name) const {
  const auto it = model_.tensors.find(name);
  return it == model_.tensors.end() ? nullptr : &it->second;
}

size_t MlxTensorStore::tensor_bytes(const std::string &name) const {
  const auto *info = find(name);
  return info ? static_cast<size_t>(info->length) : 0;
}

const MlxTensorStore::MappedFile &MlxTensorStore::map_for(const std::string &path) const {
  const auto it = maps_.find(path);
  if (it != maps_.end())
    return it->second;
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0)
    throw std::runtime_error("open failed for " + path + ": " +
                             std::strerror(errno));
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    throw std::runtime_error("fstat failed for " + path);
  }
  void *base = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ,
                      MAP_PRIVATE, fd, 0);
  if (base == MAP_FAILED) {
    ::close(fd);
    throw std::runtime_error("mmap failed for " + path + ": " +
                             std::strerror(errno));
  }
  MappedFile mapped;
  mapped.base = base;
  mapped.size = static_cast<size_t>(st.st_size);
  mapped.fd = fd;
  auto [pos, ok] = maps_.emplace(path, mapped);
  return pos->second;
}

mx::array MlxTensorStore::load_rows(const SafetensorsTensorInfo &info,
                                    int64_t row_begin, int64_t row_end) const {
  if (info.shape.empty())
    throw std::runtime_error("cannot row-slice rank-0 tensor " + info.name);
  const int64_t rows = info.shape[0];
  if (row_end <= row_begin)
    row_end = rows;
  if (row_begin < 0 || row_begin >= rows || row_end > rows)
    throw std::runtime_error("invalid row slice for " + info.name);

  const size_t row_bytes = static_cast<size_t>(info.length) / size_t(rows);
  const size_t bytes = row_bytes * size_t(row_end - row_begin);
  const MappedFile &file = map_for(info.file_path);
  const uint64_t offset =
      info.offset + static_cast<uint64_t>(row_begin) * row_bytes;
  if (offset + bytes > file.size)
    throw std::runtime_error("safetensors slice outside mapping: " + info.name);
  auto *ptr = static_cast<uint8_t *>(file.base) + offset;
  std::vector<int64_t> dims = info.shape;
  dims[0] = row_end - row_begin;
  // Safetensors tensor offsets are only 8-byte aligned (often 6 mod 16),
  // while MLX's vectorized copy paths expect an aligned source.  Copy the
  // mapped bytes into a 64-byte-aligned staging buffer, then let MLX copy
  // that into its own device buffer.  The staging buffer is freed as soon
  // as the MLX copy is materialized.
  void *aligned = nullptr;
  if (::posix_memalign(&aligned, 64, bytes != 0 ? bytes : 64) != 0 ||
      aligned == nullptr)
    throw std::runtime_error("aligned staging allocation failed for " +
                             info.name);
  std::memcpy(aligned, ptr, bytes);
  mx::array host(aligned, shape_of(dims), dtype_of(info.dtype),
                 [](void *p) { std::free(p); });
  mx::array out = mx::copy(host);
  mx::eval(out);
  mx::synchronize();
  return out;
}

mx::array MlxTensorStore::load_rows(const std::string &name, int64_t row_begin,
                                    int64_t row_end) const {
  const auto *info = find(name);
  if (!info)
    throw std::runtime_error("missing tensor: " + name);
  return load_rows(*info, row_begin, row_end);
}

mx::array MlxTensorStore::load(const std::string &name) const {
  const auto *info = find(name);
  if (!info)
    throw std::runtime_error("missing tensor: " + name);
  return load_rows(*info, 0, static_cast<int64_t>(info->shape.empty()
                                                    ? 0
                                                    : info->shape[0]));
}

MlxQuantizedWeight MlxTensorStore::load_quantized(const std::string &base,
                                                  const MlxConfig &config) const {
  MlxQuantizedWeight out;
  out.weight = load(base + ".weight");
  out.scales = load(base + ".scales");
  if (has(base + ".biases")) {
    out.biases = load(base + ".biases");
    out.has_biases = true;
  }
  const QuantSpec spec = config.quant_for(base + ".weight");
  out.group_size = spec.group_size;
  out.bits = spec.bits;
  out.mode = spec.mode;
  out.rows = static_cast<int>(out.weight.shape(0));
  if (out.scales.ndim() >= 2)
    out.in_dims = static_cast<int>(out.scales.shape(-1)) * spec.group_size;
  return out;
}

} // namespace zeromoe::mlx
