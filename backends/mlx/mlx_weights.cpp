#include "mlx_weights.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <future>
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

RawTensor::RawTensor(RawTensor &&o) noexcept
    : data(o.data), bytes(o.bytes), shape(std::move(o.shape)),
      dtype(std::move(o.dtype)), owned(o.owned) {
  o.data = nullptr;
  o.bytes = 0;
  o.owned = false;
}

RawTensor &RawTensor::operator=(RawTensor &&o) noexcept {
  if (this != &o) {
    if (owned)
      std::free(data);
    data = o.data;
    bytes = o.bytes;
    shape = std::move(o.shape);
    dtype = std::move(o.dtype);
    owned = o.owned;
    o.data = nullptr;
    o.bytes = 0;
    o.owned = false;
  }
  return *this;
}

RawTensor::~RawTensor() {
  if (owned && data)
    std::free(data);
}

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
  // Open and mmap every shard before expert loader threads start.
  std::unordered_map<std::string, bool> seen;
  for (const auto &entry : model_.tensors) {
    if (seen.emplace(entry.second.file_path, true).second)
      map_for(entry.second.file_path);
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

void MlxTensorStore::read_into(const SafetensorsTensorInfo &info,
                               uint64_t offset, size_t bytes, void *dst) const {
  if (offset > info.length || bytes > info.length - offset)
    throw std::runtime_error("read outside tensor " + info.name);
  const int fd = maps_.at(info.file_path).fd;
  size_t done = 0;
  while (done < bytes) {
    const ssize_t n =
        ::pread(fd, static_cast<uint8_t *>(dst) + done, bytes - done,
                static_cast<off_t>(info.offset + offset + done));
    if (n > 0)
      done += static_cast<size_t>(n);
    else if (n == 0 || errno != EINTR)
      throw std::runtime_error("pread failed for " + info.name);
  }
}

RawTensor MlxTensorStore::read_rows_raw(const SafetensorsTensorInfo &info,
                                         int64_t row_begin,
                                         int64_t row_end) const {
  if (info.shape.empty())
    throw std::runtime_error("cannot row-slice rank-0 tensor " + info.name);
  const int64_t rows = info.shape[0];
  if (row_end <= row_begin)
    row_end = rows;
  if (row_begin < 0 || row_begin >= rows || row_end > rows)
    throw std::runtime_error("invalid row slice for " + info.name);
  const size_t row_bytes = static_cast<size_t>(info.length) / size_t(rows);
  RawTensor out;
  out.bytes = row_bytes * size_t(row_end - row_begin);
  void *aligned = nullptr;
  if (::posix_memalign(&aligned, 64, out.bytes != 0 ? out.bytes : 64) != 0 ||
      aligned == nullptr)
    throw std::runtime_error("aligned staging allocation failed for " +
                             info.name);
  out.data = aligned;
  out.shape = info.shape;
  out.shape[0] = row_end - row_begin;
  out.dtype = info.dtype;
  const MappedFile &file = map_for(info.file_path);
  const uint64_t offset =
      info.offset + static_cast<uint64_t>(row_begin) * row_bytes;
  if (offset + out.bytes > file.size) {
    std::free(out.data);
    out.data = nullptr;
    throw std::runtime_error("safetensors slice outside mapping: " + info.name);
  }
  // Read directly from the shard.  Random 4.5 MiB mmap faults were the
  // dominant expert-load cost (~200 MB/s vs ~2.6 GB/s sequential); pread
  // lets the filesystem issue a single large read per slice.
  size_t done = 0;
  auto *dst = static_cast<uint8_t *>(out.data);
  while (done < out.bytes) {
    const ssize_t n = ::pread(file.fd, dst + done, out.bytes - done,
                              static_cast<off_t>(offset + done));
    if (n > 0) {
      done += static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      std::free(out.data);
      out.data = nullptr;
      throw std::runtime_error("pread failed for " + info.name);
    }
  }
  return out;
}

mx::array MlxTensorStore::to_array(RawTensor &&raw) const {
  if (!raw.data)
    throw std::runtime_error("empty raw tensor");
  raw.owned = false;
  return mx::array(raw.data, shape_of(raw.shape), dtype_of(raw.dtype),
                   [](void *p) { std::free(p); });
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
  // Allocated and filled by MLX, so the memory is its own and writable.
  mx::array out = mx::zeros(shape_of(info->shape), dtype_of(info->dtype));
  out.eval();
  if (out.nbytes() != info->length)
    throw std::runtime_error("size does not match the shape of " + name);
  constexpr size_t kPart = 8u << 20;
  constexpr size_t kThreads = 4;
  const size_t parts = (out.nbytes() + kPart - 1) / kPart;
  auto *dst = out.data<uint8_t>();
  std::atomic<size_t> next{0};
  auto work = [&] {
    for (size_t i; (i = next++) < parts;)
      read_into(*info, i * kPart, std::min(kPart, out.nbytes() - i * kPart),
                dst + i * kPart);
  };
  std::vector<std::future<void>> workers;
  for (size_t t = 1; t < std::min(kThreads, parts); ++t)
    workers.push_back(std::async(std::launch::async, work));
  // The futures join on destruction, so no thread outlives `out` on an error.
  work();
  for (auto &w : workers)
    w.get();
  return out;
}

void MlxTensorStore::keep_in_file_cache(bool keep) const {
#ifdef F_NOCACHE
  for (const auto &kv : maps_)
    ::fcntl(kv.second.fd, F_NOCACHE, keep ? 0 : 1);
#else
  (void)keep;
#endif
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
