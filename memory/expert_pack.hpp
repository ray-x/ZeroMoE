#pragma once
// Expert pack files (tools/build_expert_pack.py): every routed expert of a packed-expert GGUF rewritten as two files,
// one holding each expert's gate+up bytes and one holding its down bytes, each record starting on a 4 KiB boundary
// and padded to a whole number of 4 KiB blocks. With direct I/O a record is one aligned read straight into the
// expert's RAM slab (gate+up at the slab start, down at slab + gate + up), with no staging copy. Putting the two files
// on different drives splits every expert read across them.
//
// File layout (little endian): a 4096-byte header, then the records.
//   0   char[8]  magic "ZMXPACK1"
//   8   u32      kind: 1 = gate+up, 2 = down
//   12  u32      n_layers
//   16  u32      n_experts
//   20  u32      reserved (0)
//   24  n_layers x { u64 base, u64 stride, u64 payload, u64 source_offset }
//       base: file offset of expert 0's record (0 = layer not in the pack); stride: bytes per record (multiple of
//       4096); payload: bytes of real data per record (gate+up or down); source_offset: absolute offset of the
//       layer's gate (kind 1) or down (kind 2) tensor in its GGUF shard, checked against the model at open.
// Record of expert e in layer l: base + e * stride.

#include "aligned_free.hpp"
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace zeromoe {

class ExpertPackFile {
 public:
  struct Layer { uint64_t base = 0, stride = 0, payload = 0, source_offset = 0; };
  static constexpr uint64_t kAlign = 4096;
  static constexpr uint32_t kGateUp = 1, kDown = 2;

  ExpertPackFile() = default;
  ExpertPackFile(const ExpertPackFile &) = delete;
  ExpertPackFile &operator=(const ExpertPackFile &) = delete;
  ~ExpertPackFile() { close(); }

#ifdef O_DIRECT
  static constexpr int kDirectFlag = O_DIRECT;
#else
  static constexpr int kDirectFlag = 0;  // no O_DIRECT on this platform: buffered reads
#endif

  // Opens and reads the header. Returns an empty string on success, else the reason.
  std::string open(const std::string &path, uint32_t kind, bool direct) {
    close();
    direct = direct && kDirectFlag != 0;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? kDirectFlag : 0));
    if (fd < 0 && direct) {  // a filesystem without O_DIRECT: read it buffered
      fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      direct = false;
    }
    if (fd < 0) return "cannot open " + path;
    void *buf = nullptr;
    if (posix_memalign(&buf, kAlign, kAlign) != 0) { ::close(fd); return "out of memory"; }
    const ssize_t r = ::pread(fd, buf, kAlign, 0);
    std::string err;
    const auto *h = static_cast<const uint8_t *>(buf);
    uint32_t file_kind = 0, n_layers = 0, n_experts = 0;
    if (r != (ssize_t)kAlign || std::memcmp(h, "ZMXPACK1", 8) != 0) {
      err = path + " is not an expert pack file";
    } else {
      std::memcpy(&file_kind, h + 8, 4);
      std::memcpy(&n_layers, h + 12, 4);
      std::memcpy(&n_experts, h + 16, 4);
      if (file_kind != kind) err = path + " holds the wrong part (kind " + std::to_string(file_kind) + ")";
      else if (n_layers == 0 || 24 + (uint64_t)n_layers * 32 > kAlign) err = path + " has a bad layer count";
    }
    if (err.empty()) {
      layers_.resize(n_layers);
      for (uint32_t l = 0; l < n_layers; ++l) std::memcpy(&layers_[l], h + 24 + (size_t)l * 32, 32);
      for (const Layer &L : layers_)
        if (L.base && (L.base % kAlign || L.stride % kAlign || L.stride < L.payload || L.payload == 0))
          err = path + " has a misaligned layer record";
    }
    zm_aligned_free(buf);
    if (!err.empty()) { ::close(fd); layers_.clear(); return err; }
    fd_ = fd;
    direct_ = direct;
    n_experts_ = n_experts;
    return {};
  }

  void close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    layers_.clear();
  }

  bool is_open() const { return fd_ >= 0; }
  int fd() const { return fd_; }
  bool direct() const { return direct_; }
  int n_experts() const { return (int)n_experts_; }
  const Layer *layer(int l) const {
    return fd_ >= 0 && l >= 0 && (size_t)l < layers_.size() && layers_[(size_t)l].base ? &layers_[(size_t)l] : nullptr;
  }
  uint64_t offset(const Layer &L, int expert) const { return L.base + (uint64_t)expert * L.stride; }

 private:
  int fd_ = -1;
  bool direct_ = false;
  uint32_t n_experts_ = 0;
  std::vector<Layer> layers_;
};

}  // namespace zeromoe
