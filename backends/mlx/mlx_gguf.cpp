#include "mlx_gguf.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace zeromoe::mlx {
namespace {

enum : uint32_t { kF32 = 0, kF16 = 1, kQ4K = 12, kQ6K = 14, kBF16 = 30 };
constexpr size_t kBlock = 256, kQ4KBytes = 144, kQ6KBytes = 210;

size_t tensor_bytes(uint32_t type, size_t elements) {
  switch (type) {
  case kF32:
    return elements * 4;
  case kF16:
  case kBF16:
    return elements * 2;
  case kQ4K:
    return elements / kBlock * kQ4KBytes;
  case kQ6K:
    return elements / kBlock * kQ6KBytes;
  default:
    throw std::runtime_error("GGUF tensor type " + std::to_string(type) +
                             " is not supported here");
  }
}

float half(const uint8_t *p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  const int exponent = (h >> 10) & 31, mantissa = h & 1023;
  const float sign = (h & 0x8000) ? -1.0f : 1.0f;
  if (exponent == 0)
    return sign * std::ldexp(float(mantissa), -24);
  if (exponent == 31)
    throw std::runtime_error("GGUF block scale is not finite");
  return sign * std::ldexp(float(mantissa + 1024), exponent - 25);
}

// Sequential reads of the header.
struct Cursor {
  int fd;
  uint64_t size, at = 0;
  std::vector<uint8_t> buffer = {};
  uint64_t base = 0;

  void bytes(void *dst, size_t n) {
    if (n > size - std::min(size, at))
      throw std::runtime_error("GGUF header is truncated");
    auto *out = static_cast<uint8_t *>(dst);
    while (n > 0) {
      if (at < base || at >= base + buffer.size()) {
        buffer.resize(size_t(std::min<uint64_t>(1u << 20, size - at)));
        const ssize_t got = ::pread(fd, buffer.data(), buffer.size(), off_t(at));
        if (got <= 0)
          throw std::runtime_error("GGUF header read failed");
        buffer.resize(size_t(got));
        base = at;
      }
      const size_t take = std::min(n, size_t(base + buffer.size() - at));
      std::memcpy(out, buffer.data() + (at - base), take);
      out += take;
      at += take;
      n -= take;
    }
  }
  template <class T> T get() {
    T v;
    bytes(&v, sizeof v);
    return v;
  }
  std::string string() {
    const uint64_t n = get<uint64_t>();
    if (n > size)
      throw std::runtime_error("GGUF string is too long");
    std::string s(size_t(n), '\0');
    bytes(s.data(), s.size());
    return s;
  }
  double scalar(uint32_t type) {
    switch (type) {
    case 0: return get<uint8_t>();
    case 1: return get<int8_t>();
    case 2: return get<uint16_t>();
    case 3: return get<int16_t>();
    case 4: return get<uint32_t>();
    case 5: return get<int32_t>();
    case 6: return get<float>();
    case 7: return get<uint8_t>();
    case 10: return double(get<uint64_t>());
    case 11: return double(get<int64_t>());
    case 12: return get<double>();
    default: throw std::runtime_error("unknown GGUF value type");
    }
  }
};

} // namespace

MlxQuantizedWeight quantize_matrix(const mx::array &weight, int group_size,
                                   int bits) {
  std::vector<mx::array> q =
      mx::quantize(mx::astype(weight, mx::float32), group_size, bits);
  q[1] = mx::astype(q[1], mx::bfloat16);
  q[2] = mx::astype(q[2], mx::bfloat16);
  mx::eval(q);
  return MlxQuantizedWeight(q[0], q[1], q[2], weight.shape(0), weight.shape(1),
                            group_size, bits, "affine");
}

MlxGguf::~MlxGguf() {
  if (fd_ >= 0)
    ::close(fd_);
}

void MlxGguf::open(const std::string &path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  struct stat st {};
  if (fd_ < 0 || ::fstat(fd_, &st) != 0)
    throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
  size_ = uint64_t(st.st_size);
  Cursor in{fd_, size_};
  if (in.get<uint32_t>() != 0x46554747 || in.get<uint32_t>() != 3)
    throw std::runtime_error(path + " is not a GGUF v3 file");
  const uint64_t tensors = in.get<uint64_t>(), values = in.get<uint64_t>();
  uint64_t alignment = 32;
  for (uint64_t i = 0; i < values; ++i) {
    const std::string key = in.string();
    const uint32_t type = in.get<uint32_t>();
    if (type == 8) {
      text_[key] = in.string();
    } else if (type == 9) {
      const uint32_t of = in.get<uint32_t>();
      const uint64_t n = in.get<uint64_t>();
      std::vector<int> &list = ints_[key];
      for (uint64_t k = 0; k < n; ++k) {
        if (of == 8)
          in.string(); // vocabulary and merges: not needed
        else if (const double v = in.scalar(of); n <= 4096)
          list.push_back(int(v));
      }
    } else {
      numbers_[key] = in.scalar(type);
    }
  }
  if (const double a = number("general.alignment", 32); a >= 1)
    alignment = uint64_t(a);
  for (uint64_t i = 0; i < tensors; ++i) {
    const std::string name = in.string();
    Tensor t;
    const uint32_t dims = in.get<uint32_t>();
    if (dims == 0 || dims > 4)
      throw std::runtime_error("bad GGUF tensor rank: " + name);
    for (uint32_t d = 0; d < dims; ++d) {
      const uint64_t n = in.get<uint64_t>();
      if (n == 0 || n > (1u << 30))
        throw std::runtime_error("bad GGUF tensor size: " + name);
      t.shape.insert(t.shape.begin(), int(n));
    }
    t.type = in.get<uint32_t>();
    t.offset = in.get<uint64_t>();
    tensors_[name] = t;
  }
  const uint64_t data = (in.at + alignment - 1) / alignment * alignment;
  for (auto &kv : tensors_)
    kv.second.offset += data;
}

std::string MlxGguf::text(const std::string &key) const {
  const auto it = text_.find(key);
  return it == text_.end() ? "" : it->second;
}
double MlxGguf::number(const std::string &key, double fallback) const {
  const auto it = numbers_.find(key);
  return it == numbers_.end() ? fallback : it->second;
}
std::vector<int> MlxGguf::ints(const std::string &key) const {
  const auto it = ints_.find(key);
  return it == ints_.end() ? std::vector<int>{} : it->second;
}
const MlxGguf::Tensor &MlxGguf::at(const std::string &name) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end())
    throw std::runtime_error("missing GGUF tensor " + name);
  return it->second;
}
std::vector<int> MlxGguf::shape(const std::string &name) const {
  return at(name).shape;
}

std::vector<uint8_t> MlxGguf::read(const Tensor &t) const {
  size_t elements = 1;
  for (const int n : t.shape)
    elements *= size_t(n);
  if ((t.type == kQ4K || t.type == kQ6K) && size_t(t.shape.back()) % kBlock != 0)
    throw std::runtime_error("GGUF row is not a whole number of blocks");
  std::vector<uint8_t> out(tensor_bytes(t.type, elements));
  if (t.offset > size_ || out.size() > size_ - t.offset)
    throw std::runtime_error("GGUF tensor lies outside the file");
  for (size_t done = 0; done < out.size();) {
    const ssize_t n = ::pread(fd_, out.data() + done, out.size() - done,
                              off_t(t.offset + done));
    if (n > 0)
      done += size_t(n);
    else if (n == 0 || errno != EINTR)
      throw std::runtime_error("GGUF tensor read failed");
  }
  return out;
}

mx::array MlxGguf::vector(const std::string &name) const {
  const Tensor &t = at(name);
  const std::vector<uint8_t> raw = read(t);
  mx::Shape shape(t.shape.begin(), t.shape.end());
  mx::array out = empty_array();
  if (t.type == kF32)
    out = mx::array(reinterpret_cast<const float *>(raw.data()), shape,
                    mx::float32);
  else if (t.type == kBF16 || t.type == kF16)
    out = mx::astype(mx::view(mx::array(reinterpret_cast<const uint16_t *>(
                                            raw.data()),
                                        shape, mx::uint16),
                              t.type == kBF16 ? mx::bfloat16 : mx::float16),
                     mx::float32);
  else
    throw std::runtime_error("expected a float tensor: " + name);
  mx::eval(out);
  return out;
}

MlxQuantizedWeight MlxGguf::matrix(const std::string &name) const {
  const Tensor &t = at(name);
  if (t.shape.size() != 2)
    throw std::runtime_error("expected a matrix: " + name);
  if (t.type != kQ4K && t.type != kQ6K)
    return quantize_matrix(vector(name), 32, 4);
  const std::vector<uint8_t> raw = read(t);
  const int rows = t.shape[0], cols = t.shape[1];
  const size_t blocks = size_t(rows) * size_t(cols) / kBlock;

  if (t.type == kQ4K) {
    std::vector<uint8_t> codes(blocks * 128, 0);
    std::vector<float> scales(blocks * 8), biases(blocks * 8);
    for (size_t b = 0; b < blocks; ++b) {
      const uint8_t *block = raw.data() + b * kQ4KBytes;
      const float d = half(block), dmin = half(block + 2);
      const uint8_t *p = block + 4, *q = block + 16;
      for (size_t g = 0; g < 8; ++g) {
        // Six bits each for scale and minimum, packed over 12 bytes.
        const int scale = g < 4 ? p[g] & 63
                                : (p[g + 4] & 15) | ((p[g - 4] & 0xC0) >> 2);
        const int least = g < 4 ? p[g + 4] & 63
                                : (p[g + 4] >> 4) | ((p[g] & 0xC0) >> 2);
        scales[b * 8 + g] = d * float(scale);
        biases[b * 8 + g] = -dmin * float(least);
      }
      // GGUF keeps values i and i + 32 in one byte, MLX neighbours.
      uint8_t *out = codes.data() + b * 128;
      for (size_t i = 0; i < kBlock; ++i) {
        const uint8_t byte = q[i / 64 * 32 + i % 32];
        const uint8_t code = i % 64 < 32 ? byte & 15 : byte >> 4;
        out[i / 2] |= uint8_t(code << (i % 2 * 4));
      }
    }
    mx::array w(reinterpret_cast<const uint32_t *>(codes.data()),
                mx::Shape{rows, cols / 8}, mx::uint32);
    const mx::Shape groups{rows, cols / 32};
    mx::array s = mx::astype(mx::array(scales.data(), groups, mx::float32),
                             mx::bfloat16);
    mx::array o = mx::astype(mx::array(biases.data(), groups, mx::float32),
                             mx::bfloat16);
    mx::eval(w, s, o);
    return MlxQuantizedWeight(w, s, o, rows, cols, 32, 4, "affine");
  }

  std::vector<float> values(blocks * kBlock);
  for (size_t b = 0; b < blocks; ++b) {
    const uint8_t *low = raw.data() + b * kQ6KBytes, *high = low + 128;
    const auto *scale = reinterpret_cast<const int8_t *>(low + 192);
    const float d = half(low + 208);
    for (size_t i = 0; i < kBlock; ++i) {
      const size_t part = i / 128, lane = i % 128 / 32, k = i % 32;
      const uint8_t l = low[part * 64 + lane % 2 * 32 + k];
      const int code = (lane < 2 ? l & 15 : l >> 4) |
                       ((high[part * 32 + k] >> (2 * lane)) & 3) << 4;
      values[b * kBlock + i] = d * float(scale[i / 16]) * float(code - 32);
    }
  }
  return quantize_matrix(
      mx::array(values.data(), mx::Shape{rows, cols}, mx::float32), 32, 8);
}

} // namespace zeromoe::mlx
