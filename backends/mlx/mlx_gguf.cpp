#include "mlx_gguf.hpp"

#include "mlx_iq.hpp"
#include "mlx_parallel.hpp"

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

enum : uint32_t {
  kF32 = 0, kF16 = 1, kQ8 = 8, kQ4K = 12, kQ5K = 13, kQ6K = 14, kIQ4NL = 20,
  kBF16 = 30
};
constexpr size_t kBlock = 256, kQ4KBytes = 144, kQ5KBytes = 176, kQ6KBytes = 210;

struct BlockShape {
  size_t values, bytes;
};

BlockShape block_of(uint32_t type) {
  switch (type) {
  case kF32: return {1, 4};
  case kF16:
  case kBF16: return {1, 2};
  case kQ8: return {32, 34};
  case kIQ4NL: return {32, 18};
  case kQ4K: return {kBlock, kQ4KBytes};
  case kQ5K: return {kBlock, kQ5KBytes};
  case kQ6K: return {kBlock, kQ6KBytes};
  default:
    if (is_iq_type(type))
      return {kBlock, iq_row_bytes(IqType(type), int(kBlock))};
    throw std::runtime_error("GGUF tensor type " + std::to_string(type) +
                             " is not supported here");
  }
}

size_t row_bytes(uint32_t type, int columns) {
  const BlockShape b = block_of(type);
  if (size_t(columns) % b.values != 0)
    throw std::runtime_error("GGUF row is not a whole number of blocks");
  return size_t(columns) / b.values * b.bytes;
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
                                   int bits, mx::Dtype scales) {
  std::vector<mx::array> q =
      mx::quantize(mx::astype(weight, mx::float32), group_size, bits);
  q[1] = mx::astype(q[1], scales);
  q[2] = mx::astype(q[2], scales);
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
      if (of == 8)
        strings_[key] = {in.at, n};
      std::vector<int64_t> &list = ints_[key];
      for (uint64_t k = 0; k < n; ++k) {
        if (of == 8)
          in.string();
        else
          list.push_back(int64_t(in.scalar(of)));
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
  const std::vector<int64_t> v = longs(key);
  return std::vector<int>(v.begin(), v.end());
}
std::vector<int64_t> MlxGguf::longs(const std::string &key) const {
  const auto it = ints_.find(key);
  return it == ints_.end() ? std::vector<int64_t>{} : it->second;
}
std::vector<std::string> MlxGguf::strings(const std::string &key) const {
  std::vector<std::string> out;
  if (const auto it = strings_.find(key); it != strings_.end()) {
    Cursor in{fd_, size_, it->second.first};
    for (uint64_t k = 0; k < it->second.second; ++k)
      out.push_back(in.string());
  }
  return out;
}
const MlxGguf::Tensor &MlxGguf::at(const std::string &name) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end())
    throw std::runtime_error("missing GGUF tensor " + name);
  return it->second;
}
std::vector<std::string> MlxGguf::names() const {
  std::vector<std::string> out;
  for (const auto &kv : tensors_)
    out.push_back(kv.first);
  return out;
}
std::vector<int> MlxGguf::shape(const std::string &name) const {
  return at(name).shape;
}

size_t MlxGguf::check(const Tensor &t) const {
  size_t bytes = row_bytes(t.type, t.shape.back());
  for (size_t d = 0; d + 1 < t.shape.size(); ++d)
    bytes *= size_t(t.shape[d]);
  if (t.offset > size_ || bytes > size_ - t.offset)
    throw std::runtime_error("GGUF tensor lies outside the file");
  return bytes;
}

void MlxGguf::read_at(uint64_t offset, void *dst, size_t bytes) const {
  for (size_t done = 0; done < bytes;) {
    const ssize_t n = ::pread(fd_, static_cast<uint8_t *>(dst) + done,
                              bytes - done, off_t(offset + done));
    if (n > 0)
      done += size_t(n);
    else if (n == 0 || errno != EINTR)
      throw std::runtime_error("GGUF tensor read failed");
  }
}

std::vector<uint8_t> MlxGguf::read(const Tensor &t) const {
  std::vector<uint8_t> out(check(t));
  read_at(t.offset, out.data(), out.size());
  return out;
}

void MlxGguf::skip_file_cache() const {
#if defined(__APPLE__)
  ::fcntl(fd_, F_NOCACHE, 1);
#endif
}

mx::array MlxGguf::blocks(const std::string &name) const {
  const Tensor &t = at(name);
  const size_t bytes = check(t);
  mx::Shape shape(t.shape.begin(), t.shape.end());
  shape.back() = mx::ShapeElem(row_bytes(t.type, t.shape.back()));
  mx::array out(mx::allocator::malloc(bytes), shape, mx::uint8);
  constexpr size_t kPart = 8u << 20;
  parallel_for((bytes + kPart - 1) / kPart, 8, [&](size_t i) {
    read_at(t.offset + i * kPart, out.data<uint8_t>() + i * kPart,
            std::min(kPart, bytes - i * kPart));
  });
  return out;
}

void MlxGguf::read_part(const std::string &name, size_t offset, size_t bytes,
                        void *dst) const {
  const Tensor &t = at(name);
  if (offset + bytes > check(t))
    throw std::runtime_error("read outside " + name);
  read_at(t.offset + offset, dst, bytes);
}

void MlxGguf::read_rows(const std::string &name, const std::vector<int64_t> &rows,
                        float *dst) const {
  static constexpr float kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                        1,    13,   25,  38,  53,  69,  89,  113};
  const Tensor &t = at(name);
  if (t.type != kIQ4NL || t.shape.size() != 2)
    throw std::runtime_error("expected an IQ4_NL matrix: " + name);
  check(t);
  const size_t columns = size_t(t.shape[1]), bytes = row_bytes(t.type, t.shape[1]);
  parallel_for(rows.size(), 16, [&](size_t i) {
    if (rows[i] < 0 || rows[i] >= t.shape[0])
      throw std::runtime_error("row outside " + name);
    std::vector<uint8_t> raw(bytes);
    read_at(t.offset + uint64_t(rows[i]) * bytes, raw.data(), bytes);
    float *out = dst + i * columns;
    for (size_t b = 0; b < columns / 32; ++b) {
      const uint8_t *q = raw.data() + b * 18;
      const float d = half(q);
      for (size_t k = 0; k < 16; ++k) {
        out[b * 32 + k] = d * kValues[q[2 + k] & 15];
        out[b * 32 + 16 + k] = d * kValues[q[2 + k] >> 4];
      }
    }
  });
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

MlxQuantizedWeight MlxGguf::matrix(const std::string &name,
                                   mx::Dtype scales_type) const {
  const Tensor &t = at(name);
  if (t.shape.size() != 2 && t.shape.size() != 3)
    throw std::runtime_error("expected a matrix: " + name);
  if (t.type == kF32 || t.type == kF16 || t.type == kBF16)
    return quantize_matrix(vector(name), 32, 4);
  const std::vector<uint8_t> raw = read(t);
  const int cols = t.shape.back(), rows = t.shape[0] * (t.shape.size() == 3 ? t.shape[1] : 1);
  const size_t values_per_block = block_of(t.type).values;
  const size_t blocks = size_t(rows) * size_t(cols) / values_per_block;

  if (t.type == kQ4K || t.type == kQ5K || t.type == kQ8) {
    const int bits = t.type == kQ4K ? 4 : t.type == kQ5K ? 5 : 8;
    const size_t groups = values_per_block / 32, code_bytes = 4 * size_t(bits);
    const mx::Shape group_shape{rows, cols / 32};
    const auto fresh = [](mx::Shape shape, mx::Dtype type) {
      size_t n = mx::size_of(type);
      for (const auto d : shape)
        n *= size_t(d);
      return mx::array(mx::allocator::malloc(n), std::move(shape), type);
    };
    mx::array w = fresh(mx::Shape{rows, cols / 32 * bits}, mx::uint32);
    mx::array s = fresh(group_shape, mx::float32), o = fresh(group_shape, mx::float32);
    uint8_t *codes = reinterpret_cast<uint8_t *>(w.data<uint32_t>());
    float *scales = s.data<float>(), *biases = o.data<float>();
    const size_t each = block_of(t.type).bytes;
    constexpr size_t kAtOnce = 4096;
    parallel_for((blocks + kAtOnce - 1) / kAtOnce, 8, [&](size_t part) {
      const size_t end = std::min(blocks, (part + 1) * kAtOnce);
      for (size_t b = part * kAtOnce; b < end; ++b) {
        const uint8_t *block = raw.data() + b * each;
        uint8_t *out = codes + b * groups * code_bytes;
        if (t.type == kQ8) {
          // Signed codes become unsigned ones with an offset.
          scales[b] = half(block);
          biases[b] = -128.0f * scales[b];
          for (size_t i = 0; i < 32; ++i)
            out[i] = uint8_t(block[2 + i] ^ 0x80);
          continue;
        }
        const float d = half(block), dmin = half(block + 2);
        const uint8_t *p = block + 4, *q = block + (bits == 5 ? 48 : 16);
        const uint8_t *high = block + 16; // Q5_K: the fifth bits
        for (size_t g = 0; g < 8; ++g) {
          // Six bits each for scale and minimum, packed over 12 bytes.
          const int scale = g < 4 ? p[g] & 63
                                  : (p[g + 4] & 15) | ((p[g - 4] & 0xC0) >> 2);
          const int least = g < 4 ? p[g + 4] & 63
                                  : (p[g + 4] >> 4) | ((p[g] & 0xC0) >> 2);
          scales[b * 8 + g] = d * float(scale);
          biases[b * 8 + g] = -dmin * float(least);
          // GGUF keeps values i and i + 32 in one byte, MLX neighbours.
          uint64_t window = 0;
          int held = 0;
          for (size_t k = 0; k < 32; ++k) {
            const uint8_t byte = q[g / 2 * 32 + k];
            uint64_t code = g % 2 ? byte >> 4 : byte & 15;
            if (bits == 5)
              code |= uint64_t((high[k] >> g) & 1) << 4;
            window |= code << held;
            for (held += bits; held >= 8; held -= 8, window >>= 8)
              *out++ = uint8_t(window);
          }
        }
      }
    });
    s = mx::astype(s, scales_type);
    o = mx::astype(o, scales_type);
    mx::eval(w, s, o);
    return MlxQuantizedWeight(w, s, o, rows, cols, 32, bits, "affine");
  }
  if (t.type != kQ6K)
    throw std::runtime_error("no MLX layout for GGUF tensor " + name);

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
      mx::array(values.data(), mx::Shape{rows, cols}, mx::float32), 32, 8, scales_type);
}

} // namespace zeromoe::mlx
