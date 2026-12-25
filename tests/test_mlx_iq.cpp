// ggml's IQ formats: the decoder against hashes of ggml's own output, and the
// product (Metal on a Mac, host code elsewhere) against the decoder.
// With --bench: time per product at the sizes of one Qwen4-35B token.
#include "mlx_iq.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace zeromoe::mlx;

namespace {

uint32_t state = 12345;
uint32_t next() { return state = state * 1664525u + 1013904223u; }

// Random codes with a sane half-precision scale in every block.
std::vector<uint8_t> blocks(IqType type, size_t count) {
  const size_t size = iq_row_bytes(type, 256);
  std::vector<uint8_t> b(size * count);
  for (auto &e : b)
    e = uint8_t(next() >> 24);
  for (size_t k = 0; k < b.size(); k += size)
    if (type == IqType::IQ1_M) {
      for (int i = 0; i < 4; ++i)
        b[k + 49 + 2 * size_t(i)] = uint8_t((b[k + 49 + 2 * size_t(i)] & 15) |
                                            ((0x2e34 >> (4 * i)) & 15) << 4);
    } else {
      b[k] = 0x34;
      b[k + 1] = 0x2e;
    }
  return b;
}

bool decoder(IqType type, uint64_t expected) {
  state = 12345;
  const std::vector<uint8_t> b = blocks(type, 2);
  std::vector<float> v(512);
  iq_decode_row(type, b.data(), v.data(), 512);
  uint64_t h = 1469598103934665603ull;
  for (float e : v) {
    uint32_t u;
    e = e == 0 ? 0 : e;
    std::memcpy(&u, &e, 4);
    h = (h ^ u) * 1099511628211ull;
  }
  if (h != expected)
    std::printf("type %d: decoder differs from ggml\n", int(type));
  return h == expected;
}

bool product(IqType type, int rows, int columns) {
  const int matrices = 5, tokens = 3;
  const size_t row_bytes = iq_row_bytes(type, columns);
  const std::vector<uint8_t> b =
      blocks(type, size_t(matrices) * size_t(rows) * size_t(columns / 256));
  std::vector<float> x(size_t(tokens) * size_t(columns));
  for (float &e : x)
    e = float(int(next() >> 16) - 32768) / 16384.0f;
  const std::vector<uint32_t> token{0, 2, 1, 1, 2, 0, 2}, which{4, 0, 3, 1, 1, 2, 4};
  const mx::array out = iq_gather_mm(
      type, mx::array(b.begin(), shape_of({matrices, rows, int64_t(row_bytes)}), mx::uint8),
      mx::array(x.begin(), shape_of({tokens, columns}), mx::float32),
      mx::array(token.begin(), shape_of({7}), mx::uint32),
      mx::array(which.begin(), shape_of({7}), mx::uint32));
  mx::eval(out);
  double worst = 0;
  std::vector<float> v(static_cast<size_t>(columns));
  for (size_t p = 0; p < 7; ++p)
    for (int r = 0; r < rows; ++r) {
      iq_decode_row(type, b.data() + (size_t(which[p]) * size_t(rows) + size_t(r)) * row_bytes,
                    v.data(), columns);
      double sum = 0, size = 0;
      for (int i = 0; i < columns; ++i) {
        const double t = double(v[size_t(i)]) * double(x[token[p] * size_t(columns) + size_t(i)]);
        sum += t;
        size += std::abs(t);
      }
      const double got = double(out.data<float>()[p * size_t(rows) + size_t(r)]);
      worst = std::max(worst, std::isfinite(got) ? std::abs(got - sum) / size : 1.0);
    }
  std::printf("type %d, %d x %d: largest error %.1e of the summed magnitudes\n",
              int(type), rows, columns, worst);
  return worst < 2e-6;
}

void bench(IqType type, int rows, int columns, int tokens) {
  const int matrices = 256, pairs = 8 * tokens;
  const std::vector<uint8_t> b =
      blocks(type, size_t(matrices) * size_t(rows) * size_t(columns / 256));
  const mx::array m(b.begin(), shape_of({matrices, rows, int64_t(iq_row_bytes(type, columns))}),
                    mx::uint8);
  const mx::array x = mx::random::normal(shape_of({tokens, columns}));
  std::vector<uint32_t> token, which;
  for (int p = 0; p < pairs; ++p) {
    token.push_back(uint32_t(p / 8));
    which.push_back(next() >> 24);
  }
  const mx::array t(token.begin(), shape_of({pairs}), mx::uint32);
  const mx::array w(which.begin(), shape_of({pairs}), mx::uint32);
  mx::eval(m, x, t, w);
  double best = 1e9;
  for (int round = 0; round < 8; ++round) {
    // A chain, as in a model: every product waits for the one before.
    const auto start = std::chrono::steady_clock::now();
    mx::array carry = x;
    for (int i = 0; i < 40; ++i) {
      const mx::array y = iq_gather_mm(type, m, carry, t, w);
      carry = mx::add(x, mx::multiply(mx::sum(y), mx::array(1e-9f)));
    }
    mx::eval(carry);
    best = std::min(best, std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start).count());
  }
  std::printf("type %d, %d x %d, %d token(s): %.3f ms per product\n", int(type),
              rows, columns, tokens, best / 40);
}

} // namespace

int main(int argc, char **argv) {
  bool ok = decoder(IqType::IQ2_XXS, 0x5abb22a86060e013ull);
  ok &= decoder(IqType::IQ2_XS, 0x2026a51ff6c457b3ull);
  ok &= decoder(IqType::IQ1_S, 0xe040c2843600ad83ull);
  ok &= decoder(IqType::IQ1_M, 0x94ae37157d04fd83ull);
  for (const IqType type : {IqType::IQ2_XXS, IqType::IQ2_XS, IqType::IQ1_S, IqType::IQ1_M}) {
    ok &= product(type, 512, 2048);
    ok &= product(type, 2048, 512);
    ok &= product(type, 64, 256);
  }
  if (argc > 1 && std::string(argv[1]) == "--bench")
    for (const int tokens : {1, 8, 64}) {
      bench(IqType::IQ1_S, 512, 2048, tokens);
      bench(IqType::IQ1_M, 512, 2048, tokens);
      bench(IqType::IQ2_XXS, 512, 2048, tokens);
      bench(IqType::IQ2_XXS, 2048, 512, tokens);
      bench(IqType::IQ2_XS, 2048, 512, tokens);
    }
  std::puts(ok ? "PASS: MLX IQ formats" : "FAIL: MLX IQ formats");
  return ok ? 0 : 1;
}
