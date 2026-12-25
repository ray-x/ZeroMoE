// ggml's IQ formats: the decoder against hashes of ggml's own output, and the
// product (Metal on a Mac, host code elsewhere) against the decoder.
// With --bench: time per product at the sizes of one Qwen4-35B token.
#include "mlx_iq.hpp"

#include <algorithm>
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

bool product(IqType type, int rows, int columns, bool two) {
  const int matrices = 5, tokens = 3, pairs = 11;
  const size_t row_bytes = iq_row_bytes(type, columns);
  const size_t count = size_t(matrices) * size_t(rows) * size_t(columns / 256);
  const std::vector<uint8_t> a = blocks(type, count), b = blocks(type, count);
  std::vector<float> x(size_t(tokens) * size_t(columns));
  for (float &e : x)
    e = float(int(next() >> 16) - 32768) / 16384.0f;
  // Runs of equal matrices, also across the kernel's groups of 8 pairs.
  const std::vector<uint32_t> token{0, 2, 1, 1, 2, 0, 2, 1, 0, 2, 1};
  const std::vector<uint32_t> which{4, 0, 0, 3, 1, 1, 1, 2, 2, 2, 4};
  const std::vector<uint32_t> place{3, 0, 10, 1, 2, 9, 4, 8, 5, 7, 6};
  const auto stack = [&](const std::vector<uint8_t> &v) {
    return mx::array(v.begin(), shape_of({matrices, rows, int64_t(row_bytes)}), mx::uint8);
  };
  const auto ids = [&](const std::vector<uint32_t> &v) {
    return mx::array(v.begin(), shape_of({pairs}), mx::uint32);
  };
  const mx::array out = iq_products(
      type, stack(a), two ? std::optional<mx::array>(stack(b)) : std::nullopt,
      mx::array(x.begin(), shape_of({tokens, columns}), mx::float32), ids(token),
      ids(which), ids(place));
  mx::eval(out);
  double worst = 0;
  std::vector<float> v(static_cast<size_t>(columns));
  const auto exact = [&](const std::vector<uint8_t> &m, size_t p, int r, double &size) {
    iq_decode_row(type, m.data() + (size_t(which[p]) * size_t(rows) + size_t(r)) * row_bytes,
                  v.data(), columns);
    double sum = 0;
    size = 0;
    for (int i = 0; i < columns; ++i) {
      const double t = double(v[size_t(i)]) * double(x[token[p] * size_t(columns) + size_t(i)]);
      sum += t;
      size += std::abs(t);
    }
    return sum;
  };
  for (size_t p = 0; p < size_t(pairs); ++p)
    for (int r = 0; r < rows; ++r) {
      double size = 0, other = 0;
      double want = exact(a, p, r, size);
      if (two) {
        const double up = exact(b, p, r, other);
        want = want / (1 + std::exp(-want)) * up;
        size *= 1.1 * other;
      }
      const double got = double(out.data<float>()[place[p] * size_t(rows) + size_t(r)]);
      worst = std::max(worst, std::isfinite(got) ? std::abs(got - want) / size : 1.0);
    }
  std::printf("type %d, %d x %d%s: largest error %.1e of the summed magnitudes\n",
              int(type), rows, columns, two ? ", gated" : "", worst);
  return worst < 2e-6;
}

void bench(IqType type, int rows, int columns, int tokens, bool two) {
  const int matrices = 256, pairs = 8 * tokens;
  const std::vector<uint8_t> b =
      blocks(type, size_t(matrices) * size_t(rows) * size_t(columns / 256));
  const auto stack = [&] {
    mx::array m(b.begin(), shape_of({matrices, rows, int64_t(iq_row_bytes(type, columns))}),
                mx::uint8);
    m.eval();
    return m;
  };
  const mx::array first = stack(), second = stack();
  const mx::array x = mx::astype(mx::random::normal(shape_of({tokens, columns})), mx::float16);
  std::vector<uint32_t> which, order(static_cast<size_t>(pairs)), token;
  for (int p = 0; p < pairs; ++p) {
    which.push_back(next() >> 24);
    order[size_t(p)] = uint32_t(p);
  }
  if (tokens > 1)
    std::sort(which.begin(), which.end());
  for (int p = 0; p < pairs; ++p)
    token.push_back(next() % uint32_t(tokens));
  const mx::array t(token.begin(), shape_of({pairs}), mx::uint32);
  const mx::array w(which.begin(), shape_of({pairs}), mx::uint32);
  const mx::array o(order.begin(), shape_of({pairs}), mx::uint32);
  mx::eval(x, t, w, o);
  double best = 1e9;
  const int chain = tokens > 64 ? 10 : 40;
  for (int round = 0; round < 6; ++round) {
    // A chain, as in a model: every product waits for the one before.
    const auto start = std::chrono::steady_clock::now();
    mx::array carry = x;
    for (int i = 0; i < chain; ++i) {
      const mx::array y = iq_products(type, first,
                                      two ? std::optional<mx::array>(second) : std::nullopt,
                                      carry, t, w, o);
      carry = mx::astype(mx::add(x, mx::multiply(mx::sum(y), mx::array(1e-12f))), mx::float16);
    }
    mx::eval(carry);
    best = std::min(best, std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start).count());
  }
  std::printf("type %d, %d x %d%s, %d token(s): %.3f ms\n", int(type), rows, columns,
              two ? ", gated" : "", tokens, best / chain);
}

} // namespace

int main(int argc, char **argv) {
  bool ok = decoder(IqType::IQ2_XXS, 0x5abb22a86060e013ull);
  ok &= decoder(IqType::IQ2_XS, 0x2026a51ff6c457b3ull);
  ok &= decoder(IqType::IQ1_S, 0xe040c2843600ad83ull);
  ok &= decoder(IqType::IQ1_M, 0x94ae37157d04fd83ull);
  ok &= decoder(IqType::IQ2_S, 0x6d95e251c01f7663ull);
  ok &= decoder(IqType::IQ3_XXS, 0x229aabf3163016c3ull);
  for (const IqType type : {IqType::IQ2_XXS, IqType::IQ2_XS, IqType::IQ2_S, IqType::IQ3_XXS,
                            IqType::IQ1_S, IqType::IQ1_M}) {
    ok &= product(type, 512, 2048, true);
    ok &= product(type, 2048, 512, false);
    ok &= product(type, 64, 256, false);
  }
  if (argc > 1 && std::string(argv[1]) == "--bench")
    for (const int tokens : {1, 32, 256}) {
      bench(IqType::IQ1_S, 512, 2048, tokens, true);
      bench(IqType::IQ1_M, 512, 2048, tokens, true);
      bench(IqType::IQ2_XXS, 512, 2048, tokens, true);
      bench(IqType::IQ2_XXS, 2048, 512, tokens, false);
      bench(IqType::IQ2_XS, 2048, 512, tokens, false);
      bench(IqType::IQ2_S, 512, 2048, tokens, true);
      bench(IqType::IQ2_S, 2048, 512, tokens, false);
      bench(IqType::IQ3_XXS, 2048, 512, tokens, false);
    }
  std::puts(ok ? "PASS: MLX IQ formats" : "FAIL: MLX IQ formats");
  return ok ? 0 : 1;
}
