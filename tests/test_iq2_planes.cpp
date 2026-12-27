// The bit-plane copy of IQ2_XXS / IQ2_S weights gives bit-identical dot products to ggml's kernels.
#include "iq2_planes.hpp"

#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
  using namespace zeromoe::iq2planes;
  constexpr int kWidth = 2560, kRows = 2048;
  ggml_cpu_init();  // fills the half-float table the kernels read
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failed = 0;
  for (const ggml_type type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S}) {
    if (!supported(type)) {
      std::printf("%s: this CPU has no AVX-512 VNNI, skipped\n", ggml_type_name(type));
      continue;
    }
    // Every bit pattern is a valid block, except for the scale: a random 16-bit float may be
    // infinite.
    const size_t raw_row = ggml_row_size(type, kWidth), raw_block = ggml_row_size(type, 256);
    std::vector<uint8_t> raw(raw_row * kRows);
    for (auto &b : raw) b = static_cast<uint8_t>(rng());
    for (size_t at = 0; at < raw.size(); at += raw_block) {
      const ggml_fp16_t d =
          ggml_fp32_to_fp16(1e-3f * (1.0f + std::fabs(normal(rng))) * ((rng() & 1) ? 1.0f : -1.0f));
      std::memcpy(&raw[at], &d, sizeof(d));
    }
    std::vector<Block> planes(static_cast<size_t>(kRows) * kWidth / 256);
    convert(type, raw.data(), planes.data(), static_cast<int64_t>(kRows) * kWidth);
    const auto *traits = ggml_get_type_traits_cpu(type);
    std::vector<uint8_t> q8(ggml_row_size(traits->vec_dot_type, kWidth));
    int different = 0;
    for (int trial = 0; trial < 8; ++trial) {
      std::vector<float> x(kWidth), got(kRows);
      for (auto &v : x) v = trial == 7 ? 0.0f : normal(rng) * ((rng() % 97) == 0 ? 30.0f : 1.0f);
      if (trial == 6) x[300] = -(x[301] = 50.0f);  // the largest magnitude twice, with both signs
      std::fill(q8.begin(), q8.end(),
                uint8_t{0});  // ggml leaves the sums of an all-zero block as they are
      ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float(x.data(), q8.data(), kWidth);
      std::vector<uint8_t> mine(q8.size(), 0xab);
      quantize_q8k(x.data(), mine.data(), kWidth);
      if (mine != q8) {
        std::printf("trial %d: quantized activations differ\n", trial);
        ++failed;
      }
      dot(kWidth, got.data(), planes.data(), q8.data(), kRows);
      for (int r = 0; r < kRows; ++r) {
        float want = 0.0f;
        traits->vec_dot(kWidth, &want, 0, raw.data() + r * raw_row, 0, q8.data(), 0, 1);
        different += std::memcmp(&want, &got[static_cast<size_t>(r)], sizeof(float)) != 0;
      }
    }
    std::printf("%s: %d of %d dot products differ\n", ggml_type_name(type), different, 8 * kRows);
    failed += different != 0;
  }
  std::printf(failed ? "FAILED\n" : "iq2 planes: all checks passed\n");
  return failed;
}
