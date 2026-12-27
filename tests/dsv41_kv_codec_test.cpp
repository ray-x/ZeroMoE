// Host test of models/deepseek/dsv41_kv_codec.hpp.
//   g++ -O2 -std=c++20 -Imodels/deepseek tests/dsv41_kv_codec_test.cpp -o /tmp/kvc && /tmp/kvc
#include "dsv41_kv_codec.hpp"

#undef NDEBUG  // Release builds must keep the checks
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using namespace zeromoe::dsv41;

static std::vector<float> run(const std::vector<float> &x, KvFormat f) {
  std::vector<float> y(x.size(), -1.0f);
  kv_roundtrip_row(x.data(), y.data(), (int)x.size(), f);
  return y;
}

int main() {
  // exact E4M3 values survive; saturation and subnormals
  assert(kv_e4m3(448.0f) == 448.0f && kv_e4m3(1000.0f) == 448.0f && kv_e4m3(-1.125f) == -1.125f);
  assert(kv_e4m3(1.0f / 512.0f) == 1.0f / 512.0f && kv_e4m3(1.06f) == 1.0f);
  assert(!kv_format_supports(KvFormat::Turbo4, 448 + 1) &&
         kv_format_supports(KvFormat::Turbo4, 512));

  std::mt19937 rng(7);
  std::normal_distribution<float> n(0.0f, 1.0f);
  const int d = 512, trials = 400;
  const struct {
    KvFormat f;
    const char *name;
    double max_rel;
  } cases[] = {{KvFormat::Fp8, "f8_e4m3", 0.035},        {KvFormat::Turbo4, "turboquant4", 0.10},
               {KvFormat::Turbo5, "turboquant5", 0.055}, {KvFormat::Turbo6, "turboquant6", 0.03},
               {KvFormat::IQ4_NL, "iq4_nl", 0.12},       {KvFormat::Fp4E4m3, "fp4_e4m3", 0.12},
               {KvFormat::MxFp4, "mxfp4", 0.15}};
  for (const auto &c : cases) {
    for (float scale : {1e-3f, 1.0f, 300.0f}) {
      if (c.f == KvFormat::Fp4E4m3 && scale < 1.0f)
        continue;  // E4M3 scales stop at 1/512; the keys are RMS-normed
      double err = 0, ref = 0;
      for (int t = 0; t < trials; ++t) {
        std::vector<float> x(d);
        for (auto &v : x) v = n(rng) * scale;
        const auto y = run(x, c.f);
        for (int i = 0; i < d; ++i) {
          err += (double)(y[i] - x[i]) * (y[i] - x[i]);
          ref += (double)x[i] * x[i];
        }
      }
      const double rel = std::sqrt(err / ref);
      std::printf("%-12s scale %-7g relative RMS %.4f\n", c.name, scale, rel);
      assert(rel < c.max_rel);
    }
    // zero row stays zero; one outlier dimension must not wipe the row (TurboQuant's rotation
    // spreads it)
    std::vector<float> z(d, 0.0f);
    for (float v : run(z, c.f)) assert(v == 0.0f);
    std::vector<float> spike(d, 0.01f);
    spike[3] = 50.0f;
    const auto y = run(spike, c.f);
    assert(std::fabs(y[3] - 50.0f) < 5.0f);
    assert(kv_format_from_name(c.name) == (int)c.f);
  }
  // DeepSeek's rules by hand: scale 8/6 -> E4M3 1.375, codes 6 and 1.5 (tie 0.727 -> 0.5); MXFP4
  // scale 2
  std::vector<float> h(32, 0.0f);
  h[0] = 8.0f;
  h[1] = -2.0f;
  h[2] = 1.0f;
  const auto a = run(h, KvFormat::Fp4E4m3), b = run(h, KvFormat::MxFp4);
  assert(a[0] == 8.25f && a[1] == -2.0625f && a[2] == 0.6875f);
  assert(b[0] == 8.0f && b[1] == -2.0f && b[2] == 1.0f);
  assert(kv_format_from_name("native") == 0 && kv_format_from_name("nl") == -1);
  std::puts("dsv41 kv codec: PASS");
}
