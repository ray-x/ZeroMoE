// The pool of CPU expert copies: order, byte limit, refused memory, and copies that equal a direct
// conversion.
#include "cpu_expert_copies.hpp"

#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <random>

using zeromoe::CpuExpertCopies;

static int failed = 0;
static void check(bool ok, const char *what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failed;
  }
}

int main() {
  ggml_cpu_init();
  if (!zeromoe::iq2planes::supported(GGML_TYPE_IQ2_S)) {
    std::puts("cpu expert copies: no AVX-512 VNNI, skipped");
    return 0;
  }
  constexpr int kExperts = 200;
  constexpr int64_t kWeights = 2560;
  const size_t stride = ggml_row_size(GGML_TYPE_IQ2_S, kWeights),
               one = CpuExpertCopies::expert_bytes(kWeights);
  std::mt19937 rng(3);
  std::vector<uint8_t> gate(stride * kExperts), up(stride * kExperts);
  for (auto *m : {&gate, &up}) {
    for (auto &b : *m) b = static_cast<uint8_t>(rng());
    for (size_t at = 0; at < m->size(); at += ggml_row_size(GGML_TYPE_IQ2_S, 256)) {
      const ggml_fp16_t d = ggml_fp32_to_fp16(0.01f);
      std::memcpy(m->data() + at, &d, sizeof(d));
    }
  }
  const CpuExpertCopies::Layer layer{GGML_TYPE_IQ2_S, gate.data(), up.data(),
                                     stride,          stride,      kWeights};
  std::vector<std::pair<int, int>> order;
  for (int e = kExperts - 1; e >= 0; --e) order.emplace_back(1, e);
  order.emplace_back(0, 5);  // a layer without copies
  std::atomic<size_t> held{0};
  const auto run = [&](size_t max_bytes, size_t ram, auto &&look) {
    {
      CpuExpertCopies copies({{}, layer}, kExperts,
                             {[&](size_t b) {
                                if (held + b > ram) return false;
                                held += b;
                                return true;
                              },
                              [&](size_t b) { held -= b; }});
      copies.fill(order, max_bytes, 3);
      while (copies.filling()) std::this_thread::yield();
      look(copies);
    }
    check(held == 0, "all memory is given back");
  };
  run(SIZE_MAX, SIZE_MAX, [&](CpuExpertCopies &c) {
    check(c.layer(0) == nullptr && c.layer(2) == nullptr, "no table for a layer without copies");
    check(c.count() == kExperts, "every expert is copied");
    std::vector<zeromoe::iq2planes::Block> want(static_cast<size_t>(2 * kWeights / 256));
    int bad = 0;
    for (int e = 0; e < kExperts; ++e) {
      std::memset(want.data(), 0, want.size() * sizeof(want[0]));
      zeromoe::iq2planes::convert(GGML_TYPE_IQ2_S, gate.data() + stride * e, want.data(), kWeights);
      zeromoe::iq2planes::convert(GGML_TYPE_IQ2_S, up.data() + stride * e,
                                  want.data() + kWeights / 256, kWeights);
      std::vector<uint8_t> q8(ggml_row_size(GGML_TYPE_Q8_K, kWeights));
      std::vector<float> x(kWeights);
      for (auto &v : x) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000);
      zeromoe::iq2planes::quantize_q8k(x.data(), q8.data(), kWeights);
      float a[2], b[2];
      zeromoe::iq2planes::dot(kWeights, a, want.data(), q8.data(), 2);
      zeromoe::iq2planes::dot(kWeights, b, c.layer(1)[e], q8.data(), 2);
      bad += std::memcmp(a, b, sizeof(a)) != 0;
    }
    check(bad == 0, "a copy holds its expert");
  });
  run(70 * one, SIZE_MAX, [&](CpuExpertCopies &c) {
    check(c.count() == 70 && c.bytes() == 70 * one, "the byte limit holds");
    check(c.layer(1)[kExperts - 1] && c.layer(1)[kExperts - 70] && !c.layer(1)[kExperts - 71],
          "the first of the order are copied");
  });
  run(SIZE_MAX, 40 * one,
      [&](CpuExpertCopies &c) { check(c.count() == 32, "it stops when the RAM guard refuses"); });
  run(SIZE_MAX, 0,
      [&](CpuExpertCopies &c) { check(c.count() == 0 && !c.layer(1)[0], "no memory, no copies"); });
  std::puts(failed ? "cpu expert copies: FAILED" : "cpu expert copies: all checks passed");
  return failed;
}
