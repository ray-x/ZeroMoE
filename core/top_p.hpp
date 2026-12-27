#pragma once

// softmax(logits / T) cut to the smallest set of tokens that holds top_p of the mass, for
// vocabularies of 100K+ entries.
//
// Draft decoding needs this for every row of a verify window, so it must not cost milliseconds: one
// vectorised pass over the logits computes the exponentials, and only the few tokens that can
// belong to the set are sorted. Same set and order rule as sorting the whole vocabulary;
// tests/test_top_p.cpp compares the two. No engine headers: portable C++, vectorised through `omp
// simd`.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace zeromoe::sampling {

// exp(x) for x <= 0, within 2 ulp; below -87 the result is 0. NaN stays NaN. Branch-free, so a loop
// over it vectorises.
inline float exp_nonpositive(float x) {
  const float y = x < -87.0f ? -87.0f : x;
  const float shifted =
      y * 1.44269504f + 12582912.0f;  // rounds to the nearest integer in the low mantissa bits
  const float n = shifted - 12582912.0f;
  const float r = (y - n * 0.693359375f) + n * 2.12194440e-4f;
  float p = 1.0f / 5040.0f;
  p = p * r + 1.0f / 720.0f;
  p = p * r + 1.0f / 120.0f;
  p = p * r + 1.0f / 24.0f;
  p = p * r + 1.0f / 6.0f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const int32_t bits = std::bit_cast<int32_t>(shifted) - std::bit_cast<int32_t>(12582912.0f) + 127;
  const float scaled =
      p * std::bit_cast<float>(static_cast<int32_t>(static_cast<uint32_t>(bits) << 23));
  // A mask and not `x < -87 ? 0 : scaled`: GCC does not vectorise that choice, and the loop is then
  // 6x slower.
  const int32_t keep = -static_cast<int32_t>(!(x < -87.0f));
  return std::bit_cast<float>(std::bit_cast<int32_t>(scaled) & keep);
}

inline float largest(std::span<const float> x) {
  float top = -std::numeric_limits<float>::infinity();
#pragma omp simd reduction(max : top)
  for (size_t i = 0; i < x.size(); ++i) top = x[i] > top ? x[i] : top;
  return top;
}

// Calls block(first index, values, count, largest value) for exp((logits - top) / temperature), 256
// values at a time, and returns the sum of all of them.
template <typename Block>
double for_each_exp_block(std::span<const float> logits, float top, float temperature,
                          Block &&block) {
  constexpr size_t kBlock = 256;
  const float inv_temp = 1.0f / std::max(temperature, 1e-4f);
  alignas(64) float v[kBlock];
  double total = 0.0;
  for (size_t lo = 0; lo < logits.size(); lo += kBlock) {
    const size_t n = std::min(kBlock, logits.size() - lo);
    const float *x = logits.data() + lo;
    float sum = 0.0f, high = 0.0f;
#pragma omp simd reduction(+ : sum) reduction(max : high)
    for (size_t i = 0; i < n; ++i) {
      v[i] = exp_nonpositive((x[i] - top) * inv_temp);
      sum += v[i];
      high = v[i] > high ? v[i] : high;
    }
    total += sum;
    block(lo, v, n, high);
  }
  return total;
}

// probs = softmax(logits / temperature); temperature > 0. NaN logits give NaN probabilities.
inline void softmax(std::span<const float> logits, float temperature, std::vector<float> &probs) {
  probs.resize(logits.size());
  const double sum = for_each_exp_block(
      logits, largest(logits), temperature,
      [&](size_t lo, const float *v, size_t n, float) { std::copy(v, v + n, probs.begin() + lo); });
  const float scale = static_cast<float>(1.0 / sum);
#pragma omp simd
  for (size_t i = 0; i < probs.size(); ++i) probs[i] *= scale;
}

// Replaces probs by the top-p cut of softmax(logits / temperature), renormalised; `support` gets
// the kept ids, most likely first (ties: lower id). 0 < top_p < 1. Leaves `support` empty when the
// logits are not finite: probs then holds the uncut softmax.
inline void top_p_probabilities(std::span<const float> logits, float temperature, float top_p,
                                std::vector<float> &probs, std::vector<int> &support) {
  thread_local std::vector<std::pair<float, int>>
      kept;  // (probability relative to the most likely token, id)
  support.clear();
  const float top = largest(logits);
  // Everything in the set is at least as likely as anything left out, so once the tokens above a
  // cut hold top_p of the mass the set lies among them.
  double sum = 0.0;
  for (const float cut : {1e-4f, 1e-8f, 0.0f}) {
    double mass = 0.0;
    kept.clear();
    sum = for_each_exp_block(logits, top, temperature,
                             [&](size_t lo, const float *v, size_t n, float high) {
                               if (high < cut) return;
                               for (size_t i = 0; i < n; ++i)
                                 if (v[i] >= cut)
                                   kept.emplace_back(v[i], static_cast<int>(lo + i)), mass += v[i];
                             });
    if (!std::isfinite(sum) || sum <= 0.0) return softmax(logits, temperature, probs);
    if (mass >= top_p * sum) break;
  }
  std::sort(kept.begin(), kept.end(), [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  double cumulative = 0.0;
  size_t keep = 0;
  while (keep < kept.size() && cumulative < top_p * sum) cumulative += kept[keep++].first;
  probs.assign(logits.size(), 0.0f);
  for (size_t i = 0; i < keep; ++i) {
    probs[size_t(kept[i].second)] = static_cast<float>(kept[i].first / cumulative);
    support.push_back(kept[i].second);
  }
}

}  // namespace zeromoe::sampling
