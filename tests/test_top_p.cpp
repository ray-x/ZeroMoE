// The fast top-p cut (core/top_p.hpp) against a full sort of the vocabulary. Prints the time per
// call for a 248K vocabulary.

#include "top_p.hpp"

#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  if (ok) return;
  std::printf("FAIL: %s\n", what);
  ++failures;
}

// Reference: std::exp, then all ids sorted.
void reference(const std::vector<float> &logits, float temperature, float top_p,
               std::vector<float> &probs, std::vector<int> &support) {
  const float top = *std::max_element(logits.begin(), logits.end());
  probs.resize(logits.size());
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); ++i)
    sum += probs[i] = std::exp((logits[i] - top) / temperature);
  for (float &p : probs) p = float(p / sum);
  std::vector<int> ids(logits.size());
  std::iota(ids.begin(), ids.end(), 0);
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    return probs[size_t(a)] != probs[size_t(b)] ? probs[size_t(a)] > probs[size_t(b)] : a < b;
  });
  double cumulative = 0.0;
  size_t keep = ids.size();
  for (size_t i = 0; i < ids.size(); ++i)
    if ((cumulative += probs[size_t(ids[i])]) >= top_p) {
      keep = i + 1;
      break;
    }
  for (size_t i = keep; i < ids.size(); ++i) probs[size_t(ids[i])] = 0.0f;
  ids.resize(keep);
  double kept = 0.0;
  for (int id : ids) kept += probs[size_t(id)];
  for (int id : ids) probs[size_t(id)] = float(probs[size_t(id)] / kept);
  support = ids;
}

}  // namespace

int main() {
  float worst = 0.0f;
  for (float x = 0.0f; x > -86.0f; x -= 0.00137f)
    worst = std::max(worst, std::fabs(zeromoe::sampling::exp_nonpositive(x) / std::exp(x) - 1.0f));
  std::printf("exp: largest relative error %.2e\n", worst);
  check(worst < 5e-7f, "exp accuracy");
  check(zeromoe::sampling::exp_nonpositive(-200.0f) == 0.0f &&
            zeromoe::sampling::exp_nonpositive(0.0f) == 1.0f,
        "exp end points");
  check(std::isnan(zeromoe::sampling::exp_nonpositive(std::nanf(""))), "exp keeps NaN");

  std::mt19937 rng(7);
  std::vector<float> probs, want;
  std::vector<int> support, want_support;
  int cases = 0;
  for (const size_t V : {1ul, 5ul, 1000ul, 248320ul})
    for (const float spread :
         {0.0f, 0.5f, 3.0f, 8.0f})  // 0: all tokens equally likely, 8: a few dominate
      for (const float temperature : {0.3f, 0.7f, 1.5f})
        for (const float top_p : {0.1f, 0.9f, 0.95f, 0.999f}) {
          std::normal_distribution<float> noise(0.0f, spread);
          std::vector<float> logits(V);
          for (float &l : logits) l = noise(rng);
          zeromoe::sampling::top_p_probabilities(logits, temperature, top_p, probs, support);
          reference(logits, temperature, top_p, want, want_support);
          // Rounding of the running sum may move the end of the set by a few of its least likely
          // tokens.
          const size_t common = std::min(support.size(), want_support.size());
          const double slack = 2.0 + 0.01 * double(want_support.size());
          check(std::fabs(double(support.size()) - double(want_support.size())) <= slack,
                "size of the set");
          size_t moved = 0;
          double mass = 0.0, distance = 0.0;
          for (size_t i = 0; i < common; ++i)
            moved +=
                support[i] != want_support[i] &&
                std::fabs(logits[size_t(support[i])] - logits[size_t(want_support[i])]) > 1e-5f;
          for (size_t i = 0; i < V; ++i)
            mass += probs[i], distance += std::fabs(probs[i] - want[i]);
          check(moved == 0, "order of the set");
          check(std::fabs(mass - 1.0) < 1e-3 && distance < 0.02, "probabilities");
          size_t nonzero = 0;
          for (float p : probs) nonzero += p > 0.0f;
          check(nonzero <= support.size(), "zero outside the set");
          ++cases;
        }
  std::vector<float> bad(1000, 0.0f);
  bad[3] = std::nanf("");
  zeromoe::sampling::top_p_probabilities(bad, 0.7f, 0.9f, probs, support);
  check(support.empty(), "NaN logits give no set");

  std::normal_distribution<float> noise(0.0f, 2.5f);
  std::vector<float> logits(248320);
  for (float &l : logits) l = noise(rng);
  for (int i = 0; i < 12; ++i) logits[size_t(i) * 20011] = 22.0f - float(i);
  const auto start = std::chrono::steady_clock::now();
  constexpr int kRuns = 200;
  for (int i = 0; i < kRuns; ++i)
    zeromoe::sampling::top_p_probabilities(logits, 0.7f, 0.9f, probs, support);
  const auto middle = std::chrono::steady_clock::now();
  reference(logits, 0.7f, 0.9f, want, want_support);
  const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
  std::printf("%d cases; 248320 tokens: %.3f ms per call, %zu tokens kept; full sort %.1f ms\n",
              cases, ms(middle - start) / kRuns, support.size(),
              ms(std::chrono::steady_clock::now() - middle));
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
