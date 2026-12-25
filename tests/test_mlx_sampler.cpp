// Token sampling of the MLX backend: draws differ per token and follow the
// requested distribution, and top-p keeps exactly the leading tokens.
#include "mlx_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

using namespace zeromoe::mlx;

namespace {
struct Dummy : MlxModel {
  bool load(const std::string &, const MlxSessionOptions &,
            std::string &) override { return true; }
  bool forward(const std::vector<int> &, std::vector<float> &,
               std::string &) override { return true; }
  void reset() override {}
  const MlxTokenizer &tokenizer() const override { return tokenizer_; }
  std::vector<int> prompt_tokens(const std::string &,
                                 const MlxPromptOptions &) const override {
    return {};
  }
  bool is_eos(int) const override { return false; }
  MlxTokenizer tokenizer_;
};
// The same draw with a complete sort.
int sorted_draw(const std::vector<float> &logits, double temperature, double top_p,
                std::mt19937_64 &rng) {
  const double best = *std::max_element(logits.begin(), logits.end());
  std::vector<std::pair<double, int>> all; // (-probability, id)
  double total = 0, kept = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    all.push_back({-std::exp((double(logits[i]) - best) / temperature), int(i)});
    total -= all.back().first;
  }
  std::sort(all.begin(), all.end());
  size_t keep = 0;
  while (keep < all.size() && kept < top_p * total)
    kept -= all[keep++].first;
  double target = std::uniform_real_distribution<double>(0.0, kept)(rng);
  for (size_t i = 0; i < keep; ++i)
    if ((target += all[i].first) < 0.0)
      return all[i].second;
  return all[keep - 1].second;
}
int failures = 0;
void check(bool ok, const char *what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}
} // namespace

int main() {
  // Probabilities 0.1, 0.5, 0.0001.., 0.3, 0.1.
  const std::vector<float> logits = {std::log(0.1f), std::log(0.5f), -1000.0f,
                                     std::log(0.3f), std::log(0.1f)};
  constexpr int kDraws = 20000;
  auto draw = [&](float temperature, float top_p) {
    Dummy model;
    MlxSamplingOptions o;
    o.temperature = temperature;
    o.top_p = top_p;
    o.seed = 7;
    std::vector<double> f(logits.size(), 0.0);
    for (int i = 0; i < kDraws; ++i)
      f[size_t(model.sample(logits, o))] += 1.0 / kDraws;
    return f;
  };
  auto near = [](double a, double b) { return std::fabs(a - b) < 0.02; };
  check(draw(0.0f, 1.0f)[1] > 0.999, "greedy takes the largest logit");
  auto f = draw(1.0f, 1.0f);
  check(near(f[0], 0.1) && near(f[1], 0.5) && f[2] == 0 && near(f[3], 0.3) &&
            near(f[4], 0.1),
        "plain sampling follows the distribution");
  f = draw(1.0f, 0.7f);
  check(near(f[1], 0.625) && near(f[3], 0.375) && f[0] + f[2] + f[4] == 0,
        "top-p keeps the leading tokens, renormalized");
  f = draw(1.0f, 0.1f);
  check(f[1] > 0.999, "top-p always keeps one token");
  // A large vocabulary with ties, peaked and flat.
  for (const float spread : {6.0f, 1.0f}) {
    std::mt19937_64 source(3), rng(11);
    std::normal_distribution<float> normal(0.0f, spread);
    Dummy model;
    MlxSamplingOptions o;
    o.temperature = 0.7f;
    o.top_p = 0.95f;
    o.seed = 11;
    std::vector<float> wide(50000);
    int same = 0;
    for (int i = 0; i < 20; ++i) {
      for (float &x : wide)
        x = std::round(normal(source) * 8) / 8;
      same += model.sample(wide, o) == sorted_draw(wide, double(o.temperature),
                                                   double(o.top_p), rng);
    }
    check(same == 20, "top-p draws equal those of a complete sort");
  }
  if (failures == 0)
    std::puts("PASS: MLX sampler");
  return failures != 0;
}
