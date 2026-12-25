// Token sampling of the MLX backend: draws differ per token and follow the
// requested distribution, and top-p keeps exactly the leading tokens.
#include "mlx_model.hpp"

#include <cmath>
#include <cstdio>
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
  if (failures == 0)
    std::puts("PASS: MLX sampler");
  return failures != 0;
}
