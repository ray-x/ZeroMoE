// The gated delta net against its definition in double precision, in one batch
// and split over two calls that hand the state on.
#include "mlx_delta_net.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace zeromoe::mlx;

int main() {
  const int tokens = 7, heads = 6, key_heads = 3, width = 64;
  const auto random = [](mx::Shape shape, float scale) {
    mx::array a = mx::multiply(mx::random::normal(shape), mx::array(scale));
    a.eval();
    return a;
  };
  const mx::array q = random({tokens, key_heads, width}, 0.125f);
  const mx::array k = random({tokens, key_heads, width}, 0.125f);
  const mx::array v = random({tokens, heads, width}, 1.0f);
  const mx::array gate = mx::negative(mx::abs(random({tokens, heads}, 0.5f)));
  const mx::array beta = mx::sigmoid(random({tokens, heads}, 1.0f));
  const mx::array state = random({heads, width, width}, 0.5f);
  mx::eval(gate, beta);

  std::vector<double> s(state.data<float>(), state.data<float>() + state.size());
  std::vector<double> want;
  for (int t = 0; t < tokens; ++t)
    for (int h = 0; h < heads; ++h)
      for (int r = 0; r < width; ++r) {
        const float *qt = q.data<float>() + (t * key_heads + h % key_heads) * width;
        const float *kt = k.data<float>() + (t * key_heads + h % key_heads) * width;
        double *row = s.data() + (h * width + r) * width, sk = 0, y = 0;
        for (int j = 0; j < width; ++j)
          sk += (row[j] *= std::exp(double(gate.data<float>()[t * heads + h]))) * double(kt[j]);
        const double d = (double(v.data<float>()[(t * heads + h) * width + r]) - sk) *
                         double(beta.data<float>()[t * heads + h]);
        for (int j = 0; j < width; ++j)
          y += (row[j] += d * double(kt[j])) * double(qt[j]);
        want.push_back(y / std::sqrt(double(width)));
      }

  const auto part = [](const mx::array &a, int from, int to) {
    mx::Shape lo(a.ndim(), 0), hi = a.shape();
    lo[0] = from;
    hi[0] = to;
    return mx::slice(a, lo, hi);
  };
  const auto flat = [&](const mx::array &a) { return mx::reshape(a, {tokens, -1}); };
  const mx::array qkv = mx::concatenate({flat(q), flat(k), flat(v)}, 1);
  bool ok = true;
  for (const int split : {tokens, 3}) {
    std::vector<mx::array> outs;
    mx::array next = state;
    for (int at = 0; at < tokens; at += split) {
      const int to = std::min(tokens, at + split);
      const auto [out, after] =
          gated_delta_net(part(qkv, at, to), key_heads, part(gate, at, to),
                          part(beta, at, to), next);
      outs.push_back(out);
      next = after;
    }
    const mx::array out = mx::contiguous(mx::concatenate(outs, 0));
    mx::eval(out, next);
    double worst = 0, worst_state = 0;
    for (size_t i = 0; i < want.size(); ++i)
      worst = std::max(worst, std::abs(double(out.data<float>()[i]) - want[i]));
    for (size_t i = 0; i < s.size(); ++i)
      worst_state = std::max(worst_state, std::abs(double(next.data<float>()[i]) - s[i]));
    std::printf("%d at a time: largest error %.1e, state %.1e\n", split, worst, worst_state);
    ok &= worst < 2e-6 && worst_state < 2e-6;
  }
  std::puts(ok ? "PASS: MLX delta net" : "FAIL: MLX delta net");
  return ok ? 0 : 1;
}
