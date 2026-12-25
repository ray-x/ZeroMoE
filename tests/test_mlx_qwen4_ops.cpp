// Qwen4's fused Metal kernels against the same steps as plain MLX operations.
// On MLX's CPU device both sides are the plain version.
#include "mlx_qwen4_ops.hpp"

#include <cstdio>

using namespace zeromoe::mlx;

namespace {
bool ok = true;

void same(const char *what, const mx::array &a, const mx::array &b, float limit) {
  const mx::array x = mx::astype(a, mx::float32), y = mx::astype(b, mx::float32);
  const float worst = a.shape() == b.shape()
                          ? mx::max(mx::abs(mx::subtract(x, y))).item<float>() /
                                mx::max(mx::abs(y)).item<float>()
                          : 1e9f;
  std::printf("  %-22s largest difference %.1e\n", what, double(worst));
  ok &= worst <= limit; // false for NaN
}

mx::array random(mx::Shape shape, mx::Dtype type = mx::float32) {
  mx::array a = mx::astype(mx::random::normal(shape), type);
  a.eval();
  return a;
}
} // namespace

int main() {
  const int streams = 4, width = 512, key_heads = 2, heads = 4, state = 64, topk = 8;
  Qwen4Ops kernel{streams, width, key_heads, state, topk, 1e-6f}, plain = kernel;
  plain.plain = true;
  const int c = (2 * key_heads + heads) * state;
  for (const int n : {1, 2, 5}) {
    std::printf("%d token(s)\n", n);
    const mx::array h = random({n, streams, width}), weight = random({streams, width});
    same("stream norm", kernel.stream_norm(h, weight), plain.stream_norm(h, weight), 2e-3f);
    const mx::array x = random({n, streams * width}, mx::float16);
    const mx::array gate = random({n, streams * width}, mx::float16);
    same("stream mean", kernel.stream_mean(x, gate), plain.stream_mean(x, gate), 2e-3f);

    const mx::array history = random({3, c}), taps = random({4, c});
    const mx::array mixed = random({n, c + 128}, mx::float16);
    const auto a = kernel.convolve(history, mixed, taps), b = plain.convolve(history, mixed, taps);
    same("convolution", a.first, b.first, 2e-6f);
    same("convolution history", a.second, b.second, 0);

    const Qwen4Ops::Route r = kernel.route(random({n, 257}));
    const mx::array scores = random({n, 257});
    const Qwen4Ops::Route p = kernel.route(scores), q = plain.route(scores);
    const auto by_id = [](const Qwen4Ops::Route &v) {
      return mx::take_along_axis(v.weights, mx::argsort(v.ids, -1), -1);
    };
    same("expert ids", mx::sort(p.ids, -1), mx::sort(q.ids, -1), 0);
    same("expert weights", by_id(p), by_id(q), 2e-6f);
    same("shared gate", p.shared, q.shared, 1e-6f);

    const mx::array low = random({n, 32 + streams}, mx::float16);
    const mx::array out = random({n, width}, mx::float16), routed = random({n * topk, width});
    same("stream add", kernel.add(h, out, low), plain.add(h, out, low), 1e-6f);
    same("stream add, experts", kernel.add_experts(h, routed, r, out, low),
         plain.add_experts(h, routed, r, out, low), 1e-6f);
  }
  std::puts(ok ? "PASS: MLX Qwen4 stages" : "FAIL: MLX Qwen4 stages");
  return ok ? 0 : 1;
}
