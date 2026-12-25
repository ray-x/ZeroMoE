#include "mlx_model.hpp"

#include "mlx_inkling2.hpp"
#include "mlx_json.hpp"
#include "mlx_minicpm5.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>

namespace zeromoe::mlx {

std::unique_ptr<MlxModel> create_mlx_model(const std::string &model_dir,
                                           std::string &error) {
  std::ifstream in(model_dir + "/config.json", std::ios::binary);
  if (!in) {
    error = "cannot read " + model_dir + "/config.json";
    return nullptr;
  }
  const std::string text((std::istreambuf_iterator<char>(in)), {});
  std::string type;
  try {
    const json::Value root = json::Parser(text).parse();
    const json::Value *v = root.find("model_type");
    if (v && v->type == json::Type::String)
      type = v->string_value;
  } catch (const std::exception &e) {
    error = std::string("config.json: ") + e.what();
    return nullptr;
  }
  if (type == "minicpm5_moe")
    return std::make_unique<MlxMiniCpm5>();
  // MlxConfig::load rejects every other type by name.
  return std::make_unique<MlxInkling2>();
}

int MlxModel::sample(const std::vector<float> &logits,
                        const MlxSamplingOptions &options) const {
  if (logits.empty())
    return 0;
  if (options.temperature <= 0.0f) {
    int best = 0;
    for (int i = 1; i < static_cast<int>(logits.size()); ++i)
      if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)])
        best = i;
    return best;
  }
  std::mt19937_64 rng(options.seed);
  std::vector<double> probs(logits.size());
  const double inv_t = 1.0 / static_cast<double>(options.temperature);
  double max_logit = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < logits.size(); ++i) {
    probs[i] = static_cast<double>(logits[i]) * inv_t;
    max_logit = std::max(max_logit, probs[i]);
  }
  double total = 0.0;
  for (auto &p : probs) {
    p = std::exp(p - max_logit);
    total += p;
  }
  if (!(total > 0.0))
    return 0;
  for (auto &p : probs)
    p /= total;
  if (options.top_p > 0.0f && options.top_p < 1.0f) {
    std::vector<size_t> order(probs.size());
    for (size_t i = 0; i < order.size(); ++i)
      order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return probs[a] > probs[b]; });
    double cumulative = 0.0;
    size_t keep = order.size();
    for (size_t i = 0; i < order.size(); ++i) {
      cumulative += probs[order[i]];
      if (cumulative >= options.top_p) {
        keep = i + 1;
        break;
      }
    }
    double kept_total = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      kept_total += probs[order[i]];
    }
    std::fill(probs.begin(), probs.end(), 0.0);
    for (size_t i = 0; i < keep; ++i)
      probs[order[i]] = probs[order[i]] / kept_total;
  }
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  const double target = dist(rng);
  double cumulative = 0.0;
  for (size_t i = 0; i < probs.size(); ++i) {
    cumulative += probs[i];
    if (target <= cumulative)
      return static_cast<int>(i);
  }
  return static_cast<int>(probs.size()) - 1;
}

} // namespace zeromoe::mlx
