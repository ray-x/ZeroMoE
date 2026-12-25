#include "mlx_model.hpp"

#include "mlx_inkling2.hpp"
#include "mlx_json.hpp"
#include "mlx_minicpm5.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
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
                     const MlxSamplingOptions &options) {
  if (logits.empty())
    return 0;
  const auto best = std::max_element(logits.begin(), logits.end());
  if (options.temperature <= 0.0f)
    return static_cast<int>(best - logits.begin());
  // One generator per session: every token must see a new draw.
  if (!rng_)
    rng_.emplace(options.seed);

  struct Choice {
    double p;
    int id;
  };
  std::vector<Choice> choices;
  choices.reserve(logits.size());
  double total = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double p = std::exp((double(logits[i]) - double(*best)) /
                              double(options.temperature));
    if (p > 0.0) {
      choices.push_back({p, static_cast<int>(i)});
      total += p;
    }
  }
  if (options.top_p > 0.0f && options.top_p < 1.0f) {
    // Smallest set of most likely tokens that reaches top_p.
    std::sort(choices.begin(), choices.end(), [](const Choice &a, const Choice &b) {
      return a.p != b.p ? a.p > b.p : a.id < b.id;
    });
    double kept = 0.0;
    size_t keep = 0;
    while (keep < choices.size() && kept < double(options.top_p) * total)
      kept += choices[keep++].p;
    choices.resize(keep);
    total = kept;
  }
  double target = std::uniform_real_distribution<double>(0.0, total)(*rng_);
  for (const Choice &c : choices)
    if ((target -= c.p) < 0.0)
      return c.id;
  return choices.empty() ? static_cast<int>(best - logits.begin())
                         : choices.back().id;
}

} // namespace zeromoe::mlx
