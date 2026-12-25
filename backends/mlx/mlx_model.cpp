#include "mlx_model.hpp"

#include "mlx_inkling2.hpp"
#include "mlx_json.hpp"
#include "mlx_minicpm5.hpp"
#include "mlx_ops.hpp"
#include "mlx_qwen4.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <random>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace zeromoe::mlx {

namespace {

// Left to macOS and other programs when the plan is not given.
constexpr size_t kSystemReserve = 1ull << 30;

// Memory programs can still get without swapping; 0 when unknown.
size_t available_memory(size_t total) {
#ifdef __APPLE__
  int percent = 0;
  size_t size = sizeof percent;
  if (::sysctlbyname("kern.memorystatus_level", &percent, &size, nullptr, 0) ==
          0 &&
      percent > 0 && percent <= 100)
    return total / 100 * size_t(percent);
#endif
  (void)total;
  return 0;
}

} // namespace

MlxMemoryPlan memory_budget(const MlxSessionOptions &options, size_t &available) {
  const auto device = mx::device_info();
  const auto grab = [&](const char *name) -> size_t {
    const auto it = device.find(name);
    return it != device.end() && std::holds_alternative<size_t>(it->second)
               ? std::get<size_t>(it->second)
               : 0;
  };
  MlxMemoryPlan plan;
  plan.device_total = grab("memory_size");
  plan.recommended_working_set = grab("max_recommended_working_set_size");
  if (plan.recommended_working_set == 0)
    plan.recommended_working_set = plan.device_total / 10 * 8;
  plan.budget =
      options.memory_bytes != 0
          ? options.memory_bytes
          : static_cast<size_t>(double(plan.recommended_working_set) *
                                std::min(1.0, double(options.memory_fraction)));
  // Weights that only fit by swapping other programs out run many times
  // slower than reading a few experts per token.
  available = available_memory(plan.device_total);
  if (options.memory_bytes == 0 && available != 0)
    plan.budget = std::min(plan.budget, available > kSystemReserve
                                            ? available - kSystemReserve
                                            : size_t(1));
  return plan;
}

std::unique_ptr<MlxModel> create_mlx_model(const std::string &model_dir,
                                           std::string &error) {
  // MlxQwen4::load rejects every other GGUF architecture by name.
  if (std::string file; MlxQwen4::find(model_dir, file))
    return std::make_unique<MlxQwen4>();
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
    const double e = (double(logits[i]) - double(*best)) / double(options.temperature);
    // A whole vocabulary of tokens below this adds up to less than 1e-11.
    if (e < -40.0)
      continue;
    const double p = std::exp(e);
    choices.push_back({p, static_cast<int>(i)});
    total += p;
  }
  if (options.top_p > 0.0f && options.top_p < 1.0f) {
    // Smallest set of most likely tokens that reaches top_p.
    // A heap orders only the tokens that are kept, usually a few.
    const auto after = [](const Choice &a, const Choice &b) {
      return a.p != b.p ? a.p < b.p : a.id > b.id;
    };
    std::make_heap(choices.begin(), choices.end(), after);
    double kept = 0.0;
    std::vector<Choice> leading;
    while (!choices.empty() && kept < double(options.top_p) * total) {
      std::pop_heap(choices.begin(), choices.end(), after);
      leading.push_back(choices.back());
      choices.pop_back();
      kept += leading.back().p;
    }
    choices = std::move(leading);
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
