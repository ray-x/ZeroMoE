// zeromoe_mlx: macOS MLX backend entry point.
//
// Supported families: Inkling 2 Mini / Inkling 2 Loop (model_type
// "inkling2_loop"), MiniCPM5 MoE ("minicpm5_moe") and Qwen4 (a GGUF file,
// "qwen4exp"). The last two keep every expert resident when the memory plan
// allows it and read the others on demand.
// For Inkling 2 the backend keeps dense weights resident in
// unified memory and pages routed experts from the safetensors shards with an
// LFRU (recency + frequency) cache, so the device's single memory pool is
// treated as the old "VRAM+DDR" tier and the remainder of the expert tables
// lives on NVMe.
#include "mlx_inkling2.hpp"
#include "mlx_minicpm5.hpp"
#include "mlx_model.hpp"
#include "mlx_ops.hpp"
#include "mlx_qwen4.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

struct Args {
  std::string model;
  std::string prompt = "Hello, my name is";
  int context = 2048;
  int predict = 64;
  int prefill_chunk = 0; // 0: the family's default
  int threads = 0;
  float temperature = 0.0f;
  float top_p = 1.0f;
  float memory_fraction = 0.92f;
  float reasoning_effort = 0.9f;
  size_t expert_cache_bytes = 0;
  int preload_experts_per_layer = 0;
  std::string expert_store;
  std::string prompt_file;
  std::string usage_file;
  std::string dump_usage;
  double usage_preload_fraction = 0.0;
  int pinned_experts = 1024;
  int pin_topk_per_layer = 0;
  std::string pin_strategy = "per_layer_topk";
  int pin_global_floor_per_layer = 1;
  int pin_threshold = 8;
  bool expert_repin = false;
  int expert_repin_swaps = 4;
  int expert_repin_min_hits = 2;
  bool expert_prefetch = true;
  int expert_prefetch_window = 4;
  int flash_prefill_min_tokens = 128;
  std::optional<uint64_t> evict_freq_bonus;
  bool lookahead = true;
  uint64_t seed = 0;
  bool chat = false;
  bool verbose = false;
  bool no_warmup = false;
  std::string dump_logits;
  std::string system;
  bool thinking = true;
  std::string prompt_ids;
  std::string force_ids;
  std::string trace_dir;
  double memory_gib = 0.0;
  std::string draft;
  std::string accelerator = "auto";
};

void usage(const char *argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <mlx-model-dir> [options]\n"
      << "  --prompt TEXT          Prompt (default: Hello, my name is)\n"
      << "  --prompt-file PATH     Run each non-empty line as a prompt\n"
      << "  --chat                 Wrap the prompt in the model's text chat template\n"
      << "  --system TEXT          System message for --chat (MiniCPM5)\n"
      << "  --no-think             Chat without the thinking block (MiniCPM5)\n"
      << "  --reasoning-effort F   Chat thinking effort in [0,0.99] (default 0.9)\n"
      << "  --ctx-size N           KV/context capacity (default 2048)\n"
      << "  --predict N            Maximum generated tokens (default 64)\n"
      << "  --prefill-chunk N      Tokens per prefill forward (default 256, Qwen4 128)\n"
      << "  --temp F               Sampling temperature (0 = greedy)\n"
      << "  --top-p F              Nucleus sampling threshold\n"
      << "  --seed N               Sampling seed\n"
      << "  --expert-cache-gib F   Expert cache size in GiB (0 = auto)\n"
      << "  --preload-experts N    Preload the first N experts of every layer\n"
      << "  --expert-store PATH    Compact expert store directory (manifest.json + experts.bin)\n"
      << "  --usage-file PATH      Preload top experts from a 'layer expert count' file\n"
      << "  --pinned-experts N     Startup pinned hot-set budget (default 1024, 0=off)\n"
      << "  --pin-topk-per-layer N Per-layer pins; 0 = auto from the pinned budget\n"
      << "  --pin-strategy S       per_layer_topk (default) or global_topn\n"
      << "  --pin-global-floor-per-layer N  Global-strategy per-layer floor (default 1)\n"
      << "  --pin-vram-lru-fraction F       Tier-2 unpinned prewarm fraction (default 0)\n"
      << "  --pin-threshold N      Pin a cache entry after N hits (default 8, 0=off)\n"
      << "  --expert-repin         Swap hot dynamic entries into cold pins per pass\n"
      << "  --expert-repin-swaps N / --expert-repin-min-hits N\n"
      << "  --expert-prefetch-window N  Visits to prefetch ahead (default 4)\n"
      << "  --no-expert-prefetch   Disable background expert I/O prefetch\n"
      << "  --flash-prefill-min-tokens N  Flash prefill threshold (default 128)\n"
      << "  --dump-usage PATH      Write the per-(layer,expert) route histogram\n"
      << "  --evict-freq-bonus N   LFRU hit bonus in access-clock ticks (default 64; MiniCPM5 4)\n"
      << "  --memory-fraction F    Fraction of the MLX recommended working set\n"
      << "  --memory-gib F         Total memory plan; experts that do not fit are read on demand\n"
      << "                         (default: what is available now, less 1 GiB; Qwen4 on 16 GiB: at most 10)\n"
      << "  --accelerator MODE     auto|gpu|ane (ANE is scaffolded, not enabled)\n"
      << "  --dump-logits PATH     Write the final prefill top-k logits\n"
      << "  --prompt-ids PATH      Token ids to run instead of a text prompt\n"
      << "  --force-ids PATH       Decode these token ids instead of sampling\n"
      << "  --draft PATH           DSpark draft: .gguf file or safetensors directory (MiniCPM5)\n"
      << "  --draft mtp            guess ahead with the model's own block (Qwen4)\n"
      << "  --no-lookahead         Do not start the next greedy token early (MiniCPM5)\n"
      << "  --trace-dir PATH       Write boundary tensors per forward (MiniCPM5)\n"
      << "  --verbose              Log memory plan and cache statistics\n";
}

bool parse(int argc, char **argv, Args &out) {
  auto value = [&](int &i) -> std::string {
    if (i + 1 >= argc)
      return {};
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--help" || flag == "-h") {
      usage(argv[0]);
      std::exit(0);
    }
    if (flag == "--model")
      out.model = value(i);
    else if (flag == "--prompt")
      out.prompt = value(i);
    else if (flag == "--ctx-size" || flag == "-c")
      out.context = std::stoi(value(i));
    else if (flag == "--predict" || flag == "-n")
      out.predict = std::stoi(value(i));
    else if (flag == "--prefill-chunk")
      out.prefill_chunk = std::stoi(value(i));
    else if (flag == "--threads" || flag == "-t")
      out.threads = std::stoi(value(i));
    else if (flag == "--temp")
      out.temperature = std::stof(value(i));
    else if (flag == "--top-p")
      out.top_p = std::stof(value(i));
    else if (flag == "--seed")
      out.seed = std::stoull(value(i));
    else if (flag == "--expert-cache-gib") {
      const double gib = std::stod(value(i));
      out.expert_cache_bytes =
          static_cast<size_t>(std::max(0.0, gib) * 1073741824.0);
    } else if (flag == "--preload-experts") {
      out.preload_experts_per_layer = std::stoi(value(i));
    } else if (flag == "--expert-store") {
      out.expert_store = value(i);
    } else if (flag == "--prompt-file") {
      out.prompt_file = value(i);
    } else if (flag == "--usage-file") {
      out.usage_file = value(i);
    } else if (flag == "--usage-preload-fraction" ||
               flag == "--pin-vram-lru-fraction") {
      out.usage_preload_fraction = std::stod(value(i));
    } else if (flag == "--pinned-experts") {
      out.pinned_experts = std::stoi(value(i));
    } else if (flag == "--pin-topk-per-layer") {
      out.pin_topk_per_layer = std::stoi(value(i));
    } else if (flag == "--pin-strategy") {
      out.pin_strategy = value(i);
    } else if (flag == "--pin-global-floor-per-layer") {
      out.pin_global_floor_per_layer = std::stoi(value(i));
    } else if (flag == "--pin-threshold") {
      out.pin_threshold = std::stoi(value(i));
    } else if (flag == "--expert-repin") {
      out.expert_repin = true;
    } else if (flag == "--expert-repin-swaps") {
      out.expert_repin_swaps = std::stoi(value(i));
    } else if (flag == "--expert-repin-min-hits") {
      out.expert_repin_min_hits = std::stoi(value(i));
    } else if (flag == "--expert-prefetch-window") {
      out.expert_prefetch_window = std::stoi(value(i));
    } else if (flag == "--no-expert-prefetch") {
      out.expert_prefetch = false;
    } else if (flag == "--flash-prefill-min-tokens") {
      out.flash_prefill_min_tokens = std::stoi(value(i));
    } else if (flag == "--dump-usage") {
      out.dump_usage = value(i);
    } else if (flag == "--evict-freq-bonus") {
      out.evict_freq_bonus = std::stoull(value(i));
    } else if (flag == "--memory-fraction")
      out.memory_fraction = std::stof(value(i));
    else if (flag == "--reasoning-effort")
      out.reasoning_effort = std::stof(value(i));
    else if (flag == "--accelerator")
      out.accelerator = value(i);
    else if (flag == "--dump-logits")
      out.dump_logits = value(i);
    else if (flag == "--chat")
      out.chat = true;
    else if (flag == "--verbose")
      out.verbose = true;
    else if (flag == "--memory-gib")
      out.memory_gib = std::atof(value(i).c_str());
    else if (flag == "--system")
      out.system = value(i);
    else if (flag == "--draft")
      out.draft = value(i);
    else if (flag == "--no-lookahead")
      out.lookahead = false;
    else if (flag == "--no-think")
      out.thinking = false;
    else if (flag == "--prompt-ids")
      out.prompt_ids = value(i);
    else if (flag == "--force-ids")
      out.force_ids = value(i);
    else if (flag == "--trace-dir")
      out.trace_dir = value(i);
    else if (flag == "--no-warmup")
      out.no_warmup = true;
    else {
      std::cerr << "unknown argument: " << flag << "\n";
      return false;
    }
  }
  if (out.model.empty()) {
    std::cerr << "--model is required\n";
    return false;
  }
  if (out.memory_gib < 0) {
    std::cerr << "invalid --memory-gib\n";
    return false;
  }
  if (out.context <= 0 || out.predict < 0 || out.prefill_chunk < 0) {
    std::cerr << "invalid context/predict/prefill-chunk\n";
    return false;
  }
  if (out.pin_strategy != "per_layer_topk" &&
      out.pin_strategy != "global_topn") {
    std::cerr << "invalid --pin-strategy (per_layer_topk|global_topn)\n";
    return false;
  }
  return true;
}

bool read_ids(const std::string &path, std::vector<int> &ids) {
  std::ifstream in(path);
  int id = 0;
  while (in >> id)
    ids.push_back(id);
  return in.eof() && !ids.empty();
}

const char *dtype_name(mx::Dtype dtype) {
  switch (dtype.val()) {
  case mx::Dtype::Val::bfloat16: return "bf16";
  case mx::Dtype::Val::float16: return "f16";
  case mx::Dtype::Val::float32: return "f32";
  default: return "other";
  }
}

} // namespace

int main(int argc, char **argv) {
  Args args;
  if (!parse(argc, argv, args))
    return 1;
  if (args.accelerator != "auto" && args.accelerator != "gpu") {
    std::cerr << "[MLX] accelerator '" << args.accelerator
              << "' is not enabled. The first MLX milestone runs the graph on "
                 "the Metal GPU; the ANE/Core ML bridge is scaffolded.\n";
    return 1;
  }
  const auto device_info = mx::device_info();
  auto info_string = [&](const char *key) -> std::string {
    const auto it = device_info.find(key);
    if (it == device_info.end())
      return "?";
    if (std::holds_alternative<std::string>(it->second))
      return std::get<std::string>(it->second);
    return std::to_string(std::get<size_t>(it->second));
  };
  std::cerr << "[MLX] device: " << info_string("device_name") << " ("
            << info_string("architecture") << "), default="
            << (mx::default_device().type == mx::Device::gpu ? "gpu" : "cpu")
            << "\n";

  zeromoe::mlx::MlxSessionOptions options;
  options.context_size = args.context;
  options.expert_cache_bytes = args.expert_cache_bytes;
  options.preload_experts_per_layer = args.preload_experts_per_layer;
  options.expert_store = args.expert_store;
  options.usage_file = args.usage_file;
  options.usage_preload_fraction = args.usage_preload_fraction;
  options.pinned_experts = args.pinned_experts;
  options.pin_topk_per_layer = args.pin_topk_per_layer;
  options.pin_strategy = args.pin_strategy;
  options.pin_global_floor_per_layer = args.pin_global_floor_per_layer;
  options.pin_threshold = args.pin_threshold;
  options.expert_repin = args.expert_repin;
  options.expert_repin_swaps = args.expert_repin_swaps;
  options.expert_repin_min_hits = args.expert_repin_min_hits;
  options.expert_prefetch = args.expert_prefetch;
  options.expert_prefetch_window = args.expert_prefetch_window;
  options.flash_prefill_min_tokens = args.flash_prefill_min_tokens;
  options.expert_evict_freq_bonus = args.evict_freq_bonus;
  options.memory_fraction = args.memory_fraction;
  options.verbose = true;
  options.trace_dir = args.trace_dir;
  options.draft_path = args.draft;
  options.lookahead =
      args.lookahead && args.temperature <= 0.0f && args.force_ids.empty();
  options.memory_bytes = static_cast<size_t>(args.memory_gib * 1073741824.0);

  std::string error;
  const auto model_ptr = zeromoe::mlx::create_mlx_model(args.model, error);
  if (!model_ptr) {
    std::cerr << "[MLX] load failed: " << error << "\n";
    return 1;
  }
  zeromoe::mlx::MlxModel &model = *model_ptr;
  // Larger batches are no faster on Qwen4 and take more memory.
  if (args.prefill_chunk == 0)
    args.prefill_chunk = dynamic_cast<zeromoe::mlx::MlxQwen4 *>(model_ptr.get()) ? 128 : 256;
  args.prefill_chunk = std::min(args.prefill_chunk, args.context);
  options.prefill_chunk = args.prefill_chunk;
  if (!args.draft.empty() &&
      dynamic_cast<zeromoe::mlx::MlxInkling2 *>(model_ptr.get())) {
    std::cerr << "[MLX] --draft does not work with Inkling 2\n";
    return 1;
  }
  if (args.memory_gib > 0 &&
      dynamic_cast<zeromoe::mlx::MlxInkling2 *>(model_ptr.get())) {
    std::cerr << "[MLX] --memory-gib does not work with Inkling 2\n";
    return 1;
  }
  const auto load_start = std::chrono::steady_clock::now();
  if (!model.load(args.model, options, error)) {
    std::cerr << "[MLX] load failed: " << error << "\n";
    return 1;
  }
  const auto load_end = std::chrono::steady_clock::now();
  const double load_s = std::chrono::duration<double>(load_end - load_start).count();


  std::vector<std::string> prompts;
  if (!args.prompt_file.empty()) {
    std::ifstream in(args.prompt_file);
    if (!in) {
      std::cerr << "[MLX] cannot read prompt file " << args.prompt_file << "\n";
      return 1;
    }
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line.empty() || line[0] == '#')
        continue;
      prompts.push_back(line);
    }
    if (prompts.empty()) {
      std::cerr << "[MLX] prompt file has no prompts\n";
      return 1;
    }
  } else {
    prompts.push_back(args.prompt);
  }

  zeromoe::mlx::MlxSamplingOptions sampling;
  sampling.temperature = args.temperature;
  sampling.top_p = args.top_p;
  sampling.seed = args.seed;

  auto dump_logits = [&](const std::vector<float> &values, size_t index) {
    if (args.dump_logits.empty())
      return;
    std::string path = args.dump_logits;
    if (prompts.size() > 1)
      path += "." + std::to_string(index);
    std::ofstream out(path, std::ios::trunc);
    if (!out)
      return;
    std::vector<int> order(values.size());
    for (size_t i = 0; i < order.size(); ++i)
      order[i] = static_cast<int>(i);
    const size_t top = std::min<size_t>(values.size(), 16);
    std::partial_sort(order.begin(), order.begin() + top, order.end(),
                      [&](int a, int b) { return values[a] > values[b]; });
    out << "vocab " << values.size() << "\n";
    for (size_t i = 0; i < top; ++i)
      out << order[i] << " " << values[static_cast<size_t>(order[i])] << "\n";
  };

  auto stats_delta = [](const zeromoe::mlx::MlxModel::Stats &a,
                        const zeromoe::mlx::MlxModel::Stats &b) {
    zeromoe::mlx::MlxModel::Stats d;
    d.expert_hits = b.expert_hits - a.expert_hits;
    d.expert_misses = b.expert_misses - a.expert_misses;
    d.expert_evictions = b.expert_evictions - a.expert_evictions;
    d.expert_load_seconds = b.expert_load_seconds - a.expert_load_seconds;
    d.expert_raw_seconds = b.expert_raw_seconds - a.expert_raw_seconds;
    d.expert_copy_seconds = b.expert_copy_seconds - a.expert_copy_seconds;
    d.route_wait_seconds = b.route_wait_seconds - a.route_wait_seconds;
    d.host_dispatch_seconds =
        b.host_dispatch_seconds - a.host_dispatch_seconds;
    d.resident_expert_bytes = b.resident_expert_bytes;
    d.resident_experts = b.resident_experts;
    d.pinned_experts = b.pinned_experts;
    d.pin_evictions = b.pin_evictions - a.pin_evictions;
    d.prefetch_added = b.prefetch_added - a.prefetch_added;
    d.prefetch_used = b.prefetch_used - a.prefetch_used;
    d.prefetch_dropped = b.prefetch_dropped - a.prefetch_dropped;
    d.prefetch_jobs = b.prefetch_jobs - a.prefetch_jobs;
    d.prefetch_seconds = b.prefetch_seconds - a.prefetch_seconds;
    return d;
  };

  uint64_t total_prompt_tokens = 0;
  uint64_t total_generated = 0;
  double total_prefill_s = 0.0;
  double total_decode_s = 0.0;
  zeromoe::mlx::MlxModel::Stats total;
  zeromoe::mlx::MlxPromptOptions prompt_options;
  prompt_options.chat = args.chat;
  prompt_options.reasoning_effort = args.reasoning_effort;
  prompt_options.system = args.system;
  prompt_options.thinking = args.thinking;
  std::vector<int> fixed_ids, forced;
  if ((!args.prompt_ids.empty() && !read_ids(args.prompt_ids, fixed_ids)) ||
      (!args.force_ids.empty() && !read_ids(args.force_ids, forced))) {
    std::cerr << "[MLX] cannot read token ids\n";
    return 1;
  }

  for (size_t pi = 0; pi < prompts.size(); ++pi) {
    if (pi > 0)
      model.reset();
    const std::vector<int> prompt_ids =
        fixed_ids.empty() ? model.prompt_tokens(prompts[pi], prompt_options)
                          : fixed_ids;
    if (prompt_ids.empty()) {
      std::cerr << "[MLX] tokenizer produced an empty prompt\n";
      return 1;
    }
    if (static_cast<int>(prompt_ids.size()) >= args.context) {
      std::cerr << "[MLX] prompt (" << prompt_ids.size()
                << " tokens) does not fit in --ctx-size " << args.context
                << "\n";
      return 1;
    }
    if (prompts.size() > 1)
      std::cerr << "[MLX] prompt " << (pi + 1) << "/" << prompts.size()
                << ": " << prompt_ids.size() << " tokens\n";
    else
      std::cerr << "[MLX] prompt tokens=" << prompt_ids.size() << " (load "
                << load_s << " s)\n";
    const auto before = model.stats();

    std::vector<float> logits;
    const auto prefill_start = std::chrono::steady_clock::now();
    int consumed = 0;
    const int batch = model.prefill_batch(args.prefill_chunk);
    while (consumed < static_cast<int>(prompt_ids.size())) {
      const int n = std::min(batch,
                             static_cast<int>(prompt_ids.size()) - consumed);
      std::vector<int> chunk(prompt_ids.begin() + consumed,
                             prompt_ids.begin() + consumed + n);
      if (!model.forward(chunk, logits, error)) {
        std::cerr << "[MLX] prefill failed at token " << consumed << ": "
                  << error << "\n";
        return 1;
      }
      consumed += n;
      if (args.verbose)
        std::cerr << "[MLX] prefill " << consumed << "/" << prompt_ids.size()
                  << "\n";
    }
    const auto prefill_end = std::chrono::steady_clock::now();
    const double prefill_s =
        std::chrono::duration<double>(prefill_end - prefill_start).count();
    dump_logits(logits, pi);

    std::vector<int> generated;
    std::string emitted;
    const auto decode_start = std::chrono::steady_clock::now();
    const int steps =
        forced.empty() ? args.predict
                       : std::min(args.predict, static_cast<int>(forced.size()));
    const auto draft_before = model.draft_stats();
    std::vector<int> queue; // tokens step() produced beyond the current one
    size_t taken = 0;
    int next = 0;
    if (steps > 0)
      next = forced.empty() ? model.sample(logits, sampling) : forced[0];
    for (int step = 0; step < steps; ++step) {
      if (forced.empty() && model.is_eos(next))
        break;
      generated.push_back(next);
      const std::string text =
          model.tokenizer().decode(generated, /*skip_special=*/true);
      if (text.size() > emitted.size() &&
          text.compare(0, emitted.size(), emitted) == 0) {
        std::cout << text.substr(emitted.size());
        std::cout.flush();
        emitted = text;
      }
      if (step + 1 >= steps && forced.empty())
        break;
      if (!forced.empty()) {
        if (!model.forward({next}, logits, error)) {
          std::cerr << "\n[MLX] decode failed: " << error << "\n";
          return 1;
        }
        if (step + 1 < steps)
          next = forced[static_cast<size_t>(step + 1)];
        continue;
      }
      if (taken == queue.size()) {
        queue.clear();
        taken = 0;
        if (!model.step(next, sampling, queue, error)) {
          std::cerr << "\n[MLX] decode failed: " << error << "\n";
          return 1;
        }
      }
      next = queue[taken++];
    }
    const auto decode_end = std::chrono::steady_clock::now();
    const double decode_s =
        std::chrono::duration<double>(decode_end - decode_start).count();
    std::cout << "\n";

    const auto after = model.stats();
    const auto d = stats_delta(before, after);
    total_prompt_tokens += prompt_ids.size();
    total_generated += generated.size();
    total_prefill_s += prefill_s;
    total_decode_s += decode_s;
    total.expert_hits += d.expert_hits;
    total.expert_misses += d.expert_misses;
    total.expert_evictions += d.expert_evictions;
    total.expert_load_seconds += d.expert_load_seconds;
    total.expert_raw_seconds += d.expert_raw_seconds;
    total.expert_copy_seconds += d.expert_copy_seconds;
    total.route_wait_seconds += d.route_wait_seconds;
    total.host_dispatch_seconds += d.host_dispatch_seconds;
    total.resident_expert_bytes = d.resident_expert_bytes;
    total.resident_experts = d.resident_experts;

    std::cerr << "[MLX] prompt " << prompt_ids.size() << " tokens, prefill "
              << prefill_s << " s ("
              << (prefill_s > 0 ? prompt_ids.size() / prefill_s : 0)
              << " tok/s), decoded " << generated.size() << " tokens in "
              << decode_s << " s ("
              << (decode_s > 0 ? generated.size() / decode_s : 0)
              << " tok/s)\n";
    if (const auto s = model.draft_stats(); s.steps > draft_before.steps) {
      const double steps_run = double(s.steps - draft_before.steps);
      std::cerr << "[MLX] draft: " << (generated.size() - 1) / steps_run
                << " tokens per target pass, accepted "
                << s.accepted - draft_before.accepted << " of "
                << s.verified - draft_before.verified << " in "
                << s.rounds - draft_before.rounds << " drafted of "
                << s.steps - draft_before.steps << " passes; drafting "
                << s.draft_seconds - draft_before.draft_seconds
                << " s, target "
                << s.verify_seconds - draft_before.verify_seconds << " s\n";
    }
    if (d.expert_hits + d.expert_misses > 0) {
      std::cerr << "[MLX] expert cache: " << d.expert_hits << " hits, "
                << d.expert_misses << " misses, " << d.expert_evictions
                << " evictions, " << d.resident_experts << " resident ("
                << d.resident_expert_bytes / 1073741824.0 << " GiB, "
                << d.expert_load_seconds << " s loading), "
                << d.pinned_experts << " pinned\n";
      std::cerr << "[MLX] expert load split: raw=" << d.expert_raw_seconds
                << " s copy=" << d.expert_copy_seconds << " s\n";
      std::cerr << "[MLX] dispatch: route wait=" << d.route_wait_seconds
                << " s host dispatch=" << d.host_dispatch_seconds
                << " s (incl. loading)\n";
      std::cerr << "[MLX] prefetch: " << d.prefetch_added << " staged, "
                << d.prefetch_dropped << " dropped, " << d.prefetch_used
                << " consumed, " << d.prefetch_jobs << " jobs in "
                << d.prefetch_seconds << " s\n";
    }
    if (generated.empty())
      std::cerr << "[MLX] warning: no tokens generated (first token was EOS)\n";
  }

  if (prompts.size() > 1) {
    std::cerr << "[MLX] session: " << prompts.size() << " prompts, "
              << total_prompt_tokens << " prompt tokens, " << total_generated
              << " decoded tokens, prefill " << total_prefill_s << " s, decode "
              << total_decode_s << " s ("
              << (total_decode_s > 0 ? total_generated / total_decode_s : 0)
              << " tok/s aggregate)\n";
    std::cerr << "[MLX] session cache: " << total.expert_hits << " hits, "
              << total.expert_misses << " misses, " << total.expert_evictions
              << " evictions, " << total.expert_load_seconds
              << " s loading\n";
  }

  if (!args.dump_usage.empty()) {
    if (!model.dump_usage(args.dump_usage, error)) {
      std::cerr << "[MLX] usage dump failed: " << error << "\n";
      return 1;
    }
    std::cerr << "[MLX] usage written to " << args.dump_usage << "\n";
  }
  (void)dtype_name;
  return 0;
}
