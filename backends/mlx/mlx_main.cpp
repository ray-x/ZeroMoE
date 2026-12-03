// zeromoe_mlx: macOS MLX backend entry point.
//
// First supported family: Inkling 2 Mini / Inkling 2 Loop MLX checkpoints
// (model_type "inkling2_loop").  The backend keeps dense weights resident in
// unified memory and pages routed experts from the safetensors shards with an
// LRU cache, so the device's single memory pool is treated as the old
// "VRAM+DDR" tier and the remainder of the expert tables live on NVMe.
#include "mlx_inkling2.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Args {
  std::string model;
  std::string prompt = "Hello, my name is";
  int context = 2048;
  int predict = 64;
  int prefill_chunk = 256;
  int threads = 0;
  float temperature = 0.0f;
  float top_p = 1.0f;
  float memory_fraction = 0.92f;
  float reasoning_effort = 0.9f;
  size_t expert_cache_bytes = 0;
  int preload_experts_per_layer = 0;
  std::string expert_store;
  uint64_t seed = 0;
  bool chat = false;
  bool verbose = false;
  bool no_warmup = false;
  std::string dump_logits;
  std::string accelerator = "auto";
};

void usage(const char *argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <mlx-model-dir> [options]\n"
      << "  --prompt TEXT          Prompt (default: Hello, my name is)\n"
      << "  --chat                 Wrap the prompt in Inkling's text chat template\n"
      << "  --reasoning-effort F   Chat thinking effort in [0,0.99] (default 0.9)\n"
      << "  --ctx-size N           KV/context capacity (default 2048)\n"
      << "  --predict N            Maximum generated tokens (default 64)\n"
      << "  --prefill-chunk N      Tokens per prefill forward (default 256)\n"
      << "  --temp F               Sampling temperature (0 = greedy)\n"
      << "  --top-p F              Nucleus sampling threshold\n"
      << "  --seed N               Sampling seed\n"
      << "  --expert-cache-gib F   Expert cache size in GiB (0 = auto)\n"
      << "  --preload-experts N    Preload the first N experts of every layer\n"
      << "  --expert-store PATH    Compact expert store directory (manifest.json + experts.bin)\n"
      << "  --memory-fraction F    Fraction of the MLX recommended working set\n"
      << "  --accelerator MODE     auto|gpu|ane (ANE is scaffolded, not enabled)\n"
      << "  --dump-logits PATH     Write the final prefill top-k logits\n"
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
  if (out.context <= 0 || out.predict < 0 || out.prefill_chunk <= 0) {
    std::cerr << "invalid context/predict/prefill-chunk\n";
    return false;
  }
  out.prefill_chunk = std::min(out.prefill_chunk, out.context);
  return true;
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
  options.memory_fraction = args.memory_fraction;
  options.verbose = true;

  zeromoe::mlx::MlxInkling2 model;
  std::string error;
  const auto load_start = std::chrono::steady_clock::now();
  if (!model.load(args.model, options, error)) {
    std::cerr << "[MLX] load failed: " << error << "\n";
    return 1;
  }
  const auto load_end = std::chrono::steady_clock::now();
  const double load_s = std::chrono::duration<double>(load_end - load_start).count();

  std::string prompt = args.prompt;
  if (args.chat)
    prompt = model.tokenizer().chat_prompt(prompt, args.reasoning_effort);
  const std::vector<int> prompt_ids = model.tokenizer().encode(prompt);
  if (prompt_ids.empty()) {
    std::cerr << "[MLX] tokenizer produced an empty prompt\n";
    return 1;
  }
  if (static_cast<int>(prompt_ids.size()) >= args.context) {
    std::cerr << "[MLX] prompt (" << prompt_ids.size()
              << " tokens) does not fit in --ctx-size " << args.context << "\n";
    return 1;
  }

  std::cerr << "[MLX] prompt tokens=" << prompt_ids.size()
            << " (load " << load_s << " s)\n";

  std::vector<float> logits;
  const auto prefill_start = std::chrono::steady_clock::now();
  int consumed = 0;
  while (consumed < static_cast<int>(prompt_ids.size())) {
    const int n = std::min(args.prefill_chunk,
                           static_cast<int>(prompt_ids.size()) - consumed);
    std::vector<int> chunk(prompt_ids.begin() + consumed,
                           prompt_ids.begin() + consumed + n);
    if (!model.forward(chunk, logits, error)) {
      std::cerr << "[MLX] prefill failed at token " << consumed << ": " << error
                << "\n";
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

  auto dump = [&](const std::vector<float> &values) {
    if (args.dump_logits.empty())
      return;
    std::ofstream out(args.dump_logits, std::ios::trunc);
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
  dump(logits);

  zeromoe::mlx::MlxSamplingOptions sampling;
  sampling.temperature = args.temperature;
  sampling.top_p = args.top_p;
  sampling.seed = args.seed;

  std::vector<int> generated;
  std::string emitted;
  const int eos = model.config().eos_token_id;
  const auto decode_start = std::chrono::steady_clock::now();
  int next = model.sample(logits, sampling);
  for (int step = 0; step < args.predict; ++step) {
    if (next == eos)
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
    if (step + 1 >= args.predict)
      break;
    if (!model.forward({next}, logits, error)) {
      std::cerr << "\n[MLX] decode failed: " << error << "\n";
      return 1;
    }
    next = model.sample(logits, sampling);
  }
  const auto decode_end = std::chrono::steady_clock::now();
  const double decode_s =
      std::chrono::duration<double>(decode_end - decode_start).count();
  std::cout << "\n";

  const auto stats = model.stats();
  std::cerr << "[MLX] prompt " << prompt_ids.size() << " tokens, prefill "
            << prefill_s << " s (" << (prefill_s > 0 ? prompt_ids.size() / prefill_s : 0)
            << " tok/s), decoded " << generated.size() << " tokens in "
            << decode_s << " s ("
            << (decode_s > 0 ? generated.size() / decode_s : 0)
            << " tok/s)\n";
  std::cerr << "[MLX] expert cache: " << stats.expert_hits << " hits, "
            << stats.expert_misses << " misses, " << stats.expert_evictions
            << " evictions, " << stats.resident_experts << " resident ("
            << stats.resident_expert_bytes / 1073741824.0 << " GiB, "
            << stats.expert_load_seconds << " s loading)\n";
  std::cerr << "[MLX] expert load split: raw=" << stats.expert_raw_seconds
            << " s copy=" << stats.expert_copy_seconds << " s\n";
  std::cerr << "[MLX] dispatch: route wait=" << stats.route_wait_seconds
            << " s host dispatch=" << stats.host_dispatch_seconds
            << " s (incl. loading)\n";
  if (generated.empty())
    std::cerr << "[MLX] warning: no tokens generated (first token was EOS)\n";
  (void)dtype_name;
  return 0;
}
