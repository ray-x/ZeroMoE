#include <unistd.h>
#include <cstring>
#include <malloc.h>
#include "active_layer_upload_workers.hpp"
#include "async_prefetcher.hpp"
#include "cuda_manager.hpp"
#include "engine.hpp"
#include "full_graph_model.hpp"
#include "option_b_global_hot.hpp"
#include "engine_config.hpp"
#include "exl3_cpu.hpp"
#include "exl3_model_loader.hpp"
#include "exl3_decode.hpp"
#if defined(ZEROMOE_EXL3_CUDA)
#include "exl3_gpu.hpp"
#endif
#include "exllamav3_backend.hpp"
#include "engine_runner.hpp"
#include "ggml_gdn_proj_backend.hpp"
#include "ggml_glm5next_graph.hpp"
#include "ggml_glm5next_proj_backend.hpp"
#include "ggml_hc_backend.hpp"
#include "ggml_moe_backend.hpp"
#include "ggml_qwen4exp_graph.hpp"
#include "gguf_loader.hpp"
#include "gguf_tokenizer.hpp"
#include "logger.hpp"
#include "perf_timer.hpp"
#include "ram_manager.hpp"
#include "safetensors_adapter.hpp"
#include "shutdown.hpp"
#include "startup_preflight.hpp"
#include "version.hpp"
#include "dsv41_trace.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <omp.h>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>
#include "request_stats.hpp"
#include "bench_mode.hpp"

class GGUFGraphInitializer {
public:
  static bool build_model_graph(StreamingEngine &engine, int max_ctx);
};

static std::expected<void, std::string>
load_exl3_model_only(const std::string &path) {
  SafetensorsModelInfo model;
  const bool parsed = std::filesystem::is_directory(path)
                          ? SafetensorsAdapter::parse_directory(path, model)
                          : SafetensorsAdapter::parse_file(path, model);
  if (!parsed)
    return std::unexpected("Failed to parse EXL3 safetensors model: " + path);
  if (!SafetensorsAdapter::is_exl3_model(model))
    return std::unexpected("No EXL3 trellis tensors found: " + path);

  Exl3Contract contract = SafetensorsAdapter::map_exl3_contract(model);
  if (!contract.complete)
    return std::unexpected("EXL3 tensor groups are incomplete or inconsistent");

  std::map<std::string, std::set<std::string>> sampled;
  std::set<int> shard_indices;
  int expected_shards = 0;
  const std::regex shard_pattern(R"(.*-([0-9]+)-of-([0-9]+)\.safetensors$)");
  for (const auto &entry : model.tensors) {
    const SafetensorsTensorInfo &info = entry.second;
    if (info.file_path.empty())
      return std::unexpected("EXL3 tensor has no backing shard: " + entry.first);

    std::smatch match;
    const std::string filename =
        std::filesystem::path(info.file_path).filename().string();
    if (std::regex_match(filename, match, shard_pattern)) {
      shard_indices.insert(std::stoi(match[1].str()));
      expected_shards = std::max(expected_shards, std::stoi(match[2].str()));
    }

    std::string kind;
    if (entry.first.ends_with(".trellis"))
      kind = "trellis";
    else if (entry.first.ends_with(".suh"))
      kind = "suh";
    else if (entry.first.ends_with(".svh"))
      kind = "svh";
    else
      continue;
    if (!sampled[info.file_path].insert(kind).second)
      continue;

    std::ifstream shard(info.file_path, std::ios::binary);
    if (!shard)
      return std::unexpected("Cannot open EXL3 shard: " + info.file_path);
    shard.seekg(static_cast<std::streamoff>(info.offset));
    const size_t bytes =
        static_cast<size_t>(std::min<std::uint64_t>(info.length, 4096));
    std::vector<char> buffer(bytes);
    shard.read(buffer.data(), static_cast<std::streamsize>(bytes));
    if (shard.gcount() != static_cast<std::streamsize>(bytes))
      return std::unexpected("Short EXL3 tensor read: " + entry.first);
  }

  if (expected_shards > 0 &&
      static_cast<int>(shard_indices.size()) != expected_shards)
    return std::unexpected("EXL3 shard set is incomplete: " +
                           std::to_string(shard_indices.size()) + "/" +
                           std::to_string(expected_shards));

  LOG_STREAM_INFO() << "[EXL3] Model catalog loaded: tensors="
                    << model.tensors.size() << " linears="
                    << contract.linears.size() << " layers="
                    << contract.n_layers << " experts=" << contract.n_experts
                    << " shards=" << shard_indices.size() << "/"
                    << expected_shards << "\n";
  LOG_STREAM_INFO() << "[EXL3] Representative trellis/suh/svh payload reads "
                       "passed for "
                    << sampled.size() << " safetensors files.\n";

  const Exl3LinearInfo *smoke_matrix = nullptr;
  for (const Exl3LinearInfo &linear : contract.linears) {
    if (!linear.valid || linear.codebook != Exl3Codebook::MUL1)
      continue;
    if (!smoke_matrix ||
        linear.in_features * linear.out_features <
            smoke_matrix->in_features * smoke_matrix->out_features)
      smoke_matrix = &linear;
  }
  if (!smoke_matrix)
    return std::unexpected("No dispatchable EXL3 mul1 matrix found");

  std::vector<uint8_t> packed_matrix;
  std::string matrix_error;
  if (!load_exl3_mul1_matrix(model, *smoke_matrix, packed_matrix,
                             matrix_error))
    return std::unexpected(matrix_error);
  std::vector<float> input(static_cast<size_t>(smoke_matrix->in_features));
  std::vector<float> output(static_cast<size_t>(smoke_matrix->out_features));
  for (size_t index = 0; index < input.size(); ++index)
    input[index] = std::sin(static_cast<float>(index) * 0.013f);
  if (!exl3_mul1_matmul_packed(
          packed_matrix.data(), input.data(), output.data(), 1,
          static_cast<int>(smoke_matrix->in_features),
          static_cast<int>(smoke_matrix->out_features)))
    return std::unexpected("EXL3 dispatch smoke matmul failed: " +
                           smoke_matrix->key);
  if (!std::all_of(output.begin(), output.end(),
                   [](float value) { return std::isfinite(value); }))
    return std::unexpected("EXL3 dispatch produced non-finite output: " +
                           smoke_matrix->key);
  LOG_STREAM_INFO() << "[EXL3] CPU dispatch smoke passed: "
                    << smoke_matrix->key << " ["
                    << smoke_matrix->in_features << ","
                    << smoke_matrix->out_features << "] "
                    << smoke_matrix->bits_per_weight << " bpw mul1.\n";
  return {};
}

// The ggml tree used by the CUDA build is also shared with llama.cpp and emits
// CUDA-graph reuse diagnostics through GGML_LOG_DEBUG.  At ZeroMoE's
// normal INFO/WARN/ERROR levels those messages are not useful, but a full
// Qwen decode graph can hit the call site hundreds of times per token.  The
// default ggml callback ignores severity and prints them anyway, turning a
// diagnostic into a measurable serialization/stdio bottleneck.  Preserve
// all non-debug ggml messages and retain debug output when the user explicitly
// asks for DEBUG or VERBOSE logging.
static void zeromoe_ggml_log_callback(enum ggml_log_level level,
                                        const char *text, void *user_data) {
  const bool allow_debug =
      user_data && *static_cast<const bool *>(user_data);
  if (level == GGML_LOG_LEVEL_DEBUG && !allow_debug)
    return;
  std::fputs(text, stderr);
  std::fflush(stderr);
}

void print_bench_usage() {
  std::cout
      << "Usage: zeromoe bench --config <model.toml> [benchmark options]\n\n"
      << "  --config <file>             Model recipe\n"
      << "  --bench-prompt <file>       Repeatable real-text prompt input\n"
      << "  --bench-ngen <N>            Generated tokens per prompt\n"
      << "  --bench-reps <N>            Repetitions per prompt\n"
      << "  --bench-warmup <N>          Warmup repetitions\n"
      << "  --bench-long <N>            Long decode token count\n"
      << "  --bench-long-reps <N>       Long decode repetitions\n"
      << "  --bench-random-pp <N>       Random-token prompt lengths\n"
      << "  --bench-random-tg <N>       Random-token decode lengths\n"
      << "  --bench-seed <N>            Random-token seed\n"
      << "  --bench-out <file>          Append benchmark JSON output\n"
      << "  --stats-file <file>         Request stats JSONL output\n";
}

void print_usage(bool all = false) {
  if (!all) {
    std::cout
        << "Usage: zeromoe --config <model.toml> [options]\n"
        << "       zeromoe --model <model.gguf> [options]\n\n"
        << "  --config <file>       Load a model recipe (recommended)\n"
        << "  --model <path>        Override the model file/directory\n"
        << "  --prompt <text>       Run one prompt instead of interactive input\n"
         << "  --log-prompts-dir <path> Log prompt token IDs to this directory\n"
        << "  -c, --ctx-size <tokens>  Context window\n"
        << "  -n, --predict <tokens>   Maximum generated tokens\n"
        << "  -ub, --ubatch-size <tokens> Physical maximum prefill graph batch\n"
        << "  --ram <GiB>           Host expert-memory budget\n"
        << "  -t, --threads <N>     CPU thread limit\n"
        << " --ignore-eos Continue generation through EOS/stop tokens\n"
        << "  --main-gpu <id>       GPU for single-device mode\n"
        << "  --temp <number>       Temperature; 0 selects greedy sampling\n"
        << "  --top-p <number>      Nucleus sampling threshold\n"
        << "  --system-prompt <s>   Conversation instructions\n"
        << "  bench                  Run developer benchmarks; see zeromoe bench --help\n"
        << "  -v, --verbose, --log-verbose Enable all log messages\n"
        << "  -lv, --verbosity, --log-verbosity <0..5> llama.cpp log threshold\n"
        << "  --gen-config [file]   Write a minimal starter configuration\n"
        << "  --gen-config-full [file]  Write the annotated full configuration\n"
        << "  --version             Print version, commit and engine flavor\n"
        << "  --help-all            Advanced inference tuning and diagnostics\n"
        << "  --help-settings       Canonical graph settings and legacy aliases\n\n"
        << "Model recipes: configs/; configuration guide: docs/configuration.md\n";
    return;
  }
  std::cout
      << "Usage: ./zeromoe --config <config.toml>\n"
      << "       ./zeromoe --model <path_to_gguf> [options]\n"
      << "       ./zeromoe --gen-config [output.toml]\n\n"
      << "Options:\n"
      << "  zeromoe bench --help   Developer benchmark options\n"
      << "  --config <file>  Load engine config from TOML file\n"
      << "  --serve          Serve OpenAI and Anthropic APIs (optional server build)\n"
      << "  --host <host>    API bind address (default: 127.0.0.1)\n"
      << "  --port <port>    API port (default: 8080)\n"
      << "  --alias <id>     API model name (default: zeromoe)\n"
      << "  --api-key <key>  API key (or ZEROMOE_API_KEY)\n"
      << "  --gen-config     Generate a minimal starter config and exit\n"
      << "  --gen-config-full  Generate the annotated full config and exit\n"
      << "  --version        Print version, commit and engine flavor\n"
      << "  --model <path>   Path to GGUF model file or directory\n"
      << "  --ram <GB>       Strict RAM budget in GB (default: auto-detect 88% "
         "free)\n"
      << "  -c, --ctx-size <N>  Maximum context size token window (default: "
         "4096)\n"
      << "  -n, --predict <N>  Maximum new tokens to generate per response "
         "(default: 1024)\n"
      << "  --cluster-split-layer <N> DeepSeek-V4.1 decode: run layers [0,N) and [N,end) as two graphs (split check)\n"
      << "  --cluster-layer-range <LO:HI> Qwen 3.8: run only layers [LO,HI) (pipeline node)\n"
      << "  --cluster-boundary-in/--cluster-boundary-out <dir>, --cluster-prompt-tokens/--cluster-decode-tokens <file>\n"
      << "                          range driver: run token files through the layer range, exchanging boundary files\n"
      << "  -ub, --ubatch-size <N>  Physical maximum prefill graph batch\n"
      << "  -t, --threads <N>  CPU thread limit (default: auto)\n"
        << " --ignore-eos Continue generation through EOS/stop tokens\n"
      << "  --temp <F>       Sampling temperature. 0.0 for greedy decode "
         "(default: 0.7)\n"
      << "  --top-p <F>      Nucleus sampling top-p threshold (default: 0.90)\n"
      << "  --repeat-penalty <F> Repetition penalty (default: 1.0)\n"
      << "  --main-gpu <ID>  CUDA device ID for single-GPU mode (default: 0)\n"
      << "  --spec-type <none|draft-mtp>  Speculative decoding mode\n"
      << "  --spec-draft-model <path>     Optional external draft checkpoint\n"
      << "  --spec-draft-n-max <N>        Maximum draft tokens (default: 3)\n"
      << "  --drop-pages     Drop expert pages from page cache after use\n"
      << "  --direct-io      O_DIRECT expert-slab reads (Linux only; requires "
         "a model\n"
      << "                   repacked with tools/gguf_tool pack -- falls back "
         "to buffered\n"
      << "                   reads automatically if unsupported/unaligned)\n"
      << "                   (unpacked_expert_format is TOML-config-only; "
         "see --config)\n"
      << "  --io-uring       Batch the async prefetcher's per-expert reads "
         "through io_uring\n"
      << "                   (Linux only, kernel >= 5.6; independent of "
         "--direct-io -- falls\n"
      << "                   back to sequential preads automatically if "
         "unsupported)\n"
      << "  --prefetch-threads <N>  Concurrent async prefetcher worker threads "
         "(default: 2)\n"
      << "  --promote-threshold <N>  Number of host re-hits before async H2D "
         "promote (default: 1)\n"
      << "  --pin-threshold <N>  VRAM-resident hit_count before pinning (never "
         "evicted; default: 8, 0=off)\n"
      << "  --pin-file <file>  Usage-frequency file for VRAM hot-set preload "
         "(default: .zeromoe_usage)\n"
      << "  --expert-fetch-threads <N>  OMP threads for parallel disk reads of "
         "a layer's topk cache misses (default: 4)\n"
      << "  --raw-prompt     Skip the chat-template wrap; tokenize stdin "
         "verbatim (useful for\n"
      << "                   externally formatted prompts and token-count-fair "
         "benchmarks;\n"
      << "                   cannot be combined with --serve)\n"
      << "  --system-prompt <text>  Prepend a system-role message ahead of the "
         "user turn\n"
      << "                   (chat-template modes only; ignored with "
         "--raw-prompt). Empty by\n"
      << "                   default -- ZeroMoE never invents one on its "
         "own; e.g. use this\n"
      << "                   to steer response language: --system-prompt "
         "\"Respond in English.\"\n"
      << "  --reasoning-effort <low|high|max>  GLM-5.3-Flash only: select the\n"
      << "                   Reasoning Effort system turn when thinking is "
         "enabled\n"
      << "                   (default: max; enable_thinking=false selects "
         "direct answer).\n"
      << "  --log-file <file>  Redirect logging to a file instead of stderr\n"
      << "  --log-prompts-dir <path>  Log prompt token IDs for attention replay\n"
      << "  --trace-dir <dir>  DeepSeek numerical trace output directory\n"
      << "  --trace-layer <n>  Limit DeepSeek traces to one layer\n"
      << "  --trace-pos <n>  Limit DeepSeek traces to one position\n"
        << "  -v, --verbose, --log-verbose Enable all log messages\n"
        << "  -lv, --verbosity, --log-verbosity <0..5> llama.cpp log threshold\n"
      << "  --force-start    Bypass startup safety checks for deliberate, known-safe runs\n"
      << "  --help           Show this help interface\n";
}

std::expected<void, std::string> run_engine(const EngineConfig &config) {
  if (config.exl3_backend == "exllamav3")
    return std::unexpected("ExLlamaV3 must be launched through the config-mode CLI");
  if (config.model_format == "exl3") {
    if (!config.model_load_only) {
      return run_exl3_decode({
          .model_path = config.model_path,
          .metadata_model_path = config.metadata_model_path,
          .prompt = config.prompt,
          .context_size = config.context_size,
          .max_new_tokens = config.max_new_tokens,
          .threads = config.omp_max_threads > 0 ? config.omp_max_threads : 4,
          .temperature = config.temperature,
          .top_p = config.top_p,
          .raw_prompt = config.raw_prompt,
          .enable_thinking = config.enable_thinking,
          .gpu = config.exl3_gpu,
          .gpu_hc = config.exl3_gpu_hc,
          .gpu_device = config.exl3_gpu_device,
          .gpu_cache_gb = config.exl3_gpu_cache_gb,
          .gpu_expert_layer_begin = config.exl3_gpu_expert_layer_begin,
          .gpu_expert_split_layer = config.exl3_gpu_expert_split_layer,
          .gpu_split_device = config.exl3_gpu_split_device,
          .gpu_split_cache_gb = config.exl3_gpu_split_cache_gb,
          .cpu_expert_cache_gb = config.exl3_cpu_expert_cache_gb,
          .cpu_expert_int8_vnni = config.exl3_cpu_expert_int8_vnni});
    }
    auto loaded = load_exl3_model_only(config.model_path);
    if (!loaded)
      return loaded;
    return {};
  }

  // Process-wide default OpenMP team size -- MUST run before anything
  // else, since every #pragma omp parallel for without its own
  // num_threads() clause (attention_layer.cpp's dense/attention
  // matmuls, kernels_cpu.cpp's CPU expert-fallback dequant+dot path,
  // kquant_dequant.hpp's reference dequant) previously had NO cap at
  // all, defaulting to OpenMP's own runtime default (every available
  // core) with nothing to stop several of them running concurrently.
  // A real run showed the OS itself become unresponsive to other
  // commands from exactly this -- the CPU expert-fallback path alone
  // (expert_ffn_cpu -> cpu_quant_matmul x3 per call, gate/up/down) can
  // fire thousands of times per run, each burst spinning up to every
  // core. omp_set_num_threads() only changes the DEFAULT for regions
  // without their own explicit num_threads() clause -- ram_manager.hpp's
  // Phase B disk-read loop (num_threads(expert_fetch_threads)) is
  // unaffected and keeps using its own configured value regardless.
  {
    int omp_cap =
        config.omp_max_threads > 0
            ? config.omp_max_threads
            : std::max(1, (int)std::thread::hardware_concurrency() - 2);
    omp_set_num_threads(omp_cap);
    LOG_STREAM_INFO() << "[CONFIG] OMP process-wide default team size: "
                      << omp_cap
                      << (config.omp_max_threads > 0
                              ? " (explicit)"
                              : " (auto: hardware_concurrency-2)")
                      << "\n";
    // attn_score_threads (dense_dispatch.hpp): dedicated override for
    // attention_layer.cpp's causal score loop specifically -- 0 (unset)
    // means attn_score_threads() falls back to omp_get_max_threads(),
    // i.e. omp_cap above, so this is a genuine no-op when the config
    // never sets it. See EngineConfig::attn_score_threads' own comment.
    set_attn_score_threads(config.attn_score_threads);
  }

  {
    auto &sink = zeromoe::stats::Sink::instance();
    // Name of the model for the stats records: the file name, or for a shard directory its first .gguf without the
    // "-00001-of-0000N" suffix (the directory itself is often just "Q2_0").
    std::filesystem::path mp(config.model_path);
    while (!mp.empty() && mp.filename().empty())
      mp = mp.parent_path();
    std::string model_name = mp.filename().string();
    std::error_code ec;
    if (std::filesystem::is_directory(mp, ec)) {
      std::vector<std::string> ggufs;
      for (const auto &e : std::filesystem::directory_iterator(mp, ec))
        if (e.path().extension() == ".gguf")
          ggufs.push_back(e.path().stem().string());
      std::sort(ggufs.begin(), ggufs.end());
      if (!ggufs.empty())
        model_name = std::regex_replace(ggufs.front(), std::regex(R"(-0*1-of-0*[0-9]+$)"), "");
    }
    sink.set_model(model_name);
  }

  EngineRunner runner(config);
  return runner.run();
}

int main(int argc, char *argv[]) {
  // Cluster nodes run one short CPU-lane pass per layer (~38 per token) with idle gaps between them; sleeping OpenMP
  // threads pay a wake-up on every pass. Spin-waiting measured 206.4 -> 201.6 ms/token on two hosts (GLM-5.3, host B
  // 101.3 -> 96.2 ms). libgomp reads the policy before main(), so a cluster node re-executes itself once with it set,
  // unless the caller chose a policy.
  {
    bool cluster_node = false;
    for (int i = 1; i < argc; ++i)
      cluster_node = cluster_node || std::strcmp(argv[i], "--cluster-serve") == 0 ||
                     std::strcmp(argv[i], "--cluster-connect") == 0;
    if (cluster_node && !std::getenv("OMP_WAIT_POLICY")) {
      ::setenv("OMP_WAIT_POLICY", "active", 1);
      ::execv("/proc/self/exe", argv);  // returns only on failure: continue with the default policy
    }
  }
  // Expert slabs are 3-14 MB posix_memalign blocks that the RAM tier
  // allocates and frees constantly (prefill-window trim, slab regrow). With
  // glibc's default dynamic mmap threshold, the first free of such a block
  // raises the threshold to 32 MB, after which every slab comes from the
  // heap arenas and frees are never returned to the OS: a 426-token GLM-5.3
  // prefill grew RSS to 103 GB against a 64 GB ledger and drove MemAvailable
  // to 2 GB. Setting the threshold explicitly pins it, so slabs stay mmap'd
  // and give their pages back on free.
  mallopt(M_MMAP_THRESHOLD, 1 << 20);
  mallopt(M_TRIM_THRESHOLD, 128 << 20);
  install_shutdown_handlers(); // Ctrl-C/SIGTERM -> graceful teardown (see
                               // shutdown.hpp)
  const bool benchmark_subcommand = argc > 1 && std::string(argv[1]) == "bench";
  if (benchmark_subcommand)
    zeromoe::bench::plan().enabled = true;

  std::string config_path = "";
  std::string prompt_cli;
std::string log_prompts_dir_cli;
std::string deepseek_trace_dir_cli;
int deepseek_trace_layer_cli = -1;
int deepseek_trace_pos_cli = -1;
  std::string model_path = "";
  std::string gen_config_path = "";
  bool gen_config_full = false;
  double ram_budget_gb = 0.0;
  int promote_threshold_cli = -1;
  int pin_threshold_cli = -1;
  std::string pin_file_cli;
  int expert_fetch_threads_cli = -1;
  int prefetch_worker_threads_cli = -1;
  int max_ctx = 4096;
  int max_new_tokens = 1024;
int ubatch_size_cli = -1;
int cluster_split_layer_cli = 0;
int cluster_layer_lo_cli = -1, cluster_layer_hi_cli = -1;
std::string cluster_boundary_in_cli, cluster_boundary_out_cli, cluster_prompt_tokens_cli, cluster_decode_tokens_cli, cluster_token_dir_cli, cluster_serve_cli, cluster_connect_cli;
int cluster_sim_latency_us_cli = -1;
double cluster_sim_mbps_cli = -1;
int cluster_live_steps_cli = 0;
  int gpu_id = 0;
  int threads_cli = -1;
  bool ignore_eos_cli = false;
  bool gpu_cli_given = false;
  bool drop_pages = false;
  bool direct_io_cli = false;
  bool io_uring_cli = false;
  // Track explicit run overrides so recipe values are preserved otherwise.
  bool ctx_cli_given = false;
  bool ngen_cli_given = false;
  bool raw_prompt_cli = false;
  std::string system_prompt_cli;
  std::string reasoning_effort_cli;
  std::string log_path_cli;
  std::string log_level_cli;
  float temp_cli = -1.0f, top_p_cli = -1.0f; // -1 sentinel = "not given" (0.0
                                             // is a valid greedy-decode value)
  float repeat_penalty_cli = 1.0f;
  bool repeat_penalty_cli_given = false;
  bool force_start_cli = false;
  bool serve_api_cli = false;
  std::string api_host_cli = "127.0.0.1";
  std::string api_model_cli = "zeromoe";
  std::string api_key_cli;
  int api_port_cli = 8080;
  std::string spec_type_cli;
  std::string spec_draft_model_cli;
  int spec_draft_n_max_cli = -1;
  zeromoe::graphsettings::CliValues graph_cli_settings;

  for (int i = benchmark_subcommand ? 2 : 1; i < argc; ++i) {
    std::string arg = argv[i];
    std::string graph_setting;
    if (zeromoe::graphsettings::cli_setting_name(arg, graph_setting)) {
      if (i + 1 >= argc ||
          (argv[i + 1][0] == '-' && argv[i + 1][1] == '-')) {
        std::cerr << "Error: " << arg << " requires a value\n";
        return 1;
      }
      graph_cli_settings[graph_setting] = argv[++i];
    } else if (arg.rfind("--graph-", 0) == 0) {
      std::cerr << "Error: unknown graph setting option " << arg
                << " (see --help-settings)\n";
      return 1;
    } else if (arg == "--config" && i + 1 < argc)
      config_path = argv[++i];
    else if (arg == "--serve")
      serve_api_cli = true;
    else if (arg == "--host" && i + 1 < argc)
      api_host_cli = argv[++i];
    else if (arg == "--port" && i + 1 < argc) {
      try {
        size_t end = 0;
        const std::string value = argv[++i];
        api_port_cli = std::stoi(value, &end);
        if (end != value.size() || api_port_cli <= 0 || api_port_cli > 65535)
          throw std::invalid_argument("port");
      } catch (const std::exception &) {
        std::cerr << "Error: --port must be in [1, 65535]\n";
        return 1;
      }
    } else if (arg == "--alias" && i + 1 < argc)
      api_model_cli = argv[++i];
    else if (arg == "--api-key" && i + 1 < argc)
      api_key_cli = argv[++i];
    else if (arg == "--prompt" && i + 1 < argc)
      prompt_cli = argv[++i];
    else if (arg == "--gen-config") {
      gen_config_path = (i + 1 < argc && argv[i + 1][0] != '-')
                            ? argv[++i]
                            : "zeromoe_config.toml";
    } else if (arg == "--gen-config-full") {
      gen_config_full = true;
      gen_config_path = (i + 1 < argc && argv[i + 1][0] != '-')
                            ? argv[++i]
                            : "zeromoe_config.toml";
    } else if (arg == "--version") {
      zeromoe_print_version();
      return 0;
    } else if (arg == "--model" && i + 1 < argc)
      model_path = argv[++i];
    else if (arg == "--ram" && i + 1 < argc)
      ram_budget_gb = std::stod(argv[++i]);
    else if ((arg == "--ctx-size" || arg == "-c") && i + 1 < argc) {
      max_ctx = std::stoi(argv[++i]);
      ctx_cli_given = true;
    } else if ((arg == "--predict" || arg == "--n-predict" || arg == "-n") &&
               i + 1 < argc) {
      max_new_tokens = std::stoi(argv[++i]);
      ngen_cli_given = true;
    } else if ((arg == "--ubatch-size" || arg == "-ub") && i + 1 < argc) {
      try {
        size_t end = 0;
        const std::string value = argv[++i];
        ubatch_size_cli = std::stoi(value, &end);
        if (end != value.size() || ubatch_size_cli <= 0)
          throw std::invalid_argument("ubatch-size");
      } catch (const std::exception &) {
        std::cerr << "Error: --ubatch-size must be a positive integer\n";
        return 1;
      }
    } else if (arg == "--ubatch-size" || arg == "-ub") {
      std::cerr << "Error: --ubatch-size requires a value\n";
      return 1;
    } else if (arg == "--cluster-split-layer" && i + 1 < argc) {
      try {
        size_t end = 0;
        const std::string value = argv[++i];
        cluster_split_layer_cli = std::stoi(value, &end);
        if (end != value.size() || cluster_split_layer_cli <= 0)
          throw std::invalid_argument("cluster-split-layer");
      } catch (const std::exception &) {
        std::cerr << "Error: --cluster-split-layer must be a positive integer\n";
        return 1;
      }
    } else if (arg == "--cluster-split-layer") {
      std::cerr << "Error: --cluster-split-layer requires a value\n";
      return 1;
    } else if (arg == "--cluster-layer-range" && i + 1 < argc) {
      const std::string value = argv[++i];
      const auto colon = value.find(':');
      try {
        size_t e1 = 0, e2 = 0;
        if (colon == std::string::npos) throw std::invalid_argument("range");
        cluster_layer_lo_cli = std::stoi(value.substr(0, colon), &e1);
        cluster_layer_hi_cli = std::stoi(value.substr(colon + 1), &e2);
        if (e1 != colon || e2 != value.size() - colon - 1 || cluster_layer_lo_cli < 0 ||
            cluster_layer_hi_cli <= cluster_layer_lo_cli)
          throw std::invalid_argument("range");
      } catch (const std::exception &) {
        std::cerr << "Error: --cluster-layer-range must be LO:HI with 0 <= LO < HI\n";
        return 1;
      }
    } else if (arg == "--cluster-layer-range") {
      std::cerr << "Error: --cluster-layer-range requires a value\n";
      return 1;
    } else if (arg == "--cluster-boundary-in" && i + 1 < argc) {
      cluster_boundary_in_cli = argv[++i];
    } else if (arg == "--cluster-boundary-out" && i + 1 < argc) {
      cluster_boundary_out_cli = argv[++i];
    } else if (arg == "--cluster-prompt-tokens" && i + 1 < argc) {
      cluster_prompt_tokens_cli = argv[++i];
    } else if (arg == "--cluster-live-steps" && i + 1 < argc) {
      cluster_live_steps_cli = std::stoi(argv[++i]);
    } else if (arg == "--cluster-sim-latency-us" && i + 1 < argc) {
      cluster_sim_latency_us_cli = std::stoi(argv[++i]);
    } else if (arg == "--cluster-sim-mbps" && i + 1 < argc) {
      cluster_sim_mbps_cli = std::stod(argv[++i]);
    } else if (arg == "--cluster-serve" && i + 1 < argc) {
      cluster_serve_cli = argv[++i];
    } else if (arg == "--cluster-connect" && i + 1 < argc) {
      cluster_connect_cli = argv[++i];
    } else if (arg == "--cluster-token-dir" && i + 1 < argc) {
      cluster_token_dir_cli = argv[++i];
    } else if (arg == "--cluster-decode-tokens" && i + 1 < argc) {
      cluster_decode_tokens_cli = argv[++i];
    } else if (arg == "--main-gpu" && i + 1 < argc) {
      gpu_id = std::stoi(argv[++i]);
      gpu_cli_given = true;
    } else if (arg == "--ignore-eos")
      ignore_eos_cli = true;
    else if ((arg == "--threads" || arg == "-t") && i + 1 < argc)
      threads_cli = std::stoi(argv[++i]);
    else if (arg == "--spec-type" && i + 1 < argc)
      spec_type_cli = argv[++i];
    else if (arg == "--spec-draft-model" && i + 1 < argc)
      spec_draft_model_cli = argv[++i];
    else if (arg == "--spec-draft-n-max" && i + 1 < argc)
      spec_draft_n_max_cli = std::stoi(argv[++i]);
    else if (arg == "--drop-pages")
      drop_pages = true;
    else if (arg == "--direct-io")
      direct_io_cli = true;
    else if (arg == "--io-uring")
      io_uring_cli = true;
    else if (arg == "--raw-prompt")
      raw_prompt_cli = true;
    else if (arg == "--system-prompt" && i + 1 < argc)
      system_prompt_cli = argv[++i];
    else if (arg == "--reasoning-effort" && i + 1 < argc)
      reasoning_effort_cli = argv[++i];
    else if (arg == "--promote-threshold" && i + 1 < argc)
      promote_threshold_cli = std::stoi(argv[++i]);
    else if (arg == "--pin-threshold" && i + 1 < argc)
      pin_threshold_cli = std::stoi(argv[++i]);
    else if (arg == "--pin-file" && i + 1 < argc)
      pin_file_cli = argv[++i];
    else if (arg == "--expert-fetch-threads" && i + 1 < argc)
      expert_fetch_threads_cli = std::stoi(argv[++i]);
    else if (arg == "--prefetch-threads" && i + 1 < argc)
      prefetch_worker_threads_cli = std::stoi(argv[++i]);
    else if (arg == "--log-file" && i + 1 < argc)
      log_path_cli = argv[++i];
    else if (arg == "--log-prompts-dir" && i + 1 < argc)
      log_prompts_dir_cli = argv[++i];
    else if (arg == "--log-prompts-dir") {
      std::cerr << "Error: --log-prompts-dir requires a directory path\n";
      return 1;
    }
    else if (arg == "--trace-dir" && i + 1 < argc)
      deepseek_trace_dir_cli = argv[++i];
    else if (arg == "--trace-layer" && i + 1 < argc)
      deepseek_trace_layer_cli = std::stoi(argv[++i]);
    else if (arg == "--trace-pos" && i + 1 < argc)
      deepseek_trace_pos_cli = std::stoi(argv[++i]);
    else if (arg == "--trace-dir" || arg == "--trace-layer" ||
             arg == "--trace-pos") {
      std::cerr << "Error: trace options require values\n";
      return 1;
    }
    else if ((arg == "-lv" || arg == "--verbosity" ||
              arg == "--log-verbosity") && i + 1 < argc) {
      try {
        size_t end = 0;
        const std::string value = argv[++i];
        const int level = std::stoi(value, &end);
        if (end != value.size() || level < 0 || level > 5)
          throw std::invalid_argument("verbosity");
        static const char *const levels[] = {
            "ERROR", "ERROR", "WARN", "INFO", "VERBOSE", "DEBUG"};
        log_level_cli = levels[level];
      } catch (const std::exception &) {
        std::cerr << "Error: --verbosity must be in [0, 5]\n";
        return 1;
      }
    } else if (arg == "-v" || arg == "--verbose" ||
               arg == "--log-verbose")
      log_level_cli = "VERBOSE";
    else if (arg == "--temp" && i + 1 < argc)
      temp_cli = std::stof(argv[++i]);
    else if (arg == "--top-p" && i + 1 < argc)
      top_p_cli = std::stof(argv[++i]);
    else if (arg == "--repeat-penalty" && i + 1 < argc) {
      repeat_penalty_cli = std::stof(argv[++i]);
      repeat_penalty_cli_given = true;
    }
    else if (benchmark_subcommand && arg == "--bench-prompt" && i + 1 < argc)
      zeromoe::bench::plan().prompt_files.push_back(argv[++i]);
    else if (benchmark_subcommand && arg == "--bench-ngen" && i + 1 < argc)
      zeromoe::bench::plan().ngen = std::stoi(argv[++i]);
    else if (benchmark_subcommand && arg == "--bench-reps" && i + 1 < argc)
      zeromoe::bench::plan().reps = std::stoi(argv[++i]);
    else if (benchmark_subcommand && arg == "--bench-warmup" && i + 1 < argc)
      zeromoe::bench::plan().warmup = std::stoi(argv[++i]);
    else if (benchmark_subcommand && arg == "--bench-long" && i + 1 < argc)
      zeromoe::bench::plan().long_ngen = std::stoi(argv[++i]);
    else if (benchmark_subcommand && arg == "--bench-long-reps" && i + 1 < argc)
      zeromoe::bench::plan().long_reps = std::stoi(argv[++i]);
    else if (benchmark_subcommand && arg == "--bench-random-pp" && i + 1 < argc)
      zeromoe::bench::plan().random_pp.push_back(std::stoi(argv[++i]));
    else if (benchmark_subcommand && arg == "--bench-random-tg" && i + 1 < argc)
      zeromoe::bench::plan().random_tg.push_back(std::stoi(argv[++i]));
    else if (benchmark_subcommand && arg == "--bench-seed" && i + 1 < argc)
      zeromoe::bench::plan().seed = static_cast<unsigned>(std::stoul(argv[++i]));
    else if (benchmark_subcommand && arg == "--bench-out" && i + 1 < argc)
      zeromoe::bench::plan().out = argv[++i];
    else if (benchmark_subcommand && arg == "--stats-file" && i + 1 < argc)
      zeromoe::stats::Sink::instance().set_file(argv[++i]);
    else if (arg == "--force-start")
      force_start_cli = true;
    else if (arg == "--help-settings") {
      std::cout << zeromoe::graphsettings::settings_reference();
      return 0;
    } else if (arg == "--help-all") {
      if (benchmark_subcommand)
        print_bench_usage();
      else
        print_usage(true);
      return 0;
    } else if (arg == "--help" || arg == "-h") {
      if (benchmark_subcommand)
        print_bench_usage();
      else
        print_usage();
      return 0;
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Error: unknown option " << arg << "\n";
      return 1;
    }
  }

  // Generate sample config and exit
  if (!gen_config_path.empty()) {
    if (gen_config_full)
      EngineConfig::write_sample(gen_config_path);
    else
      EngineConfig::write_starter(gen_config_path);
    std::cout << "Wrote " << gen_config_path
              << ". Set model_path, then run:\n  " << argv[0] << " --config "
              << gen_config_path << " --prompt \"Hello\"\n";
    return 0;
  }

  if ((deepseek_trace_layer_cli >= 0 || deepseek_trace_pos_cli >= 0) &&
      deepseek_trace_dir_cli.empty()) {
    std::cerr << "Error: --trace-layer/--trace-pos require --trace-dir\n";
    return 1;
  }

  EngineConfig config;
  config.graph_cli_settings = std::move(graph_cli_settings);
  config.deepseek_trace_dir = deepseek_trace_dir_cli;
  config.deepseek_trace_layer = deepseek_trace_layer_cli;
  config.deepseek_trace_pos = deepseek_trace_pos_cli;

  // Public configs carry a placeholder model_path ("/path/to/model-or-shard-directory"). Resolve the model here:
  // --model wins; otherwise use a real model_path in the config; otherwise stop.
  auto is_placeholder_model_path = [](const std::string &p) {
    return p.empty() || p.rfind("/path/to/", 0) == 0 || p.rfind("path_to_", 0) == 0;
  };
  auto resolve_model_path = [&](std::string &target) -> bool {
    if (!model_path.empty()) {
      target = model_path;
      return true;
    }
    if (!is_placeholder_model_path(target))
      return true;
    std::cerr << "[CONFIG] model_path not set. Pass --model <file> or edit model_path in config.\n";
    return false;
  };

  auto apply_spec_cli = [&]() -> bool {
    if (!spec_type_cli.empty()) {
      if (spec_type_cli == "none")
        config.mtp_enabled = false;
      else if (spec_type_cli == "draft-mtp")
        config.mtp_enabled = true;
      else {
        std::cerr << "Error: --spec-type supports only none or draft-mtp in ZeroMoE\n";
        return false;
      }
    }
    if (!spec_draft_model_cli.empty())
      config.mtp_model_path = spec_draft_model_cli;
    if (spec_draft_n_max_cli != -1) {
      if (spec_draft_n_max_cli < 1) {
        std::cerr << "Error: --spec-draft-n-max must be positive\n";
        return false;
      }
      config.mtp_draft_tokens = std::min(spec_draft_n_max_cli, 8);
      if (spec_draft_n_max_cli > 8)
        LOG_WARN("[CONFIG] --spec-draft-n-max=%d exceeds the bounded draft bridge; clamping to 8\n",
                 spec_draft_n_max_cli);
    }
    return true;
  };

  if (!config_path.empty()) {
    // Load from config file
    if (!config.load(config_path))
      return 1;
    if (gpu_cli_given) {
      if (config.gpus.size() != 1) {
        std::cerr << "Error: --main-gpu applies to a single-device recipe; "
                     "set multi-GPU topology in [[gpus]].\n";
        return 1;
      }
      config.gpus.front().device_id = gpu_id;
    }
    if (!resolve_model_path(config.model_path))
      return 1;
    if (!apply_spec_cli())
      return 1;
    if (!config.validate())
      return 1;
  } else if (!model_path.empty()) {
    // Build config from CLI arguments when no TOML config is given.
    config.model_path = model_path;
    if (!resolve_model_path(config.model_path))
      return 1;
    config.context_size = max_ctx;
    config.max_new_tokens = max_new_tokens;
    config.drop_pages = drop_pages;
    config.direct_io = direct_io_cli;
    config.io_uring = io_uring_cli;

    GpuConfig gc;
    gc.device_id = gpu_id;
    gc.role = "dense+moe";
    config.gpus.push_back(gc);

    if (!apply_spec_cli())
      return 1;
    if (!config.validate())
      return 1;
  } else {
    std::cerr << "  Error: Specify --config <config.json> or --model "
                 "<path_to_gguf>\n";
    print_usage();
    return 1;
  }

  // --ram always overrides the config file's value, if given
  config.serve_api = serve_api_cli;
  config.api_host = api_host_cli;
  config.api_port = api_port_cli;
  config.api_model = api_model_cli;
  config.api_key = api_key_cli;
  if (config.serve_api && (config.raw_prompt || raw_prompt_cli || zeromoe::bench::plan().enabled)) {
    std::cerr << "Error: --serve cannot be combined with raw prompt or benchmark mode\n";
    return 1;
  }
  if (config.serve_api && (config.api_model.empty() || config.api_host.empty())) {
    std::cerr << "Error: --alias and --host cannot be empty\n";
    return 1;
  }
  if (config.serve_api && config.api_host != "127.0.0.1" && config.api_host != "::1" &&
      config.api_host != "localhost") {
    const char *key = std::getenv("ZEROMOE_API_KEY");
    if (config.api_key.empty() && (!key || !key[0])) {
      std::cerr << "Error: non-loopback --host requires --api-key or ZEROMOE_API_KEY\n";
      return 1;
    }
  }
  if (ram_budget_gb > 0)
    config.host_ram_gb = ram_budget_gb;
  if (!prompt_cli.empty())
    config.prompt = prompt_cli;
  if (raw_prompt_cli)
    config.raw_prompt = true;
  if (!system_prompt_cli.empty())
    config.system_prompt = system_prompt_cli;
  if (!reasoning_effort_cli.empty())
    config.reasoning_effort = reasoning_effort_cli;
  if (drop_pages)
    config.drop_pages = true;
  if (direct_io_cli)
    config.direct_io = true;
  if (io_uring_cli)
    config.io_uring = true;
  // ctx_cli_given/ngen_cli_given: see their own declaration comment --
  // these were completely missing from this override block before,
  // meaning --ctx-size/--predict had zero effect whenever --config was used.
  if (ctx_cli_given)
    config.context_size = max_ctx;
  if (ngen_cli_given)
    config.max_new_tokens = max_new_tokens;
  if (ubatch_size_cli > 0)
    config.prefill_batch_tokens = ubatch_size_cli;
  if (cluster_split_layer_cli > 0)
    config.cluster_split_layer = cluster_split_layer_cli;
  if (!cluster_boundary_in_cli.empty()) config.cluster_boundary_in = cluster_boundary_in_cli;
  if (!cluster_boundary_out_cli.empty()) config.cluster_boundary_out = cluster_boundary_out_cli;
  if (!cluster_prompt_tokens_cli.empty()) config.cluster_prompt_tokens = cluster_prompt_tokens_cli;
  if (!cluster_decode_tokens_cli.empty()) config.cluster_decode_tokens = cluster_decode_tokens_cli;
  if (cluster_live_steps_cli > 0) config.cluster_live_steps = cluster_live_steps_cli;
  if (!cluster_token_dir_cli.empty()) config.cluster_token_dir = cluster_token_dir_cli;
  if (!cluster_serve_cli.empty()) config.cluster_serve = cluster_serve_cli;
  if (cluster_sim_latency_us_cli >= 0) config.cluster_sim_latency_us = cluster_sim_latency_us_cli;
  if (cluster_sim_mbps_cli >= 0) config.cluster_sim_mbps = cluster_sim_mbps_cli;
  if (!cluster_connect_cli.empty()) config.cluster_connect = cluster_connect_cli;
  if (cluster_layer_hi_cli > 0) {
    config.cluster_layer_lo = cluster_layer_lo_cli;
    config.cluster_layer_hi = cluster_layer_hi_cli;
  }
  if (ignore_eos_cli)
    config.ignore_eos = true;
  if (threads_cli > 0)
    config.omp_max_threads = threads_cli;
  if (promote_threshold_cli > 0)
    config.promote_hit_threshold = promote_threshold_cli;
  if (pin_threshold_cli >= 0)
    config.pin_threshold = pin_threshold_cli;
  if (!pin_file_cli.empty())
    config.pin_file = pin_file_cli;
  if (expert_fetch_threads_cli > 0)
    config.expert_fetch_threads = expert_fetch_threads_cli;
  if (prefetch_worker_threads_cli > 0)
    config.prefetch_worker_threads = prefetch_worker_threads_cli;
  if (!log_path_cli.empty())
    config.log_path = log_path_cli;
  if (!log_level_cli.empty())
    config.log_level = log_level_cli;
  if (!log_prompts_dir_cli.empty())
    config.log_prompts_dir = log_prompts_dir_cli;
  if (temp_cli >= 0.0f)
    config.temperature = temp_cli;
  if (top_p_cli >= 0.0f)
    config.top_p = top_p_cli;
  if (repeat_penalty_cli_given)
    config.repeat_penalty = repeat_penalty_cli;

  // Initialize the logger before anything else logs — empty log_path keeps
  // everything on stderr exactly as before.
  Logger::instance().init(config.log_path, config.log_level);
  bool allow_ggml_debug = config.log_level == "DEBUG" ||
                          config.log_level == "VERBOSE";
  ggml_log_set(zeromoe_ggml_log_callback, &allow_ggml_debug);

  std::cout << "  ZeroMoE Engine initializing (C++23 mode)...\n";
  std::cout << "----------------------------------------\n";
  config.print();

  // Real, cheap startup safety checks -- BEFORE any RAM-tier allocation,
  // [PIN] preload, or GPU VRAM pool allocation begins. See
  // startup_preflight.hpp's own header comment for the real incident
  // this exists to prevent (two zeromoe instances driving this box
  // into swap thrashing / a hard crash). Fail-closed: refuses to start
  // rather than silently proceeding into a repeat of that incident.
  {
    std::vector<int> gpu_ids;
    for (auto &g : config.gpus)
      gpu_ids.push_back(g.device_id);
    const double startup_margin_gb = config.host_ram_startup_margin_gib > 0.0
        ? config.host_ram_startup_margin_gib * 1024.0 * 1024.0 * 1024.0 / 1.0e9
        : -1.0;
    if (!preflight::run(config.host_ram_gb, gpu_ids, force_start_cli,
                        startup_margin_gb)) {
      LOG_STREAM_ERROR()
          << "  Startup pre-flight check(s) failed -- see [PREFLIGHT] "
             "lines above. Refusing to start (pass --force-start only when "
             "you are certain it is safe).\n";
      return 1;
    }
  }

  // cpu_only (TOML `cpu_only = true`) forces all
  // compute onto the CPU reference path. Enable it BEFORE run_engine so every
  // dense_proj / rmsnorm_proj / expert_ffn dispatch sees the flag.
  if (config.exl3_backend == "exllamav3") {
    std::vector<std::string> overrides{
        "--predict", std::to_string(config.max_new_tokens),
        "--ctx-size", std::to_string(config.context_size),
        "--threads", std::to_string(config.omp_max_threads > 0 ? config.omp_max_threads : 4),
        "--cuda-schedule", config.exllamav3_cuda_schedule,
        "--temp", std::to_string(config.temperature),
        "--top-p", std::to_string(config.top_p),
        "--repeat-penalty", std::to_string(config.repeat_penalty),
        config.raw_prompt ? "--raw-prompt" : "--no-raw-prompt",
        config.enable_thinking ? "--thinking" : "--no-thinking"};
    if (!config.prompt.empty()) {
      overrides.push_back("--prompt");
      overrides.push_back(config.prompt);
    }
    std::cout << "[EXLLAMAV3] Delegating model, KV cache and decode to upstream runtime\n"
              << std::flush;
    auto result = exec_exllamav3_backend(config_path, config.exllamav3_python,
                                        config.exllamav3_runner_path, overrides);
    if (!result) std::cerr << result.error() << "\n";
    return result ? 0 : 1;
  }
  if (config.cpu_only)
    enable_cpu_only_mode();
  if (config.dsv4_outproj_gpu)
    enable_dsv4_outproj_gpu();
  if (config.dsv4_score_gpu)
    enable_dsv4_score_gpu();
  set_moe_prefill_batched(config.moe_prefill_batched);
  set_moe_prefill_stream(config.moe_prefill_stream);
  set_moe_prefill_stream_chunk(config.moe_prefill_stream_chunk);
  set_moe_expert_bf16_gemm(config.moe_expert_bf16_gemm);
  set_moe_ggml_mul_mat_id(config.moe_ggml_mul_mat_id);
  set_moe_ggml_shared_expert(config.moe_ggml_shared_expert);
  set_moe_ggml_planar_copies(config.moe_ggml_planar_copies);
  set_moe_ggml_gpu_router(config.moe_ggml_gpu_router);
  set_moe_ggml_device(config.moe_ggml_device);
  LOG_STREAM_INFO() << "[CONFIG] Qwen4Exp GGML shared expert: "
                    << (config.moe_ggml_shared_expert ? "ON" : "off")
                    << " (device routed+shared FFN)\n";
  LOG_STREAM_INFO() << "[CONFIG] Qwen4Exp decode device HC handoff: "
                    << (config.qwen4exp_decode_device_hc ? "ON" : "off")
                    << " (Qwen S=1 only)\n";

  LOG_STREAM_INFO() << "[CONFIG] Qwen CPU routed->device shared handoff: "
                    << (config.qwen4exp_cpu_shared_device ? "ON" : "off")
                    << " (CPU-affinity layers only; Qwen-only)\n";
  LOG_STREAM_INFO() << "[CONFIG] Qwen4Exp decode batch RAM staging: "
                    << (config.qwen4exp_decode_batch_stage ? "ON" : "off")
                    << " (Qwen S=1 only; direct pinned-slab path otherwise)\n";

  set_hc_ggml(config.hc_ggml);
  set_gdn_proj_ggml(config.gdn_proj_ggml);
  set_gdn_full_ggml(config.gdn_full_ggml);
  LOG_STREAM_INFO() << "[CONFIG] Full Qwen4Exp GDN GGML graph: "
                    << (config.gdn_full_ggml ? "ON" : "off")
                    << " (projection+conv+delta+norm+ssm_out)\n";
  set_moe_gpu_accum(config.moe_gpu_accum);
  set_dense_bf16_kquant(config.dense_bf16_kquant);
  set_expert_gpu_activation(config.expert_gpu_activation);
  LOG_STREAM_INFO() << "[CONFIG] Expert SwiGLU on GPU: "
                    << (config.expert_gpu_activation ? "ON" : "off")
                    << " (device silu/mul/clamp, no gate/up host round trip)\n";
  set_vram_min_free_mb(config.vram_min_free_mb);
  LOG_STREAM_INFO()
      << "[CONFIG] VRAM headroom: dynamic allocations keep at least "
      << config.vram_min_free_mb << " MB free per GPU\n";
  set_dense_bf16_prefill_gemm(config.dense_bf16_prefill_gemm);
  LOG_STREAM_INFO()
      << "[CONFIG] Dense prefill GEMM via dequant->BF16 + cuBLAS: "
      << (config.dense_bf16_prefill_gemm ? "ON" : "off")
      << " (Q8_0 weights, S>1 only)\n";
  LOG_STREAM_INFO() << "[CONFIG] Dense host copies on dedicated CUDA stream: "
                    << (config.dense_async_copies ? "ON" : "off") << "\n";
  LOG_STREAM_INFO() << "[CONFIG] MoE GPU-side expert accumulation: "
                    << (config.moe_gpu_accum ? "ON" : "off")
                    << " (device scatter-add + one [S,D] download per layer)\n";
  LOG_STREAM_INFO() << "[CONFIG] Qwen4Exp GGML device router: "
                    << (config.moe_ggml_gpu_router ? "ON" : "off")
                    << " (GPU top-k; returns IDs/weights only)\n";
  std::string qwen_prefetch_excluded = "none";
  if (!config.qwen4exp_router_pilot_prefetch_exclude_layers.empty()) {
    qwen_prefetch_excluded = "[";
    for (size_t i = 0;
         i < config.qwen4exp_router_pilot_prefetch_exclude_layers.size(); ++i) {
      if (i > 0)
        qwen_prefetch_excluded += ",";
      qwen_prefetch_excluded += std::to_string(
          config.qwen4exp_router_pilot_prefetch_exclude_layers[i]);
    }
    qwen_prefetch_excluded += "]";
  }
  std::string qwen_predict_layers = "all";
  if (!config.qwen4exp_router_pilot_predict_layers.empty()) {
    qwen_predict_layers = "[";
    for (size_t i = 0; i < config.qwen4exp_router_pilot_predict_layers.size();
         ++i) {
      if (i > 0)
        qwen_predict_layers += ",";
      qwen_predict_layers +=
          std::to_string(config.qwen4exp_router_pilot_predict_layers[i]);
    }
    qwen_predict_layers += "]";
  }
  LOG_STREAM_INFO() << "[CONFIG] Qwen4Exp router pilot: "
                    << (config.qwen4exp_router_pilot ? "ON" : "off")
                    << " (HC stream-0 proxy, top-"
                    << config.qwen4exp_router_pilot_k << ", prefetch top-"
                    << (config.qwen4exp_router_pilot_prefetch_k > 0
                            ? config.qwen4exp_router_pilot_prefetch_k
                            : config.qwen4exp_router_pilot_k)
                    << ", active-layer async prefetch "
                    << (config.qwen4exp_router_pilot_prefetch ? "ON" : "off")
                    << ", excluded layers=" << qwen_prefetch_excluded
                    << ", predict layers=" << qwen_predict_layers << ")\n";
  LOG_STREAM_INFO()
      << "[CONFIG] Qwen pilot skip cache-stable decode layers: "
      << (config.qwen4exp_router_pilot_skip_fully_cached ? "ON" : "off")
      << "\n";
  LOG_STREAM_INFO()
      << "[CONFIG] Qwen pilot skip prefetch-excluded decode layers: "
      << (config.qwen4exp_router_pilot_skip_prefetch_excluded_layers ? "ON"
                                                                     : "off")
      << "\n";
  LOG_STREAM_INFO()
      << "[CONFIG] MoE prefill token-batching (group tokens by expert): "
      << (config.moe_prefill_batched ? "ON" : "off")
      << " -- shared path, see dense_dispatch.hpp's blast-radius note\n";
  LOG_STREAM_INFO()
      << "[CONFIG] GLM5NEXT grouped GPU prefill: "
      << (config.glm5next_moe_prefill_gpu ? "ON" : "off")
      << " (GLM5NEXT only; host-validated routing, grouped GPU FFN)\n";
  LOG_STREAM_INFO() << "[CONFIG] GLM5NEXT KDA dense projection fusion: "
                    << (config.glm5next_dense_prefill_fusion ? "ON" : "off")
                    << " (S>1 best-effort GGML CUDA graph, legacy fallback)\n";

  auto outcome = run_engine(config);
  if (!outcome) {
    LOG_STREAM_ERROR() << "  Runtime Critical Failure: " << outcome.error()
                       << "\n";
    return 1;
  }

  std::cout
      << "\n  Shutting down background tasks and reclaiming system handles..."
      << std::endl;
  return 0;
}
