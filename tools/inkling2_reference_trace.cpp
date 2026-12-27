// Standalone llama.cpp teacher-force trace; build against the reference libllama.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
// Optional comma-separated substring filter: only tensors whose name contains one
// of these substrings are dumped. Long prompts make the per-head bias taps
// hundreds of MB each, so a query like INKLING_TRACE_ONLY=attn_inp dumps just the
// KV cell indices and the relative-position matrices.
static std::vector<std::string> g_only_names;

static bool only_match(const std::string & name) {
  if (g_only_names.empty()) return true;
  for (const auto & part : g_only_names)
    if (name.find(part) != std::string::npos) return true;
  return false;
}

struct Trace {
  std::filesystem::path dir;
  int frame = 0;
  std::unordered_map<std::string, int> occurrences;
  std::string error;
  int conv_writes = 0;
  bool capture_conv = false;
  bool skip_boundaries = false;
  size_t max_bytes = 64u << 20;
};

bool wanted(const std::string &name) {
  for (const char *tag : {"kq_mask_rel_pos-0", "kqv_out-0", "ffn_moe_gate_up-0",
                          "ffn_moe_gate-0", "ffn_moe_up-0", "ffn_moe_situ-0",
                          "ffn_moe_down-0"})
    if (name == tag) return true;
  // KV cell indices and the relative-position matrices for both mask types: the
  // sliding-window cache is a ring, and its cell layout is the only way to
  // reproduce the reference's key order.
  for (const char *tag : {"attn_inp_k_idxs", "attn_inp_rel_pos", "attn_inp_rel_pos_swa"})
    if (name == tag) return true;
  for (const char *tag : {"embd",
                          "norm_w",
                          "Qcur",
                          "Kcur",
                          "Vcur",
                          "Rcur",
                          "kq_b",
                          "attn_out",
                          "ffn_inp",
                          "ffn_moe_logits",
                          "ffn_moe_probs",
                          "ffn_moe_probs_biased",
                          "ffn_moe_logits_biased",
                          "ffn_moe_topk",
                          "ffn_moe_weights_scaled",
                          "ffn_out",
                          "attn_norm",
                          "ffn_norm",
                          "ffn_moe_out",
                          "l_out",
                          "indexer_top_k",
                          "result_norm",
                          "result_output"}) {
    const std::string prefix(tag);
    if (name == prefix) return true;
    if (!name.starts_with(prefix + "-")) continue;
    const std::string suffix = name.substr(prefix.size() + 1);
    if (!suffix.empty() && std::all_of(suffix.begin(), suffix.end(),
        [](unsigned char ch) { return std::isdigit(ch); })) return true;
  }
  return false;
}

// The layer's recurrent-state update: a copy into llama.cpp's cache_r_l<N> (convolution) or
// cache_s_l<N> (delta) tensor.
static std::string state_write_name(const ggml_tensor *tensor) {
  const ggml_tensor *cache = tensor->view_src;
  if (tensor->op != GGML_OP_CPY || !tensor->src[0] || !cache) return "";
  const std::string name = cache->name;
  if (name.starts_with("cache_r_l")) return "conv_state-" + name.substr(9);
  if (name.starts_with("cache_s_l")) return "delta_state-" + name.substr(9);
  return "";
}

bool trace_callback(ggml_tensor *tensor, bool ask, void *data) {
  auto &trace = *static_cast<Trace *>(data);
  const bool conv = trace.capture_conv && tensor->op == GGML_OP_CPY &&
                    tensor->src[0] && tensor->src[0]->ne[0] == 3 &&
                    tensor->src[0]->type == GGML_TYPE_F32;
  const std::string state = state_write_name(tensor);
  const std::string name = state.empty() ? tensor->name : state;
  if (!trace.error.empty() || trace.skip_boundaries || (!conv && state.empty() && !wanted(name)) ||
      (conv && !only_match("conv")) || (!conv && !only_match(name)))
    return false;
  if (ask) return true;
  const std::string dump_name = conv ? "conv-write-" + std::to_string(trace.conv_writes++) : name;
  // The delta state is read from the cache it was written to: the source view need not hold it
  // after the copy.
  if (conv || state.starts_with("conv_state")) tensor = tensor->src[0];
  if (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 &&
      tensor->type != GGML_TYPE_I32 && tensor->type != GGML_TYPE_I64) {
    trace.error = "unsupported trace tensor type for " + name;
    return false;
  }
  const size_t bytes = ggml_nbytes(tensor);
  if (bytes > trace.max_bytes) {
    trace.error = "trace tensor exceeds the configured byte limit: " + name;
    return false;
  }
  std::string safe = dump_name;
  for (char &ch : safe)
    if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '_')
      ch = '_';
  const auto base = trace.dir / ("frame-" + std::to_string(trace.frame) + "-" +
                                 safe + "-" + std::to_string(trace.occurrences[dump_name]++));
  std::vector<uint8_t> raw(bytes);
  ggml_backend_tensor_get(tensor, raw.data(), 0, bytes);
  std::ofstream bin(base.string() + ".bin", std::ios::binary);
  std::ofstream meta(base.string() + ".meta");
  if (!bin || !meta) {
    trace.error = "cannot create trace for " + name;
    return false;
  }
  bin.write(reinterpret_cast<const char *>(raw.data()), bytes);
  meta << "name " << dump_name << "\nop " << ggml_op_name(tensor->op)
       << "\ntype " << ggml_type_name(tensor->type) << "\nshape";
  for (int i = 0; i < GGML_MAX_DIMS; ++i) meta << ' ' << tensor->ne[i];
  meta << "\nstrides";
  for (int i = 0; i < GGML_MAX_DIMS; ++i) meta << ' ' << tensor->nb[i];
  meta << "\nbytes " << bytes << '\n';
  for (int i = 0; i < 2; ++i)
    if (tensor->src[i])
      meta << "src" << i << "_type " << ggml_type_name(tensor->src[i]->type) << '\n';
  if (!bin || !meta) {
    trace.error = "cannot write trace for " + name;
    return false;
  }
  return true;
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 9) {
    std::cerr << "usage: inkling2_reference_trace MODEL PROMPT FORCED_TOKENS OUTPUT_DIR THREADS CONTEXT GPU_LAYERS FLASH(0|1)\n";
    return 2;
  }
  try {
    const int threads = std::stoi(argv[5]), context = std::stoi(argv[6]);
    const int gpu_layers = std::stoi(argv[7]), flash = std::stoi(argv[8]);
    if (threads <= 0 || context <= 0 || gpu_layers < 0 || (flash != 0 && flash != 1))
      throw std::runtime_error("invalid runtime settings");
    const std::filesystem::path dir(argv[4]);
    if (std::filesystem::exists(dir) && !std::filesystem::is_empty(dir))
      throw std::runtime_error("trace directory must be empty");
    std::filesystem::create_directories(dir);
    std::ifstream forced_file(argv[3]);
    if (!forced_file) throw std::runtime_error("cannot open forced-token file");
    std::vector<llama_token> forced;
    int id;
    while (forced_file >> id) forced.push_back(id);
    if (!forced_file.eof()) throw std::runtime_error("invalid forced-token file");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu_layers;
    mp.use_extra_bufts = false;
    const bool cpu_experts = std::getenv("INKLING_TRACE_CPU_EXPERTS") != nullptr;
    const llama_model_tensor_buft_override expert_overrides[] = {
        {R"(^blk\.[0-9]+\.ffn_(gate_up|gate|up|down)_exps\.weight$)",
         ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr},
    };
    if (cpu_experts)
      mp.tensor_buft_overrides = expert_overrides;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error("model load failed");
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const std::string prompt(argv[2]);
    const char *token_path = std::getenv("INKLING_TRACE_PROMPT_TOKEN_FILE");
    std::vector<llama_token> prompt_tokens;
    if (token_path && *token_path) {
      std::ifstream input(token_path);
      if (!input) throw std::runtime_error("cannot open prompt token file");
      int token;
      while (input >> token) {
        if (token < 0 || token >= llama_vocab_n_tokens(vocab))
          throw std::runtime_error("prompt token is outside vocabulary");
        prompt_tokens.push_back(token);
      }
      if (!input.eof()) throw std::runtime_error("invalid prompt token file");
    } else {
      const int count = -llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, true, true);
      if (count <= 0) throw std::runtime_error("prompt tokenization failed");
      prompt_tokens.resize(count);
      if (llama_tokenize(vocab, prompt.data(), prompt.size(), prompt_tokens.data(), count, true, true) != count)
        throw std::runtime_error("tokenization failed");
    }
    const int count = int(prompt_tokens.size());
    if (count <= 0 || count + int(forced.size()) > context)
      throw std::runtime_error("prompt and forced tokens do not fit context");
    for (int token : forced)
      if (token < 0 || token >= llama_vocab_n_tokens(vocab))
        throw std::runtime_error("forced token is outside vocabulary");
    if (const char *only = std::getenv("INKLING_TRACE_ONLY")) {
      std::string list(only);
      size_t start = 0;
      while (start <= list.size()) {
        const size_t comma = list.find(',', start);
        const std::string part = list.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!part.empty()) g_only_names.push_back(part);
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
    }
    Trace trace{dir};
    trace.capture_conv = std::getenv("INKLING_TRACE_CONV") != nullptr;
    // A boundary above this size (a per-head relative-bias table for a long
    // prompt) costs more device memory and disk than it is worth; a logits-only
    // run with INKLING_TRACE_SKIP_BOUNDARIES keeps the end-to-end signal.
    trace.skip_boundaries = std::getenv("INKLING_TRACE_SKIP_BOUNDARIES") != nullptr;
    if (const char *limit = std::getenv("INKLING_TRACE_MAX_MIB"))
      trace.max_bytes = size_t(std::stoull(limit)) << 20;
    auto cp = llama_context_default_params();
    cp.n_ctx = context; cp.n_batch = context; cp.n_ubatch = context;
    // An explicit ubatch smaller than the prompt makes llama.cpp split the
    // prompt into several graph runs, which is what a caller comparing against
    // a chunked ZeroMoE prefill needs: the two runs must have the same work
    // shape, because near-tie expert routing amplifies any rounding difference
    // between different batch shapes.
    if (const char *ubatch = std::getenv("INKLING_TRACE_UBATCH")) {
      const int value = std::stoi(ubatch);
      if (value <= 0 || value > context)
        throw std::runtime_error("invalid INKLING_TRACE_UBATCH");
      cp.n_ubatch = value;
    }
    cp.n_threads = cp.n_threads_batch = threads;
    if (cpu_experts)
      cp.op_offload = false;
    cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = trace_callback; cp.cb_eval_user_data = &trace;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context initialization failed");
    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    if (!batch) throw std::runtime_error("batch initialization failed");
    std::ofstream info(dir / "run.txt");
    if (!info) throw std::runtime_error("cannot create run metadata");
    info << "model " << argv[1] << "\nprompt " << prompt << "\nthreads " << threads
         << "\ncontext " << context << "\ngpu_layers " << gpu_layers << "\nflash " << flash
         << "\ncpu_experts " << cpu_experts << "\nprompt_ids";
    for (int token : prompt_tokens) info << ' ' << token;
    info << "\nforced_ids";
    for (int token : forced) info << ' ' << token;
    info << '\n';
    for (size_t step = 0; step <= forced.size(); ++step) {
      trace.frame = int(step);
      trace.conv_writes = 0;
      trace.occurrences.clear();
      llama_batch_ext_clear(batch);
      const auto &tokens = step == 0 ? prompt_tokens : forced;
      const int n = step == 0 ? int(tokens.size()) : 1;
      const int start = step == 0 ? 0 : count + int(step) - 1;
      for (int i = 0; i < n; ++i) {
        const int token = step == 0 ? tokens[size_t(i)] : forced[step - 1];
        const int idx = llama_batch_ext_add_token(batch, 0, token);
        const llama_pos pos = start + i;
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos))
          throw std::runtime_error("cannot populate batch");
      }
      if (!llama_batch_ext_set_output_logits(batch, n - 1, true) ||
          llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
        throw std::runtime_error("reference decode failed");
      if (!trace.error.empty()) throw std::runtime_error(trace.error);
      const float *logits = llama_get_logits_ith(ctx, -1);
      if (!logits) throw std::runtime_error("reference logits unavailable");
      std::ofstream frame(dir / ("frame-" + std::to_string(step) + "-logits.bin"), std::ios::binary);
      frame.write(reinterpret_cast<const char *>(logits), size_t(llama_vocab_n_tokens(vocab)) * sizeof(float));
      if (!frame) throw std::runtime_error("cannot write reference logits");
    }
    if (!info) throw std::runtime_error("cannot write run metadata");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::cout << "Reference trace saved to " << dir << '\n';
  } catch (const std::exception &e) {
    std::cerr << "Reference trace failed: " << e.what() << '\n';
    return 1;
  }
}
