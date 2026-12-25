#pragma once
#include "engine.hpp"
#include "graph_config.hpp"
#include "graph_settings_global.hpp"
#include "full_graph_model.hpp"
#include "tensor_trace.hpp"
#include "nvtx_range.hpp"
#include "ram_manager.hpp"
#include "kernels_cpu.hpp"
#include "dense_dispatch.hpp"
#include "kquant_dequant.hpp"     // dequant_row, row_bytes (embed_token)
#include "gguf_tokenizer.hpp"
#include "perf_timer.hpp"
#include "async_prefetcher.hpp"
#include "ggml_qwen4exp_graph.hpp"
#include "ggml_glm5next_graph.hpp"
#include "ggml_deepseek_v41_graph.hpp"
#include "dsv41_engram.hpp"
#include "spec_tokens.hpp"
#include "inkling2_graph.hpp"
#include "inkling2_draft_checkpoint.hpp"
#include "qwen4exp_graph_mtp.hpp"
#include "dflash2_draft.hpp"
#include "qwen/ggml_qwen4exp_graph.hpp"
#include "glm_graph_mtp.hpp"
#include "nemochonk_graph_mtp.hpp"
#include "glm_graph_dflash2.hpp"
#include "shutdown.hpp"
#include <unordered_map>
#include <vector>
#include <deque>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <string>
#include <numeric>
#include <algorithm>
#include <random>
#include <iostream>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <ranges>
#include <span>
#include "live_telemetry.hpp"
#include "request_stats.hpp"
#include "logger.hpp"
#include "generation_control.hpp"

extern void matmul(float* y, const float* x, const float* W, int S, int I, int O);
extern void rmsnorm_row(float* out, const float* x, const float* w, int D, float eps);

inline void log_prompt_tokens_if_enabled(
    const std::string &log_prompts_dir, const std::vector<int> &prompt_ids) {
  if (log_prompts_dir.empty()) return;

  static std::atomic<uint64_t> sequence{0};
  std::error_code ec;
  const std::filesystem::path directory(log_prompts_dir);
  std::filesystem::create_directories(directory, ec);
  if (ec) {
    LOG_WARN("[PROMPT-LOG] cannot create directory '%s': %s\n",
             log_prompts_dir.c_str(), ec.message().c_str());
    return;
  }

  const auto timestamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
  const auto index = sequence.fetch_add(1, std::memory_order_relaxed);
  const auto filename = "prompt-" + std::to_string(::getpid()) + "-" +
                        std::to_string(timestamp) + "-" +
                        std::to_string(index) + ".tokens";
  std::ofstream out(directory / filename, std::ios::trunc);
  if (!out) {
    LOG_WARN("[PROMPT-LOG] cannot write token file in '%s'\n",
             log_prompts_dir.c_str());
    return;
  }
  for (int id : prompt_ids) out << id << '\n';
  if (!out)
    LOG_WARN("[PROMPT-LOG] failed while writing token file '%s'\n",
             filename.c_str());
}

// Diagnostic: count NaN/Inf in a hidden-state buffer, for bisecting WHERE in
// the pipeline corruption first appears (prefill vs. a specific decode step)
// rather than only ever seeing it downstream at the LM-head logits, by which
// point many possible causes have already had a chance to introduce it.
inline void check_hidden_finite(const char* label, const float* data, size_t n) {
    int nan_count = 0, inf_count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data[i])) ++nan_count;
        else if (std::isinf(data[i])) ++inf_count;
    }
    if (nan_count > 0 || inf_count > 0) {
        LOG_ERROR("[HIDDEN] %s: hidden_states corrupted -- %d/%zu NaN, %d/%zu Inf.\n",
                  label, nan_count, n, inf_count, n);
        return;
    }
    if (trace_gate("HIDDEN")) trace_row("HIDDEN", -1, label, data, n);
}

// Diagnostic-only oracle support: write the unmodified decode logits (before
// repetition penalty and sampling) as one binary record per generation step
// (uint32 step, uint32 n, n floats; each request restarts the file), so two runs
// or llama.cpp can be compared by logits instead of sampled text
// (tools/compare_logits.py). On when graph_decode_logits_dump names a file, or
// at VERBOSE level with a log file, which writes <log file>.logits.bin.
inline const std::string &decode_logits_dump_path() {
    static const std::string path_setting = [] {
        std::string file =
            zeromoe::graphsettings::active_settings().diag.decode_logits_dump.value;
        const Logger &logger = Logger::instance();
        if (file.empty() && logger.would_log(LogLevel::VERBOSE) && !logger.file_path().empty())
            file = logger.file_path() + ".logits.bin";
        if (!file.empty())
            LOG_INFO("[DECODE-LOGITS] writing raw decode logits to %s\n", file.c_str());
        return file;
    }();
    return path_setting;
}

inline void dump_decode_logits_if_enabled(int step, const float *logits,
                                          size_t n) {
    const std::string &path_setting = decode_logits_dump_path();
    const char *path = path_setting.empty() ? nullptr : path_setting.c_str();
    if (!path || !logits || n == 0)
        return;

    std::ofstream out(path, step == 0
                               ? (std::ios::binary | std::ios::trunc)
                               : (std::ios::binary | std::ios::app));
    if (!out)
        return;
    const uint32_t step_u = static_cast<uint32_t>(step);
    const uint32_t n_u = static_cast<uint32_t>(n);
    out.write(reinterpret_cast<const char *>(&step_u), sizeof(step_u));
    out.write(reinterpret_cast<const char *>(&n_u), sizeof(n_u));
    out.write(reinterpret_cast<const char *>(logits),
              static_cast<std::streamsize>(n * sizeof(float)));
}

// Diagnostic-only capture of the final collapsed hidden row immediately
// before output.weight. This separates prefill/trunk drift from an
// output-projection-only difference during llama.cpp parity checks.
inline void dump_prefill_final_hidden_if_enabled(int step, const float *hidden,
                                                  size_t n) {
    static const std::string path_setting =
        zeromoe::graphsettings::active_settings().diag.prefill_final_hidden_dump.value;
    const char *path = path_setting.empty() ? nullptr : path_setting.c_str();
    if (step != 0 || !path || !hidden || n == 0)
        return;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (out)
        out.write(reinterpret_cast<const char *>(hidden),
                  static_cast<std::streamsize>(n * sizeof(float)));
}

// Diagnostic-only full-vector checksum.  Hash the raw float bytes before the
// repetition penalty mutates the working logits, so baseline and teacher-
// forced runs compare the actual model output rather than sampler state.
// FNV-1a is intentionally implemented over bytes instead of using
// std::hash<float>, whose representation/contract is not a cross-process
// diagnostic format.
inline uint64_t decode_logits_fnv64(const float *logits, size_t n) {
    constexpr uint64_t offset = 1469598103934665603ULL;
    constexpr uint64_t prime = 1099511628211ULL;
    uint64_t hash = offset;
    const auto *bytes = reinterpret_cast<const unsigned char *>(logits);
    for (size_t i = 0; i < n * sizeof(float); ++i) {
        hash ^= bytes[i];
        hash *= prime;
    }
    return hash;
}

inline bool decode_logits_hash_enabled() {
    static const bool requested =
        zeromoe::graphcfg::env("ZEROMOE_LOG_DECODE_LOGITS") != nullptr;
    return requested || Logger::instance().would_log(LogLevel::DEBUG);
}


inline void log_decode_logits_hash(int step, uint64_t hash, int sampled_token,
                                   int forced_token) {
    if (!decode_logits_hash_enabled()) return;
    // A dedicated switch lets an INFO-level A/B compare logits hashes; DEBUG
    // verbosity also enables layer timing, which changes the execution path.
    const bool explicit_request =
        zeromoe::graphcfg::env("ZEROMOE_LOG_DECODE_LOGITS") != nullptr;
    if (explicit_request) {
        LOG_INFO("[TEACHER-FORCE-LOGITS] step=%d sampled_token=%d forced_token=%d fnv64=0x%llx\n",
                 step, sampled_token, forced_token, static_cast<unsigned long long>(hash));
    } else {
        LOG_DEBUG("[TEACHER-FORCE-LOGITS] step=%d sampled_token=%d forced_token=%d fnv64=0x%llx\n",
                  step, sampled_token, forced_token, static_cast<unsigned long long>(hash));
    }
}

// Diagnostic-only teacher-forcing support.  A baseline run can write the
// sampled token sequence with ZEROMOE_GENERATED_TOKEN_FILE; a comparison
// run can then consume that sequence through
// ZEROMOE_TEACHER_FORCE_TOKEN_FILE.  The forward pass still produces and
// dumps its own logits, but the next input token is taken from the reference
// sequence so autoregressive divergence cannot hide a numerical mismatch.
inline void dump_generated_token_if_enabled(int step, int token) {
    static const char *path = zeromoe::graphcfg::env("ZEROMOE_GENERATED_TOKEN_FILE");
    if (!path || !path[0]) {
        return;
    }

    std::ofstream out(path, step == 0 ? std::ios::trunc : std::ios::app);
    if (out) {
        out << token << '\n';
    }
}

inline const std::vector<int> & teacher_force_tokens_if_enabled(int step) {
    // A multi-request diagnostic needs a distinct authoritative token stream
    // per prompt. The original single-file mode remains unchanged.
    static const char *directory = zeromoe::graphcfg::env("ZEROMOE_TEACHER_FORCE_REQUEST_DIR");
    if (directory && directory[0]) {
        static size_t request = 0;
        static std::vector<int> request_tokens;
        if (step == 0) {
            const std::string path = std::string(directory) + "/request-" + std::to_string(request++) + ".tokens";
            std::ifstream in(path);
            if (!in) throw std::runtime_error("cannot open teacher-forced request tokens: " + path);
            request_tokens.clear();
            int token = 0;
            while (in >> token) request_tokens.push_back(token);
            if (request_tokens.empty()) throw std::runtime_error("empty teacher-forced request: " + path);
        }
        return request_tokens;
    }
    static const std::vector<int> tokens = [] {
        std::vector<int> result;
        const char *path = zeromoe::graphcfg::env("ZEROMOE_TEACHER_FORCE_TOKEN_FILE");
        if (!path || !path[0]) {
            return result;
        }

        std::ifstream in(path);
        int token = 0;
        while (in >> token) {
            result.push_back(token);
        }
        return result;
    }();
    return tokens;
}

// token_ids: the S current input token ids that produced hidden_states'
// S rows (one per row, same order) -- needed by DeepSeek-V4 hash-routed MoE
// layers (moe_forward_gguf's ffn_gate_tid2eid lookup, per-token, per-layer
// direct token-id->expert-id table). nullptr/ignored for every other
// family and for non-hash-routed layers within a DeepSeek-V4 file.
extern void layers_forward_gguf(StreamingEngine& engine, RAMSafetyManager& ram_mgr,
                                LockFreePrefetcher& async_io_queue, float* hidden_states, int S, int pos_base,
                                const int* token_ids);
// TEMPORARY DIAGNOSTIC (2026-09-12) -- see g_diag_layer_loop_total_ms's own
// comment in execution_layer.cpp. Accumulates layers_forward_gguf's
// per-layer loop's OWN full wall-clock time (every layer, across the whole
// forward call) so it can be compared directly against the [REQUEST] line's
// wall_ms and against the sum of that line's named PERF_SCOPE buckets.
extern void diag_reset_layer_loop_total();
extern double diag_get_layer_loop_total_ms();
extern double diag_get_attn_call_ms();
extern double diag_get_ffn_call_ms();
extern double diag_get_decode_layer_loop_ms();
extern double diag_get_decode_attn_call_ms();
extern double diag_get_decode_ffn_call_ms();
extern double diag_get_decode_pilot_ms();
extern double diag_get_decode_hc_ms();
extern double diag_get_decode_hc_pre_ms();
extern double diag_get_decode_hc_attn_pre_ms();
extern double diag_get_decode_hc_ffn_pre_ms();
extern double diag_get_decode_hc_post_ms();
extern double diag_get_decode_layer_input_ms();
extern double diag_get_decode_qwen_cpu_graph_ms();
extern double diag_get_decode_qwen_shared_submit_ms();
extern double diag_get_decode_qwen_cpu_offload_wait_ms();
extern double diag_get_decode_qwen_cpu_offload_total_ms();
extern double diag_get_decode_qwen_cpu_offload_fence_wait_ms();
extern double diag_get_decode_qwen_cpu_offload_h2d_ms();
extern double diag_get_decode_qwen_cpu_offload_ring_reuse_wait_ms();
extern uint64_t diag_get_decode_qwen_cpu_offload_cold_slots();
extern uint64_t diag_get_decode_qwen_cpu_offload_worker_calls();
extern uint64_t diag_get_decode_qwen_cpu_offload_worker_successes();
extern uint64_t diag_get_decode_qwen_cpu_offload_worker_failures();
extern uint64_t diag_get_decode_qwen_cpu_offload_fenced_calls();
extern uint64_t diag_get_decode_qwen_cpu_offload_fence_failures();
// TEMPORARY DIAGNOSTIC (2026-09-12) -- phase-by-phase bisection of
// dsv41_attention_gguf's ratio!=0 branch (src/attention_layer.cpp), the
// function g_diag_attn_call_ms proved costs ~20-21s/request. See the
// g_diag_dsv41_* accumulators' own comment there for what each phase
// covers and why the conditional ones (owns_kv/owns_index) also track a
// call count.
extern void diag_reset_dsv41_attn_phases();
extern double diag_get_dsv41_calls();
extern double diag_get_dsv41_qrope_ms();
extern double diag_get_dsv41_kvrope_ms();
extern double diag_get_dsv41_ownskv_ms();
extern double diag_get_dsv41_ownskv_calls();
extern double diag_get_dsv41_indexer_qk_ms();
extern double diag_get_dsv41_indexer_score_ms();
extern double diag_get_dsv41_ownsindex_calls();
extern double diag_get_dsv41_perhead_ms();
extern double diag_get_dsv41_outproj_ms();
extern double diag_get_dsv41_woa_dequant_ms();
extern double diag_get_dsv41_woa_dequant_calls();
// Hyper-Connections (DeepSeek-V4, hyper_connections.cpp) model-level hooks --
// bracket EVERY layers_forward_gguf call, converting the caller's plain
// single-stream hidden_states into engine.hc_stream_buf's multi-stream form
// before the call and back after, so the multi-stream shape never leaks
// past this pair of call sites (see hyper_connections.cpp's own header
// comment). Gated on architecture_config.hc_mult > 1 at each call site --
// a strict no-op (not even called) for every other family.
extern void hc_expand_embedding(StreamingEngine& engine, const float* hidden_states, int S, int D);
// core/dsv41_verify_driver.cpp: teacher-forced DeepSeek-V4.1 multi-token decode diagnostic.
int dsv41_verify_selftest_tokens();
bool dsv41_verify_selftest(StreamingEngine &e, int pos0, const std::vector<int> &forced, int max_new);
extern void hc_collapse_output(StreamingEngine& engine, float* hidden_states, int S, int D);
// Frees the expert-FFN GPU scratch pool's device buffers back to empty --
// see execution_layer.cpp's definition for why this reclaims little in
// practice (expert dispatch is always S=1) but is kept for consistency
// with CudaManager::shrink_dense_scratch, the one that matters (see
// CLAUDE.md's "prefill scratch reclaim" note).
extern void shrink_moe_gpu_scratch();

// Embeds one token: dequantizes token_embd.weight's row `tok` into out[0..D).
// ROOT CAUSE (found this session): both call sites below used to
// reinterpret_cast host_ptr straight to float* and memcpy at a flat
// D*sizeof(float) stride -- correct ONLY if token_embd.weight is F32. It's a
// large [vocab, hidden] matrix that quantization schemes (e.g. Unsloth
// Dynamic) compress just like any other weight, and unlike norm/bias
// tensors it isn't named "*norm*"/"*.bias" so graph_initializer.cpp's
// verify_float_reinterpret_tensors() load-time scan never covered it. A raw
// float reinterpret of non-F32 bytes at the wrong per-row stride produces
// immediate garbage -- this is what made hidden_states 100% NaN from layer
// 0, token 0, in every generation run this session; every downstream
// diagnostic (router weights, expert FFN, YaRN attention, Q3_K's struct
// layout) was correctly reporting a real symptom of THIS.
inline void embed_token(StreamingEngine& engine, int tok, int D, float* out) {
    auto emb_it = engine.resident_layers.find("token_embd.weight");
    if (emb_it == engine.resident_layers.end() || !emb_it->second.host_ptr) {
        std::fill(out, out + D, 0.0f);
        return;
    }
    int rb = row_bytes(emb_it->second.meta.type, D);
    const uint8_t* row_ptr = emb_it->second.host_ptr + (int64_t)tok * rb;
    dequant_row(emb_it->second.meta.type, row_ptr, out, D);
}

// ============================================================
// GLM-5.2 Reasoning State Machine
// Handles <think>...</think> tags in the token stream.
// Reasoning tokens are kept in KV cache but streamed separately.
// ============================================================
enum class GenerationState { Thinking, Outputting };

struct ReasoningParser {
    GenerationState state = GenerationState::Outputting;
    std::string pending;  // partial tag accumulation
    int think_tokens = 0;
    int output_tokens = 0;

    // Returns: 0 = normal output, 1 = thinking content, 2 = tag consumed (don't print)
    int feed(const std::string& token_text) {
        pending += token_text;

        // Check for tag transitions
        if (state == GenerationState::Outputting) {
            size_t pos = pending.find("<think>");
            if (pos != std::string::npos) {
                state = GenerationState::Thinking;
                pending.clear();
                return 2; // tag consumed
            }
            // Partial match detection: if pending ends with partial "<think" prefix
            if (pending.size() < 7 && std::string("<think>").find(pending) == 0) {
                return 2; // wait for more
            }
            pending.clear();
            output_tokens++;
            return 0;
        } else { // Thinking
            size_t pos = pending.find("</think>");
            if (pos != std::string::npos) {
                state = GenerationState::Outputting;
                pending.clear();
                return 2; // tag consumed
            }
            if (pending.size() < 8 && std::string("</think>").find(pending) == 0) {
                return 2; // wait for more
            }
            pending.clear();
            think_tokens++;
            return 1;
        }
    }

    void reset() {
        state = GenerationState::Outputting;
        pending.clear();
        think_tokens = 0;
        output_tokens = 0;
    }
};

class Sampler {
public:
    std::mt19937 rng;
    // Support of the most recent probabilities() call: the ids with non-zero
    // probability. Speculative decoding uses it to touch only the candidates.
    inline static thread_local std::vector<int> last_support;
    // Previous non-zero support per probability buffer: lets a support-driven
    // call clear only what it wrote last time instead of zeroing all V entries.
    inline static thread_local std::unordered_map<const float *, std::vector<int>>
        prev_support;
    Sampler() {
        if (const char *seed = std::getenv("ZEROMOE_SAMPLING_SEED");
            seed && seed[0]) {
            rng.seed(static_cast<unsigned long>(std::strtoul(seed, nullptr, 10)));
        } else {
            rng.seed(std::random_device{}());
        }
    }

    // The distribution sample() draws from: one-hot on the first maximum at
    // temperature <= 0, otherwise softmax(logits / T) truncated to top_p.
    // Shared with speculative decoding so that verified drafts are accepted
    // against exactly the distribution ordinary decoding would sample.
    static void probabilities(std::span<const float> logits, float temperature,
                              float top_p, int top_k,
                              std::vector<float>& probs,
                              const std::vector<int>* support_in = nullptr) {
        int V = logits.size();
        if (temperature <= 0.0f) {
            probs.assign(V, 0.0f);
            const int arg = static_cast<int>(std::distance(
                logits.begin(), std::max_element(logits.begin(), logits.end())));
            probs[arg] = 1.0f;
            last_support.assign(1, arg);
            return;
        }

        const float inv_temp = 1.0f / std::max(temperature, 1e-4f);
        // Reuse per-thread scratch across MTP rows. The 248K-token Qwen head
        // used to allocate and initialize this full ID array on every sample.
        thread_local std::vector<int> indices;
        if (top_k > 0 && top_k < V) {
            // A finite top-k sampler only needs probabilities for its K
            // candidates. Select them from logits before the softmax so we
            // avoid exponentiating and normalizing the rest of a 248K vocab.
            const auto by_logit = [&](int a, int b) {
                if (logits[a] != logits[b]) return logits[a] > logits[b];
                return a < b;
            };
            const int candidate_count = std::min(top_k, V);
            if (support_in &&
                int(support_in->size()) >= std::min(top_k, V)) {
                // Device top-k support: the same candidate set the scan would
                // select, already known. Sorting here keeps the order and tie
                // breaks identical to partial_sort_copy.
                const int n = std::min<int>(candidate_count, int(support_in->size()));
                indices.assign(support_in->begin(), support_in->begin() + n);
                std::sort(indices.begin(), indices.end(), by_logit);
                indices.resize(n);
            } else {
                indices.resize(candidate_count);
                const auto all_ids = std::views::iota(0, V);
                std::partial_sort_copy(all_ids.begin(), all_ids.end(),
                                       indices.begin(), indices.end(), by_logit);
            }

            const float max_logit = logits[indices.front()];
            std::vector<int> *prev = nullptr;
            if (support_in && int(support_in->size()) >= std::min(top_k, V)) {
                // Support-driven call: the buffer is zero outside its previous
                // support, so clear just those entries.
                prev = &prev_support[probs.data()];
                if (probs.size() != size_t(V)) probs.resize(size_t(V), 0.0f);
                for (int id : *prev)
                    if (id >= 0 && id < V) probs[size_t(id)] = 0.0f;
            } else {
                probs.assign(V, 0.0f);
            }
            float sum_probs = 0.0f;
            const int kept_total = int(indices.size());
            for (int i = 0; i < kept_total; ++i) {
                const int id = indices[i];
                probs[id] = std::exp((logits[id] - max_logit) * inv_temp);
                sum_probs += probs[id];
            }
            for (int i = 0; i < kept_total; ++i)
                probs[indices[i]] /= sum_probs;

            int kept = kept_total;
            if (top_p > 0.0f && top_p < 1.0f) {
                float cumulative_prob = 0.0f;
                int keep_count = kept_total;
                for (int i = 0; i < kept_total; ++i) {
                    cumulative_prob += probs[indices[i]];
                    if (cumulative_prob >= top_p) {
                        keep_count = i + 1;
                        break;
                    }
                }
                float new_sum = 0.0f;
                for (int i = 0; i < keep_count; ++i)
                    new_sum += probs[indices[i]];
                for (int i = keep_count; i < kept_total; ++i)
                    probs[indices[i]] = 0.0f;
                for (int i = 0; i < keep_count; ++i)
                    probs[indices[i]] /= new_sum;
                kept = keep_count;
            }
            last_support.assign(indices.begin(), indices.begin() + kept);
            if (prev) prev->assign(indices.begin(), indices.begin() + kept);
            return;
        }

        last_support.clear();
        float max_logit = *std::max_element(logits.begin(), logits.end());
        probs.resize(V);
        float sum_probs = 0.0f;

        for (int i = 0; i < V; ++i) {
            probs[i] = std::exp((logits[i] - max_logit) * inv_temp);
            sum_probs += probs[i];
        }
        for (int i = 0; i < V; ++i) probs[i] /= sum_probs;

        if (top_p > 0.0f && top_p < 1.0f) {
            indices.resize(V);
            std::iota(indices.begin(), indices.end(), 0);

            // The Qwen vocabulary has 248K entries, but top-p usually reaches
            // its mass in a small prefix. Sorting every token for every
            // sampled MTP step dominates decode time. Grow the sorted prefix
            // until it contains the full top-p mass; partial_sort guarantees
            // that prefix is the same descending probability order each time.
            const auto by_probability = [&](int a, int b) {
                if (probs[a] != probs[b]) return probs[a] > probs[b];
                return a < b;
            };
            int prefix = std::min(V, 64);
            int keep_count = V;
            while (true) {
                std::partial_sort(indices.begin(), indices.begin() + prefix,
                                  indices.end(), by_probability);
                float cumulative_prob = 0.0f;
                bool reached_top_p = false;
                for (int i = 0; i < prefix; ++i) {
                    cumulative_prob += probs[indices[i]];
                    if (cumulative_prob >= top_p) {
                        keep_count = i + 1;
                        reached_top_p = true;
                        break;
                    }
                }
                if (reached_top_p || prefix == V) break;
                prefix = std::min(V, prefix * 2);
            }

            float new_sum = 0.0f;
            for (int i = keep_count; i < V; ++i) probs[indices[i]] = 0.0f;
            for (int i = 0; i < keep_count; ++i) new_sum += probs[indices[i]];
            for (int i = 0; i < keep_count; ++i) probs[indices[i]] /= new_sum;
        }
    }

    int sample(std::vector<float>& logits, float temperature, float top_p,
               int top_k) {
        int V = logits.size();
        if (temperature <= 0.0f) {
            return std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
        }
        std::vector<float> probs;
        probabilities(std::span<const float>(logits), temperature, top_p,
                      top_k, probs);

        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float target = dist(rng);
        float cdf = 0.0f;
        for (int i = 0; i < V; ++i) {
            if (probs[i] > 0.0f) {
                cdf += probs[i];
                if (cdf >= target) return i;
            }
        }
        // Every prob ended up non-positive (typically NaN propagated in from
        // corrupted logits, since NaN comparisons are always false and skip
        // the loop body above entirely). Previously silent — always returned
        // the same fixed index (V-1), indistinguishable from a real sampling
        // decision, which reads as "the model produced bad output" instead
        // of "something upstream is broken". Loud now; see the [SAMPLER]
        // logits-corruption check in generate_text (generation_loop.hpp) for
        // the earlier, more specific diagnostic.
        LOG_ERROR("[SAMPLER] All %d probabilities were non-positive (NaN or "
                  "<=0) -- falling back to a fixed index (V-1). This is NOT a "
                  "real sampling decision.\n", V);
        return V - 1;
    }
};

// Keep the historical default unchanged, but allow controlled benchmark runs
// to match another runtime's sampling policy.  In particular, applying a
// 1.3 penalty to the prompt's special tokens can change the very first decode
// token, so it must not be silently mixed into a llama.cpp parity comparison.
// This is intentionally an environment override rather than a model-wide
// default/config change: existing models retain exactly the old behavior.
// Fills one zeromoe::stats::RequestStats for the request and publishes it when the request leaves generate_text(),
// by any path. A request that returns early (error, refused graph) is published with status "error".
struct RequestStatsScope {
    zeromoe::stats::RequestStats s;
    std::chrono::high_resolution_clock::time_point start = std::chrono::high_resolution_clock::now();
    explicit RequestStatsScope(const std::string &family) {
        auto &sink = zeromoe::stats::Sink::instance();
        sink.take_notes();  // drop notes left by startup work; only this request's notes belong in its record
        s.seq = sink.next_seq();
        s.start_unix_ms = zeromoe::stats::unix_ms_now();
        s.model = sink.model();
        s.family = family;
    }
    ~RequestStatsScope() {
        if (auto *live = zeromoe::live::channel()) live->set_phase(zeromoe::live::Phase::Idle);
        auto &sink = zeromoe::stats::Sink::instance();
        if (s.total_ms < 0)
            s.total_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - start).count();
        s.end_unix_ms = zeromoe::stats::unix_ms_now();
        s.extra = sink.take_notes();
        const std::string json = sink.publish(s);
        LOG_INFO("[STATS] %s\n", json.c_str());
    }
    RequestStatsScope(const RequestStatsScope &) = delete;
    RequestStatsScope &operator=(const RequestStatsScope &) = delete;
};

inline void generate_text(StreamingEngine& engine, RAMSafetyManager& ram_mgr, GGUFTokenizer& tokenizer,
                   LockFreePrefetcher& prefetcher,
                   const std::vector<int>& prompt_ids, int max_new_tokens, int eos_id,
                   float temperature = 0.7f, float top_p = 0.90f, int top_k = 0,
                   float repeat_penalty = 1.0f,
                   GenerationControl *control = nullptr) {
    auto cancelled = [&] {
        const bool stop = g_shutdown_requested.load(std::memory_order_relaxed) ||
                          (control && control->cancelled());
        if (stop && control) control->interrupted = true;
        return stop;
    };
    if (cancelled()) return;
    const bool dsv41_prefill_cache_handoff =
        engine.family_ops.family == ModelFamily::DeepSeek_V41 &&
        engine.dsv41_strategy_test_isolation &&
        engine.qwen_ram_preload_all_experts && !engine.route_freq.empty();
    std::vector<uint64_t> dsv41_route_freq_before;
    if (dsv41_prefill_cache_handoff) {
        dsv41_route_freq_before.resize(engine.route_freq.size());
        for (size_t i = 0; i < engine.route_freq.size(); ++i)
            dsv41_route_freq_before[i] =
                engine.route_freq[i].load(std::memory_order_relaxed);
    }
    engine.qwen4exp_full_graph_failure.clear();
    int max_ctx = prompt_ids.size() + max_new_tokens;
    engine.request_end = max_ctx;
    ram_mgr.calculate_safe_cache_capacity(engine, max_ctx);

    // Benchmark-only mode: max_new_tokens is normally an upper bound because
    // EOS/turn-boundary tokens terminate generation early. For controlled
    // throughput comparisons, allow the caller to request exactly the full
    // configured decode length in both plain and MTP modes. This is opt-in and
    // leaves normal inference behavior unchanged.
    const bool ignore_eos = engine.ignore_eos;
  const bool bench_silent = control || [] {
        const char *env = zeromoe::graphcfg::env("ZEROMOE_BENCH_SILENT");
        return env && env[0] == '1';
    }();
const bool token_loop_diag_enabled =
    Logger::instance().would_log(LogLevel::DEBUG);
    if (ignore_eos) {
        LOG_STREAM_INFO() << "[GENERATION] --ignore-eos: "
                             "EOS/stop tokens will not end this bounded decode\n";
    }
    if (bench_silent) {
        LOG_STREAM_INFO() << "[BENCH] ZEROMOE_BENCH_SILENT=1: token text output, "
                             "per-token VRAM sampling, and token diagnostics are disabled\n";
    }

    // TEMPORARY DIAGNOSTIC (2026-09-12, deepseek-v41-decode-speed-session):
    // bisecting the confirmed ~35-50% [REQUEST]-wall-vs-named-buckets gap
    // (present in both prefill and decode, ruled OUT: HC-drain hooks --
    // measured microseconds via [QWEN4EXP-DRAIN], and Sampler::sample's
    // O(V log V) sort -- temperature=0.0 takes the cheap max_element path).
    // Remaining candidates measured directly below instead of guessed at:
    // lm-head norm+proj+NaN-scan+repetition-penalty, and log_vram_usage's
    // per-token cudaSetDevice+cudaMemGetInfo (runs unconditionally every
    // token regardless of log level -- only the string format is
    // LOG_DEBUG-gated, the CUDA calls are not). Remove once the real
    // source is found and fixed.
    double diag_lmhead_ms = 0.0, diag_vramlog_ms = 0.0, diag_vramlog_ms_prev = 0.0;
    // TEMPORARY DIAGNOSTIC (2026-09-12) -- reset layers_forward_gguf's
    // per-layer-loop wall-clock accumulator once per request, so the total
    // printed alongside [REQUEST] below reflects only THIS request's
    // prefill call plus all of its decode-step calls. See
    // g_diag_layer_loop_total_ms's own comment (execution_layer.cpp).
    diag_reset_layer_loop_total();
    // TEMPORARY DIAGNOSTIC (2026-09-12) -- reset dsv41_attention_gguf's
    // per-phase accumulators once per request too, same rationale as
    // diag_reset_layer_loop_total() above. See g_diag_dsv41_* comment
    // (attention_layer.cpp). No-op (extra function call only) for every
    // non-DeepSeek-V4.1 family, since the accumulators are only ever
    // incremented from inside dsv41_attention_gguf's ratio!=0 branch.
    diag_reset_dsv41_attn_phases();
    // TEMPORARY DIAGNOSTIC (2026-09-12) -- t_hc_hooks/t_layer_input_hook are
    // real PerfCounters atomics but are NOT part of Snapshot/print_summary's
    // per-request accounting (only ever printed as whole-session totals by
    // dump_report's "Per-layer hooks:" line) -- captured here by hand so
    // this request's own share is visible alongside the other diagnostics.
    double diag_hc_hooks_start = perf().t_hc_hooks.load();
    double diag_layer_input_hook_start = perf().t_layer_input_hook.load();

    // Snapshot for the whole-request latency breakdown, printed when this
    // request finishes (see bottom of function).
    auto request_snap_start = perf().snapshot();
    auto request_wall_start = std::chrono::high_resolution_clock::now();
    RequestStatsScope stats_scope(engine.family_ops.graph_model ? engine.family_ops.graph_model->name() : "");
    zeromoe::live::Channel *const live = zeromoe::live::channel();
    if (live) live->begin_request(stats_scope.s.seq, (int)prompt_ids.size());

    // ---- Prompt (prefix) state cache -------------------------------------
    // Restricted to the two families whose carried state is fully enumerated
    // in StreamingEngine::PromptStateCache. Anything else re-prefills as
    // before: a family with carried state we have NOT enumerated would
    // silently produce wrong output, not fail, so the default is to refuse.
    const ModelFamily pc_fam = detect_model_family(engine.model_file);
    const bool pc_supported = (pc_fam == ModelFamily::Qwen4Exp ||
                               pc_fam == ModelFamily::GLM5NEXT);
    auto pc_save = [&](const std::vector<int>& toks) {
        // The live GLM5NEXT recurrent matrix normally remains on CUDA across
        // every KDA layer call. Snapshot it once before copying prompt state
        // into the host-side prefix cache.
        sync_glm5next_kda_gpu_states(engine);
        auto& pc = engine.prompt_state_cache;
        pc.tokens = toks;
        pc.recur_state = engine.qwen4exp_recur_state;
        pc.conv_history = engine.qwen4exp_conv_history;
        pc.ple_conv_history = engine.qwen4exp_ple_conv_history;
        pc.ple_tok_hist = engine.qwen4exp_ple_tok_hist;
        pc.ple_next_pos = engine.qwen4exp_ple_next_pos;
        pc.glm_recur_state = engine.glm5next_recur_state;
        pc.glm_conv_history = engine.glm5next_conv_history;
        pc.valid = true;
    };
    auto pc_restore = [&]() {
        const auto& pc = engine.prompt_state_cache;
        engine.qwen4exp_recur_state = pc.recur_state;
        engine.qwen4exp_conv_history = pc.conv_history;
        engine.qwen4exp_ple_conv_history = pc.ple_conv_history;
        engine.qwen4exp_ple_tok_hist = pc.ple_tok_hist;
        engine.qwen4exp_ple_next_pos = pc.ple_next_pos;
        engine.glm5next_recur_state = pc.glm_recur_state;
        engine.glm5next_conv_history = pc.glm_conv_history;
        // The restored host vectors are now authoritative; the next KDA call
        // must seed its device-resident matrix from them.
        invalidate_glm5next_kda_gpu_states(engine);
    };

    // A hit needs the cached tokens to be a STRICT prefix of this prompt:
    // only the end-of-prompt state was retained, so an earlier divergence is
    // unusable, and at least one token must remain to produce logits from.
    int pc_reuse = 0;
    if (engine.prompt_cache && pc_supported && engine.prompt_state_cache.valid) {
        const auto& ct = engine.prompt_state_cache.tokens;
        // <= not <: an EXACT repeat (ct.size()==N) is the benchmark case and
        // is handled by replaying the stored last hidden row instead of
        // running a zero-token forward pass.
        if (!ct.empty() && ct.size() <= prompt_ids.size() &&
            std::equal(ct.begin(), ct.end(), prompt_ids.begin()) &&
            !engine.prompt_state_cache.last_hidden.empty())
            pc_reuse = (int)ct.size();
    }
    if (engine.prompt_cache && !pc_supported)
        LOG_STREAM_WARN() << "[PROMPT-CACHE] disabled: this model family's carried "
                             "recurrent/conv state is not enumerated in "
                             "PromptStateCache -- reusing it could silently corrupt output.\n";
    if (pc_reuse > 0) {
        pc_restore();
        LOG_STREAM_INFO() << "[PROMPT-CACHE] hit: reusing " << pc_reuse << " of "
                          << prompt_ids.size() << " prompt token(s); prefilling "
                          << (prompt_ids.size() - pc_reuse) << "\n";
        std::cout << "\n[Prompt cache] reusing " << pc_reuse << "/" << prompt_ids.size()
                  << " tokens" << std::flush;
        perf().n_prompt_cache_hits.fetch_add(1, std::memory_order_relaxed);
        perf().n_prompt_cache_tokens_reused.fetch_add((uint64_t)pc_reuse, std::memory_order_relaxed);
    } else if (engine.prompt_cache && pc_supported) {
        perf().n_prompt_cache_misses.fetch_add(1, std::memory_order_relaxed);
    }
    if (control) control->cached_tokens = pc_reuse;

    std::vector<int> sequence = prompt_ids;
    Sampler sampler;
    int D = engine.model_file.architecture_config.hidden;
    int V = engine.model_file.architecture_config.vocab;
    const size_t pc_n_new = prompt_ids.size() - (size_t)pc_reuse;

    // The model/cache allocations are not the only host consumers during a
    // request.  Prompt hidden rows, decode buffers, sampler work arrays, and
    // the layer scratch vectors are ordinary STL allocations, so they do not
    // individually pass through the RAM-slab allocator.  Reserve a bounded
    // request envelope before creating them; MTP takes a second, more exact
    // transient reservation while it is running.  This keeps both paths
    // inside host_ram_gb without charging prompt_hidden twice in MTP.
    size_t request_bytes = 0;
    bool request_size_overflow = false;
    const auto add_request_bytes = [&](size_t elems, size_t elem_bytes) {
        if (request_size_overflow ||
            elems > std::numeric_limits<size_t>::max() / elem_bytes) {
            request_size_overflow = true;
            return;
        }
        const size_t bytes = elems * elem_bytes;
        if (bytes > std::numeric_limits<size_t>::max() - request_bytes)
            request_size_overflow = true;
        else
            request_bytes += bytes;
    };
    // Pass matrix dimensions separately so the size check also covers the
    // rows*columns multiplication itself.  The request envelope is the last
    // line of defence before ordinary STL vectors are constructed; an
    // invalid/overflowed model shape must fail closed rather than wrap to a
    // tiny allocation and bypass host_ram_gb.
    const auto add_request_matrix = [&](size_t rows, size_t cols) {
        if (rows == 0 || cols == 0) return;
        if (request_size_overflow ||
            cols > std::numeric_limits<size_t>::max() / sizeof(float) ||
            rows > std::numeric_limits<size_t>::max() /
                         (cols * sizeof(float))) {
            request_size_overflow = true;
            return;
        }
        add_request_bytes(rows * cols, sizeof(float));
    };
    add_request_matrix(std::max<size_t>(1, pc_n_new), (size_t)D);
    add_request_matrix(2, (size_t)D); // decode hidden + normed
    add_request_matrix(3, (size_t)V); // logits + sampler probs/index room
    constexpr size_t kRequestScratchMargin = 512ull * 1024ull * 1024ull;
    if (request_bytes > std::numeric_limits<size_t>::max() -
                            kRequestScratchMargin)
        request_size_overflow = true;
    else
        request_bytes += kRequestScratchMargin;
    if (request_size_overflow ||
        !MemoryGuard::try_reserve_host_bytes(request_bytes)) {
        LOG_STREAM_WARN() << "[MEM-GUARD] request host envelope refused: need ~"
                          << (request_size_overflow ? -1.0
                                                     : (double)request_bytes / 1.0e9)
                          << " GB, reserved="
                          << (double)MemoryGuard::reserved_host_bytes() / 1.0e9
                          << " GB, budget="
                          << (double)MemoryGuard::host_budget_bytes() / 1.0e9
                          << " GB; request not started\n";
        return;
    }
    struct RequestHostReservation {
        size_t bytes;
        ~RequestHostReservation() { MemoryGuard::release_host_bytes(bytes); }
    } request_host_reservation{request_bytes};

    // Measure draft acceptance while ordinary decode remains the output authority.
    const bool inkling_draft_active = !engine.inkling_draft_checkpoint.empty() &&
        engine.family_ops.family == ModelFamily::Inkling2Loop &&
        engine.model_file.architecture_config.n_layers == 48 &&
        temperature <= 0.0f && repeat_penalty == 1.0f && pc_reuse == 0 &&
        !engine.mtp_enabled && std::getenv("ZEROMOE_TEACHER_FORCE_TOKEN_FILE") == nullptr;
    // Exact sequential draft-follow: the draft only supplies tokens to compare,
    // while every emitted token is still the one-token target argmax. It cannot
    // diverge and costs only the draft.
    if (inkling_draft_active)
        LOG_INFO("[INKLING-DRAFT] exact sequential draft-follow: every emitted "
                 "token is the one-token target argmax\n");
    const auto prior_tap_request = engine.spec_tap_request;
    struct InklingTapRestore {
        StreamingEngine &engine;
        const zeromoe::spec::TapRequest &prior;
        bool active;
        ~InklingTapRestore() { if (active) engine.spec_tap_request = prior; }
    } inkling_tap_restore{engine, prior_tap_request, inkling_draft_active};
    if (inkling_draft_active) {
        const auto &layers = inkling2::SmallDraftCheckpoint::target_layers;
        engine.spec_tap_request.layers.assign(layers.begin(), layers.end());
        engine.spec_tap_request.window = std::max(static_cast<int>(prompt_ids.size()),
                                                  inkling2::SmallDraftCheckpoint::block_size);
        engine.spec_taps = {};
    }

    if (engine.family_ops.family == ModelFamily::DeepSeek_V41) {
        engine.dsv41_prefill_prompt_end = static_cast<int64_t>(prompt_ids.size());
        engine.dsv41_prefill_resume_floor = 0;
    }

    // Embed the prompt tokens
    std::vector<float> hidden_states(pc_n_new * D, 0.0f);
    std::vector<float> logits(V);
    engine.qwen4exp_full_graph_logits_ready = false;
    auto emb_it = engine.resident_layers.find("token_embd.weight");
    if (emb_it != engine.resident_layers.end() && emb_it->second.host_ptr) {
        LOG_STREAM_INFO() << "[EMBED] token_embd.weight type=" << (unsigned)emb_it->second.meta.type
                           << " (" << gpu_type_name(emb_it->second.meta.type) << ")\n";
        for (size_t t = 0; t < pc_n_new; ++t) {
            if (cancelled()) return;
            int tok = prompt_ids[(size_t)pc_reuse + t];
            if (tok >= 0 && tok < V) {
                embed_token(engine, tok, D, hidden_states.data() + t * D);
            }
        }
    } else {
        LOG_STREAM_WARN() << "[WARN] token_embd.weight not loaded — cannot embed tokens.\n";
        return;
    }
    // Definitively answers "is embedding the source" -- if this is clean,
    // corruption enters somewhere inside layer 0's own attention computation
    // (mla_attention_absorbed_gguf), which currently has zero diagnostics.
    check_hidden_finite("post-embedding (pre-layers)", hidden_states.data(), hidden_states.size());

    if (D == 0 || V == 0) {
        LOG_STREAM_WARN() << "[WARN] Architecture not configured (D=" << D << " V=" << V << ") — aborting generation.\n";
        return;
    }

    // llama.cpp builds its complete model graph before entering the measured
    // prefill.  The prompt IDs are needed only by Qwen's PLE path; graph
    // construction and static weight upload are outside PERF_START.
    // llama.cpp-compatible -ub 1 selects the exact S=1 prefill parity path.
    const bool unbatched_prefill = engine.prefill_batch_tokens == 1;
    const FullGraphModel *graph_model = engine.family_ops.graph_model;
    // Greedy plain decode reads back one token id instead of the full logits
    // when the graph supports it and nothing needs the logits on the host.
    int32_t device_argmax_slot = -1;
    const bool device_argmax_ok = graph_model && temperature <= 0.0f && repeat_penalty == 1.0f &&
        graph_model->supports_device_argmax(engine) && !decode_logits_hash_enabled() &&
        decode_logits_dump_path().empty();
    // Tokens run as one batch through the prefill forward below. A family whose prefill graph has
    // bounded buffers (max_prefill_tokens) runs only the first N tokens through the graph and the
    // rest as S=1 steps; it applies only once the graph actually built, so a failed build keeps
    // the whole-prompt fallback.
    auto supports_continuation_for_tail = [](const FullGraphModel *m, const StreamingEngine &e) {
        return m && m->supports_prefill_continuation(e);
    };
    size_t pc_n_batched = pc_n_new;
    int pc_graph_cap = 0;
    // DeepSeek Engram rows of the chunks after the first, read in the background while the first chunk computes.
    struct EngramPrefetchJoin {
        std::thread t;
        ~EngramPrefetchJoin() { if (t.joinable()) t.join(); }
    } engram_prefetch;
    // The KV/state caches hold engine.max_t positions (the config's context_size). A longer prompt would write past them,
    // so it is refused here with the value to raise instead of being run.
    if (engine.max_t > 0 && prompt_ids.size() + 1 > (size_t)engine.max_t) {
        LOG_STREAM_ERROR() << "[PREFILL] the prompt has " << prompt_ids.size() << " tokens but the configured context_size "
                           << "holds " << engine.max_t << " positions; raise context_size in the config (the KV/state "
                           << "caches are sized from it). Refusing the request.\n";
        if (!bench_silent)
            std::cerr << "\n[ERROR] prompt of " << prompt_ids.size() << " tokens exceeds context_size="
                      << engine.max_t << "; raise context_size in the config\n";
        return;
    }
    if (pc_n_new > 1 && pc_reuse == 0 && !unbatched_prefill &&
        graph_model &&
        graph_model->enabled(engine, ModelGraphPhase::Prefill)) {
        size_t pc_n_graph = pc_n_new;
        int cap = graph_model->max_prefill_tokens(engine);
        if (cap > 1 && (size_t)cap < pc_n_new) {
            pc_n_graph = (size_t)cap;
            // A tail smaller than the family's minimum batch would be stepped one token at a time (2083 tokens at a batch
            // of 2048: 35 stepped tokens, 14.3 s instead of ~10 s); shorten the first batch so the tail is a real batch.
            const size_t min_tail = (size_t)std::max(8, graph_model->min_prefill_batch());
            if (supports_continuation_for_tail(graph_model, engine) && pc_n_new - pc_n_graph < min_tail &&
                pc_n_new > min_tail + 64)
                pc_n_graph = ((pc_n_new - min_tail) / 8) * 8;
        }
        auto build_first = [&]() {
            const ModelGraphRequest request{
                ModelGraphPhase::Prefill,
                (int)pc_n_graph,
                (int)pc_reuse,
                prompt_ids.data() + pc_reuse,
                nullptr,
            };
            return graph_model->build(engine, request);
        };
        bool graph_built = build_first();
        // A batch whose workspace does not fit is retried at half the size while the family can continue a prompt
        // from its earlier chunk; the remaining chunks then use the smaller size too.
        int halvings = 0;
        const int min_batch = std::max(8, graph_model->min_prefill_batch());
        while (!graph_built && pc_n_graph > (size_t)min_batch && ++halvings <= 6 &&
               (graph_model->supports_prefill_continuation(engine) ||
                graph_model->suggested_prefill_batch(engine) >= min_batch)) {
            const int hint = graph_model->suggested_prefill_batch(engine);
            pc_n_graph = (hint >= min_batch && (size_t)hint < pc_n_graph) ? (size_t)hint
                                                                           : std::max<size_t>(min_batch, ((pc_n_graph / 2) / 8) * 8);
            cap = (int)pc_n_graph;
            LOG_STREAM_INFO() << "[PREFILL] graph declined; retrying with a batch of " << pc_n_graph << " tokens\n";
            // The declined build may have recorded a required-graph failure; a smaller batch that builds supersedes it.
            engine.qwen4exp_full_graph_failure.clear();
            graph_built = build_first();
        }
        pc_graph_cap = cap;
        // An explicitly requested DeepSeek graph must fail visibly.
        if (!engine.qwen4exp_full_graph_failure.empty())
            return;
        if (!graph_built &&
            (engine.qwen4exp_full_graph_required || graph_model->graph_only())) {
            // Smaller batches were tried above (memory); the layered forward cannot take over here: with the graph-only
            // expert placement it finds no staged expert blocks and would silently drop their tokens.
            engine.qwen4exp_full_graph_failure =
                std::string(graph_model->name()) + " prefill graph construction failed";
            LOG_ERROR("[GRAPH-POLICY] %s even with the smallest batch; aborting request\n",
                      engine.qwen4exp_full_graph_failure.c_str());
            return;
        }
        if (graph_built) {
            pc_n_batched = pc_n_graph;
            // The first chunk's build has read its own Engram rows; a later chunk's build would read its rows on the
            // prefill's critical path (0.6 s per 8K chunk). Start them now, into the shared row cache.
            if (engine.family_ops.family == ModelFamily::DeepSeek_V41 && engine.cluster_layer_hi == 0 &&
                pc_reuse + pc_n_graph < prompt_ids.size())
                deepseek41_engram_prefetch_prompt(engine, 0, engine.model_file.architecture_config.n_layers,
                                                  prompt_ids, engram_prefetch.t,
                                                  static_cast<int>(pc_reuse + pc_n_graph));
        } else if (!bench_silent) {
            std::cerr << "\n[WARN] prefill graph declined (see the engine log); falling back to the "
                         "legacy whole-prompt prefill, which is much slower for long prompts\n";
        }
    } else if (engine.qwen4exp_full_graph_required && pc_n_new > 1 &&
               !unbatched_prefill && pc_reuse == 0) {
        engine.qwen4exp_full_graph_failure =
            "prefill graph operation is unavailable or disabled";
        LOG_ERROR("[QWEN4EXP-GRAPH-POLICY] %s; aborting request\n",
                  engine.qwen4exp_full_graph_failure.c_str());
        return;
    }

    log_prompt_tokens_if_enabled(engine.log_prompts_dir, prompt_ids);
    if (!bench_silent) {
        std::cout << "\n[Prefill] Processing " << prompt_ids.size() << " tokens..." << std::flush;
    }
    // Brackets the SAME window PERF_START(prefill)/PERF_END(prefill, ...)
    // measures, reusing the exact Snapshot/operator-/print_summary
    // machinery the whole-REQUEST line already uses (request_snap_start
    // below) -- gives a full attn=/gpu=/disk=/ram_scan=/etc. breakdown
    // scoped to ONLY this prefill call, not the whole request. Added
    // specifically because Phase 2 (prefill_warm/opportunistic-promotion
    // tuning) turned out to cost well under 1s while "Prefill (whole
    // pass)" stayed ~19s -- meaning most of prefill's own wall time was
    // going somewhere never actually broken down (attention? real disk
    // wait? GPU dispatch?), and guessing further at VRAM-placement timing
    // without that breakdown was no longer well-founded. See CLAUDE.md.
    auto prefill_snap_start = perf().snapshot();
    // A block drafter consumes the trunk's captured layer outputs of every prompt position.
    if (engine.dflash2_enabled && engine.family_ops.family == ModelFamily::GLM5NEXT)
        engine.glm_feature_rows.assign(prompt_ids.size() * (size_t)D * engine.glm_feature_layers.size(), 0.0f);
    PERF_START(prefill);
    engine.qwen4exp_mtp_prefetch_requested =
        !unbatched_prefill && engine.mtp_enabled && engine.mtp_graph_native &&
        engine.family_ops.family == ModelFamily::Qwen4Exp && pc_reuse == 0 &&
        !prompt_ids.empty() && pc_n_new == prompt_ids.size();
    // Hyper-Connections (DeepSeek-V4): expand into engine.hc_stream_buf
    // before, collapse back into hidden_states after -- see
    // hc_expand_embedding/hc_collapse_output's own declarations above.
    bool hc_active = engine.model_file.architecture_config.hc_mult > 1;
    if (pc_n_new == 0) {
        // Exact repeat: every layer's state is already exactly what it was at
        // the end of this same prompt, so there is no token left to process --
        // replay the stored final hidden row. Bit-identical by construction.
        hidden_states.assign(engine.prompt_state_cache.last_hidden.begin(),
                             engine.prompt_state_cache.last_hidden.end());
    } else {
        // A physical batch size of 1 runs each prompt token through the
        // existing S==1 path. This preserves recurrent/KV update order while
        // avoiding batched HC projection and activation-quantization kernels.
        if (unbatched_prefill && pc_n_new > 1) {
            LOG_STREAM_INFO() << "[PREFILL] unbatched parity mode: "
                              << pc_n_new << " x S=1 forward calls\n";
            for (size_t t = 0; t < pc_n_new; ++t) {
                if (cancelled()) return;
                float *row = hidden_states.data() + t * (size_t)D;
                if (hc_active)
                    hc_expand_embedding(engine, row, 1, D);
                // pos_base = pc_reuse + t: cached-prefix KV rows remain in
                // place and each prompt token advances the recurrent state.
                if (pc_fam == ModelFamily::Inkling2Loop) {
                    engine.qwen4exp_full_graph_logits_target = logits.data();
                    engine.qwen4exp_full_graph_logits_target_size = V;
                }
                layers_forward_gguf(engine, ram_mgr, prefetcher, row, 1,
                                    pc_reuse + (int)t,
                                    prompt_ids.data() + pc_reuse + t);
                if (pc_fam == ModelFamily::Inkling2Loop) {
                    engine.qwen4exp_full_graph_logits_target = nullptr;
                    engine.qwen4exp_full_graph_logits_target_size = 0;
                }
                if (!engine.qwen4exp_full_graph_failure.empty())
                    return;
                if (hc_active && !engine.full_graph_output_ready && !engine.qwen4exp_full_graph_output_ready &&
                    !engine.glm5next_full_graph_output_ready &&
                    !engine.deepseek_v4_full_graph_output_ready)
                    hc_collapse_output(engine, row, 1, D);
                engine.full_graph_output_ready = false;
                engine.qwen4exp_full_graph_output_ready = false;
                engine.glm5next_full_graph_output_ready = false;
                engine.deepseek_v4_full_graph_output_ready = false;
            }
        } else {
            if (hc_active)
                hc_expand_embedding(engine, hidden_states.data(), (int)pc_n_batched, D);
            // pos_base = pc_reuse: the reused prefix's dense KV rows are already in
            // place (position-indexed and untouched since they were written), so the
            // causal attention below still sees the full context.
            engine.qwen4exp_full_graph_logits_target = logits.data();
            engine.qwen4exp_full_graph_logits_target_size = V;
            layers_forward_gguf(engine, ram_mgr, prefetcher, hidden_states.data(), pc_n_batched,
                                pc_reuse, prompt_ids.data() + pc_reuse);
            engine.qwen4exp_full_graph_logits_target = nullptr;
            engine.qwen4exp_full_graph_logits_target_size = 0;
            if (!engine.qwen4exp_full_graph_failure.empty())
                return;
            if (hc_active && !engine.full_graph_output_ready && !engine.qwen4exp_full_graph_output_ready &&
                !engine.glm5next_full_graph_output_ready &&
                !engine.deepseek_v4_full_graph_output_ready)
                hc_collapse_output(engine, hidden_states.data(), (int)pc_n_batched, D);
            engine.full_graph_output_ready = false;
            engine.qwen4exp_full_graph_output_ready = false;
            engine.glm5next_full_graph_output_ready = false;
            engine.deepseek_v4_full_graph_output_ready = false;

            if (live) live->prompt_progress(pc_reuse + (int)pc_n_batched, pc_reuse);

            // Tokens beyond the bounded graph batch: the same S=1 steps the unbatched parity mode
            // uses (the decode graph reads the KV/recurrent state the batched part just wrote).
            // Further chunks through the graph while the family can continue from the state the previous chunk left;
            // whatever it declines (context beyond the sparse top-k, a failed build) is stepped below.
            if (pc_n_batched < pc_n_new && graph_model &&
                graph_model->supports_prefill_continuation(engine)) {
                const int cap = std::max(1, pc_graph_cap > 0 ? pc_graph_cap : graph_model->max_prefill_tokens(engine));
                while (pc_n_batched < pc_n_new) {
                    if (cancelled()) return;
                    const size_t remaining = pc_n_new - pc_n_batched;
                    size_t take = std::min<size_t>((size_t)cap, remaining);
                    // Keep the last chunk at 64+ tokens (smaller graph batches take the slow cold-expert path) and every
                    // boundary a multiple of 8 (the indexer's pooling blocks).
                    const int min_chunk = std::max(8, graph_model->min_prefill_batch());
                    if (remaining > (size_t)cap && remaining - (size_t)cap < (size_t)min_chunk)
                        take = ((remaining - (size_t)min_chunk) / 8) * 8;
                    int n = (int)take;
                    if (n < min_chunk)
                        break;
                    const int pos = pc_reuse + (int)pc_n_batched;
                    const ModelGraphRequest request{ModelGraphPhase::Prefill, n, pos,
                                                    prompt_ids.data() + pos, nullptr};
                    int n_run = n;
                    ModelGraphRequest run_request = request;
                    if (!graph_model->build(engine, request)) {
                        // The free memory moved since the first batch: retry once with the size the family now suggests.
                        const int hint = graph_model->suggested_prefill_batch(engine);
                        if (hint < min_chunk || hint >= n)
                            break;
                        n_run = hint;
                        run_request = ModelGraphRequest{ModelGraphPhase::Prefill, n_run, pos, prompt_ids.data() + pos, nullptr};
                        if (!graph_model->build(engine, run_request))
                            break;
                        pc_graph_cap = n_run;
                    }
                    n = n_run;
                    float *rows = hidden_states.data() + pc_n_batched * (size_t)D;
                    if (hc_active)
                        hc_expand_embedding(engine, rows, n, D);
                    // Every chunk or step publishes its logits: the last one is the prompt's. A graph that did not run must
                    // not leave the previous chunk's logits marked ready.
                    engine.qwen4exp_full_graph_logits_ready = false;
                    engine.qwen4exp_full_graph_logits_target = logits.data();
                    engine.qwen4exp_full_graph_logits_target_size = V;
                    layers_forward_gguf(engine, ram_mgr, prefetcher, rows, n, pos, prompt_ids.data() + pos);
                    engine.qwen4exp_full_graph_logits_target = nullptr;
                    engine.qwen4exp_full_graph_logits_target_size = 0;
                    if (!engine.qwen4exp_full_graph_failure.empty())
                        return;
                    const bool graph_ran = engine.full_graph_output_ready || engine.glm5next_full_graph_output_ready ||
                                           engine.qwen4exp_full_graph_output_ready ||
                                           engine.deepseek_v4_full_graph_output_ready;
                    if (hc_active && !graph_ran)
                        hc_collapse_output(engine, rows, n, D);
                    engine.full_graph_output_ready = false;
                    engine.qwen4exp_full_graph_output_ready = false;
                    engine.glm5next_full_graph_output_ready = false;
                    engine.deepseek_v4_full_graph_output_ready = false;
                    pc_n_batched += (size_t)n; // the chunk is done either way (layered path advances state too)
                    if (live) live->prompt_progress(pc_reuse + (int)pc_n_batched, pc_reuse);
                    if (!graph_ran)
                        break;
                }
            }
            if (pc_n_batched < pc_n_new) {
                LOG_STREAM_INFO() << "[PREFILL] graph batch covers the first " << pc_n_batched
                                  << " tokens; stepping the remaining "
                                  << (pc_n_new - pc_n_batched) << " one token at a time\n";
                for (size_t t = pc_n_batched; t < pc_n_new; ++t) {
                    if (cancelled()) return;
                    float *row = hidden_states.data() + t * (size_t)D;
                    if (hc_active)
                        hc_expand_embedding(engine, row, 1, D);
                    // Every chunk or step publishes its logits: the last one is the prompt's. A graph that did not run must
                    // not leave the previous chunk's logits marked ready.
                    engine.qwen4exp_full_graph_logits_ready = false;
                    engine.qwen4exp_full_graph_logits_target = logits.data();
                    engine.qwen4exp_full_graph_logits_target_size = V;
                    layers_forward_gguf(engine, ram_mgr, prefetcher, row, 1,
                                        pc_reuse + (int)t,
                                        prompt_ids.data() + pc_reuse + t);
                    engine.qwen4exp_full_graph_logits_target = nullptr;
                    engine.qwen4exp_full_graph_logits_target_size = 0;
                    if (!engine.qwen4exp_full_graph_failure.empty())
                        return;
                    if (hc_active && !engine.full_graph_output_ready && !engine.qwen4exp_full_graph_output_ready &&
                        !engine.glm5next_full_graph_output_ready &&
                        !engine.deepseek_v4_full_graph_output_ready)
                        hc_collapse_output(engine, row, 1, D);
                    engine.full_graph_output_ready = false;
                    engine.qwen4exp_full_graph_output_ready = false;
                    engine.glm5next_full_graph_output_ready = false;
                    engine.deepseek_v4_full_graph_output_ready = false;
                }
            }
        }
    }
    // Was `PERF_END(prefill, t_attn)` -- dumped this WHOLE prefill pass's
    // wall-clock (attention + MoE routing + MoE expert FFN + cold-cache
    // disk I/O across all 78 layers) into the attention-only t_attn
    // counter, corrupting dump_report()'s "Attention (MLA)" breakdown and
    // masking real attention cost behind unrelated prefill overhead -- see
    // t_prefill_total's comment in perf_timer.hpp for the full story. Own
    // counter now; mla_attention_absorbed_gguf's own per-layer
    // PERF_SCOPE(t_attn) already correctly captures attention's real
    // contribution during this same call, so nothing here needs to also
    // feed t_attn.
    PERF_END(prefill, t_prefill_total);
    // THIS call's own wall time, not t_prefill_total's cumulative-across-
    // requests total -- reuses PERF_END(prefill, ...)'s own start-time local
    // (_perf_prefill, from PERF_START(prefill) above) rather than adding a
    // second independent timer, so this is the exact same window PERF_END
    // just measured (re-reading now() a few cheap instructions later, not a
    // second clock source).
    double prefill_wall_s = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - _perf_prefill).count();
    perf().n_prompt_tokens.fetch_add(prompt_ids.size(), std::memory_order_relaxed);
    // Full attn=/gpu=/disk=/ram_scan=/etc. breakdown for JUST this prefill
    // call -- same Snapshot-diff + print_summary machinery the whole-
    // REQUEST line uses (request_snap_start/print_summary("REQUEST", ...)
    // below), just scoped to prefill_snap_start's own narrower window
    // instead of the whole request. Label "PREFILL" so it's visually
    // distinct from "REQUEST" and "TOKEN N" in the log.
    auto prefill_snap_end = perf().snapshot();
    auto prefill_delta = prefill_snap_end - prefill_snap_start;
    PerfCounters::print_summary("PREFILL", prefill_wall_s * 1000.0, (int)prompt_ids.size(), prefill_delta);
    // Answers "is phase_b's remaining cost a coverage gap (never hinted)
    // or a worker-capacity gap (hinted, but the main thread's own dispatch
    // got there before any prefetch worker did)" -- see PerfCounters::
    // Snapshot's own comment on these fields. This whole line is scoped
    // to the prefill call ONLY (a Snapshot delta taken right before/after
    // it, see prefill_snap_start/prefill_snap_end above) -- so every count
    // below is real prefill activity, even though "by-main-thread" (below)
    // is labeled by CALLER THREAD, not generation phase (see RamClaimCaller's
    // own comment, engine.hpp, for why -- it fires from the SAME per-token
    // dispatch loop during both prefill and decode, so the label alone
    // can't tell you which phase; reading it from THIS [PREFILL]-scoped
    // line is what tells you that). by-main-thread means the main thread
    // itself won the claim here, during prefill (no prefetch worker had
    // even started on it yet); by-prefetch means a worker won it first (the
    // intended case). A high by-main-thread share alongside a real avg wait
    // time on the SEPARATE "Unified RAM wait" counter (dump_report(),
    // whole-run) would point at prefetch_worker_threads being undersized
    // relative to prefill's own hint volume, not a coverage gap in what
    // gets hinted.
    LOG_STREAM_INFO() << "[PREFILL] RAM claim: " << prefill_delta.n_ram_claim_hit << " hit / "
                       << prefill_delta.n_ram_claim_by_main_thread << " by-main-thread (raced ahead of any "
                          "prefetch worker -- a real disk read on the main thread, phase_b's own cost) / "
                       << prefill_delta.n_ram_claim_by_prefetch << " by-prefetch (a worker won the claim "
                          "first, as intended), " << prefill_delta.n_ram_wait_inflight_main_thread
                       << " main-thread wait(s) for an in-flight prefetch, avg "
                       << (prefill_delta.n_ram_wait_inflight_main_thread > 0
                               ? (prefill_delta.t_ram_wait_inflight_ms_sum / prefill_delta.n_ram_wait_inflight_main_thread)
                               : 0.0)
                       << "ms\n";
    check_hidden_finite("after prefill", hidden_states.data(), hidden_states.size());
    // DFlash2 drafter acceptance probe: teacher-forced over the prompt using the
    // taps the graph published (ZEROMOE_DFLASH2_TAPS). Reports per-position
    // acceptance so the p2 >= 0.55 onboarding gate can be decided.
    // DFlash2 generated-stream acceptance harness: the tap rows of the prompt
    // (from the prefill graph) plus one row per generated token, so the
    // teacher-forced probe runs over the target's own greedy stream instead of
    // prompt text.
    const char *df2_stream = std::getenv("ZEROMOE_DFLASH2_STREAM_PROBE");
    std::vector<float> df2_taps;
    std::vector<int> df2_toks;
    if (std::getenv("ZEROMOE_DFLASH2_TAPS") && !prompt_ids.empty()) {
      std::vector<float> tap_rows;
      const int D = (int)engine.model_file.architecture_config.hidden;
      if (qwen4exp_read_dflash2_taps(5, D, tap_rows)) {
        zeromoe::dflash2::ProbeStats st;
        std::string perr;
        if (zeromoe::dflash2::probe_acceptance(tap_rows.data(), 5, D, prompt_ids, st, perr)) {
          const double n = st.positions ? double(st.positions) : 1.0;
          double tpp = 1.0;
          LOG_INFO("[DFLASH2-PROBE] positions=%ld draft_ms=%.2f p1..p7 = %.3f %.3f %.3f %.3f %.3f %.3f %.3f",
                   st.positions, st.positions ? st.ms_sum / double(st.positions) : 0.0,
                   st.accepted[0] / n, st.accepted[1] / n, st.accepted[2] / n,
                   st.accepted[3] / n, st.accepted[4] / n, st.accepted[5] / n,
                   st.accepted[6] / n);
          for (int k = 0; k < 7; ++k) tpp += st.accepted[k] / n;
          LOG_INFO(" tokens/pass~%.2f\n", tpp);
          LOG_INFO("[DFLASH2-ORACLE] slot k: top1/top4/top16 (truth rank) =");
          for (int k = 0; k < 7; ++k)
            LOG_INFO(" %d:%.3f/%.3f/%.3f (mean rank %.1f)", k + 1,
                     st.topk[k][0] / n, st.topk[k][1] / n, st.topk[k][2] / n,
                     st.rank_sum[k] / n);
        } else {
          LOG_WARN("[DFLASH2-PROBE] %s\n", perr.c_str());
        }
      } else {
        LOG_WARN("[DFLASH2-PROBE] no taps captured\n");
      }
      // Gold-context check: the drafter's restricted head on the target's own
      // pre-head hidden must reproduce the target's greedy next token.
      std::vector<float> head_rows;
      const bool have_head = qwen4exp_read_dflash2_head_in(D, head_rows);
      if (have_head) {
        if (const char *hp = std::getenv("ZEROMOE_DFLASH2_HEAD_IN_DUMP")) {
          if (FILE *hf = std::fopen(hp, "wb")) {
            std::fwrite(head_rows.data(), sizeof(float), head_rows.size(), hf);
            std::fclose(hf);
          }
        }
      }
      if (have_head) {
      // Gold reference: same position, target's own logits argmax vs our head.
      std::vector<int32_t> tgt_am;
      if (qwen4exp_read_dflash2_argmax(tgt_am) && !head_rows.empty() &&
          head_rows.size() >= tgt_am.size() * (size_t)D) {
        long am = 0, an = 0;
        std::string aerr;
        if (zeromoe::dflash2::probe_gold_vs_argmax(head_rows.data(), head_rows.size() / (size_t)D, D, tgt_am, am, an, aerr))
          LOG_INFO("[DFLASH2-GOLD-ARGMAX] rows=%ld head_match=%.3f\n", an,
                   an ? double(am) / double(an) : 0.0);
        else
          LOG_WARN("[DFLASH2-GOLD-ARGMAX] %s\n", aerr.c_str());
      }
      }
      if (have_head &&
          head_rows.size() >= prompt_ids.size() * (size_t)D) {
        long gm = 0, gn = 0;
        std::string gerr;
        if (zeromoe::dflash2::probe_gold_head(head_rows.data(), D, prompt_ids, gm, gn, gerr))
          LOG_INFO("[DFLASH2-GOLD] positions=%ld head_match=%.3f\n", gn,
                   gn ? double(gm) / double(gn) : 0.0);
        else
          LOG_WARN("[DFLASH2-GOLD] %s\n", gerr.c_str());
      } else {
        LOG_WARN("[DFLASH2-GOLD] no head_in captured\n");
      }
      if (df2_stream && !tap_rows.empty() && tap_rows.size() >= prompt_ids.size() * 5 * (size_t)D) {
        df2_taps.assign(tap_rows.begin(),
                        tap_rows.begin() + prompt_ids.size() * 5 * (size_t)D);
        df2_toks = prompt_ids;
      }
    }
    // Snapshot the end-of-prompt state for the next request. Saved AFTER
    // prefill and before any decode token, so the cache always corresponds to
    // exactly this prompt -- decode writes dense KV at positions >= N and
    // advances the recurrent state, neither of which may be folded in here.
    if (cancelled()) return;
    if (engine.prompt_cache && pc_supported) {
        pc_save(prompt_ids);
        engine.prompt_state_cache.last_hidden.assign(
            hidden_states.end() - D, hidden_states.end());
    }

    // DeepSeek's full-residency compact layout has a small, shared dynamic
    // VRAM segment in addition to its pinned per-layer regions. Prefill has
    // now observed the exact routes for this prompt, so rank those DDR-resident
    // experts once and refill the existing dynamic slots before decode starts.
    // The DDR source copies and all device allocations remain in place.
    if (dsv41_prefill_cache_handoff) {
        std::vector<uint64_t> request_prefill_routes(
            engine.route_freq.size(), 0);
        bool any_request_routes = false;
        for (size_t i = 0; i < engine.route_freq.size(); ++i) {
            const uint64_t current =
                engine.route_freq[i].load(std::memory_order_relaxed);
            const uint64_t before = dsv41_route_freq_before[i];
            request_prefill_routes[i] = current >= before ? current - before : 0;
            any_request_routes = any_request_routes ||
                request_prefill_routes[i] != 0;
        }
        if (any_request_routes) {
            const auto rebalance_start = std::chrono::steady_clock::now();
            const bool rebalanced =
                deepseek_v41_rebalance_prefill_dynamic_cache(
                    engine, ram_mgr, request_prefill_routes);
            const double rebalance_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - rebalance_start).count();
            LOG_INFO("[PREFILL-DECODE-POOL] request route ranking %s in %.3f ms\n",
                     rebalanced ? "applied" : "not applied", rebalance_ms);
        }
    }

    // Snapshot VRAM slot occupancy RIGHT HERE, at the exact prefill/decode
    // boundary -- directly comparable against the SAME [VRAM-SLOTS] line
    // printed again at shutdown (report_slot_summary, gpu_topology.hpp),
    // to see how much filling happened during prefill (startup preload +
    // Phase 2's warm-up) vs. during decode's own reactive promotions
    // afterward. Previously the only way to see prefill's own contribution
    // was to infer it indirectly.
    // Exact decode-only timing boundary.  The legacy aggregate Rates line
    // subtracts t_prefill_total from the whole request wall time, which also
    // contains prompt embedding and full-graph setup before PERF_START.
    engine.qwen4exp_mtp_prefetch_requested = false;
    const auto decode_boundary_start = std::chrono::high_resolution_clock::now();
    stats_scope.s.prompt_tokens = static_cast<int>(prompt_ids.size());
    stats_scope.s.prompt_cached_tokens = pc_reuse;
    stats_scope.s.prefill_ms = prefill_wall_s * 1000.0;
    stats_scope.s.decode_start_unix_ms = zeromoe::stats::unix_ms_now();
    if (live) live->begin_decode(stats_scope.s.prefill_ms);
    LOG_STREAM_INFO() << "[PREFILL-DONE] " << prompt_ids.size() << " tokens in " << prefill_wall_s
                       << "s (" << ((prefill_wall_s > 0.0) ? (prompt_ids.size() / prefill_wall_s) : 0.0)
                       << " tok/s) -- this request's own prefill pass only, matches the 'prefill=' figure "
                          "in the shutdown report's Rates line but available here at the actual "
                          "prefill/decode boundary instead of only after the whole request finishes.\n";
    if (ram_mgr.vram_cache) {
        LOG_STREAM_INFO() << "[PREFILL-DONE] VRAM slot occupancy immediately after prefill (before any decode "
                              "token) -- compare against the same [VRAM-SLOTS] line at shutdown:\n";
        ram_mgr.vram_cache->report_slot_summary();
    }
    // 2026-09-04: the RAM-tier equivalent of the VRAM snapshot right
    // above, added to directly test a real question -- does the RAM tier
    // (already ~50% pre-filled by static Tier-3 startup preload before
    // token 1) reach its own capacity ceiling DURING prefill, or does
    // decode have real free room to grow into for at least its first few
    // tokens? Compare against the same [RAM-SLOTS] line at shutdown.
    LOG_STREAM_INFO() << "[PREFILL-DONE] Host RAM tier occupancy immediately after prefill (before any decode "
                          "token) -- compare against the same [RAM-SLOTS] line at shutdown:\n";
    ram_mgr.report_slot_summary(engine);

    // Reclaim GPU scratch grown to fit this prefill's full S -- decode
    // (below) only ever calls with S=1 from here on, so anything grown
    // above that is dead weight for the rest of this request. Real,
    // measured impact on CudaManager's dense-projection scratch (~120 MB
    // at S=1000, ~240 MB at S=2000 for this project's GLM-5.2 dims) given
    // how little free VRAM the CoreEngine GPU can be left with; the
    // expert-FFN scratch shrink reclaims far less in practice (that path
    // is always called with S=1 even during prefill) but costs nothing to
    // include. See CLAUDE.md's "prefill scratch reclaim" note.
    if (engine.gpu) engine.gpu->shrink_dense_scratch();
    shrink_moe_gpu_scratch();

    if (!bench_silent) {
        std::cout << " Done.\n\nOutput: ";
    }

    // Pre-allocate decode buffers (single token at a time)
    std::vector<float> decode_hidden(D);
    std::vector<float> normed_last(D);
    // The LM head on the host for the last row of `hidden_states`, into `logits`: used when the graph did not publish
    // logits (GLM's prefill graph has no head). output_norm is optional: Qwen4Exp has none, its low-rank HC output mixer
    // is already the final collapse. False when output.weight is missing.
    const auto host_head_logits = [&]() {
        auto norm_it = engine.resident_layers.find("output_norm.weight");
        if (engine.resident_layers.find("output.weight") == engine.resident_layers.end())
            return false;
        const auto diag_lmhead_start = std::chrono::high_resolution_clock::now();
        const float *last_hidden = hidden_states.data() + ((hidden_states.size() / D - 1) * D);
        const float *lm_in = last_hidden;
        if (norm_it != engine.resident_layers.end()) {
            rmsnorm_proj(engine, "output_norm.weight", last_hidden, normed_last.data(), 1, D,
                         engine.model_file.architecture_config.eps);
            lm_in = normed_last.data();
        }
        dense_proj(engine, "output.weight", lm_in, logits.data(), 1, D, V);
        diag_lmhead_ms += std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - diag_lmhead_start).count();
        return true;
    };

    // Reasoning state machine for <think>...</think> tag parsing
    ReasoningParser reasoning;

    size_t timed_output_tokens = 0;
    std::chrono::steady_clock::time_point first_token_output;
    std::chrono::steady_clock::time_point last_token_output;
    bool mtp_started = false;
    const int mtp_eos_id = ignore_eos ? -1 : eos_id;
    const bool mtp_context_ready =
        (engine.mtp_enabled || engine.dflash2_enabled) && pc_reuse == 0 &&
        pc_n_new == prompt_ids.size() &&
        !prompt_ids.empty();
    // Inkling 2 Mini's DSpark draft: greedy requests only, from an empty cache.
    const bool inkling_dspark_ready = graph_model && inkling2_dspark_loaded(engine) && pc_reuse == 0 &&
        pc_n_new == prompt_ids.size() && !prompt_ids.empty() && temperature <= 0.0f && repeat_penalty == 1.0f &&
        std::getenv("ZEROMOE_TEACHER_FORCE_TOKEN_FILE") == nullptr;
    if (!inkling_dspark_ready && inkling2_dspark_loaded(engine))
        LOG_WARN("[INKLING2-DSPARK] this request needs sampling or reuse; decoding without the draft\n");
    if (mtp_context_ready || inkling_dspark_ready) {
        // The speculative paths start from the prompt's last-token logits; compute them when the prefill graph did not.
        if (engine.qwen4exp_full_graph_logits_ready) {
            engine.qwen4exp_full_graph_logits_ready = false;
        } else if (!host_head_logits()) {
            engine.qwen4exp_full_graph_failure = "output.weight is missing";
            LOG_ERROR("[MTP] %s\n", engine.qwen4exp_full_graph_failure.c_str());
            return;
        }
        // Per-token timing for the request stats (bench validity, decode rates): the time since the previous emitted token, so
        // a speculation cycle that commits several tokens shows as one long step followed by near-zero ones; sums and rates
        // stay right. The first step includes draft catch-up and graph setup and falls inside kSkipSteps.
        auto mtp_prev_emit = std::chrono::steady_clock::now();
        size_t mtp_emitted = 0;
        auto emit_mtp = [&](int next_token) {
            if (cancelled()) return false;
            {
                const auto now = std::chrono::steady_clock::now();
                stats_scope.s.step_ms.push_back(static_cast<float>(
                    std::chrono::duration<double, std::milli>(now - mtp_prev_emit).count()));
                mtp_prev_emit = now;
                if (live) live->step(stats_scope.s.step_ms.back());
                if (mtp_emitted++ == 0)
                    stats_scope.s.ttft_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::high_resolution_clock::now() - request_wall_start).count();
            }
            perf().n_tokens_generated.fetch_add(1, std::memory_order_relaxed);
            // Same ordering fix as the main decode loop above: check for a
            // stop token before printing its decoded text, so a correctly-
            // detected stop token's own string isn't echoed to the user.
            const bool is_stop = !ignore_eos &&
                (next_token == eos_id || tokenizer.is_stop_token(next_token));
            if (control) {
                ++control->generated_tokens;
                if (is_stop) control->stopped = true;
                else if (control->emit && !control->emit(tokenizer.decode(next_token))) {
                    control->stopped = true;
                    return false;
                }
            }
            if (!is_stop && !bench_silent) {
                std::string token_str = tokenizer.decode(next_token);
                int parse_result = reasoning.feed(token_str);
                if (parse_result == 0) {
                    std::cout << token_str << std::flush;
                } else if (parse_result == 1) {
                    std::cout << "\033[90m" << token_str << "\033[0m" << std::flush;
                }
            }
            if (is_stop)
                return false;
            return !cancelled();
        };
        // Speculation is graph-native only (engine_runner_model.cpp refuses any other MTP at startup): Inkling's DSpark,
        // GLM5NEXT NextN/DFlash2 and Qwen4Exp MTP/DFlash2 below. The two-host pipelines live in core/cluster_range_net.cpp.
        if (inkling_dspark_ready) {
            const int first_token = zeromoe::graph::detail::greedy_argmax_with_repetition_penalty(
                logits, sequence, prompt_ids.size(), 1.0f);
            std::string dspark_error;
            mtp_started = inkling2_dspark_generate(
                engine, first_token, static_cast<int>(prompt_ids.size()), max_new_tokens,
                [&](int token) {
                    sequence.push_back(token);
                    return emit_mtp(token);
                },
                dspark_error);
            if (!mtp_started) {
                engine.qwen4exp_full_graph_failure = "Inkling DSpark failed: " + dspark_error;
                LOG_ERROR("[INKLING2-DSPARK] %s\n", engine.qwen4exp_full_graph_failure.c_str());
                return;
            }
        } else if (engine.mtp_graph_native || engine.dflash2_enabled) {
            // Graph-native: the target stays on the full graph and every token
            // is verified by it. A failure fails the request; there is no
            // fallback to the layered speculator or to plain decoding once
            // generation has started.
            std::string mtp_error;
            // Exactly the distribution the ordinary decode loop samples from:
            // the optional repetition penalty (generated tokens only), then
            // temperature / top-p.
            std::vector<float> mtp_sampling_work;
            const zeromoe::graph::SpecDistribution mtp_distribution =
                [&](std::span<const float> step_logits,
                    const std::vector<int> &context, std::vector<float> &probs) {
                    ZE_NVTX("mtp.sampling");
                    if (const float penalty = repeat_penalty;
                        penalty != 1.0f) {
                        mtp_sampling_work.assign(step_logits.begin(),
                                                 step_logits.end());
                        constexpr int REPETITION_WINDOW = 64;
                        const int start =
                            std::max((int)prompt_ids.size(),
                                     (int)context.size() - REPETITION_WINDOW);
                        for (int i = start; i < (int)context.size(); ++i) {
                            const int tok = context[i];
                            if (tok < 0 || tok >= (int)mtp_sampling_work.size()) continue;
                            float &l = mtp_sampling_work[tok];
                            l = (l > 0.0f) ? (l / penalty) : (l * penalty);
                        }
                        Sampler::probabilities(mtp_sampling_work, temperature,
                                               top_p, top_k, probs);
                    } else {
                        Sampler::probabilities(step_logits, temperature,
                                               top_p, top_k, probs,
                                               zeromoe::graph::detail::g_input_support);
                    }
                    return true;
                };
            // Support of the sampler's most recent distribution: the ids with
            // non-zero probability, so the speculative residual and draws skip
            // the rest of the 248K vocabulary.
            const zeromoe::graph::SpecSupport mtp_support =
                [](std::vector<int> &out) {
                    out = Sampler::last_support;
                    return !out.empty();
                };
            zeromoe::graph::SpecGreedy mtp_greedy;
            if (temperature <= 0.0f) {
                mtp_greedy = [&](std::span<const float> step_logits,
                                 const std::vector<int> &context, int &token) {
                    token = zeromoe::graph::detail::greedy_argmax_with_repetition_penalty(
                        step_logits, context, prompt_ids.size(),
                        repeat_penalty);
                    return token >= 0;
                };
            }
            LOG_INFO("[MTP-GREEDY] selector=%s temperature=%.3f\n",
                     mtp_greedy ? "direct-argmax" : "probability-vector", temperature);
            if (engine.family_ops.family == ModelFamily::GLM5NEXT && engine.dflash2_enabled) {
                mtp_started = glm_graph_dflash2_run(
                    engine, ram_mgr, prefetcher, prompt_ids, hidden_states, logits, max_new_tokens,
                    mtp_eos_id, mtp_distribution, sequence, sampler.rng, emit_mtp,
                    mtp_error, mtp_greedy);
            } else if (engine.family_ops.family == ModelFamily::GLM5NEXT) {
                mtp_started = glm_graph_mtp_run(
                    engine, ram_mgr, prefetcher, prompt_ids, hidden_states, logits, max_new_tokens,
                    mtp_eos_id, mtp_distribution, sequence, sampler.rng, emit_mtp,
                    mtp_error, mtp_greedy, mtp_support);
            } else if (engine.family_ops.family == ModelFamily::NemoChonk) {
                mtp_started = nemochonk_graph_mtp_run(
                    engine, prompt_ids, hidden_states, logits, max_new_tokens, mtp_eos_id, mtp_distribution, sequence,
                    sampler.rng, emit_mtp, mtp_error, mtp_greedy, mtp_support);
            } else {
                mtp_started = engine.dflash2_enabled
                    ? qwen4exp_graph_dflash2_run(
                          engine, ram_mgr, prefetcher, prompt_ids, logits, max_new_tokens,
                          mtp_eos_id, mtp_distribution, sequence, sampler.rng, emit_mtp,
                          mtp_error, mtp_greedy)
                    : qwen4exp_graph_mtp_run(
                          engine, ram_mgr, prefetcher, prompt_ids, logits, max_new_tokens,
                          mtp_eos_id, mtp_distribution, sequence, sampler.rng, emit_mtp,
                          mtp_error, mtp_greedy, mtp_support);
            }
            if (!mtp_started) {
                engine.qwen4exp_full_graph_failure =
                    std::string(engine.dflash2_enabled ? "graph-native DFlash2" : "graph-native MTP") +
                    " failed: " + mtp_error;
                LOG_ERROR("[MTP-GRAPH] %s\n",
                          engine.qwen4exp_full_graph_failure.c_str());
                return;
            }
        }
        if (mtp_started && !inkling_dspark_ready) {
            LOG_STREAM_INFO() << "[MTP] speculative decoding active (draft tokens="
                              << engine.mtp_draft_tokens << ")\n";
        }
    }

    if (control && !mtp_started && control->generated_tokens > 0) {
        engine.qwen4exp_full_graph_failure = "MTP failed after emitting output";
        return;
    }
    constexpr int kInklingDraftSteps = 7;    // proposals per drafted block
    constexpr int kInklingDraftPeriod = 12;  // decode tokens between drafts
    bool inkling_spec_off = false;
    std::vector<float> inkling_features;
    int inkling_next_probe = 0;
    std::deque<int32_t> inkling_follow;
    bool inkling_follow_active = false;
    bool inkling_follow_first_pending = false;
    int inkling_follow_blocks = 0, inkling_follow_offered = 0, inkling_follow_matched = 0;
    int inkling_follow_first_hits = 0, inkling_follow_first_misses = 0;
    double inkling_follow_draft_ms = 0;
    if (inkling_draft_active && engine.spec_taps.prefill_pos0 == 0 &&
        engine.spec_taps.prefill_rows == static_cast<int>(prompt_ids.size()))
        inkling_features = std::move(engine.spec_taps.prefill);
    else if (inkling_draft_active)
        LOG_INFO("[INKLING-DRAFT] draft requires a single batched prefill\n");
    std::vector<float> diag_decode_core_ms;  // per-token forward (graph submit+sync)
    if (!mtp_started) for (int step = 0; step < max_new_tokens; ++step) {
        auto diag_loop_iter_start = std::chrono::high_resolution_clock::now();
        // Cooperative shutdown checkpoint: a decode step can take many
        // seconds (CPU-bound expert FFN with no cancellation point inside
        // it), so this is the earliest point a Ctrl-C from the previous
        // step can actually be noticed. Breaking here flows into the exact
        // same report cleanup below as a normal EOS stop, so callers don't
        // need special-casing. (The prefetcher itself is caller-owned now --
        // see the header comment above -- so there's nothing to stop here.)
        if (cancelled()) {
            if (!control) std::cout << "\n[Interrupted]\n";
            break;
        }

        const float* last_hidden = hidden_states.data() + ((hidden_states.size() / D - 1) * D);
        dump_prefill_final_hidden_if_enabled(step, last_hidden, (size_t)D);

        // Full decode graphs can publish next-token logits while executing
        // the trunk. Qwen and DeepSeek V4.1 use this shared destination;
        // consume it once before the normal layered lm-head dispatch.
        // A greedy plain step may have read back only the device argmax.
        int device_token = -1;
        if (engine.full_graph_argmax_ready) {
            engine.full_graph_argmax_ready = false;
            device_token = device_argmax_slot;
            if (device_token < 0 || device_token >= V) {
                engine.qwen4exp_full_graph_failure = "device argmax returned an invalid token";
                LOG_ERROR("[SAMPLER] %s (%d)\n", engine.qwen4exp_full_graph_failure.c_str(), device_token);
                return;
            }
        }
        const bool have_full_graph_logits = engine.qwen4exp_full_graph_logits_ready;
        if (device_token >= 0) {
            // logits were not copied; the scans below are skipped
        } else if (have_full_graph_logits) {
            engine.qwen4exp_full_graph_logits_ready = false;
        } else if (!host_head_logits()) {
            if (control) {
                engine.qwen4exp_full_graph_failure = "output.weight is missing";
                return;
            }
            break;
        }

        // Diagnostic: catch corrupted (NaN/Inf) logits at the source, right
        // where they're produced, rather than downstream where Sampler::sample
        // silently falls back to a fixed index (V-1) when every probability
        // ends up non-positive — a corrupted-but-plausible-looking failure
        // mode that's easy to mistake for "the model is just bad" rather
        // than "something upstream (attention, an expert FFN, or a dense/
        // LM-head GPU kernel) produced garbage." Logged once per occurrence,
        // not every token, so a real problem stays visible without flooding.
        if (device_token < 0) {
            int nan_count = 0, inf_count = 0;
            for (float v : logits) {
                if (std::isnan(v)) ++nan_count;
                else if (std::isinf(v)) ++inf_count;
            }
            if (nan_count > 0 || inf_count > 0) {
                if (control) {
                    engine.qwen4exp_full_graph_failure = "non-finite generation logits";
                    return;
                }
                LOG_ERROR("[SAMPLER] step=%d: logits corrupted -- %d/%d NaN, %d/%d Inf. "
                          "Sampler will silently fall back to token V-1 for every NaN case. "
                          "Root cause is upstream of sampling (attention, expert FFN, or the "
                          "output_norm/output.weight dense projection) -- check whether "
                          "output.weight's GPU dispatch (dense_matmul_host, cuda_manager.hpp) "
                          "is implicated by comparing against forcing CPU-only dequant-matmul.\n",
                          step, nan_count, (int)logits.size(), inf_count, (int)logits.size());
            }
        }

        // First-token diagnostic: top-5 logits + norms. Localizes whether the
        // lm_head distribution is peaked-but-wrong (forward pass OK -> look at
        // chat template / tokenization) or near-uniform (forward pass producing
        // noise -> attention/FFN/dim bug). Printed only for the first couple of
        // tokens. This is the fastest way to tell "model is confidently wrong"
        // from "model has no signal at all" without a full llama.cpp parity run.
        if (step < 2 && !bench_silent && device_token < 0) {
            std::vector<int> idx(V);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + std::min(5, V), idx.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });
            double l2 = 0.0; for (float v : logits) l2 += (double)v * v;
            float maxl = *std::max_element(logits.begin(), logits.end());
            float minl = *std::min_element(logits.begin(), logits.end());
            LOG_STREAM_INFO() << "[LOGITS] step=" << step << " |logits|=" << std::sqrt(l2)
                              << " min=" << minl << " max=" << maxl << " (spread=" << (maxl - minl)
                              << " -- small spread => near-uniform/noise) top5:";
            for (int i = 0; i < std::min(5, V); ++i) {
                int id = idx[i];
                LOG_STREAM_INFO() << " [" << id << "]='" << tokenizer.decode(id)
                                  << "' (" << logits[id] << ")";
            }
            LOG_STREAM_INFO() << "\n";
        }

        if (device_token < 0) dump_decode_logits_if_enabled(step, logits.data(), logits.size());
        const uint64_t raw_logits_hash = device_token < 0 && decode_logits_hash_enabled()
                                             ? decode_logits_fnv64(logits.data(), logits.size())
                                             : 0;

        // Repetition penalty: no mechanism for this existed before -- with
        // no chat template applied either (main.cpp sends raw BOS+text, not
        // an instruct-formatted prompt; see CLAUDE.md), a low-confidence,
        // unfocused generation can easily drift onto one token and then
        // repeat it forever, since nothing in Sampler::sample discourages
        // it. Standard CTRL-style penalty (Keskar et al. 2019): scale down
        // the logit of every token seen recently, whichever direction makes
        // it less likely (dividing a positive logit or multiplying a
        // negative one both reduce post-softmax probability).
        //
        // The window must never reach into the PROMPT: `sequence` starts as
        // a copy of `prompt_ids`, so scanning from `sequence.size() -
        // REPETITION_WINDOW` with no floor at the prompt boundary penalizes
        // the model for wanting to reuse a word the USER's own question
        // happened to contain -- confirmed as the real mechanism behind a
        // reproducible switch-to-non-English defect (see
        // repeat_penalty defaults to 1.0, matching llama.cpp. Only tokens the
        // model itself generated should ever be penalized.
        if (const float repetition_penalty = repeat_penalty;
            repetition_penalty != 1.0f && device_token < 0) {
            constexpr int REPETITION_WINDOW = 64;
            int start = std::max((int)prompt_ids.size(),
                                  (int)sequence.size() - REPETITION_WINDOW);
            for (int i = start; i < (int)sequence.size(); ++i) {
                int tok = sequence[i];
                if (tok < 0 || tok >= V) continue;
                float& l = logits[tok];
                l = (l > 0.0f) ? (l / repetition_penalty) : (l * repetition_penalty);
            }
        }

        const auto &teacher_tokens = teacher_force_tokens_if_enabled(step);
        const bool has_teacher_token =
            step < static_cast<int>(teacher_tokens.size());
        // Teacher-forced NLL is a full-vocabulary diagnostic. Compute it only
        // when DEBUG logging is enabled; ordinary teacher-forced runs avoid the
        // extra softmax pass.
        const bool log_nll = has_teacher_token && device_token < 0 &&
            Logger::instance().would_log(LogLevel::DEBUG);
        if (log_nll) {
            const int ft = teacher_tokens[step];
            if (ft >= 0 && ft < V) {
                float mx = logits[0];
                for (int i = 1; i < V; ++i) mx = std::max(mx, logits[i]);
                double sum = 0.0;
                for (int i = 0; i < V; ++i)
                    sum += std::exp((double)logits[i] - mx);
                const double nll = (double)mx + std::log(sum) - (double)logits[ft];
                LOG_STREAM_DEBUG() << "[TF-NLL] step=" << step << " nll=" << nll << "\n";
            }
        }
        const int sampled_token = has_teacher_token ? teacher_tokens[step]
                                  : device_token >= 0 ? device_token
                                  : sampler.sample(logits, temperature, top_p, top_k);
        // Exact sequential draft-follow: compare the target's own one-token
        // argmax with the draft. The output is never changed; a mismatch only
        // ends the block and, after repeated first-slot misses, stops drafting.
        if (inkling_follow_active && !inkling_follow.empty()) {
            const bool first = inkling_follow_first_pending;
            inkling_follow_first_pending = false;
            if (sampled_token == inkling_follow.front()) {
                inkling_follow.pop_front();
                ++inkling_follow_matched;
                if (first) {
                    ++inkling_follow_first_hits;
                    inkling_follow_first_misses = 0;
                }
                if (inkling_follow.empty()) inkling_follow_active = false;
            } else {
                if (first) {
                    ++inkling_follow_first_misses;
                    if (inkling_follow_first_misses >= 3) {
                        inkling_spec_off = true;
                        inkling_follow.clear();
                        LOG_INFO("[INKLING-DRAFT] sequential stop at step=%d: "
                                 "3 consecutive first-slot misses\n", step);
                    }
                }
                inkling_follow.clear();
                inkling_follow_active = false;
            }
        }
        dump_generated_token_if_enabled(step, sampled_token);

        int next_token = sampled_token;
        if (has_teacher_token) {
            next_token = teacher_tokens[step];
            if (step == 0) {
                LOG_STREAM_INFO() << "[TEACHER-FORCE] using " << teacher_tokens.size()
                                  << " reference decode token(s) from "
                                  << "ZEROMOE_TEACHER_FORCE_TOKEN_FILE\n";
            }
        }
        log_decode_logits_hash(step, raw_logits_hash, sampled_token, next_token);
        sequence.push_back(next_token);
        perf().n_tokens_generated.fetch_add(1, std::memory_order_relaxed);

        // GLM-5.2's real eos_token_id is a 3-entry array (<|endoftext|>,
        // <|user|>, <|observation|>) -- checking only the single `eos_id`
        // param means generation runs past the model's real turn-boundary
        // markers into undefined continuation territory
        // tokenizer.is_stop_token covers all of them; the `eos_id` check
        // stays as a redundant safety net.
        //
        // This check must run BEFORE printing: the original ordering
        // printed every token's decoded text first and checked for a stop
        // token second, so a real, correctly-detected stop token's own
        // string (e.g. "<|im_end|>", "<|endoftext|>") was echoed to the
        // user right as generation correctly ended -- confirmed via
        // ZEROMOE_GENERATED_TOKEN_FILE (dump_generated_token_if_enabled)
        // showing the model's actual last sampled token WAS the genuine
        // stop-token ID, not ordinary vocabulary tokens that merely spell
        // out that text. The model was stopping correctly; only the
        // display was wrong.
        const bool is_stop_now = !ignore_eos &&
            (next_token == eos_id || tokenizer.is_stop_token(next_token));
        if (control) {
            ++control->generated_tokens;
            control->stopped = is_stop_now;
        }

        // Diagnostic: decode the forced tokens in multi-token verify passes, then end the request.
        if (step == 0 && has_teacher_token && engine.family_ops.family == ModelFamily::DeepSeek_V41 &&
            dsv41_verify_selftest_tokens() > 0) {
            if (!dsv41_verify_selftest(engine, static_cast<int>(prompt_ids.size()), teacher_tokens, max_new_tokens))
                engine.qwen4exp_full_graph_failure = "DeepSeek-V4.1 verify diagnostic failed";
            break;
        }
        if (step == 0 && !is_stop_now && max_new_tokens > 1 &&
            engine.family_ops.family == ModelFamily::Qwen4Exp &&
            graph_model &&
            graph_model->enabled(engine, ModelGraphPhase::Decode)) {
            const ModelGraphRequest first_decode_request{
                ModelGraphPhase::Decode, 1, static_cast<int>(prompt_ids.size()),
                &next_token, decode_hidden.data(), logits.data(), V};
            const auto decode_setup_start = std::chrono::high_resolution_clock::now();
            const bool decode_graph_built = graph_model->build(engine, first_decode_request);
            stats_scope.s.decode_setup_ms = std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() - decode_setup_start).count();
            if (!decode_graph_built &&
                engine.qwen4exp_full_graph_required) {
                engine.qwen4exp_full_graph_failure =
                    "decode graph construction failed before first token";
                LOG_ERROR("[QWEN4EXP-GRAPH-POLICY] %s; aborting request\n",
                          engine.qwen4exp_full_graph_failure.c_str());
                return;
            }
        }

        if (!is_stop_now && control && control->emit &&
            !control->emit(tokenizer.decode(next_token))) {
            control->stopped = true;
            break;
        }
        if (!is_stop_now && !bench_silent) {
            // Reasoning-aware output: decode to real text, then parse
            // <think>...</think> tags out of the decoded stream (the tag
            // detection only works against actual text -- it never matched
            // anything when fed stringified token IDs).
            std::string token_str = tokenizer.decode(next_token);
            int parse_result = reasoning.feed(token_str);
            if (parse_result == 0) {
                // Normal output token
                std::cout << token_str << std::flush;
            } else if (parse_result == 1) {
                // Thinking token — print dimmed (ANSI gray)
                std::cout << "\033[90m" << token_str << "\033[0m" << std::flush;
            }
            // parse_result == 2: tag consumed, don't print
        }

        if (!is_stop_now) {
            last_token_output = std::chrono::steady_clock::now();
            if (timed_output_tokens++ == 0) {
                first_token_output = last_token_output;
                stats_scope.s.ttft_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - request_wall_start).count();
            }
        }

        if (is_stop_now || step + 1 >= max_new_tokens)
            break;

        double diag_preproc_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - diag_loop_iter_start).count();

        // Embed the new token and run one forward step
        auto diag_embed_start = std::chrono::high_resolution_clock::now();
        if (emb_it != engine.resident_layers.end()) {
            embed_token(engine, next_token, D, decode_hidden.data());
        }
        double diag_embed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - diag_embed_start).count();

        int pos = prompt_ids.size() + step;
        if (!inkling_spec_off && !inkling_features.empty() && step >= inkling_next_probe) {
            using Clock = std::chrono::steady_clock;
            try {
                const auto round_start = Clock::now();
                const size_t requested_drafts = std::min(
                    size_t(kInklingDraftSteps), size_t(max_new_tokens - step - 1));
                auto draft = inkling2_graph_draft(engine, engine.inkling_draft_checkpoint,
                    decode_hidden, next_token, inkling_features, 0, pos,
                    static_cast<int>(prompt_ids.size() + max_new_tokens),
                    static_cast<int>(requested_drafts), step == 0);
                const double draft_round_ms =
                    std::chrono::duration<double, std::milli>(Clock::now() - round_start).count();
                const size_t keep = std::min(draft.tokens.size(), requested_drafts);
                std::vector<int32_t> proposals(draft.tokens.begin(), draft.tokens.begin() + keep);
                if (std::any_of(proposals.begin(), proposals.end(), [&](int id) { return id < 0 || id >= V; }))
                    throw std::runtime_error("draft returned an invalid token");
                inkling_follow.assign(proposals.begin(), proposals.end());
                inkling_follow_active = !inkling_follow.empty();
                inkling_follow_first_pending = inkling_follow_active;
                inkling_follow_offered += proposals.size();
                ++inkling_follow_blocks;
                inkling_follow_draft_ms += draft_round_ms;
                inkling_next_probe = step + std::max<int>(
                    kInklingDraftPeriod, int(proposals.size()) + 1);
                LOG_INFO("[INKLING-DRAFT] position=%d sequential proposed=%zu draft_ms=%.3f first=%d period=%d\n",
                         pos, proposals.size(), draft_round_ms,
                         proposals.empty() ? -1 : proposals.front(),
                         kInklingDraftPeriod);
                // The ordinary one-token forward below stays the output authority.
            } catch (const std::exception &error) {
                engine.qwen4exp_full_graph_failure = error.what();
                LOG_ERROR("[INKLING-DRAFT] %s\n", error.what());
                return;
            }
        }

        // Per-token latency breakdown: diff perf() counters across just this
        // one decode step so each line reflects that token's own cost, not
        // the cumulative run total.
        auto token_snap_before = perf().snapshot();
        auto token_wall_start = std::chrono::high_resolution_clock::now();
        // Hyper-Connections (DeepSeek-V4): same expand/collapse bracket as
        // the prefill call site above -- hc_active computed once outside
        // this loop.
        if (hc_active)
            hc_expand_embedding(engine, decode_hidden.data(), 1, D);
        // This destination is valid only for the immediately following
        // forward call. It is consumed by the Qwen and DeepSeek V4.1 full
        // decode bridges; other model families ignore it.
        engine.qwen4exp_full_graph_logits_target = logits.data();
        engine.qwen4exp_full_graph_logits_target_size = V;
        // The logits of this forward are sampled at step + 1; the first two
        // steps keep the full logits for the [LOGITS] diagnostic.
        engine.full_graph_argmax_target = device_argmax_ok && step + 1 >= 2 &&
            teacher_force_tokens_if_enabled(step + 1).size() <= size_t(step + 1)
                ? &device_argmax_slot : nullptr;
        engine.full_graph_argmax_ready = false;
        layers_forward_gguf(engine, ram_mgr, prefetcher, decode_hidden.data(), 1, pos, &next_token);
        engine.qwen4exp_full_graph_logits_target = nullptr;
        engine.qwen4exp_full_graph_logits_target_size = 0;
        engine.full_graph_argmax_target = nullptr;
        if (!engine.qwen4exp_full_graph_failure.empty())
            return;
        // DFlash2 stream probe: row j must be the taps of the forward whose
        // input was token j at position j. Read them right after that forward;
        // reading before it returned the previous position's taps (one-row lag).
        if (df2_stream) {
          std::vector<float> row;
          if (qwen4exp_read_dflash2_taps(5, D, row) && row.size() >= 5 * (size_t)D &&
              df2_toks.size() == (size_t)pos) {
            df2_taps.insert(df2_taps.end(), row.begin(), row.begin() + 5 * (size_t)D);
            df2_toks.push_back(next_token);
          }
        }
        if (hc_active && !engine.full_graph_output_ready && !engine.qwen4exp_full_graph_output_ready &&
            !engine.glm5next_full_graph_output_ready &&
            !engine.deepseek_v4_full_graph_output_ready)
            hc_collapse_output(engine, decode_hidden.data(), 1, D);
        double token_wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - token_wall_start).count();
        diag_decode_core_ms.push_back(static_cast<float>(token_wall_ms));
        auto token_snap_after = perf().snapshot();
        char token_label[32];
        snprintf(token_label, sizeof(token_label), "TOKEN %5d", step);
        if (!bench_silent) {
            PerfCounters::print_delta(token_label, token_wall_ms, token_snap_after - token_snap_before);
        }
        const bool qwen_graph_kept_hidden_device_side =
            engine.family_ops.family == ModelFamily::Qwen &&
            (engine.qwen4exp_full_graph_logits_ready || engine.full_graph_argmax_ready) &&
            !engine.mtp_enabled &&
            !trace_gate("HIDDEN") &&
            !zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP");
        if (!qwen_graph_kept_hidden_device_side)
            check_hidden_finite(token_label, decode_hidden.data(), decode_hidden.size());
        // Real per-GPU VRAM usage (cudaMemGetInfo), sampled once per token
        // to track actual usage over the run -- distinct from the one-time
        // startup topology dump and from the logical cache-fill heatmaps
        // below (this is raw memory, those are "what's actually resident").
        if (!bench_silent) {
            auto diag_vramlog_start = std::chrono::high_resolution_clock::now();
            if (ram_mgr.vram_cache) ram_mgr.vram_cache->log_vram_usage(token_label);
            diag_vramlog_ms += std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() - diag_vramlog_start).count();
        }

        if (!inkling_features.empty()) {
            if (engine.spec_taps.decode_pos != pos) {
                engine.qwen4exp_full_graph_failure = "Inkling draft target did not publish decode features";
                return;
            }
            inkling_features.insert(inkling_features.end(), engine.spec_taps.decode.begin(),
                                    engine.spec_taps.decode.end());
        }

        // Replace hidden_states with the single-token output for next iteration
        hidden_states.resize(D);
        std::memcpy(hidden_states.data(), decode_hidden.data(), D * sizeof(float));

        double diag_loop_iter_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - diag_loop_iter_start).count();
        stats_scope.s.step_ms.push_back(static_cast<float>(diag_loop_iter_ms));
        if (live) live->step(diag_loop_iter_ms);
        double diag_vramlog_delta_ms = diag_vramlog_ms - diag_vramlog_ms_prev;
        diag_vramlog_ms_prev = diag_vramlog_ms;
        if (token_loop_diag_enabled && !bench_silent) {
            LOG_DEBUG("[TOKEN-LOOP-DIAG] step=%d iter_total=%.3fms preproc(sample+decode+print)=%.3fms "
                     "embed=%.3fms core(hc+forward)=%.3fms vramlog=%.3fms tail=%.3fms\n",
                     step, diag_loop_iter_ms, diag_preproc_ms, diag_embed_ms, token_wall_ms,
                     diag_vramlog_delta_ms,
                     diag_loop_iter_ms - diag_preproc_ms - diag_embed_ms - token_wall_ms - diag_vramlog_delta_ms);
        }
    }

    if (df2_stream && df2_toks.size() > 48 && df2_taps.size() >= df2_toks.size() * 5 * (size_t)D) {
      zeromoe::dflash2::ProbeStats st;
      std::string perr;
      if (zeromoe::dflash2::probe_acceptance(df2_taps.data(), 5, D, df2_toks, st, perr)) {
        const double n = st.positions ? double(st.positions) : 1.0;
        double tpp = 1.0;
        for (int k = 0; k < 7; ++k) tpp += st.accepted[k] / n;
        LOG_INFO("[DFLASH2-STREAM] positions=%ld draft_ms=%.2f p1..p7 = %.3f %.3f %.3f %.3f %.3f %.3f %.3f tokens/pass~%.2f",
                 st.positions, st.ms_sum / n, st.accepted[0] / n, st.accepted[1] / n,
                 st.accepted[2] / n, st.accepted[3] / n, st.accepted[4] / n,
                 st.accepted[5] / n, st.accepted[6] / n, tpp);
        {
          std::string ids;
          const size_t n_prompt = prompt_ids.size();
          for (size_t k = n_prompt; k < df2_toks.size() && k < n_prompt + 16; ++k) {
            ids += std::to_string(df2_toks[k]);
            ids += " ";
          }
          LOG_INFO("[DFLASH2-STREAM-TOKENS] first generated: %s", ids.c_str());
        }
        {
          // Rounds a real speculative loop would take over the generated part
          // only (first anchor = first generated token), per draft-depth cap.
          std::string line;
          for (int cap : {1, 2, 3, 4, 5, 7}) {
            long rounds = 0;
            const double tpr = zeromoe::dflash2::simulate_rounds(st, prompt_ids.size(), cap, &rounds);
            char buf[64];
            std::snprintf(buf, sizeof(buf), " cap%d=%.3f(%ld)", cap, tpr, rounds);
            line += buf;
          }
          LOG_INFO("[DFLASH2-STREAM-ROUNDS] generated-only tokens/round (rounds):%s", line.c_str());
        }
        LOG_INFO("[DFLASH2-STREAM-ORACLE] slot top1/top4/top16/outside-vocab:");
        for (int k = 0; k < 7; ++k)
          LOG_INFO(" %d:%.3f/%.3f/%.3f/%.3f", k + 1, st.topk[k][0] / n,
                   st.topk[k][1] / n, st.topk[k][2] / n, st.outside[k] / n);
      } else {
        LOG_WARN("[DFLASH2-STREAM] %s", perr.c_str());
      }
    }

    if (inkling_follow_blocks)
        LOG_INFO("[INKLING-DRAFT] sequential blocks=%d offered=%d matched=%d "
                 "acceptance=%.4f first_hits=%d first_misses=%d draft_ms=%.3f "
                 "adaptive_stop=%d\n",
                 inkling_follow_blocks, inkling_follow_offered, inkling_follow_matched,
                 inkling_follow_offered
                     ? double(inkling_follow_matched) / inkling_follow_offered : 0.0,
                 inkling_follow_first_hits, inkling_follow_first_misses,
                 inkling_follow_draft_ms, inkling_spec_off ? 1 : 0);
    // prefetcher is caller-owned (started once for the whole session by
    // main.cpp) -- not stopped here.
    // Profiler-free split of a decode step: the forward call (graph submit plus
    // the sync that returns the logits) against the rest of the loop
    // (sampling, tokenizer, emit). nsys inflates this workload by ~25%, so
    // these host medians are the numbers a change has to move.
    if (!diag_decode_core_ms.empty()) {
        std::vector<float> iter_ms = stats_scope.s.step_ms;
        auto med = [](std::vector<float> &v) {
            if (v.empty()) return 0.0;
            const size_t mid = v.size() / 2;
            std::nth_element(v.begin(), v.begin() + mid, v.end());
            return double(v[mid]);
        };
        const double core = med(diag_decode_core_ms);
        const double iter = med(iter_ms);
        LOG_INFO("[DECODE-BREAKDOWN] tokens=%zu step_median=%.2fms forward_median=%.2fms rest_median=%.2fms\n",
                 diag_decode_core_ms.size(), iter, core,
                 std::max(0.0, iter - core));
    }
    if (!bench_silent && reasoning.think_tokens > 0) {
        std::cout << "\n[Reasoning: " << reasoning.think_tokens << " tokens | Output: "
                  << reasoning.output_tokens << " tokens]\n";
    }

    // Whole-request summary (this request's share only, not the program-
    // lifetime total printed by perf().dump_report() at exit) -- always
    // visible at INFO, since this is the actual answer to "how fast was
    // that" that per-token DEBUG lines don't surface on their own.
    double request_wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - request_wall_start).count();
    auto request_snap_end = perf().snapshot();
    auto request_delta = request_snap_end - request_snap_start;
    PerfCounters::print_summary("REQUEST", request_wall_ms, (int)request_delta.n_tokens_generated, request_delta);
    const double decode_boundary_s = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - decode_boundary_start).count();
    stats_scope.s.generated_tokens = static_cast<int>(request_delta.n_tokens_generated);
    stats_scope.s.decode_wall_ms = decode_boundary_s * 1000.0;
    stats_scope.s.total_ms = request_wall_ms;
    stats_scope.s.status = "ok";
    if (control) control->completed = !control->interrupted;
    if (request_delta.n_tokens_generated > 0 && decode_boundary_s > 0.0) {
        LOG_INFO("[REQUEST-DECODE-WALL] tokens=%lu wall=%.3fs rate=%.2f tok/s "
                 "(starts immediately after PREFILL-DONE; includes one-time "
                 "decode-graph setup)\n",
                 (unsigned long)request_delta.n_tokens_generated,
                 decode_boundary_s,
                 (double)request_delta.n_tokens_generated / decode_boundary_s);
    }
    if (timed_output_tokens > 1) {
        const double output_wall_s = std::chrono::duration<double>(
            last_token_output - first_token_output).count();
        if (output_wall_s > 0.0) {
            LOG_INFO("[REQUEST-DECODE-OUTPUT] tokens=%zu intervals=%zu "
                     "wall=%.6fs rate=%.2f tok/s "
                     "(first output to last output; Qwen graph setup "
                     "precedes first output)\n",
                     timed_output_tokens, timed_output_tokens - 1,
                     output_wall_s,
                     static_cast<double>(timed_output_tokens - 1) / output_wall_s);
        }
    }
    // TEMPORARY DIAGNOSTIC -- see this function's top-of-function comment.
    LOG_INFO("[REQUEST-DIAG] lmhead(norm+proj)=%.3fs vramlog(cudaMemGetInfo)=%.3fs\n",
             diag_lmhead_ms / 1000.0, diag_vramlog_ms / 1000.0);
    // TEMPORARY DIAGNOSTIC (2026-09-12) -- layer_loop_total is the FULL
    // wall-clock time of layers_forward_gguf's per-layer loop, every layer,
    // summed across this request's prefill call + all decode-step calls
    // (see g_diag_layer_loop_total_ms's own comment, execution_layer.cpp).
    // Compare against request_wall_ms above: if it's close, the ~21s/
    // request gap between [REQUEST]'s wall_ms and its named buckets
    // (attn=/route=/expert=/dense_gpu=) is genuinely inside this loop's own
    // orchestration. t_prefetch is printed alongside it because it is
    // ALREADY an existing, real PERF_START/PERF_END(t_prefetch) counter
    // (execution_layer.cpp's DEPTH-1/ATTN-PILOT/DEPTH-2 speculative pilot
    // block) that is captured correctly in every Snapshot diff but was
    // never actually printed in print_summary/print_delta's format
    // strings -- so it has been silently invisible in every [REQUEST] line
    // to date despite running substantial CPU work (rmsnorm + a full
    // dense_proj router matvec x3, plus RAM/VRAM residency scans) every
    // single layer transition, unconditionally, regardless of whether any
    // of the actual prefetch/promotion flags it feeds are even enabled.
    // attn_call/ffn_call: wall-clock measured around the SAME calls that
    // feed t_attn/t_moe_expert (request_delta.t_attn / .t_moe_expert) --
    // see g_diag_attn_call_ms/g_diag_ffn_call_ms's own comment
    // (execution_layer.cpp). Large wall vs. named-counter gaps here would
    // mean async GPU dispatch returns before the work actually lands, with
    // PERF_SCOPE's RAII destructor stopping the clock too early.
    // hc_hooks/layer_input_hook: this request's own share of two
    // PerfCounters atomics that exist but were never wired into
    // Snapshot/print_summary at all (see the capture site above).
    LOG_INFO("[REQUEST-DIAG2] layer_loop_total=%.3fs t_prefetch(pilot, already-collected-but-never-printed)=%.3fs "
             "attn_call_wall=%.3fs(t_attn=%.3fs) ffn_call_wall=%.3fs(t_moe_expert=%.3fs) "
             "hc_hooks=%.3fs layer_input_hook=%.3fs\n",
             diag_get_layer_loop_total_ms() / 1000.0, request_delta.t_prefetch,
             diag_get_attn_call_ms() / 1000.0, request_delta.t_attn,
             diag_get_ffn_call_ms() / 1000.0, request_delta.t_moe_expert,
             perf().t_hc_hooks.load() - diag_hc_hooks_start,
             perf().t_layer_input_hook.load() - diag_layer_input_hook_start);
    const double decode_layer_ms = diag_get_decode_layer_loop_ms();
    const double decode_attn_ms = diag_get_decode_attn_call_ms();
    const double decode_ffn_ms = diag_get_decode_ffn_call_ms();
    const double decode_qwen_cpu_ms = diag_get_decode_qwen_cpu_graph_ms();
    const double decode_qwen_shared_submit_ms =
        diag_get_decode_qwen_shared_submit_ms();
    const double decode_qwen_cpu_offload_wait_ms =
        diag_get_decode_qwen_cpu_offload_wait_ms();
    const double decode_qwen_cpu_offload_total_ms =
        diag_get_decode_qwen_cpu_offload_total_ms();
    const double decode_qwen_cpu_offload_fence_wait_ms =
        diag_get_decode_qwen_cpu_offload_fence_wait_ms();
    const double decode_qwen_cpu_offload_h2d_ms =
        diag_get_decode_qwen_cpu_offload_h2d_ms();
    const double decode_qwen_cpu_offload_ring_reuse_wait_ms =
        diag_get_decode_qwen_cpu_offload_ring_reuse_wait_ms();
    const uint64_t decode_qwen_cpu_offload_cold_slots =
        diag_get_decode_qwen_cpu_offload_cold_slots();
    const uint64_t decode_qwen_cpu_offload_worker_calls =
        diag_get_decode_qwen_cpu_offload_worker_calls();
    const uint64_t decode_qwen_cpu_offload_worker_successes =
        diag_get_decode_qwen_cpu_offload_worker_successes();
    const uint64_t decode_qwen_cpu_offload_worker_failures =
        diag_get_decode_qwen_cpu_offload_worker_failures();
    const uint64_t decode_qwen_cpu_offload_fenced_calls =
        diag_get_decode_qwen_cpu_offload_fenced_calls();
    const uint64_t decode_qwen_cpu_offload_fence_failures =
        diag_get_decode_qwen_cpu_offload_fence_failures();
    const double decode_residual_ms =
        std::max(0.0, decode_layer_ms - decode_attn_ms - decode_ffn_ms);
    const double decode_hc_ms = diag_get_decode_hc_ms();
    const double decode_hc_pre_ms = diag_get_decode_hc_pre_ms();
    const double decode_hc_post_ms = diag_get_decode_hc_post_ms();
    const double decode_layer_input_ms = diag_get_decode_layer_input_ms();
    const double decode_other_ms = std::max(
        0.0, decode_residual_ms - decode_hc_ms - decode_layer_input_ms -
                 diag_get_decode_pilot_ms());
    const double decode_tokens =
        std::max(1.0, (double)request_delta.n_tokens_generated);
    LOG_INFO("[REQUEST-DECODE-DIAG] tokens=%.0f layer_loop=%.3fs (%.3fms/token) "
             "attention_call=%.3fs (%.3fms/token) "
             "ffn_call=%.3fs (%.3fms/token) "
             "qwen_cpu_routed=%.3fs (%.3fms/token) "
             "qwen_shared_submit=%.3fs (%.3fms/token) "
             "qwen_cpu_offload_wait=%.3fs (%.3fms/token) "
             "qwen_cpu_offload_total=%.3fs (%.3fms/token) "
             "qwen_cpu_offload_fence_wait=%.3fs (%.3fms/token) "
             "qwen_cpu_offload_h2d=%.3fs (%.3fms/token) "
             "qwen_cpu_offload_ring_reuse=%.3fs (%.3fms/token) "
             "qwen_cpu_offload_cold_slots=%llu (%.3f/token) "
             "qwen_cpu_offload_workers=%llu success=%llu failure=%llu "
             "fenced=%llu fence_failures=%llu "
             "residual_scheduler_hc_route=%.3fs (%.3fms/token), "
             "hc=%.3fs (%.3fms/token; pre=%.3f, post=%.3f), "
             "pre_attn=%.3f, pre_ffn=%.3f, "
             "layer_input=%.3fs (%.3fms/token), "
             "other=%.3fs (%.3fms/token) "
             "pilot=%.3fs (%.3fms/token)\n",
             decode_tokens, decode_layer_ms / 1000.0,
             decode_layer_ms / decode_tokens,
             decode_attn_ms / 1000.0, decode_attn_ms / decode_tokens,
             decode_ffn_ms / 1000.0, decode_ffn_ms / decode_tokens,
             decode_qwen_cpu_ms / 1000.0,
             decode_qwen_cpu_ms / decode_tokens,
             decode_qwen_shared_submit_ms / 1000.0,
             decode_qwen_shared_submit_ms / decode_tokens,
             decode_qwen_cpu_offload_wait_ms / 1000.0,
             decode_qwen_cpu_offload_wait_ms / decode_tokens,
             decode_qwen_cpu_offload_total_ms / 1000.0,
             decode_qwen_cpu_offload_total_ms / decode_tokens,
             decode_qwen_cpu_offload_fence_wait_ms / 1000.0,
             decode_qwen_cpu_offload_fence_wait_ms / decode_tokens,
             decode_qwen_cpu_offload_h2d_ms / 1000.0,
             decode_qwen_cpu_offload_h2d_ms / decode_tokens,
             decode_qwen_cpu_offload_ring_reuse_wait_ms / 1000.0,
             decode_qwen_cpu_offload_ring_reuse_wait_ms / decode_tokens,
             (unsigned long long)decode_qwen_cpu_offload_cold_slots,
             (double)decode_qwen_cpu_offload_cold_slots / decode_tokens,
             (unsigned long long)decode_qwen_cpu_offload_worker_calls,
             (unsigned long long)decode_qwen_cpu_offload_worker_successes,
             (unsigned long long)decode_qwen_cpu_offload_worker_failures,
             (unsigned long long)decode_qwen_cpu_offload_fenced_calls,
             (unsigned long long)decode_qwen_cpu_offload_fence_failures,
             decode_residual_ms / 1000.0,
             decode_residual_ms / decode_tokens,
             decode_hc_ms / 1000.0, decode_hc_ms / decode_tokens,
             decode_hc_pre_ms / decode_tokens,
             decode_hc_post_ms / decode_tokens,
             diag_get_decode_hc_attn_pre_ms() / decode_tokens,
             diag_get_decode_hc_ffn_pre_ms() / decode_tokens,
             decode_layer_input_ms / 1000.0,
             decode_layer_input_ms / decode_tokens,
             decode_other_ms / 1000.0, decode_other_ms / decode_tokens,
             diag_get_decode_pilot_ms() / 1000.0,
             diag_get_decode_pilot_ms() / decode_tokens);
    // TEMPORARY DIAGNOSTIC (2026-09-12) -- phase-by-phase bisection of
    // dsv41_attention_gguf's ratio!=0 branch (the thing attn_call_wall/
    // t_attn above already proved costs ~20-21s/request for this model).
    // qrope/kvrope/perhead/outproj run on EVERY call (all layers, all
    // tokens); ownskv/indexer_qk/indexer_score only run on owns_kv/
    // owns_index layers respectively -- their own *_calls counts are
    // printed alongside them so a small per-request total isn't misread as
    // "cheap per call" when few layers ever take that branch (see
    // g_diag_dsv41_* comment, attention_layer.cpp). woa_dequant is a
    // subset of outproj isolating the one-time WOA weight dequant.
    LOG_INFO("[REQUEST-DIAG3] dsv41_attn_calls=%.0f qrope=%.3fs kvrope=%.3fs "
             "ownskv=%.3fs(calls=%.0f) indexer_qk=%.3fs indexer_score=%.3fs(idx_calls=%.0f) "
             "perhead=%.3fs outproj=%.3fs(woa_dequant=%.3fs,calls=%.0f)\n",
             diag_get_dsv41_calls(),
             diag_get_dsv41_qrope_ms() / 1000.0,
             diag_get_dsv41_kvrope_ms() / 1000.0,
             diag_get_dsv41_ownskv_ms() / 1000.0, diag_get_dsv41_ownskv_calls(),
             diag_get_dsv41_indexer_qk_ms() / 1000.0,
             diag_get_dsv41_indexer_score_ms() / 1000.0,
             diag_get_dsv41_ownsindex_calls(),
             diag_get_dsv41_perhead_ms() / 1000.0,
             diag_get_dsv41_outproj_ms() / 1000.0,
             diag_get_dsv41_woa_dequant_ms() / 1000.0,
             diag_get_dsv41_woa_dequant_calls());

    // Inter-request decay of prefill->decode retention stamps. Fires once
    // per request, right after the REQUEST line, so the numbers above still
    // describe the request that just ran. See
    // RAMSafetyManager::decay_prefill_demand for why this is a decay rather
    // than a bulk release of the retained set.
    // No-ops internally when prefill_retention_weight is 0, so this costs
    // nothing when the feature is off.
    if (engine.prefill_retention_decay) {
        ram_mgr.decay_prefill_demand(engine);
    }

    // Accumulate this request's own wall time into the session-wide
    // active-processing total -- deliberately separate from wall-clock
    // session_elapsed_s (main.cpp), which would otherwise silently include
    // idle time between requests (REPL waiting on the next prompt) as if
    // it were processing time. See t_active_processing's declaration.
    PerfCounters::atomic_add(perf().t_active_processing, request_wall_ms / 1000.0);
    perf().n_requests.fetch_add(1, std::memory_order_relaxed);

    // Per-layer cache heatmaps -- once per request (not per token, to avoid
    // flooding), showing which layers ended up hot in VRAM vs host RAM.
    // Requires log_level = "DEBUG" (same as print_delta's per-token lines).
    if (ram_mgr.vram_cache) ram_mgr.vram_cache->log_expert_heatmap(engine.model_file.architecture_config.n_layers);
    ram_mgr.log_host_cache_heatmap(engine);

    if (!bench_silent) {
        std::cout << "\n[Generation Complete]\n";
    }
}
