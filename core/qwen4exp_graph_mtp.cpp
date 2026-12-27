#include "qwen4exp_graph_mtp.hpp"

#include <array>

#include "engine.hpp"
#include "graph_settings_global.hpp"
#include "logger.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "ggml_qwen4exp_graph.hpp"
#include "mtp_graph_draft.hpp"
#include "mtp_graph_report.hpp"
#include "nvtx_range.hpp"
#include "mtp_graph_runtime.hpp"
#include "mtp_speculation.hpp"
#include "qwen4exp_mtp_graph.hpp"
#include "dflash2_draft.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <future>
#include <chrono>
#include <memory>

extern void layers_forward_gguf(StreamingEngine &engine,
                                RAMSafetyManager &ram_mgr,
                                LockFreePrefetcher &prefetcher,
                                float *hidden_states, int S, int pos_base,
                                const int *token_ids);
extern void hc_expand_embedding(StreamingEngine &engine,
                                const float *hidden_states, int S, int D);

namespace {

using namespace zeromoe::graph;

// qwen4exp_mtp_draft_budget_bytes (ggml_qwen4exp_graph.hpp) is the single
// source of truth for NextN weights + K/V + workspace.

struct MtpGraphPrefetchResult {
  std::unique_ptr<MtpGraphRuntime> runtime;
  std::string error;
  double factory_ms = 0.0;
};

struct MtpGraphPrefetchState {
  std::chrono::steady_clock::time_point started;
  std::future<MtpGraphPrefetchResult> future;
};

// Per-phase accounting for graph-native MTP, reported at DEBUG verbosity.
struct MtpProfile {
  double embed_ms = 0, prepare_ms = 0, run_ms = 0, copy_ms = 0, commit_ms = 0, draft_ms = 0;
  double draft_step_ms = 0, draft_rows_ms = 0;  // the two draft submission paths
  uint64_t windows = 0, drafts = 0, draft_steps = 0, draft_rows = 0;
};
MtpProfile g_profile;
double since_ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool all_finite(std::span<const float> v) {
  return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

// One token through the production full-graph decode path. Same bracket the
// generation loop uses (embedding -> HC expand -> layers_forward_gguf), with
// the logits destination installed for exactly this call and the wide
// pre-head residual read back from the graph. Anything that is not the full
// graph is an error: this path never falls back to layered execution.
class GraphTarget final : public SpecTarget {
 public:
  GraphTarget(StreamingEngine &engine, RAMSafetyManager &ram,
              LockFreePrefetcher &prefetcher)
      : engine_(engine), ram_(ram), prefetcher_(prefetcher) {}

  bool step(int token, int position, std::span<float> wide,
            std::span<float> logits, std::string &error) override {
    const auto &c = engine_.model_file.architecture_config;
    const size_t D = size_t(c.hidden), W = D * size_t(c.hc_mult);
    if (wide.size() != W || logits.size() != size_t(c.vocab)) {
      error = "target step buffers have the wrong size";
      return false;
    }
    hidden_.assign(D, 0.0f);
    if (!spec_embed_token(engine_, token, hidden_.data())) {
      error = "token embedding failed";
      return false;
    }
    hc_expand_embedding(engine_, hidden_.data(), 1, int(D));
    engine_.qwen4exp_full_graph_logits_ready = false;
    engine_.qwen4exp_full_graph_output_ready = false;
    engine_.qwen4exp_full_graph_logits_target = logits.data();
    engine_.qwen4exp_full_graph_logits_target_size = c.vocab;
    layers_forward_gguf(engine_, ram_, prefetcher_, hidden_.data(), 1, position, &token);
    engine_.qwen4exp_full_graph_logits_target = nullptr;
    engine_.qwen4exp_full_graph_logits_target_size = 0;
    if (!engine_.qwen4exp_full_graph_failure.empty()) {
      error = engine_.qwen4exp_full_graph_failure;
      return false;
    }
    if (!engine_.qwen4exp_full_graph_output_ready ||
        !engine_.qwen4exp_full_graph_logits_ready) {
      error = "target step did not execute on the full graph";
      return false;
    }
    engine_.qwen4exp_full_graph_logits_ready = false;
    if (engine_.qwen4exp_wide_out.size() != W) {
      error = "decode graph did not export the wide residual";
      return false;
    }
    std::copy(engine_.qwen4exp_wide_out.begin(), engine_.qwen4exp_wide_out.end(),
              wide.begin());
    if (!all_finite(wide) || !all_finite(logits)) {
      error = "target step produced non-finite output";
      return false;
    }
    return true;
  }

  bool save(int &handle, std::string &error) override {
    if (qwen4exp_full_graph_state_save(engine_, handle)) return true;
    error = "target state checkpoint failed (no live decode graph or out of memory)";
    return false;
  }
  bool restore(int handle, std::string &error) override {
    if (qwen4exp_full_graph_state_restore(engine_, handle)) return true;
    error = "target state restore failed (decode graph was rebuilt, e.g. KV capacity "
            "growth; raise ZEROMOE_QWEN4EXP_FULL_GRAPH_DECODE_KV_CAPACITY)";
    return false;
  }
  void release(int handle) override { qwen4exp_full_graph_state_release(handle); }

 private:
  StreamingEngine &engine_;
  RAMSafetyManager &ram_;
  LockFreePrefetcher &prefetcher_;
  std::vector<float> hidden_;
};

// Times the draft's steps without touching the shared GraphMtpDraft.
class TimedDraft final : public SpecDraft {
 public:
  explicit TimedDraft(SpecDraft &inner) : inner_(inner) {}
  bool step(int token, int position, std::span<const float> hidden,
            std::span<float> next_hidden, std::span<float> logits,
            std::string &error) override {
    ZE_NVTX("mtp.draft_step");
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = inner_.step(token, position, hidden, next_hidden, logits, error);
    g_profile.draft_ms += since_ms(t0);
    g_profile.draft_step_ms += since_ms(t0);
    ++g_profile.drafts;
    ++g_profile.draft_steps;
    return ok;
  }
  bool step_rows(std::span<const int> tokens, int position,
                 std::span<const float> hidden, std::span<float> next_hidden,
                 std::span<float> logits, std::string &error) override {
    ZE_NVTX("mtp.draft_step");
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = inner_.step_rows(tokens, position, hidden, next_hidden,
                                     logits, error);
    g_profile.draft_ms += since_ms(t0);
    g_profile.draft_rows_ms += since_ms(t0);
    g_profile.drafts += tokens.size();
    ++g_profile.draft_rows;
    return ok;
  }
  int max_rows() const override { return inner_.max_rows(); }
  // Forward the device top-k support: without it every draft sampling call scans the whole vocabulary.
  const std::vector<int> *last_support(int row) const override { return inner_.last_support(row); }
  bool rewind(int position, std::string &error) override { return inner_.rewind(position, error); }
  int next_position() const override { return inner_.next_position(); }
  bool skip_to(int position, std::string &error) override { return inner_.skip_to(position, error); }
 private:
  SpecDraft &inner_;
};

// Target that verifies a whole window of tokens in one pass of the decode graph
// (built for S = max_draft + 1 tokens). Per-token recurrent snapshots inside the
// graph let commit_prefix keep exactly the accepted tokens, so a rejection costs
// a few device copies instead of a restore plus replay.
class GraphWindowTarget final : public SpecTarget {
 public:
  GraphWindowTarget(StreamingEngine &engine, RAMSafetyManager &ram,
                    LockFreePrefetcher &prefetcher,
                    int window)
      : engine_(engine), ram_(ram), prefetcher_(prefetcher), window_(window) {}

  bool supports_batch() const override { return true; }
  bool supports_prefix_commit() const override { return true; }
  // Adaptive verify width: the caller has made the window-S graph current.
  void set_window(int window) { window_ = window; }
  // Resident window widths, ascending, the last one the primary (MTP gate).
  void set_widths(std::vector<int> widths) { widths_ = std::move(widths); }
  bool prepare_rows(int rows, std::string &error) override {
    if (widths_.size() < 2) return true;
    for (int w : widths_)
      if (w >= rows && qwen4exp_full_graph_select_window(engine_, w)) {
        window_ = w;
        ++width_rounds_[size_t(std::min(w, 8))];
        return true;
      }
    error = "no resident window graph holds the verify rows";
    return false;
  }
  const std::array<long, 9> &width_rounds() const { return width_rounds_; }
  // Device top-k support of the last verification window (ids per row), when
  // the window graph produced one; the sampler then skips its 248K scan.
  const std::vector<int> *last_logits_support(int row) const override {
    if (row < 0 || size_t(row) >= supports_.size() || supports_[size_t(row)].empty())
      return nullptr;
    return &supports_[size_t(row)];
  }

  bool step(int token, int position, std::span<float> wide, std::span<float> logits,
            std::string &error) override {
    const int tokens[1] = {token};
    return step_batch(std::span<const int>(tokens, 1), position, wide, logits, error) &&
           commit_prefix(1, error);
  }

  bool step_batch(std::span<const int> tokens, int position, std::span<float> wide,
                  std::span<float> logits, std::string &error) override {
    ZE_NVTX("mtp.verify_window");
    const auto &c = engine_.model_file.architecture_config;
    const size_t D = size_t(c.hidden), W = D * size_t(c.hc_mult), V = size_t(c.vocab);
    const size_t n = tokens.size();
    if (n == 0 || n > size_t(window_) || wide.size() != n * W || logits.size() != n * V) {
      error = "window step buffers have the wrong size";
      return false;
    }
    // The graph always runs `window_` tokens; the tail is padding whose rows
    // are discarded and whose state effects commit_prefix never keeps.
    auto t0 = std::chrono::steady_clock::now();
    padded_.assign(tokens.begin(), tokens.end());
    padded_.resize(size_t(window_), tokens.back());
    hidden_.assign(size_t(window_) * D, 0.0f);
    for (int i = 0; i < window_; ++i)
      if (!spec_embed_token(engine_, padded_[size_t(i)], hidden_.data() + size_t(i) * D)) {
        error = "token embedding failed";
        return false;
      }
    hc_expand_embedding(engine_, hidden_.data(), window_, int(D));
    g_profile.embed_ms += since_ms(t0);
    t0 = std::chrono::steady_clock::now();
    if (!qwen4exp_full_graph_decode_prepare(engine_, position, padded_.data()) ||
        !engine_.qwen4exp_full_graph_failure.empty()) {
      error = engine_.qwen4exp_full_graph_failure.empty()
                  ? "window decode graph is not ready" : engine_.qwen4exp_full_graph_failure;
      return false;
    }
    g_profile.prepare_ms += since_ms(t0);
    t0 = std::chrono::steady_clock::now();
    // A steady-state window verifies exactly `n == window_` tokens, so the run
    // can fill the caller's spans directly. Rebuilding the rows in the
    // intermediates and copying them out is a 2 MB host memcpy per window.
    const bool direct = n == size_t(window_);
    if (!direct) {
      all_logits_.resize(size_t(window_) * V);
      all_wide_.resize(size_t(window_) * W);
    }
    float *const logits_out = direct ? logits.data() : all_logits_.data();
    float *const wide_out = direct ? wide.data() : all_wide_.data();
    if (!qwen4exp_full_graph_window_run(engine_, window_, position, padded_.data(),
                                        logits_out, wide_out)) {
      error = "window decode graph execution failed";
      return false;
    }
    const double run_ms = since_ms(t0);
    g_profile.run_ms += run_ms;
    supports_.clear();
    int tk = 0, trows = 0;
    const auto *ids = qwen4exp_window_topk_ids(tk, trows);
    if (ids && tk > 0 && ids->size() >= size_t(tk) * size_t(trows)) {
      supports_.resize(size_t(trows));
      for (int r = 0; r < trows; ++r)
        supports_[size_t(r)].assign(ids->begin() + size_t(r) * tk,
                                    ids->begin() + size_t(r + 1) * tk);
    }
    // The window IS full-graph decode: it replays the decode graph over the
    // whole verify window. Account it like the S=1 path so the onboarding gate
    // ([MOE-GRAPH-GATE] graph_decode_runs) sees the deploys that actually ran.
    engine_.full_graph_decode_run_ns += static_cast<uint64_t>(run_ms * 1.0e6);
    ++engine_.full_graph_decode_runs;
    t0 = std::chrono::steady_clock::now();
    const float *logit_rows = direct ? logits.data() : all_logits_.data();
    if (!direct) {
      std::copy_n(all_logits_.begin(), n * V, logits.begin());
      std::copy_n(all_wide_.begin(), n * W, wide.begin());
    }
    // The window logits are a 2 MB full-vocabulary row per token, but every
    // consumer reads only the device top-k support (the rest is the -1e30
    // floor). Scanning just the support is equivalent and skips ~2 MB of reads
    // per window.
    bool finite_ok = all_finite(wide);
    if (finite_ok) {
      const bool full_scan =
          supports_.size() < size_t(n) || supports_.front().empty();
      if (full_scan) {
        finite_ok = all_finite(logits);
      } else {
        for (size_t r = 0; r < size_t(n) && finite_ok; ++r) {
          if (supports_[r].empty()) { finite_ok = all_finite(logits); break; }
          for (int id : supports_[r]) {
            if (id < 0 || id >= V) continue;
            uint32_t b = 0;
            const float v = logit_rows[r * size_t(V) + size_t(id)];
            std::memcpy(&b, &v, sizeof(b));
            if (((b >> 23) & 0xffu) == 0xffu) { finite_ok = false; break; }
          }
        }
      }
    }
    if (!finite_ok) {
      error = "window step produced non-finite output";
      return false;
    }
    g_profile.copy_ms += since_ms(t0);
    ++g_profile.windows;
    return true;
  }

  bool commit_prefix(int m, std::string &error) override {
    ZE_NVTX("mtp.commit_prefix");
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = qwen4exp_full_graph_window_commit(engine_, m);
    g_profile.commit_ms += since_ms(t0);
    if (ok) return true;
    error = "window prefix commit failed";
    return false;
  }

  bool save(int &handle, std::string &error) override {
    if (qwen4exp_full_graph_state_save(engine_, handle)) return true;
    error = "target state checkpoint failed";
    return false;
  }
  bool restore(int handle, std::string &error) override {
    if (qwen4exp_full_graph_state_restore(engine_, handle)) return true;
    error = "target state restore failed";
    return false;
  }
  void release(int handle) override { qwen4exp_full_graph_state_release(handle); }

 private:
  std::vector<int> widths_;
  std::array<long, 9> width_rounds_{};
  StreamingEngine &engine_;
  RAMSafetyManager &ram_;
  LockFreePrefetcher &prefetcher_;
  int window_;
  std::vector<std::vector<int>> supports_;
  std::vector<int> padded_;
  std::vector<float> hidden_, all_logits_, all_wide_;
};

}  // namespace

void qwen4exp_graph_mtp_prefill_begin(StreamingEngine &engine) {
  if (!engine.qwen4exp_mtp_prefetch_requested) return;
  engine.qwen4exp_mtp_prefetch_requested = false;
  if (zeromoe::graphsettings::active_settings().tun.mtp_prefill_overlap.value == 0) {
    LOG_INFO("[MTP-GRAPH-PREFETCH] disabled by graph_mtp_prefill_overlap=0\n");
    return;
  }
  if (engine.qwen4exp_mtp_prefetch_state ||
      engine.family_ops.family != ModelFamily::Qwen4Exp ||
      !engine.mtp_enabled || !engine.mtp_graph_native || !engine.has_mtp_model ||
      engine.max_t <= 0) {
    return;
  }

  qwen4exp_mtp::Options options;
  options.device = engine.draft_device();
  options.capacity = engine.max_t;
  // Two draft rows per submission only at depth 1: there the rebuild is almost
  // always exactly (catch-up, next proposal), so one replay covers it. At depth
  // >= 2 the drafting rows are sequential and a wider graph only pads them.
  options.tokens = engine.mtp_draft_tokens >= 2 && !engine.mtp_draft_dynamic ? 1 : 2;
  options.device_budget = qwen4exp_mtp_draft_budget_bytes(engine, options.capacity);
  options.cpu_experts = engine.draft_cpu_experts;
  options.cpu_threads = engine.omp_max_threads;
  constexpr size_t kDecodeAdmissionHeadroom = size_t{1} << 30;
  size_t free_bytes = 0, total_bytes = 0;
  const bool measured = cudaSetDevice(options.device) == cudaSuccess && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess;
  cudaSetDevice(engine.model_device());  // the draft may live on another GPU
  if (!measured || free_bytes < options.device_budget + kDecodeAdmissionHeadroom) {
    LOG_INFO("[MTP-GRAPH-PREFETCH] skipped: free=%.2f GiB, need at least %.2f GiB "
             "for draft budget plus decode-graph headroom; build will run after prefill\n",
             static_cast<double>(free_bytes) / (1024.0 * 1024.0 * 1024.0),
             static_cast<double>(options.device_budget + kDecodeAdmissionHeadroom) /
                 (1024.0 * 1024.0 * 1024.0));
    return;
  }
  std::shared_ptr<StreamingEngine> borrowed(std::shared_ptr<void>(), &engine);
  auto state = std::make_shared<MtpGraphPrefetchState>();
  state->started = std::chrono::steady_clock::now();
  state->future = std::async(std::launch::async, [borrowed, options] {
    const auto factory_started = std::chrono::steady_clock::now();
    std::string error;
    auto runtime = qwen4exp_mtp::create(borrowed, options, error);
    const double factory_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - factory_started).count();
    return MtpGraphPrefetchResult{std::move(runtime), std::move(error), factory_ms};
  });
  engine.qwen4exp_mtp_prefetch_state = state;
  LOG_INFO("[MTP-GRAPH-PREFETCH] started after target graph admission, capacity=%d\n",
           options.capacity);
}

bool qwen4exp_graph_mtp_run(StreamingEngine &engine, RAMSafetyManager &ram_mgr,
                            LockFreePrefetcher &prefetcher,
                            const std::vector<int> &prompt_ids,
                            const std::vector<float> &last_logits,
                            int max_new_tokens, int eos_id,
                            const zeromoe::graph::SpecDistribution &distribution,
                            std::vector<int> &sequence, std::mt19937 &rng,
                            const MtpEmitFn &emit, std::string &error,
                            const zeromoe::graph::SpecGreedy &greedy,
                            const zeromoe::graph::SpecSupport &support) {
  error.clear();
  const auto &c = engine.model_file.architecture_config;
  const size_t D = size_t(c.hidden), W = D * size_t(c.hc_mult), V = size_t(c.vocab);
  const size_t n = prompt_ids.size();
  if (engine.family_ops.family != ModelFamily::Qwen4Exp || !engine.has_mtp_model ||
      !engine.mtp_enabled || !engine.qwen4exp_wide_export || c.hc_mult <= 1) {
    error = "graph-native MTP needs Qwen4Exp, the shared MTP checkpoint, mtp_enabled "
            "and the wide-residual export";
    return false;
  }
  if (n == 0 || sequence != prompt_ids || last_logits.size() != V ||
      engine.qwen4exp_wide_prompt.size() != n * W || max_new_tokens <= 0) {
    error = "graph-native MTP needs the exported prompt rows and last-token logits "
            "of a fresh, fully prefilled prompt";
    return false;
  }

  const int max_draft = std::max(1, engine.mtp_draft_tokens);
  const int max_position = int(std::min<size_t>(
      size_t(std::max(engine.max_t, 1)), n + size_t(max_new_tokens) + size_t(max_draft) + 2));


  // Admission order matters: the target's decode graph must be resident BEFORE
  // the draft claims device memory, otherwise the draft starves the decode
  // build (which needs a safety floor of free VRAM), the build is declined, and
  // the target silently runs in a different configuration with different
  // numerics. Build it now, exactly as the ordinary loop does before step 0.
  const bool use_window = zeromoe::graphsettings::active_settings().tun.mtp_window.value != 0 &&
                          max_draft >= 1 &&
                          max_draft + 1 <= 8 &&
                          engine.family_ops.family == ModelFamily::Qwen4Exp;
  const int window = use_window ? max_draft + 1 : 1;
  const bool dynamic = use_window && engine.mtp_draft_dynamic && window > 2;
  engine.qwen4exp_decode_window = window;
  // Narrower window graphs beside the primary, sharing its device state, for
  // rounds that draft fewer tokens: spec_draft_p_min, or a length per step.
  std::vector<int> mtp_widths;
  if (dynamic || (use_window && engine.mtp_gate > 0.0 && !greedy))
    for (int w = 2; w < (dynamic ? window : std::min(window, 4)); ++w) mtp_widths.push_back(w);
  if (!mtp_widths.empty()) mtp_widths.push_back(window);
  engine.qwen4exp_window_widths.assign(mtp_widths.begin(),
                                       mtp_widths.empty() ? mtp_widths.end() : mtp_widths.end() - 1);
  {
    std::vector<int> build_tokens(size_t(window), prompt_ids.back());
    if (!qwen4exp_full_graph_decode_prepare(engine, int(n), build_tokens.data())) {
      error = "target decode graph could not be built before draft admission";
      return false;
    }
  }

  std::unique_ptr<MtpGraphRuntime> runtime;
  double factory_ms = 0.0, runtime_ms = 0.0, post_prefill_wait_ms = 0.0;
  double hidden_setup_ms = 0.0, measure_build_ms = 0.0, execution_build_ms = 0.0;
  double scheduler_alloc_ms = 0.0, reset_ms = 0.0;
  const char *setup_source = "sync";
  if (engine.qwen4exp_mtp_prefetch_state) {
    auto prefetch = std::static_pointer_cast<MtpGraphPrefetchState>(
        engine.qwen4exp_mtp_prefetch_state);
    engine.qwen4exp_mtp_prefetch_state.reset();
    const auto wait_started = std::chrono::steady_clock::now();
    MtpGraphPrefetchResult result;
    try {
      result = prefetch->future.get();
    } catch (const std::exception &exception) {
      error = std::string("prefill-overlapped MTP graph build threw: ") + exception.what();
      return false;
    }
    post_prefill_wait_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wait_started).count();
    runtime = std::move(result.runtime);
    error = std::move(result.error);
    if (!runtime && error.empty()) error = "prefill-overlapped MTP graph build failed";
    factory_ms = post_prefill_wait_ms;
    runtime_ms = result.factory_ms;
    hidden_setup_ms = std::max(0.0, runtime_ms - post_prefill_wait_ms);
    setup_source = "prefill-overlap";
  }
  const auto create_sync = [&]() {
    qwen4exp_mtp::Options options;
    options.device = engine.draft_device();
    options.capacity = max_position;
    options.tokens = engine.mtp_draft_tokens >= 2 && !engine.mtp_draft_dynamic ? 1 : 2;
    options.device_budget = qwen4exp_mtp_draft_budget_bytes(engine, options.capacity);
    options.cpu_experts = engine.draft_cpu_experts;
    options.cpu_threads = engine.omp_max_threads;
    // The engine outlives this call; the draft only borrows it.
    std::shared_ptr<StreamingEngine> borrowed(std::shared_ptr<void>(), &engine);
    const auto draft_setup_started = std::chrono::steady_clock::now();
    error.clear();
    runtime = qwen4exp_mtp::create(borrowed, options, error);
    cudaSetDevice(engine.model_device());  // the draft may live on another GPU
    factory_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - draft_setup_started).count();
    if (runtime) runtime_ms = runtime->memory().total_setup_ms;
    setup_source = "sync";
  };
  if (!runtime && error.empty()) create_sync();
  // The narrower verify graphs own scheduler workspaces; when the draft does not fit beside them (a prompt that leaves
  // less free memory), drop them and run this request at the primary width rather than failing it.
  if (!runtime && !mtp_widths.empty() && error.find("do not fit") != std::string::npos) {
    LOG_WARN("[MTP-GRAPH] %s; dropping the narrower verify graphs for this request\n", error.c_str());
    qwen4exp_full_graph_window_pool_reset();
    engine.qwen4exp_window_widths.clear();
    mtp_widths.clear();
    create_sync();
  }
  if (!runtime) {
    if (error.empty()) error = "MTP draft graph build failed";
    return false;
  }
  const auto &draft_memory = runtime->memory();
  measure_build_ms = draft_memory.measure_build_ms;
  execution_build_ms = draft_memory.execution_build_ms;
  scheduler_alloc_ms = draft_memory.scheduler_alloc_ms;
  reset_ms = draft_memory.reset_ms;
  LOG_INFO("[MTP-GRAPH-SETUP] factory_ms=%.2f runtime_ms=%.2f measure_build_ms=%.2f "
           "execution_build_ms=%.2f scheduler_alloc_ms=%.2f reset_ms=%.2f "
           "weights=%zu state=%zu device_workspace=%zu host_workspace=%zu "
           "post_prefill_wait_ms=%.2f hidden_ms=%.2f source=%s\n",
           factory_ms, runtime_ms, measure_build_ms, execution_build_ms,
           scheduler_alloc_ms, reset_ms,
           draft_memory.weights, draft_memory.state,
           draft_memory.device_workspace, draft_memory.host_workspace,
           post_prefill_wait_ms, hidden_setup_ms, setup_source);

  GraphTarget stepwise_target(engine, ram_mgr, prefetcher);
  GraphWindowTarget window_target(engine, ram_mgr, prefetcher, window);
  window_target.set_widths(mtp_widths);
  SpecTarget &target = use_window ? static_cast<SpecTarget &>(window_target)
                                  : static_cast<SpecTarget &>(stepwise_target);
  GraphMtpDraft draft(
      std::move(runtime),
      [&engine](int token, float *out) { return spec_embed_token(engine, token, out); }, D);

  SpecPrompt prompt;
  prompt.tokens = prompt_ids;
  prompt.wide = engine.qwen4exp_wide_prompt;
  prompt.last_logits = last_logits;

  SpecConfig config{V, W, max_draft, max_new_tokens, eos_id, max_position};
  config.draft_gate = mtp_widths.empty() ? 0.0f : float(engine.mtp_gate);
  // What the policy has learned about step times and confidence is kept between requests.
  static std::unique_ptr<zeromoe::spec::WindowPolicy> policy;
  static std::vector<int> policy_widths;
  if (dynamic && !mtp_widths.empty()) {
    if (!policy || policy_widths != mtp_widths) {
      zeromoe::spec::WindowPolicy::Options options;
      options.block = window;
      options.sizes = mtp_widths;
      options.plain = false;
      options.stepwise = true;
      policy = std::make_unique<zeromoe::spec::WindowPolicy>(options);
      policy_widths = mtp_widths;
    }
    policy->expect_change();
    config.policy = policy.get();
  }
  config.draft_prompt_window = static_cast<int>(std::max(0L, zeromoe::graphsettings::active_settings().tun.mtp_prompt_window.value));
  if (!spec_load_follow(engine.spec_follow_tokens, max_new_tokens, config.follow, error)) return false;
  if (!config.follow.empty())
    LOG_INFO("[MTP-GRAPH] following %zu given tokens (%s)\n", config.follow.size(),
             engine.spec_follow_tokens.c_str());
  std::vector<int> emitted_ids;
  SpecStats stats;
  TimedDraft timed_draft(draft);
  zeromoe::graph::detail::spec_timing() = {};
  const auto speculate_begin = std::chrono::steady_clock::now();
  const bool ok = speculate(
      target, timed_draft, config, prompt, distribution, rng,
      [&](int token) { emitted_ids.push_back(token); return spec_emit_token(sequence, token, eos_id, emit); },
      stats, error, greedy, support);
  spec_dump_tokens(engine.spec_follow_dump, emitted_ids);

  if (Logger::instance().would_log(LogLevel::DEBUG)) {
    const double total = since_ms(speculate_begin);
    LOG_DEBUG("[MTP-PROFILE] speculate=%.0fms windows=%llu: embed+expand=%.0f prepare=%.0f run=%.0f "
              "copy+finite=%.0f commit=%.0f | draft=%llu %.0f ms (single %llu %.0f / rows %llu %.0f) | other=%.0f ms\n",
              total, (unsigned long long)g_profile.windows, g_profile.embed_ms,
              g_profile.prepare_ms, g_profile.run_ms, g_profile.copy_ms, g_profile.commit_ms,
              (unsigned long long)g_profile.drafts, g_profile.draft_ms,
              (unsigned long long)g_profile.draft_steps, g_profile.draft_step_ms,
              (unsigned long long)g_profile.draft_rows, g_profile.draft_rows_ms,
              total - g_profile.embed_ms - g_profile.prepare_ms - g_profile.run_ms -
                  g_profile.copy_ms - g_profile.commit_ms - g_profile.draft_ms);
    const auto &st = zeromoe::graph::detail::spec_timing();
    LOG_DEBUG("[SPEC-PROFILE] residual=%.1f sample=%.1f emit=%.1f ctx=%.1f samp2=%.1f "
              "pre=%.1f accept=%.1f probs=%.1f judge=%.1f ms\n",
              st.residual, st.sample, st.emit, st.ctx, st.samp2, st.pre, st.accept,
              st.probs, st.judge);
  }
  mtp_graph_report(stats);
  if (!mtp_widths.empty()) {
    const auto &wr = window_target.width_rounds();
    LOG_INFO("[MTP-GRAPH] gate=%.3f gated_rounds=%llu verify widths S=2..4: %ld,%ld,%ld\n",
             engine.mtp_gate, (unsigned long long)stats.gated_rounds, wr[2], wr[3], wr[4]);
    if (config.policy)
      LOG_INFO("[MTP-GRAPH] step ms for 1 to 3 drafts: %.2f %.2f %.2f\n", policy->cost(2), policy->cost(3),
               window > 3 ? policy->cost(4) : 0.0);
    qwen4exp_full_graph_window_pool_reset();
    engine.qwen4exp_window_widths.clear();
  }
  return ok;
}

// DFlash2 block drafter on the full-graph target (spec_type = "dflash2"),
// greedy only. Per round: draft a block from the anchor (the last emitted,
// not yet forwarded token), verify [anchor, d1..dK] in one window pass, emit
// the matching prefix plus the target's own next token, keep exactly those
// rows (commit_prefix) and inject their taps into the drafter's ring.
bool qwen4exp_graph_dflash2_run(StreamingEngine &engine, RAMSafetyManager &ram_mgr,
                                LockFreePrefetcher &prefetcher,
                                const std::vector<int> &prompt_ids,
                                const std::vector<float> &last_logits,
                                int max_new_tokens, int eos_id,
                                const zeromoe::graph::SpecDistribution &distribution,
                                std::vector<int> &sequence, std::mt19937 &rng,
                                const MtpEmitFn &emit, std::string &error,
                                const zeromoe::graph::SpecGreedy &greedy) {
  error.clear();
  const auto &c = engine.model_file.architecture_config;
  const size_t D = size_t(c.hidden), W = D * size_t(c.hc_mult), V = size_t(c.vocab);
  const size_t n = prompt_ids.size();
  const int n_taps = int(engine.dflash2_tap_layers.size());
  if (engine.family_ops.family != ModelFamily::Qwen4Exp || !engine.dflash2_enabled || n_taps == 0) {
    error = "DFlash2 needs Qwen4Exp and spec_type = \"dflash2\"";
    return false;
  }
  if (!greedy && !distribution) {
    error = "DFlash2 needs a greedy selector or a sampling distribution";
    return false;
  }
  // Sampled mode: the proposals are deterministic (q = one-hot on the draft
  // token), so exact speculative sampling accepts draft d with probability
  // p(d) and, on rejection, draws from p with d removed and renormalized.
  std::vector<float> probs;
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  // Device top-k ids of the target row being judged (null: dense path). The
  // sampler then skips its full-vocabulary scan, and the draws run over the
  // support only; both samplers normalize by the running total, so the
  // rejection residual needs no explicit renormalization.
  const std::vector<int> *row_support = nullptr;
  auto row_probs = [&](std::span<const float> row, bool &sparse) -> bool {
    zeromoe::graph::detail::g_input_support = row_support;
    const bool ok = distribution(row, sequence, probs) && probs.size() == row.size();
    zeromoe::graph::detail::g_input_support = nullptr;
    sparse = false;
    if (ok && row_support && !row_support->empty()) {
      // A repetition penalty bypasses the input support; use the sparse draw
      // only when the support carries the whole (normalized) distribution.
      double mass = 0.0;
      for (int id : *row_support)
        if (id >= 0 && size_t(id) < probs.size()) mass += probs[size_t(id)];
      sparse = mass > 1.0 - 1e-5;
    }
    return ok;
  };
  auto draw = [&](bool sparse) {
    return sparse ? zeromoe::graph::detail::sample_sparse(probs, *row_support, rng)
                  : zeromoe::graph::detail::sample_probs(probs, rng);
  };
  auto pick = [&](std::span<const float> row, int &tok) -> bool {
    if (greedy) return greedy(row, sequence, tok) && tok >= 0;
    bool sparse = false;
    if (!row_probs(row, sparse)) return false;
    tok = draw(sparse);
    return tok >= 0;
  };
  // Verify one proposal against a target row: true when accepted; otherwise
  // `tok` holds the target's own token for this position.
  auto judge = [&](std::span<const float> row, int proposal, int &tok) -> bool {
    if (greedy) {
      if (!greedy(row, sequence, tok) || tok < 0) return false;
      return true;
    }
    bool sparse = false;
    if (!row_probs(row, sparse)) return false;
    const float pd = proposal >= 0 && size_t(proposal) < probs.size() ? probs[size_t(proposal)] : 0.0f;
    if (pd > 0.0f && unit(rng) < pd) {
      tok = proposal;
      return true;
    }
    if (proposal >= 0 && size_t(proposal) < probs.size()) probs[size_t(proposal)] = 0.0f;
    tok = draw(sparse);
    return tok >= 0;
  };
  if (n == 0 || sequence != prompt_ids || last_logits.size() != V || max_new_tokens <= 0) {
    error = "DFlash2 needs the last-token logits of a fresh, fully prefilled prompt";
    return false;
  }
  const size_t tap_row = size_t(n_taps) * D;

  // 1. Prompt taps, read before the decode graph replaces the prefill graph.
  std::vector<float> prompt_taps;
  if (!qwen4exp_read_dflash2_taps(n_taps, int(D), prompt_taps) || prompt_taps.empty()) {
    error = "prefill did not publish DFlash2 taps";
    return false;
  }
  const size_t prompt_rows = std::min(n, prompt_taps.size() / tap_row);
  const int first_row_pos = int(n - prompt_rows);  // a chunked prefill keeps its last chunk

  // 2. Target window graph before the drafter claims device memory.
  const int proposals = std::clamp(engine.mtp_draft_tokens, 1, 7);
  const int window = proposals + 1;
  engine.qwen4exp_decode_window = window;
  // Adaptive width: window graphs of 2 and 4 rows beside the full window.
  std::vector<int> widths;
  if (engine.dflash2_gate > 0.0)
    for (int w : {2, 4})
      if (w < window) widths.push_back(w);
  widths.push_back(window);
  engine.qwen4exp_window_widths.assign(widths.begin(), widths.end() - 1);
  {
    std::vector<int> build_tokens(size_t(window), prompt_ids.back());
    if (!qwen4exp_full_graph_decode_prepare(engine, int(n), build_tokens.data())) {
      error = "target window graph could not be built before draft admission";
      return false;
    }
  }

  // 3. Drafter (device-resident) and its ring over the prompt.
  const auto t_load = std::chrono::steady_clock::now();
  std::unique_ptr<zeromoe::dflash2::Draft> draft;
  {
    std::string load_err;
    for (const auto &shard : engine.model_file.shard_paths) {
      draft = zeromoe::dflash2::Draft::load(engine.dflash2_model_path, shard,
                                            engine.draft_device(),
                                            load_err, engine.dflash2_vocab,
                                            engine.dflash2_weights);
      if (draft) break;
    }
    cudaSetDevice(engine.model_device());  // the draft may live on another GPU
    if (!draft) {
      error = "DFlash2 draft load failed: " + load_err;
      return false;
    }
  }
  if (draft->n_taps() != n_taps || draft->n_embd() != int(D)) {
    error = "DFlash2 draft tap shape does not match the target";
    return false;
  }
  for (size_t r = 0; r < prompt_rows; ++r)
    if (!draft->inject(prompt_taps.data() + r * tap_row, first_row_pos + int(r))) {
      error = "DFlash2 prompt inject failed";
      return false;
    }
  const double load_ms = since_ms(t_load);
  LOG_INFO("[DFLASH2-RUN] window=%d proposals=%d prompt_rows=%zu/%zu setup_ms=%.1f gate=%.3f widths=%zu\n",
           window, proposals, prompt_rows, n, load_ms, engine.dflash2_gate, widths.size());

  // 4. The prefill's own next token is the first anchor.
  int anchor = -1;
  if (!pick(std::span<const float>(last_logits), anchor)) {
    error = "token selection failed";
    return false;
  }
  int emitted = 1;
  if (!spec_emit_token(sequence, anchor, eos_id, emit)) return true;

  GraphWindowTarget target(engine, ram_mgr, prefetcher, window);
  std::vector<int> tokens(static_cast<size_t>(window), 0);
  std::vector<float> wide(size_t(window) * W), logits(size_t(window) * V), taps;
  long rounds = 0, accepted_total = 0;
  long hist[8] = {0};
  double draft_ms = 0, verify_ms = 0, inject_ms = 0;
  std::vector<float> verify_each, draft_each;
  int pos = int(n);
  long width_rounds[9] = {0};
  while (emitted < max_new_tokens) {
    zeromoe::dflash2::DraftResult block;
    auto t0 = std::chrono::steady_clock::now();
    if (!draft->draft(anchor, pos, block) || block.tokens.size() < size_t(proposals)) {
      error = "DFlash2 draft failed";
      return false;
    }
    draft_each.push_back(float(since_ms(t0)));
    draft_ms += draft_each.back();
    // Width of this round: proposals while the cumulative confidence holds,
    // rounded up to the smallest resident window (its extra rows are free).
    int S = window;
    if (widths.size() > 1) {
      int want = proposals;
      double p = 1.0;
      for (int i = 0; i < proposals && i < int(block.confidence.size()); ++i) {
        p *= block.confidence[size_t(i)];
        if (p < engine.dflash2_gate) { want = std::max(i, 1); break; }
      }
      S = window;
      for (int w : widths)
        if (w >= want + 1 && qwen4exp_full_graph_select_window(engine, w)) { S = w; break; }
      if (S == window && !qwen4exp_full_graph_select_window(engine, window)) {
        error = "DFlash2 primary window graph is not resident";
        return false;
      }
      target.set_window(S);
    }
    const int round_proposals = S - 1;
    ++width_rounds[S];
    tokens.assign(size_t(S), 0);
    tokens[0] = anchor;
    for (int i = 0; i < round_proposals; ++i) tokens[size_t(i + 1)] = block.tokens[size_t(i)];
    const std::span<float> wide_s(wide.data(), size_t(S) * W);
    const std::span<float> logits_s(logits.data(), size_t(S) * V);
    t0 = std::chrono::steady_clock::now();
    if (!target.step_batch(tokens, pos, wide_s, logits_s, error)) return false;
    verify_each.push_back(float(since_ms(t0)));
    verify_ms += verify_each.back();
    // Taps of this window, read before commit_prefix touches the graph state.
    if (!qwen4exp_read_dflash2_taps(n_taps, int(D), taps) ||
        taps.size() < size_t(S) * tap_row) {
      error = "window did not publish DFlash2 taps";
      return false;
    }
    // Row r decides the target's token at pos + r + 1: the argmax (greedy),
    // or the proposal accepted / the residual draw (sampled).
    int m = 0, next = -1;
    bool stop = false;
    for (int r = 0; r < S; ++r) {
      int tok = -1;
      const std::span<const float> row(logits.data() + size_t(r) * V, V);
      row_support = target.last_logits_support(r);
      const bool ok = r < round_proposals ? judge(row, tokens[size_t(r + 1)], tok) : pick(row, tok);
      row_support = nullptr;
      if (!ok || tok < 0) {
        error = "token selection failed";
        return false;
      }
      ++emitted;
      if (!spec_emit_token(sequence, tok, eos_id, emit) || emitted >= max_new_tokens) {
        stop = true;
        next = tok;
        break;
      }
      if (r < round_proposals && tok == tokens[size_t(r + 1)]) {
        ++m;
        continue;
      }
      next = tok;
      break;
    }
    ++rounds;
    accepted_total += m;
    ++hist[std::min(m, 7)];
    if (stop) break;
    if (!target.commit_prefix(m + 1, error)) return false;
    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r <= m; ++r)
      if (!draft->inject(taps.data() + size_t(r) * tap_row, pos + r)) {
        error = "DFlash2 inject failed";
        return false;
      }
    inject_ms += since_ms(t0);
    pos += m + 1;
    anchor = next;
  }
  spec_dump_tokens(engine.spec_follow_dump, std::vector<int>(sequence.begin() + long(n), sequence.end()));
  auto median = [](std::vector<float> v) {
    if (v.empty()) return 0.0f;
    std::nth_element(v.begin(), v.begin() + long(v.size() / 2), v.end());
    return v[v.size() / 2];
  };
  LOG_INFO("[DFLASH2-RUN] median draft=%.2f verify=%.2f ms; first verify=%.2f ms\n",
           median(draft_each), median(verify_each), verify_each.empty() ? 0.0f : verify_each.front());
  const double nr = rounds ? double(rounds) : 1.0;
  LOG_INFO("[DFLASH2-RUN] rounds=%ld emitted=%d tokens/round=%.3f accepted/proposed=%.3f "
           "draft=%.2f verify=%.2f inject=%.2f ms/round hist=%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld\n",
           rounds, emitted, double(accepted_total) / nr + 1.0,
           double(accepted_total) / (nr * proposals), draft_ms / nr, verify_ms / nr,
           inject_ms / nr, hist[0], hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7]);
  if (widths.size() > 1)
    LOG_INFO("[DFLASH2-RUN] verify widths S=2..8: %ld,%ld,%ld,%ld,%ld,%ld,%ld rounds\n", width_rounds[2],
             width_rounds[3], width_rounds[4], width_rounds[5], width_rounds[6], width_rounds[7], width_rounds[8]);
  // Leave the primary (full-window) graph current for whatever runs next.
  qwen4exp_full_graph_window_pool_reset();
  engine.qwen4exp_window_widths.clear();
  return true;
}

#else  // !ZEROMOE_USE_GGML_CUDA

void qwen4exp_graph_mtp_prefill_begin(StreamingEngine &) {}

bool qwen4exp_graph_mtp_run(StreamingEngine &, RAMSafetyManager &, LockFreePrefetcher &,
                            const std::vector<int> &, const std::vector<float> &, int, int,
                            const zeromoe::graph::SpecDistribution &, std::vector<int> &,
                            std::mt19937 &, const MtpEmitFn &, std::string &error,
                            const zeromoe::graph::SpecGreedy &) {
  error = "graph-native MTP requires the CUDA build";
  return false;
}

bool qwen4exp_graph_dflash2_run(StreamingEngine &, RAMSafetyManager &, LockFreePrefetcher &,
                                const std::vector<int> &, const std::vector<float> &, int, int,
                                const zeromoe::graph::SpecDistribution &, std::vector<int> &,
                                std::mt19937 &, const MtpEmitFn &, std::string &error,
                                const zeromoe::graph::SpecGreedy &) {
  error = "DFlash2 requires the CUDA build";
  return false;
}

#endif
