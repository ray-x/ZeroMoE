// Qwen4Exp full graph: multi-token decode window (MTP verification).
//
// Runs `S` consecutive tokens through the decode graph in one scheduler
// submission. The graph was built with g.S == S (engine.qwen4exp_decode_window)
// and shares the ordinary decode state arena, so after the call the live
// recurrent/KV/PLE state stands after the last token of the window. A caller
// that must keep only a prefix restores a checkpoint taken before the window
// (ggml_qwen4exp_graph_checkpoint.cpp) and replays the prefix.

#include "weak_symbol.hpp"
#include <fstream>
#include "ggml_qwen4exp_graph_internal.hpp"
#include "nvtx_range.hpp"

// Optional scheduler attribution hook: present only when the GGML tree was
// built with the ZEROMOE_SCHED_TIMING instrumentation. Weak, so a prebuilt
// tree without it still links.
#if defined(_WIN32)
static void (*const zeromoe_sched_timing_window)() = nullptr;  // hooks are strong there, and no patch defines this one
#else
extern "C" void zeromoe_sched_timing_window() ZM_WEAK;
#endif

#if defined(ZEROMOE_USE_GGML_CUDA)

using namespace qwen4exp_graph;

static std::vector<int32_t> g_window_topk_ids;
static int g_window_topk_k = 0;
static int g_window_topk_rows = 0;

const std::vector<int32_t> *qwen4exp_window_topk_ids(int &k, int &rows) {
  k = g_window_topk_k;
  rows = g_window_topk_rows;
  return g_window_topk_ids.empty() ? nullptr : &g_window_topk_ids;
}

bool qwen4exp_read_dflash2_taps(int n_taps, int D, std::vector<float> &out) {
  if (!g_graph || g_graph->dflash2_taps.empty()) return false;
  if (static_cast<int>(g_graph->dflash2_taps.size()) != n_taps) return false;
  const int64_t rows = g_graph->dflash2_taps.front().second->ne[1];
  out.assign(static_cast<size_t>(rows) * n_taps * D, 0.0f);
  for (int tap = 0; tap < n_taps; ++tap) {
    ggml_tensor *t = g_graph->dflash2_taps[size_t(tap)].second;
    if (!t || t->ne[0] != D || t->ne[1] != rows) return false;
    for (int64_t r = 0; r < rows; ++r) {
      // position-major: one row of n_taps * D floats per position, tap 0 first
      // (this is the layout Draft::inject() consumes).
      const size_t dst = (size_t(r) * size_t(n_taps) + size_t(tap)) * size_t(D);
      ggml_backend_tensor_get(t, out.data() + dst, size_t(r) * t->nb[1],
                              size_t(D) * sizeof(float));
    }
  }
  return true;
}

bool qwen4exp_full_graph_window_run(StreamingEngine &engine, int S, int pos_base,
                                    const int *token_ids, float *logits,
                                    float *wide) {
  if (!full_graph_decode_enabled_for_engine(engine) || !token_ids || !logits ||
      !wide || pos_base < 0 || !g_graph || !g_graph->ready ||
      !g_graph->decode_mode || g_graph->engine != &engine || g_graph->S != S ||
      S < 1 || pos_base + S > g_graph->kv_capacity ||
      g_graph->position_ids_per_token != 1 ||
      engine.family_ops.family != ModelFamily::Qwen4Exp)
    return false;
  FullGraph &g = *g_graph;
  const size_t W = static_cast<size_t>(g.D) * g.HC;
  // mtp_target_head_subset scores only the draft support rows; the readback
  // rebuilds the full-vocabulary rows from the device top-k either way.
  const int64_t head_rows =
      g.head_subset_ids.empty()
          ? static_cast<int64_t>(engine.model_file.architecture_config.vocab)
          : static_cast<int64_t>(g.head_subset_ids.size());
  if (engine.hc_stream_elems() < W * static_cast<size_t>(S) || !g.input ||
      !g.logits || ggml_nelements(g.logits) <
          static_cast<int64_t>(S) * head_rows ||
      !g.final_streams ||
      static_cast<size_t>(ggml_nelements(g.final_streams)) != W * S)
    return false;
  if (has_ple_layer(engine.model_file.architecture_config) && !g.ple_embedding)
    return false;

  ZE_NVTX("win.run");
  std::memcpy(g.input->data, engine.hc_stream_data(),
              W * static_cast<size_t>(S) * sizeof(float));
  auto *positions = static_cast<int32_t *>(g.positions->data);
  for (int i = 0; i < S; ++i)
    positions[i] = pos_base + i;
  auto *mask = static_cast<ggml_fp16_t *>(g.attn_mask->data);
  for (int i = 0; i < S; ++i)
    for (int k = 0; k < g.kv_capacity; ++k)
      mask[static_cast<size_t>(i) * g.kv_capacity + k] =
          ggml_fp32_to_fp16(k <= pos_base + i ? 0.0f : -INFINITY);
  auto *indices = static_cast<int32_t *>(g.decode_indices->data);
  for (int i = 0; i < S; ++i)
    for (int h = 0; h < g.Hkv; ++h)
      indices[i * g.Hkv + h] = h * g.kv_capacity + pos_base + i;

  // Same per-submission preamble as qwen4exp_full_graph_decode_run.
  if (!qwen4exp_stage_layer13_before_graph(g, pos_base))
    return false;
  if (zeromoe_sched_timing_window) zeromoe_sched_timing_window();
  for (auto &entry : g.early_ready) {
    entry.second->expected_pos = pos_base;
    entry.second->residency_ready = false;
    entry.second->completed = false;
  }
  const auto start = std::chrono::steady_clock::now();
  {
    ZE_NVTX("win.submit");  // includes every CPU-split compute the scheduler runs inline
    if (ggml_backend_sched_graph_compute_async(g.sched, g.graph) != GGML_STATUS_SUCCESS)
      return false;
  }
  {
    ZE_NVTX("win.sync");
    ggml_backend_sched_synchronize(g.sched);
  }
  const int vocab = engine.model_file.architecture_config.vocab;
  {
    ZE_NVTX("win.readback");
    if (g.logits_topk_k > 0 && g.logits_topk_idx && g.logits_topk_val) {
      // Device top-k: read only k*S ids and values, then rebuild the logits
      // rows the sampler expects (values at their ids, -inf elsewhere).
      const int K = g.logits_topk_k;
      const size_t n = static_cast<size_t>(K) * static_cast<size_t>(S);
      std::vector<int32_t> ids(n);
      std::vector<float> vals(n);
      ggml_backend_tensor_get(g.logits_topk_idx, ids.data(), 0,
                              n * sizeof(int32_t));
      ggml_backend_tensor_get(g.logits_topk_val, vals.data(), 0,
                              n * sizeof(float));
      // A subset head yields positions in its own row space; map them back to
      // token ids so the sampler, the floor restore and the support list all
      // keep working in vocabulary space.
      if (!g.head_subset_ids.empty()) {
        const int32_t n_sub = static_cast<int32_t>(g.head_subset_ids.size());
        for (auto &v : ids)
          v = (v >= 0 && v < n_sub) ? g.head_subset_ids[size_t(v)] : -1;
      }
      static const float *last_buf = nullptr;
      static size_t last_elems = 0;
      static std::vector<int32_t> prev_ids;
      static int prev_K = 0, prev_S = 0;
      const size_t elems = static_cast<size_t>(S) * static_cast<size_t>(vocab);
      if (last_buf != logits || last_elems != elems) {
        // Finite floor: the window guard rejects non-finite logits, and
        // exp((floor - max)/T) underflows to 0 exactly like -inf would.
        std::fill(logits, logits + elems, -1.0e30f);
      } else {
        for (int s = 0; s < prev_S; ++s)
          for (int i = 0; i < prev_K; ++i) {
            const int32_t id = prev_ids[size_t(i) + size_t(s) * prev_K];
            if (id >= 0 && id < vocab) logits[size_t(s) * vocab + id] = -1.0e30f;
          }
      }
      for (int s = 0; s < S; ++s)
        for (int i = 0; i < K; ++i) {
          const int32_t id = ids[size_t(i) + size_t(s) * K];
          if (id >= 0 && id < vocab)
            logits[size_t(s) * vocab + id] = vals[size_t(i) + size_t(s) * K];
        }
      g_window_topk_ids = ids;
      g_window_topk_k = K;
      g_window_topk_rows = S;
      prev_ids = ids;
      prev_K = K;
      prev_S = S;
      last_buf = logits;
      last_elems = elems;
    } else {
      if (!g.head_subset_ids.empty())
        return false;  // a subset head needs the device top-k readback
      ggml_backend_tensor_get(g.logits, logits, 0,
                              static_cast<size_t>(S) * vocab * sizeof(float));
    }
    ggml_backend_tensor_get(g.final_streams, wide, 0, W * static_cast<size_t>(S) * sizeof(float));
  }
  // Diagnostic-only teacher-forced logit capture: row 0 of each window is the
  // pending (forced) token, so two builds fed the same token stream can be
  // compared by logits instead of sampled text (tools/compare_logits.py reads
  // the same record layout: uint32 step, uint32 n, n floats).
  if (const char *dump_path = std::getenv("ZEROMOE_WINDOW_LOGITS_DUMP");
      dump_path && dump_path[0]) {
    static std::ofstream dump_out(dump_path, std::ios::binary | std::ios::trunc);
    if (dump_out) {
      const uint32_t n = static_cast<uint32_t>(vocab);
      // Key every row on its token position: two builds accept different draft
      // counts, so window boundaries differ while the forced stream does not.
      for (int row = 0; row < S; ++row) {
        const uint32_t step = static_cast<uint32_t>(pos_base + row);
        dump_out.write(reinterpret_cast<const char *>(&step), sizeof(step));
        dump_out.write(reinterpret_cast<const char *>(&n), sizeof(n));
        dump_out.write(reinterpret_cast<const char *>(logits) +
                           static_cast<std::streamsize>(row) * n * sizeof(float),
                       static_cast<std::streamsize>(n) * sizeof(float));
      }
    }
  }

  // The graph has advanced the device state past the whole window. Host
  // metadata (PLE token window, positions) is applied by the commit below, so
  // a caller keeping only a prefix never sees the rejected tokens.
  g.window_tokens.assign(token_ids, token_ids + S);
  g.window_pos = pos_base;
  engine.qwen4exp_full_graph_output_ready = true;
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start).count();
  if (Logger::instance().would_log(LogLevel::DEBUG))
    LOG_DEBUG("[QWEN4EXP-WINDOW] pos=%d S=%d compute+readback=%.3f ms\n", pos_base, S, ms);
  return true;
}

// Keep the first `m` tokens of the window last run: make the device state the
// state after exactly those tokens and advance the host metadata to match.
// m == S is free (the graph already left the full-window state live).
bool qwen4exp_full_graph_window_commit(StreamingEngine &engine, int m) {
  ZE_NVTX("win.commit");
  if (!g_graph || !g_graph->ready || !g_graph->decode_mode ||
      g_graph->engine != &engine)
    return false;
  FullGraph &g = *g_graph;
  const int S = g.S;
  if (m < 1 || m > S || g.window_pos < 0 ||
      static_cast<int>(g.window_tokens.size()) != S)
    return false;
  if (m < S) {
    if (g.window_gdn_states.size() != g.gdn_state_storage.size() ||
        g.window_conv_in.size() != g.gdn_hist_storage.size() ||
        cudaSetDevice(g.device) != cudaSuccess)
      return false;
    cudaStream_t stream = zeromoe_ggml_backend_cuda_get_stream(g.cuda_raw);
    const size_t state_bytes = static_cast<size_t>(g.gdn_hd) * g.gdn_hd *
                               g.Hv_gdn * sizeof(float);
    const size_t hist_w = static_cast<size_t>(g.d_conv - 1) * sizeof(float);
    for (size_t j = 0; j < g.gdn_state_storage.size(); ++j) {
      const ggml_tensor *snap = g.window_gdn_states[j][static_cast<size_t>(m - 1)];
      const ggml_tensor *conv_in = g.window_conv_in[j];
      if (!snap || !snap->data || !conv_in || !conv_in->data ||
          cudaMemcpyAsync(g.gdn_state_storage[j]->data, snap->data, state_bytes,
                          cudaMemcpyDefault, stream) != cudaSuccess ||
          cudaMemcpy2DAsync(g.gdn_hist_storage[j]->data, hist_w,
                            static_cast<const char *>(conv_in->data) +
                                static_cast<size_t>(m) * sizeof(float),
                            conv_in->nb[1], hist_w, g.conv_dim,
                            cudaMemcpyDefault, stream) != cudaSuccess)
        return false;
    }
    if (g.window_ple_padded && g.ple_hist_storage) {
      const size_t ple_w = static_cast<size_t>(
          (engine.model_file.architecture_config.ple_conv_kernel - 1) *
          engine.model_file.architecture_config.ple_ngram_size) * sizeof(float);
      if (cudaMemcpy2DAsync(g.ple_hist_storage->data, ple_w,
                            static_cast<const char *>(g.window_ple_padded->data) +
                                static_cast<size_t>(m) * sizeof(float),
                            g.window_ple_padded->nb[1], ple_w,
                            static_cast<size_t>(g.D) * g.HC, cudaMemcpyDefault,
                            stream) != cudaSuccess)
        return false;
    }
    // The copies above are enqueued on the graph's own CUDA stream, so the next
    // window submission is already ordered after them; only a host reader would
    // need the barrier, and none exists between commit and the next submit.
    // Measured +0.9% with an identical token stream.
  }
  g.decode_last_pos = g.window_pos + m - 1;
  g.decode_host_state_dirty = prefill_state_handoff_enabled();
  if (has_ple_layer(engine.model_file.architecture_config)) {
    auto &hist = engine.qwen4exp_ple_tok_hist;
    for (int i = 0; i < m; ++i)
      hist.push_back(g.window_tokens[static_cast<size_t>(i)]);
    const int keep = std::max(0, engine.model_file.architecture_config.ple_ngram_size - 1);
    if (static_cast<int>(hist.size()) > keep)
      hist.erase(hist.begin(), hist.end() - keep);
    engine.qwen4exp_ple_next_pos = g.window_pos + m;
  }
  g.window_pos = -1;
  qwen4exp_promotion_step(g, m);
  return true;
}

#endif // ZEROMOE_USE_GGML_CUDA
