// Qwen4Exp full graph: multi-token decode window (MTP verification).
//
// Runs `S` consecutive tokens through the decode graph in one scheduler
// submission. The graph was built with g.S == S (engine.qwen4exp_decode_window)
// and shares the ordinary decode state arena, so after the call the live
// recurrent/KV/PLE state stands after the last token of the window. A caller
// that must keep only a prefix restores a checkpoint taken before the window
// (ggml_qwen4exp_graph_checkpoint.cpp) and replays the prefix.

#include <set>
#include <fstream>
#include <numeric>
#include "ggml_qwen4exp_graph_internal.hpp"
#include "nvtx_range.hpp"

// Optional scheduler attribution hook: present only when the GGML tree was
// built with the ZEROMOE_SCHED_TIMING instrumentation. Weak, so a prebuilt
// tree without it still links.
extern "C" void zeromoe_sched_timing_window() __attribute__((weak));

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

bool qwen4exp_read_dflash2_argmax(std::vector<int32_t> &out) {
  if (!g_graph || !g_graph->dflash2_argmax) return false;
  ggml_tensor *t = g_graph->dflash2_argmax;
  out.assign((size_t)t->ne[0], -1);
  ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(int32_t));
  return true;
}

bool qwen4exp_read_dflash2_head_in(int D, std::vector<float> &out) {
  if (!g_graph || !g_graph->dflash2_head_in) return false;
  ggml_tensor *t = g_graph->dflash2_head_in;
  if (t->ne[0] != D) return false;
  const int64_t rows = t->ne[1];
  out.assign(static_cast<size_t>(rows) * D, 0.0f);
  for (int64_t r = 0; r < rows; ++r)
    ggml_backend_tensor_get(t, out.data() + size_t(r) * D, size_t(r) * t->nb[1],
                            size_t(D) * sizeof(float));
  return true;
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
      // (this is the layout Draft::inject() and probe_acceptance() consume).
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
  const unsigned int lane_epoch = EarlyReadyLane::advance_epoch();
  for (auto &entry : g.early_ready) {
    entry.second->expected_pos = pos_base;
    entry.second->residency_ready = false;
    entry.second->reset_for_call(lane_epoch);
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
  // Async lanes: the device handshake can complete before the worker's tail, so
  // join the workers before anything reads their counters.
  for (auto &entry : g.early_ready) entry.second->wait_idle();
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
    // Diagnostic A/B for mtp_target_head_subset: the full head was scored in
    // this same window, so every support row must match it bit for bit.
    if (g.head_verify_logits && !g.head_subset_ids.empty()) {
      const int64_t n_sub = static_cast<int64_t>(g.head_subset_ids.size());
      std::vector<float> compact(size_t(n_sub) * size_t(S));
      std::vector<float> full(size_t(vocab) * size_t(S));
      ggml_backend_tensor_get(g.logits, compact.data(), 0,
                              compact.size() * sizeof(float));
      ggml_backend_tensor_get(g.head_verify_logits, full.data(), 0,
                              full.size() * sizeof(float));
      size_t compared = 0, exact = 0;
      double maxdiff = 0.0;
      std::vector<uint8_t> in_support(size_t(vocab), 0);
      for (int32_t id : g.head_subset_ids) in_support[size_t(id)] = 1;
      size_t argmax_outside = 0;
      for (int s = 0; s < S; ++s) {
        const float *row = full.data() + size_t(s) * size_t(vocab);
        const int64_t am = std::max_element(row, row + vocab) - row;
        if (!in_support[size_t(am)]) ++argmax_outside;
      }
      for (int s = 0; s < S; ++s)
        for (int64_t p = 0; p < n_sub; ++p) {
          const float a = compact[size_t(s) * size_t(n_sub) + size_t(p)];
          const float b =
              full[size_t(s) * size_t(vocab) +
                   size_t(g.head_subset_ids[size_t(p)])];
          ++compared;
          if (std::memcmp(&a, &b, sizeof(float)) == 0) ++exact;
          maxdiff = std::max(maxdiff, double(std::fabs(a - b)));
        }
      // How much target probability mass the support truncation removes
      // (T=0.6, the sampling temperature) and how of the full-head top-1.
      {
        constexpr float T = 0.6f;
        static double worst_mass = 0.0, sum_mass = 0.0;
        static size_t rows_seen = 0, top1_missing = 0;
        for (int s = 0; s < S; ++s) {
          const float *row = full.data() + size_t(s) * size_t(vocab);
          float mx = -INFINITY;
          for (int64_t i = 0; i < int64_t(vocab); ++i) mx = std::max(mx, row[i]);
          double all = 0.0, out = 0.0;
          int64_t am = 0;
          float amv = -INFINITY;
          for (int64_t i = 0; i < int64_t(vocab); ++i) {
            const double e = std::exp(double(row[i] - mx) / T);
            all += e;
            if (!in_support[size_t(i)]) out += e;
            if (row[i] > amv) { amv = row[i]; am = i; }
          }
          const double frac = all > 0.0 ? out / all : 0.0;
          worst_mass = std::max(worst_mass, frac);
          sum_mass += frac;
          ++rows_seen;
          if (!in_support[size_t(am)]) ++top1_missing;
        }
        if (rows_seen % 200 == 0)
          LOG_INFO("[QWEN4EXP-TARGET-HEAD-MASS] rows=%zu mass_outside_support_mean=%.5f "
                   "worst=%.5f top1_outside=%zu (%.3f%%)\n", rows_seen,
                   sum_mass / double(rows_seen), worst_mass, top1_missing,
                   100.0 * double(top1_missing) / double(rows_seen));
      }
      static int verify_reports = 0;
      static std::set<int> outside_seen;
      // Collect every full-head top-k id that the current support cannot score:
      // widening the support by the union over a corpus makes the sampler's
      // candidate set identical to the full-vocabulary one.
      static std::vector<int> order = std::vector<int>(size_t(vocab));
      for (int s = 0; s < S; ++s) {
        const float *row = full.data() + size_t(s) * size_t(vocab);
        std::iota(order.begin(), order.end(), 0);
        const int k = std::min<int>(64, int(vocab));
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [row](int a, int b) { return row[a] > row[b]; });
        for (int i = 0; i < k; ++i)
          if (!in_support[size_t(order[size_t(i)])])
            outside_seen.insert(order[size_t(i)]);
      }
      if (const char *dump = std::getenv("ZEROMOE_TARGET_HEAD_SUPPORT_DUMP");
          dump && dump[0] && verify_reports % 50 == 49) {
        if (std::ofstream out(dump, std::ios::trunc); out) {
          for (int id : outside_seen) out << id << '\n';
        }
        LOG_INFO("[QWEN4EXP-TARGET-HEAD-OUTSIDE] windows=%d distinct_outside_ids=%zu\n",
                 verify_reports + 1, outside_seen.size());
      }
      if (verify_reports++ < 400) {
        int64_t fam0 = -1;
        {
          const float *row = full.data();
          fam0 = std::max_element(row, row + vocab) - row;
        }
        LOG_INFO("[QWEN4EXP-TARGET-HEAD-VERIFY] rows=%d compared=%zu exact=%zu "
                 "maxdiff=%.3g full_argmax_outside_subset=%zu "
                 "full_argmax0=%lld top0=%d\n",
                 S, compared, exact, maxdiff, argmax_outside,
                 (long long)fam0, g_window_topk_ids.empty() ? -1
                                                            : g_window_topk_ids[0]);
      }
    }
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

  // Per-phase split of the window graph, same 100+4*l+{0,1,2,3} markers the
  // S==1 decode path uses (layer input, post-attention, MoE fork input, layer
  // output). This is the verify-window cost that decides whether MTP can beat
  // plain decode, so attribute it before changing anything.
  if (g.decode_markers_enabled && !g.decode_markers.empty()) {
    static int windows_seen = 0;
    ++windows_seen;
    if (windows_seen % 8 == 1) {
      std::vector<std::pair<int, cudaEvent_t>> seq;
      seq.reserve(g.decode_markers.size());
      for (const auto &marker : g.decode_markers)
        if (marker->slot >= 100 && marker->slot < 1000 && marker->event)
          seq.emplace_back(marker->slot, marker->event);
      std::sort(seq.begin(), seq.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });
      double attn = 0.0, hc = 0.0, moe = 0.0, gap = 0.0, total = 0.0;
      for (size_t i = 0; i + 1 < seq.size(); ++i) {
        float e = 0.0f;
        if (cudaEventElapsedTime(&e, seq[i].second, seq[i + 1].second) != cudaSuccess)
          continue;
        switch (seq[i].first % 4) {
          case 0: attn += e; break;
          case 1: hc += e; break;
          case 2: moe += e; break;
          default: gap += e; break;
        }
        total += e;
      }
      LOG_INFO("[QWEN4EXP-WINDOW-BREAKDOWN] S=%d attn=%.2fms hc=%.2fms "
               "moe=%.2fms gap=%.2fms total=%.2fms (per window)\n",
               S, attn, hc, moe, gap, total);
      // GDN sub-phase split (slots 1000+6*layer+k, k=0..5): attribute the
      // attention phase of GDN layers to projections / conv-input prep /
      // conv+silu / q-k norms / recurrent core / output projection.
      // Full-attention layers have no GDN markers.
      {
        auto find_event = [&](int slot) -> cudaEvent_t {
          for (const auto &marker : g.decode_markers)
            if (marker->event && marker->slot == slot) return marker->event;
          return nullptr;
        };
        const char *names[6] = {"proj", "prep", "conv", "norm", "core", "out"};
        double sub[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        int counted = 0;
        for (int l = 0; l < 40; ++l) {
          cudaEvent_t t_in = find_event(100 + 4 * l);
          cudaEvent_t m[6];
          bool have = t_in != nullptr;
          for (int k = 0; k < 6 && have; ++k) {
            m[k] = find_event(1000 + 6 * l + k);
            have = m[k] != nullptr;
          }
          if (!have) continue;
          float e = 0.0f;
          bool ok = cudaEventElapsedTime(&e, t_in, m[0]) == cudaSuccess;
          if (ok) sub[0] += e;
          for (int k = 1; ok && k < 6; ++k) {
            float d = 0.0f;
            ok = cudaEventElapsedTime(&d, m[k - 1], m[k]) == cudaSuccess;
            if (ok) sub[k] += d;
          }
          if (ok) ++counted;
        }
        if (counted > 0)
          LOG_INFO("[QWEN4EXP-GDN-SPLIT] layers=%d %s=%.2fms %s=%.2fms "
                   "%s=%.2fms %s=%.2fms %s=%.2fms %s=%.2fms (per window)\n",
                   counted, names[0], sub[0], names[1], sub[1], names[2],
                   sub[2], names[3], sub[3], names[4], sub[4], names[5],
                   sub[5]);
      }
      // Per-layer attribution: log each layer's attn/hc/moe once in a while so
      // the slow layer class (GDN vs full attention) is visible.
      if (windows_seen == 33 || windows_seen == 97) {
        std::vector<double> per_attn(40, 0.0), per_hc(40, 0.0), per_moe(40, 0.0);
        int per_layers = 0;
        for (size_t i = 0; i + 1 < seq.size(); ++i) {
          const int slot = seq[i].first;
          const int layer = (slot - 100) / 4;
          if (layer < 0 || layer >= int(per_attn.size())) continue;
          float e = 0.0f;
          if (cudaEventElapsedTime(&e, seq[i].second, seq[i + 1].second) != cudaSuccess)
            continue;
          switch (slot % 4) {
            case 0: per_attn[size_t(layer)] += e; break;
            case 1: per_hc[size_t(layer)] += e; break;
            case 2: per_moe[size_t(layer)] += e; break;
            default: break;
          }
          if (slot % 4 == 0) ++per_layers;
        }
        char line[2048];
        size_t off = 0;
        for (int l = 0; l < int(per_attn.size()); ++l)
          off += snprintf(line + off, sizeof(line) - off, "%s%d:%.2f/%.2f/%.2f",
                          l ? " " : "", l, per_attn[size_t(l)],
                          per_hc[size_t(l)], per_moe[size_t(l)]);
        LOG_INFO("[QWEN4EXP-WINDOW-PERLAYER] S=%d marker_pairs=%zu layers=%d %s\n",
                 S, seq.size(), per_layers, line);
      }

      // Profiler-free lane attribution (nsys distorts this workload by ~25%,
      // so these host timings are the acceptance numbers). Per-layer medians
      // summed over layers estimate one window's lane cost: `wait` is the
      // pre-fork wait for the layer input, `cpu` the cold MoE on the host
      // team, `gap` the host span to the next lane's entry (merge + next
      // submission). Same accounting as the S=1 path's
      // [QWEN4EXP-LAYER-BREAKDOWN].
      double lane_wait = 0.0, lane_cpu = 0.0, lane_gap = 0.0;
      int lane_layers = 0;
      for (const auto &entry : g.early_ready) {
        const auto &lane = *entry.second;
        if (lane.calls == 0)
          continue;
        lane_wait += double(lane.median_wait_us());
        lane_cpu += double(lane.median_cpu_us());
        lane_gap += double(lane.median_gap_us());
        ++lane_layers;
      }
      if (lane_layers > 0)
        LOG_INFO("[QWEN4EXP-WINDOW-LANES] S=%d layers=%d wait=%.2fms "
                 "cpu=%.2fms gap=%.2fms total=%.2fms (per window)\n",
                 S, lane_layers, lane_wait / 1000.0, lane_cpu / 1000.0,
                 lane_gap / 1000.0,
                 (lane_wait + lane_cpu + lane_gap) / 1000.0);
      if (lane_layers > 0 && windows_seen % 64 == 1) {
        struct LaneSample {
          int layer;
          int64_t wait_us, cpu_us, gap_us;
        };
        std::vector<LaneSample> detail;
        detail.reserve(g.early_ready.size());
        for (const auto &entry : g.early_ready) {
          const auto &lane = *entry.second;
          if (lane.calls == 0)
            continue;
          detail.push_back({entry.first, lane.median_wait_us(),
                            lane.median_cpu_us(), lane.median_gap_us()});
        }
        std::sort(detail.begin(), detail.end(), [](const auto &a, const auto &b) {
          return a.wait_us + a.gap_us > b.wait_us + b.gap_us;
        });
        LOG_INFO("[QWEN4EXP-WINDOW-LANE-TOP] S=%d sample=%d top=%zu\n",
                 S, windows_seen, std::min<size_t>(5, detail.size()));
        for (size_t i = 0; i < std::min<size_t>(5, detail.size()); ++i) {
          const auto &lane = detail[i];
          LOG_INFO("[QWEN4EXP-WINDOW-LANE-TOP] rank=%zu layer=%d "
                   "wait=%.3fms cpu=%.3fms gap=%.3fms total=%.3fms\n",
                   i + 1, lane.layer, lane.wait_us / 1000.0,
                   lane.cpu_us / 1000.0, lane.gap_us / 1000.0,
                   (lane.wait_us + lane.cpu_us + lane.gap_us) / 1000.0);
        }
      }

      // The per-layer markers start at the first layer and end at the last
      // layer's output, so `total` above excludes the output head. Slots 0/1/2
      // are the LM-head input, logits-ready and graph-end events; grouping them
      // out makes the residual host time explicit instead of guessed:
      //   wall (host clock) - total - lm - tail = submit + readback + sync.
      cudaEvent_t lm_in = nullptr, lm_out = nullptr, end_ev = nullptr;
      for (const auto &marker : g.decode_markers) {
        if (!marker || !marker->event)
          continue;
        if (marker->slot == 0)
          lm_in = marker->event;
        else if (marker->slot == 1)
          lm_out = marker->event;
        else if (marker->slot == 2)
          end_ev = marker->event;
      }
      double lm = 0.0, tail = 0.0;
      float e = 0.0f;
      if (lm_in && lm_out && cudaEventElapsedTime(&e, lm_in, lm_out) == cudaSuccess)
        lm = e;
      if (lm_out && end_ev && cudaEventElapsedTime(&e, lm_out, end_ev) == cudaSuccess)
        tail = e;
      const double wall = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start).count();
      LOG_INFO("[QWEN4EXP-WINDOW-TAIL] S=%d layers_total=%.2fms lm_head=%.2fms "
               "after_logits=%.2fms wall_run_readback=%.2fms residual_host=%.2fms "
               "(per window)\n",
               S, total, lm, tail, wall,
               wall - total - lm - tail);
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
    // Measured +0.9% with an identical token stream. ZEROMOE_COMMIT_SYNC=1
    // restores the old blocking behaviour.
    static const bool commit_sync = std::getenv("ZEROMOE_COMMIT_SYNC") != nullptr;
    if (commit_sync && cudaStreamSynchronize(stream) != cudaSuccess)
      return false;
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
