// cluster_range_driver.cpp -- runs token files through a layer range and exchanges boundary files with the neighbouring
// node (docs/design/cluster-pipeline.md). It is the file-transport form of the two-node pipeline:
//
//   node A  --cluster-layer-range 0:24   --cluster-boundary-out DIR_A      writes DIR_A/b_<step>.f32  (streams after layer 23)
//   node B  --cluster-layer-range 24:48  --cluster-boundary-in  DIR_A
//                                        --cluster-boundary-out DIR_B      writes DIR_B/logits_<step>.f32
//   whole   (no range)                   --cluster-boundary-out DIR_R      writes DIR_R/logits_<step>.f32
//
// The whole-model run uses this same code, so the reference and the split are produced by one driver. Both consume the same
// prompt-token and decode-token files (the decode tokens are fed as inputs, i.e. teacher-forced), so the logits files of the
// last node and of the whole-model run must be bit-identical for the split to be correct.
//
// Steps: "prefill" (or "prefill_cNNN" per chunk when prefill_batch_tokens is set), then "decNNNN" per decode token.
#include "engine_runner.hpp"
#include "generation_loop.hpp"

#include <chrono>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

namespace {

namespace fs = std::filesystem;

bool read_ints(const std::string &path, std::vector<int> &out, std::string &err) {
  std::ifstream in(path);
  if (!in) { err = "cannot open token file: " + path; return false; }
  int v = 0;
  while (in >> v) out.push_back(v);
  if (out.empty()) { err = "no token ids in " + path; return false; }
  return true;
}

bool read_f32(const fs::path &path, size_t count, std::vector<float> &out, std::string &err) {
  std::error_code ec;
  const auto bytes = fs::file_size(path, ec);
  if (ec) { err = "cannot stat boundary file " + path.string() + ": " + ec.message(); return false; }
  if (bytes != count * sizeof(float)) {
    err = "boundary file " + path.string() + " is " + std::to_string(bytes) + " bytes, expected " +
          std::to_string(count * sizeof(float));
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  out.resize(count);
  in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(bytes));
  if (!in) { err = "short read: " + path.string(); return false; }
  return true;
}

bool write_f32(const fs::path &path0, const float *data, size_t count, std::string &err) {
  // Written under a temporary name and renamed, so a polling reader on the other node never sees a partial file.
  const fs::path path = path0.string() + ".tmp";
  struct Rename { const fs::path &from, &to; ~Rename() { std::error_code ec; fs::rename(from, to, ec); } } rename_on_exit{path, path0};
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(count * sizeof(float)));
  if (!out) { err = "cannot write " + path.string(); return false; }
  return true;
}

// Polls for a file written by the neighbouring node (live mode). Gives up after 15 minutes.
bool wait_for_file(const fs::path &path, std::string &err) {
  for (int i = 0; i < 900 * 200; ++i) {
    std::error_code ec;
    if (fs::exists(path, ec)) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  err = "timed out waiting for " + path.string();
  return false;
}

bool write_token(const fs::path &path0, int tok, std::string &err) {
  const fs::path path = path0.string() + ".tmp";
  {
    std::ofstream out(path, std::ios::trunc);
    out << tok << "\n";
    if (!out) { err = "cannot write " + path.string(); return false; }
  }
  std::error_code ec;
  fs::rename(path, path0, ec);
  if (ec) { err = "cannot rename " + path.string(); return false; }
  return true;
}

}  // namespace

std::expected<void, std::string> EngineRunner::run_range_driver() {
  const auto &c = engine.model_file.architecture_config;
  const int D = c.hidden, HC = c.hc_mult, V = c.vocab, NL = c.n_layers;
  const bool dsv41 = engine.family_ops.family == ModelFamily::DeepSeek_V41;
  const int lo = config.cluster_layer_lo;
  const int hi = config.cluster_layer_hi > 0 ? config.cluster_layer_hi : NL;
  const bool first = lo == 0, last = hi == NL;
  std::string err;
  if (HC <= 1) return std::unexpected("range driver: needs a hyper-connection model (qwen4exp)");
  if (config.cluster_boundary_out.empty()) return std::unexpected("range driver: --cluster-boundary-out is required");
  if (!first && config.cluster_boundary_in.empty())
    return std::unexpected("range driver: a range that does not start at layer 0 needs --cluster-boundary-in");
  if (first && !config.cluster_boundary_in.empty())
    return std::unexpected("range driver: a range that starts at layer 0 takes no --cluster-boundary-in");
  std::vector<int> prompt, forced;
  const int live = config.cluster_live_steps;
  if (!read_ints(config.cluster_prompt_tokens, prompt, err)) return std::unexpected("range driver: " + err);
  if (live > 0) {
    if (first && !last && config.cluster_token_dir.empty())
      return std::unexpected("range driver: live mode on the first node needs --cluster-token-dir (the head node's out dir)");
    forced.assign(static_cast<size_t>(live), 0);  // filled as tokens are produced
  } else if (!read_ints(config.cluster_decode_tokens, forced, err)) {
    return std::unexpected("range driver: " + err);
  }
  if (prompt.size() < 2) return std::unexpected("range driver: the prompt needs at least 2 tokens (S > 1 prefill graph)");
  const fs::path in_dir = config.cluster_boundary_in, out_dir = config.cluster_boundary_out;
  std::error_code ec;
  fs::create_directories(out_dir, ec);
  if (ec) return std::unexpected("range driver: cannot create " + out_dir.string() + ": " + ec.message());
  LOG_INFO("[RANGE-DRIVER] layers [%d,%d) of %d (%s%s): %zu prompt tokens, %zu decode tokens, in=%s out=%s\n", lo, hi, NL,
           first ? "embeds" : "reads boundary", last ? ", computes logits" : ", writes boundary", prompt.size(),
           forced.size(), in_dir.empty() ? "-" : in_dir.string().c_str(), out_dir.string().c_str());

  std::vector<float> logits(static_cast<size_t>(V));
  int head_argmax = -1;                // head node: greedy token of the step just computed
  std::vector<int> generated;          // head node, live mode: every sampled token in order
  // Timing: compute = the layer range only (layers_forward_gguf incl. the host embed/expand and the output read-back of
  // the graph); io = boundary/logits file read+write. Files stand in for the network here, so io is not link time.
  struct StepTime { std::string tag; double compute_ms, io_ms; };
  std::vector<StepTime> times;
  using Clock = std::chrono::steady_clock;
  auto ms_since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
  auto step = [&](const std::string &tag, const int *ids, int S, int pos) -> std::expected<void, std::string> {
    const size_t stream_floats = static_cast<size_t>(S) * HC * D;
    double io_ms = 0.0;
    std::vector<float> hidden(static_cast<size_t>(S) * D, 0.0f);
    if (first) {
      for (int s = 0; s < S; ++s) embed_token(engine, ids[s], D, hidden.data() + static_cast<size_t>(s) * D);
      hc_expand_embedding(engine, hidden.data(), S, D);
    } else {
      std::vector<float> in;
      const auto t_io = Clock::now();
      if (live > 0 && !wait_for_file(in_dir / ("b_" + tag + ".f32"), err)) return std::unexpected("range driver: " + err);
      if (!read_f32(in_dir / ("b_" + tag + ".f32"), stream_floats, in, err)) return std::unexpected("range driver: " + err);
      engine.hc_stream_buf = std::move(in);
      if (dsv41) {
        std::vector<float> carry;
        const auto path = in_dir / ("carry_" + tag + ".f32");
        if (live > 0 && !wait_for_file(path, err)) return std::unexpected("range driver: " + err);
        if (!read_f32(path, HC, carry, err)) return std::unexpected("range driver: " + err);
        engine.hc_pending_pre_mix = std::move(carry);
      }
      io_ms += ms_since(t_io);
    }
    if (last) {
      engine.qwen4exp_full_graph_logits_target = logits.data();
      engine.qwen4exp_full_graph_logits_target_size = V;
      engine.qwen4exp_full_graph_logits_ready = false;
    }
    const auto t_fwd = Clock::now();
    layers_forward_gguf(engine, ram_mgr, prefetcher, hidden.data(), S, pos, ids);
    const double compute_ms = ms_since(t_fwd);
    engine.qwen4exp_full_graph_logits_target = nullptr;
    engine.qwen4exp_full_graph_logits_target_size = 0;
    engine.full_graph_output_ready = false;
    engine.qwen4exp_full_graph_output_ready = false;
    if (!engine.qwen4exp_full_graph_failure.empty())
      return std::unexpected("range driver: graph failed at step " + tag + ": " + engine.qwen4exp_full_graph_failure);
    if (last) {
      if (!engine.qwen4exp_full_graph_logits_ready)
        return std::unexpected("range driver: the graph produced no logits at step " + tag);
      engine.qwen4exp_full_graph_logits_ready = false;
      head_argmax = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      const auto t_io = Clock::now();
      if (live > 0) {
        generated.push_back(head_argmax);
        if (!first && !write_token(out_dir / ("tok_" + tag + ".txt"), head_argmax, err)) return std::unexpected("range driver: " + err);
      }
      if (!write_f32(out_dir / ("logits_" + tag + ".f32"), logits.data(), logits.size(), err))
        return std::unexpected("range driver: " + err);
      io_ms += ms_since(t_io);
    } else {
      if (engine.hc_stream_elems() < stream_floats)
        return std::unexpected("range driver: no boundary streams were produced at step " + tag);
      const auto t_io = Clock::now();
      if (!write_f32(out_dir / ("b_" + tag + ".f32"), engine.hc_stream_data(), stream_floats, err))
        return std::unexpected("range driver: " + err);
      if (dsv41 && !write_f32(out_dir / ("carry_" + tag + ".f32"),
          engine.hc_pending_pre_mix.data(), HC, err))
        return std::unexpected("range driver: " + err);
      io_ms += ms_since(t_io);
    }
    times.push_back({tag, compute_ms, io_ms});
    LOG_INFO("[RANGE-TIME] step=%s tokens=%d pos=%d compute_ms=%.3f io_ms=%.3f bytes=%zu\n", tag.c_str(), S, pos, compute_ms,
             io_ms, stream_floats * sizeof(float));
    return {};
  };

  const int n = static_cast<int>(prompt.size());
  const int chunk = dsv41 ? 1 : (engine.prefill_batch_tokens > 0 ? engine.prefill_batch_tokens : n);
  int chunk_index = 0;
  if (live > 0 && !dsv41 && chunk < n) return std::unexpected("range driver: live mode needs an unchunked prefill (prefill_batch_tokens >= prompt length)");
  for (int pos = 0; pos < n; pos += chunk, ++chunk_index) {
    const int S = std::min(chunk, n - pos);
    if (!dsv41 && S < 2) return std::unexpected("range driver: a prefill chunk of " + std::to_string(S) + " token(s); pick a batch size that leaves 2 or more");
    char tag[32];
    if (pos + S == n) std::snprintf(tag, sizeof(tag), "prefill");
    else std::snprintf(tag, sizeof(tag), "prefill_c%03d", chunk_index);
    if (auto r = step(tag, prompt.data() + pos, S, pos); !r) return r;
  }
  for (size_t i = 0; i < forced.size(); ++i) {
    char tag[32];
    std::snprintf(tag, sizeof(tag), "dec%04zu", i);
    if (live > 0) {
      // Token to feed: the head node's argmax of the previous step (prefill for i == 0).
      if (last) forced[i] = head_argmax;
      else if (first) {
        char prev[40];
        if (i == 0) std::snprintf(prev, sizeof(prev), "tok_prefill.txt");
        else std::snprintf(prev, sizeof(prev), "tok_dec%04zu.txt", i - 1);
        const fs::path tf = fs::path(config.cluster_token_dir) / prev;
        std::vector<int> v;
        if (!wait_for_file(tf, err) || !read_ints(tf.string(), v, err)) return std::unexpected("range driver: " + err);
        forced[i] = v[0];
        generated.push_back(v[0]);
      } else {
        forced[i] = 0;  // middle node: the token is unused (the boundary carries the state)
      }
    }
    if (auto r = step(tag, &forced[i], 1, n + static_cast<int>(i)); !r) return r;
  }
  {
    // Summary: prefill = the "prefill*" steps; decode statistics skip the first 3 decode steps (graph warm-up), like
    // the engine's decode_tok_s.
    double pre_ms = 0.0, pre_tok = 0.0;
    std::vector<double> dec;
    for (const auto &t : times) {
      if (t.tag.rfind("prefill", 0) == 0) pre_ms += t.compute_ms;
      else dec.push_back(t.compute_ms);
    }
    pre_tok = static_cast<double>(n);
    std::vector<double> steady(dec.size() > 3 ? dec.begin() + 3 : dec.end(), dec.end());
    double mean = 0.0;
    for (double v : steady) mean += v;
    if (!steady.empty()) mean /= static_cast<double>(steady.size());
    std::sort(steady.begin(), steady.end());
    const double p50 = steady.empty() ? 0.0 : steady[steady.size() / 2];
    const double p95 = steady.empty() ? 0.0 : steady[std::min(steady.size() - 1, static_cast<size_t>(steady.size() * 0.95))];
    LOG_INFO("[RANGE-SUMMARY] layers [%d,%d) prefill: %d tokens %.1f ms (%.1f tok/s); decode (steps>=3, n=%zu): mean %.2f ms "
             "p50 %.2f p95 %.2f -> %.1f tok/s equivalent\n",
             lo, hi, n, pre_ms, pre_ms > 0 ? pre_tok * 1000.0 / pre_ms : 0.0, steady.size(), mean, p50, p95,
             mean > 0 ? 1000.0 / mean : 0.0);
  }
  if (live > 0 && (last || first)) {
    std::ofstream g(out_dir / "generated.txt");
    for (int t : generated) g << t << "\n";
    LOG_INFO("[RANGE-LIVE] %zu tokens -> %s/generated.txt\n", generated.size(), out_dir.string().c_str());
  }
  LOG_INFO("[RANGE-DRIVER] done: %zu prefill chunk(s) and %zu decode step(s) written to %s\n", static_cast<size_t>(chunk_index),
           forced.size(), out_dir.string().c_str());
  return {};
}
