// cluster_range_net.cpp -- the two-node pipeline over TCP (docs/design/cluster-pipeline.md): the same layer-range graph
// as the file driver (cluster_range_driver.cpp), but the boundary travels over net/ and the head node's greedy token
// comes back in the RESULT frame, so a free-running decode is one process per GPU.
//
//   worker  (layers [K, N), head):  --cluster-layer-range K:N --cluster-serve 127.0.0.1:7600
//   master  (layers [0, K), embed): --cluster-layer-range 0:K --cluster-connect 127.0.0.1:7600
//                                   --cluster-prompt-tokens P.txt --cluster-live-steps N [--cluster-boundary-out DIR]
//
// Blocking sessions, one step in flight (serial decode: node B needs node A's output for the same token). One session
// per worker process: the worker's KV/recurrent state is not reset between sessions yet, so a second begin is refused.
#include "engine_runner.hpp"
#include "generation_loop.hpp"

#include "cluster_link.hpp"
#include "cluster_session.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>

namespace {

using namespace zeromoe::net;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

std::string arch_name(const StreamingEngine &e) {
  const auto it = e.model_file.kv_string.find("general.architecture");
  return it != e.model_file.kv_string.end() ? it->second : std::string();
}

// Inventory identity is independent of mount paths. Preflight must also verify
// the GGUF header/content hashes; this does not claim a hash of every weight byte.
std::string model_inventory_id(const StreamingEngine &e) {
  uint64_t h = 14695981039346656037ull;
  auto add = [&](const std::string &v) {
    for (unsigned char c : v) { h ^= c; h *= 1099511628211ull; }
    h ^= 0xff; h *= 1099511628211ull;
  };
  auto file = [&](const GGUFFile &f) {
    std::vector<std::string> names;
    for (const auto &[name, tensor] : f.tensors) names.push_back(name);
    std::sort(names.begin(), names.end());
    for (const auto &name : names) {
      const auto &t = f.tensors.at(name);
      add(name); add(std::to_string(static_cast<unsigned>(t.type)));
      add(std::to_string(t.size_bytes));
      for (auto n : t.shape) add(std::to_string(n));
    }
  };
  add(arch_name(e)); file(e.model_file);
  if (e.has_engram_model) file(e.engram_model_file);
  std::ostringstream out; out << "inventory-v1-" << std::hex << h;
  return out.str();
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool read_token_file(const std::string &path, std::vector<int> &out, std::string &err) {
  std::ifstream in(path);
  if (!in) { err = "cannot open token file: " + path; return false; }
  int v = 0;
  while (in >> v) out.push_back(v);
  if (out.empty()) { err = "no token ids in " + path; return false; }
  return true;
}

class LambdaHandler final : public WorkerHandler {
 public:
  std::function<StepOutcome(const StepView &, ResultPayload &, std::string &)> on_step;
  int sessions = 0;
  bool begin_session(const SessionParams &, std::string &reason) override {
    if (sessions++ > 0) { reason = "this worker serves one session per process (its state is not reset between sessions)"; return false; }
    return true;
  }
  StepOutcome step(MsgType, const StepView &sv, const std::atomic<bool> &, ResultPayload &r, std::string &error) override {
    return on_step(sv, r, error);
  }
  bool rollback(std::uint32_t, std::string &reason) override { reason = "rollback is not supported by the range worker yet"; return false; }
  void end_session() override {}
};

}  // namespace

std::expected<void, std::string> EngineRunner::run_net_worker() {
  const auto &c = engine.model_file.architecture_config;
  const int D = c.hidden, HC = c.hc_mult, V = c.vocab, NL = c.n_layers;
  const int lo = config.cluster_layer_lo, hi = config.cluster_layer_hi > 0 ? config.cluster_layer_hi : NL;
  const bool dsv41 = arch_name(engine) == "deepseek41";
  if (HC <= 1) return std::unexpected("net worker: needs a hyper-connection model (qwen4exp)");
  if (lo <= 0 || hi != NL) return std::unexpected("net worker: the worker owns the tail range [K, N) with K > 0");
  std::string host, err;
  std::uint16_t port = 0;
  if (!parse_endpoint(config.cluster_serve, host, port)) return std::unexpected("net worker: bad --cluster-serve " + config.cluster_serve);
  TcpListener listener;
  if (listener.listen(host, port, &err) != Status::Ok) return std::unexpected("net worker: listen: " + err);
  LOG_INFO("[NET-WORKER] layers [%d,%d) listening on %s:%u\n", lo, hi, host.c_str(), listener.bound_port());
  TcpSocket sock;
  if (listener.accept(sock, deadline_after(Millis(30 * 60 * 1000)), &err) != Status::Ok)
    return std::unexpected("net worker: accept: " + err);
  sock.tune(SocketOptions{});
  ClusterLink link(std::move(sock));
  {
    LinkSim sim;
    sim.latency_us = static_cast<std::uint32_t>(std::max(0, config.cluster_sim_latency_us));
    sim.bandwidth_mbps = config.cluster_sim_mbps;
    if (sim.active()) {
      link.set_sim(sim);
      LOG_WARN("[NET] link shim ON (%s): this run is not a performance result of the real link\n", sim.describe().c_str());
    }
  }

  HelloInfo mine;
  mine.role = NodeRole::Worker;
  mine.build_id = "range-net-2:" ZEROMOE_GIT_COMMIT;
  mine.model_id = model_inventory_id(engine);
  mine.architecture = arch_name(engine);
  mine.n_layers = static_cast<std::uint32_t>(NL);
  mine.split_layer = static_cast<std::uint32_t>(lo);
  mine.hidden = static_cast<std::uint32_t>(D);
  mine.hc_mult = static_cast<std::uint32_t>(HC);
  mine.context = static_cast<std::uint32_t>(config.context_size);
  HelloInfo master;
  std::string reason;
  if (worker_handshake(link, mine, master, reason, Millis(30000)) != Status::Ok)
    return std::unexpected("net worker: handshake: " + reason);

  std::vector<float> logits(static_cast<size_t>(V));
  LambdaHandler handler;
  handler.on_step = [&](const StepView &sv, ResultPayload &r, std::string &e) -> StepOutcome {
    const int S = static_cast<int>(sv.n_tokens);
    const size_t floats = static_cast<size_t>(S) * HC * D;
    if (sv.boundary_bytes != floats * sizeof(float)) {
      e = "boundary is " + std::to_string(sv.boundary_bytes) + " bytes, expected " + std::to_string(floats * sizeof(float));
      return StepOutcome::Failed;
    }
    if ((dsv41 && (S != 1 || sv.carry_bytes != static_cast<size_t>(HC) * sizeof(float))) ||
        (!dsv41 && sv.carry_bytes != 0)) {
      e = "unexpected token batch or HC carry size for the selected graph adapter";
      return StepOutcome::Failed;
    }
    for (auto id : sv.token_ids) if (id < 0 || id >= V) {
      e = "token id outside the model vocabulary"; return StepOutcome::Failed;
    }
    const auto t0 = Clock::now();
    engine.hc_stream_buf.resize(floats);
    if (dsv41) {
      engine.hc_pending_pre_mix.resize(HC);
      std::memcpy(engine.hc_pending_pre_mix.data(), sv.carry, sv.carry_bytes);
    }
    std::memcpy(engine.hc_stream_data(), sv.boundary, sv.boundary_bytes);
    std::vector<int> ids(sv.token_ids.begin(), sv.token_ids.end());
    std::vector<float> hidden(static_cast<size_t>(S) * D, 0.0f);
    engine.qwen4exp_full_graph_logits_target = logits.data();
    engine.qwen4exp_full_graph_logits_target_size = V;
    engine.qwen4exp_full_graph_logits_ready = false;
    const auto t_fwd = Clock::now();
    layers_forward_gguf(engine, ram_mgr, prefetcher, hidden.data(), S, static_cast<int>(sv.pos_base), ids.data());
    const double fwd_ms = ms_since(t_fwd);
    engine.qwen4exp_full_graph_logits_target = nullptr;
    engine.qwen4exp_full_graph_logits_target_size = 0;
    engine.full_graph_output_ready = false;
    engine.qwen4exp_full_graph_output_ready = false;
    if (!engine.qwen4exp_full_graph_failure.empty()) { e = "graph failed: " + engine.qwen4exp_full_graph_failure; return StepOutcome::Failed; }
    if (!engine.qwen4exp_full_graph_logits_ready) { e = "the graph produced no logits"; return StepOutcome::Failed; }
    engine.qwen4exp_full_graph_logits_ready = false;
    if (!config.cluster_boundary_out.empty()) {
      std::error_code ec;
      fs::create_directories(config.cluster_boundary_out, ec);
      std::ofstream dump(fs::path(config.cluster_boundary_out) /
                         ("logits_pos" + std::to_string(sv.pos_base) + ".f32"),
                         std::ios::binary);
      dump.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
      if (!dump) { e = "cannot write worker logits"; return StepOutcome::Failed; }
    }
    r.mode = ResultMode::Argmax;
    r.n_tokens = 1;
    r.k = 1;
    r.ids = {static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin())};
    if (dsv41) {
      r.carry.resize(static_cast<size_t>(HC) * sizeof(float));
      std::memcpy(r.carry.data(), engine.hc_pending_pre_mix.data(), r.carry.size());
    }
    r.us_compute = static_cast<std::uint32_t>(ms_since(t0) * 1000.0);
    LOG_INFO("[NET-WORKER-TIME] pos=%u tokens=%d total_ms=%.3f layers_forward_ms=%.3f other_ms=%.3f\n", sv.pos_base, S,
             ms_since(t0), fwd_ms, ms_since(t0) - fwd_ms);
    return StepOutcome::Ok;
  };
  WorkerSession ws(link, handler);
  const Status st = ws.serve(&reason);
  LOG_INFO("[NET-WORKER] session ended: %s%s%s (position %u)\n", status_name(st), reason.empty() ? "" : ": ", reason.c_str(), ws.position());
  if (st != Status::Ok) return std::unexpected(std::string("net worker: session: ") + status_name(st) + " " + reason);
  return {};
}

std::expected<void, std::string> EngineRunner::run_net_master() {
  const auto &c = engine.model_file.architecture_config;
  const int D = c.hidden, HC = c.hc_mult, NL = c.n_layers;
  const int lo = config.cluster_layer_lo, hi = config.cluster_layer_hi > 0 ? config.cluster_layer_hi : NL;
  const int live = config.cluster_live_steps;
  const bool dsv41 = arch_name(engine) == "deepseek41";
  if (HC <= 1) return std::unexpected("net master: needs a hyper-connection model (qwen4exp)");
  if (lo != 0 || hi >= NL) return std::unexpected("net master: the master owns the head range [0, K) with K < N");
  if (live <= 0) return std::unexpected("net master: --cluster-live-steps N is required");
  std::vector<int> prompt;
  std::string err;
  if (!read_token_file(config.cluster_prompt_tokens, prompt, err)) return std::unexpected("net master: " + err);
  for (int id : prompt) if (id < 0 || id >= c.vocab)
    return std::unexpected("net master: prompt token outside the model vocabulary");
  if (prompt.size() + static_cast<size_t>(live) > static_cast<size_t>(config.context_size))
    return std::unexpected("net master: prompt and decode exceed context");
  if (prompt.size() < 2) return std::unexpected("net master: the prompt needs at least 2 tokens");
  std::vector<int> forced;
  if (!config.cluster_decode_tokens.empty()) {
    if (!read_token_file(config.cluster_decode_tokens, forced, err))
      return std::unexpected("net master: " + err);
    if (forced.size() < static_cast<size_t>(live))
      return std::unexpected("net master: not enough teacher-forced decode tokens");
    for (int id : forced) if (id < 0 || id >= c.vocab)
      return std::unexpected("net master: decode token outside the model vocabulary");
  }
  std::string host;
  std::uint16_t port = 0;
  if (!parse_endpoint(config.cluster_connect, host, port)) return std::unexpected("net master: bad --cluster-connect " + config.cluster_connect);
  TcpSocket sock;
  if (tcp_connect(host, port, sock, deadline_after(Millis(30 * 60 * 1000)), &err) != Status::Ok)
    return std::unexpected("net master: connect: " + err);
  sock.tune(SocketOptions{});
  ClusterLink link(std::move(sock));
  {
    LinkSim sim;
    sim.latency_us = static_cast<std::uint32_t>(std::max(0, config.cluster_sim_latency_us));
    sim.bandwidth_mbps = config.cluster_sim_mbps;
    if (sim.active()) {
      link.set_sim(sim);
      LOG_WARN("[NET] link shim ON (%s): this run is not a performance result of the real link\n", sim.describe().c_str());
    }
  }
  HelloInfo mine;
  mine.role = NodeRole::Master;
  mine.build_id = "range-net-2:" ZEROMOE_GIT_COMMIT;
  mine.model_id = model_inventory_id(engine);
  mine.architecture = arch_name(engine);
  mine.n_layers = static_cast<std::uint32_t>(NL);
  mine.split_layer = static_cast<std::uint32_t>(hi);
  mine.hidden = static_cast<std::uint32_t>(D);
  mine.hc_mult = static_cast<std::uint32_t>(HC);
  mine.context = static_cast<std::uint32_t>(config.context_size);
  HelloInfo worker;
  std::string reason;
  if (master_handshake(link, mine, worker, reason, Millis(30000)) != Status::Ok)
    return std::unexpected("net master: handshake: " + reason);
  MasterSession ms(link, 1, Millis(120000));
  SessionParams sp;
  sp.max_tokens = static_cast<std::uint32_t>(prompt.size() + static_cast<size_t>(live));
  sp.result_mode = ResultMode::Argmax;
  if (const Status st = ms.begin(sp, reason); st != Status::Ok)
    return std::unexpected(std::string("net master: begin: ") + status_name(st) + " " + reason);
  LOG_INFO("[NET-MASTER] layers [0,%d) -> worker [%d,%d) at %s: %zu prompt tokens, %d decode steps\n", hi, hi, NL,
           config.cluster_connect.c_str(), prompt.size(), live);

  struct T { double compute_ms, rtt_ms, worker_ms; };
  std::vector<T> times;
  std::vector<int> generated;
  double prefill_total_ms = 0;
  auto step = [&](bool is_prefill, const int *ids, int S, int pos) -> std::expected<int, std::string> {
    std::vector<float> hidden(static_cast<size_t>(S) * D, 0.0f);
    for (int s = 0; s < S; ++s) embed_token(engine, ids[s], D, hidden.data() + static_cast<size_t>(s) * D);
    hc_expand_embedding(engine, hidden.data(), S, D);
    const auto t_fwd = Clock::now();
    layers_forward_gguf(engine, ram_mgr, prefetcher, hidden.data(), S, pos, ids);
    const double compute_ms = ms_since(t_fwd);
    engine.full_graph_output_ready = false;
    engine.qwen4exp_full_graph_output_ready = false;
    if (!engine.qwen4exp_full_graph_failure.empty()) return std::unexpected("graph failed: " + engine.qwen4exp_full_graph_failure);
    const size_t bytes = static_cast<size_t>(S) * HC * D * sizeof(float);
    if (engine.hc_stream_elems() * sizeof(float) < bytes) return std::unexpected("no boundary streams were produced");
    std::vector<std::int32_t> tok(ids, ids + S);
    ResultPayload out;
    std::string why;
    const auto t_rtt = Clock::now();
    const void *carry = dsv41 ? engine.hc_pending_pre_mix.data() : nullptr;
    const size_t carry_bytes = dsv41 ? static_cast<size_t>(HC) * sizeof(float) : 0;
    const Status st = ms.step(is_prefill, tok.data(), static_cast<std::uint32_t>(S),
                              engine.hc_stream_data(), bytes, carry, carry_bytes, out, &why);
    const double rtt_ms = ms_since(t_rtt);
    if (st != Status::Ok) return std::unexpected(std::string("step: ") + status_name(st) + " " + why);
    if (out.ids.empty()) return std::unexpected("empty result");
    if (dsv41) {
      if (out.carry.size() != static_cast<size_t>(HC) * sizeof(float))
        return std::unexpected("worker returned an invalid HC carry");
      engine.hc_pending_pre_mix.resize(HC);
      std::memcpy(engine.hc_pending_pre_mix.data(), out.carry.data(), out.carry.size());
    } else if (!out.carry.empty()) return std::unexpected("unexpected worker HC carry");
    if (is_prefill) prefill_total_ms += compute_ms + rtt_ms;
    else times.push_back({compute_ms, rtt_ms, out.us_compute / 1000.0});
    LOG_INFO("[NET-TIME] %s tokens=%d pos=%d a_compute_ms=%.3f rtt_ms=%.3f b_compute_ms=%.3f bytes=%zu\n",
             is_prefill ? "prefill" : "decode", S, pos, compute_ms, rtt_ms, out.us_compute / 1000.0, bytes);
    return out.ids[0];
  };

  const int n = static_cast<int>(prompt.size());
  // The DeepSeek range is the production S=1 graph. A new prompt token's
  // embedding expansion seeds its HC state independently; it does not read
  // the previous worker RESULT. Submit up to three known prompt tokens while
  // the worker runs earlier ones. Each host still processes its own tokens in
  // order, preserving Engram and compressed-attention history.
  std::expected<int, std::string> first = std::unexpected("no prompt processed");
  if (dsv41) {
    first = 0;
    struct InFlight {
      int pos;
      double compute_ms;
      Clock::time_point sent;
    };
    std::deque<InFlight> inflight;
    const auto prefill_start = Clock::now();
    auto collect_prefill = [&]() -> std::expected<int, std::string> {
      ResultPayload out;
      std::string why;
      const Status st = ms.collect(out, &why);
      if (st != Status::Ok)
        return std::unexpected(std::string("collect: ") + status_name(st) + " " + why);
      const InFlight item = inflight.front();
      inflight.pop_front();
      if (out.ids.empty() || out.carry.size() != static_cast<size_t>(HC) * sizeof(float))
        return std::unexpected("worker returned an invalid prompt result or HC carry");
      engine.hc_pending_pre_mix.resize(HC);
      std::memcpy(engine.hc_pending_pre_mix.data(), out.carry.data(), out.carry.size());
      LOG_INFO("[NET-PREFILL-PIPE] pos=%d a_compute_ms=%.3f submit_to_collect_ms=%.3f b_compute_ms=%.3f bytes=%zu outstanding=%u\n",
               item.pos, item.compute_ms, ms_since(item.sent), out.us_compute / 1000.0,
               static_cast<size_t>(HC) * D * sizeof(float), ms.outstanding());
      return out.ids[0];
    };
    for (int pos = 0; pos < n; ++pos) {
      if (ms.outstanding() == MasterSession::kWindow) {
        first = collect_prefill();
        if (!first) break;
      }
      std::vector<float> hidden(static_cast<size_t>(D), 0.0f);
      embed_token(engine, prompt[pos], D, hidden.data());
      hc_expand_embedding(engine, hidden.data(), 1, D);
      const auto compute_start = Clock::now();
      layers_forward_gguf(engine, ram_mgr, prefetcher, hidden.data(), 1, pos,
                          &prompt[pos]);
      const double compute_ms = ms_since(compute_start);
      engine.full_graph_output_ready = false;
      engine.qwen4exp_full_graph_output_ready = false;
      if (!engine.qwen4exp_full_graph_failure.empty()) {
        first = std::unexpected("graph failed: " + engine.qwen4exp_full_graph_failure);
        break;
      }
      const size_t bytes = static_cast<size_t>(HC) * D * sizeof(float);
      if (engine.hc_stream_elems() * sizeof(float) < bytes ||
          engine.hc_pending_pre_mix.size() != static_cast<size_t>(HC)) {
        first = std::unexpected("prompt range did not produce streams and carry");
        break;
      }
      const std::int32_t token = prompt[pos];
      std::string why;
      const auto sent = Clock::now();
      const Status st = ms.submit(true, &token, 1, engine.hc_stream_data(), bytes,
                                  engine.hc_pending_pre_mix.data(),
                                  static_cast<size_t>(HC) * sizeof(float), &why);
      if (st != Status::Ok) {
        first = std::unexpected(std::string("submit: ") + status_name(st) + " " + why);
        break;
      }
      inflight.push_back({pos, compute_ms, sent});
    }
    if (first) while (!inflight.empty()) {
      first = collect_prefill();
      if (!first) break;
    }
    prefill_total_ms = ms_since(prefill_start);
  } else first = step(true, prompt.data(), n, 0);
  if (!first) return std::unexpected("net master: prefill: " + first.error());
  generated.push_back(*first);
  const auto t_dec = Clock::now();
  for (int i = 0; i < live; ++i) {
    int tok = forced.empty() ? generated.back() : forced[static_cast<size_t>(i)];
    auto next = step(false, &tok, 1, n + i);
    if (!next) return std::unexpected("net master: decode " + std::to_string(i) + ": " + next.error());
    generated.push_back(*next);
  }
  const double dec_wall_ms = ms_since(t_dec);
  ms.end(&reason);

  // Steady decode = steps >= 3. Per-token time seen by the master = its own compute + the round trip (which contains the
  // worker's compute). link_ms = rtt - worker compute = transfer + framing + wakeups.
  std::vector<double> per_tok;
  double a_sum = 0, rtt_sum = 0, b_sum = 0;
  for (size_t i = 3; i < times.size(); ++i) {
    per_tok.push_back(times[i].compute_ms + times[i].rtt_ms);
    a_sum += times[i].compute_ms; rtt_sum += times[i].rtt_ms; b_sum += times[i].worker_ms;
  }
  const size_t m = per_tok.size();
  auto mean = [&](double s) { return m ? s / static_cast<double>(m) : 0.0; };
  std::vector<double> sorted = per_tok;
  std::sort(sorted.begin(), sorted.end());
  const double mean_tok = mean(a_sum + rtt_sum);
  LOG_INFO("[NET-SUMMARY] split %d: prefill %d tokens %.1f ms (%.1f tok/s); decode (steps>=3, n=%zu): A %.2f ms + B %.2f ms + link %.2f ms "
           "= %.2f ms/token (p50 %.2f p95 %.2f) -> %.1f tok/s end to end; decode wall %.1f ms for %d tokens (%.1f tok/s incl. warm-up)\n",
           hi, n, prefill_total_ms, prefill_total_ms > 0 ? n * 1000.0 / prefill_total_ms : 0.0, m, mean(a_sum), mean(b_sum),
           mean(rtt_sum - b_sum), mean_tok, m ? sorted[m / 2] : 0.0, m ? sorted[std::min(m - 1, static_cast<size_t>(m * 0.95))] : 0.0,
           mean_tok > 0 ? 1000.0 / mean_tok : 0.0, dec_wall_ms, live, dec_wall_ms > 0 ? live * 1000.0 / dec_wall_ms : 0.0);
  if (!config.cluster_boundary_out.empty()) {
    std::error_code ec;
    fs::create_directories(config.cluster_boundary_out, ec);
    std::ofstream g(fs::path(config.cluster_boundary_out) / "generated.txt");
    for (int t : generated) g << t << "\n";
    LOG_INFO("[NET-MASTER] %zu tokens -> %s/generated.txt\n", generated.size(), config.cluster_boundary_out.c_str());
  }
  return {};
}
