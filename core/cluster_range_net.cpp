// cluster_range_net.cpp -- the two-node pipeline over TCP (docs/design/cluster-pipeline.md): the same layer-range graph
// as the file driver (cluster_range_driver.cpp), but the boundary travels over net/ and the head node's greedy token
// comes back in the RESULT frame, so a free-running decode is one process per GPU.
//
//   worker  (layers [K, N), head):  --cluster-layer-range K:N --cluster-serve 127.0.0.1:7600
//   master  (layers [0, K), embed): --cluster-layer-range 0:K --cluster-connect 127.0.0.1:7600
//                                   --cluster-prompt-tokens P.txt --cluster-live-steps N [--cluster-boundary-out DIR]
//
// DeepSeek V4.1 verify passes (speculative decoding, ZEROMOE_DSV41_VERIFY_N=n on the master): a DECODE_STEP of n > 1
// tokens runs one multi-token decode graph per range. The boundary carries n token rows and n HC carries; the RESULT
// carries one argmax per position. The master keeps the first `a` tokens and sends ROLLBACK(pos + a) when a < n; the
// worker commits the pending pass on that ROLLBACK, or commits all n when the next step arrives without one.
//
// Blocking sessions, one step in flight (serial decode: node B needs node A's output for the same token). One session
// per worker process: the worker's KV/recurrent state is not reset between sessions yet, so a second begin is refused.
#include "engine_runner.hpp"
#include "generation_loop.hpp"

#include "cluster_link.hpp"
#include <cuda_runtime.h>
#include "cluster_session.hpp"
#include "drafter_factory.hpp"
#include "ggml.h"
#include "ggml_deepseek_v41_graph.hpp"
#include "dsv41_engram.hpp"
#include "ggml_glm5next_graph.hpp"
#include "live_telemetry.hpp"
#include "pipeline.hpp"
#include "graph_settings_global.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <thread>

extern "C" bool dspark_keep_warm_launch(void *stream, int microseconds);

namespace {

using namespace zeromoe::net;

// spec_draft_device; by itself the DSpark draft takes the second GPU, or the only one.
int dspark_draft_device(const EngineConfig &config) {
  int gpus = 0;
  if (config.mtp_draft_device >= 0) return config.mtp_draft_device;
  return cudaGetDeviceCount(&gpus) == cudaSuccess && gpus > 1 ? 1 : 0;
}

// While this host waits for the other one during DSpark decode, keep every visible GPU at working clocks with one
// spinning thread per GPU: an idle GPU drops its clocks within the ~40 ms wait and the next pass (and the draft,
// 8.0 -> 6.0 ms on the 2080 Ti) starts slower. Only with DSpark.
bool g_dspark_active = false;
int keep_warm_us() { return g_dspark_active ? 50000 : 0; }
void keep_gpus_warm() {
  const int us = keep_warm_us();
  if (us <= 0) return;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  static std::vector<cudaStream_t> streams;
  int n = 0, prev = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) return;
  cudaGetDevice(&prev);
  streams.resize(static_cast<size_t>(n), nullptr);
  for (int d = 0; d < n; ++d) {
    cudaSetDevice(d);
    if (!streams[static_cast<size_t>(d)]) cudaStreamCreateWithFlags(&streams[static_cast<size_t>(d)], cudaStreamNonBlocking);
    if (streams[static_cast<size_t>(d)]) dspark_keep_warm_launch(streams[static_cast<size_t>(d)], us);
  }
  cudaSetDevice(prev);
}

// Keep every GPU at working clocks while the worker waits for the master's
// first step after the master connects (typically the master's layer-range
// compute, a few seconds). A size-class cache may place evictable slots on the
// secondary GPU, and the first slab H2D to a GPU that dropped to idle clocks
// blocks the host ~100 ms. Starts only after accept, not while the server is
// sitting idle waiting for a master to connect; stops on the first step.
void keep_gpus_warm_while_waiting(const std::atomic<bool> &stop) {
  const auto started = std::chrono::steady_clock::now();
  int n = 0, prev = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return;
  cudaGetDevice(&prev);
  std::vector<cudaStream_t> streams(static_cast<size_t>(n), nullptr);
  for (int d = 0; d < n; ++d) {
    cudaSetDevice(d);
    if (cudaStreamCreateWithFlags(&streams[(size_t)d], cudaStreamNonBlocking) != cudaSuccess) {
      cudaGetLastError();
      streams[(size_t)d] = nullptr;
    }
  }
  while (!stop.load(std::memory_order_relaxed)) {
    for (int d = 0; d < n; ++d) {
      if (!streams[(size_t)d]) continue;
      cudaSetDevice(d);
      dspark_keep_warm_launch(streams[(size_t)d], 100000);
    }
    for (int d = 0; d < n; ++d) {
      if (!streams[(size_t)d]) continue;
      cudaSetDevice(d);
      cudaStreamSynchronize(streams[(size_t)d]);
    }
  }
  for (int d = 0; d < n; ++d) {
    if (!streams[(size_t)d]) continue;
    cudaSetDevice(d);
    cudaStreamDestroy(streams[(size_t)d]);
  }
  cudaSetDevice(prev);
  const double seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  LOG_INFO("[GPU] Wait clock keep-warm: %d GPU(s) active for %.2f s while waiting for the first step\n",
           n, seconds);
}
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
  add(arch_name(e));
  if (arch_name(e) == "glm-dsa") {
    // A GLM-DSA range node may hold only its own layers' shards (plus the LM head), so the two nodes' tensor sets
    // differ by design. Identify the model by the architecture's hyperparameters and the LM head tensors instead.
    const GGUFFile &f = e.model_file;
    const std::string pre = arch_name(e) + ".";
    auto keys = [&](const auto &m, auto fmt) {
      std::vector<std::string> ks;
      for (const auto &[k, v] : m) if (k.rfind(pre, 0) == 0) ks.push_back(k);
      std::sort(ks.begin(), ks.end());
      for (const auto &k : ks) { add(k); add(fmt(m.at(k))); }
    };
    keys(f.kv_uint, [](uint64_t v) { return std::to_string(v); });
    keys(f.kv_int, [](int64_t v) { return std::to_string(v); });
    keys(f.kv_float, [](float v) { return std::to_string(v); });
    keys(f.kv_string, [](const std::string &v) { return v; });
    for (const char *name : {"output.weight", "output_norm.weight"}) {
      const auto it = f.tensors.find(name);
      add(name);
      if (it == f.tensors.end()) continue;
      add(std::to_string(static_cast<unsigned>(it->second.type)));
      add(std::to_string(it->second.size_bytes));
      for (auto n : it->second.shape) add(std::to_string(n));
    }
  } else {
    file(e.model_file);
  }
  if (e.has_engram_model) file(e.engram_model_file);
  std::ostringstream out; out << "inventory-v1-" << std::hex << h;
  return out.str();
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Prompt tokens per cluster prefill step for GLM: graph_prefill_chunk when set, else the GLM default (both nodes size
// their CoreEngine hot set to leave room for this chunk's prefill workspace).
int glm_cluster_prefill_chunk(const StreamingEngine &) {
  const long v = zeromoe::graphsettings::active_settings().tun.prefill_chunk.value;
  return v > 0 ? static_cast<int>(v) : glm5next_default_prefill_chunk();
}

// DeepSeek: graph_prefill_chunk tokens per cluster prefill step (a multiple of 8, at least 64), or the whole prompt
// when it is unset or the prompt fits in one chunk.
int dsv41_cluster_prefill_chunk(int prompt_tokens) {
  const long v = zeromoe::graphsettings::active_settings().tun.prefill_chunk.value;
  if (v <= 0 || v >= prompt_tokens) return prompt_tokens;
  return std::max(64, static_cast<int>(v / 8 * 8));
}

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
  std::function<StepOutcome(MsgType, const StepView &, ResultPayload &, std::string &)> on_step;
  int sessions = 0;
  bool begin_session(const SessionParams &, std::string &reason) override {
    if (sessions++ > 0) { reason = "this worker serves one session per process (its state is not reset between sessions)"; return false; }
    return true;
  }
  StepOutcome step(MsgType kind, const StepView &sv, const std::atomic<bool> &, ResultPayload &r, std::string &error) override {
    return on_step(kind, sv, r, error);
  }
  std::function<bool(std::uint32_t, std::string &)> on_rollback;
  bool rollback(std::uint32_t pos, std::string &reason) override {
    if (on_rollback) return on_rollback(pos, reason);
    reason = "rollback is not supported by the range worker for this model";
    return false;
  }
  void end_session() override {}
};

}  // namespace

std::expected<void, std::string> EngineRunner::run_net_worker() {
  const auto &c = engine.model_file.architecture_config;
  const int D = c.hidden, V = c.vocab, NL = c.n_layers;
  const int lo = config.cluster_layer_lo, hi = config.cluster_layer_hi > 0 ? config.cluster_layer_hi : NL;
  const bool dsv41 = arch_name(engine) == "deepseek41";
  // GLM-DSA has a plain residual: the boundary is the [D, S] hidden state, with no HC streams or carry.
  const bool plain = arch_name(engine) == "glm-dsa";
  const int HC = plain ? 1 : c.hc_mult;
  if (HC <= 1 && !plain) return std::unexpected("net worker: needs a hyper-connection model (qwen4exp) or glm-dsa");
  if (lo <= 0 || hi != NL) return std::unexpected("net worker: the worker owns the tail range [K, N) with K > 0");
  std::string host, err;
  std::uint16_t port = 0;
  if (!parse_endpoint(config.cluster_serve, host, port)) return std::unexpected("net worker: bad --cluster-serve " + config.cluster_serve);
  TcpListener listener;
  if (listener.listen(host, port, &err) != Status::Ok) return std::unexpected("net worker: listen: " + err);
  LOG_INFO("[NET-WORKER] layers [%d,%d) listening on %s:%u\n", lo, hi, host.c_str(), listener.bound_port());
  struct IdleKeeper {
    std::atomic<bool> stop{false};
    std::thread thread;
    ~IdleKeeper() {
      stop.store(true, std::memory_order_relaxed);
      if (thread.joinable()) thread.join();
    }
  } idle_keeper;
  TcpSocket sock;
  if (listener.accept(sock, deadline_after(Millis(30 * 60 * 1000)), &err) != Status::Ok)
    return std::unexpected("net worker: accept: " + err);
  const bool idle_keeper_enabled = dsv41 && engine.gpu &&
      engine.gpu->topology.expert_size_class_layout;
  if (idle_keeper_enabled)
    idle_keeper.thread = std::thread([&] {
      keep_gpus_warm_while_waiting(idle_keeper.stop);
    });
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
  if (dsv41 && engine.dsv41_prompt_skip_closure) {
    // The worker's range must hold the skip layer (20). Below 20 every layer runs every row; DSpark tap rows are only
    // synchronized at split 20.
    if (lo > 20 || (lo != 20 && engine.spec_tap_request.active()))
      return std::unexpected("net worker: DeepSeek prompt closure requires a split at or below layer 20 "
                             "(exactly 20 with DSpark taps)");
    mine.build_id += ":dsv41-closure";
  }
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
  // The verify pass whose acceptance the master has not told us yet (pending_S == 0: none).
  int pending_pos = -1, pending_S = 0, prepared_mask = 0;
  // DSpark draft on this host (dspark_draft, dspark_target = target shard with token_embd/output,
  // spec_draft_device = its GPU). With a draft the worker decides acceptance itself: it commits each
  // verify pass at once, feeds the committed positions' taps to the draft and drafts the next block. Every RESULT
  // then carries, in its carry bytes after the HC carry: accepted count, block_size drafts, block_size confidences.
  std::unique_ptr<zeromoe::spec::Drafter> draft;
  // dspark_send_taps = true (no worker draft): the master drafts. The worker still decides acceptance and commits,
  // and appends the committed rows' DSpark taps to each RESULT: int32 accepted, int32 rows, int32 pos0,
  // f16 taps[rows][n_taps][D].
  const bool send_taps = dsv41 && config.dspark_send_taps;
  if (send_taps && !engine.spec_tap_request.active())
    return std::unexpected("net worker: dspark_send_taps needs dspark_model_path (target taps) in the config");
  const int n_taps = static_cast<int>(engine.spec_tap_request.layers.size());
  g_dspark_active = draft || send_taps;
  int committed_end = -1;  // position after the last committed token (draft mode)
  double draft_ms_sum = 0.0, inject_ms_sum = 0.0;
  long draft_calls = 0;
  if (!config.dspark_draft.empty() && dsv41) {
    const char *dp = config.dspark_draft.c_str();
    const int dv = dspark_draft_device(config);
    std::string why;
    const auto t_load = Clock::now();
    draft = zeromoe::spec::make_drafter({.kind = "dspark", .draft_path = config.dspark_draft, .target_path = config.dspark_target,
                                         .device = dv, .resident_experts_file = config.dspark_resident_experts,
                                         .expert_stats = config.dspark_expert_stats, .direct_io = config.direct_io}, why);
    if (!draft) return std::unexpected("net worker: DSpark draft: " + why);
    if (!engine.spec_tap_request.active())
      return std::unexpected("net worker: DSpark draft needs dspark_model_path (target taps) in the config");
    LOG_INFO("[NET-WORKER-DSPARK] draft %s on CUDA%d loaded in %.1f s (block %d, window %d)\n", dp,
             dv, ms_since(t_load) / 1000.0, draft->block_size(), draft->window());
  }
  // Feed `rows` committed positions starting at `pos0` ([row][tap][D]), draft from `anchor` at `anchor_pos`,
  // and append [accepted, drafts..., confidence bits...] to the result.
  auto dspark_after = [&](const float *feat, int rows, int pos0, int accepted, int anchor, int anchor_pos,
                          ResultPayload &r, std::string &e) -> bool {
    const size_t row = static_cast<size_t>(draft->n_taps()) * D;
    const auto t_i = Clock::now();
    for (int t = 0; t < rows; ++t)
      if (!draft->inject(feat + static_cast<size_t>(t) * row, pos0 + t)) { e = "draft inject failed"; return false; }
    inject_ms_sum += ms_since(t_i);
    zeromoe::spec::DraftBlock dr;
    if (!draft->draft(anchor, anchor_pos, dr)) { e = "draft pass failed"; return false; }
    draft_ms_sum += dr.ms;
    ++draft_calls;
    committed_end = anchor_pos;
    // Appended to the RESULT carry bytes (after the HC carry of a plain step): int32 accepted, int32 drafts[B],
    // float confidences[B]. The argmax rows stay one id per position.
    const size_t at = r.carry.size();
    r.carry.resize(at + 4 * (1 + 2 * dr.tokens.size()));
    std::uint8_t *q = r.carry.data() + at;
    const std::int32_t a32 = accepted;
    std::memcpy(q, &a32, 4);
    std::memcpy(q + 4, dr.tokens.data(), 4 * dr.tokens.size());
    std::memcpy(q + 4 + 4 * dr.tokens.size(), dr.confidence.data(), 4 * dr.confidence.size());
    return true;
  };
  auto commit_pending = [&](int accepted, std::string &why) {
    if (pending_S == 0) return true;
    if (!deepseek_v41_verify_commit(engine, lo, NL, pending_S, accepted)) {
      why = "verify commit failed";
      return false;
    }
    pending_S = 0;
    pending_pos = -1;
    return true;
  };
  handler.on_rollback = [&](std::uint32_t pos, std::string &why) {
    if (!dsv41) { why = "rollback is only implemented for DeepSeek V4.1 verify passes"; return false; }
    if ((draft || send_taps) && pending_S == 0 && static_cast<int>(pos) == committed_end) return true;  // already committed
    if (pending_S == 0 || static_cast<int>(pos) <= pending_pos || static_cast<int>(pos) > pending_pos + pending_S) {
      why = "rollback to " + std::to_string(pos) + " is outside the pending verify pass";
      return false;
    }
    return commit_pending(static_cast<int>(pos) - pending_pos, why);
  };
  auto taps_after = [&](const float *feat, int rows, int pos0, int accepted, ResultPayload &r) {
    committed_end = pos0 + rows;
    // F16 on the wire: the taps only feed the draft (its proposals are verified exactly), half the link bytes.
    const size_t n = static_cast<size_t>(rows) * n_taps * D;
    const size_t at = r.carry.size();
    r.carry.resize(at + 12 + n * sizeof(ggml_fp16_t));
    const std::int32_t hdr[3] = {accepted, rows, pos0};
    std::memcpy(r.carry.data() + at, hdr, 12);
    ggml_fp32_to_fp16_row(feat, reinterpret_cast<ggml_fp16_t *>(r.carry.data() + at + 12), static_cast<int64_t>(n));
  };
  std::vector<float> v_streams, v_carry, v_logits, v_hidden;
  // Adjustable split (dsv41_layer_range.hpp): the master appends the rows its KV source committed for the step's
  // tokens after the HC carry; they feed this range's mirror of that cache.
  const size_t mirror_floats = engine.dsv41_mirror_kv_source >= 0 ? static_cast<size_t>(engine.dsv41_mirror_row_floats()) : 0;
  if (mirror_floats)
    LOG_INFO("[NET-WORKER] adjustable split: layers [%d,%d) mirror layer %d's compressed KV cache (%zu floats per token)\n",
             lo, NL, engine.dsv41_mirror_kv_source, mirror_floats);
  auto take_mirror_rows = [&](const StepView &sv, size_t hc_bytes, int S) {
    if (!mirror_floats) return;
    const auto *rows = reinterpret_cast<const float *>(sv.carry + hc_bytes);
    engine.dsv41_mirror_rows.assign(rows, rows + static_cast<size_t>(S) * mirror_floats);
  };
  auto verify_step = [&](const StepView &sv, ResultPayload &r, std::string &e) -> StepOutcome {
    const int S = static_cast<int>(sv.n_tokens);
    const size_t floats = static_cast<size_t>(S) * HC * D;
    const size_t hc_bytes = static_cast<size_t>(S) * HC * sizeof(float);
    if (S > 8 || sv.boundary_bytes != floats * sizeof(float) ||
        sv.carry_bytes != hc_bytes + static_cast<size_t>(S) * mirror_floats * sizeof(float)) {
      e = "verify step: bad token count, boundary or carry size";
      return StepOutcome::Failed;
    }
    take_mirror_rows(sv, hc_bytes, S);
    if (!(prepared_mask & (1 << S))) {
      if (!deepseek_v41_verify_prepare(engine, lo, NL, S)) { e = "verify graph S=" + std::to_string(S) + " build failed"; return StepOutcome::Failed; }
      prepared_mask |= 1 << S;
    }
    const auto t0 = Clock::now();
    v_streams.resize(floats);
    v_carry.resize(static_cast<size_t>(S) * HC);
    v_logits.resize(static_cast<size_t>(S) * V);
    v_hidden.resize(static_cast<size_t>(S) * D);
    std::memcpy(v_streams.data(), sv.boundary, sv.boundary_bytes);
    std::memcpy(v_carry.data(), sv.carry, hc_bytes);
    std::vector<int> ids(sv.token_ids.begin(), sv.token_ids.end());
    DsvRangeIO io;
    io.streams_in = v_streams.data();
    io.carry_in = v_carry.data();
    io.hidden = v_hidden.data();
    io.logits = v_logits.data();
    io.vocab = V;
    std::vector<float> v_feat;
    if (draft || send_taps) {
      v_feat.resize(static_cast<size_t>(S) * n_taps * D);
      io.taps = v_feat.data();
    }
    double graph_ms = 0.0;
    if (!deepseek_v41_verify_run(engine, lo, NL, static_cast<int>(sv.pos_base), S, ids.data(), io, &graph_ms)) {
      e = "verify pass at pos " + std::to_string(sv.pos_base) + " failed";
      return StepOutcome::Failed;
    }
    pending_pos = static_cast<int>(sv.pos_base);
    pending_S = S;
    r.mode = ResultMode::Argmax;
    r.n_tokens = static_cast<std::uint32_t>(S);
    r.k = 1;
    r.ids.resize(static_cast<size_t>(S));
    for (int t = 0; t < S; ++t) {
      const float *row = v_logits.data() + static_cast<size_t>(t) * V;
      r.ids[static_cast<size_t>(t)] = static_cast<std::int32_t>(std::max_element(row, row + V) - row);
    }
    r.carry.clear();
    if (send_taps) {
      int a = 1;
      while (a < S && r.ids[static_cast<size_t>(a) - 1] == ids[static_cast<size_t>(a)]) ++a;
      if (!commit_pending(a, e)) return StepOutcome::Failed;
      taps_after(v_feat.data(), a, static_cast<int>(sv.pos_base), a, r);
    } else if (draft) {
      int a = 1;
      while (a < S && r.ids[static_cast<size_t>(a) - 1] == ids[static_cast<size_t>(a)]) ++a;
      if (!commit_pending(a, e)) return StepOutcome::Failed;
      const int base = static_cast<int>(sv.pos_base);
      if (!dspark_after(v_feat.data(), a, base, a, r.ids[static_cast<size_t>(a) - 1], base + a, r, e))
        return StepOutcome::Failed;
    }
    r.us_compute = static_cast<std::uint32_t>(ms_since(t0) * 1000.0);
    LOG_INFO("[NET-WORKER-VERIFY] pos=%u tokens=%d total_ms=%.3f graph_ms=%.3f\n", sv.pos_base, S, ms_since(t0), graph_ms);
    return StepOutcome::Ok;
  };
  handler.on_step = [&](MsgType kind, const StepView &sv, ResultPayload &r, std::string &e) -> StepOutcome {
    const int S = static_cast<int>(sv.n_tokens);
    const bool is_prefill = kind == MsgType::PrefillChunk;
    engine.dsv41_prefill_prompt_end = is_prefill ? sv.prompt_end : 0;
    if (dsv41 && is_prefill && engine.dsv41_prompt_skip_closure && sv.prompt_end == 0)
      LOG_WARN("[NET-WORKER] prompt closure is enabled but prefill pos=%u arrived without a prompt end; "
               "running the full graph\n", sv.pos_base);
    // No ROLLBACK since the last verify pass: the master kept all of it.
    if (pending_S && !commit_pending(pending_S, e)) return StepOutcome::Failed;
    if (dsv41 && !is_prefill && S > 1) return verify_step(sv, r, e);
    const size_t floats = static_cast<size_t>(S) * HC * D;
    if (sv.boundary_bytes != floats * sizeof(float)) {
      e = "boundary is " + std::to_string(sv.boundary_bytes) + " bytes, expected " + std::to_string(floats * sizeof(float));
      return StepOutcome::Failed;
    }
    const size_t expected_carry = static_cast<size_t>(HC) * sizeof(float) *
        (dsv41 && is_prefill ? static_cast<size_t>(S) : 1);
    if ((dsv41 && ((!is_prefill && S != 1) || (is_prefill && S < 2) ||
                   sv.carry_bytes != expected_carry + static_cast<size_t>(S) * mirror_floats * sizeof(float))) ||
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
      engine.hc_pending_pre_mix.resize(expected_carry / sizeof(float));
      std::memcpy(engine.hc_pending_pre_mix.data(), sv.carry, expected_carry);
      take_mirror_rows(sv, expected_carry, S);
    }
    std::vector<int> ids(sv.token_ids.begin(), sv.token_ids.end());
    std::vector<float> hidden(static_cast<size_t>(S) * D, 0.0f);
    std::memcpy(plain ? hidden.data() : engine.hc_stream_data(), sv.boundary, sv.boundary_bytes);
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
    if (!engine.qwen4exp_full_graph_logits_ready && (dsv41 || plain) && is_prefill &&
        engine.cluster_layer_hi == NL) {
      std::vector<float> normed(static_cast<size_t>(D));
      const float *last = hidden.data() + static_cast<size_t>(S - 1) * D;
      const auto norm = engine.resident_layers.find("output_norm.weight");
      const float *lm_input = last;
      if (norm != engine.resident_layers.end() && norm->second.host_ptr) {
        rmsnorm_proj(engine, "output_norm.weight", last, normed.data(), 1, D,
                     c.eps);
        lm_input = normed.data();
      }
      dense_proj(engine, "output.weight", lm_input, logits.data(), 1, D, V);
      engine.qwen4exp_full_graph_logits_ready = true;
    }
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
    // GLM NextN draft (spec_type = "draft-mtp" on the node that owns the head), llama.cpp's draft-mtp rows: each
    // token at position p is paired with the trunk's final hidden state of p - 1 (zeros before position 0) to fill
    // the NextN block's KV cache, and the draft row pairs this step's prediction (at pos_base + S) with the last
    // row's state; its argmax drafts the token at pos_base + S + 1. A decode step's own row equals the previous
    // draft row (same token, position and state) unless the master chose another token, so it is skipped then.
    if (plain && engine.mtp_enabled && engine.cluster_layer_hi == NL) {
      struct NextnState {
        std::vector<float> pending;  // final hidden state of the last row (pre output_norm)
        int32_t row_tok = -1;
        int row_pos = -1;
        // The last two drafts (position, token): a step's draft is for the token two steps later.
        int draft_pos[2] = {-1, -1};
        int32_t draft[2] = {-1, -1};
        long drafts = 0, hits = 0, calls = 0;
        double ms = 0;
      };
      static NextnState ns;
      const int base = static_cast<int>(sv.pos_base);
      if (base == 0) ns = NextnState{std::vector<float>(static_cast<size_t>(D), 0.0f)};
      for (int k = 0; k < 2 && !is_prefill; ++k)
        if (ns.draft_pos[k] == base) {
          ++ns.drafts;
          ns.hits += ids[0] == ns.draft[k];
        }
      // The previous draft row holds the token at `base` only if the master kept the prediction.
      const bool row_done = ns.row_pos == base && ns.row_tok == ids[0];
      const int first = row_done ? 1 : 0;
      const int rows = S - first + 1;
      std::vector<std::int32_t> toks;
      std::vector<float> hs(static_cast<size_t>(rows) * D);
      for (int s = first; s < S; ++s) {
        toks.push_back(ids[static_cast<size_t>(s)]);
        const float *h = s == 0 ? ns.pending.data() : hidden.data() + static_cast<size_t>(s - 1) * D;
        std::memcpy(hs.data() + static_cast<size_t>(s - first) * D, h, static_cast<size_t>(D) * sizeof(float));
      }
      toks.push_back(r.ids[0]);
      std::memcpy(hs.data() + static_cast<size_t>(rows - 1) * D, hidden.data() + static_cast<size_t>(S - 1) * D,
                  static_cast<size_t>(D) * sizeof(float));
      std::int32_t draft = -1;
      double ms = 0;
      if (ns.pending.size() == static_cast<size_t>(D) &&
          glm5next_nextn_run(engine, toks.data(), hs.data(), rows, base + first, &draft, &ms)) {
        ns.pending.assign(hidden.data() + static_cast<size_t>(S - 1) * D, hidden.data() + static_cast<size_t>(S) * D);
        ns.row_tok = r.ids[0];
        ns.row_pos = base + S;
        ns.draft_pos[0] = ns.draft_pos[1];
        ns.draft[0] = ns.draft[1];
        ns.draft_pos[1] = base + S + 1;
        ns.draft[1] = draft;
        // The master's pipelined decode guesses the next token from it (4 bytes; GLM carries nothing else).
        r.carry.resize(sizeof(draft));
        std::memcpy(r.carry.data(), &draft, sizeof(draft));
        ++ns.calls;
        if (!is_prefill) ns.ms += ms;
        if (!is_prefill && ns.calls % 16 == 0)
          LOG_INFO("[NET-WORKER-NEXTN] %ld decode drafts, %.2f ms each; draft = kept token %.1f%% (%ld / %ld)\n",
                   ns.calls - 1, ns.ms / std::max(1L, ns.calls - 1), ns.drafts ? 100.0 * ns.hits / ns.drafts : 0.0,
                   ns.hits, ns.drafts);
        if (is_prefill)
          LOG_INFO("[NET-WORKER-NEXTN] prompt rows %d..%d through the NextN block in %.1f ms\n", base + first,
                   base + S, ms);
      } else {
        ns.draft_pos[0] = ns.draft_pos[1] = -1;
        ns.row_pos = -1;
      }
    }
    if (dsv41) {
      r.carry.resize(static_cast<size_t>(HC) * sizeof(float));
      const float *carry_out = is_prefill && S > 1 &&
          engine.hc_final_pre_mix.size() >= static_cast<size_t>(S * HC)
          ? engine.hc_final_pre_mix.data() + static_cast<size_t>(S - 1) * HC
          : engine.hc_pending_pre_mix.data();
      std::memcpy(r.carry.data(), carry_out, r.carry.size());
    }
    if (send_taps) {
      const int base = static_cast<int>(sv.pos_base);
      if (is_prefill) {
        if (engine.spec_taps.prefill_rows <= 0) { e = "prefill produced no DSpark taps"; return StepOutcome::Failed; }
        for (int vs = 2; vs <= 6; ++vs)  // build every verify graph now, not mid-decode
          if (!(prepared_mask & (1 << vs))) {
            if (!deepseek_v41_verify_prepare(engine, lo, NL, vs)) { e = "verify graph build failed"; return StepOutcome::Failed; }
            prepared_mask |= 1 << vs;
          }
        taps_after(engine.spec_taps.prefill.data(), engine.spec_taps.prefill_rows, engine.spec_taps.prefill_pos0, 1, r);
        committed_end = base + S;
      } else {
        if (engine.spec_taps.decode_pos != base) { e = "decode step produced no DSpark taps"; return StepOutcome::Failed; }
        taps_after(engine.spec_taps.decode.data(), 1, base, 1, r);
      }
    } else if (draft) {
      const int base = static_cast<int>(sv.pos_base);
      if (is_prefill) {
        if (engine.spec_taps.prefill_rows <= 0) { e = "prefill produced no DSpark taps"; return StepOutcome::Failed; }
        draft->reset();
        for (int vs = 2; vs <= draft->block_size() + 1; ++vs)  // build every verify graph now, not mid-decode
          if (!(prepared_mask & (1 << vs))) {
            if (!deepseek_v41_verify_prepare(engine, lo, NL, vs)) { e = "verify graph build failed"; return StepOutcome::Failed; }
            prepared_mask |= 1 << vs;
          }
        if (!dspark_after(engine.spec_taps.prefill.data(), engine.spec_taps.prefill_rows, engine.spec_taps.prefill_pos0,
                          1, r.ids[0], base + S, r, e))
          return StepOutcome::Failed;
      } else {
        if (engine.spec_taps.decode_pos != base) { e = "decode step produced no DSpark taps"; return StepOutcome::Failed; }
        if (!dspark_after(engine.spec_taps.decode.data(), 1, base, 1, r.ids[0], base + 1, r, e)) return StepOutcome::Failed;
      }
    }
    r.us_compute = static_cast<std::uint32_t>(ms_since(t0) * 1000.0);
    LOG_INFO("[NET-WORKER-TIME] pos=%u tokens=%d total_ms=%.3f layers_forward_ms=%.3f other_ms=%.3f\n", sv.pos_base, S,
             ms_since(t0), fwd_ms, ms_since(t0) - fwd_ms);
    return StepOutcome::Ok;
  };
  {
    auto inner = handler.on_step;
    auto *live = zeromoe::live::channel();
    handler.on_step = [inner, &idle_keeper, live, progress = zeromoe::live::TailProgress{}, epoch = Clock::now()](
                          MsgType kind, const StepView &sv, ResultPayload &r, std::string &e) mutable {
      idle_keeper.stop.store(true, std::memory_order_relaxed);
      const bool prefill = kind == MsgType::PrefillChunk;
      const int pos = static_cast<int>(sv.pos_base), tokens = static_cast<int>(sv.n_tokens);
      if (live) progress.arrive(*live, prefill, pos, tokens, static_cast<int>(sv.prompt_end), ms_since(epoch));
      const StepOutcome o = inner(kind, sv, r, e);
      if (live && prefill) progress.prefilled(*live, pos + tokens, ms_since(epoch));
      // The next step arrives after the master's range and the link; launch off the reply path.
      if (keep_warm_us() > 0) std::thread([] { keep_gpus_warm(); }).detach();
      return o;
    };
  }
  WorkerSession ws(link, handler);
  const Status st = ws.serve(&reason);
  if (auto *live = zeromoe::live::channel()) live->set_phase(zeromoe::live::Phase::Idle);
  if (draft && draft_calls)
    LOG_INFO("[NET-WORKER-DSPARK] %ld draft passes: draft %.3f ms/pass, inject %.3f ms/pass\n", draft_calls,
             draft_ms_sum / draft_calls, inject_ms_sum / draft_calls);
  LOG_INFO("[NET-WORKER] session ended: %s%s%s (position %u)\n", status_name(st), reason.empty() ? "" : ": ", reason.c_str(), ws.position());
  if (st != Status::Ok) return std::unexpected(std::string("net worker: session: ") + status_name(st) + " " + reason);
  return {};
}

std::expected<void, std::string> EngineRunner::run_net_master() {
  const auto &c = engine.model_file.architecture_config;
  const int D = c.hidden, NL = c.n_layers;
  const int lo = config.cluster_layer_lo, hi = config.cluster_layer_hi > 0 ? config.cluster_layer_hi : NL;
  const int live = config.cluster_live_steps;
  const bool dsv41 = arch_name(engine) == "deepseek41";
  const bool plain = arch_name(engine) == "glm-dsa";  // plain residual: the boundary is the hidden state
  const int HC = plain ? 1 : c.hc_mult;
  if (HC <= 1 && !plain) return std::unexpected("net master: needs a hyper-connection model (qwen4exp) or glm-dsa");
  if (lo != 0 || hi >= NL) return std::unexpected("net master: the master owns the head range [0, K) with K < N");
  if (dsv41 && engine.dsv41_prompt_skip_closure && (hi > 20 || (hi != 20 && engine.spec_tap_request.active())))
    return std::unexpected("net master: DeepSeek prompt closure requires a split at or below layer 20 "
                           "(exactly 20 with DSpark taps)");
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
  if (dsv41 && engine.dsv41_prompt_skip_closure)
    mine.build_id += ":dsv41-closure";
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

  struct LiveRequest {
    zeromoe::live::Channel *channel = zeromoe::live::channel();
    ~LiveRequest() { if (channel) channel->set_phase(zeromoe::live::Phase::Idle); }
    // One pass that produced `tokens` tokens in `ms`.
    void pass(double ms, int tokens = 1) { if (channel) for (int i = 0; i < tokens; ++i) channel->step(ms / tokens); }
  } live_request;
  if (live_request.channel) live_request.channel->begin_request(1, static_cast<int>(prompt.size()));

  // Adjustable split (dsv41_layer_range.hpp): every step's carry ends with the rows that the worker's mirrored KV
  // source committed for the step's positions, [token][key | indexer key].
  std::vector<float> step_carry, mirror_tmp;
  auto append_mirror_rows = [&](int pos, int S, std::vector<float> &carry_out) {
    if (engine.dsv41_export_kv_source < 0) return true;
    if (!deepseek_v41_export_mirror_rows(engine, pos, S, mirror_tmp)) return false;
    carry_out.insert(carry_out.end(), mirror_tmp.begin(), mirror_tmp.end());
    return true;
  };
  const size_t mirror_floats = engine.dsv41_export_kv_source >= 0 ? static_cast<size_t>(engine.dsv41_mirror_row_floats()) : 0;
  if (mirror_floats)
    LOG_INFO("[NET-MASTER] adjustable split: each step carries %zu floats per token of layer %d's KV rows\n", mirror_floats,
             engine.dsv41_export_kv_source);
  struct T { double compute_ms, rtt_ms, worker_ms; };
  std::vector<T> times;
  std::vector<int> generated;
  double prefill_total_ms = 0;
  ResultPayload last_out;
  double last_compute_ms = 0, last_rtt_ms = 0;
  auto step = [&](bool is_prefill, const int *ids, int S, int pos) -> std::expected<int, std::string> {
    std::vector<float> hidden(static_cast<size_t>(S) * D, 0.0f);
    for (int s = 0; s < S; ++s) embed_token(engine, ids[s], D, hidden.data() + static_cast<size_t>(s) * D);
    if (!plain) hc_expand_embedding(engine, hidden.data(), S, D);
    const auto t_fwd = Clock::now();
    layers_forward_gguf(engine, ram_mgr, prefetcher, hidden.data(), S, pos, ids);
    const double compute_ms = ms_since(t_fwd);
    engine.full_graph_output_ready = false;
    engine.qwen4exp_full_graph_output_ready = false;
    if (!engine.qwen4exp_full_graph_failure.empty()) return std::unexpected("graph failed: " + engine.qwen4exp_full_graph_failure);
    const size_t bytes = static_cast<size_t>(S) * HC * D * sizeof(float);
    if (!plain && engine.hc_stream_elems() * sizeof(float) < bytes) return std::unexpected("no boundary streams were produced");
    const float *boundary = plain ? hidden.data() : engine.hc_stream_data();
    std::vector<std::int32_t> tok(ids, ids + S);
    ResultPayload out;
    std::string why;
    keep_gpus_warm();
    const auto t_rtt = Clock::now();
    const void *carry = nullptr;
    size_t carry_bytes = 0;
    if (dsv41) {
      if (is_prefill && S > 1) {
        if (engine.hc_final_pre_mix.size() != static_cast<size_t>(S * HC))
          return std::unexpected("prefill range did not produce per-token HC carry");
        carry = engine.hc_final_pre_mix.data();
        carry_bytes = static_cast<size_t>(S) * HC * sizeof(float);
      } else {
        carry = engine.hc_pending_pre_mix.data();
        carry_bytes = static_cast<size_t>(HC) * sizeof(float);
      }
      if (engine.dsv41_export_kv_source >= 0) {  // adjustable split: the worker's mirrored KV source rows follow
        const auto *hc = static_cast<const float *>(carry);
        step_carry.assign(hc, hc + carry_bytes / sizeof(float));
        if (!append_mirror_rows(pos, S, step_carry)) return std::unexpected("cannot export the KV source rows");
        carry = step_carry.data();
        carry_bytes = step_carry.size() * sizeof(float);
      }
    }
    const std::uint32_t prompt_end =
        is_prefill && engine.dsv41_prompt_skip ? static_cast<std::uint32_t>(prompt.size()) : 0;
    const Status st = ms.step(is_prefill, tok.data(), static_cast<std::uint32_t>(S),
                              boundary, bytes, carry, carry_bytes, out, &why, prompt_end);
    const double rtt_ms = ms_since(t_rtt);
    if (st != Status::Ok) return std::unexpected(std::string("step: ") + status_name(st) + " " + why);
    if (out.ids.empty()) return std::unexpected("empty result");
    if (dsv41) {
      // A DSpark worker appends its draft block after the HC carry (see run_net_worker).
      // A DSpark worker appends its draft block, or its taps, after the HC carry (see run_net_worker).
      if (out.carry.size() < static_cast<size_t>(HC) * sizeof(float))
        return std::unexpected("worker returned an invalid HC carry");
      engine.hc_pending_pre_mix.resize(HC);
      std::memcpy(engine.hc_pending_pre_mix.data(), out.carry.data(), static_cast<size_t>(HC) * sizeof(float));
    } else if (!out.carry.empty() && !(plain && out.carry.size() == sizeof(std::int32_t))) {
      return std::unexpected("unexpected worker HC carry");  // GLM: 4 bytes = the worker's NextN draft
    }
    if (is_prefill) prefill_total_ms += compute_ms + rtt_ms;
    else times.push_back({compute_ms, rtt_ms, out.us_compute / 1000.0});
    last_out = out;
    last_compute_ms = compute_ms;
    last_rtt_ms = rtt_ms;
    LOG_INFO("[NET-TIME] %s tokens=%d pos=%d a_compute_ms=%.3f rtt_ms=%.3f b_compute_ms=%.3f bytes=%zu\n",
             is_prefill ? "prefill" : "decode", S, pos, compute_ms, rtt_ms, out.us_compute / 1000.0, bytes);
    return out.ids[0];
  };

  const int n = static_cast<int>(prompt.size());
  // DeepSeek builds the same batched prefill graph on each layer range; by default one boundary transfer carries all
  // prompt rows and per-token HC gates. With graph_prefill_chunk set it goes in chunks of that many tokens (rounded
  // down to a multiple of 8, so each chunk starts on a compressed block boundary); each range continues its prefill at
  // the chunk's position, and the graph's VRAM workspace stays bounded by the chunk.
  // GLM (plain residual): the prompt goes in chunks of at most prefill_chunk_tokens(), so the prefill graph's VRAM
  // workspace is bounded no matter how long the prompt is (each range continues its prefill at the chunk's position).
  const int chunk = plain ? glm_cluster_prefill_chunk(engine) : dsv41_cluster_prefill_chunk(n);
  // Read this range's Engram rows for the whole prompt in the background, so a chunk's graph build finds them cached.
  struct JoinOnExit {
    std::thread t;
    ~JoinOnExit() { if (t.joinable()) t.join(); }
  } engram_prefetch;
  if (dsv41)
    deepseek41_engram_prefetch_prompt(engine, engine.cluster_layer_lo, engine.cluster_layer_hi, prompt,
                                      engram_prefetch.t);
  std::expected<int, std::string> first = std::unexpected(std::string("empty prompt"));
  if (dsv41 && chunk < n) {
    // Pipelined chunks: this range computes chunk k + 1 while the worker computes chunk k (one step in flight).
    // submit() has sent the whole frame when it returns, so the next chunk may overwrite the boundary buffers.
    const auto t_all = Clock::now();
    int chunks = 0;
    double a_ms = 0, wait_ms = 0, b_ms = 0;
    auto collect_one = [&]() -> std::expected<int, std::string> {
      ResultPayload out;
      std::string why;
      const auto t_wait = Clock::now();
      if (const Status st = ms.collect(out, &why); st != Status::Ok)
        return std::unexpected(std::string("collect: ") + status_name(st) + " " + why);
      wait_ms += ms_since(t_wait);
      if (out.ids.empty()) return std::unexpected(std::string("empty result"));
      if (out.carry.size() < static_cast<size_t>(HC) * sizeof(float))
        return std::unexpected(std::string("worker returned an invalid HC carry"));
      engine.hc_pending_pre_mix.resize(HC);
      std::memcpy(engine.hc_pending_pre_mix.data(), out.carry.data(), static_cast<size_t>(HC) * sizeof(float));
      b_ms += out.us_compute / 1000.0;
      last_out = std::move(out);
      return last_out.ids[0];
    };
    bool inflight = false;
    for (int off = 0; off < n; off += chunk) {
      const int len = std::min(chunk, n - off);
      const int *ids = prompt.data() + off;
      std::vector<float> hidden(static_cast<size_t>(len) * D, 0.0f);
      for (int s = 0; s < len; ++s) embed_token(engine, ids[s], D, hidden.data() + static_cast<size_t>(s) * D);
      hc_expand_embedding(engine, hidden.data(), len, D);
      const auto t_fwd = Clock::now();
      layers_forward_gguf(engine, ram_mgr, prefetcher, hidden.data(), len, off, ids);
      const double compute_ms = ms_since(t_fwd);
      a_ms += compute_ms;
      engine.full_graph_output_ready = false;
      engine.qwen4exp_full_graph_output_ready = false;
      if (!engine.qwen4exp_full_graph_failure.empty())
        return std::unexpected("net master: prefill: graph failed: " + engine.qwen4exp_full_graph_failure);
      const size_t bytes = static_cast<size_t>(len) * HC * D * sizeof(float);
      if (engine.hc_stream_elems() * sizeof(float) < bytes ||
          engine.hc_final_pre_mix.size() != static_cast<size_t>(len) * HC)
        return std::unexpected(std::string("net master: prefill: the range produced no boundary for the chunk"));
      step_carry.assign(engine.hc_final_pre_mix.begin(), engine.hc_final_pre_mix.end());
      if (!append_mirror_rows(off, len, step_carry))
        return std::unexpected(std::string("net master: prefill: cannot export the KV source rows"));
      if (inflight) {
        first = collect_one();
        if (!first) return std::unexpected("net master: prefill: " + first.error());
      }
      std::vector<std::int32_t> tok(ids, ids + len);
      std::string why;
      keep_gpus_warm();
      if (const Status st = ms.submit(true, tok.data(), static_cast<std::uint32_t>(len), engine.hc_stream_data(), bytes,
                                      step_carry.data(), step_carry.size() * sizeof(float), &why,
                                      engine.dsv41_prompt_skip ? static_cast<std::uint32_t>(n) : 0);
          st != Status::Ok)
        return std::unexpected(std::string("net master: prefill: submit: ") + status_name(st) + " " + why);
      inflight = true;
      ++chunks;
      if (live_request.channel) live_request.channel->prompt_progress(off + len, 0);
      LOG_INFO("[NET-TIME] prefill-chunk tokens=%d pos=%d a_compute_ms=%.3f\n", len, off, compute_ms);
    }
    first = collect_one();
    if (!first) return std::unexpected("net master: prefill: " + first.error());
    prefill_total_ms = ms_since(t_all);
    LOG_INFO("[NET-TIME] prefill tokens=%d pos=0 pipelined chunks=%d of %d: wall_ms=%.3f a_compute_ms=%.3f "
             "b_compute_ms=%.3f a_wait_ms=%.3f\n",
             n, chunks, chunk, prefill_total_ms, a_ms, b_ms, wait_ms);
  } else {
    for (int off = 0; off < n; off += chunk) {
      const int len = std::min(chunk, n - off);
      first = step(true, prompt.data() + off, len, off);
      if (!first) return std::unexpected("net master: prefill: " + first.error());
      if (live_request.channel) live_request.channel->prompt_progress(off + len, 0);
    }
  }
  if (!first) return std::unexpected("net master: prefill: " + first.error());
  generated.push_back(*first);
  if (live_request.channel) live_request.channel->begin_decode(prefill_total_ms);
  if (plain && last_out.carry.size() == sizeof(std::int32_t)) {
    // Pipelined GLM decode with the worker's NextN draft. While the worker computes position p, this host runs its
    // layers for the draft of the token at p + 1. When the kept token (the worker's argmax, or the forced token)
    // equals the draft, that boundary goes out at once, so the two ranges overlap; otherwise position p + 1 is
    // computed again with the kept token (its KV rows are overwritten). The worker only ever sees kept tokens.
    auto draft_of = [](const ResultPayload &o) {
      std::int32_t d = -1;
      if (o.carry.size() == sizeof(d)) std::memcpy(&d, o.carry.data(), sizeof(d));
      return d;
    };
    const size_t prow = static_cast<size_t>(D);
    std::vector<float> bnd_cur(prow), bnd_spec(prow);
    auto a_pass = [&](int tok, int p, std::vector<float> &bnd) -> std::expected<void, std::string> {
      embed_token(engine, tok, D, bnd.data());
      layers_forward_gguf(engine, ram_mgr, prefetcher, bnd.data(), 1, p, &tok);
      engine.full_graph_output_ready = false;
      engine.qwen4exp_full_graph_output_ready = false;
      if (!engine.qwen4exp_full_graph_failure.empty()) return std::unexpected("graph failed: " + engine.qwen4exp_full_graph_failure);
      return {};
    };
    ResultPayload prev;
    std::string why;
    zeromoe::spec::PipelineHooks hooks;
    hooks.pass = [&](int tok, int p, int slot) { return a_pass(tok, p, slot == 0 ? bnd_cur : bnd_spec); };
    hooks.submit = [&](int tok) -> std::expected<void, std::string> {
      const std::int32_t t32 = tok;
      keep_gpus_warm();
      if (ms.submit(false, &t32, 1, bnd_cur.data(), prow * sizeof(float), nullptr, 0, &why) != Status::Ok)
        return std::unexpected(why);
      return {};
    };
    hooks.collect = [&]() -> std::expected<int, std::string> {
      if (ms.collect(prev, &why) != Status::Ok) return std::unexpected(why);
      if (prev.ids.empty()) return std::unexpected(std::string("empty result"));
      return prev.ids[0];
    };
    hooks.guess = [&](int) -> std::expected<int, std::string> { return draft_of(prev); };
    hooks.keep = [&](int step, int predicted) {
      return forced.empty() ? predicted : forced[static_cast<size_t>(step) + 1];
    };
    hooks.on_miss = [&](int p) { glm5next_full_graph_decode_rewind(engine, p); };
    hooks.swap_slots = [&] { std::swap(bnd_cur, bnd_spec); };
    hooks.observe_step = [&](long step, int p, bool hit, double redo, double spec_ms, double wait, double step_ms) {
      live_request.pass(step_ms);
      LOG_INFO("[NET-NEXTN-PIPE] step=%ld pos=%d hit=%d redo_ms=%.3f spec_ms=%.3f wait_ms=%.3f b_ms=%.3f step_ms=%.3f\n",
               step, p, hit ? 1 : 0, redo, spec_ms, wait, prev.us_compute / 1000.0, step_ms);
    };
    zeromoe::spec::PipelineStart start;
    start.pos = n;
    start.token = forced.empty() ? generated.back() : forced[0];
    start.first_guess = draft_of(last_out);
    start.tokens = live;
    start.warm_skip = 2;
    auto st = zeromoe::spec::run_pipeline(start, hooks, generated);
    if (!st) return std::unexpected("net master: " + st.error());
    ms.end(&reason);
    generated.resize(static_cast<size_t>(live) + 1);
    const double ws = std::max<long>(1, st->warm_steps);
    LOG_INFO("[NET-NEXTN-PIPE-SUMMARY] split %d: %d tokens, drafts %ld hit / %ld miss (%.1f%%); per token from step 2: "
             "redo %.2f + speculative %.2f + wait %.2f = %.2f ms -> %.2f tok/s; decode wall %.1f ms (%.2f tok/s)\n",
             hi, live, st->hits, st->misses, 100.0 * st->acceptance(), st->warm_redo / ws, st->warm_spec / ws,
             st->warm_wait / ws, st->warm_ms_per_token(), st->warm_ms > 0 ? 1000.0 * st->warm_steps / st->warm_ms : 0.0,
             st->wall_ms, st->wall_ms > 0 ? 1000.0 * live / st->wall_ms : 0.0);
    if (!config.cluster_boundary_out.empty()) {
      std::error_code ec;
      fs::create_directories(config.cluster_boundary_out, ec);
      std::ofstream g(fs::path(config.cluster_boundary_out) / "generated.txt");
      for (int t : generated) g << t << "\n";
    }
    return {};
  }
  if (config.dspark_threshold >= 0.0 && dsv41) {
    // Speculative decode with the worker's DSpark draft. Each pass sends the anchor plus the leading drafts whose
    // confidence is >= threshold (at most dspark_max_drafts, default 5); no draft above it = a plain step.
    const float th = static_cast<float>(config.dspark_threshold);
    g_dspark_active = true;
    const int kmax = std::clamp(config.dspark_max_drafts, 0, 7);
    // dspark_cost = "c1,c2,...": measured ms of a pass that verifies 1, 2, ... positions (both ranges + link,
    // without the draft); dspark_draft_ms: the draft's time per pass. Set: expected-rate policy instead of
    // the fixed threshold.
    std::vector<double> cost_ms;
    if (!config.dspark_cost.empty()) {
      std::stringstream ss(config.dspark_cost);
      for (std::string item; std::getline(ss, item, ',');) cost_ms.push_back(std::atof(item.c_str()));
    }
    const double cost_draft = config.dspark_draft_ms;
    constexpr int B = 5;
    // dspark_master_draft = <draft.gguf> (+ dspark_target shard, spec_draft_device): the draft runs
    // on this host; the worker (dspark_send_taps = true) returns the committed rows' taps instead of drafts.
    std::unique_ptr<zeromoe::spec::Drafter> mdraft;
    double m_draft_ms = 0, m_inject_ms = 0;
    std::vector<float> tap_buf;
    long m_calls = 0;
    if (!config.dspark_master_draft.empty()) {
      const char *dp = config.dspark_master_draft.c_str();
      const int dv = dspark_draft_device(config);
      std::string why;
      mdraft = zeromoe::spec::make_drafter({.kind = "dspark", .draft_path = config.dspark_master_draft, .target_path = config.dspark_target,
                                            .device = dv, .resident_experts_file = config.dspark_resident_experts,
                                            .expert_stats = config.dspark_expert_stats, .direct_io = config.direct_io}, why);
      if (!mdraft) return std::unexpected("net master: DSpark draft: " + why);
      LOG_INFO("[NET-MASTER-DSPARK] draft %s on CUDA%d (taps from the worker)\n", dp, dv);
    }
    bool parse_skip_draft = false;
    // `prefix`: bytes of HC carry ahead of the DSpark block (plain/prefill steps carry the HC gate first).
    auto parse = [&](const ResultPayload &o, int rows, size_t prefix, int &acc, std::vector<int> &dr,
                     std::vector<float> &cf) {
      if (mdraft) {
        if (o.ids.size() != static_cast<size_t>(rows) || o.carry.size() < prefix + 12) return false;
        std::int32_t hdr[3];
        std::memcpy(hdr, o.carry.data() + prefix, 12);
        const size_t row_floats = static_cast<size_t>(mdraft->n_taps()) * D;
        if (hdr[0] < 1 || hdr[0] > rows || hdr[1] < 1 ||
            o.carry.size() != prefix + 12 + static_cast<size_t>(hdr[1]) * row_floats * sizeof(ggml_fp16_t))
          return false;
        acc = hdr[0];
        tap_buf.resize(static_cast<size_t>(hdr[1]) * row_floats);
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(o.carry.data() + prefix + 12), tap_buf.data(),
                              static_cast<int64_t>(tap_buf.size()));
        const float *feat = tap_buf.data();
        const auto t_i = Clock::now();
        for (int t = 0; t < hdr[1]; ++t)
          if (!mdraft->inject(feat + static_cast<size_t>(t) * row_floats, hdr[2] + t)) return false;
        m_inject_ms += ms_since(t_i);
        if (parse_skip_draft) return true;  // pipe chain: taps injected, the guess comes from the previous block
        zeromoe::spec::DraftBlock res;
        if (!mdraft->draft(o.ids[static_cast<size_t>(acc) - 1], hdr[2] + hdr[1], res)) return false;
        m_draft_ms += res.ms;
        ++m_calls;
        dr = res.tokens;
        cf = res.confidence;
        return true;
      }
      const size_t tail = 4 * (1 + 2 * B);
      if (o.ids.size() != static_cast<size_t>(rows) || o.carry.size() < tail) return false;
      const std::uint8_t *q = o.carry.data() + o.carry.size() - tail;
      std::int32_t a32 = 0;
      std::memcpy(&a32, q, 4);
      acc = a32;
      dr.resize(B);
      cf.resize(B);
      std::memcpy(dr.data(), q + 4, 4 * B);
      std::memcpy(cf.data(), q + 4 + 4 * B, 4 * B);
      return acc >= 1 && acc <= rows;
    };
    int acc = 0;
    std::vector<int> drafts;
    std::vector<float> conf;
    if (!parse(last_out, 1, static_cast<size_t>(HC) * sizeof(float), acc, drafts, conf)) return std::unexpected("net master: the worker returned no DSpark draft (dspark_draft unset in the worker config?)");
    if (config.dspark_pipe) {
      // Pipelined one-token decode. While the worker computes position p, this host runs its layers for the
      // draft's guess of the token at p + 1. When the worker's token equals the guess, that boundary goes out at
      // once (this host's range overlaps the worker's); otherwise the Engram history and the one-token graph's
      // device state are rewound and position p + 1 is computed again with the real token. The worker only ever
      // sees real tokens; every token is the worker's argmax, as in a plain decode.
      if (!mdraft) return std::unexpected("net master: dspark_pipe needs dspark_master_draft");
      const size_t prow = static_cast<size_t>(D) * HC;
      std::vector<float> phid(static_cast<size_t>(D)), bnd_cur(prow), car_cur(HC + mirror_floats), bnd_spec(prow),
          car_spec(HC + mirror_floats);
      auto a_pass = [&](int tok, int p, std::vector<float> &bnd, std::vector<float> &car) -> std::expected<void, std::string> {
        embed_token(engine, tok, D, phid.data());
        hc_expand_embedding(engine, phid.data(), 1, D);
        layers_forward_gguf(engine, ram_mgr, prefetcher, phid.data(), 1, p, &tok);
        engine.full_graph_output_ready = false;
        engine.qwen4exp_full_graph_output_ready = false;
        if (!engine.qwen4exp_full_graph_failure.empty()) return std::unexpected("graph failed: " + engine.qwen4exp_full_graph_failure);
        if (engine.hc_stream_elems() < prow || engine.hc_pending_pre_mix.size() < static_cast<size_t>(HC))
          return std::unexpected("no boundary streams were produced");
        std::memcpy(bnd.data(), engine.hc_stream_data(), prow * sizeof(float));
        std::memcpy(car.data(), engine.hc_pending_pre_mix.data(), static_cast<size_t>(HC) * sizeof(float));
        if (mirror_floats) {
          if (!deepseek_v41_export_mirror_rows(engine, p, 1, mirror_tmp) || mirror_tmp.size() != mirror_floats)
            return std::unexpected(std::string("cannot export the KV source rows"));
          std::memcpy(car.data() + HC, mirror_tmp.data(), mirror_floats * sizeof(float));
        }
        return {};
      };
      // Draft chain: walk the draft block. Its slots predict positions chain_pos0.. ; while every token so far
      // matched and the draft's confidence for the next slot is >= kChainConf, that slot is the next guess and the
      // draft is not run (taps are still injected). A/B 2026-11-22: 0.5 beats no chain (+3.8% benchmark prompt,
      // equal on long-document text, faster in loops), 0.7 and 0.3.
      constexpr float kChainConf = 0.5f;
      std::vector<int> chain = drafts;
      std::vector<float> chain_conf = conf;
      int chain_pos0 = n + 1;
      long chained = 0;
      ResultPayload prev;
      std::string why;
      std::vector<std::int32_t> engram_hist;
      int engram_next = 0;
      zeromoe::spec::PipelineHooks hooks;
      hooks.pass = [&](int tok, int p, int slot) {
        return slot == 0 ? a_pass(tok, p, bnd_cur, car_cur) : a_pass(tok, p, bnd_spec, car_spec);
      };
      hooks.submit = [&](int tok) -> std::expected<void, std::string> {
        const std::int32_t t32 = tok;
        keep_gpus_warm();
        if (ms.submit(false, &t32, 1, bnd_cur.data(), prow * sizeof(float), car_cur.data(),
                      car_cur.size() * sizeof(float), &why) != Status::Ok)
          return std::unexpected(why);
        return {};
      };
      hooks.collect = [&]() -> std::expected<int, std::string> {
        if (ms.collect(prev, &why) != Status::Ok) return std::unexpected(why);
        if (prev.ids.empty()) return std::unexpected(std::string("empty result"));
        return prev.ids[0];
      };
      hooks.guess = [&](int q) -> std::expected<int, std::string> {
        const bool from_chain = !chain.empty() && q >= chain_pos0 &&
                                q < chain_pos0 + static_cast<int>(chain.size()) &&
                                (static_cast<size_t>(q - chain_pos0) >= chain_conf.size() ||
                                 chain_conf[static_cast<size_t>(q - chain_pos0)] >= kChainConf);
        parse_skip_draft = from_chain;
        const bool ok = parse(prev, 1, static_cast<size_t>(HC) * sizeof(float), acc, drafts, conf);
        parse_skip_draft = false;
        if (!ok) return std::unexpected(std::string("bad DSpark result"));
        if (from_chain) {
          ++chained;
          return chain[static_cast<size_t>(q - chain_pos0)];
        }
        chain = drafts;
        chain_conf = conf;
        chain_pos0 = q;
        return drafts[0];
      };
      hooks.keep = [](int, int predicted) { return predicted; };  // every token is the worker's argmax
      hooks.snapshot = [&] {
        engram_hist = engine.dsv41_engram_tok_hist;
        engram_next = engine.dsv41_engram_next_pos;
      };
      hooks.observe = [&](int r, int x) {  // keep the chain only while every token it covers matched
        if (!chain.empty() && (r < chain_pos0 || r >= chain_pos0 + static_cast<int>(chain.size()) ||
                               chain[static_cast<size_t>(r - chain_pos0)] != x))
          chain.clear();
      };
      hooks.on_miss = [&](int p) {
        engine.dsv41_engram_tok_hist = engram_hist;
        engine.dsv41_engram_next_pos = engram_next;
        deepseek_v41_decode_rewind(engine, p);
      };
      hooks.swap_slots = [&] {
        std::swap(bnd_cur, bnd_spec);
        std::swap(car_cur, car_spec);
      };
      hooks.observe_step = [&](long step, int p, bool hit, double redo, double spec_ms, double wait, double step_ms) {
      live_request.pass(step_ms);
        LOG_INFO("[NET-DSPARK-PIPE] step=%ld pos=%d hit=%d redo_ms=%.3f spec_ms=%.3f wait_ms=%.3f step_ms=%.3f\n", step,
                 p, hit ? 1 : 0, redo, spec_ms, wait, step_ms);
      };
      zeromoe::spec::PipelineStart start;
      start.pos = n;
      start.token = generated.back();
      start.first_guess = drafts.empty() ? -1 : drafts[0];
      start.tokens = live;
      start.warm_skip = 8;
      auto st = zeromoe::spec::run_pipeline(start, hooks, generated);
      if (!st) return std::unexpected("net master: " + st.error());
      ms.end(&reason);
      generated.resize(static_cast<size_t>(live) + 1);
      const double ws = std::max<long>(1, st->warm_steps);
      LOG_INFO("[NET-DSPARK-PIPE-SUMMARY] split %d: %d tokens, guesses %ld hit / %ld miss (%.1f%%); warm per token: "
               "redo %.2f + submit-to-collect (draft + spec %.2f, wait %.2f) = %.2f ms -> %.2f tok/s; decode wall %.1f ms "
               "(%.2f tok/s incl. warm-up)\n",
               hi, live, st->hits, st->misses, 100.0 * st->acceptance(), st->warm_redo / ws, st->warm_spec / ws,
               st->warm_wait / ws, st->warm_ms_per_token(),
               st->warm_ms > 0 ? 1000.0 * st->warm_steps / st->warm_ms : 0.0, st->wall_ms,
               st->wall_ms > 0 ? 1000.0 * live / st->wall_ms : 0.0);
      if (m_calls)
        LOG_INFO("[NET-MASTER-DSPARK] %ld draft passes: draft %.3f ms/pass, inject %.3f ms/pass; %ld guesses from "
                 "the draft chain\n", m_calls, m_draft_ms / m_calls, m_inject_ms / m_calls, chained);
      if (!config.cluster_boundary_out.empty()) {
        std::error_code ec;
        fs::create_directories(config.cluster_boundary_out, ec);
        std::ofstream g(fs::path(config.cluster_boundary_out) / "generated.txt");
        for (int t : generated) g << t << "\n";
      }
      return {};
    }
    int pos = n, anchor = generated.back(), passes = 0, plain_steps = 0, mismatch = 0;
    unsigned prepared = 0;
    for (int S = 2; S <= kmax + 1; ++S) {  // build every verify graph before timing starts
      if (!deepseek_v41_verify_prepare(engine, 0, hi, S)) return std::unexpected("net master: verify graph S=" + std::to_string(S));
      prepared |= 1u << S;
    }
    const size_t row = static_cast<size_t>(D) * HC;
    std::vector<float> hidden, boundary, carry;
    double w_wall = 0, w_a = 0, w_rtt = 0, w_b = 0, w_rb = 0;
    long w_tokens = 0, w_passes = 0, verified = 0;
    std::vector<long> acc_hist(B + 2, 0);
    const auto t_dec = Clock::now();
    while (static_cast<int>(generated.size()) < live + 1) {
      const auto t_pass = Clock::now();
      int k = 0;
      if (!cost_ms.empty()) {
        // Expected-rate policy: confidence ~ acceptance probability; pick k maximising
        // (1 + sum_j prod_{i<=j} conf_i) / (cost(1 + k) + draft) over the measured pass costs.
        double best = 1.0 / (cost_ms[0] + cost_draft), run = 1.0, expect = 1.0;
        for (int j = 0; j < std::min(kmax, B) && j + 1 < static_cast<int>(cost_ms.size()); ++j) {
          run *= conf[static_cast<size_t>(j)];
          expect += run;
          const double rate = expect / (cost_ms[static_cast<size_t>(j) + 1] + cost_draft);
          if (rate > best) { best = rate; k = j + 1; }
        }
      } else {
        while (k < kmax && k < B && conf[static_cast<size_t>(k)] >= th) ++k;
      }
      k = std::min(k, live + 1 - static_cast<int>(generated.size()) - 1 + 1);
      int a = 1;
      std::vector<int> preds;
      double a_ms = 0, rtt_ms = 0, b_ms = 0, rb_ms = 0;
      if (k == 0) {
        auto next = step(false, &anchor, 1, pos);
        if (!next) return std::unexpected("net master: dspark plain step: " + next.error());
        if (!parse(last_out, 1, static_cast<size_t>(HC) * sizeof(float), acc, drafts, conf)) return std::unexpected("net master: bad DSpark result (plain step)");
        preds = {*next};
        a_ms = last_compute_ms; rtt_ms = last_rtt_ms; b_ms = last_out.us_compute / 1000.0;
        ++plain_steps;
      } else {
        const int S = 1 + k;
        if (!(prepared & (1u << S))) {
          if (!deepseek_v41_verify_prepare(engine, 0, hi, S)) return std::unexpected("net master: verify graph S=" + std::to_string(S));
          prepared |= 1u << S;
        }
        std::vector<int> toks(static_cast<size_t>(S));
        toks[0] = anchor;
        for (int t = 1; t < S; ++t) toks[static_cast<size_t>(t)] = drafts[static_cast<size_t>(t) - 1];
        hidden.resize(static_cast<size_t>(S) * D);
        boundary.resize(row * S);
        carry.resize((static_cast<size_t>(HC) + mirror_floats) * S);  // HC carry of every token, then the mirror rows
        for (int t = 0; t < S; ++t) embed_token(engine, toks[static_cast<size_t>(t)], D, hidden.data() + static_cast<size_t>(t) * D);
        hc_expand_embedding(engine, hidden.data(), S, D);
        DsvRangeIO io;
        io.streams_in = engine.hc_stream_data();
        io.carry_in = engine.hc_pending_pre_mix.data();
        io.streams_out = boundary.data();
        io.carry_out = carry.data();
        if (mirror_floats) io.mirror_out = carry.data() + static_cast<size_t>(HC) * S;
        if (!deepseek_v41_verify_run(engine, 0, hi, pos, S, toks.data(), io, nullptr))
          return std::unexpected("net master: verify pass at pos " + std::to_string(pos));
        a_ms = ms_since(t_pass);
        std::vector<std::int32_t> tok32(toks.begin(), toks.end());
        ResultPayload out;
        std::string why;
        keep_gpus_warm();
        const auto t_rtt = Clock::now();
        const Status st = ms.step(false, tok32.data(), static_cast<std::uint32_t>(S), boundary.data(),
                                  boundary.size() * sizeof(float), carry.data(), carry.size() * sizeof(float), out, &why);
        rtt_ms = ms_since(t_rtt);
        if (st != Status::Ok) return std::unexpected(std::string("net master: dspark verify step: ") + status_name(st) + " " + why);
        if (!parse(out, S, 0, acc, drafts, conf)) return std::unexpected("net master: bad DSpark result (verify)");
        b_ms = out.us_compute / 1000.0;
        preds.assign(out.ids.begin(), out.ids.begin() + S);
        a = 1;
        while (a < S && preds[static_cast<size_t>(a) - 1] == toks[static_cast<size_t>(a)]) ++a;
        if (a != acc) ++mismatch;
        if (!deepseek_v41_verify_commit(engine, 0, hi, S, a)) return std::unexpected("net master: verify commit failed");
        if (a < S) {
          const auto t_rb = Clock::now();
          if (ms.rollback(static_cast<std::uint32_t>(pos + a), why) != Status::Ok)
            return std::unexpected("net master: rollback: " + why);
          rb_ms = ms_since(t_rb);
        }
        verified += S;
      }
      for (int t = 0; t < a; ++t) generated.push_back(preds[static_cast<size_t>(t)]);
      anchor = preds[static_cast<size_t>(a) - 1];
      pos += a;
      ++acc_hist[static_cast<size_t>(std::min(a, B + 1))];
      const double wall = ms_since(t_pass);
      live_request.pass(wall, a);
      LOG_INFO("[NET-DSPARK-PASS] pass=%d pos=%d verified=%d accepted=%d a_ms=%.3f rtt_ms=%.3f b_ms=%.3f rollback_ms=%.3f wall_ms=%.3f\n",
               passes, pos - a, k + 1, a, a_ms, rtt_ms, b_ms, rb_ms, wall);
      if (passes >= 8) {  // first passes run each graph for the first time (CUDA graph capture)
        w_wall += wall; w_a += a_ms; w_rtt += rtt_ms; w_b += b_ms; w_rb += rb_ms;
        w_tokens += a; ++w_passes;
      }
      ++passes;
    }
    const double dec_wall = ms_since(t_dec);
    ms.end(&reason);
    generated.resize(static_cast<size_t>(live) + 1);
    const double wp = std::max<long>(1, w_passes);
    LOG_INFO("[NET-DSPARK-SUMMARY] split %d threshold %.2f max_drafts %d: %d tokens in %d passes (%d plain), "
             "%.3f tokens/pass, %.2f positions verified/pass; warm per pass: A %.2f + B %.2f (incl. draft) + link %.2f "
             "+ rollback %.2f = wall %.2f ms -> %.2f tok/s; decode wall %.1f ms (%.2f tok/s incl. warm-up); "
             "accept mismatches %d\n",
             hi, th, kmax, live, passes, plain_steps, static_cast<double>(w_tokens) / wp,
             passes - plain_steps > 0 ? static_cast<double>(verified) / (passes - plain_steps) : 1.0,
             w_a / wp, w_b / wp, (w_rtt - w_b) / wp, w_rb / wp, w_wall / wp,
             w_wall > 0 ? 1000.0 * w_tokens / w_wall : 0.0, dec_wall, dec_wall > 0 ? 1000.0 * live / dec_wall : 0.0, mismatch);
    if (mdraft && m_calls)
      LOG_INFO("[NET-MASTER-DSPARK] %ld draft passes: draft %.3f ms/pass, inject %.3f ms/pass\n", m_calls,
               m_draft_ms / m_calls, m_inject_ms / m_calls);
    std::string h;
    for (size_t i = 1; i < acc_hist.size(); ++i) h += " " + std::to_string(acc_hist[i]);
    LOG_INFO("[NET-DSPARK-SUMMARY] accepted-per-pass histogram (1..%d):%s\n", B + 1, h.c_str());
    if (!config.cluster_boundary_out.empty()) {
      std::error_code ec;
      fs::create_directories(config.cluster_boundary_out, ec);
      std::ofstream g(fs::path(config.cluster_boundary_out) / "generated.txt");
      for (int t : generated) g << t << "\n";
    }
    return {};
  }
  if (const int vn = dsv41_verify_selftest_tokens(); vn > 0 && dsv41) {
    // Verify passes of vn tokens; the forced decode tokens play the draft (same accept modes as dsv41_verify_driver).
    if (forced.size() < static_cast<size_t>(live) || live < vn + 1)
      return std::unexpected("net master: verify passes need --cluster-decode-tokens with at least n+1 tokens");
    if (!deepseek_v41_verify_prepare(engine, 0, hi, vn))
      return std::unexpected("net master: verify graph S=" + std::to_string(vn) + " build failed");
    const char *mode_env = std::getenv("ZEROMOE_DSV41_VERIFY_ACCEPT");
    const std::string mode = mode_env && mode_env[0] ? mode_env : "greedy";
    const size_t row = static_cast<size_t>(D) * HC;
    std::vector<float> hidden(static_cast<size_t>(vn) * D), boundary(row * vn),
        carry((static_cast<size_t>(HC) + mirror_floats) * vn);
    int i = 0, pos = n, passes = 0, disagree = 0, committed = 0;
    double w_a = 0, w_rtt = 0, w_b = 0, w_rb = 0, w_wall = 0;
    int w_passes = 0, w_committed = 0;
    while (i + vn < live) {
      const auto t_pass = Clock::now();
      const int *ids = forced.data() + i;
      for (int t = 0; t < vn; ++t) embed_token(engine, ids[t], D, hidden.data() + static_cast<size_t>(t) * D);
      hc_expand_embedding(engine, hidden.data(), vn, D);
      DsvRangeIO io;
      io.streams_in = engine.hc_stream_data();
      io.carry_in = engine.hc_pending_pre_mix.data();
      io.streams_out = boundary.data();
      io.carry_out = carry.data();
      if (mirror_floats) io.mirror_out = carry.data() + static_cast<size_t>(HC) * vn;
      double a_ms = 0.0;
      if (!deepseek_v41_verify_run(engine, 0, hi, pos, vn, ids, io, &a_ms))
        return std::unexpected("net master: verify pass at pos " + std::to_string(pos) + " failed");
      const double a_wall = ms_since(t_pass);
      std::vector<std::int32_t> tok(ids, ids + vn);
      ResultPayload out;
      std::string why;
      const auto t_rtt = Clock::now();
      const Status st = ms.step(false, tok.data(), static_cast<std::uint32_t>(vn), boundary.data(),
                                boundary.size() * sizeof(float), carry.data(), carry.size() * sizeof(float), out, &why);
      const double rtt_ms = ms_since(t_rtt);
      if (st != Status::Ok) return std::unexpected(std::string("net master: verify step: ") + status_name(st) + " " + why);
      if (out.ids.size() != static_cast<size_t>(vn)) return std::unexpected("net master: verify result has the wrong row count");
      int accepted = vn;
      if (mode == "cycle") accepted = 1 + passes % vn;
      else if (mode != "all") {
        accepted = 1;
        while (accepted < vn && out.ids[static_cast<size_t>(accepted) - 1] == ids[accepted]) ++accepted;
      }
      int pass_disagree = 0;
      for (int t = 0; t < accepted; ++t)
        if (out.ids[static_cast<size_t>(t)] != forced[static_cast<size_t>(i + t + 1)]) {
          ++pass_disagree;
          LOG_INFO("[NET-VERIFY-DISAGREE] pos=%d row=%d predicted=%d forced=%d\n", pos + t, t,
                   out.ids[static_cast<size_t>(t)], forced[static_cast<size_t>(i + t + 1)]);
        }
      if (!deepseek_v41_verify_commit(engine, 0, hi, vn, accepted))
        return std::unexpected("net master: verify commit failed");
      double rb_ms = 0.0;
      if (accepted < vn) {
        const auto t_rb = Clock::now();
        if (ms.rollback(static_cast<std::uint32_t>(pos + accepted), why) != Status::Ok)
          return std::unexpected("net master: rollback: " + why);
        rb_ms = ms_since(t_rb);
      }
      const double wall = ms_since(t_pass);
      LOG_INFO("[NET-VERIFY-PASS] pass=%d pos=%d n=%d accepted=%d disagree=%d a_compute_ms=%.3f a_wall_ms=%.3f "
               "rtt_ms=%.3f b_compute_ms=%.3f rollback_ms=%.3f wall_ms=%.3f\n",
               passes, pos, vn, accepted, pass_disagree, a_ms, a_wall, rtt_ms, out.us_compute / 1000.0, rb_ms, wall);
      if (passes > 0) {  // the first pass includes graph warm-up
        w_a += a_wall; w_rtt += rtt_ms; w_b += out.us_compute / 1000.0; w_rb += rb_ms; w_wall += wall;
        ++w_passes; w_committed += accepted;
      }
      for (int t = 0; t < accepted; ++t) generated.push_back(out.ids[static_cast<size_t>(t)]);
      disagree += pass_disagree;
      committed += accepted;
      i += accepted;
      pos += accepted;
      ++passes;
    }
    ms.end(&reason);
    const double wp = std::max(1, w_passes);
    LOG_INFO("[NET-VERIFY-SUMMARY] split %d n=%d accept=%s passes=%d committed=%d disagree=%d warm per pass: A %.2f ms + "
             "B %.2f ms + link %.2f ms + rollback %.2f ms = wall %.2f ms; tokens/pass %.3f -> %.2f tok/s\n",
             hi, vn, mode.c_str(), passes, committed, disagree, w_a / wp, w_b / wp, (w_rtt - w_b) / wp, w_rb / wp,
             w_wall / wp, w_committed / wp, w_wall > 0 ? 1000.0 * w_committed / w_wall : 0.0);
    if (!config.cluster_boundary_out.empty()) {
      std::error_code ec;
      fs::create_directories(config.cluster_boundary_out, ec);
      std::ofstream g(fs::path(config.cluster_boundary_out) / "generated.txt");
      for (int t : generated) g << t << "\n";
    }
    return {};
  }
  const auto t_dec = Clock::now();
  for (int i = 0; i < live; ++i) {
    int tok = forced.empty() ? generated.back() : forced[static_cast<size_t>(i)];
    const auto t_step = Clock::now();
    auto next = step(false, &tok, 1, n + i);
    if (!next) return std::unexpected("net master: decode " + std::to_string(i) + ": " + next.error());
    live_request.pass(ms_since(t_step));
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
