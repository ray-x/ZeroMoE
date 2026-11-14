#include "remote_expert_lane.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

#include "graph_settings_global.hpp"
#include "logger.hpp"
#include "cluster_link.hpp"
#include "cluster_protocol.hpp"
#include "tcp_socket.hpp"

namespace qwen4exp_remote {
namespace {

using namespace zeromoe::net;

struct Client {
  std::unique_ptr<ClusterLink> link;
  std::vector<std::uint8_t> req, rep;
  std::vector<std::int32_t> ids;
  std::vector<float> w;
  std::uint64_t seq = 0;
  double wait_us = 0;
  std::uint64_t calls = 0;

  bool connect() {
    std::string host, err;
    std::uint16_t port = 0;
    const std::string ep = zeromoe::graphsettings::active_settings().tun.remote_experts.value;
    if (ep.empty() || !parse_endpoint(ep, host, port)) return false;
    TcpSocket sock;
    if (tcp_connect(host, port, sock, Clock::now() + std::chrono::seconds(900), &err) != Status::Ok) {
      LOG_ERROR("[REMOTE-EXPERTS] connect %s failed: %s\n", ep.c_str(), err.c_str());
      return false;
    }
    link = std::make_unique<ClusterLink>(std::move(sock));
    if (const char *sim = std::getenv("ZEROMOE_REMOTE_SIM")) {  // "latency_us,mbps": test shim, never a performance result
      LinkSim ls;
      unsigned lat = 0; double mbps = 0;
      if (std::sscanf(sim, "%u,%lf", &lat, &mbps) >= 1) { ls.latency_us = lat; ls.bandwidth_mbps = mbps; link->set_sim(ls); }
    }
    return true;
  }
  ~Client() {
    if (calls)  // static teardown: the logger may already be gone
      std::fprintf(stderr, "[REMOTE-EXPERTS] %llu calls, mean wait %.1f us\n", static_cast<unsigned long long>(calls),
                   wait_us / static_cast<double>(calls));
    if (link) link->send(MsgType::SessionEnd, 1, 0, std::vector<std::uint8_t>{}, std::chrono::seconds(1));
  }
};

Client &client() {
  static Client c;
  return c;
}
std::mutex g_mu;

struct Layer {
  int layer = 0;
};

void run(ggml_tensor *dst, int ith, int /*nth*/, void *user) {
  if (ith != 0) return;
  const int layer = static_cast<Layer *>(user)->layer;
  const ggml_tensor *x = dst->src[0], *ids = dst->src[1], *w = dst->src[2], *mask = dst->src[3];
  const int64_t D = x->ne[0];
  const int topk = static_cast<int>(ids->ne[0]);
  const auto *idv = static_cast<const std::int32_t *>(ids->data);
  const auto *wv = static_cast<const float *>(w->data);
  const auto *mv = static_cast<const float *>(mask->data);
  float *out = static_cast<float *>(dst->data);
  std::memset(out, 0, ggml_nbytes(dst));

  std::lock_guard<std::mutex> lk(g_mu);
  Client &c = client();
  c.ids.clear();
  c.w.clear();
  for (int k = 0; k < topk; ++k) {
    if (mv[idv[k]] > 0.5f) {
      c.ids.push_back(idv[k]);
      c.w.push_back(wv[k]);
    }
  }
  if (c.ids.empty()) return;
  if (!c.link && !c.connect()) std::abort();
  c.req.resize(expert_step_size(static_cast<std::uint32_t>(D), static_cast<std::uint32_t>(c.ids.size())));
  encode_expert_step_into(c.req.data(), c.req.size(), static_cast<std::uint32_t>(layer), static_cast<std::uint32_t>(D),
                          static_cast<std::uint32_t>(c.ids.size()), c.ids.data(), c.w.data(),
                          static_cast<const float *>(x->data));
  const auto t0 = std::chrono::steady_clock::now();
  Frame fr;
  if (c.link->send(MsgType::ExpertStep, 1, ++c.seq, c.req, std::chrono::seconds(30)) != Status::Ok ||
      c.link->recv(fr, std::chrono::seconds(30)) != Status::Ok) {
    LOG_ERROR("[REMOTE-EXPERTS] layer %d: link failed\n", layer);
    std::abort();
  }
  ExpertResultView rv;
  if (decode_expert_result(fr.payload.data(), fr.payload.size(), rv) != Status::Ok || rv.hidden != D) {
    LOG_ERROR("[REMOTE-EXPERTS] layer %d: bad reply\n", layer);
    std::abort();
  }
  for (int64_t i = 0; i < D; ++i) out[i] = rv.value(static_cast<std::uint32_t>(i));
  c.wait_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  ++c.calls;
}

// ---- overlapped send / recv ----
struct Pending { bool sent = false; std::chrono::steady_clock::time_point t0; };
std::vector<Pending> g_pending(256);

void run_send(ggml_tensor *dst, int ith, int, void *user) {
  if (ith != 0) return;
  const int layer = static_cast<Layer *>(user)->layer;
  const ggml_tensor *x = dst->src[0], *ids = dst->src[1], *w = dst->src[2], *mask = dst->src[3];
  *static_cast<float *>(dst->data) = 0.f;
  const int64_t D = x->ne[0];
  const int topk = static_cast<int>(ids->ne[0]);
  const auto *idv = static_cast<const std::int32_t *>(ids->data);
  const auto *wv = static_cast<const float *>(w->data);
  const auto *mv = static_cast<const float *>(mask->data);
  std::lock_guard<std::mutex> lk(g_mu);
  Client &c = client();
  c.ids.clear();
  c.w.clear();
  for (int k = 0; k < topk; ++k)
    if (mv[idv[k]] > 0.5f) { c.ids.push_back(idv[k]); c.w.push_back(wv[k]); }
  g_pending[layer].sent = false;
  if (c.ids.empty()) return;
  if (!c.link && !c.connect()) std::abort();
  c.req.resize(expert_step_size(static_cast<std::uint32_t>(D), static_cast<std::uint32_t>(c.ids.size())));
  encode_expert_step_into(c.req.data(), c.req.size(), static_cast<std::uint32_t>(layer), static_cast<std::uint32_t>(D),
                          static_cast<std::uint32_t>(c.ids.size()), c.ids.data(), c.w.data(),
                          static_cast<const float *>(x->data));
  g_pending[layer].t0 = std::chrono::steady_clock::now();
  if (c.link->send(MsgType::ExpertStep, 1, ++c.seq, c.req, std::chrono::seconds(30)) != Status::Ok) {
    LOG_ERROR("[REMOTE-EXPERTS] layer %d: send failed\n", layer);
    std::abort();
  }
  g_pending[layer].sent = true;
}

void run_recv(ggml_tensor *dst, int ith, int, void *user) {
  if (ith != 0) return;
  const int layer = static_cast<Layer *>(user)->layer;
  const ggml_tensor *x = dst->src[0];
  const int64_t D = x->ne[0];
  float *out = static_cast<float *>(dst->data);
  std::memset(out, 0, ggml_nbytes(dst));
  if (!g_pending[layer].sent) return;
  g_pending[layer].sent = false;
  std::lock_guard<std::mutex> lk(g_mu);
  Client &c = client();
  Frame fr;
  const auto t1 = std::chrono::steady_clock::now();
  if (c.link->recv(fr, std::chrono::seconds(30)) != Status::Ok) {
    LOG_ERROR("[REMOTE-EXPERTS] layer %d: recv failed\n", layer);
    std::abort();
  }
  ExpertResultView rv;
  if (decode_expert_result(fr.payload.data(), fr.payload.size(), rv) != Status::Ok || rv.hidden != D || rv.layer != static_cast<std::uint32_t>(layer)) {
    LOG_ERROR("[REMOTE-EXPERTS] layer %d: bad reply\n", layer);
    std::abort();
  }
  for (int64_t i = 0; i < D; ++i) out[i] = rv.value(static_cast<std::uint32_t>(i));
  const auto t2 = std::chrono::steady_clock::now();
  c.wait_us += std::chrono::duration<double, std::micro>(t2 - t1).count();  // time actually blocked in recv
  ++c.calls;
}

}  // namespace

bool overlap() { return true; }

ggml_tensor *build_send(ggml_context *ctx, ggml_tensor *x, ggml_tensor *ids, ggml_tensor *w, ggml_tensor *mask, int layer) {
  static std::vector<std::unique_ptr<Layer>> owners;
  owners.push_back(std::make_unique<Layer>(Layer{layer}));
  ggml_tensor *args[4] = {x, ids, w, mask};
  return ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 4, run_send, 1, owners.back().get());
}

ggml_tensor *build_recv(ggml_context *ctx, ggml_tensor *x, ggml_tensor *ticket, int layer, int topk) {
  static std::vector<std::unique_ptr<Layer>> owners;
  owners.push_back(std::make_unique<Layer>(Layer{layer}));
  ggml_tensor *args[2] = {x, ticket};
  return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], topk, 1, 1, args, 2, run_recv, 1, owners.back().get());
}

bool enabled() { return !zeromoe::graphsettings::active_settings().tun.remote_experts.value.empty(); }
std::string set_file_path() {
  return zeromoe::graphsettings::active_settings().tun.remote_expert_set.value;
}

ggml_tensor *build(ggml_context *ctx, ggml_tensor *x, ggml_tensor *ids, ggml_tensor *w, ggml_tensor *mask, int layer) {
  static std::vector<std::unique_ptr<Layer>> owners;  // live for the process; the graph references them
  owners.push_back(std::make_unique<Layer>(Layer{layer}));
  ggml_tensor *args[4] = {x, ids, w, mask};
  const int topk = static_cast<int>(ids->ne[0]);
  return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], topk, 1, 1, args, 4, run, 1, owners.back().get());
}

}  // namespace qwen4exp_remote
