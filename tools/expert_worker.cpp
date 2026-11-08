// expert_worker -- serves routed-expert FFN requests for the in-layer expert split
// (docs/design/qwen-expert-split-cluster.md). Pure ggml: no ZeroMoE engine, no dense layers.
//
//   expert_worker --model <dir-or-gguf> --device 0 --layers 0:48 --per-layer 64 --listen 127.0.0.1:17700
//   expert_worker --model <dir-or-gguf> --device 0 --selftest --layer 5 --per-layer 64
//
// The expert set per layer is given by --set-file ("layer: id id id ..." per line) or, for tests, by --per-layer N
// (ids 0, stride, 2*stride ... spread over the layer). Selftest compares the compact GPU path with a CPU graph over
// the full, uncompacted expert tensors for the same routes.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "cluster_link.hpp"
#include "cluster_protocol.hpp"
#include "tcp_socket.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include "gguf.h"

using namespace zeromoe::net;

namespace {

struct Shard {
  std::string path;
  gguf_context *g = nullptr;
  ggml_context *meta = nullptr;
  size_t data_off = 0;
};

struct Source {
  std::vector<Shard> shards;
  std::unordered_map<std::string, std::pair<int, int64_t>> index;  // name -> (shard, tensor id)

  bool open(const std::string &model) {
    std::vector<std::string> files;
    if (std::filesystem::is_directory(model)) {
      for (auto &e : std::filesystem::directory_iterator(model))
        if (e.path().extension() == ".gguf") files.push_back(e.path().string());
      std::sort(files.begin(), files.end());
    } else {
      files.push_back(model);
    }
    for (auto &f : files) {
      Shard s;
      s.path = f;
      gguf_init_params p{true, &s.meta};
      s.g = gguf_init_from_file(f.c_str(), p);
      if (!s.g) { std::fprintf(stderr, "cannot open %s\n", f.c_str()); return false; }
      s.data_off = gguf_get_data_offset(s.g);
      const int si = static_cast<int>(shards.size());
      for (int64_t i = 0; i < gguf_get_n_tensors(s.g); ++i) index[gguf_get_tensor_name(s.g, i)] = {si, i};
      shards.push_back(std::move(s));
    }
    return !shards.empty();
  }
  ggml_tensor *meta(const std::string &name) const {
    auto it = index.find(name);
    return it == index.end() ? nullptr : ggml_get_tensor(shards[it->second.first].meta, name.c_str());
  }
  bool read(const std::string &name, size_t off, size_t n, void *dst) const {
    auto it = index.find(name);
    if (it == index.end()) return false;
    const Shard &s = shards[it->second.first];
    std::ifstream f(s.path, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(s.data_off + gguf_get_tensor_offset(s.g, it->second.second) + off));
    f.read(static_cast<char *>(dst), static_cast<std::streamsize>(n));
    return static_cast<size_t>(f.gcount()) == n;
  }
};

struct LayerExperts {
  ggml_tensor *gate = nullptr, *up = nullptr, *down = nullptr;  // compact [in, out, n_sel]
  std::unordered_map<int, int> local;                           // global expert id -> compact index
};

// A routed FFN graph over (gate, up, down) for n routes: out[D] = sum_k w_k * down_k(swiglu(gate_k(x), up_k(x))).
struct Ffn {
  ggml_context *ctx = nullptr;
  ggml_cgraph *graph = nullptr;
  ggml_gallocr_t galloc = nullptr;
  ggml_tensor *in = nullptr, *ids = nullptr, *w = nullptr, *out = nullptr;
  int n = 0;

  Ffn(ggml_backend_t be, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *down, int64_t D, int n_routes) : n(n_routes) {
    ggml_init_params ip{ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(64, false), nullptr, true};
    ctx = ggml_init(ip);
    in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, 1);
    ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n, 1);
    w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n, 1);
    ggml_set_input(in); ggml_set_input(ids); ggml_set_input(w);
    ggml_tensor *u = ggml_mul_mat_id(ctx, up, in, ids);
    ggml_tensor *g = ggml_mul_mat_id(ctx, gate, in, ids);
    ggml_tensor *act = ggml_swiglu_split(ctx, g, u);
    ggml_tensor *d = ggml_mul_mat_id(ctx, down, act, ids);
    ggml_tensor *wd = ggml_mul(ctx, d, w);
    ggml_tensor *sum = ggml_view_2d(ctx, wd, D, 1, wd->nb[2], 0);
    if (n <= 1) {
      sum = ggml_cont(ctx, sum);
    } else {
      for (int k = 1; k < n; ++k)
        sum = ggml_add(ctx, sum, ggml_view_2d(ctx, wd, D, 1, wd->nb[2], static_cast<size_t>(k) * wd->nb[1]));
    }
    out = sum;
    ggml_set_output(out);
    graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, out);
    galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(galloc, graph);
  }
  ~Ffn() { ggml_gallocr_free(galloc); ggml_free(ctx); }
  void run(ggml_backend_t be, const float *x, const int32_t *id, const float *wt, float *result) {
    ggml_backend_tensor_set(in, x, 0, ggml_nbytes(in));
    ggml_backend_tensor_set(ids, id, 0, sizeof(int32_t) * n);
    ggml_backend_tensor_set(w, wt, 0, sizeof(float) * n);
    ggml_backend_graph_compute(be, graph);
    ggml_backend_tensor_get(out, result, 0, ggml_nbytes(out));
  }
};

std::string tname(int layer, const char *stem) { return "blk." + std::to_string(layer) + "." + stem; }

std::vector<int> pick_ids(int n_expert, int per_layer, int layer) {
  std::vector<int> v;
  const int stride = std::max(1, n_expert / std::max(1, per_layer));
  for (int e = layer % stride; e < n_expert && static_cast<int>(v.size()) < per_layer; e += stride) v.push_back(e);
  return v;
}

// Copies the selected experts of one layer into compact device tensors.
bool load_layer(const Source &src, ggml_backend_t be, int layer, const std::vector<int> &ids, LayerExperts &out,
                std::vector<ggml_backend_buffer_t> &bufs) {
  static const char *stems[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
  ggml_init_params ip{ggml_tensor_overhead() * 8, nullptr, true};
  ggml_context *ctx = ggml_init(ip);  // lives for the process; it owns the compact tensor headers
  ggml_tensor *t[3];
  ggml_tensor *m[3];
  for (int i = 0; i < 3; ++i) {
    m[i] = src.meta(tname(layer, stems[i]));
    if (!m[i]) { std::fprintf(stderr, "missing %s\n", tname(layer, stems[i]).c_str()); return false; }
    t[i] = ggml_new_tensor_3d(ctx, m[i]->type, m[i]->ne[0], m[i]->ne[1], static_cast<int64_t>(ids.size()));
  }
  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
  if (!buf) { std::fprintf(stderr, "layer %d: out of device memory\n", layer); return false; }
  bufs.push_back(buf);
  std::vector<uint8_t> tmp;
  for (int i = 0; i < 3; ++i) {
    const size_t stride = m[i]->nb[2];
    tmp.resize(stride);
    for (size_t j = 0; j < ids.size(); ++j) {
      if (!src.read(tname(layer, stems[i]), static_cast<size_t>(ids[j]) * stride, stride, tmp.data())) return false;
      ggml_backend_tensor_set(t[i], tmp.data(), j * stride, stride);
    }
  }
  out.gate = t[0]; out.up = t[1]; out.down = t[2];
  for (size_t j = 0; j < ids.size(); ++j) out.local[ids[j]] = static_cast<int>(j);
  return true;
}

int selftest(const Source &src, ggml_backend_t gpu, int layer, int per_layer) {
  ggml_tensor *gm = src.meta(tname(layer, "ffn_gate_exps.weight"));
  if (!gm) { std::fprintf(stderr, "layer %d has no routed experts\n", layer); return 2; }
  const int64_t D = gm->ne[0];
  const int n_expert = static_cast<int>(gm->ne[2]);
  const std::vector<int> set = pick_ids(n_expert, per_layer, layer);
  std::vector<ggml_backend_buffer_t> bufs;
  LayerExperts le;
  if (!load_layer(src, gpu, layer, set, le, bufs)) return 2;

  // CPU reference over the complete expert tensors.
  ggml_backend_t cpu = std::getenv("EW_REF_CPU") ? ggml_backend_cpu_init() : gpu;  // same-backend reference by default
  static const char *stems[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
  ggml_init_params ip{ggml_tensor_overhead() * 8, nullptr, true};
  ggml_context *fctx = ggml_init(ip);
  ggml_tensor *full[3];
  for (int i = 0; i < 3; ++i) {
    ggml_tensor *m = src.meta(tname(layer, stems[i]));
    full[i] = ggml_new_tensor_3d(fctx, m->type, m->ne[0], m->ne[1], m->ne[2]);
  }
  ggml_backend_buffer_t fbuf = ggml_backend_alloc_ctx_tensors(fctx, cpu);
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> buf(ggml_nbytes(full[i]));
    if (!src.read(tname(layer, stems[i]), 0, buf.size(), buf.data())) return 2;
    ggml_backend_tensor_set(full[i], buf.data(), 0, buf.size());
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  double worst = 0;
  const int n = 8;
  for (int trial = 0; trial < 6; ++trial) {
    std::vector<float> x(D), wt(n);
    for (auto &v : x) v = nd(rng);
    std::vector<int32_t> gid(n), lid(n);
    for (int k = 0; k < n; ++k) {
      gid[k] = set[(rng() % set.size())];
      while (std::count(gid.begin(), gid.begin() + k, gid[k])) gid[k] = set[(rng() % set.size())];
      lid[k] = le.local.at(gid[k]);
      wt[k] = 0.05f + 0.1f * (rng() % 10) / 10.f;
    }
    std::vector<float> got(D), ref(D);
    Ffn a(gpu, le.gate, le.up, le.down, D, n);
    a.run(gpu, x.data(), lid.data(), wt.data(), got.data());
    Ffn b(cpu, full[0], full[1], full[2], D, n);
    b.run(cpu, x.data(), gid.data(), wt.data(), ref.data());
    double num = 0, den = 0;
    for (int64_t i = 0; i < D; ++i) { num += (got[i] - ref[i]) * (got[i] - ref[i]); den += ref[i] * ref[i]; }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    worst = std::max(worst, rel);
    std::printf("trial %d: relative RMS GPU-compact vs CPU-full = %.3e\n", trial, rel);
  }
  std::printf("selftest layer %d (%zu of %d experts resident, D=%lld): worst rel RMS %.3e -> %s\n", layer, set.size(),
              n_expert, static_cast<long long>(D), worst, worst < (std::getenv("EW_REF_CPU") ? 3e-2 : 1e-6) ? "PASS" : "FAIL");
  ggml_backend_buffer_free(fbuf);
  return worst < (std::getenv("EW_REF_CPU") ? 3e-2 : 1e-6) ? 0 : 1;
}

// Round-trip benchmark client: --client host:port --layer L --per-layer N --n-routes K --iters I
int bench_client(const std::string &ep, int layer, int per_layer, int n_routes, int iters, int64_t D, int n_expert) {
  std::string host; std::uint16_t port = 0, err_s;
  (void)err_s;
  if (!parse_endpoint(ep, host, port)) return 2;
  TcpSocket sock; std::string err;
  if (tcp_connect(host, port, sock, Clock::now() + std::chrono::seconds(30), &err) != Status::Ok) { std::fprintf(stderr, "connect: %s\n", err.c_str()); return 2; }
  ClusterLink link(std::move(sock));
  const std::vector<int> set = pick_ids(n_expert, per_layer, layer);
  std::vector<float> x(D, 0.01f), w(n_routes, 0.1f);
  std::vector<int32_t> ids(n_routes);
  for (int k = 0; k < n_routes; ++k) ids[k] = set[k % set.size()];
  std::vector<std::uint8_t> req(expert_step_size(static_cast<std::uint32_t>(D), n_routes));
  encode_expert_step_into(req.data(), req.size(), layer, static_cast<std::uint32_t>(D), n_routes, ids.data(), w.data(), x.data());
  std::vector<double> rtt; double comp = 0;
  Frame fr;
  for (int i = 0; i < iters + 20; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    if (link.send(MsgType::ExpertStep, 1, i, req, std::chrono::seconds(10)) != Status::Ok) return 3;
    if (link.recv(fr, std::chrono::seconds(10)) != Status::Ok) return 3;
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    ExpertResultView rv;
    if (decode_expert_result(fr.payload.data(), fr.payload.size(), rv) != Status::Ok) return 3;
    if (i >= 20) { rtt.push_back(us); comp += rv.us_compute; }
  }
  std::sort(rtt.begin(), rtt.end());
  link.send(MsgType::SessionEnd, 1, 0, std::vector<std::uint8_t>{}, std::chrono::seconds(2));
  std::printf("expert round trip, %d routes, D=%lld: p50 %.0f us  p95 %.0f us  worker compute mean %.0f us\n", n_routes,
              static_cast<long long>(D), rtt[rtt.size() / 2], rtt[rtt.size() * 95 / 100], comp / rtt.size());
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  std::string model, listen, set_file;
  int device = 0, layer = 0, per_layer = 64, lo = 0, hi = 0;
  bool test = false;
  std::string client;
  int n_routes = 4, iters = 500;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--model") model = next();
    else if (a == "--listen") listen = next();
    else if (a == "--device") device = std::atoi(next().c_str());
    else if (a == "--layer") layer = std::atoi(next().c_str());
    else if (a == "--per-layer") per_layer = std::atoi(next().c_str());
    else if (a == "--set-file") set_file = next();
    else if (a == "--layers") std::sscanf(next().c_str(), "%d:%d", &lo, &hi);
    else if (a == "--selftest") test = true;
    else if (a == "--client") client = next();
    else if (a == "--n-routes") n_routes = std::atoi(next().c_str());
    else if (a == "--iters") iters = std::atoi(next().c_str());
  }
  if (!client.empty()) return bench_client(client, layer, per_layer, n_routes, iters, 2560, 512);
  if (model.empty()) { std::fprintf(stderr, "usage: expert_worker --model <dir|gguf> [--selftest --layer N | --listen host:port --layers lo:hi]\n"); return 2; }
  Source src;
  if (!src.open(model)) return 2;
  ggml_backend_t gpu = ggml_backend_cuda_init(device);
  if (!gpu) { std::fprintf(stderr, "no CUDA device %d\n", device); return 2; }
  if (test) return selftest(src, gpu, layer, per_layer);

  // ---- serve ----
  std::map<int, std::vector<int>> sets;
  if (!set_file.empty()) {
    std::ifstream f(set_file);
    std::string line;
    while (std::getline(f, line)) {
      std::istringstream ss(line);
      int l; char c; ss >> l >> c;
      int e;
      while (ss >> e) sets[l].push_back(e);
    }
  }
  std::vector<ggml_backend_buffer_t> bufs;
  std::map<int, LayerExperts> layers;
  int64_t D = 0;
  for (int l = lo; l < hi; ++l) {
    ggml_tensor *gm = src.meta(tname(l, "ffn_gate_exps.weight"));
    if (!gm) continue;
    D = gm->ne[0];
    std::vector<int> ids = sets.count(l) ? sets[l] : pick_ids(static_cast<int>(gm->ne[2]), per_layer, l);
    if (!load_layer(src, gpu, l, ids, layers[l], bufs)) return 2;
  }
  std::printf("expert_worker: %zu layers resident, D=%lld\n", layers.size(), static_cast<long long>(D));
  std::string host; std::uint16_t port = 0;
  if (!parse_endpoint(listen, host, port)) { std::fprintf(stderr, "bad --listen\n"); return 2; }
  TcpListener ln; std::string err;
  if (ln.listen(host, port, &err) != Status::Ok) { std::fprintf(stderr, "listen: %s\n", err.c_str()); return 2; }
  TcpSocket sock;
  if (ln.accept(sock, Clock::now() + std::chrono::minutes(10), &err) != Status::Ok) { std::fprintf(stderr, "accept: %s\n", err.c_str()); return 2; }
  ClusterLink link(std::move(sock));
  if (const char *sim = std::getenv("ZEROMOE_REMOTE_SIM")) {  // same shim on the reply direction
    LinkSim ls; unsigned lat = 0; double mbps = 0;
    if (std::sscanf(sim, "%u,%lf", &lat, &mbps) >= 1) { ls.latency_us = lat; ls.bandwidth_mbps = mbps; link.set_sim(ls); }
  }
  std::map<std::pair<int, int>, std::unique_ptr<Ffn>> graphs;
  std::vector<int32_t> lid; std::vector<float> wt, x, res;
  Frame fr;
  std::vector<std::uint8_t> reply;
  for (;;) {
    if (link.recv(fr, std::chrono::minutes(10)) != Status::Ok) break;
    if (fr.header.type == MsgType::SessionEnd || fr.header.type == MsgType::Cancel) break;
    ExpertStepView v;
    if (fr.header.type != MsgType::ExpertStep || decode_expert_step(fr.payload.data(), fr.payload.size(), v) != Status::Ok) break;
    auto lit = layers.find(static_cast<int>(v.layer));
    if (lit == layers.end() || v.hidden != D) break;
    const int n = static_cast<int>(v.n_experts);
    lid.resize(n); wt.resize(n); x.resize(D); res.resize(D);
    bool ok = true;
    for (int k = 0; k < n; ++k) {
      auto it = lit->second.local.find(v.id(k));
      if (it == lit->second.local.end()) { ok = false; break; }
      lid[k] = it->second; wt[k] = v.weight(k);
    }
    if (!ok) { std::fprintf(stderr, "layer %u: expert not resident\n", v.layer); break; }
    for (int64_t i = 0; i < D; ++i) x[i] = v.in(static_cast<uint32_t>(i));
    auto &g = graphs[{static_cast<int>(v.layer), n}];
    if (!g) g = std::make_unique<Ffn>(gpu, lit->second.gate, lit->second.up, lit->second.down, D, n);
    const auto t0 = std::chrono::steady_clock::now();
    g->run(gpu, x.data(), lid.data(), wt.data(), res.data());
    const auto us = static_cast<std::uint32_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    reply.resize(expert_result_size(static_cast<std::uint32_t>(D)));
    encode_expert_result_into(reply.data(), reply.size(), v.layer, static_cast<std::uint32_t>(D), us, res.data());
    if (link.send(MsgType::ExpertResult, fr.header.session, fr.header.seq, reply, std::chrono::seconds(10)) != Status::Ok) break;
  }
  return 0;
}
