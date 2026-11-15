// The per-token data plane allocates nothing after warm-up (docs/design/cluster-pipeline.md, DoD rule).
// A global operator new counts every heap allocation in the process; the steady-state window must see 0.
// Built without sanitizers (they interpose operator new).
#include "async_link.hpp"
#include "async_worker.hpp"
#include "cluster_link.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <thread>

#pragma GCC diagnostic ignored "-Wmismatched-new-delete"  // the replacement new/delete pair below is malloc/free
static std::atomic<long> g_allocs{0};
static std::atomic<bool> g_count{false};

void *operator new(std::size_t n) {
  if (g_count.load(std::memory_order_relaxed)) g_allocs.fetch_add(1, std::memory_order_relaxed);
  if (void *p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void *operator new[](std::size_t n) { return operator new(n); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

using namespace zeromoe::net;
using namespace std::chrono_literals;

// Test loops run on either I/O backend: epoll readiness (default) or io_uring completions (g_uring).
static bool g_uring = false;
struct TestProactor : Proactor {
  TestProactor() {
    if (!g_uring) return;
    std::string err;
    if (!enable_uring({}, &err)) { std::fprintf(stderr, "io_uring unavailable: %s\n", err.c_str()); std::exit(77); }
  }
};

// ---- coroutine data plane: both ends on one Proactor ----------------------------------------------------------
namespace {
Task<void> co_server(Proactor &p, AsyncLink &link, int n) {
  Frame f;
  std::uint8_t out[512];
  for (int i = 0; i < n; ++i) {
    if (co_await link.recv(f, Clock::now() + 5s) != Status::Ok) co_return;
    StepRef s;
    if (decode_step_ref(f.payload.data(), f.payload.size(), s) != Status::Ok) co_return;
    const std::int32_t id = s.token(0) + static_cast<std::int32_t>(s.pos_base);
    const float lg[4] = {1, 2, 3, 4};
    const std::int32_t ids[4] = {id, id + 1, id + 2, id + 3};
    const std::size_t m = encode_result_into(out, sizeof(out), ResultMode::TopK, 1, 4, ids, lg, 1, 2, 3);
    if (co_await link.send(MsgType::Result, f.header.session, f.header.seq, 0, out, m, nullptr, 0, Clock::now() + 5s) != Status::Ok) co_return;
  }
  (void)p;
}
Task<int> co_client(Proactor &p, AsyncLink &link, int warm, int iters, long *counted) {
  (void)p;
  std::vector<std::uint8_t> boundary(16384, 3);
  Frame f;
  std::uint8_t prefix[256];
  const std::uint8_t carry[16] = {};
  int bad = 0;
  for (int i = 0; i < warm + iters; ++i) {
    if (i == warm) { g_allocs = 0; g_count = true; }
    const std::int32_t tok = 1000 + i;
    const std::size_t pn = encode_step_prefix_into(prefix, sizeof(prefix), static_cast<std::uint32_t>(i), &tok, 1, boundary.size(), carry, sizeof(carry));
    Status st = co_await link.send(MsgType::DecodeStep, 1, static_cast<std::uint64_t>(i) + 1, 0, prefix, pn, boundary.data(), boundary.size(), Clock::now() + 5s);
    if (st == Status::Ok) st = co_await link.recv(f, Clock::now() + 5s);
    ResultRef r;
    if (st != Status::Ok || decode_result_ref(f.payload.data(), f.payload.size(), r) != Status::Ok || r.id(0) != tok + i) { ++bad; break; }
  }
  g_count = false;
  *counted = g_allocs.load();
  co_return bad;
}
}  // namespace

// ---- full stack: blocking MasterSession + AsyncWorkerSession (net thread + engine thread) with an in-place handler ----
namespace {
struct InPlaceHandler final : WorkerHandler {
  bool begin_session(const SessionParams &, std::string &) override { return true; }
  StepOutcome step(MsgType, const StepView &, const std::atomic<bool> &, ResultPayload &, std::string &) override {
    return StepOutcome::Failed;   // never used: step_in_place is overridden
  }
  StepOutcome step_in_place(MsgType, const StepRef &s, const std::atomic<bool> &, ResultBuf &out, std::string &) override {
    out.mode = ResultMode::TopK; out.n_tokens = 1; out.k = 4;
    const std::int32_t id = s.token(0) + static_cast<std::int32_t>(s.pos_base);
    for (int i = 0; i < 4; ++i) { out.ids[i] = id + i; out.logits[i] = static_cast<float>(i); }
    out.carry_bytes = 16;
    for (int i = 0; i < 16; ++i) out.carry[i] = static_cast<std::uint8_t>(s.boundary_bytes ? s.boundary[0] : i);
    out.us_compute = 5;
    return StepOutcome::Ok;
  }
  bool rollback(std::uint32_t, std::string &) override { return true; }
  void end_session() override {}
};
}  // namespace

static int run_session_phase(bool pipelined) {
  TcpListener l; std::string err;
  TcpSocket a, b;
  if (l.listen("127.0.0.1", 0, &err) != Status::Ok ||
      tcp_connect("127.0.0.1", l.bound_port(), a, deadline_after(2s), &err) != Status::Ok ||
      l.accept(b, deadline_after(2s), &err) != Status::Ok) { std::fprintf(stderr, "setup failed\n"); return 2; }
  a.tune({}); b.tune({});
  ClusterLink mlink(std::move(a));
  TestProactor p;
  AsyncLink wlink(p, std::move(b));
  InPlaceHandler h;
  AsyncWorkerOptions ao; ao.slot_bytes = 1u << 16;
  AsyncWorkerSession w(wlink, h, ao);
  Status wst = Status::Protocol;
  std::thread net([&] { wst = p.run_until_complete(w.run()); });
  std::thread engine([&] { w.engine_loop(); });

  PhaseRing mring(1 << 15), nring(1 << 15), ering(1 << 15);   // tracing is on during the allocation count
  w.set_trace(&nring, &ering);
  MasterSession m(mlink, 1, 5s);
  m.set_trace(&mring);
  SessionParams sp; sp.max_tokens = 100;
  std::string why;
  if (m.begin(sp, why) != Status::Ok) { std::fprintf(stderr, "begin failed: %s\n", why.c_str()); return 1; }
  constexpr int kWarm = 300, kIters = 5000;
  std::vector<std::uint8_t> boundary(16384, 3);
  const std::uint8_t carry[16] = {};
  ResultPayload r;
  r.ids.reserve(8); r.logits.reserve(8); r.carry.reserve(32);
  int bad = 0;
  for (int i = 0; i < kWarm + kIters && !bad; ++i) {
    if (i == kWarm) { g_allocs = 0; g_count = true; }
    const std::int32_t tok = 1000 + i;
    if (pipelined) {
      // keep two steps in flight
      if (m.submit(false, &tok, 1, boundary.data(), boundary.size(), carry, sizeof(carry)) != Status::Ok) bad = 1;
      if (m.outstanding() >= 2 && m.collect(r) != Status::Ok) bad = 2;
    } else {
      if (m.step(false, &tok, 1, boundary.data(), boundary.size(), carry, sizeof(carry), r) != Status::Ok) bad = 3;
      else if (r.ids.size() != 4 || r.ids[0] != tok + i || r.carry.size() != 16) bad = 4;
    }
  }
  while (m.outstanding() && !bad) if (m.collect(r) != Status::Ok) bad = 5;
  g_count = false;
  const long counted = g_allocs.load();
  (void)m.end();
  engine.join();
  if (mring.recorded() < static_cast<std::uint64_t>(kIters) * 3 || ering.recorded() < static_cast<std::uint64_t>(kIters) * 2) { std::fprintf(stderr, "FAIL: tracing recorded too little\n"); return 1; }
  net.join();
  std::printf("full stack (%s master): allocations over %d steps (master, net thread, engine thread): %ld\n",
              pipelined ? "pipelined" : "blocking", kIters, counted);
  if (bad || wst != Status::Ok || counted != 0) { std::fprintf(stderr, "FAIL (session phase, bad=%d wst=%s)\n", bad, status_name(wst)); return 1; }
  return 0;
}

static int run_coroutine_phase() {
  TestProactor p;
  TcpListener l;
  std::string err;
  TcpSocket a, b;
  if (l.listen("127.0.0.1", 0, &err) != Status::Ok ||
      tcp_connect("127.0.0.1", l.bound_port(), a, deadline_after(2s), &err) != Status::Ok ||
      l.accept(b, deadline_after(2s), &err) != Status::Ok) {
    std::fprintf(stderr, "setup failed: %s\n", err.c_str());
    return 2;
  }
  a.tune({}); b.tune({});
  AsyncLink client(p, std::move(a)), server(p, std::move(b));
  constexpr int kWarm = 200, kIters = 5000;
  p.spawn(co_server(p, server, kWarm + kIters));
  long counted = -1;
  const int bad = p.run_until_complete(co_client(p, client, kWarm, kIters, &counted));
  std::printf("coroutine data plane: allocations over %d steps (client, server, proactor): %ld, loop iterations %llu\n",
              kIters, counted, static_cast<unsigned long long>(p.iterations()));
  if (bad || counted != 0) { std::fprintf(stderr, "FAIL (coroutine phase)\n"); return 1; }
  return 0;
}

int main() {
  TcpListener l;
  std::string err;
  TcpSocket a, b;
  if (l.listen("127.0.0.1", 0, &err) != Status::Ok ||
      tcp_connect("127.0.0.1", l.bound_port(), a, deadline_after(2s), &err) != Status::Ok ||
      l.accept(b, deadline_after(2s), &err) != Status::Ok) {
    std::fprintf(stderr, "setup failed: %s\n", err.c_str());
    return 2;
  }
  a.tune({}); b.tune({});
  ClusterLink master(std::move(a)), worker(std::move(b));

  constexpr int kWarm = 200, kIters = 5000;
  constexpr std::size_t kBoundary = 16384;
  std::atomic<int> failures{0};

  std::thread w([&] {  // worker: step in, result out, buffers reused
    Frame f;
    std::uint8_t out[512];
    for (int i = 0; i < kWarm + kIters; ++i) {
      if (worker.recv(f, 5s) != Status::Ok) { ++failures; return; }
      StepRef s;
      if (decode_step_ref(f.payload.data(), f.payload.size(), s) != Status::Ok) { ++failures; return; }
      const std::int32_t id = s.token(0) + static_cast<std::int32_t>(s.pos_base);
      const float lg[4] = {1, 2, 3, 4};
      const std::int32_t ids[4] = {id, id + 1, id + 2, id + 3};
      const std::size_t n = encode_result_into(out, sizeof(out), ResultMode::TopK, 1, 4, ids, lg, 1, 2, 3);
      if (worker.send(MsgType::Result, f.header.session, f.header.seq, 0, out, n, nullptr, 0, 5s) != Status::Ok) { ++failures; return; }
    }
  });

  std::vector<std::uint8_t> boundary(kBoundary, 3);
  Frame f;
  std::uint8_t prefix[256];
  const std::uint8_t carry[16] = {};
  for (int i = 0; i < kWarm + kIters; ++i) {
    if (i == kWarm) g_count = true;
    const std::int32_t tok = 1000 + i;
    const std::size_t pn = encode_step_prefix_into(prefix, sizeof(prefix), static_cast<std::uint32_t>(i), &tok, 1, kBoundary, carry, sizeof(carry));
    if (master.send(MsgType::DecodeStep, 1, static_cast<std::uint64_t>(i) + 1, 0, prefix, pn, boundary.data(), boundary.size(), 5s) != Status::Ok ||
        master.recv(f, 5s) != Status::Ok) { ++failures; break; }
    ResultRef r;
    if (decode_result_ref(f.payload.data(), f.payload.size(), r) != Status::Ok || r.id(0) != tok + i || r.k != 4) { ++failures; break; }
  }
  g_count = false;
  w.join();
  const long allocs = g_allocs.load();
  std::printf("steady-state allocations over %d steps (both sides): %ld\n", kIters, allocs);
  if (failures.load() || allocs != 0) { std::fprintf(stderr, "FAIL\n"); return 1; }
  for (const bool uring : {false, true}) {
    g_uring = uring;
    std::printf("-- backend: %s\n", uring ? "io_uring" : "epoll");
    if (const int rc = run_coroutine_phase()) return rc;
    if (const int rc = run_session_phase(false)) return rc;
    if (const int rc = run_session_phase(true)) return rc;
  }
  std::puts("cluster_alloc_test: all passed");
  return 0;
}
