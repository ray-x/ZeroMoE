// The per-token data plane allocates nothing after warm-up (docs/design/cluster-pipeline.md, DoD rule).
// A global operator new counts every heap allocation in the process; the steady-state window must see 0.
// Built without sanitizers (they interpose operator new).
#include "async_link.hpp"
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

static int run_coroutine_phase() {
  Proactor p;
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
  if (const int rc = run_coroutine_phase()) return rc;
  std::puts("cluster_alloc_test: all passed");
  return 0;
}
