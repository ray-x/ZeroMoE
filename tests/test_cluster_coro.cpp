// Coroutine layer: Task, FramePool, Proactor (timers, readiness, rings, cross-thread), AsyncLink and its wire
// compatibility with the blocking ClusterLink (docs/design/cluster-pipeline.md, 5a). Host-only.
#include "async_link.hpp"

#include <atomic>
#include <random>
#include <sys/socket.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <memory>
#include <numeric>
#include <thread>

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

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)
#define CHECK_ST(a, b) do { Status _a = (a); if (_a != (b)) { std::fprintf(stderr, "FAIL line %d: %s is '%s', want '%s'\n", __LINE__, #a, status_name(_a), status_name(b)); ++failures; } } while (0)

namespace {

// ---- Task / FramePool ---------------------------------------------------------------------------------

Task<int> leaf(int v) { co_return v * 2; }
Task<int> mid(int v) {
  int a = co_await leaf(v);
  int b = co_await leaf(a);
  co_return a + b;
}
Task<void> sum_many(int n, long *out) {
  long s = 0;
  for (int i = 0; i < n; ++i) s += co_await mid(i);
  *out = s;
}

void test_task_basics() {
  TestProactor p;
  CHECK(p.run_until_complete(mid(3)) == 18);       // a=6, b=12
  long total = 0;
  p.run_until_complete(sum_many(1000, &total));
  long want = 0;
  for (int i = 0; i < 1000; ++i) want += i * 2 + i * 4;
  CHECK(total == want);
  // a Task that is never started is destroyed cleanly
  { Task<int> t = mid(1); (void)t; }
  // frames are recycled: a second round allocates no new blocks (checked precisely in the alloc test)
  p.run_until_complete(sum_many(100, &total));
}

// ---- timers --------------------------------------------------------------------------------------------

Task<void> sleeper(Proactor &p, int id, Millis d, std::vector<int> *order) {
  co_await p.sleep_for(d);
  order->push_back(id);
}
Task<void> timers_scenario(Proactor &p, std::vector<int> *order, double *elapsed_ms) {
  const auto t0 = Clock::now();
  p.spawn(sleeper(p, 3, 90ms, order));
  p.spawn(sleeper(p, 1, 20ms, order));
  p.spawn(sleeper(p, 2, 55ms, order));
  co_await p.sleep_for(140ms);
  *elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  co_await p.sleep_until(Clock::now() - 1s);   // a deadline in the past returns without suspending
}
void test_timers() {
  TestProactor p;
  std::vector<int> order;
  double ms = 0;
  p.run_until_complete(timers_scenario(p, &order, &ms));
  CHECK((order == std::vector<int>{1, 2, 3}));
  CHECK(ms >= 135 && ms < 2000);
}

// ---- readiness and deadlines ---------------------------------------------------------------------------

struct Pair { TcpSocket a, b; };
bool make_pair(Pair &pr) {
  TcpListener l; std::string err;
  if (l.listen("127.0.0.1", 0, &err) != Status::Ok) return false;
  if (tcp_connect("127.0.0.1", l.bound_port(), pr.a, deadline_after(2s), &err) != Status::Ok) return false;
  if (l.accept(pr.b, deadline_after(2s), &err) != Status::Ok) return false;
  pr.a.tune({}); pr.b.tune({});
  return true;
}

Task<void> readiness_scenario(Proactor &p, Pair &pr) {
  // nothing to read: the deadline fires
  auto t0 = Clock::now();
  CHECK_ST(co_await p.wait_readable(pr.b.fd(), Clock::now() + 80ms), Status::Timeout);
  CHECK(Clock::now() - t0 >= 70ms && Clock::now() - t0 < 2s);
  // a socket is writable immediately
  CHECK_ST(co_await p.wait_writable(pr.a.fd(), Clock::now() + 1s), Status::Ok);
  // data arriving before the deadline completes the wait; the stale timer must not fire later
  const char byte = 'x';
  CHECK_ST(pr.a.send_all(&byte, 1, deadline_after(1s)), Status::Ok);
  CHECK_ST(co_await p.wait_readable(pr.b.fd(), Clock::now() + 5s), Status::Ok);
  char c = 0;
  CHECK_ST(pr.b.recv_all(&c, 1, deadline_after(1s)), Status::Ok);
  CHECK(c == 'x');
  // the same fd can be awaited for reading and writing by two coroutines at once
  struct Local { static Task<void> reader(Proactor &p, int fd, Status *out) { *out = co_await p.wait_readable(fd, Clock::now() + 5s); } };
  Status rd = Status::Protocol;
  p.spawn(Local::reader(p, pr.b.fd(), &rd));
  CHECK_ST(co_await p.wait_writable(pr.b.fd(), Clock::now() + 1s), Status::Ok);
  CHECK_ST(pr.a.send_all(&byte, 1, deadline_after(1s)), Status::Ok);
  co_await p.sleep_for(50ms);
  CHECK_ST(rd, Status::Ok);
  // two readers on one fd: the second is refused instead of corrupting state
  Status r1 = Status::Protocol, r2 = Status::Ok;
  p.spawn(Local::reader(p, pr.a.fd(), &r1));
  p.spawn(Local::reader(p, pr.a.fd(), &r2));
  co_await p.sleep_for(10ms);                 // the refusal is delivered from the ready queue
  CHECK_ST(r2, Status::Protocol);
  CHECK_ST(pr.b.send_all(&byte, 1, deadline_after(1s)), Status::Ok);
  co_await p.sleep_for(50ms);
  CHECK_ST(r1, Status::Ok);
  // a stale timer outliving its wait is harmless: sleep past the 5 s? (kept short: just run a few loop turns)
  co_await p.sleep_for(20ms);
}
void test_readiness() {
  TestProactor p; Pair pr; CHECK(make_pair(pr));
  p.run_until_complete(readiness_scenario(p, pr));
  p.forget(pr.a.fd()); p.forget(pr.b.fd());
}

// Many concurrent waits with random deadlines. Half are satisfied early (their timers must be removed from the heap),
// half time out in deadline order; none may fire twice or be lost.
struct StressSlot { int fds[2]; Clock::time_point deadline; bool feed; Status st = Status::Protocol; Clock::time_point finished{}; };
Task<void> stress_waiter(Proactor &p, StressSlot *s) {
  s->st = co_await p.wait_readable(s->fds[0], s->deadline);
  s->finished = Clock::now();
}
Task<void> stress_scenario(Proactor &p, std::vector<StressSlot> *slots) {
  for (auto &s : *slots) p.spawn(stress_waiter(p, &s));
  co_await p.sleep_for(30ms);
  for (auto &s : *slots)
    if (s.feed) { const char b = 1; (void)!::write(s.fds[1], &b, 1); }
  co_await p.sleep_for(700ms);
}
void test_timer_heap_stress() {
  TestProactor p;
  std::mt19937 rng(7);
  constexpr int kN = 600;
  std::vector<StressSlot> slots(kN);
  const auto base = Clock::now();
  for (auto &s : slots) {
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, s.fds) == 0);
    s.deadline = base + 100ms + std::chrono::milliseconds(rng() % 400);
    s.feed = rng() % 2;
  }
  p.run_until_complete(stress_scenario(p, &slots));
  int ok = 0, timed_out = 0, bad = 0, order_bad = 0;
  Clock::time_point last{};
  std::vector<const StressSlot *> by_finish;
  for (auto &s : slots) {
    if (s.feed) (s.st == Status::Ok ? ok : bad)++;
    else (s.st == Status::Timeout ? timed_out : bad)++;
    if (!s.feed) by_finish.push_back(&s);
  }
  std::sort(by_finish.begin(), by_finish.end(), [](auto *a, auto *b) { return a->finished < b->finished; });
  for (auto *s : by_finish) { if (s->deadline < last) ++order_bad; last = std::max(last, s->deadline); }
  CHECK(bad == 0 && ok > 0 && timed_out > 0);
  CHECK(order_bad < 8);   // timeouts fire in deadline order, up to ties inside one timer tick
  for (auto &s : slots) { p.forget(s.fds[0]); ::close(s.fds[0]); ::close(s.fds[1]); }
}

// ---- AsyncLink <-> blocking ClusterLink (wire compatibility) --------------------------------------------

constexpr std::size_t kSizes[] = {0, 1, 100, 16384, 1u << 20, 5u << 20};

Task<void> async_echo_server(Proactor &p, TcpListener &l, int *frames) {
  TcpSocket s;
  CHECK_ST(co_await async_accept(p, l, s, Clock::now() + 5s), Status::Ok);
  s.tune({});
  AsyncLink link(p, std::move(s));
  Frame f;
  for (;;) {
    const Status st = co_await link.recv(f, Clock::now() + 10s);
    if (st != Status::Ok) { CHECK_ST(st, Status::Closed); co_return; }
    if (f.header.type == MsgType::SessionEnd) co_return;
    ++*frames;
    CHECK_ST(co_await link.send(MsgType::Pong, f.header.session, f.header.seq, 7, f.payload.data(), f.payload.size(),
                                nullptr, 0, Clock::now() + 10s), Status::Ok);
  }
}

void test_sync_client_async_server() {
  TestProactor p;
  TcpListener l; std::string err;
  CHECK(l.listen("127.0.0.1", 0, &err) == Status::Ok);
  std::atomic<bool> good{true};
  std::thread client([&] {
    TcpSocket s;
    if (tcp_connect("127.0.0.1", l.bound_port(), s, deadline_after(3s), nullptr) != Status::Ok) { good = false; return; }
    s.tune({});
    ClusterLink link(std::move(s));
    Frame f;
    std::uint64_t seq = 0;
    for (std::size_t n : kSizes) {
      std::vector<std::uint8_t> data(n);
      std::iota(data.begin(), data.end(), std::uint8_t(5));
      if (link.send(MsgType::Ping, 9, ++seq, 0, data.data(), data.size(), nullptr, 0, 10s) != Status::Ok ||
          link.recv(f, 10s) != Status::Ok || f.header.type != MsgType::Pong || f.header.seq != seq ||
          f.header.session != 9 || f.header.flags != 7 || f.payload != data) good = false;
    }
    std::vector<std::uint8_t> none;
    (void)link.send(MsgType::SessionEnd, 9, ++seq, none, 2s);
  });
  int frames = 0;
  p.run_until_complete(async_echo_server(p, l, &frames));
  client.join();
  CHECK(good.load());
  CHECK(frames == static_cast<int>(sizeof(kSizes) / sizeof(kSizes[0])));
}

Task<void> async_client(Proactor &p, std::uint16_t port, bool *good) {
  TcpSocket s;
  CHECK_ST(co_await async_connect(p, "127.0.0.1", port, s, Clock::now() + 3s), Status::Ok);
  s.tune({});
  AsyncLink link(p, std::move(s));
  Frame f;
  std::uint64_t seq = 0;
  for (std::size_t n : kSizes) {
    std::vector<std::uint8_t> data(n);
    std::iota(data.begin(), data.end(), std::uint8_t(11));
    // prefix + tensor as two buffers, the way the engine sends a step
    const std::size_t cut = n / 3;
    Status st = co_await link.send(MsgType::Ping, 4, ++seq, 0, data.data(), cut, data.data() + cut, n - cut,
                                   Clock::now() + 10s);
    if (st == Status::Ok) st = co_await link.recv(f, Clock::now() + 10s);
    if (st != Status::Ok || f.header.type != MsgType::Pong || f.header.seq != seq || f.payload != data) *good = false;
  }
  std::vector<std::uint8_t> none;
  (void)co_await link.send(MsgType::SessionEnd, 4, ++seq, none, Clock::now() + 2s);
}

void test_async_client_sync_server() {
  TestProactor p;
  TcpListener l; std::string err;
  CHECK(l.listen("127.0.0.1", 0, &err) == Status::Ok);
  std::thread server([&] {
    TcpSocket s;
    if (l.accept(s, deadline_after(5s), nullptr) != Status::Ok) return;
    s.tune({});
    ClusterLink link(std::move(s));
    Frame f;
    for (;;) {
      if (link.recv(f, 10s) != Status::Ok || f.header.type == MsgType::SessionEnd) return;
      (void)link.send(MsgType::Pong, f.header.session, f.header.seq, f.payload, 10s);
    }
  });
  bool good = true;
  p.run_until_complete(async_client(p, l.bound_port(), &good));
  server.join();
  CHECK(good);
}

// ---- both ends async in one loop ----------------------------------------------------------------------

Task<void> ping_server(Proactor &p, TcpListener &l) {
  TcpSocket s;
  if (co_await async_accept(p, l, s, Clock::now() + 5s) != Status::Ok) co_return;
  AsyncLink link(p, std::move(s));
  Frame f;
  while (co_await link.recv(f, Clock::now() + 10s) == Status::Ok)
    if (co_await link.send(MsgType::Pong, f.header.session, f.header.seq, f.payload, Clock::now() + 10s) != Status::Ok) co_return;
}
Task<void> ping_client(Proactor &p, std::uint16_t port, int n, int *done) {
  TcpSocket s;
  CHECK_ST(co_await async_connect(p, "127.0.0.1", port, s, Clock::now() + 3s), Status::Ok);
  AsyncLink link(p, std::move(s));
  Frame f;
  std::vector<std::uint8_t> payload(16384, 3);
  for (int i = 0; i < n; ++i) {
    CHECK_ST(co_await link.send(MsgType::Ping, 1, static_cast<std::uint64_t>(i), payload, Clock::now() + 5s), Status::Ok);
    CHECK_ST(co_await link.recv(f, Clock::now() + 5s), Status::Ok);
    CHECK(f.header.seq == static_cast<std::uint64_t>(i));
    ++*done;
  }
  link.close();                       // the server sees EOF and finishes
  co_await p.sleep_for(20ms);
}
void test_both_async() {
  TestProactor p;
  TcpListener l; std::string err;
  CHECK(l.listen("127.0.0.1", 0, &err) == Status::Ok);
  p.spawn(ping_server(p, l));
  int done = 0;
  p.run_until_complete(ping_client(p, l.bound_port(), 3000, &done));
  CHECK(done == 3000);
}

// ---- bad input and failure --------------------------------------------------------------------------------

Task<void> bad_frames_scenario(Proactor &p) {
  { // bad magic
    Pair pr; CHECK(make_pair(pr));
    AsyncLink rx(p, std::move(pr.b));
    std::uint8_t junk[kHeaderSize] = {};
    CHECK_ST(pr.a.send_all(junk, sizeof(junk), deadline_after(1s)), Status::Ok);
    Frame f;
    CHECK_ST(co_await rx.recv(f, Clock::now() + 2s), Status::BadMagic);
  }
  { // absurd length is rejected before any allocation
    Pair pr; CHECK(make_pair(pr));
    AsyncLink rx(p, std::move(pr.b));
    Header h; h.type = MsgType::DecodeStep; h.payload_len = 1ull << 40;
    std::uint8_t hdr[kHeaderSize]; encode_header(h, hdr);
    CHECK_ST(pr.a.send_all(hdr, sizeof(hdr), deadline_after(1s)), Status::Ok);
    Frame f;
    CHECK_ST(co_await rx.recv(f, Clock::now() + 2s), Status::TooLarge);
    CHECK(f.payload.capacity() < (1u << 20));
  }
  { // truncated, then EOF
    Pair pr; CHECK(make_pair(pr));
    AsyncLink rx(p, std::move(pr.b));
    Header h; h.type = MsgType::DecodeStep; h.payload_len = 1000;
    std::uint8_t hdr[kHeaderSize]; encode_header(h, hdr);
    std::uint8_t part[100] = {};
    CHECK_ST(pr.a.send_all2(hdr, sizeof(hdr), part, sizeof(part), deadline_after(1s)), Status::Ok);
    pr.a.close();
    Frame f;
    CHECK_ST(co_await rx.recv(f, Clock::now() + 2s), Status::Closed);
  }
  { // silence: deadline
    Pair pr; CHECK(make_pair(pr));
    AsyncLink rx(p, std::move(pr.b));
    Frame f;
    CHECK_ST(co_await rx.recv(f, Clock::now() + 100ms), Status::Timeout);
  }
  { // shutdown from another thread unblocks a pending receive
    Pair pr; CHECK(make_pair(pr));
    AsyncLink rx(p, std::move(pr.b));
    std::thread t([&] { std::this_thread::sleep_for(100ms); rx.shutdown(); });
    Frame f;
    const auto t0 = Clock::now();
    CHECK_ST(co_await rx.recv(f, Clock::now() + 10s), Status::Closed);
    CHECK(Clock::now() - t0 < 3s);
    t.join();
  }
  { // two receivers on one link are refused
    Pair pr; CHECK(make_pair(pr));
    AsyncLink rx(p, std::move(pr.b));
    struct L { static Task<void> rcv(AsyncLink &l, Status *out) { Frame f; *out = co_await l.recv(f, Clock::now() + 200ms); } };
    Status s1 = Status::Ok, s2 = Status::Ok;
    p.spawn(L::rcv(rx, &s1));
    p.spawn(L::rcv(rx, &s2));
    CHECK_ST(s2, Status::Protocol);         // refused synchronously: the guard is a flag, not a queue
    co_await p.sleep_for(300ms);
    CHECK_ST(s1, Status::Timeout);
  }
}
void test_bad_frames() { TestProactor p; p.run_until_complete(bad_frames_scenario(p)); }

Task<void> connect_scenario(Proactor &p) {
  std::string err;
  TcpListener l;
  CHECK_ST(l.listen("127.0.0.1", 0, &err), Status::Ok);
  const std::uint16_t dead = l.bound_port();
  l.close();
  TcpSocket s;
  const auto t0 = Clock::now();
  CHECK_ST(co_await async_connect(p, "127.0.0.1", dead, s, Clock::now() + 300ms, &err), Status::Timeout);
  CHECK(Clock::now() - t0 >= 250ms && Clock::now() - t0 < 3s);
  CHECK_ST(co_await async_connect(p, "not-an-ip", 1, s, Clock::now() + 1s, &err), Status::Io);
  TcpListener quiet;
  CHECK_ST(quiet.listen("127.0.0.1", 0, &err), Status::Ok);
  TcpSocket none;
  CHECK_ST(co_await async_accept(p, quiet, none, Clock::now() + 100ms, &err), Status::Timeout);
}
void test_connect_accept() {
  TestProactor p;
  p.run_until_complete(connect_scenario(p));
  { // the worker starts listening late: connect keeps retrying and succeeds
    TestProactor q;
    TcpListener l; std::string err;
    CHECK(l.listen("127.0.0.1", 0, &err) == Status::Ok);
    const std::uint16_t port = l.bound_port();
    l.close();
    TcpListener late;
    std::thread th([&] {
      std::this_thread::sleep_for(200ms);
      std::string e2;
      if (late.listen("127.0.0.1", port, &e2) != Status::Ok) return;
      TcpSocket c; (void)late.accept(c, deadline_after(3s), nullptr);
    });
    struct L { static Task<void> go(Proactor &q, std::uint16_t port, Status *st) { TcpSocket s; *st = co_await async_connect(q, "127.0.0.1", port, s, Clock::now() + 3s); } };
    Status st = Status::Protocol;
    q.run_until_complete(L::go(q, port, &st));
    th.join();
    CHECK_ST(st, Status::Ok);
  }
}

// ---- io_uring specifics (only on the io_uring backend) -----------------------------------------------------------------

Task<void> uring_timeout_scenario(Proactor &p) {
  Pair pr; CHECK(make_pair(pr));
  AsyncLink rx(p, std::move(pr.b));
  CHECK(p.uring_enabled());
  { // a deadline cancels the pending recv and resumes only after the kernel returned the buffer
    Frame f;
    const auto t0 = p.now();
    CHECK_ST(co_await rx.recv(f, p.now() + 80ms), Status::Timeout);
    const auto ms = std::chrono::duration<double, std::milli>(p.now() - t0).count();
    CHECK(ms >= 75 && ms < 2000);
    CHECK(p.uring_inflight() == 0);          // the cancelled op is fully accounted for
  }
  { // bytes that arrive AFTER the timeout must not be written into the dead request's buffer: the next read sees them intact
    Pair q; CHECK(make_pair(q));
    AsyncLink r2(p, std::move(q.b));
    Frame dead;
    CHECK_ST(co_await r2.recv(dead, p.now() + 40ms), Status::Timeout);
    const std::vector<std::uint8_t> payload(100, 9);
    ClusterLink tx(std::move(q.a));
    CHECK_ST(tx.send(MsgType::Ping, 1, 42, payload, 1s), Status::Ok);
    Frame f;
    CHECK_ST(co_await r2.recv(f, p.now() + 2s), Status::Ok);
    CHECK(f.header.seq == 42 && f.payload == payload);
  }
}

Task<void> uring_zc_scenario(Proactor &p, std::size_t bytes, bool *good) {
  Pair pr; CHECK(make_pair(pr));
  AsyncLink tx(p, std::move(pr.a));
  tx.set_zero_copy_threshold(64 * 1024);
  CHECK(p.uring_zero_copy_supported());
  std::vector<std::uint8_t> data(bytes);
  std::iota(data.begin(), data.end(), std::uint8_t(3));
  std::thread rx([&, sock = std::make_shared<TcpSocket>(std::move(pr.b))]() mutable {
    ClusterLink link(std::move(*sock));
    Frame f;
    *good = link.recv(f, 10s) == Status::Ok && f.payload == data;
  });
  const std::size_t cut = bytes / 4;
  CHECK_ST(co_await tx.send(MsgType::Ping, 1, 1, 0, data.data(), cut, data.data() + cut, bytes - cut, p.now() + 10s), Status::Ok);
  co_await p.sleep_for(50ms);
  rx.join();
}

void test_uring_specific() {
  if (!g_uring) return;
  { TestProactor p; p.run_until_complete(uring_timeout_scenario(p)); }
  for (std::size_t n : {std::size_t(100 << 10), std::size_t(3u << 20)}) {   // zero-copy needs a real receiver, so it runs on a thread
    TestProactor p; bool good = false;
    p.run_until_complete(uring_zc_scenario(p, n, &good));
    CHECK(good);
  }
  { // SQPOLL: the kernel polls the SQ; the same ping-pong must still work
    Proactor p;
    std::string err;
    UringRing::Options o; o.sqpoll = true;
    if (!p.enable_uring(o, &err)) { std::printf("  (sqpoll unavailable here: %s)\n", err.c_str()); }
    else {
      TcpListener l;
      CHECK(l.listen("127.0.0.1", 0, &err) == Status::Ok);
      p.spawn(ping_server(p, l));
      int done = 0;
      p.run_until_complete(ping_client(p, l.bound_port(), 500, &done));
      CHECK(done == 500);
    }
  }
  { // batching: coroutines queue their operations during a turn and the loop hands them over together
    TestProactor p;
    TcpListener l; std::string err;
    CHECK(l.listen("127.0.0.1", 0, &err) == Status::Ok);
    p.spawn(ping_server(p, l));
    int done = 0;
    p.run_until_complete(ping_client(p, l.bound_port(), 1000, &done));
    CHECK(done == 1000);
    CHECK(p.uring_submits() > 0 && p.uring_inflight() == 0);
    std::printf("  uring: %llu submit calls for ~%d operations (iterations %llu)\n",
                static_cast<unsigned long long>(p.uring_submits()), done * 4, static_cast<unsigned long long>(p.iterations()));
  }
}

// ---- ring bridge and cross-thread -------------------------------------------------------------------------

Task<void> ring_consumer(Proactor &p, SpscRing<std::uint64_t, 64> &ring, std::uint64_t n, bool *ordered) {
  std::uint64_t v = 0;
  for (std::uint64_t i = 0; i < n; ++i) {
    const Status st = co_await p.pop(ring, v, Clock::now() + 5s);
    if (st != Status::Ok || v != i) { *ordered = false; co_return; }
  }
  std::uint64_t unused = 0;
  CHECK_ST(co_await p.pop(ring, unused, Clock::now() + 60ms), Status::Timeout);   // nothing more: deadline
}
void run_ring_test(std::chrono::microseconds spin) {
  TestProactor p;
  p.set_spin(spin);
  SpscRing<std::uint64_t, 64> ring;
  constexpr std::uint64_t kN = 20000;
  bool ordered = true;
  std::thread engine([&] {   // stands in for the CUDA thread publishing descriptors
    for (std::uint64_t i = 0; i < kN; ++i) {
      while (!ring.try_push(i)) std::this_thread::yield();
      p.wake();
      if (i % 997 == 0) std::this_thread::sleep_for(2ms);   // let the loop go to sleep sometimes
    }
  });
  p.run_until_complete(ring_consumer(p, ring, kN, &ordered));
  engine.join();
  CHECK(ordered);
}
void test_ring_bridge() {
  run_ring_test(0us);      // always sleeps in epoll; wake() must be reliable
  run_ring_test(50us);     // spins first
}

struct PostAwait {
  Proactor &p;
  std::thread::id *resumed_on;
  bool await_ready() const noexcept { return false; }
  void await_suspend(std::coroutine_handle<> h) const {
    std::thread([this, h] { std::this_thread::sleep_for(30ms); p.post(h); }).detach();
  }
  void await_resume() const { *resumed_on = std::this_thread::get_id(); }
};
Task<void> post_scenario(Proactor &p, std::thread::id *loop_thread, std::thread::id *resumed_on) {
  *loop_thread = std::this_thread::get_id();
  co_await PostAwait{p, resumed_on};
}
void test_post_and_stop() {
  TestProactor p;
  std::thread::id loop{}, resumed{};
  p.run_until_complete(post_scenario(p, &loop, &resumed));
  CHECK(loop == resumed && loop != std::thread::id{});
  // stop() from another thread ends run() promptly even though the loop is asleep
  TestProactor q;
  std::thread stopper([&] { std::this_thread::sleep_for(80ms); q.stop(); });
  const auto t0 = Clock::now();
  q.run();
  stopper.join();
  CHECK(Clock::now() - t0 < 3s);
  q.stop();      // stop before run: run() returns immediately instead of hanging
  q.run();
}

}  // namespace

static void run_all() {
  test_task_basics();
  test_timers();
  test_readiness();
  test_timer_heap_stress();
  test_sync_client_async_server();
  test_async_client_sync_server();
  test_both_async();
  test_bad_frames();
  test_connect_accept();
  test_ring_bridge();
  test_post_and_stop();
  test_uring_specific();
}

int main() {
  for (const bool uring : {false, true}) {
    g_uring = uring;
    std::printf("-- backend: %s\n", uring ? "io_uring" : "epoll");
    run_all();
  }
  if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
  std::puts("cluster_coro_test: all passed");
  return 0;
}
