// Virtual time: long timeouts and slow peers tested in microseconds of real time, deterministically
// (docs/design/cluster-pipeline.md, 5a). Host-only.
#include "async_worker.hpp"

#include <cstdio>
#include <thread>

using namespace zeromoe::net;
using namespace std::chrono_literals;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)
#define CHECK_ST(a, b) do { Status _a = (a); if (_a != (b)) { std::fprintf(stderr, "FAIL line %d: %s is '%s', want '%s'\n", __LINE__, #a, status_name(_a), status_name(b)); ++failures; } } while (0)

namespace {

struct Pair { TcpSocket a, b; };
bool make_pair(Pair &pr) {
  TcpListener l; std::string err;
  if (l.listen("127.0.0.1", 0, &err) != Status::Ok) return false;
  if (tcp_connect("127.0.0.1", l.bound_port(), pr.a, deadline_after(2s), &err) != Status::Ok) return false;
  if (l.accept(pr.b, deadline_after(2s), &err) != Status::Ok) return false;
  pr.a.tune({}); pr.b.tune({});
  return true;
}
double real_ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

Task<void> sleepers(Proactor &p, std::vector<int> *order, double *virt_ms) {
  const auto t0 = p.now();
  struct L { static Task<void> s(Proactor &p, int id, Millis d, std::vector<int> *o) { co_await p.sleep_for(d); o->push_back(id); } };
  p.spawn(L::s(p, 3, 3000ms, order));
  p.spawn(L::s(p, 1, 1000ms, order));
  p.spawn(L::s(p, 5, 600000ms, order));   // ten minutes
  p.spawn(L::s(p, 2, 2000ms, order));
  co_await p.sleep_for(601s);
  *virt_ms = ms_between(t0, p.now());
}
void test_virtual_sleep() {
  Proactor p; p.use_virtual_time();
  std::vector<int> order; double virt = 0;
  const auto t0 = Clock::now();
  p.run_until_complete(sleepers(p, &order, &virt));
  CHECK((order == std::vector<int>{1, 2, 3, 5}));
  CHECK(virt >= 601000 && virt < 601100);   // exact: virtual time moved by the timers only
  CHECK(real_ms_since(t0) < 1500);          // ten virtual minutes cost almost nothing
}

Task<void> readiness_deadline(Proactor &p, Pair &pr, Status *st, double *virt_ms) {
  const auto t0 = p.now();
  *st = co_await p.wait_readable(pr.b.fd(), p.now() + 30s);
  *virt_ms = ms_between(t0, p.now());
}
void test_virtual_deadline() {
  Proactor p; p.use_virtual_time();
  Pair pr; CHECK(make_pair(pr));
  Status st = Status::Ok; double virt = 0;
  const auto t0 = Clock::now();
  p.run_until_complete(readiness_deadline(p, pr, &st, &virt));
  CHECK_ST(st, Status::Timeout);
  CHECK(virt >= 30000 && virt < 30100);
  CHECK(real_ms_since(t0) < 1500);
  p.forget(pr.a.fd()); p.forget(pr.b.fd());
}

// A peer that dribbles a frame one byte per virtual second.
Task<void> dribbler(Proactor &p, TcpSocket &s, int bytes_per_sec_period_ms) {
  const std::int32_t tok = 1;
  const auto prefix = encode_step_prefix(0, &tok, 1, 0, nullptr, 0);
  Header h; h.type = MsgType::DecodeStep; h.seq = 1; h.payload_len = prefix.size();
  std::vector<std::uint8_t> all(kHeaderSize);
  encode_header(h, all.data());
  all.insert(all.end(), prefix.begin(), prefix.end());
  for (std::uint8_t b : all) {
    (void)s.send_all(&b, 1, deadline_after(1s));
    co_await p.sleep_for(Millis(bytes_per_sec_period_ms));
  }
}
Task<void> dribble_scenario(Proactor &p, Pair &pr, Millis frame_deadline, Status *st) {
  AsyncLink rx(p, std::move(pr.b));
  p.spawn(dribbler(p, pr.a, 1000));
  Frame f;
  *st = co_await rx.recv(f, p.now() + frame_deadline);
  co_await p.sleep_for(70s);   // let the dribbler finish so no coroutine is left suspended
}
void test_virtual_slow_peer() {
  for (const bool generous : {false, true}) {
    Proactor p; p.use_virtual_time();
    Pair pr; CHECK(make_pair(pr));
    Status st = Status::Protocol;
    const auto t0 = Clock::now();
    // 32-byte header + 28-byte payload = 60 bytes at one per virtual second
    p.run_until_complete(dribble_scenario(p, pr, generous ? 120s : 30s, &st));
    CHECK_ST(st, generous ? Status::Ok : Status::Timeout);   // the deadline covers the WHOLE frame
    CHECK(real_ms_since(t0) < 2000);
  }
}

// Worker idle timeout: 10 virtual minutes, with the engine thread really running.
struct NullHandler final : WorkerHandler {
  bool begin_session(const SessionParams &, std::string &) override { return true; }
  StepOutcome step(MsgType, const StepView &, const std::atomic<bool> &, ResultPayload &r, std::string &) override {
    r.mode = ResultMode::Argmax; r.n_tokens = 1; r.k = 1; r.ids = {7};
    return StepOutcome::Ok;
  }
  bool rollback(std::uint32_t, std::string &) override { return true; }
  void end_session() override {}
};

Task<void> silent_master(Proactor &p, TcpSocket sock, Status *ack_st, double *virt_idle_ms) {
  AsyncLink link(p, std::move(sock));
  Frame f;
  SessionParams sp; sp.max_tokens = 1;
  CHECK_ST(co_await link.send(MsgType::SessionBegin, 1, 1, encode_session_params(sp), p.now() + 5s), Status::Ok);
  *ack_st = co_await link.recv(f, p.now() + 5s);   // the ACK must arrive: the engine thread answers in real time
  const auto t0 = p.now();
  // now say nothing; the worker's idle timeout ends the session and closes nothing, so wait for its ERROR/close
  Status st = co_await link.recv(f, p.now() + 20min);
  *virt_idle_ms = ms_between(t0, p.now());
  (void)st;
}
Task<void> idle_worker(Proactor &p, AsyncLink &link, AsyncWorkerSession &w, Status *out, std::string *why) {
  (void)p;
  *out = co_await w.run(why);
  link.close();   // what the owner of a finished worker session does
}
void test_virtual_worker_idle_timeout() {
  Proactor p; p.use_virtual_time();
  Pair pr; CHECK(make_pair(pr));
  AsyncLink wl(p, std::move(pr.b));
  NullHandler h;
  AsyncWorkerOptions o; o.idle_timeout = 10min; o.slot_bytes = 1u << 16;
  AsyncWorkerSession w(wl, h, o);
  std::thread engine([&] { w.engine_loop(); });
  Status ack = Status::Protocol, wst = Status::Ok; double idle_ms = 0; std::string why;
  p.spawn(idle_worker(p, wl, w, &wst, &why));
  const auto t0 = Clock::now();
  p.run_until_complete(silent_master(p, std::move(pr.a), &ack, &idle_ms));
  engine.join();
  CHECK_ST(ack, Status::Ok);
  CHECK_ST(wst, Status::Timeout);
  CHECK(why.find("timeout") != std::string::npos);
  std::printf("  worker idle: %.1f virtual ms, status %s, why='%s'\n", idle_ms, status_name(wst), why.c_str());
  CHECK(idle_ms >= 600000 - 1 && idle_ms < 600500);   // the worker gave up after exactly its 10 minutes
  CHECK(real_ms_since(t0) < 3000);
}

}  // namespace

int main() {
  test_virtual_sleep();
  test_virtual_deadline();
  test_virtual_slow_peer();
  test_virtual_worker_idle_timeout();
  if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
  std::puts("cluster_virtual_test: all passed");
  return 0;
}
