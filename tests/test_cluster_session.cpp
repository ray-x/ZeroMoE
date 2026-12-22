// Session lifecycle over loopback: begin / step / rollback / cancel / end, worker-side enforcement,
// failure paths (docs/design/cluster-pipeline.md, section 5 and 11a). Host-only.
#include "async_worker.hpp"
#include "cluster_session.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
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

// The engine glue, mocked. `state_pos` is the "engine's" own position: a step mutates it at the start
// (like a real step writing KV) so that a cancel genuinely leaves dirty state for rollback() to repair.
struct MockHandler final : WorkerHandler {
  std::atomic<int> begins{0}, ends{0}, rollbacks{0}, steps{0};
  std::atomic<std::uint32_t> state_pos{0};
  std::atomic<int> step_ms{0};
  std::atomic<bool> ignore_cancel{false};
  std::atomic<int> refuse_begins{0};
  std::atomic<bool> refuse_rollback{false};
  std::atomic<int> fail_at_step{-1};
  std::atomic<int> throw_at_step{-1};
  std::atomic<bool> desync{false};
  std::atomic<std::uint32_t> last_prompt_end{0};

  bool begin_session(const SessionParams &, std::string &reason) override {
    if (refuse_begins.load() > 0) { --refuse_begins; reason = "out of memory (mock)"; return false; }
    ++begins;
    state_pos = 0;
    return true;
  }
  StepOutcome step(MsgType, const StepView &s, const std::atomic<bool> &cancel, ResultPayload &r, std::string &err) override {
    const int n = ++steps;
    if (n == throw_at_step.load())
      throw std::runtime_error("mock dummy preflight failed: no stageable pinned DDR dummy expert");
    if (n == fail_at_step.load()) { err = "mock kernel failure"; return StepOutcome::Failed; }
    if (state_pos.load() != s.pos_base) desync = true;
    last_prompt_end = s.prompt_end;
    state_pos += s.n_tokens;                       // dirty state, committed only if the step completes
    for (int ms = 0; ms < step_ms.load(); ++ms) {
      if (!ignore_cancel.load() && cancel.load()) return StepOutcome::Cancelled;
      std::this_thread::sleep_for(1ms);
    }
    r.mode = ResultMode::Argmax; r.n_tokens = 1; r.k = 1;
    r.ids = {static_cast<std::int32_t>((s.token_ids.empty() ? 0 : s.token_ids[0]) + s.pos_base)};
    return StepOutcome::Ok;
  }
  bool rollback(std::uint32_t pos, std::string &reason) override {
    if (refuse_rollback.load()) { reason = "mock cannot roll back"; return false; }
    ++rollbacks;
    state_pos = pos;
    return true;
  }
  void end_session() override { ++ends; }
};

// Which worker implementation the whole suite runs against: the blocking WorkerSession (reader thread + queue) or
// the coroutine AsyncWorkerSession (net thread + engine thread). Behavior must be identical.
static bool g_async_worker = false;

struct Rig {
  std::unique_ptr<ClusterLink> master, worker;   // worker: blocking implementation only
  MockHandler h;
  std::unique_ptr<WorkerSession> ws;
  std::unique_ptr<Proactor> proactor;            // coroutine implementation
  std::unique_ptr<AsyncLink> alink;
  std::unique_ptr<AsyncWorkerSession> aws;
  std::thread th, engine_th;
  Status worker_status = Status::Ok;
  std::string worker_reason;
  bool ok = false;

  explicit Rig(WorkerSessionOptions opts = {}, LinkSim sim = {}) {
    TcpListener l;
    TcpSocket a, b;
    std::string err;
    if (l.listen("127.0.0.1", 0, &err) != Status::Ok) return;
    if (tcp_connect("127.0.0.1", l.bound_port(), a, deadline_after(2s), &err) != Status::Ok) return;
    if (l.accept(b, deadline_after(2s), &err) != Status::Ok) return;
    a.tune({}); b.tune({});
    master = std::make_unique<ClusterLink>(std::move(a));
    if (sim.active()) master->set_sim(sim);
    if (!g_async_worker) {
      worker = std::make_unique<ClusterLink>(std::move(b));
      if (sim.active()) worker->set_sim(sim);
      ws = std::make_unique<WorkerSession>(*worker, h, opts);
      th = std::thread([this] { worker_status = ws->serve(&worker_reason); });
    } else {
      proactor = std::make_unique<TestProactor>();
      alink = std::make_unique<AsyncLink>(*proactor, std::move(b));
      AsyncWorkerOptions ao;
      ao.idle_timeout = opts.idle_timeout;
      ao.send_timeout = opts.send_timeout;
      ao.slot_bytes = 1u << 20;
      aws = std::make_unique<AsyncWorkerSession>(*alink, h, ao);
      th = std::thread([this] { worker_status = proactor->run_until_complete(aws->run(&worker_reason)); });
      engine_th = std::thread([this] { aws->engine_loop(); });
    }
    ok = true;
  }
  std::uint32_t position() const { return g_async_worker ? aws->position() : ws->position(); }
  void kill_worker_link() { if (g_async_worker) alink->shutdown(); else worker->shutdown(); }
  void join() {
    if (th.joinable()) th.join();
    if (engine_th.joinable()) engine_th.join();
  }
  ~Rig() {
    if (master) master->shutdown();   // unblock a worker still serving
    join();
  }
};

struct Step {
  std::vector<std::int32_t> tokens;
  std::vector<float> boundary;
};
Status do_step(MasterSession &m, bool prefill, std::uint32_t n, std::int32_t first, ResultPayload &r,
               std::string *why = nullptr) {
  std::vector<std::int32_t> tok(n);
  for (std::uint32_t i = 0; i < n; ++i) tok[i] = first + static_cast<std::int32_t>(i);
  std::vector<float> boundary(n * 64, 1.5f);
  const float carry[4] = {1, 2, 3, 4};
  return m.step(prefill, tok.data(), n, boundary.data(), boundary.size() * sizeof(float), carry, sizeof(carry), r, why);
}

SessionParams params() { SessionParams p; p.max_tokens = 100; return p; }

void test_lifecycle() {
  Rig rig; CHECK(rig.ok);
  MasterSession m(*rig.master, 7, 5s);
  std::string why;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  CHECK(m.state() == SessionState::Active && m.position() == 0);
  ResultPayload r;
  CHECK_ST(do_step(m, true, 5, 100, r), Status::Ok);
  CHECK(m.position() == 5 && r.ids[0] == 100 + 0);
  CHECK_ST(do_step(m, true, 4, 200, r), Status::Ok);
  CHECK(m.position() == 9 && r.ids[0] == 200 + 5);
  for (int i = 0; i < 3; ++i) CHECK_ST(do_step(m, false, 1, 300 + i, r), Status::Ok);
  CHECK(m.position() == 12 && r.ids[0] == 302 + 11);
  CHECK_ST(m.end(&why), Status::Ok);
  CHECK(m.state() == SessionState::Ended);
  rig.join();
  CHECK_ST(rig.worker_status, Status::Ok);
  CHECK(rig.h.begins == 1 && rig.h.ends == 1 && !rig.h.desync);
  CHECK(rig.position() == 12);
}

void test_step_prompt_end() {
  // The blocking step() must forward the prompt end, as submit() does: DeepSeek prompt closure on the worker needs it
  // for an unchunked prefill.
  Rig rig; CHECK(rig.ok);
  MasterSession m(*rig.master, 3, 5s);
  std::string why; ResultPayload r;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  std::vector<std::int32_t> tok(6, 7);
  std::vector<float> boundary(6 * 64, 1.0f);
  const float carry[4] = {};
  CHECK_ST(m.step(true, tok.data(), 6, boundary.data(), boundary.size() * sizeof(float), carry, sizeof(carry), r,
                  &why, 2406), Status::Ok);
  CHECK(rig.h.last_prompt_end == 2406);
  CHECK_ST(do_step(m, false, 1, 9, r), Status::Ok);
  CHECK(rig.h.last_prompt_end == 0);
  CHECK_ST(m.end(), Status::Ok);
}

void test_rollback() {
  Rig rig; CHECK(rig.ok);
  MasterSession m(*rig.master, 1, 5s);
  std::string why; ResultPayload r;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  CHECK_ST(do_step(m, true, 10, 1, r), Status::Ok);
  CHECK_ST(m.rollback(6, why), Status::Ok);
  CHECK(m.position() == 6 && rig.h.state_pos == 6 && rig.h.rollbacks == 1);
  CHECK_ST(do_step(m, false, 1, 50, r), Status::Ok);        // continues from the rolled-back position
  CHECK(r.ids[0] == 50 + 6 && m.position() == 7);
  CHECK_ST(m.rollback(7, why), Status::Ok);                   // to the current position: allowed, no-op
  CHECK_ST(m.rollback(50, why), Status::Refused);             // forward: refused locally
  CHECK(m.usable());
  rig.h.refuse_rollback = true;
  CHECK_ST(m.rollback(2, why), Status::Refused);              // the worker's handler refuses
  CHECK(why.find("mock cannot roll back") != std::string::npos);
  CHECK(m.usable() && m.position() == 7);
  rig.h.refuse_rollback = false;
  CHECK_ST(do_step(m, false, 1, 60, r), Status::Ok);          // session still healthy
  CHECK_ST(m.end(), Status::Ok);
}

void test_begin_refused() {
  Rig rig; CHECK(rig.ok);
  rig.h.refuse_begins = 1;
  MasterSession m(*rig.master, 1, 5s);
  std::string why;
  CHECK_ST(m.begin(params(), why), Status::Refused);
  CHECK(why.find("out of memory") != std::string::npos);
  CHECK(m.state() == SessionState::Idle);
  CHECK_ST(m.begin(params(), why), Status::Ok);               // retry on the same link works
  ResultPayload r;
  CHECK_ST(do_step(m, false, 1, 1, r), Status::Ok);
  CHECK_ST(m.end(), Status::Ok);
}

// Raw frames, as a buggy or hostile master would send them.
void test_worker_enforcement() {
  auto begin_raw = [](Rig &rig, std::uint32_t session) {
    Frame f; AckPayload a;
    CHECK_ST(rig.master->send(MsgType::SessionBegin, session, 1, encode_session_params(params()), 1s), Status::Ok);
    CHECK_ST(rig.master->recv_expect(MsgType::Ack, f, 2s), Status::Ok);
    CHECK_ST(decode_ack(f.payload.data(), f.payload.size(), a), Status::Ok);
    CHECK(a.code == 0);
  };
  auto step_raw = [](Rig &rig, std::uint32_t session, std::uint64_t seq, std::uint32_t pos) {
    const std::int32_t tok = 1;
    auto prefix = encode_step_prefix(pos, &tok, 1, 0, nullptr, 0);
    return rig.master->send(MsgType::DecodeStep, session, seq, prefix, 1s);
  };
  { // position gap
    Rig rig; CHECK(rig.ok);
    begin_raw(rig, 3);
    CHECK_ST(step_raw(rig, 3, 2, 5), Status::Ok);             // worker is at 0
    Frame f;
    CHECK_ST(rig.master->recv_expect(MsgType::Result, f, 2s), Status::PeerError);
    rig.join();
    CHECK_ST(rig.worker_status, Status::Protocol);
    CHECK(rig.h.ends == 1 && rig.h.steps == 0);
  }
  { // step without a session
    Rig rig; CHECK(rig.ok);
    CHECK_ST(step_raw(rig, 3, 1, 0), Status::Ok);
    Frame f;
    CHECK_ST(rig.master->recv_expect(MsgType::Result, f, 2s), Status::PeerError);
    rig.join();
    CHECK_ST(rig.worker_status, Status::Protocol);
  }
  { // wrong session id
    Rig rig; CHECK(rig.ok);
    begin_raw(rig, 3);
    CHECK_ST(step_raw(rig, 4, 2, 0), Status::Ok);
    Frame f;
    CHECK_ST(rig.master->recv_expect(MsgType::Result, f, 2s), Status::PeerError);
    rig.join();
    CHECK_ST(rig.worker_status, Status::Protocol);
  }
  { // second SESSION_BEGIN while one is active: refused, the first session carries on
    Rig rig; CHECK(rig.ok);
    begin_raw(rig, 3);
    Frame f; AckPayload a;
    CHECK_ST(rig.master->send(MsgType::SessionBegin, 9, 5, encode_session_params(params()), 1s), Status::Ok);
    CHECK_ST(rig.master->recv_expect(MsgType::Ack, f, 2s), Status::Ok);
    CHECK_ST(decode_ack(f.payload.data(), f.payload.size(), a), Status::Ok);
    CHECK(a.code != 0 && f.header.seq == 5);
    CHECK_ST(step_raw(rig, 3, 6, 0), Status::Ok);
    CHECK_ST(rig.master->recv_expect(MsgType::Result, f, 2s), Status::Ok);
    CHECK(rig.h.begins == 1);
  }
  { // garbage step payload
    Rig rig; CHECK(rig.ok);
    begin_raw(rig, 3);
    std::vector<std::uint8_t> junk{1, 2, 3};
    CHECK_ST(rig.master->send(MsgType::DecodeStep, 3, 2, junk, 1s), Status::Ok);
    Frame f;
    CHECK_ST(rig.master->recv_expect(MsgType::Result, f, 2s), Status::PeerError);
    rig.join();
    CHECK_ST(rig.worker_status, Status::BadPayload);
  }
  { // a frame type a worker never expects
    Rig rig; CHECK(rig.ok);
    begin_raw(rig, 3);
    std::vector<std::uint8_t> none;
    CHECK_ST(rig.master->send(MsgType::Result, 3, 2, none, 1s), Status::Ok);
    Frame f;
    CHECK_ST(rig.master->recv_expect(MsgType::Result, f, 2s), Status::PeerError);
    rig.join();
    CHECK_ST(rig.worker_status, Status::Protocol);
  }
}

void test_cancel_midstep() {
  Rig rig; CHECK(rig.ok);
  MasterSession m(*rig.master, 1, 10s);
  std::string why; ResultPayload r;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  CHECK_ST(do_step(m, true, 4, 10, r), Status::Ok);
  rig.h.step_ms = 3000;
  std::thread c([&] { std::this_thread::sleep_for(60ms); CHECK_ST(m.cancel(), Status::Ok); });
  const auto t0 = Clock::now();
  CHECK_ST(do_step(m, false, 1, 77, r), Status::Cancelled);
  c.join();
  CHECK(Clock::now() - t0 < 2s);                              // did not wait out the 3 s step
  CHECK(m.position() == 4 && m.usable());
  CHECK(rig.h.state_pos == 4);                                // dirty state was repaired by rollback
  rig.h.step_ms = 0;
  CHECK_ST(do_step(m, false, 1, 78, r), Status::Ok);          // same position, link in sync
  CHECK(r.ids[0] == 78 + 4 && m.position() == 5);
  CHECK_ST(m.cancel(), Status::Ok);                           // nothing in flight: no-op, no stale ACK
  CHECK_ST(do_step(m, false, 1, 79, r), Status::Ok);
  CHECK(r.ids[0] == 79 + 5);
  CHECK_ST(m.end(), Status::Ok);
  rig.join();
  CHECK_ST(rig.worker_status, Status::Ok);
  CHECK(!rig.h.desync);
}

// A handler that never looks at the cancel flag: the step completes, the master gets a RESULT and
// must swallow the late ACK.
void test_cancel_ignored_by_handler() {
  Rig rig; CHECK(rig.ok);
  rig.h.ignore_cancel = true;
  rig.h.step_ms = 150;
  MasterSession m(*rig.master, 1, 10s);
  std::string why; ResultPayload r;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  std::thread c([&] { std::this_thread::sleep_for(30ms); (void)m.cancel(); });
  CHECK_ST(do_step(m, false, 1, 5, r), Status::Ok);
  c.join();
  CHECK(m.position() == 1);
  rig.h.step_ms = 0;
  CHECK_ST(do_step(m, false, 1, 6, r), Status::Ok);           // the late ACK did not poison the link
  CHECK(r.ids[0] == 6 + 1);
  CHECK_ST(m.end(), Status::Ok);
}

void test_cancel_race_stress() {
  Rig rig; CHECK(rig.ok);
  MasterSession m(*rig.master, 1, 10s);
  std::string why; ResultPayload r;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  std::mt19937 rng(12345);
  int ok = 0, cancelled = 0;
  for (int i = 0; i < 300; ++i) {
    rig.h.step_ms = static_cast<int>(rng() % 4);
    const auto delay = std::chrono::microseconds(rng() % 3000);
    const std::uint32_t before = m.position();
    std::thread c([&] { std::this_thread::sleep_for(delay); (void)m.cancel(); });
    const Status st = do_step(m, false, 1, 1000 + i, r);
    c.join();
    if (st == Status::Ok) { ++ok; CHECK(m.position() == before + 1); CHECK(r.ids[0] == 1000 + i + static_cast<std::int32_t>(before)); }
    else if (st == Status::Cancelled) { ++cancelled; CHECK(m.position() == before); }
    else { CHECK_ST(st, Status::Ok); break; }
    CHECK(rig.h.state_pos == m.position());                   // worker and master agree after every step
  }
  CHECK(ok > 0 && cancelled > 0);                             // both interleavings were exercised
  std::printf("  cancel stress: %d completed, %d cancelled\n", ok, cancelled);
  rig.h.step_ms = 0;
  CHECK_ST(do_step(m, false, 1, 1, r), Status::Ok);
  CHECK_ST(m.end(), Status::Ok);
  CHECK(!rig.h.desync);
}

void test_step_failure() {
  Rig rig; CHECK(rig.ok);
  rig.h.fail_at_step = 2;
  MasterSession m(*rig.master, 1, 5s);
  std::string why; ResultPayload r;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  CHECK_ST(do_step(m, false, 1, 1, r), Status::Ok);
  CHECK_ST(do_step(m, false, 1, 2, r, &why), Status::PeerError);
  CHECK(why.find("mock kernel failure") != std::string::npos);
  CHECK(m.state() == SessionState::Failed);
  CHECK_ST(do_step(m, false, 1, 3, r), Status::Protocol);     // a failed session never sends again
  rig.join();
  CHECK_ST(rig.worker_status, Status::Failed);
  CHECK(rig.h.ends == 1);
}

void test_step_exception() {
  Rig rig; CHECK(rig.ok);
  rig.h.throw_at_step = 1;
  MasterSession m(*rig.master, 1, 5s);
  std::string why; ResultPayload r;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  CHECK_ST(do_step(m, false, 1, 1, r, &why), Status::PeerError);
  CHECK(why.find("mock dummy preflight failed") != std::string::npos);
  CHECK(m.state() == SessionState::Failed);
  rig.join();
  CHECK_ST(rig.worker_status, Status::Failed);
  CHECK(rig.h.ends == 1);
}

void test_link_failures() {
  { // master drops while the worker is idle
    Rig rig; CHECK(rig.ok);
    MasterSession m(*rig.master, 1, 5s);
    std::string why;
    CHECK_ST(m.begin(params(), why), Status::Ok);
    rig.master->close();
    rig.join();
    CHECK_ST(rig.worker_status, Status::Closed);
    CHECK(rig.h.ends == 1);
  }
  { // master drops while the worker computes
    Rig rig; CHECK(rig.ok);
    rig.h.step_ms = 200;
    rig.h.ignore_cancel = true;
    MasterSession m(*rig.master, 1, 5s);
    std::string why; ResultPayload r;
    CHECK_ST(m.begin(params(), why), Status::Ok);
    std::thread c([&] { std::this_thread::sleep_for(50ms); rig.master->shutdown(); });  // shutdown, not close: another thread is receiving
    const Status st = do_step(m, false, 1, 1, r);
    c.join();
    CHECK(st != Status::Ok);
    const auto t0 = Clock::now();
    rig.join();
    CHECK(Clock::now() - t0 < 3s);
    CHECK(rig.worker_status != Status::Ok && rig.h.ends == 1);
  }
  { // worker dies while the master waits for a result
    Rig rig; CHECK(rig.ok);
    rig.h.step_ms = 3000;
    rig.h.ignore_cancel = true;
    MasterSession m(*rig.master, 1, 10s);
    std::string why; ResultPayload r;
    CHECK_ST(m.begin(params(), why), Status::Ok);
    std::thread c([&] { std::this_thread::sleep_for(60ms); rig.kill_worker_link(); });
    const auto t0 = Clock::now();
    const Status st = do_step(m, false, 1, 1, r, &why);
    c.join();
    CHECK(st == Status::Closed);
    CHECK(Clock::now() - t0 < 2s);                            // reported promptly, not after the 10 s step timeout
    CHECK(m.state() == SessionState::Failed);
    rig.join();                                               // the handler finishes its sleep first
  }
  { // step timeout
    Rig rig; CHECK(rig.ok);
    rig.h.step_ms = 600;
    rig.h.ignore_cancel = true;
    MasterSession m(*rig.master, 1, 100ms);
    std::string why; ResultPayload r;
    CHECK_ST(m.begin(params(), why), Status::Ok);
    CHECK_ST(do_step(m, false, 1, 1, r), Status::Timeout);
    CHECK(m.state() == SessionState::Failed);
  }
  { // worker idle timeout
    WorkerSessionOptions o; o.idle_timeout = 150ms;
    Rig rig(o); CHECK(rig.ok);
    MasterSession m(*rig.master, 1, 5s);
    std::string why;
    CHECK_ST(m.begin(params(), why), Status::Ok);
    rig.join();
    CHECK_ST(rig.worker_status, Status::Timeout);
    CHECK(rig.h.ends == 1);
  }
}

// PING is answered by the reader thread, so liveness is visible while a step is running.
void test_ping_during_compute() {
  Rig rig; CHECK(rig.ok);
  rig.h.step_ms = 400;
  rig.h.ignore_cancel = true;
  Frame f;
  CHECK_ST(rig.master->send(MsgType::SessionBegin, 1, 1, encode_session_params(params()), 1s), Status::Ok);
  CHECK_ST(rig.master->recv_expect(MsgType::Ack, f, 2s), Status::Ok);
  const std::int32_t tok = 1;
  CHECK_ST(rig.master->send(MsgType::DecodeStep, 1, 2, encode_step_prefix(0, &tok, 1, 0, nullptr, 0), 1s), Status::Ok);
  std::this_thread::sleep_for(50ms);
  const auto t0 = Clock::now();
  std::vector<std::uint8_t> none;
  CHECK_ST(rig.master->send(MsgType::Ping, 1, 99, none, 1s), Status::Ok);
  CHECK_ST(rig.master->recv_expect(MsgType::Pong, f, 2s), Status::Ok);
  CHECK(f.header.seq == 99 && Clock::now() - t0 < 200ms);     // well before the 400 ms step ends
  CHECK_ST(rig.master->recv_expect(MsgType::Result, f, 2s), Status::Ok);
}

void test_with_simulated_link() {
  LinkSim sim; sim.latency_us = 2000; sim.bandwidth_mbps = 1000;
  Rig rig({}, sim); CHECK(rig.ok);
  MasterSession m(*rig.master, 1, 5s);
  std::string why; ResultPayload r;
  const auto t0 = Clock::now();
  CHECK_ST(m.begin(params(), why), Status::Ok);               // 1 round trip = 4 ms
  for (int i = 0; i < 5; ++i) CHECK_ST(do_step(m, false, 1, i, r), Status::Ok);
  CHECK_ST(m.end(), Status::Ok);
  const auto dt = std::chrono::duration_cast<Millis>(Clock::now() - t0);
  CHECK(dt >= (g_async_worker ? 7 * 2ms : 7 * 4ms) - 2ms);    // 7 round trips; 2 ms per direction on each shimmed side
  rig.join();
  CHECK_ST(rig.worker_status, Status::Ok);
}

}  // namespace

// ---- pipelined master (several steps in flight): coroutine worker only ------------------------------------------

Status submit_one(MasterSession &m, std::uint32_t n, std::int32_t first, bool prefill = false) {
  std::vector<std::int32_t> tok(n);
  for (std::uint32_t i = 0; i < n; ++i) tok[i] = first + static_cast<std::int32_t>(i);
  std::vector<float> boundary(n * 64, 1.5f);
  const float carry[4] = {1, 2, 3, 4};
  return m.submit(prefill, tok.data(), n, boundary.data(), boundary.size() * sizeof(float), carry, sizeof(carry));
}

void test_pipelined_basic() {
  Rig rig; CHECK(rig.ok);
  MasterSession m(*rig.master, 1, 5s);
  std::string why; ResultPayload r;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  // fill the window: each step starts where the previous ends, results come back in order
  CHECK_ST(submit_one(m, 4, 100, true), Status::Ok);
  CHECK_ST(submit_one(m, 3, 200, true), Status::Ok);
  CHECK_ST(submit_one(m, 1, 300), Status::Ok);
  CHECK(m.outstanding() == 3 && m.position() == 0);
  CHECK_ST(submit_one(m, 1, 400), Status::Protocol);               // window full: refused locally, session intact
  CHECK(m.usable());
  CHECK_ST(m.collect(r), Status::Ok); CHECK(r.ids[0] == 100 + 0 && m.position() == 4);
  CHECK_ST(m.collect(r), Status::Ok); CHECK(r.ids[0] == 200 + 4 && m.position() == 7);
  CHECK_ST(submit_one(m, 1, 500), Status::Ok);                      // a slot freed up: pipeline keeps going
  CHECK_ST(m.collect(r), Status::Ok); CHECK(r.ids[0] == 300 + 7 && m.position() == 8);
  CHECK_ST(m.collect(r), Status::Ok); CHECK(r.ids[0] == 500 + 8 && m.position() == 9);
  CHECK(m.outstanding() == 0);
  CHECK_ST(m.collect(r), Status::Protocol);                         // nothing outstanding
  CHECK_ST(m.rollback(5, why), Status::Ok);                         // rollback with nothing outstanding resets both ends
  CHECK_ST(submit_one(m, 1, 600), Status::Ok);
  CHECK_ST(m.collect(r), Status::Ok); CHECK(r.ids[0] == 600 + 5);
  CHECK_ST(submit_one(m, 1, 700), Status::Ok);
  CHECK_ST(m.rollback(2, why), Status::Protocol);                   // steps outstanding: refused locally
  CHECK_ST(m.collect(r), Status::Ok);
  CHECK_ST(m.end(), Status::Ok);
  rig.join();
  CHECK_ST(rig.worker_status, Status::Ok);
  CHECK(!rig.h.desync);
}

// Wire time and compute overlap: with 15 ms one-way latency and 20 ms steps, serial costs 35 ms per step and the
// pipeline about 20 ms per step.
void test_pipelined_overlap() {
  LinkSim sim; sim.latency_us = 15000;
  auto run = [&](bool pipelined) {
    Rig rig({}, sim); CHECK(rig.ok);
    rig.h.step_ms = 20;
    MasterSession m(*rig.master, 1, 10s);
    std::string why; ResultPayload r;
    CHECK_ST(m.begin(params(), why), Status::Ok);
    const auto t0 = Clock::now();
    constexpr int kSteps = 8;
    if (pipelined) {
      int sent = 0, got = 0;
      while (got < kSteps) {
        while (sent < kSteps && m.outstanding() < MasterSession::kWindow) { CHECK_ST(submit_one(m, 1, sent), Status::Ok); ++sent; }
        CHECK_ST(m.collect(r), Status::Ok);
        ++got;
      }
    } else {
      for (int i = 0; i < kSteps; ++i) CHECK_ST(do_step(m, false, 1, i, r), Status::Ok);
    }
    const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    CHECK(m.position() == kSteps);
    CHECK_ST(m.end(), Status::Ok);
    return ms;
  };
  const double serial = run(false), piped = run(true);
  std::printf("  overlap: serial %.0f ms, pipelined %.0f ms\n", serial, piped);
  CHECK(piped < serial * 0.8);
}

void test_pipelined_cancel() {
  Rig rig; CHECK(rig.ok);
  MasterSession m(*rig.master, 1, 10s);
  std::string why; ResultPayload r;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  CHECK_ST(do_step(m, true, 4, 10, r), Status::Ok);
  rig.h.step_ms = 3000;
  const int steps_before = rig.h.steps;
  for (int i = 0; i < 3; ++i) CHECK_ST(submit_one(m, 1, 77 + i), Status::Ok);
  std::thread c([&] { std::this_thread::sleep_for(80ms); CHECK_ST(m.cancel(), Status::Ok); });
  const auto t0 = Clock::now();
  CHECK_ST(m.collect(r), Status::Cancelled);                        // first collect reports the abandonment
  c.join();
  CHECK(Clock::now() - t0 < 2s);
  CHECK(m.outstanding() == 0 && m.position() == 4 && m.usable());
  CHECK(rig.h.state_pos == 4);                                       // the handler was rolled back exactly once to the first cancelled step
  CHECK(rig.h.steps == steps_before + 1);                            // the two queued steps were flushed, never run
  rig.h.step_ms = 0;
  CHECK_ST(do_step(m, false, 1, 90, r), Status::Ok);                 // next step starts at the committed position
  CHECK(r.ids[0] == 90 + 4 && m.position() == 5);
  CHECK_ST(m.end(), Status::Ok);
  CHECK(!rig.h.desync);
}

void test_pipelined_race_stress() {
  Rig rig; CHECK(rig.ok);
  MasterSession m(*rig.master, 1, 10s);
  std::string why; ResultPayload r;
  CHECK_ST(m.begin(params(), why), Status::Ok);
  std::mt19937 rng(4242);
  int ok = 0, cancelled = 0;
  for (int round = 0; round < 200; ++round) {
    rig.h.step_ms = static_cast<int>(rng() % 3);
    const unsigned n = 1 + rng() % MasterSession::kWindow;
    const auto delay = std::chrono::microseconds(rng() % 4000);
    const std::uint32_t base = m.position();
    for (unsigned i = 0; i < n; ++i) CHECK_ST(submit_one(m, 1, 1000 + round * 10 + static_cast<int>(i)), Status::Ok);
    std::thread c([&] { std::this_thread::sleep_for(delay); (void)m.cancel(); });
    bool aborted = false;
    for (unsigned i = 0; i < n && !aborted; ++i) {
      const Status st = m.collect(r);
      if (st == Status::Ok) {
        ++ok;
        CHECK(r.ids[0] == 1000 + round * 10 + static_cast<int>(i) + static_cast<int>(base + i));
      } else if (st == Status::Cancelled) {
        ++cancelled; aborted = true;
      } else { CHECK_ST(st, Status::Ok); aborted = true; }
    }
    c.join();
    CHECK(m.outstanding() == 0);
    CHECK(rig.h.state_pos == m.position());                          // worker and master agree after every round
    if (!m.usable()) break;
  }
  CHECK(ok > 0 && cancelled > 0);
  std::printf("  pipelined cancel stress: %d steps completed, %d rounds cancelled\n", ok, cancelled);
  rig.h.step_ms = 0;
  CHECK_ST(do_step(m, false, 1, 1, r), Status::Ok);
  CHECK_ST(m.end(), Status::Ok);
  CHECK(!rig.h.desync);
}

void test_window_enforced_by_worker() {
  Rig rig; CHECK(rig.ok);
  rig.h.step_ms = 500;
  Frame f;
  CHECK_ST(rig.master->send(MsgType::SessionBegin, 1, 1, encode_session_params(params()), 1s), Status::Ok);
  CHECK_ST(rig.master->recv_expect(MsgType::Ack, f, 2s), Status::Ok);
  const std::int32_t tok = 1;
  for (std::uint32_t i = 0; i < 4; ++i)                              // window is 3: the fourth is a violation
    CHECK_ST(rig.master->send(MsgType::DecodeStep, 1, 2 + i, encode_step_prefix(i, &tok, 1, 0, nullptr, 0), 1s), Status::Ok);
  bool got_error = false;
  for (int i = 0; i < 6 && !got_error; ++i) {
    if (rig.master->recv(f, 3s) != Status::Ok) break;
    got_error = f.header.type == MsgType::Error;
  }
  CHECK(got_error);
  rig.join();
  CHECK_ST(rig.worker_status, Status::Protocol);
}

static void run_pipelined_suite() {
  test_pipelined_basic();
  test_pipelined_overlap();
  test_pipelined_cancel();
  test_pipelined_race_stress();
  test_window_enforced_by_worker();
}

static void run_suite() {
  std::printf("   %s\n", "test_lifecycle"); std::fflush(stdout); test_lifecycle();
  std::printf("   %s\n", "test_step_prompt_end"); std::fflush(stdout); test_step_prompt_end();
  std::printf("   %s\n", "test_rollback"); std::fflush(stdout); test_rollback();
  std::printf("   %s\n", "test_begin_refused"); std::fflush(stdout); test_begin_refused();
  std::printf("   %s\n", "test_worker_enforcement"); std::fflush(stdout); test_worker_enforcement();
  std::printf("   %s\n", "test_cancel_midstep"); std::fflush(stdout); test_cancel_midstep();
  std::printf("   %s\n", "test_cancel_ignored_by_handler"); std::fflush(stdout); test_cancel_ignored_by_handler();
  std::printf("   %s\n", "test_cancel_race_stress"); std::fflush(stdout); test_cancel_race_stress();
  std::printf("   %s\n", "test_step_failure"); std::fflush(stdout); test_step_failure();
  std::printf("   %s\n", "test_step_exception"); std::fflush(stdout); test_step_exception();
  std::printf("   %s\n", "test_link_failures"); std::fflush(stdout); test_link_failures();
  std::printf("   %s\n", "test_ping_during_compute"); std::fflush(stdout); test_ping_during_compute();
  std::printf("   %s\n", "test_with_simulated_link"); std::fflush(stdout); test_with_simulated_link();
}

int main() {
  struct Cfg { bool async, uring; const char *name; };
  for (const Cfg c : {Cfg{false, false, "blocking worker"}, Cfg{true, false, "coroutine worker, epoll"},
                      Cfg{true, true, "coroutine worker, io_uring"}}) {
    g_async_worker = c.async;
    g_uring = c.uring;
    std::printf("-- worker: %s\n", c.name);
    run_suite();
    if (c.async) { std::puts("-- pipelined master"); run_pipelined_suite(); }
  }
  if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
  std::puts("cluster_session_test: all passed");
  return 0;
}
