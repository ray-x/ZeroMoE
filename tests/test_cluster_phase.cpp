// Per-phase timestamp ring: ring semantics, report math, and tracing through a real master/worker session.
#include "async_worker.hpp"

#include <cstdio>
#include <fstream>
#include <map>
#include <thread>

using namespace zeromoe::net;
using namespace std::chrono_literals;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

namespace {

void test_ring() {
  PhaseRing r(8);
  CHECK(r.capacity() == 8 && r.recorded() == 0 && r.dropped() == 0);
  for (std::uint64_t i = 0; i < 5; ++i) r.record(Phase::MasterSubmit, i, 1, 7);
  std::vector<PhaseEvent> ev;
  r.append_to(ev);
  CHECK(ev.size() == 5 && ev[0].seq == 0 && ev[4].seq == 4 && ev[2].aux == 7 && ev[2].session == 1);
  for (std::size_t i = 1; i < ev.size(); ++i) CHECK(ev[i].t_ns >= ev[i - 1].t_ns);
  for (std::uint64_t i = 5; i < 20; ++i) r.record(Phase::MasterSent, i);   // wraps: only the newest 8 survive
  ev.clear(); r.append_to(ev);
  CHECK(ev.size() == 8 && ev.front().seq == 12 && ev.back().seq == 19 && r.dropped() == 12);
  r.clear();
  ev.clear(); r.append_to(ev);
  CHECK(ev.empty());
  PhaseRing odd(5);
  CHECK(odd.capacity() == 8);        // rounded up to a power of two
}

void test_report_math() {
  std::vector<PhaseEvent> ev;
  auto add = [&](Phase p, std::uint64_t seq, std::uint64_t t_us) {
    PhaseEvent e; e.phase = static_cast<std::uint16_t>(p); e.seq = seq; e.session = 1; e.t_ns = t_us * 1000; ev.push_back(e);
  };
  for (std::uint64_t s = 1; s <= 100; ++s) {          // seq s: engine takes s us
    add(Phase::WorkerEngineBegin, s, s * 1000);
    add(Phase::WorkerEngineEnd, s, s * 1000 + s);
  }
  add(Phase::WorkerEngineBegin, 500, 5);               // a begin without an end is ignored
  add(Phase::WorkerEngineEnd, 600, 9);                 // an end without a begin is ignored
  const PhaseStat st = phase_duration(ev, Phase::WorkerEngineBegin, Phase::WorkerEngineEnd);
  CHECK(st.count == 100);
  CHECK(st.min_us == 1.0 && st.max_us == 100.0);
  CHECK(st.p50_us >= 50.0 && st.p50_us <= 51.0 && st.p99_us >= 99.0);
  CHECK(st.mean_us > 50.4 && st.mean_us < 50.6);
  CHECK(phase_duration(ev, Phase::MasterSubmit, Phase::MasterSent).count == 0);
  CHECK(phase_report(ev).find("handler") != std::string::npos);
  CHECK(phase_report({}).find("handler") == std::string::npos);   // rows without data are omitted
}

struct SleepyHandler final : WorkerHandler {
  bool begin_session(const SessionParams &, std::string &) override { return true; }
  StepOutcome step(MsgType, const StepView &, const std::atomic<bool> &, ResultPayload &, std::string &) override { return StepOutcome::Failed; }
  StepOutcome step_in_place(MsgType, const StepRef &s, const std::atomic<bool> &, ResultBuf &out, std::string &) override {
    std::this_thread::sleep_for(5ms);
    out.mode = ResultMode::Argmax; out.n_tokens = 1; out.k = 1; out.ids[0] = s.token(0); out.carry_bytes = 0;
    return StepOutcome::Ok;
  }
  bool rollback(std::uint32_t, std::string &) override { return true; }
  void end_session() override {}
};

void test_traced_session() {
  TcpListener l; std::string err;
  TcpSocket a, b;
  CHECK(l.listen("127.0.0.1", 0, &err) == Status::Ok);
  CHECK(tcp_connect("127.0.0.1", l.bound_port(), a, deadline_after(2s), &err) == Status::Ok);
  CHECK(l.accept(b, deadline_after(2s), &err) == Status::Ok);
  a.tune({}); b.tune({});
  ClusterLink mlink(std::move(a));
  Proactor p;
  AsyncLink wlink(p, std::move(b));
  SleepyHandler h;
  AsyncWorkerOptions ao; ao.slot_bytes = 1u << 16;
  AsyncWorkerSession w(wlink, h, ao);
  PhaseRing master_ring(256), net_ring(256), engine_ring(256);
  w.set_trace(&net_ring, &engine_ring);
  Status wst = Status::Protocol;
  std::thread net([&] { wst = p.run_until_complete(w.run()); });
  std::thread engine([&] { w.engine_loop(); });
  MasterSession m(mlink, 9, 5s);
  m.set_trace(&master_ring);
  SessionParams sp; sp.max_tokens = 50;
  std::string why;
  CHECK(m.begin(sp, why) == Status::Ok);
  std::vector<std::uint8_t> boundary(4096, 1);
  ResultPayload r;
  constexpr int kSteps = 20;
  for (int i = 0; i < kSteps; ++i) {
    const std::int32_t tok = i;
    CHECK(m.step(false, &tok, 1, boundary.data(), boundary.size(), nullptr, 0, r) == Status::Ok);
  }
  CHECK(m.end() == Status::Ok);
  engine.join(); net.join();
  CHECK(wst == Status::Ok);

  const auto events = merge_rings({&master_ring, &net_ring, &engine_ring});
  CHECK(events.size() == kSteps * 7 - 0 || events.size() == kSteps * 7);   // 3 master + 2 net + 2 engine per step
  for (std::size_t i = 1; i < events.size(); ++i) CHECK(events[i].t_ns >= events[i - 1].t_ns);   // merged in time order

  // Per step: the orderings that must hold even though master and worker race on one host.
  std::map<std::uint64_t, std::map<std::uint16_t, std::uint64_t>> by_seq;
  for (const auto &e : events) by_seq[e.seq][e.phase] = e.t_ns;
  int complete = 0;
  for (const auto &[seq, ph] : by_seq) {
    auto t = [&](Phase x) { return ph.count(static_cast<std::uint16_t>(x)) ? ph.at(static_cast<std::uint16_t>(x)) : 0ull; };
    if (!t(Phase::MasterSubmit) || !t(Phase::WorkerEngineEnd)) continue;     // SESSION_BEGIN/END seqs have no step events
    ++complete;
    CHECK(t(Phase::MasterSubmit) <= t(Phase::WorkerStepRecv));
    CHECK(t(Phase::WorkerStepRecv) <= t(Phase::WorkerEngineBegin));
    CHECK(t(Phase::WorkerEngineBegin) <= t(Phase::WorkerEngineEnd));
    CHECK(t(Phase::WorkerEngineEnd) <= t(Phase::WorkerResultSent));
    CHECK(t(Phase::WorkerEngineEnd) <= t(Phase::MasterResultRecv));
  }
  CHECK(complete == kSteps);
  const PhaseStat compute = phase_duration(events, Phase::WorkerEngineBegin, Phase::WorkerEngineEnd);
  CHECK(compute.count == kSteps && compute.min_us >= 4900 && compute.p50_us < 50000);
  const PhaseStat rt = phase_duration(events, Phase::MasterSubmit, Phase::MasterResultRecv);
  CHECK(rt.count == kSteps && rt.min_us >= compute.min_us);
  std::printf("%s", phase_report(events).c_str());

  const std::string path = std::string(::getenv("TMPDIR") ? ::getenv("TMPDIR") : "/tmp") + "/zm_phase_test.csv";
  CHECK(write_phase_csv(path, events));
  std::ifstream in(path);
  std::string line; int lines = 0;
  std::getline(in, line); CHECK(line == "seq,session,phase,name,t_ns,aux");
  while (std::getline(in, line)) ++lines;
  CHECK(lines == static_cast<int>(events.size()));
  std::remove(path.c_str());
  CHECK(!write_phase_csv("/nonexistent-dir/x.csv", events));
}

}  // namespace

int main() {
  test_ring();
  test_report_math();
  test_traced_session();
  if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
  std::puts("cluster_phase_test: all passed");
  return 0;
}
