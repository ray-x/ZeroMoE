#include "phase_trace.hpp"

#include <map>
#include <numeric>
#include <tuple>

namespace zeromoe::net {

const char *phase_name(Phase p) {
  switch (p) {
    case Phase::MasterSubmit: return "master_submit";
    case Phase::MasterSent: return "master_sent";
    case Phase::MasterResultRecv: return "master_result_recv";
    case Phase::MasterCancelled: return "master_cancelled";
    case Phase::WorkerStepRecv: return "worker_step_recv";
    case Phase::WorkerEngineBegin: return "worker_engine_begin";
    case Phase::WorkerEngineEnd: return "worker_engine_end";
    case Phase::WorkerResultSent: return "worker_result_sent";
    case Phase::User0: return "user0";
    case Phase::User1: return "user1";
    case Phase::User2: return "user2";
    case Phase::User3: return "user3";
  }
  return "?";
}

PhaseStat phase_duration(const std::vector<PhaseEvent> &events, Phase from, Phase to) {
  using Key = std::tuple<std::uint32_t, std::uint64_t>;
  std::map<Key, std::uint64_t> start;
  std::vector<double> us;
  for (const PhaseEvent &e : events) {
    const Key k{e.session, e.seq};
    if (e.phase == static_cast<std::uint16_t>(from)) start.emplace(k, e.t_ns);   // keeps the first
  }
  std::map<Key, bool> done;
  for (const PhaseEvent &e : events) {
    if (e.phase != static_cast<std::uint16_t>(to)) continue;
    const Key k{e.session, e.seq};
    auto it = start.find(k);
    if (it == start.end() || done[k] || e.t_ns < it->second) continue;
    done[k] = true;
    us.push_back(static_cast<double>(e.t_ns - it->second) / 1000.0);
  }
  PhaseStat s;
  s.count = us.size();
  if (us.empty()) return s;
  std::sort(us.begin(), us.end());
  auto pct = [&](double p) { return us[static_cast<std::size_t>(p * static_cast<double>(us.size() - 1) + 0.5)]; };
  s.min_us = us.front(); s.max_us = us.back(); s.p50_us = pct(0.5); s.p99_us = pct(0.99);
  s.mean_us = std::accumulate(us.begin(), us.end(), 0.0) / static_cast<double>(us.size());
  return s;
}

std::string phase_report(const std::vector<PhaseEvent> &events) {
  struct Row { const char *name; Phase from, to; };
  static const Row rows[] = {
      {"master: submit -> sent (send call)", Phase::MasterSubmit, Phase::MasterSent},
      {"master: sent -> result (round trip)", Phase::MasterSent, Phase::MasterResultRecv},
      {"master: submit -> result (step total)", Phase::MasterSubmit, Phase::MasterResultRecv},
      {"worker: recv -> engine begin (queue)", Phase::WorkerStepRecv, Phase::WorkerEngineBegin},
      {"worker: engine begin -> end (handler)", Phase::WorkerEngineBegin, Phase::WorkerEngineEnd},
      {"worker: engine end -> result sent", Phase::WorkerEngineEnd, Phase::WorkerResultSent},
      {"worker: recv -> result sent (total)", Phase::WorkerStepRecv, Phase::WorkerResultSent},
      {"same-host: master sent -> worker recv", Phase::MasterSent, Phase::WorkerStepRecv},
      {"same-host: worker sent -> master recv", Phase::WorkerResultSent, Phase::MasterResultRecv},
  };
  std::string out;
  char line[200];
  std::snprintf(line, sizeof(line), "%-40s %7s %9s %9s %9s %9s %9s\n", "phase (us)", "n", "min", "p50", "p99", "max", "mean");
  out += line;
  for (const Row &r : rows) {
    const PhaseStat s = phase_duration(events, r.from, r.to);
    if (!s.count) continue;
    std::snprintf(line, sizeof(line), "%-40s %7zu %9.1f %9.1f %9.1f %9.1f %9.1f\n", r.name, s.count, s.min_us, s.p50_us,
                  s.p99_us, s.max_us, s.mean_us);
    out += line;
  }
  return out;
}

bool write_phase_csv(const std::string &path, const std::vector<PhaseEvent> &events) {
  std::FILE *f = std::fopen(path.c_str(), "w");
  if (!f) return false;
  std::fputs("seq,session,phase,name,t_ns,aux\n", f);
  for (const PhaseEvent &e : events)
    std::fprintf(f, "%llu,%u,%u,%s,%llu,%u\n", static_cast<unsigned long long>(e.seq), e.session, e.phase,
                 phase_name(static_cast<Phase>(e.phase)), static_cast<unsigned long long>(e.t_ns), e.aux);
  return std::fclose(f) == 0;
}

}  // namespace zeromoe::net
