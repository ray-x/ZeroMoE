// phase_trace.hpp -- per-phase timestamps for the cluster data plane (docs/design/cluster-pipeline.md, 5a, "measure by
// counters"). A PhaseRing is a preallocated ring of plain 24-byte events with ONE writer thread; recording is a clock read
// and three stores, no allocation, no lock. Read it after the writers have stopped (end of a run).
//
// Each thread that records owns its ring (shared-nothing); a report merges them. Timestamps are CLOCK_MONOTONIC of the
// recording host, so events from two hosts must not be subtracted; on one host (loopback) they can. Cross-host numbers
// come from the durations the worker puts in RESULT (us_h2d / us_compute / us_head).
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace zeromoe::net {

enum class Phase : std::uint16_t {
  MasterSubmit = 1,    // submit() entered
  MasterSent,          // step frame fully handed to the kernel
  MasterResultRecv,    // RESULT frame for the step received (aux = 0 ok)
  MasterCancelled,     // collect() ended with Cancelled
  WorkerStepRecv,      // step payload fully received and checked
  WorkerEngineBegin,   // engine thread starts the handler
  WorkerEngineEnd,     // handler returned (aux = 0 ok, 1 cancelled, 2 failed)
  WorkerResultSent,    // RESULT frame handed to the kernel
  User0 = 100,         // free for callers (D2H done, H2D done, ...)
  User1, User2, User3,
};

const char *phase_name(Phase p);

struct PhaseEvent {
  std::uint64_t t_ns = 0;     // CLOCK_MONOTONIC, nanoseconds
  std::uint64_t seq = 0;      // frame sequence number (ties a step's events together across rings)
  std::uint32_t session = 0;
  std::uint16_t phase = 0;
  std::uint16_t aux = 0;
};
static_assert(sizeof(PhaseEvent) == 24);

inline std::uint64_t phase_now_ns() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

class PhaseRing {
 public:
  // capacity is rounded up to a power of two; the oldest events are overwritten when it wraps (dropped() counts them).
  explicit PhaseRing(std::size_t capacity = 1u << 14)
      : mask_(std::bit_ceil(std::max<std::size_t>(capacity, 2)) - 1), buf_(new PhaseEvent[mask_ + 1]) {}
  PhaseRing(const PhaseRing &) = delete;
  PhaseRing &operator=(const PhaseRing &) = delete;

  // Writer thread only.
  void record(Phase p, std::uint64_t seq, std::uint32_t session = 0, std::uint16_t aux = 0) noexcept {
    const std::uint64_t n = head_.load(std::memory_order_relaxed);
    PhaseEvent &e = buf_[n & mask_];
    e.t_ns = phase_now_ns();
    e.seq = seq;
    e.session = session;
    e.phase = static_cast<std::uint16_t>(p);
    e.aux = aux;
    head_.store(n + 1, std::memory_order_release);
  }

  std::size_t capacity() const { return mask_ + 1; }
  std::uint64_t recorded() const { return head_.load(std::memory_order_acquire); }
  std::uint64_t dropped() const { const auto n = recorded(); return n > capacity() ? n - capacity() : 0; }
  void clear() { head_.store(0, std::memory_order_release); }

  // Oldest first. Call only when the writer is quiescent.
  void append_to(std::vector<PhaseEvent> &out) const {
    const std::uint64_t n = recorded();
    const std::uint64_t first = n > capacity() ? n - capacity() : 0;
    for (std::uint64_t i = first; i < n; ++i) out.push_back(buf_[i & mask_]);
  }

 private:
  const std::size_t mask_;
  std::unique_ptr<PhaseEvent[]> buf_;
  std::atomic<std::uint64_t> head_{0};
};

// ---- reporting (offline; allocates freely) ---------------------------------------------------------------------------

inline std::vector<PhaseEvent> merge_rings(std::initializer_list<const PhaseRing *> rings) {
  std::vector<PhaseEvent> all;
  for (const PhaseRing *r : rings) if (r) r->append_to(all);
  std::stable_sort(all.begin(), all.end(), [](const PhaseEvent &a, const PhaseEvent &b) { return a.t_ns < b.t_ns; });
  return all;
}

struct PhaseStat {
  std::size_t count = 0;
  double min_us = 0, p50_us = 0, p99_us = 0, max_us = 0, mean_us = 0;
};

// Durations from the first `from` event to the first `to` event of the same (session, seq), over all steps that have both.
PhaseStat phase_duration(const std::vector<PhaseEvent> &events, Phase from, Phase to);
// A text table of the standard transitions (only rows that have data).
std::string phase_report(const std::vector<PhaseEvent> &events);
// seq,session,phase,name,t_ns,aux per line, in time order. false if the file cannot be written.
bool write_phase_csv(const std::string &path, const std::vector<PhaseEvent> &events);

}  // namespace zeromoe::net
