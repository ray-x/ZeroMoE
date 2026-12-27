#pragma once

#include <sched.h>

#include <atomic>
#include <functional>
#include <thread>
#include <utility>

namespace zeromoe::graph {

// Submits a compute graph on its own thread, one at a time. The caller meanwhile serves the CPU
// side of that graph, which a submission blocked behind the GPU could not do.
class GraphLauncher {
 public:
  GraphLauncher() : thread_([this] { loop(); }) {}
  ~GraphLauncher() {
    state_.store(kStop, std::memory_order_release);
    state_.notify_all();
    thread_.join();
  }
  GraphLauncher(const GraphLauncher &) = delete;
  GraphLauncher &operator=(const GraphLauncher &) = delete;

  void start(std::function<bool()> submit) {
    submit_ = std::move(submit);
    state_.store(kSubmit, std::memory_order_release);
    state_.notify_all();
  }

  // Returns what the function passed to start() returned.
  bool wait() {
    state_.wait(kSubmit, std::memory_order_acquire);
    return ok_;
  }

 private:
  enum State : int { kIdle, kSubmit, kStop };

  void loop() {
    // The thread that computes experts may be pinned to one core; do not share it.
    cpu_set_t all;
    CPU_ZERO(&all);
    for (int c = 0; c < CPU_SETSIZE; ++c) CPU_SET(c, &all);
    sched_setaffinity(0, sizeof(all), &all);
    for (;;) {
      state_.wait(kIdle, std::memory_order_acquire);
      if (state_.load(std::memory_order_acquire) == kStop) return;
      ok_ = submit_();
      int expected = kSubmit;
      state_.compare_exchange_strong(expected, kIdle, std::memory_order_acq_rel);
      state_.notify_all();
    }
  }

  std::atomic<int> state_{kIdle};
  bool ok_ = false;
  std::function<bool()> submit_;
  std::thread thread_;  // last: starts after the members above exist
};

}  // namespace zeromoe::graph
