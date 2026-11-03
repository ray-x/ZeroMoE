// proactor.hpp -- single-threaded completion loop that drives the network coroutines
// (docs/design/cluster-pipeline.md, 5a: ACE Proactor / Reactor / Timer_Queue, as awaitables).
//
// One Proactor belongs to one thread (the net thread) and owns every coroutine started on it. Operations are
// initiated by `co_await` and complete by resuming the coroutine from the loop:
//
//   co_await p.wait_readable(fd, deadline)     readiness (epoll, one-shot)      -> Status Ok | Timeout
//   co_await p.wait_writable(fd, deadline)
//   co_await p.sleep_until(tp)                 timer
//   co_await p.pop(ring, out, deadline)        a descriptor from an SpscRing the engine thread fills
//
// Thread-safe entry points: stop(), wake(), post(). Everything else is loop-thread only. The ring waiters make the
// loop poll the ring each iteration (spin_us of busy polling before it sleeps in epoll); the producer calls wake()
// after pushing, which costs a relaxed load unless the loop is actually asleep.
//
// After warm-up an iteration allocates nothing: waiters live in the awaiting coroutine's frame, the ready queue,
// timer heap and fd table reuse their capacity, and coroutine frames come from FramePool.
#pragma once

#include "coro.hpp"
#include "spsc_ring.hpp"
#include "tcp_socket.hpp"

#include <atomic>
#include <chrono>
#include <coroutine>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace zeromoe::net {

class Proactor {
 public:
  Proactor();
  ~Proactor();
  Proactor(const Proactor &) = delete;
  Proactor &operator=(const Proactor &) = delete;

  // Runs the loop on the calling thread until stop(). `spin_us`: busy-poll window before sleeping while ring waiters
  // exist (0 = never spin).
  void run();
  void set_spin(std::chrono::microseconds spin) { spin_ = spin; }

  // Time source for every deadline and timer on this loop. Code that computes deadlines for coroutines on this loop must
  // use now() (not Clock::now()) so that virtual time works.
  Clock::time_point now() const { return virtual_ ? vnow_ : Clock::now(); }
  // Virtual time (tests): the clock only moves when the loop has nothing to do, and then jumps straight to the earliest
  // timer. A 60 s timeout costs microseconds of real time and the order of events is deterministic. Rules: call
  // before run(); the scenario must live on the loop thread (peers as coroutines, or sockets written synchronously by the
  // test). If another thread is computing a reply, the loop cannot know and will jump past its deadline.
  void use_virtual_time() { virtual_ = true; vnow_ = Clock::now(); }
  bool virtual_time() const { return virtual_; }
  void advance_virtual(Millis d) { vnow_ += d; }
  // Work another thread owes this loop (e.g. a command handed to the engine thread whose completion will be posted).
  // Virtual time never jumps while any is outstanding, so a reply that is only slow in real time cannot miss a deadline.
  void external_begin() { external_.fetch_add(1, std::memory_order_acq_rel); }
  void external_end() { external_.fetch_sub(1, std::memory_order_acq_rel); }
  void stop();              // thread-safe
  void wake();              // thread-safe; cheap when the loop is running
  void post(std::coroutine_handle<> h);  // thread-safe; resumes h on the loop thread
  void defer(std::coroutine_handle<> h) { ready_.push_back(h); }  // loop thread only: resume h on the next turn

  // Starts `t` on this loop (loop thread, or before run()).
  void spawn(Task<void> t) { detach(std::move(t)); }

  // Runs the loop until `t` completes, then returns its value. Other detached tasks may still be suspended.
  template <class T>
  T run_until_complete(Task<T> t);

  // Forget an fd before closing it so a reused fd number starts clean.
  void forget(int fd);

  // ---- awaitables --------------------------------------------------------------------------------
  struct Waiter {
    std::coroutine_handle<> h{};
    Status st = Status::Ok;
    Proactor *p = nullptr;
    std::uint32_t slot = kNoSlot;  // timer slot when a deadline is armed
    int fd = -1;
    std::uint8_t dir = 0;          // 1 = read, 2 = write (fd waiters)
    bool (*poll)(Waiter *) = nullptr;  // ring waiters: true when satisfied
    Clock::time_point deadline = Clock::time_point::max();
  };
  static constexpr std::uint32_t kNoSlot = 0xFFFFFFFFu;

  struct IoWait : Waiter {
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<> c) { h = c; p->arm_fd(this); }
    Status await_resume() const noexcept { return st; }
  };
  struct SleepWait : Waiter {
    bool await_ready() const noexcept { return deadline <= p->now(); }
    void await_suspend(std::coroutine_handle<> c) { h = c; p->arm_timer_only(this); }
    Status await_resume() const noexcept { return Status::Ok; }
  };
  template <class T, std::size_t N>
  struct PopWait : Waiter {
    SpscRing<T, N> *ring = nullptr;
    T *out = nullptr;
    bool ready_now = false;
    bool await_ready() noexcept { ready_now = ring->try_pop(*out); return ready_now; }
    void await_suspend(std::coroutine_handle<> c) { h = c; p->arm_poller(this); }
    Status await_resume() const noexcept { return ready_now ? Status::Ok : st; }
  };

  IoWait wait_readable(int fd, Clock::time_point deadline = Clock::time_point::max()) { return io(fd, 1, deadline); }
  IoWait wait_writable(int fd, Clock::time_point deadline = Clock::time_point::max()) { return io(fd, 2, deadline); }
  SleepWait sleep_until(Clock::time_point tp) {
    SleepWait w; w.p = this; w.deadline = tp; return w;
  }
  SleepWait sleep_for(Millis d) { return sleep_until(now() + d); }
  template <class T, std::size_t N>
  PopWait<T, N> pop(SpscRing<T, N> &ring, T &out, Clock::time_point deadline = Clock::time_point::max()) {
    PopWait<T, N> w;
    w.p = this; w.ring = &ring; w.out = &out; w.deadline = deadline;
    w.poll = [](Waiter *base) {
      auto *self = static_cast<PopWait<T, N> *>(base);
      if (!self->ring->try_pop(*self->out)) return false;
      self->ready_now = true;
      return true;
    };
    return w;
  }

  // Loop statistics, for tests and the phase timers.
  std::uint64_t iterations() const { return iterations_; }
  std::uint64_t epoll_waits() const { return epoll_waits_; }

 private:
  IoWait io(int fd, std::uint8_t dir, Clock::time_point deadline) {
    IoWait w; w.p = this; w.fd = fd; w.dir = dir; w.deadline = deadline; return w;
  }
  struct FdState { Waiter *in = nullptr; Waiter *out = nullptr; };
  // Timer slots. `heap_` is an indexed binary min-heap of slot numbers ordered by `at`; each slot knows its heap
  // position, so a wait that completes early removes its timer immediately and the heap never outgrows the number of
  // coroutines currently waiting (no stale entries, no growth after warm-up).
  struct Slot { Waiter *w = nullptr; Clock::time_point at{}; std::uint32_t pos = 0; };

  void arm_fd(Waiter *w);
  void arm_timer_only(Waiter *w);
  void arm_poller(Waiter *w);
  void arm_timer(Waiter *w);
  void epoll_arm(int fd, const FdState &st);
  void complete(Waiter *w, Status st);
  void detach_waiter(Waiter *w);
  void drain_posted();
  void poll_waiters();
  void fire_timers();
  void heap_swap(std::uint32_t i, std::uint32_t j);
  void heap_up(std::uint32_t i);
  void heap_down(std::uint32_t i);
  void heap_remove(std::uint32_t slot);
  void run_ready();

  int epfd_ = -1, evfd_ = -1;
  std::atomic<int> external_{0};
  bool virtual_ = false;
  Clock::time_point vnow_{};
  std::atomic<bool> stop_{false};
  std::atomic<bool> has_posted_{false};
  std::atomic<bool> sleeping_{false};
  std::chrono::microseconds spin_{0};
  std::unordered_map<int, FdState> fds_;
  std::vector<Slot> slots_;
  std::vector<std::uint32_t> free_slots_;
  std::vector<std::uint32_t> heap_;
  std::vector<Waiter *> pollers_;
  std::vector<std::coroutine_handle<>> ready_, ready_run_;
  std::mutex post_mu_;
  std::vector<std::coroutine_handle<>> posted_, posted_run_;
  std::uint64_t iterations_ = 0, epoll_waits_ = 0;
};

namespace detail {
template <class T>
Task<void> drive(Task<T> t, std::optional<T> *out, Proactor *p) {
  out->emplace(co_await std::move(t));
  p->stop();
}
inline Task<void> drive_void(Task<void> t, Proactor *p) {
  co_await std::move(t);
  p->stop();
}
}  // namespace detail

template <class T>
T Proactor::run_until_complete(Task<T> t) {
  if constexpr (std::is_void_v<T>) {
    spawn(detail::drive_void(std::move(t), this));
    run();
  } else {
    std::optional<T> result;
    spawn(detail::drive<T>(std::move(t), &result, this));
    run();
    return std::move(*result);
  }
}

}  // namespace zeromoe::net
