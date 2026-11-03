// spsc_ring.hpp -- bounded lock-free single-producer/single-consumer ring (the "shared-nothing" hand-off).
//
// Ownership rule: exactly one thread pushes and exactly one thread pops. Nothing else is shared between
// the two threads, which is what lets the hot path run without a lock (docs/design/cluster-pipeline.md,
// "Communication architecture"). T must be trivially copyable: rings carry small descriptors (slot
// indices, status words), never tensor bytes.
//
// Waiting: try_push/try_pop never block. pop_wait/push_wait spin for a bounded time, then sleep on a
// semaphore that the other side signals only when it saw the sleeper flag, so an idle ring costs no
// syscalls and a hot ring never touches the kernel.
#pragma once

#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <semaphore>
#include <type_traits>

namespace zeromoe::net {

inline constexpr std::size_t kCacheLine = 64;

struct WaitPolicy {
  std::chrono::microseconds spin{50};                       // busy-poll window before sleeping
  std::chrono::steady_clock::time_point deadline =          // absolute; max() = wait forever
      std::chrono::steady_clock::time_point::max();
};

template <class T, std::size_t N>
  requires(std::has_single_bit(N) && N >= 2 && std::is_trivially_copyable_v<T>)
class SpscRing {
 public:
  SpscRing() = default;
  SpscRing(const SpscRing &) = delete;
  SpscRing &operator=(const SpscRing &) = delete;

  static constexpr std::size_t capacity() { return N; }

  // ---- producer thread ----
  bool try_push(const T &v) noexcept {
    const std::uint64_t t = prod_.tail.load(std::memory_order_relaxed);
    if (t - prod_.head_cache >= N) {
      prod_.head_cache = cons_.head.load(std::memory_order_acquire);
      if (t - prod_.head_cache >= N) return false;
    }
    buf_[t & (N - 1)] = v;
    prod_.tail.store(t + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cons_.sleeping.load(std::memory_order_relaxed)) cons_.sem.release();
    return true;
  }

  // Waits for space. false on deadline.
  bool push_wait(const T &v, const WaitPolicy &w = {}) noexcept {
    if (try_push(v)) return true;
    const auto spin_end = std::chrono::steady_clock::now() + w.spin;
    while (std::chrono::steady_clock::now() < spin_end) {
      if (try_push(v)) return true;
    }
    for (;;) {
      prod_.sleeping.store(true, std::memory_order_seq_cst);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      if (try_push(v)) { prod_.sleeping.store(false, std::memory_order_relaxed); return true; }
      const bool woke = prod_.sem.try_acquire_until(w.deadline);
      prod_.sleeping.store(false, std::memory_order_relaxed);
      if (try_push(v)) return true;
      if (!woke && std::chrono::steady_clock::now() >= w.deadline) return false;
    }
  }

  // ---- consumer thread ----
  bool try_pop(T &out) noexcept {
    const std::uint64_t h = cons_.head.load(std::memory_order_relaxed);
    if (h == cons_.tail_cache) {
      cons_.tail_cache = prod_.tail.load(std::memory_order_acquire);
      if (h == cons_.tail_cache) return false;
    }
    out = buf_[h & (N - 1)];
    cons_.head.store(h + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (prod_.sleeping.load(std::memory_order_relaxed)) prod_.sem.release();
    return true;
  }

  // Waits for an item. false on deadline.
  bool pop_wait(T &out, const WaitPolicy &w = {}) noexcept {
    if (try_pop(out)) return true;
    const auto spin_end = std::chrono::steady_clock::now() + w.spin;
    while (std::chrono::steady_clock::now() < spin_end) {
      if (try_pop(out)) return true;
    }
    for (;;) {
      cons_.sleeping.store(true, std::memory_order_seq_cst);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      if (try_pop(out)) { cons_.sleeping.store(false, std::memory_order_relaxed); return true; }
      const bool woke = cons_.sem.try_acquire_until(w.deadline);
      cons_.sleeping.store(false, std::memory_order_relaxed);
      if (try_pop(out)) return true;
      if (!woke && std::chrono::steady_clock::now() >= w.deadline) return false;
    }
  }

  // Racy by nature (either side may move); for stats and tests only.
  std::size_t size_approx() const noexcept {
    return static_cast<std::size_t>(prod_.tail.load(std::memory_order_relaxed) -
                                    cons_.head.load(std::memory_order_relaxed));
  }

 private:
  // Each side's hot variables share one cache line with its private cache of the other side's index.
  struct alignas(kCacheLine) Prod {
    std::atomic<std::uint64_t> tail{0};
    std::uint64_t head_cache = 0;
    std::atomic<bool> sleeping{false};
    std::counting_semaphore<1 << 20> sem{0};
  };
  struct alignas(kCacheLine) Cons {
    std::atomic<std::uint64_t> head{0};
    std::uint64_t tail_cache = 0;
    std::atomic<bool> sleeping{false};
    std::counting_semaphore<1 << 20> sem{0};
  };
  Prod prod_;
  Cons cons_;
  alignas(kCacheLine) T buf_[N]{};
};

}  // namespace zeromoe::net
