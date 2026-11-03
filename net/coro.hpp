// coro.hpp -- C++20 coroutine primitives for the network thread (docs/design/cluster-pipeline.md, 5a).
//
//   FramePool  coroutine frames come from per-thread size-class free lists, so after warm-up creating and
//              destroying a coroutine allocates nothing (the data plane must not allocate).
//   Task<T>    lazy, move-only, symmetric-transfer coroutine. `co_await task` runs it and yields its result.
//   detach()   starts a Task<void> that owns itself and frees its frame when it finishes.
//
// Exceptions are not part of the cluster code's error model (Status codes are); one escaping a coroutine is a bug
// and aborts with a message. Only host .cpp files include this header, never CUDA translation units.
#pragma once

#include <coroutine>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <new>
#include <optional>
#include <utility>

namespace zeromoe::net {

class FramePool {
 public:
  static constexpr std::size_t kGranule = 64, kClasses = 64;  // blocks up to 4 KiB are pooled
  static void *allocate(std::size_t n) {
    if (n == 0 || n > kGranule * kClasses) return ::operator new(n);
    const std::size_t cls = (n + kGranule - 1) / kGranule;
    State &s = state();
    if (void *p = s.heads[cls]) {
      s.heads[cls] = *static_cast<void **>(p);
      return p;
    }
    return ::operator new(cls * kGranule);
  }
  static void deallocate(void *p, std::size_t n) noexcept {
    if (!p) return;
    if (n == 0 || n > kGranule * kClasses) { ::operator delete(p); return; }
    const std::size_t cls = (n + kGranule - 1) / kGranule;
    State &s = state();
    *static_cast<void **>(p) = s.heads[cls];
    s.heads[cls] = p;
  }

 private:
  struct State {
    void *heads[kClasses + 1] = {};
    ~State() {
      for (void *&h : heads)
        while (h) { void *next = *static_cast<void **>(h); ::operator delete(h); h = next; }
    }
  };
  static State &state() { thread_local State s; return s; }
};

namespace detail {

struct PromiseBase {
  std::coroutine_handle<> continuation{};
  static void *operator new(std::size_t n) { return FramePool::allocate(n); }
  static void operator delete(void *p, std::size_t n) noexcept { FramePool::deallocate(p, n); }
  std::suspend_always initial_suspend() const noexcept { return {}; }
  struct Final {
    bool await_ready() const noexcept { return false; }
    template <class P>
    std::coroutine_handle<> await_suspend(std::coroutine_handle<P> h) const noexcept {
      auto c = h.promise().continuation;
      return c ? c : std::noop_coroutine();
    }
    void await_resume() const noexcept {}
  };
  Final final_suspend() const noexcept { return {}; }
  [[noreturn]] void unhandled_exception() const noexcept {
    std::fputs("fatal: an exception escaped a cluster coroutine\n", stderr);
    std::abort();
  }
};

}  // namespace detail

template <class T = void>
class [[nodiscard]] Task;

template <class T>
class [[nodiscard]] Task {
 public:
  struct promise_type : detail::PromiseBase {
    std::optional<T> value;
    Task get_return_object() noexcept { return Task(std::coroutine_handle<promise_type>::from_promise(*this)); }
    void return_value(T v) { value.emplace(std::move(v)); }
  };
  using Handle = std::coroutine_handle<promise_type>;

  Task() = default;
  Task(Task &&o) noexcept : h_(std::exchange(o.h_, {})) {}
  Task &operator=(Task &&o) noexcept {
    if (this != &o) { reset(); h_ = std::exchange(o.h_, {}); }
    return *this;
  }
  Task(const Task &) = delete;
  Task &operator=(const Task &) = delete;
  ~Task() { reset(); }

  struct Awaiter {
    Handle h;
    bool await_ready() const noexcept { return false; }
    std::coroutine_handle<> await_suspend(std::coroutine_handle<> c) noexcept {
      h.promise().continuation = c;
      return h;
    }
    T await_resume() { return std::move(*h.promise().value); }
  };
  Awaiter operator co_await() && noexcept { return Awaiter{h_}; }

  bool done() const noexcept { return !h_ || h_.done(); }
  Handle handle() const noexcept { return h_; }

 private:
  explicit Task(Handle h) noexcept : h_(h) {}
  void reset() noexcept { if (h_) { h_.destroy(); h_ = {}; } }
  Handle h_{};
};

template <>
class [[nodiscard]] Task<void> {
 public:
  struct promise_type : detail::PromiseBase {
    Task get_return_object() noexcept { return Task(std::coroutine_handle<promise_type>::from_promise(*this)); }
    void return_void() const noexcept {}
  };
  using Handle = std::coroutine_handle<promise_type>;

  Task() = default;
  Task(Task &&o) noexcept : h_(std::exchange(o.h_, {})) {}
  Task &operator=(Task &&o) noexcept {
    if (this != &o) { reset(); h_ = std::exchange(o.h_, {}); }
    return *this;
  }
  Task(const Task &) = delete;
  Task &operator=(const Task &) = delete;
  ~Task() { reset(); }

  struct Awaiter {
    Handle h;
    bool await_ready() const noexcept { return false; }
    std::coroutine_handle<> await_suspend(std::coroutine_handle<> c) noexcept {
      h.promise().continuation = c;
      return h;
    }
    void await_resume() const noexcept {}
  };
  Awaiter operator co_await() && noexcept { return Awaiter{h_}; }

  bool done() const noexcept { return !h_ || h_.done(); }
  Handle handle() const noexcept { return h_; }

 private:
  explicit Task(Handle h) noexcept : h_(h) {}
  void reset() noexcept { if (h_) { h_.destroy(); h_ = {}; } }
  Handle h_{};
};

// Fire-and-forget: starts immediately on the calling thread, runs until its first suspension, and frees its own
// frame when it completes. The wrapped task's frame is released with it.
struct Detached {
  struct promise_type {
    static void *operator new(std::size_t n) { return FramePool::allocate(n); }
    static void operator delete(void *p, std::size_t n) noexcept { FramePool::deallocate(p, n); }
    Detached get_return_object() const noexcept { return {}; }
    std::suspend_never initial_suspend() const noexcept { return {}; }
    std::suspend_never final_suspend() const noexcept { return {}; }
    void return_void() const noexcept {}
    [[noreturn]] void unhandled_exception() const noexcept {
      std::fputs("fatal: an exception escaped a detached cluster coroutine\n", stderr);
      std::abort();
    }
  };
};

inline Detached detach(Task<void> t) { co_await std::move(t); }

}  // namespace zeromoe::net
