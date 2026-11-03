// coro_sync.hpp -- synchronization between coroutines on ONE Proactor thread. No atomics, no locks: everything runs on
// the loop thread and interleaves only at `co_await`. Waiters live in the awaiting coroutine's frame (no allocation),
// and wake-ups go through the loop's ready queue so an unlock never runs the next waiter on the unlocker's stack.
#pragma once

#include "proactor.hpp"

namespace zeromoe::net {

// FIFO mutex: serializes multi-step operations (e.g. one frame = header + payload writes) across coroutines.
class AsyncMutex {
 public:
  explicit AsyncMutex(Proactor &p) : p_(p) {}
  AsyncMutex(const AsyncMutex &) = delete;
  AsyncMutex &operator=(const AsyncMutex &) = delete;

  struct Node { Node *next = nullptr; std::coroutine_handle<> h{}; };
  struct LockAwaiter : Node {
    AsyncMutex &m;
    explicit LockAwaiter(AsyncMutex &mu) : m(mu) {}
    bool await_ready() noexcept {
      if (!m.locked_) { m.locked_ = true; return true; }
      return false;
    }
    void await_suspend(std::coroutine_handle<> c) noexcept {
      h = c;
      if (m.tail_) m.tail_->next = this; else m.head_ = this;
      m.tail_ = this;
    }
    void await_resume() const noexcept {}   // the lock was handed over by unlock()
  };
  LockAwaiter lock() { return LockAwaiter(*this); }
  void unlock() {
    if (Node *n = head_) {
      head_ = n->next;
      if (!head_) tail_ = nullptr;
      p_.defer(n->h);   // ownership passes to the waiter; locked_ stays true
    } else {
      locked_ = false;
    }
  }
  bool locked() const { return locked_; }

 private:
  Proactor &p_;
  bool locked_ = false;
  Node *head_ = nullptr, *tail_ = nullptr;
};

// One-shot event with a single waiter.
class AsyncEvent {
 public:
  explicit AsyncEvent(Proactor &p) : p_(p) {}
  struct Awaiter {
    AsyncEvent &e;
    bool await_ready() const noexcept { return e.set_; }
    void await_suspend(std::coroutine_handle<> c) noexcept { e.waiter_ = c; }
    void await_resume() const noexcept {}
  };
  Awaiter wait() { return Awaiter{*this}; }
  void set() {
    set_ = true;
    if (waiter_) { auto h = waiter_; waiter_ = {}; p_.defer(h); }
  }
  bool is_set() const { return set_; }

 private:
  Proactor &p_;
  bool set_ = false;
  std::coroutine_handle<> waiter_{};
};

}  // namespace zeromoe::net
