#include "proactor.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <unistd.h>

namespace zeromoe::net {

Proactor::Proactor() {
  epfd_ = ::epoll_create1(EPOLL_CLOEXEC);
  evfd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (epfd_ < 0 || evfd_ < 0) {
    std::fputs("fatal: cannot create epoll/eventfd for the cluster proactor\n", stderr);
    std::abort();
  }
  epoll_event ev{};
  ev.events = EPOLLIN;
  ev.data.fd = evfd_;
  ::epoll_ctl(epfd_, EPOLL_CTL_ADD, evfd_, &ev);
  ready_.reserve(64);
  ready_run_.reserve(64);
  heap_.reserve(64);
  slots_.reserve(64);
  free_slots_.reserve(64);
  pollers_.reserve(8);
  posted_.reserve(16);
  posted_run_.reserve(16);
}

Proactor::~Proactor() {
  if (epfd_ >= 0) ::close(epfd_);
  if (evfd_ >= 0) ::close(evfd_);
}

void Proactor::stop() {
  stop_.store(true, std::memory_order_seq_cst);
  const std::uint64_t one = 1;
  (void)!::write(evfd_, &one, sizeof(one));
}

void Proactor::wake() {
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (sleeping_.load(std::memory_order_relaxed)) {
    const std::uint64_t one = 1;
    (void)!::write(evfd_, &one, sizeof(one));
  }
}

void Proactor::post(std::coroutine_handle<> h) {
  {
    std::lock_guard<std::mutex> g(post_mu_);
    posted_.push_back(h);
    has_posted_.store(true, std::memory_order_release);
  }
  wake();
}

void Proactor::drain_posted() {
  if (!has_posted_.load(std::memory_order_acquire)) return;
  {
    std::lock_guard<std::mutex> g(post_mu_);
    posted_run_.swap(posted_);
    has_posted_.store(false, std::memory_order_relaxed);
  }
  for (auto h : posted_run_) ready_.push_back(h);
  posted_run_.clear();
}

void Proactor::forget(int fd) {
  fds_.erase(fd);
  ::epoll_ctl(epfd_, EPOLL_CTL_DEL, fd, nullptr);
}

void Proactor::heap_swap(std::uint32_t i, std::uint32_t j) {
  std::swap(heap_[i], heap_[j]);
  slots_[heap_[i]].pos = i;
  slots_[heap_[j]].pos = j;
}

void Proactor::heap_up(std::uint32_t i) {
  while (i > 0) {
    const std::uint32_t parent = (i - 1) / 2;
    if (slots_[heap_[parent]].at <= slots_[heap_[i]].at) break;
    heap_swap(i, parent);
    i = parent;
  }
}

void Proactor::heap_down(std::uint32_t i) {
  const std::uint32_t n = static_cast<std::uint32_t>(heap_.size());
  for (;;) {
    std::uint32_t smallest = i;
    const std::uint32_t l = 2 * i + 1, r = l + 1;
    if (l < n && slots_[heap_[l]].at < slots_[heap_[smallest]].at) smallest = l;
    if (r < n && slots_[heap_[r]].at < slots_[heap_[smallest]].at) smallest = r;
    if (smallest == i) return;
    heap_swap(i, smallest);
    i = smallest;
  }
}

void Proactor::heap_remove(std::uint32_t slot) {
  const std::uint32_t i = slots_[slot].pos;
  const std::uint32_t last = static_cast<std::uint32_t>(heap_.size()) - 1;
  if (i != last) {
    heap_swap(i, last);
    heap_.pop_back();
    heap_up(i);
    heap_down(slots_[heap_[i]].pos);   // the moved entry may need to go either way
  } else {
    heap_.pop_back();
  }
}

void Proactor::arm_timer(Waiter *w) {
  if (w->deadline == Clock::time_point::max()) return;
  std::uint32_t slot;
  if (!free_slots_.empty()) { slot = free_slots_.back(); free_slots_.pop_back(); }
  else { slot = static_cast<std::uint32_t>(slots_.size()); slots_.push_back({}); }
  slots_[slot].w = w;
  slots_[slot].at = w->deadline;
  slots_[slot].pos = static_cast<std::uint32_t>(heap_.size());
  heap_.push_back(slot);
  heap_up(slots_[slot].pos);
  w->slot = slot;
}

void Proactor::arm_timer_only(Waiter *w) { arm_timer(w); }

void Proactor::arm_poller(Waiter *w) {
  pollers_.push_back(w);
  arm_timer(w);
}

void Proactor::epoll_arm(int fd, const FdState &st) {
  epoll_event ev{};
  ev.events = EPOLLONESHOT | (st.in ? EPOLLIN : 0u) | (st.out ? EPOLLOUT : 0u);
  ev.data.fd = fd;
  if (::epoll_ctl(epfd_, EPOLL_CTL_MOD, fd, &ev) != 0 && errno == ENOENT)
    ::epoll_ctl(epfd_, EPOLL_CTL_ADD, fd, &ev);
}

void Proactor::arm_fd(Waiter *w) {
  FdState &st = fds_[w->fd];
  Waiter *&slot = w->dir == 1 ? st.in : st.out;
  if (slot) {  // two coroutines waiting for the same direction of one fd: a bug in the caller
    w->st = Status::Protocol;
    ready_.push_back(w->h);
    return;
  }
  slot = w;
  arm_timer(w);
  epoll_arm(w->fd, st);
}

void Proactor::detach_waiter(Waiter *w) {
  if (w->slot != kNoSlot) {
    heap_remove(w->slot);
    slots_[w->slot].w = nullptr;
    free_slots_.push_back(w->slot);
    w->slot = kNoSlot;
  }
  if (w->fd >= 0) {
    if (auto it = fds_.find(w->fd); it != fds_.end()) {
      if (it->second.in == w) it->second.in = nullptr;
      if (it->second.out == w) it->second.out = nullptr;
    }
  }
  if (w->poll) {
    for (std::size_t i = 0; i < pollers_.size(); ++i)
      if (pollers_[i] == w) { pollers_[i] = pollers_.back(); pollers_.pop_back(); break; }
  }
}

void Proactor::complete(Waiter *w, Status st) {
  detach_waiter(w);
  w->st = st;
  ready_.push_back(w->h);
}

void Proactor::poll_waiters() {
  for (std::size_t i = pollers_.size(); i-- > 0;) {
    if (i >= pollers_.size()) continue;
    Waiter *w = pollers_[i];
    if (w->poll(w)) complete(w, Status::Ok);
  }
}

void Proactor::fire_timers() {
  if (heap_.empty()) return;
  const auto now = this->now();
  while (!heap_.empty() && slots_[heap_[0]].at <= now) complete(slots_[heap_[0]].w, Status::Timeout);
}

void Proactor::run_ready() {
  while (!ready_.empty()) {
    ready_run_.swap(ready_);
    for (auto h : ready_run_) h.resume();
    ready_run_.clear();
  }
}

void Proactor::run() {
  std::array<epoll_event, 32> evs;
  while (!stop_.load(std::memory_order_acquire)) {
    ++iterations_;
    drain_posted();
    poll_waiters();
    fire_timers();
    run_ready();
    if (stop_.load(std::memory_order_acquire)) break;

    // Busy-poll window: only while a ring waiter exists, so an idle loop never burns a core.
    if (!pollers_.empty() && spin_.count() > 0) {
      const auto spin_end = Clock::now() + spin_;
      unsigned n = 0;
      while (Clock::now() < spin_end && !stop_.load(std::memory_order_relaxed)) {
        poll_waiters();
        if (!ready_.empty() || has_posted_.load(std::memory_order_relaxed)) break;
        if ((++n & 63u) == 0) {
          const int r = ::epoll_wait(epfd_, evs.data(), static_cast<int>(evs.size()), 0);
          ++epoll_waits_;
          if (r > 0) {
            // Put the events back for the sleeping path below by handling them now.
            for (int i = 0; i < r; ++i) {
              const int fd = evs[static_cast<std::size_t>(i)].data.fd;
              if (fd == evfd_) { std::uint64_t v; (void)!::read(evfd_, &v, sizeof(v)); continue; }
              auto it = fds_.find(fd);
              if (it == fds_.end()) continue;
              FdState &st = it->second;
              const std::uint32_t e = evs[static_cast<std::size_t>(i)].events;
              if ((e & (EPOLLIN | EPOLLHUP | EPOLLERR)) && st.in) complete(st.in, Status::Ok);
              if ((e & (EPOLLOUT | EPOLLHUP | EPOLLERR)) && st.out) complete(st.out, Status::Ok);
              if (st.in || st.out) epoll_arm(fd, st);
            }
            break;
          }
        }
      }
      if (!ready_.empty()) continue;
    }

    // Sleep. Announce it, then re-check everything a producer could have changed before we announced.
    int timeout_ms = -1;
    if (virtual_) {
      timeout_ms = heap_.empty() ? -1 : (external_.load(std::memory_order_acquire) > 0 ? 1 : 0);
    } else if (!heap_.empty()) {
      const auto delta = std::chrono::duration_cast<std::chrono::microseconds>(slots_[heap_[0]].at - Clock::now());
      timeout_ms = delta.count() <= 0 ? 0 : static_cast<int>((delta.count() + 999) / 1000);
    }
    sleeping_.store(true, std::memory_order_seq_cst);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (stop_.load(std::memory_order_acquire) || has_posted_.load(std::memory_order_acquire)) {
      sleeping_.store(false, std::memory_order_relaxed);
      continue;
    }
    poll_waiters();
    if (!ready_.empty()) { sleeping_.store(false, std::memory_order_relaxed); continue; }
    const int r = ::epoll_wait(epfd_, evs.data(), static_cast<int>(evs.size()), timeout_ms);
    ++epoll_waits_;
    sleeping_.store(false, std::memory_order_relaxed);
    if (virtual_ && r == 0 && !heap_.empty() && external_.load(std::memory_order_acquire) == 0) vnow_ = std::max(vnow_, slots_[heap_[0]].at);
    for (int i = 0; i < r; ++i) {
      const int fd = evs[static_cast<std::size_t>(i)].data.fd;
      if (fd == evfd_) { std::uint64_t v; (void)!::read(evfd_, &v, sizeof(v)); continue; }
      auto it = fds_.find(fd);
      if (it == fds_.end()) continue;
      FdState &st = it->second;
      const std::uint32_t e = evs[static_cast<std::size_t>(i)].events;
      if ((e & (EPOLLIN | EPOLLHUP | EPOLLERR)) && st.in) complete(st.in, Status::Ok);
      if ((e & (EPOLLOUT | EPOLLHUP | EPOLLERR)) && st.out) complete(st.out, Status::Ok);
      if (st.in || st.out) epoll_arm(fd, st);  // one-shot interest was consumed; keep the other direction armed
    }
  }
  stop_.store(false, std::memory_order_relaxed);
  run_ready();
}

}  // namespace zeromoe::net
