// uring.hpp -- a small raw-syscall io_uring ring for the cluster network thread (no liburing, no engine headers; the
// engine's own ring in memory/io_uring_backend.hpp is specialised for batched file reads and drags in engine headers).
// One ring belongs to one thread. Linux only; init() fails cleanly elsewhere or when the kernel/policy forbids it, and
// callers fall back to the epoll path.
#pragma once

#include <cstdint>
#include <string>

#if defined(__linux__)
#include <linux/io_uring.h>
#else
struct io_uring_sqe;
struct io_uring_cqe;
#endif

namespace zeromoe::net {

class UringRing {
 public:
  struct Options {
    unsigned entries = 256;       // SQ entries (CQ gets twice as many)
    bool sqpoll = false;          // a kernel thread polls the SQ: no submit syscall, but it burns a core while busy
    unsigned sq_idle_ms = 1;      // SQPOLL thread sleeps after this much idleness
  };

  UringRing() = default;
  UringRing(const UringRing &) = delete;
  UringRing &operator=(const UringRing &) = delete;
  ~UringRing() { close(); }

  bool init(const Options &o, std::string *error);
  void close();
  bool valid() const { return fd_ >= 0; }
  int fd() const { return fd_; }
  bool sqpoll() const { return sqpoll_; }
  // Kernel advertises the opcode (IORING_REGISTER_PROBE).
  bool supports(unsigned opcode) const { return opcode < 256 && ops_[opcode]; }

  // Next free SQE (zeroed) or nullptr when the SQ is full; call submit() and ask again.
  io_uring_sqe *get_sqe();
  // Hands queued SQEs to the kernel. false on a fatal error (text in last_error()).
  bool submit();
  unsigned queued() const { return queued_; }

  // Drains completed entries: fn(user_data, res, flags).
  template <class F>
  unsigned reap(F &&fn) {
    if (fd_ < 0) return 0;
    unsigned head = *cq_head_;
    const unsigned tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
    unsigned n = 0;
    while (head != tail) {
      const io_uring_cqe &c = cqes_[head & cq_mask_];
      fn(c.user_data, c.res, c.flags);
      ++head;
      ++n;
    }
    if (n) __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
    return n;
  }
  const std::string &last_error() const { return err_; }

 private:
  int fd_ = -1;
  bool sqpoll_ = false;
  unsigned entries_ = 0, sq_mask_ = 0, cq_mask_ = 0;
  unsigned queued_ = 0;       // SQEs filled but not yet published
  unsigned local_tail_ = 0;   // tail including queued entries
  void *sq_ptr_ = nullptr, *cq_ptr_ = nullptr;
  std::size_t sq_sz_ = 0, cq_sz_ = 0, sqes_sz_ = 0;
  unsigned *sq_head_ = nullptr, *sq_tail_ = nullptr, *sq_flags_ = nullptr, *sq_array_ = nullptr;
  unsigned *cq_head_ = nullptr, *cq_tail_ = nullptr;
  io_uring_sqe *sqes_ = nullptr;
  io_uring_cqe *cqes_ = nullptr;
  bool ops_[256] = {};
  std::string err_;
};

}  // namespace zeromoe::net
