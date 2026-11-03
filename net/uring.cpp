#include "uring.hpp"

#include <cerrno>
#include <cstring>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace zeromoe::net {

#if defined(__linux__)

namespace {
int sys_setup(unsigned entries, io_uring_params *p) { return static_cast<int>(::syscall(__NR_io_uring_setup, entries, p)); }
int sys_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
  return static_cast<int>(::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}
int sys_register(int fd, unsigned opcode, void *arg, unsigned nr) {
  return static_cast<int>(::syscall(__NR_io_uring_register, fd, opcode, arg, nr));
}
template <class T>
T *at(void *base, unsigned off) { return reinterpret_cast<T *>(static_cast<char *>(base) + off); }
}  // namespace

bool UringRing::init(const Options &o, std::string *error) {
  close();
  io_uring_params p;
  std::memset(&p, 0, sizeof(p));
  if (o.sqpoll) {
    p.flags |= IORING_SETUP_SQPOLL;
    p.sq_thread_idle = o.sq_idle_ms;
  }
  const int fd = sys_setup(o.entries, &p);
  if (fd < 0) {
    err_ = std::string("io_uring_setup: ") + std::strerror(errno);
    if (error) *error = err_;
    return false;
  }
  fd_ = fd;
  sqpoll_ = o.sqpoll;
  entries_ = p.sq_entries;
  sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
  cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
  const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
  if (single && cq_sz_ > sq_sz_) sq_sz_ = cq_sz_;
  sq_ptr_ = ::mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQ_RING);
  if (sq_ptr_ == MAP_FAILED) { sq_ptr_ = nullptr; err_ = std::string("mmap sq: ") + std::strerror(errno); goto fail; }
  if (single) {
    cq_ptr_ = sq_ptr_;
  } else {
    cq_ptr_ = ::mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_CQ_RING);
    if (cq_ptr_ == MAP_FAILED) { cq_ptr_ = nullptr; err_ = std::string("mmap cq: ") + std::strerror(errno); goto fail; }
  }
  sqes_sz_ = p.sq_entries * sizeof(io_uring_sqe);
  {
    void *s = ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES);
    if (s == MAP_FAILED) { err_ = std::string("mmap sqes: ") + std::strerror(errno); goto fail; }
    sqes_ = static_cast<io_uring_sqe *>(s);
  }
  sq_head_ = at<unsigned>(sq_ptr_, p.sq_off.head);
  sq_tail_ = at<unsigned>(sq_ptr_, p.sq_off.tail);
  sq_flags_ = at<unsigned>(sq_ptr_, p.sq_off.flags);
  sq_array_ = at<unsigned>(sq_ptr_, p.sq_off.array);
  sq_mask_ = *at<unsigned>(sq_ptr_, p.sq_off.ring_mask);
  cq_head_ = at<unsigned>(cq_ptr_, p.cq_off.head);
  cq_tail_ = at<unsigned>(cq_ptr_, p.cq_off.tail);
  cq_mask_ = *at<unsigned>(cq_ptr_, p.cq_off.ring_mask);
  cqes_ = at<io_uring_cqe>(cq_ptr_, p.cq_off.cqes);
  local_tail_ = *sq_tail_;
  queued_ = 0;
  {  // which opcodes does this kernel support
    constexpr unsigned kOps = 256;
    alignas(io_uring_probe) char buf[sizeof(io_uring_probe) + kOps * sizeof(io_uring_probe_op)] = {};
    auto *probe = reinterpret_cast<io_uring_probe *>(buf);
    if (sys_register(fd_, IORING_REGISTER_PROBE, probe, kOps) == 0)
      for (unsigned i = 0; i <= probe->last_op && i < kOps; ++i)
        ops_[i] = (probe->ops[i].flags & IO_URING_OP_SUPPORTED) != 0;
  }
  return true;
fail:
  if (error) *error = err_;
  close();
  return false;
}

void UringRing::close() {
  if (sqes_) ::munmap(sqes_, sqes_sz_);
  if (cq_ptr_ && cq_ptr_ != sq_ptr_) ::munmap(cq_ptr_, cq_sz_);
  if (sq_ptr_) ::munmap(sq_ptr_, sq_sz_);
  if (fd_ >= 0) ::close(fd_);
  sqes_ = nullptr; cq_ptr_ = sq_ptr_ = nullptr; fd_ = -1; queued_ = 0;
  std::memset(ops_, 0, sizeof(ops_));
}

io_uring_sqe *UringRing::get_sqe() {
  if (fd_ < 0) return nullptr;
  const unsigned head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
  if (local_tail_ - head >= entries_) return nullptr;
  io_uring_sqe *sqe = &sqes_[local_tail_ & sq_mask_];
  std::memset(sqe, 0, sizeof(*sqe));
  ++local_tail_;
  ++queued_;
  return sqe;
}

bool UringRing::submit() {
  if (fd_ < 0) return false;
  if (queued_ == 0) {
    // Nothing new; an SQPOLL thread that went to sleep with entries still unread needs a nudge.
    if (sqpoll_ && (__atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)) sys_enter(fd_, 0, 0, IORING_ENTER_SQ_WAKEUP);
    return true;
  }
  const unsigned first = local_tail_ - queued_;
  for (unsigned i = first; i != local_tail_; ++i) sq_array_[i & sq_mask_] = i & sq_mask_;
  __atomic_store_n(sq_tail_, local_tail_, __ATOMIC_RELEASE);
  const unsigned to_submit = queued_;
  queued_ = 0;
  if (sqpoll_) {
    if (__atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP) sys_enter(fd_, 0, 0, IORING_ENTER_SQ_WAKEUP);
    return true;
  }
  unsigned left = to_submit;
  while (left) {
    const int r = sys_enter(fd_, left, 0, 0);
    if (r >= 0) { left -= static_cast<unsigned>(r); if (r == 0) break; continue; }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EBUSY) continue;   // completion queue pressure: the kernel retries once we reap
    err_ = std::string("io_uring_enter: ") + std::strerror(errno);
    return false;
  }
  return true;
}

#else  // not Linux: a ring that never initialises

bool UringRing::init(const Options &, std::string *error) {
  err_ = "io_uring needs Linux";
  if (error) *error = err_;
  return false;
}
void UringRing::close() {}
io_uring_sqe *UringRing::get_sqe() { return nullptr; }
bool UringRing::submit() { return false; }

#endif

}  // namespace zeromoe::net
