#include "tcp_socket.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>

namespace zeromoe::net {

namespace {

std::string errno_text(const char *what) {
  return std::string(what) + ": " + std::strerror(errno);
}

// Milliseconds until the deadline, clamped for poll(); -1 means wait forever.
int poll_timeout_ms(Clock::time_point deadline) {
  if (deadline == Clock::time_point::max()) return -1;
  const auto left = std::chrono::duration_cast<Millis>(deadline - Clock::now()).count();
  if (left <= 0) return 0;
  return left > 1000000 ? 1000000 : static_cast<int>(left);
}

// 1 ready, 0 timeout, -1 error.
int wait_fd(int fd, short events, Clock::time_point deadline) {
  for (;;) {
    pollfd p{fd, events, 0};
    const int ms = poll_timeout_ms(deadline);
    const int r = ::poll(&p, 1, ms);
    if (r > 0) return 1;
    if (r == 0) return 0;
    if (errno == EINTR) continue;
    return -1;
  }
}

bool set_nonblocking(int fd) {
  const int fl = ::fcntl(fd, F_GETFL, 0);
  return fl >= 0 && ::fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0;
}

bool make_addr(const std::string &host, std::uint16_t port, sockaddr_in &a) {
  std::memset(&a, 0, sizeof(a));
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  return ::inet_pton(AF_INET, host.c_str(), &a.sin_addr) == 1;
}

}  // namespace

TcpSocket &TcpSocket::operator=(TcpSocket &&o) noexcept {
  if (this != &o) {
    close();
    fd_ = o.fd_;
    err_ = std::move(o.err_);
    o.fd_ = -1;
  }
  return *this;
}

void TcpSocket::close() {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

void TcpSocket::shutdown_both() {
  if (fd_ >= 0) ::shutdown(fd_, SHUT_RDWR);
}

void TcpSocket::note_error(const char *what, int err) { err_ = std::string(what) + ": " + std::strerror(err); }

void TcpSocket::shutdown_read() {
  if (fd_ >= 0) ::shutdown(fd_, SHUT_RD);
}

void TcpSocket::tune(const SocketOptions &o) {
  if (fd_ < 0) return;
  if (o.nodelay) {
    const int one = 1;
    ::setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  }
  {  // detect a dead peer (unplugged cable, crashed host) within about 10 s instead of 2 hours
    const int on = 1, idle = 5, intvl = 1, cnt = 5;
    ::setsockopt(fd_, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof(on));
    ::setsockopt(fd_, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
    ::setsockopt(fd_, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
    ::setsockopt(fd_, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
  }
  if (o.send_buffer_bytes > 0)
    ::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &o.send_buffer_bytes, sizeof(int));
  if (o.recv_buffer_bytes > 0)
    ::setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &o.recv_buffer_bytes, sizeof(int));
#ifdef SO_BUSY_POLL
  if (o.busy_poll_us > 0)
    ::setsockopt(fd_, SOL_SOCKET, SO_BUSY_POLL, &o.busy_poll_us, sizeof(int));
#endif
}

Status TcpSocket::send_all(const void *data, std::size_t n, Clock::time_point deadline) {
  return send_all2(data, n, nullptr, 0, deadline);
}

Status TcpSocket::send_all2(const void *a, std::size_t na, const void *b, std::size_t nb,
                            Clock::time_point deadline) {
  if (fd_ < 0) return Status::Closed;
  const auto *pa = static_cast<const std::uint8_t *>(a);
  const auto *pb = static_cast<const std::uint8_t *>(b);
  while (na + nb > 0) {
    iovec iov[2];
    int cnt = 0;
    if (na) iov[cnt++] = {const_cast<std::uint8_t *>(pa), na};
    if (nb) iov[cnt++] = {const_cast<std::uint8_t *>(pb), nb};
    msghdr m{};
    m.msg_iov = iov;
    m.msg_iovlen = cnt;
    const ssize_t r = ::sendmsg(fd_, &m, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (r > 0) {
      std::size_t left = static_cast<std::size_t>(r);
      const std::size_t from_a = left < na ? left : na;
      pa += from_a; na -= from_a; left -= from_a;
      pb += left; nb -= left;
      continue;
    }
    if (r < 0 && errno == EINTR) continue;
    if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      const int w = wait_fd(fd_, POLLOUT, deadline);
      if (w == 0) return Status::Timeout;
      if (w < 0) { err_ = errno_text("poll"); return Status::Io; }
      continue;
    }
    if (r < 0 && (errno == EPIPE || errno == ECONNRESET)) { err_ = errno_text("send"); return Status::Closed; }
    err_ = errno_text("send");
    return Status::Io;
  }
  return Status::Ok;
}

TcpSocket::IoResult TcpSocket::send_some(const void *a, std::size_t na, const void *b, std::size_t nb,
                                         std::size_t &n) {
  n = 0;
  if (fd_ < 0) return IoResult::Closed;
  iovec iov[2];
  int cnt = 0;
  if (na) iov[cnt++] = {const_cast<void *>(a), na};
  if (nb) iov[cnt++] = {const_cast<void *>(b), nb};
  if (cnt == 0) return IoResult::Ok;
  msghdr m{};
  m.msg_iov = iov;
  m.msg_iovlen = cnt;
  for (;;) {
    const ssize_t r = ::sendmsg(fd_, &m, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (r >= 0) { n = static_cast<std::size_t>(r); return IoResult::Ok; }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) return IoResult::WouldBlock;
    err_ = errno_text("send");
    return errno == EPIPE || errno == ECONNRESET ? IoResult::Closed : IoResult::Error;
  }
}

TcpSocket::IoResult TcpSocket::recv_some(void *data, std::size_t cap, std::size_t &n) {
  n = 0;
  if (fd_ < 0) return IoResult::Closed;
  if (cap == 0) return IoResult::Ok;
  for (;;) {
    const ssize_t r = ::recv(fd_, data, cap, MSG_DONTWAIT);
    if (r > 0) { n = static_cast<std::size_t>(r); return IoResult::Ok; }
    if (r == 0) return IoResult::Closed;
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) return IoResult::WouldBlock;
    err_ = errno_text("recv");
    return errno == ECONNRESET ? IoResult::Closed : IoResult::Error;
  }
}

Status TcpSocket::recv_all(void *data, std::size_t n, Clock::time_point deadline, bool *got_any) {
  if (fd_ < 0) return Status::Closed;
  auto *p = static_cast<std::uint8_t *>(data);
  std::size_t got = 0;
  if (got_any) *got_any = false;
  while (got < n) {
    const ssize_t r = ::recv(fd_, p + got, n - got, MSG_DONTWAIT);
    if (r > 0) {
      got += static_cast<std::size_t>(r);
      if (got_any) *got_any = true;
      continue;
    }
    if (r == 0) return Status::Closed;
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      const int w = wait_fd(fd_, POLLIN, deadline);
      if (w == 0) return Status::Timeout;
      if (w < 0) { err_ = errno_text("poll"); return Status::Io; }
      continue;
    }
    if (errno == ECONNRESET) { err_ = errno_text("recv"); return Status::Closed; }
    err_ = errno_text("recv");
    return Status::Io;
  }
  return Status::Ok;
}

void TcpListener::close() {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

Status TcpListener::listen(const std::string &host, std::uint16_t port, std::string *error) {
  close();
  sockaddr_in a;
  if (!make_addr(host, port, a)) {
    if (error) *error = "bad listen address '" + host + "'";
    return Status::Io;
  }
  const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) { if (error) *error = errno_text("socket"); return Status::Io; }
  const int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  if (::bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof(a)) != 0 || ::listen(fd, 4) != 0 ||
      !set_nonblocking(fd)) {
    if (error) *error = errno_text("bind/listen");
    ::close(fd);
    return Status::Io;
  }
  socklen_t len = sizeof(a);
  ::getsockname(fd, reinterpret_cast<sockaddr *>(&a), &len);
  port_ = ntohs(a.sin_port);
  fd_ = fd;
  return Status::Ok;
}

Status TcpListener::try_accept(TcpSocket &out, std::string *error) {
  if (fd_ < 0) return Status::Closed;
  for (;;) {
    const int c = ::accept4(fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (c >= 0) {
      if (!set_nonblocking(c)) { ::close(c); if (error) *error = errno_text("fcntl"); return Status::Io; }
      out = TcpSocket(c);
      return Status::Ok;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) return Status::Timeout;
    if (error) *error = errno_text("accept");
    return Status::Io;
  }
}

Status TcpListener::accept(TcpSocket &out, Clock::time_point deadline, std::string *error) {
  if (fd_ < 0) return Status::Closed;
  for (;;) {
    const int c = ::accept4(fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (c >= 0) {
      if (!set_nonblocking(c)) { ::close(c); if (error) *error = errno_text("fcntl"); return Status::Io; }
      out = TcpSocket(c);
      return Status::Ok;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      const int w = wait_fd(fd_, POLLIN, deadline);
      if (w == 0) return Status::Timeout;
      if (w < 0) { if (error) *error = errno_text("poll"); return Status::Io; }
      continue;
    }
    if (error) *error = errno_text("accept");
    return Status::Io;
  }
}

Status tcp_connect(const std::string &host, std::uint16_t port, TcpSocket &out,
                   Clock::time_point deadline, std::string *error, Millis retry_every) {
  sockaddr_in a;
  if (!make_addr(host, port, a)) {
    if (error) *error = "bad peer address '" + host + "'";
    return Status::Io;
  }
  for (;;) {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) { if (error) *error = errno_text("socket"); return Status::Io; }
    if (!set_nonblocking(fd)) { ::close(fd); if (error) *error = errno_text("fcntl"); return Status::Io; }
    int rc = ::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof(a));
    int err = rc == 0 ? 0 : errno;
    if (rc != 0 && err == EINPROGRESS) {
      const int w = wait_fd(fd, POLLOUT, deadline);
      if (w == 0) { ::close(fd); return Status::Timeout; }
      if (w < 0) { if (error) *error = errno_text("poll"); ::close(fd); return Status::Io; }
      socklen_t len = sizeof(err);
      ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
    }
    if (err == 0) { out = TcpSocket(fd); return Status::Ok; }
    ::close(fd);
    // The worker may not be listening yet; keep trying until the deadline.
    if (err == ECONNREFUSED || err == ETIMEDOUT || err == EHOSTUNREACH || err == ENETUNREACH) {
      if (Clock::now() + retry_every >= deadline) {
        if (error) *error = std::string("connect: ") + std::strerror(err);
        return Status::Timeout;
      }
      std::this_thread::sleep_for(retry_every);
      continue;
    }
    if (error) *error = std::string("connect: ") + std::strerror(err);
    return Status::Io;
  }
}

bool parse_endpoint(const std::string &ep, std::string &host, std::uint16_t &port) {
  const auto colon = ep.rfind(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 >= ep.size()) return false;
  unsigned long v = 0;
  for (std::size_t i = colon + 1; i < ep.size(); ++i) {
    if (ep[i] < '0' || ep[i] > '9') return false;
    v = v * 10 + static_cast<unsigned long>(ep[i] - '0');
    if (v > 65535) return false;
  }
  host = ep.substr(0, colon);
  port = static_cast<std::uint16_t>(v);
  return true;
}

}  // namespace zeromoe::net
