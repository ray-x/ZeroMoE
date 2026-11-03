#include "async_link.hpp"

#include <arpa/inet.h>
#include <sys/uio.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace zeromoe::net {

Task<Status> AsyncLink::write_all(const void *a, std::size_t na, const void *b, std::size_t nb,
                                  Clock::time_point deadline) {
  const auto *pa = static_cast<const std::uint8_t *>(a);
  const auto *pb = static_cast<const std::uint8_t *>(b);
  if (p_.uring_enabled()) {
    const bool zc = zc_threshold_ && na + nb >= zc_threshold_ && p_.uring_zero_copy_supported();
    while (na + nb > 0) {
      iovec iov[2];
      int cnt = 0;
      if (na) iov[cnt++] = {const_cast<std::uint8_t *>(pa), na};
      if (nb) iov[cnt++] = {const_cast<std::uint8_t *>(pb), nb};
      msghdr m{};                     // lives in this frame until the kernel is done with it
      m.msg_iov = iov;
      m.msg_iovlen = static_cast<std::size_t>(cnt);
      const auto r = co_await p_.uring_sendmsg(sock_.fd(), &m, MSG_NOSIGNAL, zc, deadline);
      if (r.st != Status::Ok) co_return r.st;
      if (r.res >= 0) {
        std::size_t n = static_cast<std::size_t>(r.res);
        const std::size_t from_a = n < na ? n : na;
        pa += from_a; na -= from_a;
        pb += n - from_a; nb -= n - from_a;
        continue;
      }
      if (r.res == -EAGAIN || r.res == -EINTR) continue;
      sock_.note_error("send", -r.res);
      co_return (r.res == -EPIPE || r.res == -ECONNRESET) ? Status::Closed : Status::Io;
    }
    co_return Status::Ok;
  }
  while (na + nb > 0) {
    std::size_t n = 0;
    const auto r = sock_.send_some(pa, na, pb, nb, n);
    if (r == TcpSocket::IoResult::Ok) {
      const std::size_t from_a = n < na ? n : na;
      pa += from_a; na -= from_a;
      pb += n - from_a; nb -= n - from_a;
      continue;
    }
    if (r == TcpSocket::IoResult::WouldBlock) {
      const Status w = co_await p_.wait_writable(sock_.fd(), deadline);
      if (w != Status::Ok) co_return w;
      continue;
    }
    co_return r == TcpSocket::IoResult::Closed ? Status::Closed : Status::Io;
  }
  co_return Status::Ok;
}

Task<Status> AsyncLink::read_exact(void *data, std::size_t n, Clock::time_point deadline) {
  auto *p = static_cast<std::uint8_t *>(data);
  std::size_t got = 0;
  if (p_.uring_enabled()) {
    while (got < n) {
      // MSG_WAITALL: the kernel keeps reading until the buffer is full, so a whole header or payload is one operation.
      const auto r = co_await p_.uring_recv(sock_.fd(), p + got, n - got, MSG_WAITALL, deadline);
      if (r.st != Status::Ok) co_return r.st;
      if (r.res > 0) { got += static_cast<std::size_t>(r.res); continue; }
      if (r.res == 0) co_return Status::Closed;
      if (r.res == -EAGAIN || r.res == -EINTR) continue;
      sock_.note_error("recv", -r.res);
      co_return r.res == -ECONNRESET ? Status::Closed : Status::Io;
    }
    co_return Status::Ok;
  }
  while (got < n) {
    std::size_t k = 0;
    const auto r = sock_.recv_some(p + got, n - got, k);
    if (r == TcpSocket::IoResult::Ok) { got += k; continue; }
    if (r == TcpSocket::IoResult::WouldBlock) {
      const Status w = co_await p_.wait_readable(sock_.fd(), deadline);
      if (w != Status::Ok) co_return w;
      continue;
    }
    co_return r == TcpSocket::IoResult::Closed ? Status::Closed : Status::Io;
  }
  co_return Status::Ok;
}

Task<Status> AsyncLink::send(MsgType type, std::uint32_t session, std::uint64_t seq, std::uint32_t flags,
                             const void *a, std::size_t na, const void *b, std::size_t nb,
                             Clock::time_point deadline) {
  Header h;
  h.type = type;
  h.flags = flags;
  h.session = session;
  h.seq = seq;
  h.payload_len = static_cast<std::uint64_t>(na) + nb;
  if (h.payload_len > kMaxPayloadBytes) co_return Status::TooLarge;
  std::uint8_t hdr[kHeaderSize];
  encode_header(h, hdr);
  co_await send_mu_.lock();
  Status st;
  if (na == 0) {
    st = co_await write_all(hdr, kHeaderSize, b, nb, deadline);
  } else {
    st = co_await write_all(hdr, kHeaderSize, a, na, deadline);
    if (st == Status::Ok && nb) st = co_await write_all(b, nb, nullptr, 0, deadline);
  }
  send_mu_.unlock();
  co_return st;
}

Task<Status> AsyncLink::recv_header(Header &out, Clock::time_point deadline) {
  std::uint8_t hdr[kHeaderSize];
  Status st = co_await read_exact(hdr, kHeaderSize, deadline);
  if (st == Status::Ok) st = decode_header(hdr, out);
  co_return st;
}

Task<Status> AsyncLink::recv_payload(void *dst, std::size_t n, Clock::time_point deadline) {
  if (n == 0) co_return Status::Ok;
  co_return co_await read_exact(dst, n, deadline);
}

Task<Status> AsyncLink::recv(Frame &out, Clock::time_point deadline) {
  if (receiving_) co_return Status::Protocol;
  receiving_ = true;
  std::uint8_t hdr[kHeaderSize];
  Status st = co_await read_exact(hdr, kHeaderSize, deadline);
  if (st == Status::Ok) st = decode_header(hdr, out.header);
  if (st == Status::Ok) {
    out.payload.resize(static_cast<std::size_t>(out.header.payload_len));
    if (out.header.payload_len) st = co_await read_exact(out.payload.data(), out.payload.size(), deadline);
  }
  receiving_ = false;
  co_return st;
}

Task<Status> async_accept(Proactor &p, TcpListener &l, TcpSocket &out, Clock::time_point deadline,
                          std::string *error) {
  for (;;) {
    const Status st = l.try_accept(out, error);
    if (st != Status::Timeout) co_return st;  // Ok, Closed or Io
    const Status w = co_await p.wait_readable(l.fd(), deadline);
    if (w != Status::Ok) co_return w;
  }
}

Task<Status> async_connect(Proactor &p, std::string host, std::uint16_t port, TcpSocket &out,
                           Clock::time_point deadline, std::string *error) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (::inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) {
    if (error) *error = "bad peer address '" + host + "'";
    co_return Status::Io;
  }
  for (;;) {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) { if (error) *error = std::string("socket: ") + std::strerror(errno); co_return Status::Io; }
    int rc = ::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof(a));
    int err = rc == 0 ? 0 : errno;
    if (rc != 0 && err == EINPROGRESS) {
      const Status w = co_await p.wait_writable(fd, deadline);
      p.forget(fd);
      if (w != Status::Ok) { ::close(fd); co_return w; }
      socklen_t len = sizeof(err);
      ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
    }
    if (err == 0) { out = TcpSocket(fd); co_return Status::Ok; }
    ::close(fd);
    if (err == ECONNREFUSED || err == ETIMEDOUT || err == EHOSTUNREACH || err == ENETUNREACH) {
      if (p.now() + Millis(50) >= deadline) {
        if (error) *error = std::string("connect: ") + std::strerror(err);
        co_return Status::Timeout;
      }
      co_await p.sleep_for(Millis(50));
      continue;
    }
    if (error) *error = std::string("connect: ") + std::strerror(err);
    co_return Status::Io;
  }
}

}  // namespace zeromoe::net
