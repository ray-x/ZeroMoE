// async_link.hpp -- the framed channel as coroutines on a Proactor. Same wire format as ClusterLink (cluster_link.hpp),
// so an AsyncLink and a blocking ClusterLink interoperate; only the waiting differs.
//
// Rules: sends from several coroutines are serialized (a frame is never interleaved); one coroutine receives at a
// time (a second concurrent recv() is a programming error and returns Status::Protocol); a deadline covers a whole
// frame.
#pragma once

#include "cluster_link.hpp"
#include "coro_sync.hpp"
#include "proactor.hpp"

namespace zeromoe::net {

class AsyncLink {
 public:
  AsyncLink(Proactor &p, TcpSocket sock) : p_(p), send_mu_(p), sock_(std::move(sock)) {}
  AsyncLink(const AsyncLink &) = delete;
  AsyncLink &operator=(const AsyncLink &) = delete;
  ~AsyncLink() { close(); }

  bool valid() const { return sock_.valid(); }
  void close() {
    if (sock_.valid()) p_.forget(sock_.fd());
    sock_.close();
  }
  void shutdown() { sock_.shutdown_both(); }
  // Ends only the receiving direction: a coroutine parked in recv() wakes with Closed, queued sends still go out.
  void shutdown_read() { sock_.shutdown_read(); }
  const std::string &last_error() const { return sock_.last_error(); }
  Proactor &proactor() { return p_; }
  // With an io_uring Proactor, sends of at least `bytes` use zero-copy SENDMSG_ZC (0 = never; it only pays for large
  // payloads and the coroutine waits for the kernel's buffer-release notification before it continues).
  void set_zero_copy_threshold(std::size_t bytes) { zc_threshold_ = bytes; }

  // `b` (optional) is sent after `a` in the same frame without being copied.
  Task<Status> send(MsgType type, std::uint32_t session, std::uint64_t seq, std::uint32_t flags, const void *a,
                    std::size_t na, const void *b, std::size_t nb, Clock::time_point deadline);
  Task<Status> send(MsgType type, std::uint32_t session, std::uint64_t seq, const std::vector<std::uint8_t> &payload,
                    Clock::time_point deadline) {
    return send(type, session, seq, 0, payload.data(), payload.size(), nullptr, 0, deadline);
  }
  // Header is validated before the payload is read or allocated. `out.payload` keeps its capacity across calls.
  Task<Status> recv(Frame &out, Clock::time_point deadline);
  // The same receive in two steps, so the caller can choose where the payload lands (a pinned slot, no copy). The
  // header is validated by recv_header; recv_payload then reads exactly `n` bytes.
  Task<Status> recv_header(Header &out, Clock::time_point deadline);
  Task<Status> recv_payload(void *dst, std::size_t n, Clock::time_point deadline);

 private:
  Task<Status> write_all(const void *a, std::size_t na, const void *b, std::size_t nb, Clock::time_point deadline);
  Task<Status> read_exact(void *data, std::size_t n, Clock::time_point deadline);

  Proactor &p_;
  AsyncMutex send_mu_;
  TcpSocket sock_;
  bool receiving_ = false;
  std::size_t zc_threshold_ = 0;
};

Task<Status> async_accept(Proactor &p, TcpListener &l, TcpSocket &out, Clock::time_point deadline,
                          std::string *error = nullptr);
// Retries ECONNREFUSED until the deadline, like tcp_connect.
Task<Status> async_connect(Proactor &p, std::string host, std::uint16_t port, TcpSocket &out,
                           Clock::time_point deadline, std::string *error = nullptr);

}  // namespace zeromoe::net
