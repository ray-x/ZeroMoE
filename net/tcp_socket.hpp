// tcp_socket.hpp -- blocking-style TCP with deadlines (docs/design/cluster-pipeline.md, section 5).
//
// Sockets are non-blocking underneath and every operation takes a deadline, so a stalled peer
// surfaces as Status::Timeout instead of a hang. Host-only, POSIX, no third-party code.
#pragma once

#include "cluster_protocol.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace zeromoe::net {

using Clock = std::chrono::steady_clock;
using Millis = std::chrono::milliseconds;

constexpr Millis kNoTimeout = Millis(-1);

inline Clock::time_point deadline_after(Millis t) {
  return t.count() < 0 ? Clock::time_point::max() : Clock::now() + t;
}

struct SocketOptions {
  bool nodelay = true;
  int send_buffer_bytes = 2 << 20;  // best effort; the kernel caps at net.core.wmem_max
  int recv_buffer_bytes = 2 << 20;
  int busy_poll_us = 0;             // SO_BUSY_POLL; 0 = off, ignored if not permitted
};

// Owning file descriptor.
class TcpSocket {
 public:
  TcpSocket() = default;
  explicit TcpSocket(int fd) : fd_(fd) {}
  TcpSocket(const TcpSocket &) = delete;
  TcpSocket &operator=(const TcpSocket &) = delete;
  TcpSocket(TcpSocket &&o) noexcept : fd_(o.fd_), err_(std::move(o.err_)) { o.fd_ = -1; }
  TcpSocket &operator=(TcpSocket &&o) noexcept;
  ~TcpSocket() { close(); }

  bool valid() const { return fd_ >= 0; }
  int fd() const { return fd_; }
  void close();
  // Unblocks a peer thread's pending recv/send (used to cancel).
  void shutdown_both();
  // Stops reads only: a blocked recv() returns Closed, while data already queued for sending still goes out.
  void shutdown_read();

  // Applies the options; unsupported ones are skipped, never fatal.
  void tune(const SocketOptions &o);

  // Writes/reads exactly n bytes or fails. A zero-length call succeeds.
  Status send_all(const void *data, std::size_t n, Clock::time_point deadline);
  // Gather write of two buffers (header + payload) without an extra copy.
  Status send_all2(const void *a, std::size_t na, const void *b, std::size_t nb,
                   Clock::time_point deadline);
  // Closed is returned for EOF; `got_any` reports whether EOF came mid-message.
  Status recv_all(void *data, std::size_t n, Clock::time_point deadline, bool *got_any = nullptr);

  // One non-blocking attempt, for the coroutine layer (net/async_link.*). `n` is the bytes moved; WouldBlock means
  // wait for readiness and call again; Closed is EOF or a reset peer; Error leaves the text in last_error().
  enum class IoResult { Ok, WouldBlock, Closed, Error };
  IoResult send_some(const void *a, std::size_t na, const void *b, std::size_t nb, std::size_t &n);
  IoResult recv_some(void *data, std::size_t cap, std::size_t &n);

  void note_error(const char *what, int err);   // records "what: strerror(err)" for last_error()
  // Text for the last Io failure (strerror).
  const std::string &last_error() const { return err_; }

 private:
  int fd_ = -1;
  std::string err_;
};

class TcpListener {
 public:
  TcpListener() = default;
  TcpListener(const TcpListener &) = delete;
  TcpListener &operator=(const TcpListener &) = delete;
  ~TcpListener() { close(); }
  void close();

  // host "127.0.0.1", "10.0.0.2", or "0.0.0.0". port 0 picks a free port; bound_port() reports it.
  Status listen(const std::string &host, std::uint16_t port, std::string *error);
  std::uint16_t bound_port() const { return port_; }
  int fd() const { return fd_; }
  // One non-blocking accept attempt: Ok, Timeout (nothing pending: wait for readability), or Io.
  Status try_accept(TcpSocket &out, std::string *error);
  Status accept(TcpSocket &out, Clock::time_point deadline, std::string *error);

 private:
  int fd_ = -1;
  std::uint16_t port_ = 0;
};

// Connects with a deadline. Retries on ECONNREFUSED until the deadline (the worker may still be
// starting), sleeping `retry_every` between attempts.
Status tcp_connect(const std::string &host, std::uint16_t port, TcpSocket &out,
                   Clock::time_point deadline, std::string *error,
                   Millis retry_every = Millis(50));

// "host:port" -> parts. false when malformed.
bool parse_endpoint(const std::string &ep, std::string &host, std::uint16_t &port);

}  // namespace zeromoe::net
