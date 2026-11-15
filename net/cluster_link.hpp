// cluster_link.hpp -- framed message channel over a TcpSocket, plus the HELLO handshake.
#pragma once

#include "cluster_protocol.hpp"
#include "tcp_socket.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace zeromoe::net {

// A received frame. `payload` is owned and reused across recv() calls by the caller.
struct Frame {
  Header header;
  std::vector<std::uint8_t> payload;
};

// Test aid for single-host runs (docs/design/cluster-pipeline.md, 11a): models the sending side of a
// link as a FIFO pipe with a fixed one-way latency and a bandwidth. Each frame occupies the pipe for
// `bytes*8/bandwidth` and arrives `latency` after it has left; the sender never blocks, so frames sent
// back to back queue behind each other as they would on a real link. Off by default. A link with the
// shim on must never produce a performance result.
struct LinkSim {
  std::uint32_t latency_us = 0;   // one way, per frame
  double bandwidth_mbps = 0;      // 0 = unlimited
  bool active() const { return latency_us > 0 || bandwidth_mbps > 0; }
  std::string describe() const;   // for the startup log line
};

class ClusterLink {
 public:
  explicit ClusterLink(TcpSocket sock) : sock_(std::move(sock)) {}
  ClusterLink(const ClusterLink &) = delete;
  ClusterLink &operator=(const ClusterLink &) = delete;
  // Delivers frames still queued by the shim (bounded wait), then closes.
  ~ClusterLink();

  bool valid() const { return sock_.valid(); }
  void close();
  // Unblocks a thread waiting in recv(); the link then reports Closed.
  void shutdown() { sock_.shutdown_both(); }
  // Stops only the receiving direction (frames already sent still reach the peer).
  void shutdown_read() { sock_.shutdown_read(); }
  const std::string &last_error() const { return sock_.last_error(); }

  // Call before the first send. Starts the delivery thread when the shim is active.
  void set_sim(const LinkSim &sim);
  const LinkSim &sim() const { return sim_; }

  // Sends one frame; safe to call from several threads (frames never interleave). `b` is an optional
  // second buffer sent after `a` in the same frame (a codec prefix followed by tensor bytes), so the
  // tensor is never copied into a staging vector (unless the shim queues it).
  Status send(MsgType type, std::uint32_t session, std::uint64_t seq, std::uint32_t flags,
              const void *a, std::size_t na, const void *b, std::size_t nb, Millis timeout);
  Status send(MsgType type, std::uint32_t session, std::uint64_t seq,
              const std::vector<std::uint8_t> &payload, Millis timeout) {
    return send(type, session, seq, 0, payload.data(), payload.size(), nullptr, 0, timeout);
  }

  // Receives one frame. The header is validated before the payload is read or allocated, so a
  // corrupt length can never trigger a large allocation. `timeout` covers the whole frame. Only one
  // thread may receive at a time.
  Status recv(Frame &out, Millis timeout);

  // Convenience: receive and require a type. An Error frame from the peer is reported through
  // `peer_error` and returns Status::PeerError.
  Status recv_expect(MsgType expect, Frame &out, Millis timeout, std::string *peer_error = nullptr);

 private:
  struct Pending {
    Clock::time_point deliver_at;
    std::vector<std::uint8_t> bytes;
  };
  void pump();
  void stop_pump(bool flush);

  TcpSocket sock_;
  std::mutex send_mu_;
  LinkSim sim_;
  // shim state (guarded by sim_mu_)
  std::mutex sim_mu_;
  std::condition_variable sim_cv_;
  std::deque<Pending> queue_;
  Clock::time_point wire_free_{};
  bool stopping_ = false;
  bool flush_on_stop_ = true;
  std::thread pump_;
  std::atomic<int> pump_status_{static_cast<int>(Status::Ok)};
};

// Master side: send HELLO, require an accepting HELLO_ACK, and check compatibility from the
// master's side as well. On Mismatch `reason` says why.
Status master_handshake(ClusterLink &link, const HelloInfo &mine, HelloInfo &worker,
                        std::string &reason, Millis timeout);

// Worker side: receive HELLO, answer HELLO_ACK (accepted or refused with a reason).
Status worker_handshake(ClusterLink &link, const HelloInfo &mine, HelloInfo &master,
                        std::string &reason, Millis timeout);

}  // namespace zeromoe::net
