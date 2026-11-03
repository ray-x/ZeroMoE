// cluster_link.hpp -- framed message channel over a TcpSocket, plus the HELLO handshake.
#pragma once

#include "cluster_protocol.hpp"
#include "tcp_socket.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace zeromoe::net {

// A received frame. `payload` is owned and reused across recv() calls by the caller.
struct Frame {
  Header header;
  std::vector<std::uint8_t> payload;
};

class ClusterLink {
 public:
  explicit ClusterLink(TcpSocket sock) : sock_(std::move(sock)) {}

  bool valid() const { return sock_.valid(); }
  void close() { sock_.close(); }
  void shutdown() { sock_.shutdown_both(); }
  const std::string &last_error() const { return sock_.last_error(); }

  // Sends one frame. `b` is an optional second buffer sent after `a` in the same frame (a codec
  // prefix followed by tensor bytes), so the tensor is never copied into a staging vector.
  Status send(MsgType type, std::uint32_t session, std::uint64_t seq, std::uint32_t flags,
              const void *a, std::size_t na, const void *b, std::size_t nb,
              Millis timeout);
  Status send(MsgType type, std::uint32_t session, std::uint64_t seq,
              const std::vector<std::uint8_t> &payload, Millis timeout) {
    return send(type, session, seq, 0, payload.data(), payload.size(), nullptr, 0, timeout);
  }

  // Receives one frame. The header is validated before the payload is read or allocated, so a
  // corrupt length can never trigger a large allocation. `timeout` covers the whole frame.
  Status recv(Frame &out, Millis timeout);

  // Convenience: receive and require a type. An Error frame from the peer is reported through
  // `peer_error` and returns Status::Protocol.
  Status recv_expect(MsgType expect, Frame &out, Millis timeout, std::string *peer_error = nullptr);

 private:
  TcpSocket sock_;
};

// Master side: send HELLO, require an accepting HELLO_ACK, and check compatibility from the
// master's side as well. On Mismatch `reason` says why.
Status master_handshake(ClusterLink &link, const HelloInfo &mine, HelloInfo &worker,
                        std::string &reason, Millis timeout);

// Worker side: receive HELLO, answer HELLO_ACK (accepted or refused with a reason).
Status worker_handshake(ClusterLink &link, const HelloInfo &mine, HelloInfo &master,
                        std::string &reason, Millis timeout);

}  // namespace zeromoe::net
