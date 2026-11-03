#include "cluster_link.hpp"

namespace zeromoe::net {

Status ClusterLink::send(MsgType type, std::uint32_t session, std::uint64_t seq,
                         std::uint32_t flags, const void *a, std::size_t na, const void *b,
                         std::size_t nb, Millis timeout) {
  Header h;
  h.type = type;
  h.flags = flags;
  h.session = session;
  h.seq = seq;
  h.payload_len = static_cast<std::uint64_t>(na) + nb;
  if (h.payload_len > kMaxPayloadBytes) return Status::TooLarge;
  std::uint8_t hdr[kHeaderSize];
  encode_header(h, hdr);
  const auto deadline = deadline_after(timeout);
  // Header and first buffer go out in one gather write; the second buffer follows.
  if (na == 0) return sock_.send_all2(hdr, kHeaderSize, b, nb, deadline);
  Status s = sock_.send_all2(hdr, kHeaderSize, a, na, deadline);
  if (s != Status::Ok || nb == 0) return s;
  return sock_.send_all(b, nb, deadline);
}

Status ClusterLink::recv(Frame &out, Millis timeout) {
  const auto deadline = deadline_after(timeout);
  std::uint8_t hdr[kHeaderSize];
  bool got_any = false;
  Status s = sock_.recv_all(hdr, kHeaderSize, deadline, &got_any);
  if (s != Status::Ok) return s;
  s = decode_header(hdr, out.header);
  if (s != Status::Ok) return s;
  out.payload.resize(static_cast<std::size_t>(out.header.payload_len));
  if (out.header.payload_len == 0) return Status::Ok;
  s = sock_.recv_all(out.payload.data(), out.payload.size(), deadline);
  // EOF in the middle of a frame is still "closed"; the caller aborts the request either way.
  return s;
}

Status ClusterLink::recv_expect(MsgType expect, Frame &out, Millis timeout,
                                std::string *peer_error) {
  Status s = recv(out, timeout);
  if (s != Status::Ok) return s;
  if (out.header.type == MsgType::Error) {
    ErrorPayload e;
    if (peer_error) {
      *peer_error = decode_error(out.payload.data(), out.payload.size(), e) == Status::Ok
                        ? e.message
                        : std::string("(undecodable error frame)");
    }
    return Status::Protocol;
  }
  return out.header.type == expect ? Status::Ok : Status::Protocol;
}

Status master_handshake(ClusterLink &link, const HelloInfo &mine, HelloInfo &worker,
                        std::string &reason, Millis timeout) {
  const auto deadline = deadline_after(timeout);
  auto left = [&] {
    const auto d = std::chrono::duration_cast<Millis>(deadline - Clock::now());
    return d.count() < 1 ? Millis(1) : d;
  };
  Status s = link.send(MsgType::Hello, 0, 0, encode_hello(mine), left());
  if (s != Status::Ok) { reason = std::string("send HELLO: ") + status_name(s); return s; }
  Frame f;
  s = link.recv_expect(MsgType::HelloAck, f, left(), &reason);
  if (s != Status::Ok) {
    if (reason.empty()) reason = std::string("waiting for HELLO_ACK: ") + status_name(s);
    return s;
  }
  HelloAck ack;
  if (decode_hello_ack(f.payload.data(), f.payload.size(), ack) != Status::Ok) {
    reason = "undecodable HELLO_ACK";
    return Status::BadPayload;
  }
  worker = ack.worker;
  if (!ack.accepted) { reason = "worker refused: " + ack.reason; return Status::Mismatch; }
  // The worker checked compatibility; check again from this side so neither trusts the other.
  reason = hello_incompatibility(mine, ack.worker);
  return reason.empty() ? Status::Ok : Status::Mismatch;
}

Status worker_handshake(ClusterLink &link, const HelloInfo &mine, HelloInfo &master,
                        std::string &reason, Millis timeout) {
  const auto deadline = deadline_after(timeout);
  auto left = [&] {
    const auto d = std::chrono::duration_cast<Millis>(deadline - Clock::now());
    return d.count() < 1 ? Millis(1) : d;
  };
  Frame f;
  Status s = link.recv_expect(MsgType::Hello, f, left(), &reason);
  if (s != Status::Ok) {
    if (reason.empty()) reason = std::string("waiting for HELLO: ") + status_name(s);
    return s;
  }
  if (decode_hello(f.payload.data(), f.payload.size(), master) != Status::Ok) {
    reason = "undecodable HELLO";
    ErrorPayload e{1, reason};
    (void)link.send(MsgType::Error, 0, 0, encode_error(e), left());
    return Status::BadPayload;
  }
  HelloAck ack;
  ack.worker = mine;
  reason = hello_incompatibility(master, mine);
  ack.accepted = reason.empty();
  ack.reason = reason;
  s = link.send(MsgType::HelloAck, 0, 0, encode_hello_ack(ack), left());
  if (s != Status::Ok) { reason = std::string("send HELLO_ACK: ") + status_name(s); return s; }
  return ack.accepted ? Status::Ok : Status::Mismatch;
}

}  // namespace zeromoe::net
