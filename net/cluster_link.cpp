#include "cluster_link.hpp"

#include <algorithm>

namespace zeromoe::net {

std::string LinkSim::describe() const {
  if (!active()) return "off";
  return "SIMULATED link: latency " + std::to_string(latency_us) + " us one way, bandwidth " +
         (bandwidth_mbps > 0 ? std::to_string(static_cast<long>(bandwidth_mbps)) + " Mb/s" : std::string("unlimited")) +
         " (not a performance result)";
}

ClusterLink::~ClusterLink() { stop_pump(true); }

void ClusterLink::close() {
  stop_pump(false);
  sock_.close();
}

void ClusterLink::set_sim(const LinkSim &sim) {
  stop_pump(false);
  sim_ = sim;
  {
    std::lock_guard<std::mutex> g(sim_mu_);
    stopping_ = false;
    queue_.clear();
    wire_free_ = Clock::time_point{};
  }
  pump_status_ = static_cast<int>(Status::Ok);
  if (sim_.active()) pump_ = std::thread([this] { pump(); });
}

void ClusterLink::stop_pump(bool flush) {
  if (!pump_.joinable()) return;
  {
    std::lock_guard<std::mutex> g(sim_mu_);
    stopping_ = true;
    flush_on_stop_ = flush;
  }
  sim_cv_.notify_all();
  pump_.join();
}

// Delivery thread of the shim: writes each queued frame to the real socket at its modelled time.
void ClusterLink::pump() {
  std::unique_lock<std::mutex> lk(sim_mu_);
  for (;;) {
    if (queue_.empty()) {
      if (stopping_) return;
      sim_cv_.wait(lk);
      continue;
    }
    if (stopping_ && !flush_on_stop_) return;
    const auto at = queue_.front().deliver_at;
    if (Clock::now() < at && !stopping_) {
      sim_cv_.wait_until(lk, at);
      continue;
    }
    Pending p = std::move(queue_.front());
    queue_.pop_front();
    lk.unlock();
    // While flushing at shutdown, do not wait out the modelled latency; a dead peer must not hold close.
    const Status st = sock_.send_all(p.bytes.data(), p.bytes.size(), deadline_after(Millis(5000)));
    if (st != Status::Ok) pump_status_ = static_cast<int>(st);
    lk.lock();
  }
}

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

  if (sim_.active()) {
    const auto st = static_cast<Status>(pump_status_.load());
    if (st != Status::Ok) return st;
    Pending p;
    p.bytes.reserve(kHeaderSize + na + nb);
    p.bytes.insert(p.bytes.end(), hdr, hdr + kHeaderSize);
    if (na) p.bytes.insert(p.bytes.end(), static_cast<const std::uint8_t *>(a), static_cast<const std::uint8_t *>(a) + na);
    if (nb) p.bytes.insert(p.bytes.end(), static_cast<const std::uint8_t *>(b), static_cast<const std::uint8_t *>(b) + nb);
    std::lock_guard<std::mutex> g(sim_mu_);
    const auto now = Clock::now();
    const auto start = std::max(now, wire_free_);
    const double ser_us = sim_.bandwidth_mbps > 0
                              ? static_cast<double>(p.bytes.size()) * 8.0 / sim_.bandwidth_mbps
                              : 0.0;
    wire_free_ = start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::micro>(ser_us));
    p.deliver_at = wire_free_ + std::chrono::microseconds(sim_.latency_us);
    queue_.push_back(std::move(p));
    sim_cv_.notify_one();
    return Status::Ok;
  }

  const auto deadline = deadline_after(timeout);
  std::lock_guard<std::mutex> g(send_mu_);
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
    return Status::PeerError;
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
