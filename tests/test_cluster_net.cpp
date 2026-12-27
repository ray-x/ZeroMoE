// Cluster protocol, TCP link and handshake over loopback (docs/design/cluster-pipeline.md, 11a).
// Host-only: no CUDA, no model. Includes fault injection (truncation, bad frames, stalls, a dying peer).
#include "cluster_link.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <thread>

using namespace zeromoe::net;
using namespace std::chrono_literals;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)
#define CHECK_EQ_STATUS(a, b) do { Status _a = (a); if (_a != (b)) { std::fprintf(stderr, "FAIL line %d: %s is '%s', want '%s'\n", __LINE__, #a, status_name(_a), status_name(b)); ++failures; } } while (0)

namespace {

HelloInfo master_info() {
  HelloInfo h;
  h.role = NodeRole::Master;
  h.build_id = "abc123-gcc16";
  h.model_id = "DeepSeek-V41-Flash:7shards:deadbeef";
  h.architecture = "deepseek41";
  h.n_layers = 40;
  h.split_layer = 24;
  h.dtype = BoundaryDtype::F32;
  h.hidden = 4096;
  h.hc_mult = 4;
  h.context = 8192;
  h.tap_layers = {24, 32, 39};
  h.tap_window = 512;
  return h;
}
HelloInfo worker_info() {
  HelloInfo h = master_info();
  h.role = NodeRole::Worker;
  h.tap_layers.clear();
  h.tap_window = 0;
  return h;
}

// A connected loopback pair: `a` is the connecting side, `b` the accepted side.
struct Pair {
  TcpSocket a, b;
};
bool make_pair(Pair &p) {
  TcpListener l;
  std::string err;
  if (l.listen("127.0.0.1", 0, &err) != Status::Ok) return false;
  if (tcp_connect("127.0.0.1", l.bound_port(), p.a, deadline_after(2s), &err) != Status::Ok) return false;
  if (l.accept(p.b, deadline_after(2s), &err) != Status::Ok) return false;
  p.a.tune({});
  p.b.tune({});
  return true;
}

void test_header() {
  Header h;
  h.type = MsgType::DecodeStep; h.flags = 7; h.session = 9; h.seq = 0x0102030405060708ull; h.payload_len = 1234;
  std::uint8_t buf[kHeaderSize];
  encode_header(h, buf);
  CHECK(buf[0] == 'Z' && buf[1] == 'M' && buf[2] == 'C' && buf[3] == 'L');
  Header g;
  CHECK_EQ_STATUS(decode_header(buf, g), Status::Ok);
  CHECK(g.type == MsgType::DecodeStep && g.flags == 7 && g.session == 9 && g.seq == h.seq && g.payload_len == 1234);

  std::uint8_t bad[kHeaderSize];
  std::memcpy(bad, buf, sizeof(bad)); bad[0] ^= 0xFF;
  CHECK_EQ_STATUS(decode_header(bad, g), Status::BadMagic);
  std::memcpy(bad, buf, sizeof(bad)); bad[4] = 99;
  CHECK_EQ_STATUS(decode_header(bad, g), Status::BadVersion);
  std::memcpy(bad, buf, sizeof(bad)); bad[6] = 0; bad[7] = 0;
  CHECK_EQ_STATUS(decode_header(bad, g), Status::BadType);
  std::memcpy(bad, buf, sizeof(bad)); bad[6] = 200;
  CHECK_EQ_STATUS(decode_header(bad, g), Status::BadType);
  Header big = h; big.payload_len = kMaxPayloadBytes + 1;
  encode_header(big, bad);
  CHECK_EQ_STATUS(decode_header(bad, g), Status::TooLarge);
}

void test_reader_bounds() {
  const std::uint8_t d[3] = {1, 2, 3};
  ByteReader r(d, 3);
  CHECK(r.u16() == 0x0201);
  CHECK(r.ok());
  CHECK(r.u32() == 0);   // short: zero and sticky failure
  CHECK(!r.ok());
  CHECK(r.u8() == 0);
  ByteWriter w; w.u32(0xFFFFFFFFu);   // string length far beyond the buffer
  ByteReader r2(w.data().data(), w.data().size());
  std::string s;
  CHECK(!r2.str(s));
}

void test_hello() {
  HelloInfo h = master_info();
  auto bytes = encode_hello(h);
  HelloInfo g;
  CHECK_EQ_STATUS(decode_hello(bytes.data(), bytes.size(), g), Status::Ok);
  CHECK(g.model_id == h.model_id && g.n_layers == 40 && g.hc_mult == 4 && g.role == NodeRole::Master);
  CHECK(g.tap_layers == h.tap_layers && g.tap_window == 512);
  CHECK_EQ_STATUS(decode_hello(bytes.data(), bytes.size() - 1, g), Status::BadPayload);
  bytes.push_back(0);
  CHECK_EQ_STATUS(decode_hello(bytes.data(), bytes.size(), g), Status::BadPayload);  // trailing junk

  CHECK(hello_incompatibility(master_info(), worker_info()).empty());
  { auto w = worker_info(); w.split_layer = 20;
    CHECK(hello_incompatibility(master_info(), w).find("split layer") != std::string::npos); }
  { auto w = worker_info(); w.model_id = "other";
    CHECK(hello_incompatibility(master_info(), w).find("model") != std::string::npos); }
  { auto w = worker_info(); w.build_id = "zzz";
    CHECK(hello_incompatibility(master_info(), w).find("build") != std::string::npos); }
  { auto w = worker_info(); w.hc_mult = 1;
    CHECK(hello_incompatibility(master_info(), w).find("hc_mult") != std::string::npos); }
  { auto m = master_info(); auto w = worker_info(); m.split_layer = w.split_layer = 40;
    CHECK(hello_incompatibility(m, w).find("outside") != std::string::npos); }
  { auto m = master_info(); auto w = worker_info(); m.split_layer = w.split_layer = 0;
    CHECK(hello_incompatibility(m, w).find("outside") != std::string::npos); }
  {
    auto m = master_info();
    m.tap_layers = {20};  // the draft needs a layer that the master runs itself
    CHECK(hello_incompatibility(m, worker_info()).find("draft reads layer 20") !=
          std::string::npos);
  }
  { auto w = worker_info(); w.role = NodeRole::Master;
    CHECK(!hello_incompatibility(master_info(), w).empty()); }

  HelloAck a; a.accepted = false; a.reason = "no"; a.worker = worker_info();
  auto ab = encode_hello_ack(a);
  HelloAck b;
  CHECK_EQ_STATUS(decode_hello_ack(ab.data(), ab.size(), b), Status::Ok);
  CHECK(!b.accepted && b.reason == "no" && b.worker.role == NodeRole::Worker);
}

void test_step_result() {
  const std::int32_t toks[3] = {11, -1, 70000};
  const std::uint8_t carry_bytes[4] = {200, 201, 202, 203};
  std::vector<std::uint8_t> frame = encode_step_prefix(5, toks, 3, 16, carry_bytes, 4);
  for (int i = 0; i < 16; ++i) frame.push_back(static_cast<std::uint8_t>(i));
  StepView v;
  CHECK_EQ_STATUS(decode_step(frame.data(), frame.size(), v), Status::Ok);
  CHECK(v.pos_base == 5 && v.n_tokens == 3 && v.token_ids[1] == -1 && v.token_ids[2] == 70000);
  CHECK(v.boundary_bytes == 16 && v.carry_bytes == 4);
  CHECK(v.boundary && v.boundary[0] == 0 && v.boundary[15] == 15);
  CHECK(v.carry && v.carry[0] == 200 && v.carry[3] == 203);
  CHECK_EQ_STATUS(decode_step(frame.data(), frame.size() - 1, v), Status::BadPayload);  // truncated tensor
  frame.push_back(0);
  CHECK_EQ_STATUS(decode_step(frame.data(), frame.size(), v), Status::BadPayload);      // trailing bytes

  // A hostile token count must be rejected before it can drive an allocation.
  ByteWriter w; w.u32(0); w.u32(0xFFFFFFFFu); w.u64(0); w.u64(0);
  CHECK_EQ_STATUS(decode_step(w.data().data(), w.data().size(), v), Status::BadPayload);
  // boundary + carry lengths that overflow when added
  ByteWriter w2; w2.u32(0); w2.u32(0); w2.u64(~0ull); w2.u64(~0ull);
  CHECK_EQ_STATUS(decode_step(w2.data().data(), w2.data().size(), v), Status::BadPayload);

  ResultPayload r; r.mode = ResultMode::TopK; r.n_tokens = 2; r.k = 3;
  r.ids = {1, 2, 3, 4, 5, 6}; r.logits = {0.5f, -1.f, 2.f, 3.f, 4.f, 5.5f};
  r.us_h2d = 10; r.us_compute = 20000; r.us_head = 30;
  r.carry = {1, 2, 3, 4};
  auto rb = encode_result(r);
  ResultPayload q;
  CHECK_EQ_STATUS(decode_result(rb.data(), rb.size(), q), Status::Ok);
  CHECK(q.ids == r.ids && q.logits == r.logits && q.us_compute == 20000 && q.carry == r.carry);
  CHECK_EQ_STATUS(decode_result(rb.data(), rb.size() - 4, q), Status::BadPayload);
  ResultPayload am; am.mode = ResultMode::Argmax; am.n_tokens = 4; am.k = 1; am.ids = {9, 8, 7, 6};
  auto ab = encode_result(am);
  CHECK_EQ_STATUS(decode_result(ab.data(), ab.size(), q), Status::Ok);
  CHECK(q.logits.empty() && q.ids.size() == 4);
  am.k = 2; am.ids = {1, 2, 3, 4, 5, 6, 7, 8};
  ab = encode_result(am);
  CHECK_EQ_STATUS(decode_result(ab.data(), ab.size(), q), Status::BadPayload);   // argmax with k != 1

  SessionParams sp; sp.max_tokens = 256; sp.seed = 42; sp.result_mode = ResultMode::Argmax; sp.topk = 1;
  auto sb = encode_session_params(sp);
  SessionParams sq;
  CHECK_EQ_STATUS(decode_session_params(sb.data(), sb.size(), sq), Status::Ok);
  CHECK(sq.max_tokens == 256 && sq.seed == 42 && sq.result_mode == ResultMode::Argmax);

  std::uint32_t pos = 0;
  auto rbk = encode_rollback(1234);
  CHECK_EQ_STATUS(decode_rollback(rbk.data(), rbk.size(), pos), Status::Ok);
  CHECK(pos == 1234);
  ErrorPayload e{3, "boom"}, e2;
  auto eb = encode_error(e);
  CHECK_EQ_STATUS(decode_error(eb.data(), eb.size(), e2), Status::Ok);
  CHECK(e2.code == 3 && e2.message == "boom");
}

// ---- loopback ------------------------------------------------------------------------------

// A mock worker: handshake, then answers every DECODE_STEP with an Argmax RESULT whose id is the
// sum of the first token and the boundary byte sum, until SESSION_END or the link drops.
struct MockWorker {
  TcpListener listener;
  std::thread th;
  std::atomic<int> steps{0};
  Status handshake_status = Status::Ok;
  std::string handshake_reason;
  Status end_status = Status::Ok;
  HelloInfo info = worker_info();

  bool start() {
    std::string err;
    if (listener.listen("127.0.0.1", 0, &err) != Status::Ok) return false;
    th = std::thread([this] { run(); });
    return true;
  }
  void run() {
    TcpSocket s;
    std::string err;
    if (listener.accept(s, deadline_after(5s), &err) != Status::Ok) { end_status = Status::Timeout; return; }
    s.tune({});
    ClusterLink link(std::move(s));
    HelloInfo master;
    handshake_status = worker_handshake(link, info, master, handshake_reason, 2s);
    if (handshake_status != Status::Ok) return;
    Frame f;
    for (;;) {
      Status st = link.recv(f, 3s);
      if (st != Status::Ok) { end_status = st; return; }
      if (f.header.type == MsgType::SessionEnd) { end_status = Status::Ok; return; }
      if (f.header.type == MsgType::Ping) {
        (void)link.send(MsgType::Pong, f.header.session, f.header.seq, f.payload, 1s);
        continue;
      }
      if (f.header.type != MsgType::DecodeStep) { end_status = Status::Protocol; return; }
      StepView v;
      if (decode_step(f.payload.data(), f.payload.size(), v) != Status::Ok) { end_status = Status::BadPayload; return; }
      std::uint64_t sum = 0;
      for (std::uint64_t i = 0; i < v.boundary_bytes; ++i) sum += v.boundary[i];
      ResultPayload r; r.mode = ResultMode::Argmax; r.n_tokens = 1; r.k = 1;
      r.ids = {static_cast<std::int32_t>((v.token_ids.empty() ? 0 : v.token_ids[0]) + sum % 100000)};
      steps++;
      st = link.send(MsgType::Result, f.header.session, f.header.seq, encode_result(r), 1s);
      if (st != Status::Ok) { end_status = st; return; }
    }
  }
  ~MockWorker() { if (th.joinable()) th.join(); }
};

Status connect_master(const MockWorker &w, std::unique_ptr<ClusterLink> &out) {
  TcpSocket s;
  std::string err;
  Status st = tcp_connect("127.0.0.1", w.listener.bound_port(), s, deadline_after(2s), &err);
  if (st != Status::Ok) return st;
  s.tune({});
  out = std::make_unique<ClusterLink>(std::move(s));
  return Status::Ok;
}

void test_session_roundtrip() {
  MockWorker w;
  CHECK(w.start());
  std::unique_ptr<ClusterLink> m;
  CHECK_EQ_STATUS(connect_master(w, m), Status::Ok);
  HelloInfo peer; std::string reason;
  CHECK_EQ_STATUS(master_handshake(*m, master_info(), peer, reason, 2s), Status::Ok);
  CHECK(peer.role == NodeRole::Worker);

  // Many sizes, including ones far above the socket buffer, so send/recv see partial transfers.
  for (std::size_t bytes : {std::size_t(0), std::size_t(1), std::size_t(16384), std::size_t(65536 * 4 * 4),
                            std::size_t(9u << 20)}) {
    std::vector<std::uint8_t> tensor(bytes);
    std::iota(tensor.begin(), tensor.end(), std::uint8_t(3));
    std::uint64_t sum = 0;
    for (auto b : tensor) sum += b;
    const std::int32_t tok = 1000;
    auto prefix = encode_step_prefix(7, &tok, 1, bytes, nullptr, 0);
    const std::uint64_t seq = 100 + bytes;
    CHECK_EQ_STATUS(m->send(MsgType::DecodeStep, 5, seq, 0, prefix.data(), prefix.size(),
                            tensor.data(), tensor.size(), 5s), Status::Ok);
    Frame f;
    CHECK_EQ_STATUS(m->recv_expect(MsgType::Result, f, 5s), Status::Ok);
    CHECK(f.header.seq == seq && f.header.session == 5);
    ResultPayload r;
    CHECK_EQ_STATUS(decode_result(f.payload.data(), f.payload.size(), r), Status::Ok);
    CHECK(r.ids.size() == 1 && r.ids[0] == static_cast<std::int32_t>(1000 + sum % 100000));
  }
  // Ping/pong keeps the seq
  std::vector<std::uint8_t> none;
  CHECK_EQ_STATUS(m->send(MsgType::Ping, 1, 77, none, 1s), Status::Ok);
  Frame f;
  CHECK_EQ_STATUS(m->recv_expect(MsgType::Pong, f, 2s), Status::Ok);
  CHECK(f.header.seq == 77);
  CHECK_EQ_STATUS(m->send(MsgType::SessionEnd, 5, 0, none, 1s), Status::Ok);
  w.th.join();
  CHECK_EQ_STATUS(w.end_status, Status::Ok);
  CHECK(w.steps == 5);
}

void test_handshake_mismatch() {
  MockWorker w;
  w.info.split_layer = 20;   // the worker thinks the split is elsewhere
  CHECK(w.start());
  std::unique_ptr<ClusterLink> m;
  CHECK_EQ_STATUS(connect_master(w, m), Status::Ok);
  HelloInfo peer; std::string reason;
  CHECK_EQ_STATUS(master_handshake(*m, master_info(), peer, reason, 2s), Status::Mismatch);
  CHECK(reason.find("split layer") != std::string::npos);
  w.th.join();
  CHECK_EQ_STATUS(w.handshake_status, Status::Mismatch);
}

// Raw bytes straight onto the socket: what a broken or hostile peer might send.
void test_bad_frames() {
  { // bad magic
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b));
    std::uint8_t junk[kHeaderSize] = {};
    CHECK_EQ_STATUS(p.a.send_all(junk, sizeof(junk), deadline_after(1s)), Status::Ok);
    Frame f;
    CHECK_EQ_STATUS(rx.recv(f, 1s), Status::BadMagic);
  }
  { // oversized length: rejected before any payload allocation
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b));
    Header h; h.type = MsgType::DecodeStep; h.payload_len = 1ull << 40;
    std::uint8_t hdr[kHeaderSize]; encode_header(h, hdr);
    CHECK_EQ_STATUS(p.a.send_all(hdr, sizeof(hdr), deadline_after(1s)), Status::Ok);
    Frame f;
    CHECK_EQ_STATUS(rx.recv(f, 1s), Status::TooLarge);
    CHECK(f.payload.capacity() < (1u << 20));
  }
  { // wrong protocol version
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b));
    Header h;
    h.type = MsgType::Ping;
    h.version = kProtocolVersion + 1;
    std::uint8_t hdr[kHeaderSize]; encode_header(h, hdr);
    CHECK_EQ_STATUS(p.a.send_all(hdr, sizeof(hdr), deadline_after(1s)), Status::Ok);
    Frame f;
    CHECK_EQ_STATUS(rx.recv(f, 1s), Status::BadVersion);
  }
  { // truncated payload, then the peer closes: Closed, not a hang
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b));
    Header h; h.type = MsgType::DecodeStep; h.payload_len = 1000;
    std::uint8_t hdr[kHeaderSize]; encode_header(h, hdr);
    std::uint8_t part[100] = {};
    CHECK_EQ_STATUS(p.a.send_all2(hdr, sizeof(hdr), part, sizeof(part), deadline_after(1s)), Status::Ok);
    p.a.close();
    Frame f;
    CHECK_EQ_STATUS(rx.recv(f, 2s), Status::Closed);
  }
  { // truncated header
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b));
    std::uint8_t part[10] = {};
    CHECK_EQ_STATUS(p.a.send_all(part, sizeof(part), deadline_after(1s)), Status::Ok);
    p.a.close();
    Frame f;
    CHECK_EQ_STATUS(rx.recv(f, 2s), Status::Closed);
  }
  { // clean close at a frame boundary
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b));
    p.a.close();
    Frame f;
    CHECK_EQ_STATUS(rx.recv(f, 2s), Status::Closed);
  }
}

void test_stall_and_dribble() {
  { // peer says nothing: the deadline fires
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b));
    Frame f;
    const auto t0 = Clock::now();
    CHECK_EQ_STATUS(rx.recv(f, 150ms), Status::Timeout);
    const auto dt = std::chrono::duration_cast<Millis>(Clock::now() - t0);
    CHECK(dt >= 140ms && dt < 1500ms);
  }
  { // peer stalls half-way through a frame: Timeout, with the whole-frame deadline
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b));
    Header h; h.type = MsgType::DecodeStep; h.payload_len = 64;
    std::uint8_t hdr[kHeaderSize]; encode_header(h, hdr);
    CHECK_EQ_STATUS(p.a.send_all(hdr, sizeof(hdr), deadline_after(1s)), Status::Ok);
    Frame f;
    CHECK_EQ_STATUS(rx.recv(f, 150ms), Status::Timeout);
  }
  { // a frame arriving one byte at a time is reassembled correctly
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b));
    const std::int32_t tok = 5;
    auto prefix = encode_step_prefix(0, &tok, 1, 0, nullptr, 0);
    Header h; h.type = MsgType::DecodeStep; h.seq = 9; h.payload_len = prefix.size();
    std::vector<std::uint8_t> all(kHeaderSize);
    encode_header(h, all.data());
    all.insert(all.end(), prefix.begin(), prefix.end());
    std::thread tx([&] {
      for (std::uint8_t b : all) { (void)p.a.send_all(&b, 1, deadline_after(1s)); std::this_thread::sleep_for(1ms); }
    });
    Frame f;
    CHECK_EQ_STATUS(rx.recv(f, 5s), Status::Ok);
    tx.join();
    CHECK(f.header.seq == 9 && f.payload == prefix);
  }
  { // back-to-back frames in one TCP segment are split correctly
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b)), tx(std::move(p.a));
    std::vector<std::uint8_t> small{1, 2, 3};
    for (std::uint64_t i = 0; i < 20; ++i) CHECK_EQ_STATUS(tx.send(MsgType::Ping, 1, i, small, 1s), Status::Ok);
    for (std::uint64_t i = 0; i < 20; ++i) {
      Frame f;
      CHECK_EQ_STATUS(rx.recv(f, 1s), Status::Ok);
      CHECK(f.header.seq == i && f.payload == small);
    }
  }
}

void test_worker_dies_mid_session() {
  MockWorker w;
  CHECK(w.start());
  std::unique_ptr<ClusterLink> m;
  CHECK_EQ_STATUS(connect_master(w, m), Status::Ok);
  HelloInfo peer; std::string reason;
  CHECK_EQ_STATUS(master_handshake(*m, master_info(), peer, reason, 2s), Status::Ok);
  // The worker's loop ends when it reads a frame it does not expect (a Result), closing its socket.
  std::vector<std::uint8_t> none;
  CHECK_EQ_STATUS(m->send(MsgType::Result, 1, 1, none, 1s), Status::Ok);
  w.th.join();
  CHECK_EQ_STATUS(w.end_status, Status::Protocol);
  Frame f;
  // MockWorker's destructor path closed the accepted socket when run() returned: the master sees EOF
  // (the socket object lives in run(); it is destroyed on return).
  CHECK_EQ_STATUS(m->recv(f, 2s), Status::Closed);
}

void test_connect_failures() {
  // Nothing listens: the deadline fires instead of hanging.
  std::string err;
  TcpListener l;
  CHECK_EQ_STATUS(l.listen("127.0.0.1", 0, &err), Status::Ok);
  const std::uint16_t dead_port = l.bound_port();
  l.close();
  TcpSocket s;
  const auto t0 = Clock::now();
  CHECK_EQ_STATUS(tcp_connect("127.0.0.1", dead_port, s, deadline_after(300ms), &err, 20ms), Status::Timeout);
  const auto dt = std::chrono::duration_cast<Millis>(Clock::now() - t0);
  CHECK(dt >= 250ms && dt < 2000ms);
  // The worker starts late: connect keeps retrying and succeeds.
  TcpListener late;
  CHECK_EQ_STATUS(late.listen("127.0.0.1", 0, &err), Status::Ok);
  std::thread th([&] { TcpSocket c; (void)late.accept(c, deadline_after(3s), nullptr); });
  CHECK_EQ_STATUS(tcp_connect("127.0.0.1", late.bound_port(), s, deadline_after(2s), &err), Status::Ok);
  th.join();
  // accept deadline
  TcpListener quiet;
  CHECK_EQ_STATUS(quiet.listen("127.0.0.1", 0, &err), Status::Ok);
  TcpSocket none;
  CHECK_EQ_STATUS(quiet.accept(none, deadline_after(100ms), &err), Status::Timeout);

  std::string host; std::uint16_t port = 0;
  CHECK(parse_endpoint("127.0.0.1:7600", host, port) && host == "127.0.0.1" && port == 7600);
  CHECK(!parse_endpoint("127.0.0.1", host, port));
  CHECK(!parse_endpoint("127.0.0.1:", host, port));
  CHECK(!parse_endpoint("127.0.0.1:99999", host, port));
  CHECK(!parse_endpoint(":80", host, port));
  CHECK(!parse_endpoint("h:8x", host, port));
}

void test_cancel_unblocks_recv() {
  Pair p; CHECK(make_pair(p));
  ClusterLink rx(std::move(p.b));
  std::thread th([&] { std::this_thread::sleep_for(100ms); rx.shutdown(); });
  Frame f;
  const auto t0 = Clock::now();
  CHECK_EQ_STATUS(rx.recv(f, 10s), Status::Closed);
  th.join();
  CHECK(Clock::now() - t0 < 3s);
}

void test_sim() {
  CHECK(!LinkSim{}.active());
  LinkSim sim; sim.latency_us = 2000; sim.bandwidth_mbps = 100;
  CHECK(sim.active() && sim.describe().find("SIMULATED") != std::string::npos);
  CHECK(LinkSim{}.describe() == "off");
  const std::size_t payload = 16384 - kHeaderSize;   // a 16 KB frame: 1.31 ms on a 100 Mb/s pipe
  const double ser_ms = static_cast<double>(payload + kHeaderSize) * 8 / 100.0 / 1000.0;
  std::vector<std::uint8_t> data(payload, 7);
  { // one frame arrives after serialization + latency, not before
    Pair p; CHECK(make_pair(p));
    ClusterLink tx(std::move(p.a)), rx(std::move(p.b));
    tx.set_sim(sim);
    Frame f;
    const auto t0 = Clock::now();
    CHECK_EQ_STATUS(tx.send(MsgType::Ping, 1, 1, data, 1s), Status::Ok);
    CHECK(Clock::now() - t0 < 1ms);                                  // the sender does not block
    CHECK_EQ_STATUS(rx.recv(f, 2s), Status::Ok);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    CHECK(ms >= ser_ms + 2.0 - 0.2 && ms < ser_ms + 2.0 + 15.0);
  }
  { // a burst queues behind itself: n frames take n * serialization + latency, in order
    Pair p; CHECK(make_pair(p));
    ClusterLink tx(std::move(p.a)), rx(std::move(p.b));
    tx.set_sim(sim);
    const auto t0 = Clock::now();
    for (std::uint64_t i = 0; i < 10; ++i) CHECK_EQ_STATUS(tx.send(MsgType::Ping, 1, i, data, 1s), Status::Ok);
    CHECK(Clock::now() - t0 < 20ms);
    Frame f;
    for (std::uint64_t i = 0; i < 10; ++i) { CHECK_EQ_STATUS(rx.recv(f, 2s), Status::Ok); CHECK(f.header.seq == i); }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    CHECK(ms >= 10 * ser_ms + 2.0 - 0.5 && ms < 10 * ser_ms + 2.0 + 20.0);
  }
  { // frames still queued when the link is destroyed are delivered
    Pair p; CHECK(make_pair(p));
    ClusterLink rx(std::move(p.b));
    {
      ClusterLink tx(std::move(p.a));
      tx.set_sim(sim);
      CHECK_EQ_STATUS(tx.send(MsgType::Ping, 1, 5, data, 1s), Status::Ok);
    }
    Frame f;
    CHECK_EQ_STATUS(rx.recv(f, 2s), Status::Ok);
    CHECK(f.header.seq == 5 && f.payload == data);
  }
  { // concurrent senders never interleave frames
    Pair p; CHECK(make_pair(p));
    ClusterLink tx(std::move(p.a)), rx(std::move(p.b));
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t)
      ts.emplace_back([&, t] {
        std::vector<std::uint8_t> d(50000, static_cast<std::uint8_t>(t));
        for (int i = 0; i < 20; ++i) (void)tx.send(MsgType::Ping, 1, t * 100 + i, d, 5s);
      });
    Frame f;
    for (int i = 0; i < 80; ++i) {
      CHECK_EQ_STATUS(rx.recv(f, 5s), Status::Ok);
      const auto want = static_cast<std::uint8_t>(f.header.seq / 100);
      bool uniform = f.payload.size() == 50000;
      for (auto b : f.payload) if (b != want) { uniform = false; break; }
      CHECK(uniform);
    }
    for (auto &t : ts) t.join();
  }
}

}  // namespace

int main() {
  test_header();
  test_reader_bounds();
  test_hello();
  test_step_result();
  test_session_roundtrip();
  test_handshake_mismatch();
  test_bad_frames();
  test_stall_and_dribble();
  test_worker_dies_mid_session();
  test_connect_failures();
  test_cancel_unblocks_recv();
  test_sim();
  if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
  std::puts("cluster_net_test: all passed");
  return 0;
}
