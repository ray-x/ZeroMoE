// cluster_link_test -- ping-pong latency and throughput over the cluster transport
// (docs/design/cluster-pipeline.md, phase 0). Uses the same net/ code as the engine, so what it
// measures is what the engine will get.
//
//   worker host:  cluster_link_test server --listen 0.0.0.0:7600
//   master host:  cluster_link_test client --peer 10.0.0.2:7600 [--sizes 16384,65536,1048576]
//                                          [--iters 2000] [--warmup 200] [--bulk-mb 256]
//                                          [--iface eno1] [--busy-poll-us 50] [--csv out.csv]
//                                          [--sim-latency-us 150 --sim-bandwidth-mbps 940]   (test aid, see below)
//                                          [--io blocking|epoll|uring] [--sqpoll] [--zc-kb N] [--spin-us N]
//   --io selects the I/O engine under the framed link: blocking sockets (default), the coroutine Proactor on epoll, or on
//   io_uring (raw syscalls). The two sides need not match. --sim-* applies to the blocking engine only.
//
// Loopback numbers are a floor for the software path; they say nothing about the real cable.
// --sim-* model a link in software (per direction, applied on both sides if set on both); a run with
// them is a model check, never a measurement.
#include "async_link.hpp"
#include "cluster_link.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace zeromoe::net;

namespace {

constexpr std::uint32_t kFlagEmptyReply = 1;  // "answer with an empty PONG" (bulk throughput mode)

struct Args {
  std::string mode, listen = "0.0.0.0:7600", peer = "127.0.0.1:7600", iface, csv;
  std::vector<std::size_t> sizes{16384, 65536, 1u << 20};
  int iters = 2000, warmup = 200, busy_poll_us = 0, bulk_mb = 256, timeout_s = 30;
  LinkSim sim;
  std::string io = "blocking";
  bool sqpoll = false;
  int zc_kb = 0, spin_us = 0;
  bool once = false;
};

void usage() {
  std::fputs("usage: cluster_link_test server|client [--listen H:P] [--peer H:P] [--sizes a,b,c]\n"
             "       [--iters N] [--warmup N] [--bulk-mb N] [--iface IF] [--busy-poll-us N]\n"
             "       [--csv FILE] [--timeout-s N] [--sim-latency-us N] [--sim-bandwidth-mbps N] [--once]\n", stderr);
}

bool parse(int argc, char **argv, Args &a) {
  if (argc < 2) return false;
  a.mode = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string k = argv[i];
    auto val = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
    if (k == "--once") { a.once = true; continue; }
    if (k == "--sqpoll") { a.sqpoll = true; continue; }
    const char *v = val();
    if (!v) return false;
    if (k == "--listen") a.listen = v;
    else if (k == "--peer") a.peer = v;
    else if (k == "--iface") a.iface = v;
    else if (k == "--csv") a.csv = v;
    else if (k == "--iters") a.iters = std::atoi(v);
    else if (k == "--warmup") a.warmup = std::atoi(v);
    else if (k == "--busy-poll-us") a.busy_poll_us = std::atoi(v);
    else if (k == "--bulk-mb") a.bulk_mb = std::atoi(v);
    else if (k == "--timeout-s") a.timeout_s = std::atoi(v);
    else if (k == "--io") a.io = v;
    else if (k == "--zc-kb") a.zc_kb = std::atoi(v);
    else if (k == "--spin-us") a.spin_us = std::atoi(v);
    else if (k == "--sim-latency-us") a.sim.latency_us = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    else if (k == "--sim-bandwidth-mbps") a.sim.bandwidth_mbps = std::atof(v);
    else if (k == "--sizes") {
      a.sizes.clear();
      std::string s = v;
      std::size_t pos = 0;
      while (pos <= s.size()) {
        const auto c = s.find(',', pos);
        const std::string tok = s.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
        if (!tok.empty()) a.sizes.push_back(static_cast<std::size_t>(std::strtoull(tok.c_str(), nullptr, 10)));
        if (c == std::string::npos) break;
        pos = c + 1;
      }
    } else return false;
  }
  return (a.io == "blocking" || a.io == "epoll" || a.io == "uring") && (a.mode == "server" || a.mode == "client") && a.iters > 0 && a.warmup >= 0 &&
         !a.sizes.empty() && a.bulk_mb >= 0 && a.bulk_mb <= 4096;
}

std::string read_sys(const std::string &iface, const char *file) {
  std::ifstream f("/sys/class/net/" + iface + "/" + file);
  std::string s;
  std::getline(f, s);
  return s;
}

void print_iface(const std::string &iface) {
  if (iface.empty()) return;
  const std::string speed = read_sys(iface, "speed"), mtu = read_sys(iface, "mtu");
  std::printf("iface %s: link speed %s Mb/s, mtu %s  (coalescing: ethtool -c %s)\n", iface.c_str(),
              speed.empty() ? "?" : speed.c_str(), mtu.empty() ? "?" : mtu.c_str(), iface.c_str());
}

double pct(const std::vector<double> &sorted, double p) {
  if (sorted.empty()) return 0;
  const std::size_t i = static_cast<std::size_t>(p * static_cast<double>(sorted.size() - 1) + 0.5);
  return sorted[i];
}

int run_server_blocking(const Args &a) {
  std::string host, err;
  std::uint16_t port = 0;
  if (!parse_endpoint(a.listen, host, port)) { std::fprintf(stderr, "bad --listen\n"); return 2; }
  TcpListener l;
  if (l.listen(host, port, &err) != Status::Ok) { std::fprintf(stderr, "listen: %s\n", err.c_str()); return 1; }
  std::printf("listening on %s:%u\n", host.c_str(), l.bound_port());
  std::fflush(stdout);
  for (;;) {
    TcpSocket s;
    if (l.accept(s, deadline_after(Millis(a.once ? a.timeout_s * 1000 : -1)), &err) != Status::Ok) {
      std::fprintf(stderr, "accept: %s\n", err.c_str());
      return 1;
    }
    SocketOptions so; so.busy_poll_us = a.busy_poll_us;
    s.tune(so);
    ClusterLink link(std::move(s));
    link.set_sim(a.sim);
    Frame f;
    std::vector<std::uint8_t> none;
    for (;;) {
      Status st = link.recv(f, Millis(a.timeout_s * 1000));
      if (st != Status::Ok) { std::fprintf(stderr, "session ended: %s\n", status_name(st)); break; }
      if (f.header.type == MsgType::SessionEnd) break;
      if (f.header.type != MsgType::Ping) continue;
      const bool empty = (f.header.flags & kFlagEmptyReply) != 0;
      st = link.send(MsgType::Pong, f.header.session, f.header.seq, 0, f.payload.data(),
                     empty ? 0 : f.payload.size(), nullptr, 0, Millis(a.timeout_s * 1000));
      if (st != Status::Ok) { std::fprintf(stderr, "send: %s\n", status_name(st)); break; }
    }
    if (a.once) return 0;
  }
}

int run_client_blocking(const Args &a) {
  std::string host, err;
  std::uint16_t port = 0;
  if (!parse_endpoint(a.peer, host, port)) { std::fprintf(stderr, "bad --peer\n"); return 2; }
  TcpSocket s;
  if (tcp_connect(host, port, s, deadline_after(Millis(a.timeout_s * 1000)), &err) != Status::Ok) {
    std::fprintf(stderr, "connect: %s\n", err.c_str());
    return 1;
  }
  SocketOptions so; so.busy_poll_us = a.busy_poll_us;
  s.tune(so);
  ClusterLink link(std::move(s));
  link.set_sim(a.sim);
  print_iface(a.iface);
  std::printf("link shim: %s\n", a.sim.describe().c_str());
  std::printf("peer %s, %d iters (+%d warmup), busy_poll_us=%d\n", a.peer.c_str(), a.iters, a.warmup, a.busy_poll_us);
  std::printf("%10s %10s %10s %10s %10s %10s %12s\n", "bytes", "min_us", "p50_us", "p99_us", "max_us", "mean_us", "MB/s(rt)");

  std::ofstream csv;
  if (!a.csv.empty()) { csv.open(a.csv); csv << "bytes,min_us,p50_us,p99_us,max_us,mean_us,mbps_roundtrip\n"; }

  const Millis to(a.timeout_s * 1000);
  Frame f;
  std::uint64_t seq = 0;
  for (std::size_t bytes : a.sizes) {
    if (bytes > kMaxPayloadBytes) { std::fprintf(stderr, "skip %zu: above max payload\n", bytes); continue; }
    std::vector<std::uint8_t> payload(bytes);
    for (std::size_t i = 0; i < bytes; ++i) payload[i] = static_cast<std::uint8_t>(i * 131 + 7);
    std::vector<double> us;
    us.reserve(static_cast<std::size_t>(a.iters));
    for (int i = 0; i < a.warmup + a.iters; ++i) {
      const auto t0 = Clock::now();
      Status st = link.send(MsgType::Ping, 1, ++seq, 0, payload.data(), payload.size(), nullptr, 0, to);
      if (st == Status::Ok) st = link.recv_expect(MsgType::Pong, f, to);
      if (st != Status::Ok) { std::fprintf(stderr, "size %zu iter %d: %s\n", bytes, i, status_name(st)); return 1; }
      if (f.header.seq != seq || f.payload != payload) { std::fprintf(stderr, "size %zu iter %d: echo mismatch\n", bytes, i); return 1; }
      if (i >= a.warmup) us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    const double mean = std::accumulate(us.begin(), us.end(), 0.0) / static_cast<double>(us.size());
    const double mbps = mean > 0 ? (2.0 * static_cast<double>(bytes)) / mean : 0;  // bytes/us == MB/s
    std::printf("%10zu %10.1f %10.1f %10.1f %10.1f %10.1f %12.1f\n", bytes, us.front(), pct(us, 0.5),
                pct(us, 0.99), us.back(), mean, mbps);
    if (csv) csv << bytes << ',' << us.front() << ',' << pct(us, 0.5) << ',' << pct(us, 0.99) << ',' << us.back()
                 << ',' << mean << ',' << mbps << '\n';
  }

  if (a.bulk_mb > 0) {  // one-way goodput: big payloads, empty replies
    const std::size_t chunk = 4u << 20;
    std::vector<std::uint8_t> payload(chunk, 0x5A);
    const int n = std::max(1, a.bulk_mb / 4);
    const auto t0 = Clock::now();
    for (int i = 0; i < n; ++i) {
      Status st = link.send(MsgType::Ping, 1, ++seq, kFlagEmptyReply, payload.data(), payload.size(), nullptr, 0, to);
      if (st == Status::Ok) st = link.recv_expect(MsgType::Pong, f, to);
      if (st != Status::Ok) { std::fprintf(stderr, "bulk: %s\n", status_name(st)); return 1; }
    }
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    const double mb = static_cast<double>(n) * static_cast<double>(chunk) / 1e6;
    std::printf("bulk one-way: %.0f MB in %.2f s = %.1f MB/s (%.0f Mb/s)\n", mb, sec, mb / sec, 8 * mb / sec);
  }
  std::vector<std::uint8_t> none;
  (void)link.send(MsgType::SessionEnd, 1, ++seq, none, to);
  return 0;
}

// ---- coroutine engines -----------------------------------------------------------------------------------------------

bool setup_loop(Proactor &p, const Args &a) {
  p.set_spin(std::chrono::microseconds(a.spin_us));
  if (a.io != "uring") return true;
  UringRing::Options o; o.sqpoll = a.sqpoll;
  std::string err;
  if (!p.enable_uring(o, &err)) { std::fprintf(stderr, "io_uring unavailable: %s\n", err.c_str()); return false; }
  std::printf("io engine: io_uring%s%s, spin %d us\n", a.sqpoll ? " +SQPOLL" : "", a.zc_kb ? " +zero-copy" : "", a.spin_us);
  return true;
}

Task<void> async_server(Proactor &p, const Args &a, TcpListener &l, int *rc) {
  TcpSocket s;
  std::string err;
  if (co_await async_accept(p, l, s, p.now() + (a.once ? Millis(a.timeout_s * 1000) : Millis(24 * 3600 * 1000)), &err) != Status::Ok) {
    std::fprintf(stderr, "accept: %s\n", err.c_str()); *rc = 1; co_return;
  }
  SocketOptions so; so.busy_poll_us = a.busy_poll_us;
  s.tune(so);
  AsyncLink link(p, std::move(s));
  if (a.zc_kb) link.set_zero_copy_threshold(static_cast<std::size_t>(a.zc_kb) * 1024);
  Frame f;
  for (;;) {
    Status st = co_await link.recv(f, p.now() + Millis(a.timeout_s * 1000));
    if (st != Status::Ok) { std::fprintf(stderr, "session ended: %s\n", status_name(st)); break; }
    if (f.header.type == MsgType::SessionEnd) break;
    if (f.header.type != MsgType::Ping) continue;
    const bool empty = (f.header.flags & kFlagEmptyReply) != 0;
    st = co_await link.send(MsgType::Pong, f.header.session, f.header.seq, 0, f.payload.data(),
                            empty ? 0 : f.payload.size(), nullptr, 0, p.now() + Millis(a.timeout_s * 1000));
    if (st != Status::Ok) { std::fprintf(stderr, "send: %s\n", status_name(st)); break; }
  }
}

Task<void> async_client(Proactor &p, const Args &a, const std::string &host, std::uint16_t port, int *rc) {
  TcpSocket s;
  std::string err;
  if (co_await async_connect(p, host, port, s, p.now() + Millis(a.timeout_s * 1000), &err) != Status::Ok) {
    std::fprintf(stderr, "connect: %s\n", err.c_str()); *rc = 1; co_return;
  }
  SocketOptions so; so.busy_poll_us = a.busy_poll_us;
  s.tune(so);
  AsyncLink link(p, std::move(s));
  if (a.zc_kb) link.set_zero_copy_threshold(static_cast<std::size_t>(a.zc_kb) * 1024);
  print_iface(a.iface);
  std::printf("peer %s, %d iters (+%d warmup), io=%s\n", a.peer.c_str(), a.iters, a.warmup, a.io.c_str());
  std::printf("%10s %10s %10s %10s %10s %10s %12s\n", "bytes", "min_us", "p50_us", "p99_us", "max_us", "mean_us", "MB/s(rt)");
  std::ofstream csv;
  if (!a.csv.empty()) { csv.open(a.csv); csv << "bytes,min_us,p50_us,p99_us,max_us,mean_us,mbps_roundtrip\n"; }
  const Millis to(a.timeout_s * 1000);
  Frame f;
  std::uint64_t seq = 0;
  for (std::size_t bytes : a.sizes) {
    if (bytes > kMaxPayloadBytes) continue;
    std::vector<std::uint8_t> payload(bytes);
    for (std::size_t i = 0; i < bytes; ++i) payload[i] = static_cast<std::uint8_t>(i * 131 + 7);
    std::vector<double> us;
    us.reserve(static_cast<std::size_t>(a.iters));
    for (int i = 0; i < a.warmup + a.iters; ++i) {
      const auto t0 = Clock::now();
      Status st = co_await link.send(MsgType::Ping, 1, ++seq, 0, payload.data(), payload.size(), nullptr, 0, p.now() + to);
      if (st == Status::Ok) st = co_await link.recv(f, p.now() + to);
      if (st != Status::Ok) { std::fprintf(stderr, "size %zu iter %d: %s\n", bytes, i, status_name(st)); *rc = 1; co_return; }
      if (f.header.seq != seq || f.payload != payload) { std::fprintf(stderr, "size %zu iter %d: echo mismatch\n", bytes, i); *rc = 1; co_return; }
      if (i >= a.warmup) us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    const double mean = std::accumulate(us.begin(), us.end(), 0.0) / static_cast<double>(us.size());
    const double mbps = mean > 0 ? (2.0 * static_cast<double>(bytes)) / mean : 0;
    std::printf("%10zu %10.1f %10.1f %10.1f %10.1f %10.1f %12.1f\n", bytes, us.front(), pct(us, 0.5), pct(us, 0.99), us.back(), mean, mbps);
    if (csv) csv << bytes << ',' << us.front() << ',' << pct(us, 0.5) << ',' << pct(us, 0.99) << ',' << us.back() << ',' << mean << ',' << mbps << '\n';
  }
  if (a.bulk_mb > 0) {
    const std::size_t chunk = 4u << 20;
    std::vector<std::uint8_t> payload(chunk, 0x5A);
    const int n = std::max(1, a.bulk_mb / 4);
    const auto t0 = Clock::now();
    for (int i = 0; i < n; ++i) {
      Status st = co_await link.send(MsgType::Ping, 1, ++seq, kFlagEmptyReply, payload.data(), payload.size(), nullptr, 0, p.now() + to);
      if (st == Status::Ok) st = co_await link.recv(f, p.now() + to);
      if (st != Status::Ok) { std::fprintf(stderr, "bulk: %s\n", status_name(st)); *rc = 1; co_return; }
    }
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    const double mb = static_cast<double>(n) * static_cast<double>(chunk) / 1e6;
    std::printf("bulk one-way: %.0f MB in %.2f s = %.1f MB/s (%.0f Mb/s)\n", mb, sec, mb / sec, 8 * mb / sec);
  }
  std::vector<std::uint8_t> none;
  (void)co_await link.send(MsgType::SessionEnd, 1, ++seq, none, p.now() + to);
}

int run_server(const Args &a) {
  if (a.io == "blocking") return run_server_blocking(a);
  std::string host, err; std::uint16_t port = 0;
  if (!parse_endpoint(a.listen, host, port)) { std::fprintf(stderr, "bad --listen\n"); return 2; }
  TcpListener l;
  if (l.listen(host, port, &err) != Status::Ok) { std::fprintf(stderr, "listen: %s\n", err.c_str()); return 1; }
  std::printf("listening on %s:%u\n", host.c_str(), l.bound_port());
  std::fflush(stdout);
  int rc = 0;
  do {
    Proactor p;
    if (!setup_loop(p, a)) return 1;
    p.run_until_complete(async_server(p, a, l, &rc));
  } while (!a.once && rc == 0);
  return rc;
}

int run_client(const Args &a) {
  if (a.io == "blocking") return run_client_blocking(a);
  std::string host; std::uint16_t port = 0;
  if (!parse_endpoint(a.peer, host, port)) { std::fprintf(stderr, "bad --peer\n"); return 2; }
  Proactor p;
  if (!setup_loop(p, a)) return 1;
  int rc = 0;
  p.run_until_complete(async_client(p, a, host, port, &rc));
  return rc;
}

}  // namespace

int main(int argc, char **argv) {
  Args a;
  if (!parse(argc, argv, a)) { usage(); return 2; }
  return a.mode == "server" ? run_server(a) : run_client(a);
}
