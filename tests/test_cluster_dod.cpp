// SPSC ring, slot channel and in-place codecs (docs/design/cluster-pipeline.md, "Communication architecture").
#include "cluster_protocol.hpp"
#include "slot_channel.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace zeromoe::net;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

namespace {

void test_ring_basics() {
  SpscRing<std::uint32_t, 8> r;
  std::uint32_t v = 0;
  CHECK(!r.try_pop(v));
  for (std::uint32_t i = 0; i < 8; ++i) CHECK(r.try_push(i));
  CHECK(!r.try_push(99));                       // full: capacity is exactly N
  CHECK(r.size_approx() == 8);
  for (std::uint32_t i = 0; i < 8; ++i) { CHECK(r.try_pop(v)); CHECK(v == i); }
  CHECK(!r.try_pop(v));
  for (std::uint32_t round = 0; round < 1000; ++round) {   // wrap-around many times
    CHECK(r.try_push(round)); CHECK(r.try_push(round + 1));
    CHECK(r.try_pop(v) && v == round); CHECK(r.try_pop(v) && v == round + 1);
  }
}

void test_ring_stress() {
  SpscRing<std::uint64_t, 64> r;
  constexpr std::uint64_t kN = 2'000'000;
  std::atomic<bool> in_order{true};
  std::thread cons([&] {
    std::uint64_t want = 0, v = 0;
    while (want < kN) {
      if (!r.pop_wait(v, WaitPolicy{20us, Clock::now() + 5s})) { in_order = false; return; }
      if (v != want++) { in_order = false; return; }
    }
  });
  for (std::uint64_t i = 0; i < kN; ++i)
    if (!r.push_wait(i, WaitPolicy{20us, Clock::now() + 5s})) { in_order = false; break; }
  cons.join();
  CHECK(in_order.load());
}

void test_ring_blocking() {
  SpscRing<int, 4> r;
  int v = 0;
  { // timeout
    const auto t0 = Clock::now();
    CHECK(!r.pop_wait(v, WaitPolicy{0us, Clock::now() + 80ms}));
    const auto dt = Clock::now() - t0;
    CHECK(dt >= 70ms && dt < 1s);
  }
  { // a sleeping consumer is woken by a push
    std::atomic<int> got{-1};
    std::thread c([&] { int x = 0; if (r.pop_wait(x, WaitPolicy{0us, Clock::now() + 5s})) got = x; });
    std::this_thread::sleep_for(100ms);               // let it go to sleep on the semaphore
    const auto t0 = Clock::now();
    CHECK(r.try_push(42));
    c.join();
    CHECK(got.load() == 42 && Clock::now() - t0 < 500ms);
  }
  { // a sleeping producer is woken by a pop
    for (int i = 0; i < 4; ++i) CHECK(r.try_push(i));
    std::atomic<bool> pushed{false};
    std::thread p([&] { pushed = r.push_wait(7, WaitPolicy{0us, Clock::now() + 5s}); });
    std::this_thread::sleep_for(100ms);
    CHECK(r.try_pop(v) && v == 0);
    p.join();
    CHECK(pushed.load());
    CHECK(!r.push_wait(8, WaitPolicy{0us, Clock::now() + 50ms}));   // still full: times out
  }
}

// Every slot carries its sequence number at both ends. A slot owned by two threads at once, or released
// while still in use, shows up as a mismatch.
void test_slot_channel() {
  constexpr std::size_t kSlots = 4, kBytes = 4096;
  alignas(64) static std::byte mem[kSlots * kBytes];
  SlotChannel<kSlots> ch(mem, kBytes);
  constexpr std::uint64_t kN = 200'000;
  std::atomic<bool> good{true};
  std::thread consumer([&] {
    SlotDesc d;
    for (std::uint64_t i = 0; i < kN; ++i) {
      if (!ch.take(d, WaitPolicy{20us, Clock::now() + 5s})) { good = false; return; }
      std::uint64_t head, tail;
      std::memcpy(&head, ch.data(d), 8);
      std::memcpy(&tail, ch.data(d) + d.len - 8, 8);
      if (d.seq != i || head != i || tail != i || d.len != 64 + (i % 1000)) good = false;
      ch.release(d);
    }
  });
  SlotDesc d;
  for (std::uint64_t i = 0; i < kN; ++i) {
    if (!ch.acquire(d, WaitPolicy{20us, Clock::now() + 5s})) { good = false; break; }
    d.len = static_cast<std::uint32_t>(64 + (i % 1000));
    d.seq = i;
    std::memcpy(ch.data(d), &i, 8);
    std::memcpy(ch.data(d) + d.len - 8, &i, 8);
    ch.publish(d);
  }
  consumer.join();
  CHECK(good.load());
  // All slots are back in the pool.
  int free_slots = 0;
  while (ch.try_acquire(d)) ++free_slots;
  CHECK(free_slots == static_cast<int>(kSlots));
}

void test_inplace_codecs() {
  const std::int32_t toks[3] = {11, -1, 70000};
  const std::uint8_t carry[4] = {9, 8, 7, 6};
  std::uint8_t buf[256];
  const std::size_t n = encode_step_prefix_into(buf, sizeof(buf), 5, toks, 3, 16, carry, 4);
  CHECK(n == step_prefix_size(3, 4));
  CHECK(encode_step_prefix_into(buf, n - 1, 5, toks, 3, 16, carry, 4) == 0);   // too small: refuses, writes nothing useful
  auto ref_bytes = encode_step_prefix(5, toks, 3, 16, carry, 4);
  CHECK(ref_bytes.size() == n && std::memcmp(ref_bytes.data(), buf, n) == 0);      // identical to the vector form
  std::vector<std::uint8_t> frame(buf, buf + n);
  for (int i = 0; i < 16; ++i) frame.push_back(static_cast<std::uint8_t>(i));
  StepRef s;
  CHECK(decode_step_ref(frame.data(), frame.size(), s) == Status::Ok);
  CHECK(s.pos_base == 5 && s.n_tokens == 3 && s.token(0) == 11 && s.token(1) == -1 && s.token(2) == 70000);
  CHECK(s.carry[0] == 9 && s.boundary[15] == 15 && s.boundary_bytes == 16 && s.prompt_end == 0);
  CHECK(decode_step_ref(frame.data(), frame.size() - 1, s) == Status::BadPayload);

  // Optional prompt_end appends four bytes without changing legacy frames.
  const std::size_t np = encode_step_prefix_into(buf, sizeof(buf), 5, toks, 3, 16, carry, 4, 8192);
  CHECK(np == n + 4 && np == step_prefix_size(3, 4, 8192));
  std::vector<std::uint8_t> frame_prompt(buf, buf + np);
  for (int i = 0; i < 16; ++i) frame_prompt.push_back(static_cast<std::uint8_t>(i));
  CHECK(decode_step_ref(frame_prompt.data(), frame_prompt.size(), s) == Status::Ok);
  CHECK(s.prompt_end == 8192 && s.boundary[15] == 15 && s.carry[0] == 9);
  StepView sv;
  CHECK(decode_step(frame_prompt.data(), frame_prompt.size(), sv) == Status::Ok && sv.prompt_end == 8192);

  const std::int32_t ids[6] = {1, 2, 3, 4, 5, -6};
  const float lg[6] = {0.5f, -1.f, 2.f, 3.f, 4.f, 5.5f};
  const float carry_f[4] = {0.25f, 0.5f, 0.75f, 1.0f};
  const std::size_t rn = encode_result_into(buf, sizeof(buf), ResultMode::TopK, 2, 3, ids, lg, 1, 2, 3, carry_f, sizeof(carry_f));
  CHECK(rn == result_size(ResultMode::TopK, 2, 3, sizeof(carry_f)));
  ResultRef r;
  CHECK(decode_result_ref(buf, rn, r) == Status::Ok);
  CHECK(r.n_tokens == 2 && r.k == 3 && r.id(5) == -6 && r.logit(2) == 2.f && r.us_compute == 2);
  CHECK(r.carry_bytes == sizeof(carry_f) && std::memcmp(r.carry, carry_f, sizeof(carry_f)) == 0);
  ResultPayload full;
  CHECK(decode_result(buf, rn, full) == Status::Ok && full.ids.size() == 6 && full.logits[5] == 5.5f && full.carry.size() == sizeof(carry_f));
  CHECK(encode_result(full).size() == rn);
  CHECK(encode_result_into(buf, rn - 1, ResultMode::TopK, 2, 3, ids, lg, 1, 2, 3, carry_f, sizeof(carry_f)) == 0);
  CHECK(decode_result_ref(buf, rn - 1, r) == Status::BadPayload);   // truncated carry
  // overflow-sized shape is rejected, not trusted
  std::uint8_t evil[24] = {};
  evil[4] = evil[5] = evil[6] = evil[7] = 0xFF;   // n_tokens = 2^32-1
  evil[8] = evil[9] = evil[10] = evil[11] = 0xFF; // k = 2^32-1
  CHECK(decode_result_ref(evil, sizeof(evil), r) == Status::BadPayload);
}

}  // namespace

int main() {
  test_ring_basics();
  test_ring_stress();
  test_ring_blocking();
  test_slot_channel();
  test_inplace_codecs();
  if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
  std::puts("cluster_dod_test: all passed");
  return 0;
}
