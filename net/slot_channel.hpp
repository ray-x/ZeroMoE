// slot_channel.hpp -- fixed pool of equally sized buffers handed between two threads by index.
//
// The memory is supplied by the caller (the engine passes cudaMallocHost memory, tests pass an aligned
// slab), allocated once. A slot moves producer -> consumer -> producer through two SPSC rings of
// descriptors; the bytes themselves never move and nothing is allocated after construction.
//
//   producer thread:  try_acquire(d) -> fill data(d) -> publish(d)
//   consumer thread:  try_take(d)    -> use  data(d)  -> release(d)
//
// A slot is owned by exactly one thread at a time; ownership changes only through the rings, whose
// release/acquire ordering makes the slot's bytes visible to the new owner.
#pragma once

#include "spsc_ring.hpp"

#include <cstddef>
#include <cstdint>

namespace zeromoe::net {

struct SlotDesc {
  std::uint32_t index = 0;
  std::uint32_t len = 0;    // valid bytes
  std::uint64_t seq = 0;    // caller's sequence number
  std::uint32_t tag = 0;    // caller's meaning (message type, chunk id, ...)
  std::uint32_t reserved = 0;
};
static_assert(std::is_trivially_copyable_v<SlotDesc>);

template <std::size_t RingN>  // slot count is RingN (a power of two)
class SlotChannel {
 public:
  SlotChannel(std::byte *memory, std::size_t slot_bytes) : mem_(memory), slot_bytes_(slot_bytes) {
    for (std::uint32_t i = 0; i < RingN; ++i) {
      SlotDesc d;
      d.index = i;
      free_.try_push(d);
    }
  }
  static constexpr std::size_t slot_count() { return RingN; }
  std::size_t slot_bytes() const { return slot_bytes_; }
  std::byte *data(const SlotDesc &d) const { return mem_ + static_cast<std::size_t>(d.index) * slot_bytes_; }

  // ---- producer thread ----
  bool try_acquire(SlotDesc &d) noexcept { return free_.try_pop(d); }
  bool acquire(SlotDesc &d, const WaitPolicy &w = {}) noexcept { return free_.pop_wait(d, w); }
  bool publish(const SlotDesc &d) noexcept { return filled_.try_push(d); }  // never full: <= RingN slots exist

  // ---- consumer thread ----
  bool try_take(SlotDesc &d) noexcept { return filled_.try_pop(d); }
  bool take(SlotDesc &d, const WaitPolicy &w = {}) noexcept { return filled_.pop_wait(d, w); }
  bool release(const SlotDesc &d) noexcept { return free_.try_push(d); }

 private:
  std::byte *mem_;
  std::size_t slot_bytes_;
  SpscRing<SlotDesc, RingN> free_;    // consumer -> producer: empty slots
  SpscRing<SlotDesc, RingN> filled_;  // producer -> consumer: full slots
};

}  // namespace zeromoe::net
