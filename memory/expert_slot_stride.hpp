#pragma once
// Slot-stride arithmetic for VRAM expert slots shared across layers.
//
// A slot that any layer's expert may occupy, and that GGML reads in place as
// a quantized MUL_MAT_ID view, must be a whole number of rows of every routed
// projection it can hold. The common stride is therefore the least common
// multiple (LCM) of all those row sizes. With one quant type that LCM is small,
// but dynamic ("UD") files mix quant types across layers and the LCM grows
// multiplicatively: DeepSeek V4.1 Flash UD-IQ2_XXS has eight row sizes
// (594..1640 bytes) whose LCM is 22,076,901,000 bytes, so one "slot" for a
// 12 MB expert became 22 GB and no shared slot fit. GLM-5.3 UD-IQ2_M hit the
// same problem earlier (216 MB). Use these helpers instead of open-coding the
// padding, and treat shared_slot_stride_excessive() as a hard limit: when it
// is true, slots must be sized per layer (each layer's own row LCM is small).
#include <cstddef>
#include <cstdint>
#include <numeric>

namespace zeromoe {

// Upper bound on how much a shared slot may grow from row-alignment padding,
// relative to the largest expert it holds. Single-quant files pad by well
// under one row; anything past 2x is a mixed-quant LCM blow-up.
inline constexpr size_t kMaxSharedSlotPaddingFactor = 2;

// lcm(a, b) for positive values; SIZE_MAX when either input is SIZE_MAX or
// the result would overflow. 0 inputs are ignored (return the other value).
inline size_t lcm_saturating(size_t a, size_t b) {
  if (a == SIZE_MAX || b == SIZE_MAX) return SIZE_MAX;
  if (a == 0) return b;
  if (b == 0) return a;
  const size_t g = std::gcd(a, b);
  const size_t q = b / g;
  if (a > SIZE_MAX / q) return SIZE_MAX;
  return a * q;
}

// Smallest multiple of `alignment` that is >= `bytes`; SIZE_MAX when the
// alignment itself overflowed or the padded value would. alignment <= 1 means
// no constraint.
inline size_t padded_slot_stride(size_t bytes, size_t alignment) {
  if (alignment == SIZE_MAX) return SIZE_MAX;
  if (alignment <= 1) return bytes;
  const size_t rem = bytes % alignment;
  if (rem == 0) return bytes;
  const size_t add = alignment - rem;
  if (bytes > SIZE_MAX - add) return SIZE_MAX;
  return bytes + add;
}

// True when padding a shared slot of `bytes` to `alignment` would exceed
// kMaxSharedSlotPaddingFactor times the slot (or overflow).
inline bool shared_slot_stride_excessive(size_t bytes, size_t alignment) {
  if (bytes == 0) return false;
  const size_t padded = padded_slot_stride(bytes, alignment);
  if (padded == SIZE_MAX) return true;
  if (bytes > SIZE_MAX / kMaxSharedSlotPaddingFactor) return false;
  return padded > bytes * kMaxSharedSlotPaddingFactor;
}

}  // namespace zeromoe
