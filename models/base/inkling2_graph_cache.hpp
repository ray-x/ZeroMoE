#pragma once

#include <cstddef>
#include <limits>

namespace inkling2 {
// The descriptor-backed prefill mask's largest measured graph workspace on
// the RTX 5060 Ti is 317,896,704 bytes (S=1024, 11K prompt). Keep a 1 GiB
// reservation for CUDA and graph temporaries, more than 3x that bound.
inline constexpr size_t kGraphWorkspaceReserve = 1024ull << 20;

inline bool can_retain_prefill(size_t free_bytes, size_t prefill_workspace) {
  return prefill_workspace <= std::numeric_limits<size_t>::max() - kGraphWorkspaceReserve &&
         free_bytes >= prefill_workspace + kGraphWorkspaceReserve;
}
} // namespace inkling2
