#pragma once

#include <cstddef>
#include <limits>

namespace inkling2 {
inline constexpr size_t kGraphWorkspaceReserve = 2ull << 30;

inline bool can_retain_prefill(size_t free_bytes, size_t prefill_workspace) {
  return prefill_workspace <= std::numeric_limits<size_t>::max() - kGraphWorkspaceReserve &&
         free_bytes >= prefill_workspace + kGraphWorkspaceReserve;
}
} // namespace inkling2
