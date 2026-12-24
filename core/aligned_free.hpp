#pragma once
// Releases memory obtained from posix_memalign(). Plain free() is correct everywhere except Windows, where aligned blocks
// carry their own header and free() on one corrupts the heap.
#include <cstdlib>

inline void zm_aligned_free(void *p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  std::free(p);
#endif
}
