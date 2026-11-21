// dspark_keep_warm.cu -- keep an otherwise idle GPU at its working clocks.
//
// The DSpark draft runs on its own GPU for ~6 ms once per decode pass and idles ~70 ms in between (while the target
// verifies). Idle, the GPU drops to low clocks and the next draft pass runs ~2 ms slower (5.8 -> 7.8 ms on an RTX
// 2080 Ti, measured with dspark_replay --gap-ms 70). One thread spinning on the SM clock for the idle span keeps the
// GPU at P0 with a negligible share of its SMs.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
__global__ void spin_kernel(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}
}  // namespace

// Launches a single-thread spin of about `microseconds` on `stream` (of the current device). Returns false on error.
extern "C" bool dspark_keep_warm_launch(void *stream, int microseconds) {
  int dev = 0, khz = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) != cudaSuccess)
    return false;
  const long long cycles = (long long)microseconds * (long long)khz / 1000;
  spin_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(cycles);
  return cudaGetLastError() == cudaSuccess;
}
