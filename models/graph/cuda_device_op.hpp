#pragma once

#include <cstdint>

struct ggml_tensor;

namespace zeromoe::graph {

// An engine-owned device operation inside a ggml CUDA graph split.
//
// The patched ggml CUDA backend (patches/ggml-host-node/0001) hands any CPY
// node whose `extra` is set to the engine's host-node hook together with the
// backend's CUDA stream. A marker whose `extra` points at this context is
// dispatched to `enqueue`, which launches the engine's own kernels on that
// stream, reading the node's sources and writing node->data. Nothing is
// copied to the host and no CPU split is created.
//
// enqueue must be stream-ordered only: no allocation, no host synchronization
// and no per-call varying kernel arguments, because ggml may capture the
// split into a CUDA graph and replay it without calling enqueue again.
struct CudaDeviceOpContext {
  static constexpr uint64_t kMagic = 0x5a4d4445564f5031ull;  // "ZMDEVOP1"
  uint64_t magic = kMagic;
  bool (*enqueue)(const ggml_tensor *node, void *cuda_stream, void *user) = nullptr;
  void *user = nullptr;
};

}  // namespace zeromoe::graph
