#pragma once
// What this machine can do with this model, measured at startup (docs/design/automatic-setup.md,
// sections 3 and 7).

#include <cstddef>
#include <string>
#include <vector>

class GGUFFile;

namespace zeromoe {

// One expert as the CPU probe needs it. Types are ggml type numbers; gate_bytes is 0 for experts
// without a gate.
struct ExpertShape {
  int n_embd = 0, n_ff = 0;
  int gate_type = -1, up_type = -1, down_type = -1;
  size_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
  size_t bytes() const { return gate_bytes + up_bytes + down_bytes; }
};

ExpertShape usual_expert(const GGUFFile &file);  // of the size most layers use

struct GpuCopyRate {
  int device = -1;
  std::string name;
  size_t total_vram = 0, free_vram = 0;
  int compute_major = 0;       // CUDA compute capability
  double alone_gbps = 0.0;     // pinned RAM to this GPU, GB/s; 0 = not measured
  double together_gbps = 0.0;  // the same while every other GPU copies too
};

struct HardwareFacts {
  std::vector<GpuCopyRate> gpus;
  size_t ram_available = 0;
  int logical_cpus = 0, physical_cores = 0;
  int cpu_threads = 0;       // the fastest thread count tried
  double cpu_expert_ms = 0;  // one expert, one token, weights read from RAM; 0 = not measured
  double cpu_group_ms =
      0;  // the same per expert when four experts run as one operation, as in most graphs
  double probe_ms = 0;
};

// Uses about 0.4 GB of RAM and 64 MB per GPU for a moment. A probe that fails leaves its value at
// 0.
HardwareFacts measure_hardware(const std::vector<int> &devices, const ExpertShape &expert);

// The same for every visible GPU, measured once per process.
const HardwareFacts &measured_hardware(const ExpertShape &expert);

// Milliseconds to copy one expert at `gbps`; 0 when unknown.
inline double expert_copy_ms(size_t bytes, double gbps) {
  return gbps > 0.0 ? (double)bytes / (gbps * 1.0e6) : 0.0;
}

}  // namespace zeromoe
