// miss_balance.hpp -- where a missed expert runs while generating (docs/design/automatic-setup.md,
// section 4). Every GPU link and the CPU is a worker; an expert goes to the one that would finish
// it first, so the number of misses in a layer decides: the first ones are copied, later ones stop
// waiting for the link. A copied expert also stays in VRAM for the next tokens, so the CPU must win
// by keep_value() of a copy.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace zeromoe::graph {

// llama.cpp --moe-cache-cpu-share: the part of the missed experts that the CPU computes, 0 to 1.
// Below 0 (default) the measured speeds decide. A setting of the whole process, written once at
// startup.
inline double &moe_cache_cpu_share() {
  static double share = -1.0;
  return share;
}
// Rounded to the nearest: whether the CPU gets the next expert when it has `on_cpu` of the `all`
// handed out so far.
inline bool cpu_share_takes(double share, double on_cpu, double all) {
  return on_cpu + 0.5 <= share * (all + 1.0) + 1e-9;
}

class MissBalance {
 public:
  static constexpr int kMaxGpus = 8;
  static constexpr int kCpu = -1;
  // Extra misses later per expert left on the CPU. Measured on V4.1 IQ1_S: 3.7 per 15.6 on one RTX
  // 3090, 5.6 per 8.7 with an RTX 5060 Ti beside it (2026-12-27).
  static constexpr double keep_value(size_t gpus) { return gpus > 1 ? 0.65 : 0.25; }

  // Measured at startup. GB/s is bytes per ns.
  void set_gpu(int device, double gbps) {
    if (valid(device) && gbps > 0.0) gbps_[(size_t)device] = gbps;
  }
  void set_cpu(double expert_ms, size_t expert_bytes) {
    if (expert_ms > 0.0 && expert_bytes > 0)
      cpu_ns_per_byte_ = expert_ms * 1.0e6 / (double)expert_bytes;
  }
  // A finished CPU job corrects the startup value slowly.
  void learn_cpu(double job_ms, size_t bytes) {
    if (job_ms > 0.0 && bytes > 0)
      cpu_ns_per_byte_ += 0.02 * (job_ms * 1.0e6 / (double)bytes - cpu_ns_per_byte_);
  }
  bool cpu_known() const { return cpu_ns_per_byte_ > 0.0; }
  double cpu_ms(size_t bytes) const { return cpu_ns_per_byte_ * (double)bytes / 1.0e6; }

  // Of `count` devices given by `device_at(i)`, the one that finishes `bytes` first.
  template <class DeviceAt>
  int best_gpu(size_t count, DeviceAt device_at, size_t bytes, double now_ns) const {
    int best = kCpu;
    double first = 0.0;
    for (size_t i = 0; i < count; ++i) {
      const int device = device_at(i);
      if (!valid(device)) continue;
      const double t = gpu_finish(device, bytes, now_ns);
      if (best == kCpu || t < first) {
        best = device;
        first = t;
      }
    }
    return best;
  }
  bool cpu_is_first(int best_device, size_t gpus, size_t bytes, double now_ns) const {
    if (const double share = moe_cache_cpu_share(); share >= 0.0)
      return cpu_known() && cpu_share_takes(share, on_cpu_, on_cpu_ + on_gpu_);
    return cpu_known() && valid(best_device) &&
           cpu_finish(bytes, now_ns) + keep_value(gpus) * copy_ns(best_device, bytes) <
               gpu_finish(best_device, bytes, now_ns);
  }
  // Whether the CPU would take part of `misses` equal experts of one layer.
  bool cpu_helps(size_t gpus, int misses, size_t bytes) const {
    MissBalance idle = *this;
    for (int i = 0; i < misses; ++i) {
      const int best = idle.best_gpu(gpus, [](size_t d) { return (int)d; }, bytes, 0.0);
      if (idle.cpu_is_first(best, gpus, bytes, 0.0)) return true;
      idle.give_gpu(best, bytes, 0.0);
    }
    return false;
  }
  void give_gpu(int device, size_t bytes, double now_ns) {
    if (valid(device)) gpu_free_ns_[(size_t)device] = gpu_finish(device, bytes, now_ns);
    ++on_gpu_;
  }
  void give_cpu(size_t bytes, double now_ns) {
    cpu_free_ns_ = cpu_finish(bytes, now_ns);
    ++on_cpu_;
  }

 private:
  static bool valid(int device) { return device >= 0 && device < kMaxGpus; }
  double copy_ns(int d, size_t bytes) const {
    return (double)bytes / (gbps_[(size_t)d] > 0.0
                                ? gbps_[(size_t)d]
                                : 12.0);  // not measured: every link counts the same
  }
  double gpu_finish(int d, size_t bytes, double now) const {
    return std::max(gpu_free_ns_[(size_t)d], now) + copy_ns(d, bytes);
  }
  double cpu_finish(size_t bytes, double now) const {
    return std::max(cpu_free_ns_, now) + (double)bytes * cpu_ns_per_byte_;
  }

  std::array<double, kMaxGpus> gbps_{}, gpu_free_ns_{};
  double cpu_ns_per_byte_ = 0.0, cpu_free_ns_ = 0.0;
  double on_cpu_ = 0.0, on_gpu_ = 0.0;  // experts handed out
};

}  // namespace zeromoe::graph
