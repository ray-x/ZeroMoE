#pragma once

// Faster copies (iq2_planes.hpp) of the experts that the CPU computes.
//
// The originals stay: the GPU gets its experts from them. Idle-priority threads make the copies
// while the engine already runs, in the order the caller gives (the most used experts outside VRAM
// first), until the byte limit or until the RAM guard refuses. An expert appears in layer() when
// its copy is complete; until then, and for all others, the CPU uses the original with the same
// result.

#include <sys/mman.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <utility>
#include <vector>

#include "iq2_planes.hpp"

namespace zeromoe {

class CpuExpertCopies {
 public:
  struct Layer {  // gate and up matrices of all experts; gate == nullptr: this layer gets no copies
    ggml_type type = GGML_TYPE_COUNT;
    const uint8_t *gate = nullptr, *up = nullptr;
    size_t gate_stride = 0, up_stride = 0;  // bytes from one expert to the next
    int64_t weights = 0;                    // of one matrix
  };
  // Asks for or gives back `bytes` of RAM.
  struct Budget {
    std::function<bool(size_t)> reserve;
    std::function<void(size_t)> release;
    std::function<void(const CpuExpertCopies &)>
        finished;  // optional: called by the last thread when the filling ends
  };

  CpuExpertCopies(std::vector<Layer> layers, int experts, Budget budget)
      : layers_(std::move(layers)),
        experts_(experts),
        budget_(std::move(budget)),
        table_(layers_.size() * static_cast<size_t>(experts), nullptr) {
    for (const Layer &l : layers_)
      if (l.gate) bytes_ = std::max(bytes_, expert_bytes(l.weights));
  }

  ~CpuExpertCopies() {
    stop_ = true;
    for (auto &t : threads_) t.join();
    for (const auto &[data, bytes] : chunks_) {
      ::munmap(data, bytes);
      budget_.release(bytes);
    }
  }
  CpuExpertCopies(const CpuExpertCopies &) = delete;
  CpuExpertCopies &operator=(const CpuExpertCopies &) = delete;

  static size_t expert_bytes(int64_t weights) { return 2 * iq2planes::row_bytes(weights); }

  // [expert] -> gate rows, then up rows; null while there is no copy. Entries change from null to a
  // copy once, atomically.
  const iq2planes::Block *const *layer(int l) const {
    const auto i = static_cast<size_t>(l);
    return i < layers_.size() && layers_[i].gate ? &table_[i * static_cast<size_t>(experts_)]
                                                 : nullptr;
  }

  // Copies the (layer, expert) pairs of `order` in the background. Call once.
  void fill(std::vector<std::pair<int, int>> order, size_t max_bytes, int threads) {
    if (!threads_.empty() || bytes_ == 0) return;
    order_ = std::move(order);
    limit_ = max_bytes / bytes_;
    planned_ = threads;
    for (int i = 0; i < threads; ++i) threads_.emplace_back([this] { work(); });
  }

  bool started() const { return !threads_.empty(); }
  bool filling() const { return finished_.load() < static_cast<int>(threads_.size()); }
  size_t count() const { return count_.load(std::memory_order_relaxed); }
  size_t bytes() const { return count() * bytes_; }

 private:
  static constexpr size_t kPerChunk = 32;

  void work() {
    // The engine pins its main thread; these run anywhere, and only when nothing else wants the
    // core.
    cpu_set_t all;
    CPU_ZERO(&all);
    for (unsigned c = 0; c < std::max(1u, std::thread::hardware_concurrency()); ++c)
      CPU_SET(c, &all);
    pthread_setaffinity_np(pthread_self(), sizeof(all), &all);
    const sched_param idle{};
    pthread_setschedparam(pthread_self(), SCHED_IDLE, &idle);
    for (;;) {
      // A thread takes 32 experts and their memory at a time.
      const size_t first = next_.fetch_add(kPerChunk);
      const size_t last = std::min({first + kPerChunk, order_.size(), limit_});
      if (stop_ || first >= last) break;
      const size_t bytes = (last - first) * bytes_;
      if (!budget_.reserve(bytes)) break;
      void *chunk =
          ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (chunk == MAP_FAILED) {
        budget_.release(bytes);
        break;
      }
      while (lock_.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
      chunks_.emplace_back(chunk, bytes);
      lock_.clear(std::memory_order_release);
      for (size_t i = first; i < last && !stop_; ++i)
        copy(order_[i], static_cast<uint8_t *>(chunk) + (i - first) * bytes_);
    }
    if (++finished_ == planned_ && budget_.finished) budget_.finished(*this);
  }

  void copy(std::pair<int, int> which, uint8_t *to) {
    const auto [l, e] = which;
    if (l < 0 || static_cast<size_t>(l) >= layers_.size() || e < 0 || e >= experts_ ||
        !layers_[static_cast<size_t>(l)].gate)
      return;
    const Layer &layer = layers_[static_cast<size_t>(l)];
    auto *block = reinterpret_cast<iq2planes::Block *>(to);
    iq2planes::convert(layer.type, layer.gate + static_cast<size_t>(e) * layer.gate_stride, block,
                       layer.weights);
    iq2planes::convert(layer.type, layer.up + static_cast<size_t>(e) * layer.up_stride,
                       block + layer.weights / 256, layer.weights);
    __atomic_store_n(
        &table_[static_cast<size_t>(l) * static_cast<size_t>(experts_) + static_cast<size_t>(e)],
        block, __ATOMIC_RELEASE);
    count_.fetch_add(1, std::memory_order_relaxed);
  }

  std::vector<Layer> layers_;
  int experts_ = 0;
  Budget budget_;
  std::vector<const iq2planes::Block *> table_;
  size_t bytes_ = 0;  // of one copy
  std::vector<std::pair<int, int>> order_;
  size_t limit_ = 0;
  std::atomic<size_t> next_{0}, count_{0};
  std::atomic<int> finished_{0};
  int planned_ = 0;
  std::atomic<bool> stop_{false};
  std::atomic_flag lock_ = ATOMIC_FLAG_INIT;
  std::vector<std::pair<void *, size_t>> chunks_;
  std::vector<std::thread> threads_;
};

}  // namespace zeromoe
