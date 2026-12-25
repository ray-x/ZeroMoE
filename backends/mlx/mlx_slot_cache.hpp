#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace zeromoe::mlx {

// Decides which experts occupy a fixed number of equally sized slots. Holds no
// tensor data, so the policy is testable without MLX.
//
// Every use lifts an expert's score to the current clock plus `bonus` per
// token that selected it; the lowest score is evicted. bonus = 0 is LRU.
class SlotCache {
public:
  struct Use {
    int expert = 0;
    int count = 0;
  };

  SlotCache(int slots, uint64_t bonus) : bonus_(bonus), slots_(slots) {
    for (int s = slots; s-- > 0;)
      free_.push_back(s);
  }

  int slots() const { return slots_; }
  size_t resident() const { return entries_.size(); }
  uint64_t hits = 0, misses = 0, evictions = 0;

  int find(int layer, int expert) const {
    const auto it = entries_.find(key(layer, expert));
    return it == entries_.end() ? -1 : it->second.slot;
  }

  // Gives every expert of one layer's batch a slot and returns the
  // (expert, slot) pairs whose data must be read. Experts of the same batch
  // never evict each other. `uses` must hold distinct experts.
  std::vector<std::pair<int, int>> acquire(int layer,
                                           const std::vector<Use> &uses) {
    begin_batch(true);
    return add(layer, uses);
  }

  // A batch may span several layers: begin_batch(), then add() per layer. A
  // step that is evaluated again passes new_step = false for the repeats, so
  // that each expert is counted as used once.
  void begin_batch(bool new_step) {
    ++clock_;
    if (new_step)
      step_ = clock_;
  }
  std::vector<std::pair<int, int>> add(int layer,
                                       const std::vector<Use> &uses) {
    std::vector<std::pair<int, int>> load;
    std::vector<Use> missing;
    for (const Use &u : uses) {
      const auto it = entries_.find(key(layer, u.expert));
      if (it == entries_.end()) {
        missing.push_back(u);
        continue;
      }
      const bool counted = it->second.batch >= step_;
      it->second.batch = clock_;
      if (counted)
        continue;
      ++hits;
      it->second.score =
          std::max(it->second.score, clock_) + bonus_ * uint64_t(u.count);
    }
    misses += missing.size();
    if (missing.size() > free_.size())
      evict(missing.size() - free_.size());
    for (const Use &u : missing) {
      load.emplace_back(u.expert, take(layer, u.expert,
                                       clock_ + bonus_ * uint64_t(u.count)));
    }
    return load;
  }

  // Fills a free slot without counting a use; -1 when none is free. Call in
  // descending order of expected use: later entries are evicted first.
  int warm(int layer, int expert) {
    if (free_.empty() || find(layer, expert) >= 0)
      return -1;
    const uint64_t score = uint64_t(slots_) - entries_.size();
    clock_ = std::max(clock_, uint64_t(slots_));
    return take(layer, expert, score);
  }

private:
  struct Entry {
    int slot = 0;
    uint64_t score = 0, batch = 0;
  };
  static uint64_t key(int layer, int expert) {
    return uint64_t(uint32_t(layer)) << 32 | uint32_t(expert);
  }
  int take(int layer, int expert, uint64_t score) {
    const int slot = free_.back();
    free_.pop_back();
    entries_[key(layer, expert)] = Entry{slot, score, clock_};
    return slot;
  }
  void evict(size_t n) {
    std::vector<std::pair<uint64_t, uint64_t>> order; // score, key
    order.reserve(entries_.size());
    for (const auto &[k, e] : entries_)
      if (e.batch != clock_)
        order.emplace_back(e.score, k);
    if (order.size() < n)
      throw std::runtime_error("expert batch exceeds the cache");
    std::nth_element(order.begin(), order.begin() + std::ptrdiff_t(n - 1),
                     order.end());
    for (size_t i = 0; i < n; ++i) {
      const auto it = entries_.find(order[i].second);
      free_.push_back(it->second.slot);
      entries_.erase(it);
    }
    evictions += n;
  }

  uint64_t bonus_ = 0, clock_ = 0, step_ = 1;
  int slots_ = 0;
  std::vector<int> free_;
  std::unordered_map<uint64_t, Entry> entries_;
};

} // namespace zeromoe::mlx
