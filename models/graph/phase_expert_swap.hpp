#pragma once
// Adaptive contents for the decode-hot extension (PhaseExpertCache). The GPU assist copies some of
// a layer's missed experts from RAM to a staging ring on the core GPU in every decode step and used
// to drop them. Here they stay: an in-card copy puts each into the extension slot whose expert was
// used least, and later steps find it in VRAM. No additional PCIe traffic: separate host copies
// were measured to cost more than their extra hits return (docs/models/nemochonk-flash.md).
//
// Every extension expert keeps its copy in the DDR pool, so nothing moves back to RAM; the
// permanent hot sets do not change.
//
//   during a step   keep() starts the in-card copy into a slot whose expert the running step does
//   not route to after the step  after_step() waits for the copies and rewrites the route tables of
//   the extension and the CPU lanes
//
// Nothing depends on the timing of a copy: equal requests in equal state place every expert
// identically.

#include "early_ready_lane.hpp"
#include "expert_store.hpp"
#include "graph_core.hpp"
#include "phase_expert_cache.hpp"

#include <algorithm>
#include <initializer_list>
#include <vector>

namespace zeromoe::graph {

class PhaseExpertSwap {
 public:
  using Lanes = decltype(GraphCore::early_ready);
  struct Stats {
    uint64_t swaps = 0, uses = 0, uses_swapped = 0;
  };

  ~PhaseExpertSwap() {
    if (!stream_) return;
    cudaStreamSynchronize(stream_);
    cudaStreamDestroy(stream_);
  }
  PhaseExpertSwap() = default;
  PhaseExpertSwap(const PhaseExpertSwap &) = delete;
  PhaseExpertSwap &operator=(const PhaseExpertSwap &) = delete;

  bool active() const { return stream_ != nullptr; }
  const Stats &stats() const { return stats_; }

  // Call after every PhaseExpertCache::prepare_decode(). The contents outlive a release and refill,
  // and so do the use counts.
  void attach(PhaseExpertCache &cache, int n_layers) {
    if (!cache.active()) return;
    if (active()) {  // a refill may have given up slots at the end of a layer, or regained them
      for (int l = 0; l < n_layers; ++l)
        slots_[size_t(l)].resize(cache.layer(l) ? cache.layer(l)->hot.experts.size() : 0);
      return;
    }
    device_ = cache.device();
    if (!on_device([&] {
          return cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) == cudaSuccess;
        })) {
      stream_ = nullptr;
      LOG_WARN("[EXPERT-SWAP] no copy stream; the decode extension keeps its startup experts\n");
      return;
    }
    slots_.resize(size_t(n_layers));
    size_t count = 0;
    for (int l = 0; l < n_layers; ++l)
      if (const auto *layer = cache.layer(l)) {
        slots_[size_t(l)].resize(layer->hot.experts.size());
        count += layer->hot.experts.size();
      }
    LOG_INFO("[EXPERT-SWAP] on: %zu slots of the decode extension follow the experts in use\n",
             count);
  }

  // Lets the lane of `layer` hand over what its assist on the core GPU has just computed.
  void bind(PhaseExpertCache &cache, EarlyReadyLane &lane, int layer) {
    if (!active() || !cache.layer(layer)) return;
    lane.on_assisted = [this, &cache, &lane, layer](const EarlyReadyLane::StagedExpert &e) {
      keep(cache, lane, layer, e);
    };
    // The next assist overwrites the ring.
    lane.before_assist = [this] {
      if (cudaStreamSynchronize(stream_) != cudaSuccess)
        GGML_ABORT("[EXPERT-SWAP] in-card copy failed");
    };
  }

  // After a decode step has finished on every device. `ran`: the lanes of the graph that ran;
  // `lanes`: those of all decode graphs that exist. False: the tables may be stale and no graph may
  // run on them.
  bool after_step(PhaseExpertCache &cache, const Lanes &ran,
                  std::initializer_list<const Lanes *> lanes) {
    if (!active() || !cache.active()) return true;
    ++step_;
    for (const auto &[l, lane] : ran) {
      const auto *layer = cache.layer(l);
      if (!layer) continue;
      for (int32_t e : lane->last_route_ids) {
        const int32_t s = layer->hot.slot_by_expert[size_t(e)];
        if (s < 0) continue;
        Slot &slot = slots_[size_t(l)][size_t(s)];
        slot.last_step = step_;
        ++slot.uses;
        ++stats_.uses;
        stats_.uses_swapped += slot.swapped;
      }
    }
    if (kept_.empty()) return true;
    const bool ok = on_device([&] {
      if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
      for (const Kept &k : kept_) {
        const int out = cache.layer(k.layer)->hot.experts[size_t(k.slot)];
        cache.replace(k.layer, k.slot, k.expert);
        for (const Lanes *set : lanes)
          if (const auto it = set->find(k.layer); it != set->end()) {
            it->second->set_route(out, true);
            it->second->set_route(k.expert, false);
          }
        slots_[size_t(k.layer)][size_t(k.slot)] = {step_, 1, true, false};
      }
      std::sort(kept_.begin(), kept_.end(),
                [](const Kept &a, const Kept &b) { return a.layer < b.layer; });
      for (size_t i = 0; i < kept_.size(); ++i)
        if ((i == 0 || kept_[i].layer != kept_[i - 1].layer) &&
            !cache.upload_routes(kept_[i].layer, stream_))
          return false;
      return cudaStreamSynchronize(stream_) == cudaSuccess;
    });
    stats_.swaps += kept_.size();
    kept_.clear();
    if (!ok) LOG_ERROR("[EXPERT-SWAP] failed: %s\n", cudaGetErrorString(cudaGetLastError()));
    return ok;
  }

 private:
  struct Slot {
    uint64_t last_step = 0, uses = 0;
    bool swapped = false;  // holds an expert that was not there at startup
    bool taken = false;    // receives an expert in the running step
  };
  struct Kept {
    int layer, slot, expert;
  };

  template <class F>
  bool on_device(const F &f) const {
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device_) != cudaSuccess)
      return false;
    const bool ok = f();
    cudaSetDevice(previous);
    return ok;
  }

  void keep(PhaseExpertCache &cache, const EarlyReadyLane &lane, int layer,
            const EarlyReadyLane::StagedExpert &e) {
    auto &slots = slots_[size_t(layer)];
    const auto &hot = cache.layer(layer)->hot;
    const auto &routed = lane.last_route_ids;
    // One use weighs as much as one step of recency (simulated on recorded routes: 0 to 1 best, 4
    // and more worse).
    int victim = -1;
    uint64_t lowest = UINT64_MAX;
    for (size_t s = 0; s < slots.size(); ++s) {
      const uint64_t score = slots[s].last_step + slots[s].uses;
      if (slots[s].taken || score >= lowest ||
          std::find(routed.begin(), routed.end(), hot.experts[s]) != routed.end())
        continue;
      lowest = score;
      victim = int(s);
    }
    if (victim < 0) return;
    const bool ok = on_device([&] {
      uint8_t *dst = cache.slot(layer, victim);
      for (int k = 0; k < 3; ++k) {
        if (e.bytes[k] && cudaMemcpyAsync(dst, e.plane[k], e.bytes[k], cudaMemcpyDeviceToDevice,
                                          stream_) != cudaSuccess)
          return false;
        dst += e.bytes[k];
      }
      return true;
    });
    if (!ok)
      GGML_ABORT("[EXPERT-SWAP] in-card copy failed: %s", cudaGetErrorString(cudaGetLastError()));
    slots[size_t(victim)].taken = true;
    kept_.push_back({layer, victim, e.expert});
  }

  std::vector<std::vector<Slot>> slots_;  // [layer][slot]
  std::vector<Kept> kept_;                // of the running step
  cudaStream_t stream_ = nullptr;
  int device_ = -1;
  uint64_t step_ = 0;
  Stats stats_;
};

}  // namespace zeromoe::graph
