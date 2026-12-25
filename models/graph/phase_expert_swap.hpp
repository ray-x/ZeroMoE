#pragma once
// Adaptive contents for the decode-hot extension (PhaseExpertCache): between decode steps, experts the CPU lane just computed
// replace extension experts that are no longer routed. Policy: expert_promotion.hpp; study: docs/design/expert-promotion.md.
//
// Only the extension's slots change. Every expert in it keeps its copy in the DDR pool, so nothing is ever moved back to RAM,
// and the permanent hot sets, which have no such copy, stay as they are.
//
//   after step n    note the routed experts, plan swaps: each victim leaves the route tables now (the CPU lane owns it again),
//                   and the copies start on their own stream
//   during step n+1 the copies land; no table points at their slots
//   after step n+1  the incoming experts enter the route tables
//
// An expert is published exactly one step after it was planned, whatever the copy's timing, so equal requests in equal state
// place every expert identically.

#include "early_ready_lane.hpp"
#include "expert_promotion.hpp"
#include "expert_store.hpp"
#include "graph_core.hpp"
#include "phase_expert_cache.hpp"

#include <initializer_list>
#include <memory>
#include <vector>

namespace zeromoe::graph {

class PhaseExpertSwap {
 public:
  using Lanes = decltype(GraphCore::early_ready);

  ~PhaseExpertSwap() {
    if (!stream_) return;
    cudaStreamSynchronize(stream_);
    cudaStreamDestroy(stream_);
  }
  PhaseExpertSwap() = default;
  PhaseExpertSwap(const PhaseExpertSwap &) = delete;
  PhaseExpertSwap &operator=(const PhaseExpertSwap &) = delete;

  bool active() const { return policy_ != nullptr && !failed_; }
  const PromotionStats *stats() const { return policy_ ? &policy_->stats() : nullptr; }

  // Call after PhaseExpertCache::prepare_decode(). The policy keeps its counts when the cache was only released and refilled.
  bool attach(PhaseExpertCache &cache, zeromoe::offload::ExpertStore &store, const PromotionConfig &cfg, int n_layers, int n_experts,
              const std::function<bool(int, int)> &permanent_hot) {
    if (policy_ || failed_ || !cache.active()) return active();
    if (!on_device(cache.device(), [&] { return cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) == cudaSuccess; })) {
      LOG_WARN("[EXPERT-SWAP] no copy stream; the decode extension keeps its startup experts\n");
      failed_ = true;
      return false;
    }
    std::vector<std::vector<int>> slots(static_cast<size_t>(n_layers));
    eligible_.assign(size_t(n_layers) * size_t(n_experts), 0);
    n_experts_ = n_experts;
    size_t candidates = 0;
    for (int l = 0; l < n_layers; ++l) {
      const auto *layer = cache.layer(l);
      if (!layer) continue;
      slots[size_t(l)] = layer->hot.experts;
      // Only page-locked experts: the copy runs without the CPU, and the pool never evicts them.
      for (int e = 0; e < n_experts; ++e)
        if (!permanent_hot(l, e) && store.is_pinned(l, e) && store.residency().ready({l, e})) {
          eligible_[index(l, e)] = 1;
          ++candidates;
        }
    }
    policy_ = std::make_unique<ExpertPromotionPolicy>(cfg, n_experts, slots);
    LOG_INFO("[EXPERT-SWAP] on: %zu experts in RAM may enter the decode extension; %d per token, +%d for the first %d tokens\n",
             candidates, cfg.cap, cfg.burst_extra, cfg.burst_tokens);
    return true;
  }

  void begin_request() { if (policy_) policy_->begin_request(); }

  // After a decode step of `tokens` tokens has finished on every device. `ran` holds the step's routed experts; `lanes` are the
  // lanes of all decode graphs that exist. False: the tables may be stale, and no graph may run on them.
  bool after_step(PhaseExpertCache &cache, zeromoe::offload::ExpertStore &store, const Lanes &ran,
                  std::initializer_list<const Lanes *> lanes, int tokens) {
    if (!active() || !cache.active()) return true;
    for (int l = 0; l < int(eligible_.size()) / n_experts_; ++l) {  // in layer order: the policy's clock counts routes
      const auto it = ran.find(l);
      if (it == ran.end()) continue;
      for (int32_t e : it->second->last_route_ids)
        if (eligible_[index(l, e)]) policy_->note_routed(l, e);
    }
    if (!publish(cache, lanes)) return false;
    pending_ = policy_->plan(tokens);
    if (pending_.empty()) return upload(cache);
    for (const auto &a : pending_) {
      cache.vacate(a.layer, a.slot);
      for (const Lanes *set : lanes) set_owner(*set, a.layer, a.expert_out, true);
      dirty_.push_back(a.layer);
    }
    if (!upload(cache)) return false;  // before the copies overwrite the victims' slots
    const bool copied = on_device(cache.device(), [&] {
      for (const auto &a : pending_) {
        uint8_t *dst = cache.slot(a.layer, a.slot);
        for (int k = 0; k < 3; ++k) {
          const size_t n = store.arena().plane_bytes(a.layer, k);
          if (n && cudaMemcpyAsync(dst, store.arena().ptr(a.layer, a.expert_in, k), n, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return false;
          dst += n;
          bytes_ += n;
        }
      }
      return true;
    });
    return copied || fail("copy");
  }

  // Publishes the copies in flight. Call before building a decode graph (it reads the cache's expert list) and before
  // releasing the cache.
  bool settle(PhaseExpertCache &cache, std::initializer_list<const Lanes *> lanes) {
    return !policy_ || !cache.active() || (publish(cache, lanes) && upload(cache));
  }

  uint64_t bytes() const { return bytes_; }

 private:
  size_t index(int l, int e) const { return size_t(l) * size_t(n_experts_) + size_t(e); }

  template <class F> static bool on_device(int device, const F &f) {
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return false;
    const bool ok = f();
    cudaSetDevice(previous);
    return ok;
  }
  static void set_owner(const Lanes &lanes, int layer, int expert, bool cpu) {
    const auto it = lanes.find(layer);
    if (it != lanes.end()) it->second->set_route(expert, cpu);
  }
  bool publish(PhaseExpertCache &cache, std::initializer_list<const Lanes *> lanes) {
    if (pending_.empty()) return true;
    if (!on_device(cache.device(), [&] { return cudaStreamSynchronize(stream_) == cudaSuccess; })) return fail("copy");
    for (const auto &a : pending_) {
      cache.occupy(a.layer, a.slot, a.expert_in);
      for (const Lanes *set : lanes) set_owner(*set, a.layer, a.expert_in, false);
      policy_->confirm(a);
      dirty_.push_back(a.layer);
    }
    pending_.clear();
    return true;
  }
  bool upload(PhaseExpertCache &cache) {
    if (dirty_.empty()) return true;
    std::sort(dirty_.begin(), dirty_.end());
    dirty_.erase(std::unique(dirty_.begin(), dirty_.end()), dirty_.end());
    const bool ok = on_device(cache.device(), [&] {
      for (int l : dirty_) if (!cache.upload_routes(l, stream_)) return false;
      return cudaStreamSynchronize(stream_) == cudaSuccess;
    });
    dirty_.clear();
    return ok || fail("route table upload");
  }
  bool fail(const char *what) {
    LOG_ERROR("[EXPERT-SWAP] %s failed: %s\n", what, cudaGetErrorString(cudaGetLastError()));
    failed_ = true;
    return false;
  }

  std::unique_ptr<ExpertPromotionPolicy> policy_;
  std::vector<PromotionAction> pending_;  // planned after the last step; their copies are in flight
  std::vector<int> dirty_;                // layers whose device tables differ from the host's
  std::vector<uint8_t> eligible_;         // [layer * n_experts + expert]
  cudaStream_t stream_ = nullptr;
  int n_experts_ = 0;
  uint64_t bytes_ = 0;
  bool failed_ = false;
};

}  // namespace zeromoe::graph
