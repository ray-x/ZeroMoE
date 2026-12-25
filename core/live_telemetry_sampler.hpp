#pragma once
// Background half of live_telemetry.hpp: copies the tiered cache's slot tables into the shared mapping.
//
// The VRAM slot table changes in some thirty places (preload, demand upload, promotion, swap, eviction). Copying it
// at a fixed low rate observes all of them without a hook in each. Both cache locks are only ever try_lock'd: when
// the engine holds one, this tick is skipped, so the sampler never queues ahead of the decode thread. It makes no
// CUDA calls after start().

#include "engine.hpp"
#include "gpu_topology.hpp"
#include "live_telemetry.hpp"
#include "logger.hpp"
#include "ram_manager.hpp"
#include "request_stats.hpp"

#include <condition_variable>
#include <mutex>
#include <thread>

namespace zeromoe::live {

class Sampler {
 public:
  Sampler() = default;
  Sampler(const Sampler &) = delete;
  Sampler &operator=(const Sampler &) = delete;
  ~Sampler() { stop(); }

  // Call once the VRAM slot table has its final size. A failure is logged and leaves telemetry off.
  void start(StreamingEngine &engine, GpuTopology &topology, RAMSafetyManager &ram) {
    const auto &c = engine.model_file.architecture_config;
    Shape s;
    s.n_layers = c.n_layers; s.n_experts = c.n_experts; s.topk = c.topk;
    s.topo_cap = topology.expert_vram_cache.size() + topology.active_layer_slots.size() + 256;
    s.model = zeromoe::stats::Sink::instance().model();
    s.family = engine.family_ops.graph_model ? engine.family_ops.graph_model->name() : "";
    for (int l = 0; l < c.n_layers; ++l)
      s.layer_bytes.push_back(l < c.first_dense ? 0 : expert_bytes(engine, l));
    for (const auto &dev : topology.devices) {
      char bus[32] = {};
      if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev.id) == cudaSuccess) s.gpus.emplace_back(dev.id, bus);
    }
    std::string error;
    if (!channel_.open(s, "", error)) {
      LOG_WARN("[TELEMETRY] unavailable: %s\n", error.c_str());
      return;
    }
    engine_ = &engine; topology_ = &topology; ram_ = &ram;
    g_channel.store(&channel_, std::memory_order_release);
    thread_ = std::thread([this] { loop(); });
    LOG_INFO("[TELEMETRY] publishing to %s every %d ms\n", channel_.path().c_str(), kPeriodMs);
  }

  // Startup preload has finished writing the DDR tier: include it from now on.
  void ready() {
    if (!thread_.joinable()) return;
    channel_.set_phase(Phase::Idle);
    scan_ram_.store(true, std::memory_order_release);
  }

  void stop() {
    if (!thread_.joinable()) return;
    { std::lock_guard<std::mutex> lock(mu_); stopping_ = true; }
    cv_.notify_all();
    thread_.join();
    g_channel.store(nullptr, std::memory_order_release);
    channel_.close();
  }

 private:
  static constexpr int kPeriodMs = 50;
  static constexpr int kRamEvery = 20;  // the DDR scan touches every expert record: once a second

  static size_t expert_bytes(const StreamingEngine &engine, int layer) {
    if (const size_t n = engine.compute_expert_slab_bytes(layer)) return n;
    // Inkling stores gate and up in one tensor, which the engine's own size function does not know.
    size_t total = 0;
    for (const char *name : {".ffn_gate_up_exps.weight", ".ffn_down_exps.weight"}) {
      const auto it = engine.model_file.tensors.find("blk." + std::to_string(layer) + name);
      if (it != engine.model_file.tensors.end()) total += it->second.size_bytes;
    }
    return total / size_t(std::max(1, engine.model_file.architecture_config.n_experts));
  }

  void loop() {
    std::unique_lock<std::mutex> lock(mu_);
    for (uint64_t tick = 0; !stopping_; ++tick) {
      lock.unlock();
      channel_.header()->heartbeat_ms.store(now_ms(), std::memory_order_relaxed);
      copy_vram();
      copy_routes();
      if (tick % kRamEvery == 0 && scan_ram_.load(std::memory_order_acquire)) copy_ram();
      lock.lock();
      cv_.wait_for(lock, std::chrono::milliseconds(kPeriodMs), [&] { return stopping_; });
    }
  }

  static uint64_t pack(const ExpertLocation &s, uint32_t extra) {
    const SlotState st = s.layer_idx < 0 || s.expert_id < 0 ? SlotState::Free
                         : s.upload_ready                    ? SlotState::Ready
                                                             : SlotState::Uploading;
    return pack_slot(s.gpu_id, st == SlotState::Free ? s.pool_layer : s.layer_idx, s.expert_id, st,
                     extra | (s.pinned ? kPinned : 0) | (s.ddr_backed ? kDdrBacked : 0), s.hit_count);
  }

  void copy_vram() {
    std::unique_lock<std::recursive_mutex> lock(topology_->cache_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return;
    const uint32_t cap = channel_.header()->topo_cap;
    std::atomic<uint64_t> *out = channel_.topo();
    uint32_t n = 0;
    for (const auto &s : topology_->expert_vram_cache)
      if (n < cap) out[n++].store(pack(s, 0), std::memory_order_relaxed);
    for (const auto &s : topology_->active_layer_slots)
      if (n < cap) out[n++].store(pack(s, kActiveArea), std::memory_order_relaxed);
    channel_.header()->topo_count.store(n, std::memory_order_release);
  }

  void copy_routes() {
    const size_t cells = size_t(channel_.layers()) * size_t(channel_.experts());
    const auto copy = [&](const std::vector<std::atomic<uint64_t>> &src, bool prefill) {
      if (src.size() < cells) return;
      std::atomic<uint32_t> *dst = channel_.routes(prefill);
      bool any = false;
      for (size_t i = 0; i < cells; ++i) {
        const uint32_t v = uint32_t(src[i].load(std::memory_order_relaxed));
        any = any || v != 0;
        dst[i].store(v, std::memory_order_relaxed);
      }
      if (any) channel_.add_flag(kRoutes);
    };
    if (!channel_.direct_routes()) copy(engine_->route_freq, false);
    copy(engine_->route_freq_prefill, true);
  }

  void copy_ram() {
    if (channel_.direct_ram()) return;  // the graph's own DDR tier reports each change
    std::unique_lock<std::mutex> lock(ram_->ram_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return;
    const size_t E = size_t(channel_.experts());
    std::vector<uint8_t> held(size_t(channel_.layers()) * E, 0);
    for (size_t l = 0; l < engine_->layers_experts.size() && l < size_t(channel_.layers()); ++l) {
      const auto *arena = engine_->graph_ram_arena(int(l));
      const bool arena_pinned = arena && arena->pinned;
      for (const auto &b : engine_->layers_experts[l]) {
        // Compact graph arenas hold the bytes without a slab of the block's own.
        const bool shared = b.slab_from_shared_arena && b.gate_proj.host_ptr && !b.ram_loading;
        if ((b.slab_buffer || shared) && b.expert_id >= 0 && size_t(b.expert_id) < E)
          held[l * E + size_t(b.expert_id)] = b.slab_pinned || (shared && arena_pinned) ? 2 : 1;
      }
    }
    lock.unlock();
    for (size_t i = 0; i < held.size(); ++i) channel_.ram()[i].store(held[i], std::memory_order_relaxed);
    channel_.add_flag(kRamMap);
  }

  Channel channel_;
  StreamingEngine *engine_ = nullptr;
  GpuTopology *topology_ = nullptr;
  RAMSafetyManager *ram_ = nullptr;
  std::thread thread_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stopping_ = false;
  std::atomic<bool> scan_ram_{false};
};

}  // namespace zeromoe::live
