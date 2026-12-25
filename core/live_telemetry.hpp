#pragma once
// Live telemetry: the running engine's state in a shared-memory file that another process can map read-only.
//
// Off unless --telemetry is given. When off, every hook below is one null-pointer check. When on, hooks are relaxed
// atomic stores into the mapping: no syscalls, locks, or allocation on the decode path. The slot tables of the
// tiered cache are copied by a low-rate sampler thread (live_telemetry_sampler.hpp).
//
// Readers map /dev/shm/zeromoe-live-<pid>. The layout is documented in docs/live-telemetry.md and pinned by the
// static_asserts here; bump kVersion on any change. Header-only and free of CUDA/ggml.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace zeromoe::live {

constexpr uint64_t kMagic = 0x3156494c454f4d5aull;  // "ZMOELIV1", little-endian
constexpr uint32_t kVersion = 2;
constexpr size_t kHeaderBytes = 4096;
constexpr uint32_t kStepRing = 512;
constexpr int kGpuSlots = 8;
constexpr int kRegionSlots = 8;

enum class Phase : uint32_t { Loading = 0, Idle = 1, Prefill = 2, Decode = 3, Stopping = 4 };
enum class SlotState : uint32_t { Absent = 0, Free = 1, Ready = 2, Uploading = 3 };
// VRAM of the engine outside the expert slots, by purpose. What no graph reports stays in the reader's remainder.
// Draft: weights, state and workspace of a draft model. Staging: fixed buffers that experts pass through.
enum class Region : uint32_t { Dense = 0, Context = 1, Graph = 2, PrefillGraph = 3, Draft = 4, Staging = 5 };
// kPinned: never chosen for eviction. Other slots are replaced by recency and frequency of use.
enum SlotFlag : uint32_t { kPinned = 1, kDdrBacked = 2, kPromoted = 4, kActiveArea = 8 };
enum HeaderFlag : uint32_t {
  kExactHits = 1,   // vram_hits/vram_misses are counted by the engine against the residency each step ran with
  kRoutes = 2,      // route counters are being fed
  kRamMap = 4,      // the DDR residency map is valid
  kGraphOverlay = 8,  // graph cell (layer, s) names the s-th topology slot of that layer instead of separate memory
};

// One VRAM slot in one word, so a reader never sees a torn slot:
// layer[0:12) expert[12:28) gpu[28:32) state[32:36) flags[36:44) hits[44:64). All-ones layer/expert/gpu means none; a
// free slot reserved for one layer keeps that layer.
constexpr uint64_t pack_slot(int gpu, int layer, int expert, SlotState state, uint32_t flags = 0, uint32_t hits = 0) {
  const uint64_t l = layer < 0 || layer > 0xffe ? 0xfff : uint64_t(layer);
  const uint64_t e = expert < 0 || expert > 0xfffe ? 0xffff : uint64_t(expert);
  const uint64_t g = gpu < 0 || gpu > 14 ? 15 : uint64_t(gpu);
  const uint64_t h = hits > 0xfffff ? 0xfffff : hits;
  return l | e << 12 | g << 28 | uint64_t(state) << 32 | uint64_t(flags & 0xff) << 36 | h << 44;
}

struct Header {
  std::atomic<uint64_t> magic;  // written last
  uint32_t version, pid, n_layers, n_experts, topo_cap, graph_cap;
  uint64_t off_topo, off_graph, off_route, off_route_prefill, off_ram, off_layer_bytes, total_bytes;
  std::atomic<uint32_t> topo_count, graph_count, phase, flags;
  std::atomic<uint64_t> heartbeat_ms;
  uint64_t start_ms;
  std::atomic<uint64_t> request_seq, request_start_ms, decode_start_ms;
  std::atomic<uint32_t> prompt_tokens, prompt_done, prompt_cached, generated;
  std::atomic<uint64_t> steps, vram_hits, vram_misses, promotions, evictions, prefill_us;
  uint32_t n_gpus, topk;
  char gpu_bus[8][16];
  int32_t gpu_id[8];
  char model[128];
  char family[64];
  uint64_t reserved;
  std::atomic<uint32_t> step_us[kStepRing];  // step i is at i % kStepRing; `steps` is published after it
  std::atomic<uint64_t> region_bytes[kGpuSlots][kRegionSlots];  // [CUDA device id][Region]
  uint64_t off_disk;                                            // u32 per expert: reads from the model files
  std::atomic<uint64_t> disk_reads, disk_bytes;                 // totals of the same reads
};
static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free);
static_assert(offsetof(Header, off_topo) == 32 && offsetof(Header, topo_count) == 88 &&
              offsetof(Header, heartbeat_ms) == 104 && offsetof(Header, prompt_tokens) == 144 &&
              offsetof(Header, steps) == 160 && offsetof(Header, n_gpus) == 208 && offsetof(Header, gpu_bus) == 216 &&
              offsetof(Header, model) == 376 && offsetof(Header, step_us) == 576 &&
              offsetof(Header, region_bytes) == 2624 && offsetof(Header, off_disk) == 3136 && sizeof(Header) <= kHeaderBytes);

struct Shape {
  int n_layers = 0, n_experts = 0, topk = 0;
  size_t topo_cap = 0;
  std::string model, family;
  std::vector<uint64_t> layer_bytes;                    // bytes of one expert, per layer
  std::vector<std::pair<int, std::string>> gpus;        // CUDA device id, PCI bus id
};

inline uint64_t now_ms() {
  using namespace std::chrono;
  return uint64_t(duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

class Channel {
 public:
  Channel() = default;
  Channel(const Channel &) = delete;
  Channel &operator=(const Channel &) = delete;
  ~Channel() { close(); }

  // `path` empty selects /dev/shm/zeromoe-live-<pid>. False (with a reason) leaves telemetry off.
  bool open(const Shape &s, std::string path, std::string &error) {
#if defined(__linux__)
    close();
    if (s.n_layers <= 0 || s.n_experts <= 0 || s.n_layers > 0xffe || s.n_experts > 0xfffe) {
      error = "the model has no routed experts";
      return false;
    }
    if (path.empty()) path = "/dev/shm/zeromoe-live-" + std::to_string(::getpid());
    const size_t cells = size_t(s.n_layers) * size_t(s.n_experts);
    const auto align = [](size_t v) { return (v + 63) & ~size_t(63); };
    const size_t topo = kHeaderBytes, graph = align(topo + s.topo_cap * 8), route = align(graph + cells * 8),
                 route_prefill = align(route + cells * 4), ram = align(route_prefill + cells * 4),
                 layer_bytes = align(ram + cells), disk = align(layer_bytes + size_t(s.n_layers) * 8),
                 total = align(disk + cells * 4);
    ::unlink(path.c_str());  // a leftover of an earlier process with this pid
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) { error = path + ": " + std::strerror(errno); return false; }
    void *m = MAP_FAILED;
    // posix_fallocate reserves the pages, so a full tmpfs fails here instead of as SIGBUS during decode.
    const int alloc = ::posix_fallocate(fd, 0, off_t(total));
    if (alloc == 0) m = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    const int map_errno = errno;
    ::close(fd);
    if (m == MAP_FAILED) {
      error = path + ": " + std::strerror(alloc ? alloc : map_errno);
      ::unlink(path.c_str());
      return false;
    }
    base_ = static_cast<uint8_t *>(m);
    bytes_ = total;
    path_ = path;
    h_ = reinterpret_cast<Header *>(base_);  // the file is zero-filled
    h_->version = kVersion; h_->pid = uint32_t(::getpid());
    h_->n_layers = uint32_t(s.n_layers); h_->n_experts = uint32_t(s.n_experts); h_->topk = uint32_t(s.topk);
    h_->topo_cap = uint32_t(s.topo_cap); h_->graph_cap = uint32_t(cells);
    h_->off_topo = topo; h_->off_graph = graph; h_->off_route = route; h_->off_route_prefill = route_prefill;
    h_->off_ram = ram; h_->off_layer_bytes = layer_bytes; h_->off_disk = disk; h_->total_bytes = total;
    h_->start_ms = now_ms();
    h_->heartbeat_ms = h_->start_ms;
    std::snprintf(h_->model, sizeof h_->model, "%s", s.model.c_str());
    std::snprintf(h_->family, sizeof h_->family, "%s", s.family.c_str());
    for (const auto &[id, bus] : s.gpus) {
      if (h_->n_gpus >= 8) break;
      h_->gpu_id[h_->n_gpus] = id;
      std::snprintf(h_->gpu_bus[h_->n_gpus++], 16, "%s", bus.c_str());
    }
    for (int l = 0; l < s.n_layers && size_t(l) < s.layer_bytes.size(); ++l)
      reinterpret_cast<uint64_t *>(base_ + layer_bytes)[l] = s.layer_bytes[size_t(l)];
    h_->magic.store(kMagic, std::memory_order_release);
    return true;
#else
    (void)s; (void)path;
    error = "live telemetry needs Linux";
    return false;
#endif
  }

  void close() {
#if defined(__linux__)
    if (!base_) return;
    set_phase(Phase::Stopping);
    ::munmap(base_, bytes_);
    ::unlink(path_.c_str());
#endif
    base_ = nullptr; h_ = nullptr; bytes_ = 0;
  }

  Header *header() { return h_; }
  const std::string &path() const { return path_; }
  int layers() const { return int(h_->n_layers); }
  int experts() const { return int(h_->n_experts); }

  void set_phase(Phase p) { h_->phase.store(uint32_t(p), std::memory_order_relaxed); }
  void add_flag(HeaderFlag f) { h_->flags.fetch_or(f, std::memory_order_relaxed); }
  bool has_flag(HeaderFlag f) const { return h_->flags.load(std::memory_order_relaxed) & f; }

  std::atomic<uint64_t> *topo() { return words(h_->off_topo); }
  std::atomic<uint32_t> *routes(bool prefill) {
    return reinterpret_cast<std::atomic<uint32_t> *>(base_ + (prefill ? h_->off_route_prefill : h_->off_route));
  }
  std::atomic<uint8_t> *ram() { return reinterpret_cast<std::atomic<uint8_t> *>(base_ + h_->off_ram); }

  // ---- request lifecycle (generation loop) ----
  void begin_request(uint64_t seq, int prompt) {
    for (auto *v : {&h_->prompt_done, &h_->prompt_cached, &h_->generated}) v->store(0, std::memory_order_relaxed);
    h_->prompt_tokens.store(uint32_t(prompt), std::memory_order_relaxed);
    h_->decode_start_ms.store(0, std::memory_order_relaxed);
    h_->request_start_ms.store(now_ms(), std::memory_order_relaxed);
    h_->request_seq.store(seq, std::memory_order_relaxed);
    set_phase(Phase::Prefill);
  }
  void prompt_progress(int done, int cached) {
    h_->prompt_done.store(uint32_t(done), std::memory_order_relaxed);
    h_->prompt_cached.store(uint32_t(cached), std::memory_order_relaxed);
  }
  void begin_decode(double prefill_ms) {
    h_->prompt_done.store(h_->prompt_tokens.load(std::memory_order_relaxed), std::memory_order_relaxed);
    h_->prefill_us.store(uint64_t(prefill_ms * 1000.0), std::memory_order_relaxed);
    h_->decode_start_ms.store(now_ms(), std::memory_order_relaxed);
    set_phase(Phase::Decode);
  }
  void step(double ms) {
    const uint64_t n = h_->steps.load(std::memory_order_relaxed);
    h_->step_us[n % kStepRing].store(uint32_t(ms * 1000.0), std::memory_order_relaxed);
    h_->generated.fetch_add(1, std::memory_order_relaxed);
    h_->steps.store(n + 1, std::memory_order_release);
  }

  // ---- slots owned by a full graph rather than by GpuTopology: cell (layer, slot) of an n_layers x n_experts table ----
  void graph_clear_layer(int layer) {
    if (layer < 0 || layer >= layers()) return;
    std::atomic<uint64_t> *row = words(h_->off_graph) + size_t(layer) * size_t(experts());
    for (int s = 0; s < experts(); ++s) row[s].store(0, std::memory_order_relaxed);
  }
  void graph_clear() {
    for (int l = 0; l < layers(); ++l) graph_clear_layer(l);
    h_->graph_count.store(0, std::memory_order_relaxed);
  }
  void graph_slot(int gpu, int layer, int slot, int expert, SlotState st, uint32_t flags = 0) {
    if (layer < 0 || layer >= layers() || slot < 0 || slot >= experts()) return;
    words(h_->off_graph)[size_t(layer) * size_t(experts()) + size_t(slot)].store(
        pack_slot(gpu, layer, expert, st, flags), std::memory_order_relaxed);
    h_->graph_count.store(h_->graph_cap, std::memory_order_relaxed);
  }

  // An expert held in a separate VRAM copy with a fixed set of experts, such as the phase cache. The cell is chosen by the
  // expert's own id. Not shown together with kGraphOverlay, where cells name the topology's slots.
  void fixed_expert(int gpu, int layer, int expert, bool held) {
    if (h_->flags.load(std::memory_order_relaxed) & kGraphOverlay) return;
    if (held) graph_slot(gpu, layer, expert, expert, SlotState::Ready, kPinned);
    else if (layer >= 0 && layer < layers() && expert >= 0 && expert < experts())
      words(h_->off_graph)[size_t(layer) * size_t(experts()) + size_t(expert)].store(0, std::memory_order_relaxed);
  }

  // ---- VRAM regions: a buffer (or scheduler) is known by its address until it is released ----
  void claim(const void *key, int gpu, Region region, size_t bytes) {
    if (!key || gpu < 0 || gpu >= kGpuSlots) return;
    std::lock_guard<std::mutex> lock(claims_mu_);
    drop(key);
    if (!bytes) return;
    claims_[key] = {gpu, region, bytes};
    h_->region_bytes[gpu][uint32_t(region)].fetch_add(bytes, std::memory_order_relaxed);
  }
  void release(const void *key) {
    std::lock_guard<std::mutex> lock(claims_mu_);
    drop(key);
  }

  // ---- one expert (or some of its planes) read from the model files; any thread ----
  void disk_read(int layer, int expert, size_t bytes) {
    if (layer < 0 || layer >= layers() || expert < 0 || expert >= experts()) return;
    reinterpret_cast<std::atomic<uint32_t> *>(base_ + h_->off_disk)[size_t(layer) * size_t(experts()) + size_t(expert)]
        .fetch_add(1, std::memory_order_relaxed);
    h_->disk_reads.fetch_add(1, std::memory_order_relaxed);
    h_->disk_bytes.fetch_add(bytes, std::memory_order_relaxed);
  }

  // ---- one expert entered or left a DDR tier that RAMSafetyManager does not own; any thread ----
  void ram_expert(int layer, int expert, bool held) {
    if (layer < 0 || layer >= layers() || expert < 0 || expert >= experts()) return;
    direct_ram_.store(true, std::memory_order_relaxed);
    ram()[size_t(layer) * size_t(experts()) + size_t(expert)].store(held ? 1 : 0, std::memory_order_relaxed);
    add_flag(kRamMap);
  }
  bool direct_ram() const { return direct_ram_.load(std::memory_order_relaxed); }

  // ---- routing ----
  void route(int layer, int expert, bool prefill = false) {
    if (layer < 0 || layer >= layers() || expert < 0 || expert >= experts()) return;
    routes(prefill)[size_t(layer) * size_t(experts()) + size_t(expert)].fetch_add(1, std::memory_order_relaxed);
  }
  void count(uint64_t hits, uint64_t misses) {
    h_->vram_hits.fetch_add(hits, std::memory_order_relaxed);
    h_->vram_misses.fetch_add(misses, std::memory_order_relaxed);
  }
  // Decode routes come from the graph's own hooks, so the sampler must not also copy StreamingEngine::route_freq.
  void use_direct_routes() { direct_routes_.store(true, std::memory_order_relaxed); add_flag(kRoutes); add_flag(kExactHits); }
  bool direct_routes() const { return direct_routes_.load(std::memory_order_relaxed); }

 private:
  struct Claim { int gpu; Region region; size_t bytes; };
  void drop(const void *key) {
    const auto it = claims_.find(key);
    if (it == claims_.end()) return;
    h_->region_bytes[it->second.gpu][uint32_t(it->second.region)].fetch_sub(it->second.bytes, std::memory_order_relaxed);
    claims_.erase(it);
  }
  std::mutex claims_mu_;
  std::unordered_map<const void *, Claim> claims_;
  std::atomic<uint64_t> *words(uint64_t off) { return reinterpret_cast<std::atomic<uint64_t> *>(base_ + off); }
  uint8_t *base_ = nullptr;
  size_t bytes_ = 0;
  Header *h_ = nullptr;
  std::string path_;
  std::atomic<bool> direct_routes_{false}, direct_ram_{false};
};

// Request progress on the tail node of a two-host run. It sees steps, not requests, and learns how many tokens of a
// multi-token step were kept only from the next step's position, so each step reports the tokens of the one before it.
// The times are those between steps, so the rate is the pipeline's and not this node's share of the work.
class TailProgress {
 public:
  // `prompt_end` is the prompt length, or 0 when the head node did not send it. Call when a step arrives.
  void arrive(Channel &c, bool prefill, int pos, int tokens, int prompt_end, double now) {
    if (prefill) {
      if (pos == 0 || !active_) { c.begin_request(1, std::max(prompt_end, pos + tokens)); start_ = now; active_ = true; }
      c.header()->prompt_tokens.store(uint32_t(std::max(prompt_end, pos + tokens)), std::memory_order_relaxed);
      decoding_ = false;
      return;
    }
    if (!decoding_) {
      c.begin_decode(prefill_ms_);
      decoding_ = true;
    } else if (const int kept = pos - pos_; kept > 0) {
      for (int i = 0; i < kept; ++i) c.step((now - last_) / kept);
    }
    pos_ = pos;
    last_ = now;
  }
  // Call when a prefill step has been computed.
  void prefilled(Channel &c, int done, double now) {
    c.prompt_progress(done, 0);
    prefill_ms_ = now - start_;
  }

 private:
  bool active_ = false, decoding_ = false;
  int pos_ = 0;
  double start_ = 0, last_ = 0, prefill_ms_ = 0;
};

// The process's channel, or nullptr when telemetry is off. Set at startup and cleared at shutdown, both while no
// request runs.
inline std::atomic<Channel *> g_channel{nullptr};
inline Channel *channel() { return g_channel.load(std::memory_order_acquire); }

inline void claim(const void *key, int gpu, Region region, size_t bytes) {
  if (auto *live = channel()) live->claim(key, gpu, region, bytes);
}
inline void release(const void *key) {
  if (auto *live = channel()) live->release(key);
}
inline void ram_expert(int layer, int expert, bool held) {
  if (auto *live = channel()) live->ram_expert(layer, expert, held);
}
inline void disk_read(int layer, int expert, size_t bytes) {
  if (auto *live = channel()) live->disk_read(layer, expert, bytes);
}

}  // namespace zeromoe::live
