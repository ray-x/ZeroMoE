#pragma once

// CPU lane that runs a layer's cold experts concurrently with its GPU work.
//
// The layer forks (activation, routed ids, router weights) to private pinned
// buffers from inside the CUDA stream, then the patched scheduler runs the
// lane's private CPU graph as soon as that fork event fires, instead of after
// the layer's hot GPU matmuls. The cold result is uploaded on a side stream and
// the merge waits on it. Private storage means GPU scratch reuse cannot race
// with the synchronous cold graph.
//
// Owned by the graph builder of whichever model uses it (Qwen4Exp Option-B,
// GLM5NEXT SSD offload). Optional extras (next-layer prediction, VRAM staging)
// are Qwen-only and left null elsewhere.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "cuda_raii.hpp"
#include "nvtx_range.hpp"
#include "graph_config.hpp"
#include "graph_settings_global.hpp"
#include "logger.hpp"
#include "ggml.h"
#include "cuda_device_op.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

extern "C" bool zeromoe_zm_lane_set(void * flag, void * stream, unsigned int epoch) __attribute__((weak));
extern "C" bool zeromoe_zm_lane_notify(void * dev_flag, void * stream) __attribute__((weak));
extern "C" bool zeromoe_zm_lane_export(const float * x, float * x_dev, float * x_host, int n_x,
                                       const int * ids, int * ids_host, const float * w, float * w_host,
                                       int n_rows, const int * pos, int * pos_host,
                                       void * ready_dev, const void * epoch_dev, void * stream) __attribute__((weak));
extern "C" void * zeromoe_zm_lane_epoch_dev() __attribute__((weak));

// Device handshake context shared with kernels/math/zm_lane_flag.cu (identical
// layout: two device pointers).
struct LaneFlagCtx {
  unsigned int * flag = nullptr;
  unsigned int * epoch = nullptr;
  unsigned int * dbg = nullptr;   // [spins, value seen, epoch waited for]
};
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "memory_guard.hpp"
#include <cuda_runtime.h>
#include "qwen4exp_stage_pool.hpp"
#include "moe_routed_ggml.hpp"
#include "pilot_ridge.hpp"
#include "cold_moe_strategy.hpp"  // the lane's strategy view (adapter-first migration)
#include <functional>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

extern "C" int ggml_backend_sched_early_cpu_supported() __attribute__((weak));

// Optional learned correction for the next-layer pilot (bench/qwen_ridge_export.py):
// scores = softmax(router x) + (x - mu) R + c. Loaded once from
// ZEROMOE_QWEN_EARLY_READY_RIDGE; a missing/invalid file leaves the plain pilot.
// The table format and loader are shared with GLM5NEXT via PilotRidgeTable.
inline const PilotRidgeTable &qwen4exp_ridge() {
  static const PilotRidgeTable table = PilotRidgeTable::load(
      zeromoe::graphsettings::active_settings().tun.early_ready_ridge.value.c_str(),
      "QWEN-RIDGE");
  return table;
}

// One second CUDA backend (own stream) and one VRAM ring of `slots` experts per plane, shared by the GPU-assist
// graphs of every layer of a model: layers run one after another, so they can reuse the same slots.
struct GpuAssistShared {
  ggml_backend_t be = nullptr;
  ggml_backend_buffer_t ring[3] = {nullptr, nullptr, nullptr};
  size_t plane_cap[3] = {0, 0, 0};
  int slots = 0;
  ~GpuAssistShared() {
    for (auto b : ring) if (b) ggml_backend_buffer_free(b);
    if (be) ggml_backend_free(be);
  }
};

inline void log_moe_route_trace_record(int layer, const int32_t *ids, int count) {
  if (!Logger::instance().would_log(LogLevel::DEBUG))
    return;
  std::string route = "[MOE-ROUTE-TRACE] R " + std::to_string(layer);
  for (int i = 0; i < count; ++i)
    route += " " + std::to_string(ids[i]);
  LOG_DEBUG("%s\n", route.c_str());
}

struct EarlyReadyLane {
  // The lane's CPU backend is the shared scheduler backend (g.cpu). Forty async
  // workers computing on it at once contend with the host's split submission,
  // so the cold compute is serialized explicitly (the sync path is sequential
  // already; there the lock is uncontended).
  static std::mutex &cpu_compute_mutex() {
    static std::mutex m;
    return m;
  }

  using CpuColdGraphBuilder = std::function<ggml_tensor *(
      ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
      ggml_tensor *, ggml_tensor *, const moe_routed::ExpertWeights &,
      std::shared_ptr<void> &)>;

  static constexpr uint64_t kMagic = 0x514541524c593133ull;
  uint64_t magic = kMagic;
  ggml_context *ctx = nullptr;
  ggml_cgraph *graph = nullptr;
  ggml_backend_t cpu = nullptr;
  ggml_backend_buffer_t scratch = nullptr, pinned_buffer = nullptr;
  ggml_backend_buffer_t device_buffer = nullptr;
  ggml_backend_buffer_t output_device_buffer = nullptr;
  ggml_backend_buffer_t tables_device_buffer = nullptr;
  ggml_backend_buffer_t prediction_buffer = nullptr;
  ggml_backend_buffer_t ridge_buffer = nullptr;
  ggml_backend_buffer_t prediction_marker_buffer = nullptr;
  ggml_tensor *output = nullptr, *gpu_input = nullptr;
  ggml_tensor *gpu_output = nullptr, *cpu_marker = nullptr;
  ggml_tensor *gpu_tables[4] = {};
  ggml_tensor *prediction = nullptr;
  ggml_tensor *prediction_marker = nullptr;
  int prediction_layer = -1;
  size_t expert_bytes = 0;
  // RAII owners (released after the destructor body, i.e. after the ggml buffers
  // that wrap `pinned`, on the device they were created on).
  zeromoe::cuda::PinnedBuffer<uint8_t> pinned;
  float *input = nullptr, *weights = nullptr;
  zeromoe::cuda::PinnedBuffer<uint8_t> prediction_pinned;
  zeromoe::cuda::PinnedBuffer<uint8_t> stage_pinned;
  int32_t *prediction_ids = nullptr, *stage_ids = nullptr;
  unsigned long long *prediction_epoch = nullptr;
  zeromoe::cuda::CudaEvent prediction_ready;
  Qwen4ExpStagePool *stage_source = nullptr, *stage_target = nullptr;
  ggml_backend_buffer_t stage_routes_buffer = nullptr;
  // stage_gpu_ids contains valid dispatch IDs for every slot (inactive slots
  // use expert 0 and are zeroed by stage_gpu_mask). stage_gpu_slots retains
  // the selected staging slot or -1 for host bookkeeping and verification.
  ggml_tensor *stage_gpu_ids = nullptr, *stage_gpu_slots = nullptr,
              *stage_gpu_mask = nullptr;
  int32_t *cpu_remap = nullptr;
  float *cpu_mask = nullptr;
  std::vector<int32_t> original_remap;
  std::vector<float> original_mask;
  uint64_t staged_routes = 0;
  int32_t *ids = nullptr, *position = nullptr;
  zeromoe::cuda::CudaEvent ready;
  cudaStream_t producer_stream = nullptr;
  zeromoe::cuda::CudaStream output_stream;
  zeromoe::cuda::CudaEvent output_done;
  int device = -1, d = 0, k = 0, n_experts = 0, expected_pos = -1;
  // Tokens per call: 1 for ordinary decode, S for an MTP verification window
  // (ids/weights are token-major [k, n_tok], the input is [d, n_tok]).
  int n_tok = 1;
  int trace_layer = -1;  // layer index for the DEBUG route trace
  bool completed = false;
  bool residency_ready = false;  // residency complete (owned experts resident, safe to compute) —
                                 // distinct from `completed`, which marks run() finished (§3.8)
  bool skip_all_hot = false;
  bool async_output_copy = false;
  // Device views of the pinned input/route buffers (zm_lane_export writes them).
  float *input_dev_view = nullptr, *weights_dev_view = nullptr;
  int32_t *ids_dev_view = nullptr, *position_dev_view = nullptr;
  // Per output row (slot): whether the device copy / the host output may hold nonzero bits.
  std::vector<uint8_t> gpu_row_nonzero, host_row_nonzero;
  // Async cold-expert lane: a device flag the lane sets once its output copy
  // has landed; the consumer split spins on it (kernels/math/zm_lane_flag.cu)
  // instead of the host synchronizing between layers.
  unsigned int *lane_flag_dev = nullptr;
  unsigned int *lane_dbg_dev = nullptr;
  LaneFlagCtx lane_flag;
  zeromoe::graph::CudaDeviceOpContext lane_wait_op;
  unsigned int expected_epoch = 0;
  // Expanded after the lane's CPU marker, so the spin joins the consumer split
  // (the lane must have run before the GPU can pass it).
  ggml_tensor *lane_wait_node = nullptr;
  bool async_enabled = false, worker_started = false;
  std::thread worker;
  std::mutex async_m;
  std::condition_variable async_cv, async_cv_done;
  bool pending = false, in_flight = false, async_stop = false;
  // Optional adapter-owned fused CPU operator and its scratch lifetime.
  std::shared_ptr<void> cpu_cold_graph_owner;
  // Launch-ahead gate (docs/design/qwen-launch-hiding.md): a 32-bit counter in mapped pinned memory. gate_next() makes the producer
  // stream wait for counter >= token before the following GPU split's graph runs; run() releases it with a stream-ordered write
  // after the cold result copy, so that split can be launched before the lane runs.
  uint32_t *gate_host = nullptr;
  // GPU -> host input-ready flag in pinned mapped memory: the producer's copy
  // chain ends with a write-value here; the lane worker spins on it.
  unsigned int *ready_host = nullptr;
  unsigned int *ready_dev = nullptr;
  unsigned long long gate_dev = 0;
  uint32_t gate_token = 0, gate_pending = 0;
  bool gate_failed = false;
  bool resident_tables = false;
  std::vector<uint8_t> cold_mask;
  // Buffers owned on behalf of the builder (e.g. host copies of routing tables).
  std::vector<ggml_backend_buffer_t> extra_buffers;
  size_t reservation = 0;
  uint64_t calls = 0, early_calls = 0, gpu_pending = 0;  // `calls` is the per-token generation (§3.8)
  uint64_t all_hot_visits = 0, all_hot_skips = 0;
  uint64_t output_uploads = 0;
  int64_t wait_us = 0, compute_us = 0;
  // Profiler-free per-layer attribution: the host gap between this lane's
  // exit and the next lane's entry covers the merge plus the next layer's
  // graph submission (and the token boundary once per token). nsys distorts
  // this workload by ~25%, so these host timings are the acceptance numbers.
  int64_t gap_us = 0, gap_max_us = 0;
  std::vector<int64_t> gap_samples, wait_samples, cpu_samples;
  int64_t begin_us = 0, p1_us = 0, p2_us = 0, plain_us = 0; // lane breakdown: begin_load, phase-1 graph, phase-2 graph, unsplit graph
  // Throughput-balanced GPU assist (set by the family's lane adopter): each ready cold expert goes to the path (CPU,
  // assist 0, assist 1) that would finish its share soonest, using per-expert costs measured online and shared by all
  // lanes of the process. Off: the fixed split below (device 0 takes half the ready experts, device 1 all but one).
  bool balanced_assist = false;
  static inline double balance_cost_us[3] = {700.0, 900.0, 900.0};  // CPU, assist 0, assist 1 (optimistic start)
  static void balance_update(int path, double sample_us) {
    balance_cost_us[path] += 0.05 * (sample_us - balance_cost_us[path]);
  }
  // Pilot-staged experts (family-provided): the family copied this layer's predicted cold experts into a device ring
  // while the previous layer ran. `staged_take` waits for that copy and returns how many slots hold which experts
  // (0 = none); the lane runs the ones the routes use on the ring's device, so they cost no copy.
  std::function<int(int32_t *ids_out)> staged_take;
  struct StagedRing {
    ggml_backend_t be = nullptr;
    ggml_context *ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *x = nullptr, *ids = nullptr, *w = nullptr, *out = nullptr;
    ggml_cgraph *graph = nullptr;
    int slots = 0;
    std::vector<float> result;
    ~StagedRing() {
      if (buf) ggml_backend_buffer_free(buf);
      if (ctx) ggml_free(ctx);
    }
  } staged;
  uint64_t staged_routes_used = 0, staged_offered = 0;
  int64_t staged_wait_us = 0;

  // Window barrier: the GPU only forces the handshake flag, not the worker's
  // return, so wait for the worker to go idle before anyone reads lane stats.
  void wait_idle() {
    if (!async_enabled) return;
    {
      std::unique_lock<std::mutex> lk(async_m);
      async_cv_done.wait(lk, [this] { return !in_flight || async_stop; });
    }
    if (std::getenv("ZEROMOE_LANE_PROBE") && lane_flag_dev) {
      unsigned int v = 0;
      if (cudaMemcpy(&v, lane_flag_dev, sizeof(v), cudaMemcpyDeviceToHost) == cudaSuccess &&
          v != expected_epoch)
        std::fprintf(stderr, "[LANE-POISON] layer=%d flag=%u expected=%u\n",
                     trace_layer, v, expected_epoch);
    }
    if (std::getenv("ZEROMOE_LANE_PROBE") && lane_dbg_dev) {
      unsigned int d[3] = {0, 0, 0};
      if (cudaMemcpy(d, lane_dbg_dev, sizeof(d), cudaMemcpyDeviceToHost) == cudaSuccess)
        std::fprintf(stderr, "[LANE-SPIN] layer=%d spins=%u seen=%u want=%u\n",
                     trace_layer, d[0], d[1], d[2]);
    }
  }

  // Window preamble: the next call may start before the previous window's
  // worker finished its bookkeeping (the GPU only forces the flag, not the
  // worker's return), so wait for the worker to go idle before clearing the
  // per-call state. No-op cost: the worker is idle by the next window.
  void reset_for_call(unsigned int epoch) {
    if (async_enabled) {
      std::unique_lock<std::mutex> lk(async_m);
      async_cv_done.wait(lk, [this] { return !in_flight || async_stop; });
    }
    expected_epoch = epoch;
    // Clear the input doorbell the producer will set for this window (plain
    // host store into pinned mapped memory; the previous window is synced).
    if (async_enabled && ready_host) *ready_host = 0;
    completed = false;
  }

  // One epoch per window, published to the device once; every lane and every
  // wait node of that window refers to it. Called after the previous window's
  // synchronize, so the blocking copy is ordered and cheap.
  static unsigned int advance_epoch() {
    static unsigned int seq = 0;
    const unsigned int next = ++seq;
    // The device epoch is only read by the async lane's wait node. Without it
    // (the default path) publishing it is a blocking 4-byte H2D copy per
    // window, so skip it. ZEROMOE_EPOCH_EVERY_WINDOW=1 keeps the old behaviour
    // on the same binary for A/B.
    const bool needed = std::getenv("ZEROMOE_ASYNC_LANE") != nullptr ||
                        std::getenv("ZEROMOE_EPOCH_EVERY_WINDOW") != nullptr;
    if (needed) {
      if (auto *dev = zeromoe_zm_lane_epoch_dev ? zeromoe_zm_lane_epoch_dev() : nullptr)
        cudaMemcpy(dev, &next, sizeof(next), cudaMemcpyHostToDevice);
    }
    return next;
  }

  // Async lane executor. Lanes are strictly sequential (layer L+1's input is
  // produced after layer L's merge), so ONE spinning executor thread runs them
  // in dispatch order: the host never blocks, the GPU's wait node is released
  // with spin latency (~50 us), and 40 spin-waiting workers cannot starve the
  // host (measured: per-lane workers with spin waits cost 150 ms/window; with
  // blocking waits 26 ms; the original synchronous lane is 12.5 ms).
  // Pipeline depth: the host may run at most two lanes ahead of the executor.
  // Unbounded run-ahead makes every lane wait milliseconds for its input, which
  // then costs a CUDA-event wake (~0.36 ms/layer); depth 2 keeps the wait inside
  // the mapped-doorbell spin while still overlapping the host's submission with
  // the GPU's layer.
  static std::mutex &depth_mutex() { static std::mutex m; return m; }
  static std::condition_variable &depth_cv() { static std::condition_variable c; return c; }
  static int &depth_count() { static int n = 0; return n; }

  void dispatch() {
    if (!async_enabled) return;
    {
      std::unique_lock<std::mutex> lk(depth_mutex());
      depth_cv().wait(lk, [] { return depth_count() < 2; });
      ++depth_count();
    }
    if (!worker_started) {
      worker_started = true;
      worker = std::thread([this] { worker_loop(); });
    }
    std::unique_lock<std::mutex> lk(async_m);
    async_cv_done.wait(lk, [this] { return !in_flight || async_stop; });
    if (async_stop) return;
    pending = true;
    in_flight = true;
    completed = false;
    ++early_calls;
    lk.unlock();
    async_cv.notify_one();
  }

  void worker_loop() {
    if (device >= 0) cudaSetDevice(device);
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(async_m);
        async_cv.wait(lk, [this] { return pending || async_stop; });
        if (async_stop) return;
        pending = false;
      }
      run();
      {
        std::lock_guard<std::mutex> lk(async_m);
        in_flight = false;
      }
      async_cv_done.notify_all();
      {
        std::lock_guard<std::mutex> lk(depth_mutex());
        --depth_count();
      }
      depth_cv().notify_one();
    }
  }

  void stop_worker() {
    if (!worker_started) return;
    {
      std::lock_guard<std::mutex> lk(async_m);
      async_stop = true;
    }
    async_cv.notify_all();
    async_cv_done.notify_all();
    if (worker.joinable()) worker.join();
    worker_started = false;
  }

  ~EarlyReadyLane() {
    stop_worker();
    if (device >= 0) cudaSetDevice(device);
    if (output_device_buffer) ggml_backend_buffer_free(output_device_buffer);
    if (tables_device_buffer) ggml_backend_buffer_free(tables_device_buffer);
    if (prediction_buffer) ggml_backend_buffer_free(prediction_buffer);
    if (ridge_buffer) ggml_backend_buffer_free(ridge_buffer);
    if (prediction_marker_buffer) ggml_backend_buffer_free(prediction_marker_buffer);
    if (stage_routes_buffer) ggml_backend_buffer_free(stage_routes_buffer);
    if (device_buffer) ggml_backend_buffer_free(device_buffer);
    if (scratch) ggml_backend_buffer_free(scratch);
    if (pinned_buffer) ggml_backend_buffer_free(pinned_buffer);
    if (ctx) ggml_free(ctx);
    for (auto *b : extra_buffers) ggml_backend_buffer_free(b);
    if (reservation) MemoryGuard::release_host_bytes(reservation);
  }

  static ggml_tensor *alias(ggml_context *ctx, ggml_tensor *src) {
    auto *t = ggml_dup_tensor(ctx, src);
    std::memcpy(t->nb, src->nb, sizeof(t->nb));
    t->data = src->data;
    t->buffer = src->buffer;
    return t;
  }

  // Separate gate/up/down expert tensors (Qwen4Exp).
  bool prepare(ggml_backend_t backend, int dev, int dim, int topk,
               ggml_tensor *gate, ggml_tensor *up, ggml_tensor *down,
               ggml_tensor *remap, ggml_tensor *mask, int ntok = 1,
               CpuColdGraphBuilder cold_builder = {}) {
    moe_routed::ExpertWeights w;
    w.gate = gate;
    w.up = up;
    w.down = down;
    return prepare(backend, dev, dim, topk, w, remap, mask, ntok,
                   std::move(cold_builder));
  }

  // The host route tables (cpu_remap/cpu_mask, shared with the owner) changed between graph runs
  // (expert promotion): re-read the cached copies. Never call while the lane's graph is running.
  void refresh_routes() {
    original_remap.assign(cpu_remap, cpu_remap + n_experts);
    original_mask.assign(cpu_mask, cpu_mask + n_experts);
    for (int e = 0; e < n_experts; ++e) cold_mask[e] = cpu_mask[e] != 0.0f;
  }

  // Called on the CPU lane right before its graph runs with the routed experts
  // this lane owns (mask != 0, deduplicated, in route order). Return false to
  // fail the token. Used by the SSD-offload path to make them resident.
  std::function<bool(const int32_t *experts, int n)> before_compute;
  // Overlapped variant of before_compute for the SSD-offload path. begin_load
  // starts making the owned experts resident (in the background) and returns the
  // ones that are not ready yet in `pending`; finish_load blocks until they are.
  // When some owned experts are already resident the lane computes those first,
  // while the missing ones are still being read, and the rest afterwards. Each
  // route is independent, so the two partial outputs add up exactly.
  std::function<bool(const int32_t *experts, int n, std::vector<int32_t> &pending)> begin_load;
  std::function<bool()> finish_load;
  // GPU assist (decode only): up to `assist_slots` of the layer's resident cold experts are copied to a
  // private VRAM ring and computed on a second CUDA backend (own stream) while the CPU graph runs the
  // rest. The copy reads the expert straight from the host arena; `expert_planes` returns its three plane
  // pointers. Results differ from the CPU kernels only by float rounding.
  std::function<bool(int expert, const void *planes[3])> expert_planes;
  // The strategy view of this lane (adapter-first migration). EarlyReadyLaneStrategy forwards the
  // adapter's callbacks to the members above and re-expresses `residency_ready` (residency complete)
  // as the strategy state machine. It owns no CUDA resources and is destroyed (trivially) with the lane.
  std::unique_ptr<zeromoe::graph::ColdMoEStrategy> strategy;
  uint64_t assist_runs = 0, assist_experts = 0;
  int64_t assist_stall_us = 0;
  uint64_t split_runs = 0;
  int64_t split_stall_us = 0;  // time finish_load still blocked after phase 1
  std::vector<float> phase1_output;
  struct Assist {
    std::shared_ptr<GpuAssistShared> keep;  // keeps the shared backend and ring alive
    ggml_backend_t be = nullptr;
    ggml_context *ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *x = nullptr, *ids = nullptr, *w = nullptr, *out = nullptr;
    ggml_tensor *ring[3] = {nullptr, nullptr, nullptr};
    ggml_cgraph *graph = nullptr;
    int slots = 0;
    size_t plane[3] = {0, 0, 0};
    std::vector<float> result;
    ~Assist() {
      if (buf) ggml_backend_buffer_free(buf);
      if (ctx) ggml_free(ctx);
    }
  } assists[2];  // [0] primary assist device, [1] optional second device (own ring and link)
  Assist &assist = assists[0];
  // SwiGLU clamp applied by the private graph (0 = none); set before prepare().
  float swiglu_clamp = 0.0f;
  bool swiglu_clamp_fused = false;

  bool prepare(ggml_backend_t backend, int dev, int dim, int topk,
               const moe_routed::ExpertWeights &w,
               ggml_tensor *remap, ggml_tensor *mask, int ntok = 1,
               CpuColdGraphBuilder cold_builder = {}) {
    const bool fused_builder_requested = static_cast<bool>(cold_builder);
    bool fused_builder_used = false;
    n_tok = ntok < 1 ? 1 : ntok;
    ggml_tensor *gate = w.gate_up ? w.gate_up : w.gate;
    ggml_tensor *up = w.gate_up ? nullptr : w.up;
    ggml_tensor *down = w.down;
    cpu = backend; device = dev; d = dim; k = topk;
    n_experts = gate->ne[2];
    cpu_remap = static_cast<int32_t *>(remap->data);
    cpu_mask = static_cast<float *>(mask->data);
    original_remap.assign(cpu_remap, cpu_remap + n_experts);
    original_mask.assign(cpu_mask, cpu_mask + n_experts);
    expert_bytes = ggml_row_size(gate->type, gate->ne[0]) * gate->ne[1] +
                   (up ? ggml_row_size(up->type, up->ne[0]) * up->ne[1] : 0) +
                   ggml_row_size(down->type, down->ne[0]) * down->ne[1];
    {
      const auto &st = zeromoe::graphsettings::active_settings();
      skip_all_hot = st.tun.early_ready_skip_all_hot.value != 0;
      // Qwen on one GPU defaults to skipping the lane on all-hot layers (bitwise identical logits, +1-1.5% on one RTX 3090; it was
      // 7% slower with a second GPU or remote worker, which keep the old default). An explicit setting always wins.
      if (st.tun.early_ready_skip_all_hot.src == zeromoe::graphsettings::Source::Default &&
          st.family == zeromoe::graphsettings::Family::Qwen) {
        const bool second_gpu = st.tun.gpu1_hot_gib.value > 0.0 || !st.tun.remote_experts.value.empty() ||
                                (!st.tun.gpu1_layers.value.empty() && st.tun.gpu1_layers.value != "0");
        skip_all_hot = !second_gpu;
      }
    }
    // Accepted production profile (early-ready + immutable resident route tables +
    // asynchronous cold-output upload): on unless explicitly disabled with =0.
    async_output_copy = zeromoe::graphsettings::active_settings().tun.early_ready_async_output.value != 0;
    // Async cold-expert lane (ZEROMOE_ASYNC_LANE): the scheduler returns from
    // the CPU split immediately; its consumer split waits on lane_flag_dev.
    // ZEROMOE_ASYNC_LANE=1 dispatches to the worker; any other value keeps the
    // lane synchronous but still installs the wait node, so the two can be
    // A/B'd on the same binary.
    const char *lane_mode = std::getenv("ZEROMOE_ASYNC_LANE");
    lane_flag.flag = lane_flag_dev;
    lane_flag.epoch = zeromoe_zm_lane_epoch_dev ? static_cast<unsigned int *>(zeromoe_zm_lane_epoch_dev()) : nullptr;
    lane_flag.dbg = lane_dbg_dev;
    async_enabled = async_output_copy && lane_flag_dev != nullptr && lane_flag.epoch && lane_mode &&
                    std::strcmp(lane_mode, "1") == 0;
    if (lane_mode)
      LOG_INFO("[EARLY-BRIDGE] lane mode=%s async_enabled=%d flag=%p async_copy=%d layer=%d\n",
               lane_mode, int(async_enabled), lane_flag_dev, int(async_output_copy), trace_layer);
    resident_tables = zeromoe::graphsettings::active_settings().tun.early_ready_resident_tables.value != 0;
    cold_mask.resize(n_experts);
    for (int e = 0; e < n_experts; ++e)
      cold_mask[e] = static_cast<const float *>(mask->data)[e] != 0.0f;
    // Conservative admission for metadata, pins and small FFN intermediates.
    const size_t reserve = 2 * 1024 * 1024;
    if (!MemoryGuard::try_reserve_host_bytes(reserve)) {
      LOG_ERROR("[EARLY-READY-PREPARE] layer=%d failed host reservation; "
                "fused_builder=%d\n", trace_layer,
                fused_builder_requested ? 1 : 0);
      return false;
    }
    reservation = reserve;
    const size_t meta = 256 * ggml_tensor_overhead() +
                        ggml_graph_overhead_custom(256, false);
    ctx = ggml_init({meta, nullptr, true});
    if (!ctx) {
      LOG_ERROR("[EARLY-READY-PREPARE] layer=%d failed private context; "
                "fused_builder=%d\n", trace_layer,
                fused_builder_requested ? 1 : 0);
      return false;
    }
    const auto align = [](size_t n) { return (n + 63) & ~size_t(63); };
    const size_t rows = static_cast<size_t>(k) * n_tok;
    const size_t id_off = align(static_cast<size_t>(d) * n_tok * sizeof(float));
    const size_t weight_off = id_off + align(rows * sizeof(int32_t));
    const size_t pos_off = weight_off + align(rows * sizeof(float));
    const size_t out_off = pos_off + 64;
    const size_t pin_bytes = out_off + align(static_cast<size_t>(d) * rows * sizeof(float));
    cudaSetDevice(device);
    // No cudaEventBlockingSync on `ready`: the lane synchronizes on it once per
    // layer (48 times per decode token), and the blocking flag makes the host
    // sleep-then-wake instead of spinning, which showed up as per-layer device
    // idle (0.23 ms/layer measured with the 100+4*l markers).
    // Async lanes: many workers wait on their input events at once; a spinning
    // wait occupies every core and starves the host (150 ms/window measured),
    // so async parks them instead (26 ms/window). Blocking costs wake latency,
    // which is the remaining cost; the sync path keeps its spin wait.
    const unsigned ready_flags = async_enabled
        ? (cudaEventBlockingSync | cudaEventDisableTiming)
        : cudaEventDisableTiming;
    if (cudaHostAlloc(&ready_host, sizeof(unsigned int), cudaHostAllocMapped) == cudaSuccess) {
      if (cudaHostGetDevicePointer(&ready_dev, ready_host, 0) != cudaSuccess)
        ready_dev = nullptr;
      *ready_host = 1;
    } else {
      cudaGetLastError();
      ready_host = nullptr;
    }
    if (pinned.allocate(pin_bytes, device) != cudaSuccess ||
        ready.create(ready_flags, device) != cudaSuccess)
      {
        LOG_ERROR("[EARLY-READY-PREPARE] layer=%d failed pinned buffers; "
                  "fused_builder=%d\n", trace_layer,
                  fused_builder_requested ? 1 : 0);
        return false;
      }
    std::memset(pinned.get(), 0, pin_bytes);
    auto *base = pinned.get();
    input = reinterpret_cast<float *>(base);
    ids = reinterpret_cast<int32_t *>(base + id_off);
    weights = reinterpret_cast<float *>(base + weight_off);
    position = reinterpret_cast<int32_t *>(base + pos_off);
    pinned_buffer = ggml_backend_cpu_buffer_from_ptr(pinned.get(), pin_bytes);
    if (!pinned_buffer) return false;
    auto *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 1, n_tok);
    auto *route = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_tok);
    auto *prob = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, n_tok);
    x->data = input; x->buffer = pinned_buffer;
    route->data = ids; route->buffer = pinned_buffer;
    prob->data = weights; prob->buffer = pinned_buffer;
    moe_routed::ExpertWeights private_w;
    if (w.gate_up) {
      private_w.gate_up = alias(ctx, w.gate_up);
    } else {
      private_w.gate = alias(ctx, w.gate);
      private_w.up = alias(ctx, w.up);
    }
    private_w.down = alias(ctx, down);
    if (cold_builder) {
      std::shared_ptr<void> owner;
      output = cold_builder(ctx, x, route, prob, alias(ctx, remap),
                            alias(ctx, mask), private_w, owner);
      fused_builder_used = output != nullptr;
      if (output)
        cpu_cold_graph_owner = std::move(owner);
    }
    if (!output) {
      // The route tables are [1, n_experts, 1]: ggml_get_rows wants one index
      // per element, so look up flattened ids and restore [k, n_tok].
      auto *route_flat = n_tok == 1 ? route : ggml_reshape_1d(ctx, route, static_cast<int64_t>(k) * n_tok);
      auto *cold_ids = ggml_reshape_2d(
          ctx, ggml_get_rows(ctx, alias(ctx, remap), route_flat), k, n_tok);
      auto *cold_mask_rows = ggml_get_rows(ctx, alias(ctx, mask), route_flat);
      auto *cold_weights = ggml_mul(
          ctx, prob, n_tok == 1 ? cold_mask_rows
                                : ggml_reshape_3d(ctx, cold_mask_rows, 1, k, n_tok));
      const moe_routed::FfnNodes ffn =
          moe_routed::expert_ffn(ctx, private_w, x, cold_ids, swiglu_clamp,
                                 swiglu_clamp_fused);
      output = ggml_mul(ctx, ffn.down, cold_weights);
    }
    output->data = base + out_off; output->buffer = pinned_buffer;
    graph = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(graph, output);
    scratch = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    const size_t scratch_bytes =
        scratch ? ggml_backend_buffer_get_size(scratch) : 0;
    const bool prepared =
        (scratch || fused_builder_used) &&
        meta + pin_bytes + scratch_bytes <= reservation;
    if (!prepared)
      LOG_ERROR("[EARLY-READY-PREPARE] layer=%d fused_requested=%d "
                "fused_used=%d scratch=%zu metadata=%zu pinned=%zu "
                "reserved=%zu\n",
                trace_layer, fused_builder_requested ? 1 : 0,
                fused_builder_used ? 1 : 0, scratch_bytes, meta, pin_bytes,
                reservation);
    return prepared;
  }

  // Builds the private GPU graph for up to shared->slots cold experts. Separate gate/up/down tensors only.
  bool prepare_gpu_assist(const moe_routed::ExpertWeights &w, std::shared_ptr<GpuAssistShared> shared, int which = 0) {
    if (!shared || !shared->be || w.gate_up || !w.gate || !w.up || !w.down || which < 0 || which > 1) return false;
    Assist &assist = assists[which];
    assist.keep = shared;
    assist.be = shared->be;
    assist.slots = shared->slots;
    const size_t meta = 128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false);
    assist.ctx = ggml_init({meta, nullptr, true});
    if (!assist.ctx) return false;
    ggml_tensor *src[3] = {w.gate, w.up, w.down};
    moe_routed::ExpertWeights rw;
    for (int i = 0; i < 3; ++i) {
      assist.ring[i] = ggml_new_tensor_3d(assist.ctx, src[i]->type, src[i]->ne[0], src[i]->ne[1], assist.slots);
      if (!assist.ring[i] || assist.ring[i]->nb[2] != src[i]->nb[2] ||
          ggml_nbytes(assist.ring[i]) > shared->plane_cap[i] * static_cast<size_t>(assist.slots) ||
          ggml_backend_tensor_alloc(shared->ring[i], assist.ring[i],
                                    ggml_backend_buffer_get_base(shared->ring[i])) != GGML_STATUS_SUCCESS)
        return false;
      assist.plane[i] = assist.ring[i]->nb[2];
    }
    rw.gate = assist.ring[0]; rw.up = assist.ring[1]; rw.down = assist.ring[2];
    assist.x = ggml_new_tensor_3d(assist.ctx, GGML_TYPE_F32, d, 1, 1);
    assist.ids = ggml_new_tensor_2d(assist.ctx, GGML_TYPE_I32, k, 1);
    assist.w = ggml_new_tensor_3d(assist.ctx, GGML_TYPE_F32, 1, k, 1);
    const moe_routed::FfnNodes ffn = moe_routed::expert_ffn(assist.ctx, rw, assist.x, assist.ids,
                                                           swiglu_clamp, swiglu_clamp_fused);
    assist.out = ggml_mul(assist.ctx, ffn.down, assist.w);
    assist.graph = ggml_new_graph_custom(assist.ctx, 128, false);
    ggml_build_forward_expand(assist.graph, assist.out);
    assist.buf = ggml_backend_alloc_ctx_tensors(assist.ctx, assist.be);
    assist.result.assign(static_cast<size_t>(d) * k, 0.0f);
    return assist.buf != nullptr;
  }

  // Ring tensors alias `bufs[plane]` at their base, `slots` experts each with this layer's own expert stride.
  bool prepare_staged(const moe_routed::ExpertWeights &w, ggml_backend_t be, ggml_backend_buffer_t bufs[3], int slots) {
    if (!be || w.gate_up || !w.gate || !w.up || !w.down || slots <= 0) return false;
    StagedRing &S = staged;
    S.be = be;
    S.slots = slots;
    const size_t meta = 128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false);
    S.ctx = ggml_init({meta, nullptr, true});
    if (!S.ctx) return false;
    ggml_tensor *src[3] = {w.gate, w.up, w.down};
    ggml_tensor *ring[3];
    for (int i = 0; i < 3; ++i) {
      ring[i] = ggml_new_tensor_3d(S.ctx, src[i]->type, src[i]->ne[0], src[i]->ne[1], slots);
      if (!ring[i] || ring[i]->nb[2] != src[i]->nb[2] || ggml_nbytes(ring[i]) > ggml_backend_buffer_get_size(bufs[i]) ||
          ggml_backend_tensor_alloc(bufs[i], ring[i], ggml_backend_buffer_get_base(bufs[i])) != GGML_STATUS_SUCCESS)
        return false;
    }
    moe_routed::ExpertWeights rw;
    rw.gate = ring[0]; rw.up = ring[1]; rw.down = ring[2];
    S.x = ggml_new_tensor_3d(S.ctx, GGML_TYPE_F32, d, 1, 1);
    S.ids = ggml_new_tensor_2d(S.ctx, GGML_TYPE_I32, k, 1);
    S.w = ggml_new_tensor_3d(S.ctx, GGML_TYPE_F32, 1, k, 1);
    const moe_routed::FfnNodes ffn = moe_routed::expert_ffn(S.ctx, rw, S.x, S.ids, swiglu_clamp, swiglu_clamp_fused);
    S.out = ggml_mul(S.ctx, ffn.down, S.w);
    S.graph = ggml_new_graph_custom(S.ctx, 128, false);
    ggml_build_forward_expand(S.graph, S.out);
    S.buf = ggml_backend_alloc_ctx_tensors(S.ctx, S.be);
    S.result.assign(static_cast<size_t>(d) * k, 0.0f);
    return S.buf != nullptr;
  }

  bool prepare_gpu_output(ggml_backend_t backend, ggml_context *outer_ctx) {
    gpu_output = ggml_dup_tensor(outer_ctx, output);
    gpu_row_nonzero.clear();  // fresh device buffer: the first upload copies every row
    output_device_buffer = ggml_backend_alloc_buffer(backend, ggml_nbytes(gpu_output));
    return output_device_buffer &&
        ggml_backend_tensor_alloc(output_device_buffer, gpu_output,
            ggml_backend_buffer_get_base(output_device_buffer)) == GGML_STATUS_SUCCESS &&
        output_stream.create(cudaStreamNonBlocking, device) == cudaSuccess &&
        output_done.create(cudaEventDisableTiming, device) == cudaSuccess;
  }

  bool prepare_gpu_tables(ggml_backend_t backend, ggml_context *outer_ctx,
                          ggml_tensor *remap_gpu, ggml_tensor *remap_cpu,
                          ggml_tensor *mask_gpu, ggml_tensor *mask_cpu) {
    ggml_tensor *sources[] = {remap_gpu, remap_cpu, mask_gpu, mask_cpu};
    const size_t alignment = ggml_backend_buft_get_alignment(
        ggml_backend_get_default_buffer_type(backend));
    size_t offsets[4], bytes = 0;
    for (int i = 0; i < 4; ++i) {
      offsets[i] = bytes;
      gpu_tables[i] = ggml_dup_tensor(outer_ctx, sources[i]);
      bytes += (ggml_nbytes(gpu_tables[i]) + alignment - 1) / alignment * alignment;
    }
    tables_device_buffer = ggml_backend_alloc_buffer(backend, bytes);
    if (!tables_device_buffer) return false;
    auto *base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(tables_device_buffer));
    for (int i = 0; i < 4; ++i) {
      if (ggml_backend_tensor_alloc(tables_device_buffer, gpu_tables[i],
                                   base + offsets[i]) != GGML_STATUS_SUCCESS)
        return false;
      // Immutable lookup tables are uploaded once, rather than copied as
      // user inputs before every backend split on every decoded token.
      ggml_backend_tensor_set(gpu_tables[i], sources[i]->data, 0, ggml_nbytes(sources[i]));
    }
    return true;
  }

  bool prepare_prediction(ggml_backend_t backend, ggml_context *outer_ctx,
                          ggml_tensor *router, ggml_tensor *bias, int target) {
    auto *probs = ggml_soft_max(outer_ctx, ggml_mul_mat(outer_ctx, router, gpu_input));
    ggml_tensor *selection = probs;
    const auto &ridge = qwen4exp_ridge();
    if (const auto *rec = ridge.find(target); rec && ridge.d == int(gpu_input->ne[0]) &&
                                                ridge.e == int(router->ne[1])) {
      auto *mu_t = ggml_new_tensor_2d(outer_ctx, GGML_TYPE_F32, ridge.d, 1);
      auto *r_t = ggml_new_tensor_2d(outer_ctx, GGML_TYPE_F16, ridge.d, ridge.e);
      auto *c_t = ggml_new_tensor_2d(outer_ctx, GGML_TYPE_F32, ridge.e, 1);
      ggml_tensor *parts[3] = {mu_t, r_t, c_t};
      size_t offsets[3], total = 0;
      for (int i = 0; i < 3; ++i) {
        offsets[i] = total;
        total += (ggml_nbytes(parts[i]) + 255) & ~size_t(255);
      }
      ridge_buffer = ggml_backend_alloc_buffer(backend, total);
      if (!ridge_buffer) return false;
      auto *base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(ridge_buffer));
      for (int i = 0; i < 3; ++i)
        if (ggml_backend_tensor_alloc(ridge_buffer, parts[i], base + offsets[i]) != GGML_STATUS_SUCCESS)
          return false;
      ggml_backend_tensor_set(mu_t, rec->mu.data(), 0, ggml_nbytes(mu_t));
      ggml_backend_tensor_set(r_t, rec->r.data(), 0, ggml_nbytes(r_t));
      ggml_backend_tensor_set(c_t, rec->c.data(), 0, ggml_nbytes(c_t));
      auto *corr = ggml_mul_mat(outer_ctx, r_t, ggml_sub(outer_ctx, gpu_input, mu_t));
      selection = ggml_add(outer_ctx, ggml_add(outer_ctx, probs, corr), c_t);
    }
    if (bias) selection = ggml_add(outer_ctx, selection, bias);
    prediction = ggml_cont(outer_ctx, ggml_argsort_top_k(outer_ctx, selection, k));
    prediction_layer = target;
    prediction_buffer = ggml_backend_alloc_buffer(backend, ggml_nbytes(prediction));
    return prediction_buffer &&
        ggml_backend_tensor_alloc(prediction_buffer, prediction,
            ggml_backend_buffer_get_base(prediction_buffer)) == GGML_STATUS_SUCCESS;
  }

  bool prepare_prediction_readback(ggml_backend_t backend, ggml_context *outer_ctx) {
    if (prediction_pinned.allocate(128 + k * sizeof(int32_t), device) != cudaSuccess ||
        prediction_ready.create(cudaEventDisableTiming, device) != cudaSuccess) return false;
    prediction_ids = reinterpret_cast<int32_t *>(prediction_pinned.get());
    prediction_epoch = reinterpret_cast<unsigned long long *>(
        prediction_pinned.get() + 64);
    std::memset(prediction_pinned.get(), 0, 128 + k * sizeof(int32_t));
    auto *destination = ggml_dup_tensor(outer_ctx, prediction);
    prediction_marker_buffer = ggml_backend_alloc_buffer(backend, ggml_nbytes(destination));
    if (!prediction_marker_buffer || ggml_backend_tensor_alloc(prediction_marker_buffer,
        destination, ggml_backend_buffer_get_base(prediction_marker_buffer)) != GGML_STATUS_SUCCESS)
      return false;
    prediction_marker = ggml_cpy(outer_ctx, prediction, destination);
    prediction_marker->extra = this;
    return prediction_marker != nullptr;
  }

  bool prepare_stage_routes(ggml_backend_t backend, ggml_context *outer_ctx) {
    stage_gpu_ids = ggml_new_tensor_2d(outer_ctx, GGML_TYPE_I32, k, 1);
    stage_gpu_slots = ggml_new_tensor_2d(outer_ctx, GGML_TYPE_I32, k, 1);
    stage_gpu_mask = ggml_new_tensor_3d(outer_ctx, GGML_TYPE_F32, 1, k, 1);
    stage_routes_buffer = ggml_backend_alloc_buffer(backend, 512);
    if (!stage_routes_buffer) return false;
    auto *base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(stage_routes_buffer));
    if (ggml_backend_tensor_alloc(stage_routes_buffer, stage_gpu_ids, base) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(stage_routes_buffer, stage_gpu_slots, base + 128) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(stage_routes_buffer, stage_gpu_mask, base + 256) != GGML_STATUS_SUCCESS)
      return false;
    // Prediction storage is otherwise unused on the target; keep the mapped
    // IDs in a separate cache line from producer prediction/epoch snapshots.
    if (stage_pinned.allocate(k * sizeof(int32_t), device) != cudaSuccess) return false;
    stage_ids = reinterpret_cast<int32_t *>(stage_pinned.get());
    return true;
  }

  static cudaError_t record_external(cudaEvent_t event, cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    const auto result = cudaStreamIsCapturing(stream, &status);
    if (result != cudaSuccess) return result;
    return status == cudaStreamCaptureStatusNone ? cudaEventRecord(event, stream) :
        cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal);
  }

  // Device addresses of the pinned input/route buffers, so one export kernel can write them directly.
  bool map_pinned_views() {
    if (input_dev_view) return true;
    void *pin_dev = nullptr;
    if (!pinned.get() || cudaHostGetDevicePointer(&pin_dev, pinned.get(), 0) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    const auto view = [&](const void *p) {
      return static_cast<char *>(pin_dev) +
             (static_cast<const char *>(p) - reinterpret_cast<const char *>(pinned.get()));
    };
    input_dev_view = reinterpret_cast<float *>(view(input));
    weights_dev_view = reinterpret_cast<float *>(view(weights));
    ids_dev_view = reinterpret_cast<int32_t *>(view(ids));
    position_dev_view = reinterpret_cast<int32_t *>(view(position));
    return true;
  }

  bool enqueue(const ggml_tensor *node, cudaStream_t stream) {
    if (node->type == GGML_TYPE_I32 && stage_source) {
      GGML_ASSERT(cudaMemcpyAsync(prediction_ids, node->src[0]->data, k * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream) == cudaSuccess);
      GGML_ASSERT(cudaMemcpyAsync(prediction_epoch, stage_source->epoch, sizeof(unsigned long long),
                    cudaMemcpyDeviceToHost, stream) == cudaSuccess);
      GGML_ASSERT(record_external(prediction_ready, stream) == cudaSuccess);
      return true;
    }
    // src[4] (token position) is optional: lanes whose graph has no positions
    // tensor skip the staleness check.
    GGML_ASSERT(node->src[0] && node->src[2] && node->src[3]);
    const auto checked = [](cudaError_t status, const char *operation) {
      if (status != cudaSuccess)
        GGML_ABORT("early-ready %s: %s", operation, cudaGetErrorString(status));
    };
    if (stage_source)
      checked(zeromoe_qwen_stage_begin(stage_source->epoch, stream), "stage epoch");
    if (stage_target) {
      checked(zeromoe_qwen_stage_map(static_cast<const int *>(node->src[2]->data),
          stage_target->epoch, stage_target->slot_ids, stage_target->slot_epochs,
          static_cast<int *>(stage_gpu_ids->data),
          static_cast<int *>(stage_gpu_slots->data),
          static_cast<float *>(stage_gpu_mask->data),
          k, stage_target->slots, stream), "stage route map");
      checked(cudaMemcpyAsync(stage_ids, stage_gpu_slots->data, k * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream), "stage route readback");
    }
    const size_t rows = static_cast<size_t>(k) * n_tok;
    if (zeromoe_zm_lane_export && map_pinned_views()) {
      // One kernel instead of the D2D snapshot and four D2H readbacks: fewer graph nodes, and the
      // event below completes as soon as the kernel's mapped writes land.
      checked(zeromoe_zm_lane_export(static_cast<const float *>(node->src[0]->data),
                  static_cast<float *>(node->data), input_dev_view, int(d * n_tok),
                  static_cast<const int *>(node->src[2]->data), ids_dev_view,
                  static_cast<const float *>(node->src[3]->data), weights_dev_view, int(rows),
                  node->src[4] ? static_cast<const int *>(node->src[4]->data) : nullptr,
                  node->src[4] ? position_dev_view : nullptr, nullptr, nullptr, stream)
                  ? cudaSuccess : cudaErrorUnknown, "fork export");
    } else {
      checked(cudaMemcpyAsync(node->data, node->src[0]->data, d * n_tok * sizeof(float),
                              cudaMemcpyDeviceToDevice, stream), "input snapshot");
      checked(cudaMemcpyAsync(input, node->data, d * n_tok * sizeof(float),
                              cudaMemcpyDeviceToHost, stream), "input readback");
      checked(cudaMemcpyAsync(ids, node->src[2]->data, rows * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream), "route readback");
      checked(cudaMemcpyAsync(weights, node->src[3]->data, rows * sizeof(float),
                              cudaMemcpyDeviceToHost, stream), "weight readback");
      if (node->src[4])
        checked(cudaMemcpyAsync(position, node->src[4]->data, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream), "position readback");
    }
    // Only the async lane polls this doorbell; the sync lane waits on `ready` below.
    if (async_enabled && ready_dev && zeromoe_zm_lane_notify)
      zeromoe_zm_lane_notify(ready_dev, stream);
    cudaStreamCaptureStatus capture;
    checked(cudaStreamIsCapturing(stream, &capture), "capture query");
    // External records survive capture as host-visible graph event nodes.
    checked(capture == cudaStreamCaptureStatusNone
                ? cudaEventRecord(ready, stream)
                : cudaEventRecordWithFlags(ready, stream, cudaEventRecordExternal),
            "input event record");
    producer_stream = stream;
    return true;
  }

  // §3.8 rule 1: before compute reads an owned expert's planes, the strategy must report Ready.
  // The split-load path is the one exception — phase 1 computes only the already-resident subset
  // with the pending experts masked out — so it asserts Ready after its second finish_load().
  bool strategy_ready() const {
    if (!strategy) return true;
    zeromoe::graph::ColdMoEInvocation inv;
    inv.layer = trace_layer;
    inv.generation = calls + 1;
    return strategy->state(inv) == zeromoe::graph::ColdMoEStrategy::State::Ready;
  }

  // Failure path of the router-weight check in run(): says whether the non-finite weight was already on the device
  // (the input hidden state is then usually non-finite too, i.e. an earlier layer produced NaN/Inf) or only a stale
  // read of the pinned buffer (finite after a full stream sync), then aborts.
  [[noreturn]] void report_nonfinite_weights(int bad, int n_rows) {
    size_t input_bad = 0;
    float lo = 0.0f, hi = 0.0f;
    bool seen = false;
    const size_t n_in = static_cast<size_t>(d) * n_tok;
    for (size_t j = 0; j < n_in; ++j) {
      const float v = input[j];
      if (!std::isfinite(v)) { ++input_bad; continue; }
      if (!seen) { lo = hi = v; seen = true; }
      lo = std::min(lo, v);
      hi = std::max(hi, v);
    }
    std::fprintf(stderr,
                 "[EARLY-READY-DIAG] non-finite router weight: layer=%d call=%llu n_tok=%d k=%d row=%d/%d "
                 "position=%d expected_pos=%d\n",
                 trace_layer, static_cast<unsigned long long>(calls), n_tok, k, bad, n_rows, *position, expected_pos);
    std::fprintf(stderr, "[EARLY-READY-DIAG] input hidden state: %zu/%zu non-finite, finite range [%g, %g]\n", input_bad,
                 n_in, lo, hi);
    std::fprintf(stderr, "[EARLY-READY-DIAG] weights as read:");
    for (int i = 0; i < std::min(n_rows, 24); ++i) std::fprintf(stderr, " %g", weights[i]);
    std::fprintf(stderr, "\n[EARLY-READY-DIAG] ids as read:");
    for (int i = 0; i < std::min(n_rows, 24); ++i) std::fprintf(stderr, " %d", ids[i]);
    std::fprintf(stderr, "\n");
    const cudaError_t sync = producer_stream ? cudaStreamSynchronize(producer_stream) : cudaSuccess;
    std::fprintf(stderr, "[EARLY-READY-DIAG] full stream sync: %s; weight[%d] after sync = %g (%s)\n",
                 cudaGetErrorString(sync), bad, weights[bad],
                 std::isfinite(weights[bad]) ? "FINITE: the read was too early (race)" : "still non-finite: it is on the device");
    std::fflush(stderr);
    GGML_ABORT("early-ready router weight is not finite (layer %d, call %llu)", trace_layer,
               static_cast<unsigned long long>(calls));
  }

  using StreamValueFn = int (*)(cudaStream_t, unsigned long long, unsigned int, unsigned int);
  static StreamValueFn stream_value_fn(const char *name) {
    void *fn = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPoint(name, &fn, cudaEnableDefault, &q) != cudaSuccess || q != cudaDriverEntryPointSuccess)
      return nullptr;
    return reinterpret_cast<StreamValueFn>(fn);
  }

  // Enqueues the wait on the producer stream. Returns false (and leaves everything unchanged) when the gate cannot be used.
  bool gate_next() {
    if (gate_failed || !async_output_copy || !producer_stream) return false;
    static const StreamValueFn wait_fn = stream_value_fn("cuStreamWaitValue32");
    static const StreamValueFn write_fn = stream_value_fn("cuStreamWriteValue32");
    if (!wait_fn || !write_fn) { gate_failed = true; return false; }
    if (!gate_host) {
      if (cudaHostAlloc(reinterpret_cast<void **>(&gate_host), sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess) {
        gate_failed = true; return false;
      }
      *gate_host = 0;
      void *dp = nullptr;
      if (cudaHostGetDevicePointer(&dp, gate_host, 0) != cudaSuccess) { gate_failed = true; return false; }
      gate_dev = reinterpret_cast<unsigned long long>(dp);
    }
    const uint32_t token = gate_token + 1;
    if (wait_fn(producer_stream, gate_dev, token, 0 /* CU_STREAM_WAIT_VALUE_GEQ */) != 0) { gate_failed = true; return false; }
    gate_token = token;
    gate_pending = token;
    return true;
  }

  void gate_release() {
    if (!gate_pending) return;
    static const StreamValueFn write_fn = stream_value_fn("cuStreamWriteValue32");
    GGML_ASSERT(write_fn && write_fn(output_stream, gate_dev, gate_pending, 0) == 0);
    gate_pending = 0;
  }

  void run() {
    GGML_ASSERT(!completed);
    ZE_NVTX("lane.run");
    const int64_t start = ggml_time_us();
    // Host gap since the previous lane call, across ALL layers: the merge plus
    // the next layer's graph submission. One gap per token (layer 0's) also
    // covers the token boundary (sampling, logits).
    const int64_t previous_exit = shared_last_exit();
    if (previous_exit > 0) {
      const int64_t gap = start - previous_exit;
      if (gap >= 0) {
        gap_us += gap;
        gap_max_us = std::max(gap_max_us, gap);
        if (gap_samples.size() < 4096)
          gap_samples.push_back(gap);
      }
    }
    cudaError_t status = cudaSuccess;
    {
      ZE_NVTX("lane.wait_ready");
      // Spin briefly on the mapped input doorbell (plain host load, ~us wake),
      // then park on the event if the producer is still behind.
      if (async_enabled && ready_host) {
        int spins = 0;
        while (*reinterpret_cast<volatile unsigned int *>(ready_host) == 0 &&
               spins++ < 2000000) {
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        if (*reinterpret_cast<volatile unsigned int *>(ready_host) == 0) {
          status = cudaEventSynchronize(ready);
          if (status == cudaSuccess) *ready_host = 1;
        }
      } else {
        status = cudaEventSynchronize(ready);
      }
    }
    if (status != cudaSuccess)
      GGML_ABORT("early-ready input event: %s", cudaGetErrorString(status));
    if (std::getenv("ZEROMOE_LANE_STAGE") && trace_layer < 2)
      LOG_INFO("[LANE-STAGE] layer=%d ready_at=+%lldus\n", trace_layer,
               (long long) (ggml_time_us() - start));
    GGML_ASSERT(expected_pos < 0 || *position == expected_pos);
    log_moe_route_trace_record(trace_layer, ids, k);
    if (stage_source)
      stage_source->request(calls + 1, prediction_ids, prediction_epoch, prediction_ready);
    if (stage_target) {
      std::copy(original_remap.begin(), original_remap.end(), cpu_remap);
      std::copy(original_mask.begin(), original_mask.end(), cpu_mask);
      bool staged_ready = false;
      for (int i = 0; i < k; ++i) {
        GGML_ASSERT(ids[i] >= 0 && ids[i] < n_experts);
        GGML_ASSERT(stage_ids[i] >= -1 && stage_ids[i] < stage_target->slots);
        if (stage_ids[i] >= 0) {
          GGML_ASSERT(cold_mask[ids[i]]);
          cpu_remap[ids[i]] = -1;
          cpu_mask[ids[i]] = 0.0f;
          staged_ready = true;
          ++staged_routes;
        }
      }
      if (staged_ready)
        GGML_ASSERT(stage_target->wait_for_epoch(calls + 1, producer_stream));
    }
    int cold_count = 0;
    const int n_rows = k * n_tok;
    for (int i = 0; i < n_rows; ++i) {
      GGML_ASSERT(ids[i] >= 0 && ids[i] < n_experts);
      if (!std::isfinite(weights[i])) report_nonfinite_weights(i, n_rows);
      cold_count += cpu_mask[ids[i]] != 0.0f;
    }
    const cudaError_t tail = cudaStreamQuery(producer_stream);
    GGML_ASSERT(tail == cudaSuccess || tail == cudaErrorNotReady);
    gpu_pending += tail == cudaErrorNotReady;
    int32_t owned[64];
    int n_owned = 0;
    // The per-expert list feeds both the residency adapter and the GPU assist.
    // Qwen has no offload adapter; expert_planes is enough to split colds.
    if ((before_compute || begin_load || expert_planes) && cold_count > 0) {
      for (int i = 0; i < n_rows && n_owned < 64; ++i) {
        if (cpu_mask[ids[i]] == 0.0f) continue;
        bool seen = false;
        for (int j = 0; j < n_owned; ++j) seen = seen || owned[j] == ids[i];
        if (!seen) owned[n_owned++] = ids[i];
      }
    }
    bool two_phase = false;
    std::vector<int32_t> pending;
    if (begin_load && n_owned > 0) {
      const int64_t b0 = ggml_time_us();
      GGML_ASSERT(begin_load(owned, n_owned, pending));
      begin_us += ggml_time_us() - b0;
      two_phase = !pending.empty() && static_cast<int>(pending.size()) < n_owned;
      if (!two_phase) GGML_ASSERT(finish_load());
    } else if (before_compute && n_owned > 0) {
      GGML_ASSERT(before_compute(owned, n_owned));
    }
    // Residency is complete (every owned expert resident) unless the split-load path still has
    // experts pending; the two-phase branch flips `residency_ready` after its second finish_load().
    if (!two_phase) {
      residency_ready = true;
      GGML_ASSERT(strategy_ready());
    }
    // Pilot-staged experts: routes whose cold, resident expert already sits in the staged ring run there (no copy).
    int32_t staged_slot[64];
    bool staged_launched = false;
    if (n_tok == 1 && staged.graph && staged_take && n_owned > 0) {
      int32_t sids[8];
      const int64_t s0 = ggml_time_us();
      const int ns = std::min(staged_take(sids), std::min(staged.slots, 8));
      staged_wait_us += ggml_time_us() - s0;
      staged_offered += ns > 0 ? static_cast<uint64_t>(ns) : 0;
      float slot_w[64];
      int used = 0;
      for (int i = 0; i < k; ++i) {
        staged_slot[i] = -1;
        slot_w[i] = 0.0f;
        const int32_t e = ids[i];
        if (cpu_mask[e] == 0.0f) continue;
        bool pend = false;
        for (int32_t p : pending) pend = pend || p == e;
        if (pend) continue;
        for (int j = 0; j < ns; ++j)
          if (sids[j] == e) { staged_slot[i] = j; slot_w[i] = weights[i] * original_mask[e]; break; }
        if (staged_slot[i] >= 0) ++used;
      }
      if (used > 0) {
        ggml_backend_tensor_set_async(staged.be, staged.x, input, 0, static_cast<size_t>(d) * sizeof(float));
        ggml_backend_tensor_set_async(staged.be, staged.ids, staged_slot, 0, k * sizeof(int32_t));
        ggml_backend_tensor_set_async(staged.be, staged.w, slot_w, 0, k * sizeof(float));
        GGML_ASSERT(ggml_backend_graph_compute_async(staged.be, staged.graph) == GGML_STATUS_SUCCESS);
        staged_launched = true;
        staged_routes_used += static_cast<uint64_t>(used);
        for (int i = 0; i < k; ++i)
          if (staged_slot[i] >= 0) { cpu_remap[ids[i]] = -1; cpu_mask[ids[i]] = 0.0f; }
        // The CPU graph and the assist rings below must not take them.
        int w2 = 0;
        for (int j = 0; j < n_owned; ++j)
          if (cpu_mask[owned[j]] != 0.0f) owned[w2++] = owned[j];
        n_owned = w2;
      }
    }
    // GPU assist: hand some of the experts that are ready now to the assist backend(s). Device 0 takes up to
    // min(slots, ready/2); a second device (own ring and link) takes more, as long as one expert stays on the CPU.
    int32_t assisted[2][8];
    int n_assisted[2] = {0, 0};
    int64_t assist_launch_us[2] = {0, 0}, cpu_graph_us = 0;
    if (n_tok == 1 && expert_planes && n_owned > 1 && (assists[0].graph || assists[1].graph)) {
      const auto is_pending = [&](int32_t e) {
        for (int32_t p : pending) if (p == e) return true;
        return false;
      };
      int n_ready = 0;
      for (int j = 0; j < n_owned; ++j) n_ready += !is_pending(owned[j]);
      int cursor = n_owned - 1;
      int taken = 0;
      if (balanced_assist) {
        // Greedy makespan: pending (still loading) and unpinned experts stay on the CPU.
        int load[3] = {n_owned - n_ready, 0, 0};
        for (; cursor >= 0; --cursor) {
          if (is_pending(owned[cursor])) continue;
          int best = 0;
          double best_t = (load[0] + 1) * balance_cost_us[0];
          for (int a = 0; a < 2; ++a) {
            Assist &A = assists[a];
            if (!A.graph || n_assisted[a] >= std::min(A.slots, 8)) continue;
            const double t_a = (load[a + 1] + 1) * balance_cost_us[a + 1];
            if (t_a < best_t) { best_t = t_a; best = a + 1; }
          }
          const void *planes[3];
          if (best == 0 || !expert_planes(owned[cursor], planes)) { ++load[0]; continue; }
          Assist &A = assists[best - 1];
          for (int pl = 0; pl < 3; ++pl)
            ggml_backend_tensor_set_async(A.be, A.ring[pl], planes[pl],
                                          static_cast<size_t>(n_assisted[best - 1]) * A.plane[pl], A.plane[pl]);
          assisted[best - 1][n_assisted[best - 1]++] = owned[cursor];
          ++load[best];
        }
        cursor = -1;  // the fixed split below has nothing left to take
      }
      for (int a = 0; a < 2; ++a) {
        Assist &A = assists[a];
        if (!A.graph) continue;
        // The second device's link is slower, so it only helps while the CPU still has about as much to do as that copy
        // Keep one ready expert on CPU as the second-device copy runs.
        constexpr int keep = 1;
        const int want = a == 0 ? std::min({A.slots, n_ready / 2, 8})
                                : std::min({A.slots, std::max(0, n_ready - taken - keep), 8});
        for (; cursor >= 0 && n_assisted[a] < want; --cursor) {
          if (is_pending(owned[cursor])) continue;
          const void *planes[3];
          if (!expert_planes(owned[cursor], planes)) continue;
          for (int pl = 0; pl < 3; ++pl)
            ggml_backend_tensor_set_async(A.be, A.ring[pl], planes[pl],
                                          static_cast<size_t>(n_assisted[a]) * A.plane[pl], A.plane[pl]);
          assisted[a][n_assisted[a]++] = owned[cursor];
          ++taken;
        }
        if (n_assisted[a] > 0) {
          int32_t slot_ids[64];
          float slot_w[64];
          for (int i = 0; i < k; ++i) {
            slot_ids[i] = -1;
            slot_w[i] = 0.0f;
            for (int j = 0; j < n_assisted[a]; ++j)
              if (assisted[a][j] == ids[i]) {
                slot_ids[i] = j;
                slot_w[i] = weights[i] * original_mask[ids[i]];
              }
          }
          ggml_backend_tensor_set_async(A.be, A.x, input, 0, static_cast<size_t>(d) * sizeof(float));
          ggml_backend_tensor_set_async(A.be, A.ids, slot_ids, 0, k * sizeof(int32_t));
          ggml_backend_tensor_set_async(A.be, A.w, slot_w, 0, k * sizeof(float));
          GGML_ASSERT(ggml_backend_graph_compute_async(A.be, A.graph) == GGML_STATUS_SUCCESS);
          assist_launch_us[a] = ggml_time_us();
          // The CPU graphs below must not compute these experts.
          for (int j = 0; j < n_assisted[a]; ++j) {
            cpu_remap[assisted[a][j]] = -1;
            cpu_mask[assisted[a][j]] = 0.0f;
          }
        }
      }
    }
    const int64_t copied = ggml_time_us();
    if (std::getenv("ZEROMOE_LANE_STAGE") && trace_layer < 2)
      LOG_INFO("[LANE-STAGE] layer=%d staged_at=+%lldus\n", trace_layer,
               (long long) (copied - start));
    all_hot_visits += cold_count == 0;
    bool all_hot_skipped = false;
    if (skip_all_hot && cold_count == 0) {
      // Negative IDs produce positive zero in the original cold branch.
      // Keep the merge consuming the same output shape; clear only the rows an earlier call left nonzero.
      const size_t row_bytes = static_cast<size_t>(d) * sizeof(float);
      if (host_row_nonzero.size() != static_cast<size_t>(n_rows)) {
        std::memset(output->data, 0, ggml_nbytes(output));
        host_row_nonzero.assign(n_rows, 0);
      } else {
        for (int r = 0; r < n_rows; ++r)
          if (host_row_nonzero[r]) {
            std::memset(static_cast<char *>(output->data) + r * row_bytes, 0, row_bytes);
            host_row_nonzero[r] = 0;
          }
      }
      all_hot_skipped = true;
      ++all_hot_skips;
    } else if (two_phase) {
      // Phase 1: owned experts that are already resident, while the rest is read.
      const auto is_pending = [&](int32_t e) {
        for (int32_t p : pending) if (p == e) return true;
        return false;
      };
      for (int j = 0; j < n_owned; ++j)
        if (is_pending(owned[j])) { cpu_remap[owned[j]] = -1; cpu_mask[owned[j]] = 0.0f; }
      const int64_t g1 = ggml_time_us();
      { std::lock_guard<std::mutex> lk(cpu_compute_mutex());
        GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS); }
      p1_us += ggml_time_us() - g1;
      cpu_graph_us += ggml_time_us() - g1;
      phase1_output.assign(static_cast<float *>(output->data),
                           static_cast<float *>(output->data) + static_cast<size_t>(d) * n_rows);
      const int64_t wait0 = ggml_time_us();
      GGML_ASSERT(finish_load());
      residency_ready = true;  // all owned experts resident after the second-phase load
      GGML_ASSERT(strategy_ready());
      split_stall_us += ggml_time_us() - wait0;
      // Phase 2: the experts that had to be loaded.
      for (int j = 0; j < n_owned; ++j) {
        const int32_t e = owned[j];
        if (is_pending(e)) {
          cpu_remap[e] = original_remap[e]; cpu_mask[e] = original_mask[e];
        } else {
          cpu_remap[e] = -1; cpu_mask[e] = 0.0f;
        }
      }
      const int64_t g2 = ggml_time_us();
      { std::lock_guard<std::mutex> lk(cpu_compute_mutex());
        GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS); }
      p2_us += ggml_time_us() - g2;
      cpu_graph_us += ggml_time_us() - g2;
      float *out = static_cast<float *>(output->data);
      for (size_t i = 0; i < phase1_output.size(); ++i) out[i] += phase1_output[i];
      for (int j = 0; j < n_owned; ++j) {
        cpu_remap[owned[j]] = original_remap[owned[j]];
        cpu_mask[owned[j]] = original_mask[owned[j]];
      }
      ++split_runs;
    } else {
      const int64_t g0 = ggml_time_us();
      { std::lock_guard<std::mutex> lk(cpu_compute_mutex());
        GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS); }
      plain_us += ggml_time_us() - g0;
      cpu_graph_us += ggml_time_us() - g0;
    }
    {
      int total_assisted = 0;
      for (int a = 0; a < 2; ++a) {
        if (n_assisted[a] == 0) continue;
        Assist &A = assists[a];
        const int64_t a0 = ggml_time_us();
        ggml_backend_synchronize(A.be);
        ggml_backend_tensor_get(A.out, A.result.data(), 0, A.result.size() * sizeof(float));
        const int64_t a1 = ggml_time_us();
        assist_stall_us += a1 - a0;
        if (balanced_assist) {
          // Busy at the sync: the launch-to-done time is the path's real cost. Idle: it finished earlier, so the
          // elapsed time is only an upper bound.
          const double elapsed = (double)(a1 - assist_launch_us[a]);
          const double est = balance_cost_us[a + 1] * n_assisted[a];
          balance_update(a + 1, (a1 - a0 > 50 ? elapsed : std::min(est, elapsed)) / n_assisted[a]);
        }
        float *out = static_cast<float *>(output->data);
        for (int i = 0; i < k; ++i)
          for (int j = 0; j < n_assisted[a]; ++j)
            if (assisted[a][j] == ids[i])
              std::memcpy(out + static_cast<size_t>(i) * d, A.result.data() + static_cast<size_t>(i) * d,
                          static_cast<size_t>(d) * sizeof(float));
        for (int j = 0; j < n_assisted[a]; ++j) {
          cpu_remap[assisted[a][j]] = original_remap[assisted[a][j]];
          cpu_mask[assisted[a][j]] = original_mask[assisted[a][j]];
        }
        total_assisted += n_assisted[a];
      }
      const int cpu_experts = n_owned - total_assisted;
      if (balanced_assist && cpu_experts > 0 && cpu_graph_us > 0)
        balance_update(0, (double)cpu_graph_us / cpu_experts);
      if (total_assisted > 0) {
        ++assist_runs;
        assist_experts += static_cast<uint64_t>(total_assisted);
      }
    }
    if (staged_launched) {
      const int64_t a0 = ggml_time_us();
      ggml_backend_synchronize(staged.be);
      ggml_backend_tensor_get(staged.out, staged.result.data(), 0, staged.result.size() * sizeof(float));
      assist_stall_us += ggml_time_us() - a0;
      float *out = static_cast<float *>(output->data);
      for (int i = 0; i < k; ++i)
        if (staged_slot[i] >= 0) {
          std::memcpy(out + static_cast<size_t>(i) * d, staged.result.data() + static_cast<size_t>(i) * d,
                      static_cast<size_t>(d) * sizeof(float));
          cpu_remap[ids[i]] = original_remap[ids[i]];
          cpu_mask[ids[i]] = original_mask[ids[i]];
        }
    }
    const int64_t done = ggml_time_us();
    if (std::getenv("ZEROMOE_LANE_STAGE") && trace_layer < 2)
      LOG_INFO("[LANE-STAGE] layer=%d computed_at=+%lldus\n", trace_layer,
               (long long) (done - start));
    // One pass over the output: every value must be finite, and a row whose bits are all zero (a slot with no
    // CPU expert) is remembered so the upload below can skip it.
    int first_dirty = -1, last_dirty = -1;
    if (gpu_row_nonzero.size() != static_cast<size_t>(n_rows)) gpu_row_nonzero.assign(n_rows, 1);
    if (all_hot_skipped) {
      // The host rows were just cleared: only rows the device still holds as nonzero need an upload.
      for (int r = 0; r < n_rows; ++r)
        if (gpu_row_nonzero[r]) {
          if (first_dirty < 0) first_dirty = r;
          last_dirty = r;
        }
    } else {
      const uint32_t *bits = static_cast<const uint32_t *>(output->data);
      if (host_row_nonzero.size() != static_cast<size_t>(n_rows)) host_row_nonzero.assign(n_rows, 1);
      for (int r = 0; r < n_rows; ++r) {
        uint32_t any = 0, nonfinite = 0;
        const uint32_t *row = bits + static_cast<size_t>(r) * d;
        for (int i = 0; i < d; ++i) {
          any |= row[i];
          nonfinite |= uint32_t((row[i] & 0x7f800000u) == 0x7f800000u);
        }
        GGML_ASSERT(!nonfinite);
        // The device copy must change wherever the host row is nonzero now or the device row still holds an
        // earlier nonzero row.
        if (any || gpu_row_nonzero[r]) {
          if (first_dirty < 0) first_dirty = r;
          last_dirty = r;
        }
        host_row_nonzero[r] = any != 0;
      }
    }
    if (async_output_copy) {
      // Upload only the span of rows that differ from the device copy; the rest of gpu_output is already the
      // all-zero rows the host holds, so hot + cold sums the same values bit for bit.
      if (first_dirty >= 0) {
        const size_t row_bytes = static_cast<size_t>(d) * sizeof(float);
        GGML_ASSERT(cudaMemcpyAsync(static_cast<char *>(gpu_output->data) + first_dirty * row_bytes,
            static_cast<const char *>(output->data) + first_dirty * row_bytes,
            (last_dirty - first_dirty + 1) * row_bytes, cudaMemcpyHostToDevice, output_stream) == cudaSuccess);
        for (int r = first_dirty; r <= last_dirty; ++r) gpu_row_nonzero[r] = host_row_nonzero[r];
      }
      GGML_ASSERT(cudaEventRecord(output_done, output_stream) == cudaSuccess);
      GGML_ASSERT(cudaStreamWaitEvent(producer_stream, output_done, 0) == cudaSuccess);
      gate_release();  // after the copy in stream order: the pre-launched split may now run
      ++output_uploads;
    }
    if (lane_flag_dev && zeromoe_zm_lane_set)
      zeromoe_zm_lane_set(lane_flag_dev, output_stream, expected_epoch);
    if (std::getenv("ZEROMOE_LANE_STAGE") && trace_layer < 2)
      LOG_INFO("[LANE-STAGE] layer=%d doorbell_at=+%lldus epoch=%u\n", trace_layer,
               (long long) (ggml_time_us() - start), expected_epoch);
    if (lane_flag_dev && std::getenv("ZEROMOE_LANE_PROBE")) {
      // Diagnostic: is the handshake flag set once the lane returns?
      cudaError_t ps = cudaStreamSynchronize(output_stream);
      int fv = -1;
      cudaError_t pr = cudaMemcpy(&fv, lane_flag_dev, sizeof(int), cudaMemcpyDeviceToHost);
      if (calls < 3)
        std::fprintf(stderr, "[LANE-PROBE] layer=%d call=%llu sync=%s read=%s flag=%d epoch=%u\n",
                     trace_layer, (unsigned long long) calls, cudaGetErrorString(ps),
                     cudaGetErrorString(pr), fv, expected_epoch);
    }
    wait_us += copied - start; compute_us += done - copied;
    if (wait_samples.size() < 4096)
      wait_samples.push_back(copied - start);
    if (cpu_samples.size() < 4096)
      cpu_samples.push_back(done - copied);
    shared_last_exit() = ggml_time_us();
    ++calls; completed = true;
  }

  // Process-wide timestamp of the previous lane call (layer N -> N+1, and the
  // wrapping call into the next token).
  static int64_t & shared_last_exit() {
    static int64_t value = 0;
    return value;
  }

  // Median of the retained samples (0 when nothing was recorded).
  static int64_t median_us(const std::vector<int64_t> &samples) {
    if (samples.empty())
      return 0;
    std::vector<int64_t> sorted = samples;
    const size_t mid = sorted.size() / 2;
    std::nth_element(sorted.begin(), sorted.begin() + mid, sorted.end());
    return sorted[mid];
  }
  int64_t median_gap_us() const { return median_us(gap_samples); }
  int64_t median_wait_us() const { return median_us(wait_samples); }
  int64_t median_cpu_us() const { return median_us(cpu_samples); }

  static void fallback(ggml_tensor *node, const ggml_tensor *, int ith, int,
                       void *userdata) {
    // Never run a nested GGML graph inside the CPU worker team.
    GGML_ASSERT(ith == 0);
    auto *lane = static_cast<EarlyReadyLane *>(userdata);
    LOG_ERROR("[EARLY-FALLBACK] layer=%d calls=%llu ith=%d name=%s userdata=%p "
              "magic=0x%llx\n",
              lane ? lane->trace_layer : -1,
              lane ? (unsigned long long)lane->calls : 0ULL, ith,
              node ? ggml_get_name(node) : "?",
              userdata, lane ? (unsigned long long)lane->magic : 0ULL);
    GGML_ABORT("early-ready marker requires the scheduler bridge");
  }

  // Host-node variant: D2H copies are already complete when this is called,
  // so it must only execute the prepared CPU graph. It performs no CUDA calls
  // and leaves the result in the owned pinned `output` buffer.
  bool compute_host_callback() {
    if (!cpu || !graph || !output ||
        ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS)
      return false;
    const size_t n = static_cast<size_t>(ggml_nelements(output));
    const auto *values = static_cast<const float *>(output->data);
    for (size_t i = 0; i < n; ++i)
      if (!std::isfinite(values[i])) return false;
    return true;
  }

  bool compute_host_callback_reduced(float *destination, int width) {
    if (!destination || !compute_host_callback() || output->type != GGML_TYPE_F32 ||
        output->ne[0] != width || output->ne[1] <= 0)
      return false;
    const auto *values = static_cast<const float *>(output->data);
    const size_t row_stride = output->nb[1] / sizeof(float);
    for (int i = 0; i < width; ++i) {
      float sum = 0.0f;
      for (int row = 0; row < output->ne[1]; ++row)
        sum += values[static_cast<size_t>(row) * row_stride + i];
      destination[i] = sum;
    }
    return true;
  }
};

// Scheduler hook (weak symbol in the patched ggml). Defined once, in
// ggml_qwen4exp_graph.cpp: an `inline` definition is not emitted unless the
// TU uses it, which silently disables early-ready.
extern "C" int zeromoe_ggml_sched_early_cpu(ggml_backend_t backend, ggml_cgraph *graph,
                                              int64_t *wait_us, int64_t *compute_us);

