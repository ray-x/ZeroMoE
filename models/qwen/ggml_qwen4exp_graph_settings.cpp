// Qwen4Exp full graph: Environment-driven feature gates, decode capacity,
// and scheduler policy.
//
// Split out of the former single-file ggml_qwen4exp_graph.cpp; shared
// declarations live in ggml_qwen4exp_graph_internal.hpp.

#include "ggml_qwen4exp_graph_internal.hpp"
#include "remote_expert_lane.hpp"
#include "graph_settings_global.hpp"
#include <sched.h>
#include <vector>
#include <string>
#include <algorithm>
#include <thread>

#if defined(ZEROMOE_USE_GGML_CUDA)

using namespace qwen4exp_graph;

namespace qwen4exp_graph {

bool prefill_state_handoff_enabled() {
  return g_config_prefill_state_handoff;
}

bool prefill_device_state_inputs_enabled(const StreamingEngine &engine) {
  return zeromoe::graphsettings::active_settings().tun.prefill_device_state.value != 0 &&
         prefill_state_handoff_enabled() &&
         !engine.prompt_cache && !engine.mtp_enabled &&
         engine.qwen4exp_gpu_stage_layers.empty();
}

bool qwen4exp_prefill_op_offload_enabled() {
  const auto &settings = zeromoe::graphsettings::settings_for(
      zeromoe::graphsettings::Family::Qwen);
  return settings.tun.prefill_op_offload.value != 0;
}

// Copying the experts to the GPU costs about the same for any prompt batch (3.7 s for 68 and for
// 712 tokens, Qwen 3.8 Flash Q2_0, RTX 3090, PCIe gen3 x16); the CPU needs 1.8 s and 8.5 s. Unless
// the user chose, short batches stay on the CPU. A prompt survey keeps the copies: its own hot set
// would otherwise replace the decode hot set for a short prompt.
bool qwen4exp_prefill_op_offload_for(const StreamingEngine &engine, int S) {
  const auto &tun = zeromoe::graphsettings::settings_for(zeromoe::graphsettings::Family::Qwen).tun;
  if (tun.prefill_op_offload.value >= 0) return tun.prefill_op_offload.value != 0;
  return S >= tun.prefill_offload_min_tokens.value ||
         !engine.qwen4exp_prefill_graph_pin_file.empty();
}

// Set once at startup by fit_global_hot_set() when every expert fits in VRAM.
static int g_all_expert_layers_on_device = 0;

void keep_all_expert_layers_on_device(int n_layers) { g_all_expert_layers_on_device = n_layers; }

int env_device_expert_layers() {
  if (g_all_expert_layers_on_device > 0) return g_all_expert_layers_on_device;
  const auto &s = zeromoe::graphsettings::settings_for(zeromoe::graphsettings::Family::Qwen);
  long n = std::clamp(s.tun.device_expert_layers.value, 0L, 48L);
  // 0 is the explicit "no whole-layer block" sentinel (the global-pool recipe
  // uses it).  Any enabled block needs at least two complete layers: one layer
  // cannot amortize the per-layer device arena and made the 5060 Ti decline the
  // dense-arena path (~/Projects/ZeroMoE-handoff/handoff-2026-10-03-option-b-global-pool.md).
  if (n == 1) {
    static bool warned = false;
    if (!warned) {
      LOG_WARN("[GRAPH-SETTINGS] device_expert_layers=1 raised to 2; "
               "use 0 to disable the whole-layer block\n");
      warned = true;
    }
    n = 2;
  }
  return static_cast<int>(n);
}

// Placement side of device_expert_layers.  false (default) keeps ZeroMoE's
// historical leading-N block; true matches llama.cpp's `-ncmoe N` convention
// and puts the same number of complete layers at the END of the network.
// It has no effect when device_expert_layers is 0.
// See FullGraph::device_expert_trailing's own comment.
bool env_device_expert_trailing() {
  return zeromoe::graphsettings::settings_for(zeromoe::graphsettings::Family::Qwen)
      .tun.device_expert_trailing.value != 0;
}

// Detailed graph timing follows the common DEBUG verbosity threshold.
bool env_layer_timing_enabled() {
  return Logger::instance().would_log(LogLevel::DEBUG);
}

// Phase 4 host-node integration is deliberately a separate opt-in from the
// ordinary full graph.  It is only safe when the graph builder replaces the
// configured CPU MoE nodes with the fused CPY markers; an unset variable must
// retain the proven scheduler-split path byte-for-byte.
bool env_qwen4exp_host_node_enabled() {
  return zeromoe::graphsettings::active_settings().tun.host_node.value != 0;
}

// One-shot diagnostic (2026-09-19): dumps EVERY node the scheduler visits
// (both CPU- and CUDA-backend, which layer_timing_eval_callback's normal
// path skips entirely) for the FIRST decode token only, so the real
// node/backend sequence around a CPU-dispatched MoE layer's boundary is
// visible directly instead of guessed at from the undifferentiated
// layer_timing_gap_ms_total bucket. See memory:
// qwen4exp-phase2-gpu-branch-slower-than-cpu.md's own "not yet diagnosed"
// note and the live investigation this answers.
bool env_layer_timing_verbose() {
  return Logger::instance().would_log(LogLevel::DEBUG);
}

// A storage miss must not hold decode indefinitely. The DDR/CPU suffix is an
// exact fallback while the worker continues its read; the worker retires the
// timed-out generation when it finishes so repeated slow reads cannot strand
// all bounded service slots. The staged path is opt-in, so this deadline does
// not affect the production early-ready profile.
std::chrono::milliseconds env_storage_wait_timeout() {
  constexpr long kMaximumMs = 30000;
  const long ms = zeromoe::graphsettings::active_settings().tun.storage_timeout_ms.value;
  return std::chrono::milliseconds(std::clamp(ms, 0L, kMaximumMs));
}

bool env_adaptive_completion_policy_enabled() {
  return zeromoe::graphsettings::active_settings().tun.adaptive_policy.value != 0;
}

int env_decode_kv_capacity(int max_t, int required, int request_end) {
  const long requested = zeromoe::graphsettings::active_settings().tun.decode_kv_capacity.value;
  const int clamped = requested > 0 ? static_cast<int>(std::min<long>(requested, max_t)) : 2048;
  // Headroom when the prompt already exceeds the floor: sizing to exactly `required` rebuilt the whole decode graph (~2.4 s) on
  // every generated token after a long prefill (15.6K-token prompt: 0.29 tok/s).
  constexpr int kGrowthHeadroom = 1024;
  // Growing means a rebuild in the middle of the reply: about 2.1 s, and the promoted experts are lost. So reserve what the
  // request may still generate. Attention reads every reserved cell (Qwen 3.8, RTX 3090: +3% per MTP cycle for 4,096 extra,
  // +11% for 13,000), hence the limit; the few cells on top are for a verify window past the last token.
  constexpr int kMaxHeadroom = 4096, kWindowCells = 8;
  const int headroom = std::clamp(request_end + kWindowCells - required, kGrowthHeadroom, kMaxHeadroom);
  const int capacity = std::min(max_t, std::max(required + headroom, clamped));
  // Flash attention shares one K/V read across the heads of a group, and takes sparse masks, only on a KV length whose
  // F16 mask rows are 16-byte aligned; pad to its 256-cell stride, past max_t if need be (the cells are never attended).
  constexpr int kStride = 256;
  return (capacity + kStride - 1) / kStride * kStride;
}

// Host-node mode runs the CPU MoE inside a CUDA host callback, so a CUDA driver thread
// leads the OpenMP team. Left to the scheduler, the team's workers land on arbitrary logical
// CPUs and the identical graph computes ~33% slower than it does from the main thread
// (standalone repro, tests/option_b_split_reverify_howto.md section 19). Pinning thread i to
// the i-th allowed CPU recovers most of it: host-node 22.75 -> 25.37 tok/s. Applied only in
// host-node mode (binding hurts the plain scheduler-split modes).
long decode_cpu_threads(const StreamingEngine &engine) {
  if (engine.qwen4exp_decode_cpu_threads > 0)
    return engine.qwen4exp_decode_cpu_threads;
  // Leave two logical CPUs for the decode thread (it spins on the GPU), CUDA's
  // threads and the OS. With every CPU holding a pinned pool worker, any of
  // them preempts a worker and stalls the whole team at its barrier (16K plain
  // decode on a 12-thread host: 12 threads 25-38 tok/s, 10 threads 60.5-62.2).
  const long logical = static_cast<long>(std::thread::hardware_concurrency());
  return std::max<long>(1, logical - 2);
}

void pin_host_node_threads(ggml_threadpool_params &p, int n_threads) {
  if (!env_qwen4exp_host_node_enabled())
    return;
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
    return;
  bool mask[GGML_MAX_N_THREADS] = {};
  int got = 0;
  for (int cpu = 0; cpu < CPU_SETSIZE && cpu < GGML_MAX_N_THREADS &&
                    got < n_threads;
       ++cpu) {
    if (CPU_ISSET(cpu, &allowed)) {
      mask[cpu] = true;
      ++got;
    }
  }
  if (got < n_threads)
    return; // not enough distinct CPUs: leave placement to the scheduler
  std::memcpy(p.cpumask, mask, sizeof(mask));
  p.strict_cpu = true;
  LOG_INFO("[GGML-QWEN-FULL] host-node mode: pinning %d CPU worker threads "
           "to distinct logical CPUs\n",
           n_threads);
}

// REVERTED (2026-09-17): a prior commit defaulted this to false, reasoning
// "the reference llama.cpp scheduler uses pipeline_parallel=false for this
// graph... so the event/four-copy mode adds bookkeeping without useful
// overlap." That reasoning does not hold up against llama.cpp's own source
// (llama-context.cpp): `pipeline_parallel` there is an UNRELATED feature --
// it requires `model.n_devices() > 1` (multi-GPU tensor split) AND
// `!model.has_tensor_overrides()`, and llama.cpp's own `-ncmoe` flag sets tensor
// overrides for exactly the CPU-offloaded MoE tensors this graph mirrors.
// So llama.cpp's `pipeline_parallel=false` in every comparison this project has
// ever run is not a deliberate choice about CPU/GPU MoE handoff at all --
// it is llama.cpp's own multi-GPU pipelining feature being auto-disabled by
// `-ncmoe`, for reasons having nothing to do with this graph's performance.
// Confirmed via direct measurement this graph's OWN parallel=false default
// was a real regression (11.76 vs 12.20-12.86 tok/s, N=22 mixed decode) --
// this is the fix from qwen4exp-mixed-gpu-decode-gap.md
// (ggml_backend_sched_new's parallel=false leaves CUDA sync events NULL,
// forcing a blocking stream-sync every CPU/GPU transition instead of a
// llama.cpp gives the CPU scheduler slot the CUDA device's host buffer type. That
// makes graph-owned CPU activations pinned host allocations, so the many
// CPU<->CUDA boundary copies do not fall through the pageable-host staging
// path. This is the fixed full-graph scheduler policy.
bool graph_cuda_host_buffers() {
  return true;
}

bool graph_match_llama_cpp_topology(const FullGraph &graph) {
  // Match the reference scheduler topology when experts span host and device;
  // use the native all-device graph when every expert layer is resident.
  return device_expert_resident_layer_count(graph) < graph.n_layers;
}

// Emit one-time tensor metadata for CPU MoE comparisons.  The same
// LLAMA_CPP_GGML_PROFILE_LAYOUT switch is consumed by llama.cpp's GGML scheduler so the
// two implementations can be compared without changing their execution.
bool graph_layout_debug() {
  return zeromoe::graphcfg::flag_on("LLAMA_CPP_GGML_PROFILE_LAYOUT");
}

bool has_ple_layer(const ArchitectureConfig &c) {
  return !c.ple_layers.empty() && c.ple_n_heads > 0 &&
         c.ple_n_embd_per_layer > 0;
}

bool qwen4exp_gpu1_block_requested() {
  // Qwen `gpu1_layers` is a decimal count of trailing layers whose whole layer
  // (dense weights, state, all experts) is placed on the second GPU.
  return std::strtol(
             zeromoe::graphsettings::active_settings().tun.gpu1_layers.value.c_str(),
             nullptr, 10) > 0;
}

void qwen4exp_bind_second_gpu(FullGraph &g) {
  g.gpu1 = nullptr;
  g.gpu1_device = -1;
  g.gpu1_expert_layers = 0;
  const auto &tun = zeromoe::graphsettings::active_settings().tun;
  // For Qwen `gpu1_layers` is a decimal count: the last N layers' routed experts go to GPU 1.
  const long block = std::strtol(tun.gpu1_layers.value.c_str(), nullptr, 10);
  g.remote_gpu1 = false;
  if (qwen4exp_remote::enabled() && tun.gpu1_hot_gib.value > 0.0 && block <= 0) {
    g.remote_gpu1 = true;
    LOG_INFO("[GGML-QWEN-FULL] GPU 1 pool is served by a remote expert worker (%s)\n", tun.remote_experts.value.c_str());
    return;
  }
  if (tun.gpu1_hot_gib.value <= 0.0 && block <= 0) return;
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return;
  const int second = g.device == 0 ? 1 : 0;
  auto backend = static_cast<ggml_backend_t>(ggml_shared_backend(second));
  if (!backend) {
    LOG_WARN("[GGML-QWEN-FULL] second GPU %d requested (gpu1_hot_gib > 0) but has no backend; staying on one GPU\n", second);
    return;
  }
  g.gpu1 = backend;
  g.gpu1_device = second;
  if (g.engine && block > 0)
    g.gpu1_expert_layers = static_cast<int>(
        std::min<long>(block, g.engine->model_file.architecture_config.n_layers));
  LOG_INFO("[GGML-QWEN-FULL] second GPU: device %d joins the scheduler as a backend\n", second);
}

void qwen4exp_restrict_config_to_range(StreamingEngine &engine) {
  if (engine.cluster_layer_hi <= 0) return;
  auto &c = engine.model_file.architecture_config;
  auto &layers = c.ple_layers;
  layers.erase(std::remove_if(layers.begin(), layers.end(),
                              [&](int64_t l) { return l < engine.cluster_layer_lo || l >= engine.cluster_layer_hi; }),
               layers.end());
}

bool qwen4exp_apply_cluster_range(FullGraph &g, StreamingEngine &engine) {
  if (engine.cluster_layer_hi <= 0 && engine.cluster_layer_lo == 0) return true;   // whole model
  const int lo = engine.cluster_layer_lo, hi = engine.cluster_layer_hi > 0 ? engine.cluster_layer_hi : g.n_layers;
  auto reject = [&](const char *why) {
    LOG_ERROR("[QWEN-RANGE] layers [%d,%d) of %d cannot run: %s\n", lo, hi, g.n_layers, why);
    return false;
  };
  if (engine.family_ops.family == ModelFamily::Qwen) return reject("only the qwen4exp family supports layer ranges");
  if (lo < 0 || hi > g.n_layers || lo >= hi) return reject("invalid range");
  if (g.S != 1 && g.decode_mode) return reject("a range graph needs qwen4exp_decode_window = 1");
  if (engine.mtp_enabled) return reject("MTP is not supported on a range node");
  if (engine.qwen4exp_track_router_usage) return reject("router usage tracking assumes a whole-model graph");
  if (engine.qwen4exp_expert_promotion > 0) return reject("expert promotion assumes a whole-model graph");
  if (engine.qwen4exp_wide_export) return reject("the MTP wide-residual export is whole-model only");
  if (g.device_expert_layers != 0) {
    // The GPU-resident block must lie entirely inside this node's range: a leading block [0, N) on the first node, a
    // trailing block [n_layers - N, n_layers) on the last one. A block that reaches into another node's layers would
    // plan arena bytes for weights this node never loads.
    const int block_lo = g.device_expert_trailing ? g.n_layers - g.device_expert_layers : 0;
    const int block_hi = g.device_expert_trailing ? g.n_layers : g.device_expert_layers;
    if (block_lo < lo || block_hi > hi)
      return reject("graph_device_expert_layers selects layers outside the node's range (use a leading block on the first "
                    "node and graph_device_expert_trailing = true on the last)");
  }
  g.layer_lo = lo;
  g.layer_hi = hi;
  LOG_INFO("[QWEN-RANGE] graph covers layers [%d,%d) of %d (%s%s)\n", lo, hi, g.n_layers,
           lo == 0 ? "first: embedding side" : "inputs the previous node's streams",
           hi == g.n_layers ? ", last: head side" : ", outputs streams for the next node");
  return true;
}

bool type_ok(GGUFType type) {
  return static_cast<uint32_t>(type) < static_cast<uint32_t>(GGML_TYPE_COUNT);
}

} // namespace qwen4exp_graph

#endif // ZEROMOE_USE_GGML_CUDA
