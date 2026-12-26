// DeepSeek-V4.1 whole-prompt graph. The GPU prefill path uses GGML nodes
// for Engram projections, HC and compressed attention. Routed experts remain
// owned by the native DDR/VRAM caches in both execution paths.

#include "glm5next_graph_internal.hpp"
#include "graph_settings_global.hpp"
#include "dsv41_kv_graph.hpp"
#include "dsv41_engram.hpp"
#include "ggml_deepseek_v41_graph.hpp"
#include "ggml_glm5next_graph.hpp"
#include "dsv41_trace.hpp"
#include "dsv41_rope.hpp"
#include "deepseek_cache_policy.hpp"
#include "dense_dispatch.hpp"
#include "ggml_f32_quant_backend.hpp"
#include "ram_manager.hpp"
#include "async_prefetcher.hpp"
#include "scratch_buffers.hpp"
#include "moe_pipeline_internal.hpp"
#include "moe_router_service.hpp"
#include "mmid_route_skip.hpp"
#include "vram_dynamic_slot_plan.hpp"
#include "prefill_warmup_manager.hpp"
#include "cpu_expert_executor.hpp"
#include "cuda_device_op.hpp"
#include "dsv41_payload_copy.h"
#include "dsv41_prompt_skip.hpp"
#include <algorithm>
#include <array>
#include <map>
#include <omp.h>
#include <sched.h>
#include <thread>
#include <cstdlib>
#include <chrono>
#include <climits>
#include <cstring>
#include <cstdio>
#include <atomic>
#include <future>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <unordered_set>
#include <dirent.h>
#include <sstream>

#if defined(ZEROMOE_USE_GGML_CUDA)

extern "C" cudaStream_t
zeromoe_ggml_backend_cuda_get_stream(ggml_backend_t backend);

namespace glm5next_graph {

namespace {

std::unique_ptr<FullGraph> g_dsv41_graph;
// While a prompt-skip tail is built/executed, its layer-20 source graph is
// retained here so KV/indexer/mask tensors can be borrowed without a copy.
FullGraph *g_v41_prompt_skip_head = nullptr;

// One long-lived thread runs every CPU cold-lane job. A fresh std::async thread per layer made libgomp build and
// tear down a new OpenMP team for each job (bench: +0.26 ms per expert at 10 threads; 1.47 ms per expert in the
// engine vs 0.54-0.65 ms for the same ggml kernel on a warm team). Jobs never wait on each other, so one queue is
// enough. Leaked on purpose: the thread outlives static destruction.
class V41CpuLaneWorker {
public:
  static V41CpuLaneWorker &instance() {
    static auto *w = new V41CpuLaneWorker();
    return *w;
  }
  int default_threads() const { return default_threads_; }
  template <class F> std::future<void> submit(F &&f) {
    std::packaged_task<void()> task(std::forward<F>(f));
    auto fut = task.get_future();
    {
      std::lock_guard<std::mutex> lk(m_);
      q_.push_back(std::move(task));
    }
    cv_.notify_one();
    return fut;
  }

private:
  V41CpuLaneWorker() {
    std::promise<int> ready;
    auto got = ready.get_future();
    std::thread([this, &ready] {
      ready.set_value(omp_get_max_threads());
      for (;;) {
        std::packaged_task<void()> task;
        {
          std::unique_lock<std::mutex> lk(m_);
          cv_.wait(lk, [this] { return !q_.empty(); });
          task = std::move(q_.front());
          q_.pop_front();
        }
        task();
      }
    }).detach();
    default_threads_ = got.get();
  }
  std::mutex m_;
  std::condition_variable cv_;
  std::deque<std::packaged_task<void()>> q_;
  int default_threads_ = 1;
};

// CPUs grouped by physical core, and the process's CPU mask, read once (before anything here pins a thread).
struct V41CpuTopology {
  cpu_set_t all;
  std::vector<cpu_set_t> cores;
};
const V41CpuTopology &v41_cpu_topology() {
  static const V41CpuTopology topo = [] {
    V41CpuTopology t;
    CPU_ZERO(&t.all);
#if defined(_WIN32)
    return t;  // no sysfs topology: pinning by logical index would put lane threads on SMT siblings
#endif
    if (sched_getaffinity(0, sizeof(t.all), &t.all) != 0) return t;
    std::map<std::pair<int, int>, cpu_set_t> by_core;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &t.all)) continue;
      int id[2] = {0, cpu};
      const char *names[2] = {"physical_package_id", "core_id"};
      for (int k = 0; k < 2; ++k) {
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, names[k]);
        if (FILE *f = std::fopen(path, "r")) {
          if (std::fscanf(f, "%d", &id[k]) != 1) id[k] = k ? cpu : 0;
          std::fclose(f);
        }
      }
      auto [it, fresh] = by_core.try_emplace({id[0], id[1]});
      if (fresh) CPU_ZERO(&it->second);
      CPU_SET(cpu, &it->second);
    }
    for (const auto &entry : by_core) t.cores.push_back(entry.second);
    return t;
  }();
  return topo;
}

// Single-token decode: give each lane thread its own physical core, leaving the first core to the main thread.
// Without it two lane threads often run on SMT siblings. threads = 0, or no core left over, restores the full mask.
void v41_pin_lane_team(int threads) {
  static thread_local int pinned = 0;
  const V41CpuTopology &topo = v41_cpu_topology();
  if (topo.cores.size() < 2) return;
  if (threads >= (int)topo.cores.size()) threads = 0;
  if (threads == pinned) return;
  const int team = std::max(threads, pinned);
#pragma omp parallel num_threads(team)
  {
    const int i = omp_get_thread_num();
    const cpu_set_t *set = threads > 0 && i < threads ? &topo.cores[(size_t)(i + 1) % topo.cores.size()] : &topo.all;
    sched_setaffinity(0, sizeof(cpu_set_t), set);
  }
  LOG_INFO("[DSV41-CPU-LANE] pinned %d lane threads to separate cores (%zu physical cores)\n", threads,
           topo.cores.size());
  pinned = threads;
}

}  // namespace

// The decode main thread spins in cudaStreamSynchronize (CUDA's auto schedule): keep it on the core the lane leaves
// free, so it does not take issue slots from a lane thread's SMT sibling. A blocking wait instead freed the lane
// (0.94 -> 0.82 ms per expert) but its wake-ups cost more (decode 9.90 -> 9.76 / 9.83, prefill -7%).
void v41_pin_decode_main_thread(bool pin) {
  const V41CpuTopology &topo = v41_cpu_topology();
  if (topo.cores.size() < 2) return;
  sched_setaffinity(0, sizeof(cpu_set_t), pin ? &topo.cores[0] : &topo.all);
}

namespace {

uint64_t v41_profile_steady_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

void v41_profile_log_threads(const char *tag) {
  static std::atomic<int> calls{0};
  if (tag[0] == 'j' && calls.fetch_add(1) > 1) return;
  DIR *d = opendir("/proc/self/task");
  if (!d) return;
  long clk = sysconf(_SC_CLK_TCK);
  while (struct dirent *ent = readdir(d)) {
    if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
    const std::string base = std::string("/proc/self/task/") + ent->d_name;
    std::ifstream cf(base + "/comm");
    std::string comm;
    std::getline(cf, comm);
    std::ifstream sf(base + "/stat");
    std::string line;
    std::getline(sf, line);
    auto rp = line.rfind(')');
    double cpu = -1;
    int psr = -1;
    if (rp != std::string::npos) {
      std::istringstream iss(line.substr(rp + 2));
      std::string tok;
      int idx = 2; // state is field 3
      unsigned long long ut = 0, st = 0;
      while (iss >> tok) {
        ++idx;
        if (idx == 14) ut = std::strtoull(tok.c_str(), nullptr, 10);
        if (idx == 15) st = std::strtoull(tok.c_str(), nullptr, 10);
        if (idx == 39) { psr = std::atoi(tok.c_str()); break; }
      }
      cpu = clk > 0 ? double(ut + st) / clk : 0.0;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    std::string aff;
    if (sched_getaffinity(std::atoi(ent->d_name), sizeof(set), &set) == 0) {
      for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &set)) { if (!aff.empty()) aff += ':'; aff += std::to_string(c); }
    }
    LOG_INFO("[DSV41-PROFILE-THREAD] tag=%s tid=%s comm=%s cpu_s=%.3f psr=%d aff=%s\n",
             tag, ent->d_name, comm.c_str(), cpu, psr, aff.c_str());
  }
  closedir(d);
}

struct V41DecodeLaneStats {
  uint64_t layers = 0, misses = 0, cpu_experts = 0, cpu_jobs = 0;
  double worker_ms = 0.0, merge_wait_ms = 0.0;
  // CPU time of the routing node (v41_cache_routes_node): routing/slot lookup, miss uploads, payload write.
  double node_route_ms = 0.0, node_upload_ms = 0.0, node_payload_ms = 0.0;
  // Jobs that first read SSD-only experts: how many, their experts, the time spent reading, their whole job time
  // (worker_ms includes the reads), and the DDR misses of those layers, which all go to the GPU.
  uint64_t read_jobs = 0, read_experts = 0, read_layer_ddr_misses = 0;
  double read_ms = 0.0, read_job_ms = 0.0;
  // CPU-served decode misses grouped by the aging per-(layer, expert) reuse
  // count at e.dsv41_decode_cpu_reuse_window. Admission tuning uses this to
  // see how many CPU misses are recurring identities before enabling admission.
  uint64_t cpu_reuse_first = 0, cpu_reuse_repeat = 0;
  uint64_t cpu_reuse_hist[4] = {0, 0, 0, 0};
  // Opt-in CPU-miss admission experiment: candidate repeat misses, admitted
  // uploads, and reasons admission did not proceed.
  uint64_t cpu_admit_candidates = 0, cpu_admit_success = 0;
  uint64_t cpu_admit_no_victim = 0, cpu_admit_budget_skips = 0;
  int cpu_admit_pos = -1;
  int cpu_admit_copies = 0;
  bool cpu_admit_enabled = false;
  int cpu_admit_min_misses = 0;
  int cpu_admit_copies_per_token = 0;
  int cpu_reuse_window = 0;
} g_v41_decode_lane_stats;

struct V41PrefillSite {
  StreamingEngine *engine = nullptr;
  int layer = -1;
  int S = 0;
  int pos_base = 0;
  const int *token_ids = nullptr;
};
std::vector<V41PrefillSite> g_v41_prefill_sites;
// Chunked prefill: the prompt position where the last prefill chunk ended (the host attention state holds the
// positions before it), or -1. A chunk at pos_base > 0 must start exactly there.
int g_v41_prefill_next_pos = -1;
struct V41HcSite {
  StreamingEngine *engine = nullptr;
  int layer = -1;
  int S = 0;
  int pos_base = 0;
  int sub_block = 0;
};
std::vector<V41HcSite> g_v41_hc_sites;
struct V41TraceTensor {
  int layer = -1;
  std::string label;
  ggml_tensor *tensor = nullptr;
  bool last_only = false;
  int pos_base = 0;
  int rows = 0;
};
std::vector<V41TraceTensor> g_v41_trace_tensors;

void v41_mark_trace(FullGraph &g, std::string label, int layer,
                    ggml_tensor *tensor) {
  if (!tensor || !dsv41_trace::enabled(layer, g.pos_base))
    return;
  const bool last_only = std::getenv("ZEROMOE_DSV41_TRACE_ROUTING_LAST") != nullptr;
  if (last_only) {
    if (std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_SEQUENCE") &&
        (label == "hc-attn-pre" || label == "attn-out-projected" || label == "kv-projected" ||
         label == "hc-ffn-pre" || label == "hc-ffn-gate" ||
         label == "hc-ffn-post" || label == "hc-ffn-comb" ||
         label == "post-ffn-streams" || label == "ffn-norm" ||
         label == "ffn-shared" || label == "moe-out")) {
      const bool stream = label == "hc-ffn-comb" || label == "post-ffn-streams";
      if (tensor->type != GGML_TYPE_F32 ||
          (stream ? tensor->ne[2] != g.S : tensor->ne[1] != g.S || tensor->ne[2] != 1) ||
          tensor->ne[3] != 1 || !ggml_is_contiguous(tensor))
        throw std::runtime_error("DeepSeek prefill sequence trace has an unexpected shape");
      ggml_set_output(tensor);
      ggml_build_forward_expand(g.graph, tensor);
      g_v41_trace_tensors.push_back({layer, label, tensor, false, g.pos_base, g.S});
    }
    if (dsv41_trace::selected_layer() == layer &&
        std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_INDEX_STATE") &&
        (label == "comp-latent" || label == "comp-index-projection" ||
         label == "comp-index-normalized" || label == "comp-index-keys")) {
      ggml_set_output(tensor);
      ggml_build_forward_expand(g.graph, tensor);
      g_v41_trace_tensors.push_back({layer, std::move(label), tensor, true, g.pos_base, g.S});
      return;
    }
    const bool mask_only = label == "attn-prefill-mask" &&
        std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_MASK");
    const bool window_trace = std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_WINDOW") &&
        (label == "hc-attn-pre" || label == "attn-norm" || label == "q-a" || label == "q-lora" ||
         label == "query-unrotated" || label == "query" || label == "raw-kv" || label == "prev-raw-kv" ||
         label == "attn-prefill-keys" || label == "attn-prefill-mask" ||
         label == "attn-context-pre-rope" || label == "attn-ctx" || label == "attn-out-projected" ||
         label == "hc-ffn-pre" || label == "ffn-norm" || label == "ffn-shared" ||
         label == "ffn-routed" || label == "moe-out");
    if (dsv41_trace::selected_layer() == layer && (mask_only || window_trace)) {
      if (tensor->type != GGML_TYPE_F32 || tensor->ne[3] != 1 || !ggml_is_contiguous(tensor))
        throw std::runtime_error("DeepSeek prefill window trace has an unexpected layout");
      const int64_t rows = tensor->ne[2] == 1 ? tensor->ne[1] : tensor->ne[2];
      const int64_t width = ggml_nelements(tensor) / rows;
      const bool full_operands = std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_OPERANDS") &&
          (label == "query" || label == "attn-prefill-mask");
      const int64_t keep = label == "attn-prefill-keys" || full_operands ? rows :
          std::min<int64_t>(rows, g.sliding_window > 0 ? g.sliding_window : 128);
      auto *window = ggml_cont(g.ctx, ggml_view_1d(
          g.ctx, tensor, keep * width, (rows - keep) * width * sizeof(float)));
      g_v41_trace_tensors.push_back({layer, label + "-window", window, true, g.pos_base, g.S});
      ggml_set_output(window);
      ggml_build_forward_expand(g.graph, window);
    }
    if (label != "hc-attn-pre" &&
        (dsv41_trace::selected_layer() < 0 ||
         (label != "attn-out-projected" && label != "hc-ffn-pre" &&
          label != "ffn-norm" && label != "ffn-shared" && label != "moe-out")))
      return;
    if (tensor->type != GGML_TYPE_F32 || tensor->ne[1] != g.S ||
        tensor->ne[2] != 1 || tensor->ne[3] != 1)
      throw std::runtime_error("DeepSeek routing trace has an unexpected shape");
    tensor = ggml_cont(g.ctx, ggml_view_1d(
        g.ctx, tensor, tensor->ne[0], (size_t)(g.S - 1) * tensor->nb[1]));
  }
  g_v41_trace_tensors.push_back({layer, std::move(label), tensor, last_only, g.pos_base, g.S});
  ggml_set_output(tensor);
  ggml_build_forward_expand(g.graph, tensor);
}

void v41_keep_tensor(FullGraph &g, ggml_tensor *tensor) {
  if (!tensor)
    return;
  ggml_set_output(tensor);
  ggml_build_forward_expand(g.graph, tensor);
}

void v41_moe_node(ggml_tensor *dst, const ggml_tensor *src, int ith, int,
                  void *ud) {
  if (ith != 0)
    return;
  const auto &site = *static_cast<const V41PrefillSite *>(ud);
  if (!site.engine || !site.token_ids || site.S <= 0 ||
      ggml_nelements(dst) != (size_t)site.engine->model_file
                                  .architecture_config.hidden * site.S ||
      ggml_nelements(src) != ggml_nelements(dst))
    throw std::runtime_error("invalid DeepSeek-V4.1 prefill MoE node");
  deepseek_v41_full_graph_moe_forward(
      *site.engine, site.layer, static_cast<const float *>(src->data), site.S,
      site.pos_base, static_cast<float *>(dst->data), site.token_ids);
}

void v41_attention_node(ggml_tensor *dst, const ggml_tensor *src, int ith,
                        int, void *ud) {
  if (ith != 0)
    return;
  const auto &site = *static_cast<const V41PrefillSite *>(ud);
  if (!site.engine || site.S <= 0 ||
      ggml_nelements(dst) != (size_t)site.engine->model_file
                                  .architecture_config.hidden * site.S ||
      ggml_nelements(src) != ggml_nelements(dst))
    throw std::runtime_error("invalid DeepSeek-V4.1 prefill attention node");
  deepseek_v41_full_graph_attention_forward(
      *site.engine, site.layer, static_cast<const float *>(src->data), site.S,
      site.pos_base, static_cast<float *>(dst->data));
}

void v41_engram_node(ggml_tensor *dst, const ggml_tensor *src, int ith, int,
                     void *ud) {
  if (ith != 0)
    return;
  const auto &site = *static_cast<const V41PrefillSite *>(ud);
  StreamingEngine &e = *site.engine;
  const auto &c = e.model_file.architecture_config;
  const size_t stream_elements = (size_t)site.S * c.hc_mult * c.hidden;
  if (!e.family_ops.layer_input_fn || !site.token_ids || !src || !src->data ||
      ggml_nelements(src) != stream_elements ||
      ggml_nelements(dst) != stream_elements ||
      e.hc_stream_elems() < stream_elements)
    throw std::runtime_error("DeepSeek-V4.1 graph Engram hook is not ready");
  std::memcpy(e.hc_stream_data(), src->data,
              stream_elements * sizeof(float));
  e.family_ops.layer_input_fn(e, site.layer, site.S, site.pos_base,
                              site.token_ids);
  dsv41_trace::save(
      "post-input-hook", site.layer, site.pos_base,
      e.hc_stream_data() + (size_t)(site.S - 1) * c.hc_mult * c.hidden,
      c.hidden);
  if (site.S > 1)
    dsv41_trace::save("post-input-hook-seq", site.layer, site.pos_base,
                      e.hc_stream_data(), stream_elements);
  std::memcpy(dst->data, e.hc_stream_data(),
              stream_elements * sizeof(float));
}

void v41_hc_pre_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith != 0)
    return;
  const auto &site = *static_cast<const V41HcSite *>(ud);
  StreamingEngine &e = *site.engine;
  const auto &c = e.model_file.architecture_config;
  const size_t stream_elements = (size_t)site.S * c.hc_mult * c.hidden;
  if (!e.family_ops.hc_pre_fn || !dst->src[0] || !dst->src[0]->data ||
      ggml_nelements(dst->src[0]) != stream_elements ||
      e.hc_stream_elems() < stream_elements)
    throw std::runtime_error("DeepSeek-V4.1 graph HC pre state is not ready");
  std::memcpy(e.hc_stream_data(), dst->src[0]->data,
              stream_elements * sizeof(float));
  e.family_ops.hc_pre_fn(e, site.layer, site.sub_block,
                         static_cast<float *>(dst->data), site.S, c.hidden);
  if (site.sub_block == 0)
    dsv41_trace::save("hc-attn-pre", site.layer, site.pos_base,
                      static_cast<const float *>(dst->data) +
                          (size_t)(site.S - 1) * c.hidden,
                      c.hidden);
}

void v41_hc_post_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith != 0)
    return;
  const auto &site = *static_cast<const V41HcSite *>(ud);
  StreamingEngine &e = *site.engine;
  const auto &c = e.model_file.architecture_config;
  const size_t stream_elements = (size_t)site.S * c.hc_mult * c.hidden;
  const size_t hidden_elements = (size_t)site.S * c.hidden;
  if (!e.family_ops.hc_post_fn || !dst->src[0] || !dst->src[1] ||
      !dst->src[0]->data || !dst->src[1]->data ||
      ggml_nelements(dst->src[0]) != hidden_elements ||
      ggml_nelements(dst->src[1]) != stream_elements ||
      ggml_nelements(dst) != stream_elements ||
      e.hc_stream_elems() < stream_elements)
    throw std::runtime_error("DeepSeek-V4.1 graph HC post state is not ready");
  std::memcpy(e.hc_stream_data(), dst->src[1]->data,
              stream_elements * sizeof(float));
  e.family_ops.hc_post_fn(
      e, site.layer, site.sub_block, static_cast<float *>(dst->data),
      static_cast<const float *>(dst->src[0]->data), site.S, c.hidden);
  const char *hidden_label =
      site.sub_block == 0 ? "post-attn" : "post-ffn";
  const char *streams_label =
      site.sub_block == 0 ? "post-attn-streams" : "post-ffn-streams";
  dsv41_trace::save(
      hidden_label, site.layer, site.pos_base,
      static_cast<const float *>(dst->data) + (size_t)(site.S - 1) * c.hidden,
      c.hidden);
  std::memcpy(dst->data, e.hc_stream_data(),
              stream_elements * sizeof(float));
  dsv41_trace::save(streams_label, site.layer, site.pos_base,
                    static_cast<const float *>(dst->data) +
                        (size_t)(site.S - 1) * c.hc_mult * c.hidden,
                    (size_t)c.hc_mult * c.hidden);
}

bool v41_gpu_prefill_enabled() {
  return zeromoe::graphsettings::active_settings().tun.gpu_prefill.value != 0;
}

// Dense tensors already uploaded by the engine are non-owning graph views.
// This marker identifies their CUDA backend; it does not own their storage.
ggml_tensor *v41_weight(FullGraph &g, ggml_context *ctx,
                         const std::string &name) {
  const auto *q = resident(*g.engine, name);
  if (!q || !type_ok(q->meta.type)) {
    LOG_ERROR("[DSV41-GPU-PREFILL] unavailable weight %s\n", name.c_str());
    return nullptr;
  }
  if (!q->device_ptr) return resident_tensor(g, ctx, name);
  std::vector<int64_t> shape(q->meta.shape.begin(), q->meta.shape.end());
  auto *t = new_tensor(ctx, static_cast<ggml_type>(q->meta.type), shape);
  if (!t || ggml_nbytes(t) > q->meta.size_bytes) return nullptr;
  t->data = q->device_ptr;
  t->buffer = g.dense.buffer;
  ggml_set_name(t, name.c_str());
  return t;
}

bool v41_full_graph_enabled() {
  // The graph is the default execution path for DeepSeek-V4.1.  The separate
  // ZEROMOE_DEEPSEEK_V41_FULL_GRAPH_DECODE=0 opt-out is handled by the decode
  // adapter; prefill always uses the graph.
  return true;
}

// Diagnostic precision mode: retain F32 activations and attention values.
// Cast only dense tensors into reusable graph scratch; expert storage remains
// the original quantized native cache, with no graph expert allocation.
bool v41_native_f32() {
  return zeromoe::graphsettings::active_settings().tun.native_f32_graph.value != 0;
}
bool v41_prefill_f32() { return v41_native_f32(); }
ggml_tensor *v41_matmul(ggml_context *ctx, ggml_tensor *w, ggml_tensor *x) {
  if (v41_prefill_f32() && !v41_native_f32() && ggml_is_quantized(w->type))
    w = ggml_cast(ctx, w, GGML_TYPE_F32);
  auto *out = ggml_mul_mat(ctx, w, x);
  if (v41_prefill_f32()) ggml_prec_set_acc(out, GGML_PREC_F32);
  if (v41_native_f32() && ggml_is_quantized(w->type))
    ggml_prec_set_src(out, GGML_PREC_F32, 1);
  return out;
}

ggml_tensor *v41_prefill_suffix(ggml_context *ctx, ggml_tensor *tensor, int rows) {
  const auto offset = (tensor->ne[1] - rows) * tensor->nb[1];
  return ggml_cont(ctx, ggml_view_2d(ctx, tensor, tensor->ne[0], rows,
                                    tensor->nb[1], offset));
}

ggml_tensor *v41_stream_suffix(ggml_context *ctx, ggml_tensor *tensor, int rows) {
  return ggml_cont(ctx, ggml_view_3d(
      ctx, tensor, tensor->ne[0], tensor->ne[1], rows,
      tensor->nb[1], tensor->nb[2],
      (tensor->ne[2] - rows) * tensor->nb[2]));
}

ggml_tensor *v41_host_f32(FullGraph &g, ggml_context *ctx,
                          const std::vector<int64_t> &shape,
                          const char *name, float **out = nullptr) {
  size_t n = 1;
  for (int64_t d : shape)
    n *= static_cast<size_t>(d);
  ggml_tensor *t = host_input(g, ctx, GGML_TYPE_F32, shape,
                              n * sizeof(float), name);
  if (t && out)
    *out = static_cast<float *>(t->data);
  return t;
}

ggml_tensor *v41_host_i32(FullGraph &g, ggml_context *ctx, int n,
                          const char *name, int32_t **out) {
  ggml_tensor *t = host_input(g, ctx, GGML_TYPE_I32, {n},
                              static_cast<size_t>(n) * sizeof(int32_t), name);
  if (t && out)
    *out = static_cast<int32_t *>(t->data);
  return t;
}

// Prefill attention constants (masks, padding, block positions) depend only on the prompt length and the layer's
// compression ratio, so layers share them: the first use creates the host tensor and one copy on the graph GPU, later
// layers reuse that copy. Per-layer host inputs were copied into the graph GPU at every layer's split, synchronously
// (user inputs), behind the next layer's expert prefetch on the copy engine.
std::unordered_map<std::string, ggml_tensor *> g_v41_shared_inputs;
template <class Fill>
ggml_tensor *v41_shared_input(FullGraph &g, ggml_context *ctx, const std::string &key, ggml_type type,
                              const std::vector<int64_t> &shape, const char *name, Fill fill) {
  if (auto it = g_v41_shared_inputs.find(key); it != g_v41_shared_inputs.end()) return it->second;
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  ggml_tensor *host = host_input(g, ctx, type, shape, n * ggml_type_size(type), name);
  if (!host) return nullptr;
  fill(host->data);
  ggml_tensor *dev = ggml_cont(ctx, host);
  ggml_backend_sched_set_tensor_backend(g.sched, dev, g.cuda);
  g_v41_shared_inputs[key] = dev;
  return dev;
}

// Prefill masks written on the GPU. A host mask is [keys, rows] f32 per distinct key shape (400 MB each at 8,192 rows,
// about 4 GB of pageable host RAM per chunk graph, more at later positions); a marker node fills the device tensor
// instead, from parameters fixed at graph build, and nothing is built or kept on the host.
struct V41MaskOp {
  zeromoe::graph::CudaDeviceOpContext op;
  bool causal = false;  // false: attention mask, true: indexer causal mask
  int rows = 0, cols = 0, pos_base = 0, raw_prefix = 0, raw_start = 0, raw_end = 0, nraw = 0, key_count = 0;
  int window = 0, ratio = 1;
  long long raw_floor = 0;
};
std::deque<V41MaskOp> g_v41_mask_ops;  // lives with g_v41_shared_inputs: cleared when the next graph is built

bool v41_mask_enqueue(const ggml_tensor *node, void *stream, void *user) {
  const auto &m = *static_cast<const V41MaskOp *>(user);
  auto *dst = static_cast<float *>(node->data);
  return m.causal
      ? dsv41_indexer_causal_launch(dst, m.cols, m.rows, m.pos_base, m.nraw, m.ratio, stream)
      : dsv41_attention_mask_launch(dst, m.cols, m.rows, m.pos_base, m.raw_prefix, m.raw_start, m.raw_end, m.nraw,
                                    m.key_count, m.window, m.ratio, m.raw_floor, stream);
}

ggml_tensor *v41_device_mask_rows(FullGraph &g, ggml_context *ctx, V41MaskOp params, const char *name) {
  auto &slot = g_v41_mask_ops.emplace_back(params);
  slot.op.enqueue = v41_mask_enqueue;
  slot.op.user = &slot;
  auto *shape = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, params.cols, params.rows, 1, 1);  // shape only, not a graph node
  auto *seed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
  // Both sides of the marker's CPY are op outputs, so the allocator places and frees them at their own nodes: a fresh
  // tensor as the destination would be a graph leaf, allocated up front and kept for the whole graph.
  auto *rep = ggml_repeat(ctx, seed, shape);
  auto *dst = ggml_repeat(ctx, seed, shape);
  auto *m = ggml_cpy(ctx, rep, dst);
  m->extra = &slot.op;
  ggml_set_name(m, name);
  for (ggml_tensor *t : {seed, rep, dst, m}) ggml_backend_sched_set_tensor_backend(g.sched, t, g.cuda);
  return m;
}

ggml_tensor *v41_device_mask(FullGraph &g, ggml_context *ctx, const std::string &key, V41MaskOp params,
                             const char *name) {
  if (auto it = g_v41_shared_inputs.find(key); it != g_v41_shared_inputs.end()) return it->second;
  auto &slot = g_v41_mask_ops.emplace_back(params);
  slot.op.enqueue = v41_mask_enqueue;
  slot.op.user = &slot;
  auto *shape = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, params.cols, params.rows, 1, 1);  // shape only, not a graph node
  // The marker's CPY source only has to match the element count: a broadcast of a one-element leaf is a transient,
  // freed once the marker has run. The destination is an op output too (see v41_device_mask_rows).
  auto *seed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
  auto *rep = ggml_repeat(ctx, seed, shape);
  auto *dst = ggml_repeat(ctx, seed, shape);
  auto *m = ggml_cpy(ctx, rep, dst);
  m->extra = &slot.op;
  ggml_set_name(m, name);
  for (ggml_tensor *t : {seed, rep, dst, m}) ggml_backend_sched_set_tensor_backend(g.sched, t, g.cuda);
  g_v41_shared_inputs[key] = m;
  return m;
}

ggml_tensor *v41_rope_tail(ggml_context *ctx, ggml_tensor *x, int nope,
                           int rope, ggml_tensor *positions, int n_ctx_orig,
                           float theta, float freq_scale, float ext_factor,
                           float attn_factor, bool inverse = false) {
  if (rope <= 0)
    return x;
  ggml_tensor *head = ggml_view_3d(ctx, x, nope, x->ne[1], x->ne[2],
                                   x->nb[1], x->nb[2], 0);
  ggml_tensor *tail = ggml_view_3d(
      ctx, x, rope, x->ne[1], x->ne[2], x->nb[1], x->nb[2],
      static_cast<size_t>(nope) * x->nb[0]);
  ggml_tensor *rot = inverse
                         ? ggml_rope_ext_back(
                               ctx, tail, positions, nullptr, rope,
                               GGML_ROPE_TYPE_NORMAL, n_ctx_orig, theta,
                               freq_scale, ext_factor, attn_factor, 32.0f,
                               1.0f)
                         : ggml_rope_ext(ctx, tail, positions, nullptr, rope,
                                         GGML_ROPE_TYPE_NORMAL, n_ctx_orig,
                                         theta, freq_scale, ext_factor,
                                         attn_factor, 32.0f, 1.0f);
  return ggml_concat(ctx, head, rot, 0);
}

// V4.1's indexer key can be narrower than the attention latent, so pooling is
// kept separate from each output's RoPE width.
ggml_tensor *v41_compress_latent(ggml_context *ctx, ggml_tensor *kv,
                                 ggml_tensor *score, ggml_tensor *norm,
                                 int S, int ratio, int key_dim, float eps) {
  const int blocks = S / ratio;
  if (blocks <= 0) return nullptr;
  if (ratio == 1)
    return ggml_mul(ctx, ggml_rms_norm(ctx, kv, eps), norm);
  auto rows = [&](ggml_tensor *x) {
    auto *xt = ggml_cont(ctx, ggml_transpose(ctx, x)); // [S, key_dim]
    xt = ggml_cont(ctx, ggml_view_2d(ctx, xt, ratio * blocks, key_dim,
                                    xt->nb[1], 0));
    xt = ggml_reshape_3d(ctx, xt, ratio, blocks, key_dim);
    return ggml_cont(ctx, ggml_permute(ctx, xt, 0, 2, 1, 3));
  };
  auto *values = rows(kv); // [ratio, key_dim, blocks]
  auto *weights = ggml_soft_max(ctx, rows(score));
  auto *pooled = ggml_sum_rows(ctx, ggml_mul(ctx, values, weights));
  pooled = ggml_reshape_2d(ctx, pooled, key_dim, blocks);
  return ggml_mul(ctx, ggml_rms_norm(ctx, pooled, eps), norm);
}

int nearest_source(const std::vector<int64_t> &sources, int layer,
                   const std::vector<int64_t> &ratios) {
  for (int i = layer; i >= 0; --i) {
    if (i < static_cast<int>(ratios.size()) && ratios[(size_t)i] ==
                                                    ratios[(size_t)layer] &&
        std::find(sources.begin(), sources.end(), i) != sources.end())
      return i;
  }
  return -1;
}

// deepseek_prefill_graph_attn_sub / _moe_sub (tokens, 0: off), set at each graph preparation. attn_sub runs each
// prefill layer's attention over at most that many rows at a time; with it on, the closure's shape-preserving padding
// is dropped everywhere (it only kept rounding bitwise identical to closure off, sub-chunking changes the GEMM shapes
// anyway, and it allocated full-chunk tensors for the cropped upper layers). moe_sub does the same for each expert
// round's FFN (needs attn_sub): rows are independent and masked routes are skipped, so the matmul work is unchanged and
// only the [D, topk, rows] gate/up/down temporaries shrink.
static int g_v41_attn_sub = 0, g_v41_moe_sub = 0;
static bool v41_closure_shape_pad() { return g_v41_attn_sub == 0; }

// The shape source of a FILL. FILL never reads its source's data, so every such leaf is bound to one shared buffer
// before allocation (v41_bind_shape_leaves): as graph leaves the allocator placed them all at the graph's start and
// kept each until its FILL ran (256 mask sources, 2 GiB, at 16K rows).
// Node capacity of a DeepSeek prefill graph: a 16K-row chunk with few staging slots runs 5 expert rounds per layer and
// passes the shared 60,000.
constexpr int kV41GraphSize = 120000;

ggml_tensor *v41_shape(FullGraph &g, ggml_context *ctx, int64_t ne0, int64_t ne1, int64_t ne2 = 1,
                       ggml_type type = GGML_TYPE_F32) {
  auto *t = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
  g.dsv41_shape_leaves.push_back(t);
  return t;
}

bool v41_bind_shape_leaves(FullGraph &g) {
  size_t bytes = 0;
  for (ggml_tensor *t : g.dsv41_shape_leaves) bytes = std::max(bytes, ggml_nbytes(t));
  if (bytes == 0) return true;
  auto *buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(g.cuda), bytes);
  if (!buf) return false;
  g.gpu1_buffers.push_back(buf);
  for (ggml_tensor *t : g.dsv41_shape_leaves)
    if (ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf)) != GGML_STATUS_SUCCESS) return false;
  g.dsv41_shape_leaves.clear();
  return true;
}

// Joins contiguous parts along their last non-unit dimension `dim` by copying each into its place in one tensor: the
// first part padded to the full length, then an in-place SET_ROWS per further part (rows = all of dims below `dim`;
// SET's byte offset is capped at 1 GiB). A part is free once copied, so the join peaks at one full-size tensor plus a
// part; a concat tree keeps every part until the last concat and peaks near twice the output. Copies only.
ggml_tensor *v41_join_parts(FullGraph &g, ggml_context *ctx, const std::vector<ggml_tensor *> &parts, int dim,
                            ggml_backend_t backend = nullptr) {
  if (parts.empty()) return nullptr;
  if (parts.size() == 1) return parts[0];
  int64_t total = 0, row = 1;
  for (int d = 0; d < dim; ++d) row *= parts[0]->ne[d];
  bool ok = g.dsv41_row_index != nullptr;
  for (ggml_tensor *t : parts) {
    total += t->ne[dim];
    ok = ok && ggml_is_contiguous(t) && t->type == GGML_TYPE_F32;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) ok = ok && (d == dim || t->ne[d] == (d > dim ? 1 : parts[0]->ne[d]));
  }
  ok = ok && total <= g.dsv41_row_index->ne[0];
  if (!ok) {
    LOG_ERROR("[DSV41-GPU-PREFILL] join: parts are not contiguous F32 row blocks within the graph's rows\n");
    return nullptr;
  }
  int pad[4] = {0, 0, 0, 0};
  pad[dim] = (int)(total - parts[0]->ne[dim]);
  ggml_tensor *acc = ggml_pad_ext(ctx, parts[0], 0, pad[0], 0, pad[1], 0, pad[2], 0, pad[3]);
  if (backend) ggml_backend_sched_set_tensor_backend(g.sched, acc, backend);
  const auto shape = std::array<int64_t, 4>{acc->ne[0], acc->ne[1], acc->ne[2], acc->ne[3]};
  acc = ggml_reshape_2d(ctx, acc, row, total);
  int64_t at = parts[0]->ne[dim];
  for (size_t i = 1; i < parts.size(); ++i) {
    const int64_t n = parts[i]->ne[dim];
    auto *idx = ggml_view_1d(ctx, g.dsv41_row_index, n, (size_t)at * sizeof(int32_t));
    acc = ggml_set_rows(ctx, acc, ggml_reshape_2d(ctx, parts[i], row, n), idx);
    if (backend) ggml_backend_sched_set_tensor_backend(g.sched, acc, backend);
    at += n;
  }
  return ggml_reshape_4d(ctx, acc, shape[0], shape[1], shape[2], shape[3]);
}

// Joins F32 row blocks [cols, n_i] into one [cols, sum n_i] tensor of type `type` (F16 for 0/-inf masks: exact): a
// FILL, then a SET_ROWS per part. Do not queue the parts first: the graph then computes each part right before its
// copy, so one part is live at a time.
ggml_tensor *v41_join_rows_into(FullGraph &g, ggml_context *ctx, const std::vector<ggml_tensor *> &parts, ggml_type type) {
  if (parts.empty() || !g.dsv41_row_index) return nullptr;
  const int64_t cols = parts[0]->ne[0];
  int64_t total = 0;
  for (ggml_tensor *t : parts) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != cols || t->ne[2] != 1 || t->ne[3] != 1)
      return nullptr;
    total += t->ne[1];
  }
  if (total > g.dsv41_row_index->ne[0]) return nullptr;
  ggml_tensor *acc = ggml_reshape_2d(ctx, ggml_fill(ctx, v41_shape(g, ctx, cols, total, 1, type), 0.0f), cols, total);
  int64_t at = 0;
  for (ggml_tensor *t : parts) {
    acc = ggml_set_rows(ctx, acc, t, ggml_view_1d(ctx, g.dsv41_row_index, t->ne[1], (size_t)at * sizeof(int32_t)));
    at += t->ne[1];
  }
  return acc;
}

ggml_tensor *build_v41_engram(FullGraph &g, ggml_context *ctx,
                              ggml_tensor *res, int layer,
                              ggml_tensor *embedding) {
  const auto &c = g.engine->model_file.architecture_config;
  const int n_heads = c.dsv41_engram_n_heads;
  const int head_dim = c.dsv41_engram_head_dim;
  const int n_hash_cols = (c.dsv41_engram_max_ngram_size - 1) * n_heads;
  const std::string p = "blk." + std::to_string(layer) + ".";
  if (!embedding || n_hash_cols <= 0 || head_dim <= 0)
    return nullptr;
  ggml_tensor *wkv = v41_weight(g, ctx, p + "engram_kv.weight");
  // The 1017 GGUF stores q_weight * k_weight as engram_gate.weight.
  ggml_tensor *gate_weight = v41_weight(g, ctx, p + "engram_gate.weight");
  if (!wkv || !gate_weight)
    return nullptr;

  // One run of rows: res [D, HC, rows], embedding [cols, rows].
  auto apply = [&](ggml_tensor *res, ggml_tensor *embedding, int rows) -> ggml_tensor * {
    ggml_tensor *kv = v41_matmul(ctx, wkv, embedding);
    ggml_tensor *key = ggml_cont(ctx, ggml_view_3d(
        ctx, kv, g.D, g.HC, rows, (size_t)g.D * sizeof(float), kv->nb[1], 0));
    ggml_tensor *value = ggml_cont(ctx, ggml_view_3d(
        ctx, kv, g.D, 1, rows, (size_t)g.D * sizeof(float), kv->nb[1],
        (size_t)g.HC * g.D * kv->nb[0]));
    // This checkpoint pre-fuses the reference q_weight * k_weight product in
    // engram_gate.weight. Cast that small tensor to F32 before the gate math.
    ggml_tensor *gate_weight_f32 = ggml_reshape_3d(
        ctx, ggml_cast(ctx, gate_weight, GGML_TYPE_F32), g.D, g.HC, 1);
    ggml_tensor *dot = ggml_mul(ctx,
        ggml_mul(ctx, ggml_rms_norm(ctx, res, c.eps),
                 ggml_rms_norm(ctx, key, c.eps)),
        gate_weight_f32);
    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(g.D));
    ggml_tensor *score = ggml_scale(ctx, ggml_sum_rows(ctx, dot), inv_sqrt_dim);
    ggml_tensor *sign = ggml_scale_bias(
        ctx, ggml_step(ctx, ggml_neg(ctx, score)), -2.0f, 1.0f);
    ggml_tensor *signed_sqrt = ggml_mul(
        ctx, ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, score), 1e-6f, INFINITY)),
        sign);
    ggml_tensor *gate = ggml_sigmoid(ctx, signed_sqrt);
    if (std::getenv("ZEROMOE_DSV41_TRACE_ENGRAM_DETAIL")) {
      v41_mark_trace(g, "engram-kv", layer, kv);
      v41_mark_trace(g, "engram-dot", layer, score);
      v41_mark_trace(g, "engram-gate", layer, gate);
    }
    ggml_tensor *value_streams = ggml_repeat_4d(ctx, value, g.D, g.HC, rows, 1);
    return ggml_add(ctx, res, ggml_mul(ctx, value_streams, gate));
  };
  // A long prefill chunk's Engram runs in the attention's token sub-chunks: its [hidden, streams, rows] temporaries
  // were the prefill graph's peak (~3.8 GiB at 8,192 tokens).
  const int sub = g_v41_attn_sub;
  if (g.decode_mode || sub <= 0 || g.S <= sub || std::getenv("ZEROMOE_DSV41_TRACE_ENGRAM_DETAIL"))
    return apply(res, embedding, g.S);
  std::vector<ggml_tensor *> parts;
  for (int t0 = 0; t0 < g.S; t0 += sub) {
    const int n = std::min(sub, g.S - t0);
    ggml_tensor *r = ggml_view_3d(ctx, res, res->ne[0], res->ne[1], n, res->nb[1], res->nb[2], (size_t)t0 * res->nb[2]);
    ggml_tensor *e = ggml_view_2d(ctx, embedding, embedding->ne[0], n, embedding->nb[1],
                                  (size_t)t0 * embedding->nb[1]);
    ggml_tensor *part = apply(r, e, n);
    if (!part) return nullptr;
    ggml_build_forward_expand(g.graph, part);
    parts.push_back(part);
  }
  return v41_join_parts(g, ctx, parts, 2);
}

// Chunked prefill: the first `n` compressed keys and indexer keys of KV source `source` that the earlier chunks left in
// the host state (F32 [qh, 1, n] and [ikd, 1, n] on the graph GPU, in the layout this graph builds its own).
bool v41_prev_compressed_keys(FullGraph &g, ggml_context *ctx, int source, int n, ggml_tensor *&keys,
                              ggml_tensor *&ikeys) {
  const auto &st = g.engine->dsv41_compressed[(size_t)source];
  const int qh = g.qk_nope + g.qk_rope, ikd = g.engine->model_file.architecture_config.dsv4_indexer_key_length;
  if (n <= 0 || st.indexer_key_dim != ikd || (size_t)n * qh > st.keys.size() ||
      (size_t)n * ikd > st.indexer_keys.size()) {
    LOG_ERROR("[DSV41-GPU-PREFILL] KV source %d: the host state holds no %d earlier compressed rows\n", source, n);
    return false;
  }
  float *key = nullptr, *ikey = nullptr;
  ggml_tensor *hk = v41_host_f32(g, ctx, {qh, 1, n}, "dsv41_prev_keys", &key);
  ggml_tensor *hi = v41_host_f32(g, ctx, {ikd, 1, n}, "dsv41_prev_ikeys", &ikey);
  if (!hk || !hi) return false;
  std::memcpy(key, st.keys.data(), (size_t)n * qh * sizeof(float));
  std::memcpy(ikey, st.indexer_keys.data(), (size_t)n * ikd * sizeof(float));
  keys = ggml_cont(ctx, hk);
  ikeys = ggml_cont(ctx, hi);
  ggml_backend_sched_set_tensor_backend(g.sched, keys, g.cuda);
  ggml_backend_sched_set_tensor_backend(g.sched, ikeys, g.cuda);
  return true;
}

// Adjustable split, receiving range: the prompt rows of the mirrored ratio-1 KV source (engine.dsv41_mirror_rows,
// one per prompt token, [key | indexer key]) as this graph's source keys, in the layout the owner's prefill builds
// (keys after compressed RoPE, indexer keys after their RoPE; both F32 [dim, 1, S]). A chunk at pos_base > 0 puts the
// earlier chunks' rows from the host state first.
bool v41_mirror_prefill_keys(FullGraph &g, ggml_context *ctx, int source,
                             std::unordered_map<int, ggml_tensor *> &kv_keys,
                             std::unordered_map<int, ggml_tensor *> &index_keys) {
  const auto &e = *g.engine;
  const int qh = g.qk_nope + g.qk_rope, ikd = e.model_file.architecture_config.dsv4_indexer_key_length;
  const int rf = e.dsv41_mirror_row_floats();
  if (e.dsv41_mirror_rows.size() != (size_t)g.S * rf) {
    LOG_ERROR("[DSV41-GPU-PREFILL] mirrored KV source %d: %zu floats received for %d prompt rows\n", source,
              e.dsv41_mirror_rows.size(), g.S);
    return false;
  }
  float *key = nullptr, *ikey = nullptr;
  ggml_tensor *hk = v41_host_f32(g, ctx, {qh, 1, g.S}, "dsv41_mirror_prefill_keys", &key);
  ggml_tensor *hi = v41_host_f32(g, ctx, {ikd, 1, g.S}, "dsv41_mirror_prefill_ikeys", &ikey);
  if (!hk || !hi) return false;
  for (int t = 0; t < g.S; ++t) {
    std::memcpy(key + (size_t)t * qh, e.dsv41_mirror_rows.data() + (size_t)t * rf, (size_t)qh * sizeof(float));
    std::memcpy(ikey + (size_t)t * ikd, e.dsv41_mirror_rows.data() + (size_t)t * rf + qh, (size_t)ikd * sizeof(float));
  }
  ggml_tensor *dk = ggml_cont(ctx, hk), *di = ggml_cont(ctx, hi);
  ggml_backend_sched_set_tensor_backend(g.sched, dk, g.cuda);
  ggml_backend_sched_set_tensor_backend(g.sched, di, g.cuda);
  if (g.pos_base > 0) {  // ratio 1: one row per earlier prompt token
    ggml_tensor *pk = nullptr, *pi = nullptr;
    if (!v41_prev_compressed_keys(g, ctx, source, g.pos_base, pk, pi)) return false;
    dk = ggml_concat(ctx, pk, dk, 2);
    di = ggml_concat(ctx, pi, di, 2);
  }
  kv_keys[source] = dk;
  index_keys[source] = di;
  return true;
}


// The grouped attention output projection of `rows` context rows ([qh, heads, rows]) into [hidden, rows].
static ggml_tensor *v41_attn_output(FullGraph &g, ggml_context *ctx, const ArchitectureConfig &c, ggml_tensor *woa,
                                    ggml_tensor *wob, int qh, ggml_tensor *context, int rows) {
  const int groups = std::max(1, c.o_group_count);
  const int rank = c.o_lora_rank;
  const int group_in = qh * g.H / groups;
  if (rank <= 0 || group_in * groups != qh * g.H ||
      woa->ne[0] != group_in ||
      ggml_nelements(woa) != (int64_t)group_in * rank * groups)
    return nullptr;
  ggml_tensor *woa3 = ggml_reshape_3d(ctx, woa, group_in, rank, groups);
  ggml_tensor *grouped_input = ggml_reshape_3d(ctx, context, group_in, groups, rows);
  grouped_input = ggml_permute(ctx, grouped_input, 0, 2, 1, 3);
  ggml_tensor *grouped = v41_matmul(ctx, woa3, grouped_input);
  grouped = ggml_permute(ctx, grouped, 0, 2, 1, 3);
  grouped = ggml_cont_2d(ctx, grouped, rank * groups, rows);
  return v41_matmul(ctx, wob, grouped);
}

ggml_tensor *build_v41_attention(
    FullGraph &g, ggml_context *ctx, ggml_tensor *cur, int layer, int chunk_pos,
    std::unordered_map<int, ggml_tensor *> &kv_keys,
    std::unordered_map<int, ggml_tensor *> &index_keys,
    std::unordered_map<int, ggml_tensor *> &index_masks) {
  const auto &c = g.engine->model_file.architecture_config;
  const std::string p = "blk." + std::to_string(layer) + ".";
  const int qh = g.qk_nope + g.qk_rope;
  const int ratio = static_cast<int>(c.dsv4_compress_ratios[(size_t)layer]);
  const int kv_source = ratio == 0 ? -1 : nearest_source(
      c.dsv41_kv_source_layers, layer, c.dsv4_compress_ratios);
  const int index_source = ratio == 0 ? -1 : nearest_source(
      c.dsv41_index_source_layers, layer, c.dsv4_compress_ratios);
  if (ratio != 0 && (kv_source < 0 || index_source < 0)) {
    LOG_ERROR("[DSV41-GPU-PREFILL] missing source map layer=%d kv=%d index=%d\n", layer, kv_source, index_source);
    return nullptr;
  }

  ggml_tensor *wqa = v41_weight(g, ctx, p + "attn_q_a.weight");
  ggml_tensor *wqan = v41_weight(g, ctx, p + "attn_q_a_norm.weight");
  ggml_tensor *wqb = v41_weight(g, ctx, p + "attn_q_b.weight");
  ggml_tensor *wkv = v41_weight(g, ctx, p + "attn_kv.weight");
  ggml_tensor *wkvn = v41_weight(g, ctx, p + "attn_kv_a_norm.weight");
  ggml_tensor *woa = v41_weight(g, ctx, p + "attn_output_a.weight");
  ggml_tensor *wob = v41_weight(g, ctx, p + "attn_output_b.weight");
  ggml_tensor *sinks = v41_weight(g, ctx, p + "attn_sinks.weight");
  if (!wqa || !wqan || !wqb || !wkv || !wkvn || !woa || !wob || !sinks)
    return nullptr;

  v41_mark_trace(g, "attn-norm", layer, cur);
  const bool has_compression = ratio != 0;
  const float theta = has_compression
                          ? c.dsv4_compress_rope_freq_base
                          : g.engine->model_file.get_config_float(
                                "rope.freq_base", 10000.0f);
  const float ext_factor = has_compression ? c.rope_ext_factor : 0.0f;
  const float freq_scale = has_compression ? c.rope_freq_scale : 1.0f;
  const float attn_factor = dsv41_rope::ggml_attn_factor(ext_factor, freq_scale);
  const int n_ctx_orig = has_compression ? c.rope_n_ctx_orig : 0;
  const bool trace_query = dsv41_trace::selected_layer() == layer &&
      std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_WINDOW");
  // Prefill attention in token sub-chunks (deepseek_prefill_graph_attn_sub): the query, attention and output
  // projection of a long chunk run `attn_sub` rows at a time, so the [qh, heads, rows] activations stay bounded while
  // the experts still see the whole chunk. It changes GEMM batch shapes, so the closure's shape-preserving padding
  // (kept for bitwise closure-on/off identity) is dropped in this mode.
  const int attn_sub = g_v41_attn_sub;
  const bool sub_mode = attn_sub > 0 && !g.decode_mode && !dsv41_trace::directory() &&
                        !std::getenv("ZEROMOE_DSV41_REFERENCE_SHORT_ATTN") &&
                        !std::getenv("ZEROMOE_DSV41_REFERENCE_PREFILL_COMP_LAYOUT") &&
                        !std::getenv("ZEROMOE_DSV41_REFERENCE_PREFILL_QA");
  const bool split_attn = sub_mode && g.S > attn_sub;
  const int closure_prefix = g.dsv41_closure_prompt_end > 0 && v41_closure_shape_pad() ? g.pos_base - chunk_pos : 0;
  const bool pad_query = closure_prefix > 0;
  ggml_tensor *q_lora = nullptr;
  if (pad_query) {
    auto *padded = ggml_pad_ext(ctx, cur, 0, 0, closure_prefix, 0, 0, 0, 0, 0);
    q_lora = v41_matmul(ctx, wqa, padded);
  } else if (g_v41_prompt_skip_head && std::getenv("ZEROMOE_DSV41_REFERENCE_PREFILL_QA")) {
    // Keep the unpruned GEMM shape when diagnosing tile-dependent rounding.
    const int prefix = g_v41_prompt_skip_head->S - g.S;
    auto *padded = ggml_pad_ext(ctx, cur, 0, 0, prefix, 0, 0, 0, 0, 0);
    q_lora = v41_prefill_suffix(ctx, v41_matmul(ctx, wqa, padded), g.S);
  } else {
    q_lora = v41_matmul(ctx, wqa, cur);
  }
  if (trace_query) v41_mark_trace(g, "q-a", layer,
      pad_query ? ggml_cont(ctx, v41_prefill_suffix(ctx, q_lora, g.S)) : q_lora);
  q_lora = ggml_mul(ctx, ggml_rms_norm(ctx, q_lora, c.eps), wqan);
  // The rotated query of rows [t0, t0 + n) (all rows: the whole chunk).
  auto make_query = [&](int t0, int n) {
    ggml_tensor *rows = n == g.S ? q_lora
        : ggml_view_2d(ctx, q_lora, q_lora->ne[0], n, q_lora->nb[1], (size_t)t0 * q_lora->nb[1]);
    ggml_tensor *pos = n == g.S ? g.positions
        : ggml_view_1d(ctx, g.positions, n, (size_t)t0 * ggml_element_size(g.positions));
    ggml_tensor *qq = ggml_reshape_3d(ctx, v41_matmul(ctx, wqb, rows), qh, g.H, n);
    return v41_rope_tail(ctx, qq, g.qk_nope, g.qk_rope, pos, n_ctx_orig, theta, freq_scale, ext_factor,
                         attn_factor);
  };
  ggml_tensor *q = nullptr;
  if (!split_attn) {
    ggml_tensor *q_projected = v41_matmul(ctx, wqb, q_lora);
    if (pad_query) {
      q_lora = v41_prefill_suffix(ctx, q_lora, g.S);
      q_projected = v41_prefill_suffix(ctx, q_projected, g.S);
    }
    v41_mark_trace(g, "q-lora", layer, q_lora);
    q = ggml_reshape_3d(ctx, q_projected, qh, g.H, g.S);
    if (trace_query) v41_mark_trace(g, "query-unrotated", layer, q);
    q = v41_rope_tail(ctx, q, g.qk_nope, g.qk_rope, g.positions,
                      n_ctx_orig, theta, freq_scale, ext_factor, attn_factor);
    v41_mark_trace(g, "query", layer, q);
  }

  ggml_tensor *kv_projected = nullptr;
  if (closure_prefix > 0) {
    auto *padded = ggml_pad_ext(ctx, cur, 0, 0, closure_prefix, 0, 0, 0, 0, 0);
    kv_projected = v41_prefill_suffix(ctx, v41_matmul(ctx, wkv, padded), g.S);
  } else {
    kv_projected = v41_matmul(ctx, wkv, cur);
  }
  if (trace_query) v41_mark_trace(g, "kv-projected", layer, ggml_cont(ctx, kv_projected));
  ggml_tensor *raw = ggml_reshape_3d(ctx, kv_projected, qh, 1, g.S);
  raw = ggml_mul(ctx, ggml_rms_norm(ctx, raw, c.eps), wkvn);
  raw = v41_rope_tail(ctx, raw, g.qk_nope, g.qk_rope, g.positions,
                      n_ctx_orig, theta, freq_scale, ext_factor,
                      attn_factor);
  raw = zeromoe::dsv41::kv_apply(ctx, g.sched, g.cuda, raw, g.engine->dsv41_kv_window_format);
  if (!raw) return nullptr;
  v41_mark_trace(g, "raw-kv", layer, raw);

  FullGraph::Dsv41LayerTensors lt;
  lt.layer = layer;
  lt.ratio = ratio;
  lt.kv_source = kv_source;
  lt.index_source = index_source;
  lt.pos_base = g.pos_base;
  lt.raw_kv = raw;

  ggml_tensor *compressed = nullptr;
  int ncompressed = 0;
  const bool reference_ratio1 = ratio == 1 &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_RATIO1");
  const bool reference_comp = (ratio == 2 || reference_ratio1) &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_PREFILL_COMP_LAYOUT");
  const bool reference_indexer = reference_comp &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_PREFILL_INDEXER");
  if (ratio != 0 && kv_source == layer) {
    ggml_tensor *wk = v41_weight(g, ctx, p + "attn_compressor_kv.weight");
    ggml_tensor *wn = v41_weight(g, ctx, p + "attn_compressor_norm.weight");
    if (!wk || !wn)
      return nullptr;
    lt.comp_kv = v41_matmul(ctx, wk, cur);
    if (ratio == 1) {
      lt.comp_score = nullptr;
      compressed = v41_compress_latent(ctx, lt.comp_kv, nullptr, wn, g.S,
                                       ratio, qh, c.eps);
    } else {
      ggml_tensor *wg = v41_weight(
          g, ctx, p + "attn_compressor_gate.weight");
      if (!wg)
        return nullptr;
      lt.comp_score = v41_matmul(ctx, wg, cur);
      compressed = v41_compress_latent(ctx, lt.comp_kv, lt.comp_score, wn,
                                       g.S, ratio, qh, c.eps);
    }
    if (!compressed)
      return nullptr;
    const int blocks = g.S / ratio;
    ggml_tensor *block_pos = v41_shared_input(
        g, ctx, "block_pos:" + std::to_string(blocks) + ":" + std::to_string(ratio), GGML_TYPE_I32,
        {blocks}, "dsv41_graph_block_positions", [&](void *d) {
          auto *block_data = static_cast<int32_t *>(d);
          for (int b = 0; b < blocks; ++b) block_data[b] = g.pos_base + b * ratio;
        });
    if (!block_pos)
      return nullptr;
    compressed = v41_rope_tail(ctx,
                               ggml_reshape_3d(ctx, compressed, qh, 1, blocks),
                               g.qk_nope, g.qk_rope, block_pos,
                               n_ctx_orig, theta, freq_scale, ext_factor,
                               attn_factor);
    compressed = zeromoe::dsv41::kv_apply(ctx, g.sched, g.cuda, compressed, g.engine->dsv41_kv_compressed_format);
    if (!compressed) return nullptr;
    lt.keys = compressed;  // this chunk's blocks only

    // The indexer consumes the pooled latent before compressed RoPE, and its
    // source weights are attached to the KV owner in the V4.1 GGUF.
    ggml_tensor *w_ik = v41_weight(g, ctx, p + "indexer.attn_k.weight");
    ggml_tensor *w_ikn = v41_weight(g, ctx, p + "indexer.k_norm.weight");
    if (!w_ik || !w_ikn)
      return nullptr;
    ggml_tensor *unrotated = v41_compress_latent(
        ctx, lt.comp_kv, lt.comp_score, wn, g.S, ratio, qh, c.eps);
    if (!unrotated)
      return nullptr;
    const bool index_trace = dsv41_trace::selected_layer() == layer &&
        std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_INDEX_STATE");
    if (index_trace || (layer == 2 && std::getenv("ZEROMOE_DSV41_TRACE_COMP_DETAIL"))) {
      v41_mark_trace(g, "comp-latent", layer, ggml_cont(ctx, unrotated));
      if (!index_trace) v41_mark_trace(g, "comp-keys", layer, ggml_cont(ctx, compressed));
    }
    auto *index_input = unrotated;
    if (reference_indexer) {
      // llama.cpp projects [latent, 1, blocks], not [latent, blocks].
      // Flattening selects a different BF16 matmul and changes index-key values.
      index_input = ggml_reshape_3d(ctx, index_input, qh, 1, blocks);
    }
    ggml_tensor *ik = v41_matmul(ctx, w_ik, index_input);
    if (index_trace) v41_mark_trace(g, "comp-index-projection", layer, ik);
    ik = ggml_mul(ctx, ggml_rms_norm(ctx, ik, c.eps), w_ikn);
    if (index_trace) v41_mark_trace(g, "comp-index-normalized", layer, ik);
    const int idim = c.dsv4_indexer_key_length;
    if (idim < g.qk_rope)
      return nullptr;
    ik = v41_rope_tail(ctx, ggml_reshape_3d(ctx, ik, idim, 1, blocks),
                       idim - g.qk_rope, g.qk_rope, block_pos,
                       n_ctx_orig, theta, freq_scale, ext_factor,
                       attn_factor);
    ik = zeromoe::dsv41::kv_apply(ctx, g.sched, g.cuda, ik, g.engine->dsv41_kv_index_format);
    if (!ik) return nullptr;
    if (index_trace) v41_mark_trace(g, "comp-index-keys", layer, ik);
    lt.indexer_keys = ik;  // this chunk's rows only: the run writes them to the host state at pos_base / ratio
    ncompressed = blocks;
    if (g.pos_base > 0) {  // the earlier chunks' blocks come first (pos_base is a multiple of every ratio)
      ggml_tensor *pk = nullptr, *pi = nullptr;
      if (!v41_prev_compressed_keys(g, ctx, layer, g.pos_base / ratio, pk, pi)) return nullptr;
      compressed = ggml_concat(ctx, pk, compressed, 2);
      ik = ggml_concat(ctx, pi, ik, 2);
      ncompressed += g.pos_base / ratio;
    }
    kv_keys[layer] = compressed;
    index_keys[layer] = ik;
  } else if (ratio != 0) {
    auto it = kv_keys.find(kv_source);
    auto index_it = index_keys.find(kv_source);
    if ((it == kv_keys.end() || index_it == index_keys.end()) && ratio == 1 &&
        kv_source == g.engine->dsv41_mirror_kv_source) {
      if (!v41_mirror_prefill_keys(g, ctx, kv_source, kv_keys, index_keys)) return nullptr;
      it = kv_keys.find(kv_source);
      index_it = index_keys.find(kv_source);
    }
    if (it == kv_keys.end() || index_it == index_keys.end())
      return nullptr;
    compressed = it->second;
    ncompressed = static_cast<int>(compressed->ne[2]);
  }

  const int window = g.sliding_window > 0 ? g.sliding_window : g.S;
  // Chunked prefill: the earlier chunks' raw rows that this chunk's queries still see (the last window - 1 positions,
  // from the host window ring engine.KVc) precede this chunk's own.
  const int64_t closure_floor = g.dsv41_closure_prompt_end > 0 ? g.dsv41_closure_raw_floor : 0;
  const int nprev_raw = g.pos_base > 0
      ? static_cast<int>(std::min<int64_t>(window - 1, std::max<int64_t>(0, g.pos_base - closure_floor)))
      : 0;
  ggml_tensor *sequence = raw;
  if (nprev_raw > 0) {
    float *prev = nullptr;
    ggml_tensor *host = v41_host_f32(g, ctx, {qh, 1, nprev_raw}, "dsv41_prev_raw_kv", &prev);
    if (!host) return nullptr;
    const float *ring = g.engine->KVc[(size_t)layer];
    for (int j = 0; j < nprev_raw; ++j)
      std::memcpy(prev + (size_t)j * qh, ring + (size_t)((g.pos_base - nprev_raw + j) % window) * qh,
                  (size_t)qh * sizeof(float));
    ggml_tensor *dev = ggml_cont(ctx, host);
    ggml_backend_sched_set_tensor_backend(g.sched, dev, g.cuda);
    v41_mark_trace(g, "prev-raw-kv", layer, dev);
    sequence = ggml_concat(ctx, dev, raw, 2);
  }
  const int raw_start = g.pos_base - nprev_raw;
  const int64_t raw_floor = std::max(closure_floor,
      reference_ratio1 && reference_comp && layer > kv_source ? g.dsv41_reference_raw_floor : 0);
  const bool reference_raw = ratio == 0 && window <= 256 &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_PREFILL_RAW_SWA");
  const int raw_prefix = reference_raw || reference_comp ? raw_start :
      g.dsv41_closure_prompt_end > 0
          ? dsv41_skip_raw_prefix(raw_start, chunk_pos, window) : 0;
  // Match the reference's absolute SWA columns without retaining masked historical KV.
  if (raw_prefix > 0)
    sequence = ggml_pad_ext(ctx, sequence, 0, 0, 0, 0, raw_prefix, 0, 0, 0);
  const int raw_end = raw_prefix + nprev_raw + g.S;
  const int nraw = reference_comp ? GGML_PAD(raw_end, 256) : raw_end;
  if (nraw > raw_end)
    sequence = ggml_pad_ext(ctx, sequence, 0, 0, 0, 0, 0, nraw - raw_end, 0, 0);
  if (compressed)
    sequence = ggml_concat(
        ctx, sequence,
        ggml_reshape_3d(ctx, compressed, qh, 1, ncompressed), 2);
  const int key_count = nraw + ncompressed;
  const int padded = ((key_count + 255) / 256) * 256;
  if (padded > key_count) {
    ggml_tensor *pad = v41_shared_input(
        g, ctx, "pad:" + std::to_string(qh) + ":" + std::to_string(padded - key_count), GGML_TYPE_F32,
        {qh, 1, padded - key_count}, "dsv41_graph_attention_padding", [&](void *d) {
          std::fill(static_cast<float *>(d), static_cast<float *>(d) + (size_t)qh * (padded - key_count), 0.0f);
        });
    if (!pad)
      return nullptr;
    sequence = ggml_concat(ctx, sequence, pad, 2);
  }
  ggml_tensor *real = ggml_reshape_4d(ctx, sequence, qh, 1, padded, 1);
  // Positions are absolute: query qpos is prompt position pos_base + qpos, raw key kpos is position
  // pos_base - nprev_raw + kpos, compressed key i is block i of the prompt.
  V41MaskOp mask_params;
  mask_params.rows = g.S;
  mask_params.cols = padded;
  mask_params.pos_base = g.pos_base;
  mask_params.raw_prefix = raw_prefix;
  mask_params.raw_start = raw_start;
  mask_params.raw_end = raw_end;
  mask_params.nraw = nraw;
  mask_params.key_count = key_count;
  mask_params.window = window;
  mask_params.ratio = ratio;
  mask_params.raw_floor = raw_floor;
  // Attention in sub-chunks builds each sub-chunk's mask rows where it uses them (transient, from the same parameters);
  // a shared full [keys, rows] mask would stay allocated across layers: 600 MB each at 8,192 rows and a later position.
  ggml_tensor *mask = split_attn ? nullptr : v41_device_mask(
      g, ctx, "mask:" + std::to_string(padded) + ":" + std::to_string(g.S) + ":" + std::to_string(window) + ":" +
                  std::to_string(ratio) + ":" + std::to_string(key_count) + ":" + std::to_string(raw_prefix) +
                  ":" + std::to_string(raw_floor) + ":" + std::to_string(raw_end) + ":" + std::to_string(nraw),
      mask_params, "dsv41_graph_attention_mask");
  if (!mask && !split_attn)
    return nullptr;
  ggml_tensor *sparse_compressed_mask = nullptr;  // sub-chunked attention slices it per sub-chunk
  // Above top-k, select compressed blocks on the GPU, sharing the owner's
  // selection with later layers exactly as the native V4.1 source map does.
  if (ncompressed > c.dsv4_indexer_top_k) {
    ggml_tensor *compressed_mask = nullptr;
    if (index_source == layer) {
      const int score_rows = reference_indexer ? padded - nraw : ncompressed;
      const int idim = c.dsv4_indexer_key_length;
      const int ih = c.dsv4_indexer_head_count;
      auto *wq = v41_weight(g, ctx, p + "indexer.attn_q_b.weight");
      auto *ww = v41_weight(g, ctx, p + "indexer.proj.weight");
      auto ik = index_keys.find(kv_source);
      if (!wq || !ww || ik == index_keys.end()) return nullptr;
      auto *iq = ggml_reshape_3d(ctx, v41_matmul(ctx, wq, q_lora),
                                  idim, ih, g.S);
      iq = v41_rope_tail(ctx, iq, idim - g.qk_rope, g.qk_rope,
                         g.positions, n_ctx_orig, theta, freq_scale,
                         ext_factor, attn_factor);
      if (g.engine->dsv41_kv_index_format == (int)zeromoe::dsv41::KvFormat::MxFp4) {  // trained on the queries too
        iq = zeromoe::dsv41::kv_apply(ctx, g.sched, g.cuda, iq, g.engine->dsv41_kv_index_format);
        if (!iq) return nullptr;
      }
      auto *iw = ggml_scale(ctx, v41_matmul(ctx, ww, cur),
                           1.0f / std::sqrt(float(idim * ih)));
      auto *k = ik->second;
      ggml_tensor *k_keys = k;  // [idim, 1, ncompressed], the layout the fused indexer takes
      if (reference_indexer) {
        if (score_rows > ncompressed)
          k = ggml_pad_ext(ctx, k, 0, 0, 0, 0, 0, score_rows - ncompressed, 0, 0);
        k = ggml_cast(ctx, k, GGML_TYPE_F16);
      } else {
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
      }
      V41MaskOp causal_params;
      causal_params.causal = true;
      causal_params.rows = g.S;
      causal_params.cols = score_rows;
      causal_params.pos_base = g.pos_base;
      causal_params.nraw = ncompressed;  // the kernel's block count
      causal_params.ratio = ratio;
      const int topk = c.dsv4_indexer_top_k;
      // The score tensor is [ncompressed, heads, tokens]: quadratic in the
      // prompt. Build it per chunk of query tokens so long prompts fit; each
      // token's scores, top-k and mask row are computed exactly as before.
      // The fused indexer takes the keys unpermuted, [idim, 1, ncompressed] f32, on CUDA; the CPU fallback is too
      // slow for a prompt, so use it only where the CUDA op takes this shape.
      const bool fused_indexer = !reference_indexer && !g.decode_mode && idim == 128 &&
          (ih == 64 || ih == 32 || ih == 16 || ih == 4) && k_keys->type == GGML_TYPE_F32 &&
          k_keys->ne[0] == idim && k_keys->ne[1] == 1 && k_keys->ne[2] == ncompressed && k_keys->ne[3] == 1 &&
          k_keys->nb[1] % 16 == 0 && k_keys->nb[2] % 16 == 0 && k_keys->nb[3] % 16 == 0 &&
          iq->nb[1] % 16 == 0 && iq->nb[2] % 16 == 0;
      const int chunk = reference_indexer ? g.S : 256;
      // f16 keys select the CUDA op's tensor-core kernel, as llama.cpp's f16 compressed cache does; f32 keys ran its
      // scalar kernel (1.38 s of the 3090's time on a 16K prompt). One cast per layer, shared by every query chunk.
      ggml_tensor *fused_keys = fused_indexer ? ggml_cast(ctx, k_keys, GGML_TYPE_F16) : nullptr;
      std::vector<ggml_tensor *> mask_parts;
      for (int t0 = 0; t0 < g.S; t0 += chunk) {
        const int n = std::min(chunk, g.S - t0);
        auto *iqc = ggml_view_3d(ctx, iq, idim, ih, n, iq->nb[1], iq->nb[2], (size_t)t0 * iq->nb[2]);
        auto *iwc = ggml_view_2d(ctx, iw, iw->ne[0], n, iw->nb[1], (size_t)t0 * iw->nb[1]);
        // The causal rows of this query chunk, generated here: the full [score_rows, S] mask would stay allocated for
        // every chunk of the owner layer (512 MB at 16,384 keys and 8,192 rows).
        V41MaskOp chunk_params = causal_params;
        chunk_params.rows = n;
        chunk_params.pos_base = g.pos_base + t0;
        auto *causal_c = v41_device_mask_rows(g, ctx, chunk_params, "dsv41_indexer_causal_rows");
        if (!causal_c) return nullptr;
        ggml_tensor *score = nullptr;
        if (reference_indexer || fused_indexer) {
          // Fused sum_h relu(q_h . k) * w_h + mask (the CPU op's definition). The unfused form below wrote the
          // [ncompressed, heads, tokens] f32 scores, copied them to a permuted layout and reduced them: 2.5 s of the
          // 3090's 13.3 s kernel time on a 16K prompt.
          score = ggml_lightning_indexer(ctx, iqc, reference_indexer ? k : fused_keys, iwc,
                                         ggml_cast(ctx, causal_c, GGML_TYPE_F16));
        } else {
          score = v41_matmul(ctx, k, ggml_permute(ctx, iqc, 0, 2, 1, 3));
          score = ggml_cont(ctx, ggml_permute(ctx, score, 2, 1, 0, 3));
          score = ggml_sum_rows(ctx, ggml_mul(ctx, ggml_relu(ctx, score), iwc));
          score = ggml_cont_2d(ctx, ggml_permute(ctx, score, 2, 1, 0, 3), ncompressed, n);
          score = ggml_add(ctx, score, causal_c);
        }
        auto *ids = ggml_cont(ctx, ggml_top_k(ctx, score, topk));
        auto *all = ggml_fill(ctx, v41_shape(g, ctx, 1, score_rows, n), -INFINITY);
        auto *zeros = ggml_fill(ctx, v41_shape(g, ctx, 1, topk, n), 0.0f);
        auto *mc = ggml_reshape_2d(ctx, ggml_set_rows(ctx, all, zeros, ids), score_rows, n);
        mc = ggml_add(ctx, mc, causal_c);
        if (score_rows != ncompressed)
          mc = ggml_cont(ctx, ggml_view_2d(ctx, mc, ncompressed, n, mc->nb[1], 0));
        mask_parts.push_back(mc);
      }
      // Join the chunk masks pairwise: appending each chunk to the running mask copied the whole prefix every time
      // (32 chunks at 8,192 rows: 16x the mask's bytes on average, 0.22 s of a 16K prompt); a balanced join copies
      // each row log2(chunks) times. The row order, and so the mask, is unchanged.
      // Prefill: one F16 mask (0/-inf, exact) filled chunk by chunk. Later layers share it, so it stays live across
      // layers: [S, S] for a ratio-1 source, 1 GiB at 16K rows as F32.
      if (!g.decode_mode && g.dsv41_row_index && mask_parts.size() > 1) {
        compressed_mask = v41_join_rows_into(g, ctx, mask_parts, GGML_TYPE_F16);
        if (!compressed_mask) return nullptr;
        mask_parts.clear();
      }
      while (mask_parts.size() > 1) {
        std::vector<ggml_tensor *> joined;
        for (size_t i = 0; i < mask_parts.size(); i += 2)
          joined.push_back(i + 1 < mask_parts.size() ? ggml_concat(ctx, mask_parts[i], mask_parts[i + 1], 1)
                                                     : mask_parts[i]);
        mask_parts.swap(joined);
      }
      if (!mask_parts.empty()) compressed_mask = mask_parts[0];
      index_masks[layer] = compressed_mask;
    } else {
      auto it = index_masks.find(index_source);
      if (it == index_masks.end()) return nullptr;
      compressed_mask = it->second;
      if (compressed_mask->ne[1] < g.S) return nullptr;
      if (compressed_mask->ne[1] > g.S)
        compressed_mask = v41_prefill_suffix(ctx, compressed_mask, g.S);
    }
    sparse_compressed_mask = compressed_mask;
    if (!split_attn) {
      auto *raw_mask = ggml_cont(ctx, ggml_view_2d(ctx, mask, nraw, g.S,
                                                  mask->nb[1], 0));
      auto *combined = ggml_concat(ctx, raw_mask, compressed_mask->type == GGML_TYPE_F32
                                                      ? compressed_mask : ggml_cast(ctx, compressed_mask, GGML_TYPE_F32), 0);
      if (padded > key_count) {
        auto *padding = ggml_fill(ctx, v41_shape(g, ctx, padded - key_count, g.S), -INFINITY);
        combined = ggml_concat(ctx, combined, padding, 0);
      }
      mask = combined;
    }
  }
  ggml_tensor *context = nullptr;
  if (std::getenv("ZEROMOE_DSV41_REFERENCE_SHORT_ATTN") &&
      ratio != 0 && g.S <= 32 && g.pos_base == 0 &&
      ncompressed <= std::min(c.dsv4_indexer_top_k, 256)) {
    auto *raw_pad = v41_shared_input(
        g, ctx, "ref-raw-pad:" + std::to_string(qh) + ":" + std::to_string(256 - g.S),
        GGML_TYPE_F32, {qh, 1, 256 - g.S}, "dsv41_ref_raw_pad",
        [&](void *d) { std::fill_n(static_cast<float *>(d), (size_t)qh * (256 - g.S), 0.0f); });
    auto *comp_pad = v41_shared_input(
        g, ctx, "ref-comp-pad:" + std::to_string(qh) + ":" + std::to_string(256 - ncompressed),
        GGML_TYPE_F32, {qh, 1, 256 - ncompressed}, "dsv41_ref_comp_pad",
        [&](void *d) { std::fill_n(static_cast<float *>(d), (size_t)qh * (256 - ncompressed), 0.0f); });
    auto *ref_mask = v41_shared_input(
        g, ctx, "ref-mask:" + std::to_string(g.S) + ":" + std::to_string(ratio),
        GGML_TYPE_F32, {512, 1, 1, g.S}, "dsv41_ref_attn_mask",
        [&](void *d) {
          auto *m = static_cast<float *>(d);
          for (int t = 0; t < g.S; ++t)
            for (int k = 0; k < 512; ++k)
              m[(size_t)t * 512 + k] =
                  (k < 256 ? k <= t && k >= std::max(0, t - window + 1)
                           : k - 256 < (t + 1) / ratio)
                      ? 0.0f : -INFINITY;
        });
    if (!raw_pad || !comp_pad || !ref_mask) return nullptr;
    auto *all = ggml_concat(ctx, ggml_concat(ctx, raw, raw_pad, 2),
                            ggml_concat(ctx, compressed, comp_pad, 2), 2);
    auto *k = ggml_repeat_4d(ctx, ggml_cast(ctx, all, GGML_TYPE_F16),
                             qh, 1, 512, g.S);
    auto *q_stream = ggml_view_4d(ctx, q, qh, g.H, 1, g.S,
                                  q->nb[1], q->nb[2], q->nb[2], 0);
    auto *q_attn = ggml_permute(ctx, q_stream, 0, 2, 1, 3);
    auto *k_attn = ggml_permute(ctx, k, 0, 2, 1, 3);
    auto *attn = ggml_flash_attn_ext(ctx, q_attn, k_attn, k_attn,
                                     ggml_cast(ctx, ref_mask, GGML_TYPE_F16),
                                     1.0f / std::sqrt(float(qh)), 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(attn, sinks);
    ggml_prec_set_acc(attn, GGML_PREC_F32);
    context = ggml_reshape_3d(ctx, ggml_cont(ctx, attn), qh, g.H, g.S);
  } else {
    auto *k_attn = ggml_permute(ctx, real, 0, 2, 1, 3);
    auto *v_attn = k_attn;
    if (k_attn->type == GGML_TYPE_F32) k_attn = ggml_cast(ctx, k_attn, GGML_TYPE_F16);
    if (v_attn->type == GGML_TYPE_F32) v_attn = ggml_cast(ctx, v_attn, GGML_TYPE_F16);
    if (dsv41_trace::selected_layer() == layer && dsv41_trace::enabled(layer, g.pos_base)) {
      const bool trace_window = std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_WINDOW");
      if (trace_window)
        v41_mark_trace(g, "attn-prefill-keys", layer, ggml_cast(ctx, k_attn, GGML_TYPE_F32));
      if (trace_window || std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_MASK"))
        v41_mark_trace(g, "attn-prefill-mask", layer, mask);
    }
    // As llama.cpp's default sparse path: with top-k selection each query sees at most the window plus top-k keys, so
    // CUDA FA gathers only those columns instead of scanning every compressed row (same keys and mask, different
    // key order). A raw-only layer sees at most the window.
    auto attend = [&](ggml_tensor *query, ggml_tensor *mask_rows) {
      auto *q_attn = ggml_permute(ctx, ggml_reshape_4d(ctx, query, qh, g.H, query->ne[2], 1), 0, 2, 1, 3);
      auto *attn = ggml_flash_attn_ext(ctx, q_attn, k_attn, v_attn, ggml_cast(ctx, mask_rows, GGML_TYPE_F16),
                                      1.0f / std::sqrt(float(qh)), 0.0f, 0.0f);
      ggml_flash_attn_ext_add_sinks(attn, sinks);
      if (ncompressed > c.dsv4_indexer_top_k)
        ggml_flash_attn_ext_set_n_kv_max(attn, std::min(nraw, window) + c.dsv4_indexer_top_k);
      else if (sub_mode && ncompressed == 0)
        ggml_flash_attn_ext_set_n_kv_max(attn, std::min(nraw, window));
      return ggml_cont(ctx, attn);
    };
    if (split_attn) {
      // Each sub-chunk's attention, inverse RoPE and output projection, queued in order so the allocator reuses one
      // sub-chunk's activations for the next.
      std::vector<ggml_tensor *> parts;
      for (int t0 = 0; t0 < g.S; t0 += attn_sub) {
        const int n = std::min(attn_sub, g.S - t0);
        auto rows_mask = [&](int width, int keys) {  // device mask rows [width, n] for query rows t0..t0+n
          V41MaskOp rp = mask_params;
          rp.rows = n;
          rp.cols = width;
          rp.pos_base = g.pos_base + t0;
          rp.key_count = keys;
          return v41_device_mask_rows(g, ctx, rp, "dsv41_graph_attention_mask_rows");
        };
        ggml_tensor *mask_rows = nullptr;
        if (sparse_compressed_mask) {
          auto *raw_rows = rows_mask(nraw, nraw);
          if (!raw_rows) return nullptr;
          auto *selected = ggml_view_2d(ctx, sparse_compressed_mask, sparse_compressed_mask->ne[0], n,
                                        sparse_compressed_mask->nb[1], (size_t)t0 * sparse_compressed_mask->nb[1]);
          if (selected->type != GGML_TYPE_F32) selected = ggml_cast(ctx, selected, GGML_TYPE_F32);
          mask_rows = ggml_concat(ctx, raw_rows, selected, 0);
          if (padded > key_count) {
            auto *padding = ggml_fill(ctx, v41_shape(g, ctx, padded - key_count, n), -INFINITY);
            mask_rows = ggml_concat(ctx, mask_rows, padding, 0);
          }
        } else {
          mask_rows = rows_mask(padded, key_count);
        }
        if (!mask_rows) return nullptr;
        ggml_tensor *pos = ggml_view_1d(ctx, g.positions, n, (size_t)t0 * ggml_element_size(g.positions));
        ggml_tensor *part = v41_rope_tail(ctx, attend(make_query(t0, n), mask_rows), g.qk_nope, g.qk_rope, pos,
                                          n_ctx_orig, theta, freq_scale, ext_factor, attn_factor, true);
        part = v41_attn_output(g, ctx, c, woa, wob, qh, part, n);
        if (!part) return nullptr;
        ggml_build_forward_expand(g.graph, part);
        parts.push_back(part);
      }
      ggml_tensor *joined = v41_join_parts(g, ctx, parts, 1);
      if (!joined) return nullptr;
      lt.raw_kv = raw;
      g.dsv41_layers.push_back(std::move(lt));
      return joined;
    }
    context = attend(q, mask);
  }
  if (trace_query) v41_mark_trace(g, "attn-context-pre-rope", layer, context);
  context = v41_rope_tail(ctx, context, g.qk_nope, g.qk_rope, g.positions,
                          n_ctx_orig, theta, freq_scale, ext_factor,
                          attn_factor, true);
  v41_mark_trace(g, "attn-ctx", layer, context);

  const bool pad_output = closure_prefix > 0;
  if (pad_output)
    context = ggml_pad_ext(ctx, context, 0, 0, 0, 0, closure_prefix, 0, 0, 0);
  auto *output = v41_attn_output(g, ctx, c, woa, wob, qh, context, g.S + (pad_output ? closure_prefix : 0));
  if (!output) return nullptr;
  lt.raw_kv = raw;
  g.dsv41_layers.push_back(std::move(lt));
  return pad_output ? v41_prefill_suffix(ctx, output, g.S) : output;
}

// Bind the native cache pools directly to routed GGML matmuls. Only route
// tables and activations belong to the graph. CPU nodes resolve real cache
// misses; all gate/up/SwiGLU/down/weighting/sums execute on the owning GPU.
struct V41CachePool {
  int device = -1;
  ggml_backend_t backend = nullptr;
  ggml_backend_buffer_t marker = nullptr;
  uint8_t *base = nullptr;
  size_t stride = 0;
  int slots = 0;
  bool shared_dynamic = false;
  int pool_id = -1;
};

static bool v41_cache_pool_slot(const V41CachePool &pool, const uint8_t *ptr,
                                int &physical) {
  if (!pool.base || !ptr || pool.stride == 0 || pool.slots <= 0 ||
      pool.stride > SIZE_MAX / (size_t)pool.slots)
    return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(pool.base);
  const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
  if (address < base) return false;
  const size_t offset = (size_t)(address - base);
  const size_t span = pool.stride * (size_t)pool.slots;
  if (offset >= span || offset % pool.stride) return false;
  const size_t slot = offset / pool.stride;
  if (slot >= (size_t)pool.slots || slot > (size_t)std::numeric_limits<int>::max())
    return false;
  physical = (int)slot;
  return true;
}

static bool v41_cache_pool_matches_location(const V41CachePool &pool,
                                            const ExpertLocation &loc,
                                            int layer, const GpuTopology &topo) {
  if (loc.gpu_id != pool.device) return false;
  if (topo.expert_size_class_layout) {
    const int required_pool = topo.expert_pool_for_layer(layer);
    if (required_pool < 0 || pool.pool_id != required_pool ||
        loc.pool_id != required_pool) return false;
  } else if (topo.expert_compact_layout &&
      (pool.shared_dynamic ? loc.pool_layer != -1 : loc.pool_layer != layer)) {
    return false;
  }
  int physical = -1;
  return v41_cache_pool_slot(pool, loc.device_ptr, physical);
}

struct V41CacheHold {
  GpuTopology *topo;
  int layer, expert;
  const uint8_t *ptr;
};
// Mapped pinned buffers of one size are reused across prefill graphs: each 8K chunk's graph allocated ~40 of them
// (cudaHostAlloc 2.7 ms each) and freed them with the previous graph. Exact-size reuse; small buffers only.
struct V41PinnedPool {
  std::mutex mu;
  std::multimap<size_t, void *> free_list;
  size_t free_bytes = 0;
  static constexpr size_t kMaxFreeBytes = (size_t)256 << 20;
  // Payload sizes differ by a few KB between layers and chunks: allocate in 512 KiB steps so they share buffers.
  static size_t rounded(size_t bytes) { return (bytes + ((size_t)512 << 10) - 1) & ~(((size_t)512 << 10) - 1); }
  void *get(size_t bytes) {
    bytes = rounded(bytes);
    {
      std::lock_guard<std::mutex> lock(mu);
      if (auto it = free_list.find(bytes); it != free_list.end()) {
        void *p = it->second;
        free_list.erase(it);
        free_bytes -= bytes;
        return p;
      }
    }
    void *p = nullptr;
    return cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess ? p : nullptr;
  }
  void put(void *p, size_t bytes) {
    if (!p) return;
    bytes = rounded(bytes);
    {
      std::lock_guard<std::mutex> lock(mu);
      if (free_bytes + bytes <= kMaxFreeBytes) {
        free_list.emplace(bytes, p);
        free_bytes += bytes;
        return;
      }
    }
    cudaFreeHost(p);
  }
};
V41PinnedPool &v41_pinned_pool() {
  static V41PinnedPool pool;
  return pool;
}

struct V41CacheMoeSite {
  FullGraph *g = nullptr;
  int layer = -1;
  int S = 0;
  int pos_base = 0;
  // The previous layer's site of the same graph (null for the graph's first
  // layer). Several decode graphs (S=1, layer ranges, multi-token verify)
  // share one site list, so it cannot be indexed by layer.
  V41CacheMoeSite *prev = nullptr;
  const int *tokens = nullptr;
  const int *decode_pos = nullptr;
  bool cpu_cold_graph = false;
  bool cpu_cold_prefill = false;
  // Prefill with a CPU lane: src[1] is the next layer's router top-12 on this layer's FFN input; the route node asks
  // the prefetch workers to read the predicted experts that are only on disk (deepseek_prefill_read_ahead).
  bool read_ahead = false;
  // Decode: the router (ffn_norm, gate, sqrt-softplus, bias, top-k, weight
  // normalization) runs as graph ops on the GPU. The node receives only the
  // top-k ids (src[0], I32) and weights (src[1], F32) and the payload carries
  // no copy of the normed input.
  bool gpu_routes = false;
  bool reference_skip_inactive = false;
  // Batched prefill: the layer's expert types take the patched MMQ MUL_MAT_ID path, which skips negative ids
  // (patches/ggml/0006), so a first-pass branch computes only the routes it owns instead of every top-k route.
  bool prefill_skip_masked = false;
  // Decode: the GPU router's ids (as floats) and weights arrive packed in one [2 * topk, S] tensor (src[0]), one
  // device-to-host copy per layer instead of two; an optional CPU-lane input is then src[1].
  bool routes_packed = false;
  // Decode: the other GPU's expert branch reaches the graph GPU through two
  // device-op markers instead of a scheduler input, so the graph GPU's split
  // (its own experts, the shared expert) does not wait for that GPU at its
  // start. send: other GPU's stream, D2H into xfer_host, record xfer_ev.
  // recv: graph GPU's stream, wait xfer_ev, H2D into the marker's output.
  struct Xfer {
    zeromoe::graph::CudaDeviceOpContext send, recv;
    cudaEvent_t ev = nullptr;
    // Prefill: the copy goes in row slices, one event each, so the graph GPU reads slice i while the other GPU still
    // writes slice i + 1 (empty: one copy, `ev`).
    std::vector<cudaEvent_t> slice_ev;
    float *host = nullptr;
    std::shared_ptr<float> shared_host;  // set: the graph's shared prefill buffer, not freed per site
    size_t bytes = 0;
  };
  std::vector<std::unique_ptr<Xfer>> xfers;
  // Prefill payload delivery: the route node also writes the
  // payload into mapped pinned memory, and a device-op marker on each pool GPU copies it in with a kernel, so it does
  // not wait behind the next layer's prefetch on that GPU's copy engine (as the scheduler's input copy does).
  float *payload_host = nullptr;
  size_t payload_floats = 0;
  struct PayloadOp { zeromoe::graph::CudaDeviceOpContext op; V41CacheMoeSite *site = nullptr; ggml_tensor *marker = nullptr; };
  // Decode GPU merge (single-token decode): the CPU lane writes its sum into mapped pinned memory and sets
  // lane_flag_host[0]; a kernel in the GPU split waits for it and adds the sum, so no CPU split ends the layer.
  // lane_flag_host[1] is set by that kernel if it gave up waiting.
  float *lane_out_host = nullptr;
  unsigned *lane_flag_host = nullptr;
  size_t lane_out_elements = 0;
  struct MergeOp { zeromoe::graph::CudaDeviceOpContext op; V41CacheMoeSite *site = nullptr; };
  std::unique_ptr<MergeOp> merge_op;
  struct X3PeerCopy {
    zeromoe::graph::CudaDeviceOpContext op;
    ggml_tensor *src = nullptr;
    ggml_tensor *dst = nullptr;
    ggml_backend_t dst_backend = nullptr;
    cudaEvent_t ev = nullptr;
    cudaEvent_t done = nullptr;
    cudaStream_t copy_src = nullptr, copy_dst = nullptr;
    int src_dev = 0, dst_dev = 1;
    size_t bytes = 0;
    // Staged copy: the GPUs have no peer access, and the driver's host-staged peer copy moved 168 MB in ~38 ms
    // (8,192 rows). Row slices go device -> pinned host on one stream and host -> device on another, overlapping.
    float *host = nullptr;                 // the graph's shared pinned [D, S] buffer (see v41_x3_peer_copy)
    std::shared_ptr<float> host_owner;
    std::vector<cudaEvent_t> slice_ev;     // on src_dev: slice i is in host memory
    // The marker only records `ev`; the layer's route node queues the staged copy after the scheduler has read the
    // route node's inputs, whose small device-to-host copies would otherwise wait behind the slices on the copy engine.
    bool pending = false;
  };
  std::unique_ptr<X3PeerCopy> x3_copy;
  // Deferred prefetch batch: queued by a device marker after this layer's
  // FFN merge so its H2D copies fill the next layer's attention window instead
  // of finishing early and leaving the copy engines idle.
  struct PrefetchItem { int expert = -1; MoEExpertBlock *block = nullptr; size_t bytes = 0; };
  struct PrefetchGateOp {
    zeromoe::graph::CudaDeviceOpContext op;
    V41CacheMoeSite *site = nullptr;
    cudaEvent_t ev = nullptr;
  };
  std::unique_ptr<PrefetchGateOp> prefetch_gate;
  std::vector<PrefetchItem> gated_prefetch;
  int gated_next_layer = -1;
  RAMSafetyManager *gated_ram = nullptr;
  bool gated_prefer_bounce = false;
  std::vector<double> gated_pool_weight;
  std::vector<uint64_t> gated_pool_count;
  std::vector<std::pair<int, cudaStream_t>> prefetch_copy_streams;
  // One completion event per pool's device for the current layer's demand
  // uploads, recorded on the copy stream before next-layer prefetch copies
  // are queued. Waiting on this single event guarantees compute starts as
  // soon as its own experts have landed, while prefetch H2Ds continue.
  std::vector<cudaEvent_t> demand_done;
  ggml_tensor *payload_node = nullptr;
  std::vector<std::unique_ptr<PayloadOp>> payload_ops;
  std::vector<V41CachePool> pools;
  std::vector<V41CacheHold> holds;
  std::future<void> cpu_job;
  std::vector<int> cpu_experts;
  std::vector<float> cpu_route_weights;
  // Per-layer aging CPU-miss reuse counters (indexed by expert id) for the
  // decode admission experiment; retained for the life of the decode graph.
  std::vector<uint16_t> cpu_reuse_count;
  std::vector<int> cpu_reuse_last_pos;
  std::vector<float> cpu_input;
  std::vector<float> cpu_output;
  float *cpu_output_data = nullptr;
  size_t cpu_output_elements = 0;
  double cpu_job_ms = 0.0;
  double cpu_read_ms = 0.0;  // SSD reads at the start of the lane job (part of cpu_job_ms)
  size_t cpu_read_experts = 0;
  size_t cpu_ggml_grouped_experts = 0;
  size_t cpu_quant_grouped_experts = 0;
  size_t cpu_scalar_experts = 0;
  // Prefill expert rounds (deepseek_prefill_expert_rounds): experts that got no VRAM slot in the route node are
  // uploaded and computed in further GPU rounds on the graph GPU instead of on the CPU lane. deferred is in upload
  // order (most routed first); deferred_pins holds their DDR blocks, pinned until uploaded.
  int rounds = 0;          // extra rounds built into this layer's graph
  int round_capacity = 0;  // slots one round fills: this layer's unpinned slots on the graph GPU
  int prefill_stage_cap = 0;  // size-class route-node staging budget per layer
  int prefill_round_cap = 0;  // size-class graph-GPU batch budget per round
  // deepseek_prefill_helper_slots: staging on the second GPU (not cache slots). Each round also loads this many deferred
  // experts there and computes them; their routes are the second half of the round node's output.
  V41CachePool helper;
  // deepseek_prefill_graph_staging_slots: a pre-staged round. The route node copies the first overflow experts into
  // staging on the graph GPU (gstage) and the helper right after the layer's demand uploads, so the copies overlap the
  // first expert pass; a device-op marker makes each branch wait for its copies. The routes are payload columns
  // [graph ids, weights, helper ids, weights] from prestage_col (0: none). The DDR blocks stay pinned until the next
  // layer's route node (prestage_pins).
  V41CachePool gstage;
  int prestage_col = 0;
  bool prestage = false;
  cudaEvent_t gstage_ev = nullptr, hstage_ev = nullptr;
  std::vector<int> gstage_slot, hstage_slot;  // per expert, -1: not pre-staged
  std::vector<MoEExpertBlock *> prestage_pins;
  RAMSafetyManager *prestage_ram = nullptr;
  struct WaitOp { zeromoe::graph::CudaDeviceOpContext op; cudaEvent_t ev = nullptr; };
  std::unique_ptr<WaitOp> gstage_wait, hstage_wait;
  void release_prestage() {
    for (auto *b : prestage_pins) if (b && prestage_ram) prestage_ram->ram_unpin(*b);
    prestage_pins.clear();
  }
  std::vector<int> deferred;
  std::vector<MoEExpertBlock *> deferred_pins;
  size_t deferred_next = 0;
  RAMSafetyManager *deferred_ram = nullptr;
  struct RoundNode { V41CacheMoeSite *site = nullptr; int round = 0; };
  std::vector<std::unique_ptr<RoundNode>> round_nodes;
  void drop_deferred() {  // normally empty after the last round; unpins what an aborted request left
    for (size_t i = deferred_next; i < deferred_pins.size(); ++i)
      if (deferred_pins[i]) deferred_ram->ram_unpin(*deferred_pins[i]);
    deferred.clear();
    deferred_pins.clear();
    deferred_next = 0;
  }
  void release() {
    for (auto &h : holds) h.topo->release_hold(h.layer, h.expert, h.ptr, false);
    holds.clear();
  }
  ~V41CacheMoeSite() {
    drop_deferred();
    release();
    release_prestage();
    if (gstage_ev) cudaEventDestroy(gstage_ev);
    if (hstage_ev) cudaEventDestroy(hstage_ev);
    for (auto &x : xfers) {
      if (x->ev) cudaEventDestroy(x->ev);
      for (cudaEvent_t ev : x->slice_ev) if (ev) cudaEventDestroy(ev);
      if (x->host && !x->shared_host) cudaFreeHost(x->host);
    }
    if (x3_copy && x3_copy->ev) cudaEventDestroy(x3_copy->ev);
    if (x3_copy && x3_copy->done) cudaEventDestroy(x3_copy->done);
    if (x3_copy) for (cudaEvent_t ev : x3_copy->slice_ev) if (ev) cudaEventDestroy(ev);
    if (prefetch_gate && prefetch_gate->ev) cudaEventDestroy(prefetch_gate->ev);
    for (cudaEvent_t ev : demand_done) if (ev) cudaEventDestroy(ev);
    v41_pinned_pool().put(payload_host, payload_floats * sizeof(float));
    if (cpu_job.valid()) cpu_job.wait();  // the lane may still be finishing after it raised the merge flag
    if (lane_out_host) cudaFreeHost(lane_out_host);
    if (lane_flag_host) cudaFreeHost(lane_flag_host);
  }
};

void v41_lane_signal(unsigned *flag, unsigned value) {
  std::atomic_ref<unsigned>(*flag).store(value, std::memory_order_release);
}
// Adds one finished decode lane job to the DSV41-DECODE-LANE totals.
void v41_count_lane_job(const V41CacheMoeSite &site) {
  auto &st = g_v41_decode_lane_stats;
  ++st.cpu_jobs;
  st.cpu_experts += site.cpu_experts.size();
  st.worker_ms += site.cpu_job_ms;
  if (site.cpu_read_experts) {
    ++st.read_jobs;
    st.read_experts += site.cpu_read_experts;
    st.read_ms += site.cpu_read_ms;
    st.read_job_ms += site.cpu_job_ms;
  }
}
// Prefill and decode graphs own separate site lists: the decode graph is shut
// down and rebuilt around each prefill, and must not free the sites of a
// prefill graph that was prepared before it.
std::vector<std::unique_ptr<V41CacheMoeSite>> g_v41_cache_sites;
std::vector<std::unique_ptr<V41CacheMoeSite>> g_v41_decode_cache_sites;
std::vector<std::unique_ptr<V41CacheMoeSite>> &v41_sites_for(const FullGraph &g) {
  return g.decode_mode ? g_v41_decode_cache_sites : g_v41_cache_sites;
}

bool v41_x3_issue(V41CacheMoeSite::X3PeerCopy &x, bool capturing);

void v41_cache_routes_node(ggml_tensor *dst, const ggml_tensor *src,
                            int ith, int, void *ud) {
  if (ith) return;
  const auto start = std::chrono::steady_clock::now();
  auto *site_ptr = static_cast<V41CacheMoeSite *>(ud);
  auto &site = *site_ptr;
  auto &g = *site.g;
  auto &e = *g.engine;
  const auto &c = e.model_file.architecture_config;
  if (site.cpu_job.valid()) {
    site.cpu_job.get();
    if (site.lane_flag_host) {  // GPU merge: no merge node to count the job
      v41_count_lane_job(site);
    }
  }
  if (site.lane_flag_host) {
    if (std::atomic_ref<unsigned>(site.lane_flag_host[1]).load(std::memory_order_acquire))
      throw std::runtime_error("DeepSeek decode GPU merge timed out waiting for the CPU lane");
    v41_lane_signal(site.lane_flag_host, 0);  // stale after a failed pass; the GPU has consumed the last one
  }
  site.drop_deferred();
  site.release_prestage();
  RAMSafetyManager *ram = nullptr;
  LockFreePrefetcher *prefetch = nullptr;
  LayerScratch *scratch = nullptr;
  if (!deepseek_v41_graph_runtime(e, ram, prefetch, scratch) ||
      !ram->vram_cache ||
      (!ram->vram_cache->expert_compact_layout &&
       !ram->vram_cache->expert_slab_size))
    throw std::runtime_error("DeepSeek cache graph needs bound VRAM slot pools");
  // This node consumes the next layer's GPU HC output, which depends on
  // every preceding expert kernel. The prior layer's holds can now retire.
  if (site.prev) {
    site.prev->release();
    site.prev->release_prestage();  // its staged copies were consumed by kernels this node's inputs depend on
  }
  if (site.x3_copy && site.x3_copy->pending) {
    site.x3_copy->pending = false;
    if (!v41_x3_issue(*site.x3_copy, false))
      throw std::runtime_error("DeepSeek prefill FFN input copy to the helper GPU failed, layer " +
                               std::to_string(site.layer));
  }
  auto *topo = ram->vram_cache;
  topo->prefill_current_layer = site.layer;
  topo->prefill_evict_backed_first = !g.decode_mode;
  g_bounded_swap_stats.current.store(g.decode_mode ? 1 : 0, std::memory_order_relaxed);
  // Prefill H2D uploads should drive both PCIe links. Weight the choice by
  // each GPU's VRAM share, which tracks the link capacity of the mixed cards
  // used by the split-20 profile; decode keeps its existing round-robin or
  // preferred-device policy.
  std::vector<double> prefill_upload_weight(site.pools.size(), 1.0);
  std::vector<uint64_t> prefill_upload_count(site.pools.size(), 0);
  auto prefill_pool_device = [&](size_t b) { return site.pools[b].device; };
  if (!g.decode_mode && site.S > 1) {
    const bool two_pools = site.pools.size() == 2;
    for (size_t b = 0; b < site.pools.size(); ++b) {
      const int device = prefill_pool_device(b);
      double weight = 1.0;
      if (two_pools) {
        // The core/graph GPU is on the x16 link; the secondary vault GPU is
        // x8 on both two-host nodes. Balance DMA bytes by link width rather
        // than VRAM capacity so neither copy stream becomes the bottleneck.
        weight = (site.pools[b].backend == g.cuda) ? 2.0 : 1.0;
      } else if (device >= 0 && (size_t)device < topo->devices.size()) {
        const double gb = (double)topo->devices[(size_t)device].total_vram / 1.0e9;
        if (gb > 0.0) weight = gb;
      }
      prefill_upload_weight[b] = weight;
    }
  }
  auto pick_prefill_pool = [&]() -> int {
    int best = -1;
    double best_ratio = 0.0;
    for (size_t b = 0; b < site.pools.size(); ++b) {
      const double ratio =
          (double)(prefill_upload_count[b] + 1) / prefill_upload_weight[b];
      if (best < 0 || ratio < best_ratio) {
        best = (int)b;
        best_ratio = ratio;
      }
    }
    if (best >= 0) ++prefill_upload_count[(size_t)best];
    return best;
  };
  auto note_prefill_upload_device = [&](int device) {
    for (size_t b = 0; b < site.pools.size(); ++b)
      if (prefill_pool_device(b) == device) {
        ++prefill_upload_count[b];
        return;
      }
  };
  // LayerScratch was sized for this batch before graph execution. Reuse its
  // routed-output scratch for the router's zeroing step; the graph computes
  // the actual MoE output separately on the GPUs.
  if (scratch->moe_out.size() < (size_t)g.D * site.S)
    throw std::runtime_error("DeepSeek cache graph MoE scratch is too small");
  if (site.gpu_routes) {
    // Same bookkeeping as MoeRouterService::route's record_pick for S == 1.
    const int32_t *ids32 = site.routes_packed ? nullptr : static_cast<const int32_t *>(dst->src[0]->data);
    const float *packed = site.routes_packed ? static_cast<const float *>(dst->src[0]->data) : nullptr;
    const float *weights = site.routes_packed ? nullptr : static_cast<const float *>(dst->src[1]->data);
    std::fill(scratch->expert_freq.begin(), scratch->expert_freq.end(), 0);
    std::fill(scratch->first_needed_by_token.begin(),
              scratch->first_needed_by_token.end(), INT_MAX);
    for (int t = 0; t < site.S; ++t)
      for (int k = 0; k < c.topk; ++k) {
        const size_t i = (size_t)t * c.topk + k;
        const size_t pk = (size_t)t * 2 * c.topk + k;
        const int id = packed ? (int)packed[pk] : ids32[i];
        if (id < 0 || id >= c.n_experts)
          throw std::runtime_error("DeepSeek GPU router returned an invalid expert id");
        scratch->tok_topk_ids[i] = id;
        scratch->tok_topk_weights[i] = packed ? packed[pk + c.topk] : weights[i];
        scratch->expert_freq[(size_t)id]++;
        if (scratch->first_needed_by_token[(size_t)id] == INT_MAX)
          scratch->first_needed_by_token[(size_t)id] = t;
        e.bump_route_freq(site.layer, id);
        if (!g.decode_mode && site.S > 1) e.bump_route_freq_prefill(site.layer, id);
      }
  } else {
    MoePipelineContext context{e, *ram, *prefetch, site.layer,
        static_cast<const float *>(src->data), site.S, scratch->moe_out.data(), *scratch,
        site.tokens, e.model_file.architecture_config, g.D, c.topk, c.n_experts,
        c.moe_inter, 0.0f, 0.0f};
    context.pos_base = site.decode_pos ? *site.decode_pos : site.pos_base;
    if (MoeRouterService::route(context))
      throw std::runtime_error("Unexpected integrated router in DeepSeek cache graph");
  }
  // Opt-in cache-policy simulation taps: the route sequence feeds
  // tools/dsv41_cache_policy_sim.py, and the first decode call dumps the
  // post-prefill VRAM cache state. Both are inactive unless their environment
  // variables are set.
  if (g.decode_mode) {
    static const char *snapshot_path =
        std::getenv("ZEROMOE_DSV41_CACHE_SNAPSHOT");
    static bool snapshot_done = false;
    if (snapshot_path && *snapshot_path && !snapshot_done) {
      snapshot_done = true;
      if (FILE *f = std::fopen(snapshot_path, "w")) {
        std::fprintf(f, "# layer expert gpu pinned dynamic swap_spare "
                        "upload_ready last_used hits ddr_backed\n");
        for (const auto &slot : topo->expert_vram_cache) {
          if (!slot.upload_ready || slot.expert_id < 0 || slot.layer_idx < 0)
            continue;
          std::fprintf(f, "%d %d %d %d %d %d %d %llu %u %d\n",
                       slot.layer_idx, slot.expert_id, slot.gpu_id,
                       (int)slot.pinned, (int)slot.dynamic_reserved,
                       (int)slot.swap_spare, (int)slot.upload_ready,
                       (unsigned long long)slot.last_used_clock,
                       slot.hit_count, (int)slot.ddr_backed);
        }
        std::fclose(f);
      }
    }
  }
  const int trace_pos = site.decode_pos ? *site.decode_pos : site.pos_base;
  {
    static const char *seq_path =
        std::getenv("ZEROMOE_DSV41_ROUTE_SEQ_LOG");
    if (seq_path && *seq_path) {
      static std::mutex seq_mu;
      static FILE *seq_f = nullptr;
      static uint64_t seq_lines = 0;
      std::lock_guard<std::mutex> lk(seq_mu);
      if (!seq_f) {
        seq_f = std::fopen(seq_path, "w");
        if (seq_f) setvbuf(seq_f, nullptr, _IOFBF, 1u << 20);
      }
      if (seq_f) {
        if (g.decode_mode && site.S == 1)
          std::fprintf(seq_f, "D %d %d", trace_pos, site.layer);
        else
          std::fprintf(seq_f, "P %d %d", site.layer, site.S);
        const size_t count = (size_t)site.S * c.topk;
        for (size_t i = 0; i < count; ++i)
          std::fprintf(seq_f, " %d", scratch->tok_topk_ids[i]);
        std::fputc('\n', seq_f);
        if ((++seq_lines & 255u) == 0) std::fflush(seq_f);
      }
    }
  }
  if (dsv41_trace::enabled(site.layer, trace_pos)) {
    const size_t count = (size_t)site.S * c.topk;
    std::vector<float> ids(count);
    for (size_t i = 0; i < count; ++i)
      ids[i] = float(scratch->tok_topk_ids[i]);
    const size_t last = (size_t)(site.S - 1) * c.topk;
    dsv41_trace::save("route-ids", site.layer, trace_pos, ids.data() + last, c.topk);
    dsv41_trace::save("route-weights", site.layer, trace_pos,
                      scratch->tok_topk_weights.data() + last, c.topk);
    if (site.S > 1 && !std::getenv("ZEROMOE_DSV41_TRACE_ROUTING_LAST")) {
      dsv41_trace::save("route-ids-seq", site.layer, trace_pos, ids.data(), count);
      dsv41_trace::save("route-weights-seq", site.layer, trace_pos,
                        scratch->tok_topk_weights.data(), count);
    } else if (!g.decode_mode && site.S > 1 && dsv41_trace::selected_layer() == site.layer &&
               std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_WINDOW")) {
      const size_t window = (size_t)std::min(site.S, g.sliding_window > 0 ? g.sliding_window : 128) * c.topk;
      dsv41_trace::save("route-ids-window", site.layer, trace_pos, ids.data() + count - window, window);
      dsv41_trace::save("route-weights-window", site.layer, trace_pos,
                        scratch->tok_topk_weights.data() + count - window, window);
    }
  }
  const bool profile_tags = g.decode_mode && e.dsv41_decode_profile_tags;
  const int tag_pos = site.decode_pos ? *site.decode_pos : -1;
  const uint64_t tag_route_ns = profile_tags ? v41_profile_steady_ns() : 0;
  uint64_t tag_snapshot_ns = 0, tag_batch_ns = 0;
  uint64_t tag_classified_ns = 0, tag_submit_ns = 0, tag_loop_done_ns = 0;
  // This graph reads experts from the main VRAM cache directly. The native
  // prefill warmup instead fills the separate active-layer pool and launches
  // speculative main-cache promotions, neither of which its GPU nodes use.
  // Stage the routed GPU subset here; when enabled, DDR CPU work handles any
  // prefill overflow that cannot obtain a safe cache victim.
  const auto routed = std::chrono::steady_clock::now();
  std::vector<int> owner((size_t)c.n_experts, -1), physical(owner.size(), -1);
  struct RamPinGuard {
    RAMSafetyManager &ram;
    std::vector<MoEExpertBlock *> blocks;
    RamPinGuard(RAMSafetyManager &r, size_t n) : ram(r), blocks(n, nullptr) {}
    RamPinGuard(RamPinGuard &&other) noexcept
        : ram(other.ram), blocks(std::move(other.blocks)) {
      other.blocks.clear();
    }
    RamPinGuard(const RamPinGuard &) = delete;
    RamPinGuard &operator=(const RamPinGuard &) = delete;
    ~RamPinGuard() {
      for (auto *block : blocks)
        if (block) ram.ram_unpin(*block);
    }
    void release(size_t expert) {
      if (blocks[expert]) {
        ram.ram_unpin(*blocks[expert]);
        blocks[expert] = nullptr;
      }
    }
    MoEExpertBlock *take(size_t expert) {
      MoEExpertBlock *block = blocks[expert];
      blocks[expert] = nullptr;
      return block;
    }
  } ram_pins(*ram, (size_t)c.n_experts);
  RamPinGuard cpu_spill_pins(*ram, (size_t)c.n_experts);
  ram->keep_copied_experts.store(g.decode_mode, std::memory_order_relaxed);
  if (topo->decode_release_per_layer > 0 && topo->decode_pins_released != g.decode_mode) {
    const int changed = topo->set_decode_pin_release(g.decode_mode);
    if (topo->decode_pin_switches <= 4)
      LOG_INFO("[DSV41-CACHE-GRAPH] %s: %d startup pins %s\n", g.decode_mode ? "decode" : "prefill", changed,
               g.decode_mode ? "released for reuse" : "re-pinned");
  }
  const bool async_upload = !site.cpu_cold_prefill &&
      zeromoe::graphsettings::active_settings().tun.cache_moe_async_upload.value != 0;
  const bool prefer_bounce_upload = async_upload &&
      zeromoe::graphsettings::active_settings().tun.cache_moe_async_bounce_upload.value != 0;
  const bool decode_demand_evict = g.decode_mode && topo->expert_size_class_layout;
  std::vector<ExpertLocation *> pending_locations((size_t)c.n_experts, nullptr);
  std::vector<ExpertLocation *> held_locations((size_t)c.n_experts, nullptr);
  site.cpu_experts.clear();
  site.cpu_route_weights.clear();
  if (site.cpu_cold_graph) {
    if (site.cpu_cold_prefill) {
      // The router's native output scratch is no longer needed by this graph;
      // reuse it for the asynchronous DDR contribution instead of retaining
      // another D x prompt buffer for every layer site.
      site.cpu_output_data = scratch->moe_out.data();
      site.cpu_output_elements = (size_t)g.D * site.S;
      std::fill(site.cpu_output_data,
                site.cpu_output_data + (size_t)g.D * site.S, 0.0f);
    } else {
      if (site.lane_out_host) {
        if (site.lane_out_elements != (size_t)g.D * site.S)
          throw std::runtime_error("DeepSeek decode GPU merge buffer has the wrong size");
      } else if (site.cpu_output.size() != (size_t)g.D * site.S) {
        site.cpu_output.resize((size_t)g.D * site.S);
      }
      float *lane_out = site.lane_out_host ? site.lane_out_host : site.cpu_output.data();
      std::fill(lane_out, lane_out + (size_t)g.D * site.S, 0.0f);
      const float *normed = site.gpu_routes
          ? static_cast<const float *>(dst->src[site.routes_packed ? 1 : 2]
                                           ? dst->src[site.routes_packed ? 1 : 2]->data : nullptr)
          : scratch->normed.data();
      if (!normed) throw std::runtime_error("DeepSeek CPU decode lane has no normed input");
      site.cpu_input.assign(normed, normed + (size_t)g.D * site.S);
      site.cpu_output_data = lane_out;
      site.cpu_output_elements = (size_t)g.D * site.S;
    }
  }
  int misses = 0;
  int gpu_misses = 0;
  size_t decode_ddr_miss_ordinal = 0;
  int staged_misses = 0;
  // Record a CPU-served decode miss in the aging reuse counter and return its
  // current reuse count. Kept side-effect complete for the admission gate.
  auto note_cpu_miss_reuse = [&](int expert) -> int {
    auto &st = g_v41_decode_lane_stats;
    st.cpu_reuse_window = e.dsv41_decode_cpu_reuse_window;
    st.cpu_admit_enabled = e.dsv41_decode_cpu_admission;
    st.cpu_admit_min_misses = e.dsv41_decode_cpu_admission_min_misses;
    st.cpu_admit_copies_per_token = e.dsv41_decode_cpu_admission_copies_per_token;
    if (site.cpu_reuse_count.size() != (size_t)c.n_experts)
      site.cpu_reuse_count.assign((size_t)c.n_experts, 0);
    if (site.cpu_reuse_last_pos.size() != (size_t)c.n_experts)
      site.cpu_reuse_last_pos.assign((size_t)c.n_experts, -1);
    const int pos = site.decode_pos ? *site.decode_pos : 0;
    const int reuse = zeromoe::deepseek_graph::record_cpu_miss_reuse(
        site.cpu_reuse_count[(size_t)expert],
        site.cpu_reuse_last_pos[(size_t)expert], pos,
        e.dsv41_decode_cpu_reuse_window);
    if (reuse <= 1) {
      ++st.cpu_reuse_first;
    } else {
      ++st.cpu_reuse_repeat;
      const int bucket = reuse == 2 ? 0 : reuse <= 4 ? 1 : reuse <= 8 ? 2 : 3;
      ++st.cpu_reuse_hist[bucket];
    }
    return reuse;
  };
  // CPU-selected DDR misses have no VRAM location by design. Keep them out
  // of the async-upload completion validation below; their pinned DDR blocks
  // are consumed by the CPU lane and merged into the graph output separately.
  std::vector<uint8_t> cpu_routed((size_t)c.n_experts, 0);
  std::vector<MoEExpertBlock *> batch_blocks((size_t)c.n_experts, nullptr);
  auto write_event_for = [](const MoEExpertBlock *b) -> cudaEvent_t {
    return (b && b->write_pending_inflight) ? b->pending_write_event : nullptr;
  };
  auto serve_cpu_miss = [&](int expert, bool lane_read_only) {
    site.cpu_experts.push_back(expert);
    cpu_routed[(size_t)expert] = 1;
    if (lane_read_only) return;  // read by the CPU lane itself
    // Normally every CPU-selected miss is already pinned by the
    // batched load_ids pass. A concurrent cache promotion can make a
    // routed VRAM hit disappear between that classification and this
    // dispatch. Full-residency mode keeps an authoritative DDR source,
    // so recover the exact expert from that tier instead of failing the
    // entire request or attempting an H2D miss path.
    if (!ram_pins.blocks[(size_t)expert]) {
      auto *recovered = ram->get_expert(e, site.layer, expert);
      if (!recovered || !recovered->slab_buffer)
        throw std::runtime_error(
            "DeepSeek CPU decode miss escaped the batched DDR set and "
            "has no resident DDR source: layer=" +
            std::to_string(site.layer) + " expert=" +
            std::to_string(expert));
      ram->ram_pin(*recovered);
      ram_pins.blocks[(size_t)expert] = recovered;
      batch_blocks[(size_t)expert] = recovered;
      LOG_WARN("[DSV41-CACHE-MOE-CPU] layer=%d expert=%d recovered a DDR-resident CPU miss omitted by the initial cache snapshot\n",
               site.layer, expert);
    }
    auto *miss_block = ram_pins.blocks[(size_t)expert];
    if (!miss_block || !miss_block->slab_buffer)
      throw std::runtime_error(
          "DeepSeek CPU decode miss lost its pinned DDR source: layer=" +
          std::to_string(site.layer) + " expert=" +
          std::to_string(expert));
    cpu_spill_pins.blocks[(size_t)expert] =
        ram_pins.take((size_t)expert);
  };
  std::vector<int> load_ids;
  if (site.cpu_cold_prefill) {
    // Protect all routed cache hits before uploading misses. Otherwise an
    // upload could evict a later hit that has not been visited yet.
    load_ids.reserve((size_t)c.n_experts);
    for (int expert = 0; expert < c.n_experts; ++expert) {
      if (!scratch->expert_freq[(size_t)expert]) continue;
      std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
      auto *loc = topo->find_expert(site.layer, expert);
      if (!loc || !loc->device_ptr || !loc->upload_ready) {
        auto *inflight =
            topo->lookup_expert_slot_any_state(site.layer, expert);
        if (inflight && inflight->device_ptr && !inflight->upload_ready &&
            inflight->upload_event) {
          if (!topo->hold_for_compute(site.layer, expert,
                                      inflight->device_ptr, false))
            throw std::runtime_error(
                "DeepSeek prefill could not hold in-flight prefetched expert");
          site.holds.push_back({topo, site.layer, expert,
                                inflight->device_ptr});
          held_locations[(size_t)expert] = inflight;
          continue;
        }
      }
      if (loc && loc->device_ptr && loc->upload_ready) {
        if (!topo->hold_for_compute(site.layer, expert, loc->device_ptr, false))
          throw std::runtime_error("DeepSeek prefill could not hold resident expert");
        site.holds.push_back({topo, site.layer, expert, loc->device_ptr});
        held_locations[(size_t)expert] = loc;
        if (!topo->expert_slot_matches_layer(*loc, site.layer))
          throw std::runtime_error("DeepSeek compact cache returned an expert from the wrong layer region");
        for (size_t b = 0; b < site.pools.size(); ++b) {
          const auto &pool = site.pools[b];
          int physical_slot = -1;
          if (!v41_cache_pool_matches_location(
                  pool, *loc, site.layer, *topo) ||
              !v41_cache_pool_slot(pool, loc->device_ptr, physical_slot))
            continue;
          if (physical_slot < 0)
            throw std::runtime_error("DeepSeek prefill resident slot is out of bounds");
          owner[(size_t)expert] = (int)b;
          physical[(size_t)expert] = physical_slot;
          break;
        }
        if (owner[(size_t)expert] < 0)
          throw std::runtime_error("DeepSeek prefill resident expert is outside bound pools");
      } else {
        load_ids.push_back(expert);
      }
    }
    std::stable_sort(load_ids.begin(), load_ids.end(), [&](int a, int b) {
      return scratch->expert_freq[(size_t)a] > scratch->expert_freq[(size_t)b];
    });
  } else if (!site.cpu_cold_prefill) {
    load_ids.reserve((size_t)c.topk);
    // Snapshot and hold the routed VRAM hits atomically with respect to the
    // cache LRU before claiming DDR misses. Without this early hold, an
    // asynchronous promotion/eviction can remove a route after this scan
    // classified it as resident. The later dispatch then treats it as a CPU
    // miss even though it was omitted from load_ids, leaving no pinned DDR
    // block to hand to the CPU worker.
    std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
    for (int expert = 0; expert < c.n_experts; ++expert) {
      if (!scratch->expert_freq[(size_t)expert]) continue;
      auto *loc = topo->find_expert(site.layer, expert);
      if (!loc || !loc->device_ptr || !loc->upload_ready) {
        auto *inflight =
            topo->lookup_expert_slot_any_state(site.layer, expert);
        if (inflight && inflight->device_ptr && !inflight->upload_ready &&
            inflight->upload_event) {
          if (!topo->hold_for_compute(site.layer, expert,
                                      inflight->device_ptr, false))
            throw std::runtime_error(
                "DeepSeek decode could not hold an in-flight prefetched expert");
          site.holds.push_back({topo, site.layer, expert,
                                inflight->device_ptr});
          held_locations[(size_t)expert] = inflight;
          continue;
        }
        load_ids.push_back(expert);
        continue;
      }
      if (!topo->hold_for_compute(site.layer, expert, loc->device_ptr, false))
        throw std::runtime_error(
            "DeepSeek decode could not hold a routed VRAM expert during DDR miss planning");
      site.holds.push_back({topo, site.layer, expert, loc->device_ptr});
      held_locations[(size_t)expert] = loc;
    }
  }
  if (profile_tags) tag_snapshot_ns = v41_profile_steady_ns();
  // Decode: a miss that is only on disk goes to the CPU lane, which reads it on its own thread; the main thread loads
  // only the DDR-resident misses and starts their uploads without waiting for the SSD.
  std::vector<uint8_t> lane_read((size_t)c.n_experts, 0);
  std::vector<int> lane_read_ids;
  if (g.decode_mode && site.S == 1 && site.cpu_cold_graph &&
      static_cast<zeromoe::deepseek_graph::DecodeMissStrategy>(
          e.dsv41_decode_moe_miss_strategy.load(std::memory_order_relaxed)) ==
          zeromoe::deepseek_graph::DecodeMissStrategy::Split) {
    std::vector<int> ddr;
    for (int id : load_ids) {
      if (ram->is_ram_resident(site.layer, id)) ddr.push_back(id);
      else { lane_read[(size_t)id] = 1; lane_read_ids.push_back(id); }
    }
    load_ids.swap(ddr);
  }
  if (!load_ids.empty()) {
    std::vector<MoEExpertBlock *> loaded(load_ids.size(), nullptr);
    ram->get_experts_batch(e, site.layer, load_ids.data(),
                           (int)load_ids.size(), loaded.data(), nullptr,
                           /*defer_pending_write=*/true);
    for (size_t i = 0; i < load_ids.size(); ++i) {
      auto *block = loaded[i];
      if (!block || !block->slab_buffer)
        throw std::runtime_error("DeepSeek cache graph batch DDR load failed");
      // get_experts_batch returns every block pinned once; the guard takes over that pin.
      ram_pins.blocks[(size_t)load_ids[i]] = block;
      batch_blocks[(size_t)load_ids[i]] = block;
    }
  }
  if (profile_tags) tag_batch_ns = v41_profile_steady_ns();
  // After this layer's own reads, so they are not delayed by the next layer's.
  if (site.read_ahead && prefetch && dst->src[1]) {
    const int next = site.layer + 1;
    const int min_votes = g.engine->dsv41_prefill_read_ahead;
    const auto *pid = static_cast<const int32_t *>(dst->src[1]->data);
    const int64_t n_ids = ggml_nelements(dst->src[1]);
    std::vector<int> votes((size_t)c.n_experts, 0);
    for (int64_t i = 0; i < n_ids; ++i)
      if (pid[i] >= 0 && pid[i] < c.n_experts) ++votes[(size_t)pid[i]];
    std::vector<std::pair<int, int>> cand;
    for (int expert = 0; expert < c.n_experts; ++expert) {
      if (votes[(size_t)expert] < min_votes || ram->is_ram_resident(next, expert)) continue;
      if (topo->lookup_expert_slot_any_state(next, expert)) continue;
      cand.push_back({votes[(size_t)expert], expert});
    }
    std::stable_sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    for (const auto &[count, expert] : cand) prefetch->push_hint(next, expert);
    LOG_INFO("[DSV41-PREFILL-READAHEAD] layer=%d next_layer_reads=%zu\n", site.layer, cand.size());
  }
  auto submit_cpu_job = [&]() {
      if (site.cpu_cold_graph && !site.cpu_experts.empty()) {
        if (!site.cpu_cold_prefill) {
          site.cpu_route_weights.assign(site.cpu_experts.size(), 0.0f);
          for (size_t i = 0; i < site.cpu_experts.size(); ++i) {
            for (int k = 0; k < c.topk; ++k) {
              if (scratch->tok_topk_ids[(size_t)k] == site.cpu_experts[i])
                site.cpu_route_weights[i] += scratch->tok_topk_weights[(size_t)k];
            }
          }
        }
        const int layer = site.layer;
        const int dim = g.D;
        const int inter = c.moe_inter;
        const int token_count = site.S;
        const int topk = c.topk;
        const int *route_ids = scratch->tok_topk_ids.data();
        const float *route_weights = scratch->tok_topk_weights.data();
        const float *cpu_input_data = site.cpu_cold_prefill
            ? scratch->normed.data() : site.cpu_input.data();
        const int cpu_expert_count = c.n_experts;
        std::vector<int> cpu_expert_ids = site.cpu_experts;
        bool cpu_spill_ids_match = cpu_expert_ids.size() <= (size_t)cpu_expert_count;
        std::vector<uint8_t> cpu_spill_ids_seen((size_t)cpu_expert_count, 0);
        for (size_t i = 0; i < cpu_expert_ids.size(); ++i) {
          const int expert = cpu_expert_ids[i];
          if (expert < 0 || expert >= cpu_expert_count) {
            cpu_spill_ids_match = false;
            LOG_ERROR("[DSV41-CACHE-MOE-CPU] layer=%d spill ID invalid before worker: index=%zu id=%d range=[0,%d)\n",
                      layer, i, expert, cpu_expert_count);
            continue;
          }
          if (cpu_spill_ids_seen[(size_t)expert]) {
            cpu_spill_ids_match = false;
            LOG_ERROR("[DSV41-CACHE-MOE-CPU] layer=%d duplicate spill ID before worker: index=%zu id=%d\n",
                      layer, i, expert);
          }
          cpu_spill_ids_seen[(size_t)expert] = 1;
        }
        if (!site.cpu_cold_prefill && !cpu_spill_ids_match)
          throw std::runtime_error("DeepSeek decode CPU spill IDs failed validation");
        const bool cpu_prefill = site.cpu_cold_prefill;
        float *cpu_output_data = site.cpu_output_data;
        const float clamp = layer < (int)c.swiglu_clamp_exp.size()
            ? c.swiglu_clamp_exp[(size_t)layer] : 0.0f;
        const bool cpu_tag_profile = !cpu_prefill && g.decode_mode &&
            e.dsv41_decode_profile_tags;
        const int cpu_tag_pos = site.decode_pos ? *site.decode_pos : -1;
        site.cpu_job = V41CpuLaneWorker::instance().submit([&site, ram, &e, layer,
            dim, inter, token_count, topk, route_ids, route_weights,
            cpu_input_data, cpu_output_data, cpu_prefill, cpu_expert_count,
            cpu_expert_ids = std::move(cpu_expert_ids),
            cpu_spill_ids_match, lane_read_ids = std::move(lane_read_ids),
            lane_flag = site.cpu_cold_prefill ? nullptr : site.lane_flag_host,
            cpu_spill_pins = std::move(cpu_spill_pins), clamp,
            cpu_tag_profile, cpu_tag_pos]() mutable {
          const uint64_t tag_worker_start_ns =
              cpu_tag_profile ? v41_profile_steady_ns() : 0;
          const size_t tag_experts = cpu_expert_ids.size();
          // Raised last, also on an exception (the GPU must not wait forever; the error surfaces at the next get()).
          struct RaiseOnExit {
            unsigned *flag;
            bool profile;
            int pos;
            int layer;
            size_t experts;
            uint64_t start_ns;
            ~RaiseOnExit() {
              if (flag) {
                if (profile) {
                  const uint64_t ready_ns = v41_profile_steady_ns();
                  const auto &pr = cpu_expert_stage_profile();
                  LOG_INFO("[DSV41-CPU-TAG] pos=%d layer=%d event=ready ns=%llu start_ns=%llu experts=%zu\n",
                           pos, layer, (unsigned long long)ready_ns,
                           (unsigned long long)start_ns, experts);
                  LOG_INFO("[DSV41-CPU-STAGE] pos=%d layer=%d experts=%zu total_ms=%.3f alloc_ms=%.3f gate_ms=%.3f up_ms=%.3f act_ms=%.3f down_ms=%.3f final_ms=%.3f quant_ms=%.3f parallel_ms=%.3f process_cpu_ms=%.3f omp_max=%d omp_threads=%d scalar=%d quant_grouped=%d ggml_grouped=%d\n",
                           pos, layer, experts, pr.total_ms, pr.alloc_ms, pr.gate_ms, pr.up_ms,
                           pr.act_ms, pr.down_ms, pr.final_ms, pr.quant_ms, pr.parallel_ms,
                           pr.process_cpu_ms, pr.omp_max_threads, pr.omp_threads,
                           pr.scalar_experts, pr.quant_grouped_experts, pr.ggml_grouped_experts);
                  v41_profile_log_threads("job");
                }
                v41_lane_signal(flag, 1);
              }
            }
          } raise_on_exit{lane_flag, cpu_tag_profile, cpu_tag_pos, layer,
                          tag_experts, tag_worker_start_ns};
          if (cpu_tag_profile) {
            cpu_expert_stage_profile() = CpuExpertStageProfile{};
            cpu_expert_stage_profile().enabled = true;
            LOG_INFO("[DSV41-CPU-TAG] pos=%d layer=%d event=start ns=%llu experts=%zu\n",
                     cpu_tag_pos, layer,
                     (unsigned long long)tag_worker_start_ns, tag_experts);
          }
          const auto cpu_begin = std::chrono::steady_clock::now();
          site.cpu_read_ms = 0.0;
          site.cpu_read_experts = 0;
          // Decode misses are bandwidth-bound single-token dots. SMT siblings
          // only add contention, so use at most one OpenMP thread per physical
          // core, and by default leave one core to the main thread. The worker
          // thread is shared, so every job sets its own team size.
          const int decode_threads = e.dsv41_cpu_lane_threads > 0
              ? e.dsv41_cpu_lane_threads
              : std::max(1, (int)std::thread::hardware_concurrency() / 2 - 1);
          omp_set_num_threads(cpu_prefill ? V41CpuLaneWorker::instance().default_threads()
                                          : decode_threads);
          v41_pin_lane_team(!cpu_prefill && token_count == 1 ? decode_threads : 0);
          std::vector<int> worker_expert_ids;
          std::vector<MoEExpertBlock *> blocks;
          if (cpu_prefill) {
            if (cpu_spill_pins.blocks.size() != (size_t)cpu_expert_count)
              throw std::runtime_error("DeepSeek prefill pinned-block table has wrong size");
            worker_expert_ids.reserve((size_t)cpu_expert_count);
            blocks.reserve((size_t)cpu_expert_count);
            for (int expert = 0; expert < cpu_expert_count; ++expert) {
              auto *block = cpu_spill_pins.blocks[(size_t)expert];
              if (!block) continue;
              worker_expert_ids.push_back(expert);
              blocks.push_back(block);
            }
            bool spill_ids_match = cpu_spill_ids_match &&
                cpu_expert_ids.size() == worker_expert_ids.size();
            std::vector<uint8_t> listed((size_t)cpu_expert_count, 0);
            for (size_t i = 0; i < cpu_expert_ids.size(); ++i) {
              const int expert = cpu_expert_ids[i];
              if (expert < 0 || expert >= cpu_expert_count ||
                  listed[(size_t)expert] ||
                  !cpu_spill_pins.blocks[(size_t)expert]) {
                spill_ids_match = false;
                continue;
              }
              listed[(size_t)expert] = 1;
            }
            for (int expert : worker_expert_ids) {
              if (!listed[(size_t)expert]) {
                spill_ids_match = false;
                break;
              }
            }
            if (!spill_ids_match) {
              LOG_ERROR("[DSV41-CACHE-MOE-CPU] layer=%d spill ID snapshot disagrees with pinned DDR expert table; using table identities (listed=%zu pinned=%zu)\n",
                        layer, cpu_expert_ids.size(), worker_expert_ids.size());
            }
          } else {
            site.cpu_read_experts = lane_read_ids.size();
            if (!lane_read_ids.empty()) {
              const auto read_begin = std::chrono::steady_clock::now();
              // SSD-only misses: load them all at once (each load reads its three tensors in parallel too); the guard
              // releases the pins get_expert takes.
              std::vector<std::future<MoEExpertBlock *>> reads;
              for (size_t i = 1; i < lane_read_ids.size(); ++i)
                reads.push_back(std::async(std::launch::async, [&, id = lane_read_ids[i]] {
                  return ram->get_expert(e, layer, id, true);
                }));
              cpu_spill_pins.blocks[(size_t)lane_read_ids[0]] = ram->get_expert(e, layer, lane_read_ids[0], true);
              for (size_t i = 1; i < lane_read_ids.size(); ++i)
                cpu_spill_pins.blocks[(size_t)lane_read_ids[i]] = reads[i - 1].get();
              site.cpu_read_ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - read_begin).count();
            }
            worker_expert_ids = std::move(cpu_expert_ids);
            blocks.assign(worker_expert_ids.size(), nullptr);
            for (size_t i = 0; i < worker_expert_ids.size(); ++i) {
              const int expert = worker_expert_ids[i];
              if (expert < 0 || expert >= cpu_expert_count)
                throw std::runtime_error(
                    "DeepSeek CPU spill list invalid before DDR lookup: index=" +
                    std::to_string(i) + " id=" + std::to_string(expert));
              blocks[i] = cpu_spill_pins.blocks[(size_t)expert];
              if (!blocks[i])
                throw std::runtime_error(
                    "DeepSeek CPU spill block lost its DDR pin before worker start");
            }
          }
          const size_t count = worker_expert_ids.size();
          for (size_t i = 0; i < count; ++i) {
            auto *block = blocks[i];
            if (block) block->wait_pending_write();
            if (!block || !block->gate_proj.host_ptr || !block->up_proj.host_ptr ||
                !block->down_proj.host_ptr)
              throw std::runtime_error("DeepSeek CPU cold lane could not resolve DDR expert");
          }
          if (cpu_prefill) {
            struct Route {
              int token;
              float weight;
            };
            std::vector<uint8_t> is_cpu((size_t)cpu_expert_count, 0);
            std::vector<std::vector<Route>> routes(is_cpu.size());
            for (int expert : worker_expert_ids)
              is_cpu[(size_t)expert] = 1;
            for (int token = 0; token < token_count; ++token) {
              for (int k = 0; k < topk; ++k) {
                const size_t flat = (size_t)token * (size_t)topk + (size_t)k;
                const int expert = route_ids[flat];
                if (expert >= 0 && (size_t)expert < is_cpu.size() && is_cpu[(size_t)expert])
                  routes[(size_t)expert].push_back({token, route_weights[flat]});
              }
            }
            std::vector<float> compact_input, expert_output;
            std::vector<float> gate, up;
            for (size_t i = 0; i < count; ++i) {
              const int expert = worker_expert_ids[i];
              const auto &expert_routes = routes[(size_t)expert];
              if (expert_routes.empty()) continue;
              const size_t n = expert_routes.size();
              compact_input.resize(n * (size_t)dim);
              expert_output.resize(n * (size_t)dim);
              gate.resize(n * (size_t)inter);
              up.resize(n * (size_t)inter);
              for (size_t r = 0; r < n; ++r) {
                const size_t source = (size_t)expert_routes[r].token * (size_t)dim;
                std::memcpy(compact_input.data() + r * (size_t)dim,
                            cpu_input_data + source,
                            (size_t)dim * sizeof(float));
              }
              const auto &block = *blocks[i];
              expert_ffn_cpu(compact_input.data(), expert_output.data(),
                  block.gate_proj.host_ptr, block.gate_proj.meta,
                  block.up_proj.host_ptr, block.up_proj.meta,
                  block.down_proj.host_ptr, block.down_proj.meta,
                  gate.data(), up.data(), (int)n, dim, inter, clamp, layer, expert);
              for (size_t r = 0; r < n; ++r) {
                const size_t target = (size_t)expert_routes[r].token * (size_t)dim;
                const float weight = expert_routes[r].weight;
                for (int d = 0; d < dim; ++d)
                  cpu_output_data[target + (size_t)d] +=
                      weight * expert_output[r * (size_t)dim + (size_t)d];
              }
            }
            site.cpu_scalar_experts = count;
            site.cpu_job_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - cpu_begin).count();
            return;
          }
          bool ggml_grouped = false;
          if (count >= 2 &&
              blocks[0]->gate_proj.meta.type == GGUFType::Q2_K &&
              blocks[0]->up_proj.meta.type == GGUFType::Q2_K &&
              blocks[0]->down_proj.meta.type == GGUFType::Q3_K) {
            std::vector<GgmlQwenCpuExpertRef> refs(count);
            for (size_t i = 0; i < count; ++i) {
              const auto &block = *blocks[i];
              refs[i] = {block.gate_proj.host_ptr, block.up_proj.host_ptr,
                         block.down_proj.host_ptr,
                         block.gate_proj.meta.size_bytes,
                         block.up_proj.meta.size_bytes,
                         block.down_proj.meta.size_bytes,
                         static_cast<uint32_t>(block.gate_proj.meta.type),
                         static_cast<uint32_t>(block.up_proj.meta.type),
                         static_cast<uint32_t>(block.down_proj.meta.type)};
            }
            ggml_grouped = GgmlQwenCpuMoeRunner::instance().run(
                site.cpu_input.data(), cpu_output_data, refs.data(),
                static_cast<int>(count), site.cpu_route_weights.data(), dim,
                inter, static_cast<int>(count), clamp);
          }
          const bool quant_grouped = !ggml_grouped && count >= 1 &&
              expert_ffn_cpu_grouped_ddr(
                  site.cpu_input.data(), cpu_output_data, blocks,
                  site.cpu_route_weights.data(), dim, inter, clamp, layer);
          const bool grouped = ggml_grouped || quant_grouped;
          site.cpu_ggml_grouped_experts = ggml_grouped ? count : 0;
          site.cpu_quant_grouped_experts = quant_grouped ? count : 0;
          site.cpu_scalar_experts = grouped ? 0 : count;
          if (cpu_tag_profile) {
            auto &pr = cpu_expert_stage_profile();
            pr.ggml_grouped_experts = site.cpu_ggml_grouped_experts;
            pr.quant_grouped_experts = site.cpu_quant_grouped_experts;
            pr.scalar_experts = site.cpu_scalar_experts;
          }
          if (!grouped) {
            std::vector<float> gate((size_t)inter), up((size_t)inter), down((size_t)dim);
            for (size_t i = 0; i < count; ++i) {
              const auto &block = *blocks[i];
              expert_ffn_cpu(site.cpu_input.data(), down.data(),
                  block.gate_proj.host_ptr, block.gate_proj.meta,
                  block.up_proj.host_ptr, block.up_proj.meta,
                  block.down_proj.host_ptr, block.down_proj.meta,
                  gate.data(), up.data(), 1, dim, inter, clamp, layer,
                  worker_expert_ids[i]);
              const float weight = site.cpu_route_weights[i];
              for (int d = 0; d < dim; ++d)
                cpu_output_data[(size_t)d] += weight * down[(size_t)d];
            }
          }
          site.cpu_job_ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - cpu_begin).count();
        });
      }
  };
  const bool early_cpu_submit = g.decode_mode && site.cpu_cold_graph &&
      e.dsv41_decode_cpu_early_submit;
  // Classification pre-pass for the early CPU-submit A/B: keep the existing
  // decode loop for hits/GPU uploads, but reserve CPU misses and submit the
  // CPU lane job before any demand upload is issued. The default path
  // (early_cpu_submit=false) leaves the original loop/order untouched.
  std::vector<uint8_t> preclassified_cpu;
  std::vector<uint8_t> preclassified_gpu;
  std::vector<uint8_t> preclassified_admission;
  std::vector<uint32_t> preclassified_max_hits;
  if (early_cpu_submit) {
    preclassified_cpu.assign((size_t)c.n_experts, 0);
    preclassified_gpu.assign((size_t)c.n_experts, 0);
    preclassified_admission.assign((size_t)c.n_experts, 0);
    preclassified_max_hits.assign((size_t)c.n_experts, UINT32_MAX);
    for (int expert = 0; expert < c.n_experts; ++expert) {
      if (!scratch->expert_freq[(size_t)expert]) continue;
      ExpertLocation *loc = held_locations[(size_t)expert];
      if (!loc) {
        std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
        loc = topo->find_expert(site.layer, expert);
      }
      if (loc && loc->device_ptr && loc->upload_ready) continue;
      bool cpu_miss = false;
      if (g.decode_mode && site.cpu_cold_graph) {
        const auto strategy = static_cast<zeromoe::deepseek_graph::DecodeMissStrategy>(
            e.dsv41_decode_moe_miss_strategy.load(std::memory_order_relaxed));
        cpu_miss = lane_read[(size_t)expert] != 0 ||
            (lane_read_ids.empty() && zeromoe::deepseek_graph::decode_miss_uses_cpu(
                strategy, decode_ddr_miss_ordinal++));
        if (!cpu_miss && !lane_read_ids.empty())
          ++g_v41_decode_lane_stats.read_layer_ddr_misses;
      }
      ++misses;
      bool admission_attempt = false;
      uint32_t admission_max_victim_hits = UINT32_MAX;
      if (cpu_miss) {
        const int reuse = note_cpu_miss_reuse(expert);
        const bool lane = lane_read[(size_t)expert] != 0;
        if (!lane && g.decode_mode && site.S == 1 && site.cpu_cold_graph &&
            e.dsv41_decode_cpu_admission &&
            reuse >= e.dsv41_decode_cpu_admission_min_misses) {
          auto &st = g_v41_decode_lane_stats;
          const int pos = site.decode_pos ? *site.decode_pos : 0;
          if (st.cpu_admit_pos != pos) {
            st.cpu_admit_pos = pos;
            st.cpu_admit_copies = 0;
          }
          ++st.cpu_admit_candidates;
          if (e.dsv41_decode_cpu_admission_copies_per_token > 0 &&
              st.cpu_admit_copies < e.dsv41_decode_cpu_admission_copies_per_token) {
            cpu_miss = false;
            admission_attempt = true;
            admission_max_victim_hits = (uint32_t)std::min(reuse, 65535);
          } else {
            ++st.cpu_admit_budget_skips;
          }
        }
        if (cpu_miss) {
          serve_cpu_miss(expert, lane);
          preclassified_cpu[(size_t)expert] = 1;
          continue;
        }
      }
      preclassified_gpu[(size_t)expert] = 1;
      preclassified_admission[(size_t)expert] = admission_attempt ? 1 : 0;
      preclassified_max_hits[(size_t)expert] = admission_max_victim_hits;
    }
    tag_classified_ns = profile_tags ? v41_profile_steady_ns() : 0;
    submit_cpu_job();
    tag_submit_ns = profile_tags ? v41_profile_steady_ns() : 0;
  }
  if (site.cpu_cold_prefill) {
    int staged = 0;
    for (int expert : load_ids) {
      ++misses;
      // In a size-class pool every layer of a stride shares the same
      // evictable slots. Stage only this layer's share here; the rest go
      // through the graph rounds, where the helper GPU copies can overlap
      // the graph-GPU uploads instead of serializing in the route node.
      if (topo->expert_size_class_layout && site.prefill_stage_cap > 0 &&
          staged >= site.prefill_stage_cap) {
        site.cpu_experts.push_back(expert);
        cpu_routed[(size_t)expert] = 1;
        cpu_spill_pins.blocks[(size_t)expert] = ram_pins.take((size_t)expert);
        if (!cpu_spill_pins.blocks[(size_t)expert])
          throw std::runtime_error(
              "DeepSeek prefill deferred expert has no pinned DDR block");
        continue;
      }
      auto *block = batch_blocks[(size_t)expert];
      const size_t bytes = block->gate_proj.meta.size_bytes +
                           block->up_proj.meta.size_bytes + block->down_proj.meta.size_bytes;
      const int preferred = site.pools[(size_t)(staged % (int)site.pools.size())].device;
      ExpertLocation *loc = nullptr;
      {
        // Probe and upload under one cache lock. If no victim is available,
        // spill this expert to the DDR CPU lane without failing the graph.
        std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
        loc = topo->find_expert(site.layer, expert);
        if (!loc || !loc->device_ptr) {
          const cudaEvent_t src_ev = write_event_for(block);
          loc = topo->upload_expert(site.layer, expert, block->slab_buffer,
                                    bytes, preferred, false, false,
                                    UINT32_MAX, ExpertUploadSource::Other, -1,
                                    false, false, src_ev);
          if (!loc)
            loc = topo->upload_expert(site.layer, expert, block->slab_buffer,
                                      bytes, -1, false, false, UINT32_MAX,
                                      ExpertUploadSource::Other, -1, false,
                                      false, src_ev);
        }
        if (loc && loc->device_ptr && loc->upload_ready) {
          if (!topo->hold_for_compute(site.layer, expert, loc->device_ptr, false))
            throw std::runtime_error("DeepSeek prefill could not hold staged expert");
          site.holds.push_back({topo, site.layer, expert, loc->device_ptr});
          held_locations[(size_t)expert] = loc;
        } else {
          loc = nullptr;
        }
      }
      if (!loc) {
        site.cpu_experts.push_back(expert);
        cpu_spill_pins.blocks[(size_t)expert] =
            ram_pins.take((size_t)expert);
        if (!cpu_spill_pins.blocks[(size_t)expert])
          throw std::runtime_error(
              "DeepSeek prefill CPU spill has no pinned DDR expert block");
        continue;
      }
      ram_pins.release((size_t)expert);
      ++staged;
      ++staged_misses;
      if (!topo->expert_slot_matches_layer(*loc, site.layer))
        throw std::runtime_error("DeepSeek compact cache returned an expert from the wrong layer region");
      for (size_t b = 0; b < site.pools.size(); ++b) {
        const auto &pool = site.pools[b];
        int physical_slot = -1;
        if (!v41_cache_pool_matches_location(
                pool, *loc, site.layer, *topo) ||
            !v41_cache_pool_slot(pool, loc->device_ptr, physical_slot))
          continue;
        if (physical_slot < 0)
          throw std::runtime_error("DeepSeek prefill staged slot is out of bounds");
        owner[(size_t)expert] = (int)b;
        physical[(size_t)expert] = physical_slot;
        break;
      }
      if (owner[(size_t)expert] < 0)
        throw std::runtime_error("DeepSeek prefill staged expert is outside bound pools");
    }
  } else {
    for (int expert = 0; expert < c.n_experts; ++expert) {
      if (!scratch->expert_freq[(size_t)expert]) continue;
      if (!preclassified_cpu.empty() && preclassified_cpu[(size_t)expert]) continue;
      ExpertLocation* loc = nullptr;
      if (async_upload) {
        // Keep identity lookup and hold atomic with respect to cache eviction.
        loc = held_locations[(size_t)expert];
        if (!loc) {
          std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
          loc = topo->find_expert(site.layer, expert);
          if (loc && loc->device_ptr && loc->upload_ready) {
            if (!topo->hold_for_compute(site.layer, expert, loc->device_ptr, false))
              throw std::runtime_error("DeepSeek async cache graph could not hold resident expert");
            site.holds.push_back({topo, site.layer, expert, loc->device_ptr});
            held_locations[(size_t)expert] = loc;
          }
        }
      } else {
        loc = held_locations[(size_t)expert];
        if (!loc) {
          std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
          loc = topo->find_expert(site.layer, expert);
        }
      }
      if (loc && loc->device_ptr && loc->upload_ready && ram_pins.blocks[(size_t)expert])
        ram_pins.release((size_t)expert);
      if (async_upload && loc && loc->device_ptr && !loc->upload_ready &&
          loc->upload_event) {
        // A prefetched upload for this exact expert is already in flight;
        // its DDR source was moved/released when the promotion was issued.
        // Order the graph stream after it like any pending demand upload.
        pending_locations[(size_t)expert] = loc;
        continue;
      }
      if (!loc || !loc->device_ptr || !loc->upload_ready) {
        bool admission_attempt = false;
        uint32_t admission_max_victim_hits = UINT32_MAX;
        if (!preclassified_gpu.empty() && preclassified_gpu[(size_t)expert]) {
          admission_attempt = preclassified_admission[(size_t)expert] != 0;
          admission_max_victim_hits = preclassified_max_hits[(size_t)expert];
        } else {
        bool cpu_miss = false;
        if (g.decode_mode && site.cpu_cold_graph) {
          const auto strategy = static_cast<zeromoe::deepseek_graph::DecodeMissStrategy>(
              e.dsv41_decode_moe_miss_strategy.load(std::memory_order_relaxed));
          // With lane reads in this layer the CPU lane is busy with them: DDR misses go to the GPU.
          // Splitting these too was measured on 2026-12-13: -5% (the lane becomes the critical path).
          cpu_miss = lane_read[(size_t)expert] != 0 ||
              (lane_read_ids.empty() && zeromoe::deepseek_graph::decode_miss_uses_cpu(
                  strategy, decode_ddr_miss_ordinal++));
          if (!cpu_miss && !lane_read_ids.empty()) ++g_v41_decode_lane_stats.read_layer_ddr_misses;
        }
        if (cpu_miss) {
          ++misses;
          const int reuse = note_cpu_miss_reuse(expert);
          const bool lane = lane_read[(size_t)expert] != 0;
          if (!lane && g.decode_mode && site.S == 1 && site.cpu_cold_graph &&
              e.dsv41_decode_cpu_admission &&
              reuse >= e.dsv41_decode_cpu_admission_min_misses) {
            auto &st = g_v41_decode_lane_stats;
            const int pos = site.decode_pos ? *site.decode_pos : 0;
            if (st.cpu_admit_pos != pos) {
              st.cpu_admit_pos = pos;
              st.cpu_admit_copies = 0;
            }
            ++st.cpu_admit_candidates;
            if (e.dsv41_decode_cpu_admission_copies_per_token > 0 &&
                st.cpu_admit_copies <
                    e.dsv41_decode_cpu_admission_copies_per_token) {
              cpu_miss = false;
              admission_attempt = true;
              admission_max_victim_hits =
                  (uint32_t)std::min(reuse, 65535);
            } else {
              ++st.cpu_admit_budget_skips;
            }
          }
          if (cpu_miss) {
            serve_cpu_miss(expert, lane);
            continue;
          }
        } else {
          ++misses;
        }
        }
        auto* block = batch_blocks[(size_t)expert];
        if (!block) {
          block = ram->get_expert(e, site.layer, expert, false, true);
          if (!block || !block->slab_buffer)
            throw std::runtime_error("DeepSeek cache graph missing DDR expert");
          ram->ram_pin(*block);
          ram_pins.blocks[(size_t)expert] = block;
        }
        const size_t bytes = block->gate_proj.meta.size_bytes + block->up_proj.meta.size_bytes +
                             block->down_proj.meta.size_bytes;
        // Round robin over the pools, unless a decode miss has a preferred upload GPU (deepseek_miss_upload_device): a slower link
        // (this host's x8 5060 Ti) makes every second upload slower. A full preferred pool still falls back to any GPU below.
        const int round_robin = site.pools[(size_t)(gpu_misses++ % site.pools.size())].device;
        int preferred = g.decode_mode && e.dsv41_miss_upload_device >= 0 ? e.dsv41_miss_upload_device : round_robin;
        static double decode_eft_drain_ns[8] = {};
        double decode_eft_now_ns = 0.0;
        auto decode_eft_bw = [&](size_t b) -> double {
          return (site.pools[b].backend == g.cuda) ? 12.2 : 6.8;  // bytes/ns (Gen3 x16 / x8)
        };
        if (g.decode_mode && e.dsv41_decode_upload_eft && site.pools.size() > 1) {
          decode_eft_now_ns = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch()).count();
          size_t best_b = 0;
          double best_finish = 1e30;
          for (size_t b = 0; b < site.pools.size() && b < 8; ++b) {
            const double finish = std::max(decode_eft_drain_ns[b], decode_eft_now_ns) +
                                  (double)bytes / decode_eft_bw(b);
            if (finish < best_finish) {
              best_finish = finish;
              best_b = b;
            }
          }
          preferred = site.pools[best_b].device;
        } else if (g.decode_mode && topo->vram_swap_active) {
          // Keep most decode uploads on the fast link while periodically
          // rotating the other GPU's size-class dynamic slots too, so both
          // sides of the LRFU pool keep participating instead of leaving one
          // GPU's evictable slots frozen on stale preload entries.
          const int fast = preferred;
          int other = -1;
          for (const auto &pool : site.pools)
            if (pool.device != fast) { other = pool.device; break; }
          static uint64_t swap_other_counter = 0;
          if (other >= 0 && (++swap_other_counter % 5) == 0)
            preferred = other;
        }
        if (!g.decode_mode && site.S > 1 && !site.pools.empty()) {
          const int b = pick_prefill_pool();
          if (b >= 0) {
            preferred = site.pools[(size_t)b].device;
            // The picker already accounts for this attempt; undo it and
            // count the actual destination below when the upload succeeds.
            --prefill_upload_count[(size_t)b];
          }
        }
        if (async_upload && (!loc || !loc->device_ptr)) {
          bool upload_was_already_ready = false;
          {
            std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
            const cudaEvent_t src_ev = write_event_for(block);
            loc = topo->upload_expert_async(site.layer, expert, block->slab_buffer,
                                            bytes, preferred, block->slab_pinned,
                                            prefer_bounce_upload,
                                            decode_demand_evict,
                                            admission_max_victim_hits,
                                            ExpertUploadSource::Demand, tag_pos,
                                            src_ev);
            // The preferred GPU often has no free slot for this layer. Try any
            // GPU asynchronously before the synchronous fallback below, which
            // copies on the copy stream and blocks the host until everything
            // queued there (the next layer's prefetch included) has landed.
            // Prefill too: host A's 5060 Ti has no dynamic slots, so every
            // second prefill miss took the synchronous path (613 copy-stream
            // syncs, 1.18 s on host A at 2,406 tokens).
            if (!loc)
              loc = topo->upload_expert_async(site.layer, expert, block->slab_buffer,
                                              bytes, -1, block->slab_pinned,
                                              prefer_bounce_upload,
                                              decode_demand_evict,
                                              admission_max_victim_hits,
                                              ExpertUploadSource::Demand, tag_pos,
                                              src_ev);
            if (loc) {
              // Protect the slot before another cache worker can observe its
              // completed event and evict it. The graph will not read the data
              // until the per-device copy-stream sync below.
              if (!topo->hold_for_compute(site.layer, expert, loc->device_ptr, false))
                throw std::runtime_error(
                    "DeepSeek async cache graph could not reserve uploaded expert");
              site.holds.push_back({topo, site.layer, expert, loc->device_ptr});
              held_locations[(size_t)expert] = loc;
              upload_was_already_ready = loc->upload_ready;
              if (!upload_was_already_ready) pending_locations[(size_t)expert] = loc;
            }
          }
          if (loc && upload_was_already_ready) ram_pins.release((size_t)expert);
          if (loc && g.decode_mode && e.dsv41_decode_upload_eft && !upload_was_already_ready) {
            for (size_t b = 0; b < site.pools.size() && b < 8; ++b) {
              if (site.pools[b].device == loc->gpu_id) {
                decode_eft_drain_ns[b] =
                    std::max(decode_eft_drain_ns[b], decode_eft_now_ns) +
                    (double)bytes / decode_eft_bw(b);
                break;
              }
            }
          }
          if (loc) {
            if (!g.decode_mode && site.S > 1) note_prefill_upload_device(loc->gpu_id);
            if (admission_attempt) {
              ++g_v41_decode_lane_stats.cpu_admit_success;
              ++g_v41_decode_lane_stats.cpu_admit_copies;
            }
            continue;
          }
        }
        if (async_upload) {
          // A size-class prefill can defer a miss to a graph round instead of
          // trying the synchronous fallback (which would log a no-victim error
          // for the expected full-pool case).
          if (!loc && !g.decode_mode && site.S > 1 && (site.rounds > 0 || site.prestage) &&
              topo->expert_size_class_layout) {
            site.cpu_experts.push_back(expert);
            cpu_routed[(size_t)expert] = 1;
            cpu_spill_pins.blocks[(size_t)expert] = ram_pins.take((size_t)expert);
            if (!cpu_spill_pins.blocks[(size_t)expert])
              throw std::runtime_error("DeepSeek prefill round has no pinned DDR expert");
            continue;
          }
          // Synchronous fallback must also become non-evictable before the
          // cache lock is released; otherwise the later batch validation can
          // race a background promotion worker.
          {
            std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
            const cudaEvent_t src_ev = write_event_for(block);
            loc = topo->upload_expert(site.layer, expert, block->slab_buffer, bytes,
                                      preferred, false, decode_demand_evict,
                                      admission_max_victim_hits,
                                      ExpertUploadSource::Demand, tag_pos,
                                      false, false, src_ev);
            if (!loc)
              loc = topo->upload_expert(site.layer, expert, block->slab_buffer, bytes,
                                        -1, false, decode_demand_evict,
                                        admission_max_victim_hits,
                                        ExpertUploadSource::Demand, tag_pos,
                                        false, false, src_ev);
            if (loc && loc->device_ptr && loc->upload_ready) {
              if (!topo->hold_for_compute(site.layer, expert, loc->device_ptr, false))
                throw std::runtime_error(
                    "DeepSeek async cache graph could not hold synchronous fallback expert");
              site.holds.push_back({topo, site.layer, expert, loc->device_ptr});
              held_locations[(size_t)expert] = loc;
            }
          }
          if (loc) ram_pins.release((size_t)expert);
        } else {
          const cudaEvent_t src_ev = write_event_for(block);
          loc = topo->upload_expert(site.layer, expert, block->slab_buffer, bytes,
                                    preferred, false, decode_demand_evict,
                                    admission_max_victim_hits,
                                    ExpertUploadSource::Demand, tag_pos,
                                    false, false, src_ev);
          if (!loc)
            loc = topo->upload_expert(site.layer, expert, block->slab_buffer, bytes,
                                      -1, false, decode_demand_evict,
                                      admission_max_victim_hits,
                                      ExpertUploadSource::Demand, tag_pos,
                                      false, false, src_ev);
          if (loc) ram_pins.release((size_t)expert);
        }
        if (admission_attempt) {
          if (loc && loc->device_ptr && loc->upload_ready) {
            ++g_v41_decode_lane_stats.cpu_admit_success;
            ++g_v41_decode_lane_stats.cpu_admit_copies;
          } else {
            ++g_v41_decode_lane_stats.cpu_admit_no_victim;
            serve_cpu_miss(expert, false);
            continue;
          }
        }
      }
      // H2D-only prefill has no CPU lane to absorb a full size-class pool.
      // Keep the pinned DDR source and compute this expert in a later GPU
      // round instead of retrying uploads until the host memory cap kills the
      // process. The final validation below still handles decode failures.
      if (!loc && !g.decode_mode && site.S > 1 && (site.rounds > 0 || site.prestage)) {
        site.cpu_experts.push_back(expert);
        cpu_routed[(size_t)expert] = 1;  // excluded from initial-round VRAM validation
        cpu_spill_pins.blocks[(size_t)expert] = ram_pins.take((size_t)expert);
        if (!cpu_spill_pins.blocks[(size_t)expert])
          throw std::runtime_error("DeepSeek prefill round has no pinned DDR expert");
        continue;
      }
      if (async_upload) continue;
      if (loc && !topo->expert_slot_matches_layer(*loc, site.layer))
        throw std::runtime_error(
            "DeepSeek compact cache returned an expert from the wrong layer region");
      if (!loc || !loc->device_ptr || (!loc->upload_ready && !async_upload) ||
          (loc->upload_ready &&
           !topo->hold_for_compute(site.layer, expert, loc->device_ptr, false)))
        throw std::runtime_error("DeepSeek cache graph failed to hold VRAM expert");
      if (loc->upload_ready) {
        site.holds.push_back({topo, site.layer, expert, loc->device_ptr});
        held_locations[(size_t)expert] = loc;
      }
      for (size_t b = 0; b < site.pools.size(); ++b) {
        const auto& pool = site.pools[b];
        int physical_slot = -1;
        if (!v41_cache_pool_matches_location(
                pool, *loc, site.layer, *topo) ||
            !v41_cache_pool_slot(pool, loc->device_ptr, physical_slot))
          continue;
        if (physical_slot < 0)
          throw std::runtime_error("DeepSeek cache graph physical slot out of bounds");
        owner[(size_t)expert] = (int)b;
        physical[(size_t)expert] = physical_slot;
      }
      if (owner[(size_t)expert] < 0)
        if (!pending_locations[(size_t)expert])
          throw std::runtime_error("DeepSeek cache graph expert is outside bound pools");
    }
    if (profile_tags) tag_loop_done_ns = v41_profile_steady_ns();
    if (async_upload) {
      // Order each device's GGML graph stream after its own cache uploads.
      // This leaves the host free and lets a ready GPU branch compute while
      // the other device is still receiving its cold experts. Use one event
      // recorded on the copy stream right after the demand copies (before
      // next-layer prefetch copies are queued) so prefetch work cannot extend
      // the compute stream's dependency.
      if (site.demand_done.size() < site.pools.size())
        site.demand_done.resize(site.pools.size(), nullptr);
      for (size_t b = 0; b < site.pools.size(); ++b) {
        const auto& pool = site.pools[b];
        const bool has_pending =
            std::any_of(pending_locations.begin(), pending_locations.end(),
                        [&](const auto* loc) { return loc && loc->gpu_id == pool.device; });
        if (!has_pending) continue;
        if (!site.demand_done[b]) {
          int prev = 0;
          cudaGetDevice(&prev);
          cudaSetDevice(pool.device);
          const cudaError_t ev_err = cudaEventCreateWithFlags(&site.demand_done[b], cudaEventDisableTiming);
          cudaSetDevice(prev);
          if (ev_err != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("DeepSeek async cache graph could not create demand event");
          }
        }
        cudaSetDevice(pool.device);
        cudaStream_t copy_stream = topo->devices[(size_t)pool.device].copy_stream;
        cudaStream_t graph_stream = zeromoe_ggml_backend_cuda_get_stream(pool.backend);
        if (!copy_stream || !graph_stream ||
            cudaEventRecord(site.demand_done[b], copy_stream) != cudaSuccess ||
            cudaStreamWaitEvent(graph_stream, site.demand_done[b], 0) != cudaSuccess)
          throw std::runtime_error("DeepSeek async cache graph could not order an upload");
      }
      for (int expert = 0; expert < c.n_experts; ++expert) {
        if (!zeromoe::deepseek_graph::requires_vram_route_validation(
                scratch->expert_freq[(size_t)expert] != 0,
                cpu_routed[(size_t)expert] != 0))
          continue;
        auto* loc = held_locations[(size_t)expert];
        if (!loc) loc = topo->find_expert(site.layer, expert);
        auto* pending = pending_locations[(size_t)expert];
        const bool ordered_pending =
            pending && pending == loc && pending->upload_event && !loc->upload_ready;
        if (!loc || !loc->device_ptr || (!loc->upload_ready && !ordered_pending) ||
            (held_locations[(size_t)expert] && held_locations[(size_t)expert] != loc))
          throw std::runtime_error("DeepSeek async cache graph could not hold uploaded expert");
        // RAMSafetyManager observes the pending-copy event before it can reclaim
        // or regrow this source slab, so the graph can release its temporary RAM
        // pin after enqueueing the stream dependency.
        ram_pins.release((size_t)expert);
        owner[(size_t)expert] = -1;
        for (size_t b = 0; b < site.pools.size(); ++b) {
          const auto& pool = site.pools[b];
          int physical_slot = -1;
          if (!v41_cache_pool_matches_location(
                  pool, *loc, site.layer, *topo) ||
              !v41_cache_pool_slot(pool, loc->device_ptr, physical_slot))
            continue;
          if (physical_slot < 0)
            throw std::runtime_error("DeepSeek async cache graph slot is out of bounds");
          owner[(size_t)expert] = (int)b;
          physical[(size_t)expert] = physical_slot;
          break;
        }
        if (owner[(size_t)expert] < 0)
          throw std::runtime_error("DeepSeek async cache graph expert is outside bound pools");
      }
    }
  }
  // Quantized batched MUL_MAT_ID needs a valid same-layer expert ID for
  // masked routes. Build these placeholders before the CPU worker takes
  // ownership of the pinned DDR spill table. If a GPU has no resident
  // same-layer entry, temporarily stage one of its pinned DDR spill experts
  // into that GPU's already-allocated dynamic cache slot.
  // Multi-token decode (verify, S <= 8): MUL_MAT_ID runs the MMVQ MoE kernel
  // (negative-id skip, patches/ggml/0002) for every type whose MMVQ batch
  // limit covers S, else MMQ (skip from patches/ggml/0006). A masked route
  // then needs no same-layer dummy, which the shared dynamic pool lacks.
  const bool skip_masked_routes = site.reference_skip_inactive || v41_native_f32() || site.prefill_skip_masked ||
      (site.S == 1 && mmid_negative_skip_available()) ||
      (g.decode_mode && site.S <= kV41MaxVerifyTokens && mmid_negative_skip_available() &&
       mmid_negative_skip_batched_available());
  std::vector<std::vector<int>> dummy(site.pools.size());
  if (!skip_masked_routes) {
    for (size_t b = 0; b < site.pools.size(); ++b) {
      const auto &pool = site.pools[b];
      size_t selected_slots = 0;
      for (int expert = 0; expert < c.n_experts; ++expert) {
        if (scratch->expert_freq[(size_t)expert] && owner[(size_t)expert] == (int)b &&
            physical[(size_t)expert] >= 0) {
          dummy[b].push_back(physical[(size_t)expert]);
          ++selected_slots;
        }
      }

      size_t ready_same_layer = 0;
      {
        std::lock_guard<std::recursive_mutex> lock(topo->cache_mutex);
        for (const auto &loc : topo->expert_vram_cache) {
          if (dummy[b].size() >= (size_t)c.topk) break;
          if (loc.gpu_id != pool.device || loc.layer_idx != site.layer ||
              !loc.upload_ready ||
              !v41_cache_pool_matches_location(
                  pool, loc, site.layer, *topo))
            continue;
          ++ready_same_layer;
          if (!topo->hold_for_compute(loc.layer_idx, loc.expert_id,
                                      loc.device_ptr, false))
            continue;
          int physical_id = -1;
          if (!v41_cache_pool_slot(pool, loc.device_ptr, physical_id)) {
            topo->release_hold(loc.layer_idx, loc.expert_id,
                               loc.device_ptr, false);
            throw std::runtime_error(
                "DeepSeek same-layer dummy cache slot is out of bounds");
          }
          if (std::find(dummy[b].begin(), dummy[b].end(), physical_id) !=
              dummy[b].end()) {
            topo->release_hold(loc.layer_idx, loc.expert_id,
                               loc.device_ptr, false);
            continue;
          }
          site.holds.push_back(
              {topo, loc.layer_idx, loc.expert_id, loc.device_ptr});
          dummy[b].push_back(physical_id);
        }
      }

      size_t ddr_dummy_candidates = 0;
      if (dummy[b].empty() && site.cpu_cold_prefill) {
        std::vector<zeromoe::memory::DeepSeekDdrDummyCandidate>
            stage_candidates;
        size_t local_dynamic_slots = 0;
        {
          std::lock_guard<std::recursive_mutex> lock(topo->cache_mutex);
          for (size_t slot_index : topo->unpinned_slot_indices) {
            if (slot_index >= topo->expert_vram_cache.size()) continue;
            const auto &slot = topo->expert_vram_cache[slot_index];
            if (slot.gpu_id == pool.device && !slot.memcpy_broken &&
                v41_cache_pool_matches_location(pool, slot, site.layer, *topo))
              ++local_dynamic_slots;
          }
          for (int expert = 0; expert < c.n_experts; ++expert) {
            auto *block = cpu_spill_pins.blocks[(size_t)expert];
            if (!zeromoe::memory::is_pinned_ddr_dummy_candidate(
                    expert, block ? block->expert_id : -1,
                    owner[(size_t)expert] < 0, block != nullptr,
                    block && block->slab_buffer))
              continue;
            ++ddr_dummy_candidates;
            stage_candidates.push_back({
                expert, block->expert_id, owner[(size_t)expert] < 0,
                true, block->slab_buffer != nullptr,
                topo->find_expert(site.layer, expert) == nullptr});
          }
        }
        const auto stage_plan =
            zeromoe::memory::plan_deepseek_prefill_dummy_stage(
                site.cpu_cold_prefill, dummy[b].size(), local_dynamic_slots,
                stage_candidates);
        if (!stage_plan) {
          {
            // Per-filter breakdown of every slot, to show which condition
            // removes the shared dynamic slots from the dummy search.
            std::lock_guard<std::recursive_mutex> lock(topo->cache_mutex);
            std::vector<char> in_unpinned(topo->expert_vram_cache.size(), 0);
            for (size_t i : topo->unpinned_slot_indices)
              if (i < in_unpinned.size()) in_unpinned[i] = 1;
            size_t total = 0, on_gpu = 0, shared = 0, shared_unpinned = 0,
                   shared_pinned = 0, shared_held = 0, shared_broken = 0,
                   shared_occupied = 0, shared_noptr = 0;
            for (size_t i = 0; i < topo->expert_vram_cache.size(); ++i) {
              const auto &s = topo->expert_vram_cache[i];
              ++total;
              if (s.gpu_id != pool.device) continue;
              ++on_gpu;
              if (s.pool_layer != -1) continue;
              ++shared;
              shared_unpinned += in_unpinned[i];
              shared_pinned += s.pinned;
              shared_held += s.temp_pin_count > 0;
              shared_broken += s.memcpy_broken;
              shared_occupied += s.layer_idx >= 0;
              shared_noptr += s.device_ptr == nullptr;
            }
            LOG_ERROR("[DSV41-CACHE-MOE] slot census layer=%d GPU=%d total=%zu on_gpu=%zu shared=%zu in_unpinned_index=%zu pinned=%zu held=%zu memcpy_broken=%zu occupied=%zu null_ptr=%zu unpinned_index_size=%zu\n",
                      site.layer, pool.device, total, on_gpu, shared,
                      shared_unpinned, shared_pinned, shared_held,
                      shared_broken, shared_occupied, shared_noptr,
                      topo->unpinned_slot_indices.size());
          }
          LOG_ERROR("[DSV41-CACHE-MOE] layer=%d GPU=%d dummy preflight failed: %s; pool_slots=%d ready_same_layer=%zu pinned_DDR_candidates=%zu local_dynamic_slots=%zu compact=%d\n",
                    site.layer, pool.device, stage_plan.error.c_str(),
                    pool.slots, ready_same_layer, ddr_dummy_candidates,
                    local_dynamic_slots,
                    topo->expert_compact_layout ? 1 : 0);
          // Size-class pools can still stage a routed replica into the local
          // dynamic reserve below; the final dummy check reports failure.
          if (!topo->expert_size_class_layout)
            throw std::runtime_error(
                "DeepSeek cache graph cannot stage a same-layer dummy on GPU " +
                std::to_string(pool.device) + " at layer " +
                std::to_string(site.layer) + ": " + stage_plan.error);
        }
        for (int expert : stage_plan.expert_ids) {
          auto *block = cpu_spill_pins.blocks[(size_t)expert];
          const size_t bytes = block->gate_proj.meta.size_bytes +
                               block->up_proj.meta.size_bytes +
                               block->down_proj.meta.size_bytes;
          ExpertLocation *loc = nullptr;
          bool held = false;
          {
            std::lock_guard<std::recursive_mutex> lock(topo->cache_mutex);
            loc = topo->find_expert(site.layer, expert);
            if (loc && loc->gpu_id == pool.device && loc->device_ptr &&
                loc->upload_ready &&
                v41_cache_pool_matches_location(
                    pool, *loc, site.layer, *topo)) {
              held = topo->hold_for_compute(site.layer, expert,
                                            loc->device_ptr, false);
            } else if (!loc ||
                       !v41_cache_pool_matches_location(
                           pool, *loc, site.layer,
                           *topo)) {
              // Use the existing cache allocation. The DDR source remains
              // pinned by cpu_spill_pins while the CPU worker uses it.
              loc = topo->upload_expert(site.layer, expert,
                                        block->slab_buffer, bytes,
                                        pool.device, false, false, UINT32_MAX,
                                        ExpertUploadSource::Other, -1, false,
                                        false, write_event_for(block));
              held = loc && loc->gpu_id == pool.device && loc->device_ptr &&
                  loc->upload_ready &&
                  v41_cache_pool_matches_location(
                      pool, *loc, site.layer,
                      *topo) &&
                  topo->hold_for_compute(site.layer, expert,
                                         loc->device_ptr, false);
            }
            if (held) {
              int physical_id = -1;
              if (!v41_cache_pool_slot(pool, loc->device_ptr, physical_id)) {
                topo->release_hold(site.layer, expert, loc->device_ptr, false);
                throw std::runtime_error(
                    "DeepSeek staged dummy slot is outside its GPU pool");
              }
              site.holds.push_back(
                  {topo, site.layer, expert, loc->device_ptr});
              dummy[b].push_back(physical_id);
            }
          }
          if (!dummy[b].empty()) {
            LOG_INFO("[DSV41-CACHE-MOE] layer=%d GPU=%d staged dummy expert=%d from pinned DDR into dynamic VRAM slot=%d\n",
                     site.layer, pool.device, expert, dummy[b].back());
            break;
          }
        }
      }
      // A size-class pool does not guarantee that every layer has a pinned
      // resident on every GPU. With the H2D-only prefill there is no CPU spill
      // table to borrow a dummy from, so stage one routed DDR expert into the
      // local dynamic reserve and hold the resulting VRAM slot for this layer.
      if (dummy[b].empty() && !g.decode_mode && site.S > 1) {
        for (int expert = 0; expert < c.n_experts && dummy[b].empty(); ++expert) {
          if (!scratch->expert_freq[(size_t)expert]) continue;
          auto *block = ram->get_expert(e, site.layer, expert, false, true);
          if (!block || !block->slab_buffer) continue;
          ram->ram_pin(*block);
          const size_t bytes = block->gate_proj.meta.size_bytes +
              block->up_proj.meta.size_bytes + block->down_proj.meta.size_bytes;
          ExpertLocation *loc = nullptr;
          {
            std::lock_guard<std::recursive_mutex> lock(topo->cache_mutex);
            loc = topo->find_expert(site.layer, expert);
            if (!loc || !v41_cache_pool_matches_location(pool, *loc, site.layer, *topo))
              loc = topo->upload_expert_replica(site.layer, expert, block->slab_buffer,
                                                bytes, pool.device,
                                                write_event_for(block));
            if (loc && loc->device_ptr && loc->upload_ready &&
                v41_cache_pool_matches_location(pool, *loc, site.layer, *topo) &&
                topo->hold_for_compute(site.layer, expert, loc->device_ptr, false)) {
              int physical_id = -1;
              if (!v41_cache_pool_slot(pool, loc->device_ptr, physical_id))
                throw std::runtime_error("DeepSeek H2D dummy slot is outside its size pool");
              site.holds.push_back({topo, site.layer, expert, loc->device_ptr});
              dummy[b].push_back(physical_id);
            }
          }
          ram->ram_unpin(*block);
        }
      }
      if (dummy[b].empty()) {
        LOG_ERROR("[DSV41-CACHE-MOE] layer=%d GPU=%d has no same-layer dummy slot: pool_slots=%d selected_slots=%zu ready_same_layer=%zu pinned_DDR_candidates=%zu compact=%d\n",
                  site.layer, pool.device, pool.slots, selected_slots,
                  ready_same_layer, ddr_dummy_candidates,
                  topo->expert_compact_layout ? 1 : 0);
        throw std::runtime_error(
            "DeepSeek cache graph needs a same-layer dummy slot on GPU " +
            std::to_string(pool.device) + " at layer " +
            std::to_string(site.layer));
      }
      if (dummy[b].size() < (size_t)c.topk)
        LOG_INFO("[DSV41-CACHE-MOE] layer=%d GPU=%d has %zu same-layer dummy slot(s); masked routes will reuse them\n",
                 site.layer, pool.device, dummy[b].size());
    }
  }

  // Prefill rounds take the spill first; what exceeds their capacity stays on the CPU lane. Deferred experts keep
  // owner < 0, so this round's payload masks their routes like any other spilled expert.
  if (site.prestage) {
    site.gstage_slot.assign((size_t)c.n_experts, -1);
    site.hstage_slot.assign((size_t)c.n_experts, -1);
  }
  if (site.prestage && !site.cpu_experts.empty()) {
    // The same split as an extra round: the helper takes up to half, at least what exceeds the graph staging, from the
    // end of the batch (the least routed experts).
    const size_t hslots = site.helper.base ? (size_t)site.helper.slots : 0;
    const size_t take = std::min(site.cpu_experts.size(), (size_t)site.gstage.slots + hslots);
    const size_t over_graph = take > (size_t)site.gstage.slots ? take - (size_t)site.gstage.slots : 0;
    const size_t on_helper = std::min(hslots, std::max(over_graph, take / 2));
    const size_t on_graph = take - on_helper;
    site.prestage_ram = ram;
    auto stage = [&](const V41CachePool &pool, size_t first, size_t count, std::vector<int> &slot_of,
                     cudaEvent_t ev) {
      if (!count) return;
      cudaStream_t stream = topo->devices[(size_t)pool.device].copy_stream;
      int previous = 0;
      cudaGetDevice(&previous);
      cudaSetDevice(pool.device);
      bool ok = stream != nullptr;
      for (size_t i = 0; ok && i < count; ++i) {
        const int expert = site.cpu_experts[first + i];
        auto *block = cpu_spill_pins.take((size_t)expert);
        const size_t bytes = block && block->slab_buffer
            ? block->gate_proj.meta.size_bytes + block->up_proj.meta.size_bytes + block->down_proj.meta.size_bytes : 0;
        if (block) site.prestage_pins.push_back(block);
        if (block && block->write_pending_inflight &&
            cudaStreamWaitEvent(stream, block->pending_write_event, 0) != cudaSuccess) {
          cudaGetLastError();
          ok = false;
          break;
        }
        ok = bytes && bytes <= pool.stride &&
             cudaMemcpyAsync(pool.base + i * pool.stride, block->slab_buffer, bytes, cudaMemcpyHostToDevice,
                             stream) == cudaSuccess;
        slot_of[(size_t)expert] = (int)i;
      }
      ok = ok && cudaEventRecord(ev, stream) == cudaSuccess;
      cudaSetDevice(previous);
      if (!ok)
        throw std::runtime_error("DeepSeek prefill could not pre-stage experts on GPU " + std::to_string(pool.device) +
                                 ", layer " + std::to_string(site.layer));
    };
    stage(site.gstage, 0, on_graph, site.gstage_slot, site.gstage_ev);
    stage(site.helper, on_graph, on_helper, site.hstage_slot, site.hstage_ev);
    site.cpu_experts.erase(site.cpu_experts.begin(), site.cpu_experts.begin() + (std::ptrdiff_t)take);
    if (site.rounds == 0 && !site.cpu_cold_graph && !site.cpu_experts.empty())
      throw std::runtime_error("DeepSeek H2D prefill needs more GPU rounds: layer=" + std::to_string(site.layer) +
                               " uncomputed=" + std::to_string(site.cpu_experts.size()) + " after the pre-staged round");
  }
  if (!g.decode_mode && site.S > 1 && site.rounds > 0 && !site.cpu_experts.empty()) {
    int capacity = 0;
    {
      std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
      for (const auto &slot : topo->expert_vram_cache)
        if (!slot.swap_spare && slot.gpu_id == g.device && !slot.pinned &&
            !slot.memcpy_broken &&
            topo->expert_slot_matches_layer(slot, site.layer))
          ++capacity;
    }
    if (topo->expert_size_class_layout && site.prefill_round_cap > 0)
      capacity = std::min(capacity, site.prefill_round_cap);
    site.round_capacity = capacity;
    const size_t n = std::min(site.cpu_experts.size(), (size_t)site.rounds * (size_t)(capacity + site.helper.slots));
    site.deferred.assign(site.cpu_experts.begin(), site.cpu_experts.begin() + n);
    site.deferred_pins.reserve(n);
    for (int expert : site.deferred) site.deferred_pins.push_back(cpu_spill_pins.take((size_t)expert));
    site.cpu_experts.erase(site.cpu_experts.begin(), site.cpu_experts.begin() + n);
    site.deferred_ram = ram;
    if (!site.cpu_cold_graph && !site.cpu_experts.empty())
      throw std::runtime_error(
          "DeepSeek H2D prefill needs more GPU rounds: layer=" +
          std::to_string(site.layer) + " uncomputed=" +
          std::to_string(site.cpu_experts.size()));
  }

  // GPU merge without a lane job: nothing to add, release the GPU's wait now.
  if (site.lane_flag_host && site.cpu_experts.empty()) v41_lane_signal(site.lane_flag_host, 1);
  if (!early_cpu_submit) {
    if (profile_tags) tag_classified_ns = v41_profile_steady_ns();
    submit_cpu_job();
    if (profile_tags) tag_submit_ns = v41_profile_steady_ns();
  } else if (profile_tags && tag_loop_done_ns == 0) {
    tag_loop_done_ns = v41_profile_steady_ns();
  }
  const auto uploaded = std::chrono::steady_clock::now();
  auto *data = static_cast<float *>(dst->data);
  const int x_width = site.gpu_routes ? 0 : g.D;
  const int width = x_width + int(site.pools.size()) * 2 * c.topk + (site.prestage_col ? 4 * c.topk : 0);
  for (int t = 0; t < site.S; ++t) {
    float *row = data + (size_t)t * width;
    if (site.prestage_col) {
      float *cols = row + x_width + site.prestage_col;
      for (int k = 0; k < c.topk; ++k) {
        const size_t flat = (size_t)t * c.topk + k;
        const int expert = scratch->tok_topk_ids[flat];
        const int gs = site.prestage && expert >= 0 && expert < c.n_experts ? site.gstage_slot[(size_t)expert] : -1;
        const int hs = site.prestage && expert >= 0 && expert < c.n_experts ? site.hstage_slot[(size_t)expert] : -1;
        cols[k] = (float)gs;
        cols[c.topk + k] = gs >= 0 ? scratch->tok_topk_weights[flat] : 0.0f;
        cols[2 * c.topk + k] = (float)hs;
        cols[3 * c.topk + k] = hs >= 0 ? scratch->tok_topk_weights[flat] : 0.0f;
      }
    }
    if (x_width)
      std::memcpy(row, scratch->normed.data() + (size_t)t * g.D, g.D * sizeof(float));
    for (size_t b = 0; b < site.pools.size(); ++b) {
      float *ids = row + x_width + b * 2 * c.topk;
      float *weights = ids + c.topk;
      // The ordinary backend receives distinct held dummy IDs for masked
      // routes. The native F32 backend skips their matmuls entirely.
      std::vector<int> used;
      for (int k = 0; k < c.topk; ++k) {
        const size_t flat = (size_t)t * c.topk + k;
        const int expert = scratch->tok_topk_ids[flat];
        if (expert < 0 || expert >= c.n_experts)
          throw std::runtime_error("DeepSeek cache graph has an invalid route");
        const bool selected = owner[(size_t)expert] == (int)b;
        ids[k] = selected ? float(physical[(size_t)expert]) : -1.0f;
        weights[k] = selected ? scratch->tok_topk_weights[flat] : 0.0f;
        if (selected && !skip_masked_routes) used.push_back(physical[(size_t)expert]);
      }
      for (int k = 0; !skip_masked_routes && k < c.topk; ++k) {
        if (ids[k] >= 0) continue;
        auto it = std::find_if(dummy[b].begin(), dummy[b].end(), [&](int id) {
          return std::find(used.begin(), used.end(), id) == used.end();
        });
        // Reusing an expert from this same layer is safe for a zero-weight
        // route. Avoid substituting another layer's bytes just to obtain a
        // distinct physical ID: quantized MUL_MAT_ID may produce NaNs from
        // that incompatible view, and NaN * 0 is still NaN.
        if (it == dummy[b].end()) it = dummy[b].begin();
        ids[k] = float(*it);
        used.push_back(*it);
      }
    }
  }
  // Batch prefill: a long prompt routes to most experts of every layer, so
  // upload the next layer's non-resident experts into the dynamic slots this
  // layer left free, asynchronously; the copies run while this layer and the
  // next layer's attention compute. The next layer's cache step finds them in
  // flight and waits only for the rest.
  // The mapped copy carries only the route columns (ids and weights); the CPU lane's FFN input columns stay on the
  // host.
  if (const int route_width = width - x_width; site.payload_host && (size_t)site.S * route_width <= site.payload_floats) {
    if (!x_width)
      std::memcpy(site.payload_host, data, (size_t)site.S * width * sizeof(float));
    else
      for (int t = 0; t < site.S; ++t)
        std::memcpy(site.payload_host + (size_t)t * route_width, data + (size_t)t * width + x_width,
                    (size_t)route_width * sizeof(float));
  }
  int prefetched = 0;
  if (!g.decode_mode && site.S >= 512 && async_upload && site.layer + 1 < g.dsv41_layer_hi &&
      topo->expert_compact_layout) {
    const int next = site.layer + 1;
    int budget = topo->expert_compact_shared_dynamic_slots - misses - 16;
    if (topo->expert_size_class_layout) {
      budget = 0;
      for (const auto &slot : topo->expert_vram_cache)
        if (!slot.swap_spare && slot.dynamic_reserved &&
            topo->expert_slot_matches_layer(slot, next))
          ++budget;
      budget = std::max(0, budget - 16);
    }
    // Candidates: experts the GPU pilot predicts for the next layer (src[2],
    // [topk, S]), most-predicted first; experts it never predicts are skipped.
    std::vector<std::pair<uint64_t, int>> cand;
    if (dst->src[2]) {
      std::vector<uint64_t> votes((size_t)c.n_experts, 0);
      const auto *pid = static_cast<const int32_t *>(dst->src[2]->data);
      const int pk = (int)dst->src[2]->ne[0];  // c.topk, or 12 with ZEROMOE_DSV41_PILOT_EVAL
      std::vector<uint32_t> v12((size_t)c.n_experts, 0);
      for (int t = 0; t < site.S; ++t)
        for (int r = 0; r < pk; ++r) {
          const int x = pid[(size_t)t * pk + r];
          if (x < 0 || x >= c.n_experts) continue;
          if (r < c.topk) ++votes[(size_t)x];
          ++v12[(size_t)x];
        }
      // Only experts the pilot predicts for at least 8 tokens: uploads per prompt 3,846 -> 3,299 on host A (true
      // non-resident need 3,207), 1,338-token prefill 120.7 -> 127.5 tok/s (min 1 / 3 / 8: 120.7 / 125.6 / 127.5;
      // with the IQ1_M MMQ patch min 2 / 4 / 8: 130.2 / 132.8 / 133.9).
      // Experts the pilot ranks in its top 12 for at least 6 tokens (2,406-token prefill with the overlap below:
      // top-6 >= 8: 196.2; top-12 >= 1 / 2 / 4 / 6 / 8: 204.5 / 210.9 / 216.1 / 218.1 / 217.5 tok/s). The pilot
      // evaluation (1,338 / 2,406 tokens) found top-12 >= 1 recalls 97-98% of the needed experts, top-6 >= 8 49-59%.
      constexpr uint64_t min_votes = 6;
      for (int expert = 0; expert < c.n_experts; ++expert)
        if (v12[(size_t)expert] >= min_votes) cand.push_back({v12[(size_t)expert], expert});
      std::stable_sort(cand.begin(), cand.end(), [](auto &a, auto &b) { return a.first > b.first; });
    }
    site.gated_prefetch.clear();
    site.gated_ram = nullptr;
    site.gated_next_layer = -1;
    const int first_budget = std::min(budget, 64);
    // Once an immediate upload finds no evictable slot (the layer's own staged experts hold the pool), the remaining
    // candidates wait for the gate, which releases this layer's holds after its FFN merge and then uploads them.
    bool defer_rest = false;
    for (const auto &[f, expert] : cand) {
      if (prefetched + (int)site.gated_prefetch.size() >= budget) break;
      if (topo->lookup_expert_slot_any_state(next, expert)) continue;
      MoEExpertBlock *block = ram->get_expert(e, next, expert, false, true);
      if (!block || !block->slab_buffer) continue;
      const size_t bytes = block->gate_proj.meta.size_bytes + block->up_proj.meta.size_bytes +
                           block->down_proj.meta.size_bytes;
      if (prefetched >= first_budget || defer_rest) {
        if (site.gated_next_layer < 0) {
          site.gated_next_layer = next;
          site.gated_ram = ram;
          site.gated_prefer_bounce = prefer_bounce_upload;
          site.gated_pool_weight = prefill_upload_weight;
          site.gated_pool_count.assign(site.pools.size(), 0);
        }
        site.gated_prefetch.push_back({expert, block, bytes});
        continue;
      }
      ExpertLocation *loc = nullptr;
      // Try the weighted target first, then any remaining pool so a full
      // secondary GPU does not stop the prefetch loop.
      std::vector<int> order(site.pools.size());
      for (size_t b = 0; b < site.pools.size(); ++b) order[b] = (int)b;
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const double ra =
            (double)(prefill_upload_count[(size_t)a] + 1) / prefill_upload_weight[(size_t)a];
        const double rb =
            (double)(prefill_upload_count[(size_t)b] + 1) / prefill_upload_weight[(size_t)b];
        return ra < rb;
      });
      for (int b : order) {
        {
          std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
          loc = topo->upload_expert_async(next, expert, block->slab_buffer, bytes,
                                          prefill_pool_device((size_t)b),
                                          block->slab_pinned, prefer_bounce_upload,
                                          false, UINT32_MAX,
                                          ExpertUploadSource::PrefillPrefetch, -1,
                                          write_event_for(block));
        }
        if (loc) {
          ++prefill_upload_count[(size_t)b];
          break;
        }
      }
      if (!loc) {  // no evictable slot now: this candidate and the rest go through the gate
        defer_rest = true;
        if (site.gated_next_layer < 0) {
          site.gated_next_layer = next;
          site.gated_ram = ram;
          site.gated_prefer_bounce = prefer_bounce_upload;
          site.gated_pool_weight = prefill_upload_weight;
          site.gated_pool_count.assign(site.pools.size(), 0);
        }
        site.gated_prefetch.push_back({expert, block, bytes});
        continue;
      }
      ++prefetched;
    }
    prefetched += (int)site.gated_prefetch.size();
  }
  // Preserve the native prefill-to-decode retention signal without cleaning
  // the unrelated active-layer pool while graph weights are in flight.
  ram->stamp_prefill_demand(e, site.layer, scratch->expert_freq);
  const auto done = std::chrono::steady_clock::now();
  const auto ms = [](auto a, auto b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  if (g.decode_mode) {
    auto &st = g_v41_decode_lane_stats;
    ++st.layers;
    st.misses += (uint64_t)misses;
    st.node_route_ms += ms(start, routed);
    st.node_upload_ms += ms(routed, uploaded);
    st.node_payload_ms += ms(uploaded, done);
  }
  if (profile_tags) {
    const uint64_t now_ns = v41_profile_steady_ns();
    LOG_INFO("[DSV41-MERGE-TAG] pos=%d layer=%d early_submit=%d cpu_experts=%zu cpu_jobs=%d "
             "route_ns=%llu snapshot_ns=%llu batch_ns=%llu classified_ns=%llu submit_ns=%llu "
             "loop_done_ns=%llu done_ns=%llu\n",
             tag_pos, site.layer, early_cpu_submit ? 1 : 0, site.cpu_experts.size(),
             site.cpu_experts.empty() ? 0 : 1,
             (unsigned long long)tag_route_ns, (unsigned long long)tag_snapshot_ns,
             (unsigned long long)tag_batch_ns, (unsigned long long)tag_classified_ns,
             (unsigned long long)tag_submit_ns, (unsigned long long)tag_loop_done_ns,
             (unsigned long long)now_ns);
  }
  if (e.dsv41_decode_prefetch_predict && g.decode_mode && site.S == 1) {
    const auto &tl = e.dsv41_decode_prefetch_layers;
    if (std::find(tl.begin(), tl.end(), site.layer) != tl.end()) {
      for (int expert = 0; expert < c.n_experts; ++expert) {
        if (!scratch->expert_freq[(size_t)expert]) continue;
        const char *kind = "other";
        int gpu = -1;
        if (cpu_routed[(size_t)expert]) {
          kind = "cpu";
        } else if (pending_locations[(size_t)expert]) {
          kind = "upload";
          gpu = pending_locations[(size_t)expert]->gpu_id;
        } else if (held_locations[(size_t)expert]) {
          kind = "resident";
          gpu = held_locations[(size_t)expert]->gpu_id;
        }
        LOG_INFO("[DSV41-PROUTE] pos=%d layer=%d expert=%d kind=%s gpu=%d\n",
                 tag_pos, site.layer, expert, kind, gpu);
      }
    }
  }
  Logger::instance().log(g.decode_mode ? LogLevel::DEBUG : LogLevel::INFO,
           "[DSV41-CACHE-MOE] layer=%d tokens=%d held=%zu misses=%d "
           "staged=%d cpu_spill=%zu deferred=%zu round_capacity=%d helper_slots=%d "
           "route_ms=%.3f upload_ms=%.3f payload_ms=%.3f prefetched=%d "
           "graph-owned expert bytes=0\n",
           site.layer, site.S, site.holds.size(), misses, staged_misses,
           site.cpu_experts.size(), site.deferred.size(), site.round_capacity, site.helper.slots,
           ms(start, routed), ms(routed, uploaded), ms(uploaded, done), prefetched);
}

// One extra prefill round of a layer. Its input depends on the previous round's kernels, so that round's slots can be
// reused: release them, upload the next batch of deferred experts into the graph GPU's slots of this layer and write
// the routes [2 * topk, S] (slot id or -1, weight) this round computes. With a helper GPU the batch is shared: its
// experts go into the helper staging over its own link at the same time, and the output is [4 * topk, S].
void v41_prefill_round_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith) return;
  auto &rn = *static_cast<V41CacheMoeSite::RoundNode *>(ud);
  auto &site = *rn.site;
  auto &g = *site.g;
  const auto &c = g.engine->model_file.architecture_config;
  RAMSafetyManager *ram = nullptr;
  LockFreePrefetcher *prefetch = nullptr;
  LayerScratch *scratch = nullptr;
  if (!deepseek_v41_graph_runtime(*g.engine, ram, prefetch, scratch) || !ram->vram_cache)
    throw std::runtime_error("DeepSeek prefill round needs bound VRAM slot pools");
  auto *topo = ram->vram_cache;
  const V41CachePool *pool = nullptr;
  for (const auto &p : site.pools)
    if (p.backend == g.cuda && !p.shared_dynamic) pool = &p;
  if (!pool) throw std::runtime_error("DeepSeek prefill round has no graph-GPU slot pool");
  std::vector<int> physical((size_t)c.n_experts, -1);
  std::vector<int> helper_slot((size_t)c.n_experts, -1);
  const size_t total = (size_t)(site.round_capacity + site.helper.slots);
  const size_t take = std::min(site.deferred.size() - site.deferred_next, total);
  // The helper takes up to half of the batch (its own PCIe link loads it in parallel), at least what exceeds the
  // graph GPU's round capacity, capped by its staging slots; from the end of the batch (the least routed experts).
  const size_t over_graph = take > (size_t)site.round_capacity ? take - (size_t)site.round_capacity : 0;
  const size_t on_helper = std::min<size_t>((size_t)site.helper.slots, std::max(over_graph, take / 2));
  const size_t on_graph = take - on_helper;
  // Only the graph GPU's holds are released here: the round node waits for the graph GPU's first pass alone, and the
  // other GPU's first pass may still read its slots. Those holds retire at the prefetch gate or the next route node.
  if (take) {
    size_t kept = 0;
    for (auto &h : site.holds) {
      bool remote_slot = false;
      int unused = -1;
      for (const auto &p : site.pools)
        if (p.backend != g.cuda && v41_cache_pool_slot(p, h.ptr, unused)) remote_slot = true;
      if (remote_slot) site.holds[kept++] = h;
      else h.topo->release_hold(h.layer, h.expert, h.ptr, false);
    }
    site.holds.resize(kept);
  }
  cudaStream_t helper_stream = nullptr;
  if (on_helper) {
    for (const auto &dev : topo->devices)
      if (dev.id == site.helper.device) helper_stream = dev.copy_stream;
    int previous = 0;
    cudaGetDevice(&previous);
    cudaSetDevice(site.helper.device);
    bool ok = helper_stream != nullptr;
    for (size_t i = 0; ok && i < on_helper; ++i) {
      const size_t at = site.deferred_next + on_graph + i;
      auto *block = site.deferred_pins[at];
      const size_t bytes = block && block->slab_buffer
          ? block->gate_proj.meta.size_bytes + block->up_proj.meta.size_bytes + block->down_proj.meta.size_bytes : 0;
      if (block && block->write_pending_inflight &&
          cudaStreamWaitEvent(helper_stream, block->pending_write_event, 0) != cudaSuccess) {
        cudaGetLastError();
        ok = false;
        break;
      }
      ok = bytes && bytes <= site.helper.stride &&
           cudaMemcpyAsync(site.helper.base + i * site.helper.stride, block->slab_buffer, bytes,
                           cudaMemcpyHostToDevice, helper_stream) == cudaSuccess;
      helper_slot[(size_t)site.deferred[at]] = (int)i;
    }
    cudaSetDevice(previous);
    if (!ok) throw std::runtime_error("DeepSeek prefill round could not load the helper GPU, layer " +
                                      std::to_string(site.layer));
  }
  for (size_t i = 0; i < on_graph; ++i) {
    const int expert = site.deferred[site.deferred_next];
    auto *block = site.deferred_pins[site.deferred_next];
    if (!block || !block->slab_buffer)
      throw std::runtime_error("DeepSeek prefill round lost a pinned DDR expert");
    const size_t bytes = block->gate_proj.meta.size_bytes + block->up_proj.meta.size_bytes +
                         block->down_proj.meta.size_bytes;
    {
      std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
      const cudaEvent_t src_ev =
          block->write_pending_inflight ? block->pending_write_event : nullptr;
      auto *loc = topo->find_expert(site.layer, expert);
      if (!loc || !loc->device_ptr)
        loc = topo->upload_expert(site.layer, expert, block->slab_buffer, bytes,
                                  pool->device, false, false, UINT32_MAX,
                                  ExpertUploadSource::Other, -1, false, false,
                                  src_ev);
      else if (!v41_cache_pool_matches_location(*pool, *loc, site.layer, *topo))
        loc = topo->upload_expert_replica(site.layer, expert, block->slab_buffer, bytes,
                                          pool->device, src_ev);
      if (!loc || !loc->device_ptr || !loc->upload_ready || loc->gpu_id != pool->device) {
        LOG_ERROR("[DSV41-PREFILL-ROUND] layer=%d expert=%d target_gpu=%d location=%d ready=%d has_pointer=%d\n",
                  site.layer, expert, pool->device, loc ? loc->gpu_id : -1,
                  loc && loc->upload_ready, loc && loc->device_ptr);
        throw std::runtime_error("DeepSeek prefill round could not stage layer " + std::to_string(site.layer) +
                                 " expert " + std::to_string(expert));
      }
      if (!topo->hold_for_compute(site.layer, expert, loc->device_ptr, false))
        throw std::runtime_error("DeepSeek prefill round could not stage layer " + std::to_string(site.layer) +
                                 " expert " + std::to_string(expert));
      site.holds.push_back({topo, site.layer, expert, loc->device_ptr});
      if (!v41_cache_pool_slot(*pool, loc->device_ptr, physical[(size_t)expert]))
        throw std::runtime_error("DeepSeek prefill round slot is outside the graph-GPU pool");
    }
    ram->ram_unpin(*block);
    site.deferred_pins[site.deferred_next] = nullptr;
    ++site.deferred_next;
  }
  if (on_helper) {
    if (cudaStreamSynchronize(helper_stream) != cudaSuccess)
      throw std::runtime_error("DeepSeek prefill helper upload failed, layer " + std::to_string(site.layer));
    for (size_t i = 0; i < on_helper; ++i) {
      ram->ram_unpin(*site.deferred_pins[site.deferred_next]);
      site.deferred_pins[site.deferred_next] = nullptr;
      ++site.deferred_next;
    }
  }
  if (rn.round + 1 == site.rounds && site.deferred_next < site.deferred.size())
    throw std::runtime_error("DeepSeek prefill rounds left experts uncomputed at layer " + std::to_string(site.layer));
  float *out = static_cast<float *>(dst->data);
  const size_t width = (size_t)dst->ne[0];  // [ids, weights] for the graph pool, then for the helper if there is one
  for (int t = 0; t < site.S; ++t)
    for (int k = 0; k < c.topk; ++k) {
      const size_t flat = (size_t)t * c.topk + k;
      const int expert = scratch->tok_topk_ids[flat];
      const int slot = physical[(size_t)expert];
      out[(size_t)t * width + k] = (float)slot;
      out[(size_t)t * width + c.topk + k] = slot >= 0 ? scratch->tok_topk_weights[flat] : 0.0f;
      if (width > (size_t)(2 * c.topk)) {
        const int helper = helper_slot[(size_t)expert];
        out[(size_t)t * width + 2 * c.topk + k] = (float)helper;
        out[(size_t)t * width + 3 * c.topk + k] = helper >= 0 ? scratch->tok_topk_weights[flat] : 0.0f;
      }
    }
}

// Expert types whose batched CUDA MUL_MAT_ID takes the MMQ path, which skips negative ids (patches/ggml 0006).
bool v41_type_skips_masked_routes(int type) {
  switch (type) {
  case GGML_TYPE_Q4_0: case GGML_TYPE_Q8_0: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
  case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XXS:
  case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS:
  case GGML_TYPE_IQ4_NL: return true;
  default: return false;
  }
}

void v41_cache_cpu_merge_node(ggml_tensor *dst, int ith, int, void *ud) {
  if (ith) return;
  auto &site = *static_cast<V41CacheMoeSite *>(ud);
  double wait_ms = 0.0;
  if (site.cpu_job.valid()) {
    const auto wait_begin = std::chrono::steady_clock::now();
    site.cpu_job.get();
    wait_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wait_begin).count();
  if (!site.cpu_cold_prefill) {
    v41_count_lane_job(site);
    g_v41_decode_lane_stats.merge_wait_ms += wait_ms;
  }
  Logger::instance().log(site.cpu_cold_prefill ? LogLevel::INFO : LogLevel::DEBUG,
           "[DSV41-CACHE-MOE-CPU] layer=%d mode=%s cold=%zu ggml_grouped=%zu "
           "quant_grouped=%zu scalar=%zu worker_ms=%.3f merge_wait_ms=%.3f\n",
           site.layer, site.cpu_cold_prefill ? "prefill-batched" : "decode",
           site.cpu_experts.size(),
           site.cpu_ggml_grouped_experts, site.cpu_quant_grouped_experts,
           site.cpu_scalar_experts, site.cpu_job_ms, wait_ms);
  }
  const ggml_tensor *src = dst->src[0];
  if (!src) throw std::runtime_error("DeepSeek CPU cold-lane merge is missing GPU output");
  const size_t bytes = ggml_nbytes(dst);
  if (bytes != ggml_nbytes(src) || !site.cpu_output_data ||
      bytes % sizeof(float) != 0)
    throw std::runtime_error("DeepSeek CPU cold-lane merge tensor size mismatch");
  const size_t graph_elements =
      static_cast<size_t>(ggml_nelements(dst));
  const size_t merge_elements =
      zeromoe::deepseek_graph::cpu_merge_element_count(
          site.cpu_cold_prefill, graph_elements, site.cpu_output_elements);
  if (graph_elements != bytes / sizeof(float) ||
      merge_elements != graph_elements ||
      site.cpu_output_elements != graph_elements)
    throw std::runtime_error(
        "DeepSeek CPU cold-lane merge output element count mismatch");
  std::memcpy(dst->data, src->data, bytes);
  auto *out = static_cast<float *>(dst->data);
  for (size_t i = 0; i < merge_elements; ++i)
    out[i] += site.cpu_output_data[i];

  // This merge node is the completion boundary for this layer's GPU and CPU
  // expert branches. The graph owns one site per layer, so retaining every
  // site's compute holds until the whole prompt finishes makes the shared
  // compact dynamic pool unusable after its first 128 uploads. Release this
  // layer's holds now: its output is materialized, and later layers may reuse
  // those preallocated LRU slots without moving or reallocating tensor data.
  const size_t released_holds = site.holds.size();
  site.release();
  Logger::instance().log(site.cpu_cold_prefill ? LogLevel::INFO : LogLevel::DEBUG,
           "[DSV41-CACHE-MOE-RELEASE] layer=%d cpu_prefill=%d merge_elements=%zu released=%zu slot holds after merged output; shared dynamic slots are reusable\n",
           site.layer, site.cpu_cold_prefill ? 1 : 0, merge_elements,
           released_holds);
}

bool v41_lane_merge_enqueue(const ggml_tensor *node, void *stream, void *user) {
  auto *site = static_cast<V41CacheMoeSite::MergeOp *>(user)->site;
  const ggml_tensor *gpu = node->src[0];
  if (site && site->g && site->g->decode_mode &&
      site->g->engine->dsv41_decode_profile_tags) {
    LOG_INFO("[DSV41-MERGE-ENQUEUE] pos=%d layer=%d enqueue_ns=%llu\n",
             site->decode_pos ? *site->decode_pos : -1, site->layer,
             (unsigned long long)v41_profile_steady_ns());
  }
  return site && site->lane_out_host && site->lane_flag_host && gpu && gpu->type == GGML_TYPE_F32 &&
         ggml_is_contiguous(gpu) && (size_t)ggml_nelements(gpu) == site->lane_out_elements &&
         dsv41_lane_merge_launch(static_cast<const float *>(gpu->data), static_cast<float *>(node->data),
                                 site->lane_out_host, site->lane_flag_host, site->lane_out_elements, stream);
}

bool v41_payload_mapped_copy(const ggml_tensor *node, void *stream, void *user) {
  auto &po = *static_cast<V41CacheMoeSite::PayloadOp *>(user);
  return po.site && po.site->payload_host &&
         dsv41_copy_mapped_launch(po.site->payload_host, static_cast<float *>(node->data), po.site->payload_floats, stream);
}
// Runs in the graph GPU's split right after the layer's normed FFN input x3 is
// queued. Record an event on that stream, then queue the GPU1 copy on GPU1's
// own stream before the route node queues expert uploads, so critical-path
// copies do not sit behind hundreds of prefetched expert H2Ds.
bool v41_x3_peer_copy(const ggml_tensor *node, void *stream, void *user) {
  auto &x = *static_cast<V41CacheMoeSite::X3PeerCopy *>(user);
  auto s0 = static_cast<cudaStream_t>(stream);
  if (!x.src || !x.dst || !x.src->data || !x.dst->data || !x.dst_backend || !x.ev || !s0)
    return false;
  int prev = 0;
  if (cudaGetDevice(&prev) != cudaSuccess) return false;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(s0, &cap);
  const bool capturing = cap == cudaStreamCaptureStatusActive;
  cudaError_t err = cudaEventRecordWithFlags(x.ev, s0, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
  cudaSetDevice(prev);
  if (err != cudaSuccess) { cudaGetLastError(); return false; }
  if (x.host && !x.slice_ev.empty() && !capturing) {
    x.pending = true;  // queued by this layer's route node
    return true;
  }
  return v41_x3_issue(x, capturing);
}
bool v41_x3_issue(V41CacheMoeSite::X3PeerCopy &x, bool capturing) {
  int prev = 0;
  if (cudaGetDevice(&prev) != cudaSuccess) return false;
  const cudaStreamCaptureStatus cap = capturing ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
  cudaError_t err = cudaSuccess;
  cudaSetDevice(x.dst_dev);
  cudaStream_t s1 = zeromoe_ggml_backend_cuda_get_stream(x.dst_backend);
  if (!s1) { cudaSetDevice(prev); return false; }
  err = cudaStreamWaitEvent(s1, x.ev, cap == cudaStreamCaptureStatusActive
                                            ? cudaEventWaitExternal : cudaEventWaitDefault);
  if (err == cudaSuccess && x.host && !x.slice_ev.empty() && x.done) {
    // One non-blocking stream per device for each direction, shared by all layers (each layer's copy is ordered
    // after the previous layer's through the graph).
    static cudaStream_t down[16] = {}, up[16] = {};
    auto stream_for = [](cudaStream_t *tab, int dev) -> cudaStream_t {
      if (dev < 0 || dev >= 16) return nullptr;
      if (!tab[dev]) {
        cudaSetDevice(dev);
        if (cudaStreamCreateWithFlags(&tab[dev], cudaStreamNonBlocking) != cudaSuccess) { cudaGetLastError(); tab[dev] = nullptr; }
      }
      return tab[dev];
    };
    cudaStream_t sd = stream_for(down, x.src_dev), su = stream_for(up, x.dst_dev);
    const unsigned rec = cap == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault;
    const unsigned wait = cap == cudaStreamCaptureStatusActive ? cudaEventWaitExternal : cudaEventWaitDefault;
    err = sd && su ? cudaSuccess : cudaErrorInvalidResourceHandle;
    // dst (shared by all layers) may still be read by the previous layer's work on the receiving GPU's stream.
    if (err == cudaSuccess) err = cudaEventRecordWithFlags(x.done, s1, rec);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(su, x.done, wait);
    cudaSetDevice(x.src_dev);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(sd, x.ev, wait);
    const size_t n = x.bytes / sizeof(float), parts = x.slice_ev.size();
    const auto *src = static_cast<const float *>(x.src->data);
    auto *dst = static_cast<float *>(x.dst->data);
    for (size_t i = 0; err == cudaSuccess && i < parts; ++i) {
      const size_t lo = n * i / parts, hi = n * (i + 1) / parts;
      cudaSetDevice(x.src_dev);
      err = cudaMemcpyAsync(x.host + lo, src + lo, (hi - lo) * sizeof(float), cudaMemcpyDeviceToHost, sd);
      if (err == cudaSuccess) err = cudaEventRecordWithFlags(x.slice_ev[i], sd, rec);
      cudaSetDevice(x.dst_dev);
      if (err == cudaSuccess) err = cudaStreamWaitEvent(su, x.slice_ev[i], wait);
      if (err == cudaSuccess)
        err = cudaMemcpyAsync(dst + lo, x.host + lo, (hi - lo) * sizeof(float), cudaMemcpyHostToDevice, su);
    }
    cudaSetDevice(x.dst_dev);
    if (err == cudaSuccess) err = cudaEventRecordWithFlags(x.done, su, rec);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(s1, x.done, wait);
  } else if (err == cudaSuccess) {
    err = cudaMemcpyPeerAsync(x.dst->data, x.dst_dev, x.src->data, x.src_dev,
                              x.bytes, s1);
  }
  if (err == cudaSuccess && x.done) {
    err = cudaEventRecordWithFlags(x.done, s1, cap == cudaStreamCaptureStatusActive
                                                 ? cudaEventRecordExternal : cudaEventRecordDefault);
    if (err == cudaSuccess) {
      const unsigned wait_flags = cap == cudaStreamCaptureStatusActive
                                      ? cudaEventWaitExternal : cudaEventWaitDefault;
      if (x.copy_src) {
        cudaSetDevice(x.src_dev);
        if (cudaStreamWaitEvent(x.copy_src, x.done, wait_flags) != cudaSuccess)
          cudaGetLastError();
      }
      if (x.copy_dst) {
        cudaSetDevice(x.dst_dev);
        if (cudaStreamWaitEvent(x.copy_dst, x.done, wait_flags) != cudaSuccess)
          cudaGetLastError();
      }
    }
  }
  cudaSetDevice(prev);
  if (err != cudaSuccess) { cudaGetLastError(); return false; }
  return true;
}
bool v41_prefetch_gate(const ggml_tensor *node, void *stream, void *user) {
  auto *gate = static_cast<V41CacheMoeSite::PrefetchGateOp *>(user);
  auto *site = gate ? gate->site : nullptr;
  if (!site || !gate->ev) return true;
  int prev = 0;
  if (cudaGetDevice(&prev) != cudaSuccess) return true;
  auto s0 = static_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(s0, &cap);
  const bool capturing = cap == cudaStreamCaptureStatusActive;
  cudaError_t err = cudaEventRecordWithFlags(gate->ev, s0,
      capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
  if (err == cudaSuccess) {
    for (const auto &[dev, cs] : site->prefetch_copy_streams) {
      if (!cs) continue;
      cudaSetDevice(dev);
      if (cudaStreamWaitEvent(cs, gate->ev, capturing ? cudaEventWaitExternal : cudaEventWaitDefault) != cudaSuccess)
        cudaGetLastError();
    }
  } else {
    cudaGetLastError();
  }
  auto *ram = site->gated_ram;
  auto *topo = ram ? ram->vram_cache : nullptr;
  const int next = site->gated_next_layer;
  if (topo && next >= 0 && !site->gated_prefetch.empty() && !site->pools.empty()) {
    // The FFN merge of this layer is queued ahead of gate->ev, and the copy streams wait on it, so the slots this
    // layer staged are free for the next layer's uploads from here on instead of from its route node.
    site->release();
    if (site->gated_pool_count.size() != site->pools.size())
      site->gated_pool_count.assign(site->pools.size(), 0);
    if (site->gated_pool_weight.size() != site->pools.size())
      site->gated_pool_weight.assign(site->pools.size(), 1.0);
    std::vector<int> order(site->pools.size());
    for (auto &item : site->gated_prefetch) {
      if (!item.block || !item.block->slab_buffer) continue;
      for (size_t b = 0; b < site->pools.size(); ++b) order[b] = (int)b;
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const double ra = (double)(site->gated_pool_count[(size_t)a] + 1) /
                          site->gated_pool_weight[(size_t)a];
        const double rb = (double)(site->gated_pool_count[(size_t)b] + 1) /
                          site->gated_pool_weight[(size_t)b];
        return ra < rb;
      });
      ExpertLocation *loc = nullptr;
      for (int b : order) {
        {
          std::lock_guard<std::recursive_mutex> cache_lock(topo->cache_mutex);
          if (topo->lookup_expert_slot_any_state(next, item.expert)) { loc = nullptr; break; }
          loc = topo->upload_expert_async(next, item.expert, item.block->slab_buffer, item.bytes,
                                          site->pools[(size_t)b].device,
                                          item.block->slab_pinned, site->gated_prefer_bounce,
                                          false, UINT32_MAX,
                                          ExpertUploadSource::PrefillPrefetch, -1,
                                          (item.block->write_pending_inflight
                                               ? item.block->pending_write_event
                                               : nullptr));
        }
        if (loc) { ++site->gated_pool_count[(size_t)b]; break; }
      }
    }
  }
  site->gated_prefetch.clear();
  site->gated_ram = nullptr;
  site->gated_next_layer = -1;
  cudaSetDevice(prev);
  return true;
}
// Device-op marker: the stream waits for an event recorded by a host node earlier in the graph (pre-staged copies).
bool v41_wait_event(const ggml_tensor *, void *stream, void *user) {
  auto &w = *static_cast<V41CacheMoeSite::WaitOp *>(user);
  auto s = static_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(s, &cap);
  return w.ev && cudaStreamWaitEvent(s, w.ev, cap == cudaStreamCaptureStatusActive
                                                  ? cudaEventWaitExternal : cudaEventWaitDefault) == cudaSuccess;
}
bool v41_xfer_send(const ggml_tensor *node, void *stream, void *user) {
  auto &x = *static_cast<V41CacheMoeSite::Xfer *>(user);
  auto s = static_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(s, &cap);
  if (!x.host || !node->src[2] || !node->src[2]->data || x.bytes % sizeof(float) != 0) return false;
  const unsigned flags = cap == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault;
  const auto *src = static_cast<const float *>(node->src[2]->data);
  const size_t n = x.bytes / sizeof(float);
  if (x.slice_ev.empty())
    return dsv41_copy_device_to_mapped_launch(src, x.host, n, s) &&
           cudaEventRecordWithFlags(x.ev, s, flags) == cudaSuccess;
  const size_t parts = x.slice_ev.size();
  for (size_t i = 0; i < parts; ++i) {
    const size_t lo = n * i / parts, hi = n * (i + 1) / parts;
    if (!dsv41_copy_device_to_mapped_launch(src + lo, x.host + lo, hi - lo, s) ||
        cudaEventRecordWithFlags(x.slice_ev[i], s, flags) != cudaSuccess)
      return false;
  }
  return true;
}
bool v41_xfer_recv(const ggml_tensor *node, void *stream, void *user) {
  auto &x = *static_cast<V41CacheMoeSite::Xfer *>(user);
  auto s = static_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(s, &cap);
  if (!x.host || !node->data || x.bytes % sizeof(float) != 0) return false;
  const unsigned flags = cap == cudaStreamCaptureStatusActive ? cudaEventWaitExternal : cudaEventWaitDefault;
  auto *dst = static_cast<float *>(node->data);
  const size_t n = x.bytes / sizeof(float);
  if (x.slice_ev.empty())
    return cudaStreamWaitEvent(s, x.ev, flags) == cudaSuccess && dsv41_copy_mapped_launch(x.host, dst, n, s);
  const size_t parts = x.slice_ev.size();
  for (size_t i = 0; i < parts; ++i) {
    const size_t lo = n * i / parts, hi = n * (i + 1) / parts;
    if (cudaStreamWaitEvent(s, x.slice_ev[i], flags) != cudaSuccess ||
        !dsv41_copy_mapped_launch(x.host + lo, dst + lo, hi - lo, s))
      return false;
  }
  return true;
}
// A CUDA-backend marker (patches/ggml-host-node/0001): CPY of a dummy leaf into
// a graph-allocated output; `dep` is a formal source that orders it.
// The send marker writes nothing into its own output (it copies dep to host memory), so it gets a 1-element
// output: nothing consumes it, and a [D, S] one would stay allocated for the whole prefill graph.
ggml_tensor *v41_xfer_marker(FullGraph &g, zeromoe::graph::CudaDeviceOpContext &op,
                             ggml_tensor *dep, ggml_backend_t backend, const char *name, int layer,
                             bool full_output = true) {
  auto *dst = full_output ? ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, g.D, g.S)
                          : ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 1);
  auto *dummy = ggml_dup_tensor(g.ctx, dst);
  ggml_backend_sched_set_tensor_backend(g.sched, dummy, backend);
  auto *m = ggml_cpy(g.ctx, dummy, dst);
  m->extra = &op;
  m->src[2] = dep;
  ggml_set_name(m, (std::string(name) + std::to_string(layer)).c_str());
  ggml_backend_sched_set_tensor_backend(g.sched, m, backend);
  return m;
}

// The decode router runs on the GPU unless something needs the host router:
// a CPU expert lane (needs the normed input on the host), hash/group
// routing, another gating function, or the pilot predictors that live in
// MoeRouterService::route.
bool v41_decode_gpu_router_ok(const FullGraph &g) {
  const auto &c = g.engine->model_file.architecture_config;
  const auto &tun = zeromoe::graphsettings::active_settings().tun;
  // Prefill too (any S) when no CPU expert lane is configured for it, and
  // multi-token decode (verify) passes of up to kV41MaxVerifyTokens tokens.
  return (g.decode_mode ? g.S >= 1 && g.S <= kV41MaxVerifyTokens : g.S >= 1) &&
         // A prefill CPU lane reads the host router's scratch. A decode CPU lane (S=1) takes the GPU-normed
         // input from the route node's third argument instead.
         (g.decode_mode || !zeromoe::deepseek_graph::use_cpu_cold_graph(
             g.decode_mode, g.S, tun.cache_moe_cpu_cold.value != 0,
             tun.cache_moe_cpu_cold_decode.value != 0)) &&
         c.gating_func == GatingFunc::SqrtSoftplus && c.hash_layer_count == 0 &&
         c.expert_group_count <= 1 && tun.pilot_k.value == 0 &&
         tun.pilot_cold_k.value == 0 && !v41_native_f32();
}

// Graph-GPU staging of the pre-staged round: one buffer for all layers, sized for `slots` experts of the smallest
// layer stride; a layer with a larger stride gets fewer slots.
static size_t v41_gstage_bytes(const GpuTopology &topo, int slots) {
  size_t smallest = 0;
  for (size_t b : topo.expert_layer_slab_bytes)
    if (b && (!smallest || b < smallest)) smallest = b;
  return (size_t)std::max(slots, 0) * smallest;
}
static int v41_gstage_slots(const GpuTopology &topo, int slots, int layer) {
  if (layer < 0 || (size_t)layer >= topo.expert_layer_slab_bytes.size()) return 0;
  const size_t stride = topo.expert_layer_slab_bytes[(size_t)layer];
  return stride ? (int)std::min<size_t>((size_t)std::max(slots, 0), v41_gstage_bytes(topo, slots) / stride) : 0;
}

static int v41_prefill_rounds_needed(int overflow, int slots_per_round,
                                      int fallback_rounds) {
  if (overflow <= 0) return 0;
  return slots_per_round > 0
      ? (overflow + slots_per_round - 1) / slots_per_round
      : fallback_rounds;
}

// More rounds than configured are slower but still exact, so small caches get them instead of failing after a long load.
// Past the setting's own maximum the graph would outgrow its node budget.
static void v41_check_prefill_rounds(int layer, int needed, int configured) {
  constexpr int kMaxRounds = 32;  // the clamp of deepseek_prefill_expert_rounds
  if (needed > kMaxRounds)
    throw std::runtime_error("DeepSeek prefill layer " + std::to_string(layer) + " needs " + std::to_string(needed) +
                             " GPU expert rounds, more than the maximum of " + std::to_string(kMaxRounds) +
                             "; give the expert cache more VRAM slots");
  static bool warned = false;
  if (needed > configured && !warned) {
    warned = true;
    LOG_WARN("[DSV41-CACHE-MOE] prefill needs %d GPU expert rounds at layer %d, more than deepseek_prefill_expert_rounds = %d; "
             "using them (slower prefill, the expert cache has few free slots)\n", needed, layer, configured);
  }
}

ggml_tensor *build_v41_cache_moe(FullGraph &g, ggml_tensor *cur, int layer,
                                 const int *token_ids,
                                 const int *decode_pos = nullptr,
                                 int shared_batch_rows = 0) {
  const auto &c = g.engine->model_file.architecture_config;
  auto &topo = g.engine->gpu->topology;
  if ((!topo.expert_compact_layout && !topo.expert_slab_size) || c.topk <= 0) {
    LOG_ERROR("[DSV41-CACHE-MOE] layer=%d unsupported pool layout compact=%d stride=%zu topk=%d\n",
              layer, topo.expert_compact_layout ? 1 : 0,
              topo.expert_slab_size, c.topk);
    return nullptr;
  }


  size_t gb = 0, ub = 0, db = 0;
  const GGUFTensor *gm = nullptr, *um = nullptr, *dm = nullptr;
  if (!g.engine->expert_geometry_for(layer, 0, gb, ub, db, gm, um, dm)) {
    LOG_ERROR("[DSV41-CACHE-MOE] layer=%d expert geometry unavailable\n", layer);
    return nullptr;
  }
  for (int expert = 1; expert < c.n_experts; ++expert) {
    size_t gx, ux, dx;
    const GGUFTensor *gt, *ut, *dt;
    if (!g.engine->expert_geometry_for(layer, expert, gx, ux, dx, gt, ut, dt) ||
        gx != gb || ux != ub || dx != db || gt->type != gm->type ||
        ut->type != um->type || dt->type != dm->type) {
      LOG_ERROR("[DSV41-CACHE-MOE] layer=%d expert %d has mixed geometry\n",
                layer, expert);
      return nullptr;
    }
  }
  if (gb > std::numeric_limits<size_t>::max() - ub ||
      gb + ub > std::numeric_limits<size_t>::max() - db) {
    LOG_ERROR("[DSV41-CACHE-MOE] layer=%d expert byte geometry overflows size_t\n", layer);
    return nullptr;
  }
  const size_t required_bytes = gb + ub + db;
  auto site = std::make_unique<V41CacheMoeSite>();
  site->g = &g; site->layer = layer; site->tokens = token_ids;
  site->S = g.S;
  site->pos_base = g.pos_base;
  site->decode_pos = decode_pos;
  const bool cpu_cold_enabled =
      zeromoe::graphsettings::active_settings().tun.cache_moe_cpu_cold.value != 0;
  const bool cpu_cold_decode_enabled =
      zeromoe::graphsettings::active_settings().tun.cache_moe_cpu_cold_decode.value != 0;
  site->cpu_cold_prefill = !g.decode_mode && g.S > 1 && cpu_cold_enabled;
  site->cpu_cold_graph = zeromoe::deepseek_graph::use_cpu_cold_graph(
      g.decode_mode, g.S, cpu_cold_enabled, cpu_cold_decode_enabled);
  const char *reference_moe_env = std::getenv("ZEROMOE_DSV41_REFERENCE_MOE_REDUCTION");
  const bool reference_moe = (!g.decode_mode ||
                              std::getenv("ZEROMOE_DSV41_REFERENCE_MOE_DECODE")) &&
                             reference_moe_env &&
                             std::strcmp(reference_moe_env, "1") == 0;
  if (reference_moe && site->cpu_cold_graph) {
    LOG_ERROR("[DSV41-CACHE-MOE] reference reduction does not support a CPU expert lane\n");
    return nullptr;
  }
  if (reference_moe) {
    // Merging raw routes requires skipped slots to be zero, even for zero-weight routes or NaN dummy outputs.
    const auto batched_type_supported = [](int type) {
      return type != GGML_TYPE_IQ1_M && v41_type_skips_masked_routes(type);
    };
    site->reference_skip_inactive = v41_native_f32() ||
        (g.S == 1 && mmid_negative_skip_available()) ||
        (g.S > 1 && mmid_negative_skip_available() && mmid_negative_skip_batched_available() &&
         batched_type_supported((int)gm->type) && batched_type_supported((int)um->type) &&
         batched_type_supported((int)dm->type));
    if (!site->reference_skip_inactive) {
      LOG_ERROR("[DSV41-CACHE-MOE] reference reduction requires safe inactive expert routes\n");
      return nullptr;
    }
  }
  // The deferred rounds already route this way (mmid_inactive_route_id below); the first pass used valid
  // same-layer dummies with weight 0, so each pool's branch ran a full S x top-k expert pass.
  site->prefill_skip_masked = !g.decode_mode && g.S > 1 && mmid_inactive_route_id(false, true) == -1 &&
      v41_type_skips_masked_routes((int)gm->type) && v41_type_skips_masked_routes((int)um->type) &&
      v41_type_skips_masked_routes((int)dm->type);
  for (int vi : topo.vault_gpus) {
    auto &dev = topo.devices[(size_t)vi];
    if (!dev.expert_cache_pool) continue;
    ggml_backend_t backend = dev.id == g.device ? g.cuda : g.gpu1;
    if (!backend) {
      LOG_ERROR("[DSV41-CACHE-MOE] layer=%d missing backend for GPU %d\n",
                layer, dev.id);
      return nullptr;
    }
    auto marker = ggml_backend_alloc_buffer(backend, 256);
    if (!marker) return nullptr;
    g.gpu1_buffers.push_back(marker); // marker only; the topology owns the pool
    ggml_backend_buffer_set_usage(marker, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (topo.expert_size_class_layout) {
      const int pool_id = topo.expert_pool_for_layer(layer);
      std::vector<const ExpertLocation *> slots;
      for (const auto &loc : topo.expert_vram_cache)
        if (loc.gpu_id == dev.id && loc.pool_id == pool_id)
          slots.push_back(&loc);
      if (pool_id < 0 || slots.empty()) {
        LOG_ERROR("[DSV41-CACHE-MOE] layer=%d GPU=%d has no matching expert size pool\n",
                  layer, dev.id);
        return nullptr;
      }
      std::sort(slots.begin(), slots.end(), [](const auto *a, const auto *b) {
        return a->offset < b->offset;
      });
      const size_t base_offset = slots.front()->offset;
      const size_t stride = topo.expert_pool_strides[(size_t)pool_id];
      const size_t declared_stride = topo.expert_slot_stride_for_layer(layer);
      bool valid = stride >= required_bytes && stride == declared_stride &&
                   base_offset <= dev.expert_cache_size &&
                   slots.size() <= (dev.expert_cache_size - base_offset) / stride;
      for (size_t i = 0; valid && i < slots.size(); ++i) {
        const auto &slot = *slots[i];
        valid = slot.pool_id == pool_id && slot.size == stride &&
                i <= (std::numeric_limits<size_t>::max() - base_offset) / stride &&
                slot.offset == base_offset + i * stride &&
                slot.offset <= dev.expert_cache_size &&
                slot.size <= dev.expert_cache_size - slot.offset &&
                slot.device_ptr == dev.expert_cache_pool + slot.offset;
      }
      if (!valid) {
        LOG_ERROR("[DSV41-CACHE-MOE] size pool=%d layer=%d GPU=%d failed bounds/contiguity checks\n",
                  pool_id, layer, dev.id);
        return nullptr;
      }
      site->pools.push_back({dev.id, backend, marker,
          dev.expert_cache_pool + base_offset, stride, (int)slots.size(),
          false, pool_id});
    } else if (topo.expert_compact_layout) {
      std::vector<const ExpertLocation *> slots;
      for (const auto &loc : topo.expert_vram_cache)
        if (loc.gpu_id == dev.id && loc.pool_layer == layer)
          slots.push_back(&loc);
      if (!slots.empty()) {
        std::sort(slots.begin(), slots.end(), [](const auto *a, const auto *b) {
          return a->offset < b->offset;
        });
        const size_t base_offset = slots.front()->offset;
        const size_t stride = slots.front()->size;
        const size_t declared_stride =
            layer >= 0 && (size_t)layer < topo.expert_layer_slab_bytes.size()
                ? topo.expert_layer_slab_bytes[(size_t)layer]
                : 0;
        bool valid = stride >= required_bytes && stride != 0 &&
                     stride == declared_stride &&
                     base_offset <= dev.expert_cache_size &&
                     slots.size() <=
                         (dev.expert_cache_size - base_offset) / stride;
        for (size_t i = 0; valid && i < slots.size(); ++i) {
          const auto &slot = *slots[i];
          valid = slot.pool_layer == layer && slot.size == stride &&
                  i <= (std::numeric_limits<size_t>::max() - base_offset) / stride &&
                  slot.offset == base_offset + i * stride &&
                  slot.offset <= dev.expert_cache_size &&
                  slot.size <= dev.expert_cache_size - slot.offset &&
                  slot.device_ptr == dev.expert_cache_pool + slot.offset;
        }
        if (!valid) {
          LOG_ERROR("[DSV41-CACHE-MOE] compact layer=%d GPU=%d slot region failed bounds/contiguity checks\n",
                    layer, dev.id);
          return nullptr;
        }
        site->pools.push_back({dev.id, backend, marker,
            dev.expert_cache_pool + base_offset, stride, (int)slots.size(),
            false});
      }

      // The global-stride tail can be borrowed by any layer during prefill
      // and decode. It has its own GGML MUL_MAT_ID view because its slot
      // stride differs from the compact per-layer regions on this GPU.
      std::vector<const ExpertLocation *> dynamic_slots;
      for (const auto &loc : topo.expert_vram_cache)
        if (loc.gpu_id == dev.id && loc.pool_layer == -1)
          dynamic_slots.push_back(&loc);
      if (!dynamic_slots.empty()) {
        std::sort(dynamic_slots.begin(), dynamic_slots.end(),
                  [](const auto *a, const auto *b) {
                    return a->offset < b->offset;
                  });
        const size_t base_offset = dynamic_slots.front()->offset;
        const size_t stride = topo.expert_max_slab_size;
        bool valid = stride >= required_bytes && stride != 0 &&
                     base_offset <= dev.expert_cache_size &&
                     dynamic_slots.size() <=
                         (dev.expert_cache_size - base_offset) / stride;
        for (size_t i = 0; valid && i < dynamic_slots.size(); ++i) {
          const auto &slot = *dynamic_slots[i];
          valid = slot.pool_layer == -1 && slot.size == stride &&
                  i <= (std::numeric_limits<size_t>::max() - base_offset) / stride &&
                  slot.offset == base_offset + i * stride &&
                  slot.offset <= dev.expert_cache_size &&
                  slot.size <= dev.expert_cache_size - slot.offset &&
                  slot.device_ptr == dev.expert_cache_pool + slot.offset;
        }
        if (!valid) {
          LOG_ERROR("[DSV41-CACHE-MOE] layer=%d GPU=%d shared dynamic pool failed bounds/contiguity checks\n",
                    layer, dev.id);
          return nullptr;
        }
        site->pools.push_back({dev.id, backend, marker,
            dev.expert_cache_pool + base_offset, stride,
            (int)dynamic_slots.size(), true});
      }
    } else {
      if (topo.expert_slab_size == 0 ||
          dev.expert_cache_size < topo.expert_slab_size) continue;
      site->pools.push_back({dev.id, backend, marker, dev.expert_cache_pool,
          topo.expert_slab_size,
          int(dev.expert_cache_size / topo.expert_slab_size), false});
    }
  }
  if (site->pools.empty()) {
    LOG_ERROR("[DSV41-CACHE-MOE] layer=%d has no bindable GPU expert pool (vault GPUs=%zu)\n",
              layer, topo.vault_gpus.size());
    return nullptr;
  }
  auto *ptr = site.get();
  auto &sites = v41_sites_for(g);
  for (auto it = sites.rbegin(); it != sites.rend(); ++it)
    if (*it && (*it)->g == &g) { ptr->prev = it->get(); break; }
  sites.push_back(std::move(site));
  const std::string p = "blk." + std::to_string(layer) + ".";
  ggml_tensor *x = nullptr;
  ggml_tensor *reference_weights = nullptr;
  ggml_tensor *route_args[3] = {cur, nullptr, nullptr};
  int n_route_args = 1;
  if (v41_decode_gpu_router_ok(g)) {
    // The reference uses bias only for top-k selection and adds epsilon
    // to the unbiased weight sum, even when it is below the F16 floor.
    auto *nw = v41_weight(g, g.ctx, p + "ffn_norm.weight");
    auto *rw = v41_weight(g, g.ctx, p + "ffn_gate_inp.weight");
    ggml_tensor *bias = resident(*g.engine, p + "exp_probs_b.bias")
                            ? v41_weight(g, g.ctx, p + "exp_probs_b.bias") : nullptr;
    if (!nw || !rw) return nullptr;
    x = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, cur, c.eps), nw);
    const int router_prefix = g.dsv41_closure_prompt_end > 0 && !g.decode_mode && v41_closure_shape_pad()
        ? std::max(0, shared_batch_rows - g.S) : 0;
    auto *router_input = router_prefix > 0
        ? ggml_pad_ext(g.ctx, x, 0, 0, router_prefix, 0, 0, 0, 0, 0) : x;
    auto *router_logits = ggml_mul_mat(g.ctx, rw, router_input);
    if (router_prefix > 0)
      router_logits = v41_prefill_suffix(g.ctx, router_logits, g.S);
    auto *probs = ggml_sqrt(g.ctx, ggml_softplus(g.ctx, router_logits));
    auto *sel = bias ? ggml_add(g.ctx, probs, bias) : probs;
    auto *ids = ggml_argsort_top_k(g.ctx, sel, c.topk);
    const moe_routed::RouterSpec spec{
        .n_experts = c.n_experts, .topk = c.topk, .n_tokens = g.S,
        .weights_norm = c.expert_weights_norm && c.topk > 1,
        .weights_scale = c.expert_weights_scale, .weights_norm_epsilon = 1e-20f};
    auto *weights3 = moe_routed::route_weights(g.ctx, spec, probs, ids);
    auto *w = ggml_reshape_2d(g.ctx, weights3, c.topk, g.S);
    if (reference_moe)
      reference_weights = weights3;
    // Decode: ids (< 2^24, exact in F32) and weights in one tensor, one device-to-host copy per layer.
    // A/B 2026-11-23 (plain, 512 tokens, same tokens): 28.9 -> 29.3 / 29.2 tok/s.
    ptr->routes_packed = g.decode_mode;
    if (ptr->routes_packed) {
      route_args[0] = ggml_concat(g.ctx, ggml_cast(g.ctx, ggml_cont(g.ctx, ids), GGML_TYPE_F32), ggml_cont(g.ctx, w), 0);
      n_route_args = 1;
    } else {
      route_args[0] = ggml_cont(g.ctx, ids);
      route_args[1] = ggml_cont(g.ctx, w);
      n_route_args = 2;
    }
    if (g.decode_mode && ptr->cpu_cold_graph) {  // the CPU lane needs the normed FFN input on the host
      route_args[n_route_args] = ggml_cont(g.ctx, x);
      ++n_route_args;
    }
    // Batch prefill: the next layer's router on this layer's FFN input
    // predicts which experts it will need; the cache step prefetches those.
    if (!g.decode_mode && g.S >= 512 && layer + 1 < g.dsv41_layer_hi) {
      const std::string q = "blk." + std::to_string(layer + 1) + ".";
      auto *nw1 = v41_weight(g, g.ctx, q + "ffn_norm.weight");
      auto *rw1 = v41_weight(g, g.ctx, q + "ffn_gate_inp.weight");
      ggml_tensor *b1 = resident(*g.engine, q + "exp_probs_b.bias")
                            ? v41_weight(g, g.ctx, q + "exp_probs_b.bias") : nullptr;
      if (nw1 && rw1) {
        auto *px = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, cur, c.eps), nw1);
        auto *pp = ggml_sqrt(g.ctx, ggml_softplus(g.ctx, ggml_mul_mat(g.ctx, rw1, px)));
        if (b1) pp = ggml_add(g.ctx, pp, b1);
        route_args[2] = ggml_cont(g.ctx, ggml_argsort_top_k(g.ctx, pp, 12));
        n_route_args = 3;
      }
    }
    ptr->gpu_routes = true;
  } else if (ptr->cpu_cold_prefill && g.engine->dsv41_prefill_read_ahead > 0 && g.S >= 64 &&
             layer + 1 < g.dsv41_layer_hi) {
    const std::string q = "blk." + std::to_string(layer + 1) + ".";
    auto *nw = v41_weight(g, g.ctx, q + "ffn_norm.weight");
    auto *rw = v41_weight(g, g.ctx, q + "ffn_gate_inp.weight");
    ggml_tensor *bias = resident(*g.engine, q + "exp_probs_b.bias")
                            ? v41_weight(g, g.ctx, q + "exp_probs_b.bias") : nullptr;
    if (nw && rw) {
      auto *px = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, cur, c.eps), nw);
      auto *pp = ggml_sqrt(g.ctx, ggml_softplus(g.ctx, ggml_mul_mat(g.ctx, rw, px)));
      if (bias) pp = ggml_add(g.ctx, pp, bias);
      route_args[1] = ggml_cont(g.ctx, ggml_argsort_top_k(g.ctx, pp, 12));
      n_route_args = 2;
      ptr->read_ahead = true;
    }
  }
  if (reference_moe && !reference_weights) {
    LOG_ERROR("[DSV41-CACHE-MOE] reference reduction requires the GPU router\n");
    return nullptr;
  }
  const int x_width = ptr->gpu_routes ? 0 : g.D;
  // Pre-staged round columns (deepseek_prefill_graph_staging_slots), decided before the payload node exists. The
  // route node writes -1 there when the layer ends up without the pre-staged round.
  const bool prestage_planned = !g.decode_mode && g.S > 1 && g.engine->dsv41_prefill_graph_staging_slots > 0 &&
      g.engine->dsv41_prefill_expert_rounds > 0 && topo.expert_size_class_layout && topo.expert_compact_layout &&
      ptr->gpu_routes && (size_t)layer < topo.expert_layer_slab_bytes.size();
  ptr->prestage_col = prestage_planned ? int(ptr->pools.size()) * 2 * c.topk : 0;
  const int width = x_width + int(ptr->pools.size()) * 2 * c.topk + (prestage_planned ? 4 * c.topk : 0);
  ggml_tensor *payload = nullptr;
  {
    payload = ggml_custom_4d(g.ctx, GGML_TYPE_F32, width, g.S, 1, 1,
                             route_args, n_route_args,
                             [](ggml_tensor *dst, int ith, int nth, void *ud) {
      v41_cache_routes_node(dst, dst->src[0], ith, nth, ud);
    }, 1, ptr);
    if (!payload) {
      LOG_ERROR("[DSV41-CACHE-MOE] layer=%d route payload node allocation failed\n",
                layer);
      return nullptr;
    }
    ggml_backend_sched_set_tensor_backend(g.sched, payload, g.cpu);
  }
  if (!x) x = ggml_cont(g.ctx, ggml_view_2d(g.ctx, payload, g.D, g.S, payload->nb[1], 0));
  auto *x3 = ggml_reshape_3d(g.ctx, x, g.D, 1, g.S);
  const int closure_prefix = g.dsv41_closure_prompt_end > 0 && !g.decode_mode && v41_closure_shape_pad()
      ? std::max(0, shared_batch_rows - g.S) : 0;
  if (closure_prefix > 0 &&
      (!mmid_negative_skip_available() || !mmid_negative_skip_batched_available() ||
       gm->type == GGUFType::IQ1_M || um->type == GGUFType::IQ1_M || dm->type == GGUFType::IQ1_M ||
       !v41_type_skips_masked_routes((int)gm->type) ||
       !v41_type_skips_masked_routes((int)um->type) ||
       !v41_type_skips_masked_routes((int)dm->type))) {
    LOG_ERROR("[DSV41-PROMPT-CLOSURE] layer %d requires safe inactive routed expert rows\n", layer);
    return nullptr;
  }
  auto expert_ffn = [&](const moe_routed::ExpertWeights &weights, ggml_tensor *input,
                        ggml_tensor *ids, float clamp, ggml_backend_t backend) {
    if (closure_prefix > 0) {
      auto *inactive = v41_shared_input(
          g, g.ctx, "closure-inactive:" + std::to_string(closure_prefix),
          GGML_TYPE_I32, {c.topk, closure_prefix}, "dsv41_closure_inactive_ids",
          [&](void *data) {
            std::fill_n(static_cast<int32_t *>(data), (size_t)c.topk * closure_prefix, -1);
          });
      if (!inactive) {
        LOG_ERROR("[DSV41-PROMPT-CLOSURE] layer %d inactive route allocation failed\n", layer);
        return moe_routed::FfnNodes{};
      }
      ids = ggml_concat(g.ctx, inactive, ids, 1);
      input = ggml_pad_ext(g.ctx, input, 0, 0, 0, 0, closure_prefix, 0, 0, 0);
      ggml_backend_sched_set_tensor_backend(g.sched, ids, backend);
      ggml_backend_sched_set_tensor_backend(g.sched, input, backend);
    }
    // Prefill on the graph GPU: one SWIGLU_CLAMP kernel instead of clamp, clamp, silu, mul (bitwise equal, see
    // expert_ffn_with_projection_ids). GLU is not in-place in the graph allocator while the four-op chain reuses the
    // gate/up buffers, so the full helper GPU (host A's 5060 Ti) keeps the chain: one more temporary there ran its
    // CUDA pool out of memory, and halving the slices to make room cost more (725 vs 753 tok/s).
    auto nodes = moe_routed::expert_ffn(g.ctx, weights, input, ids, clamp, swiglu_clamp_fused(), false,
                                        !g.decode_mode && backend == g.cuda);
    if (closure_prefix > 0 && nodes.down) {
      for (auto *node : {nodes.gate_up, nodes.gate, nodes.up, nodes.act, nodes.down})
        if (node) ggml_backend_sched_set_tensor_backend(g.sched, node, backend);
      nodes.down = v41_stream_suffix(g.ctx, nodes.down, g.S);
    }
    return nodes;
  };
  // Prefill rows are independent and masked routes are skipped, so an expert FFN over a long chunk can run in token
  // slices of at most moe_sub rows (deepseek_prefill_graph_moe_sub) without changing the matmul work; only the
  // [D, topk, rows] temporaries shrink. The product is not in place here: a slice's temporary is small, and the
  // MUL -> top-k ADD chain then still fuses into one weighted-reduction kernel (an in-place MUL breaks the match).
  const int moe_sub = !reference_moe && !g.decode_mode && closure_prefix == 0 ? g_v41_moe_sub : 0;
  auto sliced_branch = [&](const moe_routed::ExpertWeights &w, ggml_tensor *input, ggml_tensor *ids_t,
                           ggml_tensor *weights_t, float clamp, ggml_backend_t be) -> ggml_tensor * {
    std::vector<ggml_tensor *> outs;
    for (int t0 = 0; t0 < g.S; t0 += moe_sub) {
      const int n = std::min(moe_sub, g.S - t0);
      auto *x_i = ggml_view_3d(g.ctx, input, g.D, 1, n, input->nb[1], input->nb[2], (size_t)t0 * input->nb[2]);
      auto *ids_i = ggml_view_2d(g.ctx, ids_t, c.topk, n, ids_t->nb[1], (size_t)t0 * ids_t->nb[1]);
      auto *w_i = ggml_view_3d(g.ctx, weights_t, 1, c.topk, n, weights_t->nb[1], weights_t->nb[2],
                               (size_t)t0 * weights_t->nb[2]);
      auto f = moe_routed::expert_ffn(g.ctx, w, x_i, ids_i, clamp, swiglu_clamp_fused(), false, be == g.cuda);
      if (!f.down) return nullptr;
      auto *weighted_i = ggml_mul(g.ctx, f.down, w_i);
      auto *branch_i = moe_routed::sum_topk(g.ctx, weighted_i, g.D, n, c.topk);
      for (ggml_tensor *t : {f.gate_up, f.gate, f.up, f.act, f.down, weighted_i, branch_i})
        if (t) ggml_backend_sched_set_tensor_backend(g.sched, t, be);
      ggml_build_forward_expand(g.graph, branch_i);
      outs.push_back(branch_i);
    }
    return v41_join_parts(g, g.ctx, outs, 1, be);
  };
  bool has_remote_pool = false;
  for (const auto &pool : ptr->pools)
    if (pool.backend != g.cuda) has_remote_pool = true;
  if (!g.decode_mode && g.S > 1 && has_remote_pool && g.gpu1) {
    if (!g.dsv41_x3_remote) {
      g.dsv41_x3_remote = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, g.D, 1, g.S);
      if (!g.dsv41_x3_remote) return nullptr;
      ggml_set_name(g.dsv41_x3_remote, "dsv41_x3_remote");
      ggml_backend_sched_set_tensor_backend(g.sched, g.dsv41_x3_remote, g.gpu1);
    }
    ptr->x3_copy = std::make_unique<V41CacheMoeSite::X3PeerCopy>();
    auto &xc = *ptr->x3_copy;
    xc.op.enqueue = v41_x3_peer_copy;
    xc.op.user = &xc;
    xc.src = x3;
    xc.dst = g.dsv41_x3_remote;
    xc.dst_backend = g.gpu1;
    xc.src_dev = g.device;
    xc.dst_dev = g.device == 0 ? 1 : 0;
    xc.bytes = (size_t)g.D * g.S * sizeof(float);
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(xc.src_dev);
    const bool ev_ok = cudaEventCreateWithFlags(&xc.ev, cudaEventDisableTiming) == cudaSuccess;
    bool done_ok = true;
    if (ev_ok) {
      cudaSetDevice(xc.dst_dev);
      done_ok = cudaEventCreateWithFlags(&xc.done, cudaEventDisableTiming) == cudaSuccess;
    }
    if (ev_ok && done_ok && xc.bytes >= ((size_t)64 << 20)) {
      // One plain pinned buffer shared by all layers (each layer's copy is ordered after the previous one's reads).
      // Not the mapped return buffer: copies to mapped memory ran as peer copies and blocked the host thread.
      static std::shared_ptr<float> x3_host;
      static size_t x3_host_bytes = 0;
      if (!x3_host || x3_host_bytes != xc.bytes) {
        void *raw = nullptr;
        x3_host.reset();
        if (cudaHostAlloc(&raw, xc.bytes, cudaHostAllocPortable) == cudaSuccess) {
          x3_host.reset(static_cast<float *>(raw), [](float *p) { cudaFreeHost(p); });
          x3_host_bytes = xc.bytes;
        } else {
          cudaGetLastError();
        }
      }
      if (x3_host) {
        xc.host_owner = x3_host;
        xc.host = xc.host_owner.get();
        cudaSetDevice(xc.src_dev);
        xc.slice_ev.assign(8, nullptr);
        for (auto &ev : xc.slice_ev)
          done_ok = done_ok && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
      }
    }
    cudaSetDevice(prev);
    if (!ev_ok || !done_ok) { cudaGetLastError(); return nullptr; }
    // Only the receiving GPU's copy stream waits for the FFN input: its uploads share that GPU's link with the copy.
    // The graph GPU's copy stream used to wait too, and its expert copies, and the graph GPU's MoE behind them,
    // idled ~30 ms per layer behind the host-staged 160 MiB copy (8K rows).
    if (xc.dst_dev >= 0 && (size_t)xc.dst_dev < topo.devices.size())
      xc.copy_dst = topo.devices[(size_t)xc.dst_dev].copy_stream;
    auto *marker = v41_xfer_marker(g, xc.op, x3, g.cuda,
                                   "dsv41_x3_peer_l", layer, false);
    if (!marker) return nullptr;
    ggml_build_forward_expand(g.graph, marker);
  }
  ggml_tensor *sum = nullptr;
  moe_routed::ExpertWeights graph_pool_weights;  // the graph GPU's compact pool, reused by the prefill rounds
  bool has_graph_pool = false;
  std::vector<std::pair<ggml_tensor *, V41CachePool>> remote;
  std::map<ggml_backend_t, ggml_tensor *> payload_copy;
  // A view of one weight plane over a slot pool (one expert per slot), bound to the pool's backend.
  auto pool_tensor = [&](const V41CachePool &pool, const GGUFTensor *m, size_t offset, int ne0, int ne1) {
      auto *t = ggml_new_tensor_3d(g.ctx, (ggml_type)m->type, ne0, ne1, pool.slots);
      if (!t || !pool.base || ne0 <= 0 || ne1 <= 0 ||
          pool.slots <= 0 || pool.stride == 0 ||
          pool.stride > std::numeric_limits<size_t>::max() / (size_t)pool.slots ||
          t->nb[1] == 0 || (size_t)ne1 > std::numeric_limits<size_t>::max() / t->nb[1])
        return (ggml_tensor *)nullptr;
      // GGML's CUDA MUL_MAT_ID expert-slice path requires the expert-plane
      // stride to be a whole number of matrix rows. Compact cache slots whose
      // byte size violates this can pass bounds checks yet produce invalid
      // FFN outputs, so decline graph construction and use native dispatch.
      if (pool.stride % t->nb[1] != 0) {
        LOG_ERROR("[DSV41-CACHE-MOE] compact layer=%d GPU=%d expert stride=%zu is not row-aligned (row stride=%zu)\n",
                  layer, pool.device, pool.stride, t->nb[1]);
        return (ggml_tensor *)nullptr;
      }
      const size_t plane_bytes = t->nb[1] * (size_t)ne1;
      if (offset > pool.stride || plane_bytes > pool.stride - offset) {
        LOG_ERROR("[DSV41-CACHE-MOE] layer=%d GPU=%d tensor plane exceeds compact slot: offset=%zu plane=%zu stride=%zu type=%u shape=[%d,%d]\n",
                  layer, pool.device, offset, plane_bytes, pool.stride,
                  (unsigned)m->type, ne0, ne1);
        return (ggml_tensor *)nullptr;
      }
      const uintptr_t tensor_address =
          reinterpret_cast<uintptr_t>(pool.base + offset);
      if ((tensor_address % 16) != 0 || (pool.stride % 16) != 0) {
        LOG_ERROR("[DSV41-CACHE-MOE] layer=%d GPU=%d tensor view lacks 16-byte alignment: addr_mod16=%zu stride_mod16=%zu stride=%zu offset=%zu type=%u shape=[%d,%d]\n",
                  layer, pool.device, tensor_address % 16, pool.stride % 16,
                  pool.stride, offset, (unsigned)m->type, ne0, ne1);
        return (ggml_tensor *)nullptr;
      }
      t->nb[2] = pool.stride; t->nb[3] = pool.stride * pool.slots;
      t->data = pool.base + offset; t->buffer = pool.marker;
      ggml_set_name(t, ("dsv41_cache_view_gpu" + std::to_string(pool.device)).c_str());
      // Size-class pools are shared by every layer of a stride; tell MMQ's
      // tile-width heuristic this layer's share of the slots. Prefill only:
      // decode uses MMVQ, and verify rows have not been tuned with it.
      if (!g.decode_mode && g.S > 1 && topo.expert_size_class_layout &&
          pool.pool_id >= 0) {
        int pool_layers = 0;
        for (int p : topo.expert_layer_pool)
          if (p == pool.pool_id) ++pool_layers;
        if (pool_layers > 0) {
          const int share = std::max(1, (pool.slots + pool_layers - 1) /
                                            pool_layers);
          if (share < pool.slots)
            zeromoe_ggml_set_mmq_expert_hint(t, share);
        }
      }
      return t;
  };
  for (size_t b = 0; b < ptr->pools.size(); ++b) {
    const auto &pool = ptr->pools[b];
    auto tensor = [&](const GGUFTensor *m, size_t offset, int ne0, int ne1) {
      return pool_tensor(pool, m, offset, ne0, ne1);
    };
    moe_routed::ExpertWeights ew;
    ew.gate = tensor(gm, 0, g.D, c.moe_inter);
    ew.up = tensor(um, gb, g.D, c.moe_inter);
    ew.down = tensor(dm, gb + ub, c.moe_inter, g.D);
    if (!ew.valid()) {
      LOG_ERROR("[DSV41-CACHE-MOE] layer=%d expert weight view invalid on GPU %d: gate=%p up=%p down=%p stride=%zu slots=%d gate_bytes=%zu up_bytes=%zu down_bytes=%zu\n",
                layer, pool.device, (void *)ew.gate, (void *)ew.up,
                (void *)ew.down, pool.stride, pool.slots, gb, ub, db);
      return nullptr;
    }
    if (pool.backend == g.cuda && !pool.shared_dynamic) {
      graph_pool_weights = ew;
      has_graph_pool = true;
    }
    const int route_width = width - x_width;
    // A host-built payload reaches each GPU as one copy of the whole row, sliced there, instead of the scheduler copying
    // every pool's ids and weights views separately (2 x 24 B, each with a stream sync, per pool per layer).
    // A/B 2026-11-23 (plain, 512 tokens): 28.4 / 28.4 -> 28.8 / 28.8 tok/s, prefill 88.7 -> 91.4 tok/s.
    ggml_tensor *src = payload;
    {
      auto &pc = payload_copy[pool.backend];
      if (!pc && !g.decode_mode) {
        if (!ptr->payload_host) {
          ptr->payload_floats = (size_t)route_width * g.S;
          ptr->payload_host = static_cast<float *>(v41_pinned_pool().get(ptr->payload_floats * sizeof(float)));
          if (!ptr->payload_host) {
            ptr->payload_host = nullptr;
            LOG_ERROR("[DSV41-CACHE-MOE] layer=%d mapped payload allocation failed\n", layer);
            return nullptr;
          }
          // The marker below has no data dependency on the route node; it only runs after it because it comes
          // later in graph order (splits run in order, a CPU split completes before the next one launches).
          ggml_build_forward_expand(g.graph, payload);
          ptr->payload_node = payload;
        }
        auto po = std::make_unique<V41CacheMoeSite::PayloadOp>();
        po->site = ptr;
        po->op.enqueue = v41_payload_mapped_copy;
        po->op.user = po.get();
        // Only the route columns: the marker's CPY operands are leaves, which stay allocated for the whole graph
        // (with the CPU lane's [D, S] input columns they were 2 x 15.5 MB per layer and GPU at 944 tokens, and the
        // single-host prefill graph no longer fit on the 3090).
        auto *dst = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, route_width, g.S);
        auto *dummy = ggml_dup_tensor(g.ctx, dst);
        ggml_backend_sched_set_tensor_backend(g.sched, dummy, pool.backend);
        auto *m = ggml_cpy(g.ctx, dummy, dst);
        m->extra = &po->op;
        ggml_set_name(m, ("dsv41_payload_mapped_l" + std::to_string(layer) + "_gpu" + std::to_string(pool.device)).c_str());
        ggml_backend_sched_set_tensor_backend(g.sched, m, pool.backend);
        po->marker = m;
        ptr->payload_ops.push_back(std::move(po));
        pc = m;
      }
      if (!pc) {
        pc = ggml_cont(g.ctx, payload);
        ggml_backend_sched_set_tensor_backend(g.sched, pc, pool.backend);
      }
      src = pc;
    }
    // The mapped copy holds only the route columns; the scheduler-copied payload holds the whole row.
    const size_t offset = (size_t)((src->ne[0] == width ? x_width : 0) + b * 2 * c.topk) * sizeof(float);
    auto *ids = ggml_cont(g.ctx, ggml_view_2d(g.ctx, src, c.topk, g.S, src->nb[1], offset));
    ids = ggml_cast(g.ctx, ids, GGML_TYPE_I32);
    auto *weights = ggml_cont(g.ctx, ggml_view_2d(g.ctx, src, c.topk, g.S,
                          src->nb[1], offset + c.topk * sizeof(float)));
    weights = ggml_reshape_3d(g.ctx, weights, 1, c.topk, g.S);
    // Keep each pool's route inputs on its own GPU; otherwise the scheduler can
    // place them on the other GPU and add a cross-GPU copy in front of a split.
    for (ggml_tensor *t : {ids, weights, ids->src[0], weights->src[0]})
      if (t && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_NONE)
        ggml_backend_sched_set_tensor_backend(g.sched, t, pool.backend);
    const float clamp = layer < (int)c.swiglu_clamp_exp.size() ? c.swiglu_clamp_exp[layer] : 0.0f;
    ggml_tensor *ffn_input = x3;
    if (pool.backend != g.cuda && g.dsv41_x3_remote && g.dsv41_x3_remote->ne[2] == x3->ne[2])
      ffn_input = g.dsv41_x3_remote;
    if (moe_sub > 0 && g.S > moe_sub) {
      auto *branch = sliced_branch(ew, ffn_input, ids, weights, clamp, pool.backend);
      if (!branch) {
        LOG_ERROR("[DSV41-CACHE-MOE] layer=%d GPU %d sliced expert FFN construction failed\n", layer, pool.device);
        return nullptr;
      }
      if (pool.backend != g.cuda) {
        remote.push_back({branch, pool});
        continue;
      }
      sum = sum ? ggml_add(g.ctx, sum, branch) : branch;
      continue;
    }
    auto ffn = expert_ffn(ew, ffn_input, ids, clamp, pool.backend);
    if (!ffn.down) {
      LOG_ERROR("[DSV41-CACHE-MOE] layer=%d GPU %d expert FFN node construction failed\n",
                layer, pool.device);
      return nullptr;
    }
    // Prefill weights the experts' rows in place: the [hidden, topk, rows] product is ~1 GiB at 8,192 tokens, and a
    // second copy of it decides whether a long chunk's graph fits beside the expert cache. Same op and operands.
    auto *weighted = g.decode_mode || reference_moe ? ggml_mul(g.ctx, ffn.down, weights)
                                                    : ggml_mul_inplace(g.ctx, ffn.down, weights);
    auto *branch = reference_moe
        ? ffn.down
        : moe_routed::sum_topk(g.ctx, weighted, g.D, g.S, c.topk);
    // Pin the expert matmuls to the pool's GPU too. Unpinned, their backend
    // comes from the scheduler's expansion from neighbouring nodes, which can
    // place a second pool's experts on the first GPU and copy the slot pool
    // across every token.
    for (ggml_tensor *t : {ffn.gate_up, ffn.gate, ffn.up, ffn.act, ffn.down})
      if (t) ggml_backend_sched_set_tensor_backend(g.sched, t, pool.backend);
    ggml_backend_sched_set_tensor_backend(g.sched, weighted, pool.backend);
    ggml_backend_sched_set_tensor_backend(g.sched, branch, pool.backend);
    if (layer == 0 && std::getenv("ZEROMOE_DSV41_TRACE_EXPERT_DETAIL")) {
      v41_mark_trace(g, "expert-pool-" + std::to_string(b), layer, weighted);
      v41_mark_trace(g, "expert-down-pool-" + std::to_string(b), layer, ffn.down);
    }
    // Prefill uses the same send/recv markers as decode, so the graph GPU's own
    // experts and shared expert need not wait for the other GPU's branch to cross (a scheduler input is copied before
    // its split starts, and behind the next layer's prefetch on the graph GPU's copy engine).
    if (pool.backend != g.cuda) {
      remote.push_back({branch, pool});
      continue;
    }
    sum = sum ? ggml_add(g.ctx, sum, branch) : branch;
  }
  auto *sg = v41_weight(g, g.ctx, p + "ffn_gate_shexp.weight");
  auto *su = v41_weight(g, g.ctx, p + "ffn_up_shexp.weight");
  auto *sd = v41_weight(g, g.ctx, p + "ffn_down_shexp.weight");
  if (!sg || !su || !sd) return nullptr;
  const bool uniform_pad_shared = g_v41_prompt_skip_head &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_PREFILL_SHARED");
  // MMQ and MMVQ differ numerically for Q5_K even with identical inputs.
  // Preserve the shared GEMM shape while pruning the routed expert rows.
  const int shared_prefix = uniform_pad_shared ? g_v41_prompt_skip_head->S - g.S :
      g.dsv41_closure_prompt_end > 0 && !g.decode_mode && v41_closure_shape_pad()
          ? std::max(0, shared_batch_rows - g.S) : 0;
  const bool pad_shared = uniform_pad_shared || shared_prefix > 0;
  auto *shared_input = x;
  if (pad_shared) {
    shared_input = ggml_pad_ext(g.ctx, x, 0, 0, shared_prefix, 0, 0, 0, 0, 0);
  }
  auto *gate = v41_matmul(g.ctx, sg, shared_input);
  auto *up = v41_matmul(g.ctx, su, shared_input);
  const bool trace_shared = std::getenv("ZEROMOE_DSV41_TRACE_SHARED_FFN") &&
      dsv41_trace::enabled(layer, g.pos_base);
  if (trace_shared) {
    LOG_INFO("[DSV41-FFN-SHARED] layer=%d rows=%d gate=%s up=%s down=%s input=%s\n",
             layer, g.S, ggml_type_name(sg->type), ggml_type_name(su->type),
             ggml_type_name(sd->type), ggml_type_name(shared_input->type));
    v41_mark_trace(g, "shared-gate", layer, pad_shared ? v41_prefill_suffix(g.ctx, gate, g.S) : gate);
    v41_mark_trace(g, "shared-up", layer, pad_shared ? v41_prefill_suffix(g.ctx, up, g.S) : up);
  }
  // Shared experts carry their own limit (swiglu_clamp_shexp); the graph
  // previously applied none.
  const float shexp_clamp = layer < (int)c.swiglu_clamp_shexp.size()
                                ? c.swiglu_clamp_shexp[(size_t)layer] : 0.0f;
  ggml_tensor *shared_act = nullptr;
  if (shexp_clamp > 1e-6f && !g.decode_mode &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_PREFILL_SHARED_SWIGLU"))
    shared_act = ggml_swiglu_clamp(g.ctx, gate, up, shexp_clamp);
  else if (shexp_clamp > 1e-6f && swiglu_clamp_fused())
    shared_act = ggml_mul(g.ctx,
        ggml_silu(g.ctx, ggml_clamp(g.ctx, gate, -INFINITY, shexp_clamp)),
        ggml_clamp(g.ctx, up, -shexp_clamp, shexp_clamp));
  else if (shexp_clamp > 1e-6f)
    shared_act = ggml_clamp(g.ctx, ggml_swiglu_split(g.ctx, gate, up),
                            -shexp_clamp, shexp_clamp);
  else
    shared_act = ggml_swiglu_split(g.ctx, gate, up);
  if (trace_shared)
    v41_mark_trace(g, "shared-act", layer,
                   pad_shared ? v41_prefill_suffix(g.ctx, shared_act, g.S) : shared_act);
  auto *shared = v41_matmul(g.ctx, sd, shared_act);
  if (pad_shared) shared = v41_prefill_suffix(g.ctx, shared, g.S);
  v41_mark_trace(g, "ffn-norm", layer, x);
  v41_mark_trace(g, "ffn-shared", layer, shared);
  if (reference_moe && !sum) {
    LOG_ERROR("[DSV41-CACHE-MOE] reference reduction requires a graph-GPU pool\n");
    return nullptr;
  }
  auto *combined = reference_moe ? sum : (sum ? ggml_add(g.ctx, sum, shared) : shared);
  // Adds another GPU's [D, S] partial sum to `combined` through the send/recv markers.
  auto add_remote = [&](ggml_tensor *branch, const V41CachePool &pool) -> bool {
    auto x = std::make_unique<V41CacheMoeSite::Xfer>();
    x->bytes = ggml_nbytes(branch);
    if (x->bytes != ggml_nbytes(combined)) {
      LOG_ERROR("[DSV41-CACHE-MOE] layer=%d cross-GPU branch size mismatch\n", layer);
      return false;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(pool.device);
    bool ok = cudaEventCreateWithFlags(&x->ev, cudaEventDisableTiming) == cudaSuccess;
    if (ok && !g.decode_mode && x->bytes >= ((size_t)64 << 20)) {
      x->slice_ev.assign(8, nullptr);
      for (auto &ev : x->slice_ev)
        ok = ok && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
    }
    if (ok && !g.decode_mode && x->bytes >= ((size_t)1 << 20)) {
      // Kept across graphs and layers, grown when a branch is larger: allocating 168 MB of mapped memory per 8K chunk
      // cost ~60 ms, and a prompt-closure chunk, whose later layers each have fewer rows, reallocated it per layer
      // (20 x 5.7 ms). A graph builds only after the previous one finished running.
      static std::shared_ptr<float> xfer_host;
      static size_t xfer_host_bytes = 0;
      if (!g.dsv41_xfer_host || g.dsv41_xfer_host_bytes < x->bytes) {
        if (!xfer_host || xfer_host_bytes < x->bytes) {
          void *raw = nullptr;
          xfer_host.reset();
          xfer_host_bytes = 0;
          if (cudaHostAlloc(&raw, x->bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
            xfer_host.reset(static_cast<float *>(raw), [](float *p) { cudaFreeHost(p); });
            xfer_host_bytes = x->bytes;
          }
        }
        g.dsv41_xfer_host = xfer_host;
        g.dsv41_xfer_host_bytes = xfer_host_bytes;
        ok = xfer_host != nullptr;
      }
      if (ok) {
        x->shared_host = g.dsv41_xfer_host;
        x->host = x->shared_host.get();
      }
    } else if (ok) {
      ok = cudaHostAlloc(reinterpret_cast<void **>(&x->host), x->bytes,
                         cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess;
    }
    cudaSetDevice(prev);
    if (!ok) { LOG_ERROR("[DSV41-CACHE-MOE] layer=%d cross-GPU transfer setup failed\n", layer); return false; }
    x->send.enqueue = v41_xfer_send; x->send.user = x.get();
    x->recv.enqueue = v41_xfer_recv; x->recv.user = x.get();
    auto *send = v41_xfer_marker(g, x->send, branch, pool.backend, "dsv41_xfer_send_l", layer, false);
    // Put the other GPU's branch (and its send) into the graph now, ahead of
    // the graph GPU's remaining work of this layer.
    ggml_build_forward_expand(g.graph, send);
    // The recv marker writes [D, S] into its output. Its CPY operands are computed tensors (the layer's sum and a
    // dup of it) rather than fresh leaves: leaves stay allocated for the whole graph (2 x [D, S] per layer, ~2 GB
    // on the graph GPU for a 2,406-token prefill).
    auto *recv_dst = ggml_dup(g.ctx, combined);
    ggml_backend_sched_set_tensor_backend(g.sched, recv_dst, g.cuda);
    auto *recv = ggml_cpy(g.ctx, combined, recv_dst);
    recv->extra = &x->recv;
    recv->src[2] = combined;
    ggml_set_name(recv, ("dsv41_xfer_recv_l" + std::to_string(layer)).c_str());
    ggml_backend_sched_set_tensor_backend(g.sched, recv, g.cuda);
    combined = ggml_add(g.ctx, combined, recv);
    ggml_backend_sched_set_tensor_backend(g.sched, combined, g.cuda);
    ptr->xfers.push_back(std::move(x));
    return true;
  };
  // Prefill: keep the other GPU's first-pass partial sum there. It merges with the helper's running sum below and
  // crosses once per layer instead of twice (each crossing is a [D, S] f32 copy through host memory, ~25 ms at 8,192
  // rows). The round nodes do not wait for that pass; its holds stay until the layer's merge.
  const bool defer_remote = !g.decode_mode && g.S > 1;
  std::vector<std::pair<ggml_tensor *, V41CachePool>> deferred_remote;
  for (auto &[branch, pool] : remote) {
    if (defer_remote) {
      deferred_remote.push_back({branch, pool});
    } else if (!add_remote(branch, pool)) {
      return nullptr;
    }
  }
  // Rounds are the overflow mechanism for either a CPU-cold lane or an
  // H2D-only graph. In particular, size-class pools must not silently ignore
  // them merely because cache_moe_cpu_cold is disabled.
  int rounds = !g.decode_mode && g.S > 1 ? g.engine->dsv41_prefill_expert_rounds : 0;
  const int configured_rounds = rounds;
  int prefill_round_overflow = -1;
  int prefill_round_cap = 0;
  // Experts the pre-staged round takes off the extra rounds (graph staging + helper), and the estimate it was taken
  // from, to recount the rounds if the staging cannot be set up.
  int prestage_cap = 0, est_overflow = 0, est_slots_per_round = 0;
  if (rounds > 0 && topo.expert_size_class_layout) {
    // Do not pay for unused extra MoE rounds in every layer. The route node
    // can stage misses into the unpinned class slots; for CPU-cold prefill
    // cap each layer's route staging and each graph round to its fair share
    // of the class reserve so excess experts go through the round path,
    // where the helper GPU staging overlaps the graph-GPU uploads.
    int capacity = 0;
    int stage_slots = 0;
    std::vector<uint8_t> pinned_resident((size_t)c.n_experts, 0);
    int pinned_resident_count = 0;
    for (const auto &slot : topo.expert_vram_cache) {
      if (slot.swap_spare) continue;
      if (!slot.memcpy_broken && !slot.pinned &&
          topo.expert_slot_matches_layer(slot, layer)) {
        ++stage_slots;
        if (slot.gpu_id == g.device) ++capacity;
      }
      if (slot.pinned && slot.layer_idx == layer && slot.expert_id >= 0 &&
          slot.expert_id < c.n_experts &&
          topo.expert_slot_matches_layer(slot, layer) &&
          !pinned_resident[(size_t)slot.expert_id]) {
        pinned_resident[(size_t)slot.expert_id] = 1;
        ++pinned_resident_count;
      }
    }
    int route_cap = stage_slots;
    int round_cap = capacity;
    int pool_layers = 0;
    int overflow = 0;
    const bool helper_planned = g.engine->dsv41_prefill_helper_slots > 0 &&
        g.gpu1 && topo.expert_compact_layout &&
        (size_t)layer < topo.expert_layer_slab_bytes.size();
    const int helper_slots_planned = helper_planned ? g.engine->dsv41_prefill_helper_slots : 0;
    int slots_per_round = capacity + helper_slots_planned;
    if (ptr->cpu_cold_prefill) {
      const int layer_pool = topo.expert_pool_for_layer(layer);
      for (int l = 0; layer_pool >= 0 &&
                      l < (int)topo.expert_layer_pool.size(); ++l)
        if (topo.expert_layer_pool[(size_t)l] == layer_pool) ++pool_layers;
      const int share = std::max(1, pool_layers);
      route_cap = stage_slots > 0
          ? std::min(stage_slots, (stage_slots + share - 1) / share) : 0;
      round_cap = capacity > 0
          ? std::min(capacity, (capacity + share - 1) / share) : 0;
      ptr->prefill_stage_cap = route_cap;
      ptr->prefill_round_cap = round_cap;
      overflow = std::max(0, c.n_experts - pinned_resident_count - route_cap);
      prefill_round_overflow = overflow;
      prefill_round_cap = round_cap;
      slots_per_round = round_cap + helper_slots_planned;
    } else {
      overflow = std::max(0, c.n_experts - pinned_resident_count - stage_slots);
    }
    if (ptr->prestage_col) {
      const int gs = v41_gstage_slots(topo, g.engine->dsv41_prefill_graph_staging_slots, layer);
      prestage_cap = gs > 0 ? gs + helper_slots_planned : 0;
    }
    est_overflow = overflow;
    est_slots_per_round = slots_per_round;
    const int needed =
        v41_prefill_rounds_needed(std::max(0, overflow - prestage_cap), slots_per_round, configured_rounds);
    v41_check_prefill_rounds(layer, needed, configured_rounds);
    if (needed != configured_rounds)
      LOG_INFO("[DSV41-CACHE-MOE] layer=%d prefill rounds=%d (overflow=%d pinned=%d stage=%d route_cap=%d round_cap=%d pool_layers=%d)\n",
               layer, needed, overflow, pinned_resident_count,
               stage_slots, route_cap, round_cap, pool_layers);
    rounds = needed;
  }
  if ((rounds > 0 || prestage_cap > 0) && has_graph_pool && mmid_inactive_route_id(false, true) == -1 &&
      v41_type_skips_masked_routes((int)gm->type) && v41_type_skips_masked_routes((int)um->type) &&
      v41_type_skips_masked_routes((int)dm->type)) {
    ptr->rounds = rounds;
    const float clamp = layer < (int)c.swiglu_clamp_exp.size() ? c.swiglu_clamp_exp[layer] : 0.0f;
    // The helper: staging slots on the second GPU with this layer's slot stride, so rounds also run there.
    moe_routed::ExpertWeights helper_weights;
    ggml_tensor *helper_x = nullptr, *helper_sum = nullptr;
    if (g.engine->dsv41_prefill_helper_slots > 0 && g.gpu1 && topo.expert_compact_layout &&
        (size_t)layer < topo.expert_layer_slab_bytes.size()) {
      for (int vi : topo.vault_gpus) {
        const int device = topo.devices[(size_t)vi].id;
        if (device == g.device) continue;
        const size_t stride = topo.expert_layer_slab_bytes[(size_t)layer];
        const size_t bytes = (size_t)g.engine->dsv41_prefill_helper_slots * topo.expert_max_slab_size;
        uint8_t *base = topo.ensure_prefill_staging(device, bytes, (size_t)256 << 20);
        auto marker = base && stride >= required_bytes ? ggml_backend_alloc_buffer(g.gpu1, 256) : nullptr;
        if (!marker) {
          LOG_WARN("[DSV41-CACHE-MOE] layer=%d no prefill staging of %zu MiB on GPU %d; rounds stay on the graph GPU\n",
                   layer, bytes >> 20, device);
          break;
        }
        g.gpu1_buffers.push_back(marker);
        ggml_backend_buffer_set_usage(marker, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ptr->helper = {device, g.gpu1, marker, base, stride,
                       (int)std::min<size_t>((size_t)g.engine->dsv41_prefill_helper_slots, bytes / stride), false};
        helper_weights.gate = pool_tensor(ptr->helper, gm, 0, g.D, c.moe_inter);
        helper_weights.up = pool_tensor(ptr->helper, um, gb, g.D, c.moe_inter);
        helper_weights.down = pool_tensor(ptr->helper, dm, gb + ub, c.moe_inter, g.D);
        if (!helper_weights.valid()) return nullptr;
        // One copy of the layer's FFN input on the helper, shared by all its rounds.
        // dsv41_x3_remote is shared by all layers: it holds this layer's input only if this layer queued the copy.
        helper_x = ptr->x3_copy && g.dsv41_x3_remote && g.dsv41_x3_remote->ne[2] == x3->ne[2]
                       ? g.dsv41_x3_remote : ggml_cont(g.ctx, x3);
        if (helper_x != g.dsv41_x3_remote)
          LOG_INFO("[DSV41-CACHE-MOE] layer=%d helper input copied in the graph (no early peer copy)\n", layer);
        ggml_backend_sched_set_tensor_backend(g.sched, helper_x, g.gpu1);
        break;
      }
    }
    if (prefill_round_overflow >= 0 && topo.expert_size_class_layout) {
      const int needed = v41_prefill_rounds_needed(
          std::max(0, prefill_round_overflow - prestage_cap), prefill_round_cap + ptr->helper.slots,
          configured_rounds);
      v41_check_prefill_rounds(layer, needed, configured_rounds);
      if (needed > rounds) {
        LOG_INFO("[DSV41-CACHE-MOE] layer=%d prefill rounds raised %d -> %d with %d helper slot(s)\n",
                 layer, rounds, needed, ptr->helper.slots);
        rounds = needed;
        ptr->rounds = rounds;
      }
    }
    if (ptr->prestage_col && payload_copy.count(g.cuda) && payload_copy[g.cuda]) {
      const size_t stride = topo.expert_layer_slab_bytes[(size_t)layer];
      const size_t bytes = v41_gstage_bytes(topo, g.engine->dsv41_prefill_graph_staging_slots);
      uint8_t *base = topo.ensure_prefill_staging(g.device, bytes, (size_t)256 << 20);
      auto marker = base && stride >= required_bytes ? ggml_backend_alloc_buffer(g.cuda, 256) : nullptr;
      moe_routed::ExpertWeights gstage_weights;
      if (marker) {
        g.gpu1_buffers.push_back(marker);
        ggml_backend_buffer_set_usage(marker, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ptr->gstage = {g.device, g.cuda, marker, base, stride,
                       v41_gstage_slots(topo, g.engine->dsv41_prefill_graph_staging_slots, layer), false};
        gstage_weights.gate = pool_tensor(ptr->gstage, gm, 0, g.D, c.moe_inter);
        gstage_weights.up = pool_tensor(ptr->gstage, um, gb, g.D, c.moe_inter);
        gstage_weights.down = pool_tensor(ptr->gstage, dm, gb + ub, c.moe_inter, g.D);
      } else {
        LOG_WARN("[DSV41-CACHE-MOE] layer=%d no graph-GPU prefill staging of %zu MiB; no pre-staged round\n",
                 layer, bytes >> 20);
      }
      auto make_event = [&](int device, cudaEvent_t &ev) {
        if (ev) return true;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(device);
        const bool ok = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
        cudaSetDevice(prev);
        if (!ok) cudaGetLastError();
        return ok;
      };
      const bool with_helper = helper_x && payload_copy.count(g.gpu1) && payload_copy[g.gpu1];
      if (gstage_weights.valid() && make_event(g.device, ptr->gstage_ev) &&
          (!with_helper || make_event(ptr->helper.device, ptr->hstage_ev))) {
        // One branch per GPU: wait for its staged copies (marker first in graph order), then the experts.
        auto staged_branch = [&](ggml_backend_t be, std::unique_ptr<V41CacheMoeSite::WaitOp> &wait, cudaEvent_t ev,
                                 int col, const moe_routed::ExpertWeights &w, ggml_tensor *input,
                                 const char *name) -> ggml_tensor * {
          ggml_tensor *src = payload_copy[be];
          const size_t offset = (size_t)((src->ne[0] == width ? x_width : 0) + col) * sizeof(float);
          auto *ids_f = ggml_cont(g.ctx, ggml_view_2d(g.ctx, src, c.topk, g.S, src->nb[1], offset));
          auto *ids = ggml_cast(g.ctx, ids_f, GGML_TYPE_I32);
          auto *w2 = ggml_cont(g.ctx, ggml_view_2d(g.ctx, src, c.topk, g.S, src->nb[1],
                                                   offset + c.topk * sizeof(float)));
          auto *weights = ggml_reshape_3d(g.ctx, w2, 1, c.topk, g.S);
          for (ggml_tensor *t : {ids_f, ids, w2}) ggml_backend_sched_set_tensor_backend(g.sched, t, be);
          wait = std::make_unique<V41CacheMoeSite::WaitOp>();
          wait->ev = ev;
          wait->op.enqueue = v41_wait_event;
          wait->op.user = wait.get();
          auto *m = v41_xfer_marker(g, wait->op, ids_f, be, name, layer, false);
          if (!m) return nullptr;
          ggml_build_forward_expand(g.graph, m);
          if (moe_sub > 0 && g.S > moe_sub) return sliced_branch(w, input, ids, weights, clamp, be);
          auto f = expert_ffn(w, input, ids, clamp, be);
          if (!f.down) return nullptr;
          auto *weighted = ggml_mul(g.ctx, f.down, weights);
          auto *branch = moe_routed::sum_topk(g.ctx, weighted, g.D, g.S, c.topk);
          for (ggml_tensor *t : {f.gate_up, f.gate, f.up, f.act, f.down, weighted, branch})
            if (t) ggml_backend_sched_set_tensor_backend(g.sched, t, be);
          return branch;
        };
        auto *gs = staged_branch(g.cuda, ptr->gstage_wait, ptr->gstage_ev, ptr->prestage_col, gstage_weights, x3,
                                 "dsv41_gstage_wait_l");
        if (!gs) return nullptr;
        combined = ggml_add(g.ctx, combined, gs);
        ggml_backend_sched_set_tensor_backend(g.sched, combined, g.cuda);
        if (with_helper) {
          auto *hs = staged_branch(g.gpu1, ptr->hstage_wait, ptr->hstage_ev, ptr->prestage_col + 2 * c.topk,
                                   helper_weights, helper_x, "dsv41_hstage_wait_l");
          if (!hs) return nullptr;
          helper_sum = hs;
          ggml_backend_sched_set_tensor_backend(g.sched, helper_sum, g.gpu1);
        }
        ptr->prestage = true;
        if (layer == 0)
          LOG_INFO("[DSV41-CACHE-MOE] pre-staged round: %d graph-GPU staging slots (%zu MiB), %d helper slots\n",
                   ptr->gstage.slots, bytes >> 20, with_helper ? ptr->helper.slots : 0);
      }
    }
    if (prestage_cap > 0 && (!ptr->prestage ||
                             ptr->gstage.slots + (helper_x ? ptr->helper.slots : 0) < prestage_cap)) {
      // The rounds were counted with the pre-staged round's capacity; count them again without it.
      const int without = v41_prefill_rounds_needed(est_overflow, est_slots_per_round, configured_rounds);
      v41_check_prefill_rounds(layer, without, configured_rounds);
      LOG_WARN("[DSV41-CACHE-MOE] layer=%d pre-staged round unavailable; rounds %d -> %d\n", layer, rounds,
               std::max(rounds, without));
      rounds = std::max(rounds, without);
      ptr->rounds = rounds;
    }
    const int route_width = (helper_x ? 4 : 2) * c.topk;
    for (int round = 0; round < rounds; ++round) {
      auto node = std::make_unique<V41CacheMoeSite::RoundNode>();
      node->site = ptr;
      node->round = round;
      // One element of the running sum: orders the round node after the previous round on both GPUs.
      auto *dep = ggml_cont(g.ctx, ggml_view_1d(g.ctx, combined, 1, 0));
      ggml_backend_sched_set_tensor_backend(g.sched, dep, g.cuda);
      ggml_tensor *args[2 + 8] = {dep};
      int n_args = 1;
      if (helper_sum) {  // the helper's previous round must finish before its slots are overwritten
        auto *helper_dep = ggml_cont(g.ctx, ggml_view_1d(g.ctx, helper_sum, 1, 0));
        ggml_backend_sched_set_tensor_backend(g.sched, helper_dep, g.gpu1);
        args[n_args++] = helper_dep;
      }
      auto *routes = ggml_custom_4d(g.ctx, GGML_TYPE_F32, route_width, g.S, 1, 1, args, n_args,
                                    v41_prefill_round_node, 1, node.get());
      if (!routes) return nullptr;
      ggml_backend_sched_set_tensor_backend(g.sched, routes, g.cpu);
      ptr->round_nodes.push_back(std::move(node));
      auto *src = ggml_cont(g.ctx, routes);
      auto *ids_f = ggml_cont(g.ctx, ggml_view_2d(g.ctx, src, c.topk, g.S, src->nb[1], 0));
      auto *ids = ggml_cast(g.ctx, ids_f, GGML_TYPE_I32);
      auto *weights_2d = ggml_cont(g.ctx, ggml_view_2d(g.ctx, src, c.topk, g.S, src->nb[1], c.topk * sizeof(float)));
      auto *weights = ggml_reshape_3d(g.ctx, weights_2d, 1, c.topk, g.S);
      for (ggml_tensor *t : {src, ids_f, ids, weights_2d})
        ggml_backend_sched_set_tensor_backend(g.sched, t, g.cuda);
      ggml_tensor *branch = nullptr;
      if (moe_sub > 0 && g.S > moe_sub) {
        branch = sliced_branch(graph_pool_weights, x3, ids, weights, clamp, g.cuda);
        if (!branch) return nullptr;
      } else {
        auto ffn = expert_ffn(graph_pool_weights, x3, ids, clamp, g.cuda);
        if (!ffn.down) return nullptr;
        auto *weighted = g.decode_mode || reference_moe ? ggml_mul(g.ctx, ffn.down, weights)
                                                        : ggml_mul_inplace(g.ctx, ffn.down, weights);
        branch = reference_moe
            ? ffn.down
            : moe_routed::sum_topk(g.ctx, weighted, g.D, g.S, c.topk);
        for (ggml_tensor *t : {ffn.gate_up, ffn.gate, ffn.up, ffn.act, ffn.down})
          if (t) ggml_backend_sched_set_tensor_backend(g.sched, t, g.cuda);
        ggml_backend_sched_set_tensor_backend(g.sched, weighted, g.cuda);
        ggml_backend_sched_set_tensor_backend(g.sched, branch, g.cuda);
        if (layer == 0 && std::getenv("ZEROMOE_DSV41_TRACE_EXPERT_DETAIL")) {
          v41_mark_trace(g, "expert-round-" + std::to_string(round), layer, weighted);
          v41_mark_trace(g, "expert-down-round-" + std::to_string(round), layer, ffn.down);
        }
      }
      combined = ggml_add(g.ctx, combined, branch);
      ggml_backend_sched_set_tensor_backend(g.sched, combined, g.cuda);
      if (helper_x) {
        auto *h_src = ggml_cont(g.ctx, routes);
        auto *h_ids_f = ggml_cont(g.ctx, ggml_view_2d(g.ctx, h_src, c.topk, g.S, h_src->nb[1],
                                                      (size_t)2 * c.topk * sizeof(float)));
        auto *h_ids = ggml_cast(g.ctx, h_ids_f, GGML_TYPE_I32);
        auto *h_weights_2d = ggml_cont(g.ctx, ggml_view_2d(g.ctx, h_src, c.topk, g.S, h_src->nb[1],
                                                           (size_t)3 * c.topk * sizeof(float)));
        auto *h_weights = ggml_reshape_3d(g.ctx, h_weights_2d, 1, c.topk, g.S);
        moe_routed::FfnNodes h_ffn{};
        ggml_tensor *h_weighted = nullptr, *h_branch = nullptr;
        if (moe_sub > 0 && g.S > moe_sub) {
          h_branch = sliced_branch(helper_weights, helper_x, h_ids, h_weights, clamp, g.gpu1);
          if (!h_branch) return nullptr;
        } else {
          h_ffn = expert_ffn(helper_weights, helper_x, h_ids, clamp, g.gpu1);
          if (!h_ffn.down) return nullptr;
          // Prefill weights in place like the graph GPU: a second [D, topk, S] f32 tensor is ~0.75 GB at 6,144 rows.
          // Not in place: the in-place product skips ggml-cuda's weighted-reduction fusion on this GPU, which rounds
          // differently, flips routes downstream and moved the 8K-prompt logits to cosine 0.99 against the old binary.
          h_weighted = ggml_mul(g.ctx, h_ffn.down, h_weights);
          h_branch = reference_moe
              ? h_ffn.down
              : moe_routed::sum_topk(g.ctx, h_weighted, g.D, g.S, c.topk);
        }
        helper_sum = helper_sum ? ggml_add(g.ctx, helper_sum, h_branch) : h_branch;
        for (ggml_tensor *t : {h_src, h_ids_f, h_ids, h_weights_2d, h_ffn.gate_up, h_ffn.gate, h_ffn.up, h_ffn.act,
                               h_ffn.down, h_weighted, h_branch, helper_sum})
          if (t) ggml_backend_sched_set_tensor_backend(g.sched, t, g.gpu1);
        if (h_weighted && layer == 0 && std::getenv("ZEROMOE_DSV41_TRACE_EXPERT_DETAIL")) {
          v41_mark_trace(g, "expert-helper-" + std::to_string(round), layer, h_weighted);
          v41_mark_trace(g, "expert-down-helper-" + std::to_string(round), layer, h_ffn.down);
        }
      }
    }
    if (helper_sum) {
      for (auto it = deferred_remote.begin(); it != deferred_remote.end();) {
        if (it->second.backend == g.gpu1 && it->second.device == ptr->helper.device) {
          helper_sum = ggml_add(g.ctx, helper_sum, it->first);
          ggml_backend_sched_set_tensor_backend(g.sched, helper_sum, g.gpu1);
          it = deferred_remote.erase(it);
        } else {
          ++it;
        }
      }
      if (!add_remote(helper_sum, ptr->helper)) return nullptr;
    }
  }
  for (auto &[branch, pool] : deferred_remote)
    if (!add_remote(branch, pool)) return nullptr;
  if (reference_moe) {
    auto *weighted = ggml_mul(g.ctx, combined, reference_weights);
    auto *routed = moe_routed::sum_topk(g.ctx, weighted, g.D, g.S, c.topk);
    if (std::getenv("ZEROMOE_DSV41_TRACE_PREFILL_WINDOW") &&
        dsv41_trace::selected_layer() == layer)
      v41_mark_trace(g, "ffn-routed", layer, routed);
    combined = ggml_add(g.ctx, routed, shared);
  }
  if (!g.decode_mode && g.S >= 512 && topo.expert_compact_layout) {
    if (!ptr->prefetch_gate) {
      ptr->prefetch_gate = std::make_unique<V41CacheMoeSite::PrefetchGateOp>();
      ptr->prefetch_gate->site = ptr;
      ptr->prefetch_gate->op.enqueue = v41_prefetch_gate;
      ptr->prefetch_gate->op.user = ptr->prefetch_gate.get();
      int prev = 0;
      cudaGetDevice(&prev);
      cudaSetDevice(g.device);
      const bool ev_ok = cudaEventCreateWithFlags(&ptr->prefetch_gate->ev, cudaEventDisableTiming) == cudaSuccess;
      cudaSetDevice(prev);
      if (!ev_ok) { cudaGetLastError(); return nullptr; }
      if (ptr->prefetch_copy_streams.empty())
        for (int vi : topo.vault_gpus) {
          const int dev = topo.devices[(size_t)vi].id;
          if (dev >= 0 && dev < (int)topo.devices.size() && topo.devices[(size_t)dev].copy_stream)
            ptr->prefetch_copy_streams.push_back({dev, topo.devices[(size_t)dev].copy_stream});
        }
    }
    auto *marker = v41_xfer_marker(g, ptr->prefetch_gate->op, combined, g.cuda,
                                   "dsv41_prefetch_gate_l", layer, false);
    if (!marker) return nullptr;
    ggml_build_forward_expand(g.graph, marker);
  }
  if (!ptr->cpu_cold_graph) return combined;
  if (g.decode_mode && g.S == 1) {  // single-token decode: the GPU adds the lane's result
    const size_t n = (size_t)g.D * g.S;
    if (!ptr->lane_out_host) {
      if (cudaHostAlloc(reinterpret_cast<void **>(&ptr->lane_out_host), n * sizeof(float),
                        cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
          cudaHostAlloc(reinterpret_cast<void **>(&ptr->lane_flag_host), 2 * sizeof(unsigned),
                        cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        LOG_ERROR("[DSV41-CACHE-MOE] layer=%d mapped lane-merge allocation failed\n", layer);
        return nullptr;
      }
      ptr->lane_out_elements = n;
      std::fill(ptr->lane_out_host, ptr->lane_out_host + n, 0.0f);
      ptr->lane_flag_host[0] = ptr->lane_flag_host[1] = 0;
    }
    ptr->merge_op = std::make_unique<V41CacheMoeSite::MergeOp>();
    ptr->merge_op->site = ptr;
    ptr->merge_op->op.enqueue = v41_lane_merge_enqueue;
    ptr->merge_op->op.user = ptr->merge_op.get();
    auto *merged = ggml_cpy(g.ctx, combined, ggml_dup_tensor(g.ctx, combined));
    merged->extra = &ptr->merge_op->op;
    ggml_set_name(merged, ("dsv41_lane_merge_l" + std::to_string(layer)).c_str());
    ggml_backend_sched_set_tensor_backend(g.sched, merged, g.cuda);
    return merged;
  }
  ggml_tensor *merge_args[] = {combined};
  auto *merged = ggml_custom_4d(g.ctx, GGML_TYPE_F32, g.D, g.S, 1, 1,
      merge_args, 1, v41_cache_cpu_merge_node, 1, ptr);
  if (!merged) return nullptr;
  ggml_backend_sched_set_tensor_backend(g.sched, merged, g.cpu);
  return merged;
}

bool build_v41_gpu_trunk(FullGraph &g, const int *token_ids) {
  const auto &c = g.engine->model_file.architecture_config;
  struct ShapeRestore {
    FullGraph &g;
    int S, pos;
    ggml_tensor *positions;
    ~ShapeRestore() {
      g.S = S;
      g.pos_base = pos;
      g.positions = positions;
      g.dsv41_closure_raw_floor = 0;
    }
  } shape{g, g.S, g.pos_base, g.positions};
  const auto topology = dsv41_skip_topology(c.n_layers, c.dsv4_compress_ratios,
      c.dsv41_kv_source_layers, c.dsv41_engram_layer_ids, c.sliding_window);
  const auto plan = dsv41_skip_plan(topology, c.n_layers, g.dsv41_closure_prompt_end,
      c.sliding_window, g.engine->spec_tap_request.layers, g.engine->spec_tap_request.window);
  const auto chunk = dsv41_skip_chunk(plan, shape.pos, shape.S, g.dsv41_layer_lo, g.dsv41_layer_hi);
  if (!init_dense_arena(g)) { LOG_ERROR("[DSV41-GPU-PREFILL] dense binding arena failed\n"); return false; }
  g_v41_shared_inputs.clear();
  g_v41_mask_ops.clear();
  g_v41_prefill_sites.clear();
  g_v41_prefill_sites.reserve((size_t)g.n_layers);
  g_v41_trace_tensors.clear();
  g_v41_cache_sites.clear();
  g_v41_cache_sites.reserve((size_t)g.n_layers);
  std::unordered_map<int, ggml_tensor *> kv_keys, index_keys, index_masks;
  if (g_v41_prompt_skip_head) {
    // Borrow a tensor produced by the retained head graph without copying it.
    // keep_dim1 >= 0 keeps only the trailing keep_dim1 columns of dim 1 (the
    // head's query rows that this tail graph re-runs).
    auto borrow = [&](ggml_tensor *src, int64_t keep_dim1 = -1) -> ggml_tensor * {
      if (!src || !src->data) return nullptr;
      int64_t ne[GGML_MAX_DIMS];
      for (int i = 0; i < GGML_MAX_DIMS; ++i) ne[i] = src->ne[i];
      size_t offset = 0;
      if (keep_dim1 >= 0) {
        if (keep_dim1 <= 0 || keep_dim1 > src->ne[1]) return nullptr;
        ne[1] = keep_dim1;
        offset = static_cast<size_t>(src->ne[1] - keep_dim1) * src->nb[1];
        if (offset >= ggml_nbytes(src)) return nullptr;
      }
      auto *t = ggml_new_tensor(g.ctx, src->type, GGML_MAX_DIMS, ne);
      if (!t) return nullptr;
      for (int i = 0; i < GGML_MAX_DIMS; ++i) t->nb[i] = src->nb[i];
      t->data = static_cast<uint8_t *>(src->data) + offset;
      t->buffer = src->buffer;
      ggml_backend_sched_set_tensor_backend(g.sched, t, g.cuda);
      return t;
    };
    for (const auto &[source, tensor] : g_v41_prompt_skip_head->dsv41_kv_keys) {
      auto *t = borrow(tensor);
      if (!t) return false;
      kv_keys[source] = t;
    }
    for (const auto &[source, tensor] : g_v41_prompt_skip_head->dsv41_index_keys) {
      auto *t = borrow(tensor);
      if (!t) return false;
      index_keys[source] = t;
    }
    for (const auto &[source, tensor] : g_v41_prompt_skip_head->dsv41_index_masks) {
      // The head computed the selection mask for all S_head query rows; the
      // tail runs only the trailing g.S rows, so take the trailing columns.
      auto *t = borrow(tensor, g.S);
      if (!t) return false;
      index_masks[source] = t;
    }
  }
  auto *res = g.input;
  // The native V4.1 contract carries the prior FFN gate into attention.
  // Its first collapse selects the embedding's stream zero.
  float *seed_data = nullptr;
  auto *carry = v41_host_f32(g, g.ctx, {g.HC, g.S}, "dsv41_hc_seed", &seed_data);
  if (!carry) { LOG_ERROR("[DSV41-GPU-PREFILL] trunk build failed at line %d\n", __LINE__); return false; }
  const size_t carry_elements = (size_t)g.HC * g.S;
  if (g.dsv41_layer_lo == 0) {
    std::fill(seed_data, seed_data + carry_elements, 0.0f);
    for (int t = 0; t < g.S; ++t) seed_data[(size_t)t * g.HC] = 1.0f;
  } else {
    if (g.engine->hc_pending_pre_mix.size() != carry_elements) { LOG_ERROR("[DSV41-GPU-PREFILL] trunk build failed at line %d\n", __LINE__); return false; }
    std::memcpy(seed_data, g.engine->hc_pending_pre_mix.data(),
                carry_elements * sizeof(float));
  }
  g.dsv41_dspark_taps.clear();
  g.dsv41_dspark_rows = 0;
  int row0 = 0;
  uint64_t raw_rows_total = 0, ffn_rows_total = 0;
  for (int l = g.dsv41_layer_lo; l < g.dsv41_layer_hi; ++l) {
    g.S = shape.S - row0;
    g.pos_base = shape.pos + row0;
    g.positions = row0 > 0
        ? ggml_view_1d(g.ctx, shape.positions, g.S, (size_t)row0 * sizeof(int32_t))
        : shape.positions;
    raw_rows_total += g.S;
    g.dsv41_closure_raw_floor = plan.active() ? plan.rows[(size_t)l].raw0 : 0;
    const int *layer_tokens = token_ids + row0;
    const std::string p = "blk." + std::to_string(l) + ".";
    if (g.engine->spec_tap_request.active()) {
      const auto &tl = g.engine->spec_tap_request.layers;
      const int tap_rows = plan.active()
          ? dsv41_skip_tap_rows(plan.prompt_end, shape.pos, shape.S, g.engine->spec_tap_request.window)
          : std::min(g.S, std::max(1, g.engine->spec_tap_request.window));
      if (std::find(tl.begin(), tl.end(), l) != tl.end() && tap_rows > 0) {
        // The draft ring needs the last `swa` prompt positions: HC mean of this layer's input (build_hc_mean).
        const int rows = tap_rows;
        if (g.S < rows) {
          LOG_ERROR("[DSV41-PROMPT-CLOSURE] layer %d has %d input rows but needs %d tap rows\n",
                    l, g.S, rows);
          return false;
        }
        const size_t off = (size_t)(g.S - rows) * res->nb[2];
        ggml_tensor *acc = ggml_view_2d(g.ctx, res, g.D, rows, res->nb[2], off);
        for (int h = 1; h < g.HC; ++h)
          acc = ggml_add(g.ctx, acc, ggml_view_2d(g.ctx, res, g.D, rows, res->nb[2], off + (size_t)h * res->nb[1]));
        acc = ggml_scale(g.ctx, acc, 1.0f / (float)g.HC);
        ggml_set_output(acc);
        ggml_build_forward_expand(g.graph, acc);
        g.dsv41_dspark_taps.push_back(acc);
        g.dsv41_dspark_rows = rows;
      }
    }
    g_v41_prefill_sites.push_back({g.engine, l, g.S, g.pos_base, layer_tokens});
    auto *site = &g_v41_prefill_sites.back();
    if (std::find(c.dsv41_engram_layer_ids.begin(), c.dsv41_engram_layer_ids.end(), l)
          != c.dsv41_engram_layer_ids.end()) {
      // Gather straight into the graph's host input (8K tokens x 24 rows x 256 floats = 192 MiB per layer).
      const size_t row_floats = deepseek41_engram_row_floats(*g.engine);
      float *data = nullptr;
      auto *emb = row_floats ? v41_host_f32(g, g.ctx, {(int64_t)row_floats, g.S}, "dsv41_engram_rows", &data)
                             : nullptr;
      if (!emb || !data) { LOG_ERROR("[DSV41-GPU-PREFILL] trunk build failed at line %d\n", __LINE__); return false; }
      if (!deepseek41_engram_embedding_rows_into(*g.engine, l, g.S, g.pos_base, layer_tokens, data,
                                                 row_floats * (size_t)g.S)) { LOG_ERROR("[DSV41-GPU-PREFILL] trunk build failed at line %d\n", __LINE__); return false; }
      g.dsv41_engram_embeddings.emplace_back(l, emb);
      res = build_v41_engram(g, g.ctx, res, l, emb);
      if (!res) { LOG_ERROR("[DSV41-GPU-PREFILL] layer=%d Engram build failed\n", l); return false; }
      if (std::getenv("ZEROMOE_DSV41_TRACE_ENGRAM_DETAIL"))
        v41_mark_trace(g, "engram-out", l, res);
    }
    auto hc = [&](const char *stem, ggml_tensor *input, ggml_tensor *collapse,
                  ggml_tensor **post, ggml_tensor **comb, ggml_tensor **pre) {
      auto *fn = v41_weight(g, g.ctx, p + stem + "_fn.weight");
      auto *scale = v41_weight(g, g.ctx, p + stem + "_scale.weight");
      auto *base = v41_weight(g, g.ctx, p + stem + "_base.weight");
      if (!fn || !scale || !base) return (ggml_tensor *)nullptr;
      if (v41_prefill_f32() && !v41_native_f32() && ggml_is_quantized(fn->type))
        fn = ggml_cast(g.ctx, fn, GGML_TYPE_F32);
      return hc_pre(g, g.ctx, input, fn, scale, base, post, comb, pre, collapse);
    };
    ggml_tensor *post = nullptr, *comb = nullptr, *attn_pre = nullptr;
    ggml_tensor *cur = nullptr;
    if (row0 > 0 && plan.active() && v41_closure_shape_pad()) {
      auto *padded_res = ggml_pad_ext(g.ctx, res, 0, 0, 0, 0, row0, 0, 0, 0);
      auto *padded_carry = ggml_pad_ext(g.ctx, carry, 0, 0, row0, 0, 0, 0, 0, 0);
      const int retained_rows = g.S;
      g.S = shape.S;
      cur = hc("hc_attn", padded_res, padded_carry, &post, &comb, &attn_pre);
      g.S = retained_rows;
      if (!cur || !post || !comb || !attn_pre) {
        LOG_ERROR("[DSV41-GPU-PREFILL] layer=%d padded attention HC build failed\n", l);
        return false;
      }
      cur = v41_prefill_suffix(g.ctx, cur, retained_rows);
      post = v41_prefill_suffix(g.ctx, post, retained_rows);
      comb = v41_stream_suffix(g.ctx, comb, retained_rows);
      attn_pre = v41_prefill_suffix(g.ctx, attn_pre, retained_rows);
    } else {
      cur = hc("hc_attn", res, carry, &post, &comb, &attn_pre);
    }
    v41_mark_trace(g, "hc-attn-pre", l, cur);
    auto *norm = v41_weight(g, g.ctx, p + "attn_norm.weight");
    if (!cur || !norm) { LOG_ERROR("[DSV41-GPU-PREFILL] layer=%d HC/attention norm build failed\n", l); return false; }
    cur = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, cur, c.eps), norm);
    auto *attn = build_v41_attention(g, g.ctx, cur, l, shape.pos, kv_keys, index_keys, index_masks);
    if (!attn) { LOG_ERROR("[DSV41-GPU-PREFILL] layer=%d attention build failed\n", l); return false; }
    v41_mark_trace(g, "attn-out-projected", l, attn);
    res = hc_post(g, g.ctx, attn, res, post, comb);
    v41_mark_trace(g, "post-attn-streams", l, res);
    if (plan.active()) {
      // Keep two rows for the existing cluster's per-chunk output contract.
      // Only the final chunk's output is consumed by generation.
      const int full0 = std::max(row0,
          std::min(chunk.layers[(size_t)(l - g.dsv41_layer_lo)].full0, shape.S - 2));
      const int rows = shape.S - full0;
      if (full0 > row0) {
        res = v41_stream_suffix(g.ctx, res, rows);
        attn_pre = v41_prefill_suffix(g.ctx, attn_pre, rows);
        row0 = full0;
        g.S = rows;
        g.pos_base = shape.pos + row0;
      }
    }
    if (plan.active() && row0 > 0 && g.HC > 1 && v41_closure_shape_pad()) {
      // HC's mix projection also changes rounding when its batch is cropped.
      auto *padded_res = ggml_pad_ext(g.ctx, res, 0, 0, 0, 0, row0, 0, 0, 0);
      auto *padded_pre = ggml_pad_ext(g.ctx, attn_pre, 0, 0, row0, 0, 0, 0, 0, 0);
      const int retained_rows = g.S;
      g.S = shape.S;
      cur = hc("hc_ffn", padded_res, padded_pre, &post, &comb, &carry);
      g.S = retained_rows;
      if (!cur || !post || !comb || !carry) {
        LOG_ERROR("[DSV41-GPU-PREFILL] layer=%d padded HC build failed\n", l);
        return false;
      }
      cur = v41_prefill_suffix(g.ctx, cur, retained_rows);
      post = v41_prefill_suffix(g.ctx, post, retained_rows);
      comb = v41_stream_suffix(g.ctx, comb, retained_rows);
      carry = v41_prefill_suffix(g.ctx, carry, retained_rows);
    } else {
      cur = hc("hc_ffn", res, attn_pre, &post, &comb, &carry);
    }
    if (!cur) { LOG_ERROR("[DSV41-GPU-PREFILL] trunk build failed at line %d\n", __LINE__); return false; }
    if (std::getenv("ZEROMOE_DSV41_TRACE_HC_DETAIL")) {
      v41_mark_trace(g, "hc-attn-gate", l, ggml_cont(g.ctx, attn_pre));
      v41_mark_trace(g, "hc-ffn-gate", l, ggml_cont(g.ctx, carry));
      v41_mark_trace(g, "hc-ffn-post", l, ggml_cont(g.ctx, post));
      v41_mark_trace(g, "hc-ffn-comb", l, ggml_cont(g.ctx, comb));
    }
    v41_mark_trace(g, "hc-ffn-pre", l, cur);
    ffn_rows_total += g.S;
    if (plan.active())
      LOG_DEBUG("[DSV41-PROMPT-CLOSURE] layer=%d raw_pos=%d raw_rows=%lld ffn_pos=%d ffn_rows=%d\n",
                l, g.dsv41_layers.back().pos_base, (long long)g.dsv41_layers.back().raw_kv->ne[2],
                g.pos_base, g.S);
    site->S = g.S;
    site->pos_base = g.pos_base;
    site->token_ids = token_ids + row0;
    ggml_tensor *ffn = nullptr;
    if (zeromoe::graphsettings::active_settings().tun.cache_moe_graph.value != 0) {
      ffn = build_v41_cache_moe(g, cur, l, token_ids + row0, nullptr, shape.S);
    } else {
      ffn = ggml_map_custom1(g.ctx, cur, v41_moe_node, 1, site);
      if (ffn) ggml_backend_sched_set_tensor_backend(g.sched, ffn, g.cpu);
    }
    if (!ffn) { LOG_ERROR("[DSV41-GPU-PREFILL] layer=%d MoE build failed\n", l); return false; }
    v41_mark_trace(g, "moe-out", l, ffn);
    res = hc_post(g, g.ctx, ffn, res, post, comb);
    v41_mark_trace(g, "post-ffn-streams", l, res);
  }
  g.output = g.dsv41_layer_hi == g.n_layers ? hc_pre_reference(g.ctx, res, carry) : nullptr;
  // Keep the engine and cluster boundary ABI unchanged. Pruned prefix rows are
  // deliberately not valid hidden states and never participate in later layers.
  if (row0 > 0) {
    res = ggml_pad_ext(g.ctx, res, 0, 0, 0, 0, row0, 0, 0, 0);
    carry = ggml_pad_ext(g.ctx, carry, 0, 0, row0, 0, 0, 0, 0, 0);
    if (g.output) g.output = ggml_pad_ext(g.ctx, g.output, 0, 0, row0, 0, 0, 0, 0, 0);
  }
  g.final_streams = res;
  g.dsv41_final_pre_mix = carry;
  g.dsv41_kv_keys = std::move(kv_keys);
  g.dsv41_index_keys = std::move(index_keys);
  g.dsv41_index_masks = std::move(index_masks);
  if (plan.active())
    LOG_INFO("[DSV41-PROMPT-CLOSURE] prompt_end=%lld pos=%d tokens=%d layers=[%d,%d) "
             "raw_rows=%llu ffn_rows=%llu output_row0=%d\n",
             (long long)plan.prompt_end, shape.pos, shape.S, g.dsv41_layer_lo, g.dsv41_layer_hi,
             (unsigned long long)raw_rows_total, (unsigned long long)ffn_rows_total, row0);
  return g.dsv41_layer_hi != g.n_layers || g.output != nullptr;
}

bool build_v41_graph(FullGraph &g, const int *token_ids) {
  const auto &c = g.engine->model_file.architecture_config;
  if (g.dsv41_layer_hi <= g.dsv41_layer_lo ||
      ((g.dsv41_layer_lo != 0 || g.dsv41_layer_hi != g.n_layers) &&
       !v41_gpu_prefill_enabled()))
    return false;
  ggml_init_params ip = {};
  ip.mem_size = kTensorContextBytes;
  ip.no_alloc = true;
  if (!MemoryGuard::try_reserve_host_bytes(kTensorContextBytes))
    return false;
  g.context_reservation_bytes = kTensorContextBytes;
  g.ctx = ggml_init(ip);
  if (!g.ctx)
    return false;
  g.graph = ggml_new_graph_custom(g.ctx, kV41GraphSize, false);
  if (!g.graph)
    return false;

  // GPU prefill: the HC input streams are a graph-GPU input of the graph allocator (live until layer 0 has read them)
  // and the run uploads them straight from the engine's stream buffer. As a host input the scheduler copied them into
  // the graph workspace twice, once per view (2 x 640 MiB at 8K rows, 2 x 1.25 GiB at 16K).
  // Every HC stream starts as a copy of the token embedding (hc_expand_embedding): upload the [D, S] embeddings and
  // repeat them on the device, a quarter of the bytes (168 instead of 671 MB per 8K chunk).
  g.input_embedding = nullptr;
  if (!g.decode_mode && g.dsv41_layer_lo == 0 && g.S >= 1024 && v41_gpu_prefill_enabled() && g.cuda) {
    g.input_embedding = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, g.D, 1, g.S);
    if (!g.input_embedding) return false;
    ggml_set_input(g.input_embedding);
    ggml_set_name(g.input_embedding, "dsv41_full_input_embedding");
    ggml_backend_sched_set_tensor_backend(g.sched, g.input_embedding, g.cuda);
    g.input = ggml_repeat_4d(g.ctx, g.input_embedding, g.D, g.HC, g.S, 1);
    if (!g.input) return false;
    ggml_set_name(g.input, "dsv41_full_input");
    ggml_backend_sched_set_tensor_backend(g.sched, g.input, g.cuda);
  } else {
    g.input = host_input(g, g.ctx, GGML_TYPE_F32, {g.D, g.HC, g.S},
                         (size_t)g.D * g.HC * g.S * sizeof(float),
                         "dsv41_full_input");
  }
  if (!g.input)
    return false;
  g.dsv41_shape_leaves.clear();
  g.dsv41_row_index = nullptr;  // after the input: the host-input path reads host_inputs[0]
  if (!g.decode_mode && g.S > 1) {
    g.dsv41_row_index = host_input(g, g.ctx, GGML_TYPE_I32, {g.S}, (size_t)g.S * sizeof(int32_t), "dsv41_row_index");
    if (!g.dsv41_row_index) return false;
    auto *rows = static_cast<int32_t *>(g.dsv41_row_index->data);
    for (int i = 0; i < g.S; ++i) rows[i] = i;
  }
  int32_t *pos_data = nullptr;
  g.positions = v41_host_i32(g, g.ctx, g.S, "dsv41_full_positions", &pos_data);
  if (!g.positions)
    return false;
  for (int s = 0; s < g.S; ++s)
    pos_data[s] = g.pos_base + s;

  if (g.pos_base > 0 && !v41_gpu_prefill_enabled()) return false;  // chunks only on the GPU trunk
  if (v41_gpu_prefill_enabled()) {
    if (!build_v41_gpu_trunk(g, token_ids)) return false;
    const auto *out = resident(*g.engine, "output.weight");
    if (g.output && g.engine->qwen4exp_full_graph_logits_target && out &&
        out->device_ptr) {
      auto *out_norm = v41_weight(g, g.ctx, "output_norm.weight");
      auto *out_w = v41_weight(g, g.ctx, "output.weight");
      if (!out_norm || !out_w) return false;
      auto *last = ggml_cont(g.ctx, ggml_view_2d(
          g.ctx, g.output, g.D, 1, g.output->nb[1], (size_t)(g.S - 1) * g.output->nb[1]));
      g.logits = ggml_mul_mat(g.ctx, out_w,
                             ggml_mul(g.ctx, ggml_rms_norm(g.ctx, last, c.eps), out_norm));
      if (!g.logits) return false;
    }
  } else {
  g_v41_prefill_sites.clear();
  g_v41_hc_sites.clear();
  g_v41_prefill_sites.reserve((size_t)g.n_layers);
  g_v41_hc_sites.reserve((size_t)g.n_layers * 2);
  ggml_tensor *res = g.input;
  for (int l = g.dsv41_layer_lo; l < g.dsv41_layer_hi; ++l) {
    if (MemoryGuard::allocation_blocked())
      return false;
    g_v41_prefill_sites.push_back({g.engine, l, g.S, 0, token_ids});
    V41PrefillSite *site = &g_v41_prefill_sites.back();
    g_v41_hc_sites.push_back({g.engine, l, g.S, 0, 0});
    V41HcSite *attn_hc_site = &g_v41_hc_sites.back();
    g_v41_hc_sites.push_back({g.engine, l, g.S, 0, 1});
    V41HcSite *ffn_hc_site = &g_v41_hc_sites.back();
    if (std::find(c.dsv41_engram_layer_ids.begin(),
                  c.dsv41_engram_layer_ids.end(), l) !=
        c.dsv41_engram_layer_ids.end()) {
      auto *engram = ggml_map_custom1(g.ctx, res, v41_engram_node, 1, site);
      if (!engram)
        return false;
      ggml_backend_sched_set_tensor_backend(g.sched, engram, g.cpu);
      res = engram;
    }

    ggml_tensor *attn_args[] = {res};
    ggml_tensor *cur = ggml_custom_4d(
        g.ctx, GGML_TYPE_F32, g.D, g.S, 1, 1, attn_args, 1,
        v41_hc_pre_node, 1, attn_hc_site);
    if (!cur)
      return false;
    ggml_backend_sched_set_tensor_backend(g.sched, cur, g.cpu);
    ggml_tensor *attn = ggml_map_custom1(
        g.ctx, cur, v41_attention_node, 1, site);
    if (!attn)
      return false;
    ggml_backend_sched_set_tensor_backend(g.sched, attn, g.cpu);
    v41_keep_tensor(g, attn);
    ggml_tensor *post_attn_args[] = {attn, res};
    auto *post_attn = ggml_custom_4d(
        g.ctx, GGML_TYPE_F32, g.D, g.HC, g.S, 1, post_attn_args, 2,
        v41_hc_post_node, 1, attn_hc_site);
    if (!post_attn)
      return false;
    ggml_backend_sched_set_tensor_backend(g.sched, post_attn, g.cpu);
    res = post_attn;

    ggml_tensor *ffn_args[] = {res};
    cur = ggml_custom_4d(g.ctx, GGML_TYPE_F32, g.D, g.S, 1, 1, ffn_args, 1,
                         v41_hc_pre_node, 1, ffn_hc_site);
    if (!cur)
      return false;
    ggml_backend_sched_set_tensor_backend(g.sched, cur, g.cpu);
    auto *ffn = ggml_map_custom1(g.ctx, cur, v41_moe_node, 1,
                                 site);
    if (!ffn)
      return false;
    v41_keep_tensor(g, ffn);
    ggml_backend_sched_set_tensor_backend(g.sched, ffn, g.cpu);
    ggml_tensor *post_ffn_args[] = {ffn, res};
    auto *post_ffn = ggml_custom_4d(
        g.ctx, GGML_TYPE_F32, g.D, g.HC, g.S, 1, post_ffn_args, 2,
        v41_hc_post_node, 1, ffn_hc_site);
    if (!post_ffn)
      return false;
    ggml_backend_sched_set_tensor_backend(g.sched, post_ffn, g.cpu);
    res = post_ffn;
  }
  g.final_streams = res;
  g.output = ggml_cont(
      g.ctx, ggml_view_2d(g.ctx, res, g.D, g.S, res->nb[2], 0));
  }
  ggml_set_output(g.final_streams);
  ggml_build_forward_expand(g.graph, g.final_streams);
  if (g.output) {
    ggml_set_output(g.output);
    ggml_build_forward_expand(g.graph, g.output);
  }
  if (g.logits) {
    ggml_set_output(g.logits);
    ggml_build_forward_expand(g.graph, g.logits);
  }
  if (g.dsv41_final_pre_mix) {
    ggml_set_output(g.dsv41_final_pre_mix);
    ggml_build_forward_expand(g.graph, g.dsv41_final_pre_mix);
  }
  // The run reads back only raw_kv's last window rows and the compressor outputs' last S % ratio rows: those go to small
  // outputs, so the [qh, S] tensors free like any temporary (as outputs, 40 layers x 2-3 x 32 MiB stayed allocated to
  // the end of a 16K-row graph).
  const int kv_window = g.engine->sliding_window > 0 ? g.engine->sliding_window : g.engine->max_t;
  auto tail_rows = [&](ggml_tensor *t, int64_t rows, int64_t first) -> ggml_tensor * {
    if (first <= 0) return t;
    const int64_t row_floats = ggml_nelements(t) / rows;
    return ggml_cont(g.ctx, ggml_view_1d(g.ctx, t, (rows - first) * row_floats, (size_t)first * row_floats * sizeof(float)));
  };
  for (auto &lt : g.dsv41_layers) {
    const int64_t raw_rows = lt.raw_kv->ne[2];
    lt.raw_first = ggml_is_contiguous(lt.raw_kv) ? (int)std::max<int64_t>(0, raw_rows - kv_window) : 0;
    lt.raw_out = tail_rows(lt.raw_kv, raw_rows, lt.raw_first);
    ggml_set_output(lt.raw_out);
    ggml_build_forward_expand(g.graph, lt.raw_out);
    if (lt.comp_kv) {
      const int64_t rows = g.S, tail = g.S % lt.ratio;
      const bool cut = ggml_is_contiguous(lt.comp_kv) && ggml_nelements(lt.comp_kv) % rows == 0 &&
                       (!lt.comp_score || (ggml_is_contiguous(lt.comp_score) && ggml_nelements(lt.comp_score) % rows == 0));
      lt.comp_kv_tail = lt.comp_score_tail = nullptr;
      if (tail > 0) {
        lt.comp_kv_tail = cut ? tail_rows(lt.comp_kv, rows, rows - tail) : lt.comp_kv;
        ggml_set_output(lt.comp_kv_tail);
        ggml_build_forward_expand(g.graph, lt.comp_kv_tail);
        if (lt.comp_score) {
          lt.comp_score_tail = cut ? tail_rows(lt.comp_score, rows, rows - tail) : lt.comp_score;
          ggml_set_output(lt.comp_score_tail);
          ggml_build_forward_expand(g.graph, lt.comp_score_tail);
        }
      }
      ggml_set_output(lt.keys);
      ggml_build_forward_expand(g.graph, lt.keys);
      ggml_set_output(lt.indexer_keys);
      ggml_build_forward_expand(g.graph, lt.indexer_keys);
    }
  }
  if (g.dsv41_prompt_skip_cut > 0) {
    // The tail borrows the full history and selection mask, not just the
    // newly committed cache rows. Retaining the head arena alone does not
    // prevent the scheduler from reusing these tensors within the head.
    for (const auto &[source, keys] : g.dsv41_kv_keys)
      v41_keep_tensor(g, keys);
    for (const auto &[source, keys] : g.dsv41_index_keys)
      v41_keep_tensor(g, keys);
    for (const auto &[source, mask] : g.dsv41_index_masks)
      v41_keep_tensor(g, mask);
  }
  {
    // Mapped payload markers have no data dependency on their route node: check the graph order they rely on.
    std::unordered_map<const ggml_tensor *, int> at;
    for (int i = 0; i < ggml_graph_n_nodes(g.graph); ++i) at[ggml_graph_node(g.graph, i)] = i;
    for (const auto &site : g_v41_cache_sites) {
      if (!site || !site->payload_node) continue;
      for (const auto &po : site->payload_ops) {
        const auto r = at.find(site->payload_node), m = at.find(po->marker);
        if (r == at.end() || m == at.end() || r->second >= m->second) {
          LOG_ERROR("[GGML-DSV41-FULL] layer=%d mapped payload marker is not after its route node in graph order\n",
                    site->layer);
          return false;
        }
      }
    }
  }
  if (!graph_alloc_vram_headroom_ok(g, "[GGML-DSV41-FULL]")) {
    LOG_ERROR("[GGML-DSV41-FULL] VRAM headroom check refused the graph (nodes=%d)\n", ggml_graph_n_nodes(g.graph));
    return false;
  }
  if (!v41_bind_shape_leaves(g)) {
    LOG_ERROR("[GGML-DSV41-FULL] cannot bind the FILL shape sources\n");
    return false;
  }
  const bool v41_alloc_ok = ggml_backend_sched_alloc_graph(g.sched, g.graph);
  if (!v41_alloc_ok) {
    LOG_ERROR("[GGML-DSV41-FULL] scheduler graph allocation failed (nodes=%d)\n", ggml_graph_n_nodes(g.graph));
    return false;
  }
  if (g.expert.buffer || g.expert.capacity || g.expert_source_base ||
      g.expert_source_capacity || !g.expert_source_views.empty()) {
    LOG_ERROR("[GGML-DSV41-FULL] refusing graph with graph-owned MoE storage\n");
    return false;
  }
  g.graph_workspace_bytes = ggml_backend_sched_get_buffer_size(g.sched, g.cuda);
  LOG_INFO("[GGML-DSV41-PREFILL] gpu_trunk=%d tokens=%d cache_owned_experts=1\n",
           int(v41_gpu_prefill_enabled()), g.S);
  LOG_INFO("[GGML-DSV41-FULL] graph built layers=%d nodes=%d splits=%d "
           "workspace=%.2f GiB host_moe_callbacks=%d "
           "engram_tensor_inputs=%zu native_engram_layers=%zu "
           "graph-owned MoE bytes=0 "
           "(existing DDR/VRAM cache dispatcher)\n",
           g.n_layers, ggml_graph_n_nodes(g.graph),
           ggml_backend_sched_get_n_splits(g.sched),
           (double)g.graph_workspace_bytes / (1024.0 * 1024.0 * 1024.0),
           zeromoe::graphsettings::active_settings().tun.cache_moe_graph.value != 0 &&
                   v41_gpu_prefill_enabled()
               ? 0 : g.n_layers,
           g.dsv41_engram_embeddings.size(),
           std::count_if(c.dsv41_engram_layer_ids.begin(),
                         c.dsv41_engram_layer_ids.end(),
                         [&](int64_t l) { return l >= 0 && l < g.n_layers; }));
  if (!g.dsv41_engram_embeddings.empty()) g.dsv41_engram_filled_tokens.assign(token_ids, token_ids + g.S);
  g.ready = true;
  return true;
}

} // namespace

void v41_cache_moe_sites_reset() {
  for (auto &site : g_v41_decode_cache_sites)
    if (site)
      site->release();
  g_v41_decode_cache_sites.clear();
}

void v41_cache_moe_sites_drop(const FullGraph *g) {
  auto &sites = g_v41_decode_cache_sites;
  for (auto &site : sites)
    if (site && site->g == g) site->release();
  sites.erase(std::remove_if(sites.begin(), sites.end(),
                             [g](const auto &site) { return !site || site->g == g; }),
              sites.end());
}

void v41_decode_lane_stats_log_and_reset(uint64_t tokens) {
  auto &s = g_v41_decode_lane_stats;
  if (s.layers && tokens) {
    const double n = (double)tokens;
    LOG_INFO("[DSV41-DECODE-LANE] tokens=%llu layers=%llu misses=%llu cpu_experts=%llu cpu_jobs=%llu worker_ms=%.1f "
             "merge_wait_ms=%.1f (per token: misses %.2f, CPU experts %.2f, merge wait %.2f ms; %.3f ms per CPU expert)\n",
             (unsigned long long)tokens, (unsigned long long)s.layers, (unsigned long long)s.misses,
             (unsigned long long)s.cpu_experts, (unsigned long long)s.cpu_jobs, s.worker_ms, s.merge_wait_ms,
             s.misses / n, s.cpu_experts / n, s.merge_wait_ms / n,
             s.cpu_experts ? s.worker_ms / (double)s.cpu_experts : 0.0);
    LOG_INFO("[DSV41-DECODE-LANE-READS] read_jobs=%llu read_experts=%llu read_ms=%.1f read_job_ms=%.1f "
             "ddr_misses_to_gpu=%llu (per token: reading jobs %.2f, SSD experts %.2f, reading %.2f ms, rest of lane "
             "%.2f ms)\n",
             (unsigned long long)s.read_jobs, (unsigned long long)s.read_experts, s.read_ms, s.read_job_ms,
             (unsigned long long)s.read_layer_ddr_misses, s.read_jobs / n, s.read_experts / n, s.read_ms / n,
             (s.worker_ms - s.read_ms) / n);
    LOG_INFO("[DSV41-DECODE-ROUTE-NODE] per token: route %.3f + upload %.3f + payload %.3f = %.3f ms over %.1f layers\n",
             s.node_route_ms / n, s.node_upload_ms / n, s.node_payload_ms / n,
             (s.node_route_ms + s.node_upload_ms + s.node_payload_ms) / n, s.layers / n);
    LOG_INFO("[DSV41-DECODE-REUSE] window=%d cpu_misses=%llu first=%llu repeat=%llu (2nd=%llu 3-4th=%llu 5-8th=%llu 9+=%llu)\n",
             s.cpu_reuse_window,
             (unsigned long long)(s.cpu_reuse_first + s.cpu_reuse_repeat),
             (unsigned long long)s.cpu_reuse_first, (unsigned long long)s.cpu_reuse_repeat,
             (unsigned long long)s.cpu_reuse_hist[0], (unsigned long long)s.cpu_reuse_hist[1],
             (unsigned long long)s.cpu_reuse_hist[2], (unsigned long long)s.cpu_reuse_hist[3]);
    v41_profile_log_threads("end");
    LOG_INFO("[DSV41-DECODE-ADMIT] enabled=%d min_misses=%d copies_per_token=%d candidates=%llu admitted=%llu no_victim=%llu budget_skips=%llu\n",
             s.cpu_admit_enabled ? 1 : 0, s.cpu_admit_min_misses,
             s.cpu_admit_copies_per_token,
             (unsigned long long)s.cpu_admit_candidates,
             (unsigned long long)s.cpu_admit_success,
             (unsigned long long)s.cpu_admit_no_victim,
             (unsigned long long)s.cpu_admit_budget_skips);
    if (g_bounded_swap_stats.enabled) g_bounded_swap_stats.log_and_reset();
  }
  s = V41DecodeLaneStats{};
}

void v41_cache_moe_sites_release_holds() {
  for (auto &site : g_v41_decode_cache_sites)
    if (site)
      site->release();
}

ggml_tensor *v41_build_cache_moe(FullGraph &g, ggml_tensor *cur, int layer,
                                 const int *token_ids,
                                 const int *decode_pos) {
  return build_v41_cache_moe(g, cur, layer, token_ids, decode_pos);
}

ggml_tensor *v41_build_engram(FullGraph &g, ggml_context *ctx, ggml_tensor *res,
                              int layer, ggml_tensor *embedding) {
  return build_v41_engram(g, ctx, res, layer, embedding);
}

} // namespace glm5next_graph

using namespace glm5next_graph;

bool deepseek_v41_rebalance_prefill_dynamic_cache(
    StreamingEngine &engine, RAMSafetyManager &ram,
    const std::vector<uint64_t> &prefill_route_counts) {
  if (!engine.dsv41_strategy_test_isolation ||
      !engine.qwen_ram_preload_all_experts || !engine.gpu)
    return false;
  auto &topo = engine.gpu->topology;
  const size_t dynamic_slots =
      (size_t)std::max(0, topo.expert_compact_shared_dynamic_slots);
  const int n_experts = engine.model_file.architecture_config.n_experts;
  const int n_layers = engine.model_file.architecture_config.n_layers;
  if (!topo.expert_compact_layout || dynamic_slots == 0 || n_experts <= 0 ||
      n_layers <= 0 ||
      prefill_route_counts.size() < (size_t)n_layers * (size_t)n_experts)
    return false;

  struct Candidate { int layer; int expert; uint64_t count; };
  std::vector<std::vector<Candidate>> by_layer((size_t)n_layers);
  std::unordered_set<uint64_t> pinned;
  const auto key = [n_experts](int layer, int expert) {
    return ((uint64_t)(uint32_t)layer << 32) | (uint32_t)expert;
  };
  {
    std::lock_guard<std::recursive_mutex> lock(topo.cache_mutex);
    for (const auto &loc : topo.expert_vram_cache) {
      if (loc.pinned && loc.layer_idx >= 0 && loc.expert_id >= 0)
        pinned.insert(key(loc.layer_idx, loc.expert_id));
    }
  }
  size_t observed = 0;
  for (int layer = 0; layer < n_layers; ++layer) {
    auto &ranked = by_layer[(size_t)layer];
    for (int expert = 0; expert < n_experts; ++expert) {
      const uint64_t count = prefill_route_counts[
          (size_t)layer * (size_t)n_experts + (size_t)expert];
      if (!count) continue;
      ++observed;
      if (pinned.contains(key(layer, expert))) continue;
      ranked.push_back({layer, expert, count});
    }
    std::stable_sort(ranked.begin(), ranked.end(),
        [](const Candidate &a, const Candidate &b) {
          if (a.count != b.count) return a.count > b.count;
          return a.expert < b.expert;
        });
  }

  // Round-robin ranks across layers so one concentrated layer cannot use the
  // entire shared dynamic pool. The physical pool is global; its candidate
  // set is therefore a balanced extension of the pinned decode hot set.
  std::vector<Candidate> selected;
  selected.reserve(dynamic_slots);
  for (size_t rank = 0; selected.size() < dynamic_slots; ++rank) {
    bool added = false;
    for (int layer = 0; layer < n_layers && selected.size() < dynamic_slots;
         ++layer) {
      const auto &ranked = by_layer[(size_t)layer];
      if (rank >= ranked.size()) continue;
      selected.push_back(ranked[rank]);
      added = true;
    }
    if (!added) break;
  }
  if (selected.empty()) {
    LOG_WARN("[DSV41-PREFILL-DECODE-POOL] no non-pinned prompt experts to stage into the dynamic pool\n");
    return false;
  }

  std::string reason;
  if (!topo.reset_unpinned_expert_cache(dynamic_slots, &reason)) {
    LOG_WARN("[DSV41-PREFILL-DECODE-POOL] cannot reset shared dynamic slots: %s\n",
             reason.c_str());
    return false;
  }

  size_t uploaded = 0;
  size_t source_misses = 0;
  size_t uploaded_bytes = 0;
  for (const Candidate &candidate : selected) {
    if (topo.main_layer_has(candidate.layer, candidate.expert)) continue;
    auto *block = ram.get_expert(engine, candidate.layer, candidate.expert,
                                 false, true);
    if (!block || !block->slab_buffer) {
      ++source_misses;
      continue;
    }
    ram.ram_pin(*block);
    const size_t bytes = block->gate_proj.meta.size_bytes +
        block->up_proj.meta.size_bytes + block->down_proj.meta.size_bytes;
    const cudaEvent_t src_ev =
        block->write_pending_inflight ? block->pending_write_event : nullptr;
    auto *loc = topo.upload_expert(candidate.layer, candidate.expert,
                                   block->slab_buffer, bytes, -1, false, false,
                                   UINT32_MAX, ExpertUploadSource::Other, -1,
                                   false, false, src_ev);
    const bool ready = loc && loc->device_ptr && loc->upload_ready &&
        (!topo.expert_compact_layout || loc->pool_layer == -1);
    ram.ram_unpin(*block);
    if (!ready) {
      ++source_misses;
      continue;
    }
    ++uploaded;
    uploaded_bytes += bytes;
  }
  LOG_INFO("[DSV41-PREFILL-DECODE-POOL] prompt experts=%zu selected=%zu uploaded=%zu bytes=%.3f GB DDR_source_misses=%zu; shared preallocated slots were reused\n",
           observed, selected.size(), uploaded,
           (double)uploaded_bytes / 1.0e9, source_misses);
  return uploaded > 0;
}

bool deepseek_v41_full_graph_enabled() { return v41_full_graph_enabled(); }

int deepseek_v41_full_graph_device_expert_layers() {
  // The cache owns all expert storage; reserve no graph preload arena.
  return 0;
}

void deepseek_v41_full_graph_shutdown() {
  deepseek_v41_full_graph_decode_shutdown();
  g_v41_prompt_skip_head = nullptr;
  g_dsv41_graph.reset();
  g_v41_prefill_sites.clear();
  // DeepSeek's GraphCore borrows the shared GLM dense arena. Release it with
  // the other shared graph resources while the CUDA manager is still alive;
  // leaving the process-wide owner for static destruction calls cudaFree
  // after driver teardown.
  glm5next_full_graph_shutdown();
}

bool v41_full_graph_prepare_range(StreamingEngine &engine, int S,
                                  int pos_base, const int *token_ids,
                                  int range_lo, int range_hi,
                                  bool check_continuation, int prompt_skip_cut = 0);

bool deepseek_v41_full_graph_prepare(StreamingEngine &engine, int S,
                                     int pos_base, const int *token_ids) {
  const auto &c = engine.model_file.architecture_config;
  int lo = engine.cluster_layer_hi > 0 ? engine.cluster_layer_lo : 0;
  int hi = engine.cluster_layer_hi > 0 ? engine.cluster_layer_hi : c.n_layers;
  int cut = 0;
  if (engine.dsv41_prompt_skip && !engine.dsv41_prompt_skip_closure && engine.cluster_layer_hi > 0 &&
      engine.dsv41_prefill_prompt_end > 0) {
    const int skip = dsv41_prompt_skip_layer(c.n_layers, c.dsv4_compress_ratios,
                                             c.dsv41_engram_layer_ids);
    if (skip == lo && hi == c.n_layers) {
      cut = dsv41_prompt_skip_local_cut(pos_base, S, engine.dsv41_prefill_prompt_end,
                                        c.n_layers, c.dsv4_compress_ratios,
                                        c.dsv41_engram_layer_ids,
                                        c.sliding_window > 0 ? c.sliding_window : 128);
      if (cut > 0) {
        lo = skip;
        hi = skip + 1;
      }
    }
  }
  if (!v41_full_graph_prepare_range(engine, S, pos_base, token_ids, lo, hi, true, cut))
    return false;
  if (cut > 0) {
    LOG_INFO("[DSV41-PROMPT-SKIP] pos=%d tokens=%d prompt_end=%lld: %d row(s) stop after layer %d; tail starts at row %d\n",
             pos_base, S, (long long)engine.dsv41_prefill_prompt_end, cut, lo,
             std::max(0, S - std::max(2, S - cut)));
  }
  return true;
}

bool v41_full_graph_prepare_range(StreamingEngine &engine, int S,
                                  int pos_base, const int *token_ids,
                                  int range_lo, int range_hi,
                                  bool check_continuation, int prompt_skip_cut) {
  g_v41_attn_sub = std::max(0, engine.dsv41_prefill_graph_attn_sub);
  g_v41_moe_sub = g_v41_attn_sub > 0 ? std::max(0, engine.dsv41_prefill_graph_moe_sub) : 0;
  if (!v41_full_graph_enabled() || S <= 1 || pos_base < 0 || !token_ids ||
      engine.family_ops.family != ModelFamily::DeepSeek_V41)
    return false;
  const auto &c = engine.model_file.architecture_config;
  if (c.first_dense != 0 || c.hc_mult <= 1 ||
      c.dsv4_compress_ratios.size() < (size_t)c.n_layers)
    return false;
  if (check_continuation && pos_base > 0 && !deepseek_v41_prefill_continues_at(engine, pos_base)) return false;
  int64_t closure_end = 0;
  if (engine.dsv41_prompt_skip_closure &&
      engine.dsv41_prefill_prompt_end >= (int64_t)pos_base + S) {
    if (!v41_gpu_prefill_enabled()) {
      LOG_ERROR("[DSV41-PROMPT-CLOSURE] requires GPU prefill\n");
      engine.qwen4exp_full_graph_failure = "DeepSeek prompt closure requires GPU prefill";
      return false;
    }
    if (zeromoe::graphsettings::active_settings().tun.cache_moe_graph.value == 0) {
      LOG_ERROR("[DSV41-PROMPT-CLOSURE] requires graph cache MoE\n");
      engine.qwen4exp_full_graph_failure = "DeepSeek prompt closure requires graph cache MoE";
      return false;
    }
    const auto topology = dsv41_skip_topology(c.n_layers, c.dsv4_compress_ratios,
        c.dsv41_kv_source_layers, c.dsv41_engram_layer_ids, c.sliding_window);
    if (topology.layer < 0) {
      LOG_ERROR("[DSV41-PROMPT-CLOSURE] unsupported topology: %s\n", topology.error.c_str());
      engine.qwen4exp_full_graph_failure = "DeepSeek prompt closure topology is unsupported";
      return false;
    }
    closure_end = engine.dsv41_prefill_prompt_end;
  }
  int64_t reference_raw_floor = 0;
  const int window = c.sliding_window > 0 ? c.sliding_window : 128;
  if (engine.dsv41_prompt_skip && engine.cluster_layer_hi == c.n_layers &&
      engine.dsv41_prefill_prompt_end >= (int64_t)pos_base + S &&
      std::getenv("ZEROMOE_DSV41_REFERENCE_PRUNED_RAW") &&
      engine.cluster_layer_lo == dsv41_prompt_skip_layer(c.n_layers, c.dsv4_compress_ratios,
                                                         c.dsv41_engram_layer_ids)) {
    // The pinned single-sequence reference masks pruned rows after the last KV owner.
    reference_raw_floor = std::max<int64_t>(0, engine.dsv41_prefill_prompt_end - window);
  }
  if (g_dsv41_graph && g_dsv41_graph->ready &&
      g_dsv41_graph->engine == &engine && g_dsv41_graph->S == S && g_dsv41_graph->pos_base == pos_base &&
      g_dsv41_graph->dsv41_layer_lo == range_lo && g_dsv41_graph->dsv41_layer_hi == range_hi &&
      g_dsv41_graph->dsv41_prompt_skip_cut == prompt_skip_cut &&
      g_dsv41_graph->dsv41_closure_prompt_end == closure_end &&
      (closure_end == 0 ||
       (g_dsv41_graph->dsv41_closure_tap_layers == engine.spec_tap_request.layers &&
        g_dsv41_graph->dsv41_closure_tap_window == engine.spec_tap_request.window)) &&
      g_dsv41_graph->dsv41_reference_raw_floor == reference_raw_floor) {
    g_dsv41_graph->dsv41_tokens = token_ids;
    for (auto &site : g_v41_prefill_sites)
      site.token_ids = token_ids + (site.pos_base - pos_base);
    for (const auto &site : g_v41_cache_sites)
      if (site->g == g_dsv41_graph.get())
        site->tokens = token_ids + (site->pos_base - pos_base);
    // A graph prepared for these exact tokens already holds their Engram rows: the bench and the prefill driver
    // prepare the same chunk twice, and refilling read every row from storage again (0.6 s per 8K chunk, the row
    // cache is smaller than one chunk). Skipping it leaves the hash state as the second call would: position 0
    // recomputes the same history, and a later chunk returns the batch hashed at its build.
    auto &filled = g_dsv41_graph->dsv41_engram_filled_tokens;
    const bool engram_fresh = filled.size() == (size_t)S && std::equal(filled.begin(), filled.end(), token_ids);
    if (!engram_fresh) filled.clear();
    for (const auto &[layer, tensor] : g_dsv41_graph->dsv41_engram_embeddings) {
      if (engram_fresh) break;
      std::vector<float> rows;
      if (!deepseek41_engram_embedding_rows(engine, layer, S, pos_base,
                                            token_ids, rows) ||
          !tensor || rows.size() * sizeof(float) != ggml_nbytes(tensor))
        return false;
      std::memcpy(tensor->data, rows.data(), rows.size() * sizeof(float));
    }
    if (!engram_fresh && !g_dsv41_graph->dsv41_engram_embeddings.empty()) filled.assign(token_ids, token_ids + S);
    return true;
  }
  g_dsv41_graph.reset();
  g_v41_prefill_sites.clear();

  auto g = std::make_unique<FullGraph>();
  g->engine = &engine;
  g->device = engine.gpu_device_id >= 0 ? engine.gpu_device_id : 0;
  g->S = S;
  g->pos_base = pos_base;
  g->dsv41_closure_prompt_end = closure_end;
  g->dsv41_closure_tap_layers = engine.spec_tap_request.layers;
  g->dsv41_closure_tap_window = engine.spec_tap_request.window;
  g->dsv41_tokens = token_ids;
  g->D = c.hidden;
  g->HC = std::max(1, c.hc_mult);
  g->n_layers = c.n_layers;
  g->dsv41_layer_lo = range_lo;
  g->dsv41_layer_hi = range_hi;
  g->dsv41_prompt_skip_cut = prompt_skip_cut;
  g->dsv41_reference_raw_floor = reference_raw_floor;
  g->H = c.n_heads;
  g->qk_nope = c.qk_nope;
  g->qk_rope = c.qk_rope;
  g->o_group_count = c.o_group_count;
  g->o_lora_rank = c.o_lora_rank;
  g->sliding_window = c.sliding_window;
  g->first_dense = c.first_dense;
  g->cuda = static_cast<ggml_backend_t>(ggml_shared_backend(g->device));
  g->cpu = ggml_backend_cpu_init();
  if (g->cpu) {
    ggml_backend_cpu_set_n_threads(g->cpu, engine.omp_max_threads);
  }
  if (!g->cuda || !g->cpu)
    return false;
  // GPU graph nodes borrow native dense/cache device pointers. The host
  // callback path remains available as the numerical reference.
  std::vector<ggml_backend_t> backends{g->cuda};
  if (v41_gpu_prefill_enabled() &&
      zeromoe::graphsettings::active_settings().tun.cache_moe_graph.value != 0) {
    for (int vi : engine.gpu->topology.vault_gpus) {
      const auto &dev = engine.gpu->topology.devices[(size_t)vi];
      if (dev.id != g->device && dev.expert_cache_pool) {
        if (g->gpu1) return false; // this bridge supports the requested two GPUs
        g->gpu1 = static_cast<ggml_backend_t>(ggml_shared_backend(dev.id));
        if (!g->gpu1) return false;
        backends.push_back(g->gpu1);
      }
    }
  }
  backends.push_back(g->cpu);
  g->sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(),
                                    kV41GraphSize, false, true);
  if (!g->sched)
    return false;

  if (!build_v41_graph(*g, token_ids)) {
    if (v41_gpu_prefill_enabled()) {
      engine.qwen4exp_full_graph_failure = "DeepSeek GPU prefill graph construction failed";
      LOG_ERROR("[DSV41-GPU-PREFILL] %s; request stopped\n",
                engine.qwen4exp_full_graph_failure.c_str());
    }
    return false;
  }
  g_dsv41_graph = std::move(g);
  LOG_INFO("[GGML-DSV41-FULL] graph prepared for prompt S=%d pos_base=%d\n", S, pos_base);
  return true;
}

bool deepseek_v41_prefill_continuation_supported(const StreamingEngine &engine) {
  return v41_full_graph_enabled() && v41_gpu_prefill_enabled() && engine.sliding_window > 0;
}

bool deepseek_v41_prefill_continues_at(const StreamingEngine &engine, int pos_base) {
  if (!deepseek_v41_prefill_continuation_supported(engine) || pos_base <= 0 || pos_base != g_v41_prefill_next_pos)
    return false;
  // A chunk starts on a block boundary of every compressed layer, so no compressor rows are pending.
  const auto &c = engine.model_file.architecture_config;
  for (int64_t r : c.dsv4_compress_ratios)
    if (r > 0 && pos_base % r != 0) return false;
  for (const auto &st : engine.dsv41_compressed)
    if (st.enabled() && st.pending_count != 0) return false;
  return true;
}

void deepseek_v41_prefill_forget_continuation() { g_v41_prefill_next_pos = -1; }

bool v41_prompt_skip_tail_run(StreamingEngine &engine,
                              std::unique_ptr<FullGraph> head,
                              float *hidden_states, int S, int pos_base) {
  const int cut = head ? head->dsv41_prompt_skip_cut : 0;
  if (!head || cut <= 0 || cut > S || S <= 1 || !head->dsv41_tokens) return false;
  const auto &c = engine.model_file.architecture_config;
  const int tail_S = std::min(S, std::max(2, S - cut));
  const int tail_pos = pos_base + S - tail_S;
  const int tail_lo = head->dsv41_layer_hi;
  const int *tail_tokens = head->dsv41_tokens + (S - tail_S);
  const size_t row_stream = (size_t)head->D * head->HC;
  const size_t row_carry = (size_t)head->HC;
  const float *full_streams = engine.hc_stream_data();
  if (engine.hc_stream_elems() < (size_t)S * row_stream ||
      engine.hc_final_pre_mix.size() != (size_t)S * row_carry)
    return false;
  std::vector<float> tail_streams(full_streams + (size_t)(S - tail_S) * row_stream,
                                  full_streams + (size_t)S * row_stream);
  std::vector<float> tail_carry(engine.hc_final_pre_mix.begin() + (S - tail_S) * row_carry,
                                engine.hc_final_pre_mix.end());
  engine.hc_stream_buf = std::move(tail_streams);
  engine.hc_pending_pre_mix = std::move(tail_carry);

  // The global MoE site list is rebuilt for the tail. Release those sites
  // now, but retain `head`: its KV/indexer/mask device tensors are borrowed
  // by the tail graph.
  v41_cache_moe_sites_drop(head.get());
  g_v41_prompt_skip_head = head.get();
  bool ran = false;
  try {
    const bool built = v41_full_graph_prepare_range(engine, tail_S, tail_pos,
                                                    tail_tokens, tail_lo,
                                                    c.n_layers, false);
    if (!built) {
      g_v41_prompt_skip_head = nullptr;
      LOG_ERROR("[DSV41-PROMPT-SKIP] tail graph build failed layers=[%d,%d) S=%d pos=%d\n",
                tail_lo, c.n_layers, tail_S, tail_pos);
      return false;
    }
    ran = deepseek_v41_full_graph_run(
        engine, hidden_states + (size_t)(S - tail_S) * head->D,
        tail_S, tail_pos, nullptr);
  } catch (...) {
    // Do not leave a graph holding borrowed tensors after its source dies.
    g_dsv41_graph.reset();
    g_v41_prompt_skip_head = nullptr;
    throw;
  }
  g_v41_prompt_skip_head = nullptr;
  if (!ran) return false;

  // The cluster protocol carries full-chunk buffers. Far rows have no
  // meaningful tail output by design; retain their zero initialization and
  // put the exact trailing rows back at their original offsets.
  std::vector<float> full_out((size_t)S * row_stream, 0.0f);
  std::memcpy(full_out.data() + (size_t)(S - tail_S) * row_stream,
              engine.hc_stream_data(), (size_t)tail_S * row_stream * sizeof(float));
  std::vector<float> full_mix((size_t)S * row_carry, 0.0f);
  std::memcpy(full_mix.data() + (size_t)(S - tail_S) * row_carry,
              engine.hc_final_pre_mix.data(), (size_t)tail_S * row_carry * sizeof(float));
  engine.hc_stream_buf = std::move(full_out);
  engine.hc_final_pre_mix = std::move(full_mix);
  return true;
}

bool deepseek_v41_full_graph_run(StreamingEngine &engine, float *hidden_states,
                                 int S, int pos_base, const int *) {
  if (!v41_full_graph_enabled() || !hidden_states || S <= 1 || pos_base < 0 ||
      !g_dsv41_graph || !g_dsv41_graph->ready ||
      g_dsv41_graph->engine != &engine || g_dsv41_graph->S != S || g_dsv41_graph->pos_base != pos_base)
    return false;
  std::unique_ptr<FullGraph> graph = std::move(g_dsv41_graph);
  FullGraph &g = *graph;
  struct FailureGuard {
    StreamingEngine &engine;
    bool done = false;
    ~FailureGuard() {
      if (!done && v41_gpu_prefill_enabled())
        engine.qwen4exp_full_graph_failure = "DeepSeek GPU prefill graph execution failed";
    }
  } failure{engine};
  struct PrefillSiteCleanup {
    ~PrefillSiteCleanup() {
      // Also runs on a compute exception: never release weights while a
      // CUDA split might still be reading them.
      if (!g_v41_cache_sites.empty()) {
        auto *g = g_v41_cache_sites.front()->g;
        ggml_backend_sched_synchronize(g->sched);
        g_v41_cache_sites.clear();
      }
      g_v41_prefill_sites.clear();
      g_v41_hc_sites.clear();
    }
  } cleanup_sites;
  if (g.expert.buffer || g.expert.capacity || g.expert_source_base ||
      g.expert_source_capacity || !g.expert_source_views.empty()) {
    LOG_ERROR("[GGML-DSV41-FULL] refusing run: graph-owned MoE storage found\n");
    return false;
  }
  const bool device_input = g.input_embedding && g.input_embedding->buffer &&
                            !ggml_backend_buffer_is_host(g.input_embedding->buffer);
  if (engine.hc_stream_elems() < (size_t)g.D * g.HC * S ||
      (!device_input && g.host_inputs.empty()))
    return false;
  if (device_input) {
    // The graph repeats the embeddings into the HC streams; they must be what the engine expanded.
    const float *streams = engine.hc_stream_data();
    for (const int row : {0, S - 1})
      for (int h = 0; h < g.HC; ++h)
        if (std::memcmp(streams + ((size_t)row * g.HC + h) * g.D, hidden_states + (size_t)row * g.D,
                        (size_t)g.D * sizeof(float)) != 0) {
          LOG_ERROR("[GGML-DSV41-FULL] prefill HC streams are not the expanded embeddings (row %d stream %d)\n", row, h);
          return false;
        }
    ggml_backend_tensor_set(g.input_embedding, hidden_states, 0, (size_t)g.D * S * sizeof(float));
  } else {
    // 671 MB at 8K rows: one thread copies it in 0.25 s, so split it across the CPU pool.
    const size_t total = (size_t)g.D * g.HC * S * sizeof(float);
    auto *dst = static_cast<char *>(g.host_inputs[0]);
    const auto *src = reinterpret_cast<const char *>(engine.hc_stream_data());
    constexpr size_t kPart = 8u << 20;
    const long long parts = (long long)((total + kPart - 1) / kPart);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < parts; ++i) {
      const size_t off = (size_t)i * kPart;
      std::memcpy(dst + off, src + off, std::min(kPart, total - off));
    }
  }
  // Use the same live physical-memory floor as host allocations. The former
  // graph-only 8 GiB check admitted compute after the host had lost most of
  // the headroom required to survive large pinned DDR pools.
  const long kMinAvailableMiB = MemoryGuard::stop_limit_mb();
  const long avail_mb = MemoryGuard::read_available_mb();
  if (avail_mb >= 0 && avail_mb < kMinAvailableMiB) {
    LOG_ERROR("[GGML-DSV41-FULL] refusing graph compute: MemAvailable=%ld MiB "
              "< %ld MiB\n",
              avail_mb, kMinAvailableMiB);
    return false;
  }
  LOG_INFO("[GGML-DSV41-FULL] compute start S=%d nodes=%d\n", S,
           ggml_graph_n_nodes(g.graph));
  const ggml_status graph_status =
      ggml_backend_sched_graph_compute_async(g.sched, g.graph);
  ggml_backend_sched_synchronize(g.sched);
  LOG_INFO("[GGML-DSV41-FULL] compute complete status=%d\n",
           (int)graph_status);
  if (graph_status != GGML_STATUS_SUCCESS)
    return false;
  for (const auto &trace : g_v41_trace_tensors) {
    std::vector<float> values((size_t)ggml_nelements(trace.tensor));
    ggml_backend_tensor_get(trace.tensor, values.data(), 0, values.size() * sizeof(float));
    if (trace.last_only) {
      dsv41_trace::save(trace.label.c_str(), trace.layer, trace.pos_base, values.data(), values.size());
      continue;
    }
    const size_t row = values.size() / (size_t)trace.rows;
    dsv41_trace::save(trace.label.c_str(), trace.layer, trace.pos_base, values.data() + (trace.rows - 1) * row, row);
    const std::string seq_label = trace.label + "-seq";
    dsv41_trace::save(seq_label.c_str(), trace.layer, trace.pos_base, values.data(), values.size());
  }

  // A whole-model prefill reads its output from g.output; the next chunk or decode step expands new embeddings into
  // the stream buffer. Only a layer range (the cluster's next range), the prompt-skip tail and the HC-mean fallback
  // below read the final streams (671 MB per 8K chunk).
  const bool streams_unused = g.input_embedding && g.dsv41_final_pre_mix && g.dsv41_layer_hi == g.n_layers &&
                              g.dsv41_prompt_skip_cut <= 0;
  if (!streams_unused)
    ggml_backend_tensor_get(g.final_streams, engine.hc_stream_data(), 0,
                            (size_t)g.D * g.HC * S * sizeof(float));
  if (g.dsv41_final_pre_mix) {
    if (pos_base == 0) engine.dsv41_prefill_resume_floor = 0;
    if (g.dsv41_closure_prompt_end > 0)
      engine.dsv41_prefill_resume_floor = std::min<int64_t>(g.dsv41_closure_prompt_end, pos_base + S);
    const int qh = g.qk_nope + g.qk_rope;
    const int window = engine.sliding_window > 0 ? engine.sliding_window : engine.max_t;
    // A prompt's first chunk starts a new state; a later chunk appends its rows at pos_base.
    if (pos_base == 0)
      for (auto &state : engine.dsv41_compressed) state.reset();
    // The GPU head-attention and indexer mirrors and the decode graphs' device copies hold an older window,
    // compressed keys and indexer keys; drop them with the host state.
    if (engine.gpu) engine.gpu->dsv41_head_attention_invalidate();
    deepseek_v41_decode_forget_attention_state();
    for (const auto &lt : g.dsv41_layers) {
      const int raw_rows = static_cast<int>(lt.raw_kv->ne[2]);
      // Only the last window rows reach the sliding cache: read just those (8K rows x 40 layers was 640 MiB).
      const int first_raw = std::max(0, raw_rows - window);
      std::vector<float> raw((size_t)(raw_rows - first_raw) * qh);
      // raw_out holds raw_kv's rows from raw_first on.
      if (!lt.raw_out || first_raw < lt.raw_first ||
          ggml_nbytes(lt.raw_out) < (size_t)(raw_rows - lt.raw_first) * qh * sizeof(float)) return false;
      ggml_backend_tensor_get(lt.raw_out, raw.data(), (size_t)(first_raw - lt.raw_first) * qh * sizeof(float),
                              raw.size() * sizeof(float));
      for (int t = first_raw; t < raw_rows; ++t)
        std::memcpy(engine.KVc[(size_t)lt.layer] + (size_t)((lt.pos_base + t) % window) * qh,
                    raw.data() + (size_t)(t - first_raw) * qh, (size_t)qh * sizeof(float));
      if (!lt.keys) continue;
      auto &state = engine.dsv41_compressed[(size_t)lt.layer];
      const int blocks = S / lt.ratio, first = pos_base / lt.ratio;
      const size_t ikd = (size_t)state.indexer_key_dim;
      if ((size_t)(first + blocks) * qh > state.keys.size() ||
          ggml_nbytes(lt.indexer_keys) != (size_t)blocks * ikd * sizeof(float) ||
          (size_t)(first + blocks) * ikd > state.indexer_keys.size()) return false;
      ggml_backend_tensor_get(lt.keys, state.keys.data() + (size_t)first * qh, 0, (size_t)blocks * qh * sizeof(float));
      ggml_backend_tensor_get(lt.indexer_keys, state.indexer_keys.data() + (size_t)first * ikd, 0,
                              ggml_nbytes(lt.indexer_keys));
      const int tail = S % lt.ratio;
      state.pending_count = tail;
      if (tail) {
        // The tails hold the last tail rows, or are the full tensors when those could not be cut.
        const size_t bytes = (size_t)tail * qh * sizeof(float);
        if (!lt.comp_kv_tail || (lt.comp_score && !lt.comp_score_tail) || ggml_nbytes(lt.comp_kv_tail) < bytes) return false;
        const size_t offset = lt.comp_kv_tail == lt.comp_kv ? (size_t)(S - tail) * qh * sizeof(float) : 0;
        ggml_backend_tensor_get(lt.comp_kv_tail, state.pending_kv.data(), offset, bytes);
        if (lt.comp_score)
          ggml_backend_tensor_get(lt.comp_score_tail, state.pending_score.data(),
                                  lt.comp_score_tail == lt.comp_score ? (size_t)(S - tail) * qh * sizeof(float) : 0, bytes);
      }
    }
    if (const int src = engine.dsv41_mirror_kv_source; src >= 0) {
      // The mirrored source's prompt rows, as the owner's prefill leaves them in its state.
      auto &state = engine.dsv41_compressed[(size_t)src];
      const int rf = engine.dsv41_mirror_row_floats(), ikd = state.indexer_key_dim;
      if (state.ratio != 1 || engine.dsv41_mirror_rows.size() != (size_t)S * rf ||
          (size_t)(pos_base + S) * qh > state.keys.size() ||
          (size_t)(pos_base + S) * ikd > state.indexer_keys.size()) return false;
      for (int t = 0; t < S; ++t) {
        const size_t row = (size_t)(pos_base + t);
        std::memcpy(state.keys.data() + row * qh, engine.dsv41_mirror_rows.data() + (size_t)t * rf,
                    (size_t)qh * sizeof(float));
        std::memcpy(state.indexer_keys.data() + row * ikd, engine.dsv41_mirror_rows.data() + (size_t)t * rf + qh,
                    (size_t)ikd * sizeof(float));
      }
    }
    // The next chunk may continue here once the prompt's state is complete; an odd end leaves rows pending.
    g_v41_prefill_next_pos = pos_base + S;
    engine.hc_final_pre_mix.resize((size_t)S * g.HC);
    ggml_backend_tensor_get(g.dsv41_final_pre_mix, engine.hc_final_pre_mix.data(), 0,
                            engine.hc_final_pre_mix.size() * sizeof(float));
    if (g.dsv41_closure_prompt_end > 0) {
      engine.spec_taps.prefill.clear();
      engine.spec_taps.prefill_rows = 0;
    }
    if (!g.dsv41_dspark_taps.empty()) {
      const size_t ntap = g.dsv41_dspark_taps.size(), rows = (size_t)g.dsv41_dspark_rows;
      std::vector<float> col(rows * g.D);
      engine.spec_taps.prefill.assign(rows * ntap * g.D, 0.0f);
      for (size_t k = 0; k < ntap; ++k) {
        ggml_backend_tensor_get(g.dsv41_dspark_taps[k], col.data(), 0, col.size() * sizeof(float));
        for (size_t t = 0; t < rows; ++t)
          std::memcpy(engine.spec_taps.prefill.data() + (t * ntap + k) * g.D, col.data() + t * g.D,
                      (size_t)g.D * sizeof(float));
      }
      engine.spec_taps.prefill_rows = (int)rows;
      engine.spec_taps.prefill_pos0 = pos_base + S - (int)rows;
    }
  }
  if (g.dsv41_prompt_skip_cut > 0) {
    // The head has committed its cache and carry, but only the tail can
    // produce the retained rows and logits for the worker's layer range.
    const bool tail_ok = v41_prompt_skip_tail_run(engine, std::move(graph),
                                                  hidden_states, S, pos_base);
    engine.deepseek_v4_full_graph_output_ready = tail_ok;
    failure.done = tail_ok;
    return tail_ok;
  }
  if (g.dsv41_final_pre_mix) {
    if (g.output)
      ggml_backend_tensor_get(g.output, hidden_states, 0, (size_t)S * g.D * sizeof(float));
    if (g.logits) {
      if (!engine.qwen4exp_full_graph_logits_target ||
          engine.qwen4exp_full_graph_logits_target_size != (size_t)g.logits->ne[0]) {
        LOG_ERROR("[DSV41-GPU-PREFILL] invalid logits target for graph output\n");
        return false;
      }
      ggml_backend_tensor_get(g.logits, engine.qwen4exp_full_graph_logits_target, 0,
                              ggml_nbytes(g.logits));
      engine.qwen4exp_full_graph_logits_ready = true;
    }
    engine.deepseek_v4_full_graph_output_ready = g.output != nullptr;
    failure.done = true;
    return true;
  }
  const size_t final_mix_n = (size_t)S * g.HC;
  if (engine.hc_final_pre_mix.size() != final_mix_n)
    return false;
  if (!g.output) {
    engine.deepseek_v4_full_graph_output_ready = false;
    failure.done = true;
    return true;
  }
  for (int s = 0; s < S; ++s) {
    float *out = hidden_states + (size_t)s * g.D;
    const float *streams = engine.hc_stream_data() +
                           (size_t)s * g.HC * g.D;
    const float *mix = engine.hc_final_pre_mix.data() + (size_t)s * g.HC;
    std::fill(out, out + g.D, 0.0f);
    for (int h = 0; h < g.HC; ++h)
      for (int d = 0; d < g.D; ++d)
        out[d] += mix[h] * streams[(size_t)h * g.D + d];
  }
  engine.deepseek_v4_full_graph_output_ready = true;
  failure.done = true;
  return true;
}

#else

bool deepseek_v41_rebalance_prefill_dynamic_cache(
    StreamingEngine &, RAMSafetyManager &,
    const std::vector<uint64_t> &) {
  return false;
}

bool deepseek_v41_full_graph_enabled() { return false; }
int deepseek_v41_full_graph_device_expert_layers() { return 0; }
bool deepseek_v41_full_graph_prepare(StreamingEngine &, int, int, const int *) {
  return false;
}
bool deepseek_v41_prefill_continuation_supported(const StreamingEngine &) { return false; }
bool deepseek_v41_prefill_continues_at(const StreamingEngine &, int) { return false; }
void deepseek_v41_prefill_forget_continuation() {}
bool deepseek_v41_full_graph_run(StreamingEngine &, float *, int, int,
                                 const int *) {
  return false;
}
void deepseek_v41_full_graph_shutdown() {}

#endif
