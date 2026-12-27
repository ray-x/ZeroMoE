#include "hardware_facts.hpp"

#include "gguf_loader.hpp"
#include "hardware_policy.hpp"
#include "host_meminfo.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <thread>

#include <cuda_runtime.h>

#include "ggml-cpu.h"
#include "ggml.h"

namespace zeromoe {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

int physical_core_count(int logical) {
  std::set<std::string> cores;
  for (int cpu = 0; cpu < 4096; ++cpu) {
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                    "/topology/thread_siblings_list");
    std::string siblings;
    if (!f || !std::getline(f, siblings)) break;
    cores.insert(siblings);
  }
  return cores.empty() ? logical : std::min(logical, (int)cores.size());
}

// Copies expert-sized pieces from pinned RAM to one GPU and returns GB/s, 0 on failure.
double copy_rate(int device, const char *host, size_t bytes, size_t piece) {
  if (cudaSetDevice(device) != cudaSuccess) return 0.0;
  void *dst = nullptr;
  if (cudaMalloc(&dst, bytes) != cudaSuccess) return 0.0;
  cudaStream_t stream = nullptr;
  double rate = 0.0;
  if (cudaStreamCreate(&stream) == cudaSuccess) {
    // The first pass wakes the link from its idle speed and is not timed.
    bool ok = cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
              cudaStreamSynchronize(stream) == cudaSuccess;
    const auto start = Clock::now();
    size_t copied = 0;
    for (int pass = 0; ok && pass < 4; ++pass)
      for (size_t at = 0; ok && at + piece <= bytes; at += piece, copied += piece)
        ok = cudaMemcpyAsync((char *)dst + at, host + at, piece, cudaMemcpyHostToDevice, stream) ==
             cudaSuccess;
    ok = ok && cudaStreamSynchronize(stream) == cudaSuccess;
    const double ms = ms_since(start);
    if (ok && ms > 0.0) rate = (double)copied / (ms * 1.0e6);
    cudaStreamDestroy(stream);
  }
  cudaFree(dst);
  return rate;
}

void measure_copies(HardwareFacts &facts, size_t expert_bytes) {
  constexpr size_t kBytes = size_t{64} << 20;
  const size_t piece = std::clamp<size_t>(expert_bytes, size_t{1} << 20, kBytes);
  int caller_device = -1;
  cudaGetDevice(&caller_device);
  void *host = nullptr;
  if (cudaMallocHost(&host, kBytes) == cudaSuccess) {
    std::memset(host, 1, kBytes);
    for (auto &g : facts.gpus)
      g.alone_gbps = g.together_gbps = copy_rate(g.device, (const char *)host, kBytes, piece);
    if (facts.gpus.size() > 1) {
      std::vector<std::thread> threads;
      for (auto &g : facts.gpus)
        threads.emplace_back([&g, host, piece] {
          g.together_gbps = copy_rate(g.device, (const char *)host, kBytes, piece);
        });
      for (auto &t : threads) t.join();
    }
    cudaFreeHost(host);
  }
  if (caller_device >= 0) cudaSetDevice(caller_device);
}

constexpr int kCpuGroup = 4;

// Runs different experts one after another, so their weights come from RAM and not from the CPU
// caches; then again in groups of kCpuGroup in one operation, where the threads wait for each other
// less often.
void measure_cpu_expert(HardwareFacts &facts, const ExpertShape &e) {
  const auto known = [](int type, int64_t cols, int64_t rows, size_t bytes) {
    return type >= 0 && type < GGML_TYPE_COUNT && ggml_blck_size((ggml_type)type) > 0 &&
           cols % ggml_blck_size((ggml_type)type) == 0 &&
           ggml_row_size((ggml_type)type, cols) * (size_t)rows == bytes;
  };
  const bool gated = e.gate_bytes > 0;
  if (e.n_embd <= 0 || e.n_ff <= 0 || !known(e.up_type, e.n_embd, e.n_ff, e.up_bytes) ||
      !known(e.down_type, e.n_ff, e.n_embd, e.down_bytes) ||
      (gated && !known(e.gate_type, e.n_embd, e.n_ff, e.gate_bytes)))
    return;
  const int experts =
      (int)std::clamp<size_t>((size_t{256} << 20) / std::max<size_t>(1, e.bytes()), 4, 64);
  const size_t floats = (size_t)(e.n_embd * 3 + e.n_ff * 4) * sizeof(float);
  ggml_init_params params{};
  params.mem_size =
      (size_t)experts * (e.bytes() + 2 * floats + 32 * ggml_tensor_overhead() + 32 * 64) +
      2 * ggml_graph_overhead() + (size_t{1} << 20);
  ggml_context *ctx = ggml_init(params);
  if (!ctx) return;
  ggml_cpu_init();
  ggml_tensor *x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, e.n_embd);
  std::fill_n((float *)x->data, e.n_embd, 0.01f);
  const auto weights = [&](int type, int64_t cols, int64_t rows) {
    ggml_tensor *t = ggml_new_tensor_3d(ctx, (ggml_type)type, cols, rows, experts);
    std::memset(t->data, 0, ggml_nbytes(t));
    return t;
  };
  ggml_tensor *up = weights(e.up_type, e.n_embd, e.n_ff),
              *down = weights(e.down_type, e.n_ff, e.n_embd);
  ggml_tensor *gate = gated ? weights(e.gate_type, e.n_embd, e.n_ff) : nullptr;
  const auto one = [&](ggml_tensor *t, int i) {
    return ggml_view_2d(ctx, t, t->ne[0], t->ne[1], t->nb[1], (size_t)i * t->nb[2]);
  };
  ggml_cgraph *graph = ggml_new_graph(ctx), *groups = ggml_new_graph(ctx);
  for (int i = 0; i < experts; ++i) {
    ggml_tensor *h = ggml_mul_mat(ctx, one(up, i), x);
    if (gated) h = ggml_mul(ctx, h, ggml_silu(ctx, ggml_mul_mat(ctx, one(gate, i), x)));
    ggml_build_forward_expand(graph, ggml_mul_mat(ctx, one(down, i), h));
  }
  const int grouped =
      ggml_needs_scale((ggml_type)e.up_type) || ggml_needs_scale((ggml_type)e.down_type)
          ? 0
          : experts / kCpuGroup * kCpuGroup;
  ggml_tensor *x3 = ggml_reshape_3d(ctx, x, e.n_embd, 1, 1);
  for (int i = 0; i < grouped; i += kCpuGroup) {
    ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kCpuGroup, 1);
    for (int k = 0; k < kCpuGroup; ++k) ((int32_t *)ids->data)[k] = i + k;
    ggml_tensor *h = ggml_mul_mat_id(ctx, up, x3, ids);
    if (gated) h = ggml_mul(ctx, h, ggml_silu(ctx, ggml_mul_mat_id(ctx, gate, x3, ids)));
    ggml_build_forward_expand(groups, ggml_mul_mat_id(ctx, down, h, ids));
  }
  std::set<int> counts{std::max(1, facts.physical_cores / 2), std::max(1, facts.physical_cores - 1),
                       hardware::automatic_cpu_thread_count((unsigned)facts.logical_cpus)};
  const auto best_ms = [](ggml_cgraph *g, int threads, int count) {
    ggml_cplan plan = ggml_graph_plan(g, threads, nullptr);
    std::unique_ptr<uint8_t[]> work(new uint8_t[plan.work_size + 64]);
    plan.work_data = work.get();
    double best = 0.0;
    for (int run = 0; run < 3; ++run) {
      const auto start = Clock::now();
      if (ggml_graph_compute(g, &plan) != GGML_STATUS_SUCCESS) break;
      const double ms = ms_since(start) / count;
      if (best == 0.0 || ms < best) best = ms;
    }
    return best;
  };
  for (int threads : counts) {
    const double best = best_ms(graph, threads, experts);
    if (const double group = grouped > 0 ? best_ms(groups, threads, grouped) : 0.0;
        group > 0.0 && (facts.cpu_group_ms == 0.0 || group < facts.cpu_group_ms))
      facts.cpu_group_ms = group;
    if (best > 0.0 && (facts.cpu_expert_ms == 0.0 || best < facts.cpu_expert_ms)) {
      facts.cpu_expert_ms = best;
      facts.cpu_threads = threads;
    }
  }
  ggml_free(ctx);
}

}  // namespace

HardwareFacts measure_hardware(const std::vector<int> &devices, const ExpertShape &expert) {
  const auto start = Clock::now();
  HardwareFacts facts;
  facts.logical_cpus = (int)hardware::available_logical_cpu_count();
  facts.physical_cores = physical_core_count(facts.logical_cpus);
  const std::string meminfo = host_meminfo_text();
  if (const size_t at = meminfo.find("MemAvailable:"); at != std::string::npos)
    facts.ram_available = (size_t)std::strtoull(meminfo.c_str() + at + 13, nullptr, 10) * 1024;
  int caller_device = -1;
  cudaGetDevice(&caller_device);
  for (int device : devices) {
    GpuCopyRate g;
    g.device = device;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
      g.name = prop.name;
      g.compute_major = prop.major;
    }
    if (cudaSetDevice(device) == cudaSuccess) cudaMemGetInfo(&g.free_vram, &g.total_vram);
    facts.gpus.push_back(g);
  }
  if (caller_device >= 0) cudaSetDevice(caller_device);
  measure_copies(facts, expert.bytes());
  measure_cpu_expert(facts, expert);
  facts.probe_ms = ms_since(start);
  return facts;
}

const HardwareFacts &measured_hardware(const ExpertShape &expert) {
  static const HardwareFacts facts = [&] {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) count = 0;
    std::vector<int> devices;
    for (int d = 0; d < count; ++d) devices.push_back(d);
    return measure_hardware(devices, expert);
  }();
  return facts;
}

ExpertShape usual_expert(const GGUFFile &file) {
  const int n_experts = file.get_config_int("expert_count");
  std::map<size_t, std::pair<int, ExpertShape>> sizes;  // bytes -> layers of that size
  if (n_experts <= 0) return {};
  for (const auto &[name, down] : file.tensors) {
    const size_t mark = name.find(".ffn_down_exps.weight");
    if (mark == std::string::npos || down.shape.size() < 3) continue;
    const std::string layer = name.substr(0, mark);
    const auto up = file.tensors.find(layer + ".ffn_up_exps.weight"),
               gate = file.tensors.find(layer + ".ffn_gate_exps.weight");
    if (up == file.tensors.end() || up->second.shape.size() < 3) continue;
    ExpertShape e;
    e.n_embd = (int)up->second.shape[0];
    e.n_ff = (int)up->second.shape[1];
    e.up_type = (int)up->second.type;
    e.up_bytes = up->second.size_bytes / (size_t)n_experts;
    e.down_type = (int)down.type;
    e.down_bytes = down.size_bytes / (size_t)n_experts;
    if (gate != file.tensors.end()) {
      e.gate_type = (int)gate->second.type;
      e.gate_bytes = gate->second.size_bytes / (size_t)n_experts;
    }
    auto &entry = sizes[e.bytes()];
    ++entry.first;
    entry.second = e;
  }
  const auto best = std::max_element(sizes.begin(), sizes.end(), [](const auto &a, const auto &b) {
    return a.second.first < b.second.first;
  });
  return best == sizes.end() ? ExpertShape{} : best->second.second;
}

}  // namespace zeromoe
