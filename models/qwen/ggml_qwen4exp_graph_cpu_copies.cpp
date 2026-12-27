// Faster RAM copies of the experts that the CPU computes during decode
// (memory/cpu_expert_copies.hpp).
#include "ggml_qwen4exp_graph_internal.hpp"

#ifdef ZEROMOE_USE_GGML_CUDA

#include "cpu_expert_copies.hpp"

#include <algorithm>
#include <numeric>
#include <thread>

namespace {
// RAM that stays free in the engine's budget for prompt batches and new graphs.
constexpr size_t kLeaveFree = 6ull << 30;

std::shared_ptr<zeromoe::CpuExpertCopies> create_pool(StreamingEngine &engine) {
  const auto &c = engine.model_file.architecture_config;
  std::vector<zeromoe::CpuExpertCopies::Layer> layers(static_cast<size_t>(c.n_layers));
  size_t experts = 0;
  for (int l = 0; l < c.n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const auto gate = engine.model_file.tensors.find(p + "ffn_gate_exps.weight"),
               up = engine.model_file.tensors.find(p + "ffn_up_exps.weight");
    if (gate == engine.model_file.tensors.end() || up == engine.model_file.tensors.end()) continue;
    const auto type = static_cast<ggml_type>(gate->second.type);
    const auto &shape = gate->second.shape;
    if (gate->second.type != up->second.type || shape != up->second.shape || shape.size() != 3 ||
        shape[0] % 256 != 0 || !zeromoe::iq2planes::supported(type))
      continue;
    const auto *arena = engine.graph_ram_arena(l);
    if (!arena || !arena->projection_compact || arena->n_experts != c.n_experts ||
        !engine.graph_ram_layer_ready(l))
      continue;
    layers[static_cast<size_t>(l)] = {type,
                                      arena->base + arena->gate_offset,
                                      arena->base + arena->up_offset,
                                      arena->gate_stride,
                                      arena->up_stride,
                                      static_cast<int64_t>(shape[0] * shape[1])};
    experts += static_cast<size_t>(c.n_experts);
  }
  if (experts == 0) return nullptr;
  return std::make_shared<zeromoe::CpuExpertCopies>(
      std::move(layers), c.n_experts,
      zeromoe::CpuExpertCopies::Budget{
          [](size_t b) { return MemoryGuard::try_reserve_host_bytes(b, kLeaveFree); },
          [](size_t b) { MemoryGuard::release_host_bytes(b); },
          [experts](const auto &pool) {
            LOG_INFO("[CPU-EXPERTS] %zu of %zu experts have a faster copy (%.1f GB)\n",
                     pool.count(), experts, static_cast<double>(pool.bytes()) / 1.0e9);
          }});
}
}  // namespace

void qwen4exp_start_cpu_expert_copies(StreamingEngine &engine) {
  const long gib = zeromoe::graphsettings::active_settings().tun.cpu_expert_copies_gib.value;
  const auto &c = engine.model_file.architecture_config;
  const size_t experts = static_cast<size_t>(c.n_experts),
               all = static_cast<size_t>(c.n_layers) * experts;
  const size_t vram = static_cast<size_t>(std::max(0, engine.qwen4exp_option_b_global_top_k));
  if (gib == 0 || vram >= all || engine.cpu_expert_copies ||
      !(engine.cpu_expert_copies = create_pool(engine)))
    return;
  const auto &pool = engine.cpu_expert_copies;
  // The most used experts first, but those that will be in VRAM last: of these, the least used are
  // the first to be swapped out.
  std::vector<uint64_t> uses(all, 0);
  for (const auto &e : StreamingEngine::load_usage(engine.qwen4exp_graph_pin_file).first)
    if (e.layer >= 0 && e.layer < c.n_layers && e.expert >= 0 && e.expert < c.n_experts)
      uses[static_cast<size_t>(e.layer) * experts + static_cast<size_t>(e.expert)] += e.count;
  std::vector<size_t> ranked(all);
  std::iota(ranked.begin(), ranked.end(), size_t{0});
  std::stable_sort(ranked.begin(), ranked.end(),
                   [&](size_t a, size_t b) { return uses[a] > uses[b]; });
  const auto in_vram = ranked.begin() + static_cast<long>(vram);
  std::reverse(ranked.begin(), in_vram);
  std::rotate(ranked.begin(), in_vram, ranked.end());
  std::vector<std::pair<int, int>> order;
  for (size_t i : ranked)
    if (pool->layer(static_cast<int>(i / experts)))
      order.emplace_back(static_cast<int>(i / experts), static_cast<int>(i % experts));
  pool->fill(std::move(order), gib < 0 ? SIZE_MAX : static_cast<size_t>(gib) << 30,
             std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / 2 - 1));
}

namespace qwen4exp_graph {
const zeromoe::iq2planes::Block *const *cpu_expert_copies(FullGraph &g, int layer) {
  return g.decode_mode && g.engine->cpu_expert_copies ? g.engine->cpu_expert_copies->layer(layer)
                                                      : nullptr;
}
}  // namespace qwen4exp_graph

#endif  // ZEROMOE_USE_GGML_CUDA
