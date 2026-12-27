// EngineRunner phase: measure_setup_facts. Reports the machine and the model side by side and gives
// the measured rates to the engine (docs/design/automatic-setup.md, sections 3 and 4).
#include "engine_runner.hpp"
#include "hardware_facts.hpp"

#include <algorithm>
#include <map>

void EngineRunner::measure_setup_facts() {
  const auto &arch = engine.model_file.architecture_config;
  if (config.cpu_only || gpu.topology.devices.empty() || arch.n_experts <= 0) return;
  std::map<size_t, int> layers_by_size;
  size_t model_bytes = 0;
  int moe_layers = 0;
  for (int layer = 0; layer < (int)engine.layers_experts.size(); ++layer) {
    const size_t bytes = engine.compute_expert_slab_bytes(layer);
    if (bytes == 0) continue;
    ++layers_by_size[bytes];
    model_bytes += bytes * (size_t)arch.n_experts;
    ++moe_layers;
  }
  const zeromoe::ExpertShape shape = zeromoe::usual_expert(engine.model_file);
  hardware_facts = zeromoe::measured_hardware(shape);
  size_t expert_bytes = 0,
         room = hardware_facts
                    .ram_available;  // from the file: some models pack their experts differently
  for (const auto &[name, tensor] : engine.model_file.tensors)
    if (name.find("_exps.") != std::string::npos) expert_bytes += tensor.size_bytes;
  for (const auto &g : hardware_facts.gpus) room += g.free_vram;
  if (expert_bytes > room)
    LOG_WARN(
        "[PLAN] this model does not fit: %.0f GiB of experts, %.0f GiB of free RAM and VRAM. The "
        "rest is read from the disk "
        "for every token, which is very slow; use a smaller file of the model\n",
        (double)expert_bytes / (1 << 30), (double)room / (1 << 30));
  if (moe_layers == 0) return;
  const size_t usual =
      std::max_element(layers_by_size.begin(), layers_by_size.end(),
                       [](const auto &a, const auto &b) { return a.second < b.second; })
          ->first;

  for (const auto &g : hardware_facts.gpus) engine.miss_balance.set_gpu(g.device, g.together_gbps);
  engine.miss_balance.set_cpu(hardware_facts.cpu_expert_ms, shape.bytes());
  for (const auto &g : hardware_facts.gpus)
    LOG_INFO(
        "[PLAN] GPU %d %s: %.1f of %.1f GiB free, copies from RAM %.1f GB/s alone, %.1f GB/s with "
        "all GPUs copying; "
        "one expert %.2f ms\n",
        g.device, g.name.c_str(), (double)g.free_vram / (1 << 30), (double)g.total_vram / (1 << 30),
        g.alone_gbps, g.together_gbps, zeromoe::expert_copy_ms(shape.bytes(), g.together_gbps));
  if (hardware_facts.cpu_expert_ms > 0.0)
    LOG_INFO(
        "[PLAN] CPU: %d cores, %d threads; one expert %.2f ms, in a group of four %.2f ms each, on "
        "%d threads; %.0f GiB RAM available\n",
        hardware_facts.physical_cores, hardware_facts.logical_cpus, hardware_facts.cpu_expert_ms,
        hardware_facts.cpu_group_ms, hardware_facts.cpu_threads,
        (double)hardware_facts.ram_available / (1 << 30));
  else
    LOG_INFO(
        "[PLAN] CPU: %d cores, %d threads; no CPU kernel for this expert format; %.0f GiB RAM "
        "available\n",
        hardware_facts.physical_cores, hardware_facts.logical_cpus,
        (double)hardware_facts.ram_available / (1 << 30));
  LOG_INFO(
      "[PLAN] model: %d layers x %d experts, %.1f GiB; %.1f MB per expert in most layers, %zu "
      "size(s); %d experts used per "
      "token (measured in %.1f s)\n",
      moe_layers, arch.n_experts, (double)model_bytes / (1 << 30), (double)usual / 1.0e6,
      layers_by_size.size(), moe_layers * arch.topk, hardware_facts.probe_ms / 1000.0);
}
