// core/cpu_stage_profile.cpp -- thread-local CPU-lane stage profile storage and
// the zeromoe_cpu_stage_* hooks the CPU kernel backend reports into. Split out
// of cpu_expert_executor.cpp so kernels_cpu (and the standalone component
// tests) can link the hooks without dragging in the engine/CUDA headers.
#include "cpu_expert_executor.hpp"

CpuExpertStageProfile &cpu_expert_stage_profile() {
  static thread_local CpuExpertStageProfile profile;
  return profile;
}

extern "C" void zeromoe_cpu_stage_add_quant(double ms) {
  auto &p = cpu_expert_stage_profile();
  if (p.enabled) p.quant_ms += ms;
}
extern "C" void zeromoe_cpu_stage_add_parallel(double ms) {
  auto &p = cpu_expert_stage_profile();
  if (p.enabled) p.parallel_ms += ms;
}
extern "C" void zeromoe_cpu_stage_note_threads(int max_threads, int threads) {
  auto &p = cpu_expert_stage_profile();
  if (p.enabled) { p.omp_max_threads = max_threads; p.omp_threads = threads; }
}
