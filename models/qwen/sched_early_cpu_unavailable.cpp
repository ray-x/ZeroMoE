// Null definitions of the patched scheduler's early-CPU hooks for CPU-only builds.
//
// The real definitions live in ggml_qwen4exp_graph_host_node.cpp, which only CUDA targets compile, and the patched
// ggml-backend.cpp references them weakly. ELF linkers resolve a weak undefined reference to null, which the scheduler
// checks for; Mach-O's linker instead reports the weak undefined symbols from libggml-base.a as undefined and refuses
// the link. Returning 0 is the same answer as the null check: the early lane is disabled.
#include <cstdint>

extern "C" int zeromoe_ggml_sched_early_cpu(void *, void *, int64_t *, int64_t *) {
  return 0;
}

extern "C" int zeromoe_ggml_sched_early_cpu_pregate(void *, void *, void *) {
  return 0;
}
