#include "cpu_expert_executor.hpp"

#include "dense_dispatch.hpp"
#include "expert_activation.hpp"
#include "kernels_cpu.hpp"
#include "logger.hpp"
#include "perf_timer.hpp"
#include "tensor_trace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <stdexcept>
#include <string>

// The stage profile storage and the zeromoe_cpu_stage_* hooks it backs live in
// core/cpu_stage_profile.cpp, so the CPU kernel backend can link without this file
// (which pulls in the engine and CUDA headers).
static double process_cpu_ms_now() {
  struct timespec ts;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

void expert_ffn_cpu(const float *input, float *output,
                    const uint8_t *gate_data, const GGUFTensor &gate_meta,
                    const uint8_t *up_data, const GGUFTensor &up_meta,
                    const uint8_t *down_data, const GGUFTensor &down_meta,
                    float *gate_buf, float *up_buf, int S, int D,
                    int moe_inter, float swiglu_clamp, int layer_idx,
                    int expert_id) {
  PERF_START(cexp);
  // A format without a kernel would leave zeros here and the answer would be silently wrong.
  const auto matmul = [&](const GGUFTensor &meta, const uint8_t *w, const float *x, float *y,
                          int in, int out) {
    if (!cpu_quant_matmul(meta.type, w, x, y, S, in, out))
      throw std::runtime_error(
          "no CPU kernel for expert format " + std::to_string((unsigned)meta.type) + " (layer " +
          std::to_string(layer_idx) + ", expert " + std::to_string(expert_id) + ")");
  };
  matmul(gate_meta, gate_data, input, gate_buf, D, moe_inter);
  matmul(up_meta, up_data, input, up_buf, D, moe_inter);

  float pre_min = 0.0f;
  float pre_max = 0.0f;
  const bool trace_silu = trace_gate("SILU-TRACE");
  if (trace_silu) {
    pre_min = pre_max = gate_buf[0];
    for (int i = 1; i < S * moe_inter; ++i) {
      pre_min = std::min(pre_min, gate_buf[i]);
      pre_max = std::max(pre_max, gate_buf[i]);
    }
  }
  if (swiglu_clamp_fused()) {
    swiglu_clamp_fused_inplace(gate_buf, up_buf, S * moe_inter,
                               swiglu_clamp);
  } else {
    silu_inplace(gate_buf, S * moe_inter);
    if (trace_silu) {
      int n_zero = 0;
      for (int i = 0; i < S * moe_inter; ++i)
        n_zero += gate_buf[i] == 0.0f;
      LOG_STREAM_VERBOSE() << "[SILU-TRACE l=" << layer_idx
                           << " e=" << expert_id << "] pre-SiLU gate range=["
                           << pre_min << ", " << pre_max
                           << "] post-SiLU zeros=" << n_zero << "/"
                           << (S * moe_inter) << "\n";
    }
    elem_mul(gate_buf, gate_buf, up_buf, S * moe_inter);
    swiglu_clamp_inplace(gate_buf, S * moe_inter, swiglu_clamp);
  }
  if (trace_gate("SWIGLU-TRACE")) {
    int n_zero = 0;
    for (int i = 0; i < S * moe_inter; ++i)
      n_zero += gate_buf[i] == 0.0f;
    LOG_STREAM_VERBOSE() << "[SWIGLU-TRACE l=" << layer_idx
                         << " e=" << expert_id
                         << "] post-mul+clamp product zeros=" << n_zero << "/"
                         << (S * moe_inter) << "\n";
  }
  matmul(down_meta, down_data, gate_buf, output, moe_inter, D);
  PERF_END(cexp, t_cpu_expert);
  perf().n_expert_cpu_calls.fetch_add(1, std::memory_order_relaxed);
}

bool expert_ffn_cpu_grouped_ddr(
    const float *input, float *output,
    const std::vector<MoEExpertBlock *> &experts, const float *weights,
    int D, int moe_inter, float swiglu_clamp, int layer_idx) {
  const int n = static_cast<int>(experts.size());
  if (!input || !output || !weights || n < 1 || D <= 0 || moe_inter <= 0)
    return false;
  const auto t0 = std::chrono::steady_clock::now();
  auto &stage_profile = cpu_expert_stage_profile();
  const bool profiled = stage_profile.enabled;
  auto stage_now = [] { return std::chrono::steady_clock::now(); };
  const auto stage_t0 = t0;
  const double stage_cpu0 = profiled ? process_cpu_ms_now() : 0.0;
  std::vector<const uint8_t *> gate_weights((size_t)n), up_weights((size_t)n),
      down_weights((size_t)n);
  std::vector<float *> gate((size_t)n), up((size_t)n), down((size_t)n);
  std::vector<const float *> down_inputs((size_t)n);
  std::vector<float> gate_storage((size_t)n * moe_inter),
      up_storage((size_t)n * moe_inter), down_storage((size_t)n * D),
      result((size_t)D, 0.0f);
  const GGUFType gate_type = experts[0]->gate_proj.meta.type;
  const GGUFType up_type = experts[0]->up_proj.meta.type;
  const GGUFType down_type = experts[0]->down_proj.meta.type;
  for (int i = 0; i < n; ++i) {
    MoEExpertBlock *block = experts[(size_t)i];
    if (!block || block->vram_shadow || !block->gate_proj.host_ptr ||
        !block->up_proj.host_ptr || !block->down_proj.host_ptr ||
        block->gate_proj.meta.type != gate_type ||
        block->up_proj.meta.type != up_type ||
        block->down_proj.meta.type != down_type)
      return false;
    gate_weights[(size_t)i] = block->gate_proj.host_ptr;
    up_weights[(size_t)i] = block->up_proj.host_ptr;
    down_weights[(size_t)i] = block->down_proj.host_ptr;
    gate[(size_t)i] = gate_storage.data() + (size_t)i * moe_inter;
    up[(size_t)i] = up_storage.data() + (size_t)i * moe_inter;
    down[(size_t)i] = down_storage.data() + (size_t)i * D;
  }
  auto stage_t1 = profiled ? stage_now() : std::chrono::steady_clock::time_point{};
  const auto grouped_projection = [&](float *const *dst,
                                      const uint8_t *const *w,
                                      GGUFType type) {
    switch (type) {
    case GGUFType::IQ1_M:
      return matmul_iq1_m_ggml_q8k_grouped(dst, input, w, n, 1, D,
                                           moe_inter);
    case GGUFType::IQ2_XXS:
      return matmul_iq2_xxs_ggml_q8k_grouped(dst, input, w, n, 1, D,
                                              moe_inter);
    case GGUFType::IQ2_XS:
      return matmul_iq2_xs_ggml_q8k_grouped(dst, input, w, n, 1, D,
                                             moe_inter);
    case GGUFType::IQ3_XXS:
      return matmul_iq3_xxs_ggml_q8k_grouped(dst, input, w, n, 1, D,
                                              moe_inter);
    case GGUFType::IQ2_S:
      return matmul_iq2_s_ggml_q8k_grouped(dst, input, w, n, 1, D,
                                            moe_inter);
    case GGUFType::IQ1_S:
      return matmul_iq1_s_ggml_q8k_grouped(dst, input, w, n, 1, D,
                                            moe_inter);
    default: {
      const std::vector<const float *> same_input((size_t)n, input);
      return ggml_matmul_grouped((uint32_t)type, dst, same_input.data(), w, n, D, moe_inter);
    }
    }
  };
  // One down projection (this expert's own activation row) through the same multi-threaded ggml dots; false = type not covered.
  const auto grouped_down_one = [&](GGUFType type, const uint8_t *w, const float *x, float *dst) {
    const uint8_t *const ws[1] = {w};
    float *const ys[1] = {dst};
    switch (type) {
    case GGUFType::IQ2_XXS: return matmul_iq2_xxs_ggml_q8k_grouped(ys, x, ws, 1, 1, moe_inter, D);
    case GGUFType::IQ2_XS:  return matmul_iq2_xs_ggml_q8k_grouped(ys, x, ws, 1, 1, moe_inter, D);
    case GGUFType::IQ3_XXS: return matmul_iq3_xxs_ggml_q8k_grouped(ys, x, ws, 1, 1, moe_inter, D);
    case GGUFType::IQ2_S:   return matmul_iq2_s_ggml_q8k_grouped(ys, x, ws, 1, 1, moe_inter, D);
    default:
      return ggml_matmul_grouped((uint32_t)type, ys, &x, ws, 1, moe_inter, D);
    }
  };
  const bool iq1m_gate_up_pair = gate_type == GGUFType::IQ1_M &&
      up_type == GGUFType::IQ1_M &&
      matmul_iq1_m_ggml_q8k_grouped_pair(
          gate.data(), up.data(), input, gate_weights.data(),
          up_weights.data(), n, 1, D, moe_inter);
  auto stage_t_gate = std::chrono::steady_clock::time_point{};
  bool gate_up_ok = true;
  if (!iq1m_gate_up_pair) {
    gate_up_ok = grouped_projection(gate.data(), gate_weights.data(), gate_type);
    stage_t_gate = profiled ? stage_now() : std::chrono::steady_clock::time_point{};
    gate_up_ok = gate_up_ok && grouped_projection(up.data(), up_weights.data(), up_type);
  }
  if (!gate_up_ok) return false;
  auto stage_t2 = profiled ? stage_now() : std::chrono::steady_clock::time_point{};
  for (int i = 0; i < n; ++i) {
    if (swiglu_clamp_fused()) {
      swiglu_clamp_fused_inplace(gate[(size_t)i], up[(size_t)i],
                                 moe_inter, swiglu_clamp);
    } else {
      silu_inplace(gate[(size_t)i], moe_inter);
      elem_mul(gate[(size_t)i], gate[(size_t)i], up[(size_t)i], moe_inter);
      swiglu_clamp_inplace(gate[(size_t)i], moe_inter, swiglu_clamp);
    }
    down_inputs[(size_t)i] = gate[(size_t)i];
  }
  auto stage_t3 = profiled ? stage_now() : std::chrono::steady_clock::time_point{};
  bool grouped_down = false;
  if (down_type == GGUFType::IQ1_M)
    grouped_down = matmul_iq1_m_ggml_q8k_grouped_inputs(
        down.data(), down_inputs.data(), down_weights.data(), n, 1,
        moe_inter, D);
  if (!grouped_down) {
    for (int i = 0; i < n; ++i) {
      if (grouped_down_one(down_type, down_weights[(size_t)i],
                           down_inputs[(size_t)i], down[(size_t)i]))
        continue;
      if (!cpu_quant_matmul(down_type, down_weights[(size_t)i],
                            down_inputs[(size_t)i], down[(size_t)i],
                            1, moe_inter, D))
        return false;
    }
  }
  auto stage_t4 = profiled ? stage_now() : std::chrono::steady_clock::time_point{};
  for (int i = 0; i < n; ++i) {
    const float weight = weights[(size_t)i];
    const float *expert_out = down[(size_t)i];
    for (int d = 0; d < D; ++d)
      result[(size_t)d] += weight * expert_out[d];
  }
  for (int d = 0; d < D; ++d) output[d] += result[(size_t)d];
  if (profiled) {
    const auto stage_t5 = stage_now();
    const auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    stage_profile.alloc_ms = ms(stage_t0, stage_t1);
    stage_profile.gate_ms = ms(stage_t1, stage_t_gate);
    stage_profile.up_ms = ms(stage_t_gate, stage_t2);
    stage_profile.act_ms = ms(stage_t2, stage_t3);
    stage_profile.down_ms = ms(stage_t3, stage_t4);
    stage_profile.final_ms = ms(stage_t4, stage_t5);
    stage_profile.total_ms = ms(stage_t0, stage_t5);
    stage_profile.process_cpu_ms = process_cpu_ms_now() - stage_cpu0;
    stage_profile.experts = n;
  }
  perf().t_cpu_expert.fetch_add(
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
      std::memory_order_relaxed);
  perf().n_expert_cpu_calls.fetch_add((uint64_t)n,
                                      std::memory_order_relaxed);
  (void)layer_idx;
  return true;
}
