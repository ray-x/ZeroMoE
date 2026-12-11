#include "cold_ffn_fused.hpp"

#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#define COLD_PAUSE() _mm_pause()
#else
#define COLD_PAUSE() ((void)0)
#endif

extern "C" void ggml_vec_swiglu_f32(const int n, float *y, const float *x, const float *g);

namespace qwen4exp_cold {

namespace {
constexpr int kMaxSlots = 64;       // topk * S upper bound handled on the stack
constexpr int kMaxExperts = 64;     // distinct cold experts per call
constexpr int kMaxRows1 = 256; // largest supported activation quant block (Q8_K)
constexpr int kSubRows = 16;        // phase-1 rows per unit (independent of the activation quant block)
constexpr int kRows2 = 64;          // down rows per phase-2 unit; larger blocks cut task overhead for 1-3 cold experts
constexpr int kMaxThreads = 64;

int dot_rows(ggml_type type) {
  // The local Q2_0 VNNI patch supports four outputs per call. Upstream and
  // other quantized dot kernels use their one-row contract.
  return type == GGML_TYPE_Q2_0 && ggml_cpu_has_avx512_vnni() ? 4 : 1;
}
}  // namespace

struct Context {
  int D = 0, FF = 0, topk = 0, S = 0;
  ggml_type gu_atype = GGML_TYPE_Q8_0;
  ggml_type down_atype = GGML_TYPE_Q8_0;
  int rows1 = 32;
  int gate_rows = 1, up_rows = 1, down_rows = 1;
  size_t xq_row = 0, aq_row = 0;
  int threads = 1;           // thread-private buffers exist for this many threads
  int layer = -1;
  bool timing_enabled = false;
  std::chrono::steady_clock::time_point timing_start{};
  uint64_t timing_calls = 0;
  uint64_t timing_total_ns = 0;
  uint64_t timing_max_ns = 0;
  uint64_t timing_cold_slots = 0;
  uint64_t timing_cold_experts = 0;
  int timing_max_nth = 0;
  ggml_vec_dot_t gate_dot = nullptr, up_dot = nullptr, down_dot = nullptr;
  ggml_from_float_t quant_gu = nullptr, quant_down = nullptr;
  std::vector<uint8_t> xq;   // [thread][S][xq_row] private copies of the quantized layer input
  std::vector<uint8_t> aq;   // [slot][aq_row] quantized activation per routed slot (shared between phases)
  std::vector<float> act;    // [slot][FF] SwiGLU output before quantization (phase 1 -> quantize step)
  alignas(64) std::atomic<int> arrived{0};
  alignas(64) std::atomic<int> generation{0};

  void record_timing(int nth, int n_experts, int n_cold_slots) {
    const auto elapsed = std::chrono::steady_clock::now() - timing_start;
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    ++timing_calls;
    timing_total_ns += ns;
    timing_max_ns = std::max(timing_max_ns, ns);
    timing_cold_slots += static_cast<uint64_t>(n_cold_slots);
    timing_cold_experts += static_cast<uint64_t>(n_experts);
    timing_max_nth = std::max(timing_max_nth, nth);
  }

  ~Context() {
    if (!timing_enabled || timing_calls == 0) return;
    const double divisor = static_cast<double>(timing_calls);
    std::fprintf(stderr,
                 "[COLD-FFN-LAYER-TIME] layer=%d calls=%llu threads=%d "
                 "mean_wall_us=%.1f max_wall_us=%.1f mean_cold_slots=%.2f "
                 "mean_cold_experts=%.2f\n",
                 layer, static_cast<unsigned long long>(timing_calls),
                 timing_max_nth,
                 static_cast<double>(timing_total_ns) / divisor / 1000.0,
                 static_cast<double>(timing_max_ns) / 1000.0,
                 static_cast<double>(timing_cold_slots) / divisor,
                 static_cast<double>(timing_cold_experts) / divisor);
  }

  void barrier(int nth) {
    const int gen = generation.load(std::memory_order_acquire);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
      arrived.store(0, std::memory_order_relaxed);
      generation.fetch_add(1, std::memory_order_release);
    } else {
      while (generation.load(std::memory_order_acquire) == gen) COLD_PAUSE();
    }
  }
};

bool supported(const ggml_tensor *gate, const ggml_tensor *up,
               const ggml_tensor *down, int topk, int n_tokens) {
  if (!gate || !up || !down || topk <= 0 || n_tokens <= 0 ||
      topk * n_tokens > kMaxSlots)
    return false;

  const int64_t D = gate->ne[0];
  const int64_t FF = gate->ne[1];
  if (up->ne[0] != D || up->ne[1] != FF || down->ne[0] != FF ||
      down->ne[1] != D || gate->ne[2] != up->ne[2] ||
      gate->ne[2] != down->ne[2])
    return false;
  if (D % kRows2 != 0)
    return false;

  const auto *gate_traits = ggml_get_type_traits_cpu(gate->type);
  const auto *up_traits = ggml_get_type_traits_cpu(up->type);
  const auto *down_traits = ggml_get_type_traits_cpu(down->type);
  if (!gate_traits || !up_traits || !down_traits ||
      !gate_traits->vec_dot || !up_traits->vec_dot ||
      !down_traits->vec_dot)
    return false;

  // Gate/up both consume x, so they must share its quantization. Down consumes
  // the SwiGLU output and may use a different activation type; Qwen Q2_0
  // models use IQ2_S/Q8_K for gate/up and Q2_0/Q8_0 for down.
  const ggml_type gu_atype = gate_traits->vec_dot_type;
  const ggml_type down_atype = down_traits->vec_dot_type;
  if (up_traits->vec_dot_type != gu_atype)
    return false;
  const auto *gu_activation_traits = ggml_get_type_traits_cpu(gu_atype);
  const auto *down_activation_traits = ggml_get_type_traits_cpu(down_atype);
  if (!gu_activation_traits || !gu_activation_traits->from_float ||
      !down_activation_traits || !down_activation_traits->from_float)
    return false;

  const int gu_activation_block = ggml_blck_size(gu_atype);
  const int down_activation_block = ggml_blck_size(down_atype);
  if (gu_activation_block <= 0 || down_activation_block <= 0 ||
      D % gu_activation_block != 0 || FF % down_activation_block != 0 ||
      D % ggml_blck_size(gate->type) != 0 ||
      D % ggml_blck_size(up->type) != 0 ||
      FF % ggml_blck_size(down->type) != 0)
    return false;

  // Gate/up output rows are chunked by the down-input quantizer's block size.
  // The GGML types in this path use 1- or 4-row dot kernels, which divide 32.
  const int rows1 = std::max(32, down_activation_block);
  const int gate_rows = dot_rows(gate->type);
  const int up_rows = dot_rows(up->type);
  const int down_rows = dot_rows(down->type);
  return rows1 <= kMaxRows1 && FF % rows1 == 0 &&
         rows1 % down_activation_block == 0 &&
         FF % kSubRows == 0 && kSubRows % gate_rows == 0 && kSubRows % up_rows == 0 &&
         kRows2 % down_rows == 0;
}

namespace {

void run(ggml_tensor *dst, int ith, int nth, void *userdata) {
  auto &c = *static_cast<Context *>(userdata);
  const ggml_tensor *x = dst->src[0], *ids = dst->src[1], *w = dst->src[2], *remap = dst->src[3],
                    *mask = dst->src[4], *gate = dst->src[5], *up = dst->src[6], *down = dst->src[7];
  const int D = c.D, FF = c.FF, topk = c.topk, S = c.S, nslots = topk * S;
  nth = std::min(nth, c.threads);
  if (ith >= nth) return;  // cannot happen (ggml passes the real count) but keep the barrier arithmetic honest
  if (c.timing_enabled && ith == 0)
    c.timing_start = std::chrono::steady_clock::now();
  if (c.timing_enabled) c.barrier(nth);

  // Cold slots and the distinct cold experts, built identically by every thread (a few dozen ints).
  int slot_expert[kMaxSlots];
  float slot_w[kMaxSlots];
  int experts[kMaxExperts], n_exp = 0;
  int cold_slots = 0;
  int exp_slots[kMaxExperts][kMaxSlots], exp_count[kMaxExperts];
  const int32_t *remap_d = static_cast<const int32_t *>(remap->data);
  const float *mask_d = static_cast<const float *>(mask->data);
  for (int t = 0; t < S; ++t)
    for (int k = 0; k < topk; ++k) {
      const int j = t * topk + k;  // slot index in the output (dst row k of token t)
      const int32_t id = *reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) +
                                                            k * ids->nb[0] + t * ids->nb[1]);
      const int32_t e = id >= 0 ? remap_d[id] : -1;
      slot_expert[j] = e;
      if (e < 0) continue;
    ++cold_slots;
      const float wk = *reinterpret_cast<const float *>(static_cast<const char *>(w->data) +
                                                       k * w->nb[1] + t * w->nb[2]);
      slot_w[j] = wk * mask_d[id];
      int u = 0;
      while (u < n_exp && experts[u] != e) ++u;
      if (u == n_exp) {
        if (n_exp == kMaxExperts) return;  // unreachable: topk * S <= kMaxSlots
        experts[n_exp] = e;
        exp_count[n_exp++] = 0;
      }
      exp_slots[u][exp_count[u]++] = j;
    }

  // Zero the slots that have no cold expert (round-robin over threads).
  for (int j = ith; j < nslots; j += nth)
    if (slot_expert[j] < 0) {
      const int t = j / topk, k = j % topk;
      std::memset(static_cast<char *>(dst->data) + k * dst->nb[1] + t * dst->nb[2], 0, D * sizeof(float));
    }

  if (n_exp > 0) {
    // Private quantized copy of x for the tokens that have a cold slot.
    uint8_t *xq = c.xq.data() + static_cast<size_t>(ith) * S * c.xq_row;
    bool token_cold[kMaxSlots] = {};
    for (int j = 0; j < nslots; ++j)
      if (slot_expert[j] >= 0) token_cold[j / topk] = true;
    for (int t = 0; t < S; ++t)
      if (token_cold[t])
        c.quant_gu(reinterpret_cast<const float *>(static_cast<const char *>(x->data) + t * x->nb[2]),
                   xq + static_cast<size_t>(t) * c.xq_row, D);

    // ---- phase 1: gate/up -> SwiGLU, in kSubRows-row units ----
    // The down activation quantizer (Q8_K) works on 256-value blocks, so quantizing inside phase 1
    // would give FF/256 = 2 units per expert and idle most threads; quantize after a barrier instead.
    const int chunks1 = FF / kSubRows;
    for (int u = ith; u < n_exp * chunks1; u += nth) {
      const int ei = u / chunks1, r0 = (u % chunks1) * kSubRows;
      const char *gbase = static_cast<const char *>(gate->data) + experts[ei] * gate->nb[2] + r0 * gate->nb[1];
      const char *ubase = static_cast<const char *>(up->data) + experts[ei] * up->nb[2] + r0 * up->nb[1];
      for (int n = 0; n < exp_count[ei]; ++n) {
        const int j = exp_slots[ei][n], t = j / topk;
        const uint8_t *xt = xq + static_cast<size_t>(t) * c.xq_row;
        float g[kSubRows], uu[kSubRows];
        for (int i = 0; i < kSubRows; i += c.gate_rows)
          c.gate_dot(D, &g[i], sizeof(float), gbase + i * gate->nb[1], gate->nb[1], xt, 0, c.gate_rows);
        for (int i = 0; i < kSubRows; i += c.up_rows)
          c.up_dot(D, &uu[i], sizeof(float), ubase + i * up->nb[1], up->nb[1], xt, 0, c.up_rows);
        ggml_vec_swiglu_f32(kSubRows, c.act.data() + static_cast<size_t>(j) * FF + r0, g, uu);
      }
    }
    c.barrier(nth);
    // Quantize each cold slot's activation in rows1-value blocks (same blocks as before).
    const int qblocks = FF / c.rows1;
    for (int u = ith; u < nslots * qblocks; u += nth) {
      const int j = u / qblocks, b = u % qblocks;
      if (slot_expert[j] < 0) continue;
      c.quant_down(c.act.data() + static_cast<size_t>(j) * FF + b * c.rows1,
                   c.aq.data() + static_cast<size_t>(j) * c.aq_row + b * ggml_type_size(c.down_atype),
                   c.rows1);
    }
  }

  c.barrier(nth);
  if (n_exp == 0) {
    if (c.timing_enabled) {
      c.barrier(nth);
      if (ith == 0) c.record_timing(nth, n_exp, cold_slots);
    }
    return;
  }

  // ---- phase 2: down projection scaled by the routing weight, per (expert, 16 rows) ----
  const int chunks2 = D / kRows2;
  for (int u = ith; u < n_exp * chunks2; u += nth) {
    const int ei = u / chunks2, r0 = (u % chunks2) * kRows2;
    const char *dbase = static_cast<const char *>(down->data) + experts[ei] * down->nb[2] + r0 * down->nb[1];
    for (int n = 0; n < exp_count[ei]; ++n) {
      const int j = exp_slots[ei][n], t = j / topk, k = j % topk;
      const uint8_t *aq = c.aq.data() + static_cast<size_t>(j) * c.aq_row;
      float tmp[kRows2];
      for (int i = 0; i < kRows2; i += c.down_rows)
        c.down_dot(FF, &tmp[i], sizeof(float),
                   dbase + i * down->nb[1], down->nb[1], aq, 0,
                   c.down_rows);
      float *out = reinterpret_cast<float *>(static_cast<char *>(dst->data) + k * dst->nb[1] + t * dst->nb[2]) + r0;
      for (int i = 0; i < kRows2; ++i) out[i] = tmp[i] * slot_w[j];
    }
  }
  if (c.timing_enabled) {
    c.barrier(nth);
    if (ith == 0) c.record_timing(nth, n_exp, cold_slots);
  }
}

}  // namespace

ggml_tensor *build(ggml_context *ctx, std::shared_ptr<Context> &owner, ggml_tensor *x, ggml_tensor *ids,
                   ggml_tensor *w, ggml_tensor *remap, ggml_tensor *mask, ggml_tensor *gate, ggml_tensor *up,
                   ggml_tensor *down, int max_threads, int layer) {
  const int D = int(gate->ne[0]), FF = int(gate->ne[1]);
  const int topk = int(ids->ne[0]), S = int(ids->ne[1]);
  if (!supported(gate, up, down, topk, S) || x->ne[0] != D || x->ne[2] != S) return nullptr;
  auto c = std::make_shared<Context>();
  c->D = D; c->FF = FF; c->topk = topk; c->S = S;
  c->layer = layer;
  const char *timing_env = std::getenv("ZEROMOE_QWEN4EXP_COLD_FUSED_TIMING");
  c->timing_enabled = timing_env && std::strcmp(timing_env, "1") == 0;
  const auto *gate_traits = ggml_get_type_traits_cpu(gate->type);
  const auto *up_traits = ggml_get_type_traits_cpu(up->type);
  const auto *down_traits = ggml_get_type_traits_cpu(down->type);
  c->gu_atype = gate_traits->vec_dot_type;
  c->down_atype = down_traits->vec_dot_type;
  c->rows1 = std::max(32, static_cast<int>(ggml_blck_size(c->down_atype)));
  c->gate_rows = dot_rows(gate->type);
  c->up_rows = dot_rows(up->type);
  c->down_rows = dot_rows(down->type);
  c->gate_dot = gate_traits->vec_dot;
  c->up_dot = up_traits->vec_dot;
  c->down_dot = down_traits->vec_dot;
  c->quant_gu = ggml_get_type_traits_cpu(c->gu_atype)->from_float;
  c->quant_down = ggml_get_type_traits_cpu(c->down_atype)->from_float;
  if (!c->quant_gu || !c->quant_down || c->rows1 > kMaxRows1) return nullptr;
  c->xq_row = ggml_row_size(c->gu_atype, D);
  c->aq_row = ggml_row_size(c->down_atype, FF);
  const int threads = std::clamp(max_threads, 1, kMaxThreads);
  c->threads = threads;
  c->xq.assign(static_cast<size_t>(threads) * S * c->xq_row, 0);
  c->aq.assign(static_cast<size_t>(topk) * S * c->aq_row, 0);
  c->act.assign(static_cast<size_t>(topk) * S * FF, 0.0f);
  owner = c;
  ggml_tensor *args[8] = {x, ids, w, remap, mask, gate, up, down};
  ggml_tensor *out = ggml_custom_4d(ctx, GGML_TYPE_F32, D, topk, S, 1, args, 8, run, GGML_N_TASKS_MAX, c.get());
  return out;
}

}  // namespace qwen4exp_cold
