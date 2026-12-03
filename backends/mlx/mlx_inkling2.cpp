#include "mlx_inkling2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <cstring>
#include <limits>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace zeromoe::mlx {
namespace {

constexpr float kUnitEps = 1e-6f;

void debug_check(const char *name, const mx::array &a);
// ModelOpt NVFP4 stores amax / (E4M3 max * E2M1 max).  The oQ checkpoint keeps
// the amax in `global_scale`, so the runtime applies amax / 2688 after the
// quantized matmul.
constexpr float kNvfp4Denominator = 448.0f * 6.0f;

float scalar_f32(const mx::array &a) {
  mx::eval(a);
  mx::synchronize();
  return a.item<float>();
}

mx::array scalar(float value, mx::Dtype dtype = mx::float32) {
  return mx::array(value, dtype);
}

mx::array unit_rms(const mx::array &x) {
  return mx::fast::rms_norm(x, std::nullopt, kUnitEps);
}

void debug_check(const char *name, const mx::array &a) {
  if (std::getenv("ZEROMOE_MLX_DEBUG") == nullptr)
    return;
  mx::array f = mx::astype(a, mx::float32);
  mx::eval(f);
  mx::synchronize();
  const float *p = f.data<float>();
  float lo = std::numeric_limits<float>::infinity();
  float hi = -std::numeric_limits<float>::infinity();
  size_t nan_count = 0;
  size_t inf_count = 0;
  for (size_t i = 0; i < f.size(); ++i) {
    const float v = p[i];
    if (std::isnan(v))
      ++nan_count;
    else if (std::isinf(v))
      ++inf_count;
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  std::fprintf(stderr,
               "[MLX-DBG] %s shape=%d dtype=%d min=%g max=%g nan=%zu inf=%zu\n",
               name, (int)a.ndim(), (int)a.dtype().val(), lo, hi, nan_count,
               inf_count);
}

mx::array transpose_last2(const mx::array &x) {
  std::vector<int> axes;
  for (int i = 0; i < static_cast<int>(x.ndim()); ++i)
    axes.push_back(i);
  std::swap(axes[axes.size() - 1], axes[axes.size() - 2]);
  return mx::transpose(x, axes);
}

// Weighted mixture over completed attention-residual blocks plus the current
// partial block.  `query` is [Q, H] FP32; blocks and partial are unit-RMS
// FP32 [1, L, H].  Returns [1, L, Q, H] FP32.
mx::array attn_res_mix(const std::vector<mx::array> &blocks,
                       const mx::array &partial, const mx::array &query,
                       int hidden) {
  std::vector<mx::array> states = blocks;
  states.push_back(partial);
  mx::array stacked = mx::stack(states, -2);
  mx::array keys = mx::fast::rms_norm(stacked, std::nullopt, kUnitEps);
  keys = mx::copy(keys);
  mx::eval(keys);
  mx::array q = mx::reshape(query, shape_of({query.shape(0), hidden}));
  q = mx::copy(q);
  mx::eval(q);
  const int queries = static_cast<int>(q.shape(0));
  std::vector<mx::array> score_parts;
  score_parts.reserve(static_cast<size_t>(queries));
  for (int qi = 0; qi < queries; ++qi) {
    mx::array qv = mx::reshape(slice_axis(q, 0, qi, qi + 1),
                               shape_of({1, 1, 1, hidden}));
    qv = mx::copy(qv);
    mx::eval(qv);
    debug_check("arm_qv", qv);
    mx::array qv_full = mx::repeat(
        mx::repeat(qv, static_cast<int>(keys.shape(1)), 1),
        static_cast<int>(keys.shape(2)), 2);
    qv_full = mx::copy(qv_full);
    mx::eval(qv_full);
    if (qi == 0)
      debug_check("arm_qv_full", qv_full);
    if (qi == 0) {
      debug_check("arm_qvfull2", qv_full * scalar(2.0f));
      debug_check("arm_qvfullsq", qv_full * qv_full);
    }
    mx::array product = keys * qv_full;                    // [1,L,N,H]
    if (qi == 0)
      debug_check("arm_product", product);
    score_parts.push_back(mx::sum(product, -1, false));    // [1,L,N]
  }
  mx::array scores = mx::stack(score_parts, -1);           // [1,L,N,Q]
  scores = scores * scalar(1.0f / std::sqrt(static_cast<float>(hidden)));
  mx::array weights = mx::softmax(scores, std::vector<int>{-2});
  std::vector<mx::array> out_parts;
  out_parts.reserve(static_cast<size_t>(queries));
  for (int qi = 0; qi < queries; ++qi) {
    mx::array w = slice_axis(weights, 3, qi, qi + 1);       // [1,L,N,1]
    mx::array w_full = mx::repeat(w, hidden, 3);            // [1,L,N,H]
    out_parts.push_back(mx::sum(keys * w_full, 2, false));  // [1,L,H]
  }
  debug_check("arm_states", stacked);
  debug_check("arm_keys", keys);
  debug_check("arm_q", q);
  debug_check("arm_scores", scores);
  debug_check("arm_weights", weights);
  return mx::stack(out_parts, -2);                         // [1,L,Q,H]
}

// [N, B, L, H] controller blend.  down is [N, 2, H, rank] and
// gain_forget is [N, rank, 2H], both FP32.
mx::array mix_messages(const mx::array &x, const mx::array &message,
                       const mx::array &down, const mx::array &gain_forget,
                       int n, int batch, int length, int hidden) {
  mx::array z = mx::stack({unit_rms(x), unit_rms(message)}, 1);
  z = mx::astype(mx::astype(z, mx::bfloat16), mx::float32);
  z = mx::reshape(z, shape_of({2 * n, batch * length, hidden}));
  mx::array low = mx::matmul(z, mx::reshape(down, shape_of({2 * n, hidden,
                                                            down.shape(3)})));
  const int rank = static_cast<int>(down.shape(3));
  low = mx::reshape(low, shape_of({n, 2, batch * length, rank}));
  low = mx::sum(low, 1, false);
  low = mx::astype(mx::astype(low, mx::bfloat16), mx::float32);
  mx::array gates = mx::matmul(low, gain_forget);
  gates = mx::reshape(gates, shape_of({n, batch, length, 2 * hidden}));
  mx::array gain = mx::tanh(slice_axis(gates, 3, 0, hidden));
  mx::array forget = mx::tanh(slice_axis(gates, 3, hidden, 2 * hidden));
  return (scalar(1.0f) - forget) * x + gain * message;
}

mx::array l2_clip(const mx::array &x, const mx::array *scale, float threshold) {
  mx::array xf = mx::astype(x, mx::float32);
  if (scale)
    xf = xf * mx::astype(*scale, mx::float32);
  mx::array norm = mx::sqrt(mx::sum(mx::square(xf), -1, true));
  mx::array factor = mx::minimum(
      scalar(threshold) / (norm + scalar(1e-6f)), scalar(1.0f));
  return mx::astype(xf * factor, x.dtype());
}

mx::array softcapped_swiglu(const mx::array &gate, const mx::array &up,
                            float gate_cap, float up_cap) {
  mx::array g = mx::tanh(gate / scalar(gate_cap)) * scalar(gate_cap) *
                mx::sigmoid(gate);
  mx::array u = mx::tanh(up / scalar(up_cap)) * scalar(up_cap);
  return g * u;
}

mx::array mask_bias(const mx::array &rel, const mx::array &proj,
                    int q_offset, int keys, int sliding, int rel_extent,
                    const mx::array &sink) {
  const int length = static_cast<int>(rel.shape(1));
  const int heads = static_cast<int>(rel.shape(2));
  (void)proj;
  mx::array rl = mx::transpose(rel, {0, 2, 1, 3});
  mx::array rows = mx::arange(0, length, 1);
  mx::array cols = mx::arange(0, keys, 1);
  mx::array dist = mx::reshape(rows, shape_of({length, 1})) +
                   mx::array(q_offset, mx::int32) -
                   mx::reshape(cols, shape_of({1, keys}));
  mx::array gathered_index =
      mx::clip(dist, mx::array(0, mx::int32), mx::array(rel_extent - 1, mx::int32));
  gathered_index =
      mx::broadcast_to(gathered_index, shape_of({1, heads, length, keys}));
  mx::array bias = mx::take_along_axis(rl, gathered_index, 3);
  bias = mx::where(mx::greater_equal(dist, mx::array(rel_extent, mx::int32)),
                   scalar(0.0f), bias);
  mx::array masked = mx::less(dist, mx::array(0, mx::int32));
  if (sliding > 0)
    masked = mx::logical_or(
        masked, mx::greater_equal(dist, mx::array(sliding, mx::int32)));
  masked = mx::broadcast_to(masked, shape_of({1, heads, length, keys}));
  mx::array mask =
      mx::where(masked, scalar(-1e30f, mx::bfloat16),
                mx::astype(bias, mx::bfloat16));
  return mx::concatenate({mask, mx::astype(sink, mx::bfloat16)}, 3);
}

} // namespace

struct LayerWeights {
  int index = 0;
  bool sliding = false;
  int heads = 0;
  int kv_heads = 0;
  int head_dim = 0;

  MlxQuantizedWeight in_proj;
  MlxQuantizedWeight q_proj;
  MlxQuantizedWeight k_proj;
  MlxQuantizedWeight v_proj;
  MlxQuantizedWeight o_proj;

  mx::array k_conv = empty_array();
  mx::array v_conv = empty_array();
  mx::array k_static = empty_array();
  mx::array v_static = empty_array();
  mx::array q_scale = empty_array();
  mx::array r_scale = empty_array();
  mx::array rel_proj = empty_array();
  mx::array attn_norm = empty_array();
  mx::array q_norm = empty_array();
  mx::array k_norm = empty_array();
  mx::array v_norm = empty_array();
  mx::array mlp_norm = empty_array();
  mx::array attn_conv = empty_array();
  mx::array mlp_conv = empty_array();
  mx::array attn_input_query = empty_array();
  mx::array mlp_input_query = empty_array();
  mx::array router_weight = empty_array();
  mx::array router_bias = empty_array();
  mx::array w13_global_scale = empty_array();
  mx::array w2_global_scale = empty_array();
  mx::array loop_down = empty_array();
  mx::array loop_gain_forget = empty_array();
  mx::array loop_message_query = empty_array();
};

struct ExpertWeights {
  MlxQuantizedWeight gate;
  MlxQuantizedWeight up;
  MlxQuantizedWeight w2;
  float s13 = 1.0f;
  float s2 = 1.0f;
  size_t bytes = 0;
};

struct ExpertCache {
  const MlxTensorStore &store;
  const MlxConfig &config;
  size_t capacity_bytes = 0;
  size_t resident_bytes = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t evictions = 0;

  std::list<uint64_t> lru;
  struct Entry {
    ExpertWeights weights;
    std::list<uint64_t>::iterator position;
  };
  std::unordered_map<uint64_t, Entry> entries;

  ExpertCache(const MlxTensorStore &s, const MlxConfig &c, size_t capacity)
      : store(s), config(c), capacity_bytes(capacity) {}

  static uint64_t key(int layer, int expert) {
    return (static_cast<uint64_t>(layer) << 32) |
           static_cast<uint32_t>(expert);
  }

  ExpertWeights load(int layer, int expert) const {
    ExpertWeights out;
    const std::string pre =
        "model.layers." + std::to_string(layer) + ".mlp.experts.";
    const int f = config.text.intermediate_size;
    const int h = config.text.hidden_size;

    const bool nvfp4 = store.has(pre + "w13.global_scale");
    const QuantSpec w13_spec = config.quant_for(pre + "w13.weight");
    const QuantSpec w2_spec = config.quant_for(pre + "w2.weight");

    auto w13_raw = store.load_rows(pre + "w13.weight", expert, expert + 1);
    auto s13_raw = store.load_rows(pre + "w13.scales", expert, expert + 1);
    auto w2_raw = store.load_rows(pre + "w2.weight", expert, expert + 1);
    auto s2_raw = store.load_rows(pre + "w2.scales", expert, expert + 1);
    const int packed13 = static_cast<int>(w13_raw.shape(2));
    const int groups13 = static_cast<int>(s13_raw.shape(2));
    const int packed2 = static_cast<int>(w2_raw.shape(2));
    const int groups2 = static_cast<int>(s2_raw.shape(2));
    w13_raw = mx::reshape(w13_raw, shape_of({2 * f, packed13}));
    s13_raw = mx::reshape(s13_raw, shape_of({2 * f, groups13}));
    w2_raw = mx::reshape(w2_raw, shape_of({h, packed2}));
    s2_raw = mx::reshape(s2_raw, shape_of({h, groups2}));

    mx::array b13_raw = empty_array();
    if (store.has(pre + "w13.biases")) {
      b13_raw = store.load_rows(pre + "w13.biases", expert, expert + 1);
      b13_raw = mx::reshape(b13_raw, shape_of({2 * f, groups13}));
    }
    mx::array b2_raw = empty_array();
    if (store.has(pre + "w2.biases")) {
      b2_raw = store.load_rows(pre + "w2.biases", expert, expert + 1);
      b2_raw = mx::reshape(b2_raw, shape_of({h, groups2}));
    }

    auto gate_w = mx::reshape(
        slice_axis(mx::reshape(w13_raw, shape_of({f, 2, packed13})), 1, 0, 1),
        shape_of({f, packed13}));
    auto up_w = mx::reshape(
        slice_axis(mx::reshape(w13_raw, shape_of({f, 2, packed13})), 1, 1, 2),
        shape_of({f, packed13}));
    auto gate_s = mx::reshape(
        slice_axis(mx::reshape(s13_raw, shape_of({f, 2, groups13})), 1, 0, 1),
        shape_of({f, groups13}));
    auto up_s = mx::reshape(
        slice_axis(mx::reshape(s13_raw, shape_of({f, 2, groups13})), 1, 1, 2),
        shape_of({f, groups13}));
    mx::array gate_b = empty_array();
    mx::array up_b = empty_array();
    if (b13_raw.ndim() > 0) {
      gate_b = mx::reshape(
          slice_axis(mx::reshape(b13_raw, shape_of({f, 2, groups13})), 1, 0, 1),
          shape_of({f, groups13}));
      up_b = mx::reshape(
          slice_axis(mx::reshape(b13_raw, shape_of({f, 2, groups13})), 1, 1, 2),
          shape_of({f, groups13}));
    }

    out.gate = MlxQuantizedWeight(std::move(gate_w), std::move(gate_s),
                                  std::move(gate_b), f, h,
                                  w13_spec.group_size, w13_spec.bits,
                                  w13_spec.mode);
    out.up = MlxQuantizedWeight(std::move(up_w), std::move(up_s),
                                std::move(up_b), f, h,
                                w13_spec.group_size, w13_spec.bits,
                                w13_spec.mode);
    out.w2 = MlxQuantizedWeight(std::move(w2_raw), std::move(s2_raw),
                                std::move(b2_raw), h, f, w2_spec.group_size,
                                w2_spec.bits, w2_spec.mode);

    if (nvfp4) {
      out.s13 = scalar_f32(
                    store.load_rows(pre + "w13.global_scale", expert,
                                    expert + 1)) /
                kNvfp4Denominator;
      out.s2 = scalar_f32(
                   store.load_rows(pre + "w2.global_scale", expert,
                                   expert + 1)) /
               kNvfp4Denominator;
    } else {
      out.s13 = 1.0f;
      out.s2 = 1.0f;
    }
    out.bytes = out.gate.weight.nbytes() + out.gate.scales.nbytes() +
                out.gate.biases.nbytes() + out.up.weight.nbytes() +
                out.up.scales.nbytes() + out.up.biases.nbytes() +
                out.w2.weight.nbytes() + out.w2.scales.nbytes() +
                out.w2.biases.nbytes();
    return out;
  }

  ExpertWeights &get(int layer, int expert) {
    const uint64_t k = key(layer, expert);
    auto it = entries.find(k);
    if (it != entries.end()) {
      ++hits;
      lru.splice(lru.begin(), lru, it->second.position);
      return it->second.weights;
    }
    ++misses;
    ExpertWeights loaded = load(layer, expert);
    const size_t needed = loaded.bytes;
    while (!entries.empty() && resident_bytes + needed > capacity_bytes) {
      const uint64_t victim = lru.back();
      lru.pop_back();
      auto vit = entries.find(victim);
      if (vit == entries.end())
        continue;
      resident_bytes -= vit->second.weights.bytes;
      entries.erase(vit);
      ++evictions;
      mx::clear_cache();
    }
    lru.push_front(k);
    Entry entry{std::move(loaded), lru.begin()};
    resident_bytes += entry.weights.bytes;
    auto [pos, ok] = entries.emplace(k, std::move(entry));
    return pos->second.weights;
  }
};

struct KvState {
  mx::array keys = empty_array();
  mx::array values = empty_array();
  int offset = 0;
  int window = 0;
};

struct VisitState {
  KvState kv;
  std::array<mx::array, 4> conv{empty_array(), empty_array(), empty_array(),
                                empty_array()};
};

struct MlxInkling2::Impl {
  MlxTensorStore store;
  MlxConfig config;
  MlxSessionOptions options;
  MlxMemoryPlan plan;
  std::vector<LayerWeights> layers;
  std::vector<std::pair<int, int>> schedule;
  std::vector<VisitState> visits;
  std::unique_ptr<ExpertCache> experts;

  mx::array embed_weight = empty_array();
  mx::array embed_scales = empty_array();
  mx::array embed_biases = empty_array();
  mx::array embed_norm = empty_array();
  mx::array final_query = empty_array();
  mx::array final_norm = empty_array();
  MlxQuantizedWeight lm_head;

  int position = 0;
  size_t dense_bytes = 0;
  size_t expert_bytes_on_disk = 0;

  MlxQuantizedWeight load_quant(const std::string &base) const {
    return store.load_quantized(base, config);
  }

  void load_layer(int index) {
    LayerWeights lw;
    lw.index = index;
    lw.sliding = config.text.is_sliding(index);
    lw.heads = lw.sliding ? config.text.swa_num_attention_heads
                          : config.text.num_attention_heads;
    lw.kv_heads = lw.sliding ? config.text.swa_num_key_value_heads
                             : config.text.num_key_value_heads;
    lw.head_dim = lw.sliding ? config.text.swa_head_dim : config.text.head_dim;
    const std::string p = "model.layers." + std::to_string(index) + ".";
    if (lw.sliding) {
      lw.in_proj = load_quant(p + "attn.in_proj");
      lw.k_conv = store.load(p + "attn.k_conv");
      lw.v_conv = store.load(p + "attn.v_conv");
      lw.attn_norm = store.load(p + "attn_norm.weight");
    } else {
      lw.q_proj = load_quant(p + "attn.q_proj");
      lw.k_proj = load_quant(p + "attn.k_proj");
      lw.v_proj = load_quant(p + "attn.v_proj");
      lw.k_static = store.load(p + "attn.k_static");
      lw.v_static = store.load(p + "attn.v_static");
      lw.q_norm = store.load(p + "q_input_norm.weight");
      lw.k_norm = store.load(p + "k_input_norm.weight");
      lw.v_norm = store.load(p + "v_input_norm.weight");
    }
    lw.o_proj = load_quant(p + "attn.o_proj");
    lw.q_scale = store.load(p + "attn.q_scale");
    lw.r_scale = store.load(p + "attn.r_scale");
    lw.rel_proj = store.load(p + "attn.rel_proj");
    lw.attn_conv = store.load(p + "attn_conv");
    lw.mlp_conv = store.load(p + "mlp_conv");
    lw.mlp_norm = store.load(p + "mlp_norm.weight");
    lw.router_weight = store.load(p + "mlp.router_weight");
    lw.router_bias = store.load(p + "mlp.router_bias");
    if (store.has(p + "mlp.experts.w13.global_scale"))
      lw.w13_global_scale = store.load(p + "mlp.experts.w13.global_scale");
    if (store.has(p + "mlp.experts.w2.global_scale"))
      lw.w2_global_scale = store.load(p + "mlp.experts.w2.global_scale");
    if (store.has(p + "mlp_input.query"))
      lw.mlp_input_query = store.load(p + "mlp_input.query");
    if (index > 0 && store.has(p + "attn_input.query"))
      lw.attn_input_query = store.load(p + "attn_input.query");
    if (config.text.loop.core_start <= index &&
        index < config.text.loop.core_end) {
      lw.loop_down = store.load(p + "loop_down");
      lw.loop_gain_forget = store.load(p + "loop_gain_forget");
      lw.loop_message_query = store.load(p + "loop_message.query");
    }
    layers.push_back(std::move(lw));
  }

  bool load_dense(std::string &error) {
    try {
      embed_weight = store.load("model.embed.weight");
      embed_scales = store.load("model.embed.scales");
      embed_biases = store.load("model.embed.biases");
      embed_norm = store.load("model.embed_norm.weight");
      final_query = store.load("model.final_input.query");
      final_norm = store.load("model.norm.weight");
      lm_head = load_quant("lm_head");
      layers.reserve(static_cast<size_t>(config.text.num_hidden_layers));
      for (int i = 0; i < config.text.num_hidden_layers; ++i)
        load_layer(i);
    } catch (const std::exception &e) {
      error = e.what();
      return false;
    }
    return true;
  }

  void build_schedule() {
    schedule.clear();
    const int n = config.text.num_hidden_layers;
    const int start = config.text.loop.core_start;
    const int end = config.text.loop.core_end;
    const int passes = config.text.loop.num_passes;
    if (passes <= 0 || start <= 0 || end <= start || end > n) {
      for (int i = 0; i < n; ++i)
        schedule.emplace_back(i, 0);
      return;
    }
    for (int i = 0; i < start; ++i)
      schedule.emplace_back(i, 0);
    for (int p = 0; p < passes; ++p)
      for (int i = start; i < end; ++i)
        schedule.emplace_back(i, p);
    for (int i = end; i < n; ++i)
      schedule.emplace_back(i, 0);
  }

  void build_plan() {
    plan = MlxMemoryPlan{};
    auto info = mx::device_info();
    auto grab = [&](const char *name) -> size_t {
      auto it = info.find(name);
      if (it == info.end())
        return 0;
      if (std::holds_alternative<size_t>(it->second))
        return std::get<size_t>(it->second);
      return 0;
    };
    plan.device_total = grab("memory_size");
    plan.recommended_working_set = grab("max_recommended_working_set_size");
    if (plan.recommended_working_set == 0)
      plan.recommended_working_set =
          static_cast<size_t>(plan.device_total * 0.8);
    const size_t ceiling = std::min(
        plan.recommended_working_set,
        static_cast<size_t>(plan.recommended_working_set *
                            (double)options.memory_fraction));
    plan.budget = ceiling;

    dense_bytes = 0;
    expert_bytes_on_disk = 0;
    for (const auto &kv : store.model().tensors) {
      const std::string &name = kv.first;
      if (name.find("mlp.experts.") != std::string::npos) {
        expert_bytes_on_disk += static_cast<size_t>(kv.second.length);
        continue;
      }
      if (name.rfind("vision_tower.", 0) == 0 ||
          name.rfind("markov_head.", 0) == 0 || name == "mask_embed" ||
          name.rfind("layers.", 0) == 0 || name == "fuse_weight" ||
          name == "norm.weight")
        continue;
      if (name.rfind("model.layers.", 0) == 0 ||
          name.rfind("model.", 0) == 0 || name.rfind("lm_head.", 0) == 0)
        dense_bytes += static_cast<size_t>(kv.second.length);
    }
    plan.dense_bytes = dense_bytes;
    plan.expert_bytes_on_disk = expert_bytes_on_disk;

    size_t state = 0;
    for (const auto &[layer, pass] : schedule) {
      (void)pass;
      const bool sliding = config.text.is_sliding(layer);
      const int heads = sliding ? config.text.swa_num_key_value_heads
                                : config.text.num_key_value_heads;
      const int dim = sliding ? config.text.swa_head_dim : config.text.head_dim;
      const int rows = sliding
                           ? std::min(config.text.sliding_window_size,
                                      options.context_size)
                           : options.context_size;
      state += 2ull * size_t(heads) * size_t(dim) * size_t(rows) * 2ull;
      state += 4ull * size_t(config.text.sconv_kernel_size - 1) *
               (2ull * size_t(heads) * size_t(dim) +
                2ull * size_t(config.text.hidden_size)) *
               sizeof(float);
    }
    plan.state_bytes = state;
    plan.workspace_bytes = 1ull << 30;
    const size_t fixed = dense_bytes + state + plan.workspace_bytes;
    plan.expert_cache_bytes =
        options.expert_cache_bytes != 0
            ? options.expert_cache_bytes
            : (ceiling > fixed ? ceiling - fixed : 0);
    if (plan.expert_cache_bytes > expert_bytes_on_disk)
      plan.expert_cache_bytes = expert_bytes_on_disk;
  }

  void init_visits() {
    visits.clear();
    visits.resize(schedule.size());
    const int width = config.text.sconv_kernel_size - 1;
    for (size_t i = 0; i < schedule.size(); ++i) {
      const int layer = schedule[i].first;
      const bool sliding = config.text.is_sliding(layer);
      const int kv_heads = sliding ? config.text.swa_num_key_value_heads
                                   : config.text.num_key_value_heads;
      const int head_dim = sliding ? config.text.swa_head_dim
                                   : config.text.head_dim;
      const int dkv = kv_heads * head_dim;
      visits[i].kv = KvState{};
      if (sliding)
        visits[i].kv.window = config.text.sliding_window_size;
      visits[i].conv[0] =
          mx::zeros(shape_of({1, width, dkv}), mx::float32);
      visits[i].conv[1] =
          mx::zeros(shape_of({1, width, dkv}), mx::float32);
      visits[i].conv[2] =
          mx::zeros(shape_of({1, width, config.text.hidden_size}),
                    mx::float32);
      visits[i].conv[3] =
          mx::zeros(shape_of({1, width, config.text.hidden_size}),
                    mx::float32);
    }
  }

  mx::array embedding(const std::vector<int> &tokens) {
    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    mx::array id_array(ids.data(), shape_of({1, static_cast<int64_t>(ids.size())}),
                       mx::int32);
    mx::array w = mx::take(embed_weight, id_array, 0);
    mx::array s = mx::take(embed_scales, id_array, 0);
    mx::array b = mx::take(embed_biases, id_array, 0);
    QuantSpec spec = config.quant_for("model.embed.weight");
    mx::array emb = mx::dequantize(w, s, b, spec.group_size, spec.bits,
                                   spec.mode, std::nullopt, std::nullopt);
    return mx::fast::rms_norm(mx::astype(emb, mx::bfloat16), embed_norm,
                              config.text.rms_norm_eps);
  }

  mx::array short_conv(const mx::array &x, const mx::array &weight,
                       mx::array &state, float scale,
                       const std::optional<mx::array> &residual,
                       mx::Dtype out_dtype) {
    const int width = config.text.sconv_kernel_size;
    const int channels = static_cast<int>(x.shape(-1));
    mx::array xf = mx::astype(x, mx::float32);
    mx::array context = mx::concatenate({state, xf}, 1);
    mx::array wf = mx::astype(weight, mx::float32);
    mx::array out = mx::zeros(shape_of({1, static_cast<int64_t>(x.shape(1)),
                                        channels}),
                              mx::float32);
    for (int lag = 0; lag < width; ++lag) {
      mx::array values =
          slice_axis(context, 1, lag, lag + static_cast<int>(x.shape(1)));
      mx::array tap =
          mx::reshape(slice_axis(wf, 1, lag, lag + 1), shape_of({1, 1, channels}));
      out = out + values * tap;
    }
    out = (out + xf) * scalar(scale);
    mx::array combined = mx::concatenate({state, xf}, 1);
    state = mx::contiguous(slice_axis(
        combined, 1, static_cast<int>(combined.shape(1)) - (width - 1),
        static_cast<int>(combined.shape(1))));
    if (residual) {
      mx::eval(out);
      out = out + mx::astype(*residual, mx::float32);
    }
    return mx::astype(out, out_dtype);
  }

  mx::array dynamic_conv(const mx::array &x, const mx::array &dynamic,
                         const mx::array &static_weight, mx::array &state,
                         int kv_heads, float scale, mx::Dtype out_dtype) {
    const int width = config.text.sconv_kernel_size;
    const int channels = static_cast<int>(x.shape(-1));
    const int head_dim = channels / kv_heads;
    const int length = static_cast<int>(x.shape(1));
    mx::array xf = mx::astype(x, mx::float32);
    mx::array context = mx::concatenate({state, xf}, 1);
    mx::array w_static = mx::transpose(static_weight, {1, 0});
    w_static = mx::reshape(w_static,
                           shape_of({kv_heads, head_dim, width}));
    mx::array dyn = mx::reshape(dynamic, shape_of({1, length, kv_heads, 1, width}));
    mx::array weights = dyn + w_static;
    mx::array out = mx::zeros(shape_of({1, length, kv_heads, head_dim}),
                              mx::float32);
    for (int lag = 0; lag < width; ++lag) {
      mx::array values = slice_axis(context, 1, width - 1 - lag,
                                    width - 1 - lag + length);
      values = mx::reshape(values, shape_of({1, length, kv_heads, head_dim}));
      mx::array tap = mx::reshape(slice_axis(weights, 4, lag, lag + 1),
                                  shape_of({1, length, kv_heads, head_dim}));
      out = out + values * tap;
    }
    out = (mx::reshape(out, shape_of({1, length, channels})) + xf) * scalar(scale);
    mx::array combined = mx::concatenate({state, xf}, 1);
    state = mx::contiguous(slice_axis(
        combined, 1, static_cast<int>(combined.shape(1)) - (width - 1),
        static_cast<int>(combined.shape(1))));
    return mx::astype(out, out_dtype);
  }

  mx::array tau_for(const KvState &kv, int length) const {
    const int floor = config.text.log_scaling_n_floor;
    if (floor <= 0)
      return mx::array(1.0f, mx::float32);
    mx::array pos = mx::arange(0, length, 1);
    pos = mx::astype(pos, mx::float32) + scalar(static_cast<float>(kv.offset));
    mx::array t = scalar(1.0f) +
                  scalar(config.text.log_scaling_alpha) *
                      mx::log(mx::maximum((pos + scalar(1.0f)) /
                                              scalar(static_cast<float>(floor)),
                                          scalar(1.0f)));
    return mx::reshape(t, shape_of({1, length, 1, 1}));
  }

  mx::array moe(const mx::array &x, const LayerWeights &lw) {
    const int length = static_cast<int>(x.shape(1));
    const int hidden = config.text.hidden_size;
    const int n_experts = config.text.n_routed_experts;
    const int topk = config.text.num_experts_per_tok;
    mx::array xflat = mx::reshape(x, shape_of({length, hidden}));
    mx::array x32 = mx::astype(xflat, mx::float32);
    mx::array logits = mx::matmul(x32, mx::transpose(lw.router_weight));
    mx::array scores = mx::sigmoid(logits);
    mx::array selection = scores + lw.router_bias;
    mx::array part =
        mx::argpartition(mx::negative(selection), topk - 1, 1);
    mx::array indices = mx::contiguous(slice_axis(part, 1, 0, topk));
    mx::array weights = mx::take_along_axis(scores, indices, 1);
    mx::array denominator = mx::sum(weights, 1, true);
    weights = weights / (denominator + scalar(1e-20f)) *
              scalar(config.text.route_scale);
    mx::eval(indices);
    mx::eval(weights);
    mx::synchronize();
    const int32_t *ids = indices.data<int32_t>();
    const float *w = weights.data<float>();
    const char *moe_dump = std::getenv("ZEROMOE_MLX_DUMP_DIR");
    auto moe_save = [&](const char *name, const mx::array &a) {
      if (!moe_dump || !*moe_dump || lw.index != 0)
        return;
      std::filesystem::create_directories(moe_dump);
      mx::save(std::string(moe_dump) + "/cpp_" + name + ".npy", a);
    };
    moe_save("router_logits", logits);
    moe_save("router_indices", indices);
    moe_save("router_weights", weights);
    if (moe_dump && *moe_dump && lw.index == 0) {
      ExpertWeights &e0 = experts->get(lw.index, 0);
      mx::array g0 = mx::astype(qmatmul(xflat, e0.gate), mx::float32) *
                     scalar(e0.s13);
      mx::array u0 = mx::astype(qmatmul(xflat, e0.up), mx::float32) *
                     scalar(e0.s13);
      mx::array a0 = softcapped_swiglu(g0, u0, config.text.mlp_gate_softcap,
                                       config.text.mlp_up_softcap);
      mx::array d0 = mx::astype(qmatmul(mx::astype(a0, x.dtype()), e0.w2),
                                mx::float32) * scalar(e0.s2);
      moe_save("expert0_gate", g0);
      moe_save("expert0_up", u0);
      moe_save("expert0_act", a0);
      moe_save("expert0_down", d0);
    }

    struct Route {
      int token = 0;
      int route = 0;
      float weight = 0.0f;
    };
    std::unordered_map<int, std::vector<Route>> routes;
    routes.reserve(static_cast<size_t>(n_experts));
    for (int t = 0; t < length; ++t) {
      for (int k = 0; k < topk; ++k) {
        const int e = ids[t * topk + k];
        if (e < 0 || e >= n_experts)
          continue;
        routes[e].push_back(Route{t, t * topk + k, w[t * topk + k]});
      }
    }

    std::vector<mx::array> route_out(static_cast<size_t>(length * topk),
                                     empty_array());
    for (auto &[expert, route] : routes) {
      std::vector<int32_t> rows;
      std::vector<float> rw;
      rows.reserve(route.size());
      rw.reserve(route.size());
      for (const auto &entry : route) {
        rows.push_back(static_cast<int32_t>(entry.token));
        rw.push_back(entry.weight);
      }
      mx::array row_array(
          rows.data(), shape_of({static_cast<int64_t>(rows.size())}), mx::int32);
      mx::array xe = mx::take(xflat, row_array, 0);
      ExpertWeights &ew = experts->get(lw.index, expert);
      mx::array gate = mx::astype(qmatmul(xe, ew.gate), mx::float32);
      mx::array up = mx::astype(qmatmul(xe, ew.up), mx::float32);
      gate = gate * scalar(ew.s13);
      up = up * scalar(ew.s13);
      mx::array act = softcapped_swiglu(gate, up, config.text.mlp_gate_softcap,
                                        config.text.mlp_up_softcap);
      act = mx::astype(act, x.dtype());
      mx::array down = mx::astype(qmatmul(act, ew.w2), mx::float32);
      mx::array weight_array(
          rw.data(), shape_of({static_cast<int64_t>(rw.size()), 1}),
          mx::float32);
      mx::array contribution = down * weight_array * scalar(ew.s2);
      if (lw.index == 0 && expert == ids[0]) {
        moe_save("expert_gate", gate);
        moe_save("expert_up", up);
        moe_save("expert_act", act);
        moe_save("expert_down", down);
      }
      for (size_t j = 0; j < route.size(); ++j) {
        route_out[static_cast<size_t>(route[j].route)] =
            mx::reshape(slice_axis(contribution, 0, static_cast<int>(j),
                                   static_cast<int>(j + 1)),
                        shape_of({hidden}));
      }
    }
    mx::array stacked = mx::stack(route_out, 0);
    stacked = mx::reshape(stacked, shape_of({1, length, topk, hidden}));
    mx::array route_weights =
        mx::reshape(weights, shape_of({1, length, topk, 1}));
    mx::array out = mx::sum(stacked * route_weights, 2, false);
    return mx::reshape(out, shape_of({1, length, hidden}));
  }

  mx::array run_layer(const LayerWeights &lw, const mx::array &h,
                      std::vector<mx::array> &blocks, VisitState &state,
                      const mx::array *messages) {
    const int length = static_cast<int>(h.shape(1));
    const int hidden = config.text.hidden_size;
    const int heads = lw.heads;
    const int kv_heads = lw.kv_heads;
    const int dim = lw.head_dim;
    const int drel = config.text.d_rel;
    const int dq = heads * dim;
    const int dkv = kv_heads * dim;
    const int dr = heads * drel;
    const int drain = lw.sliding ? dq : 0;

    mx::array h_n = unit_rms(mx::astype(h, mx::float32));
    const bool dbg_layer =
        std::getenv("ZEROMOE_MLX_DEBUG") != nullptr &&
        (std::getenv("ZEROMOE_MLX_DEBUG_ALL") != nullptr || lw.index == 0);
    auto tap = [&](const char *name, const mx::array &a) {
      if (dbg_layer)
        debug_check(name, a);
    };
    const char *dump_dir = std::getenv("ZEROMOE_MLX_DUMP_DIR");
    auto dump = [&](const char *name, const mx::array &a) {
      if (!dump_dir || !*dump_dir || lw.index != 0)
        return;
      std::filesystem::create_directories(dump_dir);
      mx::save(std::string(dump_dir) + "/cpp_" + name + ".npy", a);
    };
    auto probe = [&](const char *stage) {
      if (dbg_layer) {
        char name[96];
        std::snprintf(name, sizeof(name), "probe_%s_query", stage);
        debug_check(name, lw.mlp_input_query * scalar(2.0f));
      }
    };
    tap("h_n", h_n);
    dump("h_n", h_n);
    probe("start");
    mx::array xq = empty_array();
    mx::array xk = empty_array();
    mx::array xv = empty_array();
    if (lw.index == 0) {
      xq = xk = xv = h;
    } else {
      mx::array mixed = attn_res_mix(blocks, h_n, lw.attn_input_query, hidden);
      if (lw.sliding) {
        xq = xk = xv = mx::reshape(slice_axis(mixed, 2, 0, 1),
                                   shape_of({1, length, hidden}));
      } else {
        xq = mx::reshape(slice_axis(mixed, 2, 0, 1),
                         shape_of({1, length, hidden}));
        xk = mx::reshape(slice_axis(mixed, 2, 1, 2),
                         shape_of({1, length, hidden}));
        xv = mx::reshape(slice_axis(mixed, 2, 2, 3),
                         shape_of({1, length, hidden}));
      }
    }

    if (messages) {
      mx::array msgs = *messages;
      mx::array m3 = mx::transpose(slice_axis(msgs, 2, 0, 3), {2, 0, 1, 3});
      mx::array stacked = mx::stack({xq, xk, xv}, 0);
      stacked = mix_messages(stacked, m3, slice_axis(lw.loop_down, 0, 0, 3),
                             slice_axis(lw.loop_gain_forget, 0, 0, 3), 3, 1,
                             length, hidden);
      xq = mx::reshape(slice_axis(stacked, 0, 0, 1),
                       shape_of({1, length, hidden}));
      xk = mx::reshape(slice_axis(stacked, 0, 1, 2),
                       shape_of({1, length, hidden}));
      xv = mx::reshape(slice_axis(stacked, 0, 2, 3),
                       shape_of({1, length, hidden}));
    }

    if (lw.sliding) {
      xq = mx::astype(mx::fast::rms_norm(xq, lw.attn_norm,
                                         config.text.rms_norm_eps),
                      h.dtype());
      if (messages) {
        xk = mx::astype(mx::fast::rms_norm(xk, lw.attn_norm,
                                           config.text.rms_norm_eps),
                        h.dtype());
        xv = mx::astype(mx::fast::rms_norm(xv, lw.attn_norm,
                                           config.text.rms_norm_eps),
                        h.dtype());
      } else {
        xk = xv = xq;
      }
    } else {
      xq = mx::astype(mx::fast::rms_norm(xq, lw.q_norm,
                                         config.text.rms_norm_eps),
                      h.dtype());
      xk = mx::astype(mx::fast::rms_norm(xk, lw.k_norm,
                                         config.text.rms_norm_eps),
                      h.dtype());
      xv = mx::astype(mx::fast::rms_norm(xv, lw.v_norm,
                                         config.text.rms_norm_eps),
                      h.dtype());
    }

    probe("inputs");
    tap("xq_norm", xq);
    dump("xq_norm", xq);
    tap("xk_norm", xk);
    tap("xv_norm", xv);
    mx::array q = empty_array();
    mx::array k = empty_array();
    mx::array v = empty_array();
    mx::array r = empty_array();
    mx::array gate = empty_array();
    mx::array sink = empty_array();
    if (lw.sliding) {
      if (messages) {
        q = qmatmul(xq, lw.in_proj.slice_rows(0, dq));
        k = qmatmul(xk, lw.in_proj.slice_rows(dq, dq + dkv));
        v = qmatmul(xv, lw.in_proj.slice_rows(dq + dkv, dq + 2 * dkv));
        mx::array tail = qmatmul(
            xq, lw.in_proj.slice_rows(dq + 2 * dkv, lw.in_proj.rows));
        auto parts = mx::split(tail, mx::Shape{dr, dr + dq}, -1);
        r = parts[0];
        gate = parts[1];
        sink = parts[2];
      } else {
        mx::array projected = qmatmul(xq, lw.in_proj);
        auto parts = mx::split(projected,
                               mx::Shape{dq, dq + dkv, dq + 2 * dkv,
                                         dq + 2 * dkv + dr,
                                         dq + 2 * dkv + dr + dq},
                               -1);
        q = parts[0];
        k = parts[1];
        v = parts[2];
        r = parts[3];
        gate = parts[4];
        sink = parts[5];
      }
      const float scale = 1.0f / std::sqrt(static_cast<float>(
                                     config.text.sconv_kernel_size + 1));
      k = short_conv(k, lw.k_conv, state.conv[0], scale, std::nullopt, h.dtype());
      v = short_conv(v, lw.v_conv, state.conv[1], scale, std::nullopt,
                     mx::float32);
    } else {
      auto qparts = mx::split(qmatmul(xq, lw.q_proj),
                              mx::Shape{dq, dq + dr, dq + dr + dq}, -1);
      q = qparts[0];
      r = qparts[1];
      gate = qparts[2];
      sink = qparts[3];
      auto kparts = mx::split(qmatmul(xk, lw.k_proj), mx::Shape{dkv}, -1);
      k = kparts[0];
      mx::array kdyn = kparts[1];
      auto vparts = mx::split(qmatmul(xv, lw.v_proj), mx::Shape{dkv}, -1);
      v = vparts[0];
      mx::array vdyn = vparts[1];
      const float scale = 1.0f / std::sqrt(static_cast<float>(
                                     2 * config.text.sconv_kernel_size + 1));
      k = dynamic_conv(k, kdyn, lw.k_static, state.conv[0], kv_heads, scale,
                       h.dtype());
      v = dynamic_conv(v, vdyn, lw.v_static, state.conv[1], kv_heads, scale,
                       mx::float32);
    }

    probe("project");
    tap("q_raw", q); dump("q_raw", q);
    tap("k_raw", k); dump("k_raw", k);
    tap("v_raw", v); dump("v_raw", v);
    tap("r_raw", r); dump("r_raw", r);
    q = l2_clip(mx::reshape(q, shape_of({1, length, heads, dim})), &lw.q_scale,
                config.text.qk_l2_clip_threshold);
    k = l2_clip(mx::reshape(k, shape_of({1, length, kv_heads, dim})), nullptr,
                config.text.qk_l2_clip_threshold);
    v = mx::astype(unit_rms(mx::astype(
                       mx::reshape(v, shape_of({1, length, kv_heads, dim})),
                       mx::float32)),
                   h.dtype());
    r = l2_clip(mx::reshape(r, shape_of({1, length, heads, drel})),
                &lw.r_scale, config.text.rel_l2_clip_threshold);
    if (!lw.sliding) {
      mx::array tau = tau_for(state.kv, length);
      q = mx::astype(mx::astype(q, mx::float32) * tau, q.dtype());
      r = mx::astype(mx::astype(r, mx::float32) * tau, r.dtype());
    }
    tap("q_clip", q); dump("q_clip", q);
    tap("k_clip", k); dump("k_clip", k);
    tap("v_norm", v); dump("v_norm", v);
    tap("r_clip", r); dump("r_clip", r);
    mx::array rel = mx::matmul(r, mx::astype(lw.rel_proj, r.dtype()));
    tap("rel", rel); dump("rel", rel);
    q = mx::transpose(q, {0, 2, 1, 3});
    k = mx::transpose(k, {0, 2, 1, 3});
    v = mx::transpose(v, {0, 2, 1, 3});
    mx::array sink3 = mx::transpose(mx::reshape(sink, shape_of({1, length, heads})),
                                   {0, 2, 1});
    sink3 = mx::expand_dims(sink3, 3);

    const int previous = state.kv.offset;
    (void)previous;
    if (state.kv.keys.ndim() < 3) {
      state.kv.keys = k;
      state.kv.values = v;
    } else {
      state.kv.keys = mx::concatenate({state.kv.keys, k}, 2);
      state.kv.values = mx::concatenate({state.kv.values, v}, 2);
    }
    state.kv.offset += length;
    if (state.kv.window > 0 &&
        state.kv.keys.shape(2) > state.kv.window) {
      const int n = static_cast<int>(state.kv.keys.shape(2));
      state.kv.keys = mx::contiguous(
          slice_axis(state.kv.keys, 2, n - state.kv.window, n));
      state.kv.values = mx::contiguous(
          slice_axis(state.kv.values, 2, n - state.kv.window, n));
    }
    const int keys = static_cast<int>(state.kv.keys.shape(2));
    const int q_offset = keys - length;
    const int sliding = lw.sliding ? config.text.sliding_window_size : 0;
    const int extent = lw.sliding ? config.text.sliding_window_size
                                  : config.text.rel_extent;
    mx::array mask = mask_bias(rel, lw.rel_proj, q_offset, keys, sliding,
                               extent, sink3);
    tap("mask", mask); dump("mask", mask);
    tap("sink", sink3); dump("sink", sink3);
    mx::array zero_k =
        mx::zeros(shape_of({1, kv_heads, 1, dim}), state.kv.keys.dtype());
    mx::array zero_v =
        mx::zeros(shape_of({1, kv_heads, 1, dim}), state.kv.values.dtype());
    mx::array keys_with_sink =
        mx::concatenate({state.kv.keys, zero_k}, 2);
    mx::array values_with_sink =
        mx::concatenate({state.kv.values, zero_v}, 2);
    if (heads != kv_heads) {
      const int groups = heads / kv_heads;
      const int sink_keys = static_cast<int>(keys_with_sink.shape(2));
      auto expand_heads = [&](const mx::array &a) {
        mx::array e = mx::expand_dims(a, 2);
        e = mx::broadcast_to(
            e, shape_of({1, kv_heads, groups, sink_keys, dim}));
        return mx::reshape(e, shape_of({1, heads, sink_keys, dim}));
      };
      keys_with_sink = expand_heads(keys_with_sink);
      values_with_sink = expand_heads(values_with_sink);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    // Inkling needs a per-head additive mask (relative bias + causal/window
    // mask + a query-dependent sink).  The generic MLX SDPA path does not
    // reliably handle that mask layout on this Metal backend, so contract the
    // small [B,H,L,S] score matrix explicitly.
    mx::array scores = mx::matmul(
        q, mx::contiguous(mx::transpose(keys_with_sink, {0, 1, 3, 2})));
    scores = scores * scalar(scale) + mask;
    mx::array probs = mx::softmax(scores, std::vector<int>{-1});
    mx::array attn = mx::matmul(probs, values_with_sink);
    tap("attn", attn); dump("attn", attn);
    probe("attention");
    attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}),
                       shape_of({1, length, heads * dim}));
    attn = mx::astype(
        mx::astype(attn, mx::float32) *
            mx::sigmoid(mx::astype(gate, mx::float32)),
        h.dtype());
    mx::array out = qmatmul(attn, lw.o_proj);
    tap("attn_proj", out); dump("attn_proj", out);

    const bool boundary =
        (lw.index % config.text.n_layers_per_attn_res_block) == 0;
    std::optional<mx::array> residual;
    if (!boundary)
      residual = h;
    const float conv_scale = 1.0f / std::sqrt(static_cast<float>(
                                      config.text.sconv_kernel_size + 1));
    mx::array post_attn =
        short_conv(out, lw.attn_conv, state.conv[2], conv_scale, residual,
                   mx::float32);
    if (boundary)
      blocks.push_back(h_n);

    tap("post_attn", post_attn); dump("post_attn", post_attn);
    probe("attn_conv");
    mx::array mlp_input = attn_res_mix(blocks, unit_rms(post_attn),
                                       lw.mlp_input_query, hidden);
    tap("mlp_input", mlp_input); dump("mlp_input", mlp_input);
    mlp_input = mx::reshape(slice_axis(mlp_input, 2, 0, 1),
                            shape_of({1, length, hidden}));
    if (messages) {
      mx::array m4 = mx::reshape(slice_axis(*messages, 2, 3, 4),
                                 shape_of({1, length, hidden}));
      mx::array xin = mx::reshape(mlp_input, shape_of({1, 1, length, hidden}));
      mx::array min = mx::reshape(m4, shape_of({1, 1, length, hidden}));
      xin = mix_messages(xin, min, slice_axis(lw.loop_down, 0, 3, 4),
                         slice_axis(lw.loop_gain_forget, 0, 3, 4), 1, 1,
                         length, hidden);
      mlp_input = mx::reshape(xin, shape_of({1, length, hidden}));
    }
    mx::array mlp_normed = mx::astype(
        mx::fast::rms_norm(mlp_input, lw.mlp_norm, config.text.rms_norm_eps),
        h.dtype());
    tap("mlp_normed", mlp_normed); dump("mlp_normed", mlp_normed);
    mx::array expert_out = moe(mlp_normed, lw);
    tap("expert_out", expert_out); dump("expert_out", expert_out);
    return short_conv(mx::astype(expert_out, h.dtype()), lw.mlp_conv,
                      state.conv[3], conv_scale, residual, h.dtype());
  }

  mx::array message_bank(const std::vector<mx::array> &blocks,
                         const mx::array &partial, int offset,
                         const mx::array &query) {
    std::vector<mx::array> states;
    for (size_t i = static_cast<size_t>(offset); i < blocks.size(); ++i)
      states.push_back(blocks[i]);
    states.push_back(partial);
    mx::array stacked = mx::stack(states, -2);
    mx::array bank = mx::fast::rms_norm(stacked, std::nullopt, kUnitEps);
    mx::array bank_rows = mx::expand_dims(bank, 2);       // [1,L,1,N,H]
    mx::array q_rows = mx::reshape(
        query, shape_of({1, 1, query.shape(0), 1,
                         static_cast<int64_t>(config.text.hidden_size)}));
    mx::array scores =
        mx::sum(bank_rows * q_rows, -1, false);           // [1,L,Q,N]
    scores = scores * scalar(1.0f / std::sqrt(
                                 static_cast<float>(config.text.hidden_size)));
    mx::array weights = mx::softmax(scores, std::vector<int>{-1});
    mx::array weighted = mx::expand_dims(weights, -1) *
                         mx::expand_dims(bank, 2);        // [1,L,Q,N,H]
    return mx::sum(weighted, 3, false);                   // [1,L,Q,H]
  }

  bool run(const std::vector<int> &tokens, std::vector<float> &logits,
           std::string &error) {
    if (tokens.empty()) {
      error = "empty token batch";
      return false;
    }
    if (static_cast<int>(tokens.size()) + position > options.context_size) {
      error = "request exceeds the configured context";
      return false;
    }
    const bool debug = std::getenv("ZEROMOE_MLX_DEBUG") != nullptr;
    auto check = [&](const char *name, const mx::array &a) {
      debug_check(name, a);
    };
    try {
      mx::array h = embedding(tokens);
      check("embed", h);
      if (const char *dd = std::getenv("ZEROMOE_MLX_DUMP_DIR"); dd && *dd) {
        std::filesystem::create_directories(dd);
        mx::save(std::string(dd) + "/cpp_embed.npy", h);
      }
      std::vector<mx::array> blocks;
      mx::array prelude_h = empty_array();
      std::vector<mx::array> prelude_blocks;
      bool have_prelude = false;
      mx::array bank_partial = empty_array();
      int bank_offset = 0;
      std::vector<mx::array> bank_blocks;
      mx::array messages = empty_array();
      bool have_messages = false;
      const int core_start = config.text.loop.core_start;
      const int core_end = config.text.loop.core_end;
      const bool looped = config.text.loop.num_passes > 0 &&
                          core_start > 0 && core_end > core_start;

      for (size_t visit = 0; visit < schedule.size(); ++visit) {
        const int layer = schedule[visit].first;
        const int pass = schedule[visit].second;
        if (looped && layer == core_start) {
          if (!have_prelude) {
            prelude_h = h;
            prelude_blocks = blocks;
            have_prelude = true;
          } else {
            bank_partial = unit_rms(mx::astype(h, mx::float32));
            bank_offset = static_cast<int>(prelude_blocks.size()) + 1;
            bank_blocks = blocks;
            h = prelude_h;
            blocks = prelude_blocks;
            have_messages = true;
          }
        }
        if (have_messages && pass > 0 && layer >= core_start &&
            layer < core_end) {
          const LayerWeights &lw = layers[static_cast<size_t>(layer)];
          if (lw.loop_message_query.size() != 0)
            messages = message_bank(bank_blocks, bank_partial, bank_offset,
                                    lw.loop_message_query);
        } else {
          have_messages = false;
        }
        const mx::array *msg =
            (have_messages && pass > 0 && layer >= core_start &&
             layer < core_end)
                ? &messages
                : nullptr;
        h = run_layer(layers[static_cast<size_t>(layer)], h, blocks,
                      visits[visit], msg);
        if (visit == 0) {
          if (const char *dd = std::getenv("ZEROMOE_MLX_DUMP_DIR"); dd && *dd)
            mx::save(std::string(dd) + "/cpp_layer0_out.npy", h);
        }
        if (debug && (visit < 3 || visit == schedule.size() - 1)) {
          char name[64];
          std::snprintf(name, sizeof(name), "visit_%zu_layer_%d", visit, layer);
          check(name, h);
        }
        if ((visit + 1) % 12 == 0)
          mx::clear_cache();
      }

      mx::array h_n = unit_rms(mx::astype(h, mx::float32));
      mx::array final_mix = attn_res_mix(blocks, h_n, final_query,
                                         config.text.hidden_size);
      final_mix = mx::reshape(slice_axis(final_mix, 2, 0, 1),
                              shape_of({1, static_cast<int64_t>(tokens.size()),
                                        config.text.hidden_size}));
      check("final_mix", final_mix);
      mx::array normed = mx::astype(
          mx::fast::rms_norm(final_mix, final_norm,
                             config.text.rms_norm_eps),
          mx::bfloat16);
      check("final_norm", normed);
      mx::array all = mx::astype(qmatmul(normed, lm_head), mx::float32);
      check("logits_raw", all);
      if (config.text.final_logit_softcapping != 0.0f) {
        const float cap = config.text.final_logit_softcapping;
        all = mx::tanh(all / scalar(cap)) * scalar(cap);
      }
      const int vocab = std::min(config.text.unpadded_vocab_size,
                                 config.text.vocab_size);
      all = mx::contiguous(slice_axis(all, 2, 0, vocab));
      mx::array last = mx::reshape(
          slice_axis(all, 1, static_cast<int>(tokens.size()) - 1,
                     static_cast<int>(tokens.size())),
          shape_of({static_cast<int64_t>(vocab)}));
      mx::eval(last);
      mx::synchronize();
      const float *data = last.data<float>();
      logits.assign(data, data + vocab);
      if (std::getenv("ZEROMOE_MLX_DEBUG")) {
        float lo = std::numeric_limits<float>::infinity();
        float hi = -std::numeric_limits<float>::infinity();
        int arg = 0;
        size_t bad = 0;
        for (int i = 0; i < vocab; ++i) {
          const float v = data[i];
          if (!std::isfinite(v))
            ++bad;
          if (v < lo)
            lo = v;
          if (v > hi) {
            hi = v;
            arg = i;
          }
        }
        std::fprintf(stderr,
                     "[MLX-DBG] logits min=%g max=%g argmax=%d nonfinite=%zu\n",
                     lo, hi, arg, bad);
      }
      position += static_cast<int>(tokens.size());
      return true;
    } catch (const std::exception &e) {
      error = e.what();
      return false;
    }
  }

  void reset() {
    init_visits();
    position = 0;
  }
};

MlxInkling2::MlxInkling2() : impl_(std::make_unique<Impl>()) {}
MlxInkling2::~MlxInkling2() = default;

bool MlxInkling2::load(const std::string &model_dir,
                       const MlxSessionOptions &options, std::string &error) {
  if (!config_.load(model_dir, error))
    return false;
  if (!tokenizer_.load(model_dir, error))
    return false;
  impl_->config = config_;
  impl_->options = options;
  if (!impl_->store.open(model_dir, error))
    return false;
  impl_->build_schedule();
  impl_->build_plan();
  plan_ = impl_->plan;
  if (!impl_->load_dense(error))
    return false;
  impl_->init_visits();
  impl_->position = 0;
  impl_->experts = std::make_unique<ExpertCache>(
      impl_->store, impl_->config, impl_->plan.expert_cache_bytes);
  position_ = 0;
  mx::set_cache_limit(256ull << 20);
  if (options.verbose) {
    std::fprintf(stderr,
                 "[MLX] %s: dense %.2f GiB, expert store %.2f GiB, "
                 "state %.2f GiB, workspace %.2f GiB\n",
                 options.verbose ? "plan" : "", impl_->plan.dense_bytes / 1073741824.0,
                 impl_->plan.expert_bytes_on_disk / 1073741824.0,
                 impl_->plan.state_bytes / 1073741824.0,
                 impl_->plan.workspace_bytes / 1073741824.0);
    std::fprintf(stderr,
                 "[MLX] unified budget %.2f GiB (recommended %.2f GiB), "
                 "expert cache %.2f GiB\n",
                 impl_->plan.budget / 1073741824.0,
                 impl_->plan.recommended_working_set / 1073741824.0,
                 impl_->plan.expert_cache_bytes / 1073741824.0);
  }
  return true;
}

bool MlxInkling2::forward(const std::vector<int> &tokens,
                          std::vector<float> &logits, std::string &error) {
  const bool ok = impl_->run(tokens, logits, error);
  if (ok)
    position_ = impl_->position;
  return ok;
}

void MlxInkling2::reset() {
  impl_->reset();
  position_ = 0;
}

int MlxInkling2::sample(const std::vector<float> &logits,
                        const MlxSamplingOptions &options) const {
  if (logits.empty())
    return 0;
  if (options.temperature <= 0.0f) {
    int best = 0;
    for (int i = 1; i < static_cast<int>(logits.size()); ++i)
      if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)])
        best = i;
    return best;
  }
  std::mt19937_64 rng(options.seed);
  std::vector<double> probs(logits.size());
  const double inv_t = 1.0 / static_cast<double>(options.temperature);
  double max_logit = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < logits.size(); ++i) {
    probs[i] = static_cast<double>(logits[i]) * inv_t;
    max_logit = std::max(max_logit, probs[i]);
  }
  double total = 0.0;
  for (auto &p : probs) {
    p = std::exp(p - max_logit);
    total += p;
  }
  if (!(total > 0.0))
    return 0;
  for (auto &p : probs)
    p /= total;
  if (options.top_p > 0.0f && options.top_p < 1.0f) {
    std::vector<size_t> order(probs.size());
    for (size_t i = 0; i < order.size(); ++i)
      order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return probs[a] > probs[b]; });
    double cumulative = 0.0;
    size_t keep = order.size();
    for (size_t i = 0; i < order.size(); ++i) {
      cumulative += probs[order[i]];
      if (cumulative >= options.top_p) {
        keep = i + 1;
        break;
      }
    }
    double kept_total = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      kept_total += probs[order[i]];
    }
    std::fill(probs.begin(), probs.end(), 0.0);
    for (size_t i = 0; i < keep; ++i)
      probs[order[i]] = probs[order[i]] / kept_total;
  }
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  const double target = dist(rng);
  double cumulative = 0.0;
  for (size_t i = 0; i < probs.size(); ++i) {
    cumulative += probs[i];
    if (target <= cumulative)
      return static_cast<int>(i);
  }
  return static_cast<int>(probs.size()) - 1;
}

MlxInkling2::Stats MlxInkling2::stats() const {
  Stats out;
  if (impl_ && impl_->experts) {
    out.expert_hits = impl_->experts->hits;
    out.expert_misses = impl_->experts->misses;
    out.expert_evictions = impl_->experts->evictions;
    out.resident_expert_bytes = impl_->experts->resident_bytes;
    out.resident_experts = impl_->experts->entries.size();
  }
  return out;
}

} // namespace zeromoe::mlx
