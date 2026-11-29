#include "inkling2_attention.hpp"
#include "inkling2_inputs.hpp"
#include "inkling2_layer.hpp"
#include "inkling2_moe.hpp"
#include "inkling2_spec.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
struct TensorRef {
  std::string type;
  int64_t ne[4]{};
  size_t nb[4]{};
  std::vector<uint8_t> bytes;
};

TensorRef read_reference(const std::filesystem::path &dir, const std::string &name) {
  const auto base = dir / ("frame-0-" + name + "-0");
  std::ifstream meta(base.string() + ".meta"), bin(base.string() + ".bin", std::ios::binary);
  if (!meta || !bin) throw std::runtime_error("missing teacher trace: " + name);
  TensorRef r;
  std::string key, value;
  meta >> key >> value >> key;
  if (key == "op") meta >> value >> key;
  meta >> r.type >> key;
  for (auto &x : r.ne) meta >> x;
  meta >> key;
  for (auto &x : r.nb) meta >> x;
  size_t bytes = 0;
  meta >> key >> bytes;
  if (!meta || bytes > (64u << 20)) throw std::runtime_error("invalid trace metadata: " + name);
  r.bytes.resize(bytes);
  bin.read(reinterpret_cast<char *>(r.bytes.data()), bytes);
  if (!bin) throw std::runtime_error("short trace read: " + name);
  return r;
}

void compare(const std::filesystem::path &dir, const std::string &name,
             ggml_tensor *tensor, bool &ok) {
  const TensorRef ref = read_reference(dir, name);
  if (ref.type != ggml_type_name(tensor->type))
    throw std::runtime_error("tensor type differs: " + name);
  for (int i = 0; i < 4; ++i)
    if (ref.ne[i] != tensor->ne[i]) throw std::runtime_error("tensor shape differs: " + name);
  std::vector<uint8_t> data(ggml_nbytes(tensor));
  ggml_backend_tensor_get(tensor, data.data(), 0, data.size());
  double sum_err = 0, sum_ref = 0, sum_test = 0, dot = 0, max_abs = 0;
  size_t different = 0;
  for (int64_t i3 = 0; i3 < ref.ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < ref.ne[2]; ++i2)
      for (int64_t i1 = 0; i1 < ref.ne[1]; ++i1)
        for (int64_t i0 = 0; i0 < ref.ne[0]; ++i0) {
          size_t a = i0 * tensor->nb[0] + i1 * tensor->nb[1] + i2 * tensor->nb[2] + i3 * tensor->nb[3];
          size_t b = i0 * ref.nb[0] + i1 * ref.nb[1] + i2 * ref.nb[2] + i3 * ref.nb[3];
          const size_t elem_size = ggml_element_size(tensor);
          if (a + elem_size > data.size() || b + elem_size > ref.bytes.size())
            throw std::runtime_error("invalid tensor stride: " + name);
          if (tensor->type == GGML_TYPE_I32) {
            int32_t x, y;
            std::memcpy(&x, data.data() + a, 4); std::memcpy(&y, ref.bytes.data() + b, 4);
            different += x != y;
          } else {
            float x, y;
            if (tensor->type == GGML_TYPE_F16) {
              ggml_fp16_t x16, y16;
              std::memcpy(&x16, data.data() + a, 2); std::memcpy(&y16, ref.bytes.data() + b, 2);
              x = ggml_fp16_to_fp32(x16); y = ggml_fp16_to_fp32(y16);
            } else {
              std::memcpy(&x, data.data() + a, 4); std::memcpy(&y, ref.bytes.data() + b, 4);
            }
            if (x == y && std::isinf(x)) continue;
            if (!std::isfinite(x) || !std::isfinite(y))
              throw std::runtime_error("non-finite teacher comparison: " + name);
            const double error = double(x) - y;
            sum_err += error * error; sum_ref += double(y) * y; sum_test += double(x) * x;
            dot += double(x) * y; max_abs = std::max(max_abs, std::abs(error));
          }
        }
  if (tensor->type == GGML_TYPE_I32) {
    std::printf("%-26s mismatched=%zu\n", name.c_str(), different);
    ok &= different == 0;
  } else {
    const double rel = std::sqrt(sum_err / std::max(sum_ref, 1e-30));
    const double cosine = dot / std::sqrt(std::max(sum_ref * sum_test, 1e-30));
    std::printf("%-26s relative_rms=%.8g max_abs=%.8g cosine=%.9f\n",
                name.c_str(), rel, max_abs, cosine);
    ok &= rel < 1e-3;
  }
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: inkling2_layer0_reference MODEL TEACHER_TRACE_DIR\n");
    return 2;
  }
  try {
    GGUFFile file;
    if (!file.load_header(argv[1]) || !file.enable_mmap()) throw std::runtime_error("GGUF load failed");
    ArchitectureConfig c;
    c.hidden = file.get_config_int("embedding_length");
    c.n_layers = file.get_config_int("block_count");
    c.head_dim = file.get_config_int("attention.key_length");
    c.v_head = file.get_config_int("attention.value_length");
    c.n_experts = file.get_config_int("expert_count");
    c.topk = file.get_config_int("expert_used_count");
    c.eps = file.get_config_float("attention.layer_norm_rms_epsilon");
    std::string reason;
    if (!configure_inkling2(file, c, reason)) throw std::runtime_error(reason);
    const int d = c.hidden, hd = c.head_dim, heads = c.inkling_head_counts[0];
    const int kv_heads = c.inkling_kv_head_counts[0], capacity = 256;
    if (!c.inkling_swa_pattern[0]) throw std::runtime_error("layer zero is not sliding attention");
    ggml_context *ctx = ggml_init({32 << 20, nullptr, true});
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!ctx || !cpu) throw std::runtime_error("ggml initialization failed");
    ggml_backend_cpu_set_n_threads(cpu, 8);
    ggml_cgraph *graph = ggml_new_graph_custom(ctx, 8192, false);
    std::unordered_map<std::string, ggml_tensor *> weights;
    const std::vector<std::string> names = {
        "token_embd_norm.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
        "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.attn_gate.weight",
        "blk.0.attn_q_clip.weight", "blk.0.attn_sink_proj.weight", "blk.0.attn_rel.weight",
        "blk.0.attn_rel_bias.weight", "blk.0.attn_rel_clip.weight", "blk.0.attn_k_conv.weight",
        "blk.0.attn_v_conv.weight", "blk.0.attn_post_conv.weight", "blk.0.ffn_post_conv.weight",
        "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight", "blk.0.ffn_res_query.weight",
        "blk.0.ffn_gate_inp.weight", "blk.0.exp_probs_b.bias", "blk.0.ffn_gate_up_exps.weight",
        "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_up_exps.scale", "blk.0.ffn_down_exps.scale"};
    for (const auto &name : names) {
      const auto it = file.tensors.find(name);
      if (it == file.tensors.end()) throw std::runtime_error("missing weight: " + name);
      int64_t shape[4] = {1, 1, 1, 1};
      for (size_t i = 0; i < it->second.shape.size(); ++i) shape[i] = it->second.shape[i];
      auto *t = ggml_new_tensor(ctx, static_cast<ggml_type>(it->second.type),
                                int(it->second.shape.size()), shape);
      weights.emplace(name, t);
    }
    auto get = [&](const char *name) { return weights.at(std::string("blk.0.") + name); };
    auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 1);
    auto *history = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 2 * hd * kv_heads + 2 * d, 1);
    auto *key_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hd, capacity * kv_heads);
    auto *value_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hd, capacity * kv_heads);
    auto *indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kv_heads);
    auto *positions = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, capacity, 1);
    auto *mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, capacity, 1, 1, 1);
    inkling2::LayerWeights w;
    w.q=get("attn_q.weight"); w.k=get("attn_k.weight"); w.v=get("attn_v.weight");
    w.output=get("attn_output.weight"); w.gate=get("attn_gate.weight");
    w.q_clip=get("attn_q_clip.weight"); w.relative=get("attn_rel.weight");
    w.relative_clip=get("attn_rel_clip.weight"); w.sink=get("attn_sink_proj.weight");
    w.k_conv=get("attn_k_conv.weight"); w.v_conv=get("attn_v_conv.weight");
    w.attn_conv=get("attn_post_conv.weight"); w.ffn_conv=get("ffn_post_conv.weight");
    w.attn_norm=get("attn_norm.weight"); w.ffn_norm=get("ffn_norm.weight");
    w.ffn_res_query=get("ffn_res_query.weight");
    inkling2::LayerConfig lc;
    lc.physical=0; lc.heads=heads; lc.kv_heads=kv_heads; lc.head_dim=hd;
    lc.res_block_size=c.inkling_res_block_size; lc.hidden=d; lc.tokens=1; lc.sliding=true;
    lc.eps=c.eps; lc.qk_clip=c.inkling_qk_clip; lc.relative_clip=c.inkling_relative_clip;
    moe_routed::ExpertWeights ew;
    ew.gate_up=get("ffn_gate_up_exps.weight"); ew.down=get("ffn_down_exps.weight");
    std::unordered_map<std::string, ggml_tensor *> traces;
    inkling2::LayerHooks hooks;
    hooks.trace = [&](const char *name, ggml_tensor *t) {
      traces[name] = t;
      ggml_build_forward_expand(graph, t);
    };
    hooks.store_conv = [&](ggml_tensor *last, int64_t offset) {
      auto *dst = ggml_view_3d(ctx, history, 3, last->ne[1], 1,
                               history->nb[1], history->nb[2], offset * history->nb[1]);
      ggml_build_forward_expand(graph, ggml_cpy(ctx, last, dst));
    };
    hooks.attention = [&](ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                          ggml_tensor *r, ggml_tensor *s) {
      inkling2::AttentionNodes nodes;
      auto *attn = inkling2::attention(ctx, graph, q, k, v, r, s, get("attn_rel_bias.weight"),
                                       positions, mask, key_cache, value_cache, indices,
                                       heads, kv_heads, hd, capacity, 1, &nodes);
      traces["kq_b"] = nodes.bias;
      traces["mask"] = nodes.mask;
      traces["kqv"] = nodes.output;
      return attn;
    };
    hooks.moe = [&](ggml_tensor *x) {
      auto result = inkling2::moe(ctx, graph, x, get("ffn_gate_inp.weight"),
                                  get("exp_probs_b.bias"), ew, get("ffn_gate_up_exps.scale"),
                                  get("ffn_down_exps.scale"), c.n_experts, c.topk, 1,
                                  c.inkling_expert_weights_scale, c.inkling_situ_beta,
                                  c.inkling_situ_linear_beta);
      traces["logits"] = result.logits; traces["probs"] = result.probabilities;
      traces["ids"] = result.ids; traces["weights"] = result.weights;
      traces["gate_up"] = result.ffn.gate_up; traces["gate"] = result.ffn.gate;
      traces["up"] = result.ffn.up; traces["situ"] = result.ffn.act;
      traces["down"] = result.ffn.down;
      return result.output;
    };
    std::vector<ggml_tensor *> blocks;
    auto *out = inkling2::layer(ctx, inkling2::token_input(ctx, input, weights.at("token_embd_norm.weight"), c.eps),
                                 blocks, nullptr, history, nullptr, lc, w, hooks);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buffer) throw std::runtime_error("graph allocation failed");
    ggml_backend_buffer_clear(buffer, 0);
    for (const auto &entry : weights) {
      const auto &meta = file.tensors.at(entry.first);
      const auto *data = file.mmap_bytes(meta, meta.offset, ggml_nbytes(entry.second));
      if (!data) throw std::runtime_error("cannot map weight: " + entry.first);
      ggml_backend_tensor_set(entry.second, data, 0, ggml_nbytes(entry.second));
    }
    const auto embedding = read_reference(argv[2], "embd");
    if (embedding.type != "f32" || embedding.bytes.size() != size_t(d) * sizeof(float))
      throw std::runtime_error("invalid teacher embedding");
    ggml_backend_tensor_set(input, embedding.bytes.data(), 0, embedding.bytes.size());
    std::vector<int32_t> row(kv_heads), distance(capacity);
    std::vector<float> masks(capacity);
    if (!inkling2::attention_inputs(0, 1, capacity, c.sliding_window,
                                    c.sliding_window, kv_heads, row, distance, masks))
      throw std::runtime_error("invalid attention inputs");
    ggml_backend_tensor_set(indices, row.data(), 0, row.size() * sizeof(int32_t));
    ggml_backend_tensor_set(positions, distance.data(), 0, distance.size() * sizeof(int32_t));
    ggml_backend_tensor_set(mask, masks.data(), 0, masks.size() * sizeof(float));
    if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("layer graph execution failed");
    bool ok = true;
    for (const auto &[ref, local] : std::vector<std::pair<std::string, std::string>>{
             {"Qcur-0", "q"}, {"Kcur-0", "k"}, {"Vcur-0", "v"}, {"Rcur-0", "relative"},
             {"kq_b-0", "kq_b"},
             {"kq_mask_rel_pos-0", "mask"}, {"kqv_out-0", "kqv"},
             {"ffn_inp-0", "pre_moe"}, {"ffn_moe_logits-0", "logits"},
             {"ffn_moe_probs-0", "probs"}, {"ffn_moe_topk-0", "ids"},
             {"ffn_moe_weights_scaled-0", "weights"}, {"ffn_moe_gate_up-0", "gate_up"},
             {"ffn_moe_gate-0", "gate"}, {"ffn_moe_up-0", "up"},
             {"ffn_moe_situ-0", "situ"}, {"ffn_moe_down-0", "down"},
             {"ffn_out-0", "ffn_out"}})
      compare(argv[2], ref, traces.at(local), ok);
    compare(argv[2], "l_out-0", out, ok);
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(cpu);
    ggml_free(ctx);
    if (!ok) throw std::runtime_error("layer-zero reference comparison failed");
    std::puts("PASS: layer zero matches teacher trace");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
