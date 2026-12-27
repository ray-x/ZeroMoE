#pragma once

// NemoChonk (GGUF general.architecture = "nemochonk"; Mistral 5 Flash): metadata and
// tensor-topology validation. Reference: llama.cpp 80ca635e1, src/models/nemochonk.cpp
// (load_arch_hparams / load_arch_tensors).
//
// Every layer has an attention-type block: recurrent GDP (gated delta product,
// attention.head_count_kv = 0) or MQA with a sparse-attention indexer. A layer's feed-forward is
// dense, routed MoE in a latent space, or absent.

#include "gguf_loader.hpp"
#include "quant_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

// Tokens per prefill graph batch when the user sets none; llama.cpp's default --ubatch-size.
constexpr int nemochonk_default_prefill_batch = 512;

enum class NemoChonkFfn : uint8_t { None, Dense, Moe };

struct NemoChonkSpec {
  static constexpr int streams = 3;      // hyper_connection.count
  static constexpr int householder = 3;  // delta updates per token
  static constexpr int conv = 4;         // ssm.conv_kernel
  static constexpr int state = 128;      // ssm.state_size
  static constexpr int value = 64;       // ssm.inner_size / ssm.group_count
  static constexpr float relu_clamp = 16.0f;
  int groups = 0;  // ssm.group_count
  int latent = 0;  // moe_latent_size
  int indexer_heads = 0, indexer_dim = 0, indexer_top_k = 0;
  float norm_eps = 0.0f;  // attention.layer_norm_epsilon (indexer norms)
  float decay_min = 0.0f;
  std::vector<uint8_t> recurrent;  // per layer
  std::vector<NemoChonkFfn> ffn;   // per layer

  int conv_channels() const { return groups * (state + householder * (state + value)); }
  bool moe(int l) const {
    return l >= 0 && size_t(l) < ffn.size() && ffn[size_t(l)] == NemoChonkFfn::Moe;
  }
  int moe_layers() const { return int(std::count(ffn.begin(), ffn.end(), NemoChonkFfn::Moe)); }
};

// KV cells the graph attends to once `written` cells are filled: llama.cpp's
// min(cache size, max(256, pad(used, 256))).
inline int nemochonk_active_kv(int64_t written, int capacity) {
  const int64_t padded = std::max<int64_t>(256, ((written + 255) / 256) * 256);
  return int(std::min<int64_t>(capacity, padded));
}

// Validates the file and fills `s`; sets the ArchitectureConfig fields that the generic loader
// cannot read from per-layer arrays (first_dense, moe_inter, dense_inter, n_head_kv, vocab).
inline bool configure_nemochonk(const GGUFFile &file, ArchitectureConfig &c, NemoChonkSpec &s,
                                std::string &reason) {
  reason.clear();
  s = {};
  auto fail = [&](const std::string &why) {
    reason = why;
    return false;
  };
  const auto arch = file.kv_string.find("general.architecture");
  if (arch == file.kv_string.end() || arch->second != "nemochonk")
    return fail("expected general.architecture=nemochonk");
  if (c.hidden <= 0 || c.n_layers <= 0 || c.n_heads <= 0 || c.head_dim <= 0 || c.n_experts <= 0 ||
      c.topk <= 0 || c.topk > c.n_experts || c.n_layer_nextn != 0)
    return fail("invalid model, head, or expert dimensions (an MTP draft GGUF is not supported)");
  if (file.get_config_int("attention.value_length", c.head_dim) != c.head_dim)
    return fail("equal key and value head sizes are required");
  c.v_head = c.head_dim;

  s.groups = file.get_config_int("ssm.group_count", 0);
  s.latent = file.get_config_int("moe_latent_size", 0);
  s.indexer_heads = file.get_config_int("attention.indexer.head_count", 0);
  s.indexer_dim = file.get_config_int("attention.indexer.key_length", 0);
  s.indexer_top_k = file.get_config_int("attention.indexer.top_k", 0);
  s.norm_eps = file.get_config_float("attention.layer_norm_epsilon", 0.0f);
  s.decay_min = file.get_config_float("ssm.decay_min", 0.0f);
  const auto bias = file.kv_string.find("nemochonk.router_bias_space");
  if (bias == file.kv_string.end() || bias->second != "logit")
    return fail("only router_bias_space=logit is supported");
  if (file.get_config_int("hyper_connection.count", 0) != s.streams ||
      file.get_config_int("ssm.conv_kernel", 0) != s.conv ||
      file.get_config_int("ssm.state_size", 0) != s.state || s.groups <= 0 || s.groups > 256 ||
      file.get_config_int("ssm.time_step_rank", 0) != s.groups ||
      file.get_config_int("ssm.inner_size", 0) != s.value * s.groups)
    return fail("unsupported hyper-connection or recurrent-state configuration");
  if (file.get_config_int("expert_gating_func", 0) != 2 ||
      file.get_config_int("expert_shared_count", 0) != 1 ||
      file.get_config_int("expert_group_count", 0) > 1)
    return fail("the router must be sigmoid-gated, ungrouped, with one shared expert");
  if (s.latent <= 0 || s.indexer_heads <= 0 || s.indexer_dim <= 0 || s.indexer_top_k <= 0)
    return fail("invalid latent or indexer dimensions");
  if (s.indexer_heads % 4 != 0 ||
      s.indexer_dim != 128)  // the CUDA indexer kernel, run in passes of 4 heads
    return fail("the indexer needs a multiple of 4 heads of 128");
  if (!std::isfinite(c.eps) || c.eps <= 0 || !std::isfinite(s.norm_eps) || s.norm_eps <= 0 ||
      !std::isfinite(c.expert_weights_scale) || !std::isfinite(s.decay_min) || s.decay_min > 0)
    return fail("invalid normalization epsilon, expert scale, or decay limit");

  const auto kv_heads = file.get_config_int_array("attention.head_count_kv");
  const auto ff = file.get_config_int_array("feed_forward_length");
  const auto ff_exp = file.get_config_int_array("expert_feed_forward_length");
  if (kv_heads.size() != size_t(c.n_layers) || ff.size() != size_t(c.n_layers) ||
      ff_exp.size() != size_t(c.n_layers))
    return fail(
        "head_count_kv, feed_forward_length and expert_feed_forward_length must cover every layer");

  // Quantized files may store trailing dimensions of 1; they do not count.
  const auto dims = [](std::vector<uint64_t> shape) {
    while (shape.size() > 1 && shape.back() == 1) shape.pop_back();
    return shape;
  };
  auto shape = [&](const std::string &name, const std::vector<uint64_t> &expected) {
    const auto it = file.tensors.find(name);
    if (it == file.tensors.end() || dims(it->second.shape) != dims(expected)) {
      reason = "missing or incorrectly shaped tensor: " + name;
      return false;
    }
    const auto *type = zeromoe::quant::find(static_cast<uint32_t>(it->second.type));
    if (!type || expected.front() % type->block != 0) {
      reason = "unsupported tensor type or row layout: " + name;
      return false;
    }
    return true;
  };
  size_t used = 0;
  struct Expect {
    std::string name;
    std::vector<uint64_t> dims;
  };
  auto all = [&](const std::string &prefix, const std::vector<Expect> &list) {
    for (const auto &e : list)
      if (!shape(prefix + e.name, e.dims)) return false;
    used += list.size();
    return true;
  };

  const auto embd = file.tensors.find("token_embd.weight");
  if (embd == file.tensors.end() || dims(embd->second.shape).size() != 2)
    return fail("missing or incorrectly shaped tensor: token_embd.weight");
  const uint64_t d = c.hidden, v = embd->second.shape[1], st = s.streams, h = s.groups,
                 r = s.householder;
  const uint64_t qh = uint64_t(c.n_heads) * c.head_dim, hd = c.head_dim, e = c.n_experts,
                 lat = s.latent;
  const uint64_t gq = h * s.state, gv = h * s.value, ih = s.indexer_heads, id = s.indexer_dim;
  if (!all("", {{"token_embd.weight", {d, v}},
                {"output.weight", {d, v}},
                {"output_norm.weight", {d}},
                {"hc_head_read.weight", {st}}}))
    return false;

  int first_moe = -1, expert_ff = 0, dense_ff = 0;
  for (int l = 0; l < c.n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    if (kv_heads[l] != 0 && kv_heads[l] != 1)
      return fail("unsupported KV head count at layer " + std::to_string(l));
    if (ff[l] < 0 || ff_exp[l] < 0 || (ff[l] > 0 && ff_exp[l] > 0))
      return fail("invalid feed-forward widths at layer " + std::to_string(l));
    const bool recurrent = kv_heads[l] == 0;
    s.recurrent.push_back(recurrent);
    s.ffn.push_back(ff_exp[l] > 0 ? NemoChonkFfn::Moe
                    : ff[l] > 0   ? NemoChonkFfn::Dense
                                  : NemoChonkFfn::None);
    if (!all(p, {{"attn_norm.weight", {d}},
                 {"hc_attn_read.weight", {st}},
                 {"hc_attn_write.weight", {st}},
                 {"hc_attn_mix.weight", {st, st}}}))
      return false;
    if (recurrent) {
      if (!all(p, {{"attn_q.weight", {d, gq}},
                   {"attn_k.weight", {d, gq * r}},
                   {"attn_v.weight", {d, gv * r}},
                   {"attn_output.weight", {gv, d}},
                   {"attn_gate.weight", {d, gv}},
                   {"ssm_conv1d.weight", {uint64_t(s.conv), uint64_t(s.conv_channels())}},
                   {"ssm_alpha.weight", {d, h}},
                   {"ssm_beta.weight", {d, h * r}},
                   {"ssm_a.weight", {h}},
                   {"ssm_dt.bias", {h}},
                   {"ssm_norm.weight", {gv}}}))
        return false;
    } else if (!all(p, {{"attn_q.weight", {d, qh}},
                        {"attn_k.weight", {d, hd}},
                        {"attn_v.weight", {d, hd}},
                        {"attn_output.weight", {qh, d}},
                        {"indexer.q_norm.weight", {d}},
                        {"indexer.q_norm.bias", {d}},
                        {"indexer.k_norm.weight", {id}},
                        {"indexer.k_norm.bias", {id}},
                        {"indexer.attn_q_b.weight", {d, id * ih}},
                        {"indexer.attn_k.weight", {d, id}},
                        {"indexer.proj.weight", {d, ih}}})) {
      return false;
    }
    if (s.ffn.back() == NemoChonkFfn::None) continue;
    if (!all(p, {{"ffn_norm.weight", {d}},
                 {"hc_ffn_read.weight", {st}},
                 {"hc_ffn_write.weight", {st}},
                 {"hc_ffn_mix.weight", {st, st}}}))
      return false;
    if (s.ffn.back() == NemoChonkFfn::Dense) {
      const uint64_t w = uint64_t(ff[l]);
      if (!all(p, {{"ffn_up.weight", {d, w}}, {"ffn_down.weight", {w, d}}})) return false;
      dense_ff = int(w);
      continue;
    }
    if (expert_ff && expert_ff != ff_exp[l])
      return fail("expert width must be the same in every MoE layer");
    expert_ff = int(ff_exp[l]);
    if (first_moe < 0) first_moe = l;
    const uint64_t w = uint64_t(expert_ff);
    if (!all(p, {{"hc_moe_read.weight", {st}},
                 {"ffn_pre_exp_norm.weight", {d}},
                 {"ffn_gate_inp.weight", {d, e}},
                 {"exp_probs_b.bias", {e}},
                 {"ffn_latent_down.weight", {d, lat}},
                 {"ffn_latent_up.weight", {lat, d}},
                 {"ffn_routed_norm.weight", {lat}},
                 {"ffn_up_exps.weight", {lat, w, e}},
                 {"ffn_down_exps.weight", {w, lat, e}},
                 {"ffn_up_shexp.weight", {d, w}},
                 {"ffn_down_shexp.weight", {w, d}}}))
      return false;
  }
  if (first_moe < 0) return fail("the model has no routed MoE layer");
  // A tensor the graph does not read would silently change the model.
  if (file.tensors.size() != used)
    return fail("unexpected extra tensors: found " + std::to_string(file.tensors.size()) +
                ", the graph uses " + std::to_string(used));
  c.n_head_kv = 1;
  c.first_dense = first_moe;
  c.moe_inter = expert_ff;
  c.dense_inter = dense_ff;
  c.vocab = int(v);
  return true;
}
