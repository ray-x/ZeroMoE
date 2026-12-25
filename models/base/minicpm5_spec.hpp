#pragma once

// MiniCPM5 MoE (GGUF general.architecture = "minicpm5_moe"): metadata and tensor-topology validation.
// Reference: llama.cpp a48159cd9, src/models/minicpm5-moe.cpp (load_arch_hparams / load_arch_tensors).

#include "gguf_loader.hpp"
#include "quant_table.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

// Tokens per prefill graph batch when the user sets none; llama.cpp's default --ubatch-size.
constexpr int minicpm5_default_prefill_batch = 512;

// KV cells the graph attends to once `written` cells are filled: llama.cpp's
// min(cache size, max(256, pad(used, 256))).
inline int minicpm5_active_kv(int64_t written, int capacity) {
  const int64_t padded = std::max<int64_t>(256, ((written + 255) / 256) * 256);
  return int(std::min<int64_t>(capacity, padded));
}

inline bool configure_minicpm5(const GGUFFile &file, ArchitectureConfig &c, std::string &reason) {
  reason.clear();
  auto fail = [&](const std::string &s) { reason = s; return false; };
  const auto arch = file.kv_string.find("general.architecture");
  if (arch == file.kv_string.end() || arch->second != "minicpm5_moe")
    return fail("expected general.architecture=minicpm5_moe");
  if (c.hidden <= 0 || c.n_layers <= 0 || c.n_heads <= 0 || c.n_head_kv <= 0 || c.head_dim <= 0 ||
      c.n_heads % c.n_head_kv || c.n_experts <= 0 || c.topk <= 0 || c.topk > c.n_experts ||
      c.moe_inter <= 0 || c.first_dense < 0 || c.first_dense >= c.n_layers || c.n_layer_nextn != 0)
    return fail("invalid model, head, or expert dimensions");
  if (c.v_head != c.head_dim)
    return fail("MiniCPM5 MoE requires equal key and value head sizes");
  if (file.get_config_int("rope.dimension_count", c.head_dim) != c.head_dim || c.head_dim % 2)
    return fail("partial RoPE is not part of this architecture");
  const auto scaling = file.kv_string.find("minicpm5_moe.rope.scaling.type");
  if (scaling != file.kv_string.end() && scaling->second != "none")
    return fail("RoPE scaling is not supported: " + scaling->second);
  const float base = file.get_config_float("rope.freq_base", 0.0f);
  const float scale = file.get_config_float("expert_weights_scale", 0.0f);
  if (!std::isfinite(base) || base <= 0 || !std::isfinite(c.eps) || c.eps <= 0 || !std::isfinite(scale))
    return fail("invalid RoPE base, normalization epsilon, or expert scale");
  const int gating = file.get_config_int("expert_gating_func", 0);
  if (gating != 0 && gating != 2)
    return fail("only the sigmoid router is supported");
  if (file.get_config_int("expert_group_count", 0) > 1)
    return fail("grouped expert selection is not supported");
  const int shared = file.get_config_int("expert_shared_count", 0);
  if (shared < 0) return fail("invalid shared expert count");

  auto shape = [&](const std::string &name, const std::vector<uint64_t> &expected) {
    const auto it = file.tensors.find(name);
    if (it == file.tensors.end() || it->second.shape != expected) {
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
  const auto embd = file.tensors.find("token_embd.weight");
  if (embd == file.tensors.end() || embd->second.shape.size() != 2)
    return fail("missing or incorrectly shaped tensor: token_embd.weight");
  const uint64_t d = c.hidden, v = embd->second.shape[1], e = c.n_experts, ff = c.moe_inter;
  const uint64_t q = uint64_t(c.n_heads) * c.head_dim, kv = uint64_t(c.n_head_kv) * c.head_dim;
  size_t expected_tensors = 3;
  // A tied head (no output.weight) is valid for the architecture but untested here, so it is rejected.
  if (!shape("token_embd.weight", {d, v}) || !shape("output_norm.weight", {d}) || !shape("output.weight", {d, v}))
    return false;
  for (int l = 0; l < c.n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    if (!shape(p + "attn_norm.weight", {d}) || !shape(p + "ffn_norm.weight", {d}) ||
        !shape(p + "attn_q.weight", {d, q}) || !shape(p + "attn_k.weight", {d, kv}) ||
        !shape(p + "attn_v.weight", {d, kv}) || !shape(p + "attn_gate.weight", {d, q}) ||
        !shape(p + "attn_output.weight", {q, d}))
      return false;
    expected_tensors += 7;
    if (l < c.first_dense) {
      const uint64_t dense = c.dense_inter;
      if (!dense || !shape(p + "ffn_gate.weight", {d, dense}) || !shape(p + "ffn_up.weight", {d, dense}) ||
          !shape(p + "ffn_down.weight", {dense, d})) {
        if (reason.empty()) reason = "missing dense feed-forward length";
        return false;
      }
      expected_tensors += 3;
      continue;
    }
    if (!shape(p + "ffn_gate_inp.weight", {d, e}) || !shape(p + "exp_probs_b.bias", {e}) ||
        !shape(p + "ffn_gate_exps.weight", {d, ff, e}) || !shape(p + "ffn_up_exps.weight", {d, ff, e}) ||
        !shape(p + "ffn_down_exps.weight", {ff, d, e}))
      return false;
    expected_tensors += 5;
    if (shared) {
      const uint64_t sh = ff * uint64_t(shared);
      if (!shape(p + "ffn_gate_shexp.weight", {d, sh}) || !shape(p + "ffn_up_shexp.weight", {d, sh}) ||
          !shape(p + "ffn_down_shexp.weight", {sh, d}))
        return false;
      expected_tensors += 3;
    }
  }
  // A tensor the graph does not read (bias, scale, NextN) would silently change the model.
  if (file.tensors.size() != expected_tensors)
    return fail("unexpected extra tensors: found " + std::to_string(file.tensors.size()) + ", the graph uses " +
                std::to_string(expected_tensors));
  c.vocab = int(v);
  return true;
}
