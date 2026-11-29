#pragma once

#include "gguf_loader.hpp"
#include "quant_table.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

inline int32_t inkling2_relative_position(int64_t query, int64_t key, int32_t extent) {
  if (query < 0 || key < 0 || key > query) return extent;
  const int64_t distance = query - key;
  return distance < extent ? int32_t(distance) : extent;
}

// Default cap on tokens per prefill graph batch. Shared by the adapter's
// max_prefill_tokens and the sliding-window ring sizing, which must agree: a
// ring of n_swa + batch rows has to hold a whole batch plus its window.
constexpr int inkling2_default_prefill_batch = 1024;

// Position held by cell `cell` of a ring that has had `written` tokens appended
// in order. Cells fill linearly until the ring wraps, then the newest token is
// at cell written % ring and positions decrease with each cell. A cell that was
// never written maps to a negative position.
inline int64_t inkling2_ring_position(int64_t written, int64_t ring, int64_t cell) {
  if (ring <= 0 || cell < 0 || cell >= ring) return -1;
  const int64_t head = written % ring;
  const int64_t age = (head - 1 - cell) % ring;
  return written - 1 - (age < 0 ? age + ring : age);
}

inline bool inkling2_uses_mapped_experts(const GGUFFile &file) {
  const auto arch = file.kv_string.find("general.architecture");
  return arch != file.kv_string.end() && arch->second == "inkling2";
}

inline bool inkling2_is_expert_weight(const std::string &name) {
  return name.starts_with("blk.") &&
         (name.ends_with(".ffn_gate_up_exps.weight") ||
          name.ends_with(".ffn_down_exps.weight"));
}

// Mirrors the physical-layer geometry in llama.cpp's inkling2 tensor loader.
inline bool configure_inkling2(const GGUFFile &file, ArchitectureConfig &c,
                               std::string &reason) {
  reason.clear();
  auto fail = [&](const std::string &s) { reason = s; return false; };
  const auto arch = file.kv_string.find("general.architecture");
  const bool looped = arch != file.kv_string.end() && arch->second == "inkling2_loop";
  if (!looped && !inkling2_uses_mapped_experts(file))
    return fail("expected general.architecture=inkling2 or inkling2_loop");
  if (c.hidden <= 0 || c.n_layers <= 0 || c.n_layers > 512 || c.head_dim <= 0 ||
      c.v_head != c.head_dim || c.n_experts <= 0 || c.n_layer_nextn != 0)
    return fail("invalid model, head, or expert dimensions");
  if (file.get_config_int("attention.key_length_swa", c.head_dim) != c.head_dim ||
      file.get_config_int("attention.value_length_swa", c.v_head) != c.v_head)
    return fail("sliding-window head dimensions differ from full attention");
  const auto topks = file.get_config_int_array("expert_used_count");
  if (!topks.empty()) {
    if (topks.size() != size_t(c.n_layers) || topks.front() <= 0 ||
        topks.front() > c.n_experts ||
        !std::all_of(topks.begin(), topks.end(), [&](int64_t n) { return n == topks.front(); }))
      return fail("per-layer expert top-k must be valid and uniform");
    c.topk = int(topks.front());
  }
  if (c.topk <= 0 || c.topk > c.n_experts)
    return fail("invalid expert top-k");

  auto per_layer = [&](const char *key) {
    auto values = file.get_config_int_array(key);
    if (values.empty())
      values.assign(c.n_layers, file.get_config_int(key, 0));
    return values;
  };
  c.inkling_head_counts = per_layer("attention.head_count");
  c.inkling_kv_head_counts = per_layer("attention.head_count_kv");
  c.inkling_ffn_lengths = per_layer("expert_feed_forward_length");
  c.inkling_swa_pattern = file.get_config_int_array("attention.sliding_window_pattern");
  if (c.inkling_head_counts.size() != size_t(c.n_layers) ||
      c.inkling_kv_head_counts.size() != size_t(c.n_layers) ||
      c.inkling_ffn_lengths.size() != size_t(c.n_layers) ||
      c.inkling_swa_pattern.size() != size_t(c.n_layers))
    return fail("per-layer attention and expert metadata must cover every layer");

  c.inkling_loop_start = looped ? file.get_config_int("loop.start", 0) : 0;
  c.inkling_loop_end = looped ? file.get_config_int("loop.end", 0) : 0;
  c.inkling_loop_count = looped ? file.get_config_int("loop.count", 0) : 1;
  c.inkling_loop_gate_rank = looped ? file.get_config_int("loop.gate_rank", 0) : 0;
  c.inkling_loop_varying = looped && file.get_config_int("loop.varying", 0) != 0;
  c.inkling_res_block_size = file.get_config_int("attn_res.block_size", 0);
  c.inkling_shortconv_cache = file.get_config_int("shortconv.l_cache", 0);
  c.inkling_relative_length = file.get_config_int("attention.relative_length", 0);
  c.inkling_relative_extent = file.get_config_int("attention.relative_extent", 0);
  c.sliding_window = file.get_config_int("attention.sliding_window", 0);
  c.inkling_vocab_padded = file.get_config_int("vocab_size", 0);
  c.inkling_vocab_unpadded = file.get_config_int("vocab_size_unpadded", 0);
  c.inkling_qk_clip = file.get_config_float("attention.qk_clip", 0.0f);
  c.inkling_relative_clip = file.get_config_float("attention.relative_clip", 0.0f);
  c.inkling_log_scale_floor = file.get_config_int("attention.log_scale_floor", 0);
  c.inkling_log_scale_alpha = file.get_config_float("attention.log_scale_alpha", 0.0f);
  c.inkling_situ_beta = file.get_config_float("activation.situ_beta", 0.0f);
  c.inkling_situ_linear_beta = file.get_config_float("activation.situ_linear_beta", 0.0f);
  c.inkling_expert_weights_scale = file.get_config_float("expert_weights_scale", 0.0f);
  c.inkling_logit_softcap = file.get_config_float("final_logit_softcapping", 0.0f);
  if (c.inkling_res_block_size <= 0 || c.inkling_shortconv_cache < 2 ||
      c.inkling_shortconv_cache > 64 || c.inkling_relative_length <= 0 ||
      c.inkling_relative_extent <= 0 || c.sliding_window <= 0 ||
      c.inkling_log_scale_floor <= 0 || c.inkling_vocab_unpadded <= 0 ||
      c.inkling_vocab_unpadded > c.inkling_vocab_padded)
    return fail("invalid state, attention, or vocabulary metadata");
  if (looped && (c.inkling_loop_start <= 0 ||
                 c.inkling_loop_end <= c.inkling_loop_start || c.inkling_loop_end > c.n_layers ||
                 c.inkling_loop_start % c.inkling_res_block_size ||
                 c.inkling_loop_end % c.inkling_res_block_size ||
                 c.inkling_loop_count < (c.inkling_loop_varying ? 1 : 2) ||
                 c.inkling_loop_gate_rank <= 0))
    return fail("invalid loop metadata");
  if (int64_t(c.n_layers) + int64_t(c.inkling_loop_count - 1) *
                                (c.inkling_loop_end - c.inkling_loop_start) > 512)
    return fail("loop expands beyond the reference's 512 state slots");
  for (float v : {c.eps, c.inkling_qk_clip, c.inkling_relative_clip,
                  c.inkling_situ_beta, c.inkling_situ_linear_beta})
    if (!std::isfinite(v) || v <= 0.0f)
      return fail("normalization, clipping, and activation values must be finite and positive");
  if (!std::isfinite(c.inkling_log_scale_alpha) || c.inkling_log_scale_alpha < 0 ||
      !std::isfinite(c.inkling_expert_weights_scale) ||
      !std::isfinite(c.inkling_logit_softcap))
    return fail("invalid attention, expert, or output scale");

  auto shape = [&](const std::string &name, const std::vector<uint64_t> &expected) {
    const auto it = file.tensors.find(name);
    if (it == file.tensors.end()) {
      reason = "missing or incorrectly shaped tensor: " + name;
      return false;
    }
    const auto *type = zeromoe::quant::find(static_cast<uint32_t>(it->second.type));
    if (!type || it->second.shape.empty() || it->second.shape.front() % type->block != 0) {
      reason = "unsupported tensor type or row layout: " + name;
      return false;
    }
    const auto &actual = it->second.shape;
    for (size_t i = 0; i < std::max(actual.size(), expected.size()); ++i)
      if ((i < actual.size() ? actual[i] : 1) !=
          (i < expected.size() ? expected[i] : 1)) {
        reason = "missing or incorrectly shaped tensor: " + name;
        return false;
      }
    return true;
  };
  const uint64_t d = c.hidden, v = c.inkling_vocab_padded, e = c.n_experts;
  const uint64_t hd = c.head_dim, conv = c.inkling_shortconv_cache;
  const uint64_t rel = c.inkling_relative_length, rank = c.inkling_loop_gate_rank;
  if (!shape("token_embd.weight", {d, v}) || !shape("token_embd_norm.weight", {d}) ||
      !shape("output.weight", {d, v}) || !shape("output_norm.weight", {d}) ||
      !shape("output_res_query.weight", {d}))
    return false;
  for (int l = 0; l < c.n_layers; ++l) {
    const int64_t h = c.inkling_head_counts[l], kv = c.inkling_kv_head_counts[l];
    const int64_t ff = c.inkling_ffn_lengths[l], swa = c.inkling_swa_pattern[l];
    if (h <= 0 || kv <= 0 || h > std::numeric_limits<int>::max() ||
        kv > std::numeric_limits<int>::max() || h % kv || ff <= 0 ||
        ff > std::numeric_limits<int>::max() || (swa != 0 && swa != 1))
      return fail("invalid attention or expert geometry at layer " + std::to_string(l));
    const uint64_t nh = h, nk = kv, nf = ff;
    const uint64_t channels = 2 * hd * nk + 2 * d;
    if (channels > UINT32_MAX / uint64_t(c.inkling_shortconv_cache - 1))
      return fail("convolution state is too large at layer " + std::to_string(l));
    const uint64_t extent = swa ? c.sliding_window : c.inkling_relative_extent;
    const std::string p = "blk." + std::to_string(l) + ".";
    if (!shape(p + "attn_q.weight", {d, hd * nh}) ||
        !shape(p + "attn_k.weight", {d, hd * nk}) ||
        !shape(p + "attn_v.weight", {d, hd * nk}) ||
        !shape(p + "attn_output.weight", {hd * nh, d}) ||
        !shape(p + "attn_gate.weight", {d, hd * nh}) ||
        !shape(p + "attn_q_clip.weight", {hd, nh}) ||
        !shape(p + "attn_sink_proj.weight", {d, nh}) ||
        !shape(p + "attn_rel.weight", {d, rel * nh}) ||
        !shape(p + "attn_rel_bias.weight", {rel, extent}) ||
        !shape(p + "attn_rel_clip.weight", {rel, nh}) ||
        !shape(p + "attn_k_conv.weight", {conv, hd * nk}) ||
        !shape(p + "attn_v_conv.weight", {conv, hd * nk}) ||
        !shape(p + "attn_post_conv.weight", {conv, d}) ||
        !shape(p + "ffn_post_conv.weight", {conv, d}) ||
        !shape(p + "ffn_norm.weight", {d}) ||
        !shape(p + "ffn_res_query.weight", {d}) ||
        !shape(p + "ffn_gate_inp.weight", {d, e}) ||
        !shape(p + "ffn_gate_up_exps.weight", {d, 2 * nf, e}) ||
        !shape(p + "ffn_down_exps.weight", {nf, d, e}))
      return false;
    if (swa) {
      if (!shape(p + "attn_norm.weight", {d})) return false;
    } else if (!shape(p + "attn_q_inp_norm.weight", {d}) ||
               !shape(p + "attn_k_inp_norm.weight", {d}) ||
               !shape(p + "attn_v_inp_norm.weight", {d}) ||
               !shape(p + "attn_k_conv_proj.weight", {d, conv * nk}) ||
               !shape(p + "attn_v_conv_proj.weight", {d, conv * nk})) return false;
    if (l > 0 && !shape(p + "attn_res_query.weight", {d, swa ? 1u : 3u}))
      return false;
    for (const char *suffix : {"exp_probs_b.bias", "ffn_gate_up_exps.scale", "ffn_down_exps.scale"})
      if (file.tensors.count(p + suffix) && !shape(p + suffix, {e})) return false;
    if (l >= c.inkling_loop_start && l < c.inkling_loop_end) {
      if (!shape(p + "loop_msg_query.weight", {d, 4})) return false;
      for (const char *ctrl : {"q", "k", "v", "ffn"}) {
        const std::string prefix = p + "loop_" + ctrl + "_ctrl_";
        if (!shape(prefix + "down.weight", {2 * d, rank}) ||
            !shape(prefix + "gain.weight", {rank, d}) ||
            !shape(prefix + "forget.weight", {rank, d})) return false;
      }
    }
  }
  c.n_heads = int(c.inkling_head_counts.front());
  c.n_head_kv = int(c.inkling_kv_head_counts.front());
  c.moe_inter = int(c.inkling_ffn_lengths.front());
  c.vocab = c.inkling_vocab_unpadded;
  c.first_dense = 0;
  return true;
}
