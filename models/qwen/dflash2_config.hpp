// dflash2_config.hpp -- metadata and topology of a DFlash 2 block-diffusion
// speculative-decoding drafter (arch "dflash", DFlash2 variant: dynamic conv +
// candidate selector). Parsing and validation only: no weight allocation.
//
// Reference: llama.cpp src/models/dflash.cpp (build_dflash2_conv,
// build_dflash2_selector, llama_model_dflash::load_arch_tensors) at 8baabd53.
// Tensor shapes are listed innermost first, exactly as GGUFTensor::shape stores
// them, so they can be compared directly.
//
// Two variants share general.architecture = "dflash":
//   * DSpark (DeepSeek-V4 backbone): markov_w1/w2 + conf_proj, no conv/selector.
//   * DFlash2 (Qwen3 backbone, this file): conv projections per block plus a
//     rank-R selector with predecessor/successor tables over the vocabulary.
// Both are gated on their own tensor sets so a file can never be half-read.
#pragma once

#include "gguf_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace zeromoe::dflash2 {

struct Config {
  int n_layer = 0;              // dflash.block_count (draft stages)
  int n_embd = 0;               // dflash.embedding_length (== target width)
  int ffn_len = 0;              // dflash.feed_forward_length
  int n_head = 0, n_head_kv = 0;
  int key_len = 0, value_len = 0;   // per-head dims (q/k norm widths)
  float rope_base = 0.0f, rms_eps = 0.0f;
  int swa = 0;                  // sliding-window length of the draft attention
  bool causal = false;          // block is causal (llama.cpp requires it)
  int block_size = 0;           // tokens drafted per pass (anchor + slots)
  int conv_kernel = 0, conv_group = 0;  // dynamic conv (kernel 2, group 16)
  int selector_rank = 0, selector_top_k = 0;
  int n_vocab = 0;              // selector table rows (target vocabulary)
  std::vector<int> target_layers;  // target layer INPUTS whose hidden states feed fc
};

namespace detail {
inline bool get_num(const GGUFFile &f, const std::string &key, double &out) {
  if (auto it = f.kv_uint.find(key); it != f.kv_uint.end()) { out = (double)it->second; return true; }
  if (auto it = f.kv_int.find(key); it != f.kv_int.end()) { out = (double)it->second; return true; }
  if (auto it = f.kv_float.find(key); it != f.kv_float.end()) { out = (double)it->second; return true; }
  return false;
}
inline bool get_int(const GGUFFile &f, const std::string &key, int &out, bool required = true) {
  double v = 0.0;
  if (!get_num(f, key, v)) return !required;
  out = static_cast<int>(v);
  return true;
}
}  // namespace detail

// Parses the dflash.* metadata of a DFlash 2 draft. Returns false with `err` set
// on a missing/invalid key or on a DSpark-shaped file (markov head present).
inline bool parse_config(const GGUFFile &f, Config &c, std::string &err) {
  auto arch = f.kv_string.find("general.architecture");
  if (arch == f.kv_string.end() || arch->second != "dflash") {
    err = "general.architecture is not 'dflash'";
    return false;
  }
  if (!detail::get_int(f, "dflash.block_count", c.n_layer) ||
      !detail::get_int(f, "dflash.embedding_length", c.n_embd) ||
      !detail::get_int(f, "dflash.feed_forward_length", c.ffn_len) ||
      !detail::get_int(f, "dflash.attention.head_count", c.n_head) ||
      !detail::get_int(f, "dflash.attention.head_count_kv", c.n_head_kv) ||
      !detail::get_int(f, "dflash.attention.key_length", c.key_len) ||
      !detail::get_int(f, "dflash.attention.value_length", c.value_len) ||
      !detail::get_int(f, "dflash.block_size", c.block_size) ||
      !detail::get_int(f, "dflash.conv_kernel_size", c.conv_kernel) ||
      !detail::get_int(f, "dflash.conv_group_size", c.conv_group) ||
      !detail::get_int(f, "dflash.selector_rank", c.selector_rank) ||
      !detail::get_int(f, "dflash.selector_top_k", c.selector_top_k) ||
      !detail::get_int(f, "dflash.attention.sliding_window", c.swa)) {
    err = "missing or invalid dflash.* metadata (DFlash2 needs block/conv/selector keys)";
    return false;
  }
  double causal = 0.0;
  if (detail::get_num(f, "dflash.attention.causal", causal)) c.causal = causal != 0.0;
  double rope = 0.0, eps = 0.0;
  if (!detail::get_num(f, "dflash.rope.freq_base", rope) ||
      !detail::get_num(f, "dflash.attention.layer_norm_rms_epsilon", eps)) {
    err = "missing dflash rope/rms metadata";
    return false;
  }
  c.rope_base = static_cast<float>(rope);
  c.rms_eps = static_cast<float>(eps);

  auto tl = f.kv_arr_int.find("dflash.target_layers");
  if (tl == f.kv_arr_int.end() || tl->second.empty()) {
    err = "DFlash2 needs dflash.target_layers (target layer inputs feeding fc)";
    return false;
  }
  c.target_layers.assign(tl->second.begin(), tl->second.end());

  if (c.n_layer <= 0 || c.n_embd <= 0 || c.ffn_len <= 0 || c.n_head <= 0 ||
      c.n_head_kv <= 0 || c.n_head % c.n_head_kv != 0 || c.key_len <= 0 ||
      c.block_size < 2 || c.swa <= 0 || !c.causal || c.conv_kernel <= 0 ||
      c.conv_group <= 0 || c.selector_rank <= 0 || c.selector_top_k <= 0) {
    err = "inconsistent dflash hyper-parameters";
    return false;
  }
  if (c.n_embd % c.conv_group != 0) {
    err = "DFlash2 hidden size must be divisible by conv_group_size";
    return false;
  }
  if (c.n_embd < c.selector_top_k * (c.selector_top_k + 1)) {
    err = "DFlash2 hidden size is too small for the selector lattice";
    return false;
  }
  if (c.target_layers.size() != 5) {
    err = "DFlash2 expects 5 target layers, got " + std::to_string(c.target_layers.size());
    return false;
  }
  return true;
}

// Checks every tensor the block graph needs, with the exact shapes of the
// published Qwen4-35B-A3B DFlash 2 drafter, and fills n_vocab from the selector
// tables. Returns false with `err` naming the first mismatch.
inline bool validate_tensors(const GGUFFile &f, Config &c, std::string &err) {
  auto find = [&](const std::string &name, const std::vector<uint64_t> &shape,
                  const GGUFTensor *&t) {
    auto it = f.tensors.find(name);
    if (it == f.tensors.end()) { err = "missing tensor " + name; return false; }
    t = &it->second;
    if (t->shape != shape) {
      err = "tensor " + name + " has an unexpected shape";
      return false;
    }
    return true;
  };
  // A DSpark file must not be accepted here.
  if (f.tensors.count("markov_w1.weight")) {
    err = "this is a DSpark draft (markov head), not DFlash2";
    return false;
  }

  const uint64_t D = static_cast<uint64_t>(c.n_embd);
  const uint64_t F = static_cast<uint64_t>(c.ffn_len);
  const uint64_t H = static_cast<uint64_t>(c.n_head);
  const uint64_t HKV = static_cast<uint64_t>(c.n_head_kv);
  const uint64_t hd = static_cast<uint64_t>(c.key_len);
  const uint64_t k = static_cast<uint64_t>(c.conv_kernel);
  const uint64_t g = static_cast<uint64_t>(c.conv_group);
  const uint64_t ng = D / g;                  // conv groups
  const uint64_t proj = ng * k * 2;           // conv kernel + base coefficients
  const uint64_t rank = static_cast<uint64_t>(c.selector_rank);

  const GGUFTensor *t = nullptr;
  for (int il = 0; il < c.n_layer; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    if (!find(p + "attn_norm.weight", {D}, t) ||
        !find(p + "ffn_norm.weight", {D}, t) ||
        !find(p + "attn_q.weight", {D, H * hd}, t) ||
        !find(p + "attn_k.weight", {D, HKV * hd}, t) ||
        !find(p + "attn_v.weight", {D, HKV * hd}, t) ||
        !find(p + "attn_output.weight", {H * hd, D}, t) ||
        !find(p + "attn_q_norm.weight", {hd}, t) ||
        !find(p + "attn_k_norm.weight", {hd}, t) ||
        !find(p + "attn_conv_proj.weight", {D, proj}, t) ||
        !find(p + "attn_conv_base", {D, k, 2}, t) ||
        !find(p + "ffn_gate.weight", {D, F}, t) ||
        !find(p + "ffn_up.weight", {D, F}, t) ||
        !find(p + "ffn_down.weight", {F, D}, t) ||
        !find(p + "ffn_conv_proj.weight", {D, proj}, t) ||
        !find(p + "ffn_conv_base", {D, k, 2}, t))
      return false;
  }
  const uint64_t nt = static_cast<uint64_t>(c.target_layers.size());
  if (!find("fc.weight", {nt * D, D}, t) || !find("enc.output_norm.weight", {D}, t) ||
      !find("output_norm.weight", {D}, t) ||
      !find("selector_hidden.weight", {D, rank}, t))
    return false;
  auto prev = f.tensors.find("selector_predecessor.weight");
  if (prev == f.tensors.end() || prev->second.shape.size() != 2) {
    err = "missing selector_predecessor.weight";
    return false;
  }
  c.n_vocab = static_cast<int>(prev->second.shape[1]);
  if (!find("selector_successor.weight", {rank, static_cast<uint64_t>(c.n_vocab)}, t))
    return false;
  return true;
}

}  // namespace zeromoe::dflash2
