#pragma once

#include "inkling2_graph_ops.hpp"

#include <array>
#include <functional>

namespace inkling2 {

struct LoopControlWeights {
  std::array<ggml_tensor *, 4> down{}, gain{}, forget{};
};

struct LayerWeights {
  ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr, *output = nullptr, *gate = nullptr;
  ggml_tensor *q_clip = nullptr, *relative = nullptr, *relative_clip = nullptr, *sink = nullptr;
  ggml_tensor *k_conv = nullptr, *v_conv = nullptr, *attn_conv = nullptr, *ffn_conv = nullptr;
  ggml_tensor *k_conv_proj = nullptr, *v_conv_proj = nullptr;
  ggml_tensor *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *v_norm = nullptr;
  ggml_tensor *attn_res_query = nullptr, *ffn_res_query = nullptr, *ffn_norm = nullptr;
  LoopControlWeights control;
};

struct LayerConfig {
  int physical = 0, heads = 0, kv_heads = 0, head_dim = 0, res_block_size = 0;
  int64_t hidden = 0, tokens = 0;
  bool sliding = false;
  float eps = 0, qk_clip = 0, relative_clip = 0;
};

struct LayerHooks {
  std::function<void(ggml_tensor *, int64_t)> store_conv;
  std::function<ggml_tensor *(ggml_tensor *, ggml_tensor *, ggml_tensor *,
                              ggml_tensor *, ggml_tensor *)> attention;
  std::function<ggml_tensor *(ggml_tensor *)> moe;
  std::function<void(const char *, ggml_tensor *)> trace;
  // places a tensor in the graph now (ggml_build_forward_expand)
  std::function<void(ggml_tensor *)> expand;
  MixCache *mix_cache = nullptr;
};

inline ggml_tensor *layer(ggml_context *ctx, ggml_tensor *cur,
                          std::vector<ggml_tensor *> &blocks, ggml_tensor *messages,
                          ggml_tensor *history, ggml_tensor *tau,
                          const LayerConfig &c, const LayerWeights &w,
                          const LayerHooks &hooks) {
  auto norm = [&](ggml_tensor *x, ggml_tensor *weight) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, c.eps), weight);
  };
  auto message = [&](int i) { return mix_row(ctx, messages, i, c.hidden, c.tokens); };
  auto expand = [&](ggml_tensor *tensor) {
    if (hooks.expand) hooks.expand(tensor);
    return tensor;
  };
  MixCache local_cache;
  MixCache *cache = hooks.mix_cache ? hooks.mix_cache : &local_cache;
  auto trace = [&](const char *name, ggml_tensor *tensor) {
    if (hooks.trace) hooks.trace(name, tensor);
  };
  auto conv = [&](ggml_tensor *x, ggml_tensor *weight, ggml_tensor *dynamic,
                  int64_t offset) {
    ConvOrder order;
    order.expand = hooks.expand;
    order.store = [&](ggml_tensor *last) { hooks.store_conv(last, offset); };
    return convolve(ctx, x, weight, dynamic, history, offset, c.tokens, 1, order).output;
  };

  ggml_tensor *input = cur;
  ggml_tensor *inputs[3] = {cur, cur, cur};
  if (w.attn_res_query) {
    ggml_tensor *mixed = mix(ctx, blocks, cur, w.attn_res_query, c.hidden, c.tokens, cache);
    for (int j = 0; j < 3; ++j)
      inputs[j] = mix_row(ctx, mixed, c.sliding ? 0 : j, c.hidden, c.tokens);
  }
  if (messages)
    for (int j = 0; j < 3; ++j)
      inputs[j] = control(ctx, inputs[j], message(j), w.control.down[j],
                          w.control.gain[j], w.control.forget[j]);
  if (c.sliding && messages) {
    for (auto &x : inputs) x = norm(x, w.attn_norm);
  } else if (c.sliding) {
    inputs[0] = norm(inputs[0], w.attn_norm);
    inputs[1] = inputs[2] = inputs[0];
  } else {
    inputs[0] = norm(inputs[0], w.q_norm);
    inputs[1] = norm(inputs[1], w.k_norm);
    inputs[2] = norm(inputs[2], w.v_norm);
  }

  const int64_t kv_width = int64_t(c.head_dim) * c.kv_heads;
  trace("q_input", inputs[0]);
  trace("k_input", inputs[1]);
  trace("v_input", inputs[2]);
  ggml_tensor *q = ggml_mul_mat(ctx, w.q, inputs[0]);
  trace("q_proj", q);
  ggml_tensor *kproj = ggml_mul_mat(ctx, w.k, inputs[1]);
  ggml_tensor *kdyn = c.sliding ? nullptr : ggml_mul_mat(ctx, w.k_conv_proj, inputs[1]);
  trace("k_proj", kproj);
  if (kdyn) trace("k_dynamic", kdyn);
  ggml_tensor *k = conv(kproj, w.k_conv, kdyn, 0);
  ggml_tensor *vproj = ggml_mul_mat(ctx, w.v, inputs[2]);
  ggml_tensor *vdyn = c.sliding ? nullptr : ggml_mul_mat(ctx, w.v_conv_proj, inputs[2]);
  trace("v_proj", vproj);
  if (vdyn) trace("v_dynamic", vdyn);
  ggml_tensor *v = conv(vproj, w.v_conv, vdyn, kv_width);
  trace("k_conv_out", k); trace("v_conv_out", v);
  ggml_tensor *relative = ggml_mul_mat(ctx, w.relative, inputs[0]);
  q = clip(ctx, ggml_reshape_3d(ctx, q, c.head_dim, c.heads, c.tokens), w.q_clip, c.qk_clip);
  k = clip(ctx, ggml_reshape_3d(ctx, k, c.head_dim, c.kv_heads, c.tokens), nullptr, c.qk_clip);
  v = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, v, c.head_dim, c.kv_heads, c.tokens), c.eps);
  relative = clip(ctx, ggml_reshape_3d(ctx, relative, w.relative_clip->ne[0], c.heads, c.tokens),
                  w.relative_clip, c.relative_clip);
  if (!c.sliding) {
    q = ggml_mul(ctx, q, tau);
    relative = ggml_mul(ctx, relative, tau);
  }
  trace("q", q); trace("k", k); trace("v", v); trace("relative", relative);
  ggml_tensor *sink = ggml_mul_mat(ctx, w.sink, inputs[0]);
  cur = hooks.attention(q, k, v, relative, sink);
  cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, ggml_mul_mat(ctx, w.gate, inputs[0])));
  cur = conv(ggml_mul_mat(ctx, w.output, cur), w.attn_conv, nullptr, 2 * kv_width);
  trace("attention_out", cur);

  if (c.physical % c.res_block_size == 0) blocks.push_back(input);
  else cur = expand(ggml_add(ctx, input, cur));
  ggml_tensor *ffn_input = cur;
  trace("pre_moe", ffn_input);
  cur = ggml_reshape_2d(ctx, mix(ctx, blocks, cur, w.ffn_res_query, c.hidden, c.tokens, cache),
                        c.hidden, c.tokens);
  if (messages)
    cur = control(ctx, cur, message(3), w.control.down[3], w.control.gain[3], w.control.forget[3]);
  cur = norm(cur, w.ffn_norm);
  trace("router_input", cur);
  cur = conv(hooks.moe(cur), w.ffn_conv, nullptr, 2 * kv_width + c.hidden);
  trace("ffn_out", cur);
  return expand(ggml_add(ctx, ffn_input, cur));
}

} // namespace inkling2
