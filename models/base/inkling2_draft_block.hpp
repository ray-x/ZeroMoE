#pragma once

#include "inkling2_draft_context.hpp"

namespace inkling2 {

// Executable reference: llama.cpp d01a4ebff, src/models/dflash.cpp,
// graph_base::build_decode. The caller supplies normalized target anchor
// embeddings and masks padded to 256 keys, with unused keys masked out.
inline ggml_tensor *small_draft_build_block(
    ggml_context *ctx, ggml_tensor *anchor, ggml_tensor *positions,
    ggml_tensor *local_mask, ggml_tensor *full_mask,
    const SmallDraftContext &history, const SmallDraftWeights &weights) {
  constexpr int heads = 48;
  constexpr int dim = small_draft_head_dim;
  constexpr int kv_heads = small_draft_kv_heads;
  constexpr int hidden = SmallDraftCheckpoint::hidden;
  constexpr int rows = SmallDraftCheckpoint::block_size;
  const auto norm = [&](ggml_tensor *input, const std::string &name) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, input, small_draft_rms_eps),
                    ggml_cast(ctx, weights.at(name), GGML_TYPE_F32));
  };
  auto *masks = ggml_repeat_4d(ctx, ggml_cast(ctx, weights.at("mask_embed"), GGML_TYPE_F32),
                               hidden, rows - 1, 1, 1);
  auto *x = ggml_concat(ctx, anchor, masks, 1);
  for (int layer = 0; layer < SmallDraftCheckpoint::layers; ++layer) {
    const auto prefix = "layers." + std::to_string(layer) + ".";
    const auto attn = prefix + "self_attn.";
    auto *input = norm(x, prefix + "input_layernorm.weight");
    const auto project = [&](const char *name, int count) {
      return ggml_reshape_3d(ctx, ggml_mul_mat(ctx, weights.at(attn + name), input),
                             dim, count, rows);
    };
    const auto rope = [&](ggml_tensor *t) {
      return ggml_rope_ext(ctx, t, positions, nullptr, dim, GGML_ROPE_TYPE_NEOX,
                           0, small_draft_rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };
    auto *q = rope(norm(project("q_proj.weight", heads), attn + "q_norm.weight"));
    auto *k = rope(norm(project("k_proj.weight", kv_heads), attn + "k_norm.weight"));
    auto *v = project("v_proj.weight", kv_heads);
    const auto &prior = history.layers[layer];
    const auto append = [&](ggml_tensor *old_rows, ggml_tensor *new_rows) {
      auto *joined = ggml_concat(ctx, old_rows, new_rows, 2);
      auto *ordered = ggml_cont(ctx, ggml_permute(ctx, joined, 0, 2, 1, 3));
      const int64_t padded = ((ordered->ne[1] + 255) / 256) * 256;
      if (padded != ordered->ne[1])
        ordered = ggml_pad(ctx, ordered, 0, padded - ordered->ne[1], 0, 0);
      return ggml_cast(ctx, ordered, GGML_TYPE_F16);
    };
    auto *mask = layer == 2 ? full_mask : local_mask;
    auto *attention = ggml_flash_attn_ext(
        ctx, ggml_permute(ctx, q, 0, 2, 1, 3), append(prior.key, k),
        append(prior.value, v), mask, 0.08838834764831845f, 0.0f, 0.0f);
    ggml_prec_set_acc(attention, GGML_PREC_F32);
    auto *projected = ggml_mul_mat(ctx, weights.at(attn + "o_proj.weight"),
                                   ggml_reshape_2d(ctx, attention, heads * dim, rows));
    auto *residual = ggml_add(ctx, projected, x);
    auto *ffn = norm(residual, prefix + "post_attention_layernorm.weight");
    const auto mlp = prefix + "mlp.";
    auto *gate = ggml_mul_mat(ctx, weights.at(mlp + "gate_proj.weight"), ffn);
    auto *up = ggml_mul_mat(ctx, weights.at(mlp + "up_proj.weight"), ffn);
    auto *down = ggml_mul_mat(ctx, weights.at(mlp + "down_proj.weight"),
                              ggml_mul(ctx, ggml_silu(ctx, gate), up));
    x = ggml_add(ctx, down, residual);
  }
  return norm(x, "norm.weight");
}

} // namespace inkling2
