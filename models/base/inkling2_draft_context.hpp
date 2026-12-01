#pragma once

#include "ggml.h"
#include "inkling2_draft_weights.hpp"

namespace inkling2 {

inline constexpr int small_draft_head_dim = 128;
inline constexpr int small_draft_kv_heads = 8;
inline constexpr float small_draft_rms_eps = 1e-6f;
inline constexpr float small_draft_rope_base = 1000000.0f;

// Executable reference: llama.cpp d01a4ebff, src/models/dspark.cpp,
// mix_target_features. The input has one contiguous hidden vector per tap,
// in checkpoint order, for each target token.
inline ggml_tensor *small_draft_mix_context(ggml_context *ctx, ggml_tensor *features,
                                            ggml_tensor *fuse, int row, ggml_tensor *norm) {
  constexpr auto hidden = SmallDraftCheckpoint::hidden;
  constexpr int64_t taps = SmallDraftCheckpoint::target_layers.size();
  const int64_t tokens = features->ne[1];
  auto *weights = ggml_view_1d(ctx, fuse, taps, row * fuse->nb[1]);
  weights = ggml_soft_max(ctx, ggml_cast(ctx, weights, GGML_TYPE_F32));
  auto *x = ggml_reshape_3d(ctx, features, hidden, taps, tokens);
  x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
  x = ggml_sum_rows(ctx, ggml_mul(ctx, x, weights));
  x = ggml_reshape_2d(ctx, x, hidden, tokens);
  return ggml_mul(ctx, ggml_rms_norm(ctx, x, small_draft_rms_eps),
                  ggml_cast(ctx, norm, GGML_TYPE_F32));
}

struct SmallDraftContextKV {
  ggml_tensor *key;
  ggml_tensor *value;
};

// The context projections use their own weights and key norm. Values are
// stored directly and only the keys receive rotary position encoding.
inline SmallDraftContextKV small_draft_project_context(
    ggml_context *ctx, ggml_tensor *mixed, ggml_tensor *positions,
    ggml_tensor *key_weight, ggml_tensor *value_weight, ggml_tensor *key_norm) {
  const auto project = [&](ggml_tensor *weight) {
    return ggml_reshape_3d(ctx, ggml_mul_mat(ctx, weight, mixed),
                           small_draft_head_dim, small_draft_kv_heads, mixed->ne[1]);
  };
  auto *key = ggml_mul(ctx, ggml_rms_norm(ctx, project(key_weight), small_draft_rms_eps),
                       ggml_cast(ctx, key_norm, GGML_TYPE_F32));
  key = ggml_rope_ext(ctx, key, positions, nullptr, small_draft_head_dim,
                      GGML_ROPE_TYPE_NEOX, 0, small_draft_rope_base, 1.0f,
                      0.0f, 1.0f, 0.0f, 0.0f);
  return {key, project(value_weight)};
}

struct SmallDraftContext {
  std::array<SmallDraftContextKV, SmallDraftCheckpoint::layers> layers;
  ggml_tensor *markov_features;
};

inline SmallDraftContext small_draft_build_context(
    ggml_context *ctx, ggml_tensor *features, ggml_tensor *positions,
    const SmallDraftWeights &weights) {
  SmallDraftContext output{};
  auto *fuse = weights.at("fuse_weight");
  for (int layer = 0; layer < SmallDraftCheckpoint::layers; ++layer) {
    const auto prefix = "layers." + std::to_string(layer) + ".";
    auto *mixed = small_draft_mix_context(ctx, features, fuse, layer,
                                          weights.at(prefix + "dflare_norm.weight"));
    output.layers[layer] = small_draft_project_context(
        ctx, mixed, positions, weights.at(prefix + "self_attn.k_proj_ctx.weight"),
        weights.at(prefix + "self_attn.v_proj_ctx.weight"),
        weights.at(prefix + "self_attn.k_norm_ctx.weight"));
  }
  output.markov_features = small_draft_mix_context(
      ctx, features, fuse, SmallDraftCheckpoint::layers,
      weights.at("markov_head.dflare_norm.weight"));
  return output;
}

} // namespace inkling2
