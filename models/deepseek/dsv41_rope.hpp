#pragma once

#include <cmath>

namespace dsv41_rope {

// llama.cpp's DeepSeek-V4.1 graph cancels ggml YaRN's built-in magnitude.
inline float ggml_attn_factor(float ext_factor, float freq_scale) {
  return ext_factor == 0.0f
             ? 1.0f
             : 1.0f / (1.0f + 0.1f * std::log(1.0f / freq_scale));
}

// The host V4 helper divides its argument by the YaRN magnitude instead.
inline float host_attn_factor(float ext_factor, float freq_scale) {
  return ext_factor == 0.0f
             ? 1.0f
             : 1.0f + 0.1f * std::log(1.0f / freq_scale);
}

} // namespace dsv41_rope
