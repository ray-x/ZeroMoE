#include "spec_tokens.hpp"

#include "engine.hpp"
#include "kquant_dequant.hpp"

bool spec_embed_token(const StreamingEngine &engine, int token, float *out) {
  const auto &c = engine.model_file.architecture_config;
  auto it = engine.resident_layers.find("token_embd.weight");
  if (it == engine.resident_layers.end() || !it->second.host_ptr || token < 0 || token >= c.vocab)
    return false;
  const int rb = row_bytes(it->second.meta.type, c.hidden);
  return rb > 0 && dequant_row(it->second.meta.type, it->second.host_ptr + (int64_t)token * rb, out, c.hidden);
}

bool spec_emit_token(std::vector<int> &sequence, int token, int eos_id, const MtpEmitFn &emit) {
  if (token < 0) return false;
  sequence.push_back(token);
  if (emit && !emit(token)) return false;
  return token != eos_id;
}
