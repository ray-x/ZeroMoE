#include "spec_tokens.hpp"

#include "engine.hpp"
#include "kquant_dequant.hpp"

#include <fstream>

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

bool spec_load_follow(const std::string &path, int min_tokens, std::vector<int> &out, std::string &error) {
  out.clear();
  if (path.empty()) return true;
  std::ifstream in(path);
  if (!in) {
    error = "ZEROMOE_TEACHER_FORCE_TOKEN_FILE: cannot read " + path;
    return false;
  }
  int id = 0;
  while (in >> id) {
    out.push_back(id);
    if (in.peek() == ',') in.get();
  }
  if (int(out.size()) < min_tokens) {
    error = "ZEROMOE_TEACHER_FORCE_TOKEN_FILE: " + path + " holds " + std::to_string(out.size()) +
            " ids, fewer than the " + std::to_string(min_tokens) + " requested";
    return false;
  }
  return true;
}

void spec_dump_tokens(const std::string &path, const std::vector<int> &tokens) {
  if (path.empty()) return;
  std::ofstream out(path, std::ios::trunc);
  for (int id : tokens) out << id << '\n';
}
