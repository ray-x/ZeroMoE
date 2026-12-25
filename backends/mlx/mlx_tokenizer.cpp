#include "mlx_tokenizer.hpp"

#include "mlx_json.hpp"

#if defined(ZEROMOE_USE_PCRE2)
#include "inkling2_tokenizer.hpp"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace zeromoe::mlx {
namespace {

std::string read_text_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return {};
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

uint32_t utf8_decode(const std::string &s, size_t &i) {
  const auto b0 = static_cast<unsigned char>(s[i]);
  if (b0 < 0x80) {
    ++i;
    return b0;
  }
  int extra = 0;
  uint32_t code = 0;
  if ((b0 & 0xE0) == 0xC0) {
    extra = 1;
    code = b0 & 0x1F;
  } else if ((b0 & 0xF0) == 0xE0) {
    extra = 2;
    code = b0 & 0x0F;
  } else if ((b0 & 0xF8) == 0xF0) {
    extra = 3;
    code = b0 & 0x07;
  } else {
    ++i;
    return 0xFFFD;
  }
  if (i + extra >= s.size()) {
    i = s.size();
    return 0xFFFD;
  }
  for (int k = 1; k <= extra; ++k) {
    const auto b = static_cast<unsigned char>(s[i + k]);
    if ((b & 0xC0) != 0x80) {
      ++i;
      return 0xFFFD;
    }
    code = (code << 6) | (b & 0x3F);
  }
  i += extra + 1;
  return code;
}

void append_utf8(std::string &out, uint32_t code) {
  if (code <= 0x7F) {
    out.push_back(static_cast<char>(code));
  } else if (code <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (code >> 6)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  } else if (code <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (code >> 12)));
    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (code >> 18)));
    out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  }
}

std::string pair_key(const std::string &a, const std::string &b) {
  std::string key;
  key.reserve(a.size() + b.size() + 1);
  key.append(a);
  key.push_back('\x1f');
  key.append(b);
  return key;
}

} // namespace

bool MlxTokenizer::start(MlxPretokenizer pretokenizer, std::string &error) {
  loaded_ = false;
  pretokenizer_ = pretokenizer;
#if !defined(ZEROMOE_USE_PCRE2)
  if (pretokenizer != MlxPretokenizer::Inkling2) {
    error = "this model's tokenizer needs a build with libpcre2-8";
    return false;
  }
#else
  (void)error;
#endif
  vocab_.clear();
  id_to_token_.clear();
  merge_rank_.clear();
  added_.clear();
  special_ids_.clear();
  byte_to_char_.clear();
  char_to_byte_.clear();
  return true;
}

bool MlxTokenizer::load(const std::vector<std::string> &tokens,
                        const std::vector<int> &types,
                        const std::vector<std::string> &merges,
                        MlxPretokenizer pretokenizer, std::string &error) {
  if (!start(pretokenizer, error))
    return false;
  if (tokens.empty() || types.size() != tokens.size() || merges.empty()) {
    error = "the GGUF file has no complete BPE vocabulary";
    return false;
  }
  id_to_token_ = tokens;
  for (size_t i = 0; i < tokens.size(); ++i) {
    // ggml token types: 1 normal, 3 control, 4 user defined, 5 unused.
    if (types[i] == 3 || types[i] == 4) {
      added_.push_back({int(i), tokens[i], types[i] == 3});
      if (types[i] == 3)
        special_ids_[int(i)] = true;
    } else {
      vocab_.emplace(tokens[i], int(i));
    }
  }
  int rank = 0;
  for (const std::string &m : merges)
    if (const auto space = m.find(' ', 1); space != std::string::npos)
      merge_rank_.emplace(pair_key(m.substr(0, space), m.substr(space + 1)), rank++);
  finish();
  return true;
}

bool MlxTokenizer::load(const std::string &model_dir, std::string &error,
                        MlxPretokenizer pretokenizer) {
  if (!start(pretokenizer, error))
    return false;

  const std::string json_path =
      model_dir + (model_dir.empty() || model_dir.back() == '/' ? "" : "/") +
      "tokenizer.json";
  const std::string text = read_text_file(json_path);
  if (text.empty()) {
    error = "cannot read tokenizer.json";
    return false;
  }

  json::Value root;
  try {
    root = json::Parser(text).parse();
  } catch (const std::exception &e) {
    error = std::string("tokenizer.json: ") + e.what();
    return false;
  }
  const json::Value *model = root.find("model");
  if (!model) {
    error = "tokenizer.json has no model";
    return false;
  }
  const json::Value *vocab = model->find("vocab");
  if (!vocab || vocab->type != json::Type::Object) {
    error = "tokenizer.json has no BPE vocab";
    return false;
  }
  int max_id = -1;
  for (const auto &kv : vocab->object_value) {
    if (kv.second.type != json::Type::Number)
      continue;
    const int id = static_cast<int>(kv.second.number_value);
    if (id < 0)
      continue;
    vocab_.emplace(kv.first, id);
    max_id = std::max(max_id, id);
  }
  if (max_id < 0) {
    error = "tokenizer.json BPE vocab is empty";
    return false;
  }
  id_to_token_.assign(static_cast<size_t>(max_id) + 1, std::string{});

  const json::Value *merges = model->find("merges");
  if (merges && merges->type == json::Type::Array) {
    int rank = 0;
    for (const auto &entry : merges->array_value) {
      std::string a, b;
      if (entry.type == json::Type::Array && entry.array_value.size() >= 2 &&
          entry.array_value[0].type == json::Type::String &&
          entry.array_value[1].type == json::Type::String) {
        a = entry.array_value[0].string_value;
        b = entry.array_value[1].string_value;
      } else if (entry.type == json::Type::String) {
        const auto space = entry.string_value.find(' ');
        if (space == std::string::npos)
          continue;
        a = entry.string_value.substr(0, space);
        b = entry.string_value.substr(space + 1);
      } else {
        continue;
      }
      merge_rank_.emplace(pair_key(a, b), rank++);
    }
  }

  const json::Value *added = root.find("added_tokens");
  if (added && added->type == json::Type::Array) {
    for (const auto &entry : added->array_value) {
      if (entry.type != json::Type::Object)
        continue;
      AddedToken token;
      token.id = json::int_or(entry.find("id"), -1);
      const json::Value *content = entry.find("content");
      token.content = content && content->type == json::Type::String
                          ? content->string_value
                          : std::string{};
      token.special = json::bool_or(entry.find("special"), false);
      if (token.id < 0 || token.content.empty())
        continue;
      if (static_cast<size_t>(token.id) >= id_to_token_.size())
        id_to_token_.resize(static_cast<size_t>(token.id) + 1);
      id_to_token_[static_cast<size_t>(token.id)] = token.content;
      if (token.special)
        special_ids_[token.id] = true;
      added_.push_back(std::move(token));
    }
  }
  finish();
  return true;
}

void MlxTokenizer::finish() {
  std::stable_sort(added_.begin(), added_.end(),
                   [](const AddedToken &a, const AddedToken &b) {
                     return a.content.size() > b.content.size();
                   });

  for (const auto &kv : vocab_) {
    const int id = kv.second;
    if (id >= 0 && static_cast<size_t>(id) < id_to_token_.size() &&
        id_to_token_[static_cast<size_t>(id)].empty())
      id_to_token_[static_cast<size_t>(id)] = kv.first;
  }

  // GPT-2 byte-level alphabet: bytes 0..255 map to printable Unicode
  // codepoints; this is the mapping tokenizer.json's ByteLevel pre-tokenizer
  // expects.
  std::vector<int> bytes;
  bytes.reserve(256);
  for (int b = 33; b <= 126; ++b)
    bytes.push_back(b);
  for (int b = 161; b <= 172; ++b)
    bytes.push_back(b);
  for (int b = 174; b <= 255; ++b)
    bytes.push_back(b);
  std::vector<int> codepoints = bytes;
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bytes.begin(), bytes.end(), b) != bytes.end())
      continue;
    bytes.push_back(b);
    codepoints.push_back(256 + extra++);
  }
  for (size_t i = 0; i < bytes.size(); ++i) {
    std::string symbol;
    append_utf8(symbol, static_cast<uint32_t>(codepoints[i]));
    byte_to_char_[static_cast<uint8_t>(bytes[i])] = symbol;
    char_to_byte_[static_cast<uint32_t>(codepoints[i])] =
        static_cast<uint8_t>(bytes[i]);
  }

  // The model config carries the real eos token; this is Inkling 2 Mini's
  // content_model_end_sampling id.  A caller may override it after load.
  eos_id_ = 200006;
  image_token_id_ = 200054;
  loaded_ = true;
}

std::vector<std::string>
MlxTokenizer::byte_level_split(const std::string &text) const {
  std::vector<std::string> out;
#if defined(ZEROMOE_USE_PCRE2)
  if (pretokenizer_ == MlxPretokenizer::MiniCPM5)
    return minicpm5_pretokenize(text);
  if (pretokenizer_ == MlxPretokenizer::Qwen4)
    return qwen4_pretokenize(text);
  try {
    out = inkling2_pretokenize(text);
    if (!out.empty())
      return out;
  } catch (...) {
    // Fall through to a conservative split if the regex fails on this input.
  }
#endif
  std::string current;
  for (const char c : text) {
    if (std::isspace(static_cast<unsigned char>(c)) && !current.empty()) {
      out.push_back(current);
      current.clear();
    }
    current.push_back(c);
  }
  if (!current.empty())
    out.push_back(current);
  if (out.empty() && !text.empty())
    out.push_back(text);
  return out;
}

std::vector<int> MlxTokenizer::encode_chunk(const std::string &chunk) const {
  std::vector<std::string> symbols;
  symbols.reserve(chunk.size());
  for (const unsigned char b : chunk) {
    auto it = byte_to_char_.find(b);
    if (it == byte_to_char_.end())
      return {};
    symbols.push_back(it->second);
  }
  // llama.cpp's ignore_merges: a word that is a token needs no merging.
  if (pretokenizer_ == MlxPretokenizer::Qwen4) {
    std::string word;
    for (const std::string &symbol : symbols)
      word += symbol;
    if (const auto it = vocab_.find(word); it != vocab_.end())
      return {it->second};
  }

  while (symbols.size() > 1) {
    int best_rank = std::numeric_limits<int>::max();
    size_t best = symbols.size();
    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
      auto it = merge_rank_.find(pair_key(symbols[i], symbols[i + 1]));
      if (it != merge_rank_.end() && it->second < best_rank) {
        best_rank = it->second;
        best = i;
      }
    }
    if (best == symbols.size())
      break;
    std::vector<std::string> merged;
    merged.reserve(symbols.size());
    for (size_t i = 0; i < symbols.size();) {
      if (i + 1 < symbols.size() &&
          merge_rank_.find(pair_key(symbols[i], symbols[i + 1])) !=
              merge_rank_.end() &&
          merge_rank_.at(pair_key(symbols[i], symbols[i + 1])) == best_rank) {
        merged.push_back(symbols[i] + symbols[i + 1]);
        i += 2;
      } else {
        merged.push_back(symbols[i]);
        ++i;
      }
    }
    symbols = std::move(merged);
  }

  std::vector<int> ids;
  ids.reserve(symbols.size());
  for (const auto &symbol : symbols) {
    auto it = vocab_.find(symbol);
    if (it != vocab_.end()) {
      ids.push_back(it->second);
      continue;
    }
    // Unknown byte-level symbol: emit its bytes individually when possible.
    for (const unsigned char b : symbol) {
      auto byte_it = byte_to_char_.find(b);
      if (byte_it == byte_to_char_.end())
        continue;
      auto byte_token = vocab_.find(byte_it->second);
      if (byte_token != vocab_.end())
        ids.push_back(byte_token->second);
    }
  }
  return ids;
}

std::vector<int> MlxTokenizer::encode_segment(const std::string &text) const {
  std::vector<int> ids;
  if (text.empty())
    return ids;
  for (const auto &chunk : byte_level_split(text)) {
    auto part = encode_chunk(chunk);
    ids.insert(ids.end(), part.begin(), part.end());
  }
  return ids;
}

std::vector<int> MlxTokenizer::encode(const std::string &text) const {
  std::vector<int> ids;
  size_t pos = 0;
  size_t normal_start = 0;
  auto flush_normal = [&](size_t end) {
    if (end > normal_start) {
      auto part = encode_segment(text.substr(normal_start, end - normal_start));
      ids.insert(ids.end(), part.begin(), part.end());
    }
  };
  while (pos < text.size()) {
    const AddedToken *match = nullptr;
    for (const auto &token : added_) {
      if (token.content.empty() || token.content.size() > text.size() - pos)
        continue;
      if (text.compare(pos, token.content.size(), token.content) == 0) {
        match = &token;
        break;
      }
    }
    if (match) {
      flush_normal(pos);
      ids.push_back(match->id);
      pos += match->content.size();
      normal_start = pos;
    } else {
      ++pos;
    }
  }
  flush_normal(text.size());
  return ids;
}

std::string MlxTokenizer::decode_token_string(const std::string &token) const {
  std::string out;
  size_t i = 0;
  while (i < token.size()) {
    const uint32_t code = utf8_decode(token, i);
    auto it = char_to_byte_.find(code);
    if (it != char_to_byte_.end())
      out.push_back(static_cast<char>(it->second));
    else
      append_utf8(out, code);
  }
  return out;
}

std::string MlxTokenizer::decode_token(int id, bool skip_special) const {
  if (id < 0)
    return {};
  auto sit = special_ids_.find(id);
  if (sit != special_ids_.end()) {
    if (skip_special)
      return {};
    if (static_cast<size_t>(id) < id_to_token_.size())
      return id_to_token_[static_cast<size_t>(id)];
  }
  if (static_cast<size_t>(id) >= id_to_token_.size())
    return {};
  return decode_token_string(id_to_token_[static_cast<size_t>(id)]);
}

std::string MlxTokenizer::decode(const std::vector<int> &ids,
                                 bool skip_special) const {
  std::string out;
  for (const int id : ids)
    out += decode_token(id, skip_special);
  return out;
}

std::string MlxTokenizer::chat_prompt(const std::string &user,
                                      float reasoning_effort) const {
  std::ostringstream out;
  out << "<|message_system|><|content_text|>Thinking effort level: ";
  if (reasoning_effort <= 0.0f)
    out << '0';
  else
    out << reasoning_effort;
  out << "<|end_message|>";
  out << "<|message_user|><|content_text|>" << user << "<|end_message|>";
  out << "<|message_model|><|content_text|>";
  return out.str();
}

} // namespace zeromoe::mlx
