#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

using Pcre2Code = std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)>;

inline Pcre2Code pcre2_compile_pretokenizer(const char *pattern) {
  int error = 0;
  PCRE2_SIZE offset = 0;
  auto *compiled = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern), PCRE2_ZERO_TERMINATED,
                                 PCRE2_UTF | PCRE2_UCP, &error, &offset, nullptr);
  if (!compiled)
    throw std::runtime_error("tokenizer regex compilation failed at byte " + std::to_string(offset) +
                             " (PCRE2 error " + std::to_string(error) + ")");
  return Pcre2Code(compiled, pcre2_code_free);
}

// Splits `text` into consecutive matches of `code`; every byte must be covered.
inline std::vector<std::string> pcre2_split(const pcre2_code *code, const std::string &text) {
  std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data(
      pcre2_match_data_create_from_pattern(code, nullptr), pcre2_match_data_free);
  if (!data) throw std::runtime_error("tokenizer match allocation failed");
  std::vector<std::string> chunks;
  for (size_t offset = 0; offset < text.size();) {
    const int result = pcre2_match(code, reinterpret_cast<PCRE2_SPTR>(text.data()),
                                   text.size(), offset, PCRE2_ANCHORED, data.get(), nullptr);
    if (result < 0)
      throw std::runtime_error("tokenizer failed at byte " + std::to_string(offset) +
                               " (PCRE2 error " + std::to_string(result) + ")");
    const PCRE2_SIZE *match = pcre2_get_ovector_pointer(data.get());
    if (match[0] != offset || match[1] <= offset)
      throw std::runtime_error("tokenizer returned an invalid match");
    chunks.emplace_back(text.substr(offset, match[1] - offset));
    offset = match[1];
  }
  return chunks;
}

inline std::vector<std::string> inkling2_pretokenize(const std::string &text) {
  static const auto code = pcre2_compile_pretokenizer(
    R"([^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)");
  return pcre2_split(code.get(), text);
}

// MiniCPM5 (llama.cpp LLAMA_VOCAB_PRE_TYPE_MINICPM5): digits are cut out first, in groups of up to three, and the
// main pattern then runs on each remaining piece on its own, so its lookahead never sees a following digit.
inline std::vector<std::string> minicpm5_pretokenize(const std::string &text) {
  static const auto pieces = pcre2_compile_pretokenizer(R"(\p{N}{1,3}|\P{N}+)");
  static const auto digit = pcre2_compile_pretokenizer(R"(\p{N}+)");
  static const auto words = pcre2_compile_pretokenizer(
      R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)");
  std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data(
      pcre2_match_data_create_from_pattern(digit.get(), nullptr), pcre2_match_data_free);
  if (!data) throw std::runtime_error("tokenizer match allocation failed");
  std::vector<std::string> chunks;
  for (auto &piece : pcre2_split(pieces.get(), text)) {
    if (pcre2_match(digit.get(), reinterpret_cast<PCRE2_SPTR>(piece.data()), piece.size(), 0, PCRE2_ANCHORED,
                    data.get(), nullptr) > 0) {
      chunks.push_back(std::move(piece));
      continue;
    }
    for (auto &chunk : pcre2_split(words.get(), piece)) chunks.push_back(std::move(chunk));
  }
  return chunks;
}

// NemoChonk (llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3): cased word runs, digits grouped in threes
// from the right.
inline std::vector<std::string> tekken_num3_pretokenize(const std::string &text) {
  static const auto code = pcre2_compile_pretokenizer(
      R"([^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)");
  return pcre2_split(code.get(), text);
}

// DeepSeek V3 to V4.1 (llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM / JOYAI_LLM, the same three
// splits as the model's tokenizer.json): digit groups first, then CJK runs, then the main pattern
// on each remaining piece on its own.
inline std::vector<std::string> deepseek3_pretokenize(const std::string &text) {
  static const auto pieces = pcre2_compile_pretokenizer(
      R"(\p{N}{1,3}|[\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}]+|[^\p{N}\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}]+)");
  static const auto whole =
      pcre2_compile_pretokenizer(R"([\p{N}\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}])");
  // The last alternative keeps a run no pattern covers (zero-width joiners, control characters) as
  // one piece, as HF does.
  static const std::string main_pattern =
      R"re([!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
  static const auto words = pcre2_compile_pretokenizer(
      (main_pattern + "|(?:(?!" + main_pattern + R"()[\s\S])+)").c_str());
  std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data(
      pcre2_match_data_create_from_pattern(whole.get(), nullptr), pcre2_match_data_free);
  if (!data) throw std::runtime_error("tokenizer match allocation failed");
  std::vector<std::string> chunks;
  for (auto &piece : pcre2_split(pieces.get(), text)) {
    if (pcre2_match(whole.get(), reinterpret_cast<PCRE2_SPTR>(piece.data()), piece.size(), 0,
                    PCRE2_ANCHORED, data.get(), nullptr) > 0) {
      chunks.push_back(std::move(piece));
      continue;
    }
    for (auto &chunk : pcre2_split(words.get(), piece)) chunks.push_back(std::move(chunk));
  }
  return chunks;
}

// Qwen2 (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN2), also named by MiMo V2.6 Flash: one digit per piece.
inline std::vector<std::string> qwen2_pretokenize(const std::string &text) {
  static const auto code = pcre2_compile_pretokenizer(
      R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)");
  return pcre2_split(code.get(), text);
}

// Qwen3.5 and Qwen4 (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35).
inline std::vector<std::string> qwen4_pretokenize(const std::string &text) {
  static const auto code = pcre2_compile_pretokenizer(
      R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)");
  return pcre2_split(code.get(), text);
}
