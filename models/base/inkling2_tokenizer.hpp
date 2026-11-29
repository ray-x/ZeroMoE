#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

inline std::vector<std::string> inkling2_pretokenize(const std::string &text) {
  static const auto code = [] {
    constexpr char pattern[] =
        R"([^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    int error = 0;
    PCRE2_SIZE offset = 0;
    auto *compiled = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern),
                                    PCRE2_ZERO_TERMINATED, PCRE2_UTF | PCRE2_UCP,
                                    &error, &offset, nullptr);
    if (!compiled)
      throw std::runtime_error("Inkling tokenizer regex compilation failed at byte " +
                               std::to_string(offset) + " (PCRE2 error " +
                               std::to_string(error) + ")");
    return std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)>(compiled, pcre2_code_free);
  }();
  std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data(
      pcre2_match_data_create_from_pattern(code.get(), nullptr), pcre2_match_data_free);
  if (!data) throw std::runtime_error("Inkling tokenizer match allocation failed");
  std::vector<std::string> chunks;
  for (size_t offset = 0; offset < text.size();) {
    const int result = pcre2_match(code.get(), reinterpret_cast<PCRE2_SPTR>(text.data()),
                                   text.size(), offset, PCRE2_ANCHORED, data.get(), nullptr);
    if (result < 0)
      throw std::runtime_error("Inkling tokenizer failed at byte " + std::to_string(offset) +
                               " (PCRE2 error " + std::to_string(result) + ")");
    const PCRE2_SIZE *match = pcre2_get_ovector_pointer(data.get());
    if (match[0] != offset || match[1] <= offset)
      throw std::runtime_error("Inkling tokenizer returned an invalid match");
    chunks.emplace_back(text.substr(offset, match[1] - offset));
    offset = match[1];
  }
  return chunks;
}
