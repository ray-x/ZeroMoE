// draft_vocab.hpp -- the draft vocabulary a speculative drafter's head scores (a subset of the target's tokens).
//
// File formats: a ".bin" file is little-endian u32 token ids; anything else is text, whitespace-separated ids with
// '#' comment lines (Basalt's data/draft-vocab lists). Ids must be unique and below `vocab`. The target still verifies
// every drafted token, so a draft vocabulary never changes output, only acceptance.
#pragma once

#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace zeromoe::spec {

// Reads `path` into `ids` (file order). Returns an error message, empty on success.
inline std::string read_draft_vocab(const std::string &path, int vocab, std::vector<int32_t> &ids) {
  ids.clear();
  std::vector<int64_t> raw;
  const bool binary = path.size() >= 4 && path.compare(path.size() - 4, 4, ".bin") == 0;
  if (binary) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamsize bytes = in.good() ? static_cast<std::streamsize>(in.tellg()) : -1;
    if (bytes <= 0 || bytes % 4 != 0) return "unreadable draft vocabulary file: " + path;
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char *>(words.data()), bytes);
    if (!in) return "unreadable draft vocabulary file: " + path;
    raw.assign(words.begin(), words.end());
  } else {
    std::ifstream in(path);
    if (!in) return "unreadable draft vocabulary file: " + path;
    std::string line;
    while (std::getline(in, line)) {
      if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
      std::istringstream words(line);
      std::string word;
      while (words >> word) {
        size_t used = 0;
        long long id = -1;
        try { id = std::stoll(word, &used); } catch (...) { used = 0; }
        if (used != word.size()) return "draft vocabulary: not a token id: '" + word + "' in " + path;
        raw.push_back(id);
      }
    }
  }
  if (raw.empty()) return "empty draft vocabulary file: " + path;
  std::vector<bool> seen(static_cast<size_t>(vocab > 0 ? vocab : 0), false);
  for (const int64_t id : raw) {
    if (id < 0 || id >= vocab || seen[static_cast<size_t>(id)])
      return "draft vocabulary ids must be unique and below the vocabulary size (" + path + ")";
    seen[static_cast<size_t>(id)] = true;
    ids.push_back(static_cast<int32_t>(id));
  }
  return {};
}

}  // namespace zeromoe::spec
