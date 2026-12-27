#pragma once
// Finds files that belong to a model by their name, so a model path alone is enough to start.

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace zeromoe {

// The Engram table file of `model`: "<name>-engram*.gguf" in the model's folder or the one above,
// where <name> starts the model's own file name (so a 1017 table is never used with a 1214 model).
// Empty when there is none.
inline std::string find_engram_file(const std::string &model) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path path = fs::absolute(model, ec);
  if (ec) return {};
  const std::string stem = path.stem().string();
  for (const fs::path &dir : {path.parent_path(), path.parent_path().parent_path()}) {
    std::vector<std::string> found;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
      const std::string name = it->path().filename().string();
      const size_t mark = name.find("-engram");
      if (mark != std::string::npos && mark > 0 && it->path().extension() == ".gguf" &&
          stem.compare(0, mark, name, 0, mark) == 0)
        found.push_back(it->path().string());
    }
    if (!found.empty()) return *std::min_element(found.begin(), found.end());
  }
  return {};
}

}  // namespace zeromoe
