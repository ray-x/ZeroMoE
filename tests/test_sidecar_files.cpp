#include "core/sidecar_files.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace fs = std::filesystem;

static void check(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
  }
}

int main() {
  char pattern[] = "/tmp/zeromoe-sidecar-XXXXXX";
  const fs::path root = mkdtemp(pattern);
  const auto touch = [](const fs::path &p) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << "x";
  };
  const fs::path model =
      root / "UD-IQ1_M" / "DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf";
  touch(model);
  check(zeromoe::find_engram_file(model.string()).empty(), "nothing to find");
  touch(root / "DeepSeek-V4.1-Flash-1017-engram-IQ4_NL.gguf");
  check(zeromoe::find_engram_file(model.string()).empty(),
        "a table of another release is not used");
  touch(root / "DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf.part");
  check(zeromoe::find_engram_file(model.string()).empty(), "an unfinished download is not used");
  const fs::path above = root / "DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf";
  touch(above);
  check(zeromoe::find_engram_file(model.string()) == above.string(), "found in the folder above");
  const fs::path beside = model.parent_path() / "DeepSeek-V4.1-Flash-1214-engram-F16.gguf";
  touch(beside);
  check(zeromoe::find_engram_file(model.string()) == beside.string(),
        "the model's own folder comes first");
  fs::remove_all(root);
  std::puts("sidecar files: PASS");
}
