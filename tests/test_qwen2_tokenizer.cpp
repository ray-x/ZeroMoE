// Splitter checks for tokenizer.ggml.pre = "qwen2" (MiMo V2.6 Flash). With arguments MODEL
// TEXT_FILE it prints the token ids of TEXT_FILE, one per line, for comparison with llama-tokenize
// --ids --no-bos --no-parse-special.
#include "gguf_loader.hpp"
#include "gguf_tokenizer.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>

int main(int argc, char **argv) {
  using Chunks = std::vector<std::string>;
  if (argc == 3) {
    GGUFFile file;
    GGUFTokenizer tokenizer;
    std::ifstream in(argv[2], std::ios::binary);
    if (!in || !file.load_header(argv[1]) || !tokenizer.load(file)) return 2;
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    for (int id : tokenizer.encode(text)) std::printf("%d\n", id);
    return 0;
  }
  int failures = 0;
  auto check = [&](const std::string &text, const Chunks &expected) {
    if (qwen2_pretokenize(text) != expected) {
      std::fprintf(stderr, "FAIL: %s\n", text.c_str());
      ++failures;
    }
  };
  check("def f_1(x):\n    return x", {"def", " f", "_", "1", "(x", "):\n", "   ", " return",
                                      " x"});  // punctuation keeps its line break
  check("it's 2026", {"it", "'s", " ", "2", "0", "2", "6"});
  check("a \n\n  b", {"a", " \n\n", " ", " b"});
  check("你好，世界。", {"你好", "，世界", "。"});
  check("caf\u00e9 \u2014 ok", {"caf\u00e9", " \u2014", " ok"});
  check("", {});
  if (!failures) std::puts("PASS: Qwen2 pretokenizer");
  return failures ? 1 : 0;
}
