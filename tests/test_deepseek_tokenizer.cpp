// Splitter unit checks. With arguments MODEL TEXT_FILE it prints the token ids of TEXT_FILE, one
// per line, for comparison with llama-tokenize --ids --no-bos --no-parse-special.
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
    if (deepseek3_pretokenize(text) != expected) {
      std::fprintf(stderr, "FAIL: %s\n", text.c_str());
      ++failures;
    }
  };
  check("using Three.js: a",
        {"using", " Three", ".js", ":", " a"});  // punctuation keeps the ASCII letters after it
  check("bicycle.\n\nThe", {"bicycle", ".\n\n", "The"});  // and the line breaks
  check("pre-rendered", {"pre", "-rendered"});
  check("x = 12345;\n", {"x", " =", " ", "123", "45", ";\n"});
  check("中文，英文 42", {"中文", "，", "英文", " ", "42"});
  check("a  b", {"a", " ", " b"});
  check("👩\u200d👩", {"👩", "\u200d", "👩"});  // no pattern covers the zero-width joiner
  check("", {});
  if (!failures) std::puts("PASS: DeepSeek pretokenizer");
  return failures ? 1 : 0;
}
