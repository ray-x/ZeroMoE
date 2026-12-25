// Splitter unit checks. With arguments MODEL TEXT_FILE it prints the token ids of TEXT_FILE, one per line, for
// comparison with llama-tokenize --ids --no-bos --no-parse-special.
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
    if (minicpm5_pretokenize(text) != expected) { std::fprintf(stderr, "FAIL: %s\n", text.c_str()); ++failures; }
  };
  check("Hello... 1234\n", {"Hello", "...", " ", "123", "4", "\n"});
  check("a  1", {"a", "  ", "1"});  // digits are split off first, so both spaces stay together
  check("a  b", {"a", " ", " b"});
  check("I can't", {"I", " can", "'t"});
  check("中文，英文 42", {"中文", "，英文", " ", "42"});
  check("", {});
  if (!failures) std::puts("PASS: MiniCPM5 pretokenizer");
  return failures ? 1 : 0;
}
