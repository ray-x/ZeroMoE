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
    if (tekken_num3_pretokenize(text) != expected) {
      std::fprintf(stderr, "FAIL: %s\n", text.c_str());
      ++failures;
    }
  };
  check("Hello... 1234567\n",
        {"Hello", "...", " ", "1", "234", "567", "\n"});  // digits group from the right
  check("12 1234", {"12", " ", "1", "234"});
  check("a  b", {"a", " ", " b"});
  check("camelCase HTTPServer", {"camel", "Case", " HTTPServer"});
  check("path/to//x", {"path", "/to", "//", "x"});
  check("", {});
  if (!failures) std::puts("PASS: NemoChonk pretokenizer");
  return failures ? 1 : 0;
}
