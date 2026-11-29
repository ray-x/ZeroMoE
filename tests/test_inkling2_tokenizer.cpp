#include "gguf_loader.hpp"
#include "gguf_tokenizer.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  int failures = 0;
  auto check = [&](bool ok, const char *description) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", description); ++failures; }
  };
  check(inkling2_pretokenize("Hello... 1234\n") ==
            std::vector<std::string>{"Hello", "...", " ", "123", "4", "\n"},
        "punctuation, digits, and newline splitting");
  check(inkling2_pretokenize("Emoji 😀🤖!!!") ==
            std::vector<std::string>{"Emoji", " 😀🤖!!!"},
        "Unicode symbol grouping");
  check(inkling2_pretokenize("").empty(), "empty input");
  bool rejected = false;
  try { inkling2_pretokenize(std::string("\xff", 1)); }
  catch (const std::runtime_error &) { rejected = true; }
  check(rejected, "invalid UTF-8 rejected");
  if (argc > 1) {
    GGUFFile file;
    GGUFTokenizer tokenizer;
    check(file.load_header(argv[1]) && tokenizer.load(file), "load Mini vocabulary");
    check(tokenizer.pre_type == "inkling2", "Inkling tokenizer selected");
    check(tokenizer.encode("I can't stop!!! 123456789") ==
              std::vector<int>{40, 149951, 6, 83, 151292, 84950, 220, 70904, 81554, 91927},
          "English punctuation and digit tokens");
    check(tokenizer.encode("中文，英文混合 1234") ==
              std::vector<int>{114903, 6633, 7943, 18004, 7529, 8619, 220, 70904, 19},
          "Chinese text and digit tokens");
    check(tokenizer.encode("Emoji 😀🤖!!!") ==
              std::vector<int>{45805, 220, 110689, 116630, 84950},
          "emoji and punctuation tokens");
  }
  if (!failures) std::puts("PASS: Inkling Unicode pretokenizer and reference tokens");
  return failures ? 1 : 0;
}
