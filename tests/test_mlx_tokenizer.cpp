#include "mlx_tokenizer.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {
const char *model_dir() {
  const char *env = std::getenv("ZEROMOE_MLX_MODEL");
  return env ? env : "/Users/rayxu/.lmstudio/models/mlx-community/Inkling-2-Mini-oQ4e-mtp";
}
bool check(bool ok, const std::string &what) {
  if (!ok)
    std::cerr << "FAIL: " << what << "\n";
  return ok;
}
} // namespace

int main() {
  zeromoe::mlx::MlxTokenizer tokenizer;
  std::string error;
  if (!tokenizer.load(model_dir(), error)) {
    std::cerr << "SKIP: cannot load tokenizer: " << error << "\n";
    return 0;
  }
  bool ok = true;
  ok &= check(tokenizer.encode("Hello world") ==
                  std::vector<int>{32269, 150770},
              "Hello world token ids");
  ok &= check(tokenizer.encode("The capital of France is") ==
                  std::vector<int>{371, 151451, 149879, 151194, 149884},
              "capital token ids");
  ok &= check(tokenizer.encode("Hello... 1234\n") ==
                  std::vector<int>{32269, 145038, 220, 70904, 19, 198},
              "punctuation/number token ids");
  ok &= check(tokenizer.encode("<|message_user|>Hi<|end_message|>") ==
                  std::vector<int>{200000, 4896, 200010},
              "special token ids");
  ok &= check(tokenizer.decode(tokenizer.encode("Hello world")) == "Hello world",
              "round trip");
  ok &= check(tokenizer.chat_prompt("Hi", 0.0f).find(
                  "<|message_user|><|content_text|>Hi<|end_message|>") !=
                  std::string::npos,
              "chat prompt markers");
  if (!ok)
    return 1;
  std::cout << "PASS: MLX tokenizer\n";
  return 0;
}
