// With arguments MODEL_DIR TEXT_FILE it prints the token ids of TEXT_FILE, one per line, for comparison with the
// Hugging Face tokenizer. Without arguments it checks the pre-tokenizer choice on a small in-memory vocabulary.
#include "mlx_tokenizer.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>

int main(int argc, char **argv) {
  using namespace zeromoe::mlx;
  MlxTokenizer tokenizer;
  std::string error;
  if (argc == 3) {
    std::ifstream in(argv[2], std::ios::binary);
    if (!in || !tokenizer.load(argv[1], error, MlxPretokenizer::MiniCPM5)) return 2;
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    for (int id : tokenizer.encode(text)) std::printf("%d\n", id);
    return 0;
  }
  const auto dir = std::filesystem::temp_directory_path() / "zeromoe_mlx_minicpm5_tokenizer_test";
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "tokenizer.json")
      << R"({"model":{"type":"BPE","vocab":{"1":0,"2":1,"3":2,"4":3,"12":4,"123":5,"34":6},)"
      << R"("merges":[["3","4"],["1","2"],["12","3"]]},"added_tokens":[{"id":7,"content":"<think>","special":false}]})";
  bool ok = tokenizer.load(dir.string(), error, MlxPretokenizer::MiniCPM5);
  // Digits are cut into groups of three before merging, so "34" cannot form.
  ok = ok && tokenizer.encode("1234<think>4") == std::vector<int>{5, 3, 7, 3};
  std::filesystem::remove_all(dir);
  std::puts(ok ? "PASS: MiniCPM5 MLX tokenizer" : "FAIL: MiniCPM5 MLX tokenizer");
  return ok ? 0 : 1;
}
