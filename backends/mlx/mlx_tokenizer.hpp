#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace zeromoe::mlx {

// HuggingFace tokenizer.json reader for the byte-level BPE tokenizers used by
// Inkling 2 / Inkling 3 MLX checkpoints.  The pretokenizer regex is the
// Inkling 2 pattern already used by the GGUF tokenizer
// (models/base/inkling2_tokenizer.hpp), so text and special-token handling
// stay aligned between the GGUF and MLX paths.
enum class MlxPretokenizer { Inkling2, MiniCPM5, Qwen4 };

class MlxTokenizer {
public:
  bool load(const std::string &model_dir, std::string &error,
            MlxPretokenizer pretokenizer = MlxPretokenizer::Inkling2);
  // From a GGUF file's token, token type and merge lists.
  bool load(const std::vector<std::string> &tokens, const std::vector<int> &types,
            const std::vector<std::string> &merges, MlxPretokenizer pretokenizer,
            std::string &error);
  bool loaded() const { return loaded_; }

  std::vector<int> encode(const std::string &text) const;
  std::string decode(const std::vector<int> &ids,
                     bool skip_special = false) const;
  std::string decode_token(int id, bool skip_special = false) const;

  int eos_id() const { return eos_id_; }
  int image_token_id() const { return image_token_id_; }
  size_t vocab_size() const { return id_to_token_.size(); }

  // Render the text-only user turn from chat_template.jinja.  The full
  // template has tool and image branches; this first MLX path intentionally
  // covers the plain text chat path and raw completion.
  std::string chat_prompt(const std::string &user,
                          float reasoning_effort = 0.9f) const;

private:
  struct AddedToken {
    int id = -1;
    std::string content;
    bool special = false;
  };

  bool start(MlxPretokenizer pretokenizer, std::string &error);
  void finish();
  std::vector<std::string> byte_level_split(const std::string &text) const;
  std::vector<int> encode_segment(const std::string &text) const;
  std::vector<int> encode_chunk(const std::string &chunk) const;
  std::string decode_token_string(const std::string &token) const;

  bool loaded_ = false;
  MlxPretokenizer pretokenizer_ = MlxPretokenizer::Inkling2;
  int eos_id_ = 200006;
  int image_token_id_ = 200054;

  std::unordered_map<std::string, int> vocab_;
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int> merge_rank_;
  std::vector<AddedToken> added_;
  std::unordered_map<int, bool> special_ids_;
  std::unordered_map<uint8_t, std::string> byte_to_char_;
  std::unordered_map<uint32_t, uint8_t> char_to_byte_;
};

} // namespace zeromoe::mlx
