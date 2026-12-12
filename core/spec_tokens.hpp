#pragma once

// Token helpers shared by the speculative-decoding drivers (graph-native MTP and the cluster pipelines).

#include <functional>
#include <string>
#include <vector>

class StreamingEngine;

using MtpEmitFn = std::function<bool(int token)>;

// The target's token_embd row for `token` (host copy), dequantised into out[hidden]. false when the table has no
// host copy or the id is out of range.
bool spec_embed_token(const StreamingEngine &engine, int token, float *out);

// Appends `token` to `sequence` and passes it to `emit`; false for a negative token, a failed emit, or EOS.
bool spec_emit_token(std::vector<int> &sequence, int token, int eos_id, const MtpEmitFn &emit);

// spec_follow_tokens: loads the token ids of `path` into `out`. Empty path = no follow (true, `out` empty). false with
// `error` set when the file is unreadable or holds fewer than `min_tokens` ids.
bool spec_load_follow(const std::string &path, int min_tokens, std::vector<int> &out, std::string &error);

// spec_follow_dump: writes `tokens` to `path` in the format spec_load_follow reads. Empty path = nothing.
void spec_dump_tokens(const std::string &path, const std::vector<int> &tokens);
