#pragma once

// Token helpers shared by the speculative-decoding drivers (graph-native MTP and the cluster pipelines).

#include <functional>
#include <vector>

class StreamingEngine;

using MtpEmitFn = std::function<bool(int token)>;

// The target's token_embd row for `token` (host copy), dequantised into out[hidden]. false when the table has no
// host copy or the id is out of range.
bool spec_embed_token(const StreamingEngine &engine, int token, float *out);

// Appends `token` to `sequence` and passes it to `emit`; false for a negative token, a failed emit, or EOS.
bool spec_emit_token(std::vector<int> &sequence, int token, int eos_id, const MtpEmitFn &emit);
