// cluster_protocol.hpp -- wire format of the two-node pipeline cluster
// (docs/design/cluster-pipeline.md, section 5).
//
// Host-only and dependency-free (no CUDA, no ggml, no logger): the same code is used by the
// engine, the link-test tool and the unit tests. Every multi-byte field is little-endian.
//
// Frame:  Header (32 bytes) | payload (payload_len bytes)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace zeromoe::net {

constexpr std::uint32_t kMagic = 0x4C434D5Au;  // bytes "ZMCL" on the wire
constexpr std::uint16_t kProtocolVersion = 2;
constexpr std::size_t kHeaderSize = 32;
// Largest accepted payload. A bad length can never make the receiver allocate more than this.
constexpr std::uint64_t kMaxPayloadBytes = 1ull << 30;

enum class MsgType : std::uint16_t {
  Hello = 1,
  HelloAck = 2,
  SessionBegin = 3,
  SessionEnd = 4,
  PrefillChunk = 5,
  DecodeStep = 6,
  Result = 7,
  Rollback = 8,
  Cancel = 9,
  Error = 10,
  Ping = 11,
  Pong = 12,
  Ack = 13,  // reply to SESSION_BEGIN / SESSION_END / ROLLBACK / CANCEL
  ExpertStep = 14,    // master -> worker: one layer's routed-expert request (docs/design/qwen-expert-split-cluster.md)
  ExpertResult = 15,  // worker -> master: that layer's weighted partial sum
};

const char *msg_type_name(MsgType t);
bool msg_type_valid(std::uint16_t raw);

// Result of a link or codec operation. Anything but Ok ends the request (the caller logs the
// reason and aborts); nothing here retries or falls back.
enum class Status : std::uint8_t {
  Ok = 0,
  Closed,       // peer closed the connection (clean EOF at a frame boundary, or mid-frame)
  Timeout,      // deadline expired
  Io,           // socket error (see errno text in LinkError)
  BadMagic,
  BadVersion,
  BadType,
  TooLarge,     // payload_len above kMaxPayloadBytes
  BadPayload,   // payload failed to decode
  Mismatch,     // handshake refused: peers are not compatible
  Protocol,     // a valid frame at the wrong time (unexpected type, wrong seq/session)
  Cancelled,    // the step was cancelled; the session is still usable at its last position
  Refused,      // the peer answered a request with a non-zero Ack code
  PeerError,    // the peer sent an ERROR frame (its message is reported separately)
  Failed,       // a local handler failed (the peer is told with an ERROR frame)
};
const char *status_name(Status s);

struct Header {
  std::uint16_t version = kProtocolVersion;
  MsgType type = MsgType::Ping;
  std::uint32_t flags = 0;
  std::uint32_t session = 0;
  std::uint64_t seq = 0;
  std::uint64_t payload_len = 0;
};

void encode_header(const Header &h, std::uint8_t out[kHeaderSize]);
// Validates magic, version, type and payload_len.
Status decode_header(const std::uint8_t in[kHeaderSize], Header &h);

// ---- little-endian byte stream helpers ---------------------------------------------------

class ByteWriter {
 public:
  void u8(std::uint8_t v) { buf_.push_back(v); }
  void u16(std::uint16_t v);
  void u32(std::uint32_t v);
  void u64(std::uint64_t v);
  void f32(float v);
  void bytes(const void *p, std::size_t n);
  void str(std::string_view s);  // u32 length + bytes
  std::vector<std::uint8_t> &data() { return buf_; }
  const std::vector<std::uint8_t> &data() const { return buf_; }

 private:
  std::vector<std::uint8_t> buf_;
};

// Never reads past the end: a short buffer sets ok() to false and every later read returns 0.
class ByteReader {
 public:
  ByteReader(const std::uint8_t *p, std::size_t n) : p_(p), n_(n) {}
  std::uint8_t u8();
  std::uint16_t u16();
  std::uint32_t u32();
  std::uint64_t u64();
  float f32();
  // View of the next n bytes (nullptr and !ok() when fewer remain).
  const std::uint8_t *bytes(std::size_t n);
  bool str(std::string &out);
  bool ok() const { return ok_; }
  std::size_t remaining() const { return n_ - off_; }

 private:
  bool take(std::size_t n);
  const std::uint8_t *p_;
  std::size_t n_;
  std::size_t off_ = 0;
  bool ok_ = true;
};

// ---- HELLO / HELLO_ACK -------------------------------------------------------------------

enum class NodeRole : std::uint32_t { Master = 0, Worker = 1 };
enum class BoundaryDtype : std::uint32_t { F32 = 0, F16 = 1, BF16 = 2 };

// Everything that must agree before any tensor is exchanged.
struct HelloInfo {
  NodeRole role = NodeRole::Master;
  std::string build_id;      // source commit + toolchain; both nodes must match
  std::string model_id;      // GGUF identity (file name, size, metadata hash)
  std::string architecture;  // general.architecture
  std::uint32_t n_layers = 0;
  std::uint32_t split_layer = 0;  // first layer owned by the worker
  BoundaryDtype dtype = BoundaryDtype::F32;
  std::uint32_t hidden = 0;   // D
  std::uint32_t hc_mult = 1;  // HC streams
  std::uint32_t context = 0;
  // Master only: it drafts, and wants the hidden states at the input of these layers with every
  // result (none = no draft), and of the last tap_window prompt positions.
  std::vector<std::uint32_t> tap_layers;
  std::uint32_t tap_window = 0;
};

std::vector<std::uint8_t> encode_hello(const HelloInfo &h);
Status decode_hello(const std::uint8_t *p, std::size_t n, HelloInfo &h);

// Empty string when the two nodes can work together, else the first mismatch.
std::string hello_incompatibility(const HelloInfo &master, const HelloInfo &worker);

struct HelloAck {
  bool accepted = false;
  std::string reason;  // set when !accepted
  HelloInfo worker;
};
std::vector<std::uint8_t> encode_hello_ack(const HelloAck &a);
Status decode_hello_ack(const std::uint8_t *p, std::size_t n, HelloAck &a);

// ---- SESSION_BEGIN -----------------------------------------------------------------------

enum class ResultMode : std::uint32_t { TopK = 0, Argmax = 1 };

struct SessionParams {
  std::uint32_t max_tokens = 0;
  std::uint64_t seed = 0;
  ResultMode result_mode = ResultMode::TopK;
  std::uint32_t topk = 64;
};
std::vector<std::uint8_t> encode_session_params(const SessionParams &p);
Status decode_session_params(const std::uint8_t *p, std::size_t n, SessionParams &out);

// ---- PREFILL_CHUNK / DECODE_STEP ---------------------------------------------------------
//
// pos_base, token ids for the chunk, the optional per-token carry (hyper-connection pre-mix) and the
// boundary tensor ([D*HC] values per token, row-major by token), in that order: the carry is small and
// travels with the prefix, so the (large) boundary tensor is the one buffer that is never copied. The
// tensor bytes are opaque to the protocol; their layout is fixed by HelloInfo (dtype, hidden, hc_mult).

struct StepView {
  std::uint32_t pos_base = 0;
  std::uint32_t n_tokens = 0;
  // Optional absolute position after the last prompt token; zero means
  // unknown and keeps the legacy prefix layout. Used by opt-in long-prefill
  // row pruning; decode steps leave it zero.
  std::uint32_t prompt_end = 0;
  std::vector<std::int32_t> token_ids;  // n_tokens entries (copied out by decode_step)
  const std::uint8_t *boundary = nullptr;  // points into the receive buffer
  std::uint64_t boundary_bytes = 0;
  const std::uint8_t *carry = nullptr;     // may be null with carry_bytes == 0
  std::uint64_t carry_bytes = 0;
};

// encode_step_prefix builds everything up to the boundary tensor (header fields, tokens, carry); the
// sender sends prefix + boundary as one frame without an extra copy of the tensor.
std::vector<std::uint8_t> encode_step_prefix(std::uint32_t pos_base,
                                             const std::int32_t *tokens,
                                             std::uint32_t n_tokens,
                                             std::uint64_t boundary_bytes,
                                             const void *carry, std::uint64_t carry_bytes,
                                             std::uint32_t prompt_end = 0);
Status decode_step(const std::uint8_t *p, std::size_t n, StepView &out);

// ---- allocation-free data plane ------------------------------------------------------------------
//
// The per-token messages (steps and results) have an in-place form: decode returns a view into the
// receive buffer, encode writes into caller storage. After warm-up the decode path allocates nothing
// (tests/test_cluster_alloc.cpp enforces it). The vector-based forms above are the control-plane
// convenience layer built on these.

struct StepRef {
  std::uint32_t pos_base = 0;
  std::uint32_t n_tokens = 0;
  std::uint32_t prompt_end = 0;  // optional; zero preserves the legacy prefix
  const std::uint8_t *tokens = nullptr;  // n_tokens little-endian int32, possibly unaligned
  const std::uint8_t *carry = nullptr;
  std::uint64_t carry_bytes = 0;
  const std::uint8_t *boundary = nullptr;
  std::uint64_t boundary_bytes = 0;
  std::int32_t token(std::uint32_t i) const;
};
Status decode_step_ref(const std::uint8_t *p, std::size_t n, StepRef &out);
constexpr std::size_t step_prefix_size(std::uint32_t n_tokens, std::uint64_t carry_bytes,
                                       std::uint32_t prompt_end = 0) {
  return 24 + 4ull * n_tokens + carry_bytes + (prompt_end != 0 ? 4 : 0);
}
// Writes the same bytes as encode_step_prefix. Returns the size, or 0 when `cap` is too small.
// A nonzero prompt_end appends one u32 after the carry; the decoder infers
// its presence from the exact remaining frame size, so legacy frames are
// unchanged and need no protocol-version bump.
std::size_t encode_step_prefix_into(std::uint8_t *dst, std::size_t cap, std::uint32_t pos_base,
                                    const std::int32_t *tokens, std::uint32_t n_tokens,
                                    std::uint64_t boundary_bytes, const void *carry,
                                    std::uint64_t carry_bytes, std::uint32_t prompt_end = 0);

struct ResultRef {
  ResultMode mode = ResultMode::TopK;
  std::uint32_t n_tokens = 0, k = 0;
  std::uint32_t us_h2d = 0, us_compute = 0, us_head = 0;
  const std::uint8_t *ids = nullptr;     // n_tokens*k little-endian int32
  const std::uint8_t *logits = nullptr;  // n_tokens*k little-endian float32 (null for Argmax)
  // State the master needs for the next step: DeepSeek V4.1's last-FFN hyper-connection pre-gate, which feeds the
  // next token's first attention and is produced on the worker (the last layer). Opaque bytes, may be empty.
  const std::uint8_t *carry = nullptr;
  std::uint32_t carry_bytes = 0;
  std::int32_t id(std::size_t i) const;
  float logit(std::size_t i) const;
};
Status decode_result_ref(const std::uint8_t *p, std::size_t n, ResultRef &out);
constexpr std::size_t result_size(ResultMode mode, std::uint32_t n_tokens, std::uint32_t k,
                                  std::uint32_t carry_bytes = 0) {
  return 28 + static_cast<std::size_t>(n_tokens) * k * (mode == ResultMode::Argmax ? 4 : 8) + carry_bytes;
}
// logits may be null for Argmax. Returns the size, or 0 when `cap` is too small.
std::size_t encode_result_into(std::uint8_t *dst, std::size_t cap, ResultMode mode,
                               std::uint32_t n_tokens, std::uint32_t k, const std::int32_t *ids,
                               const float *logits, std::uint32_t us_h2d, std::uint32_t us_compute,
                               std::uint32_t us_head, const void *carry = nullptr,
                               std::uint32_t carry_bytes = 0);

// ---- RESULT ------------------------------------------------------------------------------

struct ResultPayload {
  ResultMode mode = ResultMode::TopK;
  std::uint32_t n_tokens = 0;  // positions answered (1 for decode, window size for MTP)
  std::uint32_t k = 0;         // entries per position (1 for Argmax)
  std::vector<std::int32_t> ids;    // n_tokens * k
  std::vector<float> logits;        // n_tokens * k (empty for Argmax)
  // Worker-side timing, microseconds: h2d, compute, d2h/head.
  std::uint32_t us_h2d = 0, us_compute = 0, us_head = 0;
  std::vector<std::uint8_t> carry;  // see ResultRef::carry
};
std::vector<std::uint8_t> encode_result(const ResultPayload &r);
Status decode_result(const std::uint8_t *p, std::size_t n, ResultPayload &r);

// ---- EXPERT_STEP / EXPERT_RESULT (in-layer expert split) ------------------------------------------
//
// One request per MoE layer and token: the layer input row [hidden] (F32), and the routed experts the
// worker owns for this token as (expert id, routing weight) pairs. The reply is the weighted sum of those
// experts' FFN outputs [hidden] (F32), to be added to the master's own partial sums.
struct ExpertStepView {
  std::uint32_t layer = 0;
  std::uint32_t hidden = 0;
  std::uint32_t n_experts = 0;
  const std::uint8_t *ids = nullptr;      // n_experts little-endian int32
  const std::uint8_t *weights = nullptr;  // n_experts little-endian float32
  const std::uint8_t *input = nullptr;    // hidden little-endian float32
  std::int32_t id(std::uint32_t i) const;
  float weight(std::uint32_t i) const;
  float in(std::uint32_t i) const;
};
constexpr std::size_t expert_step_size(std::uint32_t hidden, std::uint32_t n_experts) {
  return 12 + 8ull * n_experts + 4ull * hidden;
}
// Returns the size written, or 0 when `cap` is too small.
std::size_t encode_expert_step_into(std::uint8_t *dst, std::size_t cap, std::uint32_t layer, std::uint32_t hidden,
                                    std::uint32_t n_experts, const std::int32_t *ids, const float *weights,
                                    const float *input);
Status decode_expert_step(const std::uint8_t *p, std::size_t n, ExpertStepView &out);

struct ExpertResultView {
  std::uint32_t layer = 0;
  std::uint32_t hidden = 0;
  std::uint32_t us_compute = 0;          // worker-side time for the request
  const std::uint8_t *sum = nullptr;     // hidden little-endian float32
  float value(std::uint32_t i) const;
};
constexpr std::size_t expert_result_size(std::uint32_t hidden) { return 12 + 4ull * hidden; }
std::size_t encode_expert_result_into(std::uint8_t *dst, std::size_t cap, std::uint32_t layer, std::uint32_t hidden,
                                      std::uint32_t us_compute, const float *sum);
Status decode_expert_result(const std::uint8_t *p, std::size_t n, ExpertResultView &out);

// ---- ROLLBACK / ERROR --------------------------------------------------------------------

std::vector<std::uint8_t> encode_rollback(std::uint32_t pos);
Status decode_rollback(const std::uint8_t *p, std::size_t n, std::uint32_t &pos);

// ---- ACK ---------------------------------------------------------------------------------

struct AckPayload {
  MsgType acked = MsgType::SessionBegin;  // which request this answers
  std::uint32_t code = 0;                 // 0 = ok
  std::string message;                    // reason when code != 0
};
std::vector<std::uint8_t> encode_ack(const AckPayload &a);
Status decode_ack(const std::uint8_t *p, std::size_t n, AckPayload &a);

struct ErrorPayload {
  std::uint32_t code = 0;
  std::string message;
};
std::vector<std::uint8_t> encode_error(const ErrorPayload &e);
Status decode_error(const std::uint8_t *p, std::size_t n, ErrorPayload &e);

}  // namespace zeromoe::net
