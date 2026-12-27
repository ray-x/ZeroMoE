#include "cluster_protocol.hpp"

#include <bit>
#include <cstring>

static_assert(std::endian::native == std::endian::little,
              "the cluster wire format is little-endian and is serialized by memcpy-free helpers "
              "only on little-endian hosts");

namespace zeromoe::net {

const char *msg_type_name(MsgType t) {
  switch (t) {
    case MsgType::Hello: return "HELLO";
    case MsgType::HelloAck: return "HELLO_ACK";
    case MsgType::SessionBegin: return "SESSION_BEGIN";
    case MsgType::SessionEnd: return "SESSION_END";
    case MsgType::PrefillChunk: return "PREFILL_CHUNK";
    case MsgType::DecodeStep: return "DECODE_STEP";
    case MsgType::Result: return "RESULT";
    case MsgType::Rollback: return "ROLLBACK";
    case MsgType::Cancel: return "CANCEL";
    case MsgType::Error: return "ERROR";
    case MsgType::Ping: return "PING";
    case MsgType::Pong: return "PONG";
    case MsgType::Ack: return "ACK";
    case MsgType::ExpertStep: return "EXPERT_STEP";
    case MsgType::ExpertResult: return "EXPERT_RESULT";
  }
  return "?";
}

bool msg_type_valid(std::uint16_t raw) {
  return raw >= static_cast<std::uint16_t>(MsgType::Hello) &&
         raw <= static_cast<std::uint16_t>(MsgType::ExpertResult);
}

const char *status_name(Status s) {
  switch (s) {
    case Status::Ok: return "ok";
    case Status::Closed: return "peer closed";
    case Status::Timeout: return "timeout";
    case Status::Io: return "io error";
    case Status::BadMagic: return "bad magic";
    case Status::BadVersion: return "bad protocol version";
    case Status::BadType: return "bad message type";
    case Status::TooLarge: return "payload too large";
    case Status::BadPayload: return "bad payload";
    case Status::Mismatch: return "incompatible peer";
    case Status::Protocol: return "protocol violation";
    case Status::Cancelled: return "cancelled";
    case Status::Refused: return "refused by peer";
    case Status::PeerError: return "peer reported an error";
    case Status::Failed: return "local step failed";
  }
  return "?";
}

// ---- ByteWriter / ByteReader ---------------------------------------------------------------

void ByteWriter::u16(std::uint16_t v) {
  buf_.push_back(static_cast<std::uint8_t>(v));
  buf_.push_back(static_cast<std::uint8_t>(v >> 8));
}
void ByteWriter::u32(std::uint32_t v) {
  for (int i = 0; i < 4; ++i) buf_.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void ByteWriter::u64(std::uint64_t v) {
  for (int i = 0; i < 8; ++i) buf_.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void ByteWriter::f32(float v) { u32(std::bit_cast<std::uint32_t>(v)); }
void ByteWriter::bytes(const void *p, std::size_t n) {
  if (n == 0) return;
  const auto *b = static_cast<const std::uint8_t *>(p);
  buf_.insert(buf_.end(), b, b + n);
}
void ByteWriter::str(std::string_view s) {
  u32(static_cast<std::uint32_t>(s.size()));
  bytes(s.data(), s.size());
}

bool ByteReader::take(std::size_t n) {
  if (!ok_ || n > n_ - off_) { ok_ = false; return false; }
  return true;
}
std::uint8_t ByteReader::u8() {
  if (!take(1)) return 0;
  return p_[off_++];
}
std::uint16_t ByteReader::u16() {
  if (!take(2)) return 0;
  std::uint16_t v = static_cast<std::uint16_t>(p_[off_] | (p_[off_ + 1] << 8));
  off_ += 2;
  return v;
}
std::uint32_t ByteReader::u32() {
  if (!take(4)) return 0;
  std::uint32_t v = 0;
  for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(p_[off_ + i]) << (8 * i);
  off_ += 4;
  return v;
}
std::uint64_t ByteReader::u64() {
  if (!take(8)) return 0;
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(p_[off_ + i]) << (8 * i);
  off_ += 8;
  return v;
}
float ByteReader::f32() { return std::bit_cast<float>(u32()); }
const std::uint8_t *ByteReader::bytes(std::size_t n) {
  if (!take(n)) return nullptr;
  const std::uint8_t *r = p_ + off_;
  off_ += n;
  return r;
}
bool ByteReader::str(std::string &out) {
  const std::uint32_t len = u32();
  if (!ok_) return false;
  const std::uint8_t *b = bytes(len);
  if (!ok_) return false;
  out.assign(reinterpret_cast<const char *>(b), len);
  return true;
}

// ---- header --------------------------------------------------------------------------------

void encode_header(const Header &h, std::uint8_t out[kHeaderSize]) {
  // Written in place: this runs for every frame in both directions and must not allocate.
  auto put = [&](std::size_t off, std::uint64_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) out[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
  };
  put(0, kMagic, 4);
  put(4, h.version, 2);
  put(6, static_cast<std::uint16_t>(h.type), 2);
  put(8, h.flags, 4);
  put(12, h.session, 4);
  put(16, h.seq, 8);
  put(24, h.payload_len, 8);
}

Status decode_header(const std::uint8_t in[kHeaderSize], Header &h) {
  ByteReader r(in, kHeaderSize);
  if (r.u32() != kMagic) return Status::BadMagic;
  h.version = r.u16();
  if (h.version != kProtocolVersion) return Status::BadVersion;
  const std::uint16_t raw_type = r.u16();
  if (!msg_type_valid(raw_type)) return Status::BadType;
  h.type = static_cast<MsgType>(raw_type);
  h.flags = r.u32();
  h.session = r.u32();
  h.seq = r.u64();
  h.payload_len = r.u64();
  if (h.payload_len > kMaxPayloadBytes) return Status::TooLarge;
  return Status::Ok;
}

// ---- HELLO ---------------------------------------------------------------------------------

static void write_hello(ByteWriter &w, const HelloInfo &h) {
  w.u32(static_cast<std::uint32_t>(h.role));
  w.str(h.build_id);
  w.str(h.model_id);
  w.str(h.architecture);
  w.u32(h.n_layers);
  w.u32(h.split_layer);
  w.u32(static_cast<std::uint32_t>(h.dtype));
  w.u32(h.hidden);
  w.u32(h.hc_mult);
  w.u32(h.context);
  w.u32(static_cast<std::uint32_t>(h.tap_layers.size()));
  for (std::uint32_t l : h.tap_layers) w.u32(l);
  w.u32(h.tap_window);
}

static bool read_hello(ByteReader &r, HelloInfo &h) {
  const std::uint32_t role = r.u32();
  const bool ok_strings = r.str(h.build_id) && r.str(h.model_id) && r.str(h.architecture);
  h.n_layers = r.u32();
  h.split_layer = r.u32();
  const std::uint32_t dtype = r.u32();
  h.hidden = r.u32();
  h.hc_mult = r.u32();
  h.context = r.u32();
  const std::uint32_t taps = r.u32();
  if (taps > 64) return false;
  h.tap_layers.resize(taps);
  for (auto &l : h.tap_layers) l = r.u32();
  h.tap_window = r.u32();
  if (!ok_strings || !r.ok() || role > 1 || dtype > 2) return false;
  h.role = static_cast<NodeRole>(role);
  h.dtype = static_cast<BoundaryDtype>(dtype);
  return true;
}

std::vector<std::uint8_t> encode_hello(const HelloInfo &h) {
  ByteWriter w;
  write_hello(w, h);
  return std::move(w.data());
}

Status decode_hello(const std::uint8_t *p, std::size_t n, HelloInfo &h) {
  ByteReader r(p, n);
  return read_hello(r, h) && r.remaining() == 0 ? Status::Ok : Status::BadPayload;
}

std::string hello_incompatibility(const HelloInfo &m, const HelloInfo &w) {
  auto num = [](const char *what, std::uint64_t a, std::uint64_t b) {
    return std::string(what) + " differs: master " + std::to_string(a) + ", worker " +
           std::to_string(b);
  };
  auto text = [](const char *what, const std::string &a, const std::string &b) {
    return std::string(what) + " differs: master '" + a + "', worker '" + b + "'";
  };
  if (m.role != NodeRole::Master || w.role != NodeRole::Worker)
    return "roles must be master (connecting) and worker (listening)";
  if (m.build_id != w.build_id) return text("build", m.build_id, w.build_id);
  if (m.model_id != w.model_id) return text("model", m.model_id, w.model_id);
  if (m.architecture != w.architecture) return text("architecture", m.architecture, w.architecture);
  if (m.n_layers != w.n_layers) return num("layer count", m.n_layers, w.n_layers);
  if (m.split_layer != w.split_layer) return num("split layer", m.split_layer, w.split_layer);
  if (m.split_layer == 0 || m.split_layer >= m.n_layers)
    return "split layer " + std::to_string(m.split_layer) + " is outside (0, " +
           std::to_string(m.n_layers) + ")";
  if (m.dtype != w.dtype)
    return num("boundary dtype", static_cast<std::uint32_t>(m.dtype),
               static_cast<std::uint32_t>(w.dtype));
  if (m.hidden != w.hidden) return num("hidden size", m.hidden, w.hidden);
  if (m.hc_mult != w.hc_mult) return num("hc_mult", m.hc_mult, w.hc_mult);
  if (m.context != w.context) return num("context size", m.context, w.context);
  for (std::uint32_t l : m.tap_layers)
    if (l < m.split_layer || l >= m.n_layers)
      return "the draft reads layer " + std::to_string(l) +
             ", which the worker does not run (it has layers " + std::to_string(m.split_layer) +
             " to " + std::to_string(m.n_layers - 1) + ")";
  return {};
}

std::vector<std::uint8_t> encode_hello_ack(const HelloAck &a) {
  ByteWriter w;
  w.u32(a.accepted ? 1u : 0u);
  w.str(a.reason);
  write_hello(w, a.worker);
  return std::move(w.data());
}

Status decode_hello_ack(const std::uint8_t *p, std::size_t n, HelloAck &a) {
  ByteReader r(p, n);
  const std::uint32_t accepted = r.u32();
  if (!r.str(a.reason) || accepted > 1 || !read_hello(r, a.worker) || r.remaining() != 0)
    return Status::BadPayload;
  a.accepted = accepted == 1;
  return Status::Ok;
}

// ---- SESSION_BEGIN -------------------------------------------------------------------------

std::vector<std::uint8_t> encode_session_params(const SessionParams &p) {
  ByteWriter w;
  w.u32(p.max_tokens);
  w.u64(p.seed);
  w.u32(static_cast<std::uint32_t>(p.result_mode));
  w.u32(p.topk);
  return std::move(w.data());
}

Status decode_session_params(const std::uint8_t *p, std::size_t n, SessionParams &out) {
  ByteReader r(p, n);
  out.max_tokens = r.u32();
  out.seed = r.u64();
  const std::uint32_t mode = r.u32();
  out.topk = r.u32();
  if (!r.ok() || r.remaining() != 0 || mode > 1) return Status::BadPayload;
  out.result_mode = static_cast<ResultMode>(mode);
  return Status::Ok;
}

// ---- steps ---------------------------------------------------------------------------------

std::int32_t StepRef::token(std::uint32_t i) const {
  const std::uint8_t *q = tokens + 4ull * i;
  return static_cast<std::int32_t>(static_cast<std::uint32_t>(q[0]) | (static_cast<std::uint32_t>(q[1]) << 8) |
                                   (static_cast<std::uint32_t>(q[2]) << 16) | (static_cast<std::uint32_t>(q[3]) << 24));
}

Status decode_step_ref(const std::uint8_t *p, std::size_t n, StepRef &out) {
  ByteReader r(p, n);
  out.pos_base = r.u32();
  out.n_tokens = r.u32();
  out.boundary_bytes = r.u64();
  out.carry_bytes = r.u64();
  if (!r.ok()) return Status::BadPayload;
  // Bound every length by what the buffer holds before using it (no overflow, no allocation).
  if (out.n_tokens > r.remaining() / 4) return Status::BadPayload;
  out.tokens = r.bytes(4ull * out.n_tokens);
  if (!r.ok()) return Status::BadPayload;
  if (out.carry_bytes > r.remaining() || out.boundary_bytes > r.remaining() - out.carry_bytes)
    return Status::BadPayload;
  out.carry = r.bytes(static_cast<std::size_t>(out.carry_bytes));
  out.prompt_end = 0;
  // The optional u32 follows the carry and precedes the boundary. Its
  // presence is unambiguous because the boundary size is already known.
  if (r.remaining() == out.boundary_bytes + 4) {
    out.prompt_end = r.u32();
  } else if (r.remaining() != out.boundary_bytes) {
    return Status::BadPayload;
  }
  out.boundary = r.bytes(static_cast<std::size_t>(out.boundary_bytes));
  return r.ok() && r.remaining() == 0 ? Status::Ok : Status::BadPayload;
}

Status decode_step(const std::uint8_t *p, std::size_t n, StepView &out) {
  StepRef ref;
  const Status st = decode_step_ref(p, n, ref);
  if (st != Status::Ok) return st;
  out.pos_base = ref.pos_base;
  out.n_tokens = ref.n_tokens;
  out.prompt_end = ref.prompt_end;
  out.token_ids.resize(ref.n_tokens);
  for (std::uint32_t i = 0; i < ref.n_tokens; ++i) out.token_ids[i] = ref.token(i);
  out.boundary = ref.boundary;
  out.boundary_bytes = ref.boundary_bytes;
  out.carry = ref.carry;
  out.carry_bytes = ref.carry_bytes;
  return Status::Ok;
}

std::size_t encode_step_prefix_into(std::uint8_t *dst, std::size_t cap, std::uint32_t pos_base,
                                    const std::int32_t *tokens, std::uint32_t n_tokens,
                                    std::uint64_t boundary_bytes, const void *carry,
                                    std::uint64_t carry_bytes, std::uint32_t prompt_end) {
  const std::size_t need = step_prefix_size(n_tokens, carry_bytes, prompt_end);
  if (cap < need) return 0;
  auto put32 = [&](std::size_t off, std::uint32_t v) { for (int i = 0; i < 4; ++i) dst[off + i] = static_cast<std::uint8_t>(v >> (8 * i)); };
  auto put64 = [&](std::size_t off, std::uint64_t v) { for (int i = 0; i < 8; ++i) dst[off + i] = static_cast<std::uint8_t>(v >> (8 * i)); };
  put32(0, pos_base);
  put32(4, n_tokens);
  put64(8, boundary_bytes);
  put64(16, carry_bytes);
  for (std::uint32_t i = 0; i < n_tokens; ++i) put32(24 + 4ull * i, static_cast<std::uint32_t>(tokens[i]));
  if (carry_bytes) std::memcpy(dst + 24 + 4ull * n_tokens, carry, static_cast<std::size_t>(carry_bytes));
  if (prompt_end) put32(need - 4, prompt_end);
  return need;
}

std::vector<std::uint8_t> encode_step_prefix(std::uint32_t pos_base, const std::int32_t *tokens,
                                             std::uint32_t n_tokens, std::uint64_t boundary_bytes,
                                             const void *carry, std::uint64_t carry_bytes,
                                             std::uint32_t prompt_end) {
  std::vector<std::uint8_t> v(step_prefix_size(n_tokens, carry_bytes, prompt_end));
  encode_step_prefix_into(v.data(), v.size(), pos_base, tokens, n_tokens, boundary_bytes, carry, carry_bytes,
                          prompt_end);
  return v;
}

// ---- RESULT --------------------------------------------------------------------------------

std::int32_t ResultRef::id(std::size_t i) const {
  const std::uint8_t *q = ids + 4 * i;
  return static_cast<std::int32_t>(static_cast<std::uint32_t>(q[0]) | (static_cast<std::uint32_t>(q[1]) << 8) |
                                   (static_cast<std::uint32_t>(q[2]) << 16) | (static_cast<std::uint32_t>(q[3]) << 24));
}
float ResultRef::logit(std::size_t i) const {
  const std::uint8_t *q = logits + 4 * i;
  return std::bit_cast<float>(static_cast<std::uint32_t>(q[0]) | (static_cast<std::uint32_t>(q[1]) << 8) |
                              (static_cast<std::uint32_t>(q[2]) << 16) | (static_cast<std::uint32_t>(q[3]) << 24));
}

Status decode_result_ref(const std::uint8_t *p, std::size_t n, ResultRef &x) {
  ByteReader r(p, n);
  const std::uint32_t mode = r.u32();
  x.n_tokens = r.u32();
  x.k = r.u32();
  x.us_h2d = r.u32();
  x.us_compute = r.u32();
  x.us_head = r.u32();
  x.carry_bytes = r.u32();
  if (!r.ok() || mode > 1) return Status::BadPayload;
  x.mode = static_cast<ResultMode>(mode);
  if (x.mode == ResultMode::Argmax && x.k != 1) return Status::BadPayload;
  const std::uint64_t entries = static_cast<std::uint64_t>(x.n_tokens) * x.k;
  const std::uint64_t per_entry = x.mode == ResultMode::Argmax ? 4 : 8;
  if (x.n_tokens != 0 && x.k > r.remaining() / per_entry / x.n_tokens) return Status::BadPayload;
  if (entries > r.remaining() / per_entry) return Status::BadPayload;
  x.ids = r.bytes(static_cast<std::size_t>(entries * 4));
  x.logits = x.mode == ResultMode::TopK ? r.bytes(static_cast<std::size_t>(entries * 4)) : nullptr;
  if (x.carry_bytes > r.remaining()) return Status::BadPayload;
  x.carry = r.bytes(x.carry_bytes);
  return r.ok() && r.remaining() == 0 ? Status::Ok : Status::BadPayload;
}

std::size_t encode_result_into(std::uint8_t *dst, std::size_t cap, ResultMode mode, std::uint32_t n_tokens,
                               std::uint32_t k, const std::int32_t *ids, const float *logits,
                               std::uint32_t us_h2d, std::uint32_t us_compute, std::uint32_t us_head,
                               const void *carry, std::uint32_t carry_bytes) {
  const std::size_t need = result_size(mode, n_tokens, k, carry_bytes);
  if (cap < need) return 0;
  auto put32 = [&](std::size_t off, std::uint32_t v) { for (int i = 0; i < 4; ++i) dst[off + i] = static_cast<std::uint8_t>(v >> (8 * i)); };
  put32(0, static_cast<std::uint32_t>(mode));
  put32(4, n_tokens);
  put32(8, k);
  put32(12, us_h2d);
  put32(16, us_compute);
  put32(20, us_head);
  put32(24, carry_bytes);
  const std::size_t entries = static_cast<std::size_t>(n_tokens) * k;
  for (std::size_t i = 0; i < entries; ++i) put32(28 + 4 * i, static_cast<std::uint32_t>(ids[i]));
  std::size_t off = 28 + 4 * entries;
  if (mode == ResultMode::TopK) {
    for (std::size_t i = 0; i < entries; ++i) put32(off + 4 * i, std::bit_cast<std::uint32_t>(logits[i]));
    off += 4 * entries;
  }
  if (carry_bytes) std::memcpy(dst + off, carry, carry_bytes);
  return need;
}

std::vector<std::uint8_t> encode_result(const ResultPayload &x) {
  const std::size_t entries = static_cast<std::size_t>(x.n_tokens) * x.k;
  // Same validation the decoder applies: ids/logits must match the declared shape.
  std::vector<std::uint8_t> v(result_size(x.mode, x.n_tokens, x.k, static_cast<std::uint32_t>(x.carry.size())));
  if (x.ids.size() != entries || (x.mode == ResultMode::TopK && x.logits.size() != entries)) v.clear();
  else encode_result_into(v.data(), v.size(), x.mode, x.n_tokens, x.k, x.ids.data(), x.logits.data(), x.us_h2d, x.us_compute, x.us_head, x.carry.data(), static_cast<std::uint32_t>(x.carry.size()));
  return v;
}

Status decode_result(const std::uint8_t *p, std::size_t n, ResultPayload &x) {
  ResultRef ref;
  const Status st = decode_result_ref(p, n, ref);
  if (st != Status::Ok) return st;
  x.mode = ref.mode; x.n_tokens = ref.n_tokens; x.k = ref.k;
  x.us_h2d = ref.us_h2d; x.us_compute = ref.us_compute; x.us_head = ref.us_head;
  const std::size_t entries = static_cast<std::size_t>(ref.n_tokens) * ref.k;
  x.ids.resize(entries);
  for (std::size_t i = 0; i < entries; ++i) x.ids[i] = ref.id(i);
  x.logits.clear();
  if (ref.mode == ResultMode::TopK) {
    x.logits.resize(entries);
    for (std::size_t i = 0; i < entries; ++i) x.logits[i] = ref.logit(i);
  }
  x.carry.assign(ref.carry, ref.carry + ref.carry_bytes);
  return Status::Ok;
}

// ---- ROLLBACK / ERROR ----------------------------------------------------------------------

std::vector<std::uint8_t> encode_rollback(std::uint32_t pos) {
  ByteWriter w;
  w.u32(pos);
  return std::move(w.data());
}

Status decode_rollback(const std::uint8_t *p, std::size_t n, std::uint32_t &pos) {
  ByteReader r(p, n);
  pos = r.u32();
  return r.ok() && r.remaining() == 0 ? Status::Ok : Status::BadPayload;
}

namespace {
inline void put32(std::uint8_t *d, std::uint32_t v) {
  d[0] = std::uint8_t(v); d[1] = std::uint8_t(v >> 8); d[2] = std::uint8_t(v >> 16); d[3] = std::uint8_t(v >> 24);
}
inline std::uint32_t get32(const std::uint8_t *s) {
  return std::uint32_t(s[0]) | std::uint32_t(s[1]) << 8 | std::uint32_t(s[2]) << 16 | std::uint32_t(s[3]) << 24;
}
inline void putf(std::uint8_t *d, float f) { std::uint32_t v; std::memcpy(&v, &f, 4); put32(d, v); }
inline float getf(const std::uint8_t *s) { const std::uint32_t v = get32(s); float f; std::memcpy(&f, &v, 4); return f; }
}  // namespace

std::int32_t ExpertStepView::id(std::uint32_t i) const { return std::int32_t(get32(ids + 4ull * i)); }
float ExpertStepView::weight(std::uint32_t i) const { return getf(weights + 4ull * i); }
float ExpertStepView::in(std::uint32_t i) const { return getf(input + 4ull * i); }
float ExpertResultView::value(std::uint32_t i) const { return getf(sum + 4ull * i); }

std::size_t encode_expert_step_into(std::uint8_t *dst, std::size_t cap, std::uint32_t layer, std::uint32_t hidden,
                                    std::uint32_t n_experts, const std::int32_t *ids, const float *weights,
                                    const float *input) {
  const std::size_t need = expert_step_size(hidden, n_experts);
  if (cap < need) return 0;
  put32(dst, layer); put32(dst + 4, hidden); put32(dst + 8, n_experts);
  std::uint8_t *p = dst + 12;
  for (std::uint32_t i = 0; i < n_experts; ++i, p += 4) put32(p, std::uint32_t(ids[i]));
  for (std::uint32_t i = 0; i < n_experts; ++i, p += 4) putf(p, weights[i]);
  for (std::uint32_t i = 0; i < hidden; ++i, p += 4) putf(p, input[i]);
  return need;
}

Status decode_expert_step(const std::uint8_t *p, std::size_t n, ExpertStepView &out) {
  if (n < 12) return Status::BadPayload;
  out.layer = get32(p); out.hidden = get32(p + 4); out.n_experts = get32(p + 8);
  if (out.hidden > (1u << 20) || out.n_experts > (1u << 16)) return Status::BadPayload;
  if (n != expert_step_size(out.hidden, out.n_experts)) return Status::BadPayload;
  out.ids = p + 12;
  out.weights = out.ids + 4ull * out.n_experts;
  out.input = out.weights + 4ull * out.n_experts;
  return Status::Ok;
}

std::size_t encode_expert_result_into(std::uint8_t *dst, std::size_t cap, std::uint32_t layer, std::uint32_t hidden,
                                      std::uint32_t us_compute, const float *sum) {
  const std::size_t need = expert_result_size(hidden);
  if (cap < need) return 0;
  put32(dst, layer); put32(dst + 4, hidden); put32(dst + 8, us_compute);
  std::uint8_t *q = dst + 12;
  for (std::uint32_t i = 0; i < hidden; ++i, q += 4) putf(q, sum[i]);
  return need;
}

Status decode_expert_result(const std::uint8_t *p, std::size_t n, ExpertResultView &out) {
  if (n < 12) return Status::BadPayload;
  out.layer = get32(p); out.hidden = get32(p + 4); out.us_compute = get32(p + 8);
  if (out.hidden > (1u << 20) || n != expert_result_size(out.hidden)) return Status::BadPayload;
  out.sum = p + 12;
  return Status::Ok;
}

std::vector<std::uint8_t> encode_ack(const AckPayload &a) {
  ByteWriter w;
  w.u16(static_cast<std::uint16_t>(a.acked));
  w.u32(a.code);
  w.str(a.message);
  return std::move(w.data());
}

Status decode_ack(const std::uint8_t *p, std::size_t n, AckPayload &a) {
  ByteReader r(p, n);
  const std::uint16_t t = r.u16();
  a.code = r.u32();
  if (!r.str(a.message) || r.remaining() != 0 || !msg_type_valid(t)) return Status::BadPayload;
  a.acked = static_cast<MsgType>(t);
  return Status::Ok;
}

std::vector<std::uint8_t> encode_error(const ErrorPayload &e) {
  ByteWriter w;
  w.u32(e.code);
  w.str(e.message);
  return std::move(w.data());
}

Status decode_error(const std::uint8_t *p, std::size_t n, ErrorPayload &e) {
  ByteReader r(p, n);
  e.code = r.u32();
  if (!r.str(e.message) || r.remaining() != 0) return Status::BadPayload;
  return Status::Ok;
}

}  // namespace zeromoe::net
