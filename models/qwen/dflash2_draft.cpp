// dflash2_draft.cpp -- see dflash2_draft.hpp and docs/design/dflash2-block-drafter.md.
// Op sequence follows llama.cpp src/models/dflash.cpp (8baabd53): build_dflash2_conv,
// llama_model_dflash::graph<false>. The selector lattice is not implemented here:
// v1 proposes per-slot argmax so the acceptance harness can run; the lattice is
// what turns the block into a coherent chain and comes next.
#include "dflash2_draft.hpp"

#include "dflash2_config.hpp"
#include "gguf_loader.hpp"
#include "live_telemetry.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

#include <cuda_runtime.h>

namespace zeromoe::dflash2 {
namespace {

struct GgufFile {
  gguf_context *g = nullptr;
  ggml_context *meta = nullptr;
  std::string path;
  ~GgufFile() {
    if (g) gguf_free(g);
    if (meta) ggml_free(meta);
  }
  bool open(const std::string &p, std::string &err) {
    path = p;
    gguf_init_params ip = {};
    ip.no_alloc = true;
    ip.ctx = &meta;
    g = gguf_init_from_file(p.c_str(), ip);
    if (!g) { err = "cannot read GGUF " + p; return false; }
    return true;
  }
  int64_t key(const std::string &k) const { return gguf_find_key(g, k.c_str()); }
  double num(const std::string &k, double def = NAN) const {
    const int64_t id = key(k);
    if (id < 0) return def;
    switch (gguf_get_kv_type(g, id)) {
      case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
      case GGUF_TYPE_INT32: return gguf_get_val_i32(g, id);
      case GGUF_TYPE_UINT64: return (double)gguf_get_val_u64(g, id);
      case GGUF_TYPE_INT64: return (double)gguf_get_val_i64(g, id);
      case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(g, id);
      case GGUF_TYPE_BOOL: return gguf_get_val_bool(g, id) ? 1.0 : 0.0;
      default: return def;
    }
  }
  size_t offset(const std::string &name) const {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    return id < 0 ? SIZE_MAX : gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
  }
  ggml_tensor *tensor(const std::string &name) const {
    return ggml_get_tensor(meta, name.c_str());
  }
};

static float bf16_to_f32(uint16_t bits) {
  uint32_t u = (uint32_t)bits << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

bool read_at(const std::string &path, size_t off, void *dst, size_t n) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  const bool ok = fseeko(f, (off_t)off, SEEK_SET) == 0 && std::fread(dst, 1, n, f) == n;
  std::fclose(f);
  return ok;
}

}  // namespace

struct Draft::Impl {
  // hyper-parameters
  int n_layer = 0, D = 0, F = 0, H = 0, Hkv = 0, hd = 0, swa = 0, T = 0;
  int mask_id = 0, n_vocab = 0, group = 0, kernel = 0, rank = 0, topk = 0, proj = 0;
  float base = 10000.0f, eps = 0.0f;
  std::vector<int> taps;

  ggml_backend_t be = nullptr;
  int device = 0;
  ggml_context *wctx = nullptr;
  ggml_backend_buffer_t wbuf = nullptr;
  std::map<std::string, ggml_tensor *> w;

  std::vector<ggml_tensor *> k_ring, v_ring;   // per layer F32 [hd, swa, Hkv]
  std::vector<int> ring_pos;                   // position in each ring slot

  // head restricted to the draft vocabulary (ids ascending)
  ggml_tensor *head = nullptr;                 // [n_sub, D]
  std::vector<int32_t> sub_ids;

  // DFlash2 selector lattice. The rank-256 transition tables live in host RAM
  // (2 x n_vocab x rank BF16 = 254 MB, gathered per round); only the small gate
  // projection is device-resident.
  bool selector = false;
  ggml_tensor *sel_hidden = nullptr;           // [D, rank] BF16
  std::vector<uint16_t> sel_prev_bits, sel_next_bits;  // [n_vocab, rank] BF16
  ggml_tensor *d_cands = nullptr;              // [topk, T] I32
  ggml_tensor *d_unary = nullptr;              // [topk, T] F32
  ggml_tensor *d_gate = nullptr;               // [rank, T] F32

  // target token embedding, host side
  std::string target_path;
  size_t embd_off = 0, embd_row = 0;
  std::vector<float> mask_embd;  // dequantised mask-token row, constant per load
  ggml_type embd_type = GGML_TYPE_F32;

  // inject graph
  ggml_context *ictx = nullptr;
  ggml_cgraph *igraph = nullptr;
  ggml_gallocr_t ialloc = nullptr;
  ggml_tensor *i_feat = nullptr, *i_pos = nullptr, *i_slot = nullptr;

  // block graph
  ggml_context *dctx = nullptr;
  ggml_cgraph *dgraph = nullptr;
  ggml_gallocr_t dalloc = nullptr;
  ggml_tensor *d_x = nullptr, *d_pos = nullptr, *d_mask = nullptr, *d_logits = nullptr;
  ggml_tensor *d_hidden = nullptr;

  ~Impl() {
    if (ialloc) ggml_gallocr_free(ialloc);
    if (dalloc) ggml_gallocr_free(dalloc);
    if (ictx) ggml_free(ictx);
    if (dctx) ggml_free(dctx);
    zeromoe::live::release(this);
    if (wbuf) ggml_backend_buffer_free(wbuf);
    if (wctx) ggml_free(wctx);
    if (be) ggml_backend_free(be);
  }

  ggml_tensor *W(const std::string &n) const {
    auto it = w.find(n);
    return it == w.end() ? nullptr : it->second;
  }
  ggml_tensor *rms(ggml_context *c, ggml_tensor *x, ggml_tensor *wt) const {
    auto *y = ggml_rms_norm(c, x, eps);
    return wt ? ggml_mul(c, y, wt) : y;
  }
  ggml_tensor *rope(ggml_context *c, ggml_tensor *x, ggml_tensor *pos) const {
    return ggml_rope_ext(c, x, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, base,
                         1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
  }

  // Dynamic conv (llama.cpp build_dflash2_conv). hidden/dynamic are [D, T];
  // base is [D, kernel, 2]; side selects the coefficient/bias half. Returns
  // sum_tap (coeff_tap + base_tap) * hidden_shifted_by_tap.
  ggml_tensor *conv(ggml_context *c, ggml_tensor *hidden, ggml_tensor *dynamic,
                    ggml_tensor *base_t, int side) const {
    const int64_t g = D / group;
    auto *blocks = ggml_reshape_3d(c, hidden, D, T, 1);
    auto *coeffs = ggml_reshape_4d(c, dynamic, g, kernel, 2, T);
    auto *coeff_side = ggml_view_3d(c, coeffs, g, kernel, T, coeffs->nb[1],
                                    coeffs->nb[3], side * coeffs->nb[2]);
    auto *coeff_all = ggml_reshape_4d(c, ggml_cont(c, coeff_side), 1, g, kernel, T);
    coeff_all = ggml_repeat_4d(c, coeff_all, group, g, kernel, T);
    auto *base_side = ggml_reshape_4d(
        c, ggml_view_1d(c, base_t, D * kernel, side * base_t->nb[2]), group, g,
        kernel, 1);
    auto *weight_all = ggml_add(c, coeff_all, base_side);
    const int64_t n_taps = std::min<int64_t>(kernel, T);
    ggml_tensor *result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
      ggml_tensor *values = blocks;
      if (tap > 0) {
        auto *previous = ggml_view_3d(c, blocks, D, T - tap, 1, blocks->nb[1],
                                      blocks->nb[2], 0);
        values = ggml_pad_ext(c, previous, 0, 0, tap, 0, 0, 0, 0, 0);
      }
      values = ggml_reshape_2d(c, values, D, T);
      auto *weight = ggml_reshape_2d(
          c, ggml_cont(c, ggml_view_4d(c, weight_all, group, g, 1, T,
                                       weight_all->nb[1], weight_all->nb[2],
                                       weight_all->nb[3], tap * weight_all->nb[2])),
          D, T);
      auto *term = ggml_mul(c, weight, values);
      result = result ? ggml_add(c, result, term) : term;
    }
    return result;
  }

  // Grouped-query attention over [ring | block]; returns [D, T].
  ggml_tensor *attention(ggml_context *c, int il, ggml_tensor *cur) const {
    const std::string p = "blk." + std::to_string(il) + ".";
    auto *q = ggml_reshape_3d(c, ggml_mul_mat(c, W(p + "attn_q.weight"), cur), hd, H, T);
    auto *k = ggml_reshape_3d(c, ggml_mul_mat(c, W(p + "attn_k.weight"), cur), hd, Hkv, T);
    auto *v = ggml_reshape_3d(c, ggml_mul_mat(c, W(p + "attn_v.weight"), cur), hd, Hkv, T);
    q = rope(c, rms(c, q, W(p + "attn_q_norm.weight")), d_pos);
    k = rope(c, rms(c, k, W(p + "attn_k_norm.weight")), d_pos);
    // Rings are [hd, swa, Hkv]; bring the block's K/V to [hd, T, Hkv] so the
    // concat runs along the position axis, not the head axis.
    k = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
    v = ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3));
    auto *keys = ggml_concat(c, k_ring[size_t(il)], k, 1);
    auto *vals = ggml_concat(c, v_ring[size_t(il)], v, 1);
    const int64_t N = keys->ne[1];
    const int64_t rep = H / Hkv;
    // q: [hd, H, T] -> [hd, T, rep, Hkv]; k/v: [hd, N, 1, Hkv]
    auto *qp = ggml_reshape_4d(c, ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3)), hd, T, rep, Hkv);
    auto *kp = ggml_reshape_4d(c, keys, hd, N, 1, Hkv);
    auto *vp = ggml_reshape_4d(c, vals, hd, N, 1, Hkv);
    auto *kq = ggml_mul_mat(c, kp, qp);                        // [N, T, rep, Hkv]
    kq = ggml_reshape_3d(c, kq, N, T, H);
    kq = ggml_soft_max_ext(c, kq, d_mask, 1.0f / std::sqrt((float)hd), 0.0f);
    // values, not keys: out[d,t] = sum_j p[j,t] * V[j,d]
    auto *vt = ggml_reshape_4d(c, ggml_cont(c, ggml_transpose(c, vals)), N, hd, 1, Hkv);
    auto *kq4 = ggml_reshape_4d(c, kq, N, T, rep, Hkv);
    auto *o = ggml_mul_mat(c, vt, kq4);                        // [hd, T, rep, Hkv]
    o = ggml_reshape_3d(c, o, hd, T, H);
    o = ggml_permute(c, o, 0, 2, 1, 3);                        // [hd, H, T]
    auto *ctx2d = ggml_reshape_2d(c, ggml_cont(c, o), (int64_t)hd * H, T);
    return ggml_mul_mat(c, W(p + "attn_output.weight"), ctx2d);
  }

  ggml_tensor *layer(ggml_context *c, int il, ggml_tensor *inp) const {
    const std::string p = "blk." + std::to_string(il) + ".";
    auto *a = rms(c, inp, W(p + "attn_norm.weight"));
    auto *dyn = ggml_mul_mat(c, W(p + "attn_conv_proj.weight"), a);  // [proj, T]
    a = conv(c, a, dyn, W(p + "attn_conv_base"), 0);
    auto *attn = attention(c, il, a);
    auto *cur = conv(c, attn, dyn, W(p + "attn_conv_base"), 1);
    auto *inp2 = ggml_add(c, cur, inp);
    auto *b = rms(c, inp2, W(p + "ffn_norm.weight"));
    auto *dyn2 = ggml_mul_mat(c, W(p + "ffn_conv_proj.weight"), b);
    b = conv(c, b, dyn2, W(p + "ffn_conv_base"), 0);
    auto *g = ggml_mul_mat(c, W(p + "ffn_gate.weight"), b);
    auto *u = ggml_mul_mat(c, W(p + "ffn_up.weight"), b);
    b = ggml_mul(c, ggml_silu(c, g), u);
    b = ggml_mul_mat(c, W(p + "ffn_down.weight"), b);
    b = conv(c, b, dyn2, W(p + "ffn_conv_base"), 1);
    return ggml_add(c, b, inp2);
  }

  bool build_inject(std::string &err) {
    ggml_init_params ip = {256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
    ictx = ggml_init(ip);
    auto *c = ictx;
    i_feat = ggml_new_tensor_2d(c, GGML_TYPE_F32, (int64_t)taps.size() * D, 1);
    i_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    i_slot = ggml_new_tensor_1d(c, GGML_TYPE_I64, 1);
    for (auto *t : {i_feat, i_pos, i_slot}) ggml_set_input(t);
    igraph = ggml_new_graph(c);
    auto *f = rms(c, ggml_mul_mat(c, W("fc.weight"), i_feat), W("enc.output_norm.weight"));
    for (int il = 0; il < n_layer; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      // Norm and rope are PER HEAD: reshape to [hd, Hkv, 1] first. A flat
      // [Hkv*hd, 1] row would rope only the first head (n_dims = hd), leaving
      // every other kv head unrotated.
      auto *k = ggml_reshape_3d(c, ggml_mul_mat(c, W(p + "attn_k.weight"), f),
                                hd, Hkv, 1);
      k = rope(c, rms(c, k, W(p + "attn_k_norm.weight")), i_pos);  // [hd, Hkv, 1]
      auto *v = ggml_reshape_3d(c, ggml_mul_mat(c, W(p + "attn_v.weight"), f),
                                hd, Hkv, 1);
      // Rings are [hd, swa, Hkv]: bring the row to [hd, 1, Hkv] for set_rows.
      auto *ks = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
      auto *vs = ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3));
      ggml_build_forward_expand(
          igraph, ggml_set_rows(c, k_ring[size_t(il)], ks,
                                ggml_reshape_1d(c, i_slot, 1)));
      ggml_build_forward_expand(
          igraph, ggml_set_rows(c, v_ring[size_t(il)], vs,
                                ggml_reshape_1d(c, i_slot, 1)));
    }
    ialloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(ialloc, igraph)) {
      err = "inject graph allocation failed";
      return false;
    }
    return true;
  }

  bool build_draft(std::string &err) {
    const int64_t N = swa + T;
    ggml_init_params ip = {4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8192, false),
                           nullptr, true};
    dctx = ggml_init(ip);
    auto *c = dctx;
    d_x = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, T);
    d_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, T);
    d_mask = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, T);
    for (auto *t : {d_x, d_pos, d_mask}) ggml_set_input(t);
    dgraph = ggml_new_graph_custom(c, 8192, false);
    auto *cur = d_x;
    for (int il = 0; il < n_layer; ++il) cur = layer(c, il, cur);
    d_hidden = rms(c, cur, W("output_norm.weight"));
    ggml_set_output(d_hidden);
    ggml_build_forward_expand(dgraph, d_hidden);
    d_logits = ggml_mul_mat(c, head, d_hidden);
    ggml_set_output(d_logits);
    ggml_build_forward_expand(dgraph, d_logits);
    if (selector && sel_hidden) {
      const int64_t n_sub = head->ne[1];
      // selector inputs: the top-k candidate ids per slot, their unary logits,
      // and the rank-256 gate (selector_hidden . hidden). The chain walk itself
      // runs on the host against the transition tables.
      d_cands = ggml_top_k(c, d_logits, (int)topk);
      ggml_set_output(d_cands);
      ggml_build_forward_expand(dgraph, d_cands);
      d_unary = ggml_reshape_2d(
          c, ggml_get_rows(c, ggml_reshape_3d(c, d_logits, 1, n_sub, T), d_cands),
          topk, T);
      ggml_set_output(d_unary);
      ggml_build_forward_expand(dgraph, d_unary);
      d_gate = ggml_mul_mat(c, sel_hidden, d_hidden);
      ggml_set_output(d_gate);
      ggml_build_forward_expand(dgraph, d_gate);
    }
    dalloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(dalloc, dgraph)) {
      err = "draft graph allocation failed";
      return false;
    }
    return true;
  }
};

Draft::Draft(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Draft::~Draft() = default;

// The trained block is anchor + (T-1) mask slots; only the mask slots become
// proposals (in-place denoising), so one draft() call proposes T-1 tokens.
int Draft::block_size() const { return impl_->T - 1; }
int Draft::trained_block_size() const { return impl_->T; }
int Draft::window() const { return impl_->swa; }
int Draft::n_embd() const { return impl_->D; }
int Draft::n_taps() const { return (int)impl_->taps.size(); }
const std::vector<int> &Draft::tap_layers() const { return impl_->taps; }
int Draft::mask_token() const { return impl_->mask_id; }

void Draft::reset() {
  auto &m = *impl_;
  const std::vector<float> zero((size_t)m.hd * m.swa * m.Hkv, 0.0f);
  for (size_t il = 0; il < m.k_ring.size(); ++il) {
    ggml_backend_tensor_set(m.k_ring[il], zero.data(), 0, ggml_nbytes(m.k_ring[il]));
    ggml_backend_tensor_set(m.v_ring[il], zero.data(), 0, ggml_nbytes(m.v_ring[il]));
  }
  m.ring_pos.assign((size_t)m.swa, INT_MIN);
}

bool Draft::inject(const float *features, int pos, double *ms) {
  auto &m = *impl_;
  const auto t0 = std::chrono::steady_clock::now();
  if (!features || pos < 0) return false;
  const int slot = pos % m.swa;
  const int32_t p = pos;
  const int64_t s = slot;
  // Queued on the backend stream, no host wait: the round injects one row per
  // accepted token, and draft() synchronizes once before reading its outputs.
  // Each upload is stream-ordered after the previous row's inject graph.
  ggml_backend_tensor_set_async(m.be, m.i_feat, features, 0, (size_t)m.taps.size() * m.D * sizeof(float));
  ggml_backend_tensor_set_async(m.be, m.i_pos, &p, 0, sizeof(p));
  ggml_backend_tensor_set_async(m.be, m.i_slot, &s, 0, sizeof(s));
  if (ggml_backend_graph_compute_async(m.be, m.igraph) != GGML_STATUS_SUCCESS) return false;
  m.ring_pos[size_t(slot)] = pos;
  if (ms)
    *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

bool Draft::draft(int anchor_token, int anchor_pos, DraftResult &out) {
  auto &m = *impl_;
  const auto t0 = std::chrono::steady_clock::now();
  if (anchor_token < 0 || anchor_token >= m.n_vocab || anchor_pos < 0) return false;

  // Embedding rows come from the target's table, dequantised on the host.
  std::vector<uint8_t> raw(m.embd_row);
  std::vector<float> x((size_t)m.D * m.T);
  auto embed = [&](int tok, float *dst) {
    if (!read_at(m.target_path, m.embd_off + (size_t)tok * m.embd_row, raw.data(), m.embd_row))
      return false;
    ggml_get_type_traits(m.embd_type)->to_float(raw.data(), dst, m.D);
    return true;
  };
  if (m.mask_embd.empty()) {
    m.mask_embd.resize((size_t)m.D);
    if (!embed(m.mask_id, m.mask_embd.data())) { m.mask_embd.clear(); return false; }
  }
  if (!embed(anchor_token, x.data())) return false;
  for (int i = 1; i < m.T; ++i)
    std::memcpy(x.data() + (size_t)i * m.D, m.mask_embd.data(), (size_t)m.D * sizeof(float));
  ggml_backend_tensor_set_async(m.be, m.d_x, x.data(), 0, x.size() * sizeof(float));

  // Positions and block-causal mask over [ring | block].
  const int64_t N = m.swa + m.T;
  std::vector<int32_t> pos((size_t)m.T);
  for (int i = 0; i < m.T; ++i) pos[size_t(i)] = anchor_pos + i;
  ggml_backend_tensor_set_async(m.be, m.d_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
  std::vector<float> mask((size_t)N * m.T);
  const float kq_scale = 1.0f / std::sqrt((float)m.hd);
  for (int i = 0; i < m.T; ++i) {
    const int qpos = anchor_pos + i;
    for (int64_t j = 0; j < N; ++j) {
      bool visible;
      if (j < m.swa) {
        // The ring is written at slot = pos % swa, so concat index j IS ring slot
        // j: the position it holds is ring_pos[j], not a window-relative offset.
        const int kp = m.ring_pos[size_t(j)];
        visible = kp != INT_MIN && kp <= qpos && (qpos - kp) < m.swa;
      } else {
        visible = (j - m.swa) <= i;  // causal inside the block
      }
      mask[size_t(i) * N + size_t(j)] = visible ? 0.0f : -INFINITY;
    }
  }
  ggml_backend_tensor_set_async(m.be, m.d_mask, mask.data(), 0, mask.size() * sizeof(float));
  if (ggml_backend_graph_compute_async(m.be, m.dgraph) != GGML_STATUS_SUCCESS) return false;
  ggml_backend_synchronize(m.be);

  // head is [D, n_sub]; the draft vocabulary is its second dimension
  const int64_t n_sub = m.head->ne[1];
  // The selector reads only the device top-k; the full logits come back to the
  // host just for the per-slot argmax path.
  const bool use_selector = m.selector && m.d_cands && m.d_unary && m.d_gate;
  std::vector<float> logits;
  if (!use_selector) {
    logits.resize((size_t)n_sub * m.T);
    ggml_backend_tensor_get(m.d_logits, logits.data(), 0, logits.size() * sizeof(float));
  }

  // In-place denoising: block slot i is at position anchor_pos + i and its head
  // predicts the token AT that position (llama.cpp reads slots 1..block_size-1,
  // common/speculative.cpp dflash2 lattice walk). Slot 0 holds the anchor token
  // itself and is context, not a proposal.
  out.tokens.clear();
  out.confidence.clear();
  if (use_selector) {
    // Greedy lattice walk (llama.cpp's dflash2 walk): the score for candidate c
    // after predecessor p is successor[c] . (gate * predecessor[p]) + unary[c].
    const int64_t tk = m.topk, rk = m.rank;
    std::vector<int32_t> cands((size_t)tk * m.T);
    std::vector<float> unary((size_t)tk * m.T), gate((size_t)rk * m.T);
    ggml_backend_tensor_get(m.d_cands, cands.data(), 0, cands.size() * sizeof(int32_t));
    ggml_backend_tensor_get(m.d_unary, unary.data(), 0, unary.size() * sizeof(float));
    ggml_backend_tensor_get(m.d_gate, gate.data(), 0, gate.size() * sizeof(float));
    std::vector<float> cond((size_t)rk), sc((size_t)tk);
    int prev = anchor_token;  // full vocabulary id; slot 1's predecessor is the anchor
    for (int k = 1; k < m.T; ++k) {
      const uint16_t *pr = m.sel_prev_bits.data() + (size_t)prev * (size_t)rk;
      for (int64_t i = 0; i < rk; ++i)
        cond[size_t(i)] = gate[(size_t)k * rk + size_t(i)] * bf16_to_f32(pr[i]);
      int best = 0;
      float bv = -INFINITY;
      for (int64_t j = 0; j < tk; ++j) {
        const int32_t sub = cands[(size_t)k * tk + size_t(j)];
        const uint16_t *sr =
            m.sel_next_bits.data() + (size_t)m.sub_ids[size_t(sub)] * (size_t)rk;
        double acc = 0.0;
        for (int64_t i = 0; i < rk; ++i) acc += (double)bf16_to_f32(sr[i]) * cond[size_t(i)];
        sc[size_t(j)] = (float)acc + unary[(size_t)k * tk + size_t(j)];
        if (sc[size_t(j)] > bv) { bv = sc[size_t(j)]; best = (int)j; }
      }
      float sum = 0.0f;
      for (int64_t j = 0; j < tk; ++j) sum += std::exp(sc[size_t(j)] - bv);
      prev = m.sub_ids[size_t(cands[(size_t)k * tk + size_t(best)])];
      out.tokens.push_back(prev);
      out.confidence.push_back(sum > 0.0f ? 1.0f / sum : 0.0f);
    }
  } else {
    for (int i = 1; i < m.T; ++i) {
      const float *row = logits.data() + (size_t)i * n_sub;
      int best = 0;
      float bv = row[0];
      for (int64_t j = 1; j < n_sub; ++j)
        if (row[j] > bv) { bv = row[j]; best = (int)j; }
      float sum = 0.0f;
      for (int64_t j = 0; j < n_sub; ++j) sum += std::exp(row[j] - bv);
      out.tokens.push_back(m.sub_ids[size_t(best)]);
      out.confidence.push_back(sum > 0.0f ? 1.0f / sum : 0.0f);
    }
  }
  out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

std::unique_ptr<Draft> Draft::load(const std::string &draft_path,
                                   const std::string &target_path, int device,
                                   std::string &err, const std::string &vocab_path,
                                   const std::string &weight_type) {
  // The file's BF16 matrices are requantized on upload. q8_0 halves the
  // per-pass weight traffic of BF16; 4/5-bit types cut it further.
  ggml_type wtype = GGML_TYPE_Q8_0;
  if (weight_type == "q6_k") wtype = GGML_TYPE_Q6_K;
  else if (weight_type == "q5_k") wtype = GGML_TYPE_Q5_K;
  else if (weight_type == "q4_k") wtype = GGML_TYPE_Q4_K;
  else if (weight_type == "q4_0") wtype = GGML_TYPE_Q4_0;
  else if (weight_type != "q8_0") {
    err = "spec_dflash2_weights must be q8_0, q6_k, q5_k, q4_k or q4_0 (got \"" + weight_type + "\")";
    return nullptr;
  }
  auto m = std::make_unique<Impl>();
  m->device = device;
  if (cudaSetDevice(device) != cudaSuccess) { err = "cudaSetDevice failed"; return nullptr; }

  // 1. Validate metadata + topology with the same parser the engine uses.
  {
    GGUFFile f;
    if (!f.load_header(draft_path)) { err = "cannot parse " + draft_path; return nullptr; }
    Config cfg;
    if (!parse_config(f, cfg, err) || !validate_tensors(f, cfg, err)) return nullptr;
    m->n_layer = cfg.n_layer;
    m->D = cfg.n_embd;
    m->F = cfg.ffn_len;
    m->H = cfg.n_head;
    m->Hkv = cfg.n_head_kv;
    m->hd = cfg.key_len;
    m->swa = cfg.swa;
    m->T = cfg.block_size;
    m->n_vocab = cfg.n_vocab;
    m->group = cfg.conv_group;
    m->kernel = cfg.conv_kernel;
    m->rank = cfg.selector_rank;
    m->topk = cfg.selector_top_k;
    m->base = cfg.rope_base;
    m->eps = cfg.rms_eps;
    m->taps = cfg.target_layers;
    m->proj = (m->D / m->group) * m->kernel * 2;
  }
  m->selector = true;
  m->mask_id = 248077;

  // 2. Draft weights device-resident.
  GgufFile df;
  if (!df.open(draft_path, err)) return nullptr;
  m->be = ggml_backend_cuda_init(device);
  if (!m->be) { err = "CUDA backend init failed"; return nullptr; }
  {
    ggml_init_params ip = {256 * ggml_tensor_overhead(), nullptr, true};
    m->wctx = ggml_init(ip);
    // BF16 matrices take the requested weight type (k-quants need rows of a
    // multiple of 256; others stay Q8_0). Greedy, K=7, 600 tokens, RTX 5060 Ti:
    // draft 2.40 ms (q8_0) -> 2.13 (q4_k) / 2.08 (q4_0), tokens/round
    // 3.238 / 3.273 / 3.203, identical text. Sampled (gate 0.38, seeds
    // 777-780) q4_k emitted 2.72 tokens/round vs 2.86 for q8_0: keep q8_0.
    auto create = [&](const std::string &name, ggml_type type,
                      std::initializer_list<int64_t> ne) {
      if (type == GGML_TYPE_BF16)
        type = (ggml_blck_size(wtype) <= 32 || *ne.begin() % ggml_blck_size(wtype) == 0)
                   ? wtype : GGML_TYPE_Q8_0;
      auto *t = ggml_new_tensor(m->wctx, type, (int)ne.size(), ne.begin());
      ggml_set_name(t, name.c_str());
      m->w[name] = t;
    };
    for (int il = 0; il < m->n_layer; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      create(p + "attn_norm.weight", GGML_TYPE_F32, {m->D});
      create(p + "ffn_norm.weight", GGML_TYPE_F32, {m->D});
      create(p + "attn_q.weight", GGML_TYPE_BF16, {m->D, m->H * m->hd});
      create(p + "attn_k.weight", GGML_TYPE_BF16, {m->D, m->Hkv * m->hd});
      create(p + "attn_v.weight", GGML_TYPE_BF16, {m->D, m->Hkv * m->hd});
      create(p + "attn_output.weight", GGML_TYPE_BF16, {m->H * m->hd, m->D});
      create(p + "attn_q_norm.weight", GGML_TYPE_F32, {m->hd});
      create(p + "attn_k_norm.weight", GGML_TYPE_F32, {m->hd});
      create(p + "attn_conv_proj.weight", GGML_TYPE_BF16, {m->D, m->proj});
      create(p + "attn_conv_base", GGML_TYPE_F32, {m->D, m->kernel, 2});
      create(p + "ffn_gate.weight", GGML_TYPE_BF16, {m->D, m->F});
      create(p + "ffn_up.weight", GGML_TYPE_BF16, {m->D, m->F});
      create(p + "ffn_down.weight", GGML_TYPE_BF16, {m->F, m->D});
      create(p + "ffn_conv_proj.weight", GGML_TYPE_BF16, {m->D, m->proj});
      create(p + "ffn_conv_base", GGML_TYPE_F32, {m->D, m->kernel, 2});
    }
    create("fc.weight", GGML_TYPE_BF16, {(int64_t)m->taps.size() * m->D, m->D});
    create("enc.output_norm.weight", GGML_TYPE_F32, {m->D});
    create("output_norm.weight", GGML_TYPE_F32, {m->D});
    create("selector_hidden.weight", GGML_TYPE_BF16, {m->D, (int64_t)m->rank});
    m->sel_hidden = m->w["selector_hidden.weight"];
    m->wbuf = ggml_backend_alloc_ctx_tensors(m->wctx, m->be);
    if (!m->wbuf) { err = "draft weight allocation failed"; return nullptr; }
  }
  // Upload every tensor from the file (types match the validated topology).
  {
    std::vector<uint8_t> stage;
    for (auto &[name, t] : m->w) {
      const size_t off = df.offset(name);
      if (off == SIZE_MAX) { err = "missing tensor " + name; return nullptr; }
      if (ggml_is_quantized(t->type)) {
        // file holds BF16: widen to F32, then quantize row by row
        const int64_t ne = ggml_nelements(t), row = t->ne[0];
        stage.resize((size_t)ne * sizeof(uint16_t));
        if (!read_at(draft_path, off, stage.data(), stage.size())) { err = "cannot read " + name; return nullptr; }
        std::vector<float> f32((size_t)ne);
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(stage.data()), f32.data(), ne);
        std::vector<uint8_t> q(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, f32.data(), q.data(), 0, ne / row, row, nullptr);
        ggml_backend_tensor_set(t, q.data(), 0, q.size());
        continue;
      }
      const size_t n = ggml_nbytes(t);
      stage.resize(n);
      if (!read_at(draft_path, off, stage.data(), n)) { err = "cannot read " + name; return nullptr; }
      ggml_backend_tensor_set(t, stage.data(), 0, n);
    }
  }

  // 3. Sliding rings.
  {
    ggml_init_params ip = {64 * ggml_tensor_overhead(), nullptr, true};
    auto *rctx = ggml_init(ip);
    for (int il = 0; il < m->n_layer; ++il) {
      auto *k = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, m->hd, m->swa, m->Hkv);
      auto *v = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, m->hd, m->swa, m->Hkv);
      m->k_ring.push_back(k);
      m->v_ring.push_back(v);
    }
    if (!ggml_backend_alloc_ctx_tensors(rctx, m->be)) {
      ggml_free(rctx);
      err = "ring allocation failed";
      return nullptr;
    }
  }

  // 4. Head restricted to the draft vocabulary (the pack's list), gathered on the
  // host; a full 248k head does not fit beside the target's experts.
  {
    GGUFFile tf;
    if (!tf.load_header(target_path)) { err = "cannot parse target " + target_path; return nullptr; }
    if (vocab_path.empty()) {
      err = "a draft vocabulary (spec_draft_vocab, u32 id list) is required (the full head does not fit)";
      return nullptr;
    }
    FILE *vf = std::fopen(vocab_path.c_str(), "rb");
    if (!vf) {
      err = "cannot read vocab " + vocab_path;
      return nullptr;
    }
    std::fseek(vf, 0, SEEK_END);
    const long bytes = std::ftell(vf);
    std::fseek(vf, 0, SEEK_SET);
    m->sub_ids.resize((size_t)bytes / 4);
    if (std::fread(m->sub_ids.data(), 4, m->sub_ids.size(), vf) != m->sub_ids.size()) {
      std::fclose(vf);
      err = "short vocab read";
      return nullptr;
    }
    std::fclose(vf);
    const auto &meta = tf.tensors["output.weight"];
    const size_t row = meta.size_bytes / meta.shape[1];
    std::vector<uint8_t> rows(row * m->sub_ids.size());
    for (size_t i = 0; i < m->sub_ids.size(); ++i)
      if (!read_at(target_path, tf.tensors["output.weight"].offset + (size_t)m->sub_ids[i] * row,
                   rows.data() + i * row, row)) {
        err = "cannot read output.weight rows";
        return nullptr;
      }
    ggml_init_params ip = {8 * ggml_tensor_overhead(), nullptr, true};
    auto *hctx = ggml_init(ip);
    auto *h = ggml_new_tensor_2d(hctx, static_cast<ggml_type>(meta.type), meta.shape[0],
                                 (int64_t)m->sub_ids.size());
    if (!ggml_backend_alloc_ctx_tensors(hctx, m->be)) {
      ggml_free(hctx);
      err = "head allocation failed";
      return nullptr;
    }
    ggml_backend_tensor_set(h, rows.data(), 0, rows.size());
    m->head = h;
  }

  // 4b. Selector transition tables: rank-256 rows per vocabulary id, kept as
  // raw BF16 in host RAM (254 MB for both) and gathered per round.
  if (m->selector) {
    GgufFile sf;
    if (!sf.open(draft_path, err)) return nullptr;
    auto load_table = [&](const char *name, std::vector<uint16_t> &dst) {
      const size_t off = sf.offset(name);
      if (off == SIZE_MAX) { err = std::string("missing ") + name; return false; }
      const size_t row = ggml_row_size(GGML_TYPE_BF16, m->rank);
      dst.resize((size_t)m->n_vocab * row / sizeof(uint16_t));
      if (!read_at(draft_path, off, dst.data(), dst.size() * sizeof(uint16_t))) {
        err = std::string("cannot read ") + name;
        return false;
      }
      return true;
    };
    if (!load_table("selector_predecessor.weight", m->sel_prev_bits)) return nullptr;
    if (!load_table("selector_successor.weight", m->sel_next_bits)) return nullptr;
    LOG_INFO("[DFLASH2-SELECTOR] lattice enabled: rank=%d top_k=%d tables=%zu MB\n",
             m->rank, m->topk,
             (m->sel_prev_bits.size() + m->sel_next_bits.size()) * sizeof(uint16_t) >> 20);
  }

  // 5. Target embedding rows stay on the host.
  {
    GGUFFile tf;
    if (!tf.load_header(target_path)) { err = "cannot parse target"; return nullptr; }
    const auto &te = tf.tensors["token_embd.weight"];
    m->target_path = target_path;
    m->embd_type = static_cast<ggml_type>(te.type);
    m->embd_row = ggml_row_size(m->embd_type, m->D);
    m->embd_off = te.offset;
  }

  if (!m->build_inject(err) || !m->build_draft(err)) return nullptr;

  size_t held = ggml_backend_buffer_get_size(m->wbuf) + ggml_backend_buffer_get_size(m->head->buffer);
  if (!m->k_ring.empty()) held += ggml_backend_buffer_get_size(m->k_ring[0]->buffer);
  zeromoe::live::claim(m.get(), m->device, zeromoe::live::Region::Draft, held);
  auto d = std::unique_ptr<Draft>(new Draft(std::move(m)));
  d->reset();
  return d;
}

}  // namespace zeromoe::dflash2
