// dflash2_draft.cpp -- see dflash2_draft.hpp and docs/design/dflash2-block-drafter.md.
// Op sequence follows llama.cpp src/models/dflash.cpp (8baabd53): build_dflash2_conv,
// llama_model_dflash::graph<false>. The selector lattice is not implemented here:
// v1 proposes per-slot argmax so the acceptance harness can run; the lattice is
// what turns the block into a coherent chain and comes next.
#include "dflash2_draft.hpp"

#include "dflash2_config.hpp"
#include "gguf_loader.hpp"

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
  using DbgSink = std::vector<std::pair<std::string, ggml_tensor *>>;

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
  bool selector = false;                       // env ZEROMOE_DFLASH2_NO_SELECTOR clears it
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
  std::vector<ggml_tensor *> d_layer_out;
  DbgSink d_dbg;

  // head-only graph (gold-context check): [D, 1] -> restricted head -> [n_sub, 1]
  ggml_context *hctx = nullptr;
  ggml_cgraph *hgraph = nullptr;
  ggml_gallocr_t halloc = nullptr;
  ggml_tensor *h_in = nullptr, *h_out = nullptr;

  ~Impl() {
    if (halloc) ggml_gallocr_free(halloc);
    if (hctx) ggml_free(hctx);
    if (ialloc) ggml_gallocr_free(ialloc);
    if (dalloc) ggml_gallocr_free(dalloc);
    if (ictx) ggml_free(ictx);
    if (dctx) ggml_free(dctx);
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
  ggml_tensor *attention(ggml_context *c, int il, ggml_tensor *cur,
                         DbgSink *dbg = nullptr, ggml_cgraph *graph = nullptr) const {
    const std::string p = "blk." + std::to_string(il) + ".";
    auto *q = ggml_reshape_3d(c, ggml_mul_mat(c, W(p + "attn_q.weight"), cur), hd, H, T);
    auto *k = ggml_reshape_3d(c, ggml_mul_mat(c, W(p + "attn_k.weight"), cur), hd, Hkv, T);
    auto *v = ggml_reshape_3d(c, ggml_mul_mat(c, W(p + "attn_v.weight"), cur), hd, Hkv, T);
    q = rope(c, rms(c, q, W(p + "attn_q_norm.weight")), d_pos);
    k = rope(c, rms(c, k, W(p + "attn_k_norm.weight")), d_pos);
    if (dbg) {
      for (auto *t : {q, k, v}) { ggml_set_output(t); ggml_build_forward_expand(graph, t); }
      dbg->emplace_back("L" + std::to_string(il) + ".Q", q);
      dbg->emplace_back("L" + std::to_string(il) + ".K", k);
      dbg->emplace_back("L" + std::to_string(il) + ".V", v);
    }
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
    if (dbg) {
      ggml_set_output(kq);
      ggml_build_forward_expand(graph, kq);
      dbg->emplace_back("L" + std::to_string(il) + ".probs", kq);
    }
    // values, not keys: out[d,t] = sum_j p[j,t] * V[j,d]
    auto *vt = ggml_reshape_4d(c, ggml_cont(c, ggml_transpose(c, vals)), N, hd, 1, Hkv);
    auto *kq4 = ggml_reshape_4d(c, kq, N, T, rep, Hkv);
    auto *o = ggml_mul_mat(c, vt, kq4);                        // [hd, T, rep, Hkv]
    o = ggml_reshape_3d(c, o, hd, T, H);
    o = ggml_permute(c, o, 0, 2, 1, 3);                        // [hd, H, T]
    auto *ctx2d = ggml_reshape_2d(c, ggml_cont(c, o), (int64_t)hd * H, T);
    if (dbg) {
      ggml_set_output(ctx2d);
      ggml_build_forward_expand(graph, ctx2d);
      dbg->emplace_back("L" + std::to_string(il) + ".kqv", ctx2d);
    }
    return ggml_mul_mat(c, W(p + "attn_output.weight"), ctx2d);
  }

  ggml_tensor *layer(ggml_context *c, int il, ggml_tensor *inp,
                     DbgSink *dbg = nullptr, ggml_cgraph *graph = nullptr) const {
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::string q = "L" + std::to_string(il) + ".";
    auto D = [&](const char *nm, ggml_tensor *t) {
      if (!dbg) return;
      ggml_set_output(t);
      ggml_build_forward_expand(graph, t);
      dbg->emplace_back(q + nm, t);
    };
    auto *a = rms(c, inp, W(p + "attn_norm.weight"));
    D("attn_norm", a);
    auto *dyn = ggml_mul_mat(c, W(p + "attn_conv_proj.weight"), a);   // [proj, T]
    D("attn_dyn", dyn);
    a = conv(c, a, dyn, W(p + "attn_conv_base"), 0);
    D("attn_conv0", a);
    auto *attn = attention(c, il, a, dbg, graph);
    D("attn_out", attn);
    auto *cur = conv(c, attn, dyn, W(p + "attn_conv_base"), 1);
    D("attn_conv1", cur);
    auto *inp2 = ggml_add(c, cur, inp);
    D("attn_res", inp2);
    auto *b = rms(c, inp2, W(p + "ffn_norm.weight"));
    D("ffn_norm", b);
    auto *dyn2 = ggml_mul_mat(c, W(p + "ffn_conv_proj.weight"), b);
    D("ffn_dyn", dyn2);
    b = conv(c, b, dyn2, W(p + "ffn_conv_base"), 0);
    D("ffn_conv0", b);
    auto *g = ggml_mul_mat(c, W(p + "ffn_gate.weight"), b);
    auto *u = ggml_mul_mat(c, W(p + "ffn_up.weight"), b);
    D("ffn_gate", g);
    D("ffn_up", u);
    b = ggml_mul(c, ggml_silu(c, g), u);
    D("ffn_act", b);
    b = ggml_mul_mat(c, W(p + "ffn_down.weight"), b);
    D("ffn_down", b);
    b = conv(c, b, dyn2, W(p + "ffn_conv_base"), 1);
    D("ffn_conv1", b);
    auto *out = ggml_add(c, b, inp2);
    D("out", out);
    return out;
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
    const bool dump_layers = std::getenv("ZEROMOE_DFLASH2_BLOCK_DUMP") != nullptr;
    for (int il = 0; il < n_layer; ++il) {
      cur = layer(c, il, cur, dump_layers ? &d_dbg : nullptr, dgraph);
      if (dump_layers) {
        ggml_set_output(cur);
        ggml_build_forward_expand(dgraph, cur);
        d_layer_out.push_back(cur);
      }
    }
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

  bool build_head(std::string &err) {
    ggml_init_params ip = {64 * ggml_tensor_overhead() + ggml_graph_overhead(),
                           nullptr, true};
    hctx = ggml_init(ip);
    auto *c = hctx;
    h_in = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, 1);
    ggml_set_input(h_in);
    hgraph = ggml_new_graph(c);
    h_out = ggml_mul_mat(c, head, h_in);
    ggml_set_output(h_out);
    ggml_build_forward_expand(hgraph, h_out);
    halloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(halloc, hgraph)) {
      err = "head graph allocation failed";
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
  if (const char *rt = std::getenv("ZEROMOE_DFLASH2_RING_TEST")) {
    // A/B: overwrite the ring from the host after the inject graph ran. If the
    // block's proposals do not move, the block is not reading this buffer.
    const float val = std::atof(rt);
    std::vector<float> fill((size_t)m.hd * m.swa * m.Hkv, val);
    for (size_t il = 0; il < m.k_ring.size(); ++il) {
      ggml_backend_tensor_set(m.k_ring[il], fill.data(), 0, ggml_nbytes(m.k_ring[il]));
      ggml_backend_tensor_set(m.v_ring[il], fill.data(), 0, ggml_nbytes(m.v_ring[il]));
    }
  }
  if (std::getenv("ZEROMOE_DFLASH2_DEBUG") && pos < 2) {
    float k4[4] = {0, 0, 0, 0}, k4b[4] = {0, 0, 0, 0};
    float v4[4] = {0, 0, 0, 0}, v4b[4] = {0, 0, 0, 0};
    const size_t base = (size_t)slot * m.k_ring[0]->nb[1];
    ggml_backend_tensor_get(m.k_ring[0], k4, base, sizeof(k4));
    ggml_backend_tensor_get(m.k_ring[0], k4b, base + m.k_ring[0]->nb[2], sizeof(k4b));
    ggml_backend_tensor_get(m.v_ring[0], v4, base, sizeof(v4));
    ggml_backend_tensor_get(m.v_ring[0], v4b, base + m.v_ring[0]->nb[2], sizeof(v4b));
    std::printf("[DFLASH2-RING] pos=%d slot=%d K0=%.4f %.4f %.4f %.4f K1=%.4f %.4f %.4f %.4f "
                "V0=%.4f %.4f V1=%.4f %.4f\n", pos, slot, k4[0], k4[1], k4[2], k4[3],
                k4b[0], k4b[1], k4b[2], k4b[3], v4[0], v4[1], v4b[0], v4b[1]);
  }
  if (ms)
    *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

bool Draft::draft(int anchor_token, int anchor_pos, DraftResult &out) {
  auto &m = *impl_;
  if (std::getenv("ZEROMOE_DFLASH2_NO_RING")) reset();  // A/B: does the ring matter at all?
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
  const auto t_embd = std::chrono::steady_clock::now();
  if (std::getenv("ZEROMOE_DFLASH2_DEBUG") && anchor_pos < 2) {
    double mean = 0.0, var = 0.0;
    for (int j = 0; j < m.D; ++j) mean += x[j];
    mean /= m.D;
    for (int j = 0; j < m.D; ++j) var += (x[j] - mean) * (x[j] - mean);
    std::printf("[DFLASH2-EMBD] pos=%d token=%d x[0..3]=%.4f %.4f %.4f %.4f mean=%.4f std=%.4f\n",
                anchor_pos, anchor_token, x[0], x[1], x[2], x[3], mean,
                std::sqrt(var / m.D));
  }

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
  if (std::getenv("ZEROMOE_DFLASH2_DEBUG") && (anchor_pos < 3 || anchor_pos == 25)) {
    int filled = 0;
    for (int r : m.ring_pos) filled += (r != INT_MIN);
    std::printf("[DFLASH2-MASK] pos=%d ring_filled=%d visible:", anchor_pos, filled);
    for (int i = 0; i < m.T; ++i) {
      int vis = 0, vis_ring = 0;
      for (int64_t j = 0; j < N; ++j)
        if (mask[size_t(i) * N + size_t(j)] == 0.0f) { ++vis; if (j < m.swa) ++vis_ring; }
      std::printf(" q%d=%d/%d", i, vis_ring, vis);
    }
    std::printf("\n");
  }

  const auto t_mask = std::chrono::steady_clock::now();
  if (ggml_backend_graph_compute_async(m.be, m.dgraph) != GGML_STATUS_SUCCESS) return false;
  ggml_backend_synchronize(m.be);
  const auto t_comp = std::chrono::steady_clock::now();

  // head is [D, n_sub]; the draft vocabulary is its second dimension
  const int64_t n_sub = m.head->ne[1];
  // The selector reads only the device top-k; the full logits come back to the
  // host just for the per-slot argmax path and the block dump.
  const bool use_selector = m.selector && m.d_cands && m.d_unary && m.d_gate;
  std::vector<float> logits;
  if (!use_selector || std::getenv("ZEROMOE_DFLASH2_BLOCK_DUMP")) {
    logits.resize((size_t)n_sub * m.T);
    ggml_backend_tensor_get(m.d_logits, logits.data(), 0, logits.size() * sizeof(float));
  }

  // In-place denoising: block slot i is at position anchor_pos + i and its head
  // predicts the token AT that position (llama.cpp reads slots 1..block_size-1,
  // common/speculative.cpp dflash2 lattice walk). Slot 0 holds the anchor token
  // itself and is context, not a proposal.
  out.tokens.clear();
  out.confidence.clear();
  const auto t_lg = std::chrono::steady_clock::now();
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
  if (std::getenv("ZEROMOE_DFLASH2_TIMING")) {
    // Where draft() time goes: embed rows, mask build+upload, graph compute,
    // logits readback, selector walk. Printed every 256 calls.
    static double acc[5] = {0, 0, 0, 0, 0};
    static long calls = 0;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t_end = std::chrono::steady_clock::now();
    acc[0] += ms(t0, t_embd); acc[1] += ms(t_embd, t_mask); acc[2] += ms(t_mask, t_comp);
    acc[3] += ms(t_comp, t_lg); acc[4] += ms(t_lg, t_end);
    if (++calls % 256 == 0)
      std::printf("[DFLASH2-TIMING] calls=%ld ms/call embd=%.3f mask=%.3f compute=%.3f logits=%.3f select=%.3f\n",
                  calls, acc[0] / calls, acc[1] / calls, acc[2] / calls, acc[3] / calls, acc[4] / calls);
  }
  if (std::getenv("ZEROMOE_DFLASH2_BLOCK_DUMP") && (anchor_pos < 2 || anchor_pos == 25)) {
    std::printf("[DFLASH2-BLOCK] pos=%d logits:", anchor_pos);
    for (int i = 0; i < 2; ++i) {
      const float *row = logits.data() + (size_t)i * n_sub;
      float mx = row[0];
      for (int64_t j = 1; j < n_sub; ++j) mx = std::max(mx, row[j]);
      float mn = row[0];
      for (int64_t j = 1; j < n_sub; ++j) mn = std::min(mn, row[j]);
      std::printf(" slot%d[max=%.2f min=%.2f]", i, mx, mn);
    }
    std::printf("\n");
    if (const char *td = std::getenv("ZEROMOE_DFLASH2_TENSOR_DUMP")) {
      auto dump = [&](const std::string &nm, ggml_tensor *t) {
        std::string path = std::string(td) + "/" + nm + ".bin";
        FILE *df = std::fopen(path.c_str(), "wb");
        if (!df) return;
        std::vector<float> v((size_t)ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
        std::fwrite(v.data(), sizeof(float), v.size(), df);
        std::fclose(df);
      };
      for (auto &[nm, t] : m.d_dbg)
        if (nm.compare(0, 3, "L0.") == 0) dump(nm, t);
      dump("ring_k0", m.k_ring[0]);
      dump("ring_v0", m.v_ring[0]);
      FILE *mf = std::fopen((std::string(td) + "/mask.bin").c_str(), "wb");
      if (mf) { std::fwrite(mask.data(), sizeof(float), mask.size(), mf); std::fclose(mf); }
    }
    for (auto &[nm, t] : m.d_dbg) {
      if (nm.compare(0, 3, "L0.") != 0) continue;
      std::vector<float> v((size_t)ggml_nelements(t));
      ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
      double ss = 0.0, mx = 0.0;
      for (float x : v) { ss += (double)x * x; mx = std::max(mx, (double)std::fabs(x)); }
      std::printf("[DFLASH2-BLOCK]   %-12s rms=%.5f max=%.4f\n", nm.c_str(),
                  std::sqrt(ss / v.size()), mx);
    }
    std::vector<float> h((size_t)m.D * m.T);
    ggml_backend_tensor_get(m.d_hidden, h.data(), 0, h.size() * sizeof(float));
    for (int i = 0; i < m.T; ++i) {
      double ss = 0.0;
      for (int j = 0; j < m.D; ++j) ss += (double)h[(size_t)i * m.D + j] * h[(size_t)i * m.D + j];
      std::printf("[DFLASH2-BLOCK]   hidden slot%d rms=%.4f\n", i, std::sqrt(ss / m.D));
    }
  }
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
  m->selector = std::getenv("ZEROMOE_DFLASH2_NO_SELECTOR") == nullptr;
  if (const char *mid = std::getenv("ZEROMOE_DFLASH2_MASK"); mid && mid[0])
    m->mask_id = std::atoi(mid);
  else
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
    const char *vocab = !vocab_path.empty() ? vocab_path.c_str()
                                             : std::getenv("ZEROMOE_DFLASH2_VOCAB");
    if (!vocab || !vocab[0]) {
      err = "a draft vocabulary (spec_draft_vocab, u32 id list) is required (the full head does not fit)";
      return nullptr;
    }
    FILE *vf = std::fopen(vocab, "rb");
    if (!vf) { err = std::string("cannot read vocab ") + vocab; return nullptr; }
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

  if (!m->build_inject(err) || !m->build_draft(err) || !m->build_head(err))
    return nullptr;

  auto d = std::unique_ptr<Draft>(new Draft(std::move(m)));
  d->reset();
  return d;
}

int Draft::sub_index(int token) const {
  const auto &ids = impl_->sub_ids;
  auto it = std::lower_bound(ids.begin(), ids.end(), (int32_t)token);
  return (it != ids.end() && *it == (int32_t)token) ? (int)(it - ids.begin()) : -1;
}

bool Draft::last_logits(std::vector<float> &out, int &n_sub) {
  auto &m = *impl_;
  if (!m.d_logits) return false;
  n_sub = (int)m.head->ne[1];
  out.assign((size_t)n_sub * m.T, 0.0f);
  ggml_backend_tensor_get(m.d_logits, out.data(), 0, out.size() * sizeof(float));
  return true;
}

bool Draft::last_hidden(std::vector<float> &out) {
  auto &m = *impl_;
  if (!m.d_hidden) return false;
  out.assign((size_t)m.D * m.T, 0.0f);
  ggml_backend_tensor_get(m.d_hidden, out.data(), 0, out.size() * sizeof(float));
  return true;
}

bool Draft::head_argmax(const float *hidden_D, int &token) {
  auto &m = *impl_;
  if (!hidden_D || !m.h_in) return false;
  ggml_backend_tensor_set(m.h_in, hidden_D, 0, (size_t)m.D * sizeof(float));
  if (ggml_backend_graph_compute(m.be, m.hgraph) != GGML_STATUS_SUCCESS) return false;
  const int64_t n_sub = m.head->ne[1];
  std::vector<float> logits((size_t)n_sub);
  ggml_backend_tensor_get(m.h_out, logits.data(), 0, logits.size() * sizeof(float));
  int64_t best = 0;
  for (int64_t j = 1; j < n_sub; ++j)
    if (logits[size_t(j)] > logits[size_t(best)]) best = j;
  token = m.sub_ids[size_t(best)];
  return true;
}

bool probe_gold_head(const float *head_in, int n_embd,
                     const std::vector<int> &tokens, long &matches, long &n,
                     std::string &err) {
  matches = n = 0;
  const char *draft = std::getenv("ZEROMOE_DFLASH2_DRAFT");
  const char *target = std::getenv("ZEROMOE_DFLASH2_TARGET");
  if (!draft || !target) { err = "ZEROMOE_DFLASH2_DRAFT/_TARGET unset"; return false; }
  static std::unique_ptr<Draft> d = Draft::load(draft, target, 0, err);
  if (!d) return false;
  if (d->n_embd() != n_embd) { err = "hidden width mismatch"; return false; }
  for (size_t i = 0; i + 1 < tokens.size(); ++i) {
    int tok = -1;
    if (!d->head_argmax(head_in + i * (size_t)n_embd, tok)) { err = "head_argmax failed"; return false; }
    ++n;
    if (tok == tokens[i + 1]) ++matches;
  }
  return true;
}

bool probe_gold_vs_argmax(const float *head_in, size_t head_rows_n, int n_embd,
                          const std::vector<int32_t> &target_argmax,
                          long &matches, long &n, std::string &err) {
  matches = n = 0;
  const char *draft = std::getenv("ZEROMOE_DFLASH2_DRAFT");
  const char *target = std::getenv("ZEROMOE_DFLASH2_TARGET");
  if (!draft || !target) { err = "ZEROMOE_DFLASH2_DRAFT/_TARGET unset"; return false; }
  static std::unique_ptr<Draft> d = Draft::load(draft, target, 0, err);
  if (!d) return false;
  if (d->n_embd() != n_embd) { err = "hidden width mismatch"; return false; }
  // The projected rows are the TAIL of head_in (a prefill graph projects only
  // its last row; a decode graph projects every row).
  const size_t rows = target_argmax.size();
  if (rows > head_rows_n) { err = "argmax rows exceed head_in rows"; return false; }
  const size_t base = head_rows_n - rows;
  for (size_t k = 0; k < rows; ++k) {
    if (target_argmax[k] < 0) continue;
    int tok = -1;
    if (!d->head_argmax(head_in + (base + k) * (size_t)n_embd, tok)) { err = "head_argmax failed"; return false; }
    ++n;
    if (tok == target_argmax[k]) ++matches;
  }
  return true;
}

double simulate_rounds(const ProbeStats &stats, size_t first, int max_draft,
                       long *rounds_out) {
  long rounds = 0, produced = 0;
  for (size_t i = first; i < stats.chain_len.size() && stats.chain_len[i] >= 0;) {
    const int take = std::min(stats.chain_len[i], max_draft);
    produced += take + 1;
    ++rounds;
    i += size_t(take) + 1;
  }
  if (rounds_out) *rounds_out = rounds;
  return rounds ? double(produced) / double(rounds) : 0.0;
}

bool probe_acceptance(const float *taps, int n_taps, int n_embd,
                      const std::vector<int> &tokens, ProbeStats &stats,
                      std::string &err) {
  stats = ProbeStats{};
  const char *draft = std::getenv("ZEROMOE_DFLASH2_DRAFT");
  const char *target = std::getenv("ZEROMOE_DFLASH2_TARGET");
  if (!draft || !target) { err = "ZEROMOE_DFLASH2_DRAFT/_TARGET unset"; return false; }
  static std::unique_ptr<Draft> d = Draft::load(draft, target, 0, err);
  if (!d) return false;
  if (d->n_taps() != n_taps || d->n_embd() != n_embd) { err = "tap shape mismatch"; return false; }
  const size_t row = size_t(n_taps) * size_t(n_embd);
  const bool dbg = std::getenv("ZEROMOE_DFLASH2_DEBUG") != nullptr;
  // Optional target pre-head hidden (one row per position) for an alignment
  // check: a working drafter's slot-i hidden lives in the target's output space.
  const char *hpath = std::getenv("ZEROMOE_DFLASH2_HEAD_IN_DUMP");
  std::vector<float> head_in;
  int head_rows = 0;
  if (hpath) {
    if (FILE *hf = std::fopen(hpath, "rb")) {
      std::fseek(hf, 0, SEEK_END);
      const long bytes = std::ftell(hf);
      std::fseek(hf, 0, SEEK_SET);
      head_rows = (int)(bytes / (long)sizeof(float) / n_embd);
      head_in.resize((size_t)head_rows * n_embd);
      if (std::fread(head_in.data(), sizeof(float), head_in.size(), hf) != head_in.size())
        head_in.clear();
      std::fclose(hf);
    }
  }
  double cos_sum = 0.0, cos_ctrl = 0.0;
  long cos_n = 0;
  if (const char *dp = std::getenv("ZEROMOE_DFLASH2_TAP_DUMP")) {
    if (FILE *f = std::fopen(dp, "wb")) {
      std::fwrite(taps, sizeof(float), row * tokens.size(), f);
      std::fclose(f);
    }
  }
  const size_t need = d->block_size() + 1;  // anchor + proposals
  (void)need;
  const size_t ntok = tokens.size();
  for (size_t i = 0; i < ntok; ++i) {
    // The anchor is block slot 0; the ring must hold positions < i only, so the
    // position is injected after it has been drafted (i.e. once committed).
    DraftResult res;
    if (!d->draft(tokens[i], (int)i, res)) { err = "draft failed"; return false; }
    if (!d->inject(taps + i * row, (int)i)) { err = "inject failed"; return false; }
    if (res.tokens.size() < 3) continue;
    if (dbg && (i < 3 || i + 8 >= ntok)) {
      // taps: per-tap mean/std of the first row, to catch zeros/NaN
      std::printf("[DFLASH2-DBG] pos=%zu anchor=%d truth_next=%d\n", i, tokens[i], tokens[i + 1]);
      for (int t = 0; t < n_taps; ++t) {
        const float *tap_row = taps + i * row + (size_t)t * n_embd;
        double mean = 0.0, var = 0.0;
        for (int j = 0; j < n_embd; ++j) mean += tap_row[j];
        mean /= n_embd;
        for (int j = 0; j < n_embd; ++j) var += (tap_row[j] - mean) * (tap_row[j] - mean);
        std::printf("  tap%d mean=%.4f std=%.4f first=%.4f\n", t, mean,
                    std::sqrt(var / n_embd), tap_row[0]);
      }
      std::printf("  proposals:");
      for (size_t k = 0; k < res.tokens.size() && k < 5; ++k)
        std::printf(" %d(%.3f)", res.tokens[k], res.confidence[k]);
      std::printf("  ms=%.2f\n", res.ms);
      std::printf("  truth    :");
      for (size_t k = 0; k < 5 && i + 1 + k < ntok; ++k)
        std::printf(" %d", tokens[i + 1 + k]);
      std::printf("\n");
    }
    if (!head_in.empty() && i + 4 < (size_t)head_rows) {
      // Slot 1 predicts position i+1, so its hidden should sit in the target's
      // output space at i+1 (the drafter's head IS the target's head).
      std::vector<float> hid;
      if (d->last_hidden(hid)) {
        const float *a = hid.data() + (size_t)n_embd;          // slot 1
        const float *t1 = head_in.data() + (i + 1) * (size_t)n_embd;
        const float *t3 = head_in.data() + (i + 3) * (size_t)n_embd;
        double na = 0.0, n1 = 0.0, n3 = 0.0, d1 = 0.0, d3 = 0.0;
        for (int j = 0; j < n_embd; ++j) {
          na += (double)a[j] * a[j];
          n1 += (double)t1[j] * t1[j];
          n3 += (double)t3[j] * t3[j];
          d1 += (double)a[j] * t1[j];
          d3 += (double)a[j] * t3[j];
        }
        if (na > 0 && n1 > 0) { cos_sum += d1 / std::sqrt(na * n1); ++cos_n; }
        if (na > 0 && n3 > 0) cos_ctrl += d3 / std::sqrt(na * n3);
      }
    }
    if (const char *po = std::getenv("ZEROMOE_DFLASH2_PROPOSALS_OUT")) {
      static FILE *pf = std::fopen(po, "w");
      if (pf) {
        std::fprintf(pf, "%zu", i);
        for (int k = 0; k < d->block_size(); ++k)
          std::fprintf(pf, " %d", res.tokens[size_t(k)]);
        std::fprintf(pf, "\n");
        std::fflush(pf);
      }
    }
    if (dbg && i + 1 < ntok)
      std::printf("[DFLASH2-HIT] i=%zu hit=%d first=%d truth=%d\n", i,
                  res.tokens[0] == tokens[i + 1] ? 1 : 0, res.tokens[0], tokens[i + 1]);
    if (i + 1 >= ntok) continue;  // last position: proposals only, no truth
    ++stats.positions;
    stats.ms_sum += res.ms;
    // (a) what the picker actually produced: prefix-consistent acceptance
    // over slots k = 1..block_size-1 (slot 0 is the anchor).
    {
      bool chain = true;
      int len = 0;
      for (int k = 0; k < d->block_size(); ++k) {
        if (i + 1 + (size_t)k >= ntok) break;
        chain = chain && res.tokens[size_t(k)] == tokens[i + 1 + (size_t)k];
        if (chain) { ++stats.accepted[k]; ++len; }
      }
      if (stats.chain_len.size() < ntok) stats.chain_len.assign(ntok, -1);
      stats.chain_len[i] = len;
      // Policy study: "pos chain conf1..confN" per position.
      if (const char *co = std::getenv("ZEROMOE_DFLASH2_CHAIN_OUT")) {
        static FILE *cf = std::fopen(co, "w");
        if (cf) {
          std::fprintf(cf, "%zu %d", i, len);
          for (float c : res.confidence) std::fprintf(cf, " %.5f", c);
          std::fprintf(cf, "\n");
          std::fflush(cf);
        }
      }
    }
    // (b) oracle ranks of the truth inside the restricted head (picker-agnostic).
    std::vector<float> lg;
    int n_sub = 0;
    if (!d->last_logits(lg, n_sub) || n_sub <= 0) continue;
    for (int k = 0; k < d->block_size(); ++k) {
      if (i + 1 + (size_t)k >= ntok) break;
      const int truth = tokens[i + 1 + (size_t)k];
      const int idx = d->sub_index(truth);
      long rank = (long)n_sub;  // outside the restricted vocab: worst rank
      if (idx < 0) ++stats.outside[k];
      if (idx >= 0) {
        const float *row = lg.data() + (size_t)(k + 1) * n_sub;
        rank = 0;
        for (int j = 0; j < n_sub; ++j)
          if (row[j] > row[(size_t)idx]) ++rank;
      }
      stats.rank_sum[k] += rank;
      if (rank == 0) ++stats.topk[k][0];
      if (rank < 4) ++stats.topk[k][1];
      if (rank < 16) ++stats.topk[k][2];
    }
  }
  if (cos_n > 0)
    std::printf("[DFLASH2-ALIGN] positions=%ld cos(slot1, target@i+1)=%.3f "
                "cos(slot1, target@i+3)=%.3f\n", cos_n, cos_sum / cos_n,
                cos_ctrl / cos_n);
  return true;
}

}  // namespace zeromoe::dflash2
