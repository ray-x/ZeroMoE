// dspark_draft.cpp -- see dspark_draft.hpp. Op sequence follows tools/dspark_study/draft.py line by line.
#include "dspark_draft.hpp"
#include "direct_io.hpp"
#include "live_telemetry.hpp"
#include <fcntl.h>
#include <unistd.h>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include "gguf.h"
#include "moe_routed_ggml.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

#include <cuda_runtime.h>

extern "C" bool dspark_keep_warm_launch(void *stream, int microseconds);

namespace zeromoe::dspark {

namespace {

struct GgufFile {
  gguf_context *g = nullptr;
  ggml_context *meta = nullptr;  // tensor shapes/types only (no_alloc)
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
      case GGUF_TYPE_UINT8: return gguf_get_val_u8(g, id);
      case GGUF_TYPE_INT8: return gguf_get_val_i8(g, id);
      case GGUF_TYPE_UINT16: return gguf_get_val_u16(g, id);
      case GGUF_TYPE_INT16: return gguf_get_val_i16(g, id);
      case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
      case GGUF_TYPE_INT32: return gguf_get_val_i32(g, id);
      case GGUF_TYPE_UINT64: return (double)gguf_get_val_u64(g, id);
      case GGUF_TYPE_INT64: return (double)gguf_get_val_i64(g, id);
      case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(g, id);
      case GGUF_TYPE_FLOAT64: return gguf_get_val_f64(g, id);
      case GGUF_TYPE_BOOL: return gguf_get_val_bool(g, id) ? 1.0 : 0.0;
      default: return def;
    }
  }
  std::vector<double> arr(const std::string &k) const {
    std::vector<double> out;
    const int64_t id = key(k);
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) return out;
    const size_t n = gguf_get_arr_n(g, id);
    const void *d = gguf_get_arr_data(g, id);
    for (size_t i = 0; i < n; ++i) {
      switch (gguf_get_arr_type(g, id)) {
        case GGUF_TYPE_INT32: out.push_back(static_cast<const int32_t *>(d)[i]); break;
        case GGUF_TYPE_UINT32: out.push_back(static_cast<const uint32_t *>(d)[i]); break;
        case GGUF_TYPE_INT64: out.push_back((double)static_cast<const int64_t *>(d)[i]); break;
        case GGUF_TYPE_FLOAT32: out.push_back(static_cast<const float *>(d)[i]); break;
        default: break;
      }
    }
    return out;
  }
  // Absolute file offset of a tensor's data, or SIZE_MAX.
  size_t offset(const std::string &name) const {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    return id < 0 ? SIZE_MAX : gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
  }
  ggml_tensor *tensor(const std::string &name) const { return ggml_get_tensor(meta, name.c_str()); }
};

bool read_at(const std::string &path, size_t off, void *dst, size_t n, bool direct) {
  if (direct) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) return false;
    const bool got = direct_io::pread_direct_aware(fd, true, 4096, dst, n, off) == (ssize_t)n;
    ::close(fd);
    return got;
  }
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  bool ok = fseeko(f, (off_t)off, SEEK_SET) == 0 && std::fread(dst, 1, n, f) == n;
  std::fclose(f);
  return ok;
}

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

struct Draft::Impl {
  // hyper-parameters
  int n_layer = 0, D = 0, H = 0, hd = 0, rot = 0, swa = 0, n_exp = 0, topk = 0, og = 0, orank = 0;
  int hc = 0, hc_iters = 0, block = 0, mask_id = 0, n_vocab = 0, mrank = 0, q_lora = 0, ffn_len = 0;
  float base = 10000.0f, eps = 0.0f, hc_eps = 0.0f, exp_scale = 1.0f;
  std::vector<float> clamp, clamp_sh;
  std::vector<int> target_layers;

  ggml_backend_t be = nullptr;
  ggml_context *wctx = nullptr;          // weights + rings
  ggml_backend_buffer_t wbuf = nullptr;
  std::map<std::string, ggml_tensor *> w;
  std::vector<ggml_tensor *> ring;       // per stage: F32 [hd, swa]
  ggml_tensor *e0 = nullptr;             // F32 [hc, block]: hyper-connection carry seed [1, 0, 0, 0]
  std::vector<int> ring_pos;             // position in each ring slot (INT_MIN: empty)

  // host token embedding (raw rows of the target's token_embd)
  std::string target_path;
  size_t embd_off = 0, embd_row = 0;
  ggml_type embd_type = GGML_TYPE_F32;
  std::vector<uint8_t> embd_raw;         // whole table, read once (vocab * row bytes)

  // inject graph (one position)
  ggml_context *ictx = nullptr;
  ggml_cgraph *igraph = nullptr;
  ggml_gallocr_t ialloc = nullptr;
  ggml_tensor *i_feat = nullptr, *i_pos = nullptr, *i_slot = nullptr;

  // draft graph (one block)
  ggml_context *dctx = nullptr;
  ggml_cgraph *dgraph = nullptr;
  ggml_gallocr_t dalloc = nullptr;
  ggml_tensor *d_x = nullptr, *d_pos = nullptr, *d_mask = nullptr, *d_anchor = nullptr;
  ggml_tensor *d_tokens = nullptr, *d_confidences = nullptr;
  std::vector<ggml_tensor *> d_route_ids;            // per stage [topk, T] I32 (expert usage stats)
  std::vector<std::vector<long>> route_hist;         // per stage [n_exp]
  bool expert_stats = false;                         // DraftOptions::expert_stats
  // DraftOptions::resident_experts_file (dspark_resident_experts) = <file of "stage expert" lines>: only those experts are kept on the device; a
  // route to any other expert is dropped (id -1, skipped by the patched MUL_MAT_ID). Draft-only approximation.
  std::vector<std::vector<int>> keep;                // per stage, empty = all
  std::vector<ggml_tensor *> remap;                  // per stage F32 [1, n_exp]: new index or -1
  int device = 0;
  cudaStream_t warm_stream = nullptr;

  ~Impl() {
    if (warm_stream) {
      cudaSetDevice(device);
      cudaStreamSynchronize(warm_stream);
      cudaStreamDestroy(warm_stream);
    }
    if (ialloc) ggml_gallocr_free(ialloc);
    if (dalloc) ggml_gallocr_free(dalloc);
    if (ictx) ggml_free(ictx);
    if (dctx) ggml_free(dctx);
    zeromoe::live::release(wbuf);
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

  // Plain interleaved-pair rope on the trailing `rot` dims of each hd row. x: [hd, heads, T], pos: [T].
  ggml_tensor *rope(ggml_context *c, ggml_tensor *x, ggml_tensor *pos, bool back) const {
    auto *t = back ? ggml_rope_ext_back(c, x, pos, nullptr, rot, GGML_ROPE_TYPE_NORMAL, 0, base, 1.0f, 0.0f, 1.0f,
                                        0.0f, 0.0f)
                   : ggml_rope_ext(c, x, pos, nullptr, rot, GGML_ROPE_TYPE_NORMAL, 0, base, 1.0f, 0.0f, 1.0f, 0.0f,
                                   0.0f);
    return ggml_rope_set_offset(t, hd - rot);
  }

  // V4.1 hyper-connection mix (draft.py hc_mix): returns the carried collapse, fills pre/post/comb.
  ggml_tensor *hc_mix(ggml_context *c, ggml_tensor *res, int il, bool ffn_side, ggml_tensor *carry, int T,
                      ggml_tensor **pre, ggml_tensor **post, ggml_tensor **comb) const {
    const std::string p = "blk." + std::to_string(il) + (ffn_side ? ".hc_ffn_" : ".hc_attn_");
    auto *fn = W(p + "fn.weight");
    auto *sc = W(p + "scale.weight");
    auto *ba = W(p + "base.weight");
    auto *mix = ggml_mul_mat(c, fn, ggml_rms_norm(c, ggml_reshape_2d(c, res, (int64_t)D * hc, T), eps));
    auto affine = [&](int off, int si) {
      auto *x = ggml_view_2d(c, mix, hc, T, mix->nb[1], off * sizeof(float));
      auto *s = ggml_view_1d(c, sc, 1, si * sizeof(float));
      auto *b = ggml_view_1d(c, ba, hc, off * sizeof(float));
      return ggml_add(c, ggml_mul(c, x, s), b);
    };
    *pre = ggml_scale_bias(c, ggml_sigmoid(c, affine(0, 0)), 1.0f, hc_eps);
    *post = ggml_scale(c, ggml_sigmoid(c, affine(hc, 1)), 2.0f);
    *comb = ggml_dsv4_hc_comb(c, mix, sc, ba, hc_eps, hc_iters);
    return ggml_dsv4_hc_pre(c, res, carry);
  }

  // Grouped output projection, context [hd*H, T] -> [D, T].
  ggml_tensor *outproj(ggml_context *c, ggml_tensor *ctxv, const std::string &p, int T) const {
    const int group_in = H * hd / og;
    auto *wa3 = ggml_reshape_3d(c, W(p + "attn_output_a.weight"), group_in, orank, og);
    auto *in = ggml_permute(c, ggml_reshape_3d(c, ggml_cont(c, ctxv), group_in, og, T), 0, 2, 1, 3);
    auto *ga = ggml_permute(c, ggml_mul_mat(c, wa3, in), 0, 2, 1, 3);  // [rank, groups, T]
    return ggml_mul_mat(c, W(p + "attn_output_b.weight"), ggml_cont_2d(c, ga, (int64_t)orank * og, T));
  }

  ggml_tensor *attention(ggml_context *c, int il, ggml_tensor *cur, int T) const {
    const std::string p = "blk." + std::to_string(il) + ".";
    auto *qr = rms(c, ggml_mul_mat(c, W(p + "attn_q_a.weight"), cur), W(p + "attn_q_a_norm.weight"));
    auto *q = rope(c, ggml_reshape_3d(c, ggml_mul_mat(c, W(p + "attn_q_b.weight"), qr), hd, H, T), d_pos, false);
    auto *kv = rms(c, ggml_mul_mat(c, W(p + "attn_kv.weight"), cur), W(p + "attn_kv_a_norm.weight"));
    kv = rope(c, ggml_reshape_3d(c, kv, hd, 1, T), d_pos, false);
    auto *keys = ggml_concat(c, ring[(size_t)il], ggml_reshape_2d(c, kv, hd, T), 1);  // [hd, swa + T]
    auto *qp = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));                           // [hd, T, H]
    auto *kq = ggml_mul_mat(c, keys, qp);                                               // [N, T, H]
    kq = ggml_soft_max_ext(c, kq, d_mask, 1.0f / std::sqrt((float)hd), 0.0f);
    ggml_soft_max_add_sinks(kq, W(p + "attn_sinks.weight"));
    auto *kt = ggml_cont(c, ggml_transpose(c, keys));                                   // [N, hd]
    auto *o = ggml_mul_mat(c, kt, kq);                                                  // [hd, T, H]
    o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));                                   // [hd, H, T]
    o = rope(c, o, d_pos, true);
    return outproj(c, ggml_reshape_2d(c, o, (int64_t)hd * H, T), p, T);
  }

  ggml_tensor *swiglu_clamped(ggml_context *c, ggml_tensor *g, ggml_tensor *u, float cl) const {
    return ggml_mul(c, ggml_silu(c, ggml_clamp(c, g, -INFINITY, cl)), ggml_clamp(c, u, -cl, cl));
  }

  ggml_tensor *ffn(ggml_context *c, int il, ggml_tensor *cur, int T) const {
    const std::string p = "blk." + std::to_string(il) + ".";
    moe_routed::RouterSpec spec;
    spec.gating = moe_routed::Gating::SqrtSoftplus;
    spec.n_experts = n_exp;
    spec.topk = topk;
    spec.n_tokens = T;
    spec.weights_norm = true;
    spec.weights_scale = exp_scale;
    auto *probs = moe_routed::gate_probs(c, spec, W(p + "ffn_gate_inp.weight"), cur);
    auto *ids = moe_routed::select_ids(c, spec, probs, W(p + "exp_probs_b.bias"));
    ggml_set_output(ids);
    const_cast<Impl *>(this)->d_route_ids.push_back(ids);
    auto *wts = moe_routed::route_weights(c, spec, probs, ids);
    if (il < (int)remap.size() && remap[(size_t)il]) {
      auto *flat = ggml_reshape_1d(c, ggml_cont(c, ids), (int64_t)topk * T);
      auto *mapped = ggml_get_rows(c, remap[(size_t)il], flat);                        // [1, topk * T]
      ids = ggml_cast(c, ggml_reshape_2d(c, mapped, topk, T), GGML_TYPE_I32);
    }
    moe_routed::ExpertWeights ew;
    ew.gate = W(p + "ffn_gate_exps.weight");
    ew.up = W(p + "ffn_up_exps.weight");
    ew.down = W(p + "ffn_down_exps.weight");
    auto nodes = moe_routed::expert_ffn(c, ew, ggml_reshape_3d(c, cur, D, 1, T), ids, clamp[(size_t)il], true);
    auto *routed = moe_routed::sum_topk(c, ggml_mul(c, nodes.down, wts), D, T, topk);
    auto *sh = swiglu_clamped(c, ggml_mul_mat(c, W(p + "ffn_gate_shexp.weight"), cur),
                              ggml_mul_mat(c, W(p + "ffn_up_shexp.weight"), cur), clamp_sh[(size_t)il]);
    return ggml_add(c, routed, ggml_mul_mat(c, W(p + "ffn_down_shexp.weight"), sh));
  }

  bool build_inject(std::string &err) {
    ggml_init_params ip = {64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
    ictx = ggml_init(ip);
    auto *c = ictx;
    const int nt = (int)target_layers.size();
    i_feat = ggml_new_tensor_2d(c, GGML_TYPE_F32, (int64_t)nt * D, 1);
    i_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    i_slot = ggml_new_tensor_1d(c, GGML_TYPE_I64, 1);
    for (auto *t : {i_feat, i_pos, i_slot}) ggml_set_input(t);
    igraph = ggml_new_graph(c);
    auto *g = rms(c, ggml_mul_mat(c, W("fc.weight"), i_feat), W("enc.output_norm.weight"));
    for (int il = 0; il < n_layer; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      auto *kv = rms(c, ggml_mul_mat(c, W(p + "attn_kv.weight"), g), W(p + "attn_kv_a_norm.weight"));
      kv = rope(c, ggml_reshape_3d(c, kv, hd, 1, 1), i_pos, false);
      ggml_build_forward_expand(igraph, ggml_set_rows(c, ring[(size_t)il], ggml_reshape_2d(c, kv, hd, 1), i_slot));
    }
    ialloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(ialloc, igraph)) { err = "inject graph allocation failed"; return false; }
    return true;
  }

  bool build_draft(std::string &err) {
    const int T = block, N = swa + block;
    ggml_init_params ip = {4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8192, false), nullptr, true};
    dctx = ggml_init(ip);
    auto *c = dctx;
    d_x = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, T);
    d_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, T);
    d_mask = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, T);
    d_anchor = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    for (auto *t : {d_x, d_pos, d_mask, d_anchor}) ggml_set_input(t);
    dgraph = ggml_new_graph_custom(c, 8192, false);
    // res = x replicated over the hc streams; carry = e0
    ggml_tensor *res = ggml_repeat(c, ggml_reshape_3d(c, d_x, D, 1, T), ggml_new_tensor_3d(c, GGML_TYPE_F32, D, hc, T));
    ggml_tensor *carry = e0;  // persistent (weights buffer): a graph input set once could be reused by the allocator
    for (int il = 0; il < n_layer; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      ggml_tensor *pre_a, *post, *comb, *pre_f;
      auto *cur = hc_mix(c, res, il, false, carry, T, &pre_a, &post, &comb);
      cur = rms(c, cur, W(p + "attn_norm.weight"));
      res = ggml_dsv4_hc_post(c, attention(c, il, cur, T), res, post, comb);
      cur = hc_mix(c, res, il, true, pre_a, T, &pre_f, &post, &comb);
      cur = rms(c, cur, W(p + "ffn_norm.weight"));
      res = ggml_dsv4_hc_post(c, ffn(c, il, cur, T), res, post, comb);
      carry = pre_f;
    }
    auto *hidden = ggml_dsv4_hc_pre(c, res, carry);  // [D, T], pre-norm
    auto *logits = ggml_mul_mat(c, W("output.weight"), rms(c, hidden, W("output_norm.weight")));  // [V, T]
    // Markov chain (draft.py draft_tokens): prev = anchor, then each slot's biased argmax.
    ggml_tensor *prev = d_anchor;
    for (int i = 0; i < T; ++i) {
      auto *w1 = ggml_get_rows(c, W("markov_w1.weight"), prev);                         // [rank, 1]
      auto *col = ggml_add(c, ggml_view_2d(c, logits, n_vocab, 1, logits->nb[1], (size_t)i * logits->nb[1]),
                           ggml_mul_mat(c, W("markov_w2.weight"), w1));                 // [V, 1]
      auto *h_i = ggml_cont(c, ggml_view_2d(c, hidden, D, 1, hidden->nb[1], (size_t)i * hidden->nb[1]));
      auto *conf = ggml_sigmoid(c, ggml_mul_mat(c, W("conf_proj.weight"), ggml_concat(c, h_i, w1, 0)));
      prev = ggml_argmax(c, col);
      auto *token_value = ggml_reshape_1d(c, prev, 1);
      auto *confidence_value = ggml_reshape_1d(c, conf, 1);
      d_tokens = d_tokens ? ggml_concat(c, d_tokens, token_value, 0) : token_value;
      d_confidences = d_confidences ? ggml_concat(c, d_confidences, confidence_value, 0)
                                    : confidence_value;
    }
    ggml_set_output(d_tokens);
    ggml_set_output(d_confidences);
    ggml_build_forward_expand(dgraph, d_tokens);
    ggml_build_forward_expand(dgraph, d_confidences);
    dalloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(dalloc, dgraph)) { err = "draft graph allocation failed"; return false; }
    return true;
  }
};

Draft::Draft(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Draft::~Draft() = default;
int Draft::block_size() const { return impl_->block; }
int Draft::window() const { return impl_->swa; }
int Draft::n_embd() const { return impl_->D; }
int Draft::n_taps() const { return (int)impl_->target_layers.size(); }
const std::vector<int> &Draft::tap_layers() const { return impl_->target_layers; }
int Draft::mask_token() const { return impl_->mask_id; }

std::unique_ptr<Draft> Draft::load(const std::string &draft_path, const std::string &target_path, int device,
                                   std::string &err, const DraftOptions &options) {
  auto m = std::make_unique<Impl>();
  m->expert_stats = options.expert_stats;
  GgufFile df, tf;
  if (!df.open(draft_path, err) || !tf.open(target_path, err)) return nullptr;
  {
    const int64_t a = df.key("general.architecture");
    if (a < 0 || std::string(gguf_get_val_str(df.g, a)) != "dflash") { err = "draft is not a dflash GGUF"; return nullptr; }
  }
  auto I = [&](const char *k) { return (int)df.num(std::string("dflash.") + k, -1); };
  m->n_layer = I("block_count"); m->D = I("embedding_length"); m->H = I("attention.head_count");
  m->hd = I("attention.key_length"); m->rot = I("rope.dimension_count"); m->swa = I("attention.sliding_window");
  m->n_exp = I("expert_count"); m->topk = I("expert_used_count"); m->og = I("attention.output_group_count");
  m->orank = I("attention.output_lora_rank"); m->hc = I("hyper_connection.count");
  m->hc_iters = I("hyper_connection.sinkhorn_iterations"); m->block = I("block_size");
  m->q_lora = I("attention.q_lora_rank"); m->ffn_len = I("expert_feed_forward_length");
  m->base = (float)df.num("dflash.rope.freq_base", 10000.0);
  m->eps = (float)df.num("dflash.attention.layer_norm_rms_epsilon", 1e-6);
  m->hc_eps = (float)df.num("dflash.hyper_connection.epsilon", 1e-6);
  m->exp_scale = (float)df.num("dflash.expert_weights_scale", 1.0);
  m->mask_id = (int)df.num("tokenizer.ggml.mask_token_id", -1);
  for (double v : df.arr("dflash.target_layers")) m->target_layers.push_back((int)v);
  for (double v : df.arr("dflash.swiglu_clamp_exp")) m->clamp.push_back((float)v);
  for (double v : df.arr("dflash.swiglu_clamp_shexp")) m->clamp_sh.push_back((float)v);
  m->clamp.resize((size_t)std::max(0, m->n_layer), 0.0f);
  m->clamp_sh.resize((size_t)std::max(0, m->n_layer), 0.0f);
  if (m->n_layer <= 0 || m->D <= 0 || m->block < 2 || m->swa <= 0 || m->mask_id < 0 || m->target_layers.empty() ||
      df.num("dflash.expert_gating_func", 0) != 4 || m->rot >= m->hd) {
    err = "unexpected dflash hyper-parameters";
    return nullptr;
  }
  if (df.num("dflash.hyper_connection.single_pass", 0) == 0 && df.num("dflash.dsv41_semantics", 0) == 0) {
    err = "only V4.1 (single-pass hyper-connection) drafts are supported";
    return nullptr;
  }
  ggml_tensor *mk1 = df.tensor("markov_w1.weight");
  ggml_tensor *lm = tf.tensor("output.weight");
  ggml_tensor *te = tf.tensor("token_embd.weight");
  if (!mk1 || !lm || !te || !df.tensor("conf_proj.weight")) {
    err = "missing markov_w1/conf_proj (draft) or output/token_embd (target shard)";
    return nullptr;
  }
  m->mrank = (int)mk1->ne[0];
  m->n_vocab = (int)mk1->ne[1];
  if (lm->ne[0] != m->D || lm->ne[1] != m->n_vocab || te->ne[0] != m->D || te->ne[1] != m->n_vocab) {
    err = "target head/embedding shapes do not match the draft";
    return nullptr;
  }

  m->device = device;
  m->be = ggml_backend_cuda_init(device);
  if (!m->be) { err = "CUDA backend init failed for device " + std::to_string(device); return nullptr; }

  if (!options.resident_experts_file.empty()) {
    const char *kf = options.resident_experts_file.c_str();
    FILE *f = std::fopen(kf, "r");
    if (!f) { err = std::string("cannot open ") + kf; return nullptr; }
    m->keep.assign((size_t)m->n_layer, {});
    int st = 0, ex = 0;
    while (std::fscanf(f, "%d %d", &st, &ex) == 2)
      if (st >= 0 && st < m->n_layer && ex >= 0 && ex < m->n_exp) m->keep[(size_t)st].push_back(ex);
    std::fclose(f);
    for (auto &k : m->keep) { std::sort(k.begin(), k.end()); k.erase(std::unique(k.begin(), k.end()), k.end()); }
  }
  // Weights context: every draft tensor plus the target's output.weight, and the rings.
  const int64_t n_draft = gguf_get_n_tensors(df.g);
  ggml_init_params ip = {(size_t)(n_draft + 8 + 2 * m->n_layer) * ggml_tensor_overhead(), nullptr, true};
  m->wctx = ggml_init(ip);
  std::vector<std::pair<ggml_tensor *, std::pair<const GgufFile *, std::string>>> loads;
  struct Slices { ggml_tensor *t; std::string name; std::vector<int> experts; };
  std::vector<Slices> sliced;
  std::vector<std::pair<ggml_tensor *, std::string>> requant;
  for (int64_t i = 0; i < n_draft; ++i) {
    const char *name = gguf_get_tensor_name(df.g, i);
    auto *src = df.tensor(name);
    const std::string nm = name;
    int stage = -1;
    if (!m->keep.empty() && nm.rfind("blk.", 0) == 0 && nm.find("_exps.weight") != std::string::npos)
      stage = std::atoi(nm.c_str() + 4);
    if (stage >= 0 && stage < (int)m->keep.size() && !m->keep[(size_t)stage].empty()) {
      auto *t = ggml_new_tensor_3d(m->wctx, src->type, src->ne[0], src->ne[1], (int64_t)m->keep[(size_t)stage].size());
      ggml_set_name(t, name);
      m->w[name] = t;
      sliced.push_back({t, nm, m->keep[(size_t)stage]});
      continue;
    }
    if (nm == "markov_w2.weight" && src->type == GGML_TYPE_F16 && src->ne[0] % 32 == 0) {
      // The Markov head runs once per slot (5 single-column matvecs per pass); the F16 kernel reads it at ~160 GB/s
      // on the 5060 Ti. As Q8_0 the draft pass is 5.7 -> 4.6 ms (replay) with the same acceptance (3.005 vs 3.011
      // tokens/verify); proposals are verified exactly, so the target's output does not depend on it.
      auto *t = ggml_new_tensor_2d(m->wctx, GGML_TYPE_Q8_0, src->ne[0], src->ne[1]);
      ggml_set_name(t, name);
      m->w[name] = t;
      requant.push_back({t, nm});
      continue;
    }
    auto *t = ggml_dup_tensor(m->wctx, src);
    ggml_set_name(t, name);
    m->w[name] = t;
    loads.push_back({t, {&df, name}});
  }
  if (!m->keep.empty()) {
    m->remap.assign((size_t)m->n_layer, nullptr);
    for (int il = 0; il < m->n_layer; ++il)
      if (!m->keep[(size_t)il].empty()) {
        m->remap[(size_t)il] = ggml_new_tensor_2d(m->wctx, GGML_TYPE_F32, 1, m->n_exp);
        ggml_set_name(m->remap[(size_t)il], ("dspark_remap." + std::to_string(il)).c_str());
      }
  }
  {
    auto *t = ggml_dup_tensor(m->wctx, lm);
    ggml_set_name(t, "output.weight");
    m->w["output.weight"] = t;  // the draft has its own output_norm; the head is the target's
    loads.push_back({t, {&tf, "output.weight"}});
  }
  for (int il = 0; il < m->n_layer; ++il) {
    auto *r = ggml_new_tensor_2d(m->wctx, GGML_TYPE_F32, m->hd, m->swa);
    ggml_set_name(r, ("dspark_ring." + std::to_string(il)).c_str());
    m->ring.push_back(r);
  }
  m->e0 = ggml_new_tensor_2d(m->wctx, GGML_TYPE_F32, m->hc, m->block);
  ggml_set_name(m->e0, "dspark_e0");
  m->wbuf = ggml_backend_alloc_ctx_tensors(m->wctx, m->be);
  if (!m->wbuf) { err = "device allocation of the draft weights failed"; return nullptr; }
  zeromoe::live::claim(m->wbuf, m->device, zeromoe::live::Region::Draft, ggml_backend_buffer_get_size(m->wbuf));
  std::vector<uint8_t> stage;
  for (auto &sl : sliced) {  // resident subset: copy the kept experts' planes
    const size_t plane = sl.t->nb[2], off = df.offset(sl.name);
    stage.resize(plane);
    for (size_t j = 0; j < sl.experts.size(); ++j) {
      if (off == SIZE_MAX || !read_at(df.path, off + (size_t)sl.experts[j] * plane, stage.data(), plane, options.direct_io)) {
        err = "cannot read tensor " + sl.name;
        return nullptr;
      }
      ggml_backend_tensor_set(sl.t, stage.data(), j * plane, plane);
    }
  }
  for (size_t il = 0; il < m->remap.size(); ++il)
    if (m->remap[il]) {
      std::vector<float> r((size_t)m->n_exp, -1.0f);
      for (size_t j = 0; j < m->keep[il].size(); ++j) r[(size_t)m->keep[il][j]] = (float)j;
      ggml_backend_tensor_set(m->remap[il], r.data(), 0, r.size() * sizeof(float));
    }
  for (auto &[t, nm] : requant) {
    const int64_t n0 = t->ne[0], n1 = t->ne[1];
    std::vector<ggml_fp16_t> h((size_t)(n0 * n1));
    const size_t off = df.offset(nm);
    if (off == SIZE_MAX || !read_at(df.path, off, h.data(), h.size() * sizeof(ggml_fp16_t), options.direct_io)) {
      err = "cannot read tensor " + nm;
      return nullptr;
    }
    std::vector<float> f(h.size());
    ggml_fp16_to_fp32_row(h.data(), f.data(), (int64_t)h.size());
    std::vector<uint8_t> q(ggml_nbytes(t));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, n1, n0, nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
    std::fprintf(stderr, "[DSPARK] %s requantised F16 -> Q8_0 [%lld x %lld]\n", nm.c_str(), (long long)n0, (long long)n1);
  }
  for (auto &[t, src] : loads) {
    const size_t n = ggml_nbytes(t);
    stage.resize(n);
    const size_t off = src.first->offset(src.second);
    if (off == SIZE_MAX || !read_at(src.first->path, off, stage.data(), n, options.direct_io)) {
      err = "cannot read tensor " + src.second;
      return nullptr;
    }
    ggml_backend_tensor_set(t, stage.data(), 0, n);
  }
  {
    const std::vector<float> zero((size_t)m->hd * m->swa, 0.0f);
    for (auto *r : m->ring) ggml_backend_tensor_set(r, zero.data(), 0, ggml_nbytes(r));
  }
  {
    std::vector<float> v((size_t)m->hc * m->block, 0.0f);
    for (int t = 0; t < m->block; ++t) v[(size_t)t * m->hc] = 1.0f;
    ggml_backend_tensor_set(m->e0, v.data(), 0, v.size() * sizeof(float));
  }
  m->ring_pos.assign((size_t)m->swa, INT_MIN);

  // Token embedding rows stay on the host.
  m->target_path = target_path;
  m->embd_type = te->type;
  m->embd_row = ggml_row_size(te->type, m->D);
  m->embd_off = tf.offset("token_embd.weight");
  m->embd_raw.resize(m->embd_row * (size_t)m->n_vocab);
  if (!read_at(target_path, m->embd_off, m->embd_raw.data(), m->embd_raw.size(), options.direct_io)) {
    err = "cannot read token_embd.weight";
    return nullptr;
  }
  if (!m->build_inject(err) || !m->build_draft(err)) return nullptr;
  return std::unique_ptr<Draft>(new Draft(std::move(m)));
}

void Draft::keep_warm(int microseconds) {
  auto &m = *impl_;
  int prev = 0;
  cudaGetDevice(&prev);
  cudaSetDevice(m.device);
  if (!m.warm_stream) cudaStreamCreateWithPriority(&m.warm_stream, cudaStreamNonBlocking, 0);
  if (m.warm_stream) dspark_keep_warm_launch(m.warm_stream, microseconds);
  cudaSetDevice(prev);
}

void Draft::reset() { impl_->ring_pos.assign((size_t)impl_->swa, INT_MIN); }

bool Draft::inject(const float *features, int pos, double *ms) {
  auto &m = *impl_;
  const auto t0 = std::chrono::steady_clock::now();
  const int32_t p = pos;
  const int64_t slot = pos % m.swa;
  ggml_backend_tensor_set(m.i_feat, features, 0, ggml_nbytes(m.i_feat));
  ggml_backend_tensor_set(m.i_pos, &p, 0, sizeof(p));
  ggml_backend_tensor_set(m.i_slot, &slot, 0, sizeof(slot));
  if (ggml_backend_graph_compute(m.be, m.igraph) != GGML_STATUS_SUCCESS) return false;
  m.ring_pos[(size_t)slot] = pos;
  if (ms) *ms = ms_since(t0);
  return true;
}

bool Draft::draft(int anchor, int anchor_pos, DraftResult &out) {
  auto &m = *impl_;
  const auto t0 = std::chrono::steady_clock::now();
  const int T = m.block, N = m.swa + m.block;
  // Embeddings: anchor, then mask tokens.
  std::vector<float> x((size_t)m.D * T);
  const auto *tr = ggml_get_type_traits(m.embd_type);
  for (int t = 0; t < T; ++t) {
    const int id = t == 0 ? anchor : m.mask_id;
    tr->to_float(m.embd_raw.data() + (size_t)id * m.embd_row, x.data() + (size_t)t * m.D, m.D);
  }
  std::vector<int32_t> pos((size_t)T);
  for (int t = 0; t < T; ++t) pos[(size_t)t] = anchor_pos + t;
  // Mask: the whole block shares the anchor's row; ring keys within the window, block keys all visible.
  std::vector<float> row((size_t)N, -INFINITY);
  for (int j = 0; j < m.swa; ++j) {
    const int kp = m.ring_pos[(size_t)j];
    if (kp != INT_MIN && kp < anchor_pos && anchor_pos - kp < m.swa) row[(size_t)j] = 0.0f;
  }
  for (int j = 0; j < T; ++j) row[(size_t)m.swa + j] = 0.0f;
  std::vector<float> mask((size_t)N * T);
  for (int t = 0; t < T; ++t) std::copy(row.begin(), row.end(), mask.begin() + (size_t)t * N);
  const int32_t a = anchor;
  ggml_backend_tensor_set(m.d_x, x.data(), 0, x.size() * sizeof(float));
  ggml_backend_tensor_set(m.d_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
  ggml_backend_tensor_set(m.d_mask, mask.data(), 0, mask.size() * sizeof(float));
  ggml_backend_tensor_set(m.d_anchor, &a, 0, sizeof(a));
  if (ggml_backend_graph_compute(m.be, m.dgraph) != GGML_STATUS_SUCCESS) return false;
  out.tokens.resize((size_t)T);
  out.confidence.resize((size_t)T);
  ggml_backend_tensor_get(m.d_tokens, out.tokens.data(), 0, (size_t)T * sizeof(int32_t));
  ggml_backend_tensor_get(m.d_confidences, out.confidence.data(), 0, (size_t)T * sizeof(float));
  out.ms = ms_since(t0);
  if (m.expert_stats) {
    if (m.route_hist.empty()) m.route_hist.assign(m.d_route_ids.size(), std::vector<long>((size_t)m.n_exp, 0));
    std::vector<int32_t> ids((size_t)m.topk * T);
    for (size_t st = 0; st < m.d_route_ids.size(); ++st) {
      ggml_backend_tensor_get(m.d_route_ids[st], ids.data(), 0, ids.size() * sizeof(int32_t));
      for (int32_t e : ids) if (e >= 0 && e < m.n_exp) ++m.route_hist[st][(size_t)e];
    }
  }
  return true;
}

std::vector<std::vector<long>> Draft::expert_histogram() const { return impl_->route_hist; }

}  // namespace zeromoe::dspark
