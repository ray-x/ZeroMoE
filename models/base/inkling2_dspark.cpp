#include "inkling2_dspark.hpp"

#include "gguf_loader.hpp"

#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace inkling2 {
namespace {

constexpr int kPad = 256;           // K/V length stride of the grouped flash-attention kernel
constexpr int kInjectRows = 256;    // rows per inject graph
constexpr int kContextRows = 4096;  // host ring of the head's context rows; covers one prefill batch

struct Layer {
  ggml_tensor *attn_norm, *q, *k, *v, *q_norm, *k_norm, *output, *ffn_norm, *gate, *up, *down;
  ggml_tensor *ctx_mix, *ctx_norm, *k_ctx, *v_ctx, *k_ctx_norm;
  bool sliding;
};

struct Graph {
  ggml_context *ctx = nullptr;
  ggml_cgraph *graph = nullptr;
  ggml_gallocr_t alloc = nullptr;
  Graph() = default;
  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;
  ~Graph() {
    if (alloc) ggml_gallocr_free(alloc);
    if (ctx) ggml_free(ctx);
  }
  void init(size_t nodes) {
    ggml_init_params params{nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true};
    ctx = ggml_init(params);
    if (!ctx) throw std::runtime_error("draft graph context allocation failed");
    graph = ggml_new_graph_custom(ctx, nodes, false);
  }
  void allocate(ggml_backend_t backend) {
    alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, graph)) throw std::runtime_error("draft graph allocation failed");
  }
};

struct InjectGraph : Graph {
  ggml_tensor *features = nullptr, *positions = nullptr, *indices = nullptr, *context = nullptr;
};

struct DraftGraph : Graph {
  ggml_tensor *anchor = nullptr, *anchor_id = nullptr, *context = nullptr, *positions = nullptr;
  ggml_tensor *indices = nullptr, *full_mask = nullptr, *sliding_mask = nullptr;
  std::vector<ggml_tensor *> tokens, confidence;
  int n_kv = 0;
};

double number(const GGUFFile &f, const std::string &key) {
  if (auto it = f.kv_uint.find(key); it != f.kv_uint.end()) return double(it->second);
  if (auto it = f.kv_int.find(key); it != f.kv_int.end()) return double(it->second);
  if (auto it = f.kv_float.find(key); it != f.kv_float.end()) return double(it->second);
  throw std::runtime_error("draft GGUF lacks " + key);
}

int padded(int n) { return (n + kPad - 1) / kPad * kPad; }

}  // namespace

struct DSparkDraft::Impl {
  ggml_backend_t backend = nullptr;
  ggml_tensor *head = nullptr;
  int hidden = 0, n_head = 0, n_kv_head = 0, head_dim = 0, block = 0, window = 0;
  int capacity = 0, vocab = 0, rank = 0;
  float eps = 0, rope_base = 0, softcap = 0;
  std::vector<int> taps;

  ggml_context *weight_ctx = nullptr, *cache_ctx = nullptr;
  ggml_backend_buffer_t weight_buffer = nullptr, cache_buffer = nullptr;
  std::unordered_map<std::string, ggml_tensor *> weights;
  std::vector<Layer> layers;
  std::vector<ggml_tensor *> keys, values;  // [head_dim, capacity * kv_heads], F16
  std::map<int, std::unique_ptr<InjectGraph>> inject_graphs;
  std::map<int, std::unique_ptr<DraftGraph>> draft_graphs;  // by drafted tokens: the Markov chain is sequential
  std::vector<float> context;    // [kContextRows][hidden]
  std::vector<int> context_pos;  // position held by each row

  // Draft vocabulary: the head scores only these ids (sorted). Their rows of the target head, markov_w2 and its bias
  // are gathered once; markov_w1 too, for steps after the first (whose previous token is a subset index).
  std::vector<int32_t> subset;
  ggml_context *subset_ctx = nullptr;
  ggml_backend_buffer_t subset_buffer = nullptr;
  ggml_tensor *head_sub = nullptr, *w1_sub = nullptr, *w2_sub = nullptr, *bias_sub = nullptr;

  ~Impl() {
    inject_graphs.clear();
    draft_graphs.clear();
    if (subset_buffer) ggml_backend_buffer_free(subset_buffer);
    if (subset_ctx) ggml_free(subset_ctx);
    if (cache_buffer) ggml_backend_buffer_free(cache_buffer);
    if (weight_buffer) ggml_backend_buffer_free(weight_buffer);
    if (cache_ctx) ggml_free(cache_ctx);
    if (weight_ctx) ggml_free(weight_ctx);
  }

  ggml_tensor *at(const std::string &name) const {
    const auto it = weights.find(name);
    if (it == weights.end()) throw std::runtime_error("draft GGUF lacks tensor " + name);
    return it->second;
  }

  ggml_tensor *norm(ggml_context *ctx, ggml_tensor *x, ggml_tensor *weight) const {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), weight);
  }

  // llama.cpp NeoX RoPE over [head_dim, heads, tokens].
  ggml_tensor *rope(ggml_context *ctx, ggml_tensor *x, ggml_tensor *positions) const {
    return ggml_rope_ext(ctx, x, positions, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, rope_base, 1.0f, 0.0f, 1.0f,
                         0.0f, 0.0f);
  }

  // The mix of the tapped layers for one consumer: feats is [n_taps, hidden, n].
  ggml_tensor *mix(ggml_context *ctx, ggml_tensor *feats, ggml_tensor *weight, ggml_tensor *norm_weight, int n) const {
    ggml_tensor *row = ggml_reshape_2d(ctx, weight, weight->ne[0], 1);
    ggml_tensor *mixed = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, row, feats), hidden, n);
    return norm(ctx, mixed, norm_weight);
  }

  std::unique_ptr<InjectGraph> build_inject(int n) const {
    auto g = std::make_unique<InjectGraph>();
    g->init(512);
    ggml_context *ctx = g->ctx;
    const int n_taps = int(taps.size());
    g->features = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, int64_t(hidden) * n_taps, n);
    g->positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    g->indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, int64_t(n_kv_head) * n);
    for (ggml_tensor *t : {g->features, g->positions, g->indices}) ggml_set_input(t);
    ggml_tensor *feats = ggml_cont(
        ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, g->features, hidden, n_taps, n), 1, 0, 2, 3));
    g->context = mix(ctx, feats, at("markov_ctx_mix.weight"), at("markov_ctx_norm.weight"), n);
    ggml_set_output(g->context);
    ggml_build_forward_expand(g->graph, g->context);
    for (size_t il = 0; il < layers.size(); ++il) {
      const Layer &layer = layers[il];
      ggml_tensor *cur = mix(ctx, feats, layer.ctx_mix, layer.ctx_norm, n);
      ggml_tensor *k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, layer.k_ctx, cur), head_dim, n_kv_head, n);
      ggml_tensor *v = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, layer.v_ctx, cur), head_dim, int64_t(n_kv_head) * n);
      k = rope(ctx, norm(ctx, k, layer.k_ctx_norm), g->positions);
      k = ggml_reshape_2d(ctx, ggml_cont(ctx, k), head_dim, int64_t(n_kv_head) * n);
      ggml_build_forward_expand(g->graph, ggml_set_rows(ctx, keys[il], k, g->indices));
      ggml_build_forward_expand(g->graph, ggml_set_rows(ctx, values[il], v, g->indices));
    }
    g->allocate(backend);
    return g;
  }

  std::unique_ptr<DraftGraph> build_draft(int n_kv, int count) const {
    auto g = std::make_unique<DraftGraph>();
    g->init(2048);
    g->n_kv = n_kv;
    ggml_context *ctx = g->ctx;
    g->anchor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 1);
    g->anchor_id = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    g->context = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    g->positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, block);
    g->indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, int64_t(n_kv_head) * block);
    g->full_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, block);
    g->sliding_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, block);
    for (ggml_tensor *t : {g->anchor, g->anchor_id, g->context, g->positions, g->indices, g->full_mask,
                           g->sliding_mask})
      ggml_set_input(t);

    // block input: the normed anchor embedding, then the mask rows
    ggml_tensor *anchor = norm(ctx, g->anchor, at("token_embd_norm.weight"));
    ggml_tensor *masks = ggml_view_2d(ctx, at("mask_embd.weight"), hidden, block - 1,
                                      at("mask_embd.weight")->nb[1], 0);
    ggml_tensor *x = ggml_concat(ctx, anchor, masks, 1);

    ggml_tensor *full_mask = ggml_cast(ctx, g->full_mask, GGML_TYPE_F16);
    ggml_tensor *sliding_mask = ggml_cast(ctx, g->sliding_mask, GGML_TYPE_F16);
    for (size_t il = 0; il < layers.size(); ++il) {
      const Layer &layer = layers[il];
      ggml_tensor *in = norm(ctx, x, layer.attn_norm);
      ggml_tensor *q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, layer.q, in), head_dim, n_head, block);
      ggml_tensor *k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, layer.k, in), head_dim, n_kv_head, block);
      ggml_tensor *v = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, layer.v, in), head_dim, int64_t(n_kv_head) * block);
      q = rope(ctx, norm(ctx, q, layer.q_norm), g->positions);
      k = rope(ctx, norm(ctx, k, layer.k_norm), g->positions);
      k = ggml_reshape_2d(ctx, ggml_cont(ctx, k), head_dim, int64_t(n_kv_head) * block);
      // the block's own K/V sit at its positions until the committed features overwrite them
      ggml_tensor *kw = ggml_set_rows(ctx, keys[il], k, g->indices);
      ggml_tensor *vw = ggml_set_rows(ctx, values[il], v, g->indices);
      ggml_build_forward_expand(g->graph, kw);
      ggml_build_forward_expand(g->graph, vw);
      const size_t head_stride = kw->nb[1] * size_t(capacity);
      ggml_tensor *kc = ggml_view_3d(ctx, kw, head_dim, n_kv, n_kv_head, kw->nb[1], head_stride, 0);
      ggml_tensor *vc = ggml_view_3d(ctx, vw, head_dim, n_kv, n_kv_head, vw->nb[1], head_stride, 0);
      q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
      ggml_tensor *att = ggml_flash_attn_ext(ctx, q, kc, vc, layer.sliding ? sliding_mask : full_mask,
                                             1.0f / std::sqrt(float(head_dim)), 0.0f, 0.0f);
      ggml_prec_set_acc(att, GGML_PREC_F32);
      att = ggml_reshape_2d(ctx, att, int64_t(head_dim) * n_head, block);
      ggml_tensor *ffn_in = ggml_add(ctx, ggml_mul_mat(ctx, layer.output, att), x);
      ggml_tensor *h = norm(ctx, ffn_in, layer.ffn_norm);
      ggml_tensor *gate = ggml_silu(ctx, ggml_mul_mat(ctx, layer.gate, h));
      h = ggml_mul_mat(ctx, layer.down, ggml_mul(ctx, ggml_mul_mat(ctx, layer.up, h), gate));
      x = ggml_add(ctx, h, ffn_in);
    }
    x = norm(ctx, x, at("output_norm.weight"));

    // slot 0 is the anchor itself; rows 1.. predict the drafted positions
    ggml_tensor *rows = ggml_view_2d(ctx, x, hidden, count, x->nb[1], x->nb[1]);
    const bool sub = !subset.empty();
    const int64_t n_cols = sub ? int64_t(subset.size()) : vocab;
    ggml_tensor *base = ggml_mul_mat(ctx, sub ? head_sub : head, ggml_cont(ctx, rows));
    ggml_tensor *w1 = at("markov_w1.weight"), *w2 = sub ? w2_sub : at("markov_w2.weight");
    ggml_tensor *bias = ggml_reshape_2d(ctx, sub ? bias_sub : at("markov_w2.bias"), n_cols, 1);
    ggml_tensor *joint_w = at("joint_proj.weight");
    ggml_tensor *joint_b = ggml_reshape_2d(ctx, at("joint_proj.bias"), 3 * rank, 1);
    ggml_tensor *head_context = ggml_reshape_2d(ctx, g->context, hidden, 1);
    ggml_tensor *state = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, 1), 0.0f);
    ggml_tensor *prev = g->anchor_id;
    g->tokens.clear();
    g->confidence.clear();
    for (int i = 0; i < count; ++i) {
      // F32 rows of the BF16 table; after the first step `prev` indexes the draft vocabulary
      ggml_tensor *w1_prev = ggml_get_rows(ctx, sub && i > 0 ? w1_sub : w1, prev);
      ggml_tensor *hidden_i = ggml_view_2d(ctx, x, hidden, 1, x->nb[1], size_t(i + 1) * x->nb[1]);
      ggml_tensor *joint = ggml_concat(ctx, ggml_concat(ctx, state, w1_prev, 0), ggml_cont(ctx, hidden_i), 0);
      joint = ggml_concat(ctx, joint, head_context, 0);
      joint = ggml_add(ctx, ggml_mul_mat(ctx, joint_w, joint), joint_b);
      const auto chunk = [&](int c) {
        return ggml_cont(ctx, ggml_view_2d(ctx, joint, rank, 1, joint->nb[1], size_t(c) * rank * sizeof(float)));
      };
      ggml_tensor *gate = ggml_sigmoid(ctx, chunk(0));
      ggml_tensor *cand = ggml_tanh(ctx, chunk(1));
      state = ggml_add(ctx, cand, ggml_mul(ctx, gate, ggml_sub(ctx, state, cand)));
      ggml_tensor *markov = ggml_tanh(ctx, chunk(2));
      ggml_tensor *col = ggml_add(ctx, ggml_mul_mat(ctx, w2, markov), bias);
      ggml_tensor *base_i = ggml_view_2d(ctx, base, n_cols, 1, base->nb[1], size_t(i) * base->nb[1]);
      col = ggml_add(ctx, col, base_i);
      if (softcap > 0.0f)
        col = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, col, 1.0f / softcap)), softcap);
      prev = ggml_argmax(ctx, col);
      ggml_set_output(prev);
      ggml_build_forward_expand(g->graph, prev);
      g->tokens.push_back(prev);
      // how sure the head is of that token: its softmax probability
      ggml_tensor *conf = ggml_get_rows(ctx, ggml_reshape_2d(ctx, ggml_soft_max(ctx, col), 1, n_cols), prev);
      ggml_set_output(conf);
      ggml_build_forward_expand(g->graph, conf);
      g->confidence.push_back(conf);
    }
    g->allocate(backend);
    return g;
  }
};

size_t DSparkDraft::device_bytes(const GGUFFile &file, int capacity, size_t head_bytes, size_t draft_vocab) {
  size_t bytes = 0;
  for (const auto &[name, meta] : file.tensors) bytes += size_t(meta.size_bytes) + 512;
  if (draft_vocab > 0) {  // gathered rows: the target head, markov_w1/w2 and the bias
    const auto w2 = file.tensors.find("markov_w2.weight");
    const double vocab = w2 != file.tensors.end() && w2->second.shape.size() > 1 ? double(w2->second.shape[1]) : 1.0;
    double tables = 0;
    for (const char *name : {"markov_w1.weight", "markov_w2.weight", "markov_w2.bias"})
      if (const auto it = file.tensors.find(name); it != file.tensors.end()) tables += double(it->second.size_bytes);
    bytes += size_t((double(head_bytes) + tables) * double(draft_vocab) / std::max(vocab, 1.0)) + 4096;
  }
  const double blocks = number(file, "dflash.block_count");
  const double kv = number(file, "dflash.attention.head_count_kv") * number(file, "dflash.attention.key_length");
  bytes += size_t(blocks * kv) * size_t(padded(capacity + kPad)) * 2 * sizeof(ggml_fp16_t);
  return bytes + (256ull << 20);  // draft and inject graph workspaces
}

namespace {
// Rows `ids` (along ne[1]; a 1-D tensor counts as one value per row) of a device tensor, as a new tensor of the same
// type in `ctx`; returns the tensor and its gathered bytes.
ggml_tensor *subset_tensor(ggml_context *ctx, ggml_tensor *src, const std::vector<int32_t> &ids,
                           std::vector<uint8_t> &bytes) {
  const bool flat = ggml_n_dims(src) == 1;
  const size_t row = flat ? ggml_element_size(src) : src->nb[1];
  if (!flat && (ggml_n_dims(src) != 2 || !ggml_is_contiguous(src)))
    throw std::runtime_error("draft vocabulary: unsupported tensor layout");
  std::vector<uint8_t> all(ggml_nbytes(src));
  ggml_backend_tensor_get(src, all.data(), 0, all.size());
  bytes.resize(row * ids.size());
  for (size_t i = 0; i < ids.size(); ++i)
    std::memcpy(bytes.data() + i * row, all.data() + size_t(ids[i]) * row, row);
  return flat ? ggml_new_tensor_1d(ctx, src->type, int64_t(ids.size()))
              : ggml_new_tensor_2d(ctx, src->type, src->ne[0], int64_t(ids.size()));
}
}  // namespace

DSparkDraft::DSparkDraft(GGUFFile &file, ggml_backend_t backend, ggml_tensor *head, int hidden, int capacity,
                         const std::vector<int32_t> &draft_vocab)
    : impl_(std::make_unique<Impl>()) {
  Impl &m = *impl_;
  const auto arch = file.kv_string.find("general.architecture");
  if (arch == file.kv_string.end() || arch->second != "dflash")
    throw std::runtime_error("the draft GGUF is not a dflash model");
  m.backend = backend;
  m.head = head;
  m.hidden = int(number(file, "dflash.embedding_length"));
  m.n_head = int(number(file, "dflash.attention.head_count"));
  m.n_kv_head = int(number(file, "dflash.attention.head_count_kv"));
  m.head_dim = int(number(file, "dflash.attention.key_length"));
  m.block = int(number(file, "dflash.block_size"));
  m.window = int(number(file, "dflash.attention.sliding_window"));
  m.eps = float(number(file, "dflash.attention.layer_norm_rms_epsilon"));
  m.rope_base = float(number(file, "dflash.rope.freq_base"));
  m.softcap = float(number(file, "dflash.final_logit_softcapping"));
  const int n_layer = int(number(file, "dflash.block_count"));
  const auto targets = file.kv_arr_int.find("dflash.target_layers");
  if (targets == file.kv_arr_int.end() || targets->second.empty())
    throw std::runtime_error("draft GGUF lacks dflash.target_layers");
  m.taps.assign(targets->second.begin(), targets->second.end());
  const auto pattern = file.kv_arr_int.find("dflash.attention.sliding_window_pattern");
  if (pattern == file.kv_arr_int.end() || int(pattern->second.size()) != n_layer)
    throw std::runtime_error("draft GGUF lacks dflash.attention.sliding_window_pattern");
  if (m.hidden != hidden || m.block < 2 || m.head_dim != int(number(file, "dflash.rope.dimension_count")) ||
      int(number(file, "dflash.attention.value_length")) != m.head_dim ||
      number(file, "dflash.sample_from_anchor") != 0 || number(file, "dflash.has_markov_context") == 0 ||
      number(file, "dflash.has_confidence_head") != 0 || file.tensors.count("d2t"))
    throw std::runtime_error("unsupported draft variant (expects the Inkling 2 Mini DSpark head)");
  m.capacity = padded(capacity + m.block);

  if (!file.enable_mmap()) throw std::runtime_error("cannot map the draft GGUF");
  ggml_init_params params{(file.tensors.size() + 8) * ggml_tensor_overhead(), nullptr, true};
  m.weight_ctx = ggml_init(params);
  if (!m.weight_ctx) throw std::runtime_error("draft weight context allocation failed");
  for (const auto &[name, meta] : file.tensors) {
    int64_t ne[4] = {1, 1, 1, 1};
    if (meta.shape.empty() || meta.shape.size() > 4) throw std::runtime_error("unsupported draft tensor: " + name);
    for (size_t i = 0; i < meta.shape.size(); ++i) ne[i] = int64_t(meta.shape[i]);
    ggml_tensor *t = ggml_new_tensor_4d(m.weight_ctx, static_cast<ggml_type>(meta.type), ne[0], ne[1], ne[2], ne[3]);
    if (ggml_nbytes(t) != meta.size_bytes) throw std::runtime_error("unexpected draft tensor size: " + name);
    m.weights.emplace(name, t);
  }
  m.weight_buffer = ggml_backend_alloc_ctx_tensors(m.weight_ctx, backend);
  if (!m.weight_buffer) throw std::runtime_error("draft weight allocation failed");
  ggml_backend_buffer_set_usage(m.weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  for (const auto &[name, meta] : file.tensors) {
    const auto *data = file.mmap_bytes(meta, meta.offset, meta.size_bytes);
    if (!data) throw std::runtime_error("unmapped draft tensor: " + name);
    ggml_backend_tensor_set(m.weights.at(name), data, 0, meta.size_bytes);
  }

  for (int il = 0; il < n_layer; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    Layer layer{};
    layer.attn_norm = m.at(p + "attn_norm.weight");
    layer.q = m.at(p + "attn_q.weight");
    layer.k = m.at(p + "attn_k.weight");
    layer.v = m.at(p + "attn_v.weight");
    layer.q_norm = m.at(p + "attn_q_norm.weight");
    layer.k_norm = m.at(p + "attn_k_norm.weight");
    layer.output = m.at(p + "attn_output.weight");
    layer.ffn_norm = m.at(p + "ffn_norm.weight");
    layer.gate = m.at(p + "ffn_gate.weight");
    layer.up = m.at(p + "ffn_up.weight");
    layer.down = m.at(p + "ffn_down.weight");
    layer.ctx_mix = m.at(p + "ctx_mix.weight");
    layer.ctx_norm = m.at(p + "ctx_norm.weight");
    layer.k_ctx = m.at(p + "attn_k_ctx.weight");
    layer.v_ctx = m.at(p + "attn_v_ctx.weight");
    layer.k_ctx_norm = m.at(p + "attn_k_ctx_norm.weight");
    layer.sliding = pattern->second[size_t(il)] != 0;
    m.layers.push_back(layer);
  }
  m.rank = int(m.at("markov_w1.weight")->ne[0]);
  m.vocab = int(m.at("markov_w2.weight")->ne[1]);
  if (head->ne[0] != m.hidden || head->ne[1] < m.vocab || m.at("markov_w1.weight")->ne[1] < m.vocab ||
      m.at("joint_proj.weight")->ne[0] != 2 * m.rank + 2 * m.hidden ||
      m.at("mask_embd.weight")->ne[1] < m.block - 1)
    throw std::runtime_error("draft tensor shapes do not match the target");

  if (!draft_vocab.empty()) {
    m.subset = draft_vocab;
    std::sort(m.subset.begin(), m.subset.end());
    m.subset.erase(std::unique(m.subset.begin(), m.subset.end()), m.subset.end());
    if (m.subset.front() < 0 || m.subset.back() >= m.vocab || m.subset.size() < size_t(m.block))
      throw std::runtime_error("draft vocabulary ids outside the draft's vocabulary");
    ggml_init_params sub_params{8 * ggml_tensor_overhead(), nullptr, true};
    m.subset_ctx = ggml_init(sub_params);
    if (!m.subset_ctx) throw std::runtime_error("draft vocabulary context allocation failed");
    std::vector<uint8_t> b_head, b_w1, b_w2, b_bias;
    m.head_sub = subset_tensor(m.subset_ctx, head, m.subset, b_head);
    m.w1_sub = subset_tensor(m.subset_ctx, m.at("markov_w1.weight"), m.subset, b_w1);
    m.w2_sub = subset_tensor(m.subset_ctx, m.at("markov_w2.weight"), m.subset, b_w2);
    m.bias_sub = subset_tensor(m.subset_ctx, m.at("markov_w2.bias"), m.subset, b_bias);
    m.subset_buffer = ggml_backend_alloc_ctx_tensors(m.subset_ctx, backend);
    if (!m.subset_buffer) throw std::runtime_error("draft vocabulary allocation failed");
    ggml_backend_buffer_set_usage(m.subset_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(m.head_sub, b_head.data(), 0, b_head.size());
    ggml_backend_tensor_set(m.w1_sub, b_w1.data(), 0, b_w1.size());
    ggml_backend_tensor_set(m.w2_sub, b_w2.data(), 0, b_w2.size());
    ggml_backend_tensor_set(m.bias_sub, b_bias.data(), 0, b_bias.size());
  }

  ggml_init_params cache_params{size_t(2 * n_layer + 1) * ggml_tensor_overhead(), nullptr, true};
  m.cache_ctx = ggml_init(cache_params);
  if (!m.cache_ctx) throw std::runtime_error("draft cache context allocation failed");
  for (int il = 0; il < n_layer; ++il)
    for (auto *list : {&m.keys, &m.values})
      list->push_back(ggml_new_tensor_2d(m.cache_ctx, GGML_TYPE_F16, m.head_dim, int64_t(m.capacity) * m.n_kv_head));
  m.cache_buffer = ggml_backend_alloc_ctx_tensors(m.cache_ctx, backend);
  if (!m.cache_buffer) throw std::runtime_error("draft cache allocation failed");
  ggml_backend_buffer_clear(m.cache_buffer, 0);
  m.context.assign(size_t(kContextRows) * m.hidden, 0.0f);
  m.context_pos.assign(kContextRows, -1);
}

DSparkDraft::~DSparkDraft() = default;

size_t DSparkDraft::allocated_bytes() const {
  size_t n = 0;
  for (auto *b : {impl_->weight_buffer, impl_->cache_buffer, impl_->subset_buffer})
    if (b) n += ggml_backend_buffer_get_size(b);
  return n;
}

int DSparkDraft::block_size() const { return impl_->block; }
const std::vector<int> &DSparkDraft::tap_layers() const { return impl_->taps; }

void DSparkDraft::inject(const float *features, int pos, int n) {
  Impl &m = *impl_;
  if (pos < 0 || n <= 0 || pos + n > m.capacity) throw std::runtime_error("draft inject outside its capacity");
  if (pos == 0) std::fill(m.context_pos.begin(), m.context_pos.end(), -1);
  const size_t width = size_t(m.hidden) * m.taps.size();
  for (int done = 0; done < n;) {
    const int rows = std::min(n - done, kInjectRows);
    auto &g = m.inject_graphs[rows];
    if (!g) g = m.build_inject(rows);
    std::vector<int32_t> positions(rows), indices(size_t(rows) * m.n_kv_head);
    for (int t = 0; t < rows; ++t) {
      positions[t] = pos + done + t;
      for (int h = 0; h < m.n_kv_head; ++h)
        indices[size_t(t) * m.n_kv_head + h] = h * m.capacity + pos + done + t;
    }
    ggml_backend_tensor_set(g->features, features + size_t(done) * width, 0, rows * width * sizeof(float));
    ggml_backend_tensor_set(g->positions, positions.data(), 0, positions.size() * sizeof(int32_t));
    ggml_backend_tensor_set(g->indices, indices.data(), 0, indices.size() * sizeof(int32_t));
    if (ggml_backend_graph_compute(m.backend, g->graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("draft inject graph failed");
    std::vector<float> context(size_t(rows) * m.hidden);
    ggml_backend_tensor_get(g->context, context.data(), 0, context.size() * sizeof(float));
    for (int t = 0; t < rows; ++t) {
      const int p = pos + done + t, slot = p % kContextRows;
      std::copy_n(context.data() + size_t(t) * m.hidden, m.hidden, m.context.data() + size_t(slot) * m.hidden);
      m.context_pos[slot] = p;
    }
    done += rows;
  }
}

DSparkDraft::Draft DSparkDraft::draft(const float *embedding, int anchor_token, int anchor_pos, int count) {
  Impl &m = *impl_;
  if (anchor_pos < 1 || anchor_pos + m.block > m.capacity) throw std::runtime_error("draft outside its capacity");
  const int last = anchor_pos - 1;
  if (m.context_pos[last % kContextRows] != last) throw std::runtime_error("draft features lag the anchor");
  const int n_kv = std::min(m.capacity, padded(anchor_pos + m.block));
  count = std::clamp(count, 1, m.block - 1);
  if (!m.draft_graphs.empty() && m.draft_graphs.begin()->second->n_kv != n_kv) m.draft_graphs.clear();
  auto &slot = m.draft_graphs[count];
  if (!slot) slot = m.build_draft(n_kv, count);
  DraftGraph &g = *slot;
  std::vector<int32_t> positions(m.block), indices(size_t(m.block) * m.n_kv_head);
  for (int t = 0; t < m.block; ++t) {
    positions[t] = anchor_pos + t;
    for (int h = 0; h < m.n_kv_head; ++h) indices[size_t(t) * m.n_kv_head + h] = h * m.capacity + anchor_pos + t;
  }
  // Every block query sees what the anchor's query sees, plus the whole block.
  std::vector<float> full(size_t(n_kv) * m.block, -std::numeric_limits<float>::infinity()), sliding = full;
  const int end = anchor_pos + m.block, first = std::max(0, anchor_pos - m.window + 1);
  for (int t = 0; t < m.block; ++t) {
    std::fill_n(full.begin() + size_t(t) * n_kv, end, 0.0f);
    std::fill(sliding.begin() + size_t(t) * n_kv + first, sliding.begin() + size_t(t) * n_kv + end, 0.0f);
  }
  const int32_t anchor = anchor_token;
  ggml_backend_tensor_set(g.anchor, embedding, 0, size_t(m.hidden) * sizeof(float));
  ggml_backend_tensor_set(g.anchor_id, &anchor, 0, sizeof(anchor));
  ggml_backend_tensor_set(g.context, m.context.data() + size_t(last % kContextRows) * m.hidden, 0,
                          size_t(m.hidden) * sizeof(float));
  ggml_backend_tensor_set(g.positions, positions.data(), 0, positions.size() * sizeof(int32_t));
  ggml_backend_tensor_set(g.indices, indices.data(), 0, indices.size() * sizeof(int32_t));
  ggml_backend_tensor_set(g.full_mask, full.data(), 0, full.size() * sizeof(float));
  ggml_backend_tensor_set(g.sliding_mask, sliding.data(), 0, sliding.size() * sizeof(float));
  if (ggml_backend_graph_compute(m.backend, g.graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("draft graph failed");
  Draft out;
  for (size_t i = 0; i < g.tokens.size(); ++i) {
    int32_t id = 0;
    float p = 0;
    ggml_backend_tensor_get(g.tokens[i], &id, 0, sizeof(id));
    ggml_backend_tensor_get(g.confidence[i], &p, 0, sizeof(p));
    if (!m.subset.empty()) {
      if (id < 0 || size_t(id) >= m.subset.size()) throw std::runtime_error("draft returned an id outside its vocabulary");
      id = m.subset[size_t(id)];
    }
    out.tokens.push_back(id);
    out.confidence.push_back(p);
  }
  return out;
}

}  // namespace inkling2
