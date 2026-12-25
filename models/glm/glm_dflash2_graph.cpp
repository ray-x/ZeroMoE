#include "glm_dflash2_graph.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "dense_dispatch.hpp"
#include "engine.hpp"
#include "glm_dflash2_ops.hpp"
#include "graph_core.hpp"
#include "logger.hpp"

#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <unistd.h>

namespace glm_dflash2 {
namespace {

using zeromoe::graph::GraphCore;

constexpr int kInjectChunk = 64;

const SafetensorsTensorInfo *find_tensor(const SafetensorsModelInfo &m, const std::string &name) {
  for (const char *prefix : {"", "model."}) {
    auto it = m.tensors.find(prefix + name);
    if (it != m.tensors.end()) return &it->second;
  }
  return nullptr;
}

float bf16_to_f32(uint16_t v) {
  const uint32_t bits = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

bool read_range(int fd, uint64_t offset, void *dst, size_t bytes) {
  auto *out = static_cast<uint8_t *>(dst);
  while (bytes > 0) {
    const ssize_t n = pread(fd, out, bytes, static_cast<off_t>(offset));
    if (n <= 0) return false;
    out += n;
    offset += static_cast<uint64_t>(n);
    bytes -= static_cast<size_t>(n);
  }
  return true;
}

}  // namespace

bool resolve_config(const SafetensorsModelInfo &model, const Dflash2ConfigJson &json,
                    int trunk_layers, int trunk_vocab, Config &out, std::string &error) {
  Config c;
  const auto need = [&](const std::string &name) -> const SafetensorsTensorInfo * {
    const auto *t = find_tensor(model, name);
    if (!t) error = "DFlash2 checkpoint is missing tensor " + name;
    return t;
  };
  const auto *norm = need("hidden_norm.weight");
  const auto *fc = need("fc.weight");
  const auto *qn = need("layers.0.self_attn.q_norm.weight");
  const auto *qp = need("layers.0.self_attn.q_proj.weight");
  const auto *kp = need("layers.0.self_attn.k_proj.weight");
  const auto *gp = need("layers.0.mlp.gate_proj.weight");
  const auto *base = need("layers.0.attention_conv.base_kernel");
  const auto *proj = need("layers.0.attention_conv.kernel_projection.weight");
  const auto *hp = need("candidate_selector.hidden_projection.weight");
  const auto *succ = need("candidate_selector.successor_codebook");
  const auto *pred = need("candidate_selector.predecessor_codebook");
  if (!norm || !fc || !qn || !qp || !kp || !gp || !base || !proj || !hp || !succ || !pred) return false;
  if (norm->shape.size() != 1 || fc->shape.size() != 2 || qn->shape.size() != 1 ||
      qp->shape.size() != 2 || kp->shape.size() != 2 || gp->shape.size() != 2 ||
      base->shape.size() != 3 || proj->shape.size() != 2 || hp->shape.size() != 2 ||
      succ->shape.size() != 2 || pred->shape.size() != 2) {
    error = "DFlash2 checkpoint tensors have unexpected ranks";
    return false;
  }
  c.hidden = static_cast<int>(norm->shape[0]);
  c.head_dim = static_cast<int>(qn->shape[0]);
  if (c.head_dim <= 0 || qp->shape[0] % c.head_dim || kp->shape[0] % c.head_dim) {
    error = "DFlash2 attention geometry is not a multiple of the head dimension";
    return false;
  }
  c.n_heads = static_cast<int>(qp->shape[0] / c.head_dim);
  c.n_kv_heads = static_cast<int>(kp->shape[0] / c.head_dim);
  c.ffn = static_cast<int>(gp->shape[0]);
  c.conv_kernel = static_cast<int>(base->shape[1]);
  c.selector_rank = static_cast<int>(hp->shape[0]);
  c.vocab = static_cast<int>(succ->shape[0]);
  if (c.hidden <= 0 || c.n_heads % c.n_kv_heads || static_cast<int>(base->shape[0]) != 2 ||
      static_cast<int>(base->shape[2]) != c.hidden || c.conv_kernel != 2 ||
      fc->shape[0] != c.hidden || hp->shape[1] != c.hidden || pred->shape[0] != succ->shape[0] ||
      pred->shape[1] != c.selector_rank || succ->shape[1] != c.selector_rank ||
      proj->shape[1] != c.hidden) {
    error = "DFlash2 checkpoint geometry is inconsistent";
    return false;
  }
  const int coeffs = static_cast<int>(proj->shape[0]);
  if (coeffs % (2 * c.conv_kernel) || c.hidden % (coeffs / (2 * c.conv_kernel))) {
    error = "DFlash2 convolution projection does not describe whole groups";
    return false;
  }
  c.conv_group = c.hidden / (coeffs / (2 * c.conv_kernel));
  c.n_layers = 0;
  while (find_tensor(model, "layers." + std::to_string(c.n_layers) + ".self_attn.q_proj.weight"))
    ++c.n_layers;
  if (c.n_layers == 0 || fc->shape[1] % c.hidden) {
    error = "DFlash2 checkpoint has no layers or a ragged feature fan-in";
    return false;
  }
  const int n_features = static_cast<int>(fc->shape[1] / c.hidden);
  if (c.vocab != trunk_vocab) {
    error = "DFlash2 selector vocabulary does not match the target";
    return false;
  }

  const auto assume = [&](const std::string &what) { c.assumed.push_back(what); };
  if (json.present) {
    if (json.n_layers && json.n_layers != c.n_layers) { error = "config num_hidden_layers disagrees with the checkpoint"; return false; }
    if (json.head_dim && json.head_dim != c.head_dim) { error = "config head_dim disagrees with the checkpoint"; return false; }
    if (json.n_heads && json.n_heads != c.n_heads) { error = "config num_attention_heads disagrees with the checkpoint"; return false; }
    if (json.n_kv_heads && json.n_kv_heads != c.n_kv_heads) { error = "config num_key_value_heads disagrees with the checkpoint"; return false; }
    if (json.conv_group_size && json.conv_group_size != c.conv_group) { error = "config conv_group_size disagrees with the checkpoint"; return false; }
    if (json.conv_kernel_size && json.conv_kernel_size != c.conv_kernel) { error = "config conv_kernel_size disagrees with the checkpoint"; return false; }
    if (json.selector_rank && json.selector_rank != c.selector_rank) { error = "config selector_rank disagrees with the checkpoint"; return false; }
  }
  const auto from_json = [&](bool present) { return json.present && present; };

  if (from_json(json.block_size > 0)) c.block_size = json.block_size;
  else assume("block_size=" + std::to_string(c.block_size));
  if (from_json(json.mask_token_id >= 0)) c.mask_token_id = json.mask_token_id;
  else { c.mask_token_id = 154856; assume("mask_token_id=154856"); }
  if (from_json(json.selector_top_k > 0)) c.selector_top_k = json.selector_top_k;
  else assume("selector_top_k=" + std::to_string(c.selector_top_k));
  if (from_json(json.eps > 0.0f)) c.eps = json.eps;
  else assume("rms_norm_eps=1e-5");
  if (from_json(json.rope_theta > 0.0f)) c.rope_theta = json.rope_theta;
  else assume("rope_theta=1e4");
  if (from_json(json.rope_neox >= 0)) c.rope_neox = json.rope_neox != 0;
  else assume("rope_is_neox_style=true");
  if (from_json(!json.target_layer_ids.empty())) c.target_layers = json.target_layer_ids;
  else {
    // Published GLM-5.3-Flash-DFlash2 layout; any other checkpoint needs its config.json.
    if (n_features == 5 && trunk_layers == 45) c.target_layers = {5, 14, 24, 33, 42};
    else {
      error = "DFlash2 target_layer_ids are unknown for this checkpoint; pass its config.json (spec_dflash2_config)";
      return false;
    }
    std::string text = "target_layer_ids=[";
    for (size_t i = 0; i < c.target_layers.size(); ++i) text += (i ? "," : "") + std::to_string(c.target_layers[i]);
    assume(text + "] (published GLM-5.3-Flash layout)");
  }
  if (static_cast<int>(c.target_layers.size()) != n_features ||
      !std::is_sorted(c.target_layers.begin(), c.target_layers.end()) ||
      std::adjacent_find(c.target_layers.begin(), c.target_layers.end()) != c.target_layers.end() ||
      c.target_layers.front() < 0 || c.target_layers.back() >= trunk_layers) {
    error = "DFlash2 target layer ids must be " + std::to_string(n_features) +
            " ascending, unique trunk layers";
    return false;
  }
  if (c.block_size < 3 || c.block_size > 64 || c.selector_top_k < 1 || c.selector_top_k > 64 ||
      c.mask_token_id < 0 || c.mask_token_id >= c.vocab || c.selector_rank <= 0) {
    error = "DFlash2 block size, selector width or mask token is out of range";
    return false;
  }
  out = std::move(c);
  return true;
}

struct Runtime::Impl : GraphCore {
  struct Layer {
    ggml_tensor *in_norm = nullptr, *post_norm = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
                *o = nullptr, *qn = nullptr, *kn = nullptr, *gate = nullptr, *up = nullptr,
                *down = nullptr, *conv_a_base = nullptr, *conv_a_proj = nullptr,
                *conv_f_base = nullptr, *conv_f_proj = nullptr, *kc = nullptr, *vc = nullptr;
  };
  struct Pass {
    ggml_context *ctx = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_tensor *feat = nullptr, *emb = nullptr, *pos = nullptr, *rows = nullptr, *mask = nullptr,
                *hidden = nullptr, *logits = nullptr, *cand = nullptr, *unary = nullptr;
    int n = 0;
  };

  std::shared_ptr<StreamingEngine> owner;
  Config cfg;
  EmbedFn embed;
  ggml_context *weight_ctx = nullptr, *state_ctx = nullptr;
  std::vector<Layer> layers;
  ggml_tensor *fc = nullptr, *hidden_norm = nullptr, *out_norm = nullptr, *head = nullptr;
  Pass inject1, inject_chunk, block;
  int kv_cap = 0;
  std::vector<uint16_t> succ_book, pred_book;
  std::vector<float> hidden_proj;  // [rank][hidden]
  std::vector<float> emb_rows, hidden_out;
  const void *head_ptr = nullptr;

  ~Impl() {
    for (Pass *p : {&inject1, &inject_chunk, &block}) {
      if (p->sched) {
        ggml_backend_sched_synchronize(p->sched);
        zeromoe::live::release(p->sched);
        ggml_backend_sched_free(p->sched);
      }
    }
    for (Pass *p : {&inject1, &inject_chunk, &block})
      if (p->ctx) ggml_free(p->ctx);
    dense.free_buffer();
    state.free_buffer();
    if (weight_ctx) ggml_free(weight_ctx);
    if (state_ctx) ggml_free(state_ctx);
    ggml_backend_t c = cuda, h = cpu;
    release_core();  // frees host-bound input buffers and each pass's host allocations
    if (c) ggml_backend_free(c);
    if (h) ggml_backend_free(h);
  }

  ggml_context *make_context(size_t bytes) {
    void *storage = alloc_host(bytes);
    return storage ? ggml_init({bytes, storage, true}) : nullptr;
  }

  bool upload_all(int fd, const SafetensorsModelInfo &model,
                  const std::vector<std::pair<ggml_tensor *, const SafetensorsTensorInfo *>> &uploads,
                  std::string &error) {
    std::vector<uint8_t> raw;
    std::vector<float> converted;
    for (const auto &[tensor, info] : uploads) {
      raw.resize(info->length);
      if (!read_range(fd, info->offset, raw.data(), raw.size())) {
        error = "short read of DFlash2 tensor " + info->name;
        return false;
      }
      if (tensor->type == GGML_TYPE_F32) {
        converted.resize(raw.size() / 2);
        const auto *src = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < converted.size(); ++i) converted[i] = bf16_to_f32(src[i]);
        if (ggml_nbytes(tensor) != converted.size() * sizeof(float)) {
          error = "DFlash2 tensor size mismatch: " + info->name;
          return false;
        }
        ggml_backend_tensor_set(tensor, converted.data(), 0, ggml_nbytes(tensor));
      } else {
        if (ggml_nbytes(tensor) != raw.size()) {
          error = "DFlash2 tensor size mismatch: " + info->name;
          return false;
        }
        ggml_backend_tensor_set(tensor, raw.data(), 0, raw.size());
      }
    }
    (void)model;
    return true;
  }

  ggml_tensor *grouped_conv(ggml_context *ctx, ggml_tensor *hidden, ggml_tensor *coeff,
                            ggml_tensor *base, int side, int B) const {
    return dflash2_grouped_conv(ctx, hidden, coeff, base, side, B, cfg.conv_group, cfg.conv_kernel);
  }

  ggml_tensor *rope(ggml_context *ctx, ggml_tensor *x, ggml_tensor *pos) const {
    return ggml_rope_ext(ctx, x, pos, nullptr, cfg.head_dim,
                         cfg.rope_neox ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL, 0,
                         cfg.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
  }

  ggml_tensor *norm(ggml_context *ctx, ggml_tensor *x, ggml_tensor *gain) const {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, cfg.eps), gain);
  }

  bool finish_pass(Pass &p, const char *what, std::string &error) {
    ggml_backend_t backends[] = {cuda, cpu};
    p.sched = ggml_backend_sched_new(backends, nullptr, 2, 4096, false, true);
    if (!p.sched || !ggml_backend_sched_alloc_graph(p.sched, p.graph)) {
      error = std::string("cannot allocate the DFlash2 ") + what + " graph";
      return false;
    }
    zeromoe::live::claim(p.sched, device, zeromoe::live::Region::Draft, ggml_backend_sched_get_buffer_size(p.sched, cuda));
    return true;
  }

  // Writes n rows of target features into every layer's K/V cache.
  bool build_inject(Pass &p, int n, std::string &error) {
    p.n = n;
    p.ctx = make_context(2048 * ggml_tensor_overhead() + ggml_graph_overhead_custom(2048, false));
    if (!p.ctx) { error = "host budget refused DFlash2 inject graph"; return false; }
    const int64_t width = static_cast<int64_t>(cfg.hidden) * static_cast<int64_t>(cfg.target_layers.size());
    p.feat = host_input(p.ctx, GGML_TYPE_F32, {width, n}, 0, "df2_features");
    p.pos = host_input(p.ctx, GGML_TYPE_I32, {n}, 0, "df2_inject_pos");
    p.rows = host_input(p.ctx, GGML_TYPE_I32, {static_cast<int64_t>(n) * cfg.n_kv_heads}, 0, "df2_inject_rows");
    if (!p.feat || !p.pos || !p.rows) { error = "host budget refused DFlash2 inject inputs"; return false; }
    p.graph = ggml_new_graph_custom(p.ctx, 2048, false);
    ggml_tensor *g = norm(p.ctx, ggml_mul_mat(p.ctx, fc, p.feat), hidden_norm);
    for (const Layer &l : layers) {
      ggml_tensor *k = ggml_reshape_3d(p.ctx, ggml_mul_mat(p.ctx, l.k, g), cfg.head_dim, cfg.n_kv_heads, n);
      ggml_tensor *v = ggml_reshape_3d(p.ctx, ggml_mul_mat(p.ctx, l.v, g), cfg.head_dim, cfg.n_kv_heads, n);
      k = rope(p.ctx, norm(p.ctx, k, l.kn), p.pos);
      ggml_build_forward_expand(p.graph, ggml_set_rows(p.ctx, l.kc, ggml_reshape_2d(p.ctx, k, cfg.head_dim, static_cast<int64_t>(cfg.n_kv_heads) * n), p.rows));
      ggml_build_forward_expand(p.graph, ggml_set_rows(p.ctx, l.vc, ggml_reshape_2d(p.ctx, v, cfg.head_dim, static_cast<int64_t>(cfg.n_kv_heads) * n), p.rows));
    }
    return finish_pass(p, "inject", error);
  }

  // One anchor + (block_size - 1) mask rows through the whole stack; the block's
  // own K/V land in scratch cache cells beyond the injected prefix.
  bool build_block(Pass &p, std::string &error) {
    const int B = cfg.block_size;
    p.n = B;
    p.ctx = make_context(4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false));
    if (!p.ctx) { error = "host budget refused DFlash2 block graph"; return false; }
    p.emb = host_input(p.ctx, GGML_TYPE_F32, {cfg.hidden, B}, 0, "df2_block_embd");
    p.pos = host_input(p.ctx, GGML_TYPE_I32, {B}, 0, "df2_block_pos");
    p.rows = host_input(p.ctx, GGML_TYPE_I32, {static_cast<int64_t>(B) * cfg.n_kv_heads}, 0, "df2_block_rows");
    p.mask = host_input(p.ctx, GGML_TYPE_F16, {kv_cap, B}, 0, "df2_block_mask");
    if (!p.emb || !p.pos || !p.rows || !p.mask) { error = "host budget refused DFlash2 block inputs"; return false; }
    p.graph = ggml_new_graph_custom(p.ctx, 4096, false);
    ggml_context *ctx = p.ctx;
    ggml_tensor *x = p.emb;
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    for (const Layer &l : layers) {
      ggml_tensor *h = norm(ctx, x, l.in_norm);
      ggml_tensor *coeff_a = ggml_mul_mat(ctx, l.conv_a_proj, h);
      ggml_tensor *a = grouped_conv(ctx, h, coeff_a, l.conv_a_base, 0, B);
      ggml_tensor *q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.q, a), cfg.head_dim, cfg.n_heads, B);
      ggml_tensor *k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.k, a), cfg.head_dim, cfg.n_kv_heads, B);
      ggml_tensor *v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.v, a), cfg.head_dim, cfg.n_kv_heads, B);
      q = rope(ctx, norm(ctx, q, l.qn), p.pos);
      k = rope(ctx, norm(ctx, k, l.kn), p.pos);
      const int64_t rows = static_cast<int64_t>(cfg.n_kv_heads) * B;
      ggml_tensor *kc = ggml_set_rows(ctx, l.kc, ggml_reshape_2d(ctx, k, cfg.head_dim, rows), p.rows);
      ggml_tensor *vc = ggml_set_rows(ctx, l.vc, ggml_reshape_2d(ctx, v, cfg.head_dim, rows), p.rows);
      ggml_tensor *attn = ggml_flash_attn_ext(
          ctx, ggml_permute(ctx, q, 0, 2, 1, 3),
          ggml_reshape_3d(ctx, kc, cfg.head_dim, kv_cap, cfg.n_kv_heads),
          ggml_reshape_3d(ctx, vc, cfg.head_dim, kv_cap, cfg.n_kv_heads), p.mask, scale, 0.0f, 0.0f);
      ggml_tensor *o = ggml_mul_mat(ctx, l.o, ggml_reshape_2d(ctx, attn, static_cast<int64_t>(cfg.head_dim) * cfg.n_heads, B));
      o = grouped_conv(ctx, o, coeff_a, l.conv_a_base, 1, B);
      ggml_tensor *ffn_in = ggml_add(ctx, o, x);
      ggml_tensor *f = norm(ctx, ffn_in, l.post_norm);
      ggml_tensor *coeff_f = ggml_mul_mat(ctx, l.conv_f_proj, f);
      f = grouped_conv(ctx, f, coeff_f, l.conv_f_base, 0, B);
      f = ggml_mul_mat(ctx, l.down, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, l.gate, f), ggml_mul_mat(ctx, l.up, f)));
      f = grouped_conv(ctx, f, coeff_f, l.conv_f_base, 1, B);
      x = ggml_add(ctx, f, ffn_in);
    }
    p.hidden = norm(ctx, x, out_norm);
    p.logits = ggml_mul_mat(ctx, head, p.hidden);
    const int64_t steps = B - 1, K = cfg.selector_top_k, V = cfg.vocab;
    ggml_tensor *rows_1_to_end = ggml_view_2d(ctx, p.logits, V, steps, p.logits->nb[1], p.logits->nb[1]);
    p.cand = ggml_cont(ctx, ggml_argsort_top_k(ctx, rows_1_to_end, static_cast<int>(K)));
    ggml_tensor *scalar = ggml_view_3d(ctx, p.logits, 1, V, steps, p.logits->nb[0], p.logits->nb[1], p.logits->nb[1]);
    p.unary = ggml_get_rows(ctx, scalar, p.cand);
    for (ggml_tensor *t : {p.hidden, p.cand, p.unary}) {
      ggml_set_output(t);
      ggml_build_forward_expand(p.graph, t);
    }
    return finish_pass(p, "block", error);
  }

  bool run(Pass &p, std::string &error) {
    if (ggml_backend_sched_graph_compute(p.sched, p.graph) != GGML_STATUS_SUCCESS) {
      error = "DFlash2 graph execution failed";
      return false;
    }
    ggml_backend_sched_synchronize(p.sched);
    return true;
  }

  bool inject_pass(Pass &p, int first, int count, const float *features, std::string &error) {
    const size_t width = static_cast<size_t>(cfg.hidden) * cfg.target_layers.size();
    auto *feat = static_cast<float *>(p.feat->data);
    std::fill(feat, feat + width * p.n, 0.0f);
    std::memcpy(feat, features, width * count * sizeof(float));
    auto *pos = static_cast<int32_t *>(p.pos->data);
    auto *rows = static_cast<int32_t *>(p.rows->data);
    for (int t = 0; t < p.n; ++t) {
      pos[t] = first + t;
      for (int h = 0; h < cfg.n_kv_heads; ++h) rows[t * cfg.n_kv_heads + h] = h * kv_cap + first + t;
    }
    return run(p, error);
  }
};

Runtime::~Runtime() = default;

std::unique_ptr<Runtime> Runtime::create(std::shared_ptr<StreamingEngine> owner,
                                         const std::string &path, const Config &config,
                                         const Options &options, EmbedFn embed, std::string &error) {
  error.clear();
  const auto started = std::chrono::steady_clock::now();
  if (!owner || !embed || options.device < 0 || !options.device_budget || options.capacity <= 0) {
    error = "DFlash2 draft needs an engine owner, embedding lookup, device and budget";
    return nullptr;
  }
  SafetensorsModelInfo model;
  if (!SafetensorsAdapter::parse_file(path, model)) {
    error = "cannot parse DFlash2 safetensors file " + path;
    return nullptr;
  }
  auto self = std::unique_ptr<Runtime>(new Runtime());
  self->config_ = config;
  self->impl_ = std::make_unique<Impl>();
  Impl &g = *self->impl_;
  g.owner = std::move(owner);
  g.engine = g.owner.get();
  g.cfg = config;
  g.embed = std::move(embed);
  g.device = options.device;
  g.mem_tag = "GLM-DFLASH2-MEM";
  g.kv_cap = static_cast<int>(((int64_t{options.capacity} + config.block_size + kInjectChunk + 255) / 256) * 256);
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) { error = "cannot open " + path; return nullptr; }
  struct FdGuard { int fd; ~FdGuard() { close(fd); } } guard{fd};
  if (cudaSetDevice(options.device) != cudaSuccess || !(g.cuda = ggml_backend_cuda_init(options.device)) ||
      !(g.cpu = ggml_backend_cpu_init())) {
    error = "cannot initialise DFlash2 CUDA/CPU backends";
    return nullptr;
  }
  g.weight_ctx = g.make_context(512 * ggml_tensor_overhead());
  g.state_ctx = g.make_context(32 * ggml_tensor_overhead());
  if (!g.weight_ctx || !g.state_ctx) { error = "host budget refused DFlash2 tensor metadata"; return nullptr; }

  std::vector<std::pair<ggml_tensor *, const SafetensorsTensorInfo *>> uploads;
  const auto add = [&](const std::string &name, std::vector<int64_t> dims, ggml_type type) -> ggml_tensor * {
    const auto *info = find_tensor(model, name);
    if (!info || info->dtype != "BF16") { error = "missing or non-BF16 DFlash2 tensor " + name; return nullptr; }
    ggml_tensor *t = zeromoe::graph::new_tensor(g.weight_ctx, type, dims);
    if (!t) { error = "invalid DFlash2 tensor shape " + name; return nullptr; }
    int64_t elements = 1;
    for (int64_t d : info->shape) elements *= d;
    if (ggml_nelements(t) != elements) { error = "DFlash2 tensor element count mismatch: " + name; return nullptr; }
    ggml_set_name(t, name.c_str());
    uploads.emplace_back(t, info);
    return t;
  };
  const int64_t D = config.hidden, hd = config.head_dim, Hq = config.n_heads, Hk = config.n_kv_heads;
  const int64_t F = config.ffn, coeffs = 2LL * config.conv_kernel * (D / config.conv_group);
  const int64_t W = D * static_cast<int64_t>(config.target_layers.size());
  g.fc = add("fc.weight", {W, D}, GGML_TYPE_BF16);
  g.hidden_norm = add("hidden_norm.weight", {D}, GGML_TYPE_F32);
  g.out_norm = add("norm.weight", {D}, GGML_TYPE_F32);
  if (!g.fc || !g.hidden_norm || !g.out_norm) return nullptr;
  g.layers.resize(static_cast<size_t>(config.n_layers));
  for (int i = 0; i < config.n_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    Impl::Layer &l = g.layers[static_cast<size_t>(i)];
    l.in_norm = add(p + "input_layernorm.weight", {D}, GGML_TYPE_F32);
    l.post_norm = add(p + "post_attention_layernorm.weight", {D}, GGML_TYPE_F32);
    l.q = add(p + "self_attn.q_proj.weight", {D, Hq * hd}, GGML_TYPE_BF16);
    l.k = add(p + "self_attn.k_proj.weight", {D, Hk * hd}, GGML_TYPE_BF16);
    l.v = add(p + "self_attn.v_proj.weight", {D, Hk * hd}, GGML_TYPE_BF16);
    l.o = add(p + "self_attn.o_proj.weight", {Hq * hd, D}, GGML_TYPE_BF16);
    l.qn = add(p + "self_attn.q_norm.weight", {hd}, GGML_TYPE_F32);
    l.kn = add(p + "self_attn.k_norm.weight", {hd}, GGML_TYPE_F32);
    l.gate = add(p + "mlp.gate_proj.weight", {D, F}, GGML_TYPE_BF16);
    l.up = add(p + "mlp.up_proj.weight", {D, F}, GGML_TYPE_BF16);
    l.down = add(p + "mlp.down_proj.weight", {F, D}, GGML_TYPE_BF16);
    l.conv_a_base = add(p + "attention_conv.base_kernel", {D, config.conv_kernel, 2}, GGML_TYPE_F32);
    l.conv_a_proj = add(p + "attention_conv.kernel_projection.weight", {D, coeffs}, GGML_TYPE_BF16);
    l.conv_f_base = add(p + "mlp_conv.base_kernel", {D, config.conv_kernel, 2}, GGML_TYPE_F32);
    l.conv_f_proj = add(p + "mlp_conv.kernel_projection.weight", {D, coeffs}, GGML_TYPE_BF16);
    for (ggml_tensor *t : {l.in_norm, l.post_norm, l.q, l.k, l.v, l.o, l.qn, l.kn, l.gate, l.up,
                           l.down, l.conv_a_base, l.conv_a_proj, l.conv_f_base, l.conv_f_proj})
      if (!t) return nullptr;
  }
  // Target LM head: borrowed from the engine's resident copy, uploaded to the draft device.
  const auto head_it = g.engine->resident_layers.find("output.weight");
  if (head_it == g.engine->resident_layers.end() || !head_it->second.host_ptr ||
      head_it->second.meta.shape.size() != 2 || head_it->second.meta.shape[0] != static_cast<uint64_t>(D) ||
      head_it->second.meta.shape[1] != static_cast<uint64_t>(config.vocab)) {
    error = "DFlash2 needs the target's resident output.weight [D,V]";
    return nullptr;
  }
  const auto head_type = static_cast<ggml_type>(head_it->second.meta.type);
  g.head = zeromoe::graph::new_tensor(g.weight_ctx, head_type, {D, config.vocab});
  if (!g.head || ggml_nbytes(g.head) != head_it->second.meta.size_bytes) {
    error = "unsupported target LM-head type for the DFlash2 draft";
    return nullptr;
  }
  ggml_set_name(g.head, "output.weight");
  g.head_ptr = head_it->second.host_ptr;
  for (Impl::Layer &l : g.layers) {
    l.kc = ggml_new_tensor_2d(g.state_ctx, GGML_TYPE_F16, hd, static_cast<int64_t>(g.kv_cap) * Hk);
    l.vc = ggml_new_tensor_2d(g.state_ctx, GGML_TYPE_F16, hd, static_cast<int64_t>(g.kv_cap) * Hk);
  }

  const auto buft = ggml_backend_get_default_buffer_type(g.cuda);
  const size_t weight_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(g.weight_ctx, buft);
  const size_t state_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(g.state_ctx, buft);
  size_t free_bytes = 0, total_bytes = 0;
  if (!weight_bytes || !state_bytes || weight_bytes > options.device_budget ||
      state_bytes > options.device_budget - weight_bytes ||
      cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || weight_bytes > free_bytes ||
      state_bytes > free_bytes - weight_bytes) {
    error = "DFlash2 weights and K/V do not fit the admitted/free device memory";
    return nullptr;
  }
  g.dense.buffer = ggml_backend_alloc_ctx_tensors(g.weight_ctx, g.cuda);
  g.state.buffer = ggml_backend_alloc_ctx_tensors(g.state_ctx, g.cuda);
  if (!g.dense.buffer || !g.state.buffer) { error = "DFlash2 weight/K/V allocation failed"; return nullptr; }
  ggml_backend_buffer_set_usage(g.dense.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  zeromoe::live::claim(g.dense.buffer, g.device, zeromoe::live::Region::Draft, ggml_backend_buffer_get_size(g.dense.buffer));
  zeromoe::live::claim(g.state.buffer, g.device, zeromoe::live::Region::Draft, ggml_backend_buffer_get_size(g.state.buffer));
  if (!g.upload_all(fd, model, uploads, error)) return nullptr;
  ggml_backend_tensor_set(g.head, g.head_ptr, 0, ggml_nbytes(g.head));
  ggml_backend_buffer_clear(g.state.buffer, 0);

  // Host-side selector data.
  const auto *succ = find_tensor(model, "candidate_selector.successor_codebook");
  const auto *pred = find_tensor(model, "candidate_selector.predecessor_codebook");
  const auto *proj = find_tensor(model, "candidate_selector.hidden_projection.weight");
  if (succ->dtype != "BF16" || pred->dtype != "BF16" || proj->dtype != "BF16") {
    error = "DFlash2 selector tensors must be BF16";
    return nullptr;
  }
  g.succ_book.resize(succ->length / 2);
  g.pred_book.resize(pred->length / 2);
  std::vector<uint16_t> proj_raw(proj->length / 2);
  if (!read_range(fd, succ->offset, g.succ_book.data(), succ->length) ||
      !read_range(fd, pred->offset, g.pred_book.data(), pred->length) ||
      !read_range(fd, proj->offset, proj_raw.data(), proj->length)) {
    error = "short read of the DFlash2 selector tensors";
    return nullptr;
  }
  g.hidden_proj.resize(proj_raw.size());
  for (size_t i = 0; i < proj_raw.size(); ++i) g.hidden_proj[i] = bf16_to_f32(proj_raw[i]);

  if (!g.build_inject(g.inject1, 1, error) ||
      !g.build_inject(g.inject_chunk, kInjectChunk, error) || !g.build_block(g.block, error))
    return nullptr;
  g.emb_rows.assign(static_cast<size_t>(D) * config.block_size, 0.0f);
  g.hidden_out.assign(static_cast<size_t>(D) * config.block_size, 0.0f);
  self->memory_.weights = ggml_backend_buffer_get_size(g.dense.buffer);
  self->memory_.state = ggml_backend_buffer_get_size(g.state.buffer);
  for (Impl::Pass *p : {&g.inject1, &g.inject_chunk, &g.block}) {
    self->memory_.device_workspace += ggml_backend_sched_get_buffer_size(p->sched, g.cuda);
    self->memory_.host_workspace += ggml_backend_sched_get_buffer_size(p->sched, g.cpu);
  }
  self->memory_.setup_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  g.ready = true;
  return self;
}

bool Runtime::reset(std::string &) {
  if (impl_->state.buffer) ggml_backend_buffer_clear(impl_->state.buffer, 0);
  injected_ = 0;
  return true;
}

bool Runtime::inject(int first, int n, std::span<const float> features, std::string &error) {
  Impl &g = *impl_;
  const size_t width = static_cast<size_t>(config_.hidden) * config_.target_layers.size();
  if (first != injected_ || n <= 0 || features.size() != static_cast<size_t>(n) * width ||
      first + n + kInjectChunk > g.kv_cap - config_.block_size) {
    error = "DFlash2 inject position, size or capacity mismatch";
    return false;
  }
  if (!std::all_of(features.begin(), features.end(), [](float v) { return std::isfinite(v); })) {
    error = "non-finite DFlash2 target features";
    return false;
  }
  cudaSetDevice(g.device);
  int done = 0;
  while (done < n) {
    const int take = n - done == 1 ? 1 : std::min(n - done, kInjectChunk);
    Impl::Pass &pass = take == 1 ? g.inject1 : g.inject_chunk;
    if (!g.inject_pass(pass, first + done, take, features.data() + static_cast<size_t>(done) * width, error))
      return false;
    done += take;
  }
  injected_ = first + n;
  return true;
}

bool Runtime::propose(int anchor, int position, int k, std::vector<int> &tokens, std::string &error) {
  Impl &g = *impl_;
  const int B = config_.block_size;
  if (position != injected_ || k < 1 || k > B - 1 || position + B > g.kv_cap) {
    error = "DFlash2 propose position or length mismatch";
    return false;
  }
  cudaSetDevice(g.device);
  const size_t D = static_cast<size_t>(config_.hidden);
  if (!g.embed(anchor, g.emb_rows.data()) ||
      !g.embed(config_.mask_token_id, g.emb_rows.data() + D)) {
    error = "DFlash2 token embedding failed";
    return false;
  }
  for (int i = 2; i < B; ++i) std::memcpy(g.emb_rows.data() + i * D, g.emb_rows.data() + D, D * sizeof(float));
  Impl::Pass &p = g.block;
  std::memcpy(p.emb->data, g.emb_rows.data(), g.emb_rows.size() * sizeof(float));
  auto *pos = static_cast<int32_t *>(p.pos->data);
  auto *rows = static_cast<int32_t *>(p.rows->data);
  auto *mask = static_cast<ggml_fp16_t *>(p.mask->data);
  for (int t = 0; t < B; ++t) {
    pos[t] = position + t;
    for (int h = 0; h < config_.n_kv_heads; ++h) rows[t * config_.n_kv_heads + h] = h * g.kv_cap + position + t;
  }
  for (int t = 0; t < B; ++t)
    for (int i = 0; i < g.kv_cap; ++i)
      mask[static_cast<size_t>(t) * g.kv_cap + i] = ggml_fp32_to_fp16(i < position + B ? 0.0f : -INFINITY);
  if (!g.run(p, error)) return false;

  const int steps = B - 1, K = config_.selector_top_k, R = config_.selector_rank;
  std::vector<int32_t> cand(static_cast<size_t>(K) * steps);
  std::vector<float> unary(static_cast<size_t>(K) * steps);
  ggml_backend_tensor_get(p.cand, cand.data(), 0, cand.size() * sizeof(int32_t));
  ggml_backend_tensor_get(p.unary, unary.data(), 0, unary.size() * sizeof(float));
  ggml_backend_tensor_get(p.hidden, g.hidden_out.data(), 0, g.hidden_out.size() * sizeof(float));
  if (!std::all_of(unary.begin(), unary.end(), [](float v) { return std::isfinite(v); }) ||
      !std::all_of(g.hidden_out.begin(), g.hidden_out.end(), [](float v) { return std::isfinite(v); })) {
    error = "DFlash2 block pass produced non-finite output";
    return false;
  }
  for (int32_t id : cand)
    if (id < 0 || id >= config_.vocab) { error = "DFlash2 candidate id out of range"; return false; }

  // Selector: walk the adjacent-candidate score lattice (reference: llm_build_dflash2_selector).
  const auto book_row = [&](const std::vector<uint16_t> &book, int token, float *dst) {
    const uint16_t *src = book.data() + static_cast<size_t>(token) * R;
    for (int r = 0; r < R; ++r) dst[r] = bf16_to_f32(src[r]);
  };
  std::vector<float> hr(static_cast<size_t>(R)), pre(static_cast<size_t>(R)), succ_row(static_cast<size_t>(R));
  std::vector<std::vector<float>> pred_rows(static_cast<size_t>(K), std::vector<float>(static_cast<size_t>(R)));
  tokens.clear();
  int best_prev = 0;
  std::vector<float> anchor_row(static_cast<size_t>(R));
  book_row(g.pred_book, anchor, anchor_row.data());
  for (int s = 0; s < steps && static_cast<int>(tokens.size()) < k; ++s) {
    const float *h = g.hidden_out.data() + static_cast<size_t>(s + 1) * D;
    for (int r = 0; r < R; ++r) {
      const float *w = g.hidden_proj.data() + static_cast<size_t>(r) * D;
      float acc = 0.0f;
      for (size_t i = 0; i < D; ++i) acc += w[i] * h[i];
      hr[static_cast<size_t>(r)] = acc;
    }
    const int32_t *ids = cand.data() + static_cast<size_t>(s) * K;
    // Predecessor vector (already multiplied by the projected hidden) of the chosen previous candidate.
    if (s == 0) {
      for (int r = 0; r < R; ++r) pre[static_cast<size_t>(r)] = anchor_row[static_cast<size_t>(r)] * hr[static_cast<size_t>(r)];
    } else {
      const int32_t prev_id = cand[static_cast<size_t>(s - 1) * K + best_prev];
      book_row(g.pred_book, prev_id, pre.data());
      for (int r = 0; r < R; ++r) pre[static_cast<size_t>(r)] *= hr[static_cast<size_t>(r)];
    }
    int best = 0;
    float best_score = -INFINITY;
    for (int kk = 0; kk < K; ++kk) {
      book_row(g.succ_book, ids[kk], succ_row.data());
      float score = unary[static_cast<size_t>(s) * K + kk];
      for (int r = 0; r < R; ++r) score += succ_row[static_cast<size_t>(r)] * pre[static_cast<size_t>(r)];
      if (score > best_score) { best_score = score; best = kk; }
    }
    best_prev = best;
    tokens.push_back(ids[best]);
  }
  if (static_cast<int>(tokens.size()) != k) { error = "DFlash2 selector produced the wrong number of tokens"; return false; }
  return true;
}

bool Runtime::read_hidden(std::span<float> out) const {
  const auto &h = impl_->hidden_out;
  if (out.size() != h.size()) return false;
  std::copy(h.begin(), h.end(), out.begin());
  return true;
}

}  // namespace glm_dflash2

#endif  // ZEROMOE_USE_GGML_CUDA
