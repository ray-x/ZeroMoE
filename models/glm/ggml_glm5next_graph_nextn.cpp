// GLM-DSA NextN (MTP) draft block as a ggml graph on the node that owns the LM head.
//
// Reference: llama.cpp 8baabd53b src/models/glm-dsa.cpp graph_mtp, common/speculative.cpp draft-mtp. One row is
// (token x at position p, the trunk's final hidden state h of position p-1):
//   h' = rms_norm(h) * output_norm                      (the target's h_nextn: post output_norm)
//   x' = eh_proj(concat(rms_norm(embed(x)) * enorm, rms_norm(h') * hnorm))
//   one GLM-DSA decoder block (dense absorbed MLA with its own KV cache, sigmoid-routed MoE + shared expert)
//   logits = output.weight * (rms_norm(.) * shared_head_norm), draft = argmax of the last row.
// The attention and MoE use the same ggml op sequence as the trunk decode graph (build_glm_dsa_attn and build_ffn),
// with S rows written into the block's own F16 KV cache. Dense weights live on the CoreEngine GPU (bound to the dense
// owner when it holds them, else in this block's buffer); the 256 routed experts (~3.3 GiB) stay in host memory and
// run on the CPU backend (8 per row).

#include "ggml_glm5next_graph_impl.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)

#include "ggml-cpu.h"

#include <chrono>
#include <map>
#include <unistd.h>

using namespace glm5next_graph;

namespace {

struct NextnBlock {
  bool tried = false, ok = false;
  int layer = -1, device = -1, kv_cap = 0;
  int D = 0, H = 0, nope = 0, rope = 0, kv_lora = 0, v_head = 0;
  float rope_base = 10000.0f;
  ggml_backend_t cuda = nullptr, cpu = nullptr;
  ggml_context *wctx = nullptr;
  ggml_backend_buffer_t dev_buf = nullptr, host_buf = nullptr;
  size_t host_reserved = 0;
  std::map<std::string, ggml_tensor *> w;
  ggml_tensor *kv = nullptr;
  const GGUFTensor *embd = nullptr;
  // Graph for the current row count.
  int S = 0;
  ggml_context *gctx = nullptr;
  ggml_cgraph *graph = nullptr;
  ggml_backend_sched_t sched = nullptr;
  ggml_tensor *in_emb = nullptr, *in_h = nullptr, *in_pos = nullptr, *in_mask = nullptr, *out = nullptr;
  std::vector<uint8_t> row_buf;
  std::vector<ggml_fp16_t> mask;
};
NextnBlock g_nextn;

constexpr double kMiB = 1024.0 * 1024.0;

bool read_file(const StreamingEngine &e, const GGUFTensor &m, void *dst, size_t bytes, size_t at = 0,
               bool drop_cache = true) {
  const int fd = e.model_file.fd_for_tensor(m);
  size_t done = 0;
  while (done < bytes) {
    const size_t n = std::min<size_t>(bytes - done, 64u << 20);
    const ssize_t r = ::pread(fd, static_cast<char *>(dst) + done, n, (off_t)(m.offset + at + done));
    if (r <= 0)
      return false;
    done += (size_t)r;
  }
  if (drop_cache)
    ::posix_fadvise(fd, (off_t)(m.offset + at), (off_t)bytes, POSIX_FADV_DONTNEED);
  return true;
}

ggml_tensor *meta_tensor(ggml_context *ctx, const GGUFTensor &m, const std::string &name) {
  int64_t ne[4] = {1, 1, 1, 1};
  for (size_t i = 0; i < m.shape.size() && i < 4; ++i)
    ne[i] = (int64_t)m.shape[i];
  ggml_tensor *t = ggml_new_tensor(ctx, (ggml_type)m.type, (int)m.shape.size(), ne);
  if (t)
    ggml_set_name(t, name.c_str());
  return t;
}

void free_graph(NextnBlock &n, bool sched_too) {
  if (sched_too && n.sched) {
    ggml_backend_sched_free(n.sched);
    n.sched = nullptr;
  }
  if (n.gctx)
    ggml_free(n.gctx);
  n.gctx = nullptr;
  n.graph = nullptr;
  n.S = 0;
}

bool init_block(StreamingEngine &engine, NextnBlock &n) {
  FullGraph *g = g_graph.get();
  const auto &c = engine.model_file.architecture_config;
  if (!g || !g->dense_owner || g->qk_nope <= 0 || g->kv_lora <= 0) {
    LOG_WARN("[GLM-NEXTN] no GLM-DSA graph to bind the NextN block to\n");
    return false;
  }
  n.layer = c.n_layers;
  n.device = g->device;
  n.D = c.hidden;
  n.H = g->H;
  n.nope = g->qk_nope;
  n.rope = g->qk_rope;
  n.kv_lora = g->kv_lora;
  n.v_head = g->v_head;
  n.rope_base = g->rope_base;
  n.kv_cap = (engine.max_t + 255) / 256 * 256;
  n.cuda = static_cast<ggml_backend_t>(ggml_shared_backend(n.device));
  n.cpu = ggml_backend_cpu_init();
  if (!n.cuda || !n.cpu)
    return false;
  ggml_backend_cpu_set_n_threads(n.cpu, std::max(1, engine.omp_max_threads));
  ggml_init_params ip = {};
  ip.mem_size = ggml_tensor_overhead() * 64;
  ip.no_alloc = true;
  n.wctx = ggml_init(ip);
  if (!n.wctx)
    return false;
  const std::string p = "blk." + std::to_string(n.layer) + ".";
  n.embd = model_tensor(engine, p + "nextn.embed_tokens.weight");
  if (!n.embd)
    n.embd = model_tensor(engine, "token_embd.weight");
  if (!n.embd) {
    LOG_WARN("[GLM-NEXTN] the model files have no token_embd.weight (point model_path at the full model)\n");
    return false;
  }

  // Dense weights: the trunk graph's owner holds output.weight and (when resident) the block's own MLA/router/shared
  // tensors; everything else is uploaded into this block's buffer below.
  const char *dense[] = {"attn_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight",
                         "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight", "attn_k_b.weight", "attn_v_b.weight",
                         "attn_output.weight", "ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias",
                         "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                         "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
                         "nextn.shared_head_norm.weight"};
  std::vector<std::pair<std::string, const GGUFTensor *>> own;
  for (const char *stem : dense) {
    const std::string name = p + stem;
    const GGUFTensor *m = model_tensor(engine, name);
    if (!m) {
      if (std::strcmp(stem, "nextn.shared_head_norm.weight") == 0)
        continue;  // falls back to output_norm (llama.cpp)
      LOG_WARN("[GLM-NEXTN] missing tensor %s\n", name.c_str());
      return false;
    }
    ggml_tensor *t = nullptr;
    if (g->dense_owner->addrs.count(name) || (resident(engine, name) && graph_dense_weight_name(name)))
      t = resident_tensor(*g, n.wctx, name);
    // Only the dense owner's arena outlives the graph that bound it; a tensor resident_tensor placed in graph-owned
    // host memory (e.g. attn_k_b / attn_v_b when the arena is full) would dangle once the prefill graph is replaced.
    if (t && t->buffer != g->dense_owner->arena.buffer)
      t = nullptr;
    if (t)
      n.w[stem] = t;
    else
      own.push_back({stem, m});
  }
  for (const char *name : {"output.weight", "output_norm.weight"}) {
    ggml_tensor *t = resident_tensor(*g, n.wctx, name);
    if (t && t->buffer != g->dense_owner->arena.buffer)
      t = nullptr;
    if (!t) {
      LOG_WARN("[GLM-NEXTN] %s is not resident on this node\n", name);
      return false;
    }
    n.w[name] = t;
  }

  // Own device buffer: the remaining dense tensors and the KV cache [kv_lora + rope, kv_cap] F16.
  ggml_tensor *kv = ggml_new_tensor_2d(n.wctx, GGML_TYPE_F16, n.kv_lora + n.rope, n.kv_cap);
  ggml_set_name(kv, "glm_nextn_kv");
  std::vector<ggml_tensor *> own_t;
  for (auto &[stem, m] : own)
    own_t.push_back(meta_tensor(n.wctx, *m, p + stem));
  const ggml_backend_buffer_type_t dev_buft = ggml_backend_get_default_buffer_type(n.cuda);
  size_t dev_bytes = ggml_backend_buft_get_alloc_size(dev_buft, kv) + 4096;
  for (ggml_tensor *t : own_t)
    dev_bytes += ggml_backend_buft_get_alloc_size(dev_buft, t) + 4096;
  n.dev_buf = ggml_backend_buft_alloc_buffer(dev_buft, dev_bytes);
  if (!n.dev_buf) {
    LOG_WARN("[GLM-NEXTN] device buffer of %.1f MiB refused\n", dev_bytes / kMiB);
    return false;
  }
  zeromoe::live::claim(n.dev_buf, n.device, zeromoe::live::Region::Draft, dev_bytes);
  ggml_backend_buffer_set_usage(n.dev_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  ggml_tallocr dev_alloc = ggml_tallocr_new(n.dev_buf);
  if (ggml_tallocr_alloc(&dev_alloc, kv) != GGML_STATUS_SUCCESS)
    return false;
  ggml_backend_buffer_clear(n.dev_buf, 0);
  n.kv = kv;
  std::vector<uint8_t> staging;
  for (size_t i = 0; i < own.size(); ++i) {
    ggml_tensor *t = own_t[i];
    const GGUFTensor &m = *own[i].second;
    if (!t || ggml_tallocr_alloc(&dev_alloc, t) != GGML_STATUS_SUCCESS)
      return false;
    staging.resize((size_t)m.size_bytes);
    if (!read_file(engine, m, staging.data(), staging.size()))
      return false;
    ggml_backend_tensor_set(t, staging.data(), 0, ggml_nbytes(t));
    n.w[own[i].first] = t;
  }

  // Routed experts in host memory (CPU backend).
  std::vector<std::pair<const char *, const GGUFTensor *>> ex;
  size_t host_bytes = 0;
  const ggml_backend_buffer_type_t host_buft = ggml_backend_get_default_buffer_type(n.cpu);
  for (const char *stem : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
    const GGUFTensor *m = model_tensor(engine, p + stem);
    if (!m) {
      LOG_WARN("[GLM-NEXTN] missing tensor %s%s\n", p.c_str(), stem);
      return false;
    }
    ex.push_back({stem, m});
    host_bytes += (size_t)m->size_bytes + 4096;
  }
  if (!MemoryGuard::try_reserve_host_bytes(host_bytes)) {
    LOG_WARN("[GLM-NEXTN] host budget refused %.2f GiB for the NextN experts\n", host_bytes / kMiB / 1024.0);
    return false;
  }
  n.host_reserved = host_bytes;
  n.host_buf = ggml_backend_buft_alloc_buffer(host_buft, host_bytes);
  if (!n.host_buf)
    return false;
  ggml_backend_buffer_set_usage(n.host_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  ggml_tallocr host_alloc = ggml_tallocr_new(n.host_buf);
  const auto t0 = std::chrono::steady_clock::now();
  for (auto &[stem, m] : ex) {
    ggml_tensor *t = meta_tensor(n.wctx, *m, p + stem);
    if (!t || ggml_tallocr_alloc(&host_alloc, t) != GGML_STATUS_SUCCESS ||
        !read_file(engine, *m, t->data, ggml_nbytes(t)))
      return false;
    n.w[stem] = t;
  }
  LOG_INFO("[GLM-NEXTN] block %d ready: %zu dense tensors on device %d (%zu own, %.1f MiB incl. KV %d rows), "
           "routed experts %.2f GiB in host memory (read in %.1f s), embedding %s\n",
           n.layer, n.w.size() - 3, n.device, own.size(), dev_bytes / kMiB, n.kv_cap, host_bytes / kMiB / 1024.0,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), n.embd->name.c_str());
  return true;
}

ggml_tensor *norm(ggml_context *ctx, ggml_tensor *x, ggml_tensor *w, float eps) {
  return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

// Built for every call: running the same cgraph a second time through the scheduler faulted on the GPU (CUDA
// illegal address at the first kernel of the second 1-row run); a fresh graph costs well under a millisecond.
bool build_block_graph(StreamingEngine &engine, NextnBlock &n, int S) {
  free_graph(n, false);
  const auto &c = engine.model_file.architecture_config;
  const float eps = c.eps;
  ggml_init_params ip = {};
  ip.mem_size = ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(1024, false);
  ip.no_alloc = true;
  n.gctx = ggml_init(ip);
  if (!n.gctx)
    return false;
  ggml_context *ctx = n.gctx;
  n.graph = ggml_new_graph_custom(ctx, 1024, false);
  auto W = [&](const char *k) { return n.w.at(k); };
  const int D = n.D, H = n.H, nope = n.nope, rope = n.rope, qh = nope + rope, row = n.kv_lora + rope;

  n.in_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, S);
  n.in_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, S);
  n.in_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
  n.in_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n.kv_cap, S);
  for (ggml_tensor *t : {n.in_emb, n.in_h, n.in_pos, n.in_mask})
    ggml_set_input(t);

  // h_nextn = output_norm(h), then the NextN input projection.
  ggml_tensor *h_post = norm(ctx, n.in_h, W("output_norm.weight"), eps);
  ggml_tensor *h_norm = norm(ctx, h_post, W("nextn.hnorm.weight"), eps);
  ggml_tensor *e_norm = norm(ctx, n.in_emb, W("nextn.enorm.weight"), eps);
  ggml_tensor *x = ggml_mul_mat(ctx, W("nextn.eh_proj.weight"), ggml_concat(ctx, e_norm, h_norm, 0));
  ggml_tensor *cur = norm(ctx, x, W("attn_norm.weight"), eps);

  // Dense absorbed MLA: build_glm_dsa_attn's op sequence, S rows into the block's own cache.
  ggml_tensor *qr = norm(ctx, ggml_mul_mat(ctx, W("attn_q_a.weight"), cur), W("attn_q_a_norm.weight"), eps);
  ggml_tensor *q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, W("attn_q_b.weight"), qr), qh, H, S);
  ggml_tensor *q_nope = ggml_cont(ctx, ggml_view_3d(ctx, q, nope, H, S, q->nb[1], q->nb[2], 0));
  ggml_tensor *q_rope =
      ggml_cont(ctx, ggml_view_3d(ctx, q, rope, H, S, q->nb[1], q->nb[2], (size_t)nope * sizeof(float)));
  q_rope = ggml_rope_ext(ctx, q_rope, n.in_pos, nullptr, rope, GGML_ROPE_TYPE_NORMAL, 0, n.rope_base, 1.0f, 0.0f, 1.0f,
                         32.0f, 1.0f);
  q_nope = ggml_permute(ctx, q_nope, 0, 2, 1, 3);
  q_nope = ggml_mul_mat(ctx, W("attn_k_b.weight"), q_nope);
  q_nope = ggml_cont(ctx, ggml_permute(ctx, q_nope, 0, 2, 1, 3));
  q = ggml_concat(ctx, q_nope, q_rope, 0);
  ggml_tensor *kvp = ggml_mul_mat(ctx, W("attn_kv_a_mqa.weight"), cur);
  ggml_tensor *lat = ggml_cont(ctx, ggml_view_2d(ctx, kvp, n.kv_lora, S, kvp->nb[1], 0));
  lat = norm(ctx, lat, W("attn_kv_a_norm.weight"), eps);
  ggml_tensor *kr =
      ggml_cont(ctx, ggml_view_2d(ctx, kvp, rope, S, kvp->nb[1], (size_t)n.kv_lora * sizeof(float)));
  kr = ggml_reshape_3d(ctx, kr, rope, 1, S);
  kr = ggml_rope_ext(ctx, kr, n.in_pos, nullptr, rope, GGML_ROPE_TYPE_NORMAL, 0, n.rope_base, 1.0f, 0.0f, 1.0f, 32.0f,
                     1.0f);
  ggml_tensor *kcur = ggml_concat(ctx, lat, ggml_reshape_2d(ctx, kr, rope, S), 0);
  ggml_tensor *updated = ggml_set_rows(ctx, n.kv, kcur, n.in_pos);
  ggml_tensor *k = ggml_reshape_3d(ctx, updated, row, n.kv_cap, 1);
  ggml_tensor *v = ggml_view_3d(ctx, k, n.kv_lora, k->ne[1], 1, k->nb[1], k->nb[2], 0);
  q = ggml_permute(ctx, q, 0, 2, 1, 3);
  ggml_tensor *attn = ggml_flash_attn_ext(ctx, q, k, v, n.in_mask, 1.0f / std::sqrt((float)qh), 0.0f, 0.0f);
  ggml_tensor *value = ggml_permute(ctx, attn, 0, 2, 1, 3);
  value = ggml_mul_mat(ctx, W("attn_v_b.weight"), value);
  value = ggml_cont(ctx, ggml_permute(ctx, value, 0, 2, 1, 3));
  value = ggml_reshape_2d(ctx, value, n.v_head * H, S);
  ggml_tensor *ffn_inp = ggml_add(ctx, ggml_mul_mat(ctx, W("attn_output.weight"), value), x);

  // MoE (the trunk's router and expert sequence) + shared expert.
  cur = norm(ctx, ffn_inp, W("ffn_norm.weight"), eps);
  const moe_routed::RouterSpec rspec = family_router_spec(engine.family_ops.family, c, S);
  ggml_tensor *probs = moe_routed::gate_probs(ctx, rspec, W("ffn_gate_inp.weight"), cur);
  ggml_tensor *ids = moe_routed::select_ids(ctx, rspec, probs, W("exp_probs_b.bias"));
  ggml_tensor *weights = moe_routed::route_weights(ctx, rspec, probs, ids);
  float clamp = 0.0f;
  if (n.layer < (int)c.swiglu_clamp_exp.size())
    clamp = c.swiglu_clamp_exp[(size_t)n.layer];
  moe_routed::ExpertWeights ew;
  ew.gate = W("ffn_gate_exps.weight");
  ew.up = W("ffn_up_exps.weight");
  ew.down = W("ffn_down_exps.weight");
  const moe_routed::FfnNodes ffn =
      moe_routed::expert_ffn(ctx, ew, ggml_reshape_3d(ctx, cur, D, 1, S), ids, clamp, swiglu_clamp_fused());
  ggml_tensor *moe = moe_routed::sum_topk(ctx, ggml_mul(ctx, ffn.down, weights), D, S, c.topk);
  ggml_tensor *a = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, W("ffn_gate_shexp.weight"), cur),
                                     ggml_mul_mat(ctx, W("ffn_up_shexp.weight"), cur));
  ggml_tensor *shared = ggml_mul_mat(ctx, W("ffn_down_shexp.weight"), a);
  ggml_tensor *out = ggml_add(ctx, ggml_add(ctx, moe, shared), ffn_inp);

  // Shared head on the last row only.
  ggml_tensor *last = ggml_view_2d(ctx, out, D, 1, out->nb[1], (size_t)(S - 1) * out->nb[1]);
  ggml_tensor *head_norm = n.w.count("nextn.shared_head_norm.weight") ? W("nextn.shared_head_norm.weight")
                                                                     : W("output_norm.weight");
  ggml_tensor *logits = ggml_mul_mat(ctx, W("output.weight"), norm(ctx, ggml_cont(ctx, last), head_norm, eps));
  n.out = ggml_argmax(ctx, logits);
  ggml_set_output(n.out);
  ggml_build_forward_expand(n.graph, updated);
  ggml_build_forward_expand(n.graph, n.out);

  if (!n.sched) {
    ggml_backend_t backends[2] = {n.cuda, n.cpu};
    // No op offload: the routed experts stay on the CPU instead of being copied to the GPU for larger row counts.
    n.sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, false);
    if (!n.sched)
      return false;
  }
  n.S = S;
  n.mask.assign((size_t)n.kv_cap * S, ggml_fp32_to_fp16(-INFINITY));
  return true;
}

} // namespace

bool glm5next_nextn_run(StreamingEngine &engine, const int32_t *tokens, const float *h_prenorm, int rows, int pos0,
                        int32_t *draft, double *ms) {
  NextnBlock &n = g_nextn;
  if (!n.tried) {
    n.tried = true;
    n.ok = init_block(engine, n);
    if (!n.ok)
      LOG_WARN("[GLM-NEXTN] NextN block unavailable; no drafts\n");
  }
  if (!n.ok || rows <= 0 || pos0 < 0 || pos0 + rows > n.kv_cap)
    return false;
  const auto t0 = std::chrono::steady_clock::now();
  if (!build_block_graph(engine, n, rows)) {
    LOG_WARN("[GLM-NEXTN] graph build failed for %d rows\n", rows);
    n.ok = false;
    return false;
  }
  ggml_backend_sched_reset(n.sched);
  if (!ggml_backend_sched_alloc_graph(n.sched, n.graph)) {
    LOG_WARN("[GLM-NEXTN] graph allocation failed for %d rows\n", rows);
    return false;
  }
  const int D = n.D;
  const ggml_type et = (ggml_type)n.embd->type;
  const size_t rb = ggml_row_size(et, D);
  const auto *traits = ggml_get_type_traits(et);
  std::vector<float> emb((size_t)rows * D);
  n.row_buf.resize(rb);
  for (int r = 0; r < rows; ++r) {
    if (tokens[r] < 0 || (uint64_t)tokens[r] >= n.embd->shape[1] ||
        !read_file(engine, *n.embd, n.row_buf.data(), rb, (size_t)tokens[r] * rb, false))
      return false;
    if (et == GGML_TYPE_F32)
      std::memcpy(emb.data() + (size_t)r * D, n.row_buf.data(), rb);
    else
      traits->to_float(n.row_buf.data(), emb.data() + (size_t)r * D, D);
  }
  std::vector<int32_t> pos((size_t)rows);
  for (int r = 0; r < rows; ++r) {
    pos[(size_t)r] = pos0 + r;
    for (int k = 0; k < n.kv_cap; ++k)
      n.mask[(size_t)r * n.kv_cap + k] = ggml_fp32_to_fp16(k <= pos0 + r ? 0.0f : -INFINITY);
  }
  ggml_backend_tensor_set(n.in_emb, emb.data(), 0, emb.size() * sizeof(float));
  ggml_backend_tensor_set(n.in_h, h_prenorm, 0, (size_t)rows * D * sizeof(float));
  ggml_backend_tensor_set(n.in_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
  ggml_backend_tensor_set(n.in_mask, n.mask.data(), 0, n.mask.size() * sizeof(ggml_fp16_t));
  if (ggml_backend_sched_graph_compute(n.sched, n.graph) != GGML_STATUS_SUCCESS)
    return false;
  ggml_backend_tensor_get(n.out, draft, 0, sizeof(int32_t));
  if (ms)
    *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

void glm5next_nextn_release() {
  NextnBlock &n = g_nextn;
  free_graph(n, true);
  zeromoe::live::release(n.dev_buf);
  if (n.dev_buf)
    ggml_backend_buffer_free(n.dev_buf);
  if (n.host_buf)
    ggml_backend_buffer_free(n.host_buf);
  if (n.host_reserved)
    MemoryGuard::release_host_bytes(n.host_reserved);
  if (n.wctx)
    ggml_free(n.wctx);
  if (n.cpu)
    ggml_backend_free(n.cpu);
  n = NextnBlock{};
}

#else

bool glm5next_nextn_run(StreamingEngine &, const int32_t *, const float *, int, int, int32_t *, double *) {
  return false;
}
void glm5next_nextn_release() {}

#endif
