#include "glm5next_mtp_graph.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "dense_dispatch.hpp"
#include "full_graph_model.hpp"
#include "logger.hpp"
#include "model_family.hpp"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "moe_routed_ggml.hpp"

#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>

namespace glm5next_mtp {
namespace {
using namespace zeromoe::graph;

struct Config {
  int D = 0, H = 0, nope = 0, kv_lora = 0, v_head = 0, q_rank = 0;
  int layer = 0, experts = 0, topk = 0, inter = 0, shared_inter = 0, vocab = 0;
  float eps = 0.0f, clamp_exp = 0.0f, clamp_shared = 0.0f;
  moe_routed::RouterSpec router;
};

bool is_glm_next(const GGUFFile &file) {
  const ModelFamily family = detect_model_family(file);
  return family == ModelFamily::GLM5NEXT;
}

bool read_config(const StreamingEngine &e, int capacity, Config &c,
                 std::string &error) {
  const auto &base = e.model_file;
  const auto &mtp = e.mtp_model_file;
  const auto &a = base.architecture_config;
  if (!e.has_mtp_model || !is_glm_next(base) || !is_glm_next(mtp)) {
    error = "GLM draft graph requires a GLM5NEXT trunk and a separate GLM5NEXT MTP GGUF";
    return false;
  }
  c.layer = base.get_config_int("block_count", 0);
  if (c.layer <= 0 || c.layer == INT_MAX ||
      base.get_config_int("nextn_predict_layers", 0) != 0 ||
      mtp.get_config_int("nextn_predict_layers", 0) != 1 ||
      mtp.get_config_int("block_count", 0) != c.layer + 1 || a.n_layers != c.layer) {
    error = "GLM draft graph requires exactly one NextN block after the trunk's layers";
    return false;
  }
  const auto same = [&](const char *key) {
    return base.get_config_int(key, -1) == mtp.get_config_int(key, -2);
  };
  for (const char *key : {"embedding_length", "attention.head_count",
                          "attention.kv_lora_rank", "attention.q_lora_rank",
                          "attention.key_length", "attention.value_length",
                          "attention.key_length_mla", "attention.value_length_mla",
                          "rope.dimension_count", "expert_count",
                          "expert_used_count", "expert_feed_forward_length",
                          "expert_shared_count", "expert_group_count",
                          "expert_group_used_count", "expert_gating_func",
                          "vocab_size"}) {
    if (!same(key)) {
      error = std::string("MTP/trunk metadata mismatch: ") + key;
      return false;
    }
  }
  const float eps = base.get_config_float("attention.layer_norm_rms_epsilon", a.eps);
  if (mtp.get_config_float("attention.layer_norm_rms_epsilon", eps) != eps) {
    error = "MTP/trunk RMS epsilon mismatch";
    return false;
  }
  c.D = a.hidden;
  c.H = a.n_heads;
  c.nope = a.qk_nope;
  c.kv_lora = a.kv_lora;
  c.v_head = a.v_head;
  c.experts = a.n_experts;
  c.topk = a.topk;
  c.inter = a.moe_inter;
  c.eps = a.eps;
  if (a.qk_rope != 0) {
    error = "GLM draft graph supports the nope-only absorbed MLA of GLM-5.3-Flash";
    return false;
  }
  if (a.n_expert_shared != 1 || a.moe_inter <= 0 || a.expert_group_count < 0) {
    error = "GLM draft graph supports exactly one shared expert";
    return false;
  }
  c.shared_inter = a.moe_inter * a.n_expert_shared;
  c.clamp_exp = c.layer < static_cast<int>(a.swiglu_clamp_exp.size())
                    ? a.swiglu_clamp_exp[size_t(c.layer)] : 0.0f;
  c.clamp_shared = c.layer < static_cast<int>(a.swiglu_clamp_shexp.size())
                       ? a.swiglu_clamp_shexp[size_t(c.layer)] : 0.0f;
  const auto *head = resident(e, "output.weight");
  if (!head || head->meta.shape.size() != 2 ||
      head->meta.shape[0] != static_cast<uint64_t>(c.D) ||
      head->meta.shape[1] > INT_MAX) {
    error = "GLM draft graph requires resident trunk output.weight [D,V]";
    return false;
  }
  c.vocab = static_cast<int>(head->meta.shape[1]);
  if (c.D <= 0 || c.H <= 0 || c.nope <= 0 || c.kv_lora <= 0 || c.v_head <= 0 ||
      c.experts <= 0 || c.topk <= 0 || c.topk > c.experts || c.vocab <= 0 ||
      !std::isfinite(c.eps) || c.eps <= 0 || capacity <= 0 ||
      ((int64_t{capacity} + 255) / 256) * 256 > INT_MAX) {
    error = "invalid GLM draft dimensions, epsilon or context capacity";
    return false;
  }
  c.router = family_router_spec(ModelFamily::GLM5NEXT, a, 1);
  if (c.router.n_experts != c.experts || c.router.topk != c.topk) {
    error = "GLM draft router metadata is inconsistent";
    return false;
  }
  // Variants that would silently change the block's maths must be refused.
  const std::string prefix = "blk." + std::to_string(c.layer) + ".";
  for (const char *unsupported :
       {"nextn.embed_tokens.weight", "nextn.shared_head_head.weight",
        "ffn_gate_inp_shexp.weight"}) {
    if (mtp.tensors.contains(prefix + unsupported)) {
      error = std::string("unsupported GLM MTP checkpoint variant: ") + unsupported;
      return false;
    }
  }
  return true;
}

std::shared_ptr<MtpGraphState> build(std::shared_ptr<StreamingEngine> owner,
                                     const Options &opts, const Config &c,
                                     std::string &error) {
  const auto build_started = std::chrono::steady_clock::now();
  auto g = std::make_shared<MtpGraphState>();
  g->owner = std::move(owner);
  g->engine = g->owner.get();
  g->device = opts.device;
  g->D = c.D;
  g->H = c.H;
  g->S = 1;
  g->kv_capacity = static_cast<int>(((int64_t{opts.capacity} + 255) / 256) * 256);
  g->decode_mode = true;
  g->mem_tag = "GLM-MTP-GRAPH-MEM";
  if (cudaSetDevice(opts.device) != cudaSuccess ||
      !(g->cuda = ggml_backend_cuda_init(opts.device)) ||
      !(g->cpu = ggml_backend_cpu_init())) {
    error = "cannot initialize GLM draft CUDA/CPU backends";
    return nullptr;
  }
  constexpr size_t graph_size = 2048;
  g->ctx = g->make_context(graph_size * ggml_tensor_overhead() +
                           ggml_graph_overhead_custom(graph_size, false));
  g->weight_ctx = g->make_context(64 * ggml_tensor_overhead());
  g->state_ctx = g->make_context(4 * ggml_tensor_overhead());
  if (!g->ctx || !g->weight_ctx || !g->state_ctx) {
    error = "host budget refused GLM draft tensor metadata";
    return nullptr;
  }
  std::map<std::string, ggml_tensor *> weights;
  std::vector<std::pair<ggml_tensor *, const QuantizedTensor *>> uploads;
  const std::string prefix = "blk." + std::to_string(c.layer) + ".";
  const auto add = [&](const std::string &suffix, std::vector<int64_t> dims,
                       bool norm = false, bool head = false) -> bool {
    const std::string name = head ? suffix : prefix + suffix;
    const auto *source = resident(*g->engine, name);
    const auto &file = head ? g->engine->model_file : g->engine->mtp_model_file;
    const auto meta = file.tensors.find(name);
    if (!source || meta == file.tensors.end() ||
        source->meta.type != meta->second.type ||
        source->meta.shape != meta->second.shape ||
        source->meta.size_bytes != meta->second.size_bytes) {
      error = "missing or mismatched resident GLM draft tensor: " + name;
      return false;
    }
    const auto &shape = source->meta.shape;
    bool same = shape.size() == dims.size();
    for (size_t i = 0; same && i < dims.size(); ++i)
      same = shape[i] == static_cast<uint64_t>(dims[i]);
    const auto type = static_cast<ggml_type>(source->meta.type);
    switch (type) {
    case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
    case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0: case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: break;
    default:
      error = "unsupported GLM draft weight type: " + name;
      return false;
    }
    if (!same || dims[0] % ggml_blck_size(type) || (norm && type != GGML_TYPE_F32)) {
      error = "invalid GLM draft tensor geometry or non-F32 gain: " + name;
      return false;
    }
    auto *t = new_tensor(g->weight_ctx, type, dims);
    if (!t || ggml_nbytes(t) != source->meta.size_bytes) {
      error = "invalid GLM draft tensor byte geometry: " + name;
      return false;
    }
    ggml_set_name(t, name.c_str());
    weights[suffix] = t;
    const bool routed = suffix == "ffn_gate_exps.weight" || suffix == "ffn_up_exps.weight" ||
                        suffix == "ffn_down_exps.weight";
    if (opts.cpu_experts && routed) {
      // Aliases the engine's resident host copy (no extra host memory, nothing in VRAM) when it is aligned for ggml's CPU
      // buffers, which assert on a misaligned pointer; otherwise the tensor gets its own CPU copy.
      void *host = const_cast<void *>(static_cast<const void *>(source->host_ptr));
      const bool aligned = reinterpret_cast<uintptr_t>(host) % 64 == 0;
      ggml_backend_buffer_t buffer =
          aligned ? ggml_backend_cpu_buffer_from_ptr(host, ggml_nbytes(t)) : ggml_backend_alloc_buffer(g->cpu, ggml_nbytes(t));
      if (!buffer ||
          ggml_backend_tensor_alloc(buffer, t, aligned ? host : ggml_backend_buffer_get_base(buffer)) != GGML_STATUS_SUCCESS) {
        error = "cannot place the GLM draft expert tensor on the CPU: " + name;
        return false;
      }
      if (!aligned) ggml_backend_tensor_set(t, host, 0, ggml_nbytes(t));
      g->host_buffers.push_back(buffer);
      return true;
    }
    uploads.emplace_back(t, source);
    return true;
  };
  const int64_t D = c.D, H = c.H, K = c.kv_lora, N = c.nope, E = c.experts;
  const auto q_a = g->engine->mtp_model_file.tensors.find(prefix + "attn_q_a.weight");
  if (q_a == g->engine->mtp_model_file.tensors.end() ||
      q_a->second.shape.size() != 2 || q_a->second.shape[1] == 0 ||
      q_a->second.shape[1] > INT_MAX) {
    error = "invalid GLM draft attn_q_a shape";
    return nullptr;
  }
  const int64_t R = static_cast<int64_t>(q_a->second.shape[1]);
  if (!add("nextn.eh_proj.weight", {2 * D, D}) ||
      !add("nextn.enorm.weight", {D}, true) ||
      !add("nextn.hnorm.weight", {D}, true) ||
      !add("nextn.shared_head_norm.weight", {D}, true) ||
      !add("attn_norm.weight", {D}, true) ||
      !add("attn_q_a.weight", {D, R}) ||
      !add("attn_q_a_norm.weight", {R}, true) ||
      !add("attn_q_b.weight", {R, H * N}) ||
      !add("attn_kv_a_mqa.weight", {D, K}) ||
      !add("attn_kv_a_norm.weight", {K}, true) ||
      !add("attn_k_b.weight", {N, K, H}) ||
      !add("attn_v_b.weight", {K, static_cast<int64_t>(c.v_head), H}) ||
      !add("attn_output.weight", {H * c.v_head, D}) ||
      !add("ffn_norm.weight", {D}, true) ||
      !add("ffn_gate_inp.weight", {D, E}) ||
      !add("exp_probs_b.bias", {E}, true) ||
      !add("ffn_gate_exps.weight", {D, c.inter, E}) ||
      !add("ffn_up_exps.weight", {D, c.inter, E}) ||
      !add("ffn_down_exps.weight", {c.inter, D, E}) ||
      !add("ffn_gate_shexp.weight", {D, c.shared_inter}) ||
      !add("ffn_up_shexp.weight", {D, c.shared_inter}) ||
      !add("ffn_down_shexp.weight", {c.shared_inter, D}) ||
      !add("output.weight", {D, c.vocab}, false, true))
    return nullptr;

  auto *cache = ggml_new_tensor_2d(g->state_ctx, GGML_TYPE_F16, K, g->kv_capacity);
  const auto buft = ggml_backend_get_default_buffer_type(g->cuda);
  const size_t weight_size =
      ggml_backend_alloc_ctx_tensors_from_buft_size(g->weight_ctx, buft);
  const size_t state_size =
      ggml_backend_alloc_ctx_tensors_from_buft_size(g->state_ctx, buft);
  size_t free_bytes = 0, total_bytes = 0;
  if (!weight_size || !state_size || weight_size > opts.device_budget ||
      state_size > opts.device_budget - weight_size ||
      cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
      weight_size > free_bytes || state_size > free_bytes - weight_size) {
    error = "GLM draft weights and KV do not fit admitted/free device memory";
    return nullptr;
  }
  g->dense.buffer = ggml_backend_alloc_ctx_tensors(g->weight_ctx, g->cuda);
  g->state.buffer = ggml_backend_alloc_ctx_tensors(g->state_ctx, g->cuda);
  if (!g->dense.buffer || !g->state.buffer) {
    error = "GLM draft weight/KV allocation failed";
    return nullptr;
  }
  g->device_weight_bytes = ggml_backend_buffer_get_size(g->dense.buffer);
  g->device_state_bytes = ggml_backend_buffer_get_size(g->state.buffer);
  zeromoe::live::claim(g->dense.buffer, g->device, zeromoe::live::Region::Draft, ggml_backend_buffer_get_size(g->dense.buffer));
  zeromoe::live::claim(g->state.buffer, g->device, zeromoe::live::Region::Draft, ggml_backend_buffer_get_size(g->state.buffer));
  ggml_backend_buffer_set_usage(g->dense.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  const auto upload_started = std::chrono::steady_clock::now();
  for (const auto &[tensor, source] : uploads)
    ggml_backend_tensor_set(tensor, source->host_ptr, 0, ggml_nbytes(tensor));
  const double upload_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - upload_started).count();

  auto *ctx = g->ctx;
  g->embedding = g->host_input(ctx, GGML_TYPE_F32, {D, 1}, 0, "glm_mtp_embedding");
  g->hidden = g->host_input(ctx, GGML_TYPE_F32, {D, 1}, 0, "glm_mtp_hidden");
  g->decode_indices = g->host_input(ctx, GGML_TYPE_I32, {1}, 0, "glm_mtp_kv_row");
  g->attn_mask = g->host_input(ctx, GGML_TYPE_F16, {g->kv_capacity, 1}, 0, "glm_mtp_mask");
  if (!g->embedding || !g->hidden || !g->decode_indices || !g->attn_mask) {
    error = "host budget refused GLM draft graph inputs";
    return nullptr;
  }
  const auto w = [&](const std::string &name) { return weights.at(name); };
  const auto diagnostic = [&](const std::string &name, ggml_tensor *tensor) {
    if (!opts.diagnostics) return;
    ggml_set_output(tensor);
    g->diagnostics[name] = tensor;
  };
  const auto norm = [&](ggml_tensor *x, const char *gain) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, c.eps), w(gain));
  };

  // Bridge: eh_proj(concat(enorm(embedding), hnorm(hidden))).
  auto *en = norm(g->embedding, "nextn.enorm.weight");
  auto *hn = norm(g->hidden, "nextn.hnorm.weight");
  auto *res = ggml_mul_mat(ctx, w("nextn.eh_proj.weight"), ggml_concat(ctx, en, hn, 0));
  diagnostic("bridge", res);

  // Absorbed MLA over the draft's own F16 latent cache (mirrors build_dsa's
  // dense decode path: nope-only, K = V = the normalised latent row).
  auto *cur = norm(res, "attn_norm.weight");
  auto *qr = norm(ggml_mul_mat(ctx, w("attn_q_a.weight"), cur), "attn_q_a_norm.weight");
  auto *q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w("attn_q_b.weight"), qr), N, H, 1);
  auto *kv = norm(ggml_mul_mat(ctx, w("attn_kv_a_mqa.weight"), cur), "attn_kv_a_norm.weight");
  q = ggml_permute(ctx, q, 0, 2, 1, 3);
  q = ggml_mul_mat(ctx, w("attn_k_b.weight"), q);
  q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));  // [kv_lora, H, 1]
  auto *updated = ggml_set_rows(ctx, cache, ggml_reshape_2d(ctx, kv, K, 1), g->decode_indices);
  auto *latent = ggml_reshape_3d(ctx, updated, K, 1, g->kv_capacity);
  q = ggml_permute(ctx, q, 0, 2, 1, 3);
  auto *k = ggml_permute(ctx, latent, 0, 2, 1, 3);
  auto *v = ggml_permute(ctx, latent, 0, 2, 1, 3);
  auto *attn = ggml_flash_attn_ext(ctx, q, k, v, g->attn_mask,
                                   1.0f / std::sqrt(static_cast<float>(N)), 0.0f, 0.0f);
  auto *value = ggml_permute(ctx, attn, 0, 2, 1, 3);
  value = ggml_mul_mat(ctx, w("attn_v_b.weight"), value);
  value = ggml_cont(ctx, ggml_permute(ctx, value, 0, 2, 1, 3));
  value = ggml_reshape_2d(ctx, value, H * c.v_head, 1);
  res = ggml_add(ctx, res, ggml_mul_mat(ctx, w("attn_output.weight"), value));
  diagnostic("post_attention", res);

  // Routed experts plus the shared expert, both from the same normalised input.
  cur = norm(res, "ffn_norm.weight");
  auto *probs = moe_routed::gate_probs(ctx, c.router, w("ffn_gate_inp.weight"), cur);
  auto *ids = moe_routed::select_ids(ctx, c.router, probs, w("exp_probs_b.bias"));
  auto *route = moe_routed::route_weights(ctx, c.router, probs, ids);
  diagnostic("router_probabilities", probs);
  diagnostic("router_weights", route);
  diagnostic("router_ids", ids);
  const moe_routed::ExpertWeights experts{nullptr, w("ffn_gate_exps.weight"),
                                          w("ffn_up_exps.weight"), w("ffn_down_exps.weight")};
  const auto ffn = moe_routed::expert_ffn(ctx, experts, ggml_reshape_3d(ctx, cur, D, 1, 1), ids,
                                          c.clamp_exp, swiglu_clamp_fused());
  auto *moe = moe_routed::sum_topk(ctx, ggml_mul(ctx, ffn.down, route), D, 1, c.topk);
  auto *gate_shared = ggml_mul_mat(ctx, w("ffn_gate_shexp.weight"), cur);
  auto *up_shared = ggml_mul_mat(ctx, w("ffn_up_shexp.weight"), cur);
  ggml_tensor *shared_act = nullptr;
  if (c.clamp_shared > 1e-6f && swiglu_clamp_fused()) {
    up_shared = ggml_clamp(ctx, up_shared, -c.clamp_shared, c.clamp_shared);
    gate_shared = ggml_clamp(ctx, gate_shared, -INFINITY, c.clamp_shared);
    shared_act = ggml_mul(ctx, ggml_silu(ctx, gate_shared), up_shared);
  } else {
    shared_act = ggml_swiglu_split(ctx, gate_shared, up_shared);
    if (c.clamp_shared > 1e-6f)
      shared_act = ggml_clamp(ctx, shared_act, -c.clamp_shared, c.clamp_shared);
  }
  moe = ggml_add(ctx, moe, ggml_mul_mat(ctx, w("ffn_down_shexp.weight"), shared_act));
  res = ggml_add(ctx, res, moe);
  diagnostic("post_ffn", res);

  g->output = norm(res, "nextn.shared_head_norm.weight");
  g->final_streams = g->output;
  g->logits = ggml_mul_mat(ctx, w("output.weight"), g->output);
  ggml_set_output(g->final_streams);
  ggml_set_output(g->logits);
  g->graph = ggml_new_graph_custom(ctx, graph_size, false);
  ggml_build_forward_expand(g->graph, g->final_streams);
  ggml_build_forward_expand(g->graph, g->logits);
  for (const auto &[name, tensor] : g->diagnostics)
    ggml_build_forward_expand(g->graph, tensor);
  ggml_backend_t backends[] = {g->cuda, g->cpu};
  g->sched = ggml_backend_sched_new(backends, nullptr, 2, graph_size, false, true);
  if (!g->sched) {
    error = "cannot create GLM draft scheduler";
    return nullptr;
  }
  ggml_backend_t expert_backend = opts.cpu_experts ? g->cpu : g->cuda;
  if (opts.cpu_experts && opts.cpu_threads > 0)
    ggml_backend_cpu_set_n_threads(g->cpu, opts.cpu_threads);
  for (auto *node : {ffn.gate, ffn.up, ffn.down}) {
    if (!ggml_backend_supports_op(expert_backend, node)) {
      error = opts.cpu_experts ? "CPU backend does not support the GLM draft expert quantization"
                               : "CUDA backend does not support the GLM draft expert quantization";
      return nullptr;
    }
    ggml_backend_sched_set_tensor_backend(g->sched, node, expert_backend);
  }
  ggml_backend_sched_set_tensor_backend(g->sched, g->logits, g->cuda);
  g->allocate_to_measure = true;
  const auto *head_ptr = resident(*g->engine, "output.weight")->host_ptr;
  const auto head_meta = resident(*g->engine, "output.weight")->meta;
  auto *raw = g.get();
  g->bindings_valid = [raw, head_ptr, head_meta] {
    auto *head = resident(*raw->engine, "output.weight");
    return head && head->host_ptr == head_ptr &&
           head->meta.type == head_meta.type && head->meta.shape == head_meta.shape &&
           head->meta.size_bytes == head_meta.size_bytes;
  };
  g->prepare_position = [raw](int position, int n_tokens) -> std::string {
    if (n_tokens != 1) return "the GLM NextN draft graph appends one row per replay";
    *static_cast<int32_t *>(raw->decode_indices->data) = position;
    auto *mask = static_cast<ggml_fp16_t *>(raw->attn_mask->data);
    for (int i = 0; i < raw->kv_capacity; ++i)
      mask[i] = ggml_fp32_to_fp16(i >= raw->window_start && i <= position ? 0.0f : -INFINITY);
    return {};
  };
  const double build_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - build_started).count();
  LOG_INFO("[GLM-MTP-GRAPH-BUILD] weights=%zu state=%zu upload_ms=%.2f build_ms=%.2f experts=%s\n",
           g->device_weight_bytes, g->device_state_bytes, upload_ms, build_ms,
           opts.cpu_experts ? "CPU (host copy)" : "GPU");
  return g;
}
}  // namespace

size_t draft_budget_bytes(const StreamingEngine &engine, int capacity, bool cpu_experts) {
  Config c;
  std::string error;
  if (!read_config(engine, capacity, c, error)) return 0;
  const std::string prefix = "blk." + std::to_string(c.layer) + ".";
  size_t weights = 0, tensors = 1;
  for (const auto &[name, meta] : engine.mtp_model_file.tensors) {
    if (!name.starts_with(prefix)) continue;
    const bool routed = name.ends_with("ffn_gate_exps.weight") || name.ends_with("ffn_up_exps.weight") ||
                        name.ends_with("ffn_down_exps.weight");
    if (cpu_experts && routed) continue;
    weights += meta.size_bytes;
    ++tensors;
  }
  const auto *head = resident(engine, "output.weight");
  if (!head) return 0;
  weights += head->meta.size_bytes;
  const size_t padding = tensors * 512;  // ggml tensor alignment in the backend buffer
  const size_t kv_rows = static_cast<size_t>(((int64_t{capacity} + 255) / 256) * 256);
  const size_t state = kv_rows * static_cast<size_t>(c.kv_lora) * sizeof(ggml_fp16_t);  // F16 latent K/V
  constexpr size_t kCushion = 128ull << 20;  // scheduler workspace, mask, allocation granularity
  return weights + padding + state + kCushion;
}

std::unique_ptr<MtpGraphRuntime> create(std::shared_ptr<StreamingEngine> owner,
                                        const Options &options, std::string &error) {
  error.clear();
  if (!owner || options.device < 0 || !options.device_budget) {
    error = "GLM draft graph requires an engine owner, device and explicit budget";
    return nullptr;
  }
  Config config;
  if (!read_config(*owner, options.capacity, config, error)) return nullptr;
  const MtpGraphShape shape{static_cast<size_t>(config.D), static_cast<size_t>(config.D),
                            static_cast<size_t>(config.vocab), options.capacity};
  return MtpGraphRuntime::create(
      shape, options.device_budget,
      [owner, options, config](std::string &reason) {
        return build(owner, options, config, reason);
      },
      error);
}
}  // namespace glm5next_mtp
#endif
