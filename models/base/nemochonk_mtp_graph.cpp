// NemoChonk MTP draft layer. The operation sequence follows llama.cpp 80ca635e1,
// src/models/nemochonk.cpp build_mtp() (build_mqa and build_moe as in the trunk,
// nemochonk_graph.cpp).
#include "nemochonk_mtp_graph.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "direct_weight_loader.hpp"
#include "engine.hpp"
#include "logger.hpp"
#include "moe_routed_config.hpp"
#include "moe_routed_ggml.hpp"
#include "nemochonk_spec.hpp"

#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>

namespace nemochonk_mtp {
// Tokens one draft pass appends: after an accepted token, that token and the next proposal go
// together.
constexpr int kRows = 2;
namespace {
using namespace zeromoe::graph;
constexpr const char *kTag = "[NEMOCHONK-MTP]";

struct Draft {
  ArchitectureConfig c;  // the trunk's; the draft layer has the same dimensions
  NemoChonkSpec s;
  std::string prefix;  // "blk.<n_layers>."
};

struct Expect {
  std::string name;
  std::vector<int64_t> dims;
};

bool is_routed(const std::string &name) { return name.find("_exps.") != std::string::npos; }

std::vector<Expect> tensors(const Draft &d) {
  const int64_t D = d.c.hidden, hd = d.c.head_dim, qh = hd * d.c.n_heads, E = d.c.n_experts,
                W = d.c.moe_inter, L = d.s.latent;
  return {{"nextn.eh_proj.weight", {2 * D, D}},
          {"nextn.enorm.weight", {D}},
          {"nextn.hnorm.weight", {D}},
          {"nextn.shared_head_norm.weight", {D}},
          {"attn_norm.weight", {D}},
          {"attn_q.weight", {D, qh}},
          {"attn_k.weight", {D, hd}},
          {"attn_v.weight", {D, hd}},
          {"attn_output.weight", {qh, D}},
          {"ffn_norm.weight", {D}},
          {"ffn_gate_inp.weight", {D, E}},
          {"exp_probs_b.bias", {E}},
          {"ffn_latent_down.weight", {D, L}},
          {"ffn_latent_up.weight", {L, D}},
          {"ffn_routed_norm.weight", {L}},
          {"ffn_up_exps.weight", {L, W, E}},
          {"ffn_down_exps.weight", {W, L, E}},
          {"ffn_up_shexp.weight", {D, W}},
          {"ffn_down_shexp.weight", {W, D}}};
}

bool read_draft(const StreamingEngine &e, Draft &d, std::string &reason) {
  const auto &base = e.model_file, &mtp = e.mtp_model_file;
  auto fail = [&](const std::string &why) {
    reason = "MTP draft: " + why;
    return false;
  };
  if (!e.has_mtp_model) return fail("spec_draft_model is not set");
  const auto arch = mtp.kv_string.find("general.architecture");
  if (arch == mtp.kv_string.end() || arch->second != "nemochonk")
    return fail("expected general.architecture=nemochonk");
  d.c = base.architecture_config;
  if (!configure_nemochonk(base, d.c, d.s, reason)) return false;
  if (mtp.get_config_int("nextn_predict_layers", 0) != 1 ||
      mtp.get_config_int("block_count", 0) != d.c.n_layers + 1)
    return fail("expected one draft layer after the model's " + std::to_string(d.c.n_layers) +
                " layers");
  for (const char *key : {"embedding_length", "attention.head_count", "attention.key_length",
                          "attention.value_length", "expert_count", "expert_used_count",
                          "expert_shared_count", "expert_gating_func", "moe_latent_size",
                          "attention.indexer.top_k", "hyper_connection.count"})
    if (base.get_config_int(key, -1) != mtp.get_config_int(key, -2))
      return fail(std::string(key) + " differs from the model's");
  for (const char *key : {"attention.layer_norm_rms_epsilon", "expert_weights_scale"})
    if (base.get_config_float(key, -1.0f) != mtp.get_config_float(key, -2.0f))
      return fail(std::string(key) + " differs from the model's");
  const auto bias = mtp.kv_string.find("nemochonk.router_bias_space");
  if (bias == mtp.kv_string.end() || bias->second != "logit")
    return fail("only router_bias_space=logit is supported");
  d.prefix = "blk." + std::to_string(d.c.n_layers) + ".";
  if (mtp.tensors.contains(d.prefix + "ffn_pre_exp_norm.weight"))
    return fail("a separate router input norm is not supported");
  for (const auto &want : tensors(d)) {
    const auto it = mtp.tensors.find(d.prefix + want.name);
    bool same = it != mtp.tensors.end();
    if (same) {
      auto shape = it->second.shape;
      while (shape.size() > want.dims.size() && shape.back() == 1) shape.pop_back();
      same = std::equal(shape.begin(), shape.end(), want.dims.begin(), want.dims.end(),
                        [](uint64_t a, int64_t b) { return a == uint64_t(b); });
    }
    if (!same) return fail("missing or incorrectly shaped tensor " + d.prefix + want.name);
  }
  return true;
}

int kv_rows(int capacity) { return (capacity + 255) / 256 * 256; }

std::shared_ptr<MtpGraphState> build(StreamingEngine &engine, const Options &opts, const Draft &d,
                                     std::string &error) {
  const auto started = std::chrono::steady_clock::now();
  const auto &c = d.c;
  auto g = std::make_shared<MtpGraphState>();
  auto fail = [&](const std::string &why) {
    error = "MTP draft: " + why;
    return nullptr;
  };
  g->engine = &engine;
  g->device = opts.device;
  g->D = c.hidden;
  g->S = kRows;
  g->kv_capacity = kv_rows(opts.capacity + kRows - 1);  // room for the unused rows of the last pass
  g->decode_mode = true;
  g->mem_tag = "NEMOCHONK-MTP-MEM";
  g->allocate_to_measure = true;
  if (cudaSetDevice(opts.device) != cudaSuccess ||
      !(g->cuda = ggml_backend_cuda_init(opts.device)) || !(g->cpu = ggml_backend_cpu_init()))
    return fail("cannot initialize the backends");
  if (opts.cpu_threads > 0) ggml_backend_cpu_set_n_threads(g->cpu, opts.cpu_threads);
  constexpr size_t kNodes = 1024;
  g->ctx =
      g->make_context(kNodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(kNodes, false));
  g->weight_ctx = g->make_context(64 * ggml_tensor_overhead());
  g->state_ctx = g->make_context(4 * ggml_tensor_overhead());
  if (!g->ctx || !g->weight_ctx || !g->state_ctx)
    return fail("no host memory for the graph metadata");

  // Weights: the draft file's layer, plus the trunk's output head (aliased when it is on this
  // device).
  std::map<std::string, ggml_tensor *> weights;
  struct Load {
    ggml_tensor *tensor;
    const GGUFFile *file;
    const GGUFTensor *meta;
  };
  std::vector<Load> loads;
  auto add = [&](const GGUFFile &file, const std::string &file_name, const std::string &name,
                 const std::vector<int64_t> &dims) {
    const GGUFTensor &meta = file.tensors.at(file_name);
    ggml_tensor *t = new_tensor(g->weight_ctx, static_cast<ggml_type>(meta.type), dims);
    if (!t || meta.size_bytes != ggml_nbytes(t)) return false;
    ggml_set_name(t, file_name.c_str());
    weights[name] = t;
    loads.push_back({t, &file, &meta});
    if (!opts.cpu_experts || !is_routed(name)) return true;
    // ggml's CPU backend needs 64-byte alignment, which a GGUF does not promise.
    ggml_backend_buffer_t buffer = ggml_backend_alloc_buffer(g->cpu, ggml_nbytes(t));
    if (!buffer) return false;
    g->host_buffers.push_back(buffer);
    if (ggml_backend_tensor_alloc(buffer, t, ggml_backend_buffer_get_base(buffer)) !=
        GGML_STATUS_SUCCESS)
      return false;
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return true;
  };
  for (const auto &want : tensors(d))
    if (!add(engine.mtp_model_file, d.prefix + want.name, want.name, want.dims))
      return fail("cannot load " + d.prefix + want.name);
  if (opts.trunk_head) {
    weights["output.weight"] = opts.trunk_head;
    g->head_aliased = true;
  } else if (!add(engine.model_file, "output.weight", "output.weight", {c.hidden, c.vocab})) {
    return fail("cannot load the output head");
  }
  const int64_t D = c.hidden, hd = c.head_dim, heads = c.n_heads, cap = g->kv_capacity;
  ggml_tensor *cache_k = ggml_new_tensor_2d(g->state_ctx, GGML_TYPE_F16, hd, cap);
  ggml_tensor *cache_v = ggml_new_tensor_2d(g->state_ctx, GGML_TYPE_F16, hd, cap);
  g->dense.buffer = ggml_backend_alloc_ctx_tensors(g->weight_ctx, g->cuda);
  g->state.buffer = ggml_backend_alloc_ctx_tensors(g->state_ctx, g->cuda);
  if (!g->dense.buffer || !g->state.buffer)
    return fail("the weights do not fit in GPU " + std::to_string(opts.device));
  g->device_weight_bytes = ggml_backend_buffer_get_size(g->dense.buffer);
  g->device_state_bytes = ggml_backend_buffer_get_size(g->state.buffer);
  zeromoe::live::claim(g->dense.buffer, g->device, zeromoe::live::Region::Draft,
                       g->device_weight_bytes);
  zeromoe::live::claim(g->state.buffer, g->device, zeromoe::live::Region::Draft,
                       g->device_state_bytes);
  ggml_backend_buffer_set_usage(g->dense.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  try {
    for (const GGUFFile *file : {&engine.mtp_model_file, &engine.model_file}) {
      DirectWeightLoader loader(file->shard_paths);
      for (const Load &l : loads)
        if (l.file == file)
          loader.add(l.tensor, 0, l.meta->shard_idx, l.meta->offset, l.meta->size_bytes);
      loader.run();
    }
  } catch (const std::exception &e) {
    return fail(e.what());
  }

  ggml_context *ctx = g->ctx;
  g->embedding = g->host_input(ctx, GGML_TYPE_F32, {D, kRows}, 0, "nemochonk_mtp_embedding");
  g->hidden = g->host_input(ctx, GGML_TYPE_F32, {D, kRows}, 0, "nemochonk_mtp_hidden");
  g->decode_indices = g->host_input(ctx, GGML_TYPE_I32, {kRows}, 0, "nemochonk_mtp_kv_row");
  g->attn_mask = g->host_input(ctx, GGML_TYPE_F16, {cap, kRows}, 0, "nemochonk_mtp_mask");
  if (!g->embedding || !g->hidden || !g->decode_indices || !g->attn_mask)
    return fail("no host memory for the graph inputs");
  const auto mul = [&](const char *w, ggml_tensor *x) {
    return ggml_mul_mat(ctx, weights.at(w), x);
  };
  const auto norm = [&](ggml_tensor *x, const char *w) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, c.eps), weights.at(w));
  };

  ggml_tensor *e = norm(g->embedding, "nextn.enorm.weight");
  ggml_tensor *h = norm(g->hidden, "nextn.hnorm.weight");
  ggml_tensor *x = mul("nextn.eh_proj.weight", ggml_concat(ctx, e, h, 0));
  ggml_tensor *cur = norm(x, "attn_norm.weight");
  ggml_tensor *q = ggml_reshape_3d(ctx, mul("attn_q.weight", cur), hd, heads, kRows);
  ggml_tensor *k = ggml_set_rows(ctx, cache_k, mul("attn_k.weight", cur), g->decode_indices);
  ggml_tensor *v = ggml_set_rows(ctx, cache_v, mul("attn_v.weight", cur), g->decode_indices);
  const auto cells = [&](ggml_tensor *t) {
    return ggml_permute(ctx, ggml_reshape_3d(ctx, t, hd, 1, cap), 0, 2, 1, 3);
  };
  cur = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), cells(k), cells(v), g->attn_mask,
                            1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
  ggml_prec_set_acc(cur, GGML_PREC_F32);
  ggml_tensor *residual =
      ggml_add(ctx, x, mul("attn_output.weight", ggml_reshape_2d(ctx, cur, hd * heads, kRows)));

  cur = norm(residual, "ffn_norm.weight");
  const moe_routed::RouterSpec router = moe_routed::router_spec(c, kRows);
  ggml_tensor *logits = mul("ffn_gate_inp.weight", cur);
  ggml_tensor *latent = mul("ffn_latent_down.weight", cur);
  ggml_tensor *probs = ggml_sigmoid(ctx, logits);
  ggml_tensor *ids = moe_routed::select_ids(ctx, router, logits,
                                            weights.at("exp_probs_b.bias"));  // bias on logits
  ggml_tensor *route = moe_routed::route_weights(ctx, router, probs, ids);
  moe_routed::ExpertWeights experts;
  experts.up = weights.at("ffn_up_exps.weight");
  experts.down = weights.at("ffn_down_exps.weight");
  experts.relu2_clamp = d.s.relu_clamp;
  experts.cpu_graph = opts.cpu_experts;
  const auto ffn =
      moe_routed::expert_ffn(ctx, experts, ggml_reshape_3d(ctx, latent, d.s.latent, 1, kRows), ids);
  ggml_tensor *routed =
      moe_routed::sum_topk(ctx, ggml_mul(ctx, ffn.down, route), d.s.latent, kRows, c.topk);
  routed = mul("ffn_latent_up.weight", norm(routed, "ffn_routed_norm.weight"));
  ggml_tensor *shared =
      mul("ffn_down_shexp.weight",
          moe_routed::relu_clamp_sqr(ctx, mul("ffn_up_shexp.weight", cur), d.s.relu_clamp));
  cur = ggml_add(ctx, residual, ggml_add(ctx, shared, routed));
  g->output = g->final_streams = norm(cur, "nextn.shared_head_norm.weight");
  g->logits = mul("output.weight", g->output);
  ggml_set_output(g->final_streams);
  ggml_set_output(g->logits);
  g->graph = ggml_new_graph_custom(ctx, kNodes, false);
  ggml_build_forward_expand(g->graph, g->logits);
  ggml_backend_t backends[] = {g->cuda, g->cpu};
  g->sched = ggml_backend_sched_new(backends, nullptr, 2, kNodes, false, false);
  if (!g->sched) return fail("cannot create the scheduler");
  for (int i = 0; i < ggml_graph_n_nodes(g->graph); ++i) {
    ggml_tensor *t = ggml_graph_node(g->graph, i);
    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
        t->op == GGML_OP_TRANSPOSE)
      continue;
    const bool on_cpu = opts.cpu_experts && (t == ffn.up || t == ffn.act || t == ffn.down);
    ggml_backend_t backend = on_cpu ? g->cpu : g->cuda;
    if (!ggml_backend_supports_op(backend, t))
      return fail(std::string(on_cpu ? "the CPU" : "CUDA") + " does not support " +
                  ggml_op_name(t->op) + " on " +
                  (t->src[0] ? ggml_type_name(t->src[0]->type) : "?"));
    ggml_backend_sched_set_tensor_backend(g->sched, t, backend);
  }

  auto *raw = g.get();
  g->bindings_valid = [] {
    return true;
  };  // every weight belongs to this graph or to the model that owns it
  const int reach = d.s.indexer_top_k;
  g->prepare_position = [raw, reach](int position, int n_tokens) -> std::string {
    if (n_tokens < 1 || n_tokens > kRows)
      return "the NemoChonk draft graph cannot append this many positions at once";
    auto *mask = static_cast<ggml_fp16_t *>(raw->attn_mask->data);
    std::fill(mask, mask + size_t(raw->kv_capacity) * kRows, ggml_fp32_to_fp16(-INFINITY));
    // A row beyond `n_tokens` holds a copy of the last token; the next pass overwrites its K/V
    // before anything reads it.
    for (int r = 0; r < kRows; ++r) {
      static_cast<int32_t *>(raw->decode_indices->data)[r] = position + r;
      const int first = std::max(raw->window_start, position + r - reach + 1);
      std::fill(mask + first, mask + position + r + 1, ggml_fp32_to_fp16(0.0f));
      mask += raw->kv_capacity;
    }
    return {};
  };
  LOG_INFO(
      "%s draft layer on GPU %d: %.2f GiB weights, experts %s, output head %s (%s), %d positions; "
      "build_ms=%.0f\n",
      kTag, opts.device, g->device_weight_bytes / 1073741824.0,
      opts.cpu_experts ? "on the CPU" : "in VRAM",
      g->head_aliased ? "shared with the model" : "copied",
      ggml_type_name(weights.at("output.weight")->type), g->kv_capacity,
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
          .count());
  return g;
}
}  // namespace

bool validate(const StreamingEngine &engine, std::string &reason) {
  Draft d;
  return read_draft(engine, d, reason);
}

std::unique_ptr<MtpGraphRuntime> create(StreamingEngine &engine, const Options &options,
                                        std::string &error) {
  Draft d;
  if (!read_draft(engine, d, error)) return nullptr;
  if (options.device < 0 || options.capacity <= 0) {
    error = "MTP draft: invalid device or context size";
    return nullptr;
  }
  // Admission bound for the shared runtime: weights, K/V, and a cushion for alignment and the
  // graph's workspace.
  size_t budget = (128ull << 20) + size_t(kv_rows(options.capacity + kRows - 1)) * d.c.head_dim *
                                       2 * sizeof(ggml_fp16_t);
  for (const auto &want : tensors(d))
    if (!options.cpu_experts || !is_routed(want.name))
      budget += engine.mtp_model_file.tensors.at(d.prefix + want.name).size_bytes;
  if (!options.trunk_head) budget += engine.model_file.tensors.at("output.weight").size_bytes;
  const MtpGraphShape shape{size_t(d.c.hidden), size_t(d.c.hidden), size_t(d.c.vocab),
                            options.capacity, kRows};
  int current = 0;
  cudaGetDevice(&current);
  auto draft = MtpGraphRuntime::create(
      shape, budget,
      [&engine, options, d](std::string &reason) { return build(engine, options, d, reason); },
      error);
  cudaSetDevice(current);
  return draft;
}
}  // namespace nemochonk_mtp
#endif
