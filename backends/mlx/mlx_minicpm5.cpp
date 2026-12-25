#include "mlx_minicpm5.hpp"

#include "mlx_json.hpp"
#include "mlx_ops.hpp"
#include "mlx_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <unordered_map>

// Reference for the operation order: mlx-vlm 0.8.6
// mlx_vlm/models/minicpm5_moe/language.py. Reference for the rotated expert
// format: oMLX omlx/oqh/format.py (version 1).

namespace zeromoe::mlx {
namespace {

constexpr int kBos = 0;
constexpr size_t kWorkspaceBytes = 512ull << 20;
// Route sets larger than this are sorted by expert before the gathered
// products, as mlx-vlm's SwitchGLU does.
constexpr int kSortRoutes = 64;

struct Config {
  int hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0;
  int dense_inter = 0, moe_inter = 0, experts = 0, topk = 0, first_dense = 0;
  int shared = 0, vocab = 0;
  float eps = 0, rope_theta = 0, route_scale = 0;
  std::vector<int> eos;

  void load(const std::string &dir) {
    std::ifstream in(dir + "/config.json", std::ios::binary);
    if (!in)
      throw std::runtime_error("cannot read config.json");
    const json::Value root =
        json::Parser(std::string((std::istreambuf_iterator<char>(in)), {}))
            .parse();
    auto require = [](bool ok, const char *what) {
      if (!ok)
        throw std::runtime_error(std::string("config.json: ") + what);
    };
    auto geti = [&](const char *name) {
      const int v = json::int_or(root.find(name), -1);
      if (v <= 0)
        throw std::runtime_error(std::string("config.json: missing ") + name);
      return v;
    };
    hidden = geti("hidden_size");
    layers = geti("num_hidden_layers");
    heads = geti("num_attention_heads");
    kv_heads = geti("num_key_value_heads");
    head_dim = geti("head_dim");
    dense_inter = geti("intermediate_size");
    moe_inter = geti("moe_intermediate_size");
    experts = geti("n_routed_experts");
    topk = geti("num_experts_per_tok");
    shared = geti("n_shared_experts");
    first_dense = geti("first_k_dense_replace");
    vocab = geti("vocab_size");
    eps = json::float_or(root.find("rms_norm_eps"), 0);
    rope_theta = json::float_or(root.find("rope_theta"), 0);
    route_scale = json::float_or(root.find("routed_scaling_factor"), 0);
    require(eps > 0 && rope_theta > 0 && route_scale > 0,
            "invalid epsilon, RoPE base or expert scale");
    require(heads % kv_heads == 0 && topk < experts && first_dense < layers,
            "invalid head, expert or layer counts");
    require(json::bool_or(root.find("use_gated_attention"), false),
            "only gated attention is supported");
    require(!json::bool_or(root.find("tie_word_embeddings"), false),
            "tied embeddings are not supported");
    // Absent in published configs, where the default is true.
    require(json::bool_or(root.find("norm_topk_prob"), true),
            "only normalized route weights are supported");
    require(json::int_or(root.find("n_group"), 1) <= 1,
            "grouped routing is not supported");
    require(!json::bool_or(root.find("attention_bias"), false) &&
                !json::bool_or(root.find("mlp_bias"), false),
            "projection biases are not supported");
    for (const char *name : {"rope_scaling", "rope_parameters"}) {
      const json::Value *v = root.find(name);
      require(!v || v->type == json::Type::Null,
              "RoPE scaling is not supported");
    }
    const json::Value *oqh = root.find("omlx_oqh");
    require(oqh && json::int_or(oqh->find("version"), 0) == 1,
            "only oQh format version 1 experts are supported");
    const json::Value *e = root.find("eos_token_id");
    if (e && e->type == json::Type::Array)
      for (const int64_t v : json::int_array(e))
        eos.push_back(static_cast<int>(v));
    else if (json::int_or(e, -1) >= 0)
      eos.push_back(json::int_or(e, -1));
    require(!eos.empty(), "missing eos_token_id");
  }
};

struct Rotation {
  mx::array signs = empty_array(); // [inputs]
  mx::array basis = empty_array(); // [block, block], normalized Hadamard
  int block = 0;

  // H_b diag(signs) x, block by block over the last axis.
  mx::array apply(const mx::array &x) const {
    const int n = x.shape(-1);
    mx::Shape blocks = x.shape();
    blocks.back() = n / block;
    blocks.push_back(block);
    return mx::reshape(
        mx::matmul(mx::reshape(mx::multiply(x, signs), blocks), basis),
        x.shape());
  }
};

// Routed experts: weight = rscale * (code - center) in the rotated basis.
struct ExpertLinear {
  mx::array weight = empty_array();
  mx::array rscale = empty_array(); // [experts, outputs]
  mx::array ones = empty_array();
  mx::array center = empty_array();
  Rotation rotation;
  int bits = 0, group = 0;

  // x: rotated [..., 1, 1 or k, inputs]; idx: [..., k] or [pairs].
  mx::array apply(const mx::array &x, const mx::array &idx,
                  bool sorted) const {
    const mx::array y =
        mx::gather_qmm(x, weight, ones, center, std::nullopt, idx, true, group,
                       bits, "affine", std::nullopt, sorted);
    return mx::multiply(y, mx::expand_dims(mx::take(rscale, idx, 0), -2));
  }
};

struct Mlp {
  MlxQuantizedWeight gate, up, down;
  mx::array apply(const mx::array &x) const {
    return qmatmul(mx::multiply(silu(qmatmul(x, gate)), qmatmul(x, up)), down);
  }
  static mx::array silu(const mx::array &x) {
    return mx::multiply(x, mx::sigmoid(x));
  }
};

struct Layer {
  mx::array attn_norm = empty_array(), ffn_norm = empty_array();
  MlxQuantizedWeight q, k, v, o;
  Mlp mlp; // dense FFN, or the shared expert of a MoE layer
  bool moe = false;
  mx::array router = empty_array(), router_bias = empty_array();
  ExpertLinear gate, up, down;
  bool shared_rotation = false; // gate and up read the same rotated input
  mx::array keys = empty_array(), values = empty_array();
};

// The window_size parameter was added in front of mask_mode in newer MLX.
template <class A>
mx::array attention(const A &q, const A &k, const A &v, float scale,
                    const std::string &mask) {
  if constexpr (requires {
                  mx::fast::scaled_dot_product_attention(q, k, v, scale, mask);
                })
    return mx::fast::scaled_dot_product_attention(q, k, v, scale, mask);
  else
    return mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, mask);
}

} // namespace

struct MlxMiniCpm5::Impl {
  Config c;
  MlxSessionOptions options;
  MlxTensorStore store;
  MlxMemoryPlan plan;
  MlxQuantizedWeight embed, head;
  mx::array norm = empty_array();
  std::vector<Layer> layers;
  std::unordered_map<int, mx::array> bases;
  std::unordered_map<std::string, std::pair<mx::array, mx::array>> units;
  size_t expected_tensors = 0;
  int position = 0;

  const std::string root = "language_model.";

  const SafetensorsTensorInfo &info(const std::string &name,
                                    const std::vector<int64_t> &shape,
                                    const char *dtype) {
    const auto *t = store.find(name);
    if (!t)
      throw std::runtime_error("missing tensor: " + name);
    if (t->shape != shape || t->dtype != dtype)
      throw std::runtime_error("unexpected shape or dtype: " + name);
    ++expected_tensors;
    return *t;
  }

  mx::array dense(const std::string &name, const std::vector<int64_t> &shape) {
    info(name, shape, "BF16");
    return store.load(name);
  }

  // Bits and group size come from the tensor widths, so a config entry that
  // disagrees with the data cannot be applied silently.
  MlxQuantizedWeight affine(const std::string &base, int out, int in) {
    const auto *w = store.find(base + ".weight");
    const auto *s = store.find(base + ".scales");
    if (!w || !s || w->shape.size() != 2 || s->shape.size() != 2 ||
        s->shape[1] <= 0 || in % s->shape[1] || w->shape[1] * 32 % in)
      throw std::runtime_error("not an affine quantized tensor: " + base);
    MlxQuantizedWeight q;
    q.rows = out;
    q.in_dims = in;
    q.bits = static_cast<int>(w->shape[1] * 32 / in);
    q.group_size = static_cast<int>(in / s->shape[1]);
    info(base + ".weight", {out, w->shape[1]}, "U32");
    q.weight = store.load(base + ".weight");
    q.scales = dense(base + ".scales", {out, s->shape[1]});
    q.biases = dense(base + ".biases", {out, s->shape[1]});
    q.has_biases = true;
    return q;
  }

  const mx::array &basis(int block) {
    const auto it = bases.find(block);
    if (it != bases.end())
      return it->second;
    std::vector<float> h(size_t(block) * size_t(block));
    const float unit = 1.0f / std::sqrt(static_cast<float>(block));
    for (int i = 0; i < block; ++i)
      for (int j = 0; j < block; ++j)
        h[size_t(i) * size_t(block) + size_t(j)] =
            __builtin_popcount(static_cast<unsigned>(i & j)) & 1 ? -unit : unit;
    mx::array m = mx::astype(mx::array(h.begin(), shape_of({block, block})),
                         mx::bfloat16);
    mx::eval(m);
    return bases.emplace(block, m).first->second;
  }

  ExpertLinear experts(const std::string &base, int out, int in) {
    const auto *w = store.find(base + ".weight");
    const auto *s = store.find(base + ".oqh_signs");
    if (!w || !s || w->shape.size() != 3 || s->shape.size() != 2 ||
        w->shape[2] * 32 % in)
      throw std::runtime_error("not an oQh version 1 expert tensor: " + base);
    ExpertLinear e;
    e.bits = static_cast<int>(w->shape[2] * 32 / in);
    const int block = static_cast<int>(s->shape[1]);
    if (e.bits < 2 || e.bits > 8 || block < 2 || block > 256 ||
        (block & (block - 1)) || in % block)
      throw std::runtime_error("unsupported oQh width or block: " + base);
    info(base + ".weight", {c.experts, out, w->shape[2]}, "U32");
    e.weight = store.load(base + ".weight");
    e.rscale = dense(base + ".rscale", {c.experts, out});
    e.rotation.block = block;
    e.rotation.signs =
        mx::flatten(dense(base + ".oqh_signs", {in / block, block}));
    e.rotation.basis = basis(block);
    // Unit scales and -center biases, shared by all tensors of one shape and
    // width: the row scale multiplies the product instead of being expanded
    // into group scales, which would add about 0.4 GiB.
    e.group = in % 128 == 0 ? 128 : 64;
    const std::string key = std::to_string(out) + "/" + std::to_string(in) +
                            "/" + std::to_string(e.bits);
    auto it = units.find(key);
    if (it == units.end()) {
      const mx::Shape shape = shape_of({c.experts, out, in / e.group});
      mx::array one = mx::ones(shape, mx::bfloat16);
      mx::array center = mx::full(
          shape, mx::array(-float((1 << e.bits) - 1) / 2.0f, mx::bfloat16));
      mx::eval(one, center);
      it = units.emplace(key, std::make_pair(one, center)).first;
    }
    e.ones = it->second.first;
    e.center = it->second.second;
    return e;
  }

  // The checkpoint's bfloat16 router corrections are unusable: they sit near
  // 200 with a spread near 0.02, below the format's step of 1. Full-precision
  // values come from tools/mlx_minicpm5_router_bias.py, stored in the model
  // directory as a separate safetensors file.
  mx::array router_bias(int layer) {
    const std::string stored = root + "model.layers." + std::to_string(layer) +
                               ".mlp.gate.e_score_correction_bias";
    const auto *t = store.find(stored);
    if (!t || t->shape != std::vector<int64_t>{c.experts})
      throw std::runtime_error("missing or misshaped tensor: " + stored);
    ++expected_tensors;
    if (t->dtype == "F32")
      return store.load(stored);
    const std::string fixed =
        "zeromoe.router_bias." + std::to_string(layer);
    if (!store.has(fixed))
      throw std::runtime_error(
          "the router biases of this checkpoint were rounded to " + t->dtype +
          ", which selects wrong experts; run "
          "tools/mlx_minicpm5_router_bias.py <model-dir> once to add the "
          "full-precision values");
    info(fixed, {c.experts}, "F32");
    return store.load(fixed);
  }

  void build_plan() {
    const auto device = mx::device_info();
    auto grab = [&](const char *name) -> size_t {
      const auto it = device.find(name);
      return it != device.end() && std::holds_alternative<size_t>(it->second)
                 ? std::get<size_t>(it->second)
                 : 0;
    };
    plan = MlxMemoryPlan{};
    plan.device_total = grab("memory_size");
    plan.recommended_working_set = grab("max_recommended_working_set_size");
    if (plan.recommended_working_set == 0)
      plan.recommended_working_set = plan.device_total / 10 * 8;
    plan.budget = static_cast<size_t>(
        double(plan.recommended_working_set) *
        std::min(1.0, double(options.memory_fraction)));
    for (const auto &kv : store.model().tensors)
      (kv.first.find(".switch_mlp.") != std::string::npos
           ? plan.expert_bytes_on_disk
           : plan.dense_bytes) += size_t(kv.second.length);
    plan.state_bytes = 2ull * size_t(c.layers) * size_t(c.kv_heads) *
                       size_t(c.head_dim) * size_t(options.context_size) * 2ull;
    plan.workspace_bytes = kWorkspaceBytes;
    const size_t need = plan.dense_bytes + plan.expert_bytes_on_disk +
                        plan.state_bytes + plan.workspace_bytes;
    const double gib = 1073741824.0;
    if (options.verbose)
      std::fprintf(stderr,
                   "[MLX] plan: dense %.2f GiB, experts %.2f GiB (all "
                   "resident), KV %.2f GiB, workspace %.2f GiB; need %.2f of "
                   "%.2f GiB\n",
                   plan.dense_bytes / gib, plan.expert_bytes_on_disk / gib,
                   plan.state_bytes / gib, plan.workspace_bytes / gib,
                   need / gib, plan.budget / gib);
    // An unknown budget (0) is reported by MLX's CPU build.
    if (plan.budget != 0 && need > plan.budget)
      throw std::runtime_error(
          "the model does not fit the memory budget and has no paging path; "
          "lower --ctx-size or raise --memory-fraction");
  }

  void load_weights() {
    const std::string m = root + "model.";
    embed = affine(m + "embed_tokens", c.vocab, c.hidden);
    norm = dense(m + "norm.weight", {c.hidden});
    head = affine(root + "lm_head", c.vocab, c.hidden);
    const int q_dim = c.heads * c.head_dim, kv_dim = c.kv_heads * c.head_dim;
    layers.resize(static_cast<size_t>(c.layers));
    for (int i = 0; i < c.layers; ++i) {
      Layer &l = layers[static_cast<size_t>(i)];
      const std::string p = m + "layers." + std::to_string(i) + ".";
      l.attn_norm = dense(p + "input_layernorm.weight", {c.hidden});
      l.ffn_norm = dense(p + "post_attention_layernorm.weight", {c.hidden});
      l.q = affine(p + "self_attn.q_proj", 2 * q_dim, c.hidden);
      l.k = affine(p + "self_attn.k_proj", kv_dim, c.hidden);
      l.v = affine(p + "self_attn.v_proj", kv_dim, c.hidden);
      l.o = affine(p + "self_attn.o_proj", c.hidden, q_dim);
      l.moe = i >= c.first_dense;
      const std::string f = p + (l.moe ? "mlp.shared_experts." : "mlp.");
      const int inter = l.moe ? c.moe_inter * c.shared : c.dense_inter;
      l.mlp.gate = affine(f + "gate_proj", inter, c.hidden);
      l.mlp.up = affine(f + "up_proj", inter, c.hidden);
      l.mlp.down = affine(f + "down_proj", c.hidden, inter);
      if (!l.moe)
        continue;
      l.router = mx::transpose(mx::astype(
          dense(p + "mlp.gate.weight", {c.experts, c.hidden}), mx::float32));
      l.router_bias = router_bias(i);
      const std::string x = p + "mlp.switch_mlp.";
      l.gate = experts(x + "gate_proj", c.moe_inter, c.hidden);
      l.up = experts(x + "up_proj", c.moe_inter, c.hidden);
      l.down = experts(x + "down_proj", c.hidden, c.moe_inter);
      l.shared_rotation =
          l.gate.rotation.block == l.up.rotation.block &&
          mx::array_equal(l.gate.rotation.signs, l.up.rotation.signs)
              .item<bool>();
      mx::eval(l.router);
    }
    if (expected_tensors != store.model().tensors.size())
      throw std::runtime_error("checkpoint holds tensors this model does not use");
  }

  void reset() {
    position = 0;
    const mx::Shape shape =
        shape_of({1, c.kv_heads, options.context_size, c.head_dim});
    std::vector<mx::array> state;
    for (Layer &l : layers) {
      l.keys = mx::zeros(shape, mx::bfloat16);
      l.values = mx::zeros(shape, mx::bfloat16);
      state.push_back(l.keys);
      state.push_back(l.values);
    }
    mx::eval(state);
  }

  using Trace = std::unordered_map<std::string, mx::array>;

  mx::array self_attention(Layer &l, const mx::array &x) {
    const int n = x.shape(1);
    auto split = [&](const mx::array &a, int heads, int dim) {
      return mx::reshape(a, shape_of({1, n, heads, dim}));
    };
    // Checkpoint rows alternate query and gate within each head.
    const auto qg = mx::split(split(qmatmul(x, l.q), c.heads, 2 * c.head_dim),
                              2, -1);
    auto rope = [&](const mx::array &a) {
      return mx::fast::rope(mx::transpose(a, {0, 2, 1, 3}), c.head_dim, false,
                            c.rope_theta, 1.0f, position);
    };
    const mx::array q = rope(qg[0]);
    const mx::array k = rope(split(qmatmul(x, l.k), c.kv_heads, c.head_dim));
    const mx::array v = mx::transpose(
        split(qmatmul(x, l.v), c.kv_heads, c.head_dim), {0, 2, 1, 3});
    const int end = position + n;
    const mx::Shape from = shape_of({0, 0, position, 0});
    const mx::Shape to = shape_of({1, c.kv_heads, end, c.head_dim});
    l.keys = mx::slice_update(l.keys, k, from, to);
    l.values = mx::slice_update(l.values, v, from, to);
    const mx::Shape zero = shape_of({0, 0, 0, 0});
    mx::array out = attention(q, mx::slice(l.keys, zero, to),
                              mx::slice(l.values, zero, to),
                              1.0f / std::sqrt(static_cast<float>(c.head_dim)),
                              n > 1 ? "causal" : "");
    out = mx::multiply(mx::transpose(out, {0, 2, 1, 3}), mx::sigmoid(qg[1]));
    return qmatmul(mx::reshape(out, shape_of({1, n, c.heads * c.head_dim})),
                   l.o);
  }

  mx::array moe(const Layer &l, const mx::array &x, Trace *trace,
                const std::string &tag) {
    const mx::array scores =
        mx::sigmoid(mx::matmul(mx::astype(x, mx::float32), l.router));
    const mx::array order = mx::argpartition(
        mx::negative(mx::add(scores, l.router_bias)), c.topk - 1, -1);
    const int n = x.shape(1);
    const mx::array ids =
        mx::slice(order, shape_of({0, 0, 0}), shape_of({1, n, c.topk}));
    const mx::array selected = mx::take_along_axis(scores, ids, -1);
    const mx::array weights = mx::divide(
        selected, mx::add(mx::sum(selected, -1, true),
                          mx::array(1e-20f, mx::float32)));
    if (trace) {
      trace->emplace(tag + "routes", ids);
      trace->emplace(tag + "weights", weights);
    }

    // One row per token, or one row per (token, route) pair sorted by expert.
    const bool sorted = n * c.topk > kSortRoutes;
    mx::array idx = ids;
    mx::array inverse = empty_array();
    mx::array token = empty_array();
    if (sorted) {
      const mx::array flat = mx::flatten(ids);
      const mx::array by_expert = mx::argsort(flat);
      inverse = mx::argsort(by_expert);
      idx = mx::take(flat, by_expert, 0);
      token = mx::floor_divide(by_expert,
                               mx::array(c.topk, by_expert.dtype()));
    }
    auto input = [&](const Rotation &r) {
      const mx::array rotated = r.apply(x);
      return sorted ? mx::expand_dims(
                          mx::take(mx::reshape(rotated, shape_of({n, c.hidden})),
                                   token, 0),
                          1)
                    : mx::expand_dims(rotated, std::vector<int>{-2, -3});
    };
    const mx::array gate_in = input(l.gate.rotation);
    const mx::array up_in = l.shared_rotation ? gate_in : input(l.up.rotation);
    const mx::array act =
        mx::multiply(Mlp::silu(l.gate.apply(gate_in, idx, sorted)),
                     l.up.apply(up_in, idx, sorted));
    mx::array out = l.down.apply(l.down.rotation.apply(act), idx, sorted);
    if (sorted)
      out = mx::take(out, inverse, 0);
    out = mx::reshape(out, shape_of({1, n, c.topk, c.hidden}));
    out = mx::multiply(
        mx::sum(mx::multiply(out, mx::expand_dims(weights, -1)), -2),
        mx::array(c.route_scale, mx::float32));
    return mx::add(mx::astype(out, x.dtype()), l.mlp.apply(x));
  }

  void run(const std::vector<int> &tokens, std::vector<float> &logits) {
    const int n = static_cast<int>(tokens.size());
    if (n == 0 || position + n > options.context_size)
      throw std::runtime_error("batch does not fit the context");
    for (const int id : tokens)
      if (id < 0 || id >= c.vocab)
        throw std::runtime_error("token id outside the vocabulary");
    Trace trace;
    Trace *t = options.trace_dir.empty() ? nullptr : &trace;

    const mx::array ids(tokens.begin(), shape_of({1, n}), mx::int32);
    mx::array h = mx::dequantize(
        mx::take(embed.weight, ids, 0), mx::take(embed.scales, ids, 0),
        mx::take(embed.biases, ids, 0), embed.group_size, embed.bits);
    std::vector<mx::array> outputs;
    for (size_t i = 0; i < layers.size(); ++i) {
      Layer &l = layers[i];
      const std::string tag = "layer." + std::to_string(i) + ".";
      h = mx::add(h, self_attention(l, rms_norm(h, l.attn_norm, c.eps)));
      const mx::array f = rms_norm(h, l.ffn_norm, c.eps);
      if (t) {
        t->emplace(tag + "ffn_in", h);
        t->emplace(tag + "ffn_norm", f);
      }
      h = mx::add(h, l.moe ? moe(l, f, t, tag) : l.mlp.apply(f));
      if (t)
        t->emplace(tag + "out", h);
      outputs.push_back(l.keys);
      outputs.push_back(l.values);
    }
    const mx::array last = mx::slice(h, shape_of({0, n - 1, 0}),
                                     shape_of({1, n, c.hidden}));
    const mx::array result = mx::contiguous(mx::flatten(
        mx::astype(qmatmul(rms_norm(last, norm, c.eps), head), mx::float32)));
    outputs.push_back(result);
    if (t) {
      t->emplace("logits", result);
      for (auto &kv : *t) {
        // The writer needs plain row-major data.
        if (kv.second.dtype() == mx::bfloat16)
          kv.second = mx::astype(kv.second, mx::float32);
        kv.second = mx::contiguous(kv.second);
        outputs.push_back(kv.second);
      }
    }
    mx::eval(outputs);
    if (t)
      mx::save_safetensors(options.trace_dir + "/pos-" +
                               std::to_string(position) + ".safetensors",
                           *t);
    logits.assign(result.data<float>(), result.data<float>() + c.vocab);
    position += n;
  }
};

MlxMiniCpm5::MlxMiniCpm5() : impl_(std::make_unique<Impl>()) {}
MlxMiniCpm5::~MlxMiniCpm5() = default;

bool MlxMiniCpm5::load(const std::string &model_dir,
                       const MlxSessionOptions &options, std::string &error) {
  try {
    impl_->options = options;
    impl_->c.load(model_dir);
    if (!tokenizer_.load(model_dir, error, MlxPretokenizer::MiniCPM5))
      return false;
    if (!impl_->store.open(model_dir, error))
      return false;
    impl_->build_plan();
    if (!options.trace_dir.empty())
      std::filesystem::create_directories(options.trace_dir);
    mx::set_cache_limit(256ull << 20);
    // Keep the resident weights from being compressed or swapped.
    if (impl_->plan.budget != 0 && mx::metal::is_available())
      mx::set_wired_limit(impl_->plan.budget);
    impl_->load_weights();
    impl_->reset();
    return true;
  } catch (const std::exception &e) {
    error = e.what();
    return false;
  }
}

bool MlxMiniCpm5::forward(const std::vector<int> &tokens,
                          std::vector<float> &logits, std::string &error) {
  try {
    impl_->run(tokens, logits);
    return true;
  } catch (const std::exception &e) {
    error = e.what();
    return false;
  }
}

void MlxMiniCpm5::reset() { impl_->reset(); }

bool MlxMiniCpm5::is_eos(int id) const {
  return std::find(impl_->c.eos.begin(), impl_->c.eos.end(), id) !=
         impl_->c.eos.end();
}

// One user turn as chat_template.jinja renders it with add_generation_prompt.
std::vector<int>
MlxMiniCpm5::prompt_tokens(const std::string &text,
                           const MlxPromptOptions &options) const {
  std::string prompt = text;
  if (options.chat) {
    prompt.clear();
    if (!options.system.empty())
      prompt += "<|im_start|>system\n" + options.system + "<|im_end|>\n";
    prompt += "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n";
    prompt += options.thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
  }
  std::vector<int> ids{kBos};
  const std::vector<int> body = tokenizer_.encode(prompt);
  ids.insert(ids.end(), body.begin(), body.end());
  return ids;
}

} // namespace zeromoe::mlx
