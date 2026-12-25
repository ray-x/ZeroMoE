#include "mlx_minicpm5.hpp"

#include "mlx_dspark.hpp"
#include "mlx_json.hpp"
#include "mlx_ops.hpp"
#include "mlx_slot_cache.hpp"
#include "spec/window_policy.hpp"
#include "mlx_weights.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

// Reference for the operation order: mlx-vlm 0.8.6
// mlx_vlm/models/minicpm5_moe/language.py. Reference for the rotated expert
// format: oMLX omlx/oqh/format.py (version 1).

namespace zeromoe::mlx {
namespace {

constexpr int kBos = 0;
constexpr size_t kWorkspaceBytes = 512ull << 20;
// A probe costs more than a plain step here, so text the draft cannot predict
// would keep paying for it at the policy's default of 24.
constexpr int kProbeMax = 96;
constexpr int kMaxWaiting = 256; // tokens queued for the draft
constexpr size_t kDraftWorkspaceBytes = 224ull << 20; // context and buffers
// Route sets larger than this are sorted by expert before the gathered
// products, as mlx-vlm's SwitchGLU does.
constexpr int kSortRoutes = 64;
constexpr size_t kRowsPerExpert = 4; // MLX GatherQMM: B / E >= 4
// Concurrent expert reads; NVMe needs several outstanding requests to reach
// its sequential rate with slices of about 0.4 MiB.
constexpr int kReaders = 6;
// Left to the system and other programs when the plan is sized automatically.
constexpr size_t kSystemReserve = 1ull << 30;
// Best of 0-1024 in a replay of 10 held-out prompts at 1.4-4.2 GiB of experts;
// 64 reads up to twice as much per token (docs/design/mlx-mac-backend.md).
constexpr uint64_t kFreqBonus = 4;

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

// Memory programs can still get without swapping; 0 when unknown.
size_t available_memory(size_t total) {
#ifdef __APPLE__
  int percent = 0;
  size_t size = sizeof percent;
  if (::sysctlbyname("kern.memorystatus_level", &percent, &size, nullptr, 0) ==
          0 &&
      percent > 0 && percent <= 100)
    return total / 100 * size_t(percent);
#endif
  (void)total;
  return 0;
}

// Routed experts: weight = rscale * (code - center) in the rotated basis.
struct ExpertLinear {
  mx::array weight = empty_array(); // [experts or slots, outputs, words]
  const SafetensorsTensorInfo *source = nullptr;
  mx::array rscale = empty_array(); // [experts, outputs]
  mx::array ones = empty_array();
  mx::array center = empty_array();
  Rotation rotation;
  int bits = 0, group = 0;

  // x: rotated [..., 1, 1 or k, inputs]. rows index `weight`, or its slots
  // named by `used` if given; ids are expert numbers. Both are [..., k] or
  // [pairs], and equal when all experts are resident.
  mx::array apply(const mx::array &x, const mx::array &rows,
                  const mx::array &ids, bool sorted,
                  const std::optional<mx::array> &used) const {
    auto pick = [&](const mx::array &a) {
      return used ? mx::slice(a, shape_of({0, 0, 0}),
                              shape_of({used->shape(0), a.shape(1), a.shape(2)}))
                  : a;
    };
    const mx::array y = mx::gather_qmm(
        x, used ? mx::take(weight, *used, 0) : weight, pick(ones), pick(center),
        std::nullopt, rows, true, group, bits, "affine", std::nullopt, sorted);
    return mx::multiply(y, mx::expand_dims(mx::take(rscale, ids, 0), -2));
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

// Slots shared by all layers whose three expert matrices have the same widths.
// The arrays are written in place: a layer's reads finish before its graph is
// built, and every earlier graph that used the pool has been evaluated.
struct Pool {
  std::vector<int> layers;
  size_t slot_bytes = 0, unit_bytes = 0;
  int slots = 0;
  mx::array weight[3] = {empty_array(), empty_array(), empty_array()};
  std::unique_ptr<SlotCache> cache;
};

struct Layer {
  Pool *pool = nullptr;
  mx::array slot_of = empty_array(); // [experts], written in place; see run_guessed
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
  std::map<std::vector<int>, Pool> pools; // by gate, up and down bits
  bool paged = false;
  bool guessing = false;  // inside run_guessed()
  // Paged prompt: what the last layer_step() produced, for any chunk.
  std::optional<mx::array> previous_step;
  bool can_guess = false; // every pool holds all experts one token can use
  uint64_t repeats = 0;
  std::unique_ptr<MlxDSpark> draft;
  std::unique_ptr<spec::WindowPolicy> window;
  bool draft_next = true; // the policy's decision for the coming step
  DraftStats spec_stats;
  // Taps the draft has not read yet. Single tokens wait here until the draft
  // runs again, so plain steps pay nothing for it.
  std::vector<mx::array> waiting;
  int waiting_at = 0;
  std::vector<std::vector<uint64_t>> usage; // [layer][expert] routed tokens
  double read_seconds = 0;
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
    e.source = w;
    if (!paged)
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
    if (!paged)
      unit_scales(e, c.experts);
    return e;
  }

  void unit_scales(ExpertLinear &e, int count) {
    const int out = e.rscale.shape(1), in = e.rotation.signs.shape(0);
    const std::string key = std::to_string(out) + "/" + std::to_string(in) +
                            "/" + std::to_string(e.bits) + "/" +
                            std::to_string(count);
    auto it = units.find(key);
    if (it == units.end()) {
      const mx::Shape shape = shape_of({count, out, in / e.group});
      mx::array one = mx::ones(shape, mx::bfloat16);
      mx::array center = mx::full(
          shape, mx::array(-float((1 << e.bits) - 1) / 2.0f, mx::bfloat16));
      mx::eval(one, center);
      it = units.emplace(key, std::make_pair(one, center)).first;
    }
    e.ones = it->second.first;
    e.center = it->second.second;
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
    plan.budget =
        options.memory_bytes != 0
            ? options.memory_bytes
            : static_cast<size_t>(double(plan.recommended_working_set) *
                                  std::min(1.0, double(options.memory_fraction)));
    // Weights that only fit by swapping other programs out run many times
    // slower than reading a few experts per token.
    const size_t available = available_memory(plan.device_total);
    if (options.memory_bytes == 0 && available != 0)
      plan.budget = std::min(
          plan.budget, available > kSystemReserve ? available - kSystemReserve
                                                  : size_t(1));
    for (const auto &kv : store.model().tensors)
      (kv.first.find(".switch_mlp.") != std::string::npos &&
               kv.second.dtype == "U32"
           ? plan.expert_bytes_on_disk
           : plan.dense_bytes) += size_t(kv.second.length);
    plan.state_bytes = 2ull * size_t(c.layers) * size_t(c.kv_heads) *
                       size_t(c.head_dim) * size_t(options.context_size) * 2ull;
    plan.workspace_bytes = kWorkspaceBytes;
    if (!options.draft_path.empty()) {
      plan.dense_bytes += MlxDSpark::planned_bytes(options.draft_path);
      plan.workspace_bytes += kDraftWorkspaceBytes;
    }
    const size_t need = plan.dense_bytes + plan.expert_bytes_on_disk +
                        plan.state_bytes + plan.workspace_bytes;
    // MLX's CPU build reports no budget (0).
    paged = plan.budget != 0 && need > plan.budget;
    const size_t fixed = need - plan.expert_bytes_on_disk;
    plan.expert_cache_bytes = !paged                ? plan.expert_bytes_on_disk
                              : plan.budget > fixed ? plan.budget - fixed
                                                    : 0;
    const double gib = 1073741824.0;
    if (options.verbose)
      std::fprintf(stderr,
                   "[MLX] plan: dense %.2f GiB, KV %.2f GiB, workspace %.2f "
                   "GiB, experts %.2f of %.2f GiB (%s); budget %.2f GiB\n",
                   plan.dense_bytes / gib, plan.state_bytes / gib,
                   plan.workspace_bytes / gib, plan.expert_cache_bytes / gib,
                   plan.expert_bytes_on_disk / gib,
                   paged ? "read on demand" : "all resident",
                   plan.budget / gib);
    if (options.verbose && available != 0) {
      const size_t use = std::min(plan.budget, need);
      std::fprintf(stderr, "[MLX] memory: %.1f of %.1f GiB available%s\n",
                   available / gib, plan.device_total / gib,
                   use > available ? "; the plan needs more, so expect swapping "
                                     "(lower --memory-gib)"
                                   : "");
    }
  }

  // Splits the expert budget over the pools in proportion to their data, but
  // gives each pool at least one layer's experts: a prefill batch can use all.
  void build_pools() {
    for (int i = c.first_dense; i < c.layers; ++i) {
      const Layer &l = layers[size_t(i)];
      Pool &p = pools[{l.gate.bits, l.up.bits, l.down.bits}];
      p.layers.push_back(i);
      p.slot_bytes = (l.gate.source->length + l.up.source->length +
                      l.down.source->length) /
                     size_t(c.experts);
      // Unit scales and centers add a few percent per slot.
      p.unit_bytes = 0;
      for (const ExpertLinear *e : {&l.gate, &l.up, &l.down})
        p.unit_bytes += 4 * size_t(e->rscale.shape(1)) *
                        size_t(e->rotation.signs.shape(0) / e->group);
    }
    const size_t experts = size_t(c.experts);
    size_t least = 0;
    std::vector<Pool *> open;
    for (auto &[bits, p] : pools) {
      least += experts * (p.slot_bytes + p.unit_bytes);
      open.push_back(&p);
    }
    size_t left = plan.expert_cache_bytes;
    if (left < least) {
      char text[160];
      std::snprintf(text, sizeof text,
                    "the memory plan is too small: this model needs at least "
                    "%.2f GiB at this context size",
                    double(plan.dense_bytes + plan.state_bytes +
                           plan.workspace_bytes + least) /
                            1073741824.0 +
                        0.005);
      throw std::runtime_error(text);
    }
    // Smallest pools first, so a raised minimum comes out of the larger ones.
    auto data = [&](const Pool *p) {
      return p->layers.size() * experts * (p->slot_bytes + p->unit_bytes);
    };
    std::sort(open.begin(), open.end(),
              [&](const Pool *a, const Pool *b) { return data(a) < data(b); });
    can_guess = true;
    for (size_t k = 0; k < open.size(); ++k) {
      size_t rest = 0, reserved = 0;
      for (size_t m = k; m < open.size(); ++m) {
        rest += data(open[m]);
        if (m > k)
          reserved += experts * (open[m]->slot_bytes + open[m]->unit_bytes);
      }
      Pool &p = *open[k];
      const size_t each = p.slot_bytes + p.unit_bytes;
      const size_t fair = size_t(double(left) * double(data(&p)) / double(rest));
      const size_t slots =
          std::min({std::max(fair / each, experts), (left - reserved) / each,
                    p.layers.size() * experts});
      p.slots = int(slots);
      can_guess &= slots >= p.layers.size() * size_t(c.topk);
      left -= slots * each;
    }
    for (auto &[bits, p] : pools) {
      const Layer &first = layers[size_t(p.layers.front())];
      const ExpertLinear *parts[3] = {&first.gate, &first.up, &first.down};
      const int slots = p.slots;
      p.cache = std::make_unique<SlotCache>(
          slots, options.expert_evict_freq_bonus.value_or(kFreqBonus));
      std::vector<mx::array> made;
      for (int k = 0; k < 3; ++k) {
        const auto &shape = parts[k]->source->shape;
        p.weight[k] =
            mx::zeros(shape_of({slots, shape[1], shape[2]}), mx::uint32);
        made.push_back(p.weight[k]);
      }
      mx::eval(made);
      for (const int i : p.layers) {
        Layer &l = layers[size_t(i)];
        l.pool = &p;
        l.slot_of = mx::zeros(shape_of({c.experts}), mx::uint32);
        l.slot_of.eval();
        ExpertLinear *own[3] = {&l.gate, &l.up, &l.down};
        for (int k = 0; k < 3; ++k) {
          own[k]->weight = p.weight[k];
          unit_scales(*own[k], slots);
        }
      }
      if (options.verbose)
        std::fprintf(stderr,
                     "[MLX] expert pool %d/%d/%d bit: %d of %d experts (%zu "
                     "layers), %.2f MiB each\n",
                     bits[0], bits[1], bits[2], slots,
                     int(p.layers.size()) * c.experts, p.layers.size(),
                     p.slot_bytes / 1048576.0);
    }
  }

  struct Read {
    int layer, expert, slot;
  };

  void read_experts(const std::vector<Read> &reads) {
    if (reads.empty())
      return;
    const auto start = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0};
    auto work = [&] {
      for (size_t i; (i = next++) < reads.size() * 3;) {
        const Read &r = reads[i / 3];
        Layer &l = layers[size_t(r.layer)];
        const ExpertLinear &e = *(&l.gate + i % 3);
        const size_t bytes = size_t(e.source->length) / size_t(c.experts);
        store.read_into(*e.source, uint64_t(r.expert) * bytes, bytes,
                        l.pool->weight[i % 3].data<uint8_t>() +
                            size_t(r.slot) * bytes);
      }
    };
    std::vector<std::future<void>> workers;
    for (size_t t = 1; t < std::min<size_t>(kReaders, reads.size() * 3); ++t)
      workers.push_back(std::async(std::launch::async, work));
    // Every worker must have stopped before an error leaves this frame.
    std::exception_ptr failed;
    try {
      work();
    } catch (...) {
      failed = std::current_exception();
    }
    for (auto &w : workers)
      try {
        w.get();
      } catch (...) {
        failed = std::current_exception();
      }
    if (failed)
      std::rethrow_exception(failed);
    read_seconds += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - start)
                        .count();
  }

  // Fills the pools with the experts a survey used most ("layer expert count"
  // lines, as --dump-usage writes them).
  void warm_pools(const std::string &path) {
    std::ifstream in(path);
    if (!in)
      throw std::runtime_error("cannot read usage file " + path);
    std::vector<std::tuple<uint64_t, int, int>> ranked;
    int layer = 0, expert = 0;
    uint64_t count = 0;
    while (in >> layer >> expert >> count) {
      if (layer < c.first_dense || layer >= c.layers || expert < 0 ||
          expert >= c.experts)
        throw std::runtime_error("usage file does not match this model: " + path);
      ranked.emplace_back(count, layer, expert);
    }
    if (!in.eof() || ranked.empty())
      throw std::runtime_error("malformed usage file " + path);
    std::sort(ranked.rbegin(), ranked.rend());
    std::vector<Read> reads;
    for (const auto &[n, l, e] : ranked)
      if (const int slot = layers[size_t(l)].pool->cache->warm(l, e); slot >= 0)
        reads.push_back({l, e, slot});
    read_experts(reads);
    if (options.verbose)
      std::fprintf(stderr, "[MLX] warmed %zu experts from %s in %.2f s\n",
                   reads.size(), path.c_str(), read_seconds);
    read_seconds = 0;
  }

  std::vector<SlotCache::Use> uses_of(const mx::array &ids) const {
    const uint32_t *id = ids.data<uint32_t>();
    std::vector<int> counts(size_t(c.experts), 0);
    for (size_t i = 0; i < ids.size(); ++i)
      ++counts[id[i]];
    std::vector<SlotCache::Use> uses;
    for (int e = 0; e < c.experts; ++e)
      if (counts[size_t(e)] != 0)
        uses.push_back({e, counts[size_t(e)]});
    return uses;
  }

  // Makes one batch's experts resident and returns the slot of each route. For
  // large batches `used` receives the slots in expert order, and the result
  // indexes that list instead: MLX runs its much faster sorted kernel only from
  // four rows per matrix of the weight array, which a whole pool never reaches.
  mx::array page_in(int layer, const Layer &l, const mx::array &ids,
                    std::optional<mx::array> &used) {
    std::vector<Read> reads;
    for (const auto &[expert, slot] : l.pool->cache->acquire(layer, uses_of(ids)))
      reads.push_back({layer, expert, slot});
    read_experts(reads);
    const uint32_t *id = ids.data<uint32_t>();
    std::vector<uint32_t> rows(ids.size());
    if (ids.size() / size_t(c.experts) >= kRowsPerExpert) {
      std::vector<uint32_t> slots, rank(size_t(c.experts), 0);
      for (const SlotCache::Use &u : uses_of(ids)) {
        rank[size_t(u.expert)] = uint32_t(slots.size());
        slots.push_back(uint32_t(l.pool->cache->find(layer, u.expert)));
      }
      used = mx::array(slots.begin(), shape_of({int(slots.size())}), mx::uint32);
      for (size_t i = 0; i < rows.size(); ++i)
        rows[i] = rank[id[i]];
      return mx::array(rows.begin(), ids.shape(), mx::uint32);
    }
    for (size_t i = 0; i < rows.size(); ++i)
      rows[i] = uint32_t(l.pool->cache->find(layer, int(id[i])));
    return mx::array(rows.begin(), ids.shape(), mx::uint32);
  }

  void load_weights() {
    // Also when paging: cached reads would keep a second copy of the experts in
    // the pools, outside the memory plan, at the expense of other programs.
    store.keep_in_file_cache(false);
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
    usage.assign(size_t(c.layers), std::vector<uint64_t>(size_t(c.experts), 0));
    if (paged)
      build_pools();
    if (paged && !options.usage_file.empty())
      warm_pools(options.usage_file);
  }

  void reset() {
    pending.reset();
    position = 0;
    waiting.clear();
    previous_step.reset();
    if (window)
      window->expect_change();
    if (draft)
      draft->reset();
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

  mx::array self_attention(Layer &l, const mx::array &x, int at) {
    const int n = x.shape(1);
    auto split = [&](const mx::array &a, int heads, int dim) {
      return mx::reshape(a, shape_of({1, n, heads, dim}));
    };
    // Checkpoint rows alternate query and gate within each head.
    const auto qg = mx::split(split(qmatmul(x, l.q), c.heads, 2 * c.head_dim),
                              2, -1);
    auto rope = [&](const mx::array &a) {
      return mx::fast::rope(mx::transpose(a, {0, 2, 1, 3}), c.head_dim, false,
                            c.rope_theta, 1.0f, at);
    };
    const mx::array q = rope(qg[0]);
    const mx::array k = rope(split(qmatmul(x, l.k), c.kv_heads, c.head_dim));
    const mx::array v = mx::transpose(
        split(qmatmul(x, l.v), c.kv_heads, c.head_dim), {0, 2, 1, 3});
    const int end = at + n;
    const mx::Shape from = shape_of({0, 0, at, 0});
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

  mx::array moe(int layer, const Layer &l, const mx::array &x,
                std::vector<mx::array> &routes, Trace *trace,
                const std::string &tag) {
    const mx::array scores =
        mx::sigmoid(mx::matmul(mx::astype(x, mx::float32), l.router));
    const mx::array order = mx::argpartition(
        mx::negative(mx::add(scores, l.router_bias)), c.topk - 1, -1);
    const int n = x.shape(1);
    const mx::array ids = mx::contiguous(
        mx::slice(order, shape_of({0, 0, 0}), shape_of({1, n, c.topk})));
    const mx::array selected = mx::take_along_axis(scores, ids, -1);
    const mx::array weights = mx::divide(
        selected, mx::add(mx::sum(selected, -1, true),
                          mx::array(1e-20f, mx::float32)));
    if (trace) {
      trace->insert_or_assign(tag + "routes", ids);
      trace->insert_or_assign(tag + "weights", weights);
    }

    // One row per token, or one row per (token, route) pair sorted by expert.
    const bool sorted = n * c.topk > kSortRoutes;
    mx::array experts = ids;
    mx::array rows = ids;
    std::optional<mx::array> used;
    if (guessing) {
      rows = mx::take(l.slot_of, ids, 0);
    } else if (paged) {
      // Completes this chunk's earlier layers and the step before this one,
      // which may belong to another chunk, so no pending graph reads a slot
      // that is about to be overwritten.
      if (previous_step)
        mx::eval(ids, *previous_step);
      else
        mx::eval(ids);
      rows = page_in(layer, l, ids, used);
    }
    routes.push_back(ids);
    mx::array inverse = empty_array();
    mx::array token = empty_array();
    if (sorted) {
      const mx::array flat = mx::flatten(rows);
      const mx::array by_row = mx::argsort(flat);
      inverse = mx::argsort(by_row);
      rows = mx::take(flat, by_row, 0);
      experts = paged ? mx::take(mx::flatten(ids), by_row, 0) : rows;
      token = mx::floor_divide(by_row, mx::array(c.topk, by_row.dtype()));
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
        mx::multiply(Mlp::silu(l.gate.apply(gate_in, rows, experts, sorted, used)),
                     l.up.apply(up_in, rows, experts, sorted, used));
    mx::array out = l.down.apply(l.down.rotation.apply(act), rows, experts,
                                 sorted, used);
    if (sorted)
      out = mx::take(out, inverse, 0);
    out = mx::reshape(out, shape_of({1, n, c.topk, c.hidden}));
    out = mx::multiply(
        mx::sum(mx::multiply(out, mx::expand_dims(weights, -1)), -2),
        mx::array(c.route_scale, mx::float32));
    return mx::add(mx::astype(out, x.dtype()), l.mlp.apply(x));
  }

  // One contiguous run of tokens on its way through the layers.
  struct Chunk {
    int position = 0, count = 0;
    mx::array h = empty_array();
    std::vector<mx::array> routes; // expert ids, one array per MoE layer
    std::vector<mx::array> before_ffn; // state after attention, if guessing
    std::vector<mx::array> taps;       // layer outputs the draft reads
    Trace trace;
  };

  Chunk embed_tokens(const mx::array &ids, int at) const {
    Chunk k;
    k.position = at;
    k.count = ids.shape(1);
    k.h = mx::dequantize(mx::take(embed.weight, ids, 0),
                         mx::take(embed.scales, ids, 0),
                         mx::take(embed.biases, ids, 0), embed.group_size,
                         embed.bits);
    return k;
  }

  // resume: attention of this layer is done, its FFN has to run again.
  void layer_step(int i, Chunk &k, bool resume = false) {
    Layer &l = layers[size_t(i)];
    Trace *t = options.trace_dir.empty() ? nullptr : &k.trace;
    const std::string tag = "layer." + std::to_string(i) + ".";
    k.h = resume ? k.before_ffn[size_t(i)]
                 : mx::add(k.h, self_attention(l, rms_norm(k.h, l.attn_norm,
                                                           c.eps),
                                               k.position));
    if (guessing) {
      k.before_ffn.resize(size_t(i), empty_array());
      k.before_ffn.push_back(k.h);
    }
    const mx::array f = rms_norm(k.h, l.ffn_norm, c.eps);
    if (t) {
      t->insert_or_assign(tag + "ffn_in", k.h);
      t->insert_or_assign(tag + "ffn_norm", f);
    }
    k.h = mx::add(k.h, l.moe ? moe(i, l, f, k.routes, t, tag) : l.mlp.apply(f));
    if (t)
      t->insert_or_assign(tag + "out", k.h);
    if (draft)
      for (size_t j = 0; j < draft->taps().size(); ++j)
        if (draft->taps()[j] == i) {
          k.taps.resize(draft->taps().size(), empty_array());
          k.taps[j] = k.h;
        }
  }

  // Logits of the chunk's last token, or of all tokens one after the other.
  mx::array output(const Chunk &k, bool all = false) const {
    const mx::array last =
        all ? k.h
            : mx::slice(k.h, shape_of({0, k.count - 1, 0}),
                        shape_of({1, k.count, c.hidden}));
    return mx::contiguous(mx::flatten(mx::astype(
        qmatmul(rms_norm(last, norm, c.eps), head), mx::float32)));
  }

  // Everything one evaluation must produce for this chunk.
  std::vector<mx::array> results(Chunk &k) const {
    std::vector<mx::array> out = k.routes;
    out.push_back(k.h);
    for (const Layer &l : layers) {
      out.push_back(l.keys);
      out.push_back(l.values);
    }
    for (auto &kv : k.trace) {
      // The writer needs plain row-major data.
      if (kv.second.dtype() == mx::bfloat16)
        kv.second = mx::astype(kv.second, mx::float32);
      kv.second = mx::contiguous(kv.second);
      out.push_back(kv.second);
    }
    return out;
  }

  // An absent expert maps to slot 0: a wrong result that is found and redone.
  void refresh_slots() {
    for (int i = c.first_dense; i < c.layers; ++i) {
      Layer &l = layers[size_t(i)];
      uint32_t *slot = l.slot_of.data<uint32_t>();
      for (int e = 0; e < c.experts; ++e)
        slot[e] = uint32_t(std::max(0, l.pool->cache->find(i, e)));
    }
  }

  // One token on the paged path. Waiting for each layer's routes costs more
  // than the layer itself, so all layers run as if every expert were resident.
  // If some are not, the routes seen still predict nearly all experts of the
  // later layers: read those in one go and repeat from the first layer that
  // missed. Everything before it is exact, so the result is too.
  mx::array run_guessed(Chunk &k, bool all = false) {
    const mx::array start_state = k.h;
    guessing = true;
    struct Reset {
      bool &flag;
      ~Reset() { flag = false; }
    } reset{guessing};
    refresh_slots();
    for (int from = 0;;) {
      const bool first = from == 0;
      for (int i = from; i < c.layers; ++i)
        layer_step(i, k, !first && i == from);
      mx::array result = output(k, all);
      if (!options.trace_dir.empty())
        k.trace.insert_or_assign("logits", result);
      std::vector<mx::array> work = results(k);
      work.push_back(result);
      work.insert(work.end(), k.before_ffn.begin(), k.before_ffn.end());
      mx::eval(work);

      const int start = std::max(from, c.first_dense);
      std::vector<std::vector<SlotCache::Use>> uses(size_t(c.layers));
      std::map<const Pool *, size_t> wanted;
      for (int i = start; i < c.layers; ++i) {
        uses[size_t(i)] = uses_of(k.routes[size_t(i - c.first_dense)]);
        wanted[layers[size_t(i)].pool] += uses[size_t(i)].size();
      }
      for (const auto &[pool, n] : wanted)
        if (n > size_t(pool->slots)) {
          // More tokens than this pool can serve at once: layer by layer.
          guessing = false;
          Chunk again;
          again.position = k.position;
          again.count = k.count;
          again.h = start_state;
          k = std::move(again);
          for (int i = 0; i < c.layers; ++i)
            layer_step(i, k);
          result = output(k, all);
          std::vector<mx::array> last = results(k);
          last.push_back(result);
          mx::eval(last);
          return result;
        }
      for (auto &kv : pools)
        kv.second.cache->begin_batch(first);
      std::vector<Read> reads;
      for (int i = start; i < c.layers; ++i)
        for (const auto &[expert, slot] :
             layers[size_t(i)].pool->cache->add(i, uses[size_t(i)]))
          reads.push_back({i, expert, slot});
      if (reads.empty())
        return result;
      read_experts(reads);
      refresh_slots();
      from = reads.front().layer;
      k.routes.erase(k.routes.begin() + (from - c.first_dense), k.routes.end());
      ++repeats;
    }
  }

  // Bookkeeping for an evaluated chunk, of which the first `count` tokens stay.
  void finish(const Chunk &k, int count) {
    for (size_t r = 0; r < k.routes.size(); ++r)
      for (size_t j = 0; j < size_t(count) * size_t(c.topk); ++j)
        ++usage[size_t(c.first_dense) + r][k.routes[r].data<uint32_t>()[j]];
    if (!options.trace_dir.empty())
      mx::save_safetensors(options.trace_dir + "/pos-" +
                               std::to_string(k.position) + ".safetensors",
                           k.trace);
  }

  // The token after the last returned one, already running on the GPU under the
  // assumption that the caller picks the argmax. A wrong guess is dropped: its
  // KV cells lie past `position` and the real token overwrites them.
  struct Pending {
    Chunk chunk;
    mx::array token = empty_array(), logits = empty_array();
  };
  std::unique_ptr<Pending> pending;

  void look_ahead(const mx::array &logits) {
    pending.reset();
    if (!options.lookahead || paged || !options.trace_dir.empty() ||
        position >= options.context_size)
      return;
    auto next = std::make_unique<Pending>();
    next->token = mx::reshape(mx::argmax(logits), shape_of({1, 1}));
    next->chunk = embed_tokens(next->token, position);
    for (int i = 0; i < c.layers; ++i)
      layer_step(i, next->chunk);
    next->logits = output(next->chunk);
    std::vector<mx::array> work = results(next->chunk);
    work.push_back(next->logits);
    mx::async_eval(work);
    pending = std::move(next);
  }

  // Queues the first `count` tokens of a chunk for the draft; lazy.
  void feed_draft(const Chunk &k, int count) {
    if (!draft)
      return;
    if (waiting.empty())
      waiting_at = k.position;
    const mx::array taps = mx::concatenate(k.taps, -1);
    waiting.push_back(count == k.count
                          ? taps
                          : mx::slice(taps, shape_of({0, 0, 0}),
                                      shape_of({1, count, taps.shape(2)})));
  }

  void flush_draft() {
    if (waiting.empty())
      return;
    draft->inject(waiting.size() == 1 ? waiting.front()
                                      : mx::concatenate(waiting, 1),
                  waiting_at);
    waiting.clear();
  }

  // Gives the policy the real cost of every pass size. The first use of a size
  // compiles Metal pipelines, which would otherwise count against the draft and
  // could switch it off for good. Paged passes depend on disk reads instead, so
  // there the policy learns while running.
  void calibrate() {
    constexpr int kAt = 16; // position of the trial passes
    if (paged || kAt + draft->block() + 1 > options.context_size)
      return;
    std::vector<int> sizes = window->sizes();
    sizes.insert(sizes.begin(), 1);
    std::vector<float> none;
    for (int round = 0; round < 3; ++round) {
      for (const int rows : sizes) {
        std::vector<int> tokens;
        for (int i = 0; i < rows; ++i)
          tokens.push_back((1000 + 7919 * (i + rows * round)) % c.vocab);
        const auto begin = std::chrono::steady_clock::now();
        Chunk k = embed_tokens(
            mx::array(tokens.begin(), shape_of({1, rows}), mx::int32), kAt);
        for (int i = 0; i < c.layers; ++i)
          layer_step(i, k);
        std::vector<mx::array> work = results(k);
        work.push_back(mx::argmax(
            mx::reshape(output(k, true), shape_of({rows, c.vocab})), 1));
        mx::eval(work);
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - begin)
                              .count();
        if (round > 0)
          window->observe(rows, 0, ms, 0.0, false, none);
      }
      const auto p = draft->propose(1000, kAt, embed, head);
      mx::eval(p.tokens, p.confidence);
    }
    if (options.verbose) {
      std::fprintf(stderr, "[MLX] draft: block of %d; target pass", draft->block());
      for (const int rows : sizes)
        std::fprintf(stderr, " %d:%.0f", rows, window->cost(rows));
      std::fprintf(stderr, " (tokens:ms)\n");
    }
  }

  // One step with a draft: propose a block, let the target process the last
  // token and as many proposals as the policy expects to pay off, and keep
  // those that equal what the target itself picks.
  template <class Pick>
  void speculate(int token, bool greedy, const Pick &pick, std::vector<int> &next) {
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::time_point a, Clock::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto begin = Clock::now();
    const bool drafted = draft_next;
    std::vector<int> tokens{token};
    std::vector<float> confidence;
    int rows = 1;
    if (drafted) {
      flush_draft();
      const auto p = draft->propose(token, position, embed, head);
      std::vector<mx::array> work = draft->state();
      work.push_back(p.tokens);
      work.push_back(p.confidence);
      mx::eval(work);
      confidence.assign(p.confidence.data<float>(),
                        p.confidence.data<float>() + p.confidence.size());
      rows = window->choose(confidence);
      for (int i = 0; i + 1 < rows; ++i)
        tokens.push_back(int(p.tokens.data<uint32_t>()[i]));
    }
    const auto proposed = Clock::now();

    Chunk k;
    mx::array logits = empty_array();
    mx::array best = empty_array();
    const bool ready = pending && rows == 1 &&
                       pending->token.item<uint32_t>() == uint32_t(token);
    if (ready) {
      k = std::move(pending->chunk);
      logits = pending->logits;
    } else {
      k = embed_tokens(
          mx::array(tokens.begin(), shape_of({1, rows}), mx::int32), position);
      if (paged && can_guess) {
        logits = run_guessed(k, true);
      } else {
        for (int i = 0; i < c.layers; ++i)
          layer_step(i, k);
        logits = output(k, true);
      }
    }
    pending.reset();
    best = mx::argmax(mx::reshape(logits, shape_of({rows, c.vocab})), 1);
    position += rows;
    std::vector<mx::array> work = results(k);
    work.push_back(greedy ? best : logits);
    if (!drafted && greedy) {
      // Drafting does not pay here: overlap plain steps as run() does.
      feed_draft(k, 1);
      if (waiting.size() < size_t(kMaxWaiting)) {
        work.push_back(waiting.back());
      } else {
        flush_draft();
        for (const mx::array &a : draft->state())
          work.push_back(a);
      }
      mx::async_eval(work);
      draft_next = window->should_draft();
      if (!draft_next)
        look_ahead(logits);
    }
    mx::eval(work);
    int hits = 0;
    for (int i = 0; i < rows; ++i) {
      const int t = greedy ? int(best.data<uint32_t>()[i])
                           : pick(logits.data<float>() + size_t(i) * size_t(c.vocab));
      next.push_back(t);
      if (i + 1 == rows || t != tokens[size_t(i) + 1])
        break;
      ++hits;
    }
    finish(k, hits + 1);
    position += hits + 1 - rows;
    if (drafted || !greedy)
      feed_draft(k, hits + 1);
    const auto end = Clock::now();
    window->observe(rows, hits, ms(proposed, end), ms(begin, proposed), drafted,
                    confidence);
    if (drafted || !greedy)
      draft_next = window->should_draft();
    ++spec_stats.steps;
    spec_stats.rounds += drafted;
    spec_stats.verified += uint64_t(rows - 1);
    spec_stats.accepted += uint64_t(hits);
    spec_stats.draft_seconds += ms(begin, proposed) / 1000;
    spec_stats.verify_seconds += ms(proposed, end) / 1000;
  }

  void run(const std::vector<int> &tokens, std::vector<float> &logits) {
    const int n = static_cast<int>(tokens.size());
    if (n == 0 || position + n > options.context_size)
      throw std::runtime_error("batch does not fit the context");
    for (const int id : tokens)
      if (id < 0 || id >= c.vocab)
        throw std::runtime_error("token id outside the vocabulary");

    std::vector<Chunk> chunks;
    mx::array result = empty_array();
    if (paged && can_guess && n == 1) {
      chunks.push_back(embed_tokens(
          mx::array(tokens.begin(), shape_of({1, 1}), mx::int32), position));
      result = run_guessed(chunks.back());
      feed_draft(chunks.back(), 1);
      position += 1;
      finish(chunks.back(), 1);
      logits.assign(result.data<float>(), result.data<float>() + c.vocab);
      return;
    }
    if (pending && n == 1 && pending->token.item<uint32_t>() == uint32_t(tokens[0])) {
      chunks.push_back(std::move(pending->chunk));
      result = pending->logits;
    } else {
      pending.reset();
      for (int at = 0; at < n; at += options.prefill_chunk) {
        const int count = std::min(options.prefill_chunk, n - at);
        chunks.push_back(embed_tokens(
            mx::array(tokens.begin() + at, shape_of({1, count}), mx::int32),
            position + at));
      }
      if (paged) {
        // Whole prompt through one layer at a time, so each layer's experts
        // are read once however long the prompt is.
        for (int i = 0; i < c.layers; ++i)
          for (Chunk &k : chunks) {
            layer_step(i, k);
            previous_step = k.h;
          }
        previous_step.reset();
      } else {
        for (Chunk &k : chunks) {
          for (int i = 0; i < c.layers; ++i)
            layer_step(i, k);
          if (&k != &chunks.back())
            mx::eval(results(k));
        }
      }
      for (const Chunk &k : chunks)
        feed_draft(k, k.count);
      if (draft && n > 1)
        flush_draft();
      result = output(chunks.back());
      if (!options.trace_dir.empty())
        chunks.back().trace.insert_or_assign("logits", result);
    }
    position += n;
    if (n > 1 || !options.lookahead || paged) {
      std::vector<mx::array> work{result};
      for (Chunk &k : chunks)
        for (mx::array &a : results(k))
          work.push_back(a);
      if (draft)
        for (const mx::array &a : draft->state())
          work.push_back(a);
      mx::eval(work);
    } else {
      mx::async_eval(result);
    }
    if (!draft)
      look_ahead(result);
    result.eval();
    for (const Chunk &k : chunks)
      finish(k, k.count);
    logits.assign(result.data<float>(), result.data<float>() + c.vocab);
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
    mx::set_cache_limit(64ull << 20);
    // Keep the resident weights from being compressed or swapped.
    if (impl_->plan.budget != 0 && mx::metal::is_available())
      mx::set_wired_limit(impl_->plan.budget);
    impl_->load_weights();
    if (!options.draft_path.empty()) {
      auto draft = std::make_unique<MlxDSpark>();
      draft->load(options.draft_path, options.context_size, impl_->c.hidden,
                  impl_->c.vocab, impl_->c.layers);
      spec::WindowPolicy::Options policy;
      policy.block = draft->block() + 1;
      policy.probe_max = kProbeMax;
      impl_->window = std::make_unique<spec::WindowPolicy>(policy);
      impl_->draft = std::move(draft);
    }
    impl_->reset();
    if (impl_->draft) {
      impl_->calibrate();
      impl_->reset();
    }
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

bool MlxMiniCpm5::step(int token, const MlxSamplingOptions &sampling,
                       std::vector<int> &next, std::string &error) {
  Impl &m = *impl_;
  // Close to the end of the context a whole block no longer fits.
  if (!m.draft || !m.options.trace_dir.empty() ||
      m.position + m.draft->block() + 2 > m.options.context_size)
    return MlxModel::step(token, sampling, next, error);
  try {
    if (token < 0 || token >= m.c.vocab)
      throw std::runtime_error("token id outside the vocabulary");
    m.speculate(token, sampling.temperature <= 0.0f,
                [&](const float *row) {
                  return sample(std::vector<float>(row, row + m.c.vocab), sampling);
                },
                next);
    return true;
  } catch (const std::exception &e) {
    error = e.what();
    return false;
  }
}

MlxModel::DraftStats MlxMiniCpm5::draft_stats() const {
  return impl_->spec_stats;
}

int MlxMiniCpm5::prefill_batch(int) const { return impl_->options.context_size; }

void MlxMiniCpm5::reset() { impl_->reset(); }

MlxModel::Stats MlxMiniCpm5::stats() const {
  Stats s;
  for (const auto &[bits, p] : impl_->pools) {
    (void)bits;
    s.expert_hits += p.cache->hits;
    s.expert_misses += p.cache->misses;
    s.expert_evictions += p.cache->evictions;
    s.resident_experts += p.cache->resident();
    s.resident_expert_bytes += p.cache->resident() * p.slot_bytes;
  }
  s.expert_load_seconds = s.expert_raw_seconds = impl_->read_seconds;
  return s;
}

bool MlxMiniCpm5::dump_usage(const std::string &path, std::string &error) const {
  std::ofstream out(path);
  for (size_t l = 0; l < impl_->usage.size(); ++l)
    for (size_t e = 0; e < impl_->usage[l].size(); ++e)
      if (const uint64_t n = impl_->usage[l][e]; n != 0)
        out << l << ' ' << e << ' ' << n << '\n';
  if (!out.flush()) {
    error = "cannot write usage file " + path;
    return false;
  }
  return true;
}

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
