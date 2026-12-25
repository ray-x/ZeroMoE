#include "mlx_qwen4.hpp"

#include "mlx_delta_net.hpp"
#include "mlx_gguf.hpp"
#include "mlx_iq.hpp"
#include "mlx_parallel.hpp"
#include "mlx_qwen4_ops.hpp"
#include "mlx_slot_cache.hpp"
#include "mlx_usage.hpp"
#include "../../models/spec/window_policy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <future>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace zeromoe::mlx {
namespace {

// Longer batches are not traced: 256 tokens would take 0.6 GB.
constexpr int kMaxTraced = 100;
// Measured on an M3 with prompt batches of 128 tokens; larger ones take 2 MiB more
// per token. Guessing ahead keeps a second set of delta-net states, and more
// buffers when experts are read on demand.
constexpr size_t kWorkspaceBytes = 640ull << 20, kGuessBytes = 200ull << 20,
                 kPagedGuessBytes = 200ull << 20;
constexpr size_t kSmallMachineBudget = 10ull << 30;
constexpr const char *kFirst = "-00001-of-", *kSecond = "-00002-of-";

void require(bool ok, const std::string &what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Config {
  int layers, hidden, heads, kv_heads, head_dim, rope_dims, experts, topk, expert_ff;
  int conv, state, key_heads, value_heads;
  int streams, low_rank;
  int index_heads, index_dim, index_topk, pool;
  int ngram, heads_per_ngram, ple_dim, ple_conv, ple_layer, ple_eos;
  float eps, rope_base;
  int vocab = 0;
  std::vector<int> recurrent;
  std::vector<int64_t> multipliers, offsets, sizes;

  void load(const MlxGguf &g) {
    const std::string a = "qwen4exp.";
    require(g.text("general.architecture") == "qwen4exp",
            "GGUF architecture '" + g.text("general.architecture") +
                "' is not supported by the MLX backend");
    const auto number = [&](const std::string &key) {
      const double v = g.number(a + key, -1);
      require(v > 0, "GGUF value missing: " + a + key);
      return int(v);
    };
    layers = number("block_count") - int(g.number(a + "nextn_predict_layers", 0));
    hidden = number("embedding_length");
    heads = number("attention.head_count");
    kv_heads = number("attention.head_count_kv");
    head_dim = number("attention.key_length");
    rope_dims = number("rope.dimension_count");
    rope_base = float(g.number(a + "rope.freq_base", 0));
    eps = float(g.number(a + "attention.layer_norm_rms_epsilon", 0));
    experts = number("expert_count");
    topk = number("expert_used_count");
    expert_ff = number("expert_feed_forward_length");
    conv = number("ssm.conv_kernel");
    state = number("ssm.state_size");
    key_heads = number("ssm.group_count");
    value_heads = number("ssm.time_step_rank");
    streams = number("hyper_connection.count");
    low_rank = number("hyper_connection.low_rank");
    index_heads = number("attention.indexer.head_count");
    index_dim = number("attention.indexer.key_length");
    index_topk = number("attention.indexer.top_k");
    ngram = number("ple.ngram_size");
    heads_per_ngram = number("ple.heads_per_ngram");
    ple_dim = number("embedding_length_per_layer_input");
    ple_conv = number("ple.conv_kernel");
    ple_eos = number("ple.eos_token_id");
    recurrent = g.ints(a + "attention.recurrent_layers");
    multipliers = g.longs(a + "ple.layer_multipliers");
    offsets = g.longs(a + "ple.head_offsets");
    sizes = g.longs(a + "ple.head_vocab_sizes");
    const std::vector<int> ple = g.ints(a + "ple.layers");
    const std::vector<int> ratios = g.ints(a + "attention.compress_ratios");
    require(layers > 0 && rope_base > 0 && eps > 0 && topk < experts &&
                int(recurrent.size()) >= layers && int(ratios.size()) >= layers,
            "unsupported Qwen4 shape");
    require(ple.size() == 1 && ple[0] < layers && recurrent[size_t(ple[0])],
            "expected one n-gram layer, a recurrent one");
    ple_layer = ple[0];
    require(int(multipliers.size()) >= ngram && ngram >= 2 &&
                offsets.size() == size_t(ple_rows()) && sizes.size() == offsets.size() &&
                ple_rows() * ple_dim == hidden,
            "unsupported n-gram table");
    pool = 0;
    for (int i = 0; i < layers; ++i)
      if (!recurrent[size_t(i)]) {
        require(pool == 0 || pool == ratios[size_t(i)], "mixed index block sizes");
        pool = ratios[size_t(i)];
      }
    require(pool > 1 && index_topk % pool == 0, "unsupported index block size");
  }
  int ple_rows() const { return (ngram - 1) * heads_per_ngram; }
};

// Mixes the parallel residual streams into one block input.
struct Mixer {
  mx::array norm = empty_array(); // [streams, hidden]
  MlxQuantizedWeight down, up;
};

struct Experts {
  // IQ blocks as stored; the prediction block has 4-bit matrices instead.
  mx::array gate = empty_array(), up = empty_array(), down = empty_array();
  IqType gate_type{}, up_type{}, down_type{};
  std::optional<MlxQuantizedWeight> gate4, up4, down4;
};

// Room for some of the experts of all layers that store them the same way. The
// layers' `experts` are then this pool's arrays, indexed by slot.
struct Pool {
  Experts slots;
  std::vector<int> layers;
  std::array<size_t, 3> bytes{}; // of one expert: gate, up, down
  std::unique_ptr<SlotCache> cache;
};
constexpr const char *kExpertNames[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight",
                                         "ffn_down_exps.weight"};

// Tokens on their way through the layers.
struct Chunk {
  int at = 0, count = 0;
  mx::array h, table_rows;
  std::vector<mx::array> ids, before_ffn; // per layer, only while guessing
};

// A block's input and the logits that scale its output per stream.
struct Mixed {
  mx::array x, low;
};

// What it takes to redo a delta-net layer's state for fewer tokens.
struct Undo {
  mx::array state, history, mixed, heads, gate, beta;
};

struct Layer {
  Mixer attention_mixer, ffn_mixer;
  bool recurrent = false;
  // Full attention.
  MlxQuantizedWeight q, k, v;
  mx::array q_norm = empty_array(), k_norm = empty_array();
  mx::array index_q = empty_array(), index_k = empty_array();
  mx::array index_q_norm = empty_array(), index_k_norm = empty_array();
  mx::array keys = empty_array(), values = empty_array(); // [1, heads, context, dim]
  mx::array raw = empty_array(), pooled = empty_array();  // index keys
  // Gated delta net.
  MlxQuantizedWeight qkvz, beta_alpha;
  mx::array kernel = empty_array(), dt = empty_array(), a = empty_array();
  mx::array norm = empty_array();
  mx::array history = empty_array(), state = empty_array();
  std::optional<Undo> undo;

  MlxQuantizedWeight out;
  mx::array router = empty_array(); // [experts + 1, hidden], the shared expert last
  MlxQuantizedWeight shared_gate, shared_up, shared_down;
  Experts experts;
  Pool *pool = nullptr;
  mx::array slot_of = empty_array(); // [experts], written in place between passes
};

struct Ngram {
  mx::array key = empty_array(), value = empty_array(), kernel = empty_array();
  mx::array norm_key = empty_array(), norm_query = empty_array(), norm_conv = empty_array();
  mx::array history = empty_array();
  std::optional<mx::array> undo; // the old history and the new rows
};

// The multi-token prediction block: one full-attention layer that guesses the
// token after the next from the next one and the target's residual streams.
struct Predictor {
  mx::array embed_norm = empty_array(), stream_norm = empty_array();
  MlxQuantizedWeight join;
  Layer layer;
  Mixer mixer;
  int at = 0; // tokens in its cache
  // Residual streams of tokens at - 1 and later, [tokens, streams, hidden].
  mx::array waiting = empty_array();
  std::unique_ptr<spec::WindowPolicy> window;
  bool draft_next = true;
};
constexpr int kDrafts = 2;      // tokens guessed per pass
constexpr uint64_t kFreqBonus = 4;   // see SlotCache
constexpr int kGuessedLayers = 5;    // see run_group
constexpr int kPagedTokens = 1024;   // prompt tokens that go through a layer together
constexpr int kMaxWaiting = 32; // rows before the predictor's cache is brought up to date

// Dense products and the KV cache run in half precision, the residual streams,
// norms and routed experts in float32. float16 is closer to an all-float32 run
// than bfloat16.
const mx::Dtype kHalf = mx::float16;

mx::array product(const mx::array &x, const MlxQuantizedWeight &w) {
  return qmatmul(mx::astype(x, kHalf), w);
}
mx::array product(const mx::array &x, const mx::array &w) {
  return mx::matmul(mx::astype(x, kHalf), mx::transpose(w));
}
mx::array full(const mx::array &x) { return mx::astype(x, mx::float32); }

mx::array silu(const mx::array &x) { return mx::multiply(x, mx::sigmoid(x)); }

// Element-wise steps, fused into one GPU kernel each.
std::vector<mx::array> scaled_silu(const std::vector<mx::array> &in) {
  return {mx::astype(silu(mx::multiply(full(in[0]), in[1])), kHalf)};
}
std::vector<mx::array> gated_silu(const std::vector<mx::array> &in) {
  return {mx::multiply(silu(in[0]), in[1])};
}
std::vector<mx::array> output_gate(const std::vector<mx::array> &in) {
  return {mx::astype(mx::multiply(full(in[0]), mx::sigmoid(full(in[1]))), kHalf)};
}
std::vector<mx::array> decay_and_rate(const std::vector<mx::array> &in) {
  const mx::array alpha = mx::add(full(in[1]), in[2]);
  return {mx::sigmoid(full(in[0])),
          mx::multiply(mx::logaddexp(alpha, mx::array(0.0f)), in[3])};
}

mx::array rows(const mx::array &a, int from, int to) {
  mx::Shape lo(a.ndim(), 0), hi = a.shape();
  lo[0] = from;
  hi[0] = to;
  return mx::slice(a, lo, hi);
}

mx::array last(const mx::array &a, int from, int to) {
  mx::Shape lo(a.ndim(), 0), hi = a.shape();
  lo.back() = from;
  hi.back() = to;
  return mx::slice(a, lo, hi);
}

} // namespace

struct MlxQwen4::Impl {
  Config c;
  MlxSessionOptions options;
  Qwen4Ops ops{};
  MlxGguf main, second;
  const MlxGguf *ngram_file = nullptr;
  std::vector<Layer> layers;
  Ngram ngram;
  Mixer final_mixer;
  MlxQuantizedWeight head;
  std::optional<Predictor> predictor;
  DraftStats spec_stats;
  MlxMemoryPlan plan;
  std::vector<int> eos;
  std::vector<int> tokens; // everything processed so far
  bool paged = false;    // some experts are read when needed
  bool guessing = false; // the graph assumes that every expert is resident
  std::map<std::pair<uint32_t, uint32_t>, Pool> pools; // by gate and down type
  ExpertUsage usage; // counted only when experts are paged
  std::optional<mx::array> previous_step;
  double read_seconds = 0;
  bool tracing = false;
  bool undoable = false; // the next graph may have to forget its last tokens
  std::map<std::string, mx::array> trace;

  mx::array vec(const std::string &name, mx::Shape shape) const {
    const std::vector<int> s = main.shape(name);
    size_t n = 1, m = 1;
    for (const int d : s)
      n *= size_t(d);
    for (const auto d : shape)
      m *= size_t(d);
    require(n == m, "unexpected size of " + name);
    return mx::reshape(main.vector(name), std::move(shape));
  }
  mx::array half_matrix(const std::string &name, int out, int in) const {
    mx::array a = mx::astype(vec(name, {out, in}), kHalf);
    a.eval();
    return a;
  }
  MlxQuantizedWeight mat(const std::string &name, int out, int in) const {
    require(main.shape(name) == std::vector<int>{out, in}, "unexpected shape of " + name);
    return main.matrix(name, kHalf);
  }
  mx::array experts(const std::string &name, int out, int in, IqType &type) const {
    require(main.shape(name) == std::vector<int>{c.experts, out, in},
            "unexpected shape of " + name);
    require(is_iq_type(main.type(name)), "expected an IQ1, IQ2 or IQ3_XXS matrix: " + name);
    type = IqType(main.type(name));
    return main.blocks(name);
  }
  Mixer mixer(const std::string &base, bool inject) const {
    Mixer m;
    const int wide = c.streams * c.hidden;
    m.norm = vec(base + "_norm.weight", {c.streams, c.hidden});
    m.down = mat(base + (inject ? "_down_inject.weight" : "_down.weight"),
                 c.low_rank + (inject ? c.streams : 0), wide);
    m.up = mat(base + "_up.weight", wide, c.low_rank);
    return m;
  }

  void load_weights() {
    head = main.matrix("output.weight", kHalf);
    c.vocab = head.rows;
    require(main.shape("token_embd.weight") == std::vector<int>{c.vocab, c.hidden},
            "unexpected embedding shape");
    final_mixer = mixer("output_hc", false);
    layers.resize(size_t(c.layers));
    for (int i = 0; i < c.layers; ++i) {
      layers[size_t(i)].recurrent = c.recurrent[size_t(i)] != 0;
      load_layer(layers[size_t(i)], i);
    }
    const int wide = c.streams * c.hidden;
    if (paged)
      build_pools();
    if (predictor) {
      const std::string b = "blk." + std::to_string(c.layers) + ".nextn.";
      predictor->embed_norm = vec(b + "enorm.weight", {c.hidden});
      predictor->stream_norm = vec(b + "hnorm.weight", {wide});
      predictor->join = mat(b + "eh_proj.weight", c.hidden, 2 * c.hidden);
      predictor->mixer = mixer(b + "hc_head", false);
      load_layer(predictor->layer, c.layers);
    }
    const std::string b = "blk." + std::to_string(c.ple_layer) + ".ple_";
    ngram.key = half_matrix(b + "key.weight", wide, c.hidden);
    ngram.value = half_matrix(b + "value.weight", c.hidden, c.hidden);
    ngram.norm_key = vec(b + "norm_key.weight", {c.streams, c.hidden});
    ngram.norm_query = vec(b + "norm_query.weight", {c.streams, c.hidden});
    ngram.norm_conv = vec(b + "norm_conv.weight", {c.streams, c.hidden});
    ngram.kernel = mx::contiguous(mx::transpose(vec(b + "conv1d.weight", {wide, c.ple_conv})));
    mx::eval(ngram.kernel);

    ngram_file = main.has(kNgramTable) ? &main : &second;
    const std::vector<int> table = ngram_file->shape(kNgramTable);
    require(table.size() == 2 && table[1] == c.ple_dim &&
                table[0] >= c.offsets.back() + c.sizes.back(),
            "unexpected n-gram table shape");
  }
  void load_layer(Layer &l, int i) const {
    const int inner = c.value_heads * c.state, qkv = 2 * c.key_heads * c.state + inner;
    const std::string b = "blk." + std::to_string(i) + ".";
    l.attention_mixer = mixer(b + "hc_attn", true);
    l.ffn_mixer = mixer(b + "hc_ffn", true);
    if (l.recurrent) {
      l.qkvz = mat(b + "attn_qkv_gate.weight", qkv + inner, c.hidden);
      l.beta_alpha = mat(b + "ssm_beta_alpha.weight", 2 * c.value_heads, c.hidden);
      l.kernel = mx::contiguous(mx::transpose(vec(b + "ssm_conv1d.weight", {qkv, c.conv})));
      l.dt = vec(b + "ssm_dt.bias", {c.value_heads});
      l.a = vec(b + "ssm_a", {c.value_heads});
      l.norm = vec(b + "ssm_norm.weight", {c.state});
      l.out = mat(b + "ssm_out.weight", c.hidden, inner);
    } else {
      l.q = mat(b + "attn_q.weight", 2 * c.heads * c.head_dim, c.hidden);
      l.k = mat(b + "attn_k.weight", c.kv_heads * c.head_dim, c.hidden);
      l.v = mat(b + "attn_v.weight", c.kv_heads * c.head_dim, c.hidden);
      l.out = mat(b + "attn_output.weight", c.hidden, c.heads * c.head_dim);
      l.q_norm = vec(b + "attn_q_norm.weight", {c.head_dim});
      l.k_norm = vec(b + "attn_k_norm.weight", {c.head_dim});
      if (options.context_size > c.index_topk) {
        l.index_q = half_matrix(b + "indexer.q_proj.weight", c.index_heads * c.index_dim, c.hidden);
        l.index_k = half_matrix(b + "indexer.k_proj.weight", c.index_dim, c.hidden);
        l.index_q_norm = vec(b + "indexer.q_norm.weight", {c.index_dim});
        l.index_k_norm = vec(b + "indexer.k_norm.weight", {c.index_dim});
      }
    }
    l.router = mx::concatenate({vec(b + "ffn_gate_inp.weight", {c.experts, c.hidden}),
                                vec(b + "ffn_gate_inp_shexp.weight", {1, c.hidden})}, 0);
    l.router.eval();
    const int shared = main.shape(b + "ffn_up_shexp.weight").at(0);
    l.shared_gate = mat(b + "ffn_gate_shexp.weight", shared, c.hidden);
    l.shared_up = mat(b + "ffn_up_shexp.weight", shared, c.hidden);
    l.shared_down = mat(b + "ffn_down_shexp.weight", c.hidden, shared);
    if (paged && i < c.layers)
      return; // see build_pools
    Experts &e = l.experts;
    if (main.type(b + "ffn_up_exps.weight") == kQ4K) {
      const auto stack = [&](const char *name, int out, int in) {
        const std::string full_name = b + name;
        require(main.shape(full_name) == std::vector<int>{c.experts, out, in},
                "unexpected shape of " + full_name);
        MlxQuantizedWeight w = main.matrix(full_name, kHalf);
        for (mx::array *a : {&w.weight, &w.scales, &w.biases})
          *a = mx::reshape(*a, {c.experts, out, -1});
        return w;
      };
      e.gate4 = stack("ffn_gate_exps.weight", c.expert_ff, c.hidden);
      e.up4 = stack("ffn_up_exps.weight", c.expert_ff, c.hidden);
      e.down4 = stack("ffn_down_exps.weight", c.hidden, c.expert_ff);
      return;
    }
    e.gate = experts(b + "ffn_gate_exps.weight", c.expert_ff, c.hidden, e.gate_type);
    e.up = experts(b + "ffn_up_exps.weight", c.expert_ff, c.hidden, e.up_type);
    require(e.gate_type == e.up_type, "gate and up experts differ in type");
    e.down = experts(b + "ffn_down_exps.weight", c.hidden, c.expert_ff, e.down_type);
  }
  void build_plan() {
    size_t available = 0;
    plan = memory_budget(options, available);
    // A 16 GiB machine keeps the rest for other programs unless told otherwise.
    if (options.memory_bytes == 0 && plan.device_total <= 16ull << 30)
      plan.budget = std::min(plan.budget, kSmallMachineBudget);
    for (const std::string &name : main.names()) {
      const bool predicts = name.rfind("blk." + std::to_string(c.layers) + ".", 0) == 0;
      if (name == "token_embd.weight" || name == kNgramTable || (predicts && !predictor))
        continue;
      const size_t bytes = main.bytes(name);
      if (!predicts && name.find("_exps.") != std::string::npos)
        plan.expert_bytes_on_disk += bytes;
      else if (main.type(name) == kQ6K)
        plan.dense_bytes += bytes / 210 * 288; // held with 8 bits
      else // two half floats per group of 32 take more room than GGUF's packed scales
        plan.dense_bytes += bytes + bytes / 8;
    }
    int full_layers = 0;
    for (int i = 0; i < c.layers; ++i)
      full_layers += !c.recurrent[size_t(i)];
    const size_t recurrent_layers = size_t(c.layers - full_layers);
    full_layers += predictor.has_value();
    const size_t context = size_t(options.context_size);
    plan.state_bytes =
        size_t(full_layers) * context *
            (2 * size_t(c.kv_heads) * size_t(c.head_dim) * mx::size_of(kHalf) +
             (options.context_size > c.index_topk
                  ? size_t(c.index_dim) * 4 * size_t(c.pool + 1) / size_t(c.pool)
                  : 0)) +
        recurrent_layers * size_t(c.value_heads) * size_t(c.state) * size_t(c.state) * 4;
    plan.workspace_bytes = kWorkspaceBytes + (predictor ? kGuessBytes : 0) +
                           (size_t(std::max(0, options.prefill_chunk - 128)) << 21);
    const size_t need = plan.dense_bytes + plan.expert_bytes_on_disk + plan.state_bytes +
                        plan.workspace_bytes;
    const double gib = 1073741824.0;
    if (options.verbose)
      std::fprintf(stderr,
                   "[MLX] plan: dense %.2f GiB, state %.2f GiB, workspace %.2f GiB, "
                   "experts %.2f GiB; budget %.2f GiB, available %.1f GiB\n",
                   plan.dense_bytes / gib, plan.state_bytes / gib, plan.workspace_bytes / gib,
                   plan.expert_bytes_on_disk / gib, plan.budget / gib, available / gib);
    plan.expert_cache_bytes = plan.expert_bytes_on_disk;
    if (plan.budget == 0 || need <= plan.budget)
      return;
    paged = true;
    if (predictor)
      plan.workspace_bytes += kPagedGuessBytes;
    const size_t fixed = plan.dense_bytes + plan.state_bytes + plan.workspace_bytes;
    plan.expert_cache_bytes = plan.budget > fixed ? plan.budget - fixed : 0;
  }

  // Splits the expert memory over the layouts in proportion to their size.
  void build_pools() {
    for (int i = 0; i < c.layers; ++i) {
      const std::string b = "blk." + std::to_string(i) + ".";
      Pool &p = pools[{main.type(b + kExpertNames[0]), main.type(b + kExpertNames[2])}];
      p.layers.push_back(i);
      layers[size_t(i)].pool = &p;
      for (size_t k = 0; k < 3; ++k) {
        const std::string name = b + kExpertNames[k];
        const std::vector<int> want = k < 2 ? std::vector<int>{c.experts, c.expert_ff, c.hidden}
                                            : std::vector<int>{c.experts, c.hidden, c.expert_ff};
        require(main.shape(name) == want && is_iq_type(main.type(name)),
                "unexpected expert matrix " + name);
        p.bytes[k] = main.bytes(name) / size_t(c.experts);
      }
      require(p.bytes[0] == p.bytes[1] &&
                  main.type(b + kExpertNames[0]) == main.type(b + kExpertNames[1]),
              "gate and up experts differ in type");
    }
    const double share = double(plan.expert_cache_bytes) / double(plan.expert_bytes_on_disk);
    size_t least = 0, used = 0;
    for (auto &[types, p] : pools) {
      const size_t each = p.bytes[0] + p.bytes[1] + p.bytes[2], n = p.layers.size();
      // What one prompt batch can use in a layer, and one decoding pass in all.
      const size_t floor = std::max(size_t(c.experts), n * size_t(c.topk) * (kDrafts + 1));
      const size_t slots = std::max(floor, size_t(share * double(n * size_t(c.experts))));
      least += floor * each;
      used += slots * each;
      const auto room = [&](size_t bytes, int rows) {
        return mx::array(mx::allocator::malloc(slots * bytes),
                         shape_of({int64_t(slots), rows, int64_t(bytes / size_t(rows))}),
                         mx::uint8);
      };
      p.slots.gate = room(p.bytes[0], c.expert_ff);
      p.slots.up = room(p.bytes[1], c.expert_ff);
      p.slots.down = room(p.bytes[2], c.hidden);
      p.slots.gate_type = p.slots.up_type = IqType(types.first);
      p.slots.down_type = IqType(types.second);
      p.cache = std::make_unique<SlotCache>(
          int(slots), options.expert_evict_freq_bonus.value_or(kFreqBonus));
      for (const int i : p.layers) {
        layers[size_t(i)].experts = p.slots;
        layers[size_t(i)].slot_of = mx::array(mx::allocator::malloc(size_t(c.experts) * 4),
                                              {c.experts}, mx::uint32);
      }
    }
    if (least > plan.expert_cache_bytes) {
      char text[160];
      std::snprintf(text, sizeof text,
                    "the memory plan allows %.2f GiB; this model needs at least %.2f GiB",
                    double(plan.budget) / 1073741824.0,
                    double(plan.budget - plan.expert_cache_bytes + least) / 1073741824.0);
      throw std::runtime_error(text);
    }
    // Fill the room now, best with the experts a survey used most; what stays
    // unused is evicted first.
    usage.assign(size_t(c.layers), std::vector<uint64_t>(size_t(c.experts), 0));
    std::vector<Read> reads;
    if (!options.usage_file.empty())
      for (const auto &[i, e] : read_usage(options.usage_file, 0, c.layers, c.experts))
        if (const int slot = layers[size_t(i)].pool->cache->warm(i, e); slot >= 0)
          reads.push_back({i, e, slot});
    for (int e = 0; e < c.experts; ++e)
      for (int i = 0; i < c.layers; ++i)
        if (const int slot = layers[size_t(i)].pool->cache->warm(i, e); slot >= 0)
          reads.push_back({i, e, slot});
    read_experts(reads);
    read_seconds = 0;
    if (options.verbose)
      std::fprintf(stderr, "[MLX] room for %.0f%% of the experts, the rest is read on demand\n",
                   100.0 * double(used) / double(plan.expert_bytes_on_disk));
  }

  struct Read {
    int layer = 0, expert = 0, slot = 0;
  };
  // No graph that reads the pools may be pending.
  void read_experts(const std::vector<Read> &reads) {
    const auto begin = std::chrono::steady_clock::now();
    parallel_for(3 * reads.size(), 6, [&](size_t j) {
      const Read &r = reads[j / 3];
      Pool &p = *layers[size_t(r.layer)].pool;
      const size_t k = j % 3, bytes = p.bytes[k];
      mx::array &to = k == 0 ? p.slots.gate : k == 1 ? p.slots.up : p.slots.down;
      main.read_part("blk." + std::to_string(r.layer) + "." + kExpertNames[k],
                     size_t(r.expert) * bytes, bytes,
                     to.data<uint8_t>() + size_t(r.slot) * bytes);
    });
    read_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  }
  // An absent expert maps to slot 0: a wrong result that is found and redone.
  void refresh_slots(int i) {
    Layer &l = layers[size_t(i)];
    for (int e = 0; e < c.experts; ++e)
      l.slot_of.data<uint32_t>()[e] = uint32_t(std::max(0, l.pool->cache->find(i, e)));
  }
  void count_usage(int layer, const mx::array &ids) {
    for (size_t j = 0; j < ids.size(); ++j)
      ++usage[size_t(layer)][ids.data<uint32_t>()[j]];
  }
  std::vector<SlotCache::Use> uses_of(const mx::array &ids) const {
    std::vector<int> counts(size_t(c.experts), 0);
    for (size_t i = 0; i < ids.size(); ++i)
      ++counts[ids.data<uint32_t>()[i]];
    std::vector<SlotCache::Use> uses;
    for (int e = 0; e < c.experts; ++e)
      if (counts[size_t(e)] != 0)
        uses.push_back({e, counts[size_t(e)]});
    return uses;
  }

  static constexpr uint32_t kQ4K = 12, kQ6K = 14; // GGUF types
  static constexpr const char *kNgramTable = "per_layer_token_embd.weight";

  void reset() {
    tokens.clear();
    const int context = options.context_size;
    std::vector<mx::array> made;
    const auto clear = [&](Layer &l) {
      if (l.recurrent) {
        l.undo.reset();
        l.history = mx::zeros({c.conv - 1, l.kernel.shape(1)}, mx::float32);
        l.state = mx::zeros({c.value_heads, c.state, c.state}, mx::float32);
        made.insert(made.end(), {l.history, l.state});
      } else {
        l.keys = mx::zeros({1, c.kv_heads, context, c.head_dim}, kHalf);
        l.values = mx::zeros({1, c.kv_heads, context, c.head_dim}, kHalf);
        made.insert(made.end(), {l.keys, l.values});
        if (context > c.index_topk) {
          l.raw = mx::zeros({context, c.index_dim}, mx::float32);
          l.pooled = mx::zeros({context / c.pool, c.index_dim}, mx::float32);
          made.insert(made.end(), {l.raw, l.pooled});
        }
      }
    };
    for (Layer &l : layers)
      clear(l);
    if (predictor) {
      clear(predictor->layer);
      predictor->at = 0;
      predictor->waiting = mx::zeros({1, c.streams, c.hidden}, mx::float32);
      made.push_back(predictor->waiting);
      if (predictor->window)
        predictor->window->expect_change();
    }
    ngram.history = mx::zeros({(c.ple_conv - 1) * c.ngram, c.streams * c.hidden}, mx::float32);
    made.push_back(ngram.history);
    mx::eval(made);
  }

  // Table rows of the token at `at`: hashes of the last 2..n tokens.
  void ngram_rows(size_t at, std::vector<int64_t> &out) const {
    std::vector<uint64_t> window(size_t(c.ngram), uint64_t(c.ple_eos));
    window[0] = uint64_t(tokens[at]);
    // An earlier end-of-text token hides itself and everything before it.
    for (size_t s = 1; s < window.size() && s <= at && tokens[at - s] != c.ple_eos; ++s)
      window[s] = uint64_t(tokens[at - s]);
    uint64_t mixed = window[0] * uint64_t(c.multipliers[0]);
    size_t row = 0;
    for (size_t n = 1; n < window.size(); ++n) {
      mixed ^= window[n] * uint64_t(c.multipliers[n]);
      for (int h = 0; h < c.heads_per_ngram; ++h, ++row)
        out.push_back(int64_t(mixed % uint64_t(c.sizes[row])) + c.offsets[row]);
    }
  }

  mx::array grouped_norm(const mx::array &x, const mx::array &w) const {
    return mx::multiply(mx::fast::rms_norm(x, std::nullopt, c.eps), w);
  }

  Mixed mix(const mx::array &h, const Mixer &m) const {
    const mx::array x = ops.stream_norm(h, m.norm);
    const mx::array low = product(x, m.down);
    const mx::array gate = product(
        fused(scaled_silu, {last(low, 0, c.low_rank), mx::array(1.0f / float(c.streams))})[0],
        m.up);
    return {ops.stream_mean(x, gate), low};
  }

  // Depthwise causal convolution over history + x; keeps the new history.
  static mx::array convolve(const mx::array &x, const mx::array &kernel, int dilation,
                            mx::array &history, std::optional<mx::array> &undo) {
    const int n = x.shape(0), taps = kernel.shape(0);
    const mx::array all = mx::concatenate({history, x}, 0);
    undo = all;
    mx::array sum = mx::multiply(rows(all, 0, n), rows(kernel, 0, 1));
    for (int i = 1; i < taps; ++i)
      sum = mx::add(sum, mx::multiply(rows(all, i * dilation, i * dilation + n),
                                      rows(kernel, i, i + 1)));
    history = mx::contiguous(rows(all, n, all.shape(0)));
    return sum;
  }

  mx::array add_ngrams(const mx::array &h, const mx::array &embedded) {
    const int n = h.shape(0);
    const mx::Shape split{n, c.streams, c.hidden};
    const mx::array key = grouped_norm(
        mx::reshape(full(product(embedded, ngram.key)), split), ngram.norm_key);
    const mx::array value = full(product(embedded, ngram.value));
    const mx::array query = grouped_norm(h, ngram.norm_query);
    const mx::array s = mx::multiply(mx::sum(mx::multiply(key, query), -1, true),
                                     mx::array(1.0f / std::sqrt(float(c.hidden))));
    const mx::array size = mx::sqrt(mx::maximum(mx::abs(s), mx::array(1e-6f)));
    const mx::array gated = mx::multiply(mx::expand_dims(value, 1),
                                         mx::sigmoid(mx::multiply(mx::sign(s), size)));
    const mx::array x = mx::reshape(grouped_norm(gated, ngram.norm_conv),
                                    {n, c.streams * c.hidden});
    const mx::array conv = silu(convolve(x, ngram.kernel, c.ngram, ngram.history, ngram.undo));
    return mx::add(h, mx::add(gated, mx::reshape(conv, split)));
  }

  mx::array linear_attention(Layer &l, const mx::array &x) {
    const int n = x.shape(0), qkv = l.kernel.shape(1);
    const mx::array mixed = product(x, l.qkvz);
    const mx::array ba = product(x, l.beta_alpha);
    const auto rates = fused(decay_and_rate, {last(ba, 0, c.value_heads),
                                              last(ba, c.value_heads, 2 * c.value_heads),
                                              l.dt, l.a});
    const auto [heads, history] = ops.convolve(l.history, mixed, l.kernel);
    const auto [out, state] =
        gated_delta_net(heads, c.key_heads, rates[1], rates[0], l.state);
    if (undoable)
      l.undo = Undo{l.state, l.history, mixed, heads, rates[1], rates[0]};
    l.history = history;
    l.state = state;
    const mx::array z =
        mx::reshape(last(mixed, qkv, mixed.shape(1)), {n, c.value_heads, c.state});
    return product(mx::reshape(fused(output_gate, {rms_norm(out, l.norm, c.eps), z})[0],
                               {n, c.value_heads * c.state}),
                   l.out);
  }

  // [tokens, heads, dim] -> rotated [1, heads, tokens, dim].
  mx::array rotate(const mx::array &a, float step, int from) const {
    return mx::fast::rope(mx::expand_dims(mx::transpose(a, {1, 0, 2}), 0), c.rope_dims,
                          false, c.rope_base, step, from);
  }

  // Which cached cells each token may read, [tokens, cells]: the best-scoring
  // blocks of `pool` tokens plus the unfinished last block. Unset while every
  // block would be chosen anyway.
  std::optional<mx::array> select(Layer &l, const mx::array &x, int at) {
    if (options.context_size <= c.index_topk)
      return std::nullopt;
    const int n = x.shape(0), end = at + n;
    l.raw = mx::slice_update(l.raw, full(product(x, l.index_k)),
                             mx::Shape{at, 0}, mx::Shape{end, c.index_dim});
    const int first = at / c.pool, blocks = end / c.pool, best = c.index_topk / c.pool;
    if (blocks > first) {
      const mx::array members = mx::reshape(rows(l.raw, first * c.pool, blocks * c.pool),
                                            {blocks - first, c.pool, c.index_dim});
      const mx::array mean = mx::multiply(mx::sum(members, 1), mx::array(1.0f / float(c.pool)));
      // A block sits at the position of its first token.
      const mx::array key = rotate(mx::expand_dims(rms_norm(mean, l.index_k_norm, c.eps), 1),
                                   float(c.pool), first);
      l.pooled = mx::slice_update(l.pooled, mx::reshape(key, {blocks - first, c.index_dim}),
                                  mx::Shape{first, 0}, mx::Shape{blocks, c.index_dim});
    }
    if (blocks <= best)
      return std::nullopt;
    const mx::array q = rotate(
        rms_norm(mx::reshape(full(product(x, l.index_q)),
                             {n, c.index_heads, c.index_dim}),
                 l.index_q_norm, c.eps),
        1.0f, at);
    const mx::array hits = mx::squeeze(
        mx::matmul(q, mx::transpose(rows(l.pooled, 0, blocks))), 0); // [heads, n, blocks]
    const mx::array score = mx::multiply(mx::sum(mx::maximum(hits, mx::array(0.0f)), 0),
                                         mx::array(1.0f / std::sqrt(float(c.index_dim))));
    const mx::array position = mx::expand_dims(mx::arange(at, end, mx::int32), -1);
    const mx::array visible = mx::less(
        mx::add(mx::multiply(mx::arange(0, blocks, mx::int32), mx::array(c.pool)),
                mx::array(c.pool - 1)),
        mx::add(position, mx::array(1)));
    const mx::array order = mx::argpartition(
        mx::where(visible, mx::negative(score), mx::array(INFINITY)), best - 1, -1);
    const mx::array chosen = mx::logical_and(
        mx::put_along_axis(mx::zeros({n, blocks}, mx::bool_), last(order, 0, best),
                           mx::array(true), -1),
        visible);
    const mx::array cell = mx::arange(0, end, mx::int32);
    const mx::array tail_start = mx::multiply(
        mx::floor_divide(mx::add(position, mx::array(1)), mx::array(c.pool)), mx::array(c.pool));
    const mx::array tail = mx::logical_and(mx::greater_equal(cell, tail_start),
                                           mx::less_equal(cell, position));
    mx::array block_cells = mx::repeat(chosen, c.pool, -1);
    if (blocks * c.pool < end)
      block_cells = mx::concatenate(
          {block_cells, mx::zeros({n, end - blocks * c.pool}, mx::bool_)}, -1);
    return mx::logical_or(block_cells, tail);
  }

  mx::array attention(Layer &l, const mx::array &x, int at) {
    const int n = x.shape(0), d = c.head_dim, end = at + n;
    const std::optional<mx::array> chosen = select(l, x, at);
    const auto halved = [&](const mx::array &a, float step, int from) {
      return mx::astype(rotate(a, step, from), kHalf);
    };
    const mx::array qg = mx::reshape(full(product(x, l.q)), {n, c.heads, 2 * d});
    const mx::array q = halved(rms_norm(last(qg, 0, d), l.q_norm, c.eps), 1.0f, at);
    const mx::array k = halved(
        rms_norm(mx::reshape(full(product(x, l.k)), {n, c.kv_heads, d}), l.k_norm, c.eps), 1.0f, at);
    const mx::array v = mx::expand_dims(
        mx::transpose(mx::reshape(product(x, l.v), {n, c.kv_heads, d}), {1, 0, 2}), 0);
    const mx::Shape from{0, 0, at, 0}, to{1, c.kv_heads, end, d}, zero{0, 0, 0, 0};
    l.keys = mx::slice_update(l.keys, k, from, to);
    l.values = mx::slice_update(l.values, v, from, to);
    const mx::array out = scaled_attention(
        q, mx::slice(l.keys, zero, to), mx::slice(l.values, zero, to),
        1.0f / std::sqrt(float(d)), !chosen && n > 1 ? "causal" : "", chosen);
    const mx::array gated = fused(
        output_gate, {mx::transpose(mx::squeeze(out, 0), {1, 0, 2}), last(qg, d, 2 * d)})[0];
    return product(mx::reshape(gated, {n, c.heads * d}), l.out);
  }

  // The block's output, mixed into the streams `h`.
  mx::array moe(int layer, const Layer &l, const mx::array &h, const Mixed &in,
                Chunk *k = nullptr) {
    const mx::array &x = in.x;
    const int n = x.shape(0), pairs = n * c.topk;
    const Qwen4Ops::Route r =
        ops.route(mx::matmul(full(x), mx::transpose(l.router)));
    keep("ffn_moe_topk", layer, r.ids);
    const mx::array shared = product(
        fused(gated_silu, {product(x, l.shared_gate), product(x, l.shared_up)})[0],
        l.shared_down);
    if (l.experts.gate4) {
      const auto pick = [&](const mx::array &a, const MlxQuantizedWeight &w) {
        return mx::gather_qmm(a, w.weight, w.scales, w.biases, std::nullopt, r.ids, true,
                              w.group_size, w.bits, w.mode);
      };
      const mx::array each = mx::reshape(x, {n, 1, 1, c.hidden});
      const mx::array hidden = fused(gated_silu, {pick(each, *l.experts.gate4),
                                                  pick(each, *l.experts.up4)})[0];
      return ops.add_experts(h, mx::reshape(pick(hidden, *l.experts.down4), {pairs, c.hidden}),
                             r, shared, in.low);
    }
    mx::array ids = mx::reshape(r.ids, {pairs});
    if (paged) {
      const mx::array routes = mx::contiguous(ids);
      if (guessing) {
        k->ids.push_back(routes);
      } else {
        // Also completes the step before this one, which may belong to another
        // chunk, so that no pending graph reads a slot about to be overwritten.
        if (previous_step)
          mx::eval(routes, *previous_step);
        else
          mx::eval(routes);
        std::vector<Read> reads;
        for (const auto &[expert, slot] : l.pool->cache->acquire(layer, uses_of(routes)))
          reads.push_back({layer, expert, slot});
        read_experts(reads);
        refresh_slots(layer);
        count_usage(layer, routes);
      }
      ids = mx::take(l.slot_of, routes);
    }
    // Neighbours with the same expert share the decoding of its weights.
    const mx::array order =
        n == 1 ? mx::arange(0, pairs, mx::uint32) : mx::astype(mx::argsort(ids), mx::uint32);
    const mx::array which = n == 1 ? ids : mx::take(ids, order);
    const mx::array token = mx::floor_divide(order, mx::array(uint32_t(c.topk)));
    const Experts &e = l.experts;
    const mx::array hidden = iq_products(e.gate_type, e.gate, e.up, x, token, which, order);
    const mx::array routed =
        iq_products(e.down_type, e.down, std::nullopt, hidden, order, which, order);
    return ops.add_experts(h, routed, r, shared, in.low);
  }

  void keep(const std::string &name, int layer, const mx::array &a) {
    if (tracing)
      trace.insert_or_assign(name + "-" + std::to_string(layer), a);
  }

  // Rows of tokens at .. at + n - 1, read from the files.
  mx::array embed(int at, int n) const {
    return read(main, "token_embd.weight",
                std::vector<int64_t>(tokens.begin() + at, tokens.begin() + at + n), n);
  }
  mx::array ngrams(int at, int n) const {
    std::vector<int64_t> hashed;
    for (int i = 0; i < n; ++i)
      ngram_rows(size_t(at + i), hashed);
    return read(*ngram_file, kNgramTable, hashed, n);
  }
  mx::array read(const MlxGguf &file, const std::string &name,
                 const std::vector<int64_t> &which, int n) const {
    mx::array a(mx::allocator::malloc(size_t(n) * size_t(c.hidden) * 4), {n, c.hidden},
                mx::float32);
    file.read_rows(name, which, a.data<float>());
    return a;
  }

  Chunk chunk(const mx::array &embedded, const mx::array &table_rows, int at) const {
    const int n = embedded.shape(0);
    return {at, n,
            mx::contiguous(mx::broadcast_to(mx::expand_dims(embedded, 1),
                                            {n, c.streams, c.hidden})),
            table_rows, {}, {}};
  }

  // resume: attention of this layer is done, its experts have to run again.
  void layer_step(int i, Chunk &k, bool resume = false) {
    Layer &l = layers[size_t(i)];
    if (resume) {
      k.h = k.before_ffn[size_t(i)];
    } else {
      if (i == c.ple_layer)
        k.h = add_ngrams(k.h, k.table_rows);
      const Mixed a = mix(k.h, l.attention_mixer);
      const mx::array out = l.recurrent ? linear_attention(l, a.x) : attention(l, a.x, k.at);
      keep("hc_mixed", i, a.x);
      keep(l.recurrent ? "linear_attn_out" : "attn_output", i, out);
      k.h = ops.add(k.h, out, a.low);
    }
    if (guessing) {
      k.before_ffn.erase(k.before_ffn.begin() + i, k.before_ffn.end());
      k.before_ffn.push_back(k.h);
    }
    k.h = moe(i, l, k.h, mix(k.h, l.ffn_mixer), &k);
    keep("l_last", i, k.h);
  }

  // All layers for a few tokens. Returns the logits of every token; k.h holds
  // the residual streams after the last layer. Lazy unless experts are paged.
  mx::array pass(Chunk &k) {
    if (!paged) {
      for (int i = 0; i < c.layers; ++i)
        layer_step(i, k);
      return logits_of(k.h, final_mixer);
    }
    // Waiting for each layer's routes costs too many GPU round trips, so a group
    // of layers runs as if every expert were resident. The routes seen then name
    // nearly all missing experts of the group: read them together and repeat
    // from the first layer that missed. Everything before it is exact, so the
    // result is too.
    struct Guess {
      bool &flag;
      explicit Guess(bool &f) : flag(f) { flag = true; }
      ~Guess() { flag = false; }
    } guess(guessing);
    previous_step.reset();
    for (int begin = 0; begin < c.layers; begin += kGuessedLayers)
      run_group(begin, std::min(c.layers, begin + kGuessedLayers), k);
    return logits_of(k.h, final_mixer);
  }

  void run_group(int begin, int end, Chunk &k) {
    std::vector<std::pair<mx::array, mx::array>> old; // delta-net states before the pass
    for (int i = begin; i < end; ++i)
      old.emplace_back(layers[size_t(i)].history, layers[size_t(i)].state);
    const mx::array old_ngrams = ngram.history;
    int from = begin;
    for (bool first = true;; first = false) {
      for (int i = from; i < end; ++i)
        refresh_slots(i);
      for (int i = from; i < end; ++i)
        layer_step(i, k, !first && i == from);
      std::vector<mx::array> work{k.h, ngram.history};
      for (int i = from; i < end; ++i) {
        work.insert(work.end(), {k.ids[size_t(i)], k.before_ffn[size_t(i)]});
        add_state(layers[size_t(i)], work);
      }
      mx::eval(work);

      for (auto &kv : pools)
        kv.second.cache->begin_batch(first);
      std::vector<Read> reads;
      for (int i = from; i < end; ++i)
        for (const auto &[expert, slot] :
             layers[size_t(i)].pool->cache->add(i, uses_of(k.ids[size_t(i)])))
          reads.push_back({i, expert, slot});
      if (reads.empty()) {
        for (int i = begin; i < end; ++i)
          count_usage(i, k.ids[size_t(i)]);
        return;
      }
      read_experts(reads);
      from = reads.front().layer;
      for (int i = from + 1; i < end; ++i)
        if (Layer &l = layers[size_t(i)]; l.recurrent)
          std::tie(l.history, l.state) = old[size_t(i - begin)];
      if (from < c.ple_layer && c.ple_layer < end)
        ngram.history = old_ngrams;
      k.ids.erase(k.ids.begin() + from, k.ids.end());
    }
  }

  mx::array logits_of(const mx::array &h, const Mixer &m) const {
    return full(product(mix(h, m).x, head));
  }
  mx::array last_row(const mx::array &a) const { return rows(a, a.shape(0) - 1, a.shape(0)); }

  static void add_state(const Layer &l, std::vector<mx::array> &all) {
    if (l.recurrent)
      all.insert(all.end(), {l.history, l.state});
    else
      all.insert(all.end(), {l.keys, l.values, l.raw, l.pooled});
  }
  // Everything later batches read. Evaluated with each batch, so that no graph
  // grows across batches.
  std::vector<mx::array> state() const {
    std::vector<mx::array> all{ngram.history};
    for (const Layer &l : layers)
      add_state(l, all);
    if (predictor) {
      add_state(predictor->layer, all);
      all.push_back(predictor->waiting);
    }
    return all;
  }

  // Forgets all but the first `kept` tokens of the last batch, which ran with
  // `undoable`. Caches indexed by position need nothing.
  void keep_rows(int kept) {
    for (Layer &l : layers) {
      if (!l.recurrent)
        continue;
      const Undo &u = l.undo.value();
      l.state = gated_delta_net(rows(u.heads, 0, kept), c.key_heads, rows(u.gate, 0, kept),
                                rows(u.beta, 0, kept), u.state)
                    .second;
      const mx::array added = full(last(rows(u.mixed, 0, kept), 0, l.kernel.shape(1)));
      l.history = mx::contiguous(rows(mx::concatenate({u.history, added}, 0), kept,
                                      kept + c.conv - 1));
    }
    const int past = ngram.history.shape(0);
    ngram.history = mx::contiguous(rows(ngram.undo.value(), kept, kept + past));
  }

  // Runs the predictor on tokens at .. at + n - 1, each with the residual
  // streams `before` of the token in front of it. Returns its own streams of
  // the last token.
  mx::array predict(const mx::array &embedded, const mx::array &before, int at) {
    Predictor &p = *predictor;
    const int n = embedded.shape(0);
    const mx::array e = mx::broadcast_to(
        mx::expand_dims(rms_norm(embedded, p.embed_norm, c.eps), 1), before.shape());
    const mx::array s = mx::reshape(
        rms_norm(mx::reshape(before, {n, c.streams * c.hidden}), p.stream_norm, c.eps),
        before.shape());
    mx::array h = full(product(mx::concatenate({e, s}, -1), p.join));
    const Mixed a = mix(h, p.layer.attention_mixer);
    h = ops.add(h, attention(p.layer, a.x, at), a.low);
    h = last_row(h); // the others only fill the cache
    return moe(c.layers, p.layer, h, mix(h, p.layer.ffn_mixer));
  }

  // Adds the streams of new tokens; long runs go into the predictor's cache.
  void feed_predictor(const mx::array &h) {
    Predictor &p = *predictor;
    p.waiting = mx::concatenate({p.waiting, h}, 0);
    const int n = p.waiting.shape(0) - 1;
    if (n < kMaxWaiting)
      return;
    predict(embed(p.at, n), rows(p.waiting, 0, n), p.at);
    p.at += n;
    p.waiting = mx::contiguous(last_row(p.waiting));
  }

  void run(const std::vector<int> &batch, std::vector<float> &logits) {
    const int n = int(batch.size()), start = int(tokens.size());
    require(n > 0 && start + n <= options.context_size, "batch does not fit the context");
    for (const int id : batch)
      require(id >= 0 && id < c.vocab, "token id outside the vocabulary");
    tokens.insert(tokens.end(), batch.begin(), batch.end());
    undoable = false;
    if (paged && n > kDrafts + 1)
      run_by_layer(start, n, logits);
    else
      run_by_chunk(start, n, logits);
  }

  Chunk fetch(int at, int count) const {
    return chunk(embed(at, count), ngrams(at, count), at);
  }
  void write_trace(int at, const mx::array &scores) {
    std::unordered_map<std::string, mx::array> file;
    for (const auto &[name, a] : trace)
      file.emplace(name, mx::contiguous(a));
    file.emplace("logits", scores);
    mx::save_safetensors(options.trace_dir + "/" + std::to_string(at) + ".safetensors", file);
    trace.clear();
  }
  void copy_last(const mx::array &scores, std::vector<float> &logits) const {
    const mx::array row = mx::contiguous(last_row(scores));
    mx::eval(row);
    logits.assign(row.data<float>(), row.data<float>() + c.vocab);
  }

  void run_by_chunk(int start, int n, std::vector<float> &logits) {
    const auto size = [&](int at) { return std::min(options.prefill_chunk, n - at); };
    // The reader only fills host memory: MLX operations belong to this thread.
    using Rows = std::pair<mx::array, mx::array>;
    const auto rows_of = [this](int from, int count) {
      return Rows(embed(from, count), ngrams(from, count));
    };
    std::future<Rows> next;
    for (int at = 0; at < n; at += options.prefill_chunk) {
      const int count = size(at);
      tracing = !options.trace_dir.empty() && count <= kMaxTraced;
      const Rows in = next.valid() ? next.get() : rows_of(start + at, count);
      Chunk k = chunk(in.first, in.second, start + at);
      // The disk works on the next batch while the GPU computes this one.
      if (at + count < n)
        next = std::async(std::launch::async, rows_of, start + at + count, size(at + count));
      mx::array scores = empty_array();
      if (tracing || paged) {
        scores = pass(k);
      } else {
        for (int i = 0; i < c.layers; ++i)
          layer_step(i, k);
        scores = logits_of(last_row(k.h), final_mixer);
      }
      if (predictor)
        feed_predictor(k.h);
      std::vector<mx::array> work = state();
      if (at + count == n || tracing)
        work.push_back(scores);
      for (const auto &kv : trace)
        work.push_back(kv.second);
      mx::eval(work);
      if (tracing)
        write_trace(start + at, scores);
      if (at + count == n)
        copy_last(scores, logits);
    }
  }

  // With paged experts, many chunks go through one layer before the next layer
  // starts, so that a layer's experts are read once for all of them.
  void run_by_layer(int start, int n, std::vector<float> &logits) {
    tracing = false;
    for (int at = 0; at < n; at += kPagedTokens) {
      const int end = std::min(n, at + kPagedTokens);
      std::vector<Chunk> chunks;
      for (int from = at; from < end; from += options.prefill_chunk)
        chunks.push_back(fetch(start + from, std::min(options.prefill_chunk, end - from)));
      previous_step.reset();
      for (int i = 0; i < c.layers; ++i)
        for (Chunk &k : chunks) {
          layer_step(i, k);
          previous_step = k.h;
        }
      previous_step.reset();
      const mx::array scores = logits_of(last_row(chunks.back().h), final_mixer);
      if (predictor)
        for (const Chunk &k : chunks)
          feed_predictor(k.h);
      std::vector<mx::array> work = state();
      work.push_back(scores);
      mx::eval(work);
      if (end == n)
        copy_last(scores, logits);
    }
  }

  // Times passes of every size before the first prompt. The first pass of a size
  // also compiles Metal kernels, which would otherwise count against drafting.
  void calibrate() {
    constexpr int kAt = 16; // position of the trial passes
    if (kAt + kDrafts + 1 > options.context_size)
      return;
    using Clock = std::chrono::steady_clock;
    std::vector<int> sizes = predictor->window->sizes();
    sizes.insert(sizes.begin(), 1);
    // Paged passes depend on disk reads: only compile, and learn while running.
    for (int round = 0; round < (paged ? 1 : 3); ++round)
      for (const int count : sizes) {
        tokens.clear();
        for (int i = 0; i < kAt + count; ++i)
          tokens.push_back((1000 + 7919 * (i + count * round)) % c.vocab);
        const auto begin = Clock::now();
        undoable = count > 1;
        Chunk k = fetch(kAt, count);
        const mx::array scores = pass(k);
        std::vector<mx::array> work = state();
        work.push_back(mx::argmax(scores, -1));
        mx::eval(work);
        if (round > 0)
          predictor->window->observe(
              count, 0,
              std::chrono::duration<double, std::milli>(Clock::now() - begin).count(), 0.0,
              false, {});
        if (count > 1)
          keep_rows(1);
        work = state();
        work.push_back(logits_of(predict(embed(kAt, count), k.h, kAt), predictor->mixer));
        mx::eval(work);
      }
    if (options.verbose && !paged) {
      std::fprintf(stderr, "[MLX] draft: target pass");
      for (const int count : sizes)
        std::fprintf(stderr, " %d:%.0f", count, predictor->window->cost(count));
      std::fprintf(stderr, " (tokens:ms)\n");
    }
  }

  // One step with guesses: the target processes `token` together with what the
  // predictor expects to follow, and keeps the guesses it would have picked.
  template <class Pick>
  void speculate(int token, bool greedy, const Pick &pick, std::vector<int> &next) {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto begin = Clock::now();
    Predictor &p = *predictor;
    const int start = int(tokens.size());
    const bool drafted = p.draft_next;
    tokens.push_back(token);
    std::vector<float> confidence;
    int count = 1;
    // The disk looks up each token's n-gram rows while the GPU works on the next.
    std::vector<int64_t> hashed;
    std::vector<std::future<mx::array>> table;
    const auto look_up = [&](int at) {
      hashed.clear();
      ngram_rows(size_t(at), hashed);
      table.push_back(std::async(std::launch::async, [this, hashed] {
        return read(*ngram_file, kNgramTable, hashed, 1);
      }));
    };
    look_up(start);
    if (drafted) {
      mx::array h = predict(embed(p.at, start + 1 - p.at), p.waiting, p.at);
      for (int i = 0;; ++i) {
        const mx::array scores = logits_of(h, p.mixer);
        const mx::array best = mx::argmax(scores, -1);
        const mx::array sure = mx::exp(mx::subtract(mx::max(scores, -1),
                                                    mx::logsumexp(scores, -1)));
        const Layer &l = p.layer;
        mx::eval({best, sure, h, l.keys, l.values, l.raw, l.pooled});
        tokens.push_back(int(best.item<uint32_t>()));
        confidence.push_back(sure.item<float>());
        look_up(start + 1 + i);
        if (i + 1 == kDrafts)
          break;
        // Its own guess; the next real pass overwrites this cache row.
        h = predict(embed(start + 1 + i, 1), h, start + 1 + i);
      }
      p.at = start + 1;
      p.waiting = mx::zeros({0, c.streams, c.hidden}, mx::float32);
      count = p.window->choose(confidence);
      tokens.resize(size_t(start + count));
    }
    const auto proposed = Clock::now();

    std::vector<mx::array> table_rows;
    for (auto &row : table)
      table_rows.push_back(row.get());
    table_rows.erase(table_rows.begin() + count, table_rows.end());
    undoable = count > 1;
    Chunk k = chunk(embed(start, count), mx::concatenate(table_rows, 0), start);
    const mx::array scores = pass(k);
    const mx::array &h = k.h;
    const mx::array best = mx::argmax(scores, -1);
    std::vector<mx::array> work = state();
    work.insert(work.end(), {h, greedy ? best : scores});
    mx::eval(work);
    int hits = 0;
    for (int i = 0; i < count; ++i) {
      const int t = greedy ? int(best.data<uint32_t>()[i])
                           : pick(scores.data<float>() + size_t(i) * size_t(c.vocab));
      next.push_back(t);
      if (i + 1 == count || t != tokens[size_t(start + i + 1)])
        break;
      ++hits;
    }
    if (hits + 1 < count) {
      keep_rows(hits + 1);
      tokens.resize(size_t(start + hits + 1));
    }
    feed_predictor(rows(h, 0, hits + 1));
    const auto end = Clock::now();
    p.window->observe(count, hits, ms(proposed, end), ms(begin, proposed), drafted, confidence);
    p.draft_next = p.window->should_draft();
    ++spec_stats.steps;
    spec_stats.rounds += drafted;
    spec_stats.verified += uint64_t(count - 1);
    spec_stats.accepted += uint64_t(hits);
    spec_stats.draft_seconds += ms(begin, proposed) / 1000;
    spec_stats.verify_seconds += ms(proposed, end) / 1000;
  }
};

MlxQwen4::MlxQwen4() : impl_(std::make_unique<Impl>()) {}
MlxQwen4::~MlxQwen4() = default;

bool MlxQwen4::find(const std::string &path, std::string &file) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (fs::path(path).extension() == ".gguf") {
    file = path;
    return true;
  }
  int found = 0;
  if (!fs::exists(path + "/config.json", ec))
    for (const auto &entry : fs::directory_iterator(path, ec)) {
      const std::string name = entry.path().filename().string();
      if (entry.path().extension() == ".gguf" &&
          (name.find("-of-") == std::string::npos ||
           name.find(kFirst) != std::string::npos)) {
        file = entry.path().string();
        ++found;
      }
    }
  return found == 1;
}

bool MlxQwen4::load(const std::string &path, const MlxSessionOptions &options,
                    std::string &error) {
  try {
    Impl &m = *impl_;
    m.options = options;
    std::string file;
    require(find(path, file), "no single GGUF model in " + path);
    m.main.open(file);
    m.c.load(m.main);
    if (!options.draft_path.empty()) {
      require(options.draft_path == "mtp", "Qwen4 drafts with its own block: --draft mtp");
      require(m.main.has("blk." + std::to_string(m.c.layers) + ".nextn.eh_proj.weight"),
              "the file has no multi-token prediction block");
      m.predictor.emplace();
      spec::WindowPolicy::Options policy;
      policy.block = kDrafts + 1;
      policy.patient = true;
      m.predictor->window = std::make_unique<spec::WindowPolicy>(policy);
    }
    m.ops = {m.c.streams, m.c.hidden, m.c.key_heads, m.c.state, m.c.topk, m.c.eps};
    if (const auto at = file.rfind(kFirst); at != std::string::npos)
      m.second.open(std::string(file).replace(at, std::string(kFirst).size(), kSecond));
    const std::string t = "tokenizer.ggml.";
    require(m.main.text(t + "pre") == "qwen4", "unsupported tokenizer " + m.main.text(t + "pre"));
    if (!tokenizer_.load(m.main.strings(t + "tokens"), m.main.ints(t + "token_type"),
                         m.main.strings(t + "merges"), MlxPretokenizer::Qwen4, error))
      return false;
    m.eos = {int(m.main.number(t + "eos_token_id", -1)), m.c.ple_eos};
    if (!options.trace_dir.empty())
      std::filesystem::create_directories(options.trace_dir);
    m.build_plan();
    // Room to reuse the buffers of one pass in the next. With guesses the old
    // delta-net states stay alive for a pass, so their buffers alternate.
    mx::set_cache_limit((m.predictor ? 320ull : 64ull) << 20);
    // Otherwise macOS compresses and swaps the weights between uses.
    if (m.plan.budget != 0 && mx::metal::is_available())
      mx::set_wired_limit(std::min(m.plan.budget, m.plan.recommended_working_set));
    m.main.skip_file_cache();
    m.load_weights();
    m.reset();
    if (m.predictor) {
      m.calibrate();
      m.reset();
    }
    mx::clear_cache();
    if (options.verbose)
      std::fprintf(stderr, "[MLX] Qwen4: %d layers, %.2f GiB resident, context %d\n",
                   m.c.layers, double(mx::get_active_memory()) / 1073741824.0,
                   options.context_size);
    return true;
  } catch (const std::exception &e) {
    error = e.what();
    return false;
  }
}

bool MlxQwen4::forward(const std::vector<int> &tokens, std::vector<float> &logits,
                       std::string &error) {
  try {
    impl_->run(tokens, logits);
    return true;
  } catch (const std::exception &e) {
    error = e.what();
    return false;
  }
}

bool MlxQwen4::step(int token, const MlxSamplingOptions &sampling, std::vector<int> &next,
                    std::string &error) {
  Impl &m = *impl_;
  if (!m.predictor || !m.options.trace_dir.empty() || token < 0 || token >= m.c.vocab ||
      int(m.tokens.size()) + kDrafts + 1 > m.options.context_size)
    return MlxModel::step(token, sampling, next, error);
  try {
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

MlxModel::Stats MlxQwen4::stats() const {
  Stats s;
  for (const auto &kv : impl_->pools) {
    const Pool &p = kv.second;
    s.expert_hits += p.cache->hits;
    s.expert_misses += p.cache->misses;
    s.expert_evictions += p.cache->evictions;
    s.resident_experts += p.cache->resident();
    s.resident_expert_bytes += p.cache->resident() * (p.bytes[0] + p.bytes[1] + p.bytes[2]);
  }
  s.expert_load_seconds = impl_->read_seconds;
  return s;
}

MlxModel::DraftStats MlxQwen4::draft_stats() const { return impl_->spec_stats; }

bool MlxQwen4::dump_usage(const std::string &path, std::string &error) const {
  if (!impl_->paged) {
    error = "expert usage is only counted when experts are read on demand";
    return false;
  }
  return write_usage(path, impl_->usage, error);
}

int MlxQwen4::prefill_batch(int) const { return impl_->options.context_size; }

void MlxQwen4::reset() { impl_->reset(); }

bool MlxQwen4::is_eos(int id) const {
  return std::find(impl_->eos.begin(), impl_->eos.end(), id) != impl_->eos.end();
}

// One user turn as the file's chat template renders it.
std::vector<int> MlxQwen4::prompt_tokens(const std::string &text,
                                         const MlxPromptOptions &options) const {
  if (!options.chat)
    return tokenizer_.encode(text);
  std::string prompt = "<|im_start|>system\nReasoning effort is set to ";
  prompt += options.thinking ? "high" : "off";
  prompt += ".<|im_end|>\n";
  if (!options.system.empty())
    prompt += "<|im_start|>system\n" + options.system + "<|im_end|>\n";
  prompt += "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>";
  if (!options.thinking)
    prompt += "</think>";
  return tokenizer_.encode(prompt);
}

} // namespace zeromoe::mlx
