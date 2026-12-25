#include "mlx_qwen4.hpp"

#include "mlx_delta_net.hpp"
#include "mlx_gguf.hpp"
#include "mlx_iq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>

namespace zeromoe::mlx {
namespace {

// Longer batches are not traced: 256 tokens would take 0.6 GB.
constexpr int kMaxTraced = 128;
constexpr size_t kWorkspaceBytes = 400ull << 20;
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
  mx::array gate = empty_array(), up = empty_array(), down = empty_array();
  IqType gate_type{}, up_type{}, down_type{};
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

  MlxQuantizedWeight out;
  mx::array router = empty_array(), shared_router = empty_array();
  MlxQuantizedWeight shared_gate, shared_up, shared_down;
  Experts experts;
};

struct Ngram {
  mx::array key = empty_array(), value = empty_array(), kernel = empty_array();
  mx::array norm_key = empty_array(), norm_query = empty_array(), norm_conv = empty_array();
  mx::array history = empty_array();
};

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
  MlxGguf main, second;
  const MlxGguf *ngram_file = nullptr;
  std::vector<Layer> layers;
  Ngram ngram;
  Mixer final_mixer;
  MlxQuantizedWeight head;
  MlxMemoryPlan plan;
  std::vector<int> eos;
  std::vector<int> tokens; // everything processed so far
  bool tracing = false;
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
    require(is_iq_type(main.type(name)), "expected an IQ1 or IQ2 matrix: " + name);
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
    const int wide = c.streams * c.hidden, inner = c.value_heads * c.state;
    const int qkv = 2 * c.key_heads * c.state + inner;
    layers.resize(size_t(c.layers));
    for (int i = 0; i < c.layers; ++i) {
      Layer &l = layers[size_t(i)];
      const std::string b = "blk." + std::to_string(i) + ".";
      l.attention_mixer = mixer(b + "hc_attn", true);
      l.ffn_mixer = mixer(b + "hc_ffn", true);
      l.recurrent = c.recurrent[size_t(i)] != 0;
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
      l.router = vec(b + "ffn_gate_inp.weight", {c.experts, c.hidden});
      l.shared_router = vec(b + "ffn_gate_inp_shexp.weight", {1, c.hidden});
      const int shared = main.shape(b + "ffn_up_shexp.weight").at(0);
      l.shared_gate = mat(b + "ffn_gate_shexp.weight", shared, c.hidden);
      l.shared_up = mat(b + "ffn_up_shexp.weight", shared, c.hidden);
      l.shared_down = mat(b + "ffn_down_shexp.weight", c.hidden, shared);
      Experts &e = l.experts;
      e.gate = experts(b + "ffn_gate_exps.weight", c.expert_ff, c.hidden, e.gate_type);
      e.up = experts(b + "ffn_up_exps.weight", c.expert_ff, c.hidden, e.up_type);
      e.down = experts(b + "ffn_down_exps.weight", c.hidden, c.expert_ff, e.down_type);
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
  void build_plan() {
    size_t available = 0;
    plan = memory_budget(options, available);
    for (const std::string &name : main.names()) {
      const bool used = name != "token_embd.weight" && name != kNgramTable &&
                        name.rfind("blk." + std::to_string(c.layers) + ".", 0) != 0;
      if (used)
        (name.find("_exps.") != std::string::npos ? plan.expert_bytes_on_disk
                                                  : plan.dense_bytes) += main.bytes(name);
    }
    // Two half floats per group of 32 take more room than GGUF's packed scales.
    plan.dense_bytes += plan.dense_bytes / 8;
    int full_layers = 0;
    for (int i = 0; i < c.layers; ++i)
      full_layers += !c.recurrent[size_t(i)];
    const size_t recurrent_layers = size_t(c.layers - full_layers);
    const size_t context = size_t(options.context_size);
    plan.state_bytes =
        size_t(full_layers) * context *
            (2 * size_t(c.kv_heads) * size_t(c.head_dim) * mx::size_of(kHalf) +
             (options.context_size > c.index_topk
                  ? size_t(c.index_dim) * 4 * size_t(c.pool + 1) / size_t(c.pool)
                  : 0)) +
        recurrent_layers * size_t(c.value_heads) * size_t(c.state) * size_t(c.state) * 4;
    plan.workspace_bytes = kWorkspaceBytes;
    const size_t need = plan.dense_bytes + plan.expert_bytes_on_disk + plan.state_bytes +
                        plan.workspace_bytes;
    const double gib = 1073741824.0;
    if (options.verbose)
      std::fprintf(stderr,
                   "[MLX] plan: dense %.2f GiB, state %.2f GiB, workspace %.2f GiB, "
                   "experts %.2f GiB; budget %.2f GiB, available %.1f GiB\n",
                   plan.dense_bytes / gib, plan.state_bytes / gib, plan.workspace_bytes / gib,
                   plan.expert_bytes_on_disk / gib, plan.budget / gib, available / gib);
    if (plan.budget != 0 && need > plan.budget) {
      char text[160];
      std::snprintf(text, sizeof text,
                    "the model needs %.2f GiB and the memory plan allows %.2f GiB", need / gib,
                    plan.budget / gib);
      throw std::runtime_error(text);
    }
  }
  static constexpr const char *kNgramTable = "per_layer_token_embd.weight";

  void reset() {
    tokens.clear();
    const int context = options.context_size;
    std::vector<mx::array> made;
    for (Layer &l : layers) {
      if (l.recurrent) {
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

  // Returns the block input [tokens, hidden] and, for blocks, how strongly each
  // stream takes the block's output.
  std::pair<mx::array, mx::array> mix(const mx::array &h, const Mixer &m) const {
    const int n = h.shape(0);
    const mx::array share(1.0f / float(c.streams));
    const mx::array x = grouped_norm(h, m.norm);
    const mx::array low =
        mx::multiply(full(product(mx::reshape(x, {n, c.streams * c.hidden}), m.down)), share);
    const mx::array gate = mx::reshape(full(product(silu(last(low, 0, c.low_rank)), m.up)),
                                       {n, c.streams, c.hidden});
    return {mx::multiply(mx::sum(mx::multiply(x, mx::sigmoid(gate)), 1), share),
            last(low, c.low_rank, low.shape(1))};
  }

  mx::array combine(const mx::array &h, const mx::array &out, const mx::array &inject) const {
    const mx::array w = mx::multiply(mx::sigmoid(inject), mx::array(2.0f));
    return mx::add(h, mx::multiply(mx::expand_dims(out, 1), mx::expand_dims(w, -1)));
  }

  // Depthwise causal convolution over history + x; keeps the new history.
  static mx::array convolve(const mx::array &x, const mx::array &kernel, int dilation,
                            mx::array &history) {
    const int n = x.shape(0), taps = kernel.shape(0);
    const mx::array all = mx::concatenate({history, x}, 0);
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
    const mx::array conv = silu(convolve(x, ngram.kernel, c.ngram, ngram.history));
    return mx::add(h, mx::add(gated, mx::reshape(conv, split)));
  }

  mx::array linear_attention(Layer &l, const mx::array &x) {
    const int n = x.shape(0), d = c.state;
    const int key_width = c.key_heads * d, qkv = l.kernel.shape(1);
    const mx::array mixed = full(product(x, l.qkvz));
    const mx::array ba = full(product(x, l.beta_alpha));
    const mx::array beta = mx::sigmoid(last(ba, 0, c.value_heads));
    const mx::array alpha = mx::add(last(ba, c.value_heads, 2 * c.value_heads), l.dt);
    const mx::array gate = mx::multiply(mx::logaddexp(alpha, mx::array(0.0f)), l.a);
    const mx::array y = silu(convolve(last(mixed, 0, qkv), l.kernel, 1, l.history));
    const auto unit = [&](const mx::array &a) {
      return mx::multiply(mx::fast::rms_norm(mx::reshape(a, {n, c.key_heads, d}),
                                             std::nullopt, c.eps / float(d)),
                          mx::array(1.0f / std::sqrt(float(d))));
    };
    const auto [out, state] = gated_delta_net(
        unit(last(y, 0, key_width)), unit(last(y, key_width, 2 * key_width)),
        mx::reshape(last(y, 2 * key_width, qkv), {n, c.value_heads, d}), gate, beta, l.state);
    l.state = state;
    const mx::array z = mx::reshape(last(mixed, qkv, mixed.shape(1)), {n, c.value_heads, d});
    return full(product(mx::reshape(mx::multiply(rms_norm(out, l.norm, c.eps),
                                                 mx::sigmoid(z)),
                                    {n, c.value_heads * d}),
                        l.out));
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
    const mx::array gated = mx::multiply(full(mx::transpose(mx::squeeze(out, 0), {1, 0, 2})),
                                         mx::sigmoid(last(qg, d, 2 * d)));
    return full(product(mx::reshape(gated, {n, c.heads * d}), l.out));
  }

  mx::array moe(int layer, const Layer &l, const mx::array &x) {
    const int n = x.shape(0), pairs = n * c.topk;
    const mx::array p = mx::softmax(mx::matmul(x, mx::transpose(l.router)), -1, true);
    const mx::array ids = last(mx::argpartition(mx::negative(p), c.topk - 1, -1), 0, c.topk);
    const mx::array picked = mx::take_along_axis(p, ids, -1);
    const mx::array weights = mx::divide(
        picked, mx::maximum(mx::sum(picked, -1, true), mx::array(1e-12f)));
    keep("ffn_moe_topk", layer, ids);
    const mx::array which = mx::reshape(mx::astype(ids, mx::uint32), {pairs});
    const mx::array pair = mx::arange(0, pairs, mx::uint32);
    const mx::array token = mx::floor_divide(pair, mx::array(uint32_t(c.topk)));
    const Experts &e = l.experts;
    const mx::array gate = iq_gather_mm(e.gate_type, e.gate, x, token, which);
    const mx::array up = iq_gather_mm(e.up_type, e.up, x, token, which);
    const mx::array out = iq_gather_mm(e.down_type, e.down, mx::multiply(silu(gate), up),
                                       pair, which);
    const mx::array routed =
        mx::sum(mx::multiply(mx::reshape(out, {n, c.topk, c.hidden}),
                             mx::expand_dims(weights, -1)), 1);
    const mx::array shared =
        full(product(mx::multiply(silu(product(x, l.shared_gate)), product(x, l.shared_up)),
                     l.shared_down));
    return mx::add(routed,
                   mx::multiply(shared, mx::sigmoid(mx::matmul(
                                            x, mx::transpose(l.shared_router)))));
  }

  void keep(const std::string &name, int layer, const mx::array &a) {
    if (tracing)
      trace.insert_or_assign(name + "-" + std::to_string(layer), a);
  }

  // One batch as a lazy graph; `all` returns the logits of every token.
  mx::array graph(int at, int n, bool all) {
    std::vector<int64_t> ids(tokens.begin() + at, tokens.begin() + at + n), hashed;
    for (int i = 0; i < n; ++i)
      ngram_rows(size_t(at + i), hashed);
    mx::array input = mx::array(mx::allocator::malloc(size_t(n) * size_t(c.hidden) * 4),
                                {n, c.hidden}, mx::float32);
    mx::array table = mx::array(mx::allocator::malloc(size_t(n) * size_t(c.hidden) * 4),
                                {n, c.hidden}, mx::float32);
    main.read_rows("token_embd.weight", ids, input.data<float>());
    ngram_file->read_rows(kNgramTable, hashed, table.data<float>());

    mx::array h = mx::broadcast_to(mx::expand_dims(input, 1), {n, c.streams, c.hidden});
    for (int i = 0; i < c.layers; ++i) {
      Layer &l = layers[size_t(i)];
      if (i == c.ple_layer)
        h = add_ngrams(h, table);
      {
        const auto [x, inject] = mix(h, l.attention_mixer);
        const mx::array out = l.recurrent ? linear_attention(l, x) : attention(l, x, at);
        keep("hc_mixed", i, x);
        keep(l.recurrent ? "linear_attn_out" : "attn_output", i, out);
        h = combine(h, out, inject);
      }
      const auto [x, inject] = mix(h, l.ffn_mixer);
      const mx::array out = moe(i, l, x);
      keep("ffn_out", i, out);
      h = combine(h, out, inject);
      keep("l_last", i, h);
    }
    if (!all)
      h = rows(h, n - 1, n);
    return full(product(mix(h, final_mixer).first, head));
  }

  void run(const std::vector<int> &batch, std::vector<float> &logits) {
    const int n = int(batch.size()), start = int(tokens.size());
    require(n > 0 && start + n <= options.context_size, "batch does not fit the context");
    for (const int id : batch)
      require(id >= 0 && id < c.vocab, "token id outside the vocabulary");
    tokens.insert(tokens.end(), batch.begin(), batch.end());
    for (int at = 0; at < n; at += options.prefill_chunk) {
      const int count = std::min(options.prefill_chunk, n - at);
      tracing = !options.trace_dir.empty() && count <= kMaxTraced;
      const mx::array out = graph(start + at, count, tracing);
      std::vector<mx::array> work;
      if (at + count == n || tracing)
        work.push_back(out);
      for (const Layer &l : layers) {
        if (l.recurrent)
          work.insert(work.end(), {l.history, l.state});
        else
          work.insert(work.end(), {l.keys, l.values, l.raw, l.pooled});
      }
      work.push_back(ngram.history);
      for (const auto &kv : trace)
        work.push_back(kv.second);
      mx::eval(work);
      if (tracing) {
        std::unordered_map<std::string, mx::array> file;
        for (const auto &[name, a] : trace)
          file.emplace(name, mx::contiguous(a));
        file.emplace("logits", out);
        mx::save_safetensors(options.trace_dir + "/" + std::to_string(start + at) +
                                 ".safetensors",
                             file);
        trace.clear();
      }
      if (at + count == n) {
        const mx::array row = mx::contiguous(rows(out, out.shape(0) - 1, out.shape(0)));
        mx::eval(row);
        logits.assign(row.data<float>(), row.data<float>() + c.vocab);
      }
    }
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
    mx::set_cache_limit(64ull << 20);
    // Otherwise macOS compresses and swaps the weights between uses.
    if (m.plan.budget != 0 && mx::metal::is_available())
      mx::set_wired_limit(std::min(m.plan.budget, m.plan.recommended_working_set));
    m.main.skip_file_cache();
    m.load_weights();
    m.reset();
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
