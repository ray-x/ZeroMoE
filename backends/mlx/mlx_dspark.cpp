#include "mlx_dspark.hpp"

#include "mlx_gguf.hpp"
#include "mlx_json.hpp"
#include "mlx_weights.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>

namespace zeromoe::mlx {
namespace {

mx::array lookup(const MlxQuantizedWeight &w, const mx::array &rows) {
  return mx::dequantize(mx::take(w.weight, rows, 0), mx::take(w.scales, rows, 0),
                        mx::take(w.biases, rows, 0), w.group_size, w.bits);
}

mx::array row_of(const mx::array &a, int i) { // row i as [1, n]
  return mx::slice(a, shape_of({i, 0}), shape_of({i + 1, a.shape(1)}));
}

bool is_gguf(const std::string &path) {
  return path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0;
}

} // namespace

size_t MlxDSpark::planned_bytes(const std::string &path) {
  namespace fs = std::filesystem;
  if (is_gguf(path))
    return size_t(fs::file_size(path));
  // 16-bit weights are stored as 4-bit codes with two bf16 per 32 weights.
  return size_t(fs::file_size(path + "/model.safetensors") / 16 * 5);
}

void MlxDSpark::load(const std::string &path, int context, int hidden, int vocab,
                     int target_layers) {
  auto require = [&](bool ok, const std::string &what) {
    if (!ok)
      throw std::runtime_error("draft " + path + ": " + what);
  };
  context_ = context;
  hidden_ = hidden;
  int layers = 0, inter = 0, width = 0;
  // Tensor access by safetensors name, whatever the container.
  std::function<mx::array(const std::string &)> vec;
  std::function<MlxQuantizedWeight(const std::string &)> mat;
  MlxGguf gguf;
  MlxTensorStore store;

  if (is_gguf(path)) {
    gguf.open(path);
    require(gguf.text("general.architecture") == "dflash", "not a DFlash/DSpark GGUF");
    auto num = [&](const char *key) {
      return gguf.number(std::string("dflash.") + key, 0);
    };
    layers = int(num("block_count"));
    width = int(num("embedding_length"));
    inter = int(num("feed_forward_length"));
    heads_ = int(num("attention.head_count"));
    kv_heads_ = int(num("attention.head_count_kv"));
    head_dim_ = int(num("attention.key_length"));
    theta_ = float(num("rope.freq_base"));
    eps_ = float(num("attention.layer_norm_rms_epsilon"));
    block_ = int(num("block_size"));
    mask_ = int(gguf.number("tokenizer.ggml.mask_token_id", -1));
    require(num("sample_from_anchor") != 0, "needs sample_from_anchor");
    // GGUF counts the embedding as hidden state 0.
    for (const int l : gguf.ints("dflash.target_layers"))
      taps_.push_back(l - 1);
    auto rename = [](const std::string &name) {
      static const std::pair<const char *, const char *> kNames[] = {
          {"input_layernorm", "attn_norm"},
          {"post_attention_layernorm", "ffn_norm"},
          {"self_attn.q_norm", "attn_q_norm"},
          {"self_attn.k_norm", "attn_k_norm"},
          {"self_attn.q_proj", "attn_q"},
          {"self_attn.k_proj", "attn_k"},
          {"self_attn.v_proj", "attn_v"},
          {"self_attn.o_proj", "attn_output"},
          {"mlp.gate_proj", "ffn_gate"},
          {"mlp.up_proj", "ffn_up"},
          {"mlp.down_proj", "ffn_down"},
          {"hidden_norm", "enc.output_norm"},
          {"markov_head.markov_w1", "markov_w1"},
          {"markov_head.markov_w2", "markov_w2"},
          {"confidence_head.proj", "conf_proj"}};
      if (name == "norm.weight")
        return std::string("output_norm.weight");
      std::string out = name;
      if (out.compare(0, 7, "layers.") == 0)
        out.replace(0, 7, "blk.");
      for (const auto &[from, to] : kNames)
        if (const size_t at = out.find(from); at != std::string::npos) {
          out.replace(at, std::string(from).size(), to);
          break;
        }
      return out;
    };
    vec = [&, rename](const std::string &n) { return gguf.vector(rename(n)); };
    mat = [&, rename](const std::string &n) { return gguf.matrix(rename(n)); };
  } else {
    std::ifstream in(path + "/config.json", std::ios::binary);
    require(bool(in), "cannot read config.json");
    const json::Value root =
        json::Parser(std::string((std::istreambuf_iterator<char>(in)), {})).parse();
    auto num = [&](const char *key) { return json::int_or(root.find(key), 0); };
    layers = num("num_hidden_layers");
    width = num("hidden_size");
    inter = num("intermediate_size");
    heads_ = num("num_attention_heads");
    kv_heads_ = num("num_key_value_heads");
    head_dim_ = num("head_dim");
    block_ = num("block_size");
    mask_ = json::int_or(root.find("mask_token_id"), -1);
    eps_ = json::float_or(root.find("rms_norm_eps"), 0);
    if (const json::Value *r = root.find("rope_parameters"))
      theta_ = json::float_or(r->find("rope_theta"), 0);
    if (const json::Value *t = root.find("target_layer_ids"))
      for (const int64_t l : json::int_array(t))
        taps_.push_back(int(l));
    std::string error;
    require(store.open(path, error), error);
    vec = [&](const std::string &n) {
      mx::array a = mx::astype(store.load(n), mx::float32);
      a.eval();
      return a;
    };
    mat = [&](const std::string &n) { return quantize_matrix(store.load(n), 32, 4); };
  }

  require(width == hidden, "hidden size differs from the target's");
  require(layers > 0 && inter > 0 && heads_ > 0 && kv_heads_ > 0 &&
              head_dim_ > 0 && eps_ > 0 && theta_ > 0 && block_ > 0 &&
              heads_ % kv_heads_ == 0,
          "invalid configuration");
  require(mask_ >= 0 && mask_ < vocab, "no mask token");
  require(!taps_.empty(), "no target layers");
  for (const int t : taps_)
    require(t >= 0 && t < target_layers, "target layer out of range");

  auto matrix = [&](const std::string &name, int out, int in) {
    MlxQuantizedWeight w = mat(name);
    require(w.rows == out && w.in_dims == in, "unexpected shape of " + name);
    return w;
  };
  auto vector = [&](const std::string &name, int n) {
    mx::array v = mx::astype(mx::flatten(vec(name)), mx::bfloat16);
    require(v.size() == size_t(n), "unexpected shape of " + name);
    v.eval();
    return v;
  };
  constexpr int kRank = 256;
  fuse_ = matrix("fc.weight", hidden, hidden * int(taps_.size()));
  fuse_norm_ = vector("hidden_norm.weight", hidden);
  norm_ = vector("norm.weight", hidden);
  markov_in_ = matrix("markov_head.markov_w1.weight", vocab, kRank);
  markov_out_ = matrix("markov_head.markov_w2.weight", vocab, kRank);
  confidence_ = mx::astype(vector("confidence_head.proj.weight", hidden + kRank),
                           mx::float32);
  confidence_bias_ = mx::astype(vector("confidence_head.proj.bias", 1), mx::float32);
  for (int i = 0; i < layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    Layer l;
    l.attn_norm = vector(p + "input_layernorm.weight", hidden);
    l.ffn_norm = vector(p + "post_attention_layernorm.weight", hidden);
    l.q_norm = vector(p + "self_attn.q_norm.weight", head_dim_);
    l.k_norm = vector(p + "self_attn.k_norm.weight", head_dim_);
    l.q = matrix(p + "self_attn.q_proj.weight", heads_ * head_dim_, hidden);
    l.k = matrix(p + "self_attn.k_proj.weight", kv_heads_ * head_dim_, hidden);
    l.v = matrix(p + "self_attn.v_proj.weight", kv_heads_ * head_dim_, hidden);
    l.o = matrix(p + "self_attn.o_proj.weight", hidden, heads_ * head_dim_);
    l.gate = matrix(p + "mlp.gate_proj.weight", inter, hidden);
    l.up = matrix(p + "mlp.up_proj.weight", inter, hidden);
    l.down = matrix(p + "mlp.down_proj.weight", hidden, inter);
    layers_.push_back(std::move(l));
  }
  reset();
}

void MlxDSpark::reset() {
  const mx::Shape shape = shape_of({1, kv_heads_, context_, head_dim_});
  std::vector<mx::array> made;
  for (Layer &l : layers_) {
    l.keys = mx::zeros(shape, mx::bfloat16);
    l.values = mx::zeros(shape, mx::bfloat16);
    made.push_back(l.keys);
    made.push_back(l.values);
  }
  mx::eval(made);
}

std::vector<mx::array> MlxDSpark::state() const {
  std::vector<mx::array> out;
  for (const Layer &l : layers_) {
    out.push_back(l.keys);
    out.push_back(l.values);
  }
  return out;
}

mx::array MlxDSpark::heads(const mx::array &x, int count) const {
  return mx::reshape(x, shape_of({1, x.shape(1), count, head_dim_}));
}

mx::array MlxDSpark::rope(const mx::array &x, int at) const {
  return mx::fast::rope(mx::transpose(x, {0, 2, 1, 3}), head_dim_, false, theta_,
                        1.0f, at);
}

void MlxDSpark::inject(const mx::array &taps, int at) {
  const mx::array x = rms_norm(qmatmul(taps, fuse_), fuse_norm_, eps_);
  const mx::Shape from = shape_of({0, 0, at, 0});
  const mx::Shape to = shape_of({1, kv_heads_, at + x.shape(1), head_dim_});
  for (Layer &l : layers_) {
    const mx::array k =
        rope(rms_norm(heads(qmatmul(x, l.k), kv_heads_), l.k_norm, eps_), at);
    const mx::array v =
        mx::transpose(heads(qmatmul(x, l.v), kv_heads_), {0, 2, 1, 3});
    l.keys = mx::slice_update(l.keys, k, from, to);
    l.values = mx::slice_update(l.values, v, from, to);
  }
}

MlxDSpark::Proposal MlxDSpark::propose(int anchor, int at,
                                       const MlxQuantizedWeight &embedding,
                                       const MlxQuantizedWeight &head) const {
  std::vector<int> ids(size_t(block_), mask_);
  ids[0] = anchor;
  mx::array h =
      lookup(embedding, mx::array(ids.begin(), shape_of({1, block_}), mx::int32));
  const mx::Shape zero = shape_of({0, 0, 0, 0});
  const mx::Shape end = shape_of({1, kv_heads_, at, head_dim_});
  for (const Layer &l : layers_) {
    const mx::array x = rms_norm(h, l.attn_norm, eps_);
    const mx::array q =
        rope(rms_norm(heads(qmatmul(x, l.q), heads_), l.q_norm, eps_), at);
    mx::array k =
        rope(rms_norm(heads(qmatmul(x, l.k), kv_heads_), l.k_norm, eps_), at);
    mx::array v = mx::transpose(heads(qmatmul(x, l.v), kv_heads_), {0, 2, 1, 3});
    // The block attends to all of the context and, both ways, to itself.
    k = mx::concatenate({mx::slice(l.keys, zero, end), k}, 2);
    v = mx::concatenate({mx::slice(l.values, zero, end), v}, 2);
    const mx::array a = mx::transpose(
        mx::fast::scaled_dot_product_attention(
            q, k, v, 1.0f / std::sqrt(float(head_dim_))), {0, 2, 1, 3});
    h = mx::add(h, qmatmul(mx::reshape(a, shape_of({1, block_, heads_ * head_dim_})),
                           l.o));
    const mx::array f = rms_norm(h, l.ffn_norm, eps_);
    const mx::array g = qmatmul(f, l.gate);
    h = mx::add(h, qmatmul(mx::multiply(mx::multiply(g, mx::sigmoid(g)),
                                        qmatmul(f, l.up)),
                           l.down));
  }
  h = mx::reshape(rms_norm(h, norm_, eps_), shape_of({block_, hidden_}));
  const mx::array base = mx::astype(qmatmul(h, head), mx::float32);
  const mx::array state = mx::astype(h, mx::float32);

  mx::array previous(anchor, mx::uint32);
  previous = mx::reshape(previous, shape_of({1}));
  std::vector<mx::array> tokens, confidence;
  for (int i = 0; i < block_; ++i) {
    const mx::array m = lookup(markov_in_, previous); // [1, rank]
    const mx::array logits =
        mx::add(row_of(base, i), mx::astype(qmatmul(m, markov_out_), mx::float32));
    confidence.push_back(mx::sigmoid(mx::add(
        mx::sum(mx::multiply(mx::concatenate({row_of(state, i),
                                              mx::astype(m, mx::float32)},
                                             1),
                             confidence_),
                1),
        confidence_bias_)));
    previous = mx::argmax(logits, 1);
    tokens.push_back(previous);
  }
  return {mx::concatenate(tokens, 0), mx::concatenate(confidence, 0)};
}

} // namespace zeromoe::mlx
