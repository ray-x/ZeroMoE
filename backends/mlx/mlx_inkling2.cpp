#include "mlx_inkling2.hpp"
#include "inkling2_decode_kernels.hpp"
#include "inkling2_flash_kernels.hpp"
#include "mlx_json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <deque>
#include <mutex>
#include <limits>
#include <list>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace zeromoe::mlx {
namespace {

constexpr float kUnitEps = 1e-6f;

void debug_check(const char *name, const mx::array &a);
// ModelOpt NVFP4 stores amax / (E4M3 max * E2M1 max).  The oQ checkpoint keeps
// the amax in `global_scale`, so the runtime applies amax / 2688 after the
// quantized matmul.
constexpr float kNvfp4Denominator = 448.0f * 6.0f;

float scalar_f32(const mx::array &a) {
  mx::eval(a);
  mx::synchronize();
  return a.item<float>();
}

mx::array scalar(float value, mx::Dtype dtype = mx::float32) {
  return mx::array(value, dtype);
}

mx::array unit_rms(const mx::array &x) {
  return mx::fast::rms_norm(x, std::nullopt, kUnitEps);
}

void debug_check(const char *name, const mx::array &a) {
  if (std::getenv("ZEROMOE_MLX_DEBUG") == nullptr)
    return;
  mx::array f = mx::astype(a, mx::float32);
  mx::eval(f);
  mx::synchronize();
  const float *p = f.data<float>();
  float lo = std::numeric_limits<float>::infinity();
  float hi = -std::numeric_limits<float>::infinity();
  size_t nan_count = 0;
  size_t inf_count = 0;
  for (size_t i = 0; i < f.size(); ++i) {
    const float v = p[i];
    if (std::isnan(v))
      ++nan_count;
    else if (std::isinf(v))
      ++inf_count;
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  std::fprintf(stderr,
               "[MLX-DBG] %s shape=%d dtype=%d min=%g max=%g nan=%zu inf=%zu\n",
               name, (int)a.ndim(), (int)a.dtype().val(), lo, hi, nan_count,
               inf_count);
}

mx::array transpose_last2(const mx::array &x) {
  std::vector<int> axes;
  for (int i = 0; i < static_cast<int>(x.ndim()); ++i)
    axes.push_back(i);
  std::swap(axes[axes.size() - 1], axes[axes.size() - 2]);
  return mx::transpose(x, axes);
}

// Weighted mixture over completed attention-residual blocks plus the current
// partial block.  This mirrors oMLX's `attn_res_mix` kernel: one threadgroup
// per token row, source/query dot products reduced in FP32, softmax over
// sources, then the weighted source sum.  The source list is fixed per
// (blocks, queries) shape, so the generated kernel is cached.
mx::array attn_res_mix(const std::vector<mx::array> &blocks,
                       const mx::array &partial, const mx::array &query,
                       int hidden) {
  struct Kernel {
    mx::fast::CustomKernelFunction fn;
  };
  static std::unordered_map<uint64_t, Kernel> kernels;
  const int nsrc = static_cast<int>(blocks.size()) + 1;
  const int nq = static_cast<int>(query.shape(0));
  const uint64_t key = (static_cast<uint64_t>(nsrc) << 32) |
                       static_cast<uint32_t>(nq);
  auto it = kernels.find(key);
  if (it == kernels.end()) {
    std::vector<std::string> srcs;
    std::string loads, dots, mix;
    for (int i = 0; i < nsrc; ++i) {
      const std::string name = i == nsrc - 1 ? "p" : ("b" + std::to_string(i));
      srcs.push_back(name);
      loads += "        float s" + std::to_string(i) + " = " + name +
               "[base + h];\n";
      dots += "        acc[" + std::to_string(i) + " * Q + qi] += s" +
              std::to_string(i) + " * qv;\n";
      if (i)
        mix += " + ";
      mix += "w[" + std::to_string(i) + " * Q + qi] * s" +
             std::to_string(i);
    }
    std::string source =
        "    constexpr uint NS = " + std::to_string(nsrc) + ";\n"
        "    uint row = threadgroup_position_in_grid.x;\n"
        "    uint tid = thread_position_in_threadgroup.x;\n"
        "    uint lane = thread_index_in_simdgroup;\n"
        "    uint sg = simdgroup_index_in_threadgroup;\n"
        "    size_t base = (size_t)row * H;\n"
        "    float acc[NS * Q];\n"
        "    for (uint i = 0; i < NS * Q; ++i) acc[i] = 0.0f;\n"
        "    for (uint h = tid; h < H; h += TG) {\n" + loads +
        "        for (uint qi = 0; qi < Q; ++qi) {\n"
        "            float qv = query[qi * H + h];\n" + dots +
        "        }\n"
        "    }\n"
        "    threadgroup float red[NS * Q][TG / 32];\n"
        "    for (uint i = 0; i < NS * Q; ++i) {\n"
        "        float v = simd_sum(acc[i]);\n"
        "        if (lane == 0) red[i][sg] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float w[NS * Q];\n"
        "    for (uint i = 0; i < NS * Q; ++i) {\n"
        "        float t = 0.0f;\n"
        "        for (uint j = 0; j < TG / 32; ++j) t += red[i][j];\n"
        "        w[i] = t * scale[0];\n"
        "    }\n"
        "    for (uint qi = 0; qi < Q; ++qi) {\n"
        "        float m = -INFINITY;\n"
        "        for (uint n = 0; n < NS; ++n) m = max(m, w[n * Q + qi]);\n"
        "        float z = 0.0f;\n"
        "        for (uint n = 0; n < NS; ++n) {\n"
        "            w[n * Q + qi] = metal::exp(w[n * Q + qi] - m);\n"
        "            z += w[n * Q + qi];\n"
        "        }\n"
        "        for (uint n = 0; n < NS; ++n) w[n * Q + qi] /= z;\n"
        "    }\n"
        "    for (uint h = tid; h < H; h += TG) {\n" + loads +
        "        for (uint qi = 0; qi < Q; ++qi) {\n"
        "            out[((size_t)row * Q + qi) * H + h] = " + mix + ";\n"
        "        }\n"
        "    }\n";
    std::vector<std::string> inputs = srcs;
    inputs.push_back("query");
    inputs.push_back("scale");
    Kernel kernel;
    kernel.fn = mx::fast::metal_kernel(
        "omlx_inkling2_attn_res_" + std::to_string(nsrc) + "_" +
            std::to_string(nq),
        inputs, {"out"}, source);
    it = kernels.emplace(key, std::move(kernel)).first;
  }
  const int rows = static_cast<int>(partial.shape(0) *
                                    partial.shape(1));
  std::vector<mx::array> inputs;
  inputs.reserve(static_cast<size_t>(nsrc) + 2);
  for (const auto &block : blocks)
    inputs.push_back(mx::astype(block, mx::float32));
  inputs.push_back(mx::astype(partial, mx::float32));
  inputs.push_back(mx::astype(query, mx::float32));
  inputs.push_back(mx::array(
      {1.0f / std::sqrt(static_cast<float>(hidden))}, mx::float32));
  auto result = it->second.fn(
      inputs,
      {shape_of({partial.shape(0), partial.shape(1), nq, hidden})},
      {mx::float32}, {rows * 256, 1, 1}, {256, 1, 1},
      {std::make_pair(std::string("H"), mx::fast::TemplateArg(hidden)),
       std::make_pair(std::string("Q"), mx::fast::TemplateArg(nq)),
       std::make_pair(std::string("TG"), mx::fast::TemplateArg(256))},
      std::nullopt, false, mx::StreamOrDevice{});
  return result[0];
}

// [N, B, L, H] controller blend.  down is [N, 2, H, rank] and
// gain_forget is [N, rank, 2H], both FP32.
mx::array mix_messages(const mx::array &x, const mx::array &message,
                       const mx::array &down, const mx::array &gain_forget,
                       int n, int batch, int length, int hidden) {
  mx::array z = mx::stack({unit_rms(x), unit_rms(message)}, 1);
  z = mx::astype(mx::astype(z, mx::bfloat16), mx::float32);
  z = mx::reshape(z, shape_of({2 * n, batch * length, hidden}));
  mx::array low = mx::matmul(z, mx::reshape(down, shape_of({2 * n, hidden,
                                                            down.shape(3)})));
  const int rank = static_cast<int>(down.shape(3));
  low = mx::reshape(low, shape_of({n, 2, batch * length, rank}));
  low = mx::sum(low, 1, false);
  low = mx::astype(mx::astype(low, mx::bfloat16), mx::float32);
  mx::array gates = mx::matmul(low, gain_forget);
  gates = mx::reshape(gates, shape_of({n, batch, length, 2 * hidden}));
  mx::array gain = mx::tanh(slice_axis(gates, 3, 0, hidden));
  mx::array forget = mx::tanh(slice_axis(gates, 3, hidden, 2 * hidden));
  return (scalar(1.0f) - forget) * x + gain * message;
}

mx::array l2_clip(const mx::array &x, const mx::array *scale, float threshold) {
  mx::array xf = mx::astype(x, mx::float32);
  if (scale)
    xf = xf * mx::astype(*scale, mx::float32);
  mx::array norm = mx::sqrt(mx::sum(mx::square(xf), -1, true));
  mx::array factor = mx::minimum(
      scalar(threshold) / (norm + scalar(1e-6f)), scalar(1.0f));
  return mx::astype(xf * factor, x.dtype());
}

mx::array softcapped_swiglu(const mx::array &gate, const mx::array &up,
                            float gate_cap, float up_cap) {
  // oMLX applies the NVFP4 tensor scale in the matmul output dtype first, then
  // evaluates the activation in float32. Cast here so callers can pass the
  // scaled bf16 tensors directly without an intervening float32 promotion.
  mx::array gf = mx::astype(gate, mx::float32);
  mx::array uf = mx::astype(up, mx::float32);
  mx::array g = mx::tanh(gf / scalar(gate_cap)) * scalar(gate_cap) *
                mx::sigmoid(gf);
  mx::array u = mx::tanh(uf / scalar(up_cap)) * scalar(up_cap);
  return g * u;
}

mx::array mask_bias(const mx::array &rel, const mx::array &proj,
                    int q_offset, int keys, int sliding, int rel_extent,
                    const mx::array &sink) {
  const int length = static_cast<int>(rel.shape(1));
  const int heads = static_cast<int>(rel.shape(2));
  (void)proj;
  mx::array rl = mx::transpose(rel, {0, 2, 1, 3});
  mx::array rows = mx::arange(0, length, 1);
  mx::array cols = mx::arange(0, keys, 1);
  mx::array dist = mx::reshape(rows, shape_of({length, 1})) +
                   mx::array(q_offset, mx::int32) -
                   mx::reshape(cols, shape_of({1, keys}));
  mx::array gathered_index =
      mx::clip(dist, mx::array(0, mx::int32), mx::array(rel_extent - 1, mx::int32));
  gathered_index =
      mx::broadcast_to(gathered_index, shape_of({1, heads, length, keys}));
  mx::array bias = mx::take_along_axis(rl, gathered_index, 3);
  bias = mx::where(mx::greater_equal(dist, mx::array(rel_extent, mx::int32)),
                   scalar(0.0f), bias);
  mx::array masked = mx::less(dist, mx::array(0, mx::int32));
  if (sliding > 0)
    masked = mx::logical_or(
        masked, mx::greater_equal(dist, mx::array(sliding, mx::int32)));
  masked = mx::broadcast_to(masked, shape_of({1, heads, length, keys}));
  mx::array mask =
      mx::where(masked, scalar(-1e30f, mx::bfloat16),
                mx::astype(bias, mx::bfloat16));
  return mx::concatenate({mask, mx::astype(sink, mx::bfloat16)}, 3);
}

} // namespace

struct LayerWeights {
  int index = 0;
  bool sliding = false;
  int heads = 0;
  int kv_heads = 0;
  int head_dim = 0;

  MlxQuantizedWeight in_proj;
  MlxQuantizedWeight q_proj;
  MlxQuantizedWeight k_proj;
  MlxQuantizedWeight v_proj;
  MlxQuantizedWeight o_proj;

  mx::array k_conv = empty_array();
  mx::array v_conv = empty_array();
  mx::array k_static = empty_array();
  mx::array v_static = empty_array();
  mx::array q_scale = empty_array();
  mx::array r_scale = empty_array();
  mx::array rel_proj = empty_array();
  mx::array attn_norm = empty_array();
  mx::array q_norm = empty_array();
  mx::array k_norm = empty_array();
  mx::array v_norm = empty_array();
  mx::array mlp_norm = empty_array();
  mx::array attn_conv = empty_array();
  mx::array mlp_conv = empty_array();
  mx::array attn_input_query = empty_array();
  mx::array mlp_input_query = empty_array();
  mx::array router_weight = empty_array();
  mx::array router_bias = empty_array();
  mx::array w13_global_scale = empty_array();
  mx::array w2_global_scale = empty_array();
  mx::array loop_down = empty_array();
  mx::array loop_gain_forget = empty_array();
  mx::array loop_message_query = empty_array();
};

struct ExpertWeights {
  // Fused [2F, packed] gate/up rows, interleaved gate0/up0/gate1/up1.
  MlxQuantizedWeight w13;
  MlxQuantizedWeight w2;
  float s13 = 1.0f;
  float s2 = 1.0f;
  size_t bytes = 0;
};

mx::Dtype expert_dtype(const std::string &name) {
  if (name == "U32")
    return mx::uint32;
  if (name == "U8")
    return mx::uint8;
  if (name == "BF16")
    return mx::bfloat16;
  if (name == "F16")
    return mx::float16;
  if (name == "F32")
    return mx::float32;
  throw std::runtime_error("expert store: unsupported dtype " + name);
}

// Compact per-expert records: one pread loads w13/scales/w2/scales/(biases)
// instead of five scattered safetensors rows.
class MlxExpertStore {
public:
  struct Component {
    uint64_t offset = 0;
    size_t bytes = 0;
    std::vector<int64_t> shape;
    std::string dtype;
  };
  struct Layer {
    uint64_t offset = 0;
    size_t record_size = 0;
    Component w13, s13, b13, w2, s2, b2, g13, g2;
    bool has_bias = false;
    bool nvfp4 = false;
  };

  ~MlxExpertStore() {
    if (fd_ >= 0)
      ::close(fd_);
  }

  bool open(const std::string &dir, std::string &error) {
    namespace fs = std::filesystem;
    const fs::path manifest = fs::path(dir) / "manifest.json";
    const fs::path data = fs::path(dir) / "experts.bin";
    std::ifstream in(manifest);
    if (!in) {
      error = "cannot read " + manifest.string();
      return false;
    }
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    try {
      json::Value root = json::Parser(text).parse();
      hidden_ = json::int_or(root.find("hidden"), 0);
      intermediate_ = json::int_or(root.find("intermediate"), 0);
      const json::Value *layers = root.find("layers");
      if (!layers || layers->type != json::Type::Array) {
        error = "expert store manifest has no layers";
        return false;
      }
      layers_.resize(layers->array_value.size());
      for (size_t i = 0; i < layers->array_value.size(); ++i) {
        const json::Value &entry = layers->array_value[i];
        Layer &layer = layers_[i];
        layer.offset = json::uint64_or(entry.find("offset"), 0);
        layer.record_size = static_cast<size_t>(
            json::int_or(entry.find("record_size"), 0));
        const json::Value *components = entry.find("components");
        if (!components || !components->is_object()) {
          error = "expert store layer has no components";
          return false;
        }
        auto read_component = [&](const char *name, Component &out) {
          const json::Value *c = components->find(name);
          if (!c)
            return;
          out.offset = json::uint64_or(c->find("offset"), 0);
          out.bytes = static_cast<size_t>(json::int_or(c->find("bytes"), 0));
          out.shape = json::int_array(c->find("shape"));
          const json::Value *dtype = c->find("dtype");
          if (dtype && dtype->type == json::Type::String)
            out.dtype = dtype->string_value;
        };
        read_component("w13", layer.w13);
        read_component("s13", layer.s13);
        read_component("b13", layer.b13);
        read_component("w2", layer.w2);
        read_component("s2", layer.s2);
        read_component("b2", layer.b2);
        read_component("g13", layer.g13);
        read_component("g2", layer.g2);
        layer.has_bias = layer.b13.bytes != 0;
        layer.nvfp4 = layer.g13.bytes != 0;
      }
    } catch (const std::exception &e) {
      error = std::string("expert store manifest: ") + e.what();
      return false;
    }
    fd_ = ::open(data.c_str(), O_RDONLY);
    if (fd_ < 0) {
      error = "cannot open " + data.string();
      return false;
    }
    return true;
  }

  size_t record_size(int layer_idx) const {
    return layers_.at(static_cast<size_t>(layer_idx)).record_size;
  }

  // Read raw expert records only. This is the I/O half of load_many and is
  // safe to call from the prefetch worker: it performs no MLX operations.
  std::vector<void *> read_records(int layer_idx,
                                   const std::vector<int> &expert_ids) const {
    const Layer &layer = layers_.at(static_cast<size_t>(layer_idx));
    std::vector<void *> records(expert_ids.size(), nullptr);
    std::atomic<size_t> next{0};
    const size_t workers =
        std::min<size_t>(16, std::max<size_t>(1, expert_ids.size()));
    std::atomic<bool> failed{false};
    auto worker = [&]() {
      for (;;) {
        const size_t i = next.fetch_add(1);
        if (i >= expert_ids.size() || failed.load())
          break;
        void *ptr = nullptr;
        if (::posix_memalign(&ptr, 64, layer.record_size) != 0 || !ptr) {
          failed.store(true);
          break;
        }
        size_t done = 0;
        const uint64_t offset =
            layer.offset +
            static_cast<uint64_t>(expert_ids[i]) * layer.record_size;
        while (done < layer.record_size) {
          const ssize_t n =
              ::pread(fd_, static_cast<uint8_t *>(ptr) + done,
                      layer.record_size - done,
                      static_cast<off_t>(offset + done));
          if (n > 0) {
            done += static_cast<size_t>(n);
          } else if (n < 0 && errno == EINTR) {
            continue;
          } else {
            failed.store(true);
            break;
          }
        }
        if (done != layer.record_size) {
          std::free(ptr);
          break;
        }
        records[i] = ptr;
      }
    };
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (size_t i = 0; i < workers; ++i)
      threads.emplace_back(worker);
    for (auto &t : threads)
      t.join();
    if (failed.load()) {
      for (void *p : records)
        std::free(p);
      throw std::runtime_error("expert store pread failed");
    }
    return records;
  }

  // Build MLX expert weights from raw records and free them. The main thread
  // calls this; the prefetch worker only ever uses read_records.
  std::vector<ExpertWeights> materialize(int layer_idx,
                                         const std::vector<int> &expert_ids,
                                         std::vector<void *> records) {
    const Layer &layer = layers_.at(static_cast<size_t>(layer_idx));
    if (records.size() != expert_ids.size())
      throw std::runtime_error("expert store record count mismatch");
    std::vector<mx::array> hosts;
    std::vector<mx::array> gpus;
    std::vector<ExpertWeights> out(expert_ids.size());
    // Each component is a 64-byte-aligned view into the record. A shared
    // owner keeps the single record alive until the last host view is
    // released, avoiding a per-component memcpy on the critical path.
    std::vector<std::shared_ptr<uint8_t>> owners(records.size());
    for (size_t i = 0; i < records.size(); ++i) {
      if (!records[i])
        throw std::runtime_error("expert store null record");
      owners[i] = std::shared_ptr<uint8_t>(
          static_cast<uint8_t *>(records[i]),
          [](uint8_t *p) { std::free(p); });
    }
    const size_t record_size = layer.record_size;
    for (size_t i = 0; i < expert_ids.size(); ++i) {
      uint8_t *record = owners[i].get();
      const auto &owner = owners[i];
      // One GPU upload per expert record, then typed zero-copy views.
      mx::array host(record, shape_of({static_cast<int64_t>(record_size)}),
                     mx::uint8, [owner](void *) {});
      hosts.push_back(host);
      mx::array gpu = mx::copy(host);
      gpus.push_back(gpu);
      auto component = [&](const Component &c) {
        if (c.bytes == 0)
          return empty_array();
        mx::array bytes = mx::slice(
            gpu, {static_cast<int>(c.offset)},
            {static_cast<int>(c.offset + c.bytes)}, {1});
        mx::array typed = mx::view(bytes, expert_dtype(c.dtype));
        return mx::reshape(typed, shape_of(c.shape));
      };
      mx::array w13 = component(layer.w13);
      mx::array s13 = component(layer.s13);
      mx::array b13 = component(layer.b13);
      mx::array w2 = component(layer.w2);
      mx::array s2 = component(layer.s2);
      mx::array b2 = component(layer.b2);
      out[i].w13 = MlxQuantizedWeight(w13, s13, b13, 2 * intermediate_,
                                      hidden_, 16, 4, "nvfp4");
      out[i].w2 = MlxQuantizedWeight(w2, s2, b2, hidden_, intermediate_, 16, 4,
                                     "nvfp4");
      if (layer.nvfp4) {
        out[i].s13 = *reinterpret_cast<float *>(record + layer.g13.offset) *
                     (1.0f / kNvfp4Denominator);
        out[i].s2 = *reinterpret_cast<float *>(record + layer.g2.offset) *
                    (1.0f / kNvfp4Denominator);
      } else {
        out[i].s13 = 1.0f;
        out[i].s2 = 1.0f;
      }
      out[i].bytes = w13.nbytes() + s13.nbytes() + b13.nbytes() +
                     w2.nbytes() + s2.nbytes() + b2.nbytes();
    }
    mx::eval(gpus);
    mx::synchronize();
    return out;
  }

  std::vector<ExpertWeights> load_many(int layer_idx,
                                        const std::vector<int> &expert_ids) {
    return materialize(layer_idx, expert_ids,
                       read_records(layer_idx, expert_ids));
  }

private:
  std::vector<Layer> layers_;
  int fd_ = -1;
  int hidden_ = 0;
  int intermediate_ = 0;
};

struct ExpertCache {
  const MlxTensorStore &store;
  const MlxConfig &config;
  MlxExpertStore *disk_store = nullptr;
  size_t capacity_bytes = 0;
  size_t resident_bytes = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t evictions = 0;
  double load_seconds = 0.0;
  double raw_seconds = 0.0;
  double copy_seconds = 0.0;

  // Recency + frequency (LFRU) eviction, matching the CUDA expert cache:
  // score = last_used + hit_count * freq_bonus_ticks. A frequently used expert
  // resists a burst of newer accesses than plain LRU would evict it for.
  struct Entry {
    ExpertWeights weights;
    uint64_t last_used = 0;
    uint64_t hit_count = 0;
  };
  std::unordered_map<uint64_t, Entry> entries;
  // Keys permanently excluded from eviction (CUDA ExpertLocation::pinned).
  std::unordered_set<uint64_t> pinned;
  // Prefetch staging: the worker reads raw 4.5 MiB records here; the main
  // thread materializes them without touching NVMe. Bounded so a slow token
  // cannot grow host memory without limit.
  struct Pending {
    void *ptr = nullptr;
    size_t bytes = 0;
  };
  std::mutex pending_mutex;
  std::unordered_map<uint64_t, Pending> pending;
  std::deque<uint64_t> pending_order;
  size_t pending_bytes = 0;
  size_t pending_limit = 256ull << 20;
  uint64_t prefetch_used = 0;
  uint64_t prefetch_dropped = 0;
  uint64_t prefetch_added = 0;
  uint64_t access_clock = 0;
  uint64_t freq_bonus = 64;
  int pin_threshold = 8;
  size_t pin_capacity = 1024;
  uint64_t pin_evictions = 0;
  bool pin_warned = false;
  // Match the CUDA cache: halve every hit count periodically so a once-hot
  // expert does not stay pinned after the routing pattern changes.
  static constexpr uint64_t kHitDecayInterval = 4096;
  uint64_t hits_since_decay = 0;

  ExpertCache(const MlxTensorStore &s, const MlxConfig &c, size_t capacity,
              MlxExpertStore *disk = nullptr, uint64_t bonus = 64,
              int pin_threshold_ = 8, size_t pin_capacity_ = 1024)
      : store(s), config(c), disk_store(disk), capacity_bytes(capacity),
        freq_bonus(bonus), pin_threshold(pin_threshold_),
        pin_capacity(pin_capacity_) {
    if (const char *v = std::getenv("ZEROMOE_MLX_EVICT_FREQ_BONUS"))
      freq_bonus = std::strtoull(v, nullptr, 10);
  }

  ~ExpertCache() {
    for (auto &[k, p] : pending) {
      (void)k;
      std::free(p.ptr);
    }
  }

  static uint64_t key(int layer, int expert) {
    return (static_cast<uint64_t>(layer) << 32) |
           static_cast<uint32_t>(expert);
  }

  uint64_t eviction_score(const Entry &e) const {
    return e.last_used + e.hit_count * freq_bonus;
  }

  void decay_hit_counts() {
    for (auto &[k, e] : entries) {
      (void)k;
      e.hit_count /= 2;
    }
    hits_since_decay = 0;
  }

  void pin_key(uint64_t k) {
    if (pinned.size() < pin_capacity)
      pinned.insert(k);
  }

  void touch(uint64_t k, Entry &e) {
    if (e.hit_count < UINT64_MAX)
      ++e.hit_count;
    e.last_used = ++access_clock;
    if (pin_threshold > 0 && e.hit_count >= (uint64_t)pin_threshold)
      pin_key(k);
    if (++hits_since_decay >= kHitDecayInterval)
      decay_hit_counts();
  }

  void pin(int layer, int expert) {
    const uint64_t k = key(layer, expert);
    if (entries.count(k))
      pin_key(k);
  }

  bool is_resident(int layer, int expert) const {
    return entries.count(key(layer, expert)) != 0;
  }

  void add_pending(int layer, int expert, void *record, size_t bytes) {
    if (!record)
      return;
    const uint64_t k = key(layer, expert);
    std::lock_guard<std::mutex> lock(pending_mutex);
    if (pending.count(k)) {
      std::free(record);
      return;
    }
    while (!pending_order.empty() && pending_bytes + bytes > pending_limit) {
      const uint64_t old = pending_order.front();
      pending_order.pop_front();
      auto it = pending.find(old);
      if (it == pending.end())
        continue;
      pending_bytes -= it->second.bytes;
      std::free(it->second.ptr);
      pending.erase(it);
      ++prefetch_dropped;
    }
    pending.emplace(k, Pending{record, bytes});
    pending_order.push_back(k);
    pending_bytes += bytes;
    ++prefetch_added;
  }

  bool take_pending(int layer, int expert, void *&record) {
    const uint64_t k = key(layer, expert);
    std::lock_guard<std::mutex> lock(pending_mutex);
    auto it = pending.find(k);
    if (it == pending.end())
      return false;
    record = it->second.ptr;
    pending_bytes -= it->second.bytes;
    pending.erase(it);
    for (size_t i = 0; i < pending_order.size(); ++i) {
      if (pending_order[i] == k) {
        pending_order.erase(pending_order.begin() + i);
        break;
      }
    }
    ++prefetch_used;
    return true;
  }

  void drop_pending(int layer, int expert) {
    const uint64_t k = key(layer, expert);
    std::lock_guard<std::mutex> lock(pending_mutex);
    auto it = pending.find(k);
    if (it == pending.end())
      return;
    pending_bytes -= it->second.bytes;
    std::free(it->second.ptr);
    pending.erase(it);
  }

  // Decode-time repin (CUDA expert_repin): let hot dynamic entries displace
  // the coldest pins of their own layer.
  void repin(int swaps, int min_hits) {
    if (swaps <= 0 || min_hits <= 0 || pinned.empty())
      return;
    std::unordered_map<int, std::vector<std::pair<uint64_t, Entry *>>> by_layer;
    for (auto &[k, e] : entries)
      by_layer[static_cast<int>(k >> 32)].push_back({k, &e});
    for (auto &[layer, vec] : by_layer) {
      (void)layer;
      std::vector<std::pair<uint64_t, Entry *>> hot;
      std::vector<std::pair<uint64_t, Entry *>> cold;
      for (auto &[k, e] : vec) {
        if (pinned.count(k)) {
          cold.push_back({k, e});
        } else if (e->hit_count >= (uint64_t)min_hits) {
          hot.push_back({k, e});
        }
      }
      if (hot.empty() || cold.empty())
        continue;
      std::sort(hot.begin(), hot.end(), [](const auto &a, const auto &b) {
        return a.second->hit_count > b.second->hit_count;
      });
      std::sort(cold.begin(), cold.end(), [](const auto &a, const auto &b) {
        return a.second->hit_count < b.second->hit_count;
      });
      const size_t n = std::min<size_t>(
          {static_cast<size_t>(swaps), hot.size(), cold.size()});
      for (size_t i = 0; i < n; ++i) {
        pinned.erase(cold[i].first);
        pinned.insert(hot[i].first);
      }
    }
  }

  // Smallest eviction_score among entries not in `keep`. Falls back to the
  // whole cache when every candidate is in use, so callers always progress.
  bool pick_victim(const std::unordered_set<uint64_t> *keep,
                   uint64_t &victim) {
    auto scan = [&](bool allow_pinned, bool respect_keep) {
      bool found = false;
      uint64_t best = 0;
      for (const auto &[k, e] : entries) {
        if (respect_keep && keep && keep->count(k))
          continue;
        const bool is_pinned = pinned.count(k) != 0;
        if (is_pinned && !allow_pinned)
          continue;
        const uint64_t score = eviction_score(e);
        if (!found || score < best) {
          found = true;
          best = score;
          victim = k;
        }
      }
      return found;
    };
    if (scan(false, true))
      return true;
    // All remaining candidates are pinned. Evict the coldest pin rather than
    // fail the load; the startup budget normally keeps dynamic slots free.
    if (scan(true, true)) {
      ++pin_evictions;
      if (!pin_warned) {
        pin_warned = true;
        std::fprintf(stderr,
                     "[MLX] expert cache: all evictable slots pinned; "
                     "evicting the coldest pin\n");
      }
      return true;
    }
    if (keep && scan(false, false))
      return true;
    return keep && scan(true, false);
  }

  std::vector<ExpertWeights> load_many(int layer,
                                        const std::vector<int> &expert_ids) {
    if (disk_store)
      return disk_store->load_many(layer, expert_ids);
    const std::string pre =
        "model.layers." + std::to_string(layer) + ".mlp.experts.";
    const int f = config.text.intermediate_size;
    const int h = config.text.hidden_size;
    const bool has_bias = store.has(pre + "w13.biases");
    const bool nvfp4 = store.has(pre + "w13.global_scale");
    struct RawParts {
      RawTensor w13, s13, w2, s2, b13, b2;
    };
    std::vector<RawParts> raw(expert_ids.size());
    std::atomic<size_t> next{0};
    const size_t workers =
        std::min<size_t>(32, std::max<size_t>(1, expert_ids.size()));
    auto worker = [&]() {
      for (;;) {
        const size_t i = next.fetch_add(1);
        if (i >= expert_ids.size())
          break;
        const int e = expert_ids[i];
        RawParts &p = raw[i];
        p.w13 = store.read_rows_raw(store.find(pre + "w13.weight")[0], e, e + 1);
        p.s13 = store.read_rows_raw(store.find(pre + "w13.scales")[0], e, e + 1);
        p.w2 = store.read_rows_raw(store.find(pre + "w2.weight")[0], e, e + 1);
        p.s2 = store.read_rows_raw(store.find(pre + "w2.scales")[0], e, e + 1);
        if (has_bias) {
          p.b13 = store.read_rows_raw(store.find(pre + "w13.biases")[0], e, e + 1);
          p.b2 = store.read_rows_raw(store.find(pre + "w2.biases")[0], e, e + 1);
        }
      }
    };
    const auto raw_start = std::chrono::steady_clock::now();
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (size_t i = 0; i < workers; ++i)
      threads.emplace_back(worker);
    for (auto &t : threads)
      t.join();
    const auto raw_end = std::chrono::steady_clock::now();

    std::vector<mx::array> hosts;
    std::vector<mx::array> gpus;
    hosts.reserve(expert_ids.size() * (has_bias ? 7 : 5));
    gpus.reserve(hosts.capacity());
    std::vector<ExpertWeights> out(expert_ids.size());
    std::vector<float> g13v(expert_ids.size()), g2v(expert_ids.size());
    for (size_t i = 0; i < expert_ids.size(); ++i) {
      RawParts &p = raw[i];
      const int packed13 = static_cast<int>(p.w13.shape[2]);
      const int groups13 = static_cast<int>(p.s13.shape[2]);
      const int packed2 = static_cast<int>(p.w2.shape[2]);
      const int groups2 = static_cast<int>(p.s2.shape[2]);
      mx::array h13 = store.to_array(std::move(p.w13));
      mx::array hs13 = store.to_array(std::move(p.s13));
      mx::array h2 = store.to_array(std::move(p.w2));
      mx::array hs2 = store.to_array(std::move(p.s2));
      hosts.push_back(h13);
      hosts.push_back(hs13);
      hosts.push_back(h2);
      hosts.push_back(hs2);
      mx::array g13 = mx::copy(h13);
      mx::array gs13 = mx::copy(hs13);
      mx::array g2 = mx::copy(h2);
      mx::array gs2 = mx::copy(hs2);
      gpus.push_back(g13);
      gpus.push_back(gs13);
      gpus.push_back(g2);
      gpus.push_back(gs2);
      mx::array b13 = empty_array();
      mx::array b2 = empty_array();
      if (has_bias) {
        b13 = store.to_array(std::move(p.b13));
        b2 = store.to_array(std::move(p.b2));
        hosts.push_back(b13);
        hosts.push_back(b2);
        gpus.push_back(mx::copy(b13));
        gpus.push_back(mx::copy(b2));
      }
      out[i].w13 = MlxQuantizedWeight(
          mx::reshape(g13, shape_of({2 * f, packed13})),
          mx::reshape(gs13, shape_of({2 * f, groups13})),
          has_bias ? mx::reshape(gpus[gpus.size() - 2],
                                 shape_of({2 * f, groups13}))
                   : empty_array(),
          2 * f, h, config.quant_for(pre + "w13.weight").group_size,
          config.quant_for(pre + "w13.weight").bits,
          config.quant_for(pre + "w13.weight").mode);
      out[i].w2 = MlxQuantizedWeight(
          mx::reshape(g2, shape_of({h, packed2})),
          mx::reshape(gs2, shape_of({h, groups2})),
          has_bias ? mx::reshape(gpus[gpus.size() - 1],
                                 shape_of({h, groups2}))
                   : empty_array(),
          h, f, config.quant_for(pre + "w2.weight").group_size,
          config.quant_for(pre + "w2.weight").bits,
          config.quant_for(pre + "w2.weight").mode);
      if (nvfp4) {
        RawTensor gs = store.read_rows_raw(
            store.find(pre + "w13.global_scale")[0], expert_ids[i],
            expert_ids[i] + 1);
        g13v[i] = *static_cast<float *>(gs.data) *
                  (1.0f / kNvfp4Denominator);
        RawTensor gs2 = store.read_rows_raw(
            store.find(pre + "w2.global_scale")[0], expert_ids[i],
            expert_ids[i] + 1);
        g2v[i] = *static_cast<float *>(gs2.data) *
                 (1.0f / kNvfp4Denominator);
      } else {
        g13v[i] = 1.0f;
        g2v[i] = 1.0f;
      }
      out[i].s13 = g13v[i];
      out[i].s2 = g2v[i];
      out[i].bytes = out[i].w13.weight.nbytes() + out[i].w13.scales.nbytes() +
                     out[i].w13.biases.nbytes() + out[i].w2.weight.nbytes() +
                     out[i].w2.scales.nbytes() + out[i].w2.biases.nbytes();
    }
    mx::eval(gpus);
    mx::synchronize();
    raw_seconds += std::chrono::duration<double>(raw_end - raw_start).count();
    copy_seconds += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - raw_end)
                        .count();
    return out;
  }

  std::vector<ExpertWeights> get_many(int layer,
                                       const std::vector<int> &expert_ids) {
    std::vector<ExpertWeights> out(expert_ids.size());
    std::vector<int> missing;
    std::vector<size_t> missing_pos;
    std::unordered_set<uint64_t> keep;
    for (size_t i = 0; i < expert_ids.size(); ++i) {
      const uint64_t k = key(layer, expert_ids[i]);
      auto it = entries.find(k);
      if (it != entries.end()) {
        ++hits;
        touch(k, it->second);
        out[i] = it->second.weights;
        keep.insert(k);
        drop_pending(layer, expert_ids[i]);
      } else {
        missing.push_back(expert_ids[i]);
        missing_pos.push_back(i);
      }
    }
    if (missing.empty())
      return out;
    misses += missing.size();
    const auto load_start = std::chrono::steady_clock::now();
    std::vector<ExpertWeights> loaded(missing.size());
    std::vector<int> read_ids;
    std::vector<size_t> read_pos;
    for (size_t j = 0; j < missing.size(); ++j) {
      void *record = nullptr;
      if (disk_store &&
          take_pending(layer, missing[j], record)) {
        auto one = disk_store->materialize(
            layer, std::vector<int>{missing[j]},
            std::vector<void *>{record});
        loaded[j] = std::move(one[0]);
      } else {
        read_ids.push_back(missing[j]);
        read_pos.push_back(j);
      }
    }
    if (!read_ids.empty()) {
      auto rest = load_many(layer, read_ids);
      for (size_t k = 0; k < rest.size(); ++k)
        loaded[read_pos[k]] = std::move(rest[k]);
    }
    load_seconds += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - load_start)
                        .count();
    size_t add = 0;
    for (const auto &w : loaded)
      add += w.bytes;
    while (!entries.empty() && resident_bytes + add > capacity_bytes) {
      uint64_t victim = 0;
      if (!pick_victim(&keep, victim))
        break;
      auto vit = entries.find(victim);
      if (vit == entries.end())
        break;
      resident_bytes -= vit->second.weights.bytes;
      pinned.erase(victim);
      entries.erase(vit);
      ++evictions;
    }
    for (size_t j = 0; j < missing.size(); ++j) {
      const uint64_t k = key(layer, missing[j]);
      resident_bytes += loaded[j].bytes;
      entries.emplace(k, Entry{std::move(loaded[j]), ++access_clock, 0});
      out[missing_pos[j]] = entries.find(k)->second.weights;
    }
    return out;
  }

  ExpertWeights load(int layer, int expert) const {
    ExpertWeights out;
    const std::string pre =
        "model.layers." + std::to_string(layer) + ".mlp.experts.";
    const int f = config.text.intermediate_size;
    const int h = config.text.hidden_size;

    const bool nvfp4 = store.has(pre + "w13.global_scale");
    const QuantSpec w13_spec = config.quant_for(pre + "w13.weight");
    const QuantSpec w2_spec = config.quant_for(pre + "w2.weight");

    auto w13_raw = store.load_rows(pre + "w13.weight", expert, expert + 1);
    auto s13_raw = store.load_rows(pre + "w13.scales", expert, expert + 1);
    auto w2_raw = store.load_rows(pre + "w2.weight", expert, expert + 1);
    auto s2_raw = store.load_rows(pre + "w2.scales", expert, expert + 1);
    const int packed13 = static_cast<int>(w13_raw.shape(2));
    const int groups13 = static_cast<int>(s13_raw.shape(2));
    const int packed2 = static_cast<int>(w2_raw.shape(2));
    const int groups2 = static_cast<int>(s2_raw.shape(2));
    w13_raw = mx::reshape(w13_raw, shape_of({2 * f, packed13}));
    s13_raw = mx::reshape(s13_raw, shape_of({2 * f, groups13}));
    w2_raw = mx::reshape(w2_raw, shape_of({h, packed2}));
    s2_raw = mx::reshape(s2_raw, shape_of({h, groups2}));

    mx::array b13 = empty_array();
    if (store.has(pre + "w13.biases")) {
      b13 = store.load_rows(pre + "w13.biases", expert, expert + 1);
      b13 = mx::reshape(b13, shape_of({2 * f, groups13}));
    }
    mx::array b2 = empty_array();
    if (store.has(pre + "w2.biases")) {
      b2 = store.load_rows(pre + "w2.biases", expert, expert + 1);
      b2 = mx::reshape(b2, shape_of({h, groups2}));
    }

    out.w13 = MlxQuantizedWeight(std::move(w13_raw), std::move(s13_raw),
                                 std::move(b13), 2 * f, h,
                                 w13_spec.group_size, w13_spec.bits,
                                 w13_spec.mode);
    out.w2 = MlxQuantizedWeight(std::move(w2_raw), std::move(s2_raw),
                                std::move(b2), h, f, w2_spec.group_size,
                                w2_spec.bits, w2_spec.mode);

    if (nvfp4) {
      out.s13 = scalar_f32(
                    store.load_rows(pre + "w13.global_scale", expert,
                                    expert + 1)) *
                (1.0f / kNvfp4Denominator);
      out.s2 = scalar_f32(
                   store.load_rows(pre + "w2.global_scale", expert,
                                   expert + 1)) *
               (1.0f / kNvfp4Denominator);
    } else {
      out.s13 = 1.0f;
      out.s2 = 1.0f;
    }
    out.bytes = out.w13.weight.nbytes() + out.w13.scales.nbytes() +
                out.w13.biases.nbytes() + out.w2.weight.nbytes() +
                out.w2.scales.nbytes() + out.w2.biases.nbytes();
    return out;
  }

  ExpertWeights &get(int layer, int expert) {
    const uint64_t k = key(layer, expert);
    auto it = entries.find(k);
    if (it != entries.end()) {
      ++hits;
      touch(k, it->second);
      return it->second.weights;
    }
    ++misses;
    const auto load_start = std::chrono::steady_clock::now();
    ExpertWeights loaded = load(layer, expert);
    load_seconds += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - load_start)
                        .count();
    const size_t needed = loaded.bytes;
    while (!entries.empty() && resident_bytes + needed > capacity_bytes) {
      uint64_t victim = 0;
      if (!pick_victim(nullptr, victim))
        break;
      auto vit = entries.find(victim);
      if (vit == entries.end())
        break;
      resident_bytes -= vit->second.weights.bytes;
      pinned.erase(victim);
      entries.erase(vit);
      ++evictions;
      mx::clear_cache();
    }
    Entry entry{std::move(loaded), ++access_clock, 0};
    resident_bytes += entry.weights.bytes;
    auto [pos, ok] = entries.emplace(k, std::move(entry));
    return pos->second.weights;
  }
};

struct KvState {
  mx::array keys = empty_array();
  mx::array values = empty_array();
  int offset = 0;
  int window = 0;
};

struct VisitState {
  KvState kv;
  std::array<mx::array, 4> conv{empty_array(), empty_array(), empty_array(),
                                empty_array()};
};

struct MlxInkling2::Impl {
  MlxTensorStore store;
  MlxConfig config;
  MlxSessionOptions options;
  MlxMemoryPlan plan;
  std::vector<LayerWeights> layers;
  std::vector<std::pair<int, int>> schedule;
  std::vector<VisitState> visits;
  std::unique_ptr<ExpertCache> experts;
  std::unique_ptr<MlxExpertStore> disk_store;
  double route_wait_seconds = 0.0;
  double host_dispatch_seconds = 0.0;
  std::unordered_map<uint64_t, uint64_t> usage_counts;

  // Expert I/O prefetch: the worker only reads raw records (no MLX calls);
  // the main thread materializes them from the bounded staging buffer.
  std::vector<std::vector<int>> last_routes;
  int current_visit = -1;
  std::thread prefetch_thread;
  std::mutex prefetch_mutex;
  std::condition_variable prefetch_cv;
  std::deque<std::pair<int, std::vector<int>>> prefetch_queue;
  bool prefetch_stop = false;
  std::atomic<uint64_t> prefetch_jobs{0};
  std::atomic<uint64_t> prefetch_ns{0};

  ~Impl() { stop_prefetch(); }

  void start_prefetch() {
    if (!options.expert_prefetch || !disk_store)
      return;
    prefetch_thread = std::thread([this] {
      for (;;) {
        std::pair<int, std::vector<int>> job;
        {
          std::unique_lock<std::mutex> lock(prefetch_mutex);
          prefetch_cv.wait(lock, [&] {
            return prefetch_stop || !prefetch_queue.empty();
          });
          if (prefetch_stop && prefetch_queue.empty())
            return;
          job = std::move(prefetch_queue.front());
          prefetch_queue.pop_front();
        }
        const auto start = std::chrono::steady_clock::now();
        try {
          auto records = disk_store->read_records(job.first, job.second);
          const size_t bytes = disk_store->record_size(job.first);
          for (size_t i = 0; i < job.second.size(); ++i)
            experts->add_pending(job.first, job.second[i], records[i], bytes);
        } catch (const std::exception &) {
          // Prefetch is a hint; the demand path retries synchronously.
        }
        prefetch_ns.fetch_add(
            static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start)
                    .count()),
            std::memory_order_relaxed);
        prefetch_jobs.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  void stop_prefetch() {
    {
      std::lock_guard<std::mutex> lock(prefetch_mutex);
      prefetch_stop = true;
    }
    prefetch_cv.notify_all();
    if (prefetch_thread.joinable())
      prefetch_thread.join();
  }

  void enqueue_prefetch(int layer, const std::vector<int> &ids) {
    if (!options.expert_prefetch || !disk_store || ids.empty())
      return;
    std::vector<int> missing;
    for (int expert : ids)
      if (!experts->is_resident(layer, expert))
        missing.push_back(expert);
    if (missing.empty())
      return;
    {
      std::lock_guard<std::mutex> lock(prefetch_mutex);
      if (prefetch_stop || prefetch_queue.size() >= 16)
        return;
      prefetch_queue.emplace_back(layer, std::move(missing));
    }
    prefetch_cv.notify_one();
  }

  mx::array embed_weight = empty_array();
  mx::array embed_scales = empty_array();
  mx::array embed_biases = empty_array();
  mx::array embed_norm = empty_array();
  mx::array final_query = empty_array();
  mx::array final_norm = empty_array();
  MlxQuantizedWeight lm_head;

  int position = 0;
  size_t dense_bytes = 0;
  size_t expert_bytes_on_disk = 0;

  MlxQuantizedWeight load_quant(const std::string &base) const {
    return store.load_quantized(base, config);
  }

  void load_layer(int index) {
    LayerWeights lw;
    lw.index = index;
    lw.sliding = config.text.is_sliding(index);
    lw.heads = lw.sliding ? config.text.swa_num_attention_heads
                          : config.text.num_attention_heads;
    lw.kv_heads = lw.sliding ? config.text.swa_num_key_value_heads
                             : config.text.num_key_value_heads;
    lw.head_dim = lw.sliding ? config.text.swa_head_dim : config.text.head_dim;
    const std::string p = "model.layers." + std::to_string(index) + ".";
    if (lw.sliding) {
      lw.in_proj = load_quant(p + "attn.in_proj");
      lw.k_conv = store.load(p + "attn.k_conv");
      lw.v_conv = store.load(p + "attn.v_conv");
      lw.attn_norm = store.load(p + "attn_norm.weight");
    } else {
      lw.q_proj = load_quant(p + "attn.q_proj");
      lw.k_proj = load_quant(p + "attn.k_proj");
      lw.v_proj = load_quant(p + "attn.v_proj");
      lw.k_static = store.load(p + "attn.k_static");
      lw.v_static = store.load(p + "attn.v_static");
      lw.q_norm = store.load(p + "q_input_norm.weight");
      lw.k_norm = store.load(p + "k_input_norm.weight");
      lw.v_norm = store.load(p + "v_input_norm.weight");
    }
    lw.o_proj = load_quant(p + "attn.o_proj");
    lw.q_scale = store.load(p + "attn.q_scale");
    lw.r_scale = store.load(p + "attn.r_scale");
    lw.rel_proj = store.load(p + "attn.rel_proj");
    lw.attn_conv = store.load(p + "attn_conv");
    lw.mlp_conv = store.load(p + "mlp_conv");
    lw.mlp_norm = store.load(p + "mlp_norm.weight");
    lw.router_weight = store.load(p + "mlp.router_weight");
    lw.router_bias = store.load(p + "mlp.router_bias");
    if (store.has(p + "mlp.experts.w13.global_scale"))
      lw.w13_global_scale = store.load(p + "mlp.experts.w13.global_scale");
    if (store.has(p + "mlp.experts.w2.global_scale"))
      lw.w2_global_scale = store.load(p + "mlp.experts.w2.global_scale");
    if (store.has(p + "mlp_input.query"))
      lw.mlp_input_query = store.load(p + "mlp_input.query");
    if (index > 0 && store.has(p + "attn_input.query"))
      lw.attn_input_query = store.load(p + "attn_input.query");
    if (config.text.loop.core_start <= index &&
        index < config.text.loop.core_end) {
      lw.loop_down = store.load(p + "loop_down");
      lw.loop_gain_forget = store.load(p + "loop_gain_forget");
      lw.loop_message_query = store.load(p + "loop_message.query");
    }
    layers.push_back(std::move(lw));
  }

  bool load_dense(std::string &error) {
    try {
      embed_weight = store.load("model.embed.weight");
      embed_scales = store.load("model.embed.scales");
      embed_biases = store.load("model.embed.biases");
      embed_norm = store.load("model.embed_norm.weight");
      final_query = store.load("model.final_input.query");
      final_norm = store.load("model.norm.weight");
      lm_head = load_quant("lm_head");
      layers.reserve(static_cast<size_t>(config.text.num_hidden_layers));
      for (int i = 0; i < config.text.num_hidden_layers; ++i)
        load_layer(i);
    } catch (const std::exception &e) {
      error = e.what();
      return false;
    }
    return true;
  }

  void build_schedule() {
    schedule.clear();
    const int n = config.text.num_hidden_layers;
    const int start = config.text.loop.core_start;
    const int end = config.text.loop.core_end;
    const int passes = config.text.loop.num_passes;
    if (passes <= 0 || start <= 0 || end <= start || end > n) {
      for (int i = 0; i < n; ++i)
        schedule.emplace_back(i, 0);
      return;
    }
    for (int i = 0; i < start; ++i)
      schedule.emplace_back(i, 0);
    for (int p = 0; p < passes; ++p)
      for (int i = start; i < end; ++i)
        schedule.emplace_back(i, p);
    for (int i = end; i < n; ++i)
      schedule.emplace_back(i, 0);
  }

  void build_plan() {
    plan = MlxMemoryPlan{};
    auto info = mx::device_info();
    auto grab = [&](const char *name) -> size_t {
      auto it = info.find(name);
      if (it == info.end())
        return 0;
      if (std::holds_alternative<size_t>(it->second))
        return std::get<size_t>(it->second);
      return 0;
    };
    plan.device_total = grab("memory_size");
    plan.recommended_working_set = grab("max_recommended_working_set_size");
    if (plan.recommended_working_set == 0)
      plan.recommended_working_set =
          static_cast<size_t>(plan.device_total * 0.8);
    const size_t ceiling = std::min(
        plan.recommended_working_set,
        static_cast<size_t>(plan.recommended_working_set *
                            (double)options.memory_fraction));
    plan.budget = ceiling;

    dense_bytes = 0;
    expert_bytes_on_disk = 0;
    for (const auto &kv : store.model().tensors) {
      const std::string &name = kv.first;
      if (name.find("mlp.experts.") != std::string::npos) {
        expert_bytes_on_disk += static_cast<size_t>(kv.second.length);
        continue;
      }
      if (name.rfind("vision_tower.", 0) == 0 ||
          name.rfind("markov_head.", 0) == 0 || name == "mask_embed" ||
          name.rfind("layers.", 0) == 0 || name == "fuse_weight" ||
          name == "norm.weight")
        continue;
      if (name.rfind("model.layers.", 0) == 0 ||
          name.rfind("model.", 0) == 0 || name.rfind("lm_head.", 0) == 0)
        dense_bytes += static_cast<size_t>(kv.second.length);
    }
    plan.dense_bytes = dense_bytes;
    plan.expert_bytes_on_disk = expert_bytes_on_disk;

    size_t state = 0;
    for (const auto &[layer, pass] : schedule) {
      (void)pass;
      const bool sliding = config.text.is_sliding(layer);
      const int heads = sliding ? config.text.swa_num_key_value_heads
                                : config.text.num_key_value_heads;
      const int dim = sliding ? config.text.swa_head_dim : config.text.head_dim;
      const int rows = sliding
                           ? std::min(config.text.sliding_window_size,
                                      options.context_size)
                           : options.context_size;
      state += 2ull * size_t(heads) * size_t(dim) * size_t(rows) * 2ull;
      state += 4ull * size_t(config.text.sconv_kernel_size - 1) *
               (2ull * size_t(heads) * size_t(dim) +
                2ull * size_t(config.text.hidden_size)) *
               sizeof(float);
    }
    plan.state_bytes = state;
    plan.workspace_bytes = 1ull << 30;
    const size_t fixed = dense_bytes + state + plan.workspace_bytes;
    plan.expert_cache_bytes =
        options.expert_cache_bytes != 0
            ? options.expert_cache_bytes
            : (ceiling > fixed ? ceiling - fixed : 0);
    if (plan.expert_cache_bytes > expert_bytes_on_disk)
      plan.expert_cache_bytes = expert_bytes_on_disk;
  }

  void init_visits() {
    visits.clear();
    visits.resize(schedule.size());
    const int width = config.text.sconv_kernel_size - 1;
    for (size_t i = 0; i < schedule.size(); ++i) {
      const int layer = schedule[i].first;
      const bool sliding = config.text.is_sliding(layer);
      const int kv_heads = sliding ? config.text.swa_num_key_value_heads
                                   : config.text.num_key_value_heads;
      const int head_dim = sliding ? config.text.swa_head_dim
                                   : config.text.head_dim;
      const int dkv = kv_heads * head_dim;
      visits[i].kv = KvState{};
      if (sliding)
        visits[i].kv.window = config.text.sliding_window_size;
      visits[i].conv[0] =
          mx::zeros(shape_of({1, width, dkv}), mx::float32);
      visits[i].conv[1] =
          mx::zeros(shape_of({1, width, dkv}), mx::float32);
      visits[i].conv[2] =
          mx::zeros(shape_of({1, width, config.text.hidden_size}),
                    mx::float32);
      visits[i].conv[3] =
          mx::zeros(shape_of({1, width, config.text.hidden_size}),
                    mx::float32);
    }
  }

  mx::array embedding(const std::vector<int> &tokens) {
    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    mx::array id_array(ids.data(), shape_of({1, static_cast<int64_t>(ids.size())}),
                       mx::int32);
    mx::array w = mx::take(embed_weight, id_array, 0);
    mx::array s = mx::take(embed_scales, id_array, 0);
    mx::array b = mx::take(embed_biases, id_array, 0);
    QuantSpec spec = config.quant_for("model.embed.weight");
    mx::array emb = mx::dequantize(w, s, b, spec.group_size, spec.bits,
                                   spec.mode, std::nullopt, std::nullopt);
    return mx::fast::rms_norm(mx::astype(emb, mx::bfloat16), embed_norm,
                              config.text.rms_norm_eps);
  }

  mx::array short_conv(const mx::array &x, const mx::array &weight,
                       mx::array &state, float scale,
                       const std::optional<mx::array> &residual,
                       mx::Dtype out_dtype) {
    const int width = config.text.sconv_kernel_size;
    const int channels = static_cast<int>(x.shape(-1));
    mx::array xf = mx::astype(x, mx::float32);
    mx::array context = mx::concatenate({state, xf}, 1);
    mx::array wf = mx::astype(weight, mx::float32);
    mx::array out = mx::zeros(shape_of({1, static_cast<int64_t>(x.shape(1)),
                                        channels}),
                              mx::float32);
    for (int lag = 0; lag < width; ++lag) {
      mx::array values =
          slice_axis(context, 1, lag, lag + static_cast<int>(x.shape(1)));
      mx::array tap =
          mx::reshape(slice_axis(wf, 1, lag, lag + 1), shape_of({1, 1, channels}));
      out = out + values * tap;
    }
    // The reference rounds the depthwise conv to the weight dtype before
    // adding the input and scaling.  That rounding is visible in BF16
    // activations and changes near-tie expert routes downstream.
    out = mx::astype(mx::astype(out, weight.dtype()), mx::float32);
    out = (out + xf) * scalar(scale);
    out = mx::astype(out, x.dtype());
    mx::array combined = mx::concatenate({state, xf}, 1);
    state = mx::contiguous(slice_axis(
        combined, 1, static_cast<int>(combined.shape(1)) - (width - 1),
        static_cast<int>(combined.shape(1))));
    if (residual)
      out = mx::astype(*residual, mx::float32) +
            mx::astype(out, mx::float32);
    return mx::astype(out, out_dtype);
  }

  mx::array dynamic_conv(const mx::array &x, const mx::array &dynamic,
                         const mx::array &static_weight, mx::array &state,
                         int kv_heads, float scale, mx::Dtype out_dtype) {
    const int width = config.text.sconv_kernel_size;
    const int channels = static_cast<int>(x.shape(-1));
    const int head_dim = channels / kv_heads;
    const int length = static_cast<int>(x.shape(1));
    mx::array xf = mx::astype(x, mx::float32);
    mx::array context = mx::concatenate({state, xf}, 1);
    // oMLX's kernel adds the bf16 static taps and bf16 dynamic taps in
    // float32; adding them as bf16 rounds every tap and diverges at the first
    // full-attention layer.
    mx::array w_static = mx::astype(mx::transpose(static_weight, {1, 0}),
                                    mx::float32);
    w_static = mx::reshape(w_static,
                           shape_of({kv_heads, head_dim, width}));
    mx::array dyn = mx::astype(
        mx::reshape(dynamic, shape_of({1, length, kv_heads, 1, width})),
        mx::float32);
    mx::array weights = dyn + w_static;
    mx::array out = mx::zeros(shape_of({1, length, kv_heads, head_dim}),
                              mx::float32);
    for (int lag = 0; lag < width; ++lag) {
      mx::array values = slice_axis(context, 1, width - 1 - lag,
                                    width - 1 - lag + length);
      values = mx::reshape(values, shape_of({1, length, kv_heads, head_dim}));
      mx::array tap = mx::reshape(slice_axis(weights, 4, lag, lag + 1),
                                  shape_of({1, length, kv_heads, head_dim}));
      out = out + values * tap;
    }
    out = (mx::reshape(out, shape_of({1, length, channels})) + xf) * scalar(scale);
    // oMLX's dynamic-conv kernel rounds to the activation dtype before the
    // requested output dtype (k: bf16, v: float32 then unit-RMS). Skipping the
    // intermediate bf16 rounding diverges from the first full-attention layer.
    out = mx::astype(out, x.dtype());
    mx::array combined = mx::concatenate({state, xf}, 1);
    state = mx::contiguous(slice_axis(
        combined, 1, static_cast<int>(combined.shape(1)) - (width - 1),
        static_cast<int>(combined.shape(1))));
    return mx::astype(out, out_dtype);
  }

  mx::array tau_for(const KvState &kv, int length) const {
    const int floor = config.text.log_scaling_n_floor;
    if (floor <= 0)
      return mx::array(1.0f, mx::float32);
    mx::array pos = mx::arange(0, length, 1);
    pos = mx::astype(pos, mx::float32) + scalar(static_cast<float>(kv.offset));
    mx::array t = scalar(1.0f) +
                  scalar(config.text.log_scaling_alpha) *
                      mx::log(mx::maximum((pos + scalar(1.0f)) /
                                              scalar(static_cast<float>(floor)),
                                          scalar(1.0f)));
    return mx::reshape(t, shape_of({1, length, 1, 1}));
  }

  mx::array moe(const mx::array &x, const LayerWeights &lw) {
    const int length = static_cast<int>(x.shape(1));
    const int hidden = config.text.hidden_size;
    const int n_experts = config.text.n_routed_experts;
    const int topk = config.text.num_experts_per_tok;
    mx::array xflat = mx::reshape(x, shape_of({length, hidden}));
    mx::array x32 = mx::astype(xflat, mx::float32);
    mx::array logits = mx::matmul(x32, mx::transpose(lw.router_weight));
    mx::array scores = mx::sigmoid(logits);
    mx::array selection = scores + lw.router_bias;
    mx::array part =
        mx::argpartition(mx::negative(selection), topk - 1, 1);
    mx::array indices = mx::contiguous(slice_axis(part, 1, 0, topk));
    mx::array weights = mx::take_along_axis(scores, indices, 1);
    mx::array denominator = mx::sum(weights, 1, true);
    weights = weights / (denominator + scalar(1e-20f)) *
              scalar(config.text.route_scale);
    const auto route_wait_start = std::chrono::steady_clock::now();
    mx::eval(indices);
    indices.wait();
    const auto route_wait_end = std::chrono::steady_clock::now();
    route_wait_seconds += std::chrono::duration<double>(
                             route_wait_end - route_wait_start)
                             .count();
    const int32_t *ids = indices.data<int32_t>();
    for (int i = 0; i < length * topk; ++i) {
      const int e = ids[i];
      if (e >= 0 && e < n_experts)
        ++usage_counts[(static_cast<uint64_t>(lw.index) << 32) |
                       static_cast<uint32_t>(e)];
    }
    if (current_visit >= 0 &&
        current_visit < static_cast<int>(last_routes.size())) {
      auto &dst = last_routes[static_cast<size_t>(current_visit)];
      dst.resize(static_cast<size_t>(topk));
      const int row = (length - 1) * topk;
      for (int j = 0; j < topk; ++j)
        dst[static_cast<size_t>(j)] = ids[row + j];
    }
    const char *moe_dump = std::getenv("ZEROMOE_MLX_DUMP_DIR");
    int moe_dump_layer = 0;
    if (const char *dl = std::getenv("ZEROMOE_MLX_DUMP_LAYER"))
      moe_dump_layer = std::atoi(dl);
    auto moe_save = [&](const char *name, const mx::array &a) {
      if (!moe_dump || !*moe_dump || lw.index != moe_dump_layer)
        return;
      std::filesystem::create_directories(moe_dump);
      mx::save(std::string(moe_dump) + "/cpp_" + name + ".npy", a);
    };
    moe_save("router_logits", logits);
    moe_save("router_indices", indices);
    moe_save("router_weights", weights);
    const int n_routes = length * topk;
    std::unordered_map<int, int> slot_of;
    std::vector<int> uniq;
    std::vector<int32_t> slot_ids(static_cast<size_t>(n_routes));
    for (int i = 0; i < n_routes; ++i) {
      const int e = ids[i];
      if (e < 0 || e >= n_experts) {
        slot_ids[static_cast<size_t>(i)] = 0;
        continue;
      }
      auto [it, inserted] = slot_of.emplace(e, static_cast<int>(uniq.size()));
      if (inserted)
        uniq.push_back(e);
      slot_ids[static_cast<size_t>(i)] = it->second;
    }
    if (uniq.empty())
      return mx::zeros(shape_of({1, length, hidden}), x.dtype());

    std::vector<mx::array> w13s, s13s, b13s, w2s, s2s, b2s;
    std::vector<float> g13v, g2v;
    w13s.reserve(uniq.size());
    s13s.reserve(uniq.size());
    w2s.reserve(uniq.size());
    s2s.reserve(uniq.size());
    g13v.reserve(uniq.size());
    g2v.reserve(uniq.size());
    bool has_bias = false;
    auto batch = experts->get_many(lw.index, uniq);
    for (size_t bi = 0; bi < uniq.size(); ++bi) {
      ExpertWeights &ew = batch[bi];
      w13s.push_back(ew.w13.weight);
      s13s.push_back(ew.w13.scales);
      w2s.push_back(ew.w2.weight);
      s2s.push_back(ew.w2.scales);
      if (ew.w13.has_biases) {
        has_bias = true;
        b13s.push_back(ew.w13.biases);
        b2s.push_back(ew.w2.biases);
      }
      g13v.push_back(ew.s13);
      g2v.push_back(ew.s2);
    }
    mx::array slot_arr(slot_ids.data(), shape_of({length, topk}), mx::int32);
    mx::array stack_w13 = mx::stack(w13s, 0);
    mx::array stack_s13 = mx::stack(s13s, 0);
    mx::array stack_w2 = mx::stack(w2s, 0);
    mx::array stack_s2 = mx::stack(s2s, 0);
    std::optional<mx::array> stack_b13;
    std::optional<mx::array> stack_b2;
    if (has_bias) {
      stack_b13 = mx::stack(b13s, 0);
      stack_b2 = mx::stack(b2s, 0);
    }
    const QuantSpec spec13 = config.quant_for(
        "model.layers." + std::to_string(lw.index) + ".mlp.experts.w13.weight");
    const QuantSpec spec2 = config.quant_for(
        "model.layers." + std::to_string(lw.index) + ".mlp.experts.w2.weight");
    mx::array x4 = mx::reshape(xflat, shape_of({length, 1, 1, hidden}));
    mx::array y = mx::gather_qmm(
        x4, stack_w13, stack_s13, stack_b13, std::nullopt, slot_arr, true,
        spec13.group_size, spec13.bits, spec13.mode, std::nullopt, false);
    y = mx::reshape(y, shape_of({length, topk, 2 * config.text.intermediate_size}));
    mx::array gu = mx::reshape(
        y, shape_of({length, topk, config.text.intermediate_size, 2}));
    auto gate_up = mx::split(gu, 2, -1);
    mx::array gate = mx::reshape(
        gate_up[0], shape_of({length, topk, config.text.intermediate_size}));
    mx::array up = mx::reshape(
        gate_up[1], shape_of({length, topk, config.text.intermediate_size}));
    mx::array g13_arr(g13v.data(), shape_of({static_cast<int64_t>(g13v.size())}),
                      mx::float32);
    mx::array g2_arr(g2v.data(), shape_of({static_cast<int64_t>(g2v.size())}),
                     mx::float32);
    mx::array s13_route = mx::reshape(
        mx::take(g13_arr, slot_arr, 0), shape_of({length, topk, 1}));
    mx::array s2_route = mx::reshape(
        mx::take(g2_arr, slot_arr, 0), shape_of({length, topk, 1}));
    // oMLX scales in the matmul output dtype (bf16), so the product rounds to
    // bf16 before the fp32 activation. Scaling in fp32 here leaves a ~4e-3
    // layer-0 expert mismatch.
    mx::array s13_out = mx::astype(s13_route, x.dtype());
    gate = gate * s13_out;
    up = up * s13_out;
    mx::array act = softcapped_swiglu(gate, up, config.text.mlp_gate_softcap,
                                      config.text.mlp_up_softcap);
    act = mx::astype(act, x.dtype());
    mx::array down = mx::gather_qmm(
        mx::reshape(act, shape_of({length, topk, 1,
                                   config.text.intermediate_size})),
        stack_w2, stack_s2, stack_b2, std::nullopt, slot_arr, true,
        spec2.group_size, spec2.bits, spec2.mode, std::nullopt, false);
    down = mx::reshape(down, shape_of({length, topk, hidden}));
    // oMLX folds the w2 tensor scale into the FP32 route weights first, then
    // multiplies the expert output, so keep that operand order.
    mx::array route = mx::reshape(weights, shape_of({length, topk, 1})) * s2_route;
    mx::array weighted = mx::astype(down, mx::float32) * route;
    mx::array out = mx::sum(weighted, 1, false);
    host_dispatch_seconds += std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - route_wait_end)
                                 .count();
    return mx::reshape(out, shape_of({1, length, hidden}));
  }

  mx::array decode_attention(const mx::array &q, const mx::array &k,
                              const mx::array &v, const mx::array &rel,
                              const mx::array &sink, float scale,
                              int window) {
    const int s = static_cast<int>(k.shape(2));
    const int lo = window > 0 ? std::max(0, s - window) : 0;
    mx::array kk = k;
    mx::array vv = v;
    if (lo > 0) {
      kk = mx::contiguous(slice_axis(k, 2, lo, s));
      vv = mx::contiguous(slice_axis(v, 2, lo, s));
    }
    const int sv = s - lo;
    const int r = static_cast<int>(rel.shape(3));
    const int n = std::min(r, sv);
    mx::array rel_row = slice_axis(rel, 3, 0, n);  // [1,1,H,R]
    std::vector<int32_t> reverse(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
      reverse[static_cast<size_t>(i)] = n - 1 - i;
    mx::array reverse_idx(
        reverse.data(), shape_of({static_cast<int64_t>(n)}), mx::int32);
    mx::array tail = mx::take(rel_row, reverse_idx, 3);
    const int heads = static_cast<int>(q.shape(1));
    tail = mx::reshape(tail, shape_of({heads, n}));
    if (n < sv) {
      mx::array pad = mx::zeros(shape_of({heads, sv - n}), tail.dtype());
      tail = mx::concatenate({pad, tail}, 1);
    }
    mx::array mask = mx::reshape(tail, shape_of({1, heads, 1, sv}));
    mask = mx::astype(mask, q.dtype());
    mx::array sink_vec = mx::reshape(sink, shape_of({heads}));
    return mx::fast::scaled_dot_product_attention(
        q, kk, vv, scale, /*window_size=*/-1, "", mask,
        std::optional<mx::array>(sink_vec));
  }

  mx::fast::CustomKernelFunction decode_part_kernel(const std::string &variant) {
    static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
    auto it = cache.find(variant);
    if (it != cache.end())
      return it->second;
    const char *source = metal_src::kPart;
    if (variant == "rows")
      source = metal_src::kRows;
    else if (variant == "window_rows")
      source = metal_src::kWindowRows;
    auto fn = mx::fast::metal_kernel(
        "omlx_inkling2_" + variant, {"q", "k", "v", "rel", "dims", "scale"},
        {"part_o", "part_m", "part_l"}, source, "", false);
    cache.emplace(variant, fn);
    return fn;
  }

  mx::fast::CustomKernelFunction decode_fold_kernel() {
    static mx::fast::CustomKernelFunction fn;
    if (!fn)
      fn = mx::fast::metal_kernel(
          "omlx_inkling2_flash_decode_fold",
          {"part_o", "part_m", "part_l", "sink", "fdims"}, {"out"},
          metal_src::kFold, "", false);
    return fn;
  }

  // oMLX's batched/short-block decode attention.  For 1 < L <= 32 the
  // reference uses this instead of a row-wise SDPA call; its window/rows
  // variants are the exact operation order used by the checkpoint runtime.
  mx::array gqa_flash_decode_attention(const mx::array &q,
                                       const mx::array &k,
                                       const mx::array &v,
                                       const mx::array &rel,
                                       const mx::array &sink, float scale,
                                       int window) {
    const int b = static_cast<int>(q.shape(0));
    const int hq = static_cast<int>(q.shape(1));
    const int length = static_cast<int>(q.shape(2));
    const int d = static_cast<int>(q.shape(3));
    const int hkv = static_cast<int>(k.shape(1));
    const int s = static_cast<int>(k.shape(2));
    const int g = hq / hkv;
    const bool sliding = window > 0;
    bool shared = false;
    std::string variant = "part";
    if (length == 1) {
      variant = "part";
    } else if (sliding) {
      shared = length <= 8 && g <= 8;
      variant = shared ? "window_rows" : "part";
    } else {
      shared = length * g <= 8 * 32;
      variant = shared ? "rows" : "part";
    }
    const int chunk = sliding ? 128 : 1024;
    const int span = sliding ? std::min(s, window) : s;
    const int ns = std::max(1, (span + chunk - 1) / chunk);
    int nsg = 0;
    int blocks = 0;
    if (shared && sliding) {
      nsg = std::max(length, 2);
      blocks = 1;
    } else if (shared) {
      const int groups = (length * g + 7) / 8;
      blocks = (groups + 7) / 8;
      nsg = std::max((groups + blocks - 1) / blocks, 2);
    } else {
      nsg = std::max((g + 7) / 8, 2);
      blocks = length;
    }
    std::vector<int32_t> dims_data = {length, s, ns};
    for (int i = 0; i < b; ++i)
      dims_data.push_back(0);
    mx::array dims(dims_data.data(),
                   shape_of({static_cast<int64_t>(dims_data.size())}),
                   mx::int32);
    mx::array scale_array({scale}, mx::float32);
    std::vector<mx::fast::TemplateArg> tv = {
        q.dtype(), q.dtype() == mx::bfloat16, d, hq, g,
        static_cast<int>(rel.shape(3)), window, chunk, nsg, false};
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> tmpl = {
        {"T", tv[0]}, {"IS_BF16", tv[1]}, {"D", tv[2]}, {"HQ", tv[3]},
        {"G", tv[4]}, {"R", tv[5]}, {"WINDOW", tv[6]}, {"CHUNK", tv[7]},
        {"NSG", tv[8]}, {"RAGGED", tv[9]}};
    auto parts = decode_part_kernel(variant)(
        {q, k, v, mx::contiguous(rel), dims, scale_array},
        {shape_of({b, hq, length, ns, d}),
         shape_of({b, hq, length, ns}), shape_of({b, hq, length, ns})},
        {mx::float32, mx::float32, mx::float32},
        {ns * nsg * 32, hkv * blocks, b}, {nsg * 32, 1, 1}, tmpl,
        std::nullopt, false, mx::StreamOrDevice{});
    std::vector<int32_t> fd = {length, ns};
    mx::array fdims(fd.data(), shape_of({2}), mx::int32);
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> fold_tmpl = {
        {"T", q.dtype()}, {"D", d}, {"HQ", hq}};
    auto folded = decode_fold_kernel()(
        {parts[0], parts[1], parts[2], mx::contiguous(sink), fdims},
        {shape_of({b, hq, length, d})}, {q.dtype()},
        {b * hq * length * 32, 1, 1}, {32, 1, 1}, fold_tmpl,
        std::nullopt, false, mx::StreamOrDevice{});
    return folded[0];
  }

  mx::array flash_banded_attention(const mx::array &q, const mx::array &k,
                                   const mx::array &v, const mx::array &rel,
                                   const mx::array &sink, float scale,
                                   int window) {
    static mx::fast::CustomKernelFunction fn;
    if (!fn)
      fn = mx::fast::metal_kernel(
          "omlx_inkling2_flash_banded",
          {"q", "k", "v", "rel", "sink", "dims", "scale"}, {"out"},
          metal_src::kFlash, "", false);
    const int b = static_cast<int>(q.shape(0));
    const int hq = static_cast<int>(q.shape(1));
    const int length = static_cast<int>(q.shape(2));
    const int d = static_cast<int>(q.shape(3));
    const int hkv = static_cast<int>(k.shape(1));
    const int s = static_cast<int>(k.shape(2));
    std::vector<int32_t> dims_data = {length, s};
    mx::array dims(dims_data.data(), shape_of({2}), mx::int32);
    mx::array scale_array({scale}, mx::float32);
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> tmpl = {
        {"T", q.dtype()}, {"IS_BF16", q.dtype() == mx::bfloat16},
        {"D", d}, {"HQ", hq}, {"HKV", hkv},
        {"R", static_cast<int>(rel.shape(3))}, {"WINDOW", window}};
    auto out = fn(
        {q, k, v, mx::contiguous(rel),
         mx::contiguous(mx::astype(sink, mx::float32)), dims, scale_array},
        {shape_of({b, length, hq, d})}, {q.dtype()},
        {((length + 31) / 32) * 128, hq, b}, {128, 1, 1}, tmpl,
        std::nullopt, false, mx::StreamOrDevice{});
    return mx::transpose(out[0], {0, 2, 1, 3});
  }

  mx::array run_layer(const LayerWeights &lw, const mx::array &h,
                      std::vector<mx::array> &blocks, VisitState &state,
                      const mx::array *messages) {
    const int length = static_cast<int>(h.shape(1));
    const int hidden = config.text.hidden_size;
    const int heads = lw.heads;
    const int kv_heads = lw.kv_heads;
    const int dim = lw.head_dim;
    const int drel = config.text.d_rel;
    const int dq = heads * dim;
    const int dkv = kv_heads * dim;
    const int dr = heads * drel;
    const int drain = lw.sliding ? dq : 0;

    mx::array h_n = unit_rms(mx::astype(h, mx::float32));
    const bool dbg_layer =
        std::getenv("ZEROMOE_MLX_DEBUG") != nullptr &&
        (std::getenv("ZEROMOE_MLX_DEBUG_ALL") != nullptr || lw.index == 0);
    auto tap = [&](const char *name, const mx::array &a) {
      if (dbg_layer)
        debug_check(name, a);
    };
    const char *dump_dir = std::getenv("ZEROMOE_MLX_DUMP_DIR");
    int dump_layer = 0;
    if (const char *dl = std::getenv("ZEROMOE_MLX_DUMP_LAYER"))
      dump_layer = std::atoi(dl);
    auto dump = [&](const char *name, const mx::array &a) {
      if (!dump_dir || !*dump_dir || lw.index != dump_layer)
        return;
      std::filesystem::create_directories(dump_dir);
      mx::save(std::string(dump_dir) + "/cpp_" + name + ".npy", a);
    };
    auto probe = [&](const char *stage) {
      if (dbg_layer) {
        char name[96];
        std::snprintf(name, sizeof(name), "probe_%s_query", stage);
        debug_check(name, lw.mlp_input_query * scalar(2.0f));
      }
    };
    tap("h_n", h_n);
    dump("h_n", h_n);
    probe("start");
    mx::array xq = empty_array();
    mx::array xk = empty_array();
    mx::array xv = empty_array();
    if (lw.index == 0) {
      xq = xk = xv = h;
    } else {
      mx::array mixed = attn_res_mix(blocks, h_n, lw.attn_input_query, hidden);
      if (lw.sliding) {
        xq = xk = xv = mx::reshape(slice_axis(mixed, 2, 0, 1),
                                   shape_of({1, length, hidden}));
      } else {
        xq = mx::reshape(slice_axis(mixed, 2, 0, 1),
                         shape_of({1, length, hidden}));
        xk = mx::reshape(slice_axis(mixed, 2, 1, 2),
                         shape_of({1, length, hidden}));
        xv = mx::reshape(slice_axis(mixed, 2, 2, 3),
                         shape_of({1, length, hidden}));
      }
    }

    if (messages) {
      mx::array msgs = *messages;
      mx::array m3 = mx::transpose(slice_axis(msgs, 2, 0, 3), {2, 0, 1, 3});
      mx::array stacked = mx::stack({xq, xk, xv}, 0);
      stacked = mix_messages(stacked, m3, slice_axis(lw.loop_down, 0, 0, 3),
                             slice_axis(lw.loop_gain_forget, 0, 0, 3), 3, 1,
                             length, hidden);
      xq = mx::reshape(slice_axis(stacked, 0, 0, 1),
                       shape_of({1, length, hidden}));
      xk = mx::reshape(slice_axis(stacked, 0, 1, 2),
                       shape_of({1, length, hidden}));
      xv = mx::reshape(slice_axis(stacked, 0, 2, 3),
                       shape_of({1, length, hidden}));
    }

    if (lw.sliding) {
      xq = mx::astype(mx::fast::rms_norm(xq, lw.attn_norm,
                                         config.text.rms_norm_eps),
                      h.dtype());
      if (messages) {
        xk = mx::astype(mx::fast::rms_norm(xk, lw.attn_norm,
                                           config.text.rms_norm_eps),
                        h.dtype());
        xv = mx::astype(mx::fast::rms_norm(xv, lw.attn_norm,
                                           config.text.rms_norm_eps),
                        h.dtype());
      } else {
        xk = xv = xq;
      }
    } else {
      xq = mx::astype(mx::fast::rms_norm(xq, lw.q_norm,
                                         config.text.rms_norm_eps),
                      h.dtype());
      xk = mx::astype(mx::fast::rms_norm(xk, lw.k_norm,
                                         config.text.rms_norm_eps),
                      h.dtype());
      xv = mx::astype(mx::fast::rms_norm(xv, lw.v_norm,
                                         config.text.rms_norm_eps),
                      h.dtype());
    }

    probe("inputs");
    tap("xq_norm", xq);
    dump("xq_norm", xq);
    tap("xk_norm", xk);
    dump("xk_norm", xk);
    tap("xv_norm", xv);
    dump("xv_norm", xv);
    mx::array q = empty_array();
    mx::array k = empty_array();
    mx::array v = empty_array();
    mx::array r = empty_array();
    mx::array gate = empty_array();
    mx::array sink = empty_array();
    if (lw.sliding) {
      if (messages) {
        q = qmatmul(xq, lw.in_proj.slice_rows(0, dq));
        k = qmatmul(xk, lw.in_proj.slice_rows(dq, dq + dkv));
        v = qmatmul(xv, lw.in_proj.slice_rows(dq + dkv, dq + 2 * dkv));
        mx::array tail = qmatmul(
            xq, lw.in_proj.slice_rows(dq + 2 * dkv, lw.in_proj.rows));
        auto parts = mx::split(tail, mx::Shape{dr, dr + dq}, -1);
        r = parts[0];
        gate = parts[1];
        sink = parts[2];
      } else {
        mx::array projected = qmatmul(xq, lw.in_proj);
        auto parts = mx::split(projected,
                               mx::Shape{dq, dq + dkv, dq + 2 * dkv,
                                         dq + 2 * dkv + dr,
                                         dq + 2 * dkv + dr + dq},
                               -1);
        q = parts[0];
        k = parts[1];
        v = parts[2];
        r = parts[3];
        gate = parts[4];
        sink = parts[5];
      }
      const float scale = 1.0f / std::sqrt(static_cast<float>(
                                     config.text.sconv_kernel_size + 1));
      k = short_conv(k, lw.k_conv, state.conv[0], scale, std::nullopt, h.dtype());
      v = short_conv(v, lw.v_conv, state.conv[1], scale, std::nullopt,
                     mx::float32);
    } else {
      auto qparts = mx::split(qmatmul(xq, lw.q_proj),
                              mx::Shape{dq, dq + dr, dq + dr + dq}, -1);
      q = qparts[0];
      r = qparts[1];
      gate = qparts[2];
      sink = qparts[3];
      auto kparts = mx::split(qmatmul(xk, lw.k_proj), mx::Shape{dkv}, -1);
      k = kparts[0];
      mx::array kdyn = kparts[1];
      auto vparts = mx::split(qmatmul(xv, lw.v_proj), mx::Shape{dkv}, -1);
      v = vparts[0];
      mx::array vdyn = vparts[1];
      dump("k_pre", k);
      dump("k_dyn", kdyn);
      dump("v_pre", v);
      dump("v_dyn", vdyn);
      const float scale = 1.0f / std::sqrt(static_cast<float>(
                                     2 * config.text.sconv_kernel_size + 1));
      k = dynamic_conv(k, kdyn, lw.k_static, state.conv[0], kv_heads, scale,
                       h.dtype());
      v = dynamic_conv(v, vdyn, lw.v_static, state.conv[1], kv_heads, scale,
                       mx::float32);
    }

    probe("project");
    tap("q_raw", q); dump("q_raw", q);
    tap("k_raw", k); dump("k_raw", k);
    tap("v_raw", v); dump("v_raw", v);
    tap("r_raw", r); dump("r_raw", r);
    q = l2_clip(mx::reshape(q, shape_of({1, length, heads, dim})), &lw.q_scale,
                config.text.qk_l2_clip_threshold);
    k = l2_clip(mx::reshape(k, shape_of({1, length, kv_heads, dim})), nullptr,
                config.text.qk_l2_clip_threshold);
    v = mx::astype(unit_rms(mx::astype(
                       mx::reshape(v, shape_of({1, length, kv_heads, dim})),
                       mx::float32)),
                   h.dtype());
    r = l2_clip(mx::reshape(r, shape_of({1, length, heads, drel})),
                &lw.r_scale, config.text.rel_l2_clip_threshold);
    if (!lw.sliding) {
      mx::array tau = tau_for(state.kv, length);
      q = mx::astype(mx::astype(q, mx::float32) * tau, q.dtype());
      r = mx::astype(mx::astype(r, mx::float32) * tau, r.dtype());
    }
    tap("q_clip", q); dump("q_clip", q);
    tap("k_clip", k); dump("k_clip", k);
    tap("v_norm", v); dump("v_norm", v);
    tap("r_clip", r); dump("r_clip", r);
    mx::array rel = mx::matmul(r, mx::astype(lw.rel_proj, r.dtype()));
    tap("rel", rel); dump("rel", rel);
    q = mx::transpose(q, {0, 2, 1, 3});
    k = mx::transpose(k, {0, 2, 1, 3});
    v = mx::transpose(v, {0, 2, 1, 3});
    mx::array sink3 = mx::transpose(mx::reshape(sink, shape_of({1, length, heads})),
                                   {0, 2, 1});
    sink3 = mx::expand_dims(sink3, 3);

    const int previous = state.kv.offset;
    (void)previous;
    if (state.kv.keys.ndim() < 3) {
      state.kv.keys = k;
      state.kv.values = v;
    } else {
      state.kv.keys = mx::concatenate({state.kv.keys, k}, 2);
      state.kv.values = mx::concatenate({state.kv.values, v}, 2);
    }
    state.kv.offset += length;
    if (state.kv.window > 0 &&
        state.kv.keys.shape(2) > state.kv.window) {
      const int n = static_cast<int>(state.kv.keys.shape(2));
      state.kv.keys = mx::contiguous(
          slice_axis(state.kv.keys, 2, n - state.kv.window, n));
      state.kv.values = mx::contiguous(
          slice_axis(state.kv.values, 2, n - state.kv.window, n));
    }
    const int keys = static_cast<int>(state.kv.keys.shape(2));
    const int q_offset = keys - length;
    const int sliding = lw.sliding ? config.text.sliding_window_size : 0;
    const int extent = lw.sliding ? config.text.sliding_window_size
                                  : config.text.rel_extent;
    mx::array mask = mask_bias(rel, lw.rel_proj, q_offset, keys, sliding,
                               extent, sink3);
    tap("mask", mask); dump("mask", mask);
    tap("sink", sink3); dump("sink", sink3);
    mx::array zero_k =
        mx::zeros(shape_of({1, kv_heads, 1, dim}), state.kv.keys.dtype());
    mx::array zero_v =
        mx::zeros(shape_of({1, kv_heads, 1, dim}), state.kv.values.dtype());
    mx::array keys_with_sink =
        mx::concatenate({state.kv.keys, zero_k}, 2);
    mx::array values_with_sink =
        mx::concatenate({state.kv.values, zero_v}, 2);
    if (heads != kv_heads) {
      const int groups = heads / kv_heads;
      const int sink_keys = static_cast<int>(keys_with_sink.shape(2));
      auto expand_heads = [&](const mx::array &a) {
        mx::array e = mx::expand_dims(a, 2);
        e = mx::broadcast_to(
            e, shape_of({1, kv_heads, groups, sink_keys, dim}));
        return mx::reshape(e, shape_of({1, heads, sink_keys, dim}));
      };
      keys_with_sink = expand_heads(keys_with_sink);
      values_with_sink = expand_heads(values_with_sink);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    mx::array sink_seq = mx::transpose(
        mx::reshape(sink3, shape_of({1, heads, length})), {0, 2, 1});
    mx::array attn = empty_array();
    if (length == 1) {
      mx::array qr = mx::contiguous(slice_axis(q, 2, 0, 1));
      mx::array kr = mx::contiguous(slice_axis(state.kv.keys, 2, 0, keys));
      mx::array vr = mx::contiguous(slice_axis(state.kv.values, 2, 0, keys));
      mx::array rr = slice_axis(rel, 1, 0, 1);
      mx::array sr = mx::reshape(slice_axis(sink_seq, 1, 0, 1),
                                 shape_of({1, 1, heads}));
      attn = decode_attention(qr, kr, vr, rr, sr, scale, sliding);
    } else if (length <= 32) {
      attn = gqa_flash_decode_attention(q, state.kv.keys, state.kv.values,
                                        rel, sink_seq, scale, sliding);
    } else if (length >= options.flash_prefill_min_tokens && lw.sliding &&
               q.dtype() == mx::bfloat16) {
      attn = flash_banded_attention(q, state.kv.keys, state.kv.values, rel,
                                    sink_seq, scale, sliding);
    } else {
      std::vector<mx::array> rows;
      rows.reserve(static_cast<size_t>(length));
      for (int row = 0; row < length; ++row) {
        mx::array qr = mx::contiguous(slice_axis(q, 2, row, row + 1));
        mx::array kr = mx::contiguous(
            slice_axis(state.kv.keys, 2, 0, keys - length + 1 + row));
        mx::array vr = mx::contiguous(
            slice_axis(state.kv.values, 2, 0, keys - length + 1 + row));
        mx::array rr = slice_axis(rel, 1, row, row + 1);
        mx::array sr = mx::reshape(slice_axis(sink_seq, 1, row, row + 1),
                                   shape_of({1, 1, heads}));
        rows.push_back(decode_attention(qr, kr, vr, rr, sr, scale, sliding));
      }
      attn = mx::concatenate(rows, 2);
    }
    tap("attn", attn); dump("attn", attn);
    probe("attention");
    attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}),
                       shape_of({1, length, heads * dim}));
    attn = mx::astype(
        mx::astype(attn, mx::float32) *
            mx::sigmoid(mx::astype(gate, mx::float32)),
        h.dtype());
    mx::array out = qmatmul(attn, lw.o_proj);
    tap("attn_proj", out); dump("attn_proj", out);

    const bool boundary =
        (lw.index % config.text.n_layers_per_attn_res_block) == 0;
    std::optional<mx::array> residual;
    if (!boundary)
      residual = h;
    const float conv_scale = 1.0f / std::sqrt(static_cast<float>(
                                      config.text.sconv_kernel_size + 1));
    mx::array post_attn =
        short_conv(out, lw.attn_conv, state.conv[2], conv_scale, residual,
                   mx::float32);
    if (boundary)
      blocks.push_back(h_n);

    tap("post_attn", post_attn); dump("post_attn", post_attn);
    probe("attn_conv");
    mx::array mlp_input = attn_res_mix(blocks, unit_rms(post_attn),
                                       lw.mlp_input_query, hidden);
    tap("mlp_input", mlp_input); dump("mlp_input", mlp_input);
    mlp_input = mx::reshape(slice_axis(mlp_input, 2, 0, 1),
                            shape_of({1, length, hidden}));
    if (messages) {
      mx::array m4 = mx::reshape(slice_axis(*messages, 2, 3, 4),
                                 shape_of({1, length, hidden}));
      mx::array xin = mx::reshape(mlp_input, shape_of({1, 1, length, hidden}));
      mx::array min = mx::reshape(m4, shape_of({1, 1, length, hidden}));
      xin = mix_messages(xin, min, slice_axis(lw.loop_down, 0, 3, 4),
                         slice_axis(lw.loop_gain_forget, 0, 3, 4), 1, 1,
                         length, hidden);
      mlp_input = mx::reshape(xin, shape_of({1, length, hidden}));
    }
    mx::array mlp_normed = mx::astype(
        mx::fast::rms_norm(mlp_input, lw.mlp_norm, config.text.rms_norm_eps),
        h.dtype());
    tap("mlp_normed", mlp_normed); dump("mlp_normed", mlp_normed);
    mx::array expert_out = moe(mlp_normed, lw);
    tap("expert_out", expert_out); dump("expert_out", expert_out);
    // The MLP convolution residual is the attention-convolution output
    // (`post_attn`), which already contains the layer residual where the
    // layer is not a block boundary.  Passing the layer `residual` optional
    // here drops it on boundaries and adds `h` instead of `post_attn`
    // elsewhere.
    return short_conv(mx::astype(expert_out, h.dtype()), lw.mlp_conv,
                      state.conv[3], conv_scale, post_attn, h.dtype());
  }

  mx::array message_bank(const std::vector<mx::array> &blocks,
                         const mx::array &partial, int offset,
                         const mx::array &query) {
    std::vector<mx::array> states;
    for (size_t i = static_cast<size_t>(offset); i < blocks.size(); ++i)
      states.push_back(blocks[i]);
    states.push_back(partial);
    mx::array stacked = mx::stack(states, -2);
    mx::array bank = mx::fast::rms_norm(stacked, std::nullopt, kUnitEps);
    mx::array bank_rows = mx::expand_dims(bank, 2);       // [1,L,1,N,H]
    mx::array q_rows = mx::reshape(
        query, shape_of({1, 1, query.shape(0), 1,
                         static_cast<int64_t>(config.text.hidden_size)}));
    mx::array scores =
        mx::sum(bank_rows * q_rows, -1, false);           // [1,L,Q,N]
    scores = scores * scalar(1.0f / std::sqrt(
                                 static_cast<float>(config.text.hidden_size)));
    mx::array weights = mx::softmax(scores, std::vector<int>{-1});
    mx::array weighted = mx::expand_dims(weights, -1) *
                         mx::expand_dims(bank, 2);        // [1,L,Q,N,H]
    return mx::sum(weighted, 3, false);                   // [1,L,Q,H]
  }

  bool run(const std::vector<int> &tokens, std::vector<float> &logits,
           std::string &error) {
    if (tokens.empty()) {
      error = "empty token batch";
      return false;
    }
    if (static_cast<int>(tokens.size()) + position > options.context_size) {
      error = "request exceeds the configured context";
      return false;
    }
    const bool debug = std::getenv("ZEROMOE_MLX_DEBUG") != nullptr;
    auto check = [&](const char *name, const mx::array &a) {
      debug_check(name, a);
    };
    try {
      mx::array h = embedding(tokens);
      check("embed", h);
      if (const char *dd = std::getenv("ZEROMOE_MLX_DUMP_DIR"); dd && *dd) {
        std::filesystem::create_directories(dd);
        mx::save(std::string(dd) + "/cpp_embed.npy", h);
      }
      std::vector<mx::array> blocks;
      mx::array prelude_h = empty_array();
      std::vector<mx::array> prelude_blocks;
      bool have_prelude = false;
      mx::array bank_partial = empty_array();
      int bank_offset = 0;
      std::vector<mx::array> bank_blocks;
      mx::array messages = empty_array();
      bool have_messages = false;
      const int core_start = config.text.loop.core_start;
      const int core_end = config.text.loop.core_end;
      const bool looped = config.text.loop.num_passes > 0 &&
                          core_start > 0 && core_end > core_start;
      const bool decode_step = tokens.size() == 1;
      const size_t prefetch_window = static_cast<size_t>(
          std::clamp(options.expert_prefetch_window, 1, 16));
      if (decode_step && options.expert_prefetch && !last_routes.empty()) {
        const size_t n = std::min(prefetch_window, schedule.size());
        for (size_t v = 0; v < n; ++v)
          if (!last_routes[v].empty())
            enqueue_prefetch(schedule[v].first, last_routes[v]);
      }

      for (size_t visit = 0; visit < schedule.size(); ++visit) {
        const int layer = schedule[visit].first;
        const int pass = schedule[visit].second;
        if (looped && layer == core_start) {
          if (!have_prelude) {
            prelude_h = h;
            prelude_blocks = blocks;
            have_prelude = true;
          } else {
            bank_partial = unit_rms(mx::astype(h, mx::float32));
            bank_offset = static_cast<int>(prelude_blocks.size()) + 1;
            bank_blocks = blocks;
            h = prelude_h;
            blocks = prelude_blocks;
            have_messages = true;
          }
        }
        if (have_messages && pass > 0 && layer >= core_start &&
            layer < core_end) {
          const LayerWeights &lw = layers[static_cast<size_t>(layer)];
          if (lw.loop_message_query.size() != 0)
            messages = message_bank(bank_blocks, bank_partial, bank_offset,
                                    lw.loop_message_query);
        } else {
          have_messages = false;
        }
        const mx::array *msg =
            (have_messages && pass > 0 && layer >= core_start &&
             layer < core_end)
                ? &messages
                : nullptr;
        current_visit = static_cast<int>(visit);
        h = run_layer(layers[static_cast<size_t>(layer)], h, blocks,
                      visits[visit], msg);
        if (decode_step && options.expert_prefetch) {
          const size_t next_visit = visit + prefetch_window;
          if (next_visit < schedule.size() && !last_routes[next_visit].empty())
            enqueue_prefetch(schedule[next_visit].first,
                             last_routes[next_visit]);
        }
        if (const char *dd = std::getenv("ZEROMOE_MLX_DUMP_DIR"); dd && *dd) {
          std::filesystem::create_directories(dd);
          char path[512];
          std::snprintf(path, sizeof(path), "%s/cpp_visit_%02zu.npy", dd,
                        visit);
          mx::save(path, h);
          if (visit == 0)
            mx::save(std::string(dd) + "/cpp_layer0_out.npy", h);
        }
        if (debug && (visit < 3 || visit == schedule.size() - 1)) {
          char name[64];
          std::snprintf(name, sizeof(name), "visit_%zu_layer_%d", visit, layer);
          check(name, h);
        }
        if ((visit + 1) % 12 == 0)
          mx::clear_cache();
      }

      if (const char *dd = std::getenv("ZEROMOE_MLX_DUMP_DIR"); dd && *dd) {
        std::filesystem::create_directories(dd);
        mx::save(std::string(dd) + "/cpp_final_h.npy", h);
      }
      mx::array h_n = unit_rms(mx::astype(h, mx::float32));
      mx::array final_mix = attn_res_mix(blocks, h_n, final_query,
                                         config.text.hidden_size);
      final_mix = mx::reshape(slice_axis(final_mix, 2, 0, 1),
                              shape_of({1, static_cast<int64_t>(tokens.size()),
                                        config.text.hidden_size}));
      check("final_mix", final_mix);
      mx::array normed = mx::astype(
          mx::fast::rms_norm(final_mix, final_norm,
                             config.text.rms_norm_eps),
          mx::bfloat16);
      check("final_norm", normed);
      mx::array all = mx::astype(qmatmul(normed, lm_head), mx::float32);
      check("logits_raw", all);
      if (config.text.final_logit_softcapping != 0.0f) {
        const float cap = config.text.final_logit_softcapping;
        all = mx::tanh(all / scalar(cap)) * scalar(cap);
      }
      const int vocab = std::min(config.text.unpadded_vocab_size,
                                 config.text.vocab_size);
      all = mx::contiguous(slice_axis(all, 2, 0, vocab));
      if (const char *dd = std::getenv("ZEROMOE_MLX_DUMP_DIR"); dd && *dd) {
        std::filesystem::create_directories(dd);
        mx::save(std::string(dd) + "/cpp_logits_all.npy", all);
      }
      mx::array last = mx::reshape(
          slice_axis(all, 1, static_cast<int>(tokens.size()) - 1,
                     static_cast<int>(tokens.size())),
          shape_of({static_cast<int64_t>(vocab)}));
      mx::eval(last);
      last.wait();
      const float *data = last.data<float>();
      logits.assign(data, data + vocab);
      if (std::getenv("ZEROMOE_MLX_DEBUG")) {
        float lo = std::numeric_limits<float>::infinity();
        float hi = -std::numeric_limits<float>::infinity();
        int arg = 0;
        size_t bad = 0;
        for (int i = 0; i < vocab; ++i) {
          const float v = data[i];
          if (!std::isfinite(v))
            ++bad;
          if (v < lo)
            lo = v;
          if (v > hi) {
            hi = v;
            arg = i;
          }
        }
        std::fprintf(stderr,
                     "[MLX-DBG] logits min=%g max=%g argmax=%d nonfinite=%zu\n",
                     lo, hi, arg, bad);
      }
      position += static_cast<int>(tokens.size());
      return true;
    } catch (const std::exception &e) {
      error = e.what();
      return false;
    }
  }

  void preload_experts(int per_layer) {
    if (!experts || per_layer <= 0)
      return;
    const auto t0 = std::chrono::steady_clock::now();
    for (int layer = 0; layer < config.text.num_hidden_layers; ++layer) {
      const int n = std::min(per_layer, config.text.n_routed_experts);
      std::vector<int> ids(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i)
        ids[static_cast<size_t>(i)] = i;
      experts->get_many(layer, ids);
      mx::clear_cache();
    }
    const double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    std::fprintf(stderr,
                 "[MLX] preloaded %d experts/layer in %.2f s (%.2f GiB)\n",
                 per_layer, s, experts->resident_bytes / 1073741824.0);
  }

  void reset() {
    init_visits();
    position = 0;
  }
};

MlxInkling2::MlxInkling2() : impl_(std::make_unique<Impl>()) {}
MlxInkling2::~MlxInkling2() = default;

bool MlxInkling2::load(const std::string &model_dir,
                       const MlxSessionOptions &options, std::string &error) {
  if (!config_.load(model_dir, error))
    return false;
  if (!tokenizer_.load(model_dir, error))
    return false;
  impl_->config = config_;
  impl_->options = options;
  if (!impl_->store.open(model_dir, error))
    return false;
  {
    std::string store_dir = options.expert_store;
    if (store_dir.empty()) {
      const std::string candidate = model_dir + "/zeromoe_expert_store";
      if (std::filesystem::exists(candidate + "/manifest.json"))
        store_dir = candidate;
    }
    if (!store_dir.empty()) {
      impl_->disk_store = std::make_unique<MlxExpertStore>();
      if (!impl_->disk_store->open(store_dir, error)) {
        impl_->disk_store.reset();
        if (!options.expert_store.empty())
          return false;
        std::fprintf(stderr,
                     "[MLX] expert store unavailable, using safetensors: %s\n",
                     error.c_str());
      } else {
        std::fprintf(stderr, "[MLX] using compact expert store %s\n",
                     store_dir.c_str());
      }
    }
  }
  impl_->build_schedule();
  impl_->build_plan();
  plan_ = impl_->plan;
  if (!impl_->load_dense(error))
    return false;
  impl_->init_visits();
  impl_->position = 0;
  // Cap the pin budget at 75% of the estimated cache slots, so a small
  // --expert-cache-gib cannot pin away the dynamic reserve.
  const size_t est_slots = impl_->plan.expert_cache_bytes / 4500000ull;
  const size_t pin_cap = std::min<size_t>(
      static_cast<size_t>(std::max(0, options.pinned_experts)),
      est_slots * 3 / 4);
  impl_->experts = std::make_unique<ExpertCache>(
      impl_->store, impl_->config, impl_->plan.expert_cache_bytes,
      impl_->disk_store.get(), options.expert_evict_freq_bonus,
      options.pin_threshold, pin_cap);
  // Bound MLX's transient buffer cache before the preload allocates experts.
  mx::set_cache_limit(256ull << 20);
  if (options.preload_experts_per_layer > 0)
    impl_->preload_experts(options.preload_experts_per_layer);
  if (!options.usage_file.empty() &&
      !preload_usage(options.usage_file, options.usage_preload_fraction,
                     error))
    return false;
  impl_->last_routes.resize(impl_->schedule.size());
  impl_->start_prefetch();
  position_ = 0;
  if (options.verbose) {
    std::fprintf(stderr,
                 "[MLX] %s: dense %.2f GiB, expert store %.2f GiB, "
                 "state %.2f GiB, workspace %.2f GiB\n",
                 options.verbose ? "plan" : "", impl_->plan.dense_bytes / 1073741824.0,
                 impl_->plan.expert_bytes_on_disk / 1073741824.0,
                 impl_->plan.state_bytes / 1073741824.0,
                 impl_->plan.workspace_bytes / 1073741824.0);
    std::fprintf(stderr,
                 "[MLX] unified budget %.2f GiB (recommended %.2f GiB), "
                 "expert cache %.2f GiB\n",
                 impl_->plan.budget / 1073741824.0,
                 impl_->plan.recommended_working_set / 1073741824.0,
                 impl_->plan.expert_cache_bytes / 1073741824.0);
  }
  return true;
}

bool MlxInkling2::forward(const std::vector<int> &tokens,
                          std::vector<float> &logits, std::string &error) {
  const bool ok = impl_->run(tokens, logits, error);
  if (ok) {
    position_ = impl_->position;
    if (impl_->options.expert_repin && impl_->experts)
      impl_->experts->repin(impl_->options.expert_repin_swaps,
                            impl_->options.expert_repin_min_hits);
  }
  return ok;
}

void MlxInkling2::reset() {
  impl_->reset();
  position_ = 0;
}

int MlxInkling2::sample(const std::vector<float> &logits,
                        const MlxSamplingOptions &options) const {
  if (logits.empty())
    return 0;
  if (options.temperature <= 0.0f) {
    int best = 0;
    for (int i = 1; i < static_cast<int>(logits.size()); ++i)
      if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)])
        best = i;
    return best;
  }
  std::mt19937_64 rng(options.seed);
  std::vector<double> probs(logits.size());
  const double inv_t = 1.0 / static_cast<double>(options.temperature);
  double max_logit = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < logits.size(); ++i) {
    probs[i] = static_cast<double>(logits[i]) * inv_t;
    max_logit = std::max(max_logit, probs[i]);
  }
  double total = 0.0;
  for (auto &p : probs) {
    p = std::exp(p - max_logit);
    total += p;
  }
  if (!(total > 0.0))
    return 0;
  for (auto &p : probs)
    p /= total;
  if (options.top_p > 0.0f && options.top_p < 1.0f) {
    std::vector<size_t> order(probs.size());
    for (size_t i = 0; i < order.size(); ++i)
      order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return probs[a] > probs[b]; });
    double cumulative = 0.0;
    size_t keep = order.size();
    for (size_t i = 0; i < order.size(); ++i) {
      cumulative += probs[order[i]];
      if (cumulative >= options.top_p) {
        keep = i + 1;
        break;
      }
    }
    double kept_total = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      kept_total += probs[order[i]];
    }
    std::fill(probs.begin(), probs.end(), 0.0);
    for (size_t i = 0; i < keep; ++i)
      probs[order[i]] = probs[order[i]] / kept_total;
  }
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  const double target = dist(rng);
  double cumulative = 0.0;
  for (size_t i = 0; i < probs.size(); ++i) {
    cumulative += probs[i];
    if (target <= cumulative)
      return static_cast<int>(i);
  }
  return static_cast<int>(probs.size()) - 1;
}

bool MlxInkling2::dump_usage(const std::string &path,
                              std::string &error) const {
  if (!impl_)
    return false;
  std::unordered_map<int, std::vector<std::pair<int, uint64_t>>> by_layer;
  for (const auto &[key, count] : impl_->usage_counts) {
    const int layer = static_cast<int>(key >> 32);
    const int expert = static_cast<int>(key & 0xffffffffu);
    by_layer[layer].push_back({expert, count});
  }
  std::ofstream out(path);
  if (!out) {
    error = "cannot write usage file " + path;
    return false;
  }
  std::vector<int> layers;
  layers.reserve(by_layer.size());
  for (const auto &[layer, _] : by_layer)
    layers.push_back(layer);
  std::sort(layers.begin(), layers.end());
  for (int layer : layers) {
    auto &vec = by_layer[layer];
    std::sort(vec.begin(), vec.end(), [](const auto &a, const auto &b) {
      if (a.second != b.second)
        return a.second > b.second;
      return a.first < b.first;
    });
    for (const auto &[expert, count] : vec)
      out << layer << " " << expert << " " << count << "\n";
  }
  return true;
}

bool MlxInkling2::preload_usage(const std::string &path, double fraction,
                                std::string &error) {
  if (!impl_ || !impl_->experts)
    return false;
  std::ifstream in(path);
  if (!in) {
    error = "cannot read usage file " + path;
    return false;
  }
  std::unordered_map<int, std::vector<std::pair<uint64_t, int>>> by_layer;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream ss(line);
    int layer = 0, expert = 0;
    uint64_t count = 0;
    if (!(ss >> layer >> expert >> count))
      continue;
    by_layer[layer].push_back({count, expert});
  }
  if (by_layer.empty()) {
    error = "usage file has no entries";
    return false;
  }
  for (auto &[layer, vec] : by_layer) {
    (void)layer;
    std::sort(vec.begin(), vec.end(), [](const auto &a, const auto &b) {
      if (a.first != b.first)
        return a.first > b.first;
      return a.second < b.second;
    });
  }
  const int n_layers = impl_->config.text.num_hidden_layers;
  auto key = [](int layer, int expert) {
    return (static_cast<uint64_t>(layer) << 32) |
           static_cast<uint32_t>(expert);
  };
  const size_t pin_budget = impl_->experts->pin_capacity;
  std::unordered_set<uint64_t> selected;
  const auto start = std::chrono::steady_clock::now();

  // Tier 1: CUDA pinned_vram_capacity / pin_strategy. The selected experts
  // are loaded and then excluded from LFRU eviction.
  if (pin_budget > 0) {
    if (impl_->options.pin_strategy == "global_topn") {
      for (const auto &[layer, vec] : by_layer) {
        const int take = std::min<int>(
            std::max(0, impl_->options.pin_global_floor_per_layer),
            static_cast<int>(vec.size()));
        for (int i = 0; i < take && selected.size() < pin_budget; ++i)
          selected.insert(key(layer, vec[i].second));
      }
      std::vector<std::tuple<uint64_t, int, int>> all;
      for (const auto &[layer, vec] : by_layer)
        for (const auto &[count, expert] : vec)
          all.emplace_back(count, layer, expert);
      std::sort(all.begin(), all.end(), [](const auto &a, const auto &b) {
        if (std::get<0>(a) != std::get<0>(b))
          return std::get<0>(a) > std::get<0>(b);
        return std::tie(std::get<1>(a), std::get<2>(a)) <
               std::tie(std::get<1>(b), std::get<2>(b));
      });
      for (const auto &[count, layer, expert] : all) {
        (void)count;
        if (selected.size() >= pin_budget)
          break;
        selected.insert(key(layer, expert));
      }
    } else {
      int topk = impl_->options.pin_topk_per_layer;
      if (topk <= 0)
        topk = static_cast<int>((pin_budget + n_layers - 1) / n_layers);
      for (int layer = 0; layer < n_layers && selected.size() < pin_budget;
           ++layer) {
        auto it = by_layer.find(layer);
        if (it == by_layer.end())
          continue;
        const int take = std::min<int>(
            {topk, static_cast<int>(it->second.size()),
             static_cast<int>(pin_budget - selected.size())});
        for (int i = 0; i < take; ++i)
          selected.insert(key(layer, it->second[i].second));
      }
    }
  }

  size_t pinned_loaded = 0;
  for (int layer = 0; layer < n_layers; ++layer) {
    auto it = by_layer.find(layer);
    if (it == by_layer.end())
      continue;
    std::vector<int> ids;
    for (const auto &[count, expert] : it->second) {
      (void)count;
      if (selected.count(key(layer, expert)))
        ids.push_back(expert);
    }
    for (size_t i = 0; i < ids.size(); i += 16) {
      const size_t n = std::min<size_t>(16, ids.size() - i);
      std::vector<int> chunk(ids.begin() + i, ids.begin() + i + n);
      impl_->experts->get_many(layer, chunk);
      for (int expert : chunk) {
        impl_->experts->pin(layer, expert);
        ++pinned_loaded;
      }
    }
  }

  // Tier 2: pin_vram_lru_fraction. Prewarm the next-ranked experts per layer
  // but leave them evictable, so decode has a warm working set without
  // permanently consuming the dynamic reserve.
  size_t tier2_loaded = 0;
  const double tier2_fraction = std::clamp(fraction, 0.0, 0.95);
  if (tier2_fraction > 0.0) {
    double avg_bytes = 4500000.0;
    if (!impl_->experts->entries.empty()) {
      const double measured =
          static_cast<double>(impl_->experts->resident_bytes) /
          static_cast<double>(impl_->experts->entries.size());
      if (measured > 0)
        avg_bytes = measured;
    }
    const size_t slots = static_cast<size_t>(
        static_cast<double>(impl_->experts->capacity_bytes) / avg_bytes);
    const int per_layer =
        std::max(1, static_cast<int>(std::lround(
                        tier2_fraction *
                        (static_cast<double>(slots) / n_layers))));
    for (int layer = 0; layer < n_layers; ++layer) {
      auto it = by_layer.find(layer);
      if (it == by_layer.end())
        continue;
      std::vector<int> ids;
      for (const auto &[count, expert] : it->second) {
        (void)count;
        if (!selected.count(key(layer, expert)) &&
            ids.size() < static_cast<size_t>(per_layer))
          ids.push_back(expert);
      }
      for (size_t i = 0; i < ids.size(); i += 16) {
        const size_t n = std::min<size_t>(16, ids.size() - i);
        std::vector<int> chunk(ids.begin() + i, ids.begin() + i + n);
        impl_->experts->get_many(layer, chunk);
        tier2_loaded += n;
      }
    }
  }

  const double seconds = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start)
                             .count();
  std::fprintf(stderr,
               "[MLX] usage preload: %zu pinned, %zu prewarmed, %zu resident "
               "(%.2f GiB), %zu pinned total in %.2f s\n",
               pinned_loaded, tier2_loaded, impl_->experts->entries.size(),
               impl_->experts->resident_bytes / 1073741824.0,
               impl_->experts->pinned.size(), seconds);
  return true;
}

MlxInkling2::Stats MlxInkling2::stats() const {
  Stats out;
  if (impl_ && impl_->experts) {
    out.expert_hits = impl_->experts->hits;
    out.expert_misses = impl_->experts->misses;
    out.expert_evictions = impl_->experts->evictions;
    out.resident_expert_bytes = impl_->experts->resident_bytes;
    out.resident_experts = impl_->experts->entries.size();
    out.expert_load_seconds = impl_->experts->load_seconds;
    out.expert_raw_seconds = impl_->experts->raw_seconds;
    out.expert_copy_seconds = impl_->experts->copy_seconds;
    out.route_wait_seconds = impl_->route_wait_seconds;
    out.host_dispatch_seconds = impl_->host_dispatch_seconds;
    out.pinned_experts = impl_->experts->pinned.size();
    out.pin_evictions = impl_->experts->pin_evictions;
    out.prefetch_added = impl_->experts->prefetch_added;
    out.prefetch_used = impl_->experts->prefetch_used;
    out.prefetch_dropped = impl_->experts->prefetch_dropped;
    out.prefetch_jobs = impl_->prefetch_jobs.load(std::memory_order_relaxed);
    out.prefetch_seconds =
        static_cast<double>(impl_->prefetch_ns.load(std::memory_order_relaxed)) /
        1e9;
  }
  return out;
}

} // namespace zeromoe::mlx
