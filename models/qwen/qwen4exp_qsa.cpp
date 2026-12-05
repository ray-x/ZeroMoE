#include "ggml_qwen4exp_graph_internal.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)

#include <cmath>
#include <map>
#include <vector>

namespace qwen4exp_graph {
namespace {

constexpr int kPool = 4;  // positions per pooled block (compress_ratios on every QSA layer)

struct LayerKeys {
  std::vector<float> raw, pool;  // host copies [rows, dim]
  size_t raw_offset = 0, pool_offset = 0;  // in the device buffer
};

// One request stream. The host rows [0, host_valid) are current; the device rows [0, device_valid) are current. A decode
// step makes the device newer than the host, a prefill batch the host newer than the device.
struct State {
  const StreamingEngine *engine = nullptr;
  int dim = 0, heads = 0, top_k = 0, rows = 0;
  int host_valid = 0, device_valid = 0;
  std::map<int, LayerKeys> layers;
  ggml_backend_buffer_t buffer = nullptr;
  int device_rows = 0, device_id = 0;
} g_qsa;

void free_device() {
  if (g_qsa.buffer)
    ggml_backend_buffer_free(g_qsa.buffer);
  g_qsa.buffer = nullptr;
  g_qsa.device_rows = g_qsa.device_valid = 0;
}

float *device_addr(size_t offset) {
  return reinterpret_cast<float *>(static_cast<char *>(ggml_backend_buffer_get_base(g_qsa.buffer)) + offset);
}

// Copies rows [from, to) of every layer between the host and the device copies.
bool copy_rows(int from, int to, bool to_host) {
  if (to <= from)
    return true;
  if (!g_qsa.buffer || cudaSetDevice(g_qsa.device_id) != cudaSuccess)
    return false;
  const size_t row = static_cast<size_t>(g_qsa.dim) * sizeof(float);
  for (auto &[layer, keys] : g_qsa.layers) {
    const auto move = [&](float *host, float *device, size_t first, size_t count) {
      void *h = host + first * g_qsa.dim, *d = device + first * g_qsa.dim;
      return count == 0 ||
             cudaMemcpy(to_host ? h : d, to_host ? d : h, count * row, cudaMemcpyDefault) == cudaSuccess;
    };
    if (!move(keys.raw.data(), device_addr(keys.raw_offset), from, to - from) ||
        !move(keys.pool.data(), device_addr(keys.pool_offset), from / kPool, to / kPool - from / kPool))
      return false;
  }
  return cudaDeviceSynchronize() == cudaSuccess;
}

// Brings host rows [0, rows) up to date from the device.
bool host_has(int rows) {
  if (g_qsa.host_valid >= rows)
    return true;
  if (g_qsa.device_valid < rows || !copy_rows(g_qsa.host_valid, rows, true))
    return false;
  g_qsa.host_valid = rows;
  return true;
}

std::vector<int> sparse_layers(const StreamingEngine &engine) {
  std::vector<int> out;
  for (int l = 0; l < engine.model_file.architecture_config.n_layers; ++l)
    if (qsa_layer(engine, l))
      out.push_back(l);
  return out;
}

bool init_state(const StreamingEngine &engine) {
  const int dim = engine.model_file.get_config_int("attention.indexer.key_length");
  const int heads = engine.model_file.get_config_int("attention.indexer.head_count");
  const int top_k = engine.model_file.get_config_int("attention.indexer.top_k");
  if (dim <= 0 || heads <= 0 || top_k <= 0 || top_k % kPool != 0 || engine.max_t <= 0) {
    LOG_ERROR("[QSA] unusable indexer parameters: dim=%d heads=%d top_k=%d context=%d\n", dim, heads, top_k,
              engine.max_t);
    return false;
  }
  if (g_qsa.engine == &engine && g_qsa.rows == engine.max_t)
    return true;
  free_device();
  g_qsa = State{};
  g_qsa.engine = &engine;
  g_qsa.dim = dim;
  g_qsa.heads = heads;
  g_qsa.top_k = top_k;
  g_qsa.rows = engine.max_t;
  for (int l : sparse_layers(engine)) {
    LayerKeys &keys = g_qsa.layers[l];
    keys.raw.assign(static_cast<size_t>(g_qsa.rows) * dim, 0.0f);
    keys.pool.assign(static_cast<size_t>(g_qsa.rows / kPool + 1) * dim, 0.0f);
  }
  LOG_INFO("[QSA] sparse attention on %zu layers: %d heads x %d, top_k %d, blocks of %d\n", g_qsa.layers.size(), heads,
           dim, top_k, kPool);
  return true;
}

// The decode graph's key caches: raw [dim, capacity] and pooled [dim, capacity / 4 + 1] (the last row takes the pool of a
// step that completes no block).
bool ensure_device(FullGraph &g) {
  const int capacity = g.kv_capacity;
  if (g_qsa.buffer && g_qsa.device_rows >= capacity && g_qsa.device_id == g.device)
    return true;
  if (g_qsa.device_valid > g_qsa.host_valid && !host_has(g_qsa.device_valid))
    return false;
  free_device();
  const size_t row = static_cast<size_t>(g_qsa.dim) * sizeof(float);
  const auto aligned = [](size_t n) { return (n + 255) / 256 * 256; };
  size_t bytes = 0;
  for (auto &[layer, keys] : g_qsa.layers) {
    keys.raw_offset = bytes;
    bytes += aligned(capacity * row);
    keys.pool_offset = bytes;
    bytes += aligned((capacity / kPool + 1) * row);
  }
  g_qsa.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(g.cuda), bytes);
  if (!g_qsa.buffer) {
    LOG_ERROR("[QSA] could not allocate the %.1f MiB decode key cache\n", bytes / 1048576.0);
    return false;
  }
  ggml_backend_buffer_set_usage(g_qsa.buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
  ggml_backend_buffer_clear(g_qsa.buffer, 0);
  g_qsa.device_rows = capacity;
  g_qsa.device_id = g.device;
  return true;
}

ggml_tensor *rotate(FullGraph &g, ggml_context *ctx, ggml_tensor *x, ggml_tensor *positions) {
  const auto &c = g.engine->model_file.architecture_config;
  return ggml_rope_ext(ctx, x, positions, nullptr, c.rope_n_rot > 0 ? c.rope_n_rot : g.hd, GGML_ROPE_TYPE_NEOX,
                       c.rope_n_ctx_orig, g.engine->model_file.get_config_float("rope.freq_base", 10000.0f),
                       c.rope_freq_scale, c.rope_ext_factor, c.rope_attn_factor, 32.0f, 1.0f);
}

ggml_tensor *normed(FullGraph &g, ggml_context *ctx, ggml_tensor *x, ggml_tensor *weight) {
  return ggml_mul(ctx, ggml_rms_norm(ctx, x, g.engine->model_file.architecture_config.eps), weight);
}

// Mean of the kPool rows of each block: members [dim, kPool, n] -> [dim, n].
ggml_tensor *block_mean(ggml_context *ctx, ggml_tensor *members) {
  ggml_tensor *sum = nullptr;
  for (int i = 0; i < kPool; ++i) {
    ggml_tensor *slice = ggml_view_2d(ctx, members, members->ne[0], members->ne[2], members->nb[2], i * members->nb[1]);
    sum = sum ? ggml_add(ctx, sum, slice) : ggml_cont(ctx, slice);
  }
  return ggml_scale(ctx, sum, 1.0f / kPool);
}

ggml_tensor *input(FullGraph &g, ggml_context *ctx, ggml_type type, std::vector<int64_t> shape, const std::string &name) {
  size_t n = ggml_type_size(type);
  for (int64_t d : shape)
    n *= static_cast<size_t>(d);
  return host_input(g, ctx, type, shape, n, name.c_str());
}

// One query at position p: the blocks that end at or before p, and the cells of p's own incomplete block.
void fill_query(const QsaShared &s, int query, int p, int64_t n_kv) {
  const int visible = std::min((p + 1) / kPool, s.n_pool);
  auto *pool_mask = static_cast<ggml_fp16_t *>(s.pool_mask->data) + static_cast<size_t>(query) * s.n_pool;
  std::fill_n(pool_mask, visible, ggml_fp32_to_fp16(0.0f));
  std::fill_n(pool_mask + visible, s.n_pool - visible, ggml_fp32_to_fp16(-INFINITY));
  static_cast<float *>(s.visible->data)[query] = static_cast<float>(visible);
  int32_t *tail = static_cast<int32_t *>(s.tail->data) + query * (kPool - 1);
  int cell = (p + 1) / kPool * kPool;
  for (int i = 0; i < kPool - 1; ++i, ++cell)
    tail[i] = cell <= p ? cell : static_cast<int32_t>(n_kv);
}

// Builds the graph's shared selection inputs and constants over n_pool pooled keys and n_kv cells.
bool shared_selection(FullGraph &g, ggml_context *ctx, int64_t n_kv, QsaShared &s) {
  s.n_top = std::min(s.n_pool, g_qsa.top_k / kPool);
  s.n_sel = kPool * s.n_top + kPool - 1;
  s.pool_mask = input(g, ctx, GGML_TYPE_F16, {s.n_pool, g.S}, "qsa_pool_mask");
  s.tail = input(g, ctx, GGML_TYPE_I32, {kPool - 1, g.S}, "qsa_tail");
  s.visible = input(g, ctx, GGML_TYPE_F32, {1, g.S}, "qsa_visible");
  if (!s.pool_mask || !s.tail || !s.visible)
    return false;
  s.weights = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g_qsa.heads, g.S),
                        1.0f / std::sqrt(static_cast<float>(g_qsa.dim)));
  s.offsets = ggml_arange(ctx, 0.0f, static_cast<float>(kPool), 1.0f);
  s.dump = ggml_arange(ctx, static_cast<float>(n_kv), static_cast<float>(n_kv + s.n_sel), 1.0f);
  return true;
}

// Scores the pooled keys [dim, 1, n_pool] and returns the F16 mask [n_kv, S]: 0 on the cells of the picked blocks and
// the tail, -inf elsewhere. Dead slots (an invisible pick, a missing tail cell) are scattered to their own rows past n_kv.
ggml_tensor *selection_mask(FullGraph &g, ggml_context *ctx, const QsaShared &s, ggml_tensor *q, ggml_tensor *keys,
                            int64_t n_kv) {
  const int S = g.S, picked = kPool * s.n_top;
  ggml_tensor *score = ggml_lightning_indexer(ctx, q, keys, s.weights, s.pool_mask);  // [n_pool, S]
  ggml_tensor *top = ggml_cast(ctx, ggml_top_k(ctx, score, s.n_top), GGML_TYPE_F32);   // [n_top, S]
  const auto per_cell = [&](ggml_tensor *per_block) {  // [n_top, S] -> [kPool * n_top, S]
    ggml_tensor *t = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, per_block, 1, s.n_top, S), kPool, s.n_top, S, 1);
    return ggml_reshape_2d(ctx, t, picked, S);
  };

  // a block is visible to a query if its index is below the query's visible count
  ggml_tensor *live_pool = ggml_repeat_4d(ctx, s.visible, s.n_top, S, 1, 1);
  live_pool = per_cell(ggml_clamp(ctx, ggml_sub(ctx, live_pool, top), 0.0f, 1.0f));
  ggml_tensor *cells = ggml_scale(ctx, per_cell(top), static_cast<float>(kPool));
  cells = ggml_reshape_3d(ctx, cells, kPool, s.n_top, S);
  cells = ggml_reshape_2d(ctx, ggml_add(ctx, cells, s.offsets), picked, S);

  ggml_tensor *tail = ggml_cast(ctx, s.tail, GGML_TYPE_F32);
  ggml_tensor *live_tail = ggml_clamp(ctx, ggml_scale_bias(ctx, tail, -1.0f, static_cast<float>(n_kv)), 0.0f, 1.0f);
  ggml_tensor *idx = ggml_concat(ctx, cells, tail, 0);           // [n_sel, S]
  ggml_tensor *live = ggml_concat(ctx, live_pool, live_tail, 0);  // [n_sel, S]

  ggml_tensor *dump = ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, s.dump, s.n_sel, 1), s.n_sel, S, 1, 1);
  idx = ggml_add(ctx, ggml_mul(ctx, ggml_sub(ctx, idx, dump), live), dump);
  ggml_tensor *rows = ggml_cast(ctx, idx, GGML_TYPE_I32);

  const auto constant = [&](int64_t n, float value) {
    ggml_tensor *t = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n, 1, 1, 1), value);
    t = ggml_repeat_4d(ctx, t, n, S, 1, 1);
    return ggml_reshape_3d(ctx, t, 1, n, S);
  };
  ggml_tensor *mask = ggml_set_rows(ctx, constant(n_kv + s.n_sel, -INFINITY), constant(s.n_sel, 0.0f),
                                    ggml_reshape_3d(ctx, rows, s.n_sel, S, 1));
  return ggml_cont(ctx, ggml_view_2d(ctx, mask, n_kv, S, mask->nb[2], 0));  // flash attention needs it contiguous
}

}  // namespace

bool qsa_layer(const StreamingEngine &engine, int layer) {
  return engine.qwen4exp_sparse_attention && engine.family_ops.family == ModelFamily::Qwen4Exp &&
         layer < engine.model_file.architecture_config.n_layers &&
         engine.model_file.tensors.count("blk." + std::to_string(layer) + ".indexer.k_proj.weight") != 0;
}

bool qsa_build(FullGraph &g, ggml_context *ctx, ggml_tensor *cur, int layer, int64_t n_kv, ggml_tensor **mask,
               int *n_kv_max) {
  const StreamingEngine &engine = *g.engine;
  *mask = g.attn_mask;
  *n_kv_max = 0;
  if (engine.mtp_enabled || engine.prompt_cache || engine.qwen4exp_wide_export || g.gpu1 || g.ranged() ||
      (g.decode_mode && g.S != 1) || g.position_ids_per_token != 1) {
    LOG_ERROR("[QSA] sparse attention does not support MTP, the prompt cache, a decode window, a second GPU or a layer "
              "range; set qwen4exp_sparse_attention = false\n");
    return false;
  }
  if (!g.graph || !init_state(engine) || g_qsa.layers.count(layer) == 0)
    return false;
  const int dim = g_qsa.dim;
  ggml_tensor *w_k = dense_weight(g, ctx, layer, "indexer.k_proj.weight");
  ggml_tensor *w_q = dense_weight(g, ctx, layer, "indexer.q_proj.weight");
  ggml_tensor *w_kn = dense_weight(g, ctx, layer, "indexer.k_norm.weight");
  ggml_tensor *w_qn = dense_weight(g, ctx, layer, "indexer.q_norm.weight");
  if (!w_k || !w_q || !w_kn || !w_qn || w_k->ne[1] != dim || w_q->ne[1] != static_cast<int64_t>(dim) * g_qsa.heads) {
    LOG_ERROR("[QSA] layer %d: indexer weights are missing or have an unexpected shape\n", layer);
    return false;
  }
  ggml_tensor *k_raw = ggml_mul_mat(ctx, w_k, cur);  // [dim, S]
  const std::string suffix = std::to_string(layer);
  QsaShared &s = g.qsa_shared;
  const bool first = s.n_pool == 0 && !s.block_pos && !s.write_pos;  // the graph's first sparse layer

  ggml_tensor *pooled = nullptr;  // [dim, n_pool]
  if (g.decode_mode) {
    if (!ensure_device(g))
      return false;
    if (first) {
      s.decode = true;
      s.n_pool = g.kv_capacity / kPool;
      s.write_pos = input(g, ctx, GGML_TYPE_I32, {1}, "qsa_write_pos");
      s.block_rows = input(g, ctx, GGML_TYPE_I32, {kPool}, "qsa_block_rows");
      s.pool_write = input(g, ctx, GGML_TYPE_I32, {1}, "qsa_pool_write");
      s.block_pos = input(g, ctx, GGML_TYPE_I32, {1}, "qsa_block_pos");
      if (!s.write_pos || !s.block_rows || !s.pool_write || !s.block_pos)
        return false;
      s.select = g.kv_capacity > g_qsa.top_k && s.n_pool > 0;
      if (s.select && !shared_selection(g, ctx, n_kv, s))
        return false;
    }
    const LayerKeys &keys = g_qsa.layers.at(layer);
    ggml_tensor *raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, g.kv_capacity);
    ggml_tensor *pool = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, s.n_pool + 1);
    if (ggml_backend_tensor_alloc(g_qsa.buffer, raw, device_addr(keys.raw_offset)) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(g_qsa.buffer, pool, device_addr(keys.pool_offset)) != GGML_STATUS_SUCCESS)
      return false;
    ggml_set_name(raw, ("qsa_raw_cache_" + suffix).c_str());
    ggml_set_name(pool, ("qsa_pool_cache_" + suffix).c_str());
    ggml_tensor *raw_updated = ggml_set_rows(ctx, raw, k_raw, s.write_pos);
    ggml_tensor *members = ggml_get_rows(ctx, raw_updated, s.block_rows);  // [dim, 4]
    members = ggml_reshape_3d(ctx, members, dim, kPool, 1);
    ggml_tensor *mean = normed(g, ctx, block_mean(ctx, members), w_kn);
    ggml_tensor *rotated = rotate(g, ctx, ggml_reshape_3d(ctx, mean, dim, 1, 1), s.block_pos);
    ggml_tensor *pool_updated = ggml_set_rows(ctx, pool, ggml_reshape_2d(ctx, rotated, dim, 1), s.pool_write);
    ggml_build_forward_expand(g.graph, pool_updated);  // the cache advances even while attention is dense
    pooled = ggml_view_2d(ctx, pool_updated, dim, s.n_pool, pool_updated->nb[1], 0);
  } else {
    const int pos_base = g.pos_base, kv_len = pos_base + g.S;
    const int prev_pools = pos_base / kPool, prev_tail = pos_base - prev_pools * kPool;
    const int n_new = kv_len / kPool - prev_pools;
    if (first) {
      s.n_pool = prev_pools + n_new;
      if (n_new > 0) {
        s.block_pos = input(g, ctx, GGML_TYPE_I32, {n_new}, "qsa_block_pos");
        if (!s.block_pos)
          return false;
        for (int i = 0; i < n_new; ++i)
          static_cast<int32_t *>(s.block_pos->data)[i] = (prev_pools + i) * kPool;
      }
      s.select = kv_len > g_qsa.top_k && s.n_pool > 0;
      if (s.select) {
        if (!shared_selection(g, ctx, n_kv, s))
          return false;
        for (int i = 0; i < g.S; ++i)
          fill_query(s, i, pos_base + i, n_kv);
      }
    }
    QsaPrefillIO io;
    io.layer = layer;
    io.raw_out = k_raw;
    ggml_tensor *members = k_raw;
    if (prev_tail > 0) {
      ggml_tensor *prev = input(g, ctx, GGML_TYPE_F32, {dim, prev_tail}, "qsa_prev_raw_" + suffix);
      if (!prev)
        return false;
      io.prev_raw = static_cast<float *>(prev->data);
      members = ggml_concat(ctx, prev, k_raw, 1);
    }
    if (n_new > 0) {
      members = ggml_cont(ctx, members);
      members = ggml_view_3d(ctx, members, dim, kPool, n_new, members->nb[1], members->nb[1] * kPool, 0);
      ggml_tensor *mean = normed(g, ctx, block_mean(ctx, members), w_kn);
      ggml_tensor *rotated = rotate(g, ctx, ggml_reshape_3d(ctx, mean, dim, 1, n_new), s.block_pos);
      io.pool_out = ggml_cont(ctx, ggml_reshape_2d(ctx, rotated, dim, n_new));
      pooled = io.pool_out;
    }
    if (prev_pools > 0) {
      ggml_tensor *prev = input(g, ctx, GGML_TYPE_F32, {dim, prev_pools}, "qsa_prev_pool_" + suffix);
      if (!prev)
        return false;
      io.prev_pool = static_cast<float *>(prev->data);
      pooled = pooled ? ggml_concat(ctx, prev, pooled, 1) : prev;
    }
    g.qsa_prefill.push_back(io);
  }

  if (!s.select)
    return true;
  ggml_tensor *q = ggml_mul_mat(ctx, w_q, cur);
  q = ggml_reshape_3d(ctx, q, dim, g_qsa.heads, g.S);
  q = rotate(g, ctx, normed(g, ctx, q, w_qn), g.positions);
  ggml_tensor *keys = ggml_reshape_3d(ctx, pooled, dim, 1, s.n_pool);
  *mask = selection_mask(g, ctx, s, q, keys, n_kv);
  *n_kv_max = s.n_sel;
  return *mask != nullptr;
}

void qsa_mark_prefill_outputs(FullGraph &g) {
  for (const QsaPrefillIO &io : g.qsa_prefill)
    for (ggml_tensor *t : {io.raw_out, io.pool_out})
      if (t) {
        ggml_set_output(t);
        ggml_build_forward_expand(g.graph, t);
      }
}

bool qsa_prefill_inputs(FullGraph &g, int pos_base) {
  if (g.qsa_prefill.empty())
    return true;
  if (pos_base == 0)
    g_qsa.host_valid = g_qsa.device_valid = 0;
  if (g_qsa.engine != g.engine || pos_base + g.S > g_qsa.rows || !host_has(pos_base)) {
    LOG_ERROR("[QSA] no index keys for a prefill batch at position %d (host %d, device %d)\n", pos_base,
              g_qsa.host_valid, g_qsa.device_valid);
    return false;
  }
  const size_t dim = g_qsa.dim, prev_pools = pos_base / kPool;
  for (const QsaPrefillIO &io : g.qsa_prefill) {
    const LayerKeys &keys = g_qsa.layers.at(io.layer);
    if (io.prev_raw)
      std::memcpy(io.prev_raw, keys.raw.data() + prev_pools * kPool * dim,
                  (pos_base - prev_pools * kPool) * dim * sizeof(float));
    if (io.prev_pool)
      std::memcpy(io.prev_pool, keys.pool.data(), prev_pools * dim * sizeof(float));
  }
  return true;
}

bool qsa_prefill_save(FullGraph &g, int pos_base) {
  if (g.qsa_prefill.empty())
    return true;
  const size_t dim = g_qsa.dim;
  for (const QsaPrefillIO &io : g.qsa_prefill) {
    LayerKeys &keys = g_qsa.layers.at(io.layer);
    ggml_backend_tensor_get(io.raw_out, keys.raw.data() + static_cast<size_t>(pos_base) * dim, 0,
                            ggml_nbytes(io.raw_out));
    if (io.pool_out)
      ggml_backend_tensor_get(io.pool_out, keys.pool.data() + static_cast<size_t>(pos_base / kPool) * dim, 0,
                              ggml_nbytes(io.pool_out));
  }
  g_qsa.host_valid = pos_base + g.S;
  g_qsa.device_valid = std::min(g_qsa.device_valid, pos_base);
  return true;
}

bool qsa_decode_inputs(FullGraph &g, int pos) {
  const QsaShared &s = g.qsa_shared;
  if (!s.decode)
    return true;
  if (g_qsa.engine != g.engine || !g_qsa.buffer || pos >= g_qsa.device_rows) {
    LOG_ERROR("[QSA] no decode key cache for position %d\n", pos);
    return false;
  }
  if (g_qsa.device_valid < pos) {
    if (g_qsa.host_valid < pos || !copy_rows(g_qsa.device_valid, pos, false)) {
      LOG_ERROR("[QSA] index keys up to position %d are not available (host %d, device %d)\n", pos, g_qsa.host_valid,
                g_qsa.device_valid);
      return false;
    }
    g_qsa.device_valid = pos;
  }
  const int block = pos / kPool;
  static_cast<int32_t *>(s.write_pos->data)[0] = pos;
  for (int i = 0; i < kPool; ++i)
    static_cast<int32_t *>(s.block_rows->data)[i] = std::min(block * kPool + i, g.kv_capacity - 1);
  static_cast<int32_t *>(s.pool_write->data)[0] = pos % kPool == kPool - 1 && block < s.n_pool ? block : s.n_pool;
  static_cast<int32_t *>(s.block_pos->data)[0] = block * kPool;
  if (s.select)
    fill_query(s, 0, pos, g.kv_capacity);
  return true;
}

void qsa_decode_done(FullGraph &g, int pos) {
  if (!g.qsa_shared.decode)
    return;
  g_qsa.device_valid = pos + 1;
  g_qsa.host_valid = std::min(g_qsa.host_valid, pos);
}

void qsa_release() {
  free_device();
  g_qsa = State{};
}

}  // namespace qwen4exp_graph

#endif  // ZEROMOE_USE_GGML_CUDA
