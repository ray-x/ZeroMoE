// GLM5Next full graph: Decode preparation and decode execution.
//
// Split out of the former single-file ggml_qwen4exp_graph.cpp; shared
// declarations live in ggml_glm5next_graph_impl.hpp.

#include "ggml_glm5next_graph_impl.hpp"
#include "full_graph_boundary_probe.hpp"
#include "ggml_bailingmoe3_graph.hpp"
#include "graph_settings_global.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)

using namespace glm5next_graph;

// `window` > 1 builds the multi-token decode pass used to verify speculative drafts: `window` tokens per
// pass over the same device state, dense attention, and the KDA state kept after every token.
static bool decode_prepare_impl(StreamingEngine &engine, int pos_base, int window) {
  const auto prepare_start = std::chrono::steady_clock::now();
  // A cluster node keeps the graph and drafts with the NextN graph; graph-native MTP runs the trunk on the graph.
  if (!graph_enabled_for(engine) ||
      (engine.mtp_enabled && !engine.mtp_graph_native && engine.cluster_layer_hi <= 0) || pos_base < 0 ||
      engine.max_t <= 0 ||
      pos_base >= engine.max_t)
    return false;
  if (g_glm5next_decode_disabled_engine == &engine)
    return false;
  const auto &c = engine.model_file.architecture_config;
  const int64_t rounded_capacity =
      ((int64_t)engine.max_t + 255) & ~((int64_t)255);
  if (rounded_capacity <= 0 || rounded_capacity > INT_MAX)
    return false;
  const int capacity = static_cast<int>(rounded_capacity);

  if (pos_base + window > capacity)
    return false;
  if (g_graph && g_graph->ready && g_graph->engine == &engine &&
      g_graph->decode_mode && g_graph->S == window && g_graph->kv_capacity >= pos_base + window &&
      g_graph->decode_last_pos + 1 == pos_base &&
      (!g_phase_cache || g_graph->placement_generation == g_phase_cache->generation()))
    return true;

  if (g_graph && g_graph->ready && g_graph->decode_mode &&
      g_graph->engine == &engine) {
    // Copying the device decode state back to the host is only valid while this is still the SAME request (the graph
    // needs a rebuild, e.g. more KV capacity). When the position does not continue the previous decode, a new
    // request has been prefilled since: the host state now belongs to that prompt, and writing the previous
    // request's recurrent state / latent KV over it makes every later turn of a session answer the earlier prompt.
    if (g_graph->decode_last_pos + 1 == pos_base) {
      if (!sync_glm5next_decode_state_to_host(*g_graph)) {
        g_glm5next_decode_disabled_engine = &engine;
        return false;
      }
    } else {
      LOG_INFO("[GGML-GLM5NEXT-FULL-DECODE] new request (position %d, previous decode ended at %d): dropping the "
               "previous decode state without a host sync\n",
               pos_base, g_graph->decode_last_pos);
    }
  }

  auto g = std::make_unique<FullGraph>();
  g->engine = &engine;
  g->native_moe_cache = bailingmoe3_hybrid_cuda_graph_enabled();
  g->topology = g_glm5next_vram_cache;
  g->device = engine.gpu_device_id >= 0 ? engine.gpu_device_id : 0;
  g->S = window;
  g->window = window;
  g->decode_mode = true;
  g->kv_capacity = capacity;
  g->decode_last_pos = pos_base - 1;
  g->D = c.hidden;
  g->HC = std::max(1, c.hc_mult);
  g->n_layers = c.n_layers;
  g->H = c.n_heads;
  g->hd = c.kda_head_dim;
  g->d_inner = g->H * g->hd;
  g->d_conv = c.ssm_conv_kernel;
  g->qk_nope = c.qk_nope;
  g->qk_rope = c.qk_rope;
  g->kv_lora = c.kv_lora;
  g->kv_cache_width = c.kv_lora + c.qk_rope;
  g->indexer_heads = c.glm5next_indexer_head_count;
  g->indexer_key_length = c.glm5next_indexer_key_length;
  g->indexer_top_k = c.glm5next_indexer_top_k;
  g->indexer_kpool = c.glm5next_indexer_kpool;
  // llama.cpp's default when the GGUF has no such key: the tokens after the last complete pool are always attended.
  g->indexer_select_tail =
      engine.model_file.get_config_int("attention.indexer.kpool_select_tail", 1) != 0;
  g->v_head = c.v_head;
  g->qk_rope = c.qk_rope;
  g->dsa_plain = engine.family_ops.family == ModelFamily::GLM_DSA;
  g_skip_indexer_weights = g->dsa_plain;
  g->rope_base = engine.model_file.get_config_float("rope.freq_base", 10000.0f);
  g->first_dense = c.first_dense;
  g->device_expert_layers =
      g->native_moe_cache
          ? 0
          : std::min(glm5next_full_graph_device_expert_layers(),
                     std::max(0, c.n_layers - c.first_dense));
  // The prompt pass is over.  Release its speculative ring now (the copy
  // workers are drained and the device buffers are freed) and give the
  // borrowed main-GPU cache back BEFORE configure_partial_experts() aliases
  // it into the decode graph.  Doing this only in FullGraph::destroy is too
  // late: the decode graph's partial-expert layout is built first.
  prefetch_ring_join();
  if (g_glm5next_vram_cache)
    g_glm5next_vram_cache->restore_detached_cache();
  if (!g->native_moe_cache) {
    const bool partial_configured = configure_partial_experts(*g);
    if (engine.family_ops.family == ModelFamily::BailingMoE3 &&
        !partial_configured)
      return false;
    if (partial_configured)
      g->device_expert_layers = 0;
  }
  if (engine.family_ops.family == ModelFamily::BailingMoE3)
    g->device_expert_layers = 0;

  // Sparse decode requires prompt-computed indexer keys and complete KPool
  // summaries. Carry those across the prompt->decode graph replacement only
  // when the prompt graph actually produced a matching seed for every owner.
  std::vector<Glm5nextIndexerSeed> indexer_seeds;
  int expected_indexer_owners = 0;
  if (window > 1 && pos_base + window > g->indexer_top_k) {
    // The window pass attends densely; beyond top_k the plain decode would select sparsely.
    LOG_ERROR("[GGML-GLM5NEXT-FULL-DECODE] window decode needs position+window <= indexer top_k=%d "
              "(got %d+%d)\n", g->indexer_top_k, pos_base, window);
    return false;
  }
  if (window == 1 && g->indexer_kpool > 1 && g->indexer_top_k > 0 &&
      g->indexer_top_k % g->indexer_kpool == 0 &&
      g_graph && g_graph->ready && !g_graph->decode_mode &&
      g_graph->engine == &engine && g_graph->total_tokens == pos_base &&
      g_graph->indexer_key_length == g->indexer_key_length &&
      g_graph->indexer_kpool == g->indexer_kpool) {
    for (int l = 0; l < g->n_layers; ++l) {
      if ((engine).cluster_layer_outside_range(l)) continue;  // the other cluster node's layer
      if (!hybrid_is_kda_layer(c, l) && glm5next_indexer_owner(*g, l))
        ++expected_indexer_owners;
    }
    bool seeds_match = expected_indexer_owners > 0 &&
                       (int)g_graph->glm5next_indexer_seeds.size() ==
                           expected_indexer_owners;
    const int expected_pools = pos_base / g->indexer_kpool;
    for (const Glm5nextIndexerSeed &seed : g_graph->glm5next_indexer_seeds) {
      seeds_match = seeds_match && seed.token_count == pos_base &&
                    seed.pool_count == expected_pools &&
                    seed.key_gate.size() ==
                        (size_t)2 * g->indexer_key_length * pos_base &&
                    seed.pooled_keys.size() ==
                        (size_t)g->indexer_key_length * expected_pools;
    }
    // The sparse selection (top_k of the context) equals dense attention until the context passes top_k, and the sparse graph
    // costs ~6 ms/token (11 indexer layers, +693 nodes). Use it only when the prompt is long enough that generation can
    // reach top_k: pos_base + reserve > top_k (ZEROMOE_GLM5NEXT_SPARSE_DECODE_RESERVE, default 1024 tokens; 0 = always).
    static const int reserve = [] {
      return static_cast<int>(zeromoe::graphsettings::active_settings().tun.sparse_decode_reserve.value);
    }();
    if (seeds_match && reserve > 0 && pos_base + reserve <= g->indexer_top_k) {
      LOG_INFO("[GGML-GLM5NEXT-FULL-DECODE] dense DSA decode: prompt=%d + reserve=%d <= top_k=%d "
               "(sparse selection would keep every key)\n", pos_base, reserve, g->indexer_top_k);
      seeds_match = false;
    }
    if (seeds_match) {
      g->sparse_decode = true;
      indexer_seeds = std::move(g_graph->glm5next_indexer_seeds);
      LOG_INFO("[GGML-GLM5NEXT-FULL-DECODE] enabling sparse KPool decode: "
               "owners=%d top_k=%d kpool=%d prompt=%d\n",
               expected_indexer_owners, g->indexer_top_k,
               g->indexer_kpool, pos_base);
    } else if (!(reserve > 0 && pos_base + reserve <= g->indexer_top_k)) {
      LOG_WARN("[GGML-GLM5NEXT-FULL-DECODE] prompt indexer seeds missing or "
               "incompatible; keeping dense DSA decode\n");
    }
  }

  // Preserve the large, reusable DDR expert source while replacing the
  // prompt-shaped graph with the fixed S=1 decode topology.
  bool source_transferred = false;
  if (!g->native_moe_cache && g_graph && g_graph->has_expert_source() &&
      source_configuration_matches(*g_graph, *g)) {
    if (!g_graph->move_expert_source_to(*g))
      return false;
    source_transferred = true;
  } else if (!g->native_moe_cache && g_glm5next_source &&
             source_configuration_matches(*g_glm5next_source, *g)) {
    if (!g_glm5next_source->move_expert_source_to(*g))
      return false;
    source_transferred = true;
  }
  g_graph.reset();
  if (g_glm5next_source && !g_glm5next_source->has_expert_source())
    g_glm5next_source.reset();

  auto retain_source_on_failure = [&]() {
    if (!g->has_expert_source())
      return;
    if (g_glm5next_source && g_glm5next_source->has_expert_source())
      g_glm5next_source.reset();
    if (!g_glm5next_source)
      g_glm5next_source = std::make_unique<FullGraph>();
    if (!g->move_expert_source_to(*g_glm5next_source))
      LOG_ERROR("[GGML-GLM5NEXT-FULL-DECODE] failed to retain expert "
                "source after graph decline\n");
  };
  auto decline_decode_graph = [&]() {
    // The shared startup planner controls whether layered fallback is
    // permitted. A fitting required graph is rejected by the execution
    // policy if this path declines; only explicit insufficient memory allows
    // the retained layered fallback.
    retain_source_on_failure();
    g_glm5next_decode_disabled_engine = &engine;
    return false;
  };

  g->cuda = static_cast<ggml_backend_t>(ggml_shared_backend(g->device));
  g->cpu = ggml_backend_cpu_init();
  if (g->cpu) {
    // The shared --threads limit controls the decode lane's CPU workers.
    ggml_backend_cpu_set_n_threads(
        g->cpu, engine.omp_max_threads);
  }
  if (!g->cuda || !g->cpu)
    return decline_decode_graph();
  if (!g->native_moe_cache && !source_transferred && g_glm5next_source &&
      source_configuration_matches(*g_glm5next_source, *g)) {
    if (!g_glm5next_source->move_expert_source_to(*g))
      return decline_decode_graph();
    source_transferred = true;
  }
  if (!g->native_moe_cache && !source_transferred &&
      !prepare_expert_source_only(*g, "GGML-GLM5NEXT-FULL-DECODE"))
    return decline_decode_graph();
  if ((!g->native_moe_cache && !init_expert_arena(*g)) ||
      !init_dense_arena(*g) ||
      !init_decode_state_arena(*g)) {
    return decline_decode_graph();
  }
  const auto phase_options = zeromoe::graph::phase_cache_options();
  if (phase_options.bytes && (g->native_moe_cache || !g_offload || !g_offload->store))
    LOG_WARN("[PHASE-CACHE] decode extension skipped: %s\n",
             g->native_moe_cache ? "native MoE cache" : "no DDR expert store on this node");
  if (phase_options.bytes && !g->native_moe_cache && g_offload && g_offload->store) {
    if (!g_phase_cache) g_phase_cache = std::make_unique<zeromoe::graph::PhaseExpertCache>();
    const auto &st = zeromoe::graphsettings::active_settings();
    g_phase_cache->prepare_decode(engine, *g_offload->store, g->cuda, g->device,
        phase_options.bytes, phase_options.reserve_bytes, st.tun.offload_usage_file.value,
        [&](int l, int expert) {
          if (size_t(l) >= g->partial_experts.size()) return false;
          const auto &p = g->partial_experts[size_t(l)];
          return std::find(p.hot.begin(), p.hot.end(), expert) != p.hot.end() ||
                 std::find(p.hot1.begin(), p.hot1.end(), expert) != p.hot1.end();
        });
  }
  if (g_phase_cache) g_phase_cache->bind(*g);
  const std::string &gpu1_layers = zeromoe::graphsettings::active_settings().tun.gpu1_layers.value;
  if (!gpu1_layers.empty()) {
    const char *e = gpu1_layers.c_str();
    int a = -1, b = -2;
    if (std::sscanf(e, "%d-%d", &a, &b) == 2 && a >= 0 && b >= a) {
      g->gpu1 = static_cast<ggml_backend_t>(ggml_shared_backend(second_gpu_device(g->device)));
      if (g->gpu1) {
        g->gpu1_first = a;
        g->gpu1_last = b;
        LOG_INFO("[GGML-GLM5NEXT-FULL-DECODE] GPU1 expert layers %d-%d\n", a, b);
      }
    }
  }
  if (!g->gpu1) {
    // GPU1 hot experts (ZEROMOE_GLM5NEXT_GPU1_HOT_GIB) need the second backend even without whole GPU1 layers.
    for (const auto &pl : g->partial_experts)
      if (!pl.hot1.empty()) {
        g->gpu1 = static_cast<ggml_backend_t>(ggml_shared_backend(second_gpu_device(g->device)));
        break;
      }
  }
  ggml_backend_t backends[] = {g->cuda, g->gpu1, g->cpu};
  if (!g->gpu1)
    backends[1] = g->cpu;
  g->sched = ggml_backend_sched_new(backends, nullptr, g->gpu1 ? 3 : 2,
                                    kGraphSize, false, false);
  if (g->sched &&
      engine.family_ops.family != ModelFamily::BailingMoE3)
    g->expert_copy.attach(g->sched);
  if (!g->sched || !build_graph(*g)) {
    LOG_WARN("[GGML-GLM5NEXT-FULL-DECODE] graph construction declined; "
             "using legacy decode\n");
    return decline_decode_graph();
  }

  // Building with a second GPU leaves it as the current device; the state tensors live on the main one.
  cudaSetDevice(g->device);
  const auto state_start = std::chrono::steady_clock::now();
  const size_t state_n = (size_t)g->hd * g->hd * g->H;
  const size_t hist_n = (size_t)(g->d_conv - 1) * 3 * g->d_inner;
  for (size_t i = 0; i < g->kda_layers.size(); ++i) {
    const int layer = g->kda_layers[i];
    if (layer < 0 || layer >= (int)engine.glm5next_recur_state.size() ||
        layer >= (int)engine.glm5next_conv_history.size() ||
        engine.glm5next_recur_state[layer].size() != state_n ||
        engine.glm5next_conv_history[layer].size() != hist_n ||
        i >= g->kda_state_storage.size() || i >= g->kda_hist_storage.size()) {
      return decline_decode_graph();
    }
    std::vector<float> native_state(state_n);
    transpose_glm5next_state(native_state.data(),
                             engine.glm5next_recur_state[layer].data(), g->hd,
                             g->H);
    ggml_backend_tensor_set(g->kda_state_storage[i], native_state.data(), 0,
                            state_n * sizeof(float));
    ggml_backend_tensor_set(g->kda_hist_storage[i],
                            engine.glm5next_conv_history[layer].data(), 0,
                            hist_n * sizeof(float));
  }

  for (size_t i = 0; i < g->dsa_layers.size(); ++i) {
    const int layer = g->dsa_layers[i];
    if (layer < 0 || layer >= (int)engine.Lc.size() || !engine.Lc[layer] ||
        (g->qk_rope > 0 &&
         (layer >= (int)engine.Rc.size() || !engine.Rc[layer])) ||
        i >= g->dsa_kv_storage.size()) {
      return decline_decode_graph();
    }
    ggml_tensor *cache = g->dsa_kv_storage[i];
    if (cudaMemset(cache->data, 0, ggml_nbytes(cache)) != cudaSuccess) {
      return decline_decode_graph();
    }
    const size_t seed_rows = (size_t)pos_base * g->kv_cache_width;
    if (seed_rows > 0) {
      std::vector<ggml_fp16_t> half_cache(seed_rows);
      if (g->qk_rope > 0 && (layer >= (int)engine.Rc.size() || !engine.Rc[layer]))
        return decline_decode_graph();
      for (int t = 0; t < pos_base; ++t) {
        for (int d = 0; d < g->kv_lora; ++d)
          half_cache[(size_t)t * g->kv_cache_width + d] =
              ggml_fp32_to_fp16(engine.Lc[layer][(size_t)t * g->kv_lora + d]);
        for (int d = 0; d < g->qk_rope; ++d)
          half_cache[(size_t)t * g->kv_cache_width + g->kv_lora + d] =
              ggml_fp32_to_fp16(engine.Rc[layer][(size_t)t * g->qk_rope + d]);
      }
      ggml_backend_tensor_set(cache, half_cache.data(), 0,
                              seed_rows * sizeof(ggml_fp16_t));
    }
  }

  for (Glm5nextIndexerLayer &state : g->glm5next_indexer_layers) {
    if (!state.key_gate_cache || !state.pooled_cache ||
        cudaMemset(state.key_gate_cache->data, 0,
                   ggml_nbytes(state.key_gate_cache)) != cudaSuccess ||
        cudaMemset(state.pooled_cache->data, 0,
                   ggml_nbytes(state.pooled_cache)) != cudaSuccess)
      return decline_decode_graph();
    const auto seed = std::find_if(
        indexer_seeds.begin(), indexer_seeds.end(),
        [&state](const Glm5nextIndexerSeed &candidate) {
          return candidate.layer == state.layer;
        });
    if (seed == indexer_seeds.end() ||
        seed->key_gate.size() !=
            (size_t)2 * g->indexer_key_length * pos_base ||
        seed->pooled_keys.size() !=
            (size_t)g->indexer_key_length * (pos_base / g->indexer_kpool))
      return decline_decode_graph();
    if (!seed->key_gate.empty())
      ggml_backend_tensor_set(state.key_gate_cache, seed->key_gate.data(), 0,
                              seed->key_gate.size() * sizeof(float));
    if (!seed->pooled_keys.empty())
      ggml_backend_tensor_set(state.pooled_cache, seed->pooled_keys.data(), 0,
                              seed->pooled_keys.size() * sizeof(float));
  }

  const double state_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - state_start)
                              .count();
  const double prepare_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - prepare_start)
                                .count();
  g->ready = true;
  g_graph = std::move(g);
  LOG_INFO("[GGML-GLM5NEXT-FULL-DECODE] reusable graph prepared: "
           "position=%d capacity=%d KDA=%zu DSA=%zu state-seed=%.0f ms "
           "total=%.0f ms\n",
           pos_base, capacity, g_graph->kda_layers.size(),
           g_graph->dsa_layers.size(), state_ms, prepare_ms);
  return true;
}

bool glm5next_full_graph_decode_rewind(StreamingEngine &engine, int pos) {
  if (!g_graph || !g_graph->decode_mode || g_graph->engine != &engine || g_graph->decode_last_pos < pos)
    return false;
  g_graph->decode_last_pos = pos - 1;
  return true;
}

bool glm5next_full_graph_decode_prepare(StreamingEngine &engine, int pos_base, const int *) {
  return decode_prepare_impl(engine, pos_base, 1);
}

bool glm5next_full_graph_window_prepare(StreamingEngine &engine, int pos_base, int window) {
  return window > 1 && decode_prepare_impl(engine, pos_base, window);
}

// Shared by the one-token decode run and the window run. `window` rows of hidden/logits/features are
// written to the optional destinations; the one-token path keeps the engine's logits/feature hand-off.
static bool decode_run_impl(StreamingEngine &engine, float *hidden_states, int pos_base, int window,
                            float *logits_out, float *features_out) {
  if (!graph_enabled_for(engine) || !hidden_states || pos_base < 0 || !g_graph ||
      !g_graph->ready || !g_graph->decode_mode || g_graph->engine != &engine ||
      g_graph->S != window || pos_base + window > g_graph->kv_capacity ||
      g_graph->decode_last_pos + 1 != pos_base ||
      (g_phase_cache && g_graph->placement_generation != g_phase_cache->generation()))
    return false;
  FullGraph &g = *g_graph;
  if (g.dynamic_expert_cache && !publish_dynamic_uploads(g)) {
    if (!sync_glm5next_decode_state_to_host(g))
      LOG_ERROR("[GGML-GLM5NEXT-FULL-DECODE] cache-map handoff failed\n");
    g_glm5next_decode_disabled_engine = &engine;
    return false;
  }
  const bool plain_residual = g.dsa_plain ||
                              engine.family_ops.family == ModelFamily::BailingMoE3;
  if ((!plain_residual &&
       engine.hc_stream_elems() < (size_t)g.D * g.HC * window) ||
      !g.input || !g.attn_mask || !g.decode_indices)
    return false;

  if (g.dsa_plain && window == 1)
    *static_cast<int32_t *>(g.positions->data) = pos_base;
  std::memcpy(g.input->data,
              plain_residual ? hidden_states : engine.hc_stream_data(),
              (size_t)g.D * g.HC * window * sizeof(float));
  auto *indices = static_cast<int32_t *>(g.decode_indices->data);
  auto *mask = static_cast<ggml_fp16_t *>(g.attn_mask->data);
  for (int t = 0; t < window; ++t) {
    indices[t] = pos_base + t;
    // Row t sees every cached position up to and including its own.
    for (int k = 0; k < g.kv_capacity; ++k)
      mask[(size_t)t * g.kv_capacity + k] = ggml_fp32_to_fp16(k <= pos_base + t ? 0.0f : -INFINITY);
  }

  if (g.sparse_decode) {
    const int kpool = g.indexer_kpool;
    const int pool_count = g.kv_capacity / kpool;
    const int complete_pools = (pos_base + 1) / kpool;
    const int tail_count = (pos_base + 1) % kpool;
    const int pool_start = (pos_base / kpool) * kpool;
    auto *pool_mask = static_cast<float *>(g.indexer_pool_mask->data);
    for (int pool = 0; pool < pool_count; ++pool)
      pool_mask[pool] = pool < complete_pools ? 0.0f : -INFINITY;
    auto *update_rows =
        static_cast<int32_t *>(g.indexer_pool_update_rows->data);
    for (int i = 0; i < kpool; ++i)
      update_rows[i] = std::min(pool_start + i, pos_base);
    *static_cast<int32_t *>(g.indexer_pool_update_index->data) =
        pos_base / kpool;
    if (g.indexer_select_tail) {
      auto *tail_indices =
          static_cast<int32_t *>(g.indexer_tail_indices->data);
      auto *tail_mask = static_cast<float *>(g.indexer_tail_mask->data);
      const int tail_start = complete_pools * kpool;
      for (int i = 0; i < kpool - 1; ++i) {
        const bool valid = i < tail_count;
        tail_indices[i] = valid ? tail_start + i : 0;
        tail_mask[i] = valid ? 0.0f : -INFINITY;
      }
    }
  }

  const long avail_mb = MemoryGuard::read_available_mb();
  constexpr long kMinComputeHeadroomMb = 10240;
  if (avail_mb >= 0 && avail_mb < kMinComputeHeadroomMb) {
    LOG_ERROR("[GGML-GLM5NEXT-FULL-DECODE] refusing graph compute: "
              "MemAvailable=%ld MiB < %ld MiB; falling back to legacy decode\n",
              avail_mb, kMinComputeHeadroomMb);
    if (!sync_glm5next_decode_state_to_host(g))
      LOG_ERROR("[GGML-GLM5NEXT-FULL-DECODE] host state handoff failed\n");
    g_glm5next_decode_disabled_engine = &engine;
    return false;
  }

  if (!hold_graph_vram_experts(g)) {
    g_glm5next_decode_disabled_engine = &engine;
    return false;
  }
  struct LayerTimer {
    const FullGraph *g = nullptr;
    std::chrono::steady_clock::time_point last;
    std::vector<double> attn_ms, ffn_ms;
    int tokens = 0;
  };
  static LayerTimer lt;
  const bool layer_timing_on = layer_timing_env() && g.early_ready.empty();  // the early lane allows no node callback
  if (layer_timing_on) {
    lt.g = &g;
    if (lt.attn_ms.size() != (size_t)g.n_layers) {
      lt.attn_ms.assign((size_t)g.n_layers, 0.0);
      lt.ffn_ms.assign((size_t)g.n_layers, 0.0);
      lt.tokens = 0;
    }
    ggml_backend_sched_set_eval_callback(
        g.sched,
        [](ggml_tensor *t, bool ask, void *ud) -> bool {
          auto *l = static_cast<LayerTimer *>(ud);
          auto it = l->g->layer_marks.find(t);
          if (it == l->g->layer_marks.end())
            return false;
          if (ask)
            return true;
          const auto now = std::chrono::steady_clock::now();
          const double ms =
              std::chrono::duration<double, std::milli>(now - l->last).count();
          l->last = now;
          (it->second.second == 0 ? l->attn_ms : l->ffn_ms)[(size_t)it->second.first] += ms;
          return true;
        },
        &lt);
    lt.last = std::chrono::steady_clock::now();
  }
  struct OpProf {
    std::chrono::steady_clock::time_point last;
    std::map<std::string, std::pair<double, int>> agg;
    int tokens = 0;
    ggml_backend_sched_t sched = nullptr;
  };
  static OpProf op;
  const bool op_prof_on = Logger::instance().would_log(LogLevel::DEBUG) &&
                          !layer_timing_on &&
                          g.early_ready.empty() &&
                          op.tokens < 30;
  if (op_prof_on) {
    ggml_backend_sched_set_eval_callback(
        g.sched,
        [](ggml_tensor *t, bool ask, void *ud) -> bool {
          if (ask)
            return true;
          auto *o = static_cast<OpProf *>(ud);
          const auto now = std::chrono::steady_clock::now();
          const double ms =
              std::chrono::duration<double, std::milli>(now - o->last).count();
          o->last = now;
          std::string key = ggml_op_name(t->op);
          if (t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_MUL_MAT)
            key += std::string("(") + ggml_type_name(t->src[0]->type) + ")" +
                   (t->src[0]->buffer
                        ? ggml_backend_buffer_name(t->src[0]->buffer)
                        : "nobuf") +
                   "/" +
                   ggml_backend_name(
                       ggml_backend_sched_get_tensor_backend(o->sched, t));
          auto &e = o->agg[key];
          e.first += ms;
          ++e.second;
          return true;
        },
        &op);
    op.sched = g.sched;
    op.last = std::chrono::steady_clock::now();
  }
  for (auto &entry : g.early_ready) {
    entry.second->residency_ready = false;
    entry.second->completed = false;
  }
  g.expert_copy.reset();
  const auto start = std::chrono::steady_clock::now();
  if (ggml_backend_sched_graph_compute_async(g.sched, g.graph) !=
      GGML_STATUS_SUCCESS) {
    ggml_backend_sched_synchronize(g.sched);
    release_graph_vram_experts(g);
    g.ready = false;
    g_glm5next_decode_disabled_engine = &engine;
    return false;
  }
  ggml_backend_sched_synchronize(g.sched);
  // Decode route statistics: the graph_route_tap usage file (and the dynamic cache's per-slot recency).
  update_partial_routes(g, pos_base, 0.0);
  if (!dump_full_graph_boundary_taps(g)) {
    release_graph_vram_experts(g);
    return false;
  }
  release_graph_vram_experts(g);
  promote_step(g);
  if (!g.early_ready.empty()) {
    static int lane_tokens = 0;
    // Decode-only placement: the lane's residency adapter sees only cold routes, so VRAM hits are the remainder of
    // topk x this node's MoE layers. Counted from the second decode token (the first carries the prompt's routes).
    static uint64_t base_cold = 0, base_assist = 0, base_staged = 0;
    const auto staged_total = [&g] {
      uint64_t s = 0;
      for (auto &entry : g.early_ready) s += entry.second->staged_routes_used;
      return s;
    };
    const auto lane_totals = [&g](uint64_t *cold, uint64_t *assist) {
      *cold = 0;
      *assist = 0;
      if (OffloadState *o = g_offload.get())
        *cold = o->store->counters().routes.load();
      for (auto &entry : g.early_ready)
        *assist += entry.second->assist_experts;
    };
    if (lane_tokens == 0) {
      lane_totals(&base_cold, &base_assist);
      base_staged = staged_total();
    }
    if (++lane_tokens % 16 == 0) {
      {
        const auto &c = g.engine->model_file.architecture_config;
        int moe_layers = 0;
        for (int l = c.first_dense; l < c.n_layers; ++l)
          moe_layers += !g.engine->cluster_layer_outside_range(l);
        uint64_t cold = 0, assist = 0;
        lane_totals(&cold, &assist);
        const double tok = (double)(lane_tokens - 1);
        const double routed = (double)c.topk * moe_layers;
        const double cold_t = (double)(cold - base_cold) / tok, assist_t = (double)(assist - base_assist) / tok;
        const double staged_t = (double)(staged_total() - base_staged) / tok;
        if (routed > 0)
          LOG_INFO("[GLM5NEXT-PLACEMENT] decode per token: %.0f routed experts (%d x %d layers); VRAM-resident %.1f%%, "
                   "prefetched to GPU %.1f%%, GPU assist from DDR %.1f%%, CPU lane from DDR %.1f%%\n",
                   routed, c.topk, moe_layers, 100.0 * (1.0 - cold_t / routed), 100.0 * staged_t / routed,
                   100.0 * assist_t / routed, 100.0 * (cold_t - assist_t - staged_t) / routed);
      }
      uint64_t calls = 0, split = 0, a_runs = 0, a_experts = 0, routed_rows = 0, cold_rows = 0;
      int64_t wait = 0, compute = 0, stall = 0, a_stall = 0, b_us = 0, p1 = 0, p2 = 0, pl = 0;
      for (auto &entry : g.early_ready) {
        calls += entry.second->calls;
        routed_rows += entry.second->routed_rows;
        cold_rows += entry.second->cold_rows;
        split += entry.second->split_runs;
        wait += entry.second->wait_us;
        compute += entry.second->compute_us;
        stall += entry.second->split_stall_us;
        a_runs += entry.second->assist_runs;
        a_experts += entry.second->assist_experts;
        a_stall += entry.second->assist_stall_us;
        b_us += entry.second->begin_us; p1 += entry.second->p1_us; p2 += entry.second->p2_us; pl += entry.second->plain_us;
      }
      uint64_t misses = 0, loads = 0, load_us = 0;
      if (OffloadState *o = g_offload.get()) {
        const auto &ct = o->store->counters();
        misses = ct.misses.load();
        loads = ct.loads.load();
        load_us = ct.load_us.load();
      }
      if (a_runs)
        LOG_INFO("[GLM5NEXT-LANE] gpu assist: %llu layer-runs, %llu experts, tail wait %.1fms/token; per-expert cost "
                 "CPU %.0f us, assist0 %.0f us, assist1 %.0f us\n",
                 (unsigned long long)a_runs, (unsigned long long)a_experts, a_stall / 1000.0 / lane_tokens,
                 EarlyReadyLane::balance_cost_us[0], EarlyReadyLane::balance_cost_us[1],
                 EarlyReadyLane::balance_cost_us[2]);
      LOG_DEBUG("[GLM5NEXT-LANE] CPU-offloaded routes: %.1f%% (%llu of %llu routed rows, %.2f cold experts per row-group of %d)\n",
               routed_rows ? 100.0 * (double)cold_rows / (double)routed_rows : 0.0, (unsigned long long)cold_rows,
               (unsigned long long)routed_rows, calls ? (double)cold_rows / (double)calls : 0.0, g.S);
      LOG_INFO("[GLM5NEXT-LANE] breakdown ms/token: begin_load=%.1f phase1_graph=%.1f phase2_graph=%.1f unsplit_graph=%.1f assist_wait=%.1f\n",
               b_us / 1000.0 / lane_tokens, p1 / 1000.0 / lane_tokens, p2 / 1000.0 / lane_tokens, pl / 1000.0 / lane_tokens,
               a_stall / 1000.0 / lane_tokens);
      LOG_INFO("[GLM5NEXT-LANE] tokens=%d lane calls=%llu split=%llu wait=%.1fms/token compute=%.1fms/token "
               "split stall=%.1fms/token | misses=%llu loads=%llu read=%.1fms/token (%.2f ms per load)\n",
               lane_tokens, (unsigned long long)calls, (unsigned long long)split,
               wait / 1000.0 / lane_tokens, compute / 1000.0 / lane_tokens, stall / 1000.0 / lane_tokens,
               (unsigned long long)misses, (unsigned long long)loads, load_us / 1000.0 / lane_tokens,
               loads ? load_us / 1000.0 / loads : 0.0);
    }
  }
  if (op_prof_on) {
    ggml_backend_sched_set_eval_callback(g.sched, nullptr, nullptr);
    if (++op.tokens == 30) {
      std::vector<std::pair<std::string, std::pair<double, int>>> v(
          op.agg.begin(), op.agg.end());
      std::sort(v.begin(), v.end(), [](auto &a, auto &b) {
        return a.second.first > b.second.first;
      });
      for (size_t i = 0; i < v.size() && i < 25; ++i)
        LOG_DEBUG("[GLM5NEXT-OP-PROFILE] %-28s total/token=%.2fms nodes/token=%.1f avg=%.1fus\n",
                 v[i].first.c_str(), v[i].second.first / 30,
                 v[i].second.second / 30.0,
                 1000.0 * v[i].second.first / v[i].second.second);
    }
  }
  if (layer_timing_on) {
    ggml_backend_sched_set_eval_callback(g.sched, nullptr, nullptr);
    if (++lt.tokens % 100 == 0) {
      double ta = 0, tf = 0;
      std::string line;
      for (int l = 0; l < g.n_layers; ++l) {
        ta += lt.attn_ms[(size_t)l];
        tf += lt.ffn_ms[(size_t)l];
        char b[64];
        std::snprintf(b, sizeof(b), " L%d=%.2f/%.2f", l,
                      lt.attn_ms[(size_t)l] / lt.tokens,
                      lt.ffn_ms[(size_t)l] / lt.tokens);
        line += b;
      }
      LOG_DEBUG("[GLM5NEXT-LAYER-TIMING] tokens=%d mean per token: attn=%.1fms "
               "ffn=%.1fms (marked-node sync inflates absolute time)\n"
               "[GLM5NEXT-LAYER-TIMING] attn/ffn ms per layer:%s\n",
               lt.tokens, ta / lt.tokens, tf / lt.tokens, line.c_str());
    }
  }
  if (!g.ready) {
    if (!sync_glm5next_decode_state_to_host(g))
      LOG_ERROR("[GGML-GLM5NEXT-FULL-DECODE] cache update state handoff "
                "failed\n");
    g_glm5next_decode_disabled_engine = &engine;
    return false;
  }
  ggml_backend_tensor_get(g.output, hidden_states, 0,
                          (size_t)g.D * window * sizeof(float));
  if (Logger::instance().would_log(LogLevel::DEBUG)) {
    size_t bad = 0;
    double sum = 0.0, mx = 0.0;
    for (int i = 0; i < g.D; ++i) {
      const float v = hidden_states[i];
      if (!std::isfinite(v)) { ++bad; continue; }
      sum += v; mx = std::max(mx, (double)std::fabs(v));
    }
    LOG_DEBUG("[GLM5NEXT-DECODE-OUT] pos=%d nonfinite=%zu/%d mean=%g absmax=%g "
             "h[0..3]=%g %g %g %g\n",
             pos_base, bad, g.D, sum / g.D, mx, hidden_states[0],
             hidden_states[1], hidden_states[2], hidden_states[3]);
  }
  if (window > 1) {
    // Window pass: rows go to the caller's buffers; the live state stays at pos_base-1 until the
    // caller commits the accepted prefix.
    if (!g.logits || !logits_out)
      return false;
    ggml_backend_tensor_get(g.logits, logits_out, 0, ggml_nbytes(g.logits));
    LOG_INFO("[GGML-GLM5NEXT-WINDOW-TIME] pos=%d tokens=%d total=%.3f ms\n", pos_base, window,
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    if (!g.feature_taps.empty() && features_out) {
      const size_t width = (size_t)g.D * g.feature_taps.size();
      std::vector<float> tap((size_t)g.D * window);
      for (size_t i = 0; i < g.feature_taps.size(); ++i) {
        ggml_backend_tensor_get(g.feature_taps[i], tap.data(), 0, tap.size() * sizeof(float));
        for (int t = 0; t < window; ++t)
          std::memcpy(features_out + (size_t)t * width + i * g.D, tap.data() + (size_t)t * g.D,
                      (size_t)g.D * sizeof(float));
      }
    }
    return true;
  }
  if (!g.feature_taps.empty()) {
    const size_t width = (size_t)g.D * g.feature_taps.size();
    engine.glm_feature_last.resize(width);
    for (size_t i = 0; i < g.feature_taps.size(); ++i)
      ggml_backend_tensor_get(g.feature_taps[i], engine.glm_feature_last.data() + i * g.D, 0,
                              (size_t)g.D * sizeof(float));
    if (engine.glm_feature_rows.size() >= (size_t)(pos_base + 1) * width)
      std::memcpy(engine.glm_feature_rows.data() + (size_t)pos_base * width,
                  engine.glm_feature_last.data(), width * sizeof(float));
  }
  g.decode_last_pos = pos_base;
  engine.glm5next_full_graph_output_ready = true;
  if (g.greedy_argmax && engine.qwen4exp_full_graph_logits_target && engine.full_graph_argmax_target) {
    ggml_backend_tensor_get(g.greedy_argmax, engine.full_graph_argmax_target, 0, sizeof(int32_t));
    engine.full_graph_argmax_ready = true;
  } else if (g.logits && engine.qwen4exp_full_graph_logits_target &&
      engine.qwen4exp_full_graph_logits_target_size == (int)g.logits->ne[0]) {
    ggml_backend_tensor_get(g.logits, engine.qwen4exp_full_graph_logits_target,
                            0, ggml_nbytes(g.logits));
    engine.qwen4exp_full_graph_logits_ready = true;
  }
  const auto done = std::chrono::steady_clock::now();
  const auto ms = [](auto a, auto b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  LOG_INFO("[GGML-GLM5NEXT-FULL-DECODE-TIME] pos=%d total=%.3f ms\n",
           pos_base, ms(start, done));
  return true;
}

bool glm5next_full_graph_decode_run(StreamingEngine &engine, float *hidden_states, int pos_base,
                                    const int *) {
  return decode_run_impl(engine, hidden_states, pos_base, 1, nullptr, nullptr);
}

bool glm5next_full_graph_window_run(StreamingEngine &engine, int pos_base, int window,
                                    float *hidden_rows, float *logits_rows, float *feature_rows) {
  return window > 1 && decode_run_impl(engine, hidden_rows, pos_base, window, logits_rows, feature_rows);
}

bool glm5next_full_graph_window_commit(StreamingEngine &engine, int pos_base, int m) {
  if (!g_graph || !g_graph->ready || !g_graph->decode_mode || g_graph->engine != &engine ||
      g_graph->window <= 1 || m < 1 || m > g_graph->window || g_graph->decode_last_pos + 1 != pos_base)
    return false;
  FullGraph &g = *g_graph;
  if (g.kda_snap_state.size() != g.kda_state_storage.size() ||
      g.kda_snap_hist.size() != g.kda_hist_storage.size())
    return false;
  for (size_t i = 0; i < g.kda_state_storage.size(); ++i) {
    ggml_backend_tensor_copy(g.kda_snap_state[i][(size_t)m - 1], g.kda_state_storage[i]);
    ggml_backend_tensor_copy(g.kda_snap_hist[i][(size_t)m - 1], g.kda_hist_storage[i]);
  }
  if (g.cuda) ggml_backend_synchronize(g.cuda);
  g.decode_last_pos = pos_base + m - 1;
  return true;
}

#endif // ZEROMOE_USE_GGML_CUDA
