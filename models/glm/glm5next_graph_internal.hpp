#pragma once

#include "aligned_free.hpp"
#include "graph_core.hpp"

// Shared internals of the GLM5NEXT / DeepSeek-V4 full-graph translation units.

#include "graph_config.hpp"
#include "dense_dispatch.hpp"
#include "direct_io.hpp"
#include "engine.hpp"
#include "expert_cache.hpp"
#include "early_ready_lane.hpp"
#include "expert_store.hpp"
#include "offload_store.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "ggml_moe_backend.hpp"
#include "ggml_expert_copy.hpp"
#include "gpu_topology.hpp"
#include "kquant_dequant.hpp"
#include "logger.hpp"
#include "memory_guard.hpp"
#include "mmid_route_skip.hpp"
#include "moe_partial_route.hpp"
#include "moe_partial_route_ggml.hpp"
#include "moe_routed_ggml.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <shared_mutex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <cuda_runtime.h>

#if defined(ZEROMOE_USE_GGML_CUDA)
#include <cuda_runtime.h>

namespace glm5next_graph {

// Stop and drain the speculative prefill ring's copy workers.  Defined in
// ggml_glm5next_graph_offload.cpp; called before the owning graph frees the
// GPU1 buffers those workers copy into.
void prefetch_ring_join();

// True when a prompt graph of this size should try the speculative ring.
// The Ling cache-borrow path uses the same predicate so it detaches the
// main-GPU cache only when the ring is actually wanted (and has not been
// suppressed after an earlier allocation failure).
bool prefetch_ring_candidate(int S, bool decode_mode, int device);

constexpr int kGraphSize = 60000;
constexpr size_t kTensorContextBytes = 192ull * 1024ull * 1024ull;

struct FullGraph;
struct NativeMoeSite {
  FullGraph *owner = nullptr;
  int layer = -1;
};


struct DynamicUploadCopy {
  const void *source = nullptr;
  void *destination = nullptr;
  size_t bytes = 0;
  size_t staging_offset = 0;
};

struct DynamicUploadJob {
  int layer = -1;
  int hot_slot = -1;
  int incoming_expert = -1;
  int evicted_expert = -1;
  std::vector<DynamicUploadCopy> copies;
};

struct DynamicUploadResult {
  int layer = -1;
  int hot_slot = -1;
  int incoming_expert = -1;
  bool success = false;
  size_t bytes = 0;
  double elapsed_ms = 0.0;
};

struct DynamicUploadState {
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<DynamicUploadJob> queue;
  std::vector<DynamicUploadResult> completed;
  std::thread worker;
  bool stopping = false;
  bool active = false;
  cudaStream_t stream = nullptr;
  void *staging = nullptr;
  size_t staging_capacity = 0;
  size_t host_reservation_bytes = 0;
};

// A graph can keep historically hot experts in a compact CUDA tensor while
// presenting the remaining experts as a compact host tensor.  Device maps
// translate the model's original expert IDs, so routing stays inside GGML.
struct PartialExpertLayer {
  std::vector<int> hot;
  std::vector<int> cold;
  // Physical cache-slot lookup used by the graph's no-copy VRAM hot branch.
  std::vector<int32_t> vram_slot_by_expert;
  uint8_t *vram_layer_base = nullptr;
  size_t vram_layer_slots = 0;
  size_t vram_slot_stride = 0;
  // Ling's second-GPU experts are borrowed from the same topology cache.
  std::vector<int32_t> hot1_vram_slot_by_expert;
  uint8_t *hot1_vram_layer_base = nullptr;
  size_t hot1_vram_layer_slots = 0;
  size_t hot1_vram_slot_stride = 0;
  // promote_budget: dyn_owner[slot] is -2 for a slot the graph never writes (a static hot expert or a slot outside
  // the cache), -1 for a free dynamic slot, otherwise the expert it holds or is receiving.
  std::vector<int32_t> dyn_owner;
  std::vector<uint64_t> dyn_use;
  std::vector<uint32_t> dyn_prior;  // usage-ranking count of the expert a slot holds (tie-break for eviction)
  std::vector<uint32_t> prior;       // n_experts: usage-ranking count, 0 when unranked
  std::vector<uint8_t> dyn_busy;  // copy in flight
  std::vector<uint8_t> is_cold;   // n_experts: served by the CPU lane (promotion candidates)
  std::vector<int> slot_last_use;
  std::vector<uint32_t> miss_count;
  std::vector<uint8_t> slot_in_flight;
  std::vector<uint8_t> expert_in_flight;
  uint64_t route_count = 0;
  uint64_t hot_route_count = 0;
  ggml_tensor *hot_gate_up = nullptr;
  ggml_tensor *hot_gate = nullptr;
  ggml_tensor *hot_up = nullptr;
  ggml_tensor *hot_down = nullptr;
  ggml_tensor *cold_gate_up = nullptr;
  ggml_tensor *cold_gate = nullptr;
  ggml_tensor *cold_up = nullptr;
  ggml_tensor *cold_down = nullptr;
  ggml_tensor *cold_map = nullptr;
  ggml_tensor *hot_map = nullptr;
  ggml_tensor *cold_mask = nullptr;
  ggml_tensor *hot_mask = nullptr;
  // Second-GPU hot set (ZEROMOE_GLM5NEXT_GPU1_HOT_GIB): experts moved out of `cold` that decode serves from the
  // 5060 Ti. Prefill / no-GPU1 builds fold them back into the cold branch (identity-indexed full arena).
  std::vector<int> hot1;
  ggml_tensor *hot1_gate = nullptr;
  ggml_tensor *hot1_up = nullptr;
  ggml_tensor *hot1_down = nullptr;
  ggml_tensor *hot1_map = nullptr;
  ggml_tensor *hot1_mask = nullptr;
  // -1 = not yet decided for this build_graph() pass. Caches
  // engine->graph_ram_layer_ready(layer) the first time it is consulted for
  // this layer during a single graph build. Background prefetch/promotion
  // worker threads mutate the live RAM-tier state concurrently with graph
  // construction, so partial_map()'s cold-branch indexing scheme (full
  // arena vs. compacted load_cold_weight) and expert_weight()'s/
  // expert_gate_up_weight()'s tensor-shape choice must agree on ONE
  // snapshot of readiness, not two independent live reads taken moments
  // apart -- a disagreement bakes a map that indexes an expert id past the
  // end of a smaller compacted weight tensor, which crashes CPU
  // ggml_compute_forward_mul_mat_id (assert(i02 < n_as) is compiled out in
  // release builds).
  int ram_ready_cached = -1;
};

struct Glm5nextIndexerSeed {
  int layer = -1;
  int token_count = 0;
  int pool_count = 0;
  std::vector<float> key_gate;
  std::vector<float> pooled_keys;
};

struct Glm5nextIndexerLayer {
  int layer = -1;
  ggml_tensor *key_gate_out = nullptr; // prefill: [2*key_length, S]
  ggml_tensor *pooled_out = nullptr;   // prefill: [key_length, S/kpool]
  ggml_tensor *key_gate_cache = nullptr; // decode: [2*key_length, capacity]
  ggml_tensor *pooled_cache = nullptr;   // decode: [key_length, capacity/kpool]
};

using zeromoe::graph::DeviceArena;
using zeromoe::graph::HostAllocation;
using zeromoe::graph::alloc_host;
using zeromoe::graph::bind_host;
using zeromoe::graph::host_input;
using zeromoe::graph::model_tensor;
using zeromoe::graph::new_tensor;
using zeromoe::graph::resident;

// Process-wide owner of the immutable dense-weight arena.  A prompt graph and
// the decode graph that follows it request the same weights by name; keeping
// the buffer and the name->address map here lets the second graph bind fresh
// descriptors to the already-uploaded bytes instead of allocating a second
// arena and copying ~16 GiB again.  Mutable tensors (partial-route maps, stage
// masks) deliberately live in FullGraph::scratch, not here.
struct DenseArenaOwner {
  DeviceArena arena;
  struct Entry {
    void *addr = nullptr;
    size_t bytes = 0;
  };
  std::unordered_map<std::string, Entry> addrs;
  const StreamingEngine *engine = nullptr;
  int device = -1;
  double upload_ms = 0.0;
  size_t uploads = 0;
  size_t cache_hits = 0;
  ~DenseArenaOwner() { arena.free_buffer(); }
};

struct FullGraph : zeromoe::graph::GraphCore {
  zeromoe::ggmlcopy::ExpertCopy expert_copy;
  // Prefill chunks longer than this run their GPU expert branches in slices of this many tokens (0:
  // off).
  int prefill_slice_rows = 0;
  bool prefill_op_offload = false;  // host experts run on the GPU through expert_copy
  ggml_tensor *prefill_row_index = nullptr;       // I32 [S] = 0..S-1, for joining the slices
  ggml_backend_buffer_t expert1_buffer = nullptr; // 1 MiB descriptor only
  FullGraph() { mem_tag = "GGML-GLM5NEXT-FULL-MEM"; }

  // DeepSeek V4.1 prefill range (layer bounds are global model indices).
  int dsv41_layer_lo = 0;
  int dsv41_layer_hi = 0;
  // Prefill only: GPU1 copy of the layer's FFN input, filled by an early
  // peer-copy marker on the graph GPU before the route node queues uploads.
  ggml_tensor *dsv41_x3_remote = nullptr;
  // Prefill only: one mapped pinned [D, S] host buffer shared by every layer's cross-GPU branch transfer. Layers run one
  // after another (each transfer completes before the next layer's input exists), so per-layer copies only cost
  // 40 x D x S x 4 bytes of pinned host RAM (5 GB at 6,144 rows).
  std::shared_ptr<float> dsv41_xfer_host;
  size_t dsv41_xfer_host_bytes = 0;
  // DSpark taps of the prompt (HC mean of each target_layers layer input), last `dsv41_dspark_rows` tokens.
  std::vector<ggml_tensor *> dsv41_dspark_taps;
  int dsv41_dspark_rows = 0;

  bool native_moe_cache = false;
  std::vector<NativeMoeSite> native_moe_sites;
  GpuTopology *topology = nullptr;
  std::unordered_map<std::string, ggml_tensor *> resident_cache;
  // Non-owning view of DenseArenaOwner::arena.  Null for the native expert
  // cache path, whose 1 MiB marker buffer is graph-owned.
  DenseArenaOwner *dense_owner = nullptr;
  // Per-graph mutable dense tensors (partial-route maps and stage masks).
  // Refreshed on every build so they neither grow without bound nor overlap
  // the immutable weight bump region.
  DeviceArena scratch;
  double dense_upload_ms = 0.0;
  size_t dense_uploads = 0;
  size_t dense_cache_hits = 0;
  int d_inner = 0;
  int qk_nope = 0;
  int qk_rope = 0;
  int kv_lora = 0;
  int kv_cache_width = 0; // absorbed latent plus rotary key dimensions
  int v_head = 0;
  // GLM_DSA (plain residual, roped MLA): cache/prev/export rows are kv_cache_width = kv_lora + qk_rope floats wide.
  bool dsa_plain = false;
  float rope_base = 10000.0f;
  ggml_tensor *positions = nullptr;
  int o_group_count = 0;
  int o_lora_rank = 0;
  int sliding_window = 0;
  int first_dense = 0;
  ggml_backend_t gpu1 = nullptr; // optional second CUDA device for expert layers
  int gpu1_first = -1, gpu1_last = -2;
  std::vector<ggml_backend_buffer_t> gpu1_buffers;
  std::unordered_map<int, ggml_tensor *> stage_pred; // layer -> pilot ids predicted for it (built one layer earlier)
  size_t gpu1_bytes = 0;
  int indexer_heads = 0;
  int indexer_key_length = 0;
  int indexer_top_k = 0;
  int indexer_kpool = 0;
  bool indexer_select_tail = false;
  bool sparse_decode = false;
  bool partial_expert_residency = false;
  bool vram_reference_experts = false;
  bool dynamic_expert_cache = false;
  bool dynamic_upload_disabled = false;
  bool partial_sources_compacted = false;
  size_t partial_hot_bytes = 0;
  size_t partial_cold_bytes = 0;
  size_t partial_hot_records = 0;
  size_t vram_reference_bytes = 0;
  std::string partial_usage_file;
  std::vector<PartialExpertLayer> partial_experts;
  uint64_t dynamic_clock = 0;
  uint64_t dynamic_promotions = 0;
  double dynamic_compute_ms_ema = 0.0;
  double dynamic_upload_ms_per_job = 0.0;
  std::unique_ptr<DynamicUploadState> dynamic_upload;

  // Run-time promotion of cold experts into free slots of the aliased VRAM cache (promote_budget). A worker thread
  // moves each expert in small paced chunks so the layer outputs that the CPU lanes send to the GPU never queue
  // behind a whole expert's DMA.
  struct PromoTask {
    int layer = -1, slot = -1, expert = -1;
    uint8_t *dst = nullptr;
    const void *src[3] = {};
    size_t off[3] = {}, bytes[3] = {};
  };
  struct PromoDone {
    int layer = -1, slot = -1, expert = -1;
    bool ok = false;
  };
  struct PromoWorker {
    std::mutex m;
    std::condition_variable cv;
    std::deque<PromoTask> queue;
    std::vector<PromoDone> done;
    bool stopping = false;
    std::thread thread;
  };
  bool promo_configured = false, promo_off = false;
  cudaStream_t promo_stream = nullptr;
  std::unique_ptr<PromoWorker> promo_worker;
  size_t promo_pending = 0;  // copies queued, running, or finished but not yet published
  uint64_t promo_clock = 0, promo_started = 0, promo_published = 0, promo_evictions = 0, promo_dyn_hits = 0,
           promo_misses = 0, promo_skipped = 0, promo_steps = 0;
  double promo_ms = 0.0;  // host time spent in promote_step


  ggml_tensor *indexer_pool_member_ids = nullptr; // [kpool, n_pools], I32
  ggml_tensor *indexer_pool_mask = nullptr; // [n_pools], F32, per-token
  ggml_tensor *indexer_pool_update_rows = nullptr; // [kpool], I32
  ggml_tensor *indexer_pool_update_index = nullptr; // [1], I32
  ggml_tensor *indexer_tail_indices = nullptr; // [kpool-1], I32
  ggml_tensor *indexer_tail_mask = nullptr; // [kpool-1], F16
  ggml_tensor *positions_mod4 = nullptr;
  ggml_tensor *positions_mod128 = nullptr;
  ggml_tensor *block_positions4 = nullptr;
  ggml_tensor *block_positions128 = nullptr;
  ggml_tensor *csa_zero_values = nullptr;
  ggml_tensor *csa_zero_scores = nullptr;

  struct Dsv4LayerTensors {
    int layer = -1;
    int ratio = 0;
    ggml_tensor *raw_kv = nullptr;             // [qh, S], rotated K==V
    ggml_tensor *comp_kv = nullptr;            // [width, S]
    ggml_tensor *comp_score = nullptr;         // [width, S], incl. APE
    ggml_tensor *indexer_comp_kv = nullptr;    // CSA only
    ggml_tensor *indexer_comp_score = nullptr; // CSA only
    ggml_tensor *keys = nullptr;               // [qh, floor(S/ratio)]
    ggml_tensor *indexer_keys = nullptr;       // CSA only
    ggml_tensor *mask = nullptr;               // [SWA + compressed + sink, S]
  };
  std::vector<Dsv4LayerTensors> dsv4_layers;
  struct Dsv41LayerTensors {
    int layer = -1;
    int ratio = 0;
    int kv_source = -1;
    int index_source = -1;
    int pos_base = 0;
    ggml_tensor *raw_kv = nullptr;       // [qh, S], rotated raw SWA K==V
    ggml_tensor *comp_kv = nullptr;      // [qh, S], source compressor output
    ggml_tensor *comp_score = nullptr;   // [qh, S], pooling logits
    ggml_tensor *keys = nullptr;         // [qh, floor(S/ratio)]
    ggml_tensor *indexer_keys = nullptr; // [indexer_key_dim, floor(S/ratio)]
    // The graph outputs the run reads back: raw_kv's rows from raw_first on (the sliding window), and the compressor
    // outputs' last S % ratio rows (null when none). The full tensors are ordinary temporaries.
    ggml_tensor *raw_out = nullptr;
    int raw_first = 0;
    ggml_tensor *comp_kv_tail = nullptr;
    ggml_tensor *comp_score_tail = nullptr;
  };
  std::vector<Dsv41LayerTensors> dsv41_layers;
  // Source tensors retained for an optional prompt-skip tail graph. The
  // tail borrows, but never owns, these device pointers; the source graph
  // stays alive until the tail has finished.
  std::unordered_map<int, ggml_tensor *> dsv41_kv_keys;
  std::unordered_map<int, ggml_tensor *> dsv41_index_keys;
  std::unordered_map<int, ggml_tensor *> dsv41_index_masks;
  // Zero is the ordinary full-range graph. Positive means this graph ran
  // only through the prompt-skip compressor and must run its tail next.
  int dsv41_prompt_skip_cut = 0;
  int64_t dsv41_closure_prompt_end = 0;
  int64_t dsv41_closure_raw_floor = 0;
  std::vector<int> dsv41_closure_tap_layers;
  int dsv41_closure_tap_window = 0;
  int64_t dsv41_reference_raw_floor = 0;
  const int *dsv41_tokens = nullptr;
  ggml_tensor *dsv41_final_pre_mix = nullptr;
  std::vector<std::pair<int, ggml_tensor *>> dsv41_engram_embeddings;
  std::vector<int> dsv41_engram_filled_tokens;  // the prompt tokens whose Engram rows the embedding inputs hold
  ggml_tensor *dsv41_row_index = nullptr;
  std::vector<ggml_tensor *> dsv41_shape_leaves;  // FILL shape sources, bound to one shared buffer before allocation  // prefill: I32 0..S-1, the row indices of in-place sub-chunk joins
  std::vector<std::pair<int, std::vector<float>>> dsv41_engram_host_rows;
  std::vector<ggml_tensor *> dsv4_layer_outputs;
  // Decode-only per-layer timing marks (enabled at DEBUG verbosity):
  // node -> {layer, 0=after attention, 1=after FFN}.
  std::unordered_map<const ggml_tensor *, std::pair<int, int>> layer_marks;
  std::vector<std::pair<std::string, ggml_tensor *>> dsv4_stage_outputs;

  std::vector<ggml_tensor *> kda_state_out;
  std::vector<ggml_tensor *> kda_hist_out;
  std::vector<int> kda_layers;
  std::vector<float *> kda_state_inputs;
  std::vector<float *> kda_hist_inputs;
  std::vector<ggml_tensor *> dsa_kv_out;
  // Chunked prefill (pos_base > 0): the tokens before this chunk, the prompt length covered once it ran, the latent rows of
  // the earlier chunks as a host input per DSA layer, and the indexer seeds of the earlier chunks to extend.
  int pos_base = 0;
  int total_tokens = 0;
  bool ran = false; // the prefill graph completed a run (its KDA/latent/indexer state is exported)
  std::vector<std::pair<int, float *>> dsa_prev_inputs;
  std::vector<Glm5nextIndexerSeed> prev_indexer_seeds;
  // Prefill chunk whose context exceeds the indexer's top-k: attention keeps, per query, the tokens of the best-scoring
  // pools (plus the tail of the incomplete pool), as the decode graph does. The mask is built by the first indexer-owner
  // layer and reused by the DSA layers after it.
  bool sparse_prefill = false;
  ggml_tensor *prefill_pool_valid = nullptr; // [pools, S] 1 where the pool is complete for that query
  ggml_tensor *prefill_tail01 = nullptr;     // [kv_tokens, S] 1 for the tokens of the query's incomplete pool
  ggml_tensor *prefill_sel_mask = nullptr;   // [kv_tokens, S] F16 additive attention mask
  struct PrevPoolInput {
    int layer = -1;
    float *data = nullptr;
    int pools = 0;
  };
  std::vector<PrevPoolInput> indexer_prev_pool_inputs;
  std::vector<ggml_tensor *> dsa_kv_storage;
  std::vector<ggml_tensor *> kda_state_storage;
  std::vector<ggml_tensor *> kda_hist_storage;
  std::vector<ggml_tensor *> kda_state_updates;
  // Layer-output taps ([D, S], HC-collapsed) a drafter consumes; empty unless engine.glm_feature_layers is set.
  std::vector<ggml_tensor *> feature_taps;
  std::vector<ggml_tensor *> kda_hist_updates;
  // Window decode (S > 1 tokens per pass, used to verify speculative drafts): the pass keeps the
  // recurrent KDA state after EVERY token in these snapshot tensors instead of overwriting the live
  // state, so a commit of the first m tokens is a device copy of snapshot m-1. [kda layer][token].
  int window = 0;
  std::vector<std::vector<ggml_tensor *>> kda_snap_state, kda_snap_hist;
  std::vector<ggml_tensor *> pending_snap_state, pending_snap_hist;  // set by build_kda, consumed by its caller
  std::vector<int> dsa_layers;
  std::vector<std::pair<int, ggml_tensor *>> moe_route_ids;
  std::vector<std::pair<int, ggml_tensor *>> prefill_route_ids;
  // CPU lanes (graph_early_ready): one per layer whose cold experts
  // run concurrently with that layer's GPU work.
  struct VramExpertHold {
    int layer = -1;
    int expert = -1;
    const uint8_t *device_ptr = nullptr;
  };
  std::vector<VramExpertHold> vram_expert_holds;
  std::vector<Glm5nextIndexerLayer> glm5next_indexer_layers;
  std::vector<Glm5nextIndexerSeed> glm5next_indexer_seeds;


  size_t host_reference_bytes = 0;
  // Any routed projections that lack a stable engine-owned DDR arena are
  // kept in one graph-owned DDR source arena. Keeping the large projections
  // as individual malloc/cudaHostRegister allocations made graph preparation
  // spend minutes in allocator/page registration. Existing graph-RAM arenas
  // and VRAM cache slots are referenced directly instead of copied here.
  // GLM's dynamic cache can instead keep read-only views into GGUF shard
  // mappings; those pages remain reclaimable by the OS and avoid duplicating
  // the full expert set in a second anonymous allocation.
  bool expert_source_mmap = false;
  void *expert_source_base = nullptr;
  size_t expert_source_capacity = 0;
  size_t expert_source_used = 0;
  size_t expert_source_tensors = 0;
  std::unordered_map<std::string, void *> expert_source_views;
  std::unordered_map<std::string, size_t> expert_source_view_bytes;
  // Partial compaction is in-place, but hot uploads still need the original
  // full-source addresses after the cold views have been rewritten.
  std::unordered_map<std::string, void *> expert_source_full_views;
  std::unordered_map<std::string, size_t> expert_source_full_view_bytes;
  // Expert source slices are registered individually rather than registering
  // the complete 67--78 GiB arena.  The latter can exceed this host's CUDA
  // host-registration ceiling and would leave the whole graph on pageable
  // memory.  Each entry here is a non-owning range inside expert_source_base;
  // destroy() unregisters it before the arena is freed.
  std::vector<HostAllocation> expert_source_pinned_ranges;
  // ggml_init(no_alloc=true) still owns a host-side context arena.  Keep it
  // in the same admission ledger as the graph's explicit host buffers; the
  // old watchdog only saw the latter and could therefore under-report the
  // graph's host peak during construction.
  size_t graph_workspace_bytes = 0;

  bool has_expert_source() const {
    if (expert_source_mmap)
      return !expert_source_views.empty();
    return expert_source_base != nullptr && expert_source_capacity != 0;
  }

  // Transfer only the source-side state to a graph with a different prompt
  // shape.  The graph context/scheduler and its prompt-sized tensors must be
  // rebuilt, while the large DDR expert arena must remain alive.  Partial
  // residency's tensor pointers belong to the old GGML context, so preserve
  // only its layer/expert lists and clear those pointers before the old graph
  // is destroyed.
  bool move_expert_source_to(FullGraph &dst) {
    if (!has_expert_source() || dst.has_expert_source())
      return false;
    if (!expert_source_mmap) {
      const auto owner = std::find_if(
          owned.begin(), owned.end(), [this](const HostAllocation &allocation) {
            return allocation.ptr == expert_source_base;
          });
      if (owner == owned.end()) {
        LOG_ERROR("[GGML-GLM5NEXT-FULL] expert source arena has no tracked "
                  "owner; refusing graph handoff\n");
        return false;
      }
      // The source views are non-owning slices into this allocation. Transfer
      // the allocation itself before the old prompt graph is destroyed, or
      // the reusable decode graph will retain dangling expert pointers.
      dst.owned.push_back(std::move(*owner));
      owned.erase(owner);
    }

    dst.expert_source_mmap = expert_source_mmap;
    dst.expert_source_base = expert_source_base;
    dst.expert_source_capacity = expert_source_capacity;
    dst.expert_source_used = expert_source_used;
    dst.expert_source_tensors = expert_source_tensors;
    dst.expert_source_views = std::move(expert_source_views);
    dst.expert_source_view_bytes = std::move(expert_source_view_bytes);
    dst.expert_source_full_views = std::move(expert_source_full_views);
    dst.expert_source_full_view_bytes =
        std::move(expert_source_full_view_bytes);
    dst.expert_source_pinned_ranges = std::move(expert_source_pinned_ranges);
    dst.host_reservation_bytes = host_reservation_bytes;

    dst.partial_expert_residency = partial_expert_residency;
    dst.vram_reference_experts = vram_reference_experts;
    dst.topology = topology;
    dst.dynamic_expert_cache = dynamic_expert_cache;
    dst.dynamic_upload_disabled = dynamic_upload_disabled;
    dst.partial_sources_compacted = partial_sources_compacted;
    dst.partial_hot_bytes = partial_hot_bytes;
    dst.partial_cold_bytes = partial_cold_bytes;
    dst.partial_hot_records = partial_hot_records;
    dst.vram_reference_bytes = vram_reference_bytes;
    dst.partial_usage_file = std::move(partial_usage_file);
    dst.partial_experts = std::move(partial_experts);
    dst.vram_expert_holds = std::move(vram_expert_holds);
    dst.host_reference_bytes = host_reference_bytes;
    dst.dynamic_clock = dynamic_clock;
    dst.dynamic_promotions = dynamic_promotions;
    dst.dynamic_compute_ms_ema = dynamic_compute_ms_ema;
    dst.dynamic_upload_ms_per_job = dynamic_upload_ms_per_job;
    dst.dynamic_upload = std::move(dynamic_upload);
    for (PartialExpertLayer &p : dst.partial_experts) {
      p.hot_gate_up = nullptr;
      p.hot_gate = nullptr;
      p.hot_up = nullptr;
      p.hot_down = nullptr;
      p.cold_gate_up = nullptr;
      p.cold_gate = nullptr;
      p.cold_up = nullptr;
      p.cold_down = nullptr;
      p.cold_map = nullptr;
      p.hot_map = nullptr;
      p.cold_mask = nullptr;
      p.hot_mask = nullptr;
      p.hot1_gate = nullptr;
      p.hot1_up = nullptr;
      p.hot1_down = nullptr;
      p.hot1_map = nullptr;
      p.hot1_mask = nullptr;
    }

    expert_source_mmap = false;
    expert_source_base = nullptr;
    expert_source_capacity = 0;
    expert_source_used = 0;
    expert_source_tensors = 0;
    expert_source_pinned_ranges.clear();
    host_reservation_bytes = 0;
    partial_expert_residency = false;
    vram_reference_experts = false;
    dynamic_expert_cache = false;
    dynamic_upload_disabled = false;
    partial_sources_compacted = false;
    partial_hot_bytes = 0;
    partial_cold_bytes = 0;
    partial_hot_records = 0;
    vram_reference_bytes = 0;
    partial_usage_file.clear();
    promote_release();
    partial_experts.clear();
    vram_expert_holds.clear();
    dynamic_clock = 0;
    dynamic_promotions = 0;
    dynamic_compute_ms_ema = 0.0;
    dynamic_upload_ms_per_job = 0.0;
    return true;
  }

  ~FullGraph() { destroy(); }

  void promote_release() {
    if (promo_worker) {
      {
        std::lock_guard<std::mutex> lock(promo_worker->m);
        promo_worker->stopping = true;
      }
      promo_worker->cv.notify_all();
      if (promo_worker->thread.joinable())
        promo_worker->thread.join();
      promo_worker.reset();
    }
    if (promo_stream) {
      cudaStreamSynchronize(promo_stream);
      cudaStreamDestroy(promo_stream);
      promo_stream = nullptr;
    }
    promo_pending = 0;
    promo_configured = promo_off = false;
  }

  void destroy() {
    promote_release();
    // The speculative ring's async copies write into gpu1_buffers owned by
    // this graph.  Join and drain them before any of those buffers are
    // released, including the retry path after a declined graph build.
    prefetch_ring_join();
    early_ready.clear();
    if (dynamic_upload) {
      {
        std::lock_guard<std::mutex> lock(dynamic_upload->mutex);
        dynamic_upload->stopping = true;
      }
      dynamic_upload->cv.notify_all();
      if (dynamic_upload->worker.joinable())
        dynamic_upload->worker.join();
      if (device >= 0)
        cudaSetDevice(device);
      if (dynamic_upload->stream) {
        cudaStreamSynchronize(dynamic_upload->stream);
        cudaStreamDestroy(dynamic_upload->stream);
      }
      if (dynamic_upload->staging) {
        cudaHostUnregister(dynamic_upload->staging);
        zm_aligned_free(dynamic_upload->staging);
      }
      MemoryGuard::release_host_bytes(
          dynamic_upload->host_reservation_bytes);
      dynamic_upload.reset();
    }
    if (sched) {
      zeromoe::live::release(sched);
      ggml_backend_sched_free(sched);
      sched = nullptr;
    }
    if (cpu) {
      ggml_backend_free(cpu);
      cpu = nullptr;
    }
    for (ggml_backend_buffer_t b : gpu1_buffers)
      if (b)
        ggml_backend_buffer_free(b);
    gpu1_buffers.clear();
    if (expert.buffer) {
      ggml_backend_buffer_free(expert.buffer);
      expert.buffer = nullptr;
    }
    if (expert1_buffer) {
      ggml_backend_buffer_free(expert1_buffer);
      expert1_buffer = nullptr;
    }
    if (state.buffer) {
      zeromoe::live::release(state.buffer);
      ggml_backend_buffer_free(state.buffer);
      state.buffer = nullptr;
    }
    if (dense.buffer && !dense_owner) {
      // Native expert-cache marker buffer: this graph owns it.  Borrowed
      // dense weights are released only by DenseArenaOwner.
      ggml_backend_buffer_free(dense.buffer);
    }
    dense.forget();
    dense_owner = nullptr;
    scratch.free_buffer();
    dense_upload_ms = 0.0;
    dense_uploads = 0;
    dense_cache_hits = 0;
    partial_expert_residency = false;
    dynamic_expert_cache = false;
    dynamic_upload_disabled = false;
    partial_sources_compacted = false;
    partial_hot_bytes = 0;
    partial_cold_bytes = 0;
    partial_hot_records = 0;
    vram_reference_bytes = 0;
    partial_usage_file.clear();
    partial_experts.clear();
    release_core(); // host buffers, context, owned host memory, counters
    expert_source_mmap = false;
    expert_source_base = nullptr;
    expert_source_capacity = 0;
    expert_source_used = 0;
    expert_source_tensors = 0;
    expert_source_views.clear();
    expert_source_view_bytes.clear();
    expert_source_full_views.clear();
    expert_source_full_view_bytes.clear();
    for (const HostAllocation &a : expert_source_pinned_ranges)
      if (a.pinned)
        cudaHostUnregister(a.ptr);
    expert_source_pinned_ranges.clear();
    indexer_pool_member_ids = indexer_pool_mask =
        indexer_pool_update_rows = indexer_pool_update_index =
            indexer_tail_indices = indexer_tail_mask = nullptr;
    positions_mod4 = positions_mod128 = block_positions4 = block_positions128 =
        nullptr;
    csa_zero_values = csa_zero_scores = nullptr;
    kda_state_out.clear();
    kda_hist_out.clear();
    kda_layers.clear();
    kda_state_inputs.clear();
    kda_hist_inputs.clear();
    dsa_kv_out.clear();
    dsa_prev_inputs.clear();
    indexer_prev_pool_inputs.clear();
    prefill_pool_valid = prefill_tail01 = prefill_sel_mask = nullptr;
    dsa_kv_storage.clear();
    kda_state_storage.clear();
    kda_hist_storage.clear();
    kda_state_updates.clear();
    kda_hist_updates.clear();
    kda_snap_state.clear();
    kda_snap_hist.clear();
    pending_snap_state.clear();
    pending_snap_hist.clear();
    window = 0;
    dsa_layers.clear();
    moe_route_ids.clear();
  prefill_route_ids.clear();
    glm5next_indexer_layers.clear();
    glm5next_indexer_seeds.clear();
    dsv4_layers.clear();
    dsv41_layers.clear();
    dsv41_engram_embeddings.clear();
    dsv41_engram_host_rows.clear();
    dsv4_stage_outputs.clear();
    // The prompt graph may have borrowed the main GPU's expert-cache pool
    // for its speculative ring.  All graph-owned buffers (including the
    // ring) are gone by now, so the cache can safely reclaim that VRAM.
    if (topology)
      topology->restore_detached_cache();
    topology = nullptr;
  }
};


// Helpers defined in ggml_glm5next_graph.cpp and used by the DeepSeek-V4 builder.
bool type_ok(GGUFType type);
bool configure_partial_experts(FullGraph &g);
size_t expert_source_bytes(const StreamingEngine &engine, int device_expert_layers);
size_t graph_host_live_bytes(const StreamingEngine &engine);
bool init_expert_source(FullGraph &g, size_t source_bytes);
bool preload_expert_source(FullGraph &g);
bool prepare_expert_source_only(FullGraph &g, const char *tag);
bool init_expert_arena(FullGraph &g);
bool init_dense_arena(FullGraph &g);
// Defined in ggml_deepseek_v4_graph.cpp, also used by the GLM builder.
bool graph_alloc_vram_headroom_ok(const FullGraph &g, const char *log_tag);
ggml_tensor *resident_tensor(FullGraph &g, ggml_context *ctx, const std::string &name);
ggml_tensor *build_ffn(FullGraph &g, ggml_context *ctx, ggml_tensor *cur, int layer, ggml_tensor *forced_ids);
void v41_cache_moe_sites_reset();
// Device route tables (ZEROMOE_DSV41_DEVICE_ROUTES): rebuild if dirty and start the miss server.
// Drop the decode sites built by one graph (before that graph is destroyed).
void v41_cache_moe_sites_drop(const FullGraph *g);
// Largest S of a multi-token decode (verify) graph.
constexpr int kV41MaxVerifyTokens = 8;
void v41_cache_moe_sites_release_holds();
void v41_decode_lane_stats_log_and_reset(uint64_t tokens);
void v41_pin_decode_main_thread(bool pin);  // decode main thread on the core the pinned CPU lane leaves free  // per-request decode CPU-lane totals
ggml_tensor *v41_build_cache_moe(FullGraph &g, ggml_tensor *cur, int layer,
                                 const int *token_ids,
                                 const int *decode_pos = nullptr);
// DeepSeek V4.1 Engram block as graph ops (projection, fused gate, residual add);
// `embedding` holds the hashed table rows for the batch, [n_hash_cols * head_dim, S].
ggml_tensor *v41_build_engram(FullGraph &g, ggml_context *ctx, ggml_tensor *res,
                              int layer, ggml_tensor *embedding);
ggml_tensor *hc_pre(FullGraph &g, ggml_context *ctx, ggml_tensor *x,
                    ggml_tensor *fn, ggml_tensor *scale, ggml_tensor *base,
                    ggml_tensor **post, ggml_tensor **comb,
                    ggml_tensor **pre_gate = nullptr,
                    ggml_tensor *collapse_carry = nullptr);
ggml_tensor *hc_pre_reference(ggml_context *ctx, ggml_tensor *x, ggml_tensor *weights);
ggml_tensor *hc_post(FullGraph &g, ggml_context *ctx, ggml_tensor *x, ggml_tensor *residual, ggml_tensor *post, ggml_tensor *comb);

}  // namespace glm5next_graph

#endif
