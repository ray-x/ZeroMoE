#pragma once

// Batched-prefill streaming of routed experts, shared by the full-graph families.
//
// A long prefill chunk routes to most experts of every layer, so its speed is set by how the
// non-resident experts reach the GPUs. This module holds the parts of that which do not depend on a
// model family:
//
//   chunk memory     join_parts / join_rows_into / sliced_expert_ffn: run a long chunk's rows in
//   slices, so only the
//                    [D, topk, rows] temporaries shrink; the matmul work is unchanged
//   link balance     LinkBalance: which GPU takes the next upload
//   expert overflow  rounds_needed / helper_share / StagingBatch: experts without a cache slot run
//   in further rounds GPU to GPU       PeerInputCopy (FFN input out), StagedTransfer (partial sum
//   back) stream order     PayloadCopy, StreamWait, PrefetchGate: device-op markers
//   (cuda_device_op.hpp)
//
// The family adapter decides where these go in its graph. Nothing here reads a setting or the
// environment.
//
// Numerics: with the same placement these helpers must not change an operation or the order of an
// addition. In particular the per-slice weighting is NOT in place: ggml-cuda fuses MUL -> top-k ADD
// only for a separate product, and the in-place form rounds differently, which flips near-tie
// routes further down.

#include "cuda_device_op.hpp"
#include "moe_routed_ggml.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

struct ExpertLocation;
class GpuTopology;
struct MoEExpertBlock;

namespace zeromoe::graph::prefill_stream {

// ---- graph handle
// -------------------------------------------------------------------------------------------------
struct StreamGraph {
  ggml_context *ctx = nullptr;
  ggml_cgraph *graph = nullptr;
  ggml_backend_sched_t sched = nullptr;
  int D = 0;
  int S = 0;
  ggml_tensor *row_index = nullptr;  // I32 [S] = 0..S-1; needed by the row joins
};

// ---- slot pools
// ---------------------------------------------------------------------------------------------------
// Equal-stride expert slots on one GPU: a VRAM cache pool or a staging buffer. The pool does not
// own the memory.
struct ExpertSlotPool {
  int device = -1;
  ggml_backend_t backend = nullptr;
  ggml_backend_buffer_t marker = nullptr;
  uint8_t *base = nullptr;
  size_t stride = 0;
  int slots = 0;
  bool shared_dynamic = false;
  int pool_id = -1;
};

// The slot index of `ptr`, false when it is not the start of one of the pool's slots.
bool slot_index(const ExpertSlotPool &pool, const uint8_t *ptr, int &physical);

// ---- chunk memory
// -------------------------------------------------------------------------------------------------
// Joins contiguous parts along their last non-unit dimension `dim` by copying each into its place
// in one tensor.
ggml_tensor *join_parts(const StreamGraph &g, const std::vector<ggml_tensor *> &parts, int dim,
                        ggml_backend_t backend = nullptr);

// Joins F32 row blocks [cols, n_i] into `acc` [cols, sum n_i] (already filled), one SET_ROWS per
// part.
ggml_tensor *join_rows_into(const StreamGraph &g, const std::vector<ggml_tensor *> &parts,
                            ggml_tensor *acc);

// One routed expert branch over the whole chunk in slices of at most `rows` tokens. ids [topk, S],
// weights [1, topk, S], input [D, 1, S]; returns the [D, S] weighted sum. `fused_activation`
// selects the single-op clamp.
struct SlicedFfn {
  int rows = 0;
  int topk = 0;
  float clamp = 0.0f;
  bool clamp_fused = false;
  bool fused_activation = false;
};
ggml_tensor *sliced_expert_ffn(const StreamGraph &g, const SlicedFfn &spec,
                               const moe_routed::ExpertWeights &weights, ggml_tensor *input,
                               ggml_tensor *ids, ggml_tensor *route_weights,
                               ggml_backend_t backend);

// Expert types whose batched CUDA MUL_MAT_ID takes the MMQ path, which skips negative ids
// (patches/ggml 0006).
bool type_skips_masked_routes(int type);

// ---- link balance
// -------------------------------------------------------------------------------------------------
// Distributes uploads over the pools so that count / weight stays level.
struct LinkBalance {
  std::vector<double> weight;
  std::vector<uint64_t> count;
  void reset(size_t pools) {
    weight.assign(pools, 1.0);
    count.assign(pools, 0);
  }
  size_t size() const { return weight.size(); }
  double load_with_next(size_t pool) const { return (double)(count[pool] + 1) / weight[pool]; }
  int pick();                               // least loaded pool, counted; -1 without pools
  void order(std::vector<int> &out) const;  // all pools, least loaded first (stable)
};

// ---- expert overflow
// ----------------------------------------------------------------------------------------------
inline int rounds_needed(int overflow, int slots_per_round, int fallback_rounds) {
  if (overflow <= 0) return 0;
  return slots_per_round > 0 ? (overflow + slots_per_round - 1) / slots_per_round : fallback_rounds;
}

// How many of a batch of `take` experts go to the helper GPU: up to half (its own link loads them
// in parallel), at least what exceeds the graph GPU's slots, capped by the helper's slots.
inline size_t helper_share(size_t take, size_t graph_slots, size_t helper_slots) {
  const size_t over_graph = take > graph_slots ? take - graph_slots : 0;
  const size_t half = take / 2;
  const size_t want = over_graph > half ? over_graph : half;
  return want < helper_slots ? want : helper_slots;
}

// Queues `blocks` into consecutive slots of a staging pool on `stream`. Each block's pending host
// write is waited for on the stream. False on the first block that is missing, too large, or fails
// to queue.
bool queue_staging(const ExpertSlotPool &pool, MoEExpertBlock *const *blocks, size_t count,
                   cudaStream_t stream);

// ---- mapped host buffers
// ----------------------------------------------------------------------------------------- Mapped
// pinned buffers of one size are reused across prefill graphs instead of being allocated per chunk.
class MappedBufferPool {
 public:
  void *get(size_t bytes);
  void put(void *p, size_t bytes);

 private:
  static constexpr size_t kMaxFreeBytes = (size_t)256 << 20;
  // Sizes differ by a few KB between layers and chunks: allocate in 512 KiB steps so they share
  // buffers.
  static size_t rounded(size_t bytes) {
    return (bytes + ((size_t)512 << 10) - 1) & ~(((size_t)512 << 10) - 1);
  }
  std::mutex mu_;
  std::multimap<size_t, void *> free_;
  size_t free_bytes_ = 0;
};
MappedBufferPool &mapped_buffers();

// ---- device-op markers
// ------------------------------------------------------------------------------------------ A
// CUDA-backend marker: CPY of a dummy leaf into a graph-allocated output; `dep` is a formal source
// that orders it. A marker that writes nothing into its output takes full_output = false: a [D, S]
// output that nothing consumes would stay allocated for the whole prefill graph.
ggml_tensor *device_marker(const StreamGraph &g, CudaDeviceOpContext &op, ggml_tensor *dep,
                           ggml_backend_t backend, const char *name, int layer,
                           bool full_output = true);

// Creates an event on `device`; the caller's current device is restored.
bool create_event(int device, cudaEvent_t &ev);

// Payload delivery: a host node writes `floats` values into mapped memory, and a kernel copies them
// into the marker's output, so they do not wait behind expert uploads on that GPU's copy engine.
// host/floats belong to the caller.
struct PayloadCopy {
  CudaDeviceOpContext op;
  float *const *host = nullptr;
  const size_t *floats = nullptr;
  ggml_tensor *marker = nullptr;
  static bool enqueue(const ggml_tensor *node, void *stream, void *user);
};

// The stream waits for an event that a host node earlier in the graph recorded.
struct StreamWait {
  CudaDeviceOpContext op;
  cudaEvent_t ev = nullptr;
  static bool enqueue(const ggml_tensor *node, void *stream, void *user);
};

// A partial sum from another GPU through mapped host memory. send: that GPU's stream, record; recv:
// the graph GPU's stream, wait, copy in. Large sums go in row slices, one event each, so both
// directions overlap.
struct StagedTransfer {
  CudaDeviceOpContext send, recv;
  cudaEvent_t ev = nullptr;
  std::vector<cudaEvent_t> slice_ev;  // empty: one copy, `ev`
  float *host = nullptr;
  std::shared_ptr<float> shared_host;  // set: a buffer shared by the graph, not freed here
  size_t bytes = 0;
  ~StagedTransfer();
  static bool enqueue_send(const ggml_tensor *node, void *stream, void *user);
  static bool enqueue_recv(const ggml_tensor *node, void *stream, void *user);
};
// The buffer all prefill transfers share; kept across graphs, grown when a transfer is larger. Null
// on failure.
std::shared_ptr<float> shared_transfer_buffer(size_t bytes, size_t &capacity);

// The layer's FFN input, copied to a second GPU ahead of the expert uploads. Without peer access
// large inputs are staged through pinned memory in overlapping row slices.
struct PeerInputCopy {
  CudaDeviceOpContext op;
  ggml_tensor *src = nullptr;
  ggml_tensor *dst = nullptr;
  ggml_backend_t dst_backend = nullptr;
  cudaEvent_t ev = nullptr;
  cudaEvent_t done = nullptr;
  cudaStream_t copy_src = nullptr,
               copy_dst = nullptr;  // upload streams that must run after the copy
  int src_dev = 0, dst_dev = 1;
  size_t bytes = 0;
  float *host = nullptr;
  std::shared_ptr<float> host_owner;
  std::vector<cudaEvent_t> slice_ev;  // on src_dev: slice i is in host memory
  // A staged copy is only announced by its marker. The layer's route node queues it with
  // issue_pending() after the scheduler has read that node's inputs, whose small copies would
  // otherwise wait behind the slices.
  bool pending = false;
  ~PeerInputCopy();
  bool create();         // events and staging, from src_dev / dst_dev / bytes
  bool issue_pending();  // true when nothing is pending
  static bool enqueue(const ggml_tensor *node, void *stream, void *user);

 private:
  bool issue(bool capturing);
};

// Next-layer uploads that wait for this layer's FFN merge. The marker makes the copy streams wait
// for the merge, releases the layer's slots (release_holds) and queues the uploads, which then fill
// the next attention window.
struct PrefetchGate {
  struct Item {
    int expert = -1;
    MoEExpertBlock *block = nullptr;
    size_t bytes = 0;
  };
  CudaDeviceOpContext op;
  cudaEvent_t ev = nullptr;
  std::vector<std::pair<int, cudaStream_t>> copy_streams;
  const std::vector<ExpertSlotPool> *pools = nullptr;
  std::function<void()> release_holds;

  std::vector<Item> items;
  int next_layer = -1;
  GpuTopology *topo = nullptr;
  bool prefer_bounce = false;
  LinkBalance balance;

  ~PrefetchGate();
  void clear();
  // Defers one upload to the gate. The first one of a layer fixes the target and the link weights.
  void defer(const Item &item, int layer, GpuTopology &topology, bool bounce,
             const std::vector<double> &weight);
  static bool enqueue(const ggml_tensor *node, void *stream, void *user);
};

// Uploads one expert of `layer` into the least loaded pool that has an evictable slot; the pool is
// counted in `balance`. Null when every pool refused.
ExpertLocation *upload_balanced(GpuTopology &topo, const std::vector<ExpertSlotPool> &pools,
                                LinkBalance &balance, int layer, const PrefetchGate::Item &item,
                                bool prefer_bounce, bool stop_if_present = false);

}  // namespace zeromoe::graph::prefill_stream
