// See prefill_stream.hpp.
#include "prefill_stream.hpp"

#if defined(ZEROMOE_USE_GGML_CUDA)

#include "dsv41_payload_copy.h"
#include "engine.hpp"
#include "gpu_topology.hpp"
#include "logger.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <string>

extern "C" cudaStream_t zeromoe_ggml_backend_cuda_get_stream(ggml_backend_t backend);

namespace zeromoe::graph::prefill_stream {
namespace {

// ggml may be capturing the split into a CUDA graph; events then need the external form.
bool stream_is_capturing(cudaStream_t s) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(s, &cap);
  return cap == cudaStreamCaptureStatusActive;
}
unsigned record_flags(bool capturing) {
  return capturing ? cudaEventRecordExternal : cudaEventRecordDefault;
}
unsigned wait_flags(bool capturing) {
  return capturing ? cudaEventWaitExternal : cudaEventWaitDefault;
}

cudaEvent_t pending_write(const MoEExpertBlock &b) {
  return b.write_pending_inflight ? b.pending_write_event : nullptr;
}

void destroy_events(std::vector<cudaEvent_t> &events) {
  for (cudaEvent_t ev : events)
    if (ev) cudaEventDestroy(ev);
  events.clear();
}

}  // namespace

// ---- slot pools
// ---------------------------------------------------------------------------------------------------
bool slot_index(const ExpertSlotPool &pool, const uint8_t *ptr, int &physical) {
  if (!pool.base || !ptr || pool.stride == 0 || pool.slots <= 0 ||
      pool.stride > SIZE_MAX / (size_t)pool.slots)
    return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(pool.base);
  const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
  if (address < base) return false;
  const size_t offset = (size_t)(address - base);
  const size_t span = pool.stride * (size_t)pool.slots;
  if (offset >= span || offset % pool.stride) return false;
  const size_t slot = offset / pool.stride;
  if (slot >= (size_t)pool.slots || slot > (size_t)std::numeric_limits<int>::max()) return false;
  physical = (int)slot;
  return true;
}

// ---- chunk memory
// -------------------------------------------------------------------------------------------------
// The first part is padded to the full length, then an in-place SET_ROWS per further part (rows =
// all of dims below `dim`; SET's byte offset is capped at 1 GiB). A part is free once copied, so
// the join peaks at one full-size tensor plus a part; a concat tree keeps every part until the last
// concat and peaks near twice the output. Copies only.
ggml_tensor *join_parts(const StreamGraph &g, const std::vector<ggml_tensor *> &parts, int dim,
                        ggml_backend_t backend) {
  if (parts.empty()) return nullptr;
  if (parts.size() == 1) return parts[0];
  int64_t total = 0, row = 1;
  for (int d = 0; d < dim; ++d) row *= parts[0]->ne[d];
  bool ok = g.row_index != nullptr;
  for (ggml_tensor *t : parts) {
    total += t->ne[dim];
    ok = ok && ggml_is_contiguous(t) && t->type == GGML_TYPE_F32;
    for (int d = 0; d < GGML_MAX_DIMS; ++d)
      ok = ok && (d == dim || t->ne[d] == (d > dim ? 1 : parts[0]->ne[d]));
  }
  ok = ok && total <= g.row_index->ne[0];
  if (!ok) {
    LOG_ERROR(
        "[PREFILL-STREAM] join: parts are not contiguous F32 row blocks within the graph's rows\n");
    return nullptr;
  }
  int pad[4] = {0, 0, 0, 0};
  pad[dim] = (int)(total - parts[0]->ne[dim]);
  ggml_tensor *acc = ggml_pad_ext(g.ctx, parts[0], 0, pad[0], 0, pad[1], 0, pad[2], 0, pad[3]);
  if (backend) ggml_backend_sched_set_tensor_backend(g.sched, acc, backend);
  const auto shape = std::array<int64_t, 4>{acc->ne[0], acc->ne[1], acc->ne[2], acc->ne[3]};
  acc = ggml_reshape_2d(g.ctx, acc, row, total);
  int64_t at = parts[0]->ne[dim];
  for (size_t i = 1; i < parts.size(); ++i) {
    const int64_t n = parts[i]->ne[dim];
    auto *idx = ggml_view_1d(g.ctx, g.row_index, n, (size_t)at * sizeof(int32_t));
    acc = ggml_set_rows(g.ctx, acc, ggml_reshape_2d(g.ctx, parts[i], row, n), idx);
    if (backend) ggml_backend_sched_set_tensor_backend(g.sched, acc, backend);
    at += n;
  }
  return ggml_reshape_4d(g.ctx, acc, shape[0], shape[1], shape[2], shape[3]);
}

// Do not queue the parts first: the graph then computes each part right before its copy, so one
// part is live at a time.
ggml_tensor *join_rows_into(const StreamGraph &g, const std::vector<ggml_tensor *> &parts,
                            ggml_tensor *acc) {
  if (parts.empty() || !g.row_index || !acc) return nullptr;
  const int64_t cols = parts[0]->ne[0];
  int64_t total = 0;
  for (ggml_tensor *t : parts) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != cols || t->ne[2] != 1 ||
        t->ne[3] != 1)
      return nullptr;
    total += t->ne[1];
  }
  if (total > g.row_index->ne[0] || acc->ne[0] != cols || acc->ne[1] != total) return nullptr;
  int64_t at = 0;
  for (ggml_tensor *t : parts) {
    acc = ggml_set_rows(g.ctx, acc, t,
                        ggml_view_1d(g.ctx, g.row_index, t->ne[1], (size_t)at * sizeof(int32_t)));
    at += t->ne[1];
  }
  return acc;
}

ggml_tensor *sliced_expert_ffn(const StreamGraph &g, const SlicedFfn &spec,
                               const moe_routed::ExpertWeights &weights, ggml_tensor *input,
                               ggml_tensor *ids, ggml_tensor *route_weights,
                               ggml_backend_t backend) {
  if (spec.rows <= 0) return nullptr;
  std::vector<ggml_tensor *> outs;
  for (int t0 = 0; t0 < g.S; t0 += spec.rows) {
    const int n = std::min(spec.rows, g.S - t0);
    auto *x_i = ggml_view_3d(g.ctx, input, g.D, 1, n, input->nb[1], input->nb[2],
                             (size_t)t0 * input->nb[2]);
    auto *ids_i = ggml_view_2d(g.ctx, ids, spec.topk, n, ids->nb[1], (size_t)t0 * ids->nb[1]);
    auto *w_i = ggml_view_3d(g.ctx, route_weights, 1, spec.topk, n, route_weights->nb[1],
                             route_weights->nb[2], (size_t)t0 * route_weights->nb[2]);
    auto f = moe_routed::expert_ffn(g.ctx, weights, x_i, ids_i, spec.clamp, spec.clamp_fused, false,
                                    spec.fused_activation);
    if (!f.down) return nullptr;
    auto *weighted_i = ggml_mul(g.ctx, f.down, w_i);
    auto *branch_i = moe_routed::sum_topk(g.ctx, weighted_i, g.D, n, spec.topk);
    for (ggml_tensor *t : {f.gate_up, f.gate, f.up, f.act, f.down, weighted_i, branch_i})
      if (t) ggml_backend_sched_set_tensor_backend(g.sched, t, backend);
    ggml_build_forward_expand(g.graph, branch_i);
    outs.push_back(branch_i);
  }
  return join_parts(g, outs, 1, backend);
}

bool type_skips_masked_routes(int type) {
  switch (type) {
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ1_S:
    case GGML_TYPE_IQ1_M:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_IQ4_NL:
    case GGML_TYPE_Q1_0:
      return true;  // Q1_0: tests/test_iq1m_mmq_numerics.cpp
    default:
      return false;
  }
}

// ---- link balance
// -------------------------------------------------------------------------------------------------
int LinkBalance::pick() {
  int best = -1;
  double best_load = 0.0;
  for (size_t b = 0; b < size(); ++b) {
    const double load = load_with_next(b);
    if (best < 0 || load < best_load) {
      best = (int)b;
      best_load = load;
    }
  }
  if (best >= 0) ++count[(size_t)best];
  return best;
}

void LinkBalance::order(std::vector<int> &out) const {
  out.resize(size());
  for (size_t b = 0; b < size(); ++b) out[b] = (int)b;
  std::stable_sort(out.begin(), out.end(), [&](int a, int b) {
    return load_with_next((size_t)a) < load_with_next((size_t)b);
  });
}

// ---- expert overflow
// ----------------------------------------------------------------------------------------------
bool queue_staging(const ExpertSlotPool &pool, MoEExpertBlock *const *blocks, size_t count,
                   cudaStream_t stream) {
  if (!stream || count > (size_t)std::max(pool.slots, 0)) return false;
  int previous = 0;
  cudaGetDevice(&previous);
  cudaSetDevice(pool.device);
  bool ok = true;
  for (size_t i = 0; ok && i < count; ++i) {
    const MoEExpertBlock *block = blocks[i];
    const size_t bytes = block && block->slab_buffer
                             ? block->gate_proj.meta.size_bytes + block->up_proj.meta.size_bytes +
                                   block->down_proj.meta.size_bytes
                             : 0;
    if (block && pending_write(*block) &&
        cudaStreamWaitEvent(stream, pending_write(*block), 0) != cudaSuccess) {
      cudaGetLastError();
      ok = false;
      break;
    }
    ok = bytes && bytes <= pool.stride &&
         cudaMemcpyAsync(pool.base + i * pool.stride, block->slab_buffer, bytes,
                         cudaMemcpyHostToDevice, stream) == cudaSuccess;
  }
  cudaSetDevice(previous);
  return ok;
}

// ---- mapped host buffers
// -----------------------------------------------------------------------------------------
void *MappedBufferPool::get(size_t bytes) {
  bytes = rounded(bytes);
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = free_.find(bytes); it != free_.end()) {
      void *p = it->second;
      free_.erase(it);
      free_bytes_ -= bytes;
      return p;
    }
  }
  void *p = nullptr;
  return cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess
             ? p
             : nullptr;
}

void MappedBufferPool::put(void *p, size_t bytes) {
  if (!p) return;
  bytes = rounded(bytes);
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (free_bytes_ + bytes <= kMaxFreeBytes) {
      free_.emplace(bytes, p);
      free_bytes_ += bytes;
      return;
    }
  }
  cudaFreeHost(p);
}

MappedBufferPool &mapped_buffers() {
  static MappedBufferPool pool;
  return pool;
}

// ---- device-op markers
// ------------------------------------------------------------------------------------------
ggml_tensor *device_marker(const StreamGraph &g, CudaDeviceOpContext &op, ggml_tensor *dep,
                           ggml_backend_t backend, const char *name, int layer, bool full_output) {
  auto *dst = full_output ? ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, g.D, g.S)
                          : ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 1);
  auto *dummy = ggml_dup_tensor(g.ctx, dst);
  ggml_backend_sched_set_tensor_backend(g.sched, dummy, backend);
  auto *m = ggml_cpy(g.ctx, dummy, dst);
  m->extra = &op;
  m->src[2] = dep;
  ggml_set_name(m, (std::string(name) + std::to_string(layer)).c_str());
  ggml_backend_sched_set_tensor_backend(g.sched, m, backend);
  return m;
}

bool create_event(int device, cudaEvent_t &ev) {
  if (ev) return true;
  int prev = 0;
  cudaGetDevice(&prev);
  cudaSetDevice(device);
  const bool ok = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
  cudaSetDevice(prev);
  if (!ok) cudaGetLastError();
  return ok;
}

bool PayloadCopy::enqueue(const ggml_tensor *node, void *stream, void *user) {
  auto &p = *static_cast<PayloadCopy *>(user);
  return p.host && *p.host && p.floats &&
         dsv41_copy_mapped_launch(*p.host, static_cast<float *>(node->data), *p.floats, stream);
}

bool StreamWait::enqueue(const ggml_tensor *, void *stream, void *user) {
  auto &w = *static_cast<StreamWait *>(user);
  auto s = static_cast<cudaStream_t>(stream);
  return w.ev && cudaStreamWaitEvent(s, w.ev, wait_flags(stream_is_capturing(s))) == cudaSuccess;
}

// ---- partial sum between GPUs
// ------------------------------------------------------------------------------------
StagedTransfer::~StagedTransfer() {
  if (ev) cudaEventDestroy(ev);
  destroy_events(slice_ev);
  if (host && !shared_host) cudaFreeHost(host);
}

bool StagedTransfer::enqueue_send(const ggml_tensor *node, void *stream, void *user) {
  auto &x = *static_cast<StagedTransfer *>(user);
  auto s = static_cast<cudaStream_t>(stream);
  if (!x.host || !node->src[2] || !node->src[2]->data || x.bytes % sizeof(float) != 0) return false;
  const unsigned flags = record_flags(stream_is_capturing(s));
  const auto *src = static_cast<const float *>(node->src[2]->data);
  const size_t n = x.bytes / sizeof(float);
  if (x.slice_ev.empty())
    return dsv41_copy_device_to_mapped_launch(src, x.host, n, s) &&
           cudaEventRecordWithFlags(x.ev, s, flags) == cudaSuccess;
  const size_t parts = x.slice_ev.size();
  for (size_t i = 0; i < parts; ++i) {
    const size_t lo = n * i / parts, hi = n * (i + 1) / parts;
    if (!dsv41_copy_device_to_mapped_launch(src + lo, x.host + lo, hi - lo, s) ||
        cudaEventRecordWithFlags(x.slice_ev[i], s, flags) != cudaSuccess)
      return false;
  }
  return true;
}

bool StagedTransfer::enqueue_recv(const ggml_tensor *node, void *stream, void *user) {
  auto &x = *static_cast<StagedTransfer *>(user);
  auto s = static_cast<cudaStream_t>(stream);
  if (!x.host || !node->data || x.bytes % sizeof(float) != 0) return false;
  const unsigned flags = wait_flags(stream_is_capturing(s));
  auto *dst = static_cast<float *>(node->data);
  const size_t n = x.bytes / sizeof(float);
  if (x.slice_ev.empty())
    return cudaStreamWaitEvent(s, x.ev, flags) == cudaSuccess &&
           dsv41_copy_mapped_launch(x.host, dst, n, s);
  const size_t parts = x.slice_ev.size();
  for (size_t i = 0; i < parts; ++i) {
    const size_t lo = n * i / parts, hi = n * (i + 1) / parts;
    if (cudaStreamWaitEvent(s, x.slice_ev[i], flags) != cudaSuccess ||
        !dsv41_copy_mapped_launch(x.host + lo, dst + lo, hi - lo, s))
      return false;
  }
  return true;
}

// Kept across graphs and layers, grown when a branch is larger: allocating 168 MB of mapped memory
// per 8K chunk cost ~60 ms, and a chunk whose later layers each have fewer rows reallocated it per
// layer (20 x 5.7 ms). A graph builds only after the previous one finished running.
std::shared_ptr<float> shared_transfer_buffer(size_t bytes, size_t &capacity) {
  static std::shared_ptr<float> host;
  static size_t host_bytes = 0;
  if (!host || host_bytes < bytes) {
    void *raw = nullptr;
    host.reset();
    host_bytes = 0;
    if (cudaHostAlloc(&raw, bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
      host.reset(static_cast<float *>(raw), [](float *p) { cudaFreeHost(p); });
      host_bytes = bytes;
    }
  }
  capacity = host_bytes;
  return host;
}

// ---- FFN input to the second GPU
// --------------------------------------------------------------------------------
PeerInputCopy::~PeerInputCopy() {
  if (ev) cudaEventDestroy(ev);
  if (done) cudaEventDestroy(done);
  destroy_events(slice_ev);
}

bool PeerInputCopy::create() {
  int prev = 0;
  cudaGetDevice(&prev);
  cudaSetDevice(src_dev);
  const bool ev_ok = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
  bool done_ok = true;
  if (ev_ok) {
    cudaSetDevice(dst_dev);
    done_ok = cudaEventCreateWithFlags(&done, cudaEventDisableTiming) == cudaSuccess;
  }
  // The driver's own host-staged peer copy moved 168 MB in ~38 ms (8,192 rows); slices overlap both
  // directions.
  if (ev_ok && done_ok && bytes >= ((size_t)64 << 20)) {
    // One plain pinned buffer shared by all layers (each layer's copy is ordered after the previous
    // one's reads). Not the mapped return buffer: copies to mapped memory ran as peer copies and
    // blocked the host thread.
    static std::shared_ptr<float> staging;
    static size_t staging_bytes = 0;
    if (!staging || staging_bytes != bytes) {
      void *raw = nullptr;
      staging.reset();
      if (cudaHostAlloc(&raw, bytes, cudaHostAllocPortable) == cudaSuccess) {
        staging.reset(static_cast<float *>(raw), [](float *p) { cudaFreeHost(p); });
        staging_bytes = bytes;
      } else {
        cudaGetLastError();
      }
    }
    if (staging) {
      host_owner = staging;
      host = host_owner.get();
      cudaSetDevice(src_dev);
      slice_ev.assign(8, nullptr);
      for (auto &e : slice_ev)
        done_ok = done_ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
    }
  }
  cudaSetDevice(prev);
  if (!ev_ok || !done_ok) {
    cudaGetLastError();
    return false;
  }
  return true;
}

// Runs in the graph GPU's split right after the layer's normed FFN input is queued. Records an
// event on that stream, then queues the copy on the receiving GPU's own stream before the route
// node queues expert uploads, so the copy does not sit behind hundreds of prefetched experts.
bool PeerInputCopy::enqueue(const ggml_tensor *, void *stream, void *user) {
  auto &x = *static_cast<PeerInputCopy *>(user);
  auto s0 = static_cast<cudaStream_t>(stream);
  if (!x.src || !x.dst || !x.src->data || !x.dst->data || !x.dst_backend || !x.ev || !s0)
    return false;
  int prev = 0;
  if (cudaGetDevice(&prev) != cudaSuccess) return false;
  const bool capturing = stream_is_capturing(s0);
  const cudaError_t err = cudaEventRecordWithFlags(x.ev, s0, record_flags(capturing));
  cudaSetDevice(prev);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (x.host && !x.slice_ev.empty() && !capturing) {
    x.pending = true;
    return true;
  }
  return x.issue(capturing);
}

bool PeerInputCopy::issue_pending() {
  if (!pending) return true;
  pending = false;
  return issue(false);
}

bool PeerInputCopy::issue(bool capturing) {
  int prev = 0;
  if (cudaGetDevice(&prev) != cudaSuccess) return false;
  const unsigned rec = record_flags(capturing), wait = wait_flags(capturing);
  cudaSetDevice(dst_dev);
  cudaStream_t s1 = zeromoe_ggml_backend_cuda_get_stream(dst_backend);
  if (!s1) {
    cudaSetDevice(prev);
    return false;
  }
  cudaError_t err = cudaStreamWaitEvent(s1, ev, wait);
  if (err == cudaSuccess && host && !slice_ev.empty() && done) {
    // One non-blocking stream per device for each direction, shared by all layers (each layer's
    // copy is ordered after the previous layer's through the graph).
    static cudaStream_t down[16] = {}, up[16] = {};
    auto stream_for = [](cudaStream_t *tab, int dev) -> cudaStream_t {
      if (dev < 0 || dev >= 16) return nullptr;
      if (!tab[dev]) {
        cudaSetDevice(dev);
        if (cudaStreamCreateWithFlags(&tab[dev], cudaStreamNonBlocking) != cudaSuccess) {
          cudaGetLastError();
          tab[dev] = nullptr;
        }
      }
      return tab[dev];
    };
    cudaStream_t sd = stream_for(down, src_dev), su = stream_for(up, dst_dev);
    err = sd && su ? cudaSuccess : cudaErrorInvalidResourceHandle;
    // dst (shared by all layers) may still be read by the previous layer's work on the receiving
    // GPU's stream.
    if (err == cudaSuccess) err = cudaEventRecordWithFlags(done, s1, rec);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(su, done, wait);
    cudaSetDevice(src_dev);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(sd, ev, wait);
    const size_t n = bytes / sizeof(float), parts = slice_ev.size();
    const auto *from = static_cast<const float *>(src->data);
    auto *to = static_cast<float *>(dst->data);
    for (size_t i = 0; err == cudaSuccess && i < parts; ++i) {
      const size_t lo = n * i / parts, hi = n * (i + 1) / parts;
      cudaSetDevice(src_dev);
      err = cudaMemcpyAsync(host + lo, from + lo, (hi - lo) * sizeof(float), cudaMemcpyDeviceToHost,
                            sd);
      if (err == cudaSuccess) err = cudaEventRecordWithFlags(slice_ev[i], sd, rec);
      cudaSetDevice(dst_dev);
      if (err == cudaSuccess) err = cudaStreamWaitEvent(su, slice_ev[i], wait);
      if (err == cudaSuccess)
        err = cudaMemcpyAsync(to + lo, host + lo, (hi - lo) * sizeof(float), cudaMemcpyHostToDevice,
                              su);
    }
    cudaSetDevice(dst_dev);
    if (err == cudaSuccess) err = cudaEventRecordWithFlags(done, su, rec);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(s1, done, wait);
  } else if (err == cudaSuccess) {
    err = cudaMemcpyPeerAsync(dst->data, dst_dev, src->data, src_dev, bytes, s1);
  }
  if (err == cudaSuccess && done) {
    err = cudaEventRecordWithFlags(done, s1, rec);
    if (err == cudaSuccess) {
      if (copy_src) {
        cudaSetDevice(src_dev);
        if (cudaStreamWaitEvent(copy_src, done, wait) != cudaSuccess) cudaGetLastError();
      }
      if (copy_dst) {
        cudaSetDevice(dst_dev);
        if (cudaStreamWaitEvent(copy_dst, done, wait) != cudaSuccess) cudaGetLastError();
      }
    }
  }
  cudaSetDevice(prev);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

// ---- next-layer uploads
// ----------------------------------------------------------------------------------------
ExpertLocation *upload_balanced(GpuTopology &topo, const std::vector<ExpertSlotPool> &pools,
                                LinkBalance &balance, int layer, const PrefetchGate::Item &item,
                                bool prefer_bounce, bool stop_if_present) {
  std::vector<int> order;
  balance.order(order);
  for (int b : order) {
    ExpertLocation *loc = nullptr;
    {
      std::lock_guard<std::recursive_mutex> cache_lock(topo.cache_mutex);
      if (stop_if_present && topo.lookup_expert_slot_any_state(layer, item.expert)) return nullptr;
      loc = topo.upload_expert_async(
          layer, item.expert, item.block->slab_buffer, item.bytes, pools[(size_t)b].device,
          item.block->slab_pinned, prefer_bounce, false, UINT32_MAX,
          ExpertUploadSource::PrefillPrefetch, -1, pending_write(*item.block));
    }
    if (loc) {
      ++balance.count[(size_t)b];
      return loc;
    }
  }
  return nullptr;
}

PrefetchGate::~PrefetchGate() {
  if (ev) cudaEventDestroy(ev);
}

void PrefetchGate::clear() {
  items.clear();
  topo = nullptr;
  next_layer = -1;
}

void PrefetchGate::defer(const Item &item, int layer, GpuTopology &topology, bool bounce,
                         const std::vector<double> &weight) {
  if (next_layer < 0) {
    next_layer = layer;
    topo = &topology;
    prefer_bounce = bounce;
    balance.weight = weight;
    balance.count.assign(weight.size(), 0);
  }
  items.push_back(item);
}

bool PrefetchGate::enqueue(const ggml_tensor *, void *stream, void *user) {
  auto *gate = static_cast<PrefetchGate *>(user);
  if (!gate || !gate->ev) return true;
  int prev = 0;
  if (cudaGetDevice(&prev) != cudaSuccess) return true;
  auto s0 = static_cast<cudaStream_t>(stream);
  const bool capturing = stream_is_capturing(s0);
  if (cudaEventRecordWithFlags(gate->ev, s0, record_flags(capturing)) == cudaSuccess) {
    for (const auto &[dev, cs] : gate->copy_streams) {
      if (!cs) continue;
      cudaSetDevice(dev);
      if (cudaStreamWaitEvent(cs, gate->ev, wait_flags(capturing)) != cudaSuccess)
        cudaGetLastError();
    }
  } else {
    cudaGetLastError();
  }
  if (gate->topo && gate->next_layer >= 0 && !gate->items.empty() && gate->pools &&
      !gate->pools->empty()) {
    // The FFN merge of this layer is queued ahead of gate->ev, and the copy streams wait on it, so
    // the slots this layer staged are free for the next layer's uploads from here on instead of
    // from its route node.
    if (gate->release_holds) gate->release_holds();
    if (gate->balance.size() != gate->pools->size()) gate->balance.reset(gate->pools->size());
    for (auto &item : gate->items)
      if (item.block && item.block->slab_buffer)
        upload_balanced(*gate->topo, *gate->pools, gate->balance, gate->next_layer, item,
                        gate->prefer_bounce, true);
  }
  gate->clear();
  cudaSetDevice(prev);
  return true;
}

}  // namespace zeromoe::graph::prefill_stream

#endif  // ZEROMOE_USE_GGML_CUDA
