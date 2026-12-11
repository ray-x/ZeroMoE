// Qwen4Exp full graph: Routed-MoE layer builders: host node, GPU stage node, expert split tables,
// and the per-layer MoE graph.
//
// Split out of the former single-file ggml_qwen4exp_graph.cpp; shared
// declarations live in ggml_qwen4exp_graph_internal.hpp.

#include "ggml_qwen4exp_graph_internal.hpp"
#include "remote_expert_lane.hpp"
#include "aliased_expert_placement.hpp"
#include "graph_settings_global.hpp"

#include <cstdlib>

// Async cold-expert lane handshake (kernels/math/zm_lane_flag.cu): spins on the
// lane's device flag, then copies the lane output. Used as a
// zeromoe::graph::CudaDeviceOpContext::enqueue inside a CUDA graph split.
extern "C" bool zeromoe_zm_lane_wait_enqueue(const struct ggml_tensor * node,
                                             void * stream, void * user);

#if defined(ZEROMOE_USE_GGML_CUDA)

using namespace qwen4exp_graph;

namespace qwen4exp_graph {

namespace {
// Qwen-only GPU-assist ring: a small VRAM ring per projection, sized for the
// largest expert plane of the model. The lane's private GPU graph stages a
// subset of the cold experts into it and computes them concurrently with the
// fused CPU cold node. No GLM or shared-lane state is touched.
std::shared_ptr<GpuAssistShared> qwen_cold_assist_ring(
    const StreamingEngine &engine, int device, int slots) {
  static std::shared_ptr<GpuAssistShared> shared;
  static int shared_device = -1;
  if (shared && shared_device == device) return shared;
  shared.reset();
  const auto &c = engine.model_file.architecture_config;
  if (c.n_experts <= 0 || slots <= 0) return nullptr;
  auto s = std::make_shared<GpuAssistShared>();
  s->be = ggml_backend_cuda_init(device);
  if (!s->be) return nullptr;
  s->slots = slots;
  const char *stems[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight",
                          "ffn_down_exps.weight"};
  for (int p = 0; p < 3; ++p) {
    const std::string suffix = stems[p];
    for (const auto &[name, t] : engine.model_file.tensors) {
      if (name.size() < suffix.size() ||
          name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
        continue;
      if (t.shape.size() < 3 || t.shape[0] <= 0 || t.shape[1] <= 0)
        continue;
      const size_t plane = static_cast<size_t>(
          ggml_row_size(static_cast<ggml_type>(t.type), t.shape[0])) *
          static_cast<size_t>(t.shape[1]);
      s->plane_cap[p] = std::max(s->plane_cap[p], plane);
    }
    if (s->plane_cap[p] == 0) return nullptr;
    s->ring[p] = ggml_backend_alloc_buffer(
        s->be, s->plane_cap[p] * static_cast<size_t>(slots) + 4096);
    if (!s->ring[p]) return nullptr;
  }
  shared = std::move(s);
  shared_device = device;
  return shared;
}
} // namespace

// Replace one complete routed MoE FFN with a CUDA-captured host marker. The
// marker carries route tensors as hidden GGML dependencies, while the bridge
// uses fixed pinned buffers and an immutable DDR arena. Both the legacy
// interleaved arena and the newer projection-compact arena are supported;
// the latter is passed to GGML through three independent expert-axis strides.
// This is intentionally decode-only: the CPU runner's strided interface is a
// single-token contract and the scheduler-split prefill path remains unchanged.
ggml_tensor *build_qwen4exp_host_node(
    FullGraph &g, ggml_context *ctx, ggml_tensor *cur, ggml_tensor *ids,
    ggml_tensor *weights, int layer) {
  if (!g.decode_mode || g.S != 1 || !g.engine ||
      !g.engine->qwen4exp_cpu_offload_layer_enabled(layer))
    return nullptr;

  const auto &c = g.engine->model_file.architecture_config;
  const auto *arena = g.engine->graph_ram_arena(layer);
  const bool arena_valid =
      arena && g.engine->graph_ram_layer_ready(layer) && arena->base &&
      arena->gate_bytes != 0 && arena->up_bytes != 0 &&
      arena->down_bytes != 0 &&
      (arena->projection_compact
           ? (arena->gate_stride >= arena->gate_bytes &&
              arena->up_stride >= arena->up_bytes &&
              arena->down_stride >= arena->down_bytes)
           : (arena->stride != 0 &&
              arena->stride >= arena->gate_bytes + arena->up_bytes +
                                    arena->down_bytes));
  if (!arena_valid ||
      layer < 0 || layer >= static_cast<int>(g.engine->layers_experts.size()) ||
      g.engine->layers_experts[static_cast<size_t>(layer)].empty()) {
    LOG_WARN(
        "[QWEN4EXP-HOST-NODE] layer=%d declined: complete compatible "
        "DDR arena is required\n",
        layer);
    return nullptr;
  }

  const auto &first = g.engine->layers_experts[static_cast<size_t>(layer)][0];
  if (!first.gate_proj.host_ptr || !first.up_proj.host_ptr ||
      !first.down_proj.host_ptr)
    return nullptr;

  auto node_ctx = std::make_unique<Qwen4ExpCudaHostNodeContext>();
  node_ctx->layer_index = layer;
  const auto split_resident_it = g.split_gpu_expert_ids.find(layer);
  if (split_resident_it != g.split_gpu_expert_ids.end())
    node_ctx->gpu_resident_experts = split_resident_it->second;
  // Reuse the persistent CPU pool already owned by this FullGraph.  The
  // callback runner borrows it; FullGraph remains responsible for teardown.
  node_ctx->shared_cpu_threadpool = g.cpu_threadpool;
  node_ctx->shared_cpu_threads = g.cpu_threads;
  node_ctx->projection_compact = arena->projection_compact;
  LOG_INFO("[QWEN4EXP-HOST-NODE] layer=%d allocating callback context "
           "arena=%p bytes=%zu layout=%s gate_stride=%zu up_stride=%zu "
           "down_stride=%zu\n",
           layer, static_cast<void *>(arena->base), arena->bytes,
           arena->projection_compact ? "projection-compact" : "interleaved",
           arena->gate_stride, arena->up_stride, arena->down_stride);
  node_ctx->gate_plane = arena->base + arena->gate_offset;
  node_ctx->up_plane = arena->base + arena->up_offset;
  node_ctx->down_plane = arena->base + arena->down_offset;
  node_ctx->layer = {node_ctx->gate_plane,
                     node_ctx->up_plane,
                     node_ctx->down_plane,
                     arena->gate_bytes,
                     arena->up_bytes,
                     arena->down_bytes,
                     static_cast<uint32_t>(first.gate_proj.meta.type),
                     static_cast<uint32_t>(first.up_proj.meta.type),
                     static_cast<uint32_t>(first.down_proj.meta.type)};
  node_ctx->n_experts = c.n_experts;
  node_ctx->d_model = g.D;
  node_ctx->d_ff = c.moe_inter;
  node_ctx->topk = c.topk;
  node_ctx->expert_stride = arena->stride;
  node_ctx->gate_stride = arena->gate_stride;
  node_ctx->up_stride = arena->up_stride;
  node_ctx->down_stride = arena->down_stride;
  node_ctx->input_bytes = static_cast<size_t>(g.D) * sizeof(float);
  node_ctx->gpu_reduce = true;
  node_ctx->output_bytes =
      node_ctx->input_bytes *
      (node_ctx->gpu_reduce ? static_cast<size_t>(c.topk) : 1);
  node_ctx->ids_bytes = static_cast<size_t>(c.topk) * sizeof(int32_t);
  node_ctx->weights_bytes = static_cast<size_t>(c.topk) * sizeof(float);
  node_ctx->host_input = static_cast<float *>(
      alloc_registered_host(g, node_ctx->input_bytes));
  node_ctx->host_output = static_cast<float *>(
      alloc_registered_host(g, node_ctx->output_bytes));
  if (node_ctx->transport_diag) {
    node_ctx->host_output_gpu_check = static_cast<float *>(
        alloc_registered_host(g, node_ctx->output_bytes));
  }
  node_ctx->host_ids = static_cast<int32_t *>(
      alloc_registered_host(g, node_ctx->ids_bytes));
  node_ctx->host_weights = static_cast<float *>(
      alloc_registered_host(g, node_ctx->weights_bytes));
  LOG_INFO("[QWEN4EXP-HOST-NODE] layer=%d callback buffers input=%p output=%p "
           "ids=%p weights=%p\n",
           layer, static_cast<void *>(node_ctx->host_input),
           static_cast<void *>(node_ctx->host_output),
           static_cast<void *>(node_ctx->host_ids),
           static_cast<void *>(node_ctx->host_weights));
  if (!node_ctx->host_input || !node_ctx->host_output ||
      !node_ctx->host_ids || !node_ctx->host_weights ||
      (node_ctx->transport_diag && !node_ctx->host_output_gpu_check))
    return nullptr;

  cudaSetDevice(g.device);
  LOG_INFO("[QWEN4EXP-HOST-NODE] layer=%d creating timing events\n", layer);
  if (cudaEventCreate(&node_ctx->d2h_start) != cudaSuccess ||
      cudaEventCreate(&node_ctx->d2h_end) != cudaSuccess ||
      cudaEventCreate(&node_ctx->h2d_start) != cudaSuccess ||
      cudaEventCreate(&node_ctx->h2d_end) != cudaSuccess ||
      (node_ctx->transport_diag &&
       cudaEventCreate(&node_ctx->post_h2d_check_end) != cudaSuccess))
    return nullptr;

  // Warm the persistent CPU GGML plan before capture. The graph callback must
  // not be the first call that allocates/builds the CPU plan.
  std::fill_n(node_ctx->host_input, g.D, 0.0f);
  std::fill_n(node_ctx->host_output, node_ctx->output_bytes / sizeof(float),
              0.0f);
  std::fill_n(node_ctx->host_ids, c.topk, 0);
  std::fill_n(node_ctx->host_weights, c.topk,
              1.0f / static_cast<float>(std::max(1, c.topk)));
  LOG_INFO("[QWEN4EXP-HOST-NODE] layer=%d warming CPU plan type=(%u,%u,%u) "
           "dims=(%d,%d,%d) layout=%s planes=(%p,%p,%p) strides=(%zu,%zu,%zu)\n",
           layer, node_ctx->layer.gate_type, node_ctx->layer.up_type,
           node_ctx->layer.down_type, node_ctx->d_model, node_ctx->d_ff,
           node_ctx->topk,
           node_ctx->projection_compact ? "projection-compact" : "interleaved",
           node_ctx->gate_plane, node_ctx->up_plane, node_ctx->down_plane,
           node_ctx->gate_stride, node_ctx->up_stride,
           node_ctx->down_stride);
  bool warm_ok = false;
  GgmlQwenCpuMoeRunner *warm_runner = nullptr;
  if (node_ctx->projection_compact) {
    warm_runner = &GgmlQwenCpuMoeRunner::instance_for_strided_planes(
            node_ctx->layer, node_ctx->n_experts, node_ctx->d_model,
            node_ctx->d_ff, node_ctx->topk, node_ctx->gate_stride,
            node_ctx->up_stride, node_ctx->down_stride,
            node_ctx->gpu_reduce);
    if (node_ctx->gpu_reduce)
      warm_ok = warm_runner->run_strided_planes_down(
          node_ctx->host_input, node_ctx->host_output, node_ctx->layer,
          node_ctx->gate_plane, node_ctx->up_plane, node_ctx->down_plane,
          node_ctx->host_ids, node_ctx->n_experts, node_ctx->d_model,
          node_ctx->d_ff, node_ctx->topk, node_ctx->gate_stride,
          node_ctx->up_stride, node_ctx->down_stride);
    else
    warm_ok = warm_runner->run_strided_planes(
        node_ctx->host_input, node_ctx->host_output, node_ctx->layer,
        node_ctx->gate_plane, node_ctx->up_plane, node_ctx->down_plane,
        node_ctx->host_ids, node_ctx->n_experts, node_ctx->host_weights,
        node_ctx->d_model, node_ctx->d_ff, node_ctx->topk,
        node_ctx->gate_stride, node_ctx->up_stride, node_ctx->down_stride);
  } else {
    warm_runner = &GgmlQwenCpuMoeRunner::instance_for_strided(
            node_ctx->layer, node_ctx->n_experts, node_ctx->d_model,
            node_ctx->d_ff, node_ctx->topk, node_ctx->expert_stride,
            node_ctx->gpu_reduce);
    if (node_ctx->gpu_reduce)
      warm_ok = warm_runner->run_strided_down(
          node_ctx->host_input, node_ctx->host_output, node_ctx->layer,
          node_ctx->gate_plane, node_ctx->up_plane, node_ctx->down_plane,
          node_ctx->host_ids, node_ctx->n_experts, node_ctx->d_model,
          node_ctx->d_ff, node_ctx->topk, node_ctx->expert_stride);
    else
    warm_ok = warm_runner->run_strided(
        node_ctx->host_input, node_ctx->host_output, node_ctx->layer,
        node_ctx->gate_plane, node_ctx->up_plane, node_ctx->down_plane,
        node_ctx->host_ids, node_ctx->n_experts, node_ctx->host_weights,
        node_ctx->d_model, node_ctx->d_ff, node_ctx->topk,
        node_ctx->expert_stride);
  }
  if (!warm_ok) {
    LOG_WARN("[QWEN4EXP-HOST-NODE] layer=%d CPU plan warm-up failed\n", layer);
    return nullptr;
  }
  // Experimental direct-dispatch path retired.
  const bool direct_fused_requested = false;
  const bool direct_pool_requested = false;
  if (warm_runner && direct_pool_requested) {
    // The raw direct executor owns its pre-sized worker team.  Borrowing the
    // FullGraph GGML pool here would tear down that direct signature during
    // warm-up and recreate it from inside the first replay callback, exactly
    // where we need deterministic wake-up behavior.  Prepare the team now,
    // before capture; replay only arms/disarms it.
    warm_runner->prepare_direct_workers();
    node_ctx->cpu_runner = warm_runner;
    LOG_INFO("[QWEN4EXP-HOST-NODE] layer=%d prepared direct CPU team "
             "threads=%d before graph capture\n",
             layer, warm_runner->thread_count());
  } else if (warm_runner && !direct_fused_requested &&
             node_ctx->shared_cpu_threadpool &&
             node_ctx->shared_cpu_threads > 0) {
    warm_runner->bind_external_threadpool(node_ctx->shared_cpu_threadpool,
                                          node_ctx->shared_cpu_threads);
    node_ctx->cpu_runner = warm_runner;
    LOG_INFO("[QWEN4EXP-HOST-NODE] layer=%d borrowing FullGraph CPU pool "
             "%p threads=%d\n",
             layer, static_cast<void *>(node_ctx->shared_cpu_threadpool),
             node_ctx->shared_cpu_threads);
  } else if (warm_runner) {
    node_ctx->cpu_runner = warm_runner;
  }
  // An owned runner may suspend its private native ggml pool between
  // callbacks.  A borrowed FullGraph pool must remain available to ordinary
  // scheduler CPU splits, so it is deliberately never paused here.
  if (warm_runner && !warm_runner->uses_external_threadpool())
    warm_runner->pause_workers();
  LOG_INFO("[QWEN4EXP-HOST-NODE] layer=%d CPU plan warm-up complete\n", layer);

  ggml_tensor *input3 = ggml_reshape_3d(ctx, cur, g.D, 1, g.S);
  if (!input3)
    return nullptr;
  if (input3->type != GGML_TYPE_F32)
    input3 = ggml_cast(ctx, input3, GGML_TYPE_F32);
  input3 = ggml_cont(ctx, input3);
  ggml_tensor *route_ids = ggml_cont(ctx, ids);
  ggml_tensor *route_weights = ggml_cont(ctx, weights);
  if (!input3 || !route_ids || !route_weights)
    return nullptr;

  const bool gpu_reduce = node_ctx->gpu_reduce;
  ggml_tensor *destination = ggml_new_tensor_2d(
      ctx, GGML_TYPE_F32, g.D, gpu_reduce ? c.topk : g.S);
  if (!destination)
    return nullptr;
  ggml_set_name(destination,
                ("qwen4exp_host_moe_output_l" + std::to_string(layer))
                    .c_str());
  // In GPU-reduce mode only row 0 is a real copy target; the bridge H2D
  // fills all topk rows of the destination from the callback's output.
  ggml_tensor *copy_dst =
      gpu_reduce ? ggml_view_2d(ctx, destination, g.D, 1, destination->nb[1], 0)
                 : destination;
  ggml_tensor *marker_source = input3;
  ggml_tensor *marker = ggml_cpy(ctx, marker_source, copy_dst);
  if (!marker)
    return nullptr;
  marker->extra = node_ctx.get();
  // These are dependency-only sources. The CUDA bridge copies them to the
  // pinned route buffers before the callback; the ordinary CPY backend never
  // sees this marker because the bridge consumes it first.
  marker->src[2] = route_ids;
  if (!gpu_reduce)
    marker->src[3] = route_weights;
  ggml_set_name(marker,
                ("qwen4exp_host_moe_marker_l" + std::to_string(layer))
                    .c_str());
  ggml_tensor *result = marker;
  if (gpu_reduce) {
    // [D, topk] unweighted expert outputs -> weight and sum over topk.
    ggml_tensor *per_expert =
        ggml_view_3d(ctx, marker, g.D, c.topk, 1, destination->nb[1],
                     destination->nb[1] * c.topk, 0);
    ggml_tensor *prod = ggml_mul(ctx, per_expert, route_weights);
    ggml_tensor *t = ggml_cont(ctx, ggml_permute(ctx, prod, 1, 0, 2, 3));
    ggml_tensor *sum = ggml_sum_rows(ctx, t);
    result = ggml_reshape_2d(ctx, sum, g.D, g.S);
    if (!per_expert || !prod || !t || !sum || !result)
      return nullptr;
    if (g.sched) {
      ggml_backend_sched_set_tensor_backend(g.sched, per_expert, g.cuda);
      ggml_backend_sched_set_tensor_backend(g.sched, prod, g.cuda);
      ggml_backend_sched_set_tensor_backend(g.sched, t, g.cuda);
      ggml_backend_sched_set_tensor_backend(g.sched, sum, g.cuda);
    }
  }
  if (g.sched) {
    ggml_backend_sched_set_tensor_backend(g.sched, destination, g.cuda);
    ggml_backend_sched_set_tensor_backend(g.sched, marker, g.cuda);
  }
  g.host_node_contexts.push_back(std::move(node_ctx));
  LOG_INFO("[QWEN4EXP-HOST-NODE] captured CPU MoE marker for layer=%d "
           "(D=%d topk=%d stride=%zu)\n",
           layer, g.D, c.topk, arena->stride);
  return result;
}

// Generalizes Option-B's layer-13 staging proof
// (qwen4exp_stage_layer13_before_graph/StageBinding) into a mechanism
// covering every host-resident layer listed in
// engine.qwen4exp_gpu_stage_layers, for real per-token routing instead of
// a forced test set. Where the layer-13 proof issues its
// upload_expert_active_projections_async() call as ordinary host code
// immediately before graph replay -- which only works because it forces a
// fixed route (build_moe's g.stage_route_ids branch) -- this uses the SAME
// CUDA-graph host-node-callback technique qwen4exp_cuda_host_node_callback/
// zeromoe_qwen4exp_cuda_host_node_enqueue already prove works mid-replay
// with REAL per-token data: a captured D2H(ids)->host-callback(gather)->
// H2D(compact planes) sequence that re-executes on every cudaGraphLaunch
// replay with that token's real routed ids.
//
// Correctness invariant (see also Qwen4ExpGpuStageContext's own comment):
// the callback writes routed expert ids[k]'s bytes into destination slot
// k, for k in [0,topk), in the SAME order `ids` itself lists them. Because
// build_moe's combine weights (`weights = ggml_get_rows(ctx, probs3,
// ids)`) are ALSO indexed by that same order, a MUL_MAT_ID call against
// these compact destinations can use a CONSTANT [0..topk-1] ids tensor --
// slot k IS real expert ids[k] by construction -- with no per-token id
// remap needed. Do NOT reassign `ids` itself here the way the layer-13
// proof does (build_moe's `ids = g.stage_route_ids` line): that would
// desync the real combine weights from the real routing, which the proof
// gets away with only because it forces both consistently to the same
// fake set.
//
// Decode (S==1) only -- see engine.qwen4exp_gpu_stage_enabled's own
// comment for why prefill needs a different, batch-proportional design.
// Returns the index into g.gpu_stage_bindings on success, -1 on any
// failure (caller falls through to the next dispatch strategy for this
// layer -- CPU-offload if enabled, otherwise today's plain CPU path;
// never a hard error for the whole graph build).
int build_gpu_stage_node(FullGraph &g, ggml_context *ctx, ggml_tensor *ids,
                         int layer) {
  if (!g.decode_mode || g.S != 1 || !g.engine ||
      !g.engine->qwen4exp_gpu_stage_layer_enabled(layer))
    return -1;

  const auto &c = g.engine->model_file.architecture_config;
  const auto *arena = g.engine->graph_ram_arena(layer);
  const bool arena_valid =
      arena && g.engine->graph_ram_layer_ready(layer) && arena->base &&
      arena->gate_bytes != 0 && arena->up_bytes != 0 &&
      arena->down_bytes != 0 &&
      (arena->projection_compact
           ? (arena->gate_stride >= arena->gate_bytes &&
              arena->up_stride >= arena->up_bytes &&
              arena->down_stride >= arena->down_bytes)
           : (arena->stride != 0 &&
              arena->stride >= arena->gate_bytes + arena->up_bytes +
                                    arena->down_bytes));
  if (!arena_valid || layer < 0 ||
      layer >= static_cast<int>(g.engine->layers_experts.size()) ||
      g.engine->layers_experts[static_cast<size_t>(layer)].empty()) {
    LOG_WARN("[QWEN4EXP-GPU-STAGE] layer=%d declined: complete compatible "
             "DDR arena is required\n",
             layer);
    return -1;
  }
  const auto &first = g.engine->layers_experts[static_cast<size_t>(layer)][0];
  if (!first.gate_proj.host_ptr || !first.up_proj.host_ptr ||
      !first.down_proj.host_ptr)
    return -1;

  // Compact destination tensors: [cols, rows, topk] -- same shape
  // convention build_split_gpu_tensor already uses for its own compact GPU
  // tensors, sized for `topk` (constant per token) instead of a static
  // hot-set count. Bump-allocated from the SAME device_expert_buffer arena
  // device-resident layers use (see device_expert_bytes()'s staging-bytes
  // block for the matching capacity accounting) -- never copied into here
  // directly; only the per-token host-node callback below ever writes
  // their bytes.
  auto make_dst = [&](const char *stem,
                      ggml_type type) -> ggml_tensor * {
    const GGUFTensor *m = model_tensor(
        *g.engine, "blk." + std::to_string(layer) + "." + stem);
    if (!m || m->shape.size() < 3)
      return nullptr;
    std::vector<int64_t> shape = {static_cast<int64_t>(m->shape[0]),
                                  static_cast<int64_t>(m->shape[1]),
                                  static_cast<int64_t>(c.topk)};
    ggml_tensor *t = new_tensor(ctx, type, shape);
    if (!t)
      return nullptr;
    void *addr = nullptr;
    bool new_allocation = false;
    const std::string key =
        "gpu_stage:" + std::to_string(layer) + ":" + stem;
    if (!bind_or_allocate_expert(g, t, key, &addr, &new_allocation))
      return nullptr;
    ggml_set_name(t, (std::string("blk.") + std::to_string(layer) + "." +
                      stem + ".gpu_stage")
                         .c_str());
    return t;
  };

  FullGraph::GpuStageBinding binding;
  binding.gate_dst = make_dst(
      "ffn_gate_exps.weight", static_cast<ggml_type>(first.gate_proj.meta.type));
  binding.up_dst = make_dst(
      "ffn_up_exps.weight", static_cast<ggml_type>(first.up_proj.meta.type));
  binding.down_dst = make_dst(
      "ffn_down_exps.weight", static_cast<ggml_type>(first.down_proj.meta.type));
  if (!binding.gate_dst || !binding.up_dst || !binding.down_dst) {
    LOG_WARN("[QWEN4EXP-GPU-STAGE] layer=%d declined: compact device "
             "destination allocation failed (VRAM budget?)\n",
             layer);
    return -1;
  }

  // Bounded overhead fix: gate_dst/up_dst/down_dst were just bump-allocated
  // back-to-back (nothing else allocates from device_expert_buffer between
  // the three make_dst() calls above), so they form one
  // contiguous-modulo-alignment span -- confirm that here rather than
  // assume it, so a future allocator change fails closed (falls back to a
  // separate allocation) instead of silently corrupting an H2D copy.
  const auto *gate_base = static_cast<const uint8_t *>(binding.gate_dst->data);
  const auto *up_base = static_cast<const uint8_t *>(binding.up_dst->data);
  const auto *down_base = static_cast<const uint8_t *>(binding.down_dst->data);
  const size_t up_offset = static_cast<size_t>(up_base - gate_base);
  const size_t down_offset = static_cast<size_t>(down_base - gate_base);
  const size_t combined_bytes = down_offset + ggml_nbytes(binding.down_dst);
  if (up_base <= gate_base || down_base <= up_base ||
      up_offset < ggml_nbytes(binding.gate_dst) ||
      down_offset < up_offset + ggml_nbytes(binding.up_dst)) {
    LOG_WARN("[QWEN4EXP-GPU-STAGE] layer=%d declined: gate/up/down device "
             "destinations are not contiguous (bump-allocator layout "
             "changed?) -- combined single-copy staging requires it\n",
             layer);
    return -1;
  }

  binding.ids_dispatch_const = host_input(
      g, ctx, GGML_TYPE_I32, {c.topk, g.S},
      static_cast<size_t>(c.topk) * static_cast<size_t>(g.S) * sizeof(int32_t),
      (std::string("qwen_gpu_stage_ids_l") + std::to_string(layer)).c_str());
  if (!binding.ids_dispatch_const)
    return -1;
  {
    auto *ids_data = static_cast<int32_t *>(binding.ids_dispatch_const->data);
    for (int s = 0; s < g.S; ++s)
      for (int k = 0; k < c.topk; ++k)
        ids_data[s * c.topk + k] = k;
  }

  auto node_ctx = std::make_unique<Qwen4ExpGpuStageContext>();
  node_ctx->layer_index = layer;
  node_ctx->n_experts = c.n_experts;
  node_ctx->topk = c.topk;
  node_ctx->gate_plane = arena->base + arena->gate_offset;
  node_ctx->up_plane = arena->base + arena->up_offset;
  node_ctx->down_plane = arena->base + arena->down_offset;
  node_ctx->gate_stride = arena->gate_stride;
  node_ctx->up_stride = arena->up_stride;
  node_ctx->down_stride = arena->down_stride;
  node_ctx->gate_bytes = arena->gate_bytes;
  node_ctx->up_bytes = arena->up_bytes;
  node_ctx->down_bytes = arena->down_bytes;
  node_ctx->ids_bytes = static_cast<size_t>(c.topk) * sizeof(int32_t);
  node_ctx->host_ids = static_cast<int32_t *>(
      alloc_registered_host(g, node_ctx->ids_bytes));
  // Per-expert slot size within the combined buffer stays gate_bytes/
  // up_bytes/down_bytes (topk slots each, same as before) -- only the
  // BASE offset of each projection's run of slots changed, from three
  // independent allocations to up_offset/down_offset within one span.
  node_ctx->combined_up_offset = up_offset;
  node_ctx->combined_down_offset = down_offset;
  node_ctx->combined_bytes = combined_bytes;
  node_ctx->host_combined_bounce = static_cast<uint8_t *>(
      alloc_registered_host(g, node_ctx->combined_bytes));
  if (!node_ctx->host_ids || !node_ctx->host_combined_bounce)
    return -1;
  node_ctx->device_combined_dst = binding.gate_dst->data;

  cudaSetDevice(g.device);
  if (cudaEventCreate(&node_ctx->d2h_start) != cudaSuccess ||
      cudaEventCreate(&node_ctx->d2h_end) != cudaSuccess ||
      cudaEventCreate(&node_ctx->h2d_start) != cudaSuccess ||
      cudaEventCreate(&node_ctx->h2d_end) != cudaSuccess)
    return -1;
  // Warm the pinned buffers before capture -- same discipline
  // build_qwen4exp_host_node follows, so capture never observes
  // first-touch page faults.
  std::fill_n(node_ctx->host_ids, c.topk, 0);
  std::memset(node_ctx->host_combined_bounce, 0, node_ctx->combined_bytes);

  // A tiny dummy leaf (same type/shape as gate_dst) satisfies ggml_cpy's
  // own shape/type validation for the marker's formal "source" -- the real
  // work happens entirely inside the enqueue hijack
  // (qwen4exp_cuda_gpu_stage_node_enqueue), never via ordinary CPY
  // execution. `ids` (real routing, ggml_cont'd) is attached as an EXTRA
  // dependency source purely for D2H/ordering purposes, matching the
  // existing host-node marker's own src[2]/src[3] convention.
  ggml_tensor *dummy_src = ggml_dup_tensor(ctx, binding.gate_dst);
  if (!dummy_src)
    return -1;
  ggml_tensor *route_ids = ggml_cont(ctx, ids);
  if (!route_ids)
    return -1;
  ggml_tensor *marker = ggml_cpy(ctx, dummy_src, binding.gate_dst);
  if (!marker)
    return -1;
  marker->extra = node_ctx.get();
  marker->src[2] = route_ids;
  ggml_set_name(marker, (std::string("qwen4exp_gpu_stage_marker_l") +
                        std::to_string(layer))
                           .c_str());
  if (g.sched)
    ggml_backend_sched_set_tensor_backend(g.sched, marker, g.cuda);

  // Force gate/up/down's own MUL_MAT_ID consumers to depend on the marker,
  // so ggml's topological sort schedules the D2H/callback/H2D sequence
  // strictly before anything reads gate_dst/up_dst/down_dst's contents --
  // dst/up/down_dst are plain bump-allocated leaves with no other src[]
  // edge to the marker, so this dependency must be explicit (ggml only
  // tracks producer/consumer ordering through node src[] chains, never
  // through incidental construction order or shared backing memory).
  binding.gpu_stage_marker_dep = marker;

  binding.layer = layer;
  g.gpu_stage_contexts.push_back(std::move(node_ctx));
  g.gpu_stage_bindings.push_back(binding);
  LOG_INFO("[QWEN4EXP-GPU-STAGE] captured GPU staging marker for layer=%d "
           "(D=%d topk=%d)\n",
           layer, g.D, c.topk);
  return static_cast<int>(g.gpu_stage_bindings.size()) - 1;
}

// `safe_dummy_fill`: a literal -1 ("skip this route") id is only honored on
// stock ggml when the ZeroMoE negative-skip patch is applied
// (patches/ggml-mul-mat-id-negative-skip.patch, CPU op + CUDA MMVQ decode
// kernels). Unpatched, ggml-cuda's mul_mat_vec_q reads `ids[channel_dst]` as
// an unsigned offset (illegal memory access, reproduced 2026-09-29) and the
// CPU op's `assert(i02 >= 0 ...)` is compiled out by NDEBUG. Even patched,
// prefill's mmq/mmf/sorted paths are not covered. When `safe_dummy_fill` is
// true, both remap tables use a valid dummy index (0) instead of -1 and the
// mask zeroes the contribution, at the price of every branch computing all
// topk routes (~2x expert compute). Default false is used by
// build_moe_partial_gpu's Phase 1/2 caller, which ignores the masks.
ExpertSplitTables build_expert_split_tables(
    FullGraph &g, ggml_context *ctx, int n_experts,
    const std::vector<int> &gpu_ids, moe_partial::SentinelPolicy policy,
    bool single_token_decode, const std::vector<int> &gpu1_ids)  {
  ExpertSplitTables r;
  if (n_experts <= 0)
    return r;
  // The inactive-route id, the 0/1 masks and the table layout come from
  // moe_partial::ExpertBranchMap
  // (include/moe_partial_route.hpp), the same code every graph uses: -1 only
  // when the linked ggml advertises the negative-id skip, else the dummy id
  // + mask, so a build against a stock ggml degrades safely instead of faulting.
  const size_t n = static_cast<size_t>(n_experts);
  std::vector<int32_t> gpu_index(n, -1), cpu_index(n, -1), gpu1_index(n, -1);
  for (int e = 0; e < n_experts; ++e)
    cpu_index[static_cast<size_t>(e)] = e;
  // Second GPU: its experts are neither GPU 0's nor the CPU's.
  for (size_t k = 0; k < gpu1_ids.size(); ++k) {
    const int e = gpu1_ids[k];
    if (e < 0 || e >= n_experts)
      continue;
    gpu1_index[static_cast<size_t>(e)] = static_cast<int32_t>(k);
    cpu_index[static_cast<size_t>(e)] = -1;
  }
  for (size_t k = 0; k < gpu_ids.size(); ++k) {
    const int e = gpu_ids[k];
    if (e < 0 || e >= n_experts)
      continue;
    gpu_index[static_cast<size_t>(e)] = static_cast<int32_t>(k);
    cpu_index[static_cast<size_t>(e)] = -1;
  }
  const moe_partial::ExpertBranchMap gpu_map =
      moe_partial::ExpertBranchMap::build(gpu_index, 1, single_token_decode, {},
                                          policy);
  const moe_partial::ExpertBranchMap cpu_map =
      moe_partial::ExpertBranchMap::build(cpu_index, 1, single_token_decode, {},
                                          policy);
  const std::vector<int32_t> &remap_gpu = gpu_map.route_ids();
  std::unique_ptr<moe_partial::ExpertBranchMap> gpu1_map;
  if (!gpu1_ids.empty())
    gpu1_map = std::make_unique<moe_partial::ExpertBranchMap>(
        moe_partial::ExpertBranchMap::build(gpu1_index, 1, single_token_decode, {}, policy));
  const std::vector<int32_t> &remap_cpu = cpu_map.route_ids();
  const std::vector<float> &mgpu = gpu_map.route_mask();
  const std::vector<float> &mcpu = cpu_map.route_mask();
  const std::vector<int64_t> shape = {1, n_experts, 1};
  r.remap_gpu = host_input(g, ctx, GGML_TYPE_I32, shape,
                           remap_gpu.size() * sizeof(int32_t),
                           "split_remap_gpu");
  r.remap_cpu = host_input(g, ctx, GGML_TYPE_I32, shape,
                           remap_cpu.size() * sizeof(int32_t),
                           "split_remap_cpu");
  r.mask_gpu = host_input(g, ctx, GGML_TYPE_F32, shape,
                          mgpu.size() * sizeof(float), "split_mask_gpu");
  r.mask_cpu = host_input(g, ctx, GGML_TYPE_F32, shape,
                          mcpu.size() * sizeof(float), "split_mask_cpu");
  if (!r.remap_gpu || !r.remap_cpu || !r.mask_gpu || !r.mask_cpu)
    return {};
  if (gpu1_map) {
    const std::vector<int32_t> &remap_gpu1 = gpu1_map->route_ids();
    const std::vector<float> &mgpu1 = gpu1_map->route_mask();
    r.remap_gpu1 = host_input(g, ctx, GGML_TYPE_I32, shape, remap_gpu1.size() * sizeof(int32_t), "split_remap_gpu1");
    r.mask_gpu1 = host_input(g, ctx, GGML_TYPE_F32, shape, mgpu1.size() * sizeof(float), "split_mask_gpu1");
    if (!r.remap_gpu1 || !r.mask_gpu1)
      return {};
    std::memcpy(r.remap_gpu1->data, remap_gpu1.data(), remap_gpu1.size() * sizeof(int32_t));
    std::memcpy(r.mask_gpu1->data, mgpu1.data(), mgpu1.size() * sizeof(float));
  }
  // host_input() binds these to already-allocated host memory (->data is
  // live immediately, same idiom this file already uses for g.positions);
  // written once here since a split layer's expert->device assignment
  // never changes for this graph's lifetime.
  std::memcpy(r.remap_gpu->data, remap_gpu.data(),
              remap_gpu.size() * sizeof(int32_t));
  std::memcpy(r.remap_cpu->data, remap_cpu.data(),
              remap_cpu.size() * sizeof(int32_t));
  std::memcpy(r.mask_gpu->data, mgpu.data(), mgpu.size() * sizeof(float));
  std::memcpy(r.mask_cpu->data, mcpu.data(), mcpu.size() * sizeof(float));
  return r;
}

// Early-ready remains single-token only because the multi-token verify
// experiment diverged from plain decoding. For supported Q2_0 cold routes,
// the fused CPU node is bit-identical to the node chain and measured 5-23%
// faster, so use it whenever its type/shape predicate accepts the layer.

ggml_tensor *build_moe(FullGraph &g, ggml_context *ctx, ggml_tensor *cur,
                       int layer, ggml_tensor *router,
                       ggml_tensor *selection_bias, ggml_tensor *gate_exps,
                       ggml_tensor *up_exps, ggml_tensor *down_exps,
                       ggml_tensor *gate_exps_gpu,
                       ggml_tensor *up_exps_gpu,
                       ggml_tensor *down_exps_gpu,
                       const std::vector<int> *split_gpu_ids,
                       ggml_tensor *gate_up_exps,
                       ggml_tensor **ids_out,
                       ggml_tensor **route_weights_out) {
  const auto &c = g.engine->model_file.architecture_config;
  const moe_routed::RouterSpec rspec =
      family_router_spec(g.engine->family_ops.family, c, g.S);
  ggml_tensor *probs = moe_routed::gate_probs(ctx, rspec, router, cur);
  ggml_tensor *ids = moe_routed::select_ids(ctx, rspec, probs, selection_bias);
  if (!ids)
    return nullptr;
  if (g.decode_mode && g.stage_enabled &&
      layer == g.stage_layer) {
    if (!g.stage_route_ids) {
      g.stage_route_ids = host_input(
          g, ctx, GGML_TYPE_I32, {c.topk, g.S},
          static_cast<size_t>(c.topk) * g.S * sizeof(int32_t),
          "qwen_layer13_stage_route_ids");
      if (g.stage_route_ids) {
        auto *forced = static_cast<int32_t *>(g.stage_route_ids->data);
        for (int s = 0; s < g.S; ++s) {
          for (int k = 0; k < c.topk; ++k) {
            const int index = s * c.topk + k;
            forced[index] = g.stage_experts.empty()
                                ? g.stage_expert
                                : g.stage_experts[k % g.stage_experts.size()];
          }
        }
      }
    }
    if (g.stage_route_ids) {
      ids = g.stage_route_ids;
      if (!g.stage_route_logged) {
        std::ostringstream experts;
        for (size_t i = 0; i < g.stage_experts.size(); ++i)
          experts << (i == 0 ? "" : ",") << g.stage_experts[i];
        LOG_INFO("[OPTION-B-STAGE] forcing Layer %d route IDs to cold "
                 "experts [%s] for the %zu-slot proof\n",
                 g.stage_layer, experts.str().c_str(),
                 g.stage_experts.size());
        g.stage_route_logged = true;
      }
    }
  }
  if (ids_out) {
    // ggml_argsort_top_k is argsort (full n_experts-wide) + a VIEW that
    // only shrinks ne[0] to topk -- the view's row stride (nb[1]) stays
    // at the ORIGINAL n_experts-wide stride, not topk. A single flat
    // ggml_backend_tensor_get over S>1 rows therefore does not read S
    // independent per-token top-k slices; it reads a contiguous run of
    // (topk*S) values out of THIS VIEW's ne[0]=topk logical columns
    // reinterpreted at the wrong stride, which for S*topk <= n_experts
    // (true for every case this repo exercises, e.g. topk=10, S<=51)
    // silently degenerates into reading token 0's OWN top-(topk*S)
    // ranking sliced into S fake "per-token" chunks -- found via real
    // hardware testing, 2026-09-18 (every reported PREFILL coverage/
    // routing-divergence number computed before this fix is invalid;
    // see [[qwen4exp-legacy-vs-fullgraph-routing-divergence]]. DECODE (S==1) was
    // never affected -- there is only one row, so the flat read already
    // lands on real data with no other row to conflate it with.
    // ggml_cont() forces a real, densely-strided [topk, S] copy so any
    // host-side usage/diagnostic readback through *ids_out is safe.
    *ids_out = ggml_cont(ctx, ids);
  }
  ggml_tensor *weights = moe_routed::route_weights(ctx, rspec, probs, ids);
  if (!weights)
    return nullptr;
  if (route_weights_out)
    *route_weights_out = weights;
  const bool probe_dump =
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP") &&
      qwen_probe_dump_enabled_for_layer(layer);
  const bool routes_dump =
      zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_ROUTES_DIR");
  if (!g.decode_mode && g.S > 1 && (probe_dump || routes_dump)) {
    ggml_tensor *probe_ids = ggml_cont(ctx, ids);
    ggml_tensor *probe_weights = ggml_cont(ctx, weights);
    if (probe_ids && probe_weights) {
      ggml_set_name(probe_ids,
                    ("qwen4exp_route_ids_" + std::to_string(layer)).c_str());
      ggml_set_name(probe_weights,
                    ("qwen4exp_route_weights_" + std::to_string(layer))
                        .c_str());
      ggml_set_output(probe_ids);
      ggml_set_output(probe_weights);
      ggml_build_forward_expand(g.graph, probe_ids);
      ggml_build_forward_expand(g.graph, probe_weights);
      g.route_probe_taps.emplace_back(layer, probe_ids, probe_weights);
    }
  }
  ggml_build_forward_expand(g.graph, weights);

  // Generalized GPU staging for host-resident decode layers (see
  // engine.qwen4exp_gpu_stage_enabled/_layers, build_gpu_stage_node).
  // Highest precedence among host-resident dispatch strategies: takes over
  // before the CPU-offload host-node marker and the static split_gpu_ids
  // branch get a chance, since staging fully replaces what either would do
  // for this layer's compute. `weights` above was already computed from
  // the real, unmodified `ids` -- staging must NOT reassign `ids` itself
  // (see build_gpu_stage_node's own comment on why that would desync the
  // real combine weights from real routing).
  if (g.decode_mode && g.S == 1 && g.engine &&
      g.engine->family_ops.family == ModelFamily::Qwen4Exp &&
      g.engine->qwen4exp_gpu_stage_layer_enabled(layer)) {
    const int stage_idx = build_gpu_stage_node(g, ctx, ids, layer);
    if (stage_idx >= 0) {
      const FullGraph::GpuStageBinding &sb = g.gpu_stage_bindings[
          static_cast<size_t>(stage_idx)];
      ggml_tensor *input3_stage = ggml_reshape_3d(ctx, cur, g.D, 1, g.S);
      ggml_tensor *up_s = ggml_mul_mat_id(ctx, sb.up_dst, input3_stage,
                                          sb.ids_dispatch_const);
      ggml_tensor *gate_s = ggml_mul_mat_id(ctx, sb.gate_dst, input3_stage,
                                            sb.ids_dispatch_const);
      if (up_s && gate_s && sb.gpu_stage_marker_dep) {
        // Force ordering: the marker's D2H/callback/H2D sequence must
        // complete before either matmul reads gate_dst/up_dst -- see
        // GpuStageBinding::gpu_stage_marker_dep's own comment.
        up_s->src[3] = sb.gpu_stage_marker_dep;
        gate_s->src[3] = sb.gpu_stage_marker_dep;
      }
      ggml_tensor *act_s = (up_s && gate_s)
                              ? ggml_swiglu_split(ctx, gate_s, up_s)
                              : nullptr;
      ggml_tensor *down_s =
          act_s ? ggml_mul_mat_id(ctx, sb.down_dst, act_s,
                                  sb.ids_dispatch_const)
                : nullptr;
      if (down_s && sb.gpu_stage_marker_dep)
        down_s->src[3] = sb.gpu_stage_marker_dep;
      if (down_s) {
        // Same weighted-sum-over-topk reduction as the shared tail below
        // (out = view+add loop over `experts`) -- duplicated here rather
        // than falling through to it, matching build_qwen4exp_host_node's
        // own self-contained-early-return convention for a dispatch
        // strategy that fully replaces the ordinary mul_mat_id chain.
        ggml_tensor *weighted_s = ggml_mul(ctx, down_s, weights);
        ggml_tensor *out_s =
            moe_routed::sum_topk(ctx, weighted_s, g.D, g.S, c.topk);
        (void)layer;
        return out_s;
      }
    }
    LOG_WARN("[QWEN4EXP-GPU-STAGE] layer=%d falling through to the next "
             "dispatch strategy (CPU-offload if enabled, else plain CPU)\n",
             layer);
  }

  // The host callback is a single-token strided CPU contract.  Prefill must
  // keep the ordinary batched CPU/GGML MoE path so it can seed recurrent/KV
  // state; entering this branch for S>1 returns a null marker and leaves the
  // graph builder with no valid routed result.
  // A static per-expert split has a GPU branch and a CPU branch constructed
  // below.  Do not let the whole-layer host marker intercept it: doing so
  // silently discards the GPU hot set and runs every routed expert in the
  // callback, which is both slower and contrary to Option B's contract.
  const bool split_planned_for_layer =
      split_gpu_ids && !split_gpu_ids->empty() && gate_exps_gpu &&
      up_exps_gpu && down_exps_gpu;
  if (g.decode_mode &&
      g.engine->family_ops.family == ModelFamily::Qwen4Exp &&
      env_qwen4exp_host_node_enabled() &&
      g.engine->qwen4exp_cpu_offload_layer_enabled(layer) &&
      !split_planned_for_layer) {
    // The marker returns the already weighted/reduced routed result, so it
    // intentionally bypasses the ordinary three MUL_MAT_ID + SwiGLU chain.
    // A failure is fatal to this opt-in graph build; falling through to the
    // scheduler CPU path here would make a supposedly unified capture
    // silently contain the old scpu work again.
    ggml_tensor *host_node =
        build_qwen4exp_host_node(g, ctx, cur, ids, weights, layer);
    if (!host_node)
      return nullptr;
    return host_node;
  }
  if (g.decode_mode &&
      g.engine->family_ops.family == ModelFamily::Qwen4Exp &&
      env_qwen4exp_host_node_enabled() &&
      g.engine->qwen4exp_cpu_offload_layer_enabled(layer) &&
      split_planned_for_layer && qwen4exp_host_node_timing_enabled()) {
    LOG_DEBUG("[QWEN4EXP-HOST-NODE] layer=%d bypassed whole-layer marker "
             "because a static GPU hot/cold split is planned\n",
             layer);
  }

  ggml_tensor *input3 = ggml_reshape_3d(ctx, cur, g.D, 1, g.S);
  ggml_tensor *experts = nullptr;

  // Genuine per-expert split path: route IDs are remapped independently for
  // each backend, over the FULL topk width. See the S==1 note below for how
  // foreign routes are neutralized; the mask_gpu/mask_cpu multiply zeroes
  // their contribution either way. Every other layer/config takes the
  // unchanged single-mul_mat_id path below.
  if (split_gpu_ids && !split_gpu_ids->empty() && gate_exps_gpu &&
      up_exps_gpu && down_exps_gpu) {
    // A route a branch does not own costs nothing when it carries a negative
    // expert id: ggml then writes zeros and reads no weights. Decode (S==1)
    // gets that from patches/ggml-mul-mat-id-negative-skip.patch (CPU op +
    // CUDA MMVQ kernels); a batched prefill gets it from patch 0006's MMQ
    // path, which is only correct for expert types that actually take MMQ.
    // Without either capability the tables must use a valid dummy id plus the
    // 0/1 mask, which makes every branch compute all top-k routes -- the
    // reason enabling the hotset for prefill used to be a net loss.
    const bool prefill_batch = g.S > 1 && !g.decode_mode;
    // A split layer may mix projection quantizations. Use negative batched
    // skips only for each projection whose kernel advertises support; a
    // repeated dummy ID is unsafe for MMQ's per-expert row compaction when
    // another projection requires a valid dummy route.
    const auto takes_batched_mmq = [&](ggml_tensor *weights) {
      return weights &&
             zeromoe::quant::takes_mmq(static_cast<uint32_t>(weights->type));
    };
    const bool can_skip_batched =
        prefill_batch && g.engine && mmid_negative_skip_batched_available();
    const auto policy_for_projection = [&](ggml_tensor *weights) {
      return can_skip_batched && takes_batched_mmq(weights)
                 ? moe_partial::SentinelPolicy::AutoBatched
                 : moe_partial::SentinelPolicy::Auto;
    };
    const moe_partial::SentinelPolicy gate_split_policy =
        policy_for_projection(gate_exps);
    const moe_partial::SentinelPolicy up_split_policy =
        policy_for_projection(up_exps);
    const moe_partial::SentinelPolicy down_split_policy =
        policy_for_projection(down_exps);
    const auto gpu1_w = g.split_gpu1_weights.find(layer);
    const bool have_remote = g.remote_gpu1 && g.decode_mode && !prefill_batch && g.S == 1 &&
                             g.split_gpu1_expert_ids.count(layer);
    const bool have_gpu1 = have_remote ||
                           (g.gpu1 && g.decode_mode && !prefill_batch && gpu1_w != g.split_gpu1_weights.end() &&
                            gpu1_w->second.gate && gpu1_w->second.up && gpu1_w->second.down &&
                            g.split_gpu1_expert_ids.count(layer));
    static const std::vector<int> no_gpu1_ids;
    ExpertSplitTables tab = build_expert_split_tables(
        g, ctx, c.n_experts, *split_gpu_ids, gate_split_policy,
        /*single_token_decode=*/!prefill_batch, have_gpu1 ? g.split_gpu1_expert_ids.at(layer) : no_gpu1_ids);
    ExpertSplitTables tab_up;
    const bool separate_up_routes = up_split_policy != gate_split_policy;
    if (separate_up_routes) {
      tab_up = build_expert_split_tables(
          g, ctx, c.n_experts, *split_gpu_ids, up_split_policy,
          /*single_token_decode=*/!prefill_batch,
          have_gpu1 ? g.split_gpu1_expert_ids.at(layer) : no_gpu1_ids);
    }
    const ExpertSplitTables &up_tab = separate_up_routes ? tab_up : tab;
    ExpertSplitTables tab_down;
    const bool separate_down_routes = down_split_policy != gate_split_policy;
    if (separate_down_routes) {
      tab_down = build_expert_split_tables(
          g, ctx, c.n_experts, *split_gpu_ids, down_split_policy,
          /*single_token_decode=*/!prefill_batch,
          have_gpu1 ? g.split_gpu1_expert_ids.at(layer) : no_gpu1_ids);
    }
    const ExpertSplitTables &down_tab = separate_down_routes ? tab_down : tab;
    if (tab.remap_gpu && tab.remap_cpu && tab.mask_gpu && tab.mask_cpu &&
        up_tab.remap_gpu && up_tab.remap_cpu && down_tab.remap_gpu &&
        down_tab.remap_cpu) {
      if (g.decode_mode) {
        auto &pl = g.promo_layers[layer];
        pl.remap_gpu = tab.remap_gpu; pl.remap_cpu = tab.remap_cpu;
        pl.mask_gpu = tab.mask_gpu;   pl.mask_cpu = tab.mask_cpu;
      }
      const bool early_all_split = zeromoe::graphsettings::active_settings().tun.early_ready_all_split.value != 0;
      // The lane is n_tok-aware end to end (prepare() sizes the private CPU
      // graph, the route tables and the cold output for n_tok), so the MTP
      // verify window uses it too instead of running the cold branch as a
      // serialised in-graph CPU node. Numerics are unchanged: same operator,
      // same routes; only the overlap does.
      const bool early_requested =
          early_all_split &&
          g.decode_mode && g.S >= 1 && g.S <= 8 &&
          // Layer timing (DEBUG verbosity) instruments every node and cannot
          // coexist with the lane's private CPU graph; drop the lane so a
          // timing run can attribute ops.
          !g.layer_timing_enabled;
      std::unique_ptr<EarlyReadyLane> early;
      ExpertSplitTables route_tab = tab;
      if (early_requested) {
        GGML_ASSERT(ggml_backend_sched_early_cpu_supported &&
                    ggml_backend_sched_early_cpu_supported() == 1);
        GGML_ASSERT(!g.layer_timing_enabled && g.early_ready.count(layer) == 0);
        early = std::make_unique<EarlyReadyLane>();
        early->trace_layer = layer;
        // Only with the async lane opt-in: without it the graph must stay
        // bit-identical to the pre-handshake path (no extra node).
        if (std::getenv("ZEROMOE_ASYNC_LANE")) {
          if (cudaMalloc(&early->lane_flag_dev, sizeof(int)) == cudaSuccess) {
            cudaMemset(early->lane_flag_dev, 0, sizeof(int));
          } else {
            cudaGetLastError();
            early->lane_flag_dev = nullptr;
          }
          if (cudaMalloc(&early->lane_dbg_dev, 3 * sizeof(unsigned int)) != cudaSuccess) {
            cudaGetLastError();
            early->lane_dbg_dev = nullptr;
          }
        }
        EarlyReadyLane::CpuColdGraphBuilder cold_builder =
            [layer, cpu_threads = g.cpu_threads, topk = c.topk,
             tokens = g.S, allow_fused = g.stage_route_ids == nullptr](
                ggml_context *private_ctx, ggml_tensor *private_input,
                ggml_tensor *private_ids, ggml_tensor *private_weights,
                ggml_tensor *private_remap, ggml_tensor *private_mask,
                const moe_routed::ExpertWeights &private_experts,
                std::shared_ptr<void> &owner) -> ggml_tensor * {
          if (!allow_fused || private_experts.gate_up ||
              !private_experts.gate ||
              !private_experts.up || !private_experts.down ||
              !qwen4exp_cold::supported(private_experts.gate,
                                         private_experts.up,
                                         private_experts.down, topk, tokens))
            return nullptr;
          std::shared_ptr<qwen4exp_cold::Context> fused_owner;
          ggml_tensor *fused = qwen4exp_cold::build(
              private_ctx, fused_owner, private_input, private_ids,
              private_weights, private_remap, private_mask,
              private_experts.gate, private_experts.up, private_experts.down,
              cpu_threads, layer);
          if (fused)
            owner = std::move(fused_owner);
          return fused;
        };
        GGML_ASSERT(early->prepare(g.cpu, g.device, g.D, c.topk,
                    gate_exps, up_exps, down_exps, tab.remap_cpu,
                    tab.mask_cpu, g.S, std::move(cold_builder)));
        const int assist_slots = g.engine->qwen4exp_cold_gpu_assist_slots;
        if (assist_slots > 0 && g.engine) {
          auto ring = qwen_cold_assist_ring(*g.engine, g.device, assist_slots);
          if (ring) {
            moe_routed::ExpertWeights cold_assist;
            cold_assist.gate = gate_exps;
            cold_assist.up = up_exps;
            cold_assist.down = down_exps;
            if (early->prepare_gpu_assist(cold_assist, ring, 0)) {
              early->expert_planes = [gate_exps, up_exps, down_exps](
                                         int expert,
                                         const void *planes[3]) {
                if (expert < 0)
                  return false;
                planes[0] = static_cast<const char *>(gate_exps->data) +
                            static_cast<size_t>(expert) * gate_exps->nb[2];
                planes[1] = static_cast<const char *>(up_exps->data) +
                            static_cast<size_t>(expert) * up_exps->nb[2];
                planes[2] = static_cast<const char *>(down_exps->data) +
                            static_cast<size_t>(expert) * down_exps->nb[2];
                return true;
              };
              LOG_INFO("[QWEN4EXP-COLD-ASSIST] layer=%d slots=%d\n", layer,
                       assist_slots);
            } else {
              LOG_WARN("[QWEN4EXP-COLD-ASSIST] layer=%d private graph declined; "
                       "using the CPU lane only\n", layer);
            }
          }
        }
        if (early->resident_tables) {
          GGML_ASSERT(early->prepare_gpu_tables(g.cuda, ctx,
                      tab.remap_gpu, tab.remap_cpu, tab.mask_gpu, tab.mask_cpu));
          route_tab = {early->gpu_tables[0], early->gpu_tables[1],
                       early->gpu_tables[2], early->gpu_tables[3]};
          for (auto *table : early->gpu_tables)
            ggml_backend_sched_set_tensor_backend(g.sched, table, g.cuda);
        }
        const std::string early_stage_setting = g.S == 1 ? zeromoe::graphsettings::active_settings().tun.early_ready_stage_layer.value : std::string();
        const char *stage = early_stage_setting.empty() ? nullptr : early_stage_setting.c_str();
        if (stage && g.split_gpu_expert_ids.count(layer - 1) &&
            (std::strcmp(stage, "all") == 0 || std::atoi(stage) == layer)) {
          if (!g.early_stage_shapes)
            g.early_stage_shapes = std::make_unique<Qwen4ExpStageShapeClassPool>();
          Qwen4ExpStageShapeClassPool::Key shape_key;
          shape_key.topk = c.topk;
          shape_key.shape = {gate_exps->ne[0], gate_exps->ne[1],
                             up_exps->ne[0], up_exps->ne[1],
                             down_exps->ne[0], down_exps->ne[1]};
          shape_key.type = {static_cast<uint32_t>(gate_exps->type),
                            static_cast<uint32_t>(up_exps->type),
                            static_cast<uint32_t>(down_exps->type)};
          auto *shape_service = g.early_stage_shapes->service_for(shape_key);
          auto pool = std::make_unique<Qwen4ExpStagePool>();
          GGML_ASSERT(layer > 0 && g.split_gpu_expert_ids.count(layer - 1));
          GGML_ASSERT(pool->prepare(g.cuda, ctx, g.device, c.topk,
                      gate_exps, up_exps, down_exps, early->cold_mask,
                      shape_service));
          early->stage_target = pool.get();
          GGML_ASSERT(early->prepare_stage_routes(g.cuda, ctx));
          for (auto *weight : pool->weights)
            ggml_backend_sched_set_tensor_backend(g.sched, weight, g.cuda);
          ggml_backend_sched_set_tensor_backend(g.sched, early->stage_gpu_ids, g.cuda);
          ggml_backend_sched_set_tensor_backend(g.sched, early->stage_gpu_slots, g.cuda);
          ggml_backend_sched_set_tensor_backend(g.sched, early->stage_gpu_mask, g.cuda);
          g.early_stage_pools.push_back(std::move(pool));
        }
      }
      // The split tables are [1, n_experts, 1]; ggml_get_rows wants one row
      // index per element, so a window (S > 1) looks up the flattened ids and
      // the results are reshaped back to the [topk, S] / weights layout.
      ggml_tensor *ids_flat =
          g.S == 1 ? ids
                   : ggml_reshape_1d(ctx, ggml_cont(ctx, ids),
                                     static_cast<int64_t>(c.topk) * g.S);
      const auto lookup_like_weights = [&](ggml_tensor *table) {
        ggml_tensor *r = ggml_get_rows(ctx, table, ids_flat);
        return g.S == 1 ? r
                        : ggml_reshape_4d(ctx, r, weights->ne[0], weights->ne[1],
                                          weights->ne[2], weights->ne[3]);
      };
      ggml_tensor *ids_gpu_raw = ggml_get_rows(ctx, route_tab.remap_gpu, ids_flat);
      ggml_tensor *ids_gpu = ggml_reshape_2d(ctx, ids_gpu_raw, c.topk, g.S);
      ggml_tensor *ids_gpu_up = ids_gpu;
      if (separate_up_routes) {
        ggml_tensor *ids_gpu_up_raw =
            ggml_get_rows(ctx, up_tab.remap_gpu, ids_flat);
        ids_gpu_up = ggml_reshape_2d(ctx, ids_gpu_up_raw, c.topk, g.S);
      }
      ggml_tensor *ids_gpu_down = ids_gpu;
      if (separate_down_routes) {
        ggml_tensor *ids_gpu_down_raw =
            ggml_get_rows(ctx, down_tab.remap_gpu, ids_flat);
        ids_gpu_down = ggml_reshape_2d(ctx, ids_gpu_down_raw, c.topk, g.S);
      }
      ggml_tensor *ids_cpu_raw = ggml_get_rows(ctx, route_tab.remap_cpu, ids_flat);
      ggml_tensor *ids_cpu = ggml_reshape_2d(ctx, ids_cpu_raw, c.topk, g.S);
      ggml_tensor *ids_cpu_up = ids_cpu;
      if (separate_up_routes) {
        ggml_tensor *ids_cpu_up_raw =
            ggml_get_rows(ctx, up_tab.remap_cpu, ids_flat);
        ids_cpu_up = ggml_reshape_2d(ctx, ids_cpu_up_raw, c.topk, g.S);
      }
      ggml_tensor *ids_cpu_down = ids_cpu;
      if (separate_down_routes) {
        ggml_tensor *ids_cpu_down_raw =
            ggml_get_rows(ctx, down_tab.remap_cpu, ids_flat);
        ids_cpu_down = ggml_reshape_2d(ctx, ids_cpu_down_raw, c.topk, g.S);
      }
      ggml_tensor *weights_gpu =
          ggml_mul(ctx, weights, lookup_like_weights(route_tab.mask_gpu));
      ggml_tensor *weights_cpu =
          ggml_mul(ctx, weights, lookup_like_weights(route_tab.mask_cpu));
      if (!ids_gpu || !ids_gpu_up || !ids_gpu_down || !ids_cpu ||
          !ids_cpu_up || !ids_cpu_down || !weights_gpu || !weights_cpu)
        return nullptr;

      ggml_tensor *cold_weighted = nullptr;
      if (early) {
        auto *dst = ggml_dup_tensor(ctx, cur);
        early->device_buffer = ggml_backend_alloc_buffer(g.cuda, ggml_nbytes(dst));
        GGML_ASSERT(early->device_buffer);
        GGML_ASSERT(ggml_backend_tensor_alloc(early->device_buffer, dst,
                    ggml_backend_buffer_get_base(early->device_buffer)) == GGML_STATUS_SUCCESS);
        auto *fork = ggml_cpy(ctx, cur, dst);
        fork->src[2] = ggml_cont(ctx, ids);
        fork->src[3] = ggml_cont(ctx, weights);
        fork->src[4] = g.positions;
        fork->extra = early.get();
        ggml_set_name(fork, ("qwen_early_ready_fork_l" + std::to_string(layer)).c_str());
        ggml_backend_sched_set_tensor_backend(g.sched, dst, g.cuda);
        ggml_backend_sched_set_tensor_backend(g.sched, fork, g.cuda);
        early->gpu_input = fork;
        input3 = ggml_reshape_3d(ctx, fork, g.D, 1, g.S);
        ggml_build_forward_expand(g.graph, fork);
        const bool predict = zeromoe::graphsettings::active_settings().tun.early_ready_predict.value != 0;
        const long predict_layer = zeromoe::graphsettings::active_settings().tun.early_ready_predict_layer.value;
        const bool predict_this_layer = predict_layer < 0 || predict_layer == layer + 1;
        const std::string early_stage_setting2 = g.S == 1 ? zeromoe::graphsettings::active_settings().tun.early_ready_stage_layer.value : std::string();
        const char *stage = early_stage_setting2.empty() ? nullptr : early_stage_setting2.c_str();
        const bool stage_next = stage &&
            (std::strcmp(stage, "all") == 0 || std::atoi(stage) == layer + 1);
        if (((predict && predict_this_layer) || stage_next) &&
            g.split_gpu_expert_ids.count(layer + 1)) {
          const std::string next = "blk." + std::to_string(layer + 1) + ".";
          auto *next_router = resident_tensor(g, ctx, next + "ffn_gate_inp.weight");
          auto *next_bias = resident_tensor(g, ctx, next + "exp_probs_b.bias");
          GGML_ASSERT(next_router && early->prepare_prediction(g.cuda, ctx,
                      next_router, next_bias, layer + 1));
          ggml_backend_sched_set_tensor_backend(g.sched, early->prediction, g.cuda);
          if (stage_next) {
            GGML_ASSERT(early->prepare_prediction_readback(g.cuda, ctx));
            ggml_backend_sched_set_tensor_backend(g.sched, early->prediction_marker, g.cuda);
            ggml_build_forward_expand(g.graph, early->prediction_marker);
          } else {
            ggml_build_forward_expand(g.graph, early->prediction);
          }
        }
        auto *cold_leaf = ggml_dup_tensor(ctx, early->output);
        cold_leaf->buffer = early->output->buffer;
        cold_leaf->data = early->output->data;
        cold_weighted = ggml_map_custom1_inplace(ctx, cold_leaf,
                         EarlyReadyLane::fallback, 1, early.get());
        cold_weighted->extra = early.get();
        ggml_set_name(cold_weighted, ("qwen_early_ready_cold_l" + std::to_string(layer)).c_str());
        ggml_backend_sched_set_tensor_backend(g.sched, cold_leaf, g.cpu);
        ggml_backend_sched_set_tensor_backend(g.sched, cold_weighted, g.cpu);
        if (early->async_output_copy) {
          early->cpu_marker = cold_weighted;
          GGML_ASSERT(early->prepare_gpu_output(g.cuda, ctx));
          ggml_set_name(early->gpu_output,
                        ("qwen_early_ready_output_l" + std::to_string(layer)).c_str());
          ggml_backend_sched_set_tensor_backend(g.sched, early->gpu_output, g.cuda);
          cold_weighted = early->gpu_output;
          if (early->lane_flag_dev && std::getenv("ZEROMOE_ASYNC_LANE")) {
            // Consumer-side handshake: spin until the lane's output copy has
            // landed (LaneFlag, zm_lane_flag.cu), then copy it into the tensor
            // the FFN reads. No host round trip on the layer chain.
            // Alias: the wait node's output view lands on the lane's output
            // buffer, so the handshake costs a semaphore, not a D2D copy.
            // (Same pattern as the lane's input leaf above.)
            auto *laned = ggml_dup_tensor(ctx, early->gpu_output);
            laned->buffer = early->gpu_output->buffer;
            laned->data = early->gpu_output->data;
            ggml_tensor *wait = ggml_cpy(ctx, early->gpu_output, laned);
            early->lane_wait_op.enqueue = zeromoe_zm_lane_wait_enqueue;
            early->lane_flag.flag = early->lane_flag_dev;
            early->lane_flag.epoch = zeromoe_zm_lane_epoch_dev
                ? static_cast<unsigned int *>(zeromoe_zm_lane_epoch_dev()) : nullptr;
            early->lane_flag.dbg = early->lane_dbg_dev;
            early->lane_wait_op.user = &early->lane_flag;
            wait->extra = &early->lane_wait_op;
            ggml_set_name(wait, ("qwen_lane_wait_l" + std::to_string(layer)).c_str());
            ggml_backend_sched_set_tensor_backend(g.sched, laned, g.cuda);
            ggml_backend_sched_set_tensor_backend(g.sched, wait, g.cuda);
            // Expanded by the block builder right after the lane's CPU marker
            // (expanding it here would place the spin before the lane).
            early->lane_wait_node = wait;
            cold_weighted = wait;
          }
        }
        g.early_ready.emplace(layer, std::move(early));
        LOG_INFO("[OPTION-B-EARLY-READY] layer=%d private CPU graph enabled\n", layer);
      }

      // Second GPU: its hot experts of this layer. Built (and expanded) BEFORE the GPU 0 branch so the scheduler issues the GPU 1
      // split first and the two cards compute at the same time; the partial sum crosses PCIe once and is added below
      // (GLM's hot1 branch has the same order for the same reason).
      ggml_tensor *hot1_weighted = nullptr;
      ggml_tensor *remote_ticket = nullptr;
      ggml_tensor *remote_x = nullptr;
      if (have_gpu1 && tab.remap_gpu1 && tab.mask_gpu1) {
        ggml_tensor *ids_gpu1_raw = ggml_get_rows(ctx, tab.remap_gpu1, ids_flat);
        ggml_tensor *ids_gpu1 = ggml_reshape_2d(ctx, ids_gpu1_raw, c.topk, g.S);
        ggml_tensor *weights_gpu1 = ggml_mul(ctx, weights, lookup_like_weights(tab.mask_gpu1));
        if (have_remote && qwen4exp_remote::overlap()) {
          remote_x = ggml_cont(ctx, input3);
          remote_ticket = qwen4exp_remote::build_send(ctx, remote_x, ggml_cont(ctx, ids), ggml_cont(ctx, weights), tab.mask_gpu1, layer);
          ggml_backend_sched_set_tensor_backend(g.sched, remote_x, g.cpu);
          ggml_backend_sched_set_tensor_backend(g.sched, remote_ticket, g.cpu);
          ggml_build_forward_expand(g.graph, remote_ticket);
        } else if (have_remote) {
          hot1_weighted = qwen4exp_remote::build(ctx, ggml_cont(ctx, input3), ggml_cont(ctx, ids), ggml_cont(ctx, weights), tab.mask_gpu1, layer);
          ggml_backend_sched_set_tensor_backend(g.sched, hot1_weighted, g.cpu);
          ggml_build_forward_expand(g.graph, hot1_weighted);
        } else {
        moe_routed::ExpertWeights hot1_w;
        hot1_w.gate = gpu1_w->second.gate;
        hot1_w.up = gpu1_w->second.up;
        hot1_w.down = gpu1_w->second.down;
        const moe_routed::FfnNodes hot1_ffn = moe_routed::expert_ffn(ctx, hot1_w, input3, ids_gpu1);
        for (ggml_tensor *n : {hot1_ffn.gate, hot1_ffn.up, hot1_ffn.down})
          if (n)
            ggml_backend_sched_set_tensor_backend(g.sched, n, g.gpu1);
        hot1_weighted = ggml_mul(ctx, hot1_ffn.down, weights_gpu1);
        ggml_build_forward_expand(g.graph, hot1_weighted);
        }
      }

      moe_routed::ExpertWeights hot_w;
      hot_w.gate = gate_exps_gpu;
      hot_w.up = up_exps_gpu;
      hot_w.down = down_exps_gpu;
      const moe_routed::FfnNodes hot_ffn =
          moe_routed::expert_ffn_with_projection_ids(
              ctx, hot_w, input3, ids_gpu, ids_gpu_up, ids_gpu_down);
      ggml_tensor *experts_gpu = hot_ffn.down;

      ggml_tensor *hot_weighted = ggml_mul(ctx, experts_gpu, weights_gpu);
      if (hot1_weighted)
        hot_weighted = ggml_add(ctx, hot1_weighted, hot_weighted);  // GPU 1 first: its split is issued first
      const auto stage = g.early_ready.find(layer);
      if (stage != g.early_ready.end() && stage->second->stage_target) {
        auto &early = *stage->second;
        auto &pool = *early.stage_target;
        moe_routed::ExpertWeights stage_w;
        stage_w.gate = pool.weights[0];
        stage_w.up = pool.weights[1];
        stage_w.down = pool.weights[2];
        const moe_routed::FfnNodes stage_ffn =
            moe_routed::expert_ffn(ctx, stage_w, input3, early.stage_gpu_ids);
        auto *staged_weighted = ggml_mul(ctx, stage_ffn.down, ggml_mul(ctx, weights, early.stage_gpu_mask));
        if (pool.verify_enabled)
          GGML_ASSERT(pool.prepare_verification(staged_weighted, g.early_stage_pools.front().get()));
        hot_weighted = ggml_add(ctx, hot_weighted, staged_weighted);
      }
      if (cold_weighted) {
        // Submit hot work before the independent private CPU marker.
        ggml_build_forward_expand(g.graph, hot_weighted);
      } else {
        // One fused CPU node for supported cold branches.
        // Resident-expert routes and the recorded masks are read from the same host tables as below.
        ggml_tensor *fused = nullptr;
        if (g.decode_mode && !g.stage_route_ids &&
            qwen4exp_cold::supported(gate_exps, up_exps, down_exps, c.topk, g.S)) {
          std::shared_ptr<qwen4exp_cold::Context> owner;
          fused = qwen4exp_cold::build(
              ctx, owner, input3, ggml_cont(ctx, ids),
              ggml_cont(ctx, weights), tab.remap_cpu, tab.mask_cpu, gate_exps, up_exps,
              down_exps, g.cpu_threads);
          if (fused) {
            g.cold_fused.push_back(std::move(owner));
            ggml_backend_sched_set_tensor_backend(g.sched, fused, g.cpu);
            cold_weighted = fused;
          }
        }
        if (!fused) {
          moe_routed::ExpertWeights cold_w;
          cold_w.gate = gate_exps;
          cold_w.up = up_exps;
          cold_w.down = down_exps;
          const moe_routed::FfnNodes cold_ffn =
              moe_routed::expert_ffn_with_projection_ids(
                  ctx, cold_w, input3, ids_cpu, ids_cpu_up, ids_cpu_down);
          ggml_tensor *experts_cpu = cold_ffn.down;
          cold_weighted = ggml_mul(ctx, experts_cpu, weights_cpu);
        }
      }
      experts = ggml_add(ctx, hot_weighted, cold_weighted);
      if (remote_ticket) {
        ggml_build_forward_expand(g.graph, experts);  // everything local first, then wait for the worker's reply
        ggml_tensor *rr = qwen4exp_remote::build_recv(ctx, remote_x, remote_ticket, layer, static_cast<int>(c.topk));
        ggml_backend_sched_set_tensor_backend(g.sched, rr, g.cpu);
        ggml_build_forward_expand(g.graph, rr);
        experts = ggml_add(ctx, experts, rr);
      }
      // Re-root the slot sum at a MUL so ggml-cuda's weighted-MoE reduction (MUL -> views -> adds, one kernel) can match:
      // its first node must be a MUL, and hot + cold ends in an ADD. Multiplying by exactly 1.0 changes no value.
      if (g.decode_mode && c.topk > 1 && weights->ne[0] == 1 && weights->type == GGML_TYPE_F32)
        experts = ggml_mul(ctx, experts, ggml_scale_bias(ctx, weights, 0.0f, 1.0f));
      if (!g.decode_mode && g.S > 1) {
        // Both branches read input3 = [D, 1, S] and per-token route ids, so
        // this layer's MoE output covers every token in the batch: the GPU
        // hot experts and the CPU cold experts are complementary (the masks
        // zero each side's foreign routes) and are summed here.
        ++g.prefill_split_layers;
        g.prefill_split_tokens = g.S;
      }
    }
  }

  if (!experts) {
    // llama.cpp's Qwen graph and the CPU runner use one routed matmul for the
    // adjacent gate+up planes (a zero-copy view over the shared DDR arena for
    // CPU layers); layers whose source arena cannot present adjacent,
    // type-matched planes fall back to separate gate and up matmuls.
    moe_routed::ExpertWeights ew;
    ew.gate_up = gate_up_exps;
    ew.gate = gate_exps;
    ew.up = up_exps;
    ew.down = down_exps;
    bool fuse_gate_up_pair = false;
#if defined(__GNUC__) && !defined(_WIN32)
    fuse_gate_up_pair =
        !g.decode_mode && g.S > 8 && g_qwen4exp_prefill_op_offload &&
        !ew.gate_up && ew.down && ew.gate && ew.up &&
        ew.gate->type == ew.up->type &&
        (ew.gate->type == GGML_TYPE_IQ3_XXS || ew.gate->type == GGML_TYPE_IQ2_S) &&
        ggml_is_contiguous(ew.gate) && ggml_is_contiguous(ew.up) &&
        ew.gate->ne[0] == ew.up->ne[0] && ew.gate->ne[1] == ew.up->ne[1] &&
        ew.gate->ne[2] == ew.up->ne[2] && ew.gate->ne[2] >= 4 &&
        ew.gate->ne[2] % 2 == 0 && ew.down->ne[0] == ew.gate->ne[1];
#endif
    const moe_routed::FfnNodes ffn =
        moe_routed::expert_ffn(ctx, ew, input3, ids, 0.0f, false,
                               fuse_gate_up_pair);
#ifdef __GNUC__
    if (fuse_gate_up_pair && ffn.gate_up) {
      // The packed node owns both views and must execute on CUDA.
      ggml_backend_sched_set_tensor_backend(g.sched, ffn.gate_up, g.cuda);
    }
#endif
    const char *probe_dump =
        zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_DUMP");
    const char *probe_layer_text =
        zeromoe::graphcfg::env("ZEROMOE_QWEN4EXP_PROBE_LAYER");
    const int probe_layer = probe_layer_text ? std::atoi(probe_layer_text) : 0;
    if (g.engine->family_ops.family == ModelFamily::Qwen &&
        layer == probe_layer && probe_dump) {
      auto probe_expert = [&](const char *label, ggml_tensor *value) {
        if (!value || !g.graph)
          return;
        const std::string name = "qwen35_expert_" + std::string(label) + "_" +
                                 std::to_string(layer);
        ggml_set_name(value, name.c_str());
        ggml_set_output(value);
        ggml_build_forward_expand(g.graph, value);
        g.gdn_probe_taps.emplace_back(layer, "expert_" + std::string(label),
                                      value);
      };
      // Select one layer so the diagnostic exposes projection arithmetic
      // without retaining every expert intermediate across the full graph.
      probe_expert("gate", ffn.gate);
      probe_expert("up", ffn.up);
      probe_expert("act", ffn.act);
      probe_expert("down", ffn.down);
    }
    ggml_tensor *up = ffn.up;
    ggml_tensor *gate = ffn.gate;
    ggml_tensor *gate_up = ffn.gate_up; // only set on the fused path
    ggml_tensor *act = ffn.act;
    ggml_tensor *down = ffn.down;
    experts = ggml_mul(ctx, down, weights);
    if (g.layer_timing_enabled) {
      // See FullGraph::layer_timing_layer_of's own comment -- these are
      // the actual CPU-dispatched op result tensors when this layer is
      // CPU-resident. On the fused path, `gate`/`up` are VIEWS of
      // `gate_up` (near-zero real compute, but the eval callback still
      // fires an ask=true/ask=false pair around them since they inherit
      // gate_up's CPU backend assignment) -- tag the real compute node
      // (`gate_up`) instead of double-counting the views, so the gap
      // count reflects genuine dispatch handoffs, not view bookkeeping.
      if (gate_up)
        g.layer_timing_layer_of[gate_up] = {layer, "moe_gate_up_fused"};
      else {
        if (up)
          g.layer_timing_layer_of[up] = {layer, "moe_up"};
        if (gate)
          g.layer_timing_layer_of[gate] = {layer, "moe_gate"};
      }
      g.layer_timing_layer_of[act] = {layer, "moe_swiglu"};
      g.layer_timing_layer_of[down] = {layer, "moe_down"};
    }
  }

  ggml_tensor *out = moe_routed::sum_topk(ctx, experts, g.D, g.S, c.topk);
  (void)layer;
  return out;
}

bool qwen_moe_layer_cpu_only(const FullGraph &g, int layer) {
  const auto split_it = g.split_gpu_expert_ids.find(layer);
  if (split_it != g.split_gpu_expert_ids.end() && !split_it->second.empty())
    return false;
  return !graph_expert_projection_resident(g, layer, "ffn_gate_exps.weight") &&
         !graph_expert_projection_resident(g, layer, "ffn_up_exps.weight") &&
         !graph_expert_projection_resident(g, layer, "ffn_down_exps.weight");
}

} // namespace qwen4exp_graph

#endif // ZEROMOE_USE_GGML_CUDA
