// Early-ready lane: the kernels on both sides of a layer's CPU work.
//   export: hands the layer input and its routes to the CPU
//   join:   takes the CPU's rows back inside the same CUDA graph

#include <cuda_runtime.h>

namespace {

constexpr int kJoinBlocks = 8, kJoinThreads = 256;
constexpr int kMaxRows = 128;  // routed experts of all tokens of one run
constexpr unsigned long long kJoinTimeoutNs = 10ull * 1000000000ull;

__device__ __forceinline__ unsigned load_acquire(const unsigned * p) {
#if __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
    const unsigned v = *(const volatile unsigned *) p;
    __threadfence_system();
#endif
    return v;
}

__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

}  // namespace

extern "C" {

// Early-ready lane fork: one kernel replaces the input snapshot (D2D) and the
// four readbacks (D2H memcpy nodes) inside the captured split. It writes the
// layer input to the device snapshot and to mapped pinned host memory, the
// routes/weights/position to mapped pinned host memory, and fences, so the
// event the host lane waits on fires as soon as this kernel ends. With `ready`
// it also counts its launches in `turn` (device memory) and publishes the count
// after the writes; zm_lane_join_kernel waits for the same number.
__global__ void zm_lane_export_kernel(const float * x, float * x_dev, float * x_host, int n_x,
                                      const int * ids, int * ids_host,
                                      const float * w, float * w_host, int n_rows,
                                      const int * pos, int * pos_host,
                                      volatile unsigned int * ready, unsigned int * turn) {
    for (int j = threadIdx.x; j < n_x; j += blockDim.x) {
        const float v = x[j];
        x_dev[j] = v;
        x_host[j] = v;
    }
    for (int j = threadIdx.x; j < n_rows; j += blockDim.x) {
        ids_host[j] = ids[j];
        w_host[j] = w[j];
    }
    if (threadIdx.x == 0 && pos && pos_host) pos_host[0] = pos[0];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && ready && turn) {
        const unsigned int t = *turn + 1;
        *turn = t;
        *ready = t;
        __threadfence_system();
    }
}

bool zeromoe_zm_lane_export(const float * x, float * x_dev, float * x_host, int n_x,
                            const int * ids, int * ids_host, const float * w, float * w_host,
                            int n_rows, const int * pos, int * pos_host,
                            void * ready_dev, void * turn_dev, void * stream) {
    // ready_dev/turn_dev are optional: without them the lane is signalled through its event.
    if (!x || !x_dev || !x_host || !ids || !ids_host || !w || !w_host || !stream ||
        (ready_dev == nullptr) != (turn_dev == nullptr))
        return false;
    zm_lane_export_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        x, x_dev, x_host, n_x, ids, ids_host, w, w_host, n_rows, pos, pos_host,
        (volatile unsigned int *) ready_dev, (unsigned int *) turn_dev);
    return cudaGetLastError() == cudaSuccess;
}

// Writes the CPU branch of one layer to `out` [d, n_rows]: zeros for the rows whose expert is on the GPU, the CPU's
// rows (mapped host memory) for the others. Only a layer with at least one CPU row waits for the CPU. After the timeout
// it sets `failed` and returns, so that a lost hand-over cannot block the GPU.
__global__ void zm_lane_join_kernel(const int * ids, const float * cpu_mask, int n_rows, float4 * out,
                                    const float4 * host, int d4, const unsigned int * turn,
                                    const unsigned int * done, unsigned int * failed) {
    __shared__ int cold[kMaxRows], order[kMaxRows];
    __shared__ int n_cold, arrived;
    const int t = threadIdx.x;
    if (t < n_rows) cold[t] = cpu_mask[ids[t]] != 0.0f;
    __syncthreads();
    if (t < n_rows) {
        int rank = 0;
        for (int s = 0; s < t; ++s) rank += cold[s];
        if (cold[t]) order[rank] = t;
        if (t == n_rows - 1) n_cold = rank + cold[t];
    }
    __syncthreads();
    const int stride = gridDim.x * blockDim.x, first = blockIdx.x * blockDim.x + t;
    for (int i = first; i < n_rows * d4; i += stride)
        if (!cold[i / d4]) out[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (n_cold == 0) return;
    if (t == 0) {
        const unsigned int want = *turn;
        const unsigned long long t0 = now_ns();
        arrived = 1;
        while (load_acquire(done) != want)
            if (now_ns() - t0 > kJoinTimeoutNs) {
                *failed = 1;
                arrived = 0;
                break;
            }
    }
    __syncthreads();
    if (!arrived) return;
    for (int i = first; i < n_cold * d4; i += stride) {
        const int j = order[i / d4] * d4 + i % d4;
        out[j] = host[j];
    }
}

bool zeromoe_zm_lane_join(const int * ids, const float * cpu_mask, int n_rows, float * out, const float * host_dev, int d,
                          const void * turn_dev, const void * done_dev, void * failed_dev, void * stream) {
    if (!ids || !cpu_mask || !out || !host_dev || !turn_dev || !done_dev || !failed_dev || !stream || d % 4 != 0 ||
        n_rows < 1 || n_rows > kMaxRows)
        return false;
    zm_lane_join_kernel<<<kJoinBlocks, kJoinThreads, 0, (cudaStream_t) stream>>>(
        ids, cpu_mask, n_rows, (float4 *) out, (const float4 *) host_dev, d / 4, (const unsigned int *) turn_dev,
        (const unsigned int *) done_dev, (unsigned int *) failed_dev);
    return cudaGetLastError() == cudaSuccess;
}

}  // extern "C"
