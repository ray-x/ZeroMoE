// Async cold-expert lane: device-side handshake (epoch protocol).
//
// The consumer split begins with a wait node that spins until the lane's flag
// holds the current window epoch. The lane writes that epoch with a
// stream-ordered write-value mem op on its own stream, after its output H2D.
// There is no reset node: an epoch strictly increases, so a stale value from
// the previous window can never satisfy the wait.
//
// Measured constraints (see docs/design/decode-async-cold-expert.md):
//  - the release must not be a kernel: a resident spin blocks kernel scheduling
//    (spin_test3/4 mode 0 hang), while cuStreamWriteValue32 works (mode 1);
//  - cuStreamWaitValue32 as the consumer wait hangs inside these captured
//    graphs, so the consumer is a bounded spin with a poison value.
#include "ggml.h"
#include <cuda_runtime.h>
#include <cuda.h>
#include <cstdlib>
#include <cstring>

extern "C" {

// The epoch every lane of the window must reach: one 4-byte device word, written
// once per window from the host (the window code has already synchronized).
void * zeromoe_zm_lane_epoch_dev() {
    static void * dev = nullptr;
    if (!dev) {
        void * p = nullptr;
        if (cudaMalloc(&p, sizeof(unsigned int)) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        cudaMemset(p, 0, sizeof(unsigned int));
        dev = p;
    }
    return dev;
}

// Wait for `*flag == *epoch`, then fence. On timeout write the poison value
// (0xFFFFFFFF, never a real epoch) and return, so a lost wakeup cannot wedge
// the device; the host reports it after the window.
__global__ void zm_lane_wait_epoch_kernel(volatile unsigned int * flag,
                                          volatile unsigned int * epoch,
                                          unsigned int * dbg,
                                          const long long limit) {
    const unsigned int want = *epoch;
    long long i = 0;
    for (; i < limit; ++i) {
        if (*flag == want) {
            __threadfence_system();
            break;
        }
    }
    if (i >= limit)
        *flag = 0xFFFFFFFFu;
    if (dbg) {
        dbg[0] = (unsigned int) i;   // spins
        dbg[1] = *flag;              // value seen at exit
        dbg[2] = want;               // epoch the node waited for
    }
}

// Release: stream-ordered write of the current epoch, after the output copy.
bool zeromoe_zm_lane_set(void * flag, void * stream, unsigned int epoch) {
    if (!flag || !stream)
        return false;
    return cuStreamWriteValue32((CUstream) stream, (CUdeviceptr) flag, epoch,
                                CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS;
}

// GPU -> host "input ready" doorbell: a stream-ordered write into pinned mapped
// memory, so the lane worker can spin on a plain host load instead of paying a
// CUDA event wake (~0.36 ms/layer measured). The value is constant, so it is
// capture-safe; the host clears the word once per window.
// Lane fork: one kernel replaces the input snapshot (D2D), the four
// readbacks (D2H memcpy nodes) and the doorbell. It writes the layer input to
// the device snapshot and to pinned host memory, the routes/weights/position to
// pinned host memory, fences, and (device handoff only) stores the window
// epoch in the doorbell.
__global__ void zm_lane_export_kernel(const float * x, float * x_dev, float * x_host, int n_x,
                                      const int * ids, int * ids_host,
                                      const float * w, float * w_host, int n_rows,
                                      const int * pos, int * pos_host,
                                      volatile unsigned int * ready, const unsigned int * epoch) {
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
    if (threadIdx.x == 0 && ready && epoch) {
        *ready = *epoch;
        __threadfence_system();
    }
}

bool zeromoe_zm_lane_export(const float * x, float * x_dev, float * x_host, int n_x,
                            const int * ids, int * ids_host, const float * w, float * w_host,
                            int n_rows, const int * pos, int * pos_host,
                            void * ready_dev, const void * epoch_dev, void * stream) {
    // ready_dev/epoch_dev are optional: the sync lane signals through its event instead.
    if (!x || !x_dev || !x_host || !ids || !ids_host || !w || !w_host || !stream ||
        (ready_dev == nullptr) != (epoch_dev == nullptr))
        return false;
    zm_lane_export_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        x, x_dev, x_host, n_x, ids, ids_host, w, w_host, n_rows, pos, pos_host,
        (volatile unsigned int *) ready_dev, (const unsigned int *) epoch_dev);
    return cudaGetLastError() == cudaSuccess;
}

bool zeromoe_zm_lane_notify(void * dev_flag, void * stream) {
    if (!dev_flag || !stream)
        return false;
    return cuStreamWriteValue32((CUstream) stream, (CUdeviceptr) dev_flag, 1u,
                                CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS;
}

// Device-op enqueue: runs inside the CUDA graph capture, so the wait becomes a
// graph node. `user` is a LaneFlag { flag, epoch }.
bool zeromoe_zm_lane_wait_enqueue(const struct ggml_tensor * node, void * stream, void * user) {
    struct LaneFlag { unsigned int * flag; unsigned int * epoch; unsigned int * dbg; };
    LaneFlag * lf = (LaneFlag *) user;
    cudaStream_t s = (cudaStream_t) stream;
    if (!lf || !lf->flag || !lf->epoch || !s || !node || !node->data)
        return false;
    const char * mode = std::getenv("ZEROMOE_LANE_WAIT");
    if (!mode || std::strcmp(mode, "copy") != 0) {
        zm_lane_wait_epoch_kernel<<<1, 32, 0, s>>>(lf->flag, lf->epoch, lf->dbg, 5000000LL);
    }
    if (node->src[0] && node->src[0]->data != node->data)
        return cudaMemcpyAsync(node->data, node->src[0]->data, ggml_nbytes(node),
                               cudaMemcpyDeviceToDevice, s) == cudaSuccess;
    return true;
}

}  // extern "C"
