// Early-ready lane: fused export of the fork inputs to mapped host memory.

#include <cuda_runtime.h>

extern "C" {

// Early-ready lane fork: one kernel replaces the input snapshot (D2D) and the
// four readbacks (D2H memcpy nodes) inside the captured split. It writes the
// layer input to the device snapshot and to mapped pinned host memory, the
// routes/weights/position to mapped pinned host memory, and fences, so the
// event the host lane waits on fires as soon as this kernel ends. ready_dev /
// epoch_dev optionally store an epoch doorbell after the writes.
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

}  // extern "C"
