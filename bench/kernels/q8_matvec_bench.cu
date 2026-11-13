// Standalone: ggml mul_mat (Q8_0 weights [K=320, rows=10240], F32 activations [K, T]) against a purpose-built kernel on the same bytes.
// Run under nsys to read kernel durations: ggml's are mul_mat_vec_q + quantize_q8_1, ours are my_quant + my_matvec.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "cuda %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

static const int K = 320, ROWS = 10240, NBLK = K / 32, ROWBYTES = NBLK * 34;

// Q8_1-style quantisation of T vectors: per 32 values {half d, half s, int8 q[32]} = 36 bytes.
__global__ void my_quant(const float *x, uint8_t *xq, int T) {
    int blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;  // global (t, b)
    int lane = threadIdx.x & 31;
    if (blk >= T * NBLK) return;
    float v = x[(size_t)blk * 32 + lane];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    float d = a / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = (int) roundf(v * id);
    int s = q;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    uint8_t *p = xq + (size_t) blk * 36;
    ((int8_t *) (p + 4))[lane] = (int8_t) q;
    if (lane == 0) { ((__half *) p)[0] = __float2half(d); ((__half *) p)[1] = __float2half(d * s); }
}

// One lane = (row, quarter of the 32-wide block); 8 rows per warp; sum the 4 quarters with two xor shuffles.
template <int T>
__global__ void my_matvec(const uint8_t *W, const uint8_t *xq, float *out) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int r = warp * 8 + lane / 4, q = lane & 3;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    if (r < ROWS) {
        const uint8_t *row = W + (size_t) r * ROWBYTES;
        for (int b = 0; b < NBLK; ++b) {
            const uint8_t *wb = row + b * 34;
            float dw = __half2float(*(const __half *) wb);
            const uint16_t *wq = (const uint16_t *) (wb + 2) + q * 4;
            int w0 = (int) wq[0] | ((int) wq[1] << 16), w1 = (int) wq[2] | ((int) wq[3] << 16);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const uint8_t *xb = xq + ((size_t) t * NBLK + b) * 36;
                float dx = __half2float(*(const __half *) xb);
                const int *xi = (const int *) (xb + 4) + q * 2;
                int s = __dp4a(w0, xi[0], 0);
                s = __dp4a(w1, xi[1], s);
                acc[t] += dw * dx * (float) s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (q == 0 && r < ROWS) out[(size_t) t * ROWS + r] = v;
    }
}

int main(int argc, char **argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 3;
    const int iters = 200;
    srand(1);
    std::vector<uint8_t> w((size_t) ROWS * ROWBYTES);
    for (int r = 0; r < ROWS; ++r)
        for (int b = 0; b < NBLK; ++b) {
            uint8_t *p = w.data() + (size_t) r * ROWBYTES + b * 34;
            __half h = __float2half(0.001f + (rand() % 100) * 1e-5f);
            memcpy(p, &h, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) ((rand() % 255) - 127);
        }
    std::vector<float> x((size_t) T * K);
    for (auto &v : x) v = ((rand() % 2001) - 1000) / 500.0f;

    // ---- ggml
    ggml_backend_t be = ggml_backend_cuda_init(0);
    ggml_init_params ip = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
    ggml_context *ctx = ggml_init(ip);
    ggml_tensor *W = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, K, ROWS);
    ggml_tensor *X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor *Y = ggml_mul_mat(ctx, W, X);
    ggml_cgraph *g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, Y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(W, w.data(), 0, w.size());
    ggml_backend_tensor_set(X, x.data(), 0, x.size() * 4);
    for (int i = 0; i < 20; ++i) ggml_backend_graph_compute(be, g);
    ggml_backend_synchronize(be);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(be, g);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms_g; CK(cudaEventElapsedTime(&ms_g, e0, e1));
    std::vector<float> yg((size_t) T * ROWS);
    ggml_backend_tensor_get(Y, yg.data(), 0, yg.size() * 4);

    // ---- ours
    uint8_t *dW, *dXq; float *dX, *dY;
    CK(cudaMalloc(&dW, w.size())); CK(cudaMemcpy(dW, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dX, x.size() * 4)); CK(cudaMemcpy(dX, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dXq, (size_t) T * NBLK * 36)); CK(cudaMalloc(&dY, (size_t) T * ROWS * 4));
    auto run = [&]() {
        my_quant<<<(T * NBLK + 7) / 8, 256>>>(dX, dXq, T);
        const int warps = (ROWS + 7) / 8, blocks = (warps + 3) / 4;
        if (T == 2) my_matvec<2><<<blocks, 128>>>(dW, dXq, dY);
        else if (T == 3) my_matvec<3><<<blocks, 128>>>(dW, dXq, dY);
        else my_matvec<4><<<blocks, 128>>>(dW, dXq, dY);
    };
    for (int i = 0; i < 20; ++i) run();
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) run();
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms_o; CK(cudaEventElapsedTime(&ms_o, e0, e1));
    std::vector<float> yo((size_t) T * ROWS);
    CK(cudaMemcpy(yo.data(), dY, yo.size() * 4, cudaMemcpyDeviceToHost));

    // agreement (not bitwise: this kernel sums the 4 quarters in a different order and quantises x with plain roundf)
    double maxrel = 0; size_t exact = 0;
    for (size_t i = 0; i < yo.size(); ++i) {
        double a = yg[i], b = yo[i];
        if (a == b) ++exact;
        double den = fabs(a) > 1e-6 ? fabs(a) : 1e-6;
        maxrel = fmax(maxrel, fabs(a - b) / den);
    }
    printf("T=%d  ggml total %.2f us/iter (quantize+mmvq+launch)   ours %.2f us/iter   exact %zu/%zu  max rel diff %.2e\n",
           T, ms_g * 1000 / iters, ms_o * 1000 / iters, exact, yo.size(), maxrel);
    return 0;
}
