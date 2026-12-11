// Dual-card row split of a decode matvec: is it worth building?
// Each row's dot product is computed on exactly one card with the same kernel,
// so the merged output must be bit-identical to the single-card result.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>

#define NROWS 8192
#define K 2048
#define NCOL 2

__global__ void matvec_rows(const __half *w, const __half *x, float *out,
                            int row_first, int row_last) {
    const int r = row_first + blockIdx.x;
    if (r >= row_last) return;
    for (int c = 0; c < NCOL; ++c) {
        float acc = 0.0f;
        const __half *wr = w + (size_t) r * K;
        const __half *xc = x + (size_t) c * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            acc += __half2float(wr[k]) * __half2float(xc[k]);
        }
        // block reduction (deterministic order)
        __shared__ float s[256];
        s[threadIdx.x] = acc;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (threadIdx.x < st) s[threadIdx.x] += s[threadIdx.x + st];
            __syncthreads();
        }
        if (threadIdx.x == 0) out[(size_t) c * NROWS + r] = s[0];
    }
}

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main() {
    const size_t wbytes = (size_t) NROWS * K * sizeof(__half);
    const size_t xbytes = (size_t) NCOL * K * sizeof(__half);
    const size_t obytes = (size_t) NCOL * NROWS * sizeof(float);
    std::vector<__half> hw(NROWS * K), hx(NCOL * K);
    for (auto &v : hw) v = __float2half((rand() % 2001 - 1000) / 1000.0f);
    for (auto &v : hx) v = __float2half((rand() % 2001 - 1000) / 1000.0f);

    int ndev = 0; cudaGetDeviceCount(&ndev);
    printf("devices=%d\n", ndev);
    if (ndev < 2) { printf("need two devices\n"); return 1; }

    // single card (device 0)
    __half *w0, *x0; float *o0;
    cudaSetDevice(0);
    cudaMalloc(&w0, wbytes); cudaMalloc(&x0, xbytes); cudaMalloc(&o0, obytes);
    cudaMemcpy(w0, hw.data(), wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(x0, hx.data(), xbytes, cudaMemcpyHostToDevice);
    matvec_rows<<<NROWS, 256>>>(w0, x0, o0, 0, NROWS);  // warm
    cudaDeviceSynchronize();
    double t0 = now_ms();
    for (int i = 0; i < 20; ++i) matvec_rows<<<NROWS, 256>>>(w0, x0, o0, 0, NROWS);
    cudaDeviceSynchronize();
    double single = (now_ms() - t0) / 20.0;
    std::vector<float> ref(obytes / sizeof(float));
    cudaMemcpy(ref.data(), o0, obytes, cudaMemcpyDeviceToHost);

    // time the second card alone so the split can be proportional
    __half *w1t, *x1t; float *o1t;
    cudaSetDevice(1);
    cudaMalloc(&w1t, wbytes); cudaMalloc(&x1t, xbytes); cudaMalloc(&o1t, obytes);
    cudaMemcpy(w1t, hw.data(), wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(x1t, hx.data(), xbytes, cudaMemcpyHostToDevice);
    matvec_rows<<<NROWS, 256>>>(w1t, x1t, o1t, 0, NROWS);
    cudaDeviceSynchronize();
    t0 = now_ms();
    for (int i = 0; i < 20; ++i) matvec_rows<<<NROWS, 256>>>(w1t, x1t, o1t, 0, NROWS);
    cudaDeviceSynchronize();
    const double single1 = (now_ms() - t0) / 20.0;
    cudaFree(w1t); cudaFree(x1t); cudaFree(o1t);
    printf("dev0 alone %.1f us   dev1 alone %.1f us   ideal split %.1f us (%.2fx)\n",
           single * 1000, single1 * 1000,
           (single * single1 / (single + single1)) * 1000, (single + single1) / single1);
    // proportional cut: dev0 keeps single1/(single+single1) of the rows
    const int cut = (int) ((double) NROWS * single1 / (single + single1));
    __half *w1, *x1; float *o1;
    cudaSetDevice(1);
    cudaMalloc(&w1, wbytes); cudaMalloc(&x1, xbytes); cudaMalloc(&o1, obytes);
    cudaMemcpy(w1, hw.data(), wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(x1, hx.data(), xbytes, cudaMemcpyHostToDevice);
    cudaSetDevice(0);
    matvec_rows<<<NROWS - cut, 256>>>(w0, x0, o0, cut, NROWS);
    cudaSetDevice(1);
    matvec_rows<<<cut, 256>>>(w1, x1, o1, 0, cut);
    cudaDeviceSynchronize();
    t0 = now_ms();
    for (int i = 0; i < 20; ++i) {
        cudaSetDevice(0);
        matvec_rows<<<NROWS - cut, 256>>>(w0, x0, o0, cut, NROWS);
        cudaSetDevice(1);
        matvec_rows<<<cut, 256>>>(w1, x1, o1, 0, cut);
        cudaSetDevice(0); cudaDeviceSynchronize();
        cudaSetDevice(1); cudaDeviceSynchronize();
    }
    double split = (now_ms() - t0) / 20.0;
    std::vector<float> got0(obytes / sizeof(float)), got1(obytes / sizeof(float));
    cudaSetDevice(0); cudaMemcpy(got0.data(), o0, obytes, cudaMemcpyDeviceToHost);
    cudaSetDevice(1); cudaMemcpy(got1.data(), o1, obytes, cudaMemcpyDeviceToHost);
    long diff = 0;
    for (int c = 0; c < NCOL; ++c)
        for (int r = 0; r < NROWS; ++r) {
            const float v = r < cut ? got1[(size_t) c * NROWS + r] : got0[(size_t) c * NROWS + r];
            if (v != ref[(size_t) c * NROWS + r]) ++diff;
        }
    printf("matrix %dx%d x %d cols (%.1f MB)\n", NROWS, K, NCOL, wbytes / 1e6);
    printf("single card : %.1f us   split : %.1f us   speedup %.2fx   bitwise diffs %ld/%zu\n",
           single * 1000, split * 1000, single / split, diff, (size_t) NCOL * NROWS);
    return 0;
}
