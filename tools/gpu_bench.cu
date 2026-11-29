// gpu_bench.cu -- what each GPU delivers for FP32 arithmetic, tensor-core GEMMs and memory copies.
//
// Per CUDA device: FP32 FMA / add / multiply throughput (register chains), tensor-core GEMM
// rates through cuBLAS (F16 and BF16 inputs with F32 accumulate, F16 with F16 accumulate, TF32, INT8 as a control) and
// device-to-device copy bandwidth. For seeing what a driver or clock/power unlock changes in isolation.
//
//   nvcc -O2 -o gpu_bench gpu_bench.cu -lcublas
//   ./gpu_bench            # all devices; run on an idle machine
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CK(call)                                                                              \
  do {                                                                                        \
    cudaError_t e_ = (call);                                                                  \
    if (e_ != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));        \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

enum Op { kFma, kAdd, kMul };

template <int OP>
__global__ void chain(float *out, long long *cycles, int iters, float a, float b) {
  float x0 = threadIdx.x, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4 = x0 + 4, x5 = x0 + 5, x6 = x0 + 6, x7 = x0 + 7;
  const long long t0 = clock64();
  for (int i = 0; i < iters; ++i) {
#define STEP(x)                                   \
  if (OP == kFma) x = fmaf(x, a, b);              \
  else if (OP == kAdd) x = x + b;                 \
  else x = x * a;
    STEP(x0) STEP(x1) STEP(x2) STEP(x3) STEP(x4) STEP(x5) STEP(x6) STEP(x7)
#undef STEP
  }
  const long long t1 = clock64();
  if (threadIdx.x == 0 && blockIdx.x == 0) *cycles = t1 - t0;
  out[blockIdx.x * blockDim.x + threadIdx.x] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}

struct Result {
  double tops = 0, mhz = 0;
};

template <int OP>
static Result run(int blocks, int threads, int iters) {
  float *out;
  long long *cyc;
  CK(cudaMalloc(&out, (size_t)blocks * threads * sizeof(float)));
  CK(cudaMalloc(&cyc, sizeof(long long)));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  chain<OP><<<blocks, threads>>>(out, cyc, iters / 8, 1.0000001f, 1e-7f);
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(e0));
  chain<OP><<<blocks, threads>>>(out, cyc, iters, 1.0000001f, 1e-7f);
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, e0, e1));
  long long cycles = 0;
  CK(cudaMemcpy(&cycles, cyc, sizeof cycles, cudaMemcpyDeviceToHost));
  Result r;
  r.tops = (double)blocks * threads * iters * 8.0 * (OP == kFma ? 2.0 : 1.0) / (ms * 1e-3) / 1e12;
  r.mhz = cycles / (ms * 1e-3) / 1e6;
  CK(cudaFree(out));
  CK(cudaFree(cyc));
  return r;
}

static double copy_gbs(size_t bytes) {
  char *a, *b;
  CK(cudaMalloc(&a, bytes));
  CK(cudaMalloc(&b, bytes));
  CK(cudaMemset(a, 1, bytes));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  for (int i = 0; i < 3; ++i) CK(cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice));
  CK(cudaEventRecord(e0));
  for (int i = 0; i < 20; ++i) CK(cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice));
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, e0, e1));
  CK(cudaFree(a));
  CK(cudaFree(b));
  return 2.0 * bytes * 20 / (ms * 1e-3) / 1e9;
}

// One cuBLAS GEMM shape (M = N = K = n): TFLOPS (or TOPS for INT8), or -1 when the device/library rejects the combination.
static double gemm(cublasHandle_t h, int n, cudaDataType at, cudaDataType ct, cublasComputeType_t comp, size_t asz, size_t csz,
                   const void *alpha, const void *beta) {
  void *A, *B, *C;
  CK(cudaMalloc(&A, (size_t)n * n * asz));
  CK(cudaMalloc(&B, (size_t)n * n * asz));
  CK(cudaMalloc(&C, (size_t)n * n * csz));
  CK(cudaMemset(A, 0x3c, (size_t)n * n * asz));
  CK(cudaMemset(B, 0x3c, (size_t)n * n * asz));
  CK(cudaMemset(C, 0, (size_t)n * n * csz));
  auto once = [&] {
    return cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, alpha, A, at, n, B, at, n, beta, C, ct, n, comp,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  };
  double tops = -1;
  if (once() == CUBLAS_STATUS_SUCCESS) {
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int i = 0; i < 3; ++i) once();
    const int reps = 20;
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i) once();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    tops = 2.0 * n * n * (double)n * reps / (ms * 1e-3) / 1e12;
  }
  CK(cudaFree(A));
  CK(cudaFree(B));
  CK(cudaFree(C));
  return tops;
}

static void print_rate(const char *label, double v) {
  if (v < 0) std::printf("  %-34s n/a\n", label);
  else std::printf("  %-34s %8.1f\n", label, v);
}

int main() {
  int n = 0;
  CK(cudaGetDeviceCount(&n));
  for (int d = 0; d < n; ++d) {
    CK(cudaSetDevice(d));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, d));
    std::printf("== device %d: %s (%d SMs, sm_%d%d)\n", d, p.name, p.multiProcessorCount, p.major, p.minor);
    const int blocks = p.multiProcessorCount * 8, threads = 256, iters = 200000;
    const Result f = run<kFma>(blocks, threads, iters), a = run<kAdd>(blocks, threads, iters), m = run<kMul>(blocks, threads, iters);
    print_rate("FP32 FMA   (TFLOPS)", f.tops);
    print_rate("FP32 add   (Tops)", a.tops);
    print_rate("FP32 mul   (Tops)", m.tops);
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { std::printf("  cublasCreate failed\n"); continue; }
    const float fa = 1.f, fb = 0.f;
    const __half ha = __float2half(1.f), hb = __float2half(0.f);
    const int ia = 1, ib = 0;
    const int N = 8192;
    print_rate("tensor F16 in, F32 acc (TFLOPS)", gemm(h, N, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F, 2, 4, &fa, &fb));
    print_rate("tensor BF16 in, F32 acc (TFLOPS)", gemm(h, N, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F, 2, 4, &fa, &fb));
    print_rate("tensor F16 in, F16 acc (TFLOPS)", gemm(h, N, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, 2, 2, &ha, &hb));
    print_rate("tensor TF32 (TFLOPS)", gemm(h, N, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32, 4, 4, &fa, &fb));
    print_rate("tensor INT8 (Tops, control)", gemm(h, N, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, 1, 4, &ia, &ib));
    cublasDestroy(h);
    print_rate("device copy (GB/s, read + write)", copy_gbs((size_t)1 << 30));
  }
  return 0;
}
