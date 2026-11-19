// dsv41_indexer_score.cu -- DeepSeek-V4.1 Lightning-indexer block scores for
// single-token decode. For every completed compressed block b:
//   score[b] = sum_h  max(0, dot(q[h], key[b])) * w[h] * scale
// with the exact operation order of the host loop in dsv41_attention_impl:
// the dot is a serial multiply-then-add chain over d (the engine builds with
// -std=c++23, which disables FMA contraction), the head terms are added
// serially over h as score + ((max(0,dot) * w[h]) * scale). Each
// thread owns one block, so every score is bit-identical to the CPU loop
// (checked by tests/test_dsv41_indexer_score.cpp). Top-k stays on the host.
// launch_dsv41_indexer_score runs the tiled kernel below; the original kernel
// is kept as launch_dsv41_indexer_score_reference for the bitwise check.

#include <cuda_runtime.h>

__global__ void dsv41_indexer_score_kernel(
    const float* __restrict__ iq, const float* __restrict__ iw,
    const float* __restrict__ keys, int visible, int heads, int klen,
    float scale, float* __restrict__ out)
{
    extern __shared__ float sh[];
    float* qs = sh;                    // [heads * klen]
    float* ws = qs + (size_t)heads * klen;  // [heads]
    for (int i = threadIdx.x; i < heads * klen; i += blockDim.x) qs[i] = iq[i];
    for (int i = threadIdx.x; i < heads; i += blockDim.x) ws[i] = iw[i];
    __syncthreads();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= visible) return;
    const float* key = keys + (size_t)b * klen;
    float score = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const float* q = qs + (size_t)h * klen;
        float dot = 0.0f;
        for (int d = 0; d < klen; ++d) dot = __fadd_rn(dot, __fmul_rn(q[d], key[d]));
        score = __fadd_rn(score, __fmul_rn(__fmul_rn(fmaxf(0.0f, dot), ws[h]), scale));
    }
    out[b] = score;
}

// Tiled form of the same computation. A CTA owns kTile consecutive blocks;
// lane t of every warp works on block (tile + t), warp w on heads w, w+nw, ...
// Each (block, head) dot is still one serial multiply-then-add chain over d,
// and each block's head terms are still added serially in h order by a single
// thread, so every score is bit-identical to the one-thread-per-block kernel.
// It only exposes the heads x blocks parallelism the serial kernel hid
// (that kernel ran a 8192-step dependent chain per thread on ~2 CTAs).
constexpr int kDsv41IsTile = 32;
constexpr int kDsv41IsThreads = 512;
constexpr int kDsv41IsMaxHeads = 64;

__global__ void __launch_bounds__(kDsv41IsThreads) dsv41_indexer_score_tiled_kernel(
    const float* __restrict__ iq, const float* __restrict__ iw,
    const float* __restrict__ keys, int visible, int heads, int klen,
    float scale, float* __restrict__ out)
{
    extern __shared__ float sh[];
    const int stride = klen + 1;                         // conflict-free columns
    float* ks = sh;                                      // [kTile][klen + 1]
    float* terms = ks + (size_t)kDsv41IsTile * stride;   // [heads][kTile]
    const int base = blockIdx.x * kDsv41IsTile;
    const int nb = min(kDsv41IsTile, visible - base);
    for (int i = threadIdx.x; i < nb * klen; i += blockDim.x) {
        const int r = i / klen, d = i - r * klen;
        ks[r * stride + d] = keys[(size_t)(base + r) * klen + d];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane < nb) {
        const float* key = ks + lane * stride;
        for (int h = warp; h < heads; h += nwarps) {
            const float* q = iq + (size_t)h * klen;
            float dot = 0.0f;
            for (int d = 0; d < klen; ++d) dot = __fadd_rn(dot, __fmul_rn(__ldg(q + d), key[d]));
            terms[h * kDsv41IsTile + lane] =
                __fmul_rn(__fmul_rn(fmaxf(0.0f, dot), __ldg(iw + h)), scale);
        }
    }
    __syncthreads();
    if (threadIdx.x < nb) {
        float score = 0.0f;
        for (int h = 0; h < heads; ++h) score = __fadd_rn(score, terms[h * kDsv41IsTile + threadIdx.x]);
        out[base + threadIdx.x] = score;
    }
}

extern "C" bool launch_dsv41_indexer_score_reference(
    const float* iq, const float* iw, const float* keys, int visible,
    int heads, int klen, float scale, float* out, cudaStream_t stream)
{
    const size_t shared = ((size_t)heads * klen + (size_t)heads) * sizeof(float);
    if (visible <= 0 || heads <= 0 || klen <= 0 || shared > 48 * 1024) return false;
    const int threads = 128;
    dsv41_indexer_score_kernel<<<(visible + threads - 1) / threads, threads, shared, stream>>>(
        iq, iw, keys, visible, heads, klen, scale, out);
    return true;
}

extern "C" bool launch_dsv41_indexer_score(
    const float* iq, const float* iw, const float* keys, int visible,
    int heads, int klen, float scale, float* out, cudaStream_t stream)
{
    if (visible <= 0 || heads <= 0 || klen <= 0) return false;
    const size_t shared = ((size_t)kDsv41IsTile * (klen + 1) +
                           (size_t)heads * kDsv41IsTile) * sizeof(float);
    if (heads > kDsv41IsMaxHeads || shared > 48 * 1024)
        return launch_dsv41_indexer_score_reference(iq, iw, keys, visible, heads, klen,
                                                    scale, out, stream);
    dsv41_indexer_score_tiled_kernel<<<(visible + kDsv41IsTile - 1) / kDsv41IsTile,
                                       kDsv41IsThreads, shared, stream>>>(
        iq, iw, keys, visible, heads, klen, scale, out);
    return true;
}
