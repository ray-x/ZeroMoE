// dsv41_head_attention.cu -- single-token DeepSeek-V4.1 per-head attention for
// the compressed (CSA/HCA) layers. One block per head: scores over the sliding
// window keys plus the indexer-selected compressed keys, a softmax that also
// contains the per-head attention-sink logit (no value row), and the weighted
// sum of the key rows. K == V, matching the CPU loop in attention_layer.cpp
// (dsv41_attention_impl). The device-context epilogue uses host-derived inverse
// RoPE coefficients and the host contraction order. Window and compressed keys
// are addressed on the device, so only
// the live window and the compressed rows up to the largest selected block
// are uploaded per call.

#include <cuda_runtime.h>

__global__ void dsv41_head_attn_kernel(
    const float* __restrict__ q, const float* __restrict__ win,
    const float* __restrict__ comp, const int* __restrict__ sel, int nsel,
    const float* __restrict__ sinks, int pos, int past, int window, int qh,
    float scale, float* __restrict__ out)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int n = past + nsel;
    extern __shared__ float sh[];
    float* qs = sh;                        // [qh]
    float* scores = qs + qh;               // [n + 1]
    int* koff = reinterpret_cast<int*>(scores + n + 1);  // [n] row index
    float* red = reinterpret_cast<float*>(koff + n);     // [32]

    for (int d = tid; d < qh; d += blockDim.x) qs[d] = q[(size_t)h * qh + d];
    for (int i = tid; i < n; i += blockDim.x) {
        // Row offsets are element rows into either the window or the
        // compressed buffer; the high bit marks a compressed row.
        if (i < past) {
            int abs_pos = pos - past + 1 + i;
            koff[i] = abs_pos % window;
        } else {
            koff[i] = sel[i - past] | 0x40000000;
        }
    }
    __syncthreads();

    // Four keys per warp iteration: independent dot products issue their loads
    // together; each key's accumulation order is unchanged (bit-identical).
    for (int base = warp; base < n; base += 4 * nwarps) {
        const float* keyp[4];
        int idx[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            idx[u] = base + u * nwarps;
            const int r = idx[u] < n ? koff[idx[u]] : koff[base];
            keyp[u] = (r & 0x40000000)
                ? comp + (size_t)(r & 0x3fffffff) * qh
                : win + (size_t)r * qh;
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int j = lane * 4; j < qh; j += 128) {
            float4 kv[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) kv[u] = *reinterpret_cast<const float4*>(keyp[u] + j);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc[u] = fmaf(qs[j], kv[u].x, acc[u]);
                acc[u] = fmaf(qs[j + 1], kv[u].y, acc[u]);
                acc[u] = fmaf(qs[j + 2], kv[u].z, acc[u]);
                acc[u] = fmaf(qs[j + 3], kv[u].w, acc[u]);
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[u] += __shfl_down_sync(0xffffffffu, acc[u], o);
            if (lane == 0 && idx[u] < n) scores[idx[u]] = acc[u] * scale;
        }
    }
    if (tid == 0) scores[n] = sinks ? sinks[h] : -1e30f;  // sink is unscaled
    __syncthreads();

    // softmax over scores[0..n] (sink included in max and denominator)
    float m = -1e30f;
    for (int i = tid; i <= n; i += blockDim.x) m = fmaxf(m, scores[i]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < nwarps; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float s = 0.0f;
    for (int i = tid; i <= n; i += blockDim.x) {
        const float e = expf(scores[i] - m);
        scores[i] = e;
        s += e;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    s = 0.0f;
    for (int w = 0; w < nwarps; ++w) s += red[w];
    const float inv = 1.0f / s;
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) scores[i] *= inv;
    __syncthreads();

    if (qh == 2 * (int)blockDim.x) {
        // Each thread owns output d0 = tid and d1 = tid + blockDim.x. The two
        // accumulator chains are independent and each still adds the keys in
        // order i = 0..n-1 with the same fused multiply-add, so every output is
        // bit-identical to the generic loop below; unrolling by 4 issues the
        // key loads before the dependent FMAs to hide memory latency.
        const int d0 = tid, d1 = tid + (int)blockDim.x;
        float a0 = 0.0f, a1 = 0.0f;
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            float k0[8], k1[8], sc[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int r = koff[i + u];
                const float* key = (r & 0x40000000)
                    ? comp + (size_t)(r & 0x3fffffff) * qh
                    : win + (size_t)r * qh;
                k0[u] = key[d0];
                k1[u] = key[d1];
                sc[u] = scores[i + u];
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                a0 = fmaf(sc[u], k0[u], a0);
                a1 = fmaf(sc[u], k1[u], a1);
            }
        }
        for (; i < n; ++i) {
            const int r = koff[i];
            const float* key = (r & 0x40000000)
                ? comp + (size_t)(r & 0x3fffffff) * qh
                : win + (size_t)r * qh;
            a0 = fmaf(scores[i], key[d0], a0);
            a1 = fmaf(scores[i], key[d1], a1);
        }
        out[(size_t)h * qh + d0] = a0;
        out[(size_t)h * qh + d1] = a1;
        return;
    }
    for (int d = tid; d < qh; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) {
            const int r = koff[i];
            const float* key = (r & 0x40000000)
                ? comp + (size_t)(r & 0x3fffffff) * qh
                : win + (size_t)r * qh;
            acc = fmaf(scores[i], key[d], acc);
        }
        out[(size_t)h * qh + d] = acc;
    }
}

// ---- Head-grouped variant (same results, bit for bit) ----------------------
// dsv41_head_attn_kernel runs one block per head, so every head re-reads all
// n key rows twice (scores, then weighted sum): ~2*H*n*qh floats of L2
// traffic for n*qh distinct floats. The three kernels below load each key
// element once per group of kGroup heads and feed kGroup independent
// per-head accumulators, each in exactly the original per-output order:
//   scores:  per key, lane-strided float4 FMA chain + the same shuffle tree;
//            keys are independent, so splitting them across blocks is exact.
//   softmax: one 256-thread block per head running the original code.
//   sum:     per output element, keys added in order i = 0..n-1 with fmaf.
constexpr int kDsv41HaGroup = 4;

__device__ __forceinline__ const float* dsv41_key_row(
    const float* win, const float* comp, const int* sel, int i, int past,
    int pos, int window, int qh) {
    if (i < past) return win + (size_t)((pos - past + 1 + i) % window) * qh;
    return comp + (size_t)sel[i - past] * qh;
}

__global__ void dsv41_ha_scores_kernel(
    const float* __restrict__ q, const float* __restrict__ win,
    const float* __restrict__ comp, const int* __restrict__ sel, int nsel,
    const float* __restrict__ sinks, int pos, int past, int window, int qh,
    float scale, float* __restrict__ scores, int keys_per_block)
{
    constexpr int G = kDsv41HaGroup;
    extern __shared__ float qs[];          // [G][qh]
    const int h0 = blockIdx.y * G;
    const int n = past + nsel;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    for (int t = threadIdx.x; t < G * qh; t += blockDim.x)
        qs[t] = q[(size_t)h0 * qh + t];
    __syncthreads();
    const int k0 = blockIdx.x * keys_per_block;
    const int k1 = min(n, k0 + keys_per_block);
    // Two keys per warp iteration (independent chains) so their loads overlap;
    // each (head, key) chain keeps the original lane/j/FMA order.
    for (int base = k0 + warp; base < k1; base += 2 * nwarps) {
        const int idx[2] = {base, base + nwarps};
        const float* key[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u)
            key[u] = dsv41_key_row(win, comp, sel, idx[u] < k1 ? idx[u] : base, past,
                                   pos, window, qh);
        float acc[2][G];
        #pragma unroll
        for (int u = 0; u < 2; ++u)
            #pragma unroll
            for (int g = 0; g < G; ++g) acc[u][g] = 0.f;
        for (int j = lane * 4; j < qh; j += 128) {
            float4 kv[2];
            #pragma unroll
            for (int u = 0; u < 2; ++u) kv[u] = *reinterpret_cast<const float4*>(key[u] + j);
            #pragma unroll
            for (int u = 0; u < 2; ++u)
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const float* qg = qs + g * qh;
                acc[u][g] = fmaf(qg[j], kv[u].x, acc[u][g]);
                acc[u][g] = fmaf(qg[j + 1], kv[u].y, acc[u][g]);
                acc[u][g] = fmaf(qg[j + 2], kv[u].z, acc[u][g]);
                acc[u][g] = fmaf(qg[j + 3], kv[u].w, acc[u][g]);
            }
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u)
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float a = acc[u][g];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
            if (lane == 0 && idx[u] < k1) scores[(size_t)(h0 + g) * (n + 1) + idx[u]] = a * scale;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < G)
        scores[(size_t)(h0 + threadIdx.x) * (n + 1) + n] =
            sinks ? sinks[h0 + threadIdx.x] : -1e30f;  // sink is unscaled
}

// Exactly the softmax section of dsv41_head_attn_kernel (blockDim 256).
__global__ void dsv41_ha_softmax_kernel(float* __restrict__ scores_all, int n)
{
    extern __shared__ float sm[];
    float* scores = sm;                    // [n + 1]
    float* red = sm + n + 1;               // [32]
    float* row = scores_all + (size_t)blockIdx.x * (n + 1);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    for (int i = tid; i <= n; i += blockDim.x) scores[i] = row[i];
    __syncthreads();
    float m = -1e30f;
    for (int i = tid; i <= n; i += blockDim.x) m = fmaxf(m, scores[i]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < nwarps; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float s = 0.0f;
    for (int i = tid; i <= n; i += blockDim.x) {
        const float e = expf(scores[i] - m);
        scores[i] = e;
        s += e;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    s = 0.0f;
    for (int w = 0; w < nwarps; ++w) s += red[w];
    const float inv = 1.0f / s;
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) row[i] = scores[i] * inv;
}

__global__ void dsv41_ha_sum_kernel(
    const float* __restrict__ win, const float* __restrict__ comp,
    const int* __restrict__ sel, int nsel, int pos, int past, int window,
    int qh, const float* __restrict__ probs, float* __restrict__ out)
{
    constexpr int G = kDsv41HaGroup;
    extern __shared__ float ps[];          // [G][n], then row pointers [n]
    const int n = past + nsel;
    const float** rows = reinterpret_cast<const float**>(ps + (((size_t)G * n + 1) & ~(size_t)1));
    const int h0 = blockIdx.y * G;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    for (int t = threadIdx.x; t < G * n; t += blockDim.x) {
        const int g = t / n, i = t - g * n;
        ps[t] = probs[(size_t)(h0 + g) * (n + 1) + i];
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        rows[i] = dsv41_key_row(win, comp, sel, i, past, pos, window, qh);
    __syncthreads();
    if (d >= qh) return;
    float a[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) a[g] = 0.0f;
    // Issue kSumUnroll key loads before the dependent FMAs; each head still
    // adds the keys in order i = 0..n-1.
    constexpr int kSumUnroll = 32;
    int i = 0;
    for (; i + kSumUnroll <= n; i += kSumUnroll) {
        float k[kSumUnroll];
        #pragma unroll
        for (int u = 0; u < kSumUnroll; ++u)
            k[u] = rows[i + u][d];
        #pragma unroll
        for (int u = 0; u < kSumUnroll; ++u) {
            #pragma unroll
            for (int g = 0; g < G; ++g) a[g] = fmaf(ps[g * n + i + u], k[u], a[g]);
        }
    }
    for (; i < n; ++i) {
        const float k = rows[i][d];
        #pragma unroll
        for (int g = 0; g < G; ++g) a[g] = fmaf(ps[g * n + i], k, a[g]);
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) out[(size_t)(h0 + g) * qh + d] = a[g];
}

// Grow-only per-device scratch for the [H][n+1] score rows (the head
// attention runs from host code, outside any CUDA-graph capture).
static float* dsv41_ha_scratch(size_t floats) {
    constexpr int kMaxDevices = 16;
    static float* buf[kMaxDevices] = {};
    static size_t cap[kMaxDevices] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) return nullptr;
    if (floats > cap[dev]) {
        if (buf[dev]) cudaFree(buf[dev]);
        buf[dev] = nullptr; cap[dev] = 0;
        if (cudaMalloc((void**)&buf[dev], floats * sizeof(float)) != cudaSuccess) {
            cudaGetLastError(); return nullptr;
        }
        cap[dev] = floats;
    }
    return buf[dev];
}

extern "C" bool launch_dsv41_head_attention_grouped(
    const float* q, const float* win, const float* comp, const int* sel,
    int nsel, const float* sinks, int pos, int past, int window, int qh,
    int H, float scale, float* out, cudaStream_t stream)
{
    constexpr int G = kDsv41HaGroup;
    const int n = past + nsel;
    if (n <= 0 || H % G != 0 || qh % 128 != 0) return false;
    const size_t q_smem = (size_t)G * qh * sizeof(float);
    const size_t p_smem = (((size_t)G * n + 1) & ~(size_t)1) * sizeof(float) +
                          (size_t)n * sizeof(const float*);
    const size_t s_smem = ((size_t)n + 1 + 32) * sizeof(float);
    if (q_smem > 48 * 1024 || p_smem > 48 * 1024 || s_smem > 48 * 1024) return false;
    float* scores = dsv41_ha_scratch((size_t)H * (n + 1));
    if (!scores) return false;
    const int keys_per_block = 32;
    dsv41_ha_scores_kernel<<<dim3((n + keys_per_block - 1) / keys_per_block, H / G), 256,
                             q_smem, stream>>>(q, win, comp, sel, nsel, sinks, pos, past,
                                               window, qh, scale, scores, keys_per_block);
    dsv41_ha_softmax_kernel<<<H, 256, s_smem, stream>>>(scores, n);
    const int threads = 64;
    dsv41_ha_sum_kernel<<<dim3((qh + threads - 1) / threads, H / G), threads, p_smem, stream>>>(
        win, comp, sel, nsel, pos, past, window, qh, scores, out);
    return cudaPeekAtLastError() == cudaSuccess;
}

extern "C" void launch_dsv41_head_attention_reference(
    const float* q, const float* win, const float* comp, const int* sel,
    int nsel, const float* sinks, int pos, int past, int window, int qh,
    int H, float scale, float* out, cudaStream_t stream)
{
    const int n = past + nsel;
    const size_t shared = ((size_t)qh + (size_t)n + 1 + (size_t)n + 32) * sizeof(float);
    dsv41_head_attn_kernel<<<H, 256, shared, stream>>>(
        q, win, comp, sel, nsel, sinks, pos, past, window, qh, scale, out);
}

extern "C" void launch_dsv41_head_attention(
    const float* q, const float* win, const float* comp, const int* sel,
    int nsel, const float* sinks, int pos, int past, int window, int qh,
    int H, float scale, float* out, cudaStream_t stream)
{
    if (launch_dsv41_head_attention_grouped(q, win, comp, sel, nsel, sinks, pos,
                                            past, window, qh, H, scale, out, stream))
        return;
    launch_dsv41_head_attention_reference(q, win, comp, sel, nsel, sinks, pos, past,
                                          window, qh, H, scale, out, stream);
}

// Apply the forward or inverse interleaved RoPE to the rope slice of every
// head row. cos_t/sin_t are the host-computed per-position table
// (rope_yarn_inverse_table), so this matches the host rotation's values exactly.
__global__ void dsv41_rope_apply_kernel(
    float* __restrict__ v, const float* __restrict__ cos_t,
    const float* __restrict__ sin_t, int n, int qh, int nope, int half,
    int inverse)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int h = idx / half;
    const int j = idx - h * half;
    float* p = v + (size_t)h * qh + nope + 2 * j;
    const float a = p[0], b = p[1];
    const float c = cos_t[j], s = sin_t[j];
    if (inverse) {
        // Match the host inverse's contraction: round a*c and -a*s,
        // then fuse the b product with each rounded addend. Letting nvcc
        // choose this contraction changed routes on identical input.
        p[0] = __fmaf_rn(b, s, __fmul_rn(a, c));
        p[1] = __fmaf_rn(b, c, __fmul_rn(-a, s));
    } else {
        p[0] = a * c - b * s;
        p[1] = a * s + b * c;
    }
}

extern "C" void launch_dsv41_rope_apply(
    float* v, const float* cos_t, const float* sin_t, int H, int qh, int nope,
    int rope, int inverse, cudaStream_t stream)
{
    const int half = rope / 2;
    const int n = H * half;
    if (n <= 0) return;
    dsv41_rope_apply_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        v, cos_t, sin_t, n, qh, nope, half, inverse);
}
