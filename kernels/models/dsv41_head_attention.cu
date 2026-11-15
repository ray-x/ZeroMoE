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

extern "C" void launch_dsv41_head_attention(
    const float* q, const float* win, const float* comp, const int* sel,
    int nsel, const float* sinks, int pos, int past, int window, int qh,
    int H, float scale, float* out, cudaStream_t stream)
{
    const int n = past + nsel;
    const size_t shared = ((size_t)qh + (size_t)n + 1 + (size_t)n + 32) * sizeof(float);
    dsv41_head_attn_kernel<<<H, 256, shared, stream>>>(
        q, win, comp, sel, nsel, sinks, pos, past, window, qh, scale, out);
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
