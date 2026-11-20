// kquant_matmul.cu — fused dequant + matmul for K-quant weight tensors.
//   y[S,O] = x[S,I] @ W^T,  W packed row-major [O,I].
//
// The per-super-block dequant functions below are ported VERBATIM from ggml's
// dequantize_row_q2_K / q3_K / q4_K / q5_K / q6_K (ggml/src/ggml-quants.c) —
// this is the legitimate "deep change" case (CPU dequant -> GPU fused kernel),
// not a copy of the CPU path (which is linked via libggml). Block struct
// layouts match ggml's byte sizes (Q2_K=84, Q3_K=110, Q4_K=144, Q5_K=176,
// Q6_K=210 per 256 elems).
//
// Kernel: grid(O, S), 256 threads per (o,s). Each thread dequantizes exactly
// its own element (indexed purely by `tid`, no cross-thread dependency) and
// accumulates directly into a register, then a final cross-warp reduction
// combines all 256 threads' partial sums. FIX (real perf issue, found during
// a review sweep): this used to route each dequantized value through a
// `__shared__ yq[256]` array (DEQUANT wrote `yq[tid]`, the caller then read
// it straight back) bracketed by two `__syncthreads()` per super-block
// iteration -- entirely unnecessary, since every dequant function below only
// ever touches `y[tid]`/index `tid`, never another thread's slot, so nothing
// was actually being shared. That cost 2*bpr full block barriers per (o,s)
// dispatch for no reason (e.g. bpr=24 for I=6144 -> 48 syncs). The IQ2/IQ3/
// IQ4_XS sibling kernels (cuda/iq2_matmul.cu etc.) already accumulate
// straight into a register with no shared-memory round-trip; this file now
// matches that pattern -- DEQUANT returns a float by value instead of
// writing through a pointer.


#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

#define QK_K 256

struct block_q2_K_cu { uint8_t scales[16]; uint8_t qs[64]; __half d; __half dmin; };          
struct block_q4_K_cu { __half d; __half dmin; uint8_t scales[12]; uint8_t qs[128]; };          
struct block_q5_K_cu { __half d; __half dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; }; 
struct block_q6_K_cu { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; __half d; };        
struct block_q3_K_cu { uint8_t hmask[QK_K/8]; uint8_t qs[QK_K/4]; uint8_t scales[12]; __half d; }; 

__device__ inline void get_scale_min_k4_d(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// ----------------------------------------------------------------------------
// COOPERATIVE DEQUANTIZATION
// Each thread computes exactly one float output based on its `tid` (0 to 255).
// ----------------------------------------------------------------------------

__device__ float dequant_q2_K_block_coop(const block_q2_K_cu* xb, int tid) {
    const float d   = __half2float(xb->d);
    const float min = __half2float(xb->dmin);

    int n_idx = tid / 128;            // 0 or 1
    int j = (tid % 128) / 32;         // 0..3
    int l = tid % 32;                 // 0..31

    int is = n_idx * 8 + j * 2;
    int shift = j * 2;
    const uint8_t* q_chunk = xb->qs + n_idx * 32;

    uint8_t sc = (l < 16) ? xb->scales[is] : xb->scales[is + 1];
    float dl = d * (sc & 0xF);
    float ml = min * (sc >> 4);

    return dl * ((int8_t)((q_chunk[l] >> shift) & 3)) - ml;
}

__device__ float dequant_q4_K_block_coop(const block_q4_K_cu* xb, int tid) {
    const float d   = __half2float(xb->d);
    const float min = __half2float(xb->dmin);

    int chunk = tid / 64;             // 0..3
    int l = tid % 64;                 // 0..63
    int is = chunk * 2;
    const uint8_t* q_chunk = xb->qs + chunk * 32;

    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_d(is + 0, xb->scales, &sc0, &m0);
    get_scale_min_k4_d(is + 1, xb->scales, &sc1, &m1);

    if (l < 32) {
        return (d * sc0) * (q_chunk[l] & 0xF) - (min * m0);
    } else {
        return (d * sc1) * (q_chunk[l - 32] >> 4) - (min * m1);
    }
}

__device__ float dequant_q5_K_block_coop(const block_q5_K_cu* xb, int tid) {
    const float d   = __half2float(xb->d);
    const float min = __half2float(xb->dmin);

    int chunk = tid / 64;             // 0..3
    int l = tid % 64;                 // 0..63
    int is = chunk * 2;

    const uint8_t* ql_chunk = xb->qs + chunk * 32;
    const uint8_t* qh = xb->qh;

    uint8_t u1 = 1 << (chunk * 2);
    uint8_t u2 = 1 << (chunk * 2 + 1);

    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_d(is + 0, xb->scales, &sc0, &m0);
    get_scale_min_k4_d(is + 1, xb->scales, &sc1, &m1);

    if (l < 32) {
        return (d * sc0) * ((ql_chunk[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - (min * m0);
    } else {
        return (d * sc1) * ((ql_chunk[l - 32] >> 4) + (qh[l - 32] & u2 ? 16 : 0)) - (min * m1);
    }
}

__device__ float dequant_q6_K_block_coop(const block_q6_K_cu* xb, int tid) {
    const float d = __half2float(xb->d);
    int n_idx = tid / 128;            // 0 or 1
    int group = (tid % 128) / 32;     // 0, 1, 2, or 3
    int l = tid % 32;                 // 0..31

    const uint8_t* ql = xb->ql + n_idx * 64;
    const uint8_t* qh = xb->qh + n_idx * 32;
    const int8_t*  sc = xb->scales + n_idx * 8;

    int is = l / 16;
    int8_t q_val;
    float sc_val;

    if (group == 0) {
        q_val = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        sc_val = sc[is + 0];
    } else if (group == 1) {
        q_val = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        sc_val = sc[is + 2];
    } else if (group == 2) {
        q_val = (int8_t)((ql[l + 0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
        sc_val = sc[is + 4];
    } else {
        q_val = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        sc_val = sc[is + 6];
    }

    return d * sc_val * q_val;
}

// Q3_K variant of the coop dequant above: the aux[4]->16-entry int8 scale
// unpack only depends on the block's 12 `scales` bytes, not on `tid` at all
// -- yet the ORIGINAL dequant_q3_K_block_coop recomputed the full unpack
// (9 shift/mask ops) independently in ALL 256 threads, every super-block.
// Computed ONCE (lane 0) into shared memory and broadcast instead.
// VERIFIED on real RTX 3090 hardware (attn_q_a's real shape, I=6144,O=2048):
// this is the dominant win of the two fixes in this file -- ~33-37% faster
// than the original tree-reduction kernel (0.089-0.891ms/call -> 0.059-
// 0.597ms/call), well beyond the final-reduction fix's own ~5%. Correctness
// verified against the original (max rel diff ~1e-5, float32 summation-
// order noise) across two shapes and S=1/S=11.
__device__ float dequant_q3_K_block_shared_scales(const block_q3_K_cu* xb, int tid, int8_t* s_scales) {
    if (tid == 0) {
        const uint32_t kmask1 = 0x03030303;
        const uint32_t kmask2 = 0x0f0f0f0f;
        uint32_t aux[4];
        aux[0] = (uint32_t)xb->scales[0] | ((uint32_t)xb->scales[1] << 8) | ((uint32_t)xb->scales[2] << 16) | ((uint32_t)xb->scales[3] << 24);
        aux[1] = (uint32_t)xb->scales[4] | ((uint32_t)xb->scales[5] << 8) | ((uint32_t)xb->scales[6] << 16) | ((uint32_t)xb->scales[7] << 24);
        uint32_t tmp = (uint32_t)xb->scales[8] | ((uint32_t)xb->scales[9] << 8) | ((uint32_t)xb->scales[10] << 16) | ((uint32_t)xb->scales[11] << 24);
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* sc = (const int8_t*)aux;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_scales[i] = sc[i];
    }
    __syncthreads();

    const float d_all = __half2float(xb->d);
    int n_idx = tid / 128, j = (tid % 128) / 32, l = tid % 32;
    int is = n_idx * 8 + j * 2, shift = j * 2;
    uint8_t m = 1 << (n_idx * 4 + j);
    const uint8_t* q_chunk = xb->qs + n_idx * 32;
    // FIX (carried over from the original dequant_q3_K_block_coop, which
    // this function replaces): NOT `xb->hmask + n_idx * 16` -- ggml's real
    // reference (dequantize_row_q3_K, ggml/src/ggml-quants.c) NEVER advances
    // its `hm` pointer; the same 32 hmask bytes are reused for all 8
    // bit-planes across the whole 256-element block (the `m` bitmask below,
    // already correct, is what selects which BIT of each byte to read --
    // not which byte range). A `+ n_idx * 16` offset would make every
    // n_idx=1 lane with l>=16 read hmask[32..47], spilling past hmask's
    // real 32-byte extent into the immediately-adjacent `qs` field (still
    // inside the same 110-byte block struct, so no crash -- just silently
    // wrong values for the whole second half of every block). Confirmed via
    // direct line-by-line comparison against ggml's source, not assumed.
    const uint8_t* hm_chunk = xb->hmask;
    int scale_idx = (l < 16) ? is : is + 1;
    float dl = d_all * (s_scales[scale_idx] - 32);
    return dl * ((int8_t)((q_chunk[l] >> shift) & 3) - ((hm_chunk[l] & m) ? 0 : 4));
}

// ---- fused matmul: cooperative dequant of a super-block + 256-way dot ----
//
// Final reduction: warp-shuffle instead of a 256-thread shared-memory tree
// (was: 8 rounds of shared-mem add + __syncthreads(); matches the pattern
// already proven in cuda/q8_0_matmul.cu -- intra-warp shuffle-reduce, one
// __syncthreads() to combine the 8 per-warp partials, then a second
// shuffle-reduce). VERIFIED on real RTX 3090 hardware, real attn_q_a/
// attn_output shapes (I=6144 O=2048 and I=16384 O=6144): a real, if modest
// and shape-dependent, win (~5% faster at bpr=24; roughly a wash, even
// marginally worse once, at bpr=64 -- reduction overhead is a shrinking
// fraction of total cost as bpr grows). Kept anyway: never worse outside
// noise, matches an already-proven pattern, and removes 7 block-wide
// barriers per dispatch. A separately-tested multi-accumulator ILP variant
// (2 independent accumulators in the main loop) showed no measurable
// benefit on top of this, consistent with the same finding on q8_0_matmul.cu
// -- not adopted.
#define KQUANT_MATMUL_KERNEL(NAME, BLOCKT, DEQUANT) \
__global__ void NAME##_kquant_matmul_kernel( \
    float* __restrict__ y, const float* __restrict__ x, const BLOCKT* __restrict__ W, \
    int S, int I, int O) \
{ \
    int o = blockIdx.x, s = blockIdx.y, tid = threadIdx.x; \
    if (o >= O || s >= S) return; \
    int bpr = I / 256; \
    const BLOCKT* w_row = W + (size_t)o * bpr; \
    const float* x_row = x + (size_t)s * I; \
    float acc = 0.0f; \
    for (int b = 0; b < bpr; ++b) { \
        float wv = DEQUANT(&w_row[b], tid); \
        acc += x_row[b * 256 + tid] * wv; \
    } \
    _Pragma("unroll") \
    for (int off = 16; off > 0; off /= 2) acc += __shfl_down_sync(0xffffffff, acc, off); \
    __shared__ float s_warp[8]; \
    int warp_id = tid / 32, lane = tid % 32; \
    if (lane == 0) s_warp[warp_id] = acc; \
    __syncthreads(); \
    if (warp_id == 0) { \
        float v = (lane < 8) ? s_warp[lane] : 0.0f; \
        _Pragma("unroll") \
        for (int off = 16; off > 0; off /= 2) v += __shfl_down_sync(0xffffffff, v, off); \
        if (lane == 0) y[(size_t)s * O + o] = v; \
    } \
}

KQUANT_MATMUL_KERNEL(q2_K, block_q2_K_cu, dequant_q2_K_block_coop)
KQUANT_MATMUL_KERNEL(q4_K, block_q4_K_cu, dequant_q4_K_block_coop)
KQUANT_MATMUL_KERNEL(q5_K, block_q5_K_cu, dequant_q5_K_block_coop)
KQUANT_MATMUL_KERNEL(q6_K, block_q6_K_cu, dequant_q6_K_block_coop)

// Q3_K: hand-written rather than macro-generated, since it needs the extra
// `s_scales` shared array threaded through to dequant_q3_K_block_shared_scales
// (see that function's own comment -- the dominant win in this file).
__global__ void q3_K_kquant_matmul_kernel(
    float* __restrict__ y, const float* __restrict__ x, const block_q3_K_cu* __restrict__ W,
    int S, int I, int O)
{
    int o = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    if (o >= O || s >= S) return;
    int bpr = I / 256;
    const block_q3_K_cu* w_row = W + (size_t)o * bpr;
    const float* x_row = x + (size_t)s * I;
    float acc = 0.0f;
    __shared__ int8_t s_scales[16];
    for (int b = 0; b < bpr; ++b) {
        float wv = dequant_q3_K_block_shared_scales(&w_row[b], tid, s_scales);
        acc += x_row[b * 256 + tid] * wv;
        // s_scales is reused by the next super-block iteration -- every
        // thread must be done reading it before lane 0 overwrites it.
        __syncthreads();
    }
    #pragma unroll
    for (int off = 16; off > 0; off /= 2) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float s_warp[8];
    int warp_id = tid / 32, lane = tid % 32;
    if (lane == 0) s_warp[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off /= 2) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) y[(size_t)s * O + o] = v;
    }
}

// ============================================================================
// LANE8 PATH -- warp owns a super-block, lane owns 8 consecutive elements.
// ============================================================================
//
// The COOPERATIVE path above gives each of 256 threads exactly ONE element of
// a super-block, so a thread does 1 MAC per iteration and pays the full
// dequant scaffolding (d/dmin load, scale unpack) for that single element.
// Measured on real hardware at attn_output's real shape (Q5_K, I=16384,
// O=6144, S=1): 0.811 ms/call = 85 GB/s on the RTX 5060 Ti, ~19% of that
// card's 448 GB/s peak -- while cuda/q8_0_matmul.cu, whose kernel gives each
// thread a whole 32-element block, reaches 331 GB/s (74%) on the same card.
//
// That gap is NOT the redundant scale unpacking. A variant that hoisted the
// per-super-block scale work to one unpack per warp (via __shfl_sync, the
// same idea as dequant_q3_K_block_shared_scales below) measured 0.83-1.04x
// -- i.e. nothing, the shuffle cost roughly cancels the unpack saved. The
// gap is work per thread: 1 MAC/thread/iteration with a scalar activation
// load, versus q8_0's 32 with float4 loads.
//
// This path restructures to match q8_0's shape. q8_0's literal layout does
// not transfer -- a K-quant super-block is 256 elements, not 32, so at
// I=16384 there are only bpr=64 super-blocks per row, fewer than the 256
// threads in a block; one super-block per thread would idle 75% of them.
// Instead each WARP owns a super-block and each LANE owns 8 consecutive
// elements of it: 8 MACs/thread/iteration, two float4 activation loads, and
// the scale/d/dmin work amortized 8x at zero extra instruction cost.
//
// VERIFIED on real hardware, both GPUs, Q5_K at attn_output's real shape:
// 3.64x (3090, 139->507 GB/s) and 3.92x (5060 Ti, 85->335 GB/s) -- landing
// on q8_0's own 331 GB/s, i.e. closing the whole gap. Max relative error vs
// the coop kernel 1.9e-7 (float summation order; the partition of terms per
// thread changes, so bit-exactness is not expected and not required).
//
// Why 8 consecutive elements is the right unit for EVERY K-quant type: each
// type's scale sub-block is 32 elements (Q4_K/Q5_K) or 16 (Q2_K/Q3_K/Q6_K),
// and 8 divides both -- so all 8 of a lane's elements always share one scale
// AND come from 8 consecutive payload bytes. Each mapping below was derived
// from, and is diffed against, its own dequant_*_block_coop sibling above.

// Q4_K / Q5_K: 32-element sub-blocks, is = element/32 = lane>>2.
__device__ inline void dequant_q4_K_lane8(const block_q4_K_cu* xb, int lane, float* w) {
    const float d = __half2float(xb->d), mn = __half2float(xb->dmin);
    int is = lane >> 2, chunk = is >> 1, hi = is & 1;
    uint8_t sc, m;
    get_scale_min_k4_d(is, xb->scales, &sc, &m);
    const float ds = d * sc, dm = mn * m;
    const uint8_t* q = xb->qs + chunk * 32 + (lane & 3) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t b = q[i];
        w[i] = ds * (float)(hi ? (b >> 4) : (b & 0xF)) - dm;
    }
}

__device__ inline void dequant_q5_K_lane8(const block_q5_K_cu* xb, int lane, float* w) {
    const float d = __half2float(xb->d), mn = __half2float(xb->dmin);
    int is = lane >> 2, chunk = is >> 1, hi = is & 1;
    uint8_t sc, m;
    get_scale_min_k4_d(is, xb->scales, &sc, &m);
    const float ds = d * sc, dm = mn * m;
    const uint8_t* q  = xb->qs + chunk * 32 + (lane & 3) * 8;
    const uint8_t* qh = xb->qh + (lane & 3) * 8;
    const uint8_t u = (uint8_t)(1 << is);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t b = q[i];
        int qv = (hi ? (b >> 4) : (b & 0xF)) + ((qh[i] & u) ? 16 : 0);
        w[i] = ds * (float)qv - dm;
    }
}

// Q2_K: 16-element scale sub-blocks -- the coop sibling picks scales[is] vs
// scales[is+1] on (l < 16), which for a lane's 8 elements is decided once by
// ((lane & 3) >= 2).
__device__ inline void dequant_q2_K_lane8(const block_q2_K_cu* xb, int lane, float* w) {
    const float d = __half2float(xb->d), mn = __half2float(xb->dmin);
    int n_idx = lane >> 4, j = (lane & 15) >> 2;
    int is = n_idx * 8 + j * 2 + (((lane & 3) >= 2) ? 1 : 0);
    int shift = j * 2;
    uint8_t sc = xb->scales[is];
    const float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
    const uint8_t* q = xb->qs + n_idx * 32 + (lane & 3) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        w[i] = dl * (float)((int8_t)((q[i] >> shift) & 3)) - ml;
}

// Q6_K: 16-element scale sub-blocks; `group` selects both which half of ql
// (low/high nibble) and which qh bit-pair, exactly as the coop sibling's
// four-way branch does -- expressed here as shifts so the 8-element loop
// stays branch-free.
__device__ inline void dequant_q6_K_lane8(const block_q6_K_cu* xb, int lane, float* w) {
    const float d = __half2float(xb->d);
    int n_idx = lane >> 4, group = (lane & 15) >> 2, is = (lane & 3) >> 1;
    const uint8_t* ql = xb->ql + n_idx * 64 + (group & 1) * 32 + (lane & 3) * 8;
    const uint8_t* qh = xb->qh + n_idx * 32 + (lane & 3) * 8;
    const float dsc = d * (float)xb->scales[n_idx * 8 + is + group * 2];
    const int lsh = (group >= 2) ? 4 : 0, hsh = group * 2;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qv = (int)((ql[i] >> lsh) & 0xF) | (int)(((qh[i] >> hsh) & 3) << 4);
        w[i] = dsc * (float)(qv - 32);
    }
}

// Q3_K: the coop sibling unpacks the 16-entry aux scale table ONCE into a
// block-wide __shared__ array (filled by tid 0, behind a __syncthreads).
// That cannot work here: each of the 8 warps now owns a DIFFERENT
// super-block, so one shared table cannot serve them. Each lane instead
// computes just the ONE aux word holding its own scale_idx -- ~8 ops rather
// than the full 15-op four-word unpack, amortized over 8 elements, and the
// block-wide barrier disappears entirely.
__device__ inline void dequant_q3_K_lane8(const block_q3_K_cu* xb, int lane, float* w) {
    const float d_all = __half2float(xb->d);
    int n_idx = lane >> 4, j = (lane & 15) >> 2;
    int scale_idx = n_idx * 8 + j * 2 + (((lane & 3) >= 2) ? 1 : 0);
    int shift = j * 2;
    const uint8_t mbit = (uint8_t)(1 << (n_idx * 4 + j));

    const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    const uint8_t* sb = xb->scales;
    uint32_t tmp = (uint32_t)sb[8] | ((uint32_t)sb[9] << 8) | ((uint32_t)sb[10] << 16) | ((uint32_t)sb[11] << 24);
    int wi = scale_idx >> 2;              // aux word 0..3
    int base = (wi & 1) ? 4 : 0;          // aux0/aux2 <- scales[0..3]; aux1/aux3 <- scales[4..7]
    uint32_t a = (uint32_t)sb[base+0] | ((uint32_t)sb[base+1] << 8) | ((uint32_t)sb[base+2] << 16) | ((uint32_t)sb[base+3] << 24);
    uint32_t auxw = (wi < 2) ? ((a & kmask2)         | (((tmp >> (wi * 2)) & kmask1) << 4))
                             : (((a >> 4) & kmask2)  | (((tmp >> (wi * 2)) & kmask1) << 4));
    int8_t scv = (int8_t)((auxw >> ((scale_idx & 3) * 8)) & 0xFF);
    const float dl = d_all * (float)(scv - 32);

    const uint8_t* q  = xb->qs + n_idx * 32 + (lane & 3) * 8;
    // NOT xb->hmask + n_idx*16 -- see dequant_q3_K_block_shared_scales' own
    // comment: ggml never advances the hmask pointer, `mbit` selects the
    // bit-plane instead.
    const uint8_t* hm = xb->hmask + (lane & 3) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        w[i] = dl * (float)((int8_t)((q[i] >> shift) & 3) - ((hm[i] & mbit) ? 0 : 4));
}

#define KQUANT_MATMUL_KERNEL_LANE8(NAME, BLOCKT, DEQUANT8) \
__global__ void NAME##_kquant_matmul_kernel_lane8( \
    float* __restrict__ y, const float* __restrict__ x, const BLOCKT* __restrict__ W, \
    int S, int I, int O) \
{ \
    int o = blockIdx.x, s = blockIdx.y, tid = threadIdx.x; \
    if (o >= O || s >= S) return; \
    int bpr = I / 256; \
    const BLOCKT* w_row = W + (size_t)o * bpr; \
    const float* x_row = x + (size_t)s * I; \
    int warp_id = tid >> 5, lane = tid & 31; \
    float acc = 0.0f; \
    for (int b = warp_id; b < bpr; b += 8) { \
        float wv[8]; \
        DEQUANT8(&w_row[b], lane, wv); \
        const float* xp = x_row + (size_t)b * 256 + lane * 8; \
        float4 x0 = *reinterpret_cast<const float4*>(xp); \
        float4 x1 = *reinterpret_cast<const float4*>(xp + 4); \
        acc += wv[0]*x0.x + wv[1]*x0.y + wv[2]*x0.z + wv[3]*x0.w \
             + wv[4]*x1.x + wv[5]*x1.y + wv[6]*x1.z + wv[7]*x1.w; \
    } \
    _Pragma("unroll") \
    for (int off = 16; off > 0; off /= 2) acc += __shfl_down_sync(0xffffffff, acc, off); \
    __shared__ float s_warp[8]; \
    if (lane == 0) s_warp[warp_id] = acc; \
    __syncthreads(); \
    if (warp_id == 0) { \
        float v = (lane < 8) ? s_warp[lane] : 0.0f; \
        _Pragma("unroll") \
        for (int off = 16; off > 0; off /= 2) v += __shfl_down_sync(0xffffffff, v, off); \
        if (lane == 0) y[(size_t)s * O + o] = v; \
    } \
}

KQUANT_MATMUL_KERNEL_LANE8(q2_K, block_q2_K_cu, dequant_q2_K_lane8)
KQUANT_MATMUL_KERNEL_LANE8(q3_K, block_q3_K_cu, dequant_q3_K_lane8)
KQUANT_MATMUL_KERNEL_LANE8(q4_K, block_q4_K_cu, dequant_q4_K_lane8)
KQUANT_MATMUL_KERNEL_LANE8(q5_K, block_q5_K_cu, dequant_q5_K_lane8)

// DeepSeek grouped output-A: one launch for all groups. blockIdx.y selects the
// group; the arithmetic per output row is exactly q5_K_kquant_matmul_kernel_lane8
// with S=1 (same block order, FMAs and reduction), only the weight and input
// bases advance per group, so results are bit-identical to one launch per group.
__global__ void q5_K_kquant_matmul_kernel_lane8_grouped(
    float* __restrict__ y, const float* __restrict__ x, const block_q5_K_cu* __restrict__ W,
    int I, int O, size_t group_stride_blocks)
{
    int o = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    if (o >= O) return;
    int bpr = I / 256;
    const block_q5_K_cu* w_row = W + (size_t)g * group_stride_blocks + (size_t)o * bpr;
    const float* x_row = x + (size_t)g * I;
    int warp_id = tid >> 5, lane = tid & 31;
    float acc = 0.0f;
    for (int b = warp_id; b < bpr; b += 8) {
        float wv[8];
        dequant_q5_K_lane8(&w_row[b], lane, wv);
        const float* xp = x_row + (size_t)b * 256 + lane * 8;
        float4 x0 = *reinterpret_cast<const float4*>(xp);
        float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
        acc += wv[0]*x0.x + wv[1]*x0.y + wv[2]*x0.z + wv[3]*x0.w
             + wv[4]*x1.x + wv[5]*x1.y + wv[6]*x1.z + wv[7]*x1.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off /= 2) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off /= 2) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) y[(size_t)g * O + o] = v;
    }
}
KQUANT_MATMUL_KERNEL_LANE8(q6_K, block_q6_K_cu, dequant_q6_K_lane8)

// DEPRECATED (2026-11-20): ggml MUL_MAT (MMVQ) runs these DeepSeek V4.1
// projections 1.6-2x faster (tests/dsv41_proj_kernel_bench.cu). Remove this
// kernel, its vector dequant and the reference launchers once the V4.1 decode
// graph uses ggml for its projections.
//
// Warp-per-row form of the Q5_K lane8 kernels (plain and grouped). The CTA
// kernel above gives each output row 8 warps; warp w accumulates super-blocks
// b = w, w+8, ... with the same 8-term expression per lane, reduces over its
// 32 lanes with a shuffle-down tree, and warp 0 reduces the 8 warp sums with a
// second shuffle-down tree (lanes 8..31 contribute 0). Here one warp owns the
// row and keeps the 8 per-warp accumulators itself: same expression, same
// per-accumulator super-block order, the same two trees, so every output is
// bit-identical (tests/kquant_lane8_rows_check.cu). Rows with bpr < 8 no
// longer leave warps idle, and a CTA covers 8 rows instead of one.
// dequant_q5_K_lane8 with the lane's 8 qs and 8 qh bytes read as one 8-byte
// load each (both are 8-byte aligned: block_q5_K is 176 bytes, qh sits at
// offset 16 and qs at 48). The per-element arithmetic is unchanged.
__device__ inline void dequant_q5_K_lane8_vec(const block_q5_K_cu* xb, int lane, float* w) {
    const float d = __half2float(xb->d), mn = __half2float(xb->dmin);
    int is = lane >> 2, chunk = is >> 1, hi = is & 1;
    uint8_t sc, m;
    get_scale_min_k4_d(is, xb->scales, &sc, &m);
    const float ds = d * sc, dm = mn * m;
    const uint2 qv2 = *reinterpret_cast<const uint2*>(xb->qs + chunk * 32 + (lane & 3) * 8);
    const uint2 hv2 = *reinterpret_cast<const uint2*>(xb->qh + (lane & 3) * 8);
    const uint8_t u = (uint8_t)(1 << is);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t b = (uint8_t)(((i < 4 ? qv2.x : qv2.y) >> (8 * (i & 3))) & 0xFF);
        const uint8_t h = (uint8_t)(((i < 4 ? hv2.x : hv2.y) >> (8 * (i & 3))) & 0xFF);
        int qv = (hi ? (b >> 4) : (b & 0xF)) + ((h & u) ? 16 : 0);
        w[i] = ds * (float)qv - dm;
    }
}

template <bool GROUPED>
__global__ void __launch_bounds__(256) q5_K_lane8_rows_kernel(
    float* __restrict__ y, const float* __restrict__ x, const block_q5_K_cu* __restrict__ W,
    int I, int O, size_t group_stride_blocks)
{
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int sg = blockIdx.y;  // token row (plain) or group (grouped)
    if (o >= O) return;
    const int bpr = I / 256;
    const block_q5_K_cu* w_row = W + (GROUPED ? (size_t)sg * group_stride_blocks : 0) + (size_t)o * bpr;
    const float* x_row = x + (size_t)sg * I;
    float acc[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) acc[w] = 0.0f;
    // Super-block b feeds accumulator b % 8, in ascending b: the same order
    // as warp (b % 8) of the CTA kernel, with 8 independent loads in flight.
    for (int b0 = 0; b0 < bpr; b0 += 8) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int b = b0 + w;
            if (b >= bpr) break;
            float wv[8];
            dequant_q5_K_lane8_vec(&w_row[b], lane, wv);
            const float* xp = x_row + (size_t)b * 256 + lane * 8;
            float4 x0 = *reinterpret_cast<const float4*>(xp);
            float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            acc[w] += wv[0]*x0.x + wv[1]*x0.y + wv[2]*x0.z + wv[3]*x0.w
                    + wv[4]*x1.x + wv[5]*x1.y + wv[6]*x1.z + wv[7]*x1.w;
        }
    }
    float mine = 0.0f;  // lane w (< 8) ends up holding warp w's sum
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        // Accumulators with no super-block stay +0.0f, the sum the CTA
        // kernel's idle warps contribute; their tree is skipped.
        if (w >= bpr) break;
        float a = acc[w];
        #pragma unroll
        for (int off = 16; off > 0; off /= 2) a += __shfl_down_sync(0xffffffff, a, off);
        const float pw = __shfl_sync(0xffffffff, a, 0);
        if (lane == w) mine = pw;
    }
    float v = (lane < 8) ? mine : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off /= 2) v += __shfl_down_sync(0xffffffff, v, off);
    if (lane == 0) y[(size_t)sg * O + o] = v;
}

// Gate for the lane8 path. Two real requirements, not style choices:
//   bpr >= 8  -- the loop strides super-blocks by 8 warps; with fewer than 8
//                super-blocks some warps contribute nothing (still correct,
//                but the coop kernel is the better shape at that size).
//   I % 4     -- the float4 activation loads need 16-byte alignment. Within
//                a row, b*256 + lane*8 is always a multiple of 8 floats, so
//                alignment reduces to the row base x + s*I. cudaMalloc's base
//                is heavily aligned, so this holds iff I is a multiple of 4.
//                cuda/q8_0_matmul.cu carries a comment about a real Xid 13
//                "Misaligned Address" GPU exception from exactly this class
//                of bug -- hence an explicit gate rather than an assumption.
// Use lane8 when its shape and alignment preconditions hold.
static inline bool kquant_lane8_ok(int I) {
    return (I / 256) >= 8 && (I % 4) == 0;
}

// DeepSeek grouped output-A uses the native AVX-512 dot as its numerical
// reference. A different reduction tree can flip a nearly tied router choice
// several layers later. Each 16-lane group reproduces that dot's four FMA
// accumulators and 8/4/2/1 horizontal reduction, while reading Q2_K weights
// directly from the persistent device pool. Eight output rows share a block.
__global__ void q2_K_grouped_dot_f32_kernel(
    float* __restrict__ y, const float* __restrict__ x,
    const uint8_t* __restrict__ weights, size_t group_stride_bytes,
    int group_in, int rank, size_t x_token_stride, size_t x_group_stride,
    size_t y_token_stride, size_t y_group_stride) {
    const int row = blockIdx.x * 8 + threadIdx.x / 16;
    const int group = blockIdx.y;
    const int token = blockIdx.z;
    if (row >= rank) return;
    const int lane = threadIdx.x % 16;
    const unsigned mask = __activemask();
    const auto* w = reinterpret_cast<const block_q2_K_cu*>(
        weights + (size_t)group * group_stride_bytes) +
        (size_t)row * (group_in / 256);
    const float* input = x + token * x_token_stride + group * x_group_stride;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = 0; i < group_in; i += 64) {
        const auto* block = w + i / 256;
        const int offset = i % 256 + lane;
        a0 = __fmaf_rn(input[i + lane],
                       dequant_q2_K_block_coop(block, offset), a0);
        a1 = __fmaf_rn(input[i + lane + 16],
                       dequant_q2_K_block_coop(block, offset + 16), a1);
        a2 = __fmaf_rn(input[i + lane + 32],
                       dequant_q2_K_block_coop(block, offset + 32), a2);
        a3 = __fmaf_rn(input[i + lane + 48],
                       dequant_q2_K_block_coop(block, offset + 48), a3);
    }
    float sum = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
    #pragma unroll
    for (int offset = 8; offset > 0; offset /= 2)
        sum = __fadd_rn(sum, __shfl_down_sync(mask, sum, offset, 16));
    if (lane == 0) y[token * y_token_stride + group * y_group_stride + row] = sum;
}

extern "C" void launch_q2_K_grouped_dot_f32_batch(
    float* y, const float* x, const void* weights, size_t group_stride_bytes,
    int groups, int rank, int group_in, int tokens, cudaStream_t stream) {
    q2_K_grouped_dot_f32_kernel<<<dim3((rank + 7) / 8, groups, tokens), 128, 0, stream>>>(
        y, x, static_cast<const uint8_t*>(weights), group_stride_bytes,
        group_in, rank, (size_t)groups * group_in, group_in,
        (size_t)groups * rank, rank);
}

extern "C" void launch_q2_K_grouped_dot_f32(
    float* y, const float* x, const void* weights, size_t group_stride_bytes,
    int groups, int rank, int group_in, cudaStream_t stream) {
    launch_q2_K_grouped_dot_f32_batch(y, x, weights, group_stride_bytes,
                                    groups, rank, group_in, 1, stream);
}

extern "C" void launch_q2_K_matmul_stream(float* y, const float* x,
                                             const void* w, int S, int I,
                                             int O, cudaStream_t stream) {
    if (kquant_lane8_ok(I))
        q2_K_kquant_matmul_kernel_lane8<<<dim3(O, S), 256, 0, stream>>>(
            y, x, (const block_q2_K_cu*)w, S, I, O);
    else
        q2_K_kquant_matmul_kernel<<<dim3(O, S), 256, 0, stream>>>(
            y, x, (const block_q2_K_cu*)w, S, I, O);
}
extern "C" void launch_q2_K_matmul(float* y, const float* x, const void* w,
                                     int S, int I, int O) {
    launch_q2_K_matmul_stream(y, x, w, S, I, O, nullptr);
}
extern "C" void launch_q3_K_matmul_stream(float* y, const float* x, const void* w,
                                            int S, int I, int O, cudaStream_t stream) {
    if (kquant_lane8_ok(I))
        q3_K_kquant_matmul_kernel_lane8<<<dim3(O, S), 256, 0, stream>>>(y, x, (const block_q3_K_cu*)w, S, I, O);
    else
        q3_K_kquant_matmul_kernel<<<dim3(O, S), 256, 0, stream>>>(y, x, (const block_q3_K_cu*)w, S, I, O);
}
extern "C" void launch_q3_K_matmul(float* y, const float* x, const void* w, int S, int I, int O) {
    launch_q3_K_matmul_stream(y, x, w, S, I, O, nullptr);
}
extern "C" void launch_q4_K_matmul_stream(float* y, const float* x, const void* w, int S, int I, int O,
                                          cudaStream_t stream) {
    if (kquant_lane8_ok(I))
        q4_K_kquant_matmul_kernel_lane8<<<dim3(O, S), 256, 0, stream>>>(y, x, (const block_q4_K_cu*)w, S, I, O);
    else
        q4_K_kquant_matmul_kernel<<<dim3(O, S), 256, 0, stream>>>(y, x, (const block_q4_K_cu*)w, S, I, O);
}
extern "C" void launch_q4_K_matmul(float* y, const float* x, const void* w, int S, int I, int O) {
    launch_q4_K_matmul_stream(y, x, w, S, I, O, nullptr);
}
// Returns false when the shape does not take the lane8 kernel (caller loops per group).
extern "C" bool launch_q5_K_matmul_grouped_stream(float* y, const float* x, const void* w,
                                                  int groups, size_t group_stride_bytes, int I, int O,
                                                  cudaStream_t stream) {
    if (!(kquant_lane8_ok(I) || ((I / 256) >= 4 && (I % 4) == 0))) return false;
    if (group_stride_bytes % sizeof(block_q5_K_cu) != 0 || groups <= 0) return false;
    q5_K_lane8_rows_kernel<true><<<dim3((O + 7) / 8, groups), 256, 0, stream>>>(
        y, x, (const block_q5_K_cu*)w, I, O, group_stride_bytes / sizeof(block_q5_K_cu));
    return true;
}
extern "C" bool launch_q5_K_matmul_grouped(float* y, const float* x, const void* w,
                                           int groups, size_t group_stride_bytes, int I, int O) {
    return launch_q5_K_matmul_grouped_stream(y, x, w, groups, group_stride_bytes, I, O, nullptr);
}
extern "C" void launch_q5_K_matmul_stream(float* y, const float* x, const void* w, int S, int I, int O,
                                          cudaStream_t stream) {
    // Q5_K also takes the lane8 kernel for 4-7 blocks per row (DeepSeek attn_q_b,
    // I=1024: the per-element kernel ran 250 us/call at ~10% of memory bandwidth,
    // nsys 2026-11-07). Different reduction tree than the per-element kernel.
    if (kquant_lane8_ok(I) || ((I / 256) >= 4 && (I % 4) == 0))
        q5_K_lane8_rows_kernel<false><<<dim3((O + 7) / 8, S), 256, 0, stream>>>(y, x, (const block_q5_K_cu*)w, I, O, 0);
    else
        q5_K_kquant_matmul_kernel<<<dim3(O, S), 256, 0, stream>>>(y, x, (const block_q5_K_cu*)w, S, I, O);
}
extern "C" void launch_q5_K_matmul(float* y, const float* x, const void* w, int S, int I, int O) {
    launch_q5_K_matmul_stream(y, x, w, S, I, O, nullptr);
}
extern "C" void launch_q6_K_matmul_stream(float* y, const float* x, const void* w, int S, int I, int O,
                                          cudaStream_t stream) {
    if (kquant_lane8_ok(I))
        q6_K_kquant_matmul_kernel_lane8<<<dim3(O, S), 256, 0, stream>>>(y, x, (const block_q6_K_cu*)w, S, I, O);
    else
        q6_K_kquant_matmul_kernel<<<dim3(O, S), 256, 0, stream>>>(y, x, (const block_q6_K_cu*)w, S, I, O);
}
extern "C" void launch_q6_K_matmul(float* y, const float* x, const void* w, int S, int I, int O) {
    launch_q6_K_matmul_stream(y, x, w, S, I, O, nullptr);
}

#if defined(ZEROMOE_USE_GGML_CUDA)
#include "ggml.h"
#include <atomic>
#include <climits>

// The optional backend hook supplies stream-ordered native F32 operations to
// GGML. It is absent from ordinary GGML builds, which remain fully supported.
using ZeroMoEF32QuantHook = bool (*)(const ggml_tensor *, const ggml_tensor *,
                                       const ggml_tensor *, ggml_tensor *, void *, bool);
extern "C" void ggml_cuda_set_f32_quant_matmul_hook(ZeroMoEF32QuantHook)
    __attribute__((weak));
static std::atomic<uint64_t> f32_quant_graph_launches{0};

// The reduction and dequantization order matches the existing native kernel.
// Only the weight base and source/output row are indirect. No weight staging,
// conversion buffer, or host route-table readback is involved.
template<int Q, bool Lane8>
__global__ void native_f32_matmul_id(
    float *y, const float *x, const uint8_t *weights, const uint8_t *ids,
    int I, int O, int experts, int input_routes, size_t weight_stride,
    size_t x_token_stride, size_t x_route_stride,
    size_t y_token_stride, size_t y_route_stride,
    size_t id_token_stride, size_t id_route_stride) {
    const int row = blockIdx.x, token = blockIdx.y, route = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int expert = *reinterpret_cast<const int32_t *>(
        ids + token * id_token_stride + route * id_route_stride);
    float *out = y + token * y_token_stride + route * y_route_stride + row;
    if (expert < 0 || expert >= experts) {
        if (!tid) *out = expert < 0 ? 0.0f : nanf("");
        return;
    }
    const int bpr = I / 256;
    constexpr int block_bytes = Q == 2 ? sizeof(block_q2_K_cu) : sizeof(block_q3_K_cu);
    const uint8_t *wrow = weights + expert * weight_stride + (size_t)row * bpr * block_bytes;
    const float *input = x + token * x_token_stride + (route % input_routes) * x_route_stride;
    float acc = 0.0f;
    __shared__ int8_t scales[16];
    if constexpr (Lane8) {
        for (int b = warp; b < bpr; b += 8) {
            float wv[8];
            if constexpr (Q == 2) dequant_q2_K_lane8(reinterpret_cast<const block_q2_K_cu *>(wrow) + b, lane, wv);
            else dequant_q3_K_lane8(reinterpret_cast<const block_q3_K_cu *>(wrow) + b, lane, wv);
            const float *xp = input + (size_t)b * 256 + lane * 8;
            float4 x0 = *reinterpret_cast<const float4 *>(xp);
            float4 x1 = *reinterpret_cast<const float4 *>(xp + 4);
            acc += wv[0]*x0.x + wv[1]*x0.y + wv[2]*x0.z + wv[3]*x0.w
                 + wv[4]*x1.x + wv[5]*x1.y + wv[6]*x1.z + wv[7]*x1.w;
        }
    } else {
        for (int b = 0; b < bpr; ++b) {
            float wv;
            if constexpr (Q == 2) wv = dequant_q2_K_block_coop(reinterpret_cast<const block_q2_K_cu *>(wrow) + b, tid);
            else wv = dequant_q3_K_block_shared_scales(reinterpret_cast<const block_q3_K_cu *>(wrow) + b, tid, scales);
            acc += input[b * 256 + tid] * wv;
            if constexpr (Q == 3) __syncthreads();
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off /= 2) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float partial[8];
    if (lane == 0) partial[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float value = lane < 8 ? partial[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off /= 2) value += __shfl_down_sync(0xffffffff, value, off);
        if (!lane) *out = value;
    }
}

static bool native_f32_quant_hook(const ggml_tensor *w, const ggml_tensor *x,
                                  const ggml_tensor *ids, ggml_tensor *y,
                                  void *opaque_stream, bool execute) {
    if (!w || !x || !y || (w->type != GGML_TYPE_Q2_K && w->type != GGML_TYPE_Q3_K) ||
        x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        w->ne[0] <= 0 || w->ne[0] > INT_MAX || w->ne[1] <= 0 || w->ne[1] > INT_MAX ||
        w->ne[0] % 256 || x->nb[0] != sizeof(float) || y->nb[0] != sizeof(float))
        return false;
    const int I = int(w->ne[0]), O = int(w->ne[1]);
    const size_t row = (size_t)(I / 256) * (w->type == GGML_TYPE_Q2_K ? 84 : 110);
    if (w->nb[1] != row || x->ne[0] != I || y->ne[0] != O) return false;
    const auto stream = static_cast<cudaStream_t>(opaque_stream);
    if (ids) {
        if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->ne[0] <= 0 || ids->ne[0] > 65535 || ids->ne[1] <= 0 || ids->ne[1] > 65535 ||
            w->ne[2] > INT_MAX || w->ne[3] != 1 ||
            (x->ne[1] != 1 && x->ne[1] != ids->ne[0]) ||
            x->ne[2] != ids->ne[1] || x->ne[3] != 1 ||
            y->ne[1] != ids->ne[0] || y->ne[2] != ids->ne[1] || y->ne[3] != 1)
            return false;
        if (!execute) return true;
        dim3 grid(O, int(ids->ne[1]), int(ids->ne[0]));
        #define LAUNCH_NATIVE_ID(Q, L) native_f32_matmul_id<Q,L><<<grid,256,0,stream>>>( \
            static_cast<float *>(y->data), static_cast<const float *>(x->data), \
            static_cast<const uint8_t *>(w->data), static_cast<const uint8_t *>(ids->data), \
            I, O, int(w->ne[2]), int(x->ne[1]), w->nb[2], x->nb[2]/4, x->nb[1]/4, \
            y->nb[2]/4, y->nb[1]/4, ids->nb[1], ids->nb[0])
        if (w->type == GGML_TYPE_Q2_K) {
            if (kquant_lane8_ok(I)) { LAUNCH_NATIVE_ID(2,true); }
            else { LAUNCH_NATIVE_ID(2,false); }
        } else {
            if (kquant_lane8_ok(I)) { LAUNCH_NATIVE_ID(3,true); }
            else { LAUNCH_NATIVE_ID(3,false); }
        }
        #undef LAUNCH_NATIVE_ID
    } else if (w->ne[2] == 1 && w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
               x->ne[1] > 0 && x->ne[1] <= 65535 && y->ne[1] == x->ne[1] &&
               x->nb[1] == (size_t)I * 4 && y->nb[1] == (size_t)O * 4) {
        if (!execute) return true;
        if (w->type == GGML_TYPE_Q2_K)
            launch_q2_K_matmul_stream(static_cast<float *>(y->data), static_cast<const float *>(x->data), w->data, int(x->ne[1]), I, O, stream);
        else launch_q3_K_matmul_stream(static_cast<float *>(y->data), static_cast<const float *>(x->data), w->data, int(x->ne[1]), I, O, stream);
    } else if (w->type == GGML_TYPE_Q2_K && w->ne[3] == 1 &&
               w->ne[2] > 1 && w->ne[2] <= 65535 && x->ne[2] == w->ne[2] &&
               x->ne[3] == 1 && x->ne[1] > 0 && x->ne[1] <= 65535 &&
               y->ne[1] == x->ne[1] && y->ne[2] == w->ne[2] && y->ne[3] == 1) {
        if (!execute) return true;
        q2_K_grouped_dot_f32_kernel<<<dim3((O+7)/8, int(w->ne[2]), int(x->ne[1])),128,0,stream>>>(
            static_cast<float *>(y->data), static_cast<const float *>(x->data),
            static_cast<const uint8_t *>(w->data), w->nb[2], I, O,
            x->nb[1]/4, x->nb[2]/4, y->nb[1]/4, y->nb[2]/4);
    } else return false;
    f32_quant_graph_launches.fetch_add(1, std::memory_order_relaxed);
    return cudaPeekAtLastError() == cudaSuccess;
}
extern "C" bool zeromoe_install_f32_quant_graph_hook() {
    if (!ggml_cuda_set_f32_quant_matmul_hook) return false;
    ggml_cuda_set_f32_quant_matmul_hook(native_f32_quant_hook);
    return true;
}
extern "C" uint64_t zeromoe_f32_quant_graph_launches() {
    return f32_quant_graph_launches.load(std::memory_order_relaxed);
}
#endif

// Reference launchers for the bitwise check of q5_K_lane8_rows_kernel.
extern "C" void launch_q5_K_lane8_cta_reference(float* y, const float* x, const void* w, int S, int I, int O,
                                                cudaStream_t stream) {
    q5_K_kquant_matmul_kernel_lane8<<<dim3(O, S), 256, 0, stream>>>(y, x, (const block_q5_K_cu*)w, S, I, O);
}
extern "C" void launch_q5_K_lane8_grouped_cta_reference(float* y, const float* x, const void* w, int groups,
                                                        size_t group_stride_bytes, int I, int O, cudaStream_t stream) {
    q5_K_kquant_matmul_kernel_lane8_grouped<<<dim3(O, groups), 256, 0, stream>>>(
        y, x, (const block_q5_K_cu*)w, I, O, group_stride_bytes / sizeof(block_q5_K_cu));
}
