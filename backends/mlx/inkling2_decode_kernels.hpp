// Generated from the Apache-2.0 oMLX Inkling 2 decode-attention kernels.
#pragma once

namespace zeromoe::mlx::metal_src {

inline constexpr const char *kPart = R"INKLING(
    constexpr int BK = 16;
    constexpr int NT = NSG * 32;
    constexpr float LOG2E = 1.4426950408889634f;
    // Fixed-trip fragment loops are unrolled in full, as in _FLASH_SOURCE.
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const int chunk = threadgroup_position_in_grid.x;
    const int gy = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int L = dims[0];
    const int S = RAGGED ? dims[1] - dims[3 + int(threadgroups_per_grid.z) + b] : dims[1];
    const int NS = dims[2];
    const int lp = dims[3 + b];
    const int pos = gy % L;
    const int hk = gy / L;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    // The G query heads of this KV head are the rows of the tile.
    const int g = int(sg) * 8 + fm;
    const bool row_ok = g < G;
    const int h = hk * G + (row_ok ? g : 0);
    // Slots count back from utop. Full-attention rows put it a multiple of
    // CHUNK above the newest real key, so tiles sit on absolute key positions
    // and a verify row is tiled exactly as the decode step of its token.
    // Windowed rows count from their own key: their cache drops old keys.
    const int a = S - L + pos;
    const int ua = a - lp;
    const int utop = WINDOW > 0 ? ua + 1 : ((max(S - 1 - lp, 0)) / CHUNK + 1) * CHUNK;
    const int shift = utop - 1 - ua;
    const int e_lo = utop - (S - lp);
    const int ulo = WINDOW > 0 ? max(0, ua - WINDOW + 1) : 0;
    const int row_end = utop - ulo;
    const int d_begin = chunk * CHUNK;
    const int d_end = ua < 0 ? d_begin : min(d_begin + CHUNK, row_end);
    const int d_start = max(d_begin, max(e_lo, 0) / BK * BK);
    const float qscale = scale[0] * LOG2E;

    // As in the prefill kernel: tiles staged in half (exact for FP16 and for
    // the BF16 values attention sees), K transposed, both padded.
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;
    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 Qf[D / 8];
    #pragma clang loop unroll(full)
    for (int db = 0; db < D / 8; ++db) {
        float2 qv = float2(0.0f);
        if (row_ok) {
            const device T* qp = q + b * q_strides[0] + h * q_strides[1]
                + pos * q_strides[2] + (db * 8 + fn) * q_strides[3];
            qv = float2(float(qp[0]), float(qp[q_strides[3]]));
        }
        Qf[db].thread_elements()[0] = half(qv.x);
        Qf[db].thread_elements()[1] = half(qv.y);
    }
    simdgroup_float8x8 Of[D / 8];
    #pragma clang loop unroll(full)
    for (int db = 0; db < D / 8; ++db) {
        Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = 0.0f;
    float l = 0.0f;
    const device T* relp = rel + ((size_t)(b * L + pos) * HQ + h) * R;
    const device T* kb_ptr = k + b * k_strides[0] + hk * k_strides[1];
    const device T* vb_ptr = v + b * v_strides[0] + hk * v_strides[1];
    // The vector load reads 16 bytes at a 16-byte address: a view whose rows
    // or base sit elsewhere takes the scalar loop.
    const bool vec_kv = k_strides[3] == 1 && v_strides[3] == 1
        && (k_strides[2] & 7) == 0 && (v_strides[2] & 7) == 0
        && (uintptr_t(kb_ptr) & 15) == 0 && (uintptr_t(vb_ptr) & 15) == 0;

    // Slot r of a tile is the key at distance d0 + r.
    for (int d0 = d_start; d0 < d_end; d0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vec_kv) {
            for (int c = tid; c < BK * D / 8; c += NT) {
                const int r = c / (D / 8);
                const int col = (c % (D / 8)) * 8;
                uint4 kw = uint4(0);
                uint4 vw = uint4(0);
                if (d0 + r < d_end && d0 + r >= e_lo) {
                    const int key = lp + utop - 1 - d0 - r;
                    kw = *(const device uint4*)(kb_ptr + key * k_strides[2] + col);
                    vw = *(const device uint4*)(vb_ptr + key * v_strides[2] + col);
                }
                threadgroup half* kd = Ks + col * LDK + r;
                threadgroup half* vd = Vs + r * LDV + col;
                if (IS_BF16) {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        kd[(2 * j) * LDK] = half(as_type<float>(kw[j] << 16));
                        kd[(2 * j + 1) * LDK] = half(as_type<float>(kw[j] & 0xFFFF0000u));
                        vd[2 * j] = half(as_type<float>(vw[j] << 16));
                        vd[2 * j + 1] = half(as_type<float>(vw[j] & 0xFFFF0000u));
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        const half2 k2 = as_type<half2>(kw[j]);
                        const half2 v2 = as_type<half2>(vw[j]);
                        kd[(2 * j) * LDK] = k2.x;
                        kd[(2 * j + 1) * LDK] = k2.y;
                        vd[2 * j] = v2.x;
                        vd[2 * j + 1] = v2.y;
                    }
                }
            }
        } else {
            for (int c = tid; c < BK * D; c += NT) {
                const int r = c / D;
                const int col = c % D;
                float kv = 0.0f;
                float vv = 0.0f;
                if (d0 + r < d_end && d0 + r >= e_lo) {
                    const int key = lp + utop - 1 - d0 - r;
                    kv = float(kb_ptr[key * k_strides[2] + col * k_strides[3]]);
                    vv = float(vb_ptr[key * v_strides[2] + col * v_strides[3]]);
                }
                Ks[col * LDK + r] = half(kv);
                Vs[r * LDV + col] = half(vv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) * 8 >= G) {
            continue;
        }

        simdgroup_float8x8 Sf[BK / 8];
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 Kt;
                simdgroup_load(Kt, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
            }
        }

        // A tile may hold no key this row sees; rmax then stays -FLT_MAX and
        // the tile leaves m, l and O unchanged.
        float sc[BK / 4];
        float rmax = -FLT_MAX;
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            #pragma clang loop unroll(full)
            for (int e = 0; e < 2; ++e) {
                const int dd = d0 + kb * 8 + fn + e;
                const int d = dd - shift;
                float s = Sf[kb].thread_elements()[e] * qscale;
                if (d >= 0 && d < R) {
                    s += float(relp[d]) * LOG2E;
                }
                sc[kb * 2 + e] = s;
                if (dd < row_end && d >= 0 && (WINDOW == 0 || d < WINDOW)) {
                    rmax = max(rmax, s);
                }
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));
        const bool first = d0 == d_start;
        const float m_new = first ? rmax : max(m, rmax);
        const float factor = first ? 0.0f : precise::exp2(m - m_new);
        float rsum = 0.0f;
        simdgroup_half8x8 Pf[BK / 8];
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            #pragma clang loop unroll(full)
            for (int e = 0; e < 2; ++e) {
                const int dd = d0 + kb * 8 + fn + e;
                const int d = dd - shift;
                const float p = (dd < row_end && d >= 0 && (WINDOW == 0 || d < WINDOW))
                    ? precise::exp2(sc[kb * 2 + e] - m_new) : 0.0f;
                Pf[kb].thread_elements()[e] = half(p);
                rsum += p;
            }
        }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l = l * factor + rsum;
        m = m_new;
        #pragma clang loop unroll(full)
        for (int db = 0; db < D / 8; ++db) {
            Of[db].thread_elements()[0] *= factor;
            Of[db].thread_elements()[1] *= factor;
            #pragma clang loop unroll(full)
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
            }
        }
    }

    if (row_ok) {
        // A chunk past the query's keys leaves l == 0 and is skipped.
        const size_t slot = (((size_t)b * HQ + h) * L + pos) * NS + chunk;
        if (fn == 0) {
            part_m[slot] = m;
            part_l[slot] = l;
        }
        device float* op = part_o + slot * D;
        #pragma clang loop unroll(full)
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = Of[db].thread_elements()[0];
            op[db * 8 + fn + 1] = Of[db].thread_elements()[1];
        }
    }
)INKLING";

inline constexpr const char *kRows = R"INKLING(
    constexpr int BK = 16;
    constexpr int NT = NSG * 32;
    constexpr float LOG2E = 1.4426950408889634f;
    // Fixed-trip fragment loops are unrolled in full, as in _FLASH_SOURCE.
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const int chunk = threadgroup_position_in_grid.x;
    const int gy = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int L = dims[0];
    const int S = RAGGED ? dims[1] - dims[3 + int(threadgroups_per_grid.z) + b] : dims[1];
    const int NS = dims[2];
    const int lp = dims[3 + b];
    const int blocks = int(threadgroups_per_grid.y) / (HQ / G);
    const int hk = gy / blocks;
    const int r0 = gy % blocks * NSG * 8;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    // Rows of the tile are (position, head) pairs of this KV head.
    const int rr = r0 + int(sg) * 8 + fm;
    const bool row_ok = rr < L * G;
    const int pos = row_ok ? rr / G : 0;
    const int g = row_ok ? rr % G : 0;
    const int h = hk * G + g;
    // Slots count back from utop. Full-attention rows put it a multiple of
    // CHUNK above the newest real key, so tiles sit on absolute key positions
    // and a verify row is tiled exactly as the decode step of its token.
    // Windowed rows count from their own key: their cache drops old keys.
    const int a = S - L + pos;
    const int ua = a - lp;
    const int utop = WINDOW > 0 ? ua + 1 : ((max(S - 1 - lp, 0)) / CHUNK + 1) * CHUNK;
    const int shift = utop - 1 - ua;
    const int e_lo = utop - (S - lp);
    const int ulo = WINDOW > 0 ? max(0, ua - WINDOW + 1) : 0;
    const int row_end = utop - ulo;
    const int d_begin = chunk * CHUNK;
    const int d_end = ua < 0 ? d_begin : min(d_begin + CHUNK, row_end);
    const int d_start = max(d_begin, max(e_lo, 0) / BK * BK);
    const float qscale = scale[0] * LOG2E;

    // As in the prefill kernel: tiles staged in half (exact for FP16 and for
    // the BF16 values attention sees), K transposed, both padded.
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;
    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 Qf[D / 8];
    #pragma clang loop unroll(full)
    for (int db = 0; db < D / 8; ++db) {
        float2 qv = float2(0.0f);
        if (row_ok) {
            const device T* qp = q + b * q_strides[0] + h * q_strides[1]
                + pos * q_strides[2] + (db * 8 + fn) * q_strides[3];
            qv = float2(float(qp[0]), float(qp[q_strides[3]]));
        }
        Qf[db].thread_elements()[0] = half(qv.x);
        Qf[db].thread_elements()[1] = half(qv.y);
    }
    simdgroup_float8x8 Of[D / 8];
    #pragma clang loop unroll(full)
    for (int db = 0; db < D / 8; ++db) {
        Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = 0.0f;
    float l = 0.0f;
    const device T* relp = rel + ((size_t)(b * L + pos) * HQ + h) * R;
    const device T* kb_ptr = k + b * k_strides[0] + hk * k_strides[1];
    const device T* vb_ptr = v + b * v_strides[0] + hk * v_strides[1];
    // The vector load reads 16 bytes at a 16-byte address: a view whose rows
    // or base sit elsewhere takes the scalar loop.
    const bool vec_kv = k_strides[3] == 1 && v_strides[3] == 1
        && (k_strides[2] & 7) == 0 && (v_strides[2] & 7) == 0
        && (uintptr_t(kb_ptr) & 15) == 0 && (uintptr_t(vb_ptr) & 15) == 0;

    // Slot r of a tile is the key at distance d0 + r.
    for (int d0 = d_start; d0 < d_end; d0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vec_kv) {
            for (int c = tid; c < BK * D / 8; c += NT) {
                const int r = c / (D / 8);
                const int col = (c % (D / 8)) * 8;
                uint4 kw = uint4(0);
                uint4 vw = uint4(0);
                if (d0 + r < d_end && d0 + r >= e_lo) {
                    const int key = lp + utop - 1 - d0 - r;
                    kw = *(const device uint4*)(kb_ptr + key * k_strides[2] + col);
                    vw = *(const device uint4*)(vb_ptr + key * v_strides[2] + col);
                }
                threadgroup half* kd = Ks + col * LDK + r;
                threadgroup half* vd = Vs + r * LDV + col;
                if (IS_BF16) {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        kd[(2 * j) * LDK] = half(as_type<float>(kw[j] << 16));
                        kd[(2 * j + 1) * LDK] = half(as_type<float>(kw[j] & 0xFFFF0000u));
                        vd[2 * j] = half(as_type<float>(vw[j] << 16));
                        vd[2 * j + 1] = half(as_type<float>(vw[j] & 0xFFFF0000u));
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        const half2 k2 = as_type<half2>(kw[j]);
                        const half2 v2 = as_type<half2>(vw[j]);
                        kd[(2 * j) * LDK] = k2.x;
                        kd[(2 * j + 1) * LDK] = k2.y;
                        vd[2 * j] = v2.x;
                        vd[2 * j + 1] = v2.y;
                    }
                }
            }
        } else {
            for (int c = tid; c < BK * D; c += NT) {
                const int r = c / D;
                const int col = c % D;
                float kv = 0.0f;
                float vv = 0.0f;
                if (d0 + r < d_end && d0 + r >= e_lo) {
                    const int key = lp + utop - 1 - d0 - r;
                    kv = float(kb_ptr[key * k_strides[2] + col * k_strides[3]]);
                    vv = float(vb_ptr[key * v_strides[2] + col * v_strides[3]]);
                }
                Ks[col * LDK + r] = half(kv);
                Vs[r * LDV + col] = half(vv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (r0 + int(sg) * 8 >= L * G) {
            continue;
        }

        simdgroup_float8x8 Sf[BK / 8];
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 Kt;
                simdgroup_load(Kt, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
            }
        }

        // A tile may hold no key this row sees; rmax then stays -FLT_MAX and
        // the tile leaves m, l and O unchanged.
        float sc[BK / 4];
        float rmax = -FLT_MAX;
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            #pragma clang loop unroll(full)
            for (int e = 0; e < 2; ++e) {
                const int dd = d0 + kb * 8 + fn + e;
                const int d = dd - shift;
                float s = Sf[kb].thread_elements()[e] * qscale;
                if (d >= 0 && d < R) {
                    s += float(relp[d]) * LOG2E;
                }
                sc[kb * 2 + e] = s;
                if (dd < row_end && d >= 0 && (WINDOW == 0 || d < WINDOW)) {
                    rmax = max(rmax, s);
                }
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));
        const bool first = d0 == d_start;
        const float m_new = first ? rmax : max(m, rmax);
        const float factor = first ? 0.0f : precise::exp2(m - m_new);
        float rsum = 0.0f;
        simdgroup_half8x8 Pf[BK / 8];
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            #pragma clang loop unroll(full)
            for (int e = 0; e < 2; ++e) {
                const int dd = d0 + kb * 8 + fn + e;
                const int d = dd - shift;
                const float p = (dd < row_end && d >= 0 && (WINDOW == 0 || d < WINDOW))
                    ? precise::exp2(sc[kb * 2 + e] - m_new) : 0.0f;
                Pf[kb].thread_elements()[e] = half(p);
                rsum += p;
            }
        }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l = l * factor + rsum;
        m = m_new;
        #pragma clang loop unroll(full)
        for (int db = 0; db < D / 8; ++db) {
            Of[db].thread_elements()[0] *= factor;
            Of[db].thread_elements()[1] *= factor;
            #pragma clang loop unroll(full)
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
            }
        }
    }

    if (row_ok) {
        // A chunk past the query's keys leaves l == 0 and is skipped.
        const size_t slot = (((size_t)b * HQ + h) * L + pos) * NS + chunk;
        if (fn == 0) {
            part_m[slot] = m;
            part_l[slot] = l;
        }
        device float* op = part_o + slot * D;
        #pragma clang loop unroll(full)
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = Of[db].thread_elements()[0];
            op[db * 8 + fn + 1] = Of[db].thread_elements()[1];
        }
    }
)INKLING";

inline constexpr const char *kWindowRows = R"INKLING(
    constexpr int BK = 16;
    constexpr int NT = NSG * 32;
    constexpr float LOG2E = 1.4426950408889634f;
    // Fixed-trip fragment loops are unrolled in full, as in _FLASH_SOURCE.
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const int chunk = threadgroup_position_in_grid.x;
    const int gy = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int L = dims[0];
    const int S = RAGGED ? dims[1] - dims[3 + int(threadgroups_per_grid.z) + b] : dims[1];
    const int NS = dims[2];
    const int lp = dims[3 + b];
    const int hk = gy;
    const int pos = min(int(sg), L - 1);
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    // The G query heads of this KV head are the rows of the tile.
    const int g = fm;
    const bool row_ok = g < G && int(sg) < L;
    const int h = hk * G + (row_ok ? g : 0);
    // Slots count back from utop. Full-attention rows put it a multiple of
    // CHUNK above the newest real key, so tiles sit on absolute key positions
    // and a verify row is tiled exactly as the decode step of its token.
    // Windowed rows count from their own key: their cache drops old keys.
    const int a = S - L + pos;
    const int ua = a - lp;
    const int utop = WINDOW > 0 ? ua + 1 : ((max(S - 1 - lp, 0)) / CHUNK + 1) * CHUNK;
    const int shift = utop - 1 - ua;
    const int e_lo = utop - (S - lp);
    const int ulo = WINDOW > 0 ? max(0, ua - WINDOW + 1) : 0;
    const int row_end = utop - ulo;
    const int d_begin = chunk * CHUNK;
    const int lag = L - 1 - pos;
    const int d_end = S - lp <= 0 ? d_begin : min(d_begin + CHUNK, min(S - lp, WINDOW));
    const int d_start = max(d_begin, max(e_lo, 0) / BK * BK);
    const float qscale = scale[0] * LOG2E;

    // As in the prefill kernel: tiles staged in half (exact for FP16 and for
    // the BF16 values attention sees), K transposed, both padded.
    constexpr int LDK = BK + 16;
    constexpr int LDV = D + 8;
    threadgroup half Ks[D * LDK];
    threadgroup half Vs[(BK + 7) * LDV];

    simdgroup_half8x8 Qf[D / 8];
    #pragma clang loop unroll(full)
    for (int db = 0; db < D / 8; ++db) {
        float2 qv = float2(0.0f);
        if (row_ok) {
            const device T* qp = q + b * q_strides[0] + h * q_strides[1]
                + pos * q_strides[2] + (db * 8 + fn) * q_strides[3];
            qv = float2(float(qp[0]), float(qp[q_strides[3]]));
        }
        Qf[db].thread_elements()[0] = half(qv.x);
        Qf[db].thread_elements()[1] = half(qv.y);
    }
    simdgroup_float8x8 Of[D / 8];
    #pragma clang loop unroll(full)
    for (int db = 0; db < D / 8; ++db) {
        Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = 0.0f;
    float l = 0.0f;
    const device T* relp = rel + ((size_t)(b * L + pos) * HQ + h) * R;
    const device T* kb_ptr = k + b * k_strides[0] + hk * k_strides[1];
    const device T* vb_ptr = v + b * v_strides[0] + hk * v_strides[1];
    // The vector load reads 16 bytes at a 16-byte address: a view whose rows
    // or base sit elsewhere takes the scalar loop.
    const bool vec_kv = k_strides[3] == 1 && v_strides[3] == 1
        && (k_strides[2] & 7) == 0 && (v_strides[2] & 7) == 0
        && (uintptr_t(kb_ptr) & 15) == 0 && (uintptr_t(vb_ptr) & 15) == 0;

    // Slot r of a tile is the key at distance d0 + r.
    for (int d0 = d_start; d0 < d_end; d0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vec_kv) {
            for (int c = tid; c < (BK + L - 1) * D / 8; c += NT) {
                const int r = c / (D / 8);
                const int col = (c % (D / 8)) * 8;
                uint4 kw = uint4(0);
                uint4 vw = uint4(0);
                if (S - 1 - d0 - r >= lp) {
                    const int key = S - 1 - d0 - r;
                    kw = *(const device uint4*)(kb_ptr + key * k_strides[2] + col);
                    vw = *(const device uint4*)(vb_ptr + key * v_strides[2] + col);
                }
                threadgroup half* kd = Ks + col * LDK + r;
                threadgroup half* vd = Vs + r * LDV + col;
                if (IS_BF16) {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        kd[(2 * j) * LDK] = half(as_type<float>(kw[j] << 16));
                        kd[(2 * j + 1) * LDK] = half(as_type<float>(kw[j] & 0xFFFF0000u));
                        vd[2 * j] = half(as_type<float>(vw[j] << 16));
                        vd[2 * j + 1] = half(as_type<float>(vw[j] & 0xFFFF0000u));
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        const half2 k2 = as_type<half2>(kw[j]);
                        const half2 v2 = as_type<half2>(vw[j]);
                        kd[(2 * j) * LDK] = k2.x;
                        kd[(2 * j + 1) * LDK] = k2.y;
                        vd[2 * j] = v2.x;
                        vd[2 * j + 1] = v2.y;
                    }
                }
            }
        } else {
            for (int c = tid; c < (BK + L - 1) * D; c += NT) {
                const int r = c / D;
                const int col = c % D;
                float kv = 0.0f;
                float vv = 0.0f;
                if (S - 1 - d0 - r >= lp) {
                    const int key = S - 1 - d0 - r;
                    kv = float(kb_ptr[key * k_strides[2] + col * k_strides[3]]);
                    vv = float(vb_ptr[key * v_strides[2] + col * v_strides[3]]);
                }
                Ks[col * LDK + r] = half(kv);
                Vs[r * LDV + col] = half(vv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) >= L) {
            continue;
        }

        simdgroup_float8x8 Sf[BK / 8];
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 Kt;
                simdgroup_load(Kt, Ks + db * 8 * LDK + kb * 8 + lag, LDK);
                simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
            }
        }

        // A tile may hold no key this row sees; rmax then stays -FLT_MAX and
        // the tile leaves m, l and O unchanged.
        float sc[BK / 4];
        float rmax = -FLT_MAX;
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            #pragma clang loop unroll(full)
            for (int e = 0; e < 2; ++e) {
                const int dd = d0 + kb * 8 + fn + e;
                const int d = dd - shift;
                float s = Sf[kb].thread_elements()[e] * qscale;
                if (d >= 0 && d < R) {
                    s += float(relp[d]) * LOG2E;
                }
                sc[kb * 2 + e] = s;
                if (dd < row_end && d >= 0 && (WINDOW == 0 || d < WINDOW)) {
                    rmax = max(rmax, s);
                }
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));
        const bool first = d0 == d_start;
        const float m_new = first ? rmax : max(m, rmax);
        const float factor = first ? 0.0f : precise::exp2(m - m_new);
        float rsum = 0.0f;
        simdgroup_half8x8 Pf[BK / 8];
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            #pragma clang loop unroll(full)
            for (int e = 0; e < 2; ++e) {
                const int dd = d0 + kb * 8 + fn + e;
                const int d = dd - shift;
                const float p = (dd < row_end && d >= 0 && (WINDOW == 0 || d < WINDOW))
                    ? precise::exp2(sc[kb * 2 + e] - m_new) : 0.0f;
                Pf[kb].thread_elements()[e] = half(p);
                rsum += p;
            }
        }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l = l * factor + rsum;
        m = m_new;
        #pragma clang loop unroll(full)
        for (int db = 0; db < D / 8; ++db) {
            Of[db].thread_elements()[0] *= factor;
            Of[db].thread_elements()[1] *= factor;
            #pragma clang loop unroll(full)
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, Vs + (kb * 8 + lag) * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
            }
        }
    }

    if (row_ok) {
        // A chunk past the query's keys leaves l == 0 and is skipped.
        const size_t slot = (((size_t)b * HQ + h) * L + pos) * NS + chunk;
        if (fn == 0) {
            part_m[slot] = m;
            part_l[slot] = l;
        }
        device float* op = part_o + slot * D;
        #pragma clang loop unroll(full)
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = Of[db].thread_elements()[0];
            op[db * 8 + fn + 1] = Of[db].thread_elements()[1];
        }
    }
)INKLING";

inline constexpr const char *kFold = R"INKLING(
    constexpr float LOG2E = 1.4426950408889634f;
    const int L = fdims[0];
    const int NS = fdims[1];
    const uint lane = thread_index_in_simdgroup;
    const int row = threadgroup_position_in_grid.x;
    const int pos = row % L;
    const int h = (row / L) % HQ;
    const int b = row / (L * HQ);
    constexpr int PER = (D + 31) / 32;
    float m = float(sink[b * sink_strides[0] + pos * sink_strides[1]
                         + h * sink_strides[2]]) * LOG2E;
    float l = 1.0f;
    float o[PER];
    for (int i = 0; i < PER; ++i) {
        o[i] = 0.0f;
    }
    const size_t base = (size_t)row * NS;
    for (int c = 0; c < NS; ++c) {
        const float lc = part_l[base + c];
        if (!(lc > 0.0f)) {
            continue;
        }
        const float mc = part_m[base + c];
        const float m_new = max(m, mc);
        const float f0 = precise::exp2(m - m_new);
        const float f1 = precise::exp2(mc - m_new);
        const float l0 = l * f0;
        const float l1 = lc * f1;
        l = l0 + l1;
        m = m_new;
        const device float* po = part_o + (base + c) * D;
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32 * i;
            if (e < D) {
                const float o0 = o[i] * f0;
                const float o1 = po[e] * f1;
                o[i] = o0 + o1;
            }
        }
    }
    const float inv = 1.0f / l;
    for (int i = 0; i < PER; ++i) {
        const int e = int(lane) + 32 * i;
        if (e < D) {
            out[(size_t)row * D + e] = T(o[i] * inv);
        }
    }
)INKLING";

} // namespace zeromoe::mlx::metal_src