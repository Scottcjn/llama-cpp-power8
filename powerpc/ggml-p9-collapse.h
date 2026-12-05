// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Scott Boudreaux (Elyan Labs). Relicensed from ram-coffers (AGPL-3.0) by the sole author for llama-cpp-power8; also available under AGPL-3.0 in Scottcjn/ram-coffers.
/*
 * ggml-p9-collapse.h - POWER9 (ISA 3.0) variants of the POWER8 vec_perm
 * "non-bijunctive collapse" primitives.
 *
 * Drop-in for ggml-intelligent-collapse.h + ggml-topk-collapse-vsx.h:
 * same function names, same signatures, same results. Include this header
 * INSTEAD of those two (it sets their include guards, so a later include of
 * either original becomes a no-op; including an original FIRST and then this
 * header is a redefinition error).
 *
 *   #if defined(_ARCH_PWR9)  -> POWER9 paths below
 *   #else                    -> includes the two POWER8 originals unchanged
 *
 * What the POWER9 paths change (all measured, see REPORT.md):
 *   1. approx_top4_threshold(): exact VSX per-lane top-4 network
 *      (ggml-top4-vsx.h). ISA 2.06 only, so the POWER8 header uses it too.
 *   2. intelligent_collapse_scores(): unaligned lxv/stxv (no LE doubleword
 *      swaps, no address masking), vec_perm emitted as xxpermr/vpermr (no LE
 *      control complement). Remainder stays scalar (lxvl/stxvl measured slower).
 *   3. apply_topk_mask_vsx(): 16-float unrolled body with lxv/stxv.
 *   4. optional Q4_0 x Q8_0 dot (define P9C_HAVE_GGML_BLOCKS after the ggml
 *      block types exist): vmsummbm + bias correction instead of
 *      vmulesb/vmulosb/vadduhm/vsum4shs. fp16 scales deliberately NOT via
 *      xscvhpdp (measured slow, see below).
 *
 * Bit-exactness contract (verified by bench/p9bench --check):
 *   outputs are byte-identical to the POWER8 originals for 16-byte aligned
 *   score buffers (which every caller in the P8 tree provides). The POWER8
 *   code uses vec_ld/vec_st, which silently round the address DOWN to 16
 *   bytes; for misaligned pointers the P8 code reads/writes the wrong floats
 *   and this header does not reproduce that bug.
 *   The threshold returned by approx_top4_threshold() can differ from the P8
 *   one only in the sign of a zero (+0.0 vs -0.0); it is only ever used in
 *   ordered compares, where the two are equal, so collapse outputs match.
 *
 * Quirks of the POWER8 semantics that are PRESERVED (do not "fix" here
 * without changing the P8 side too):
 *   - patterns from generate_intelligent_pattern() index BYTES, so slots
 *     8..15 copy bytes 0..3 (pieces of float 0), not whole floats;
 *   - the vector body keeps scores  > threshold, the scalar/tail keeps >=;
 *   - the vector body amplifies with fma(x, amp, +0.0), the tail with x*amp;
 *   - apply_topk_mask_vsx(): body zeroes NaN (!(x >= t)), tail keeps NaN (x < t).
 *
 * Selection is on _ARCH_PWR9, which only the compiler sets (-mcpu=power9 or
 * later). It is NOT __POWER9_VECTOR__: power8-compat.h defines that macro on
 * POWER8 builds to enable the quants.c vector paths, and keying on it here
 * would emit POWER9 instructions into a POWER8 binary.
 *
 * Origin: written for Elyan Labs 2026-12-05; the unchanged kernels below are
 * copied from Scottcjn/ram-coffers @ ec5771f (ggml-intelligent-collapse.h,
 * ggml-topk-collapse-vsx.h).
 *
 * Build: -mcpu=power9 (defines _ARCH_PWR9). Tested with GCC 14.2 only.
 */
#ifndef GGML_P9_COLLAPSE_H
#define GGML_P9_COLLAPSE_H

#include <altivec.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

/* exact VSX top-4 threshold (ISA 2.06; shared with the POWER8 header) */
#include "ggml-top4-vsx.h"
#define p9c_top4_threshold_vsx pse_top4_threshold_vsx

#if !defined(_ARCH_PWR9)
/*===========================================================================
 * Not POWER9: the POWER8 originals, unchanged.
 *===========================================================================*/
#include "ggml-intelligent-collapse.h"
#include "ggml-topk-collapse-vsx.h"
#define GGML_P9_COLLAPSE_ACTIVE 0

#else /* _ARCH_PWR9 */
/*===========================================================================
 * POWER9 paths
 *===========================================================================*/
#define GGML_P9_COLLAPSE_ACTIVE 1
/* claim the originals' include guards so they cannot be pulled in twice */
#define GGML_INTELLIGENT_COLLAPSE_H
#define GGML_TOPK_COLLAPSE_VSX_H

#ifndef INTELLIGENT_COLLAPSE_TOP_K
#define INTELLIGENT_COLLAPSE_TOP_K 8
#endif
#ifndef INTELLIGENT_COLLAPSE_AMPLIFY
#define INTELLIGENT_COLLAPSE_AMPLIFY 1.2f
#endif
#ifndef INTELLIGENT_COLLAPSE_ENTROPY_MIX
#define INTELLIGENT_COLLAPSE_ENTROPY_MIX 0.1f
#endif
#ifndef TOPK_ATTENTION_K
#define TOPK_ATTENTION_K 64
#endif
#ifndef TOPK_MIN_SCORE
#define TOPK_MIN_SCORE 0.01f
#endif
#ifndef TOPK_ENTROPY_ENABLED
#define TOPK_ENTROPY_ENABLED 1
#endif

/* ---------------- timebase ---------------- */
static inline uint64_t ic_read_tb(void) { return __builtin_ppc_get_timebase(); }
static inline uint64_t topk_read_timebase(void) { return __builtin_ppc_get_timebase(); }

/* ---------------- permute primitive ----------------
 * vec_perm semantics (element-order byte indices 0..31 over a||b).
 * Under -mcpu=power9, GCC/clang emit xxpermr (or vpermr when operands live in
 * VR0-31): no complement of the control vector on little-endian, and the
 * xx form may use all 64 VSX registers. Measured latency/throughput is the
 * same as vperm (3 cycles, see REPORT.md), so the win is the removed
 * complement and register reach, not a faster permute. */
static inline vector float p9c_perm(vector float a, vector float b, vector unsigned char p) {
    return vec_perm(a, b, p);
}

/* ---------------- pattern generation (unchanged) ---------------- */
static inline vector unsigned char generate_intelligent_pattern(int layer_id, int position, uint64_t tb) {
    uint32_t h = (uint32_t)(tb ^ (tb >> 32)) ^ (layer_id * 0x9E3779B9U) ^ (position * 0x85EBCA77U);
    unsigned char p[16] __attribute__((aligned(16)));
    for (int i = 0; i < 8; i++) p[i] = i;
    for (int i = 8; i < 16; i++) {
        h ^= h << 13; h ^= h >> 17; h ^= h << 5;
        p[i] = h % 4;
    }
    return vec_xl(0, p);
}

static inline void cs2(float *a, float *b) {
    if (*a < *b) { float t = *a; *a = *b; *b = t; }
}

/* exact, vectorized (see p9c_top4_threshold_vsx) */
static inline float approx_top4_threshold(const float *arr, int n) {
    return p9c_top4_threshold_vsx(arr, n); /* scalar below PSE_TOP4_VSX_MIN_N */
}

/* ---------------- intelligent collapse ---------------- */
static inline void intelligent_collapse_scores(float *scores, int n, int top_k,
                                               vector unsigned char pattern, float amplify) {
    (void)top_k; /* unused by the P8 original as well */
    if (n < 4) return;
    const float threshold = approx_top4_threshold(scores, n);
    const vector float thresh_vec = vec_splats(threshold);
    const vector float amp_vec = vec_splats(amplify);
    const vector float zero_vec = vec_splats(0.0f);

    int i = 0;
    for (; i + 15 < n; i += 16) {
        vector float v0 = vec_xl(0, scores + i);
        vector float v1 = vec_xl(16, scores + i);
        vector float v2 = vec_xl(32, scores + i);
        vector float v3 = vec_xl(48, scores + i);

        vector float c0 = p9c_perm(v0, v1, pattern);
        vector float c1 = p9c_perm(v1, v2, pattern);
        vector float c2 = p9c_perm(v2, v3, pattern);
        vector float c3 = p9c_perm(v3, v0, pattern);

        vector bool int m0 = vec_cmpgt(c0, thresh_vec);
        vector bool int m1 = vec_cmpgt(c1, thresh_vec);
        vector bool int m2 = vec_cmpgt(c2, thresh_vec);
        vector bool int m3 = vec_cmpgt(c3, thresh_vec);

        c0 = vec_madd(vec_sel(zero_vec, c0, m0), amp_vec, zero_vec);
        c1 = vec_madd(vec_sel(zero_vec, c1, m1), amp_vec, zero_vec);
        c2 = vec_madd(vec_sel(zero_vec, c2, m2), amp_vec, zero_vec);
        c3 = vec_madd(vec_sel(zero_vec, c3, m3), amp_vec, zero_vec);

        vec_xst(c0, 0, scores + i);
        vec_xst(c1, 16, scores + i);
        vec_xst(c2, 32, scores + i);
        vec_xst(c3, 48, scores + i);
    }
    /* remainder (< 16 floats): scalar, exactly as P8 (>=, plain multiply).
     * An lxvl/stxvl version was measured and was slower in the cases timed
     * (n=37: 363 vs 251 cycles incl. threshold; mask n=13: 81 vs 32 cycles),
     * so it is not used. See REPORT.md. */
    for (; i < n; i++) scores[i] = (scores[i] >= threshold) ? scores[i] * amplify : 0.0f;
}

/* ---------------- top-K helpers (unchanged scalar) ---------------- */
static const unsigned char COMPARE_LO_PATTERN[16] __attribute__((aligned(16))) = {
    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23};
static const unsigned char COMPARE_HI_PATTERN[16] __attribute__((aligned(16))) = {
    8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31};

static inline void vec_perm_compare_swap(vector float a, vector float b,
                                         vector float *out_min, vector float *out_max) {
    vector bool int mask = vec_cmpgt(b, a);
    *out_min = vec_sel(b, a, mask);
    *out_max = vec_sel(a, b, mask);
}
static inline vector float vec_perm_top4_of_8(vector float v0, vector float v1) {
    vector float mn, mx;
    vec_perm_compare_swap(v0, v1, &mn, &mx);
    return mx;
}

static inline int partition_descending(float *arr, int lo, int hi) {
    float pivot = arr[hi];
    int i = lo - 1;
    for (int j = lo; j < hi; j++) {
        if (arr[j] >= pivot) { i++; float t = arr[i]; arr[i] = arr[j]; arr[j] = t; }
    }
    float t = arr[i + 1]; arr[i + 1] = arr[hi]; arr[hi] = t;
    return i + 1;
}
static inline float find_kth_largest(const float *scores, int n, int k) {
    if (k >= n) return -INFINITY;
    if (k <= 0) return INFINITY;
    float *arr = (float *)__builtin_alloca(n * sizeof(float));
    memcpy(arr, scores, n * sizeof(float));
    int lo = 0, hi = n - 1, target = k - 1;
    while (lo < hi) {
        int p = partition_descending(arr, lo, hi);
        if (p == target) return arr[p];
        else if (p < target) lo = p + 1;
        else hi = p - 1;
    }
    return arr[lo];
}

/* ---------------- top-K mask ---------------- */
static inline void apply_topk_mask_vsx(float *scores, int n, float threshold) {
    const vector float t = vec_splats(threshold);
    const vector float z = vec_splats(0.0f);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        vector float v0 = vec_xl(0, scores + i), v1 = vec_xl(16, scores + i);
        vector float v2 = vec_xl(32, scores + i), v3 = vec_xl(48, scores + i);
        v0 = vec_sel(z, v0, vec_cmpge(v0, t));
        v1 = vec_sel(z, v1, vec_cmpge(v1, t));
        v2 = vec_sel(z, v2, vec_cmpge(v2, t));
        v3 = vec_sel(z, v3, vec_cmpge(v3, t));
        vec_xst(v0, 0, scores + i);  vec_xst(v1, 16, scores + i);
        vec_xst(v2, 32, scores + i); vec_xst(v3, 48, scores + i);
    }
    for (; i + 3 < n; i += 4) {
        vector float v = vec_xl(0, scores + i);
        vec_xst(vec_sel(z, v, vec_cmpge(v, t)), 0, scores + i);
    }
    for (; i < n; i++) if (scores[i] < threshold) scores[i] = 0.0f;  /* P8 tail semantics (NaN kept) */
}

/* ---------------- full attention kernels (unchanged structure) ---------------- */
static inline void attention_intelligent(float *output, const float *Q, const float *K, const float *V,
                                         int seq_len, int head_dim, int layer_id) {
    uint64_t tb = ic_read_tb();
    float amplify = INTELLIGENT_COLLAPSE_AMPLIFY;
    int top_k = INTELLIGENT_COLLAPSE_TOP_K;
    #pragma omp parallel
    {
        float *scores = (float *)aligned_alloc(16, ((seq_len * sizeof(float)) + 15) & ~(size_t)15);
        #pragma omp for
        for (int pos = 0; pos < seq_len; pos++) {
            const float *q = Q + pos * head_dim;
            float *out = output + pos * head_dim;
            vector unsigned char pattern = generate_intelligent_pattern(layer_id, pos, tb + pos);
            for (int t = 0; t <= pos; t++) {
                const float *k = K + t * head_dim;
                vector float sum = vec_splats(0.0f);
                for (int d = 0; d + 3 < head_dim; d += 4)
                    sum = vec_madd(vec_ld(0, &q[d]), vec_ld(0, &k[d]), sum);
                vector float s1 = vec_add(sum, vec_sld(sum, sum, 8));
                vector float s2 = vec_add(s1, vec_sld(s1, s1, 4));
                vec_ste(s2, 0, &scores[t]);
            }
            intelligent_collapse_scores(scores, pos + 1, top_k, pattern, amplify);
            float max_s = -1e30f;
            for (int t = 0; t <= pos; t++) if (scores[t] > max_s) max_s = scores[t];
            float sum_exp = 0.0f;
            for (int t = 0; t <= pos; t++)
                if (scores[t] > 0.0f) { scores[t] = expf(scores[t] - max_s); sum_exp += scores[t]; }
            if (sum_exp > 0.0f) for (int t = 0; t <= pos; t++) scores[t] /= sum_exp;
            memset(out, 0, head_dim * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float w = scores[t];
                if (w < 0.001f) continue;
                const float *v = V + t * head_dim;
                for (int d = 0; d + 3 < head_dim; d += 4) {
                    vector float ov = vec_ld(0, &out[d]);
                    ov = vec_madd(vec_ld(0, &v[d]), vec_splats(w), ov);
                    vec_st(ov, 0, &out[d]);
                }
            }
        }
        free(scores);
    }
}

static inline void attention_topk_collapsed(float *output, const float *Q, const float *K, const float *V,
                                            int seq_len, int head_dim, int layer_id, int head_id, int top_k) {
    (void)layer_id; (void)head_id;
    float *scores = (float *)__builtin_alloca(seq_len * sizeof(float));
    for (int pos = 0; pos < seq_len; pos++) {
        const float *q_row = Q + pos * head_dim;
        for (int t = 0; t <= pos; t++) {
            const float *k_row = K + t * head_dim;
            vector float sum = vec_splats(0.0f);
            for (int d = 0; d + 3 < head_dim; d += 4)
                sum = vec_madd(vec_ld(0, &q_row[d]), vec_ld(0, &k_row[d]), sum);
            vector float s1 = vec_add(sum, vec_sld(sum, sum, 8));
            vector float s2 = vec_add(s1, vec_sld(s1, s1, 4));
            vec_ste(s2, 0, &scores[t]);
        }
        int actual_k = (top_k < pos + 1) ? top_k : (pos + 1);
        float threshold = find_kth_largest(scores, pos + 1, actual_k);
        apply_topk_mask_vsx(scores, pos + 1, threshold);
        float max_score = -INFINITY;
        for (int t = 0; t <= pos; t++) if (scores[t] > max_score) max_score = scores[t];
        float sum_exp = 0.0f;
        for (int t = 0; t <= pos; t++)
            if (scores[t] != 0.0f) { scores[t] = expf(scores[t] - max_score); sum_exp += scores[t]; }
        if (sum_exp > 0.0f) for (int t = 0; t <= pos; t++) scores[t] /= sum_exp;
        float *out_row = output + pos * head_dim;
        memset(out_row, 0, head_dim * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            float weight = scores[t];
            if (weight < TOPK_MIN_SCORE) continue;
            const float *v_row = V + t * head_dim;
            for (int d = 0; d + 3 < head_dim; d += 4) {
                vector float o_vec = vec_ld(0, &out_row[d]);
                o_vec = vec_madd(vec_ld(0, &v_row[d]), vec_splats(weight), o_vec);
                vec_st(o_vec, 0, &out_row[d]);
            }
        }
    }
}

/* ---------------- statistics (unchanged) ---------------- */
typedef struct { uint64_t positions_collapsed, winners_amplified, losers_pruned; } intelligent_collapse_stats_t;
static intelligent_collapse_stats_t g_ic_stats = {0};
static inline void intelligent_collapse_report(void) {
    fprintf(stderr, "Intelligent collapse: positions=%lu winners=%lu pruned=%lu\n",
            (unsigned long)g_ic_stats.positions_collapsed, (unsigned long)g_ic_stats.winners_amplified,
            (unsigned long)g_ic_stats.losers_pruned);
}
typedef struct { uint64_t total_scores, scores_kept, scores_pruned; } topk_stats_t;
static topk_stats_t g_topk_stats = {0};
static inline void topk_report_stats(void) {
    fprintf(stderr, "Top-K collapse: total=%lu kept=%lu pruned=%lu\n",
            (unsigned long)g_topk_stats.total_scores, (unsigned long)g_topk_stats.scores_kept,
            (unsigned long)g_topk_stats.scores_pruned);
}

/*===========================================================================
 * Extra ISA 3.0 primitives (new API, P9 only)
 *===========================================================================*/

/* index (0..3) of the first float lane with c > t, or 4 if none.
 * vcmpgtsp + vctzlsbb (count trailing zero-LSB bytes, element order on LE).
 * P8 needs vbpermq + mfvsrd + cntlzd for the same answer. */
static inline int p9c_first_winner_lane(vector float c, vector float t) {
    vector unsigned char m = (vector unsigned char)vec_cmpgt(c, t);
    return vec_cntlz_lsbb(m) >> 2;
}

/* byte at a runtime index without a store/load round trip (vextublx) */
static inline unsigned p9c_extract_byte(vector unsigned char v, unsigned idx) {
    return vec_extract(v, idx & 15);
}

#if defined(P9C_HAVE_GGML_BLOCKS)
/* fp16 -> fp32 for the block scales: ggml's 64K-entry table by default
 * (ggml-cpu.c defines and fills ggml_table_f32_f16 at ggml_cpu_init()).
 * Measured on this POWER9 (DD2.3, 3.49 GHz), q4_0.q8_0 n=4096, cycles/row:
 *   table 1708 | ggml bit-manip 4140 | xscvhpdp (what upstream uses under
 *   __POWER9_VECTOR__) 5771 | current P8 kernel w/ table 2276.
 * Dependent xscvhpdp / xvcvhpsp chains measured ~45 cycles per hp->sp->hp
 * round trip, so the "native" converter is the slow choice here.
 * Define P9C_FP16_TO_FP32(x) before including to override. */
#ifndef P9C_FP16_TO_FP32
extern float ggml_table_f32_f16[1 << 16];
#define P9C_FP16_TO_FP32(x) (ggml_table_f32_f16[(uint16_t)(x)])
#endif
/* Q4_0 x Q8_0: sum((q4-8)*y) = vmsummbm(y, q4) - 8*sum(y).
 * Integer partial sums are identical to the vmulesb/vmulosb version, so the
 * float result is bit-identical to quants.c given the same fp16 converter. */
static inline float p9c_vec_dot_q4_0_q8_0(int n, const block_q4_0 *x, const block_q8_0 *y) {
    const int nb = n / QK8_0;
    const vector signed char lowMask = vec_splats((signed char)0xF);
    const vector unsigned char v4 = vec_splats((unsigned char)0x4);
    const vector unsigned int v3 = vec_splats(3u);
    const vector signed int v0 = vec_splats((int32_t)0);
    vector float vsumf0 = vec_splats(0.0f);
#pragma GCC unroll 8
    for (int ib = 0; ib < nb; ++ib) {
        __builtin_prefetch(x[ib].qs, 0, 1);   /* same hints as quants.c */
        __builtin_prefetch(y[ib].qs, 0, 1);
        vector float vd = vec_mul(vec_splats(P9C_FP16_TO_FP32(x[ib].d)), vec_splats(P9C_FP16_TO_FP32(y[ib].d)));
        vector signed char qxs = (vector signed char)vec_xl(0, x[ib].qs);
        vector signed char q8y0 = vec_xl(0, y[ib].qs);
        vector signed char q8y1 = vec_xl(16, y[ib].qs);
        vector unsigned char q4x0 = (vector unsigned char)vec_and(qxs, lowMask);
        vector unsigned char q4x1 = (vector unsigned char)vec_sr(qxs, v4);
        vector signed int s = vec_msum(q8y0, q4x0, v0);
        s = vec_msum(q8y1, q4x1, s);
        vector signed int ys = vec_sum4s(q8y0, v0);
        ys = vec_sum4s(q8y1, ys);
        s = vec_sub(s, vec_sl(ys, v3));
        vsumf0 = vec_madd(vec_ctf(s, 0), vd, vsumf0);
    }
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 4));
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 8));
    return vec_extract(vsumf0, 0);
}
#endif /* P9C_HAVE_GGML_BLOCKS */

#endif /* _ARCH_PWR9 */
#endif /* GGML_P9_COLLAPSE_H */
