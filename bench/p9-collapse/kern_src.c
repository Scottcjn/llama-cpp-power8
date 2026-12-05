// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Scott Boudreaux (Elyan Labs). Relicensed from ram-coffers (AGPL-3.0) by the sole author for llama-cpp-power8; also available under AGPL-3.0 in Scottcjn/ram-coffers.
/* kern_src.c - the CURRENT POWER8 kernels, unmodified, wrapped in exported
 * functions. Compiled twice:
 *   -mcpu=power8 -DSFX=_p8   -> what the P8 build runs (vperm + LE complement, lxvd2x/stxvd2x + swaps)
 *   -mcpu=power9 -DSFX=_p9c  -> same source, compiler picks ISA 3.0 encodings (xxpermr/vpermr, lxv/stxv)
 * The collapse code is this repo's ggml-intelligent-collapse.h /
 * ggml-topk-collapse-vsx.h (ram-coffers @ ec5771f + the VSX top-4 backport). The dot kernels are the bodies from
 * llama-cpp-power8 quants.c (ggml_vec_dot_q4_0_q8_0 / q8_0_q8_0) with the
 * __POWER9_VECTOR__ guard removed: they only use ISA 2.07 instructions.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <altivec.h>
#include "ggml-intelligent-collapse.h"
#include "ggml-topk-collapse-vsx.h"
#include "blocks.h"

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define F(name) CAT(name, SFX)

void F(k_ic_scores)(float *s, int n, vector unsigned char p, float a) {
    intelligent_collapse_scores(s, n, 8, p, a);
}
float F(k_top4)(const float *a, int n) { return approx_top4_threshold(a, n); }
/* the pre-backport scalar scan, verbatim, as the timing baseline */
float F(k_top4_scalar)(const float *arr, int n) {
    if (n <= 4) return -1e30f;
    float top[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    for (int i = 0; i < n; i++) {
        float v = arr[i];
        if (v > top[3]) { top[3] = v; cs2(&top[2], &top[3]); cs2(&top[1], &top[2]); cs2(&top[0], &top[1]); }
    }
    return top[3];
}
void F(k_topk_mask)(float *s, int n, float t) { apply_topk_mask_vsx(s, n, t); }
float F(k_kth)(const float *s, int n, int k) { return find_kth_largest(s, n, k); }
vector unsigned char F(k_gen_pattern)(int layer, int pos, uint64_t tb) {
    return generate_intelligent_pattern(layer, pos, tb);
}
void F(k_attn_ic)(float *o, const float *q, const float *k, const float *v, int sl, int hd, int layer) {
    attention_intelligent(o, q, k, v, sl, hd, layer);
}
void F(k_attn_topk)(float *o, const float *q, const float *k, const float *v, int sl, int hd, int topk) {
    attention_topk_collapsed(o, q, k, v, sl, hd, 0, 0, topk);
}

/* Varying-pattern permute stream: one control vector per 16 bytes (e.g. a
 * per-position/per-head pattern table). On P8 LE every vec_perm needs the
 * control complemented (xxlnor) because vperm indexes big-endian. */
void F(k_perm_stream)(const vector float *a, const vector float *b,
                      const vector unsigned char *pat, vector float *out, int nv) {
    for (int i = 0; i < nv; i++)
        out[i] = vec_perm(a[i], b[i], pat[i]);
}

/* Register-pressure kernel: 16 live patterns (one per "head"), 8 input
 * vectors (32 floats) per block, each output = collapse(perm(v[h%8], v[(h+1)%8], pat[h])).
 * vperm can only name VR0-31; 16 patterns (+16 complemented on P8) + 8 inputs
 * + constants do not fit, xxpermr can use all 64 VSRs. */
void F(k_multi_head)(const float *in, float *out, int nblk,
                     const vector unsigned char *pats, float thr, float amp) {
    vector unsigned char P[16];
    for (int h = 0; h < 16; h++) P[h] = pats[h];
    const vector float T = vec_splats(thr), A = vec_splats(amp), Z = vec_splats(0.0f);
    for (int b = 0; b < nblk; b++) {
        const float *src = in + 32 * b;
        vector float v[8];
        for (int j = 0; j < 8; j++) v[j] = vec_xl(0, src + 4 * j);
        float *dst = out + 64 * b;
#pragma GCC unroll 16
        for (int h = 0; h < 16; h++) {
            vector float c = vec_perm(v[h & 7], v[(h + 1) & 7], P[h]);
            vector bool int m = vec_cmpgt(c, T);
            c = vec_madd(vec_sel(Z, c, m), A, Z);
            vec_xst(c, 0, dst + 4 * h);
        }
    }
}

/* ---- quantized dot products (quants.c bodies) ---- */
#if defined(_ARCH_PWR9)
#define FP16_TO_FP32(x) fp16_to_fp32_p9(x)
#else
#define FP16_TO_FP32(x) fp16_to_fp32_table(x)
#endif

float F(k_dot_q4_0_q8_0)(int n, const block_q4_0 *x, const block_q8_0 *y) {
    const int nb = n / QK8_0;
    int ib = 0;
    float sumf = 0;
    const vector signed char lowMask = vec_splats((signed char)0xF);
    const vector signed int v0 = vec_splats((int32_t)0);
    const vector unsigned char v4 = vec_splats((unsigned char)0x4);
    const vector signed char v8 = vec_splats((signed char)0x8);
    vector float vsumf0 = vec_splats(0.0f);
#pragma GCC unroll 8
    for (; ib < nb; ++ib) {
        __builtin_prefetch(x[ib].qs, 0, 1);
        __builtin_prefetch(y[ib].qs, 0, 1);
        vector float vxd = vec_splats(FP16_TO_FP32(x[ib].d));
        vector float vyd = vec_splats(FP16_TO_FP32(y[ib].d));
        vector float vd = vec_mul(vxd, vyd);
        vector signed char qxs = (vector signed char)vec_xl(0, x[ib].qs);
        vector signed char q8y0 = vec_xl(0, y[ib].qs);
        vector signed char q8y1 = vec_xl(16, y[ib].qs);
        vector signed char q4x0 = vec_and(qxs, lowMask);
        vector signed char q4x1 = vec_sr(qxs, v4);
        q4x0 = vec_sub(q4x0, v8);
        q4x1 = vec_sub(q4x1, v8);
        vector signed short qv0 = vec_add(vec_mule(q4x0, q8y0), vec_mulo(q4x0, q8y0));
        vector signed short qv1 = vec_add(vec_mule(q4x1, q8y1), vec_mulo(q4x1, q8y1));
        vector signed int vsumi0 = v0;
        vsumi0 = vec_sum4s(qv0, vsumi0);
        vsumi0 = vec_sum4s(qv1, vsumi0);
        vsumf0 = vec_madd(vec_ctf(vsumi0, 0), vd, vsumf0);
    }
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 4));
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 8));
    sumf = vec_extract(vsumf0, 0);
    return sumf;
}

float F(k_dot_q8_0_q8_0)(int n, const block_q8_0 *x, const block_q8_0 *y) {
    const int nb = n / QK8_0;
    int ib = 0;
    float sumf = 0;
    const vector signed int v0 = vec_splats((int32_t)0);
    vector float vsumf0 = vec_splats(0.0f);
#pragma GCC unroll 8
    for (; ib < nb; ++ib) {
        __builtin_prefetch(x[ib].qs, 0, 1);
        __builtin_prefetch(y[ib].qs, 0, 1);
        vector float vxd = vec_splats(FP16_TO_FP32(x[ib].d));
        vector float vyd = vec_splats(FP16_TO_FP32(y[ib].d));
        vector float vd = vec_mul(vxd, vyd);
        vector signed char q8x0 = vec_xl(0, x[ib].qs);
        vector signed char q8x1 = vec_xl(16, x[ib].qs);
        vector signed char q8y0 = vec_xl(0, y[ib].qs);
        vector signed char q8y1 = vec_xl(16, y[ib].qs);
        vector signed short qv0 = vec_mule(q8x0, q8y0);
        vector signed short qv1 = vec_mulo(q8x0, q8y0);
        vector signed short qv2 = vec_mule(q8x1, q8y1);
        vector signed short qv3 = vec_mulo(q8x1, q8y1);
        vector signed int vsumi0 = v0;
        vector signed int vsumi1 = v0;
        vsumi0 = vec_sum4s(qv0, vsumi0);
        vsumi1 = vec_sum4s(qv1, vsumi1);
        vsumi0 = vec_sum4s(qv2, vsumi0);
        vsumi1 = vec_sum4s(qv3, vsumi1);
        vsumi0 = vec_add(vsumi0, vsumi1);
        vsumf0 = vec_madd(vec_ctf(vsumi0, 0), vd, vsumf0);
    }
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 4));
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 8));
    sumf = vec_extract(vsumf0, 0);
    return sumf;
}

/* fp16 -> fp32 over an array, using this build's converter */
void F(k_fp16_cvt)(const uint16_t *h, float *f, int n) {
    for (int i = 0; i < n; i++) f[i] = FP16_TO_FP32(h[i]);
}
