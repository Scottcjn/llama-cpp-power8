// SPDX-License-Identifier: Apache-2.0
/*
 * ggml-top4-vsx.h - exact VSX top-4 threshold for the vec_perm collapse
 *
 * Drop-in for the scalar scan in approx_top4_threshold()
 * (ggml-intelligent-collapse.h). Returns the 4th largest value of the
 * multiset { non-NaN arr[i] } U { -1e30f x 4 }, which is exactly what the
 * scalar code returns, so collapse outputs are bit-identical. The only
 * possible difference is the sign of a zero threshold (+0.0 vs -0.0); it is
 * only ever used in ordered compares, where the two are equal.
 *
 * How: 8 independent per-lane 4-deep insertion networks (xvmaxsp/xvminsp),
 * NaN mapped to the floor, then a 32-candidate scalar merge.
 * Uses only ISA 2.06 VSX, so it runs on POWER8 and POWER9.
 *
 * Measured on a POWER9 (Raptor Talos II, 3.49 GHz), cycles per call:
 *   n=4096: scalar 12954 -> 7967 built -mcpu=power8 (1.63x), 7904 built -mcpu=power9
 *   n=1024: 3194 -> 2148 (1.49x)        n=256: 1035 -> 656 (1.58x)
 *   n=16..64: SLOWER (0.68-0.84x), hence PSE_TOP4_VSX_MIN_N.
 * Not measured on POWER8 hardware.
 * Verified bit-identical over 1,000,000 random trials (n = 1..2048, with
 * +-0, +-inf, NaN, denormals, ties).
 */
#ifndef GGML_TOP4_VSX_H
#define GGML_TOP4_VSX_H

#include <altivec.h>

/* below this the 32-candidate merge costs more than it saves */
#ifndef PSE_TOP4_VSX_MIN_N
#define PSE_TOP4_VSX_MIN_N 96
#endif

#if defined(__VSX__)

static inline void pse_top4_insert_(float top[4], float v) {
    if (v > top[3]) {
        top[3] = v;
        if (top[2] < top[3]) { float t = top[2]; top[2] = top[3]; top[3] = t; }
        if (top[1] < top[2]) { float t = top[1]; top[1] = top[2]; top[2] = t; }
        if (top[0] < top[1]) { float t = top[0]; top[0] = top[1]; top[1] = t; }
    }
}

/* per-lane insertion into a 4-deep descending list t0>=t1>=t2>=t3 */
#define PSE_TOP4_STEP_(x, t0, t1, t2, t3) do {           \
        vector float m_;                                  \
        m_ = vec_max(t0, x); x = vec_min(t0, x); t0 = m_; \
        m_ = vec_max(t1, x); x = vec_min(t1, x); t1 = m_; \
        m_ = vec_max(t2, x); x = vec_min(t2, x); t2 = m_; \
        t3 = vec_max(t3, x);                              \
    } while (0)

static inline float pse_top4_threshold_vsx(const float *arr, int n) {
    if (n <= 4) return -1e30f;
    float top[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int i = 0;
    if (n >= PSE_TOP4_VSX_MIN_N) {
        const vector float FL = vec_splats(-1e30f);
        vector float a0 = FL, a1 = FL, a2 = FL, a3 = FL;
        vector float b0 = FL, b1 = FL, b2 = FL, b3 = FL;
        for (; i + 7 < n; i += 8) {
            /* vec_vsx_ld: unaligned on P8 and P9, and not remapped by power8-compat.h */
            vector float x = vec_vsx_ld(0, arr + i);
            vector float y = vec_vsx_ld(16, arr + i);
            /* NaN never enters the scalar list (NaN > t is false): map it to the floor */
            x = vec_sel(FL, x, vec_cmpeq(x, x));
            y = vec_sel(FL, y, vec_cmpeq(y, y));
            PSE_TOP4_STEP_(x, a0, a1, a2, a3);
            PSE_TOP4_STEP_(y, b0, b1, b2, b3);
        }
        float c[32] __attribute__((aligned(16)));
        vec_vsx_st(a0, 0, c);  vec_vsx_st(a1, 16, c); vec_vsx_st(a2, 32, c); vec_vsx_st(a3, 48, c);
        vec_vsx_st(b0, 64, c); vec_vsx_st(b1, 80, c); vec_vsx_st(b2, 96, c); vec_vsx_st(b3, 112, c);
        for (int j = 0; j < 32; j++) pse_top4_insert_(top, c[j]);
    }
    for (; i < n; i++) pse_top4_insert_(top, arr[i]);
    return top[3];
}

#endif /* __VSX__ */
#endif /* GGML_TOP4_VSX_H */
