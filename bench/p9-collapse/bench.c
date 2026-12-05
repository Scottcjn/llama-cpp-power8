// SPDX-License-Identifier: Apache-2.0
/* bench.c - correctness + timing driver for the P8 vs P9 collapse primitives.
 *
 *   ./p9bench check [trials]   bit-exactness vs a scalar byte-level model (default 1,000,000 trials)
 *   ./p9bench time  [cpu]      single-thread timing (perf cycles + mftb)
 *   ./p9bench threads          16/32/64-thread scaling
 *
 * Variants (see Makefile):
 *   _p8  : this repo's P8 headers, -mcpu=power8       (incl. the VSX top-4 backport)
 *   _p9c : current P8 source, -mcpu=power9            (compiler-only ISA 3.0)
 *   _p9h : ggml-p9-collapse.h, -mcpu=power9           (hand P9 paths)
 *   _p8h : ggml-p9-collapse.h, -mcpu=power8           (fallback; + VSX threshold for attribution)
 */
#include "common.h"
#include "blocks.h"
#include <altivec.h>
#include <math.h>
#include <float.h>
#include <pthread.h>

float ggml_table_f32_f16[1 << 16];

#define DECL_IC(s) \
    void k_ic_scores##s(float *, int, vector unsigned char, float); \
    float k_top4##s(const float *, int); \
    void k_topk_mask##s(float *, int, float); \
    void k_attn_topk##s(float *, const float *, const float *, const float *, int, int, int);
DECL_IC(_p8) DECL_IC(_p9c) DECL_IC(_p9h) DECL_IC(_p8h)
float k_top4_vsx_p9h(const float *, int);
float k_top4_scalar_p8(const float *, int);
float k_top4_vsx_p8h(const float *, int);
float k_kth_p8(const float *, int, int);
vector unsigned char k_gen_pattern_p8(int, int, uint64_t);
void k_perm_stream_p8(const vector float *, const vector float *, const vector unsigned char *, vector float *, int);
void k_perm_stream_p9c(const vector float *, const vector float *, const vector unsigned char *, vector float *, int);
void k_multi_head_p8(const float *, float *, int, const vector unsigned char *, float, float);
void k_multi_head_p9c(const float *, float *, int, const vector unsigned char *, float, float);
float k_dot_q4_0_q8_0_p8(int, const block_q4_0 *, const block_q8_0 *);
float k_dot_q4_0_q8_0_p9c(int, const block_q4_0 *, const block_q8_0 *);
float k_dot_q4_0_q8_0_p9h(int, const block_q4_0 *, const block_q8_0 *);
float k_dot_q4_0_q8_0_p9t(int, const block_q4_0 *, const block_q8_0 *);
float k_dot_q4_0_q8_0_p9x(int, const block_q4_0 *, const block_q8_0 *);
float k_dot_q8_0_q8_0_p8(int, const block_q8_0 *, const block_q8_0 *);
float k_dot_q8_0_q8_0_p9c(int, const block_q8_0 *, const block_q8_0 *);
void k_fp16_cvt_p8(const uint16_t *, float *, int);
void k_fp16_cvt_p9c(const uint16_t *, float *, int);
int k_first_winner_p9h(vector float, vector float);
unsigned k_extract_byte_p9h(vector unsigned char, unsigned);

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static inline uint32_t r32(void) { return (uint32_t)(rng_next(&g_rng) >> 32); }
static inline float runif(float lo, float hi) { return lo + (hi - lo) * (r32() * (1.0f / 4294967296.0f)); }

/*======================== scalar reference model ========================*/
static void ref_perm(const float *a, const float *b, const uint8_t p[16], float out[4]) {
    uint8_t src[32], o[16];
    memcpy(src, a, 16); memcpy(src + 16, b, 16);
    for (int j = 0; j < 16; j++) o[j] = src[p[j] & 31];   /* element-order byte index */
    memcpy(out, o, 16);
}
static float ref_top4(const float *arr, int n) {        /* verbatim P8 scalar logic */
    if (n <= 4) return -1e30f;
    float top[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    for (int i = 0; i < n; i++) {
        float v = arr[i];
        if (v > top[3]) {
            top[3] = v;
            if (top[2] < top[3]) { float t = top[2]; top[2] = top[3]; top[3] = t; }
            if (top[1] < top[2]) { float t = top[1]; top[1] = top[2]; top[2] = t; }
            if (top[0] < top[1]) { float t = top[0]; top[0] = top[1]; top[1] = t; }
        }
    }
    return top[3];
}
static void ref_ic(float *s, int n, const uint8_t p[16], float amp) {
    if (n < 4) return;
    float thr = ref_top4(s, n);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        float v[4][4], c[4][4];
        memcpy(v, s + i, 64);
        ref_perm(v[0], v[1], p, c[0]); ref_perm(v[1], v[2], p, c[1]);
        ref_perm(v[2], v[3], p, c[2]); ref_perm(v[3], v[0], p, c[3]);
        for (int q = 0; q < 4; q++)
            for (int l = 0; l < 4; l++) {
                float x = (c[q][l] > thr) ? c[q][l] : 0.0f;
                s[i + 4 * q + l] = fmaf(x, amp, 0.0f);
            }
    }
    for (; i < n; i++) s[i] = (s[i] >= thr) ? s[i] * amp : 0.0f;
}
static void ref_mask(float *s, int n, float t) {
    int i = 0;
    for (; i + 3 < n; i += 4)
        for (int l = 0; l < 4; l++) if (!(s[i + l] >= t)) s[i + l] = 0.0f;
    for (; i < n; i++) if (s[i] < t) s[i] = 0.0f;
}

static float rand_score(void) {
    static const float special[] = {0.0f, -0.0f, INFINITY, -INFINITY, NAN, 1e-40f, -1e-40f,
                                    -1e30f, 1e30f, FLT_MAX, -FLT_MAX, 1.0f, -1e31f};
    uint32_t r = r32() % 100;
    if (r < 4) return special[r32() % (sizeof special / sizeof special[0])];
    if (r < 6) { uint32_t b = r32(); float f; memcpy(&f, &b, 4); return f; } /* any bit pattern */
    return runif(-8.0f, 8.0f);
}
static void fill_scores(float *s, int n) {
    for (int i = 0; i < n; i++) {
        if (i > 0 && (r32() % 16) == 0) s[i] = s[r32() % i];   /* ties */
        else s[i] = rand_score();
    }
}
static void rand_pattern(uint8_t p[16]) {
    if (r32() & 1) { for (int j = 0; j < 16; j++) p[j] = (uint8_t)r32(); }
    else { vector unsigned char v = k_gen_pattern_p8((int)(r32() % 64), (int)(r32() % 4096), rng_next(&g_rng)); memcpy(p, &v, 16); }
}
static int rand_n(void) {
    uint32_t r = r32() % 100;
    if (r < 50) return 1 + r32() % 40;
    if (r < 90) return 1 + r32() % 300;
    return 1 + r32() % 2048;
}

#define CANARY 0xDEADBEEFu
static int check_canary(const float *b, int n, int pad) {
    const uint32_t *u = (const uint32_t *)b;
    for (int i = n; i < n + pad; i++) if (u[i] != CANARY) return 0;
    return 1;
}

static int bits_eq(float a, float b) { return memcmp(&a, &b, 4) == 0; }

static int do_check(long trials) {
    const int MAXN = 2048, PAD = 32;
    float *orig, *ref, *w;
    posix_memalign((void **)&orig, 64, (MAXN + PAD) * 4);
    posix_memalign((void **)&ref, 64, (MAXN + PAD) * 4);
    posix_memalign((void **)&w, 64, (MAXN + PAD) * 4);
    typedef void (*icfn)(float *, int, vector unsigned char, float);
    typedef void (*mkfn)(float *, int, float);
    icfn ic[4] = {k_ic_scores_p8, k_ic_scores_p9c, k_ic_scores_p9h, k_ic_scores_p8h};
    mkfn mk[4] = {k_topk_mask_p8, k_topk_mask_p9c, k_topk_mask_p9h, k_topk_mask_p8h};
    const char *nm[4] = {"p8", "p9c", "p9h", "p8h"};
    long bad_ic[4] = {0}, bad_mk[4] = {0}, bad_canary[4] = {0};
    long thr_val_mismatch = 0, thr_zero_sign = 0, thr8_val_mismatch = 0;
    long tested_ic = 0;

    printf("== check: %ld trials each (intelligent_collapse_scores, apply_topk_mask_vsx, top4 threshold)\n", trials);
    for (long t = 0; t < trials; t++) {
        int n = rand_n();
        fill_scores(orig, n);
        uint32_t *uo = (uint32_t *)orig;
        for (int i = n; i < n + PAD; i++) uo[i] = CANARY;
        uint8_t p[16]; rand_pattern(p);
        vector unsigned char pv; memcpy(&pv, p, 16);
        float amp = (r32() % 8 == 0) ? 1.2f : runif(-2.0f, 2.0f);

        /* threshold */
        float tr = ref_top4(orig, n), t9 = k_top4_vsx_p9h(orig, n), t8 = k_top4_vsx_p8h(orig, n);
        if (!bits_eq(tr, t9)) { if (tr == t9) thr_zero_sign++; else thr_val_mismatch++; }
        if (!(tr == t8)) thr8_val_mismatch++;

        /* intelligent collapse */
        memcpy(ref, orig, (n + PAD) * 4);
        ref_ic(ref, n, p, amp);
        tested_ic++;
        for (int v = 0; v < 4; v++) {
            memcpy(w, orig, (n + PAD) * 4);
            ic[v](w, n, pv, amp);
            if (memcmp(w, ref, n * 4) != 0) {
                if (bad_ic[v] < 3) {
                    int j = 0; while (j < n && bits_eq(w[j], ref[j])) j++;
                    printf("  IC MISMATCH %s n=%d idx=%d got=%a ref=%a\n", nm[v], n, j, w[j], ref[j]);
                }
                bad_ic[v]++;
            }
            if (!check_canary(w, n, PAD)) bad_canary[v]++;
        }

        /* top-K mask */
        float thr;
        if (r32() & 1) thr = rand_score();
        else thr = k_kth_p8(orig, n, 1 + (int)(r32() % (uint32_t)n));
        memcpy(ref, orig, (n + PAD) * 4);
        ref_mask(ref, n, thr);
        for (int v = 0; v < 4; v++) {
            memcpy(w, orig, (n + PAD) * 4);
            mk[v](w, n, thr);
            if (memcmp(w, ref, n * 4) != 0) {
                if (bad_mk[v] < 3) {
                    int j = 0; while (j < n && bits_eq(w[j], ref[j])) j++;
                    printf("  MASK MISMATCH %s n=%d idx=%d got=%a ref=%a thr=%a\n", nm[v], n, j, w[j], ref[j], thr);
                }
                bad_mk[v]++;
            }
            if (!check_canary(w, n, PAD)) bad_canary[v]++;
        }
    }
    int fail = 0;
    for (int v = 0; v < 4; v++) {
        printf("  %-4s collapse mismatches: %ld / %ld   mask mismatches: %ld / %ld   canary overruns: %ld\n",
               nm[v], bad_ic[v], tested_ic, bad_mk[v], trials, bad_canary[v]);
        fail |= bad_ic[v] || bad_mk[v] || bad_canary[v];
    }
    printf("  top4 threshold (P9 vsx) vs P8 scalar: value mismatches %ld, +0/-0-only differences %ld (of %ld)\n",
           thr_val_mismatch, thr_zero_sign, trials);
    printf("  top4 threshold (vsx built for P8) value mismatches %ld\n", thr8_val_mismatch);
    fail |= thr_val_mismatch || thr8_val_mismatch;

    /* perm stream + multi-head: P8 vs P9-compiled, byte compare */
    {
        long bad_ps = 0, bad_mh = 0;
        const int NV = 64;
        vector float a[NV], b[NV], o8[NV], o9[NV];
        vector unsigned char pt[NV];
        float in[32 * 8], m8[64 * 8], m9[64 * 8];
        vector unsigned char hp[16];
        for (long t = 0; t < trials / 64; t++) {
            for (int i = 0; i < NV; i++) {
                float f[4]; uint8_t pp[16];
                for (int l = 0; l < 4; l++) f[l] = rand_score(); memcpy(&a[i], f, 16);
                for (int l = 0; l < 4; l++) f[l] = rand_score(); memcpy(&b[i], f, 16);
                for (int j = 0; j < 16; j++) pp[j] = (uint8_t)r32(); memcpy(&pt[i], pp, 16);
            }
            k_perm_stream_p8(a, b, pt, o8, NV);
            k_perm_stream_p9c(a, b, pt, o9, NV);
            for (int i = 0; i < NV; i++) {        /* also vs reference */
                float rr[4]; uint8_t pp[16]; memcpy(pp, &pt[i], 16);
                ref_perm((float *)&a[i], (float *)&b[i], pp, rr);
                if (memcmp(rr, &o8[i], 16) || memcmp(rr, &o9[i], 16)) bad_ps++;
            }
            for (int i = 0; i < 32 * 8; i++) in[i] = rand_score();
            for (int h = 0; h < 16; h++) { uint8_t pp[16]; for (int j = 0; j < 16; j++) pp[j] = (uint8_t)r32(); memcpy(&hp[h], pp, 16); }
            float thr = runif(-4, 4), amp = runif(-2, 2);
            k_multi_head_p8(in, m8, 8, hp, thr, amp);
            k_multi_head_p9c(in, m9, 8, hp, thr, amp);
            if (memcmp(m8, m9, sizeof m8)) bad_mh++;
        }
        printf("  perm-stream (vec_perm vs ref, %ld vectors) mismatches: %ld; multi-head P8 vs P9 mismatches: %ld / %ld\n",
               (trials / 64) * NV, bad_ps, bad_mh, trials / 64);
        fail |= bad_ps || bad_mh;
    }

    /* first-winner lane (vctzlsbb) and variable byte extract (vextublx) */
    {
        long bad_fw = 0, bad_ex = 0;
        for (long t = 0; t < trials; t++) {
            float c[4], th = runif(-1, 1);
            for (int l = 0; l < 4; l++) c[l] = (r32() & 3) ? runif(-4, 0) : rand_score();
            int ref = 4; for (int l = 0; l < 4; l++) if (c[l] > th) { ref = l; break; }
            vector float cv; memcpy(&cv, c, 16);
            if (k_first_winner_p9h(cv, vec_splats(th)) != ref) bad_fw++;
            uint8_t by[16]; for (int j = 0; j < 16; j++) by[j] = (uint8_t)r32();
            vector unsigned char bv; memcpy(&bv, by, 16);
            unsigned idx = r32() % 16;
            if (k_extract_byte_p9h(bv, idx) != by[idx]) bad_ex++;
        }
        printf("  p9c_first_winner_lane mismatches: %ld / %ld; p9c_extract_byte mismatches: %ld / %ld\n",
               bad_fw, trials, bad_ex, trials);
        fail |= bad_fw || bad_ex;
    }

    /* fp16 exhaustive: table(bit-manip) vs xscvhpdp */
    {
        long bad = 0, nan_diff = 0;
        for (uint32_t h = 0; h < 65536; h++) {
            float a = fp16_to_fp32_bits((uint16_t)h), b;
            k_fp16_cvt_p9c((const uint16_t *)&h, &b, 1);
            if (!bits_eq(a, b)) { if (isnan(a) && isnan(b)) nan_diff++; else bad++; }
        }
        printf("  fp16->fp32 exhaustive (65536): bit-manip vs xscvhpdp: %ld value mismatches, %ld NaN-payload-only diffs\n",
               bad, nan_diff);
        fail |= bad != 0;
    }

    /* dots: 1,048,576 block pairs */
    {
        const int NB = 8, ROWS = 131072;
        block_q4_0 x4[NB]; block_q8_0 x8[NB], y8[NB];
        long bad4c = 0, bad4h = 0, bad8 = 0; double maxrel = 0;
        for (int r = 0; r < ROWS; r++) {
            double refsum = 0;
            for (int b = 0; b < NB; b++) {
                uint16_t dx, dy;
                do { dx = (uint16_t)r32(); } while (((dx >> 10) & 31) == 31);  /* finite scales */
                do { dy = (uint16_t)r32(); } while (((dy >> 10) & 31) == 31);
                x4[b].d = dx; y8[b].d = dy; x8[b].d = dx;
                for (int j = 0; j < 16; j++) x4[b].qs[j] = (uint8_t)r32();
                for (int j = 0; j < 32; j++) { y8[b].qs[j] = (int8_t)r32(); x8[b].qs[j] = (int8_t)r32(); }
                long is = 0;
                for (int j = 0; j < 16; j++) {
                    is += ((x4[b].qs[j] & 15) - 8) * y8[b].qs[j];
                    is += ((x4[b].qs[j] >> 4) - 8) * y8[b].qs[j + 16];
                }
                refsum += (double)is * fp16_to_fp32_bits(dx) * fp16_to_fp32_bits(dy);
            }
            float s8 = k_dot_q4_0_q8_0_p8(NB * 32, x4, y8);
            float s9c = k_dot_q4_0_q8_0_p9c(NB * 32, x4, y8);
            float s9h = k_dot_q4_0_q8_0_p9h(NB * 32, x4, y8);
            float s9t = k_dot_q4_0_q8_0_p9t(NB * 32, x4, y8);
            float s9x = k_dot_q4_0_q8_0_p9x(NB * 32, x4, y8);
            if (!bits_eq(s8, s9c)) bad4c++;
            if (!bits_eq(s8, s9h) || !bits_eq(s8, s9t) || !bits_eq(s8, s9x)) bad4h++;
            if (isfinite(refsum) && fabs(refsum) > 1e-30) {
                double rel = fabs((s8 - refsum) / refsum);
                if (rel > maxrel && isfinite(s8)) maxrel = rel;
            }
            if (!bits_eq(k_dot_q8_0_q8_0_p8(NB * 32, x8, y8), k_dot_q8_0_q8_0_p9c(NB * 32, x8, y8))) bad8++;
        }
        printf("  q4_0.q8_0 (%d block pairs): P8 vs P9-compiled mismatches %ld, P8 vs P9-msum (bits/table/xscvhpdp) mismatches %ld; "
               "q8_0.q8_0 P8 vs P9 mismatches %ld (rows=%d)\n", ROWS * NB, bad4c, bad4h, bad8, ROWS);
        printf("  (sanity) max relative error of P8 q4_0 dot vs double reference: %.3g\n", maxrel);
        fail |= bad4c || bad4h || bad8;
    }

    /* attention_topk_collapsed end-to-end: P8 vs P9 header */
    {
        long bad = 0, cases = 0;
        for (int sl = 1; sl <= 96; sl += 5)
            for (int topk = 1; topk <= 70; topk += 23) {
                const int hd = 64;
                float *Q, *K, *V, *o8, *o9;
                posix_memalign((void **)&Q, 64, sl * hd * 4); posix_memalign((void **)&K, 64, sl * hd * 4);
                posix_memalign((void **)&V, 64, sl * hd * 4); posix_memalign((void **)&o8, 64, sl * hd * 4);
                posix_memalign((void **)&o9, 64, sl * hd * 4);
                for (int i = 0; i < sl * hd; i++) { Q[i] = runif(-1, 1); K[i] = runif(-1, 1); V[i] = runif(-1, 1); }
                k_attn_topk_p8(o8, Q, K, V, sl, hd, topk);
                k_attn_topk_p9h(o9, Q, K, V, sl, hd, topk);
                if (memcmp(o8, o9, sl * hd * 4)) bad++;
                cases++;
                free(Q); free(K); free(V); free(o8); free(o9);
            }
        printf("  attention_topk_collapsed P8 vs P9-header mismatches: %ld / %ld configs\n", bad, cases);
        fail |= bad != 0;
    }
    printf("== check %s\n", fail ? "FAILED" : "PASSED");
    free(orig); free(ref); free(w);
    return fail;
}

/*============================== timing ==============================*/
typedef struct {
    float *orig, *work; int n; vector unsigned char pat; float amp, thr;
    const vector float *a, *b; const vector unsigned char *pt; vector float *o; int nv;
    const float *in; float *out; const vector unsigned char *hp;
    const block_q4_0 *x4; const block_q8_0 *x8, *y8; int nq;
    const uint16_t *h; float *f;
    volatile float sink;
    void *fn;
} ctx_t;

typedef void (*tfn)(ctx_t *);
static void t_memcpy(ctx_t *c) { memcpy(c->work, c->orig, c->n * 4); }
static void t_ic(ctx_t *c) { memcpy(c->work, c->orig, c->n * 4); ((void (*)(float *, int, vector unsigned char, float))c->fn)(c->work, c->n, c->pat, c->amp); }
static void t_top4(ctx_t *c) { c->sink = ((float (*)(const float *, int))c->fn)(c->orig, c->n); }
static void t_mask(ctx_t *c) { ((void (*)(float *, int, float))c->fn)(c->work, c->n, c->thr); }
static void t_kth(ctx_t *c) { c->sink = k_kth_p8(c->orig, c->n, 64); }
static void t_ps(ctx_t *c) { ((void (*)(const vector float *, const vector float *, const vector unsigned char *, vector float *, int))c->fn)(c->a, c->b, c->pt, c->o, c->nv); }
static void t_mh(ctx_t *c) { ((void (*)(const float *, float *, int, const vector unsigned char *, float, float))c->fn)(c->in, c->out, c->nv, c->hp, c->thr, c->amp); }
static void t_dot4(ctx_t *c) { c->sink = ((float (*)(int, const block_q4_0 *, const block_q8_0 *))c->fn)(c->nq, c->x4, c->y8); }
static void t_dot8(ctx_t *c) { c->sink = ((float (*)(int, const block_q8_0 *, const block_q8_0 *))c->fn)(c->nq, c->x8, c->y8); }
static void t_cvt(ctx_t *c) { ((void (*)(const uint16_t *, float *, int))c->fn)(c->h, c->f, c->n); }

/* returns median cycles per call; also prints */
static double time_calls(int fd, tfn f, ctx_t *c, long calls, double *out_min, double *out_ghz) {
    double cy[9], gz[9];
    for (long i = 0; i < calls / 4 + 1; i++) f(c); /* warm */
    for (int r = 0; r < 9; r++) {
        uint64_t c0 = cyc_read(fd), t0 = tb_now();
        for (long i = 0; i < calls; i++) f(c);
        uint64_t t1 = tb_now(), c1 = cyc_read(fd);
        cy[r] = (double)(c1 - c0) / calls;
        gz[r] = (c1 - c0) / ((t1 - t0) / TB_HZ) / 1e9;
    }
    double mn = cy[0]; for (int r = 1; r < 9; r++) if (cy[r] < mn) mn = cy[r];
    if (out_min) *out_min = mn;
    if (out_ghz) *out_ghz = median(gz, 9);
    return median(cy, 9);
}

static void do_time(int cpu) {
    pin_cpu(cpu);
    int fd = cyc_open();
    if (fd < 0) perror("perf_event_open");
    ctx_t c; memset(&c, 0, sizeof c);
    printf("== single-thread timing on cpu %d (cycles: perf user cycles; median of 9 reps, min also shown)\n", cpu);
    printf("%-26s %-5s %9s %10s %10s %9s %7s\n", "kernel", "var", "items", "cyc/call", "min", "cyc/item", "GHz");

    const int MAXN = 4096;
    posix_memalign((void **)&c.orig, 64, MAXN * 4 + 256);
    posix_memalign((void **)&c.work, 64, MAXN * 4 + 256);
    uint8_t p[16]; for (int j = 0; j < 16; j++) p[j] = (uint8_t)(r32() & 31);
    memcpy(&c.pat, p, 16); c.amp = 1.2f;

    int ns[] = {16, 37, 64, 100, 256, 1024, 4096};
    for (size_t k = 0; k < sizeof ns / sizeof ns[0]; k++) {
        c.n = ns[k];
        for (int i = 0; i < c.n; i++) c.orig[i] = runif(-8, 8);
        long calls = 2000000 / c.n + 200;
        double mn, gz;
        double base_cp = time_calls(fd, t_memcpy, &c, calls, &mn, &gz);
        char lab[64];
        snprintf(lab, sizeof lab, "memcpy-only n=%d", c.n);
        printf("%-26s %-5s %9d %10.1f %10.1f %9.3f %7.2f\n", lab, "-", c.n, base_cp, mn, base_cp / c.n, gz);
        struct { const char *v; void *fn; } V[] = {{"p8", (void *)k_ic_scores_p8}, {"p9c", (void *)k_ic_scores_p9c},
                                                   {"p8h", (void *)k_ic_scores_p8h}, {"p9h", (void *)k_ic_scores_p9h}};
        double b8 = 0;
        for (int v = 0; v < 4; v++) {
            c.fn = V[v].fn;
            double med = time_calls(fd, t_ic, &c, calls, &mn, &gz) - base_cp;
            if (v == 0) b8 = med;
            snprintf(lab, sizeof lab, "ic_scores(-memcpy) n=%d", c.n);
            printf("%-26s %-5s %9d %10.1f %10.1f %9.3f %7.2f   x%.2f vs p8\n", lab, V[v].v, c.n, med, mn - base_cp, med / c.n, gz, b8 / med);
        }
        struct { const char *v; void *fn; } T[] = {{"p8scl", (void *)k_top4_scalar_p8}, {"p8", (void *)k_top4_p8},
                                                   {"p8vsx", (void *)k_top4_vsx_p8h}, {"p9vsx", (void *)k_top4_vsx_p9h}};
        for (int v = 0; v < 4; v++) {
            c.fn = T[v].fn;
            double med = time_calls(fd, t_top4, &c, calls, &mn, &gz);
            if (v == 0) b8 = med;
            snprintf(lab, sizeof lab, "top4_threshold n=%d", c.n);
            printf("%-26s %-5s %9d %10.1f %10.1f %9.3f %7.2f   x%.2f vs p8scl\n", lab, T[v].v, c.n, med, mn, med / c.n, gz, b8 / med);
        }
    }
    int nm[] = {13, 64, 255, 1024, 4096};
    for (size_t k = 0; k < sizeof nm / sizeof nm[0]; k++) {
        c.n = nm[k];
        for (int i = 0; i < c.n; i++) c.work[i] = runif(-8, 8);
        c.thr = 0.5f;
        long calls = 4000000 / c.n + 200;
        struct { const char *v; void *fn; } V[] = {{"p8", (void *)k_topk_mask_p8}, {"p9c", (void *)k_topk_mask_p9c},
                                                   {"p9h", (void *)k_topk_mask_p9h}};
        double b8 = 0, mn, gz; char lab[64];
        for (int v = 0; v < 3; v++) {
            c.fn = V[v].fn;
            double med = time_calls(fd, t_mask, &c, calls, &mn, &gz);
            if (v == 0) b8 = med;
            snprintf(lab, sizeof lab, "topk_mask n=%d", c.n);
            printf("%-26s %-5s %9d %10.1f %10.1f %9.3f %7.2f   x%.2f vs p8\n", lab, V[v].v, c.n, med, mn, med / c.n, gz, b8 / med);
        }
    }
    {   /* context: quickselect cost (unchanged scalar) */
        double mn, gz;
        c.n = 1024; for (int i = 0; i < c.n; i++) c.orig[i] = runif(-8, 8);
        double med = time_calls(fd, t_kth, &c, 5000, &mn, &gz);
        printf("%-26s %-5s %9d %10.1f %10.1f %9.3f %7.2f\n", "find_kth_largest n=1024 k=64", "p8", 1024, med, mn, med / 1024, gz);
    }
    {   /* varying-pattern permute stream */
        const int NV = 512;
        vector float *a, *b, *o; vector unsigned char *pt;
        posix_memalign((void **)&a, 128, NV * 16); posix_memalign((void **)&b, 128, NV * 16);
        posix_memalign((void **)&o, 128, NV * 16); posix_memalign((void **)&pt, 128, NV * 16);
        for (int i = 0; i < NV; i++) { float f[4] = {1, 2, 3, 4}; memcpy(&a[i], f, 16); memcpy(&b[i], f, 16);
            uint8_t pp[16]; for (int j = 0; j < 16; j++) pp[j] = (uint8_t)r32(); memcpy(&pt[i], pp, 16); }
        c.a = a; c.b = b; c.pt = pt; c.o = o; c.nv = NV;
        double b8 = 0, mn, gz;
        struct { const char *v; void *fn; } V[] = {{"p8", (void *)k_perm_stream_p8}, {"p9c", (void *)k_perm_stream_p9c}};
        for (int v = 0; v < 2; v++) {
            c.fn = V[v].fn;
            double med = time_calls(fd, t_ps, &c, 20000, &mn, &gz);
            if (v == 0) b8 = med;
            printf("%-26s %-5s %9d %10.1f %10.1f %9.3f %7.2f   x%.2f vs p8\n", "perm_stream (vary pattern)", V[v].v, NV, med, mn, med / NV, gz, b8 / med);
        }
    }
    {   /* 16-pattern multi-head (register pressure) */
        const int NB = 64;
        float *in, *out; vector unsigned char hp[16];
        posix_memalign((void **)&in, 128, NB * 32 * 4); posix_memalign((void **)&out, 128, NB * 64 * 4);
        for (int i = 0; i < NB * 32; i++) in[i] = runif(-4, 4);
        for (int h = 0; h < 16; h++) { uint8_t pp[16]; for (int j = 0; j < 16; j++) pp[j] = (uint8_t)(r32() & 31); memcpy(&hp[h], pp, 16); }
        c.in = in; c.out = out; c.hp = hp; c.nv = NB; c.thr = 0.0f; c.amp = 1.2f;
        double b8 = 0, mn, gz;
        struct { const char *v; void *fn; } V[] = {{"p8", (void *)k_multi_head_p8}, {"p9c", (void *)k_multi_head_p9c}};
        for (int v = 0; v < 2; v++) {
            c.fn = V[v].fn;
            double med = time_calls(fd, t_mh, &c, 20000, &mn, &gz);
            if (v == 0) b8 = med;
            printf("%-26s %-5s %9d %10.1f %10.1f %9.3f %7.2f   x%.2f vs p8\n", "multi_head 16 pats (perm)", V[v].v, NB * 16, med, mn, med / (NB * 16), gz, b8 / med);
        }
    }
    {   /* dots */
        const int NBk = 128;
        block_q4_0 *x4; block_q8_0 *x8, *y8;
        posix_memalign((void **)&x4, 128, NBk * sizeof *x4); posix_memalign((void **)&x8, 128, NBk * sizeof *x8);
        posix_memalign((void **)&y8, 128, NBk * sizeof *y8);
        for (int b = 0; b < NBk; b++) {
            x4[b].d = 0x3C00 ^ (r32() & 0x03FF); x8[b].d = 0x3800 ^ (r32() & 0x03FF); y8[b].d = 0x3400 ^ (r32() & 0x03FF);
            for (int j = 0; j < 16; j++) x4[b].qs[j] = (uint8_t)r32();
            for (int j = 0; j < 32; j++) { x8[b].qs[j] = (int8_t)r32(); y8[b].qs[j] = (int8_t)r32(); }
        }
        c.x4 = x4; c.x8 = x8; c.y8 = y8; c.nq = NBk * 32;
        double b8 = 0, mn, gz;
        struct { const char *v; void *fn; } V[] = {{"p8", (void *)k_dot_q4_0_q8_0_p8}, {"p9c", (void *)k_dot_q4_0_q8_0_p9c},
                                                   {"p9h", (void *)k_dot_q4_0_q8_0_p9h}, {"p9bit", (void *)k_dot_q4_0_q8_0_p9t},
                                                   {"p9hw", (void *)k_dot_q4_0_q8_0_p9x}};
        for (int v = 0; v < 5; v++) {
            c.fn = V[v].fn;
            double med = time_calls(fd, t_dot4, &c, 50000, &mn, &gz);
            if (v == 0) b8 = med;
            printf("%-26s %-5s %9d %10.1f %10.1f %9.3f %7.2f   x%.2f vs p8\n", "dot q4_0.q8_0 n=4096", V[v].v, NBk, med, mn, med / NBk, gz, b8 / med);
        }
        struct { const char *v; void *fn; } W[] = {{"p8", (void *)k_dot_q8_0_q8_0_p8}, {"p9c", (void *)k_dot_q8_0_q8_0_p9c}};
        for (int v = 0; v < 2; v++) {
            c.fn = W[v].fn;
            double med = time_calls(fd, t_dot8, &c, 50000, &mn, &gz);
            if (v == 0) b8 = med;
            printf("%-26s %-5s %9d %10.1f %10.1f %9.3f %7.2f   x%.2f vs p8\n", "dot q8_0.q8_0 n=4096", W[v].v, NBk, med, mn, med / NBk, gz, b8 / med);
        }
    }
    {   /* fp16 conversion */
        const int N = 4096;
        uint16_t *h; float *f;
        posix_memalign((void **)&h, 128, N * 2); posix_memalign((void **)&f, 128, N * 4);
        for (int i = 0; i < N; i++) h[i] = (uint16_t)(r32() & 0x7BFF);
        c.h = h; c.f = f; c.n = N;
        double b8 = 0, mn, gz;
        struct { const char *v; void *fn; } V[] = {{"p8", (void *)k_fp16_cvt_p8}, {"p9c", (void *)k_fp16_cvt_p9c}};
        for (int v = 0; v < 2; v++) {
            c.fn = V[v].fn;
            double med = time_calls(fd, t_cvt, &c, 2000, &mn, &gz);
            if (v == 0) b8 = med;
            printf("%-26s %-5s %9d %10.1f %10.1f %9.3f %7.2f   x%.2f vs p8\n", "fp16->fp32 x4096", V[v].v, N, med, mn, med / N, gz, b8 / med);
        }
    }
}

/*============================ threads ============================*/
typedef struct {
    int cpu, kind, var; long iters; pthread_barrier_t *bar;
    double cyc_per_call, sec;
} targ_t;

static void *thr_main(void *p) {
    targ_t *a = p;
    pin_cpu(a->cpu);
    int fd = cyc_open();
    const int N = 1024;
    float *orig, *work;
    posix_memalign((void **)&orig, 128, N * 4); posix_memalign((void **)&work, 128, N * 4);
    uint64_t s = 1234567 + a->cpu;
    for (int i = 0; i < N; i++) orig[i] = (float)((rng_next(&s) >> 40) % 1600) / 100.0f - 8.0f;
    vector unsigned char pat = vec_splats((unsigned char)3);
    const int NBk = 128;
    block_q4_0 *x4; block_q8_0 *y8;
    posix_memalign((void **)&x4, 128, NBk * sizeof *x4); posix_memalign((void **)&y8, 128, NBk * sizeof *y8);
    for (int b = 0; b < NBk; b++) {
        x4[b].d = 0x3C00; y8[b].d = 0x3400;
        for (int j = 0; j < 16; j++) x4[b].qs[j] = (uint8_t)rng_next(&s);
        for (int j = 0; j < 32; j++) y8[b].qs[j] = (int8_t)rng_next(&s);
    }
    void (*ic)(float *, int, vector unsigned char, float) = a->var ? k_ic_scores_p9h : k_ic_scores_p8;
    float (*d4)(int, const block_q4_0 *, const block_q8_0 *) = a->var ? k_dot_q4_0_q8_0_p9h : k_dot_q4_0_q8_0_p8;
    volatile float sink = 0;
    for (long i = 0; i < a->iters / 10; i++) {   /* warm */
        if (a->kind == 0) { memcpy(work, orig, N * 4); ic(work, N, pat, 1.2f); } else sink += d4(NBk * 32, x4, y8);
    }
    pthread_barrier_wait(a->bar);
    uint64_t c0 = cyc_read(fd), t0 = tb_now();
    for (long i = 0; i < a->iters; i++) {
        if (a->kind == 0) { memcpy(work, orig, N * 4); ic(work, N, pat, 1.2f); } else sink += d4(NBk * 32, x4, y8);
    }
    uint64_t t1 = tb_now(), c1 = cyc_read(fd);
    a->cyc_per_call = (double)(c1 - c0) / a->iters;
    a->sec = (t1 - t0) / TB_HZ;
    (void)sink;
    close(fd);
    return NULL;
}

static void do_threads(void) {
    int Ts[] = {1, 16, 32, 64};
    const char *kn[] = {"ic_scores n=1024 (+memcpy)", "dot q4_0.q8_0 n=4096"};
    long iters[] = {20000, 40000};
    printf("== thread scaling (cpu map: 16=one thread/core, 32=2/core, 64=4/core; both sockets)\n");
    printf("%-28s %-4s %4s %12s %12s %12s %9s\n", "kernel", "var", "T", "cyc/call/thr", "calls/s tot", "per-thr eff", "vs p8");
    for (int kind = 0; kind < 2; kind++)
        for (size_t ti = 0; ti < 4; ti++) {
            double tot8 = 0;
            for (int var = 0; var < 2; var++) {
                int T = Ts[ti];
                pthread_t th[64]; targ_t A[64]; pthread_barrier_t bar;
                pthread_barrier_init(&bar, NULL, T);
                for (int j = 0; j < T; j++) {
                    int cpu = (T == 1) ? 8 : (T == 16) ? 4 * j : (T == 32) ? 4 * (j / 2) + (j % 2) : j;
                    A[j] = (targ_t){.cpu = cpu, .kind = kind, .var = var, .iters = iters[kind], .bar = &bar};
                    pthread_create(&th[j], NULL, thr_main, &A[j]);
                }
                double cyc = 0, maxsec = 0;
                for (int j = 0; j < T; j++) { pthread_join(th[j], NULL); cyc += A[j].cyc_per_call; if (A[j].sec > maxsec) maxsec = A[j].sec; }
                pthread_barrier_destroy(&bar);
                cyc /= T;
                double tput = T * (double)iters[kind] / maxsec;
                static double tput1[2][2];
                if (T == 1) tput1[kind][var] = tput;
                if (var == 0) tot8 = tput;
                printf("%-28s %-4s %4d %12.1f %12.4g %11.1f%% %8.2fx\n", kn[kind], var ? "p9h" : "p8", T, cyc, tput,
                       100.0 * tput / (T * tput1[kind][var]), tput / tot8);
            }
        }
}

int main(int argc, char **argv) {
    for (uint32_t h = 0; h < 65536; h++) ggml_table_f32_f16[h] = fp16_to_fp32_bits((uint16_t)h);
    const char *mode = argc > 1 ? argv[1] : "check";
    if (!strcmp(mode, "check")) return do_check(argc > 2 ? atol(argv[2]) : 1000000);
    if (!strcmp(mode, "time")) { do_time(argc > 2 ? atoi(argv[2]) : 8); return 0; }
    if (!strcmp(mode, "threads")) { do_threads(); return 0; }
    fprintf(stderr, "usage: %s check [trials] | time [cpu] | threads\n", argv[0]);
    return 2;
}
