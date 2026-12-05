// SPDX-License-Identifier: Apache-2.0
/* kern_p9h.c - wrappers around ggml-p9-collapse.h.
 * -mcpu=power9 -DSFX=_p9h : the POWER9 paths
 * -mcpu=power8 -DSFX=_p8h : the header's fallback (must equal the P8 originals)
 *                           + the ISA-2.06 vectorized threshold, to attribute that win */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "blocks.h"
#define P9C_HAVE_GGML_BLOCKS 1
#if defined(P9C_USE_BITS)
#define P9C_FP16_TO_FP32(x) fp16_to_fp32_bits(x)
#elif defined(P9C_USE_HW)
#define P9C_FP16_TO_FP32(x) fp16_to_fp32_p9(x)
#endif
#include "ggml-p9-collapse.h"

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define F(name) CAT(name, SFX)

void F(k_ic_scores)(float *s, int n, vector unsigned char p, float a) {
    intelligent_collapse_scores(s, n, 8, p, a);
}
float F(k_top4)(const float *a, int n) { return approx_top4_threshold(a, n); }
float F(k_top4_vsx)(const float *a, int n) { return p9c_top4_threshold_vsx(a, n); }
void F(k_topk_mask)(float *s, int n, float t) { apply_topk_mask_vsx(s, n, t); }
void F(k_attn_ic)(float *o, const float *q, const float *k, const float *v, int sl, int hd, int layer) {
    attention_intelligent(o, q, k, v, sl, hd, layer);
}
void F(k_attn_topk)(float *o, const float *q, const float *k, const float *v, int sl, int hd, int topk) {
    attention_topk_collapsed(o, q, k, v, sl, hd, 0, 0, topk);
}
#if defined(_ARCH_PWR9)
float F(k_dot_q4_0_q8_0)(int n, const block_q4_0 *x, const block_q8_0 *y) {
    return p9c_vec_dot_q4_0_q8_0(n, x, y);
}
int F(k_first_winner)(vector float c, vector float t) { return p9c_first_winner_lane(c, t); }
unsigned F(k_extract_byte)(vector unsigned char v, unsigned i) { return p9c_extract_byte(v, i); }
#endif
