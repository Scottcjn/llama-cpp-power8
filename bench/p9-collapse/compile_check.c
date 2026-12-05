// SPDX-License-Identifier: Apache-2.0
/* compile_check.c - include order used by quants.c / ggml-pse-integration.h:
 * power8-compat.h first (it defines __POWER9_VECTOR__ on POWER8), then the
 * collapse header. Built with the ggml-cpu warning flags for -mcpu=power8
 * and -mcpu=power9; the Makefile then checks the power8 object for ISA 3.0
 * instructions. */
#include "power8-compat.h"
#include "ggml-p9-collapse.h"

float cc_top4(const float *a, int n);
void cc_ic(float *s, int n, vector unsigned char p, float a);
void cc_mask(float *s, int n, float t);
int cc_active(void);

float cc_top4(const float *a, int n) { return approx_top4_threshold(a, n); }
void cc_ic(float *s, int n, vector unsigned char p, float a) { intelligent_collapse_scores(s, n, 8, p, a); }
void cc_mask(float *s, int n, float t) { apply_topk_mask_vsx(s, n, t); }
int cc_active(void) { return GGML_P9_COLLAPSE_ACTIVE; }
