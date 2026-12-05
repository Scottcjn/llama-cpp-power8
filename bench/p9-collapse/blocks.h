// SPDX-License-Identifier: Apache-2.0
/* blocks.h - ggml Q4_0 / Q8_0 block layout + fp16->fp32 converters used by the dot kernels */
#ifndef P9PERM_BLOCKS_H
#define P9PERM_BLOCKS_H
#include <stdint.h>
#include <string.h>

typedef uint16_t ggml_half;
#define QK4_0 32
#define QK8_0 32
typedef struct { ggml_half d; uint8_t qs[QK4_0 / 2]; } block_q4_0;   /* 18 bytes */
typedef struct { ggml_half d; int8_t  qs[QK8_0];     } block_q8_0;   /* 34 bytes */

/* upstream ggml non-native path: 256 KiB lookup table filled at init */
extern float ggml_table_f32_f16[1 << 16];
static inline float fp16_to_fp32_table(uint16_t h) { return ggml_table_f32_f16[h]; }

/* upstream ggml_compute_fp16_to_fp32 (bit manipulation, no FP16 hardware) */
static inline float fp32_from_bits_(uint32_t w) { float f; memcpy(&f, &w, 4); return f; }
static inline uint32_t fp32_to_bits_(float f) { uint32_t w; memcpy(&w, &f, 4); return w; }
static inline float fp16_to_fp32_bits(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value = fp32_from_bits_((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = UINT32_C(126) << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = fp32_from_bits_((two_w >> 17) | magic_mask) - magic_bias;
    const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    const uint32_t result = sign |
        (two_w < denormalized_cutoff ? fp32_to_bits_(denormalized_value) : fp32_to_bits_(normalized_value));
    return fp32_from_bits_(result);
}

#if defined(_ARCH_PWR9)
/* ISA 3.0 hardware conversion (same sequence upstream ggml uses under __POWER9_VECTOR__) */
static inline float fp16_to_fp32_p9(uint16_t h) {
    float f; double d;
    __asm__("mtvsrwz %x0,%2\n\t"
            "xscvhpdp %x0,%x0\n\t"
            "frsp %1,%0"
            : "=&d"(d), "=f"(f) : "r"(h));
    return f;
}
#endif
#endif
