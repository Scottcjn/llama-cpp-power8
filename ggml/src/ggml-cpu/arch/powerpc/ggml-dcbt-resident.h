/*
 * ggml-dcbt-resident.h - dcbt cache prefetch helpers for POWER
 *
 * Correction, 2026-12-16: earlier versions said these macros kept data
 * "resident" in L2/L3. They did not.
 *
 *   - The old form, "dcbt 16, %0, 0", does not set TH=16. The assembler reads
 *     it as RA=r16, RB=addr, TH=0: an ordinary prefetch of (addr + r16), which
 *     is usually the wrong address.
 *   - dcbt has no "resident" hint. TH=16 is the transient hint (dcbtt), which
 *     says the data will probably be used only briefly.
 *
 * All macros now issue an ordinary prefetch of the address they are given. It
 * is only a hint: the line can be evicted at any time. The old names are kept
 * so that existing code still compiles. No speedup is claimed for this header.
 */

#ifndef GGML_DCBT_RESIDENT_H
#define GGML_DCBT_RESIDENT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __powerpc__

/* Ordinary prefetch of the cache line that holds addr (RA=0, RB=addr, TH=0) */
#define DCBT_PREFETCH(addr) \
    __asm__ __volatile__("dcbt 0, %0" : : "r"(addr) : "memory")

/* Old names, kept for compatibility. All are ordinary prefetches. */
#define DCBT_RESIDENT_L3(addr) DCBT_PREFETCH(addr)
#define DCBT_RESIDENT_L2(addr) DCBT_PREFETCH(addr)
#define DCBT_TRANSIENT(addr)   DCBT_PREFETCH(addr)

/* Prefetch for store (dcbtst) */
#define DCBTST_HINT(addr) \
    __asm__ __volatile__("dcbtst 0, %0" : : "r"(addr) : "memory")

/* Cache line size on POWER8 */
#define POWER8_CACHE_LINE 128

/* Touch every cache line of a buffer. Only useful for buffers that fit in cache. */
static inline void dcbt_resident_weights(const void* base, size_t bytes) {
    const size_t CACHE_LINE = POWER8_CACHE_LINE;
    const char* p = (const char*)base;
    const char* end = p + bytes;

    while (p < end) {
        DCBT_RESIDENT_L3(p);
        p += CACHE_LINE;
    }
}

/* Prefetch weight block with stride (for interleaved access) */
static inline void dcbt_resident_strided(const void* base, size_t count, size_t stride) {
    const char* p = (const char*)base;
    for (size_t i = 0; i < count; i++) {
        DCBT_RESIDENT_L3(p);
        p += stride;
    }
}

/* Prefetch Q4_K block (256 bytes typical) */
static inline void dcbt_q4k_block(const void* block) {
    const char* p = (const char*)block;
    DCBT_RESIDENT_L3(p);
    DCBT_RESIDENT_L3(p + 128);
}

/* Prefetch Q8_0 block (34 bytes, round up to cache line) */
static inline void dcbt_q8_block(const void* block) {
    DCBT_RESIDENT_L3(block);
}

/* Batch prefetch for matmul weights */
static inline void dcbt_matmul_weights(const void* A, size_t A_bytes,
                                        const void* B, size_t B_bytes) {
    dcbt_resident_weights(A, A_bytes);
    dcbt_resident_weights(B, B_bytes);
}

#else
/* Non-POWER stubs */
#define DCBT_PREFETCH(addr) ((void)0)
#define DCBT_RESIDENT_L3(addr) ((void)0)
#define DCBT_RESIDENT_L2(addr) ((void)0)
#define DCBT_TRANSIENT(addr) ((void)0)
#define DCBTST_HINT(addr) ((void)0)
#define POWER8_CACHE_LINE 64

static inline void dcbt_resident_weights(const void* base, size_t bytes) { (void)base; (void)bytes; }
static inline void dcbt_resident_strided(const void* base, size_t count, size_t stride) { (void)base; (void)count; (void)stride; }
static inline void dcbt_q4k_block(const void* block) { (void)block; }
static inline void dcbt_q8_block(const void* block) { (void)block; }
static inline void dcbt_matmul_weights(const void* A, size_t A_bytes, const void* B, size_t B_bytes) { (void)A; (void)A_bytes; (void)B; (void)B_bytes; }

#endif /* __powerpc__ */

#endif /* GGML_DCBT_RESIDENT_H */
