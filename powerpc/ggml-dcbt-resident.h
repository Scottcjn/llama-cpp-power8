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

#ifdef __powerpc64__

/* Ordinary prefetch of the cache line that holds addr (RA=0, RB=addr, TH=0) */
#define DCBT_NORMAL(addr) \
    __asm__ __volatile__("dcbt 0, %0" : : "r"(addr))

/* Old names, kept for compatibility. All are ordinary prefetches. */
#define DCBT_RESIDENT_FULL(addr)     DCBT_NORMAL(addr)
#define DCBT_RESIDENT_PARTIAL(addr)  DCBT_NORMAL(addr)
#define DCBT_STREAM(addr, stream_id) do { (void)(stream_id); DCBT_NORMAL(addr); } while (0)

/* Touch every cache line of a buffer. Only useful for buffers that fit in cache. */
static inline void dcbt_resident_weights(const void* base, size_t bytes) {
    const size_t CACHE_LINE = 128;  /* POWER8 cache line */
    const char* p = (const char*)base;
    const char* end = p + bytes;

    while (p < end) {
        DCBT_RESIDENT_FULL(p);
        p += CACHE_LINE;
    }
}

/* Prefetch Q/K/V for attention */
static inline void dcbt_resident_qkv(
    const void* Q, const void* K, const void* V,
    size_t qkv_bytes
) {
    dcbt_resident_weights(Q, qkv_bytes);
    dcbt_resident_weights(K, qkv_bytes);
    dcbt_resident_weights(V, qkv_bytes);
}

/* Prefetch matmul weights and input */
static inline void dcbt_resident_matmul(
    const void* weights,
    size_t weight_bytes,
    const void* input,
    size_t input_bytes
) {
    dcbt_resident_weights(weights, weight_bytes);

    const size_t CACHE_LINE = 128;
    const char* p = (const char*)input;
    const char* end = p + input_bytes;
    while (p < end) {
        DCBT_NORMAL(p);
        p += CACHE_LINE;
    }
}

#else  /* not 64-bit POWER */

#define DCBT_RESIDENT_FULL(addr) (void)(addr)
#define DCBT_RESIDENT_PARTIAL(addr) (void)(addr)
#define DCBT_NORMAL(addr) (void)(addr)
#define DCBT_STREAM(addr, id) do { (void)(addr); (void)(id); } while (0)

static inline void dcbt_resident_weights(const void* base, size_t bytes) {
    (void)base; (void)bytes;
}
static inline void dcbt_resident_qkv(const void* Q, const void* K, const void* V, size_t qkv_bytes) {
    (void)Q; (void)K; (void)V; (void)qkv_bytes;
}
static inline void dcbt_resident_matmul(const void* weights, size_t weight_bytes,
                                        const void* input, size_t input_bytes) {
    (void)weights; (void)weight_bytes; (void)input; (void)input_bytes;
}

#endif  /* __powerpc64__ */

#endif  /* GGML_DCBT_RESIDENT_H */
