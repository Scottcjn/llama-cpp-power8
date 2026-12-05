// SPDX-License-Identifier: Apache-2.0
/* common.h - timing helpers for the p9-perm benchmarks (POWER timebase + perf cycles) */
#ifndef P9PERM_COMMON_H
#define P9PERM_COMMON_H
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sched.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>

#define TB_HZ 512000000.0   /* /proc/cpuinfo: timebase 512000000 */

static inline uint64_t tb_now(void) { return __builtin_ppc_get_timebase(); }

/* Per-thread user-mode cycle counter via perf_event_open (pid 0 = calling thread). */
static inline int cyc_open(void) {
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE;
    a.size = sizeof a;
    a.config = PERF_COUNT_HW_CPU_CYCLES;
    a.exclude_kernel = 1;
    a.exclude_hv = 1;
    return (int)syscall(__NR_perf_event_open, &a, 0, -1, -1, 0);
}
static inline uint64_t cyc_read(int fd) {
    uint64_t v = 0;
    if (fd < 0 || read(fd, &v, sizeof v) != sizeof v) return 0;
    return v;
}

static inline void pin_cpu(int cpu) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    sched_setaffinity(0, sizeof s, &s);
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static inline double median(double *v, int n) {
    qsort(v, n, sizeof *v, cmp_dbl);
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* xorshift64* PRNG, deterministic */
static inline uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}
#endif
