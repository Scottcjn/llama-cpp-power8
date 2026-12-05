// SPDX-License-Identifier: Apache-2.0
/* micro.c - per-instruction latency / reciprocal-throughput microbenchmarks
 * for POWER8 (ISA 2.07) vs POWER9 (ISA 3.0) vector instructions.
 *
 * Latency  = one dependency chain of 64 copies of the op.
 * Throughput = 12 independent chains interleaved (16 x 12 = 192 ops/iter).
 * Cycles come from perf_event_open(CPU_CYCLES, user only), wall time from mftb.
 *
 * Build: gcc -O2 -mcpu=power9 micro.c -o micro
 */
#include "common.h"

#define S(x) #x
#define R4(x) x x x x
#define R16(x) R4(R4(x))
#define R64(x) R4(R16(x))

/* 12 independent chains on VRs 0..11 (VR form), constants in v12,v13 */
#define T12V(op, tail) R16( \
    op " 0,0"  tail "\n\t" op " 1,1"  tail "\n\t" op " 2,2"  tail "\n\t" op " 3,3"  tail "\n\t" \
    op " 4,4"  tail "\n\t" op " 5,5"  tail "\n\t" op " 6,6"  tail "\n\t" op " 7,7"  tail "\n\t" \
    op " 8,8"  tail "\n\t" op " 9,9"  tail "\n\t" op " 10,10" tail "\n\t" op " 11,11" tail "\n\t")
/* same chains addressed as VSRs 32..43 (VSX form), constants in vs44,vs45 */
#define T12X(op, tail) R16( \
    op " 32,32" tail "\n\t" op " 33,33" tail "\n\t" op " 34,34" tail "\n\t" op " 35,35" tail "\n\t" \
    op " 36,36" tail "\n\t" op " 37,37" tail "\n\t" op " 38,38" tail "\n\t" op " 39,39" tail "\n\t" \
    op " 40,40" tail "\n\t" op " 41,41" tail "\n\t" op " 42,42" tail "\n\t" op " 43,43" tail "\n\t")
/* chains in the LOW half of the VSX file (VSR 0..11 = FPR overlap): only reachable by xx* forms */
#define T12L(op, tail) R16( \
    op " 0,0" tail "\n\t" op " 1,1" tail "\n\t" op " 2,2" tail "\n\t" op " 3,3" tail "\n\t" \
    op " 4,4" tail "\n\t" op " 5,5" tail "\n\t" op " 6,6" tail "\n\t" op " 7,7" tail "\n\t" \
    op " 8,8" tail "\n\t" op " 9,9" tail "\n\t" op " 10,10" tail "\n\t" op " 11,11" tail "\n\t")

#define VCLOB "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15"
#define FCLOB "vs0","vs1","vs2","vs3","vs4","vs5","vs6","vs7","vs8","vs9","vs10","vs11","vs12","vs13"
#define GCLOB "r5","r6","r7","r8","r9","r10","r11","r12"

static unsigned char g_buf[4096] __attribute__((aligned(128)));

/* each kernel: void f(long iters) */
typedef void (*kfn)(long);
typedef struct { const char *name; kfn f; double ops_per_iter; const char *isa; } micro_t;

#define MK(name, body, nops, isa, ...) \
    static void name(long it) { \
        unsigned char *p = g_buf; \
        for (long i = 0; i < it; i++) \
            __asm__ __volatile__(body : : "b"(p) : __VA_ARGS__, "memory"); \
    }

/* ---------------- permutes ---------------- */
MK(lat_vperm,   R64("vperm 0,0,1,2\n\t"),   64, "2.07", VCLOB)
MK(lat_vpermr,  R64("vpermr 0,0,1,2\n\t"),  64, "3.0",  VCLOB)
MK(lat_xxperm,  R64("xxperm 32,33,34\n\t"), 64, "3.0",  VCLOB)   /* XT is also a source */
MK(lat_xxpermr, R64("xxpermr 32,33,34\n\t"),64, "3.0",  VCLOB)
MK(lat_xxpermL, R64("xxpermr 0,1,2\n\t"),   64, "3.0",  FCLOB)   /* low-half VSRs */
MK(lat_vperm_cpl, R64("xxlnor 34,34,34\n\tvperm 0,0,1,2\n\t"), 64, "2.07", VCLOB) /* per-use complement (P8 LE, varying pattern) */
MK(lat_xxlnor,  R64("xxlnor 32,32,32\n\t"), 64, "2.07", VCLOB)
MK(lat_swap,    R64("xxpermdi 32,32,32,2\n\t"), 64, "2.07", VCLOB)

MK(tp_vperm,    T12V("vperm", ",12,13"),  192, "2.07", VCLOB)
MK(tp_vpermr,   T12V("vpermr", ",12,13"), 192, "3.0",  VCLOB)
MK(tp_xxpermr2, R16("xxpermr 32,44,45\n\txxpermr 33,44,45\n\txxpermr 34,44,45\n\txxpermr 35,44,45\n\t"
                    "xxpermr 36,44,45\n\txxpermr 37,44,45\n\txxpermr 38,44,45\n\txxpermr 39,44,45\n\t"
                    "xxpermr 40,44,45\n\txxpermr 41,44,45\n\txxpermr 42,44,45\n\txxpermr 43,44,45\n\t"), 192, "3.0", VCLOB)
MK(tp_xxpermL,  R16("xxpermr 0,12,13\n\txxpermr 1,12,13\n\txxpermr 2,12,13\n\txxpermr 3,12,13\n\t"
                    "xxpermr 4,12,13\n\txxpermr 5,12,13\n\txxpermr 6,12,13\n\txxpermr 7,12,13\n\t"
                    "xxpermr 8,12,13\n\txxpermr 9,12,13\n\txxpermr 10,12,13\n\txxpermr 11,12,13\n\t"), 192, "3.0", FCLOB)
MK(tp_swap,     T12X("xxpermdi", ",44,2"), 192, "2.07", VCLOB)
MK(tp_xxlnor,   R16("xxlnor 32,44,44\n\txxlnor 33,44,44\n\txxlnor 34,44,44\n\txxlnor 35,44,44\n\t"
                    "xxlnor 36,44,44\n\txxlnor 37,44,44\n\txxlnor 38,44,44\n\txxlnor 39,44,44\n\t"
                    "xxlnor 40,44,44\n\txxlnor 41,44,44\n\txxlnor 42,44,44\n\txxlnor 43,44,44\n\t"), 192, "2.07", VCLOB)

/* ---------------- compares ---------------- */
MK(lat_vcmpequb, R64("vcmpequb 0,0,1\n\t"), 64, "2.07", VCLOB)
MK(lat_vcmpneb,  R64("vcmpneb 0,0,1\n\t"),  64, "3.0",  VCLOB)
MK(lat_vcmpnezb, R64("vcmpnezb 0,0,1\n\t"), 64, "3.0",  VCLOB)
MK(lat_neb_p8,   R64("vcmpequb 0,0,1\n\tvnor 0,0,0\n\t"), 64, "2.07", VCLOB)
/* P8 emulation of vcmpnezb(a,b): ~(a==b) | (a==0) | (b==0)  */
MK(lat_nezb_p8,  R64("vcmpequb 3,0,1\n\tvcmpequb 4,0,12\n\tvcmpequb 5,1,12\n\tvor 4,4,5\n\tvorc 0,4,3\n\t"), 64, "2.07", VCLOB)
MK(tp_vcmpneb,   T12V("vcmpneb", ",12"), 192, "3.0", VCLOB)
MK(tp_vcmpequb,  T12V("vcmpequb", ",12"), 192, "2.07", VCLOB)
MK(lat_xvcmpgtsp, R64("xvcmpgtsp 32,32,33\n\t"), 64, "2.06", VCLOB)
MK(lat_xxsel,    R64("xxsel 32,32,33,34\n\t"), 64, "2.06", VCLOB)
MK(lat_xvmaddmsp, R64("xvmaddmsp 32,33,34\n\t"), 64, "2.06", VCLOB)
MK(tp_xvmaddmsp, T12X("xvmaddmsp", ",44"), 192, "2.06", VCLOB)

/* ---------------- absolute difference ---------------- */
MK(lat_vabsdub,  R64("vabsdub 0,0,1\n\t"), 64, "3.0", VCLOB)
MK(lat_absd_p8,  R64("vmaxub 3,0,1\n\tvminub 4,0,1\n\tvsububm 0,3,4\n\t"), 64, "2.07", VCLOB)
MK(tp_vabsdub,   T12V("vabsdub", ",12"), 192, "3.0", VCLOB)
MK(tp_absd_p8,   R16("vmaxub 4,0,12\n\tvminub 5,0,12\n\tvsububm 0,4,5\n\t"
                     "vmaxub 6,1,12\n\tvminub 7,1,12\n\tvsububm 1,6,7\n\t"
                     "vmaxub 8,2,12\n\tvminub 9,2,12\n\tvsububm 2,8,9\n\t"
                     "vmaxub 10,3,12\n\tvminub 11,3,12\n\tvsububm 3,10,11\n\t"), 64, "2.07", VCLOB) /* 64 absd-equivalents */

/* ---------------- multiply-sum ---------------- */
MK(lat_vmsummbm, R64("vmsummbm 0,1,2,0\n\t"), 64, "2.03", VCLOB)
MK(lat_vmsumubm, R64("vmsumubm 0,1,2,0\n\t"), 64, "2.03", VCLOB)
MK(lat_vmsumudm, R64("vmsumudm 0,1,2,0\n\t"), 64, "3.0",  VCLOB)
MK(lat_vsum4sbs, R64("vsum4sbs 0,1,0\n\t"),   64, "2.03", VCLOB)
MK(lat_vmulesb,  R64("vmulesb 0,0,1\n\t"),    64, "2.03", VCLOB)
MK(tp_vmsummbm,  R16("vmsummbm 0,12,13,0\n\tvmsummbm 1,12,13,1\n\tvmsummbm 2,12,13,2\n\tvmsummbm 3,12,13,3\n\t"
                     "vmsummbm 4,12,13,4\n\tvmsummbm 5,12,13,5\n\tvmsummbm 6,12,13,6\n\tvmsummbm 7,12,13,7\n\t"
                     "vmsummbm 8,12,13,8\n\tvmsummbm 9,12,13,9\n\tvmsummbm 10,12,13,10\n\tvmsummbm 11,12,13,11\n\t"), 192, "2.03", VCLOB)
MK(tp_vmsumudm,  R16("vmsumudm 0,12,13,0\n\tvmsumudm 1,12,13,1\n\tvmsumudm 2,12,13,2\n\tvmsumudm 3,12,13,3\n\t"
                     "vmsumudm 4,12,13,4\n\tvmsumudm 5,12,13,5\n\tvmsumudm 6,12,13,6\n\tvmsumudm 7,12,13,7\n\t"
                     "vmsumudm 8,12,13,8\n\tvmsumudm 9,12,13,9\n\tvmsumudm 10,12,13,10\n\tvmsumudm 11,12,13,11\n\t"), 192, "3.0", VCLOB)
MK(tp_vmulesb,   T12V("vmulesb", ",12"), 192, "2.03", VCLOB)

/* ---------------- extract / count (vector -> GPR) ---------------- */
/* vextublx RT,RA,VRB : byte at variable index RA. chain through the index: v0 = {0..15} */
MK(lat_vextublx, "lxv 32,0(%0)\n\tli 9,3\n\t" R64("vextublx 9,9,0\n\t"), 64, "3.0", VCLOB, GCLOB)
MK(tp_vextublx,  "li 4,5\n\t" R16("vextublx 5,4,0\n\tvextublx 6,4,1\n\tvextublx 7,4,2\n\tvextublx 8,4,3\n\t"
                                  "vextublx 9,4,4\n\tvextublx 10,4,5\n\tvextublx 11,4,6\n\tvextublx 12,4,7\n\t"), 128, "3.0", VCLOB, GCLOB, "r4")
/* P8 variable-index byte extract: store vector to L1, then indexed byte load (chain through index) */
MK(lat_extract_p8, "lxv 32,0(%0)\n\tli 9,3\n\tstvx 0,0,%0\n\t" R64("lbzx 9,%0,9\n\t"), 64, "2.07", VCLOB, GCLOB)
MK(lat_st_ld_p8, "li 9,3\n\t" R64("stvx 0,0,%0\n\tlbzx 9,%0,9\n\tmtvsrwz 32,9\n\t"), 64, "2.07", VCLOB, GCLOB) /* full vec->mem->gpr->vec round trip */
MK(lat_mfvsrd,   R64("mfvsrd 9,32\n\tmtvsrd 32,9\n\t"), 64, "2.07", VCLOB, GCLOB)
MK(tp_vclzlsbb,  R16("vclzlsbb 5,0\n\tvclzlsbb 6,1\n\tvclzlsbb 7,2\n\tvclzlsbb 8,3\n\t"
                     "vctzlsbb 9,4\n\tvctzlsbb 10,5\n\tvctzlsbb 11,6\n\tvctzlsbb 12,7\n\t"), 128, "3.0", VCLOB, GCLOB)
/* P8 equivalent of "index of first true byte in a compare mask": vbpermq + mfvsrd + cntlzd (3 ops) */
MK(tp_firsttrue_p8, R16("vbpermq 8,0,12\n\tmfvsrd 5,40\n\tcntlzd 5,5\n\t"
                        "vbpermq 9,1,12\n\tmfvsrd 6,41\n\tcntlzd 6,6\n\t"
                        "vbpermq 10,2,12\n\tmfvsrd 7,42\n\tcntlzd 7,7\n\t"
                        "vbpermq 11,3,12\n\tmfvsrd 8,43\n\tcntlzd 8,8\n\t"), 64, "2.07", VCLOB, GCLOB)

/* ---------------- loads / stores ---------------- */
MK(tp_lxv,       R16("lxv 32,0(%0)\n\tlxv 33,16(%0)\n\tlxv 34,32(%0)\n\tlxv 35,48(%0)\n\t"
                     "lxv 36,64(%0)\n\tlxv 37,80(%0)\n\tlxv 38,96(%0)\n\tlxv 39,112(%0)\n\t"), 128, "3.0", VCLOB)
MK(tp_lxvd2x_swap, "li 5,16\n\tli 6,32\n\tli 7,48\n\tli 8,64\n\t"
                   R16("lxvd2x 32,0,%0\n\txxpermdi 32,32,32,2\n\tlxvd2x 33,%0,5\n\txxpermdi 33,33,33,2\n\t"
                       "lxvd2x 34,%0,6\n\txxpermdi 34,34,34,2\n\tlxvd2x 35,%0,7\n\txxpermdi 35,35,35,2\n\t"
                       "lxvd2x 36,%0,8\n\txxpermdi 36,36,36,2\n\tlxvd2x 37,0,%0\n\txxpermdi 37,37,37,2\n\t"
                       "lxvd2x 38,%0,5\n\txxpermdi 38,38,38,2\n\tlxvd2x 39,%0,6\n\txxpermdi 39,39,39,2\n\t"), 128, "2.07", VCLOB, GCLOB)
MK(tp_lxvl,      "li 9,11\n\tsldi 9,9,56\n\t"
                 R16("lxvl 32,%0,9\n\tlxvl 33,%0,9\n\tlxvl 34,%0,9\n\tlxvl 35,%0,9\n\t"
                     "lxvl 36,%0,9\n\tlxvl 37,%0,9\n\tlxvl 38,%0,9\n\tlxvl 39,%0,9\n\t"), 128, "3.0", VCLOB, GCLOB)
MK(tp_stxvl,     "li 9,11\n\tsldi 9,9,56\n\taddi 5,%0,256\n\taddi 6,%0,512\n\taddi 7,%0,768\n\taddi 8,%0,1024\n\t"
                 R16("stxvl 32,5,9\n\tstxvl 33,6,9\n\tstxvl 34,7,9\n\tstxvl 35,8,9\n\t"), 64, "3.0", VCLOB, GCLOB)
MK(tp_stxv,      R16("stxv 32,256(%0)\n\tstxv 33,512(%0)\n\tstxv 34,768(%0)\n\tstxv 35,1024(%0)\n\t"), 64, "3.0", VCLOB)

/* ---------------- fp16 -> fp32 ---------------- */
/* round trip half->double->half keeps a normal value (1.0) in the chain; 2 ops per step */
MK(lat_xscvhpdp, "li 9,0x3C00\n\tmtvsrwz 0,9\n\t" R64("xscvhpdp 0,0\n\txscvdphp 0,0\n\t"), 64, "3.0", FCLOB, GCLOB)
/* vector half->single round trip chain */
MK(lat_xvcvhpsp, R64("xvcvhpsp 32,32\n\txvcvsphp 32,32\n\t"), 64, "3.0", VCLOB)
/* scalar ISA 2.07 reference: double->single round, same pipe class */
MK(lat_frsp, R64("frsp 0,0\n\t"), 64, "2.0", FCLOB)
MK(tp_xscvhpdp,  R16("xscvhpdp 0,12\n\txscvhpdp 1,12\n\txscvhpdp 2,12\n\txscvhpdp 3,12\n\t"
                     "xscvhpdp 4,12\n\txscvhpdp 5,12\n\txscvhpdp 6,12\n\txscvhpdp 7,12\n\t"
                     "xscvhpdp 8,12\n\txscvhpdp 9,12\n\txscvhpdp 10,12\n\txscvhpdp 11,12\n\t"), 192, "3.0", FCLOB)
MK(tp_xvcvhpsp,  R16("xvcvhpsp 0,12\n\txvcvhpsp 1,12\n\txvcvhpsp 2,12\n\txvcvhpsp 3,12\n\t"
                     "xvcvhpsp 4,12\n\txvcvhpsp 5,12\n\txvcvhpsp 6,12\n\txvcvhpsp 7,12\n\t"
                     "xvcvhpsp 8,12\n\txvcvhpsp 9,12\n\txvcvhpsp 10,12\n\txvcvhpsp 11,12\n\t"), 192, "3.0", FCLOB)
/* P9 splat-immediate vs P8 */
MK(tp_xxspltib,  T12X("xxspltib", "") , 192, "3.0", VCLOB)

static micro_t tests[] = {
#define E(f, n, isa) { #f, f, n, isa }
    E(lat_vperm, 64, "2.07"), E(lat_vpermr, 64, "3.0"), E(lat_xxperm, 64, "3.0"), E(lat_xxpermr, 64, "3.0"),
    E(lat_xxpermL, 64, "3.0"), E(lat_vperm_cpl, 64, "2.07"), E(lat_xxlnor, 64, "2.07"), E(lat_swap, 64, "2.07"),
    E(tp_vperm, 192, "2.07"), E(tp_vpermr, 192, "3.0"), E(tp_xxpermr2, 192, "3.0"), E(tp_xxpermL, 192, "3.0"),
    E(tp_swap, 192, "2.07"), E(tp_xxlnor, 192, "2.07"),
    E(lat_vcmpequb, 64, "2.07"), E(lat_vcmpneb, 64, "3.0"), E(lat_vcmpnezb, 64, "3.0"),
    E(lat_neb_p8, 64, "2.07"), E(lat_nezb_p8, 64, "2.07"), E(tp_vcmpneb, 192, "3.0"), E(tp_vcmpequb, 192, "2.07"),
    E(lat_xvcmpgtsp, 64, "2.06"), E(lat_xxsel, 64, "2.06"), E(lat_xvmaddmsp, 64, "2.06"), E(tp_xvmaddmsp, 192, "2.06"),
    E(lat_vabsdub, 64, "3.0"), E(lat_absd_p8, 64, "2.07"), E(tp_vabsdub, 192, "3.0"), E(tp_absd_p8, 64, "2.07"),
    E(lat_vmsummbm, 64, "2.03"), E(lat_vmsumubm, 64, "2.03"), E(lat_vmsumudm, 64, "3.0"),
    E(lat_vsum4sbs, 64, "2.03"), E(lat_vmulesb, 64, "2.03"),
    E(tp_vmsummbm, 192, "2.03"), E(tp_vmsumudm, 192, "3.0"), E(tp_vmulesb, 192, "2.03"),
    E(lat_vextublx, 64, "3.0"), E(tp_vextublx, 128, "3.0"), E(lat_extract_p8, 64, "2.07"),
    E(lat_st_ld_p8, 64, "2.07"), E(lat_mfvsrd, 64, "2.07"),
    E(tp_vclzlsbb, 128, "3.0"), E(tp_firsttrue_p8, 64, "2.07"),
    E(tp_lxv, 128, "3.0"), E(tp_lxvd2x_swap, 128, "2.07"), E(tp_lxvl, 128, "3.0"),
    E(tp_stxvl, 64, "3.0"), E(tp_stxv, 64, "3.0"),
    E(lat_xscvhpdp, 64, "3.0rt"), E(lat_xvcvhpsp, 64, "3.0rt"), E(lat_frsp, 64, "2.0"), E(tp_xscvhpdp, 192, "3.0"), E(tp_xvcvhpsp, 192, "3.0"), E(tp_xxspltib, 192, "3.0"),
#undef E
};

int main(int argc, char **argv) {
    int cpu = argc > 1 ? atoi(argv[1]) : 8;
    long iters = argc > 2 ? atol(argv[2]) : 200000;
    pin_cpu(cpu);
    for (int i = 0; i < 4096; i++) g_buf[i] = (unsigned char)(i & 15);
    int fd = cyc_open();
    if (fd < 0) { perror("perf_event_open"); }
    printf("# cpu=%d iters=%ld  (cycles = perf user cycles; GHz = cycles / mftb-seconds)\n", cpu, iters);
    printf("%-18s %5s %10s %10s %7s\n", "test", "ISA", "cyc/op", "ns/op", "GHz");
    for (size_t t = 0; t < sizeof tests / sizeof tests[0]; t++) {
        double cyc[7], ns[7], ghz[7];
        tests[t].f(iters / 10); /* warm */
        for (int r = 0; r < 7; r++) {
            uint64_t c0 = cyc_read(fd), t0 = tb_now();
            tests[t].f(iters);
            uint64_t t1 = tb_now(), c1 = cyc_read(fd);
            double ops = (double)iters * tests[t].ops_per_iter;
            double sec = (t1 - t0) / TB_HZ;
            cyc[r] = (c1 - c0) / ops;
            ns[r] = sec * 1e9 / ops;
            ghz[r] = (c1 - c0) / sec / 1e9;
        }
        printf("%-18s %5s %10.3f %10.4f %7.3f\n", tests[t].name, tests[t].isa,
               median(cyc, 7), median(ns, 7), median(ghz, 7));
    }
    return 0;
}
