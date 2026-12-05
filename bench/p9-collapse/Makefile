# SPDX-License-Identifier: Apache-2.0
# POWER8/POWER9 collapse harness.
#   make && ./p9bench check      bit-exactness vs a scalar byte-level model (1M trials)
#   ./p9bench time [cpu]         single-thread timing   ./p9bench threads   scaling
#   ./micro [cpu]                per-instruction latency/throughput
# Needs a POWER9 (or later) host: the _p9* objects use ISA 3.0.
CC      ?= gcc
HDR     = ../../ggml/src/ggml-cpu/arch/powerpc
CFLAGS  = -O3 -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -ffp-contract=off -I$(HDR) -I.
P8      = -mcpu=power8 -mtune=power9
P9      = -mcpu=power9 -mtune=power9

all: p9bench micro asm compile_check

kern_p8.o:  kern_src.c blocks.h $(HDR)/ggml-intelligent-collapse.h $(HDR)/ggml-top4-vsx.h ; $(CC) $(CFLAGS) $(P8) -DSFX=_p8  -c $< -o $@
kern_p9c.o: kern_src.c blocks.h $(HDR)/ggml-intelligent-collapse.h $(HDR)/ggml-top4-vsx.h ; $(CC) $(CFLAGS) $(P9) -DSFX=_p9c -c $< -o $@
kern_p9h.o: kern_p9h.c $(HDR)/ggml-p9-collapse.h $(HDR)/ggml-top4-vsx.h blocks.h ; $(CC) $(CFLAGS) $(P9) -DSFX=_p9h -c $< -o $@
kern_p9t.o: kern_p9h.c $(HDR)/ggml-p9-collapse.h $(HDR)/ggml-top4-vsx.h blocks.h ; $(CC) $(CFLAGS) $(P9) -DSFX=_p9t -DP9C_USE_BITS -c $< -o $@
kern_p9x.o: kern_p9h.c $(HDR)/ggml-p9-collapse.h $(HDR)/ggml-top4-vsx.h blocks.h ; $(CC) $(CFLAGS) $(P9) -DSFX=_p9x -DP9C_USE_HW -c $< -o $@
kern_p8h.o: kern_p9h.c $(HDR)/ggml-p9-collapse.h $(HDR)/ggml-top4-vsx.h blocks.h ; $(CC) $(CFLAGS) $(P8) -DSFX=_p8h -c $< -o $@
bench.o:    bench.c common.h blocks.h ; $(CC) $(CFLAGS) $(P9) -c $< -o $@

p9bench: bench.o kern_p8.o kern_p9c.o kern_p9h.o kern_p8h.o kern_p9t.o kern_p9x.o
	$(CC) -o $@ $^ -lm -lpthread

micro: micro.c common.h ; $(CC) -O2 $(P9) -Wall -Wno-unused-function micro.c -o $@

asm: kern_p8.o kern_p9c.o kern_p9h.o kern_p8h.o
	for o in $^; do objdump -d --no-show-raw-insn $$o > $${o%.o}.dis; done

.PHONY: all asm

# ggml-cpu warning flags; power8 object must not contain ISA 3.0 instructions
WARN = -std=gnu11 -Wall -Wextra -Wpedantic -Wshadow -Wstrict-prototypes -Wpointer-arith -Wmissing-prototypes \
       -Wcast-qual -Wdouble-promotion -Wno-unused-function -fopenmp -Werror \
       -Wno-unused-parameter  # unused layer_id/head_id/top_k params are pre-existing in the ram-coffers kernels
compile_check: compile_check.c
	$(CC) -O3 $(WARN) $(P8) -mvsx -maltivec -I$(HDR) -c $< -o cc_p8.o
	$(CC) -O3 $(WARN) $(P9) -I$(HDR) -c $< -o cc_p9.o
	@if objdump -d cc_p8.o | grep -qE "\s(xxpermr?|vpermr|lxv|stxv|lxvx|stxvx|lxvl|stxvl|xscvhpdp|xvcvhpsp|vextu[bhw][lr]x|vctzlsbb|vclzlsbb|xxspltib)\s"; then \
	  echo "FAIL: ISA 3.0 instruction in the -mcpu=power8 object"; exit 1; else echo "OK: no ISA 3.0 instructions in the -mcpu=power8 object"; fi
	@objdump -d cc_p9.o | grep -cE "\s(xxpermr|vpermr)\s" | sed 's/^/power9 object xxpermr\/vpermr count: /'

.PHONY: compile_check
