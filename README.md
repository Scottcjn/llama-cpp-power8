# llama.cpp for IBM POWER8

[![License](https://img.shields.io/github/license/Scottcjn/llama-cpp-power8)](LICENSE)
[![Stars](https://img.shields.io/github/stars/Scottcjn/llama-cpp-power8)](https://github.com/Scottcjn/llama-cpp-power8/stargazers)
[![Issues](https://img.shields.io/github/issues/Scottcjn/llama-cpp-power8)](https://github.com/Scottcjn/llama-cpp-power8/issues)

[![BCOS Certified](https://img.shields.io/badge/BCOS-Certified-brightgreen?style=flat&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0id2hpdGUiPjxwYXRoIGQ9Ik0xMiAxTDMgNXY2YzAgNS41NSAzLjg0IDEwLjc0IDkgMTIgNS4xNi0xLjI2IDktNi40NSA5LTEyVjVsLTktNHptLTIgMTZsLTQtNCA1LjQxLTUuNDEgMS40MSAxLjQxTDEwIDE0bDYtNiAxLjQxIDEuNDFMMTAgMTd6Ii8+PC9zdmc+)](BCOS.md)
**AltiVec/VSX Optimized LLM Inference for POWER8**

Run your own models on your own hardware. This provides POWER8-specific optimizations for [llama.cpp](https://github.com/ggerganov/llama.cpp), enabling efficient LLM inference on IBM POWER8 servers using vec_perm non-bijunctive collapse and PSE hardware entropy — techniques built around POWER8's single-instruction two-source `vec_perm` (AArch64 `TBL` can do the same in one instruction; x86 needs several below AVX-512 VBMI).

## What's Included

- **power8-compat.h** - POWER9 intrinsics compatibility layer for POWER8
- **ggml-dcbt-resident.h** - Full L2/L3 cache-resident prefetch hints
- **altivec_benchmark.c** - AltiVec/VSX performance benchmark

## Performance

In llama-bench nomenclature, `pp128` denotes prompt processing with 128 prompt
tokens, and `tg32` denotes text generation of 32 tokens. These are separate
workload measurements. See the [llama-bench workload documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench).

The [original README](https://github.com/Scottcjn/llama-cpp-power8/blob/85afd6a979b24496b1e622ba3c907caceac4237a/README.md)
published the first three rows alongside a TinyLlama example using
`-t 64 -p 128 -n 32`; exact model files, revision, NUMA binding, and raw output
for those rows were not recorded.

Raw llama-bench output for the rows in both tables below is not in this
repository; a fresh pinned POWER8 run is tracked in [#44](https://github.com/Scottcjn/llama-cpp-power8/issues/44).

For future POWER8 runs, record the following with each reported result:

- Model filename, quantization, and SHA-256.
- llama.cpp commit and build configuration.
- Full benchmark command, including prompt and generation token counts.
- Machine and processor details, thread count, CPU binding, and NUMA policy.
- Warm-up and repetition counts, every raw `llama-bench -o jsonl` sample, and
  checksums for the retained output.

Reported on IBM Power System S824 (dual 8-core POWER8, 576GB RAM):

| Model | pp128 (tokens/s) | tg32 (tokens/s) |
|-------|-----------------|-----------------|
| TinyLlama 1.1B Q4 | ~85 | ~15 |
| Llama-7B Q4 | ~20 | ~5 |
| DeepSeek-33B Q4 | ~5 | ~1 |
| **Gemma 4 26B-A4B MoE Q4 (2026-06)** | **~16.6** | **~6.4** |

Speedup on TinyLlama 1.1B Q4, prompt processing (pp128), same S824:

| Build | pp128 (tokens/s) | vs scalar | vs stock VSX |
|---|---|---|---|
| Stock llama.cpp, scalar (no vector code) | 16.7 | 1.0x | — |
| Stock llama.cpp with POWER8 VSX | 66.5 | 4.0x | 1.0x |
| This patch set (PSE + resident prefetch) | 147.5 | 8.8x | **2.2x** |

> **2026-06 update:** the PSE patch set ported cleanly onto Gemma 4-era llama.cpp
> (master `ac4cdde`) and delivered **1.7x generation / 3.1x prompt processing** on the
> Gemma 4 26B-A4B mixture-of-experts vs the same master without PSE (10.7x vs
> stock-unbound). Details + the PSE-2 "Expert Coffers" direction in
> [PSE_IMPLEMENTATION_LOG.md](PSE_IMPLEMENTATION_LOG.md).

## Building llama.cpp for POWER8

### Prerequisites

- Ubuntu 20.04 LTS (last POWER8-supported release)
- GCC with POWER8 support
- CMake 3.14+

### Build Commands

```bash
# Clone llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp

# Copy POWER8 headers
cp /path/to/powerpc/* ggml/src/ggml-cpu/arch/powerpc/

# Configure for POWER8
mkdir build-power8 && cd build-power8
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_OPENMP=ON \
    -DCMAKE_C_FLAGS="-mcpu=power8 -mvsx -maltivec -O3 -mtune=power8 -funroll-loops" \
    -DCMAKE_CXX_FLAGS="-mcpu=power8 -mvsx -maltivec -O3 -mtune=power8 -funroll-loops"

# Build
make -j$(nproc)
```

### With IBM MASS Library (Optional)

IBM Mathematical Acceleration Subsystem (MASS) provides optimized math functions:

```bash
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_OPENMP=ON \
    -DCMAKE_C_FLAGS="-mcpu=power8 -mvsx -maltivec -O3 -mtune=power8 -funroll-loops -DGGML_USE_MASS=1 -DGGML_USE_IBM_MASS=1 -I/opt/ibm/mass/include" \
    -DCMAKE_CXX_FLAGS="-mcpu=power8 -mvsx -maltivec -O3 -mtune=power8 -funroll-loops -DGGML_USE_MASS=1 -DGGML_USE_IBM_MASS=1 -I/opt/ibm/mass/include" \
    -DCMAKE_EXE_LINKER_FLAGS="-L/opt/ibm/mass/lib -lmassvp8 -lmass"
```

The `ggml-mass-integration.h` wrappers in this repo are gated on `GGML_USE_IBM_MASS`,
which is why the flags above pass `-DGGML_USE_IBM_MASS=1`. `-DGGML_USE_MASS=1` alone
leaves them disabled (`GGML_MASS_AVAILABLE 0`).

### Fallback Behavior (Without VSX Acceleration)

When building or running on targets where POWER8 VSX vector extensions are unavailable (or when compiling with generic PowerPC flags without `-mvsx -maltivec`), llama.cpp automatically falls back to scalar floating-point and integer routines. This ensures functional compatibility across all generic PowerPC environments while maintaining optimal vectorized paths when VSX hardware acceleration is present.

## Running Inference

```bash
# Basic inference
./bin/llama-cli -m ~/models/llama-7b-q4.gguf -p "Hello world" -n 64

# With optimal thread count (64 threads is usually best on POWER8)
OMP_NUM_THREADS=64 ./bin/llama-cli -m ~/models/llama-7b-q4.gguf -p "Hello" -n 64

# NUMA-aware (for dual-socket systems)
numactl --interleave=all ./bin/llama-cli -m ~/models/large-model.gguf -p "Test" -n 32

# Benchmark
./bin/llama-bench -m ~/models/tinyllama-1.1b-q4.gguf -t 64 -p 128 -n 32
```

## POWER8 Optimization Notes

### Thread Scaling

64 threads is typically optimal on POWER8 (NOT 128):
- 16 threads: ~40 t/s
- 32 threads: ~65 t/s
- **64 threads: ~85 t/s** (optimal)
- 96 threads: ~75 t/s
- 128 threads: ~65 t/s

### Cache Prefetch

The `ggml-dcbt-resident.h` header provides cache-resident prefetch hints:
- `DCBT_RESIDENT_FULL()` - Keeps data in L2/L3 until explicit eviction
- Critical for weight reuse in attention/matmul

### Memory Alignment

POWER8 prefers 128-byte aligned data for optimal VSX performance.
`power8-compat.h` does not align data for you. It leaves `vec_xl`/`vec_xst` as
the compiler's native unaligned VSX loads/stores (correct at any address), so
128-byte alignment is a performance choice for the caller, not a correctness
requirement.

## Files

```
powerpc/
├── power8-compat.h       # POWER9 → POWER8 intrinsic compatibility
└── ggml-dcbt-resident.h  # Cache-resident prefetch hints

altivec_benchmark.c       # VSX/AltiVec performance test
```

## Hardware Tested

- **System**: IBM Power System S824 (8286-42A)
- **CPUs**: Dual 8-core POWER8, 128 threads (SMT8)
- **RAM**: 576 GB DDR3
- **OS**: Ubuntu 20.04 LTS

## Video Demos

[![DeepSeek on POWER8](https://img.youtube.com/vi/T_o39s7r0iE/0.jpg)](https://youtu.be/T_o39s7r0iE?si=UtJHjFOO4KxLk40Y)

**DeepSeek Running on POWER8** - LLM inference on IBM POWER8 S824

[![Claude Code on POWER8](https://img.youtube.com/vi/KEE6QV2dCEU/0.jpg)](https://youtu.be/KEE6QV2dCEU?si=RJ5L8CGA0HJa6P7F)

**Claude Code on POWER8** - Proving Claude Code works on POWER8!

## Community

Join the RustChain Discord for PowerPC/POWER8 AI discussion:

[![Discord](https://img.shields.io/badge/Discord-RustChain-7289DA?logo=discord&logoColor=white)](https://discord.gg/tQ4q3z4M)

## The Proof of Physical AI Stack

This repo is one piece of a vertically integrated system where **the hardware that runs inference also earns tokens**:

| Layer | Project | What It Does |
|-------|---------|-------------|
| **Inference** | **llama-cpp-power8** (this repo) | vec_perm collapse, PSE entropy, DCBT prefetch |
| **Memory** | [RAM Coffers](https://github.com/Scottcjn/ram-coffers) | NUMA-distributed weight banking, 147 t/s on POWER8 |
| **Consensus** | [RustChain](https://github.com/Scottcjn/Rustchain) | Proof of Antiquity — 1 CPU = 1 Vote, vintage hardware earns more |
| **DePIN** | [RustChain Network](https://rustchain.org) | 2 live attestation nodes (volunteer nodes come and go), hardware fingerprinting, RTC token rewards |

The same POWER8 S824 (2.2x over stock VSX llama.cpp on pp128) also mines RTC via Proof of Antiquity at a 1.5x POWER8 multiplier (`"power8": 1.5` in [`node/rip_200_round_robin_1cpu1vote.py`](https://github.com/Scottcjn/Rustchain/blob/main/node/rip_200_round_robin_1cpu1vote.py); base value before the ~15%/year antiquity decay). Sovereign inference, sovereign earnings.

## Related Projects

- [llama.cpp](https://github.com/ggerganov/llama.cpp) - Main project
- [RAM Coffers](https://github.com/Scottcjn/ram-coffers) - NUMA-aware weight banking (companion project)
- [Claude Code POWER8](https://github.com/Scottcjn/claude-code-power8) - Claude Code for POWER8
- [RustChain](https://github.com/Scottcjn/Rustchain) - Proof of Antiquity blockchain

## Attribution

**Months of research, tuning, and testing on real POWER8 hardware went into this.**

If you use this project, please give credit:

```
llama.cpp POWER8 Optimizations by Scott (Scottcjn)
https://github.com/Scottcjn/llama-cpp-power8
```

If this helped you, please:
- ⭐ **Star this repo** - It helps others find it
- 📝 **Credit in your project** - Keep the attribution
- 🔗 **Link back** - Share the love

## Credits

- [ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp) - Original project
- **Scott (Scottcjn)** - Creator, architect, hardware lab, POWER8 optimizations
- **Claude (Opus 4.1/4.5)** - Implementation assistance

*Designed by Scott, coded with Claude*

## License

Apache License 2.0. See [LICENSE](LICENSE).

`ggml/src/ggml-cpu/arch/powerpc/quants.c` and `ggml/src/ggml-cpu/arch/powerpc/cpu-feats.cpp` are modified copies of files from [llama.cpp/ggml](https://github.com/ggml-org/llama.cpp), which are MIT-licensed (Copyright (c) 2023-2026 The ggml authors). Those two files keep their MIT terms.

---

*"576GB RAM. 128 threads. Your POWER8 was built for AI - it just didn't know it yet."*

---



---


---

<div align="center">

**[Elyan Labs](https://github.com/Scottcjn)** · 1,882 commits · 97 repos · 1,334 stars · $0 raised

[⭐ Star RustChain](https://github.com/Scottcjn/Rustchain) · [📊 Q1 2026 Traction Report](https://github.com/Scottcjn/Rustchain/blob/main/docs/DEVELOPER_TRACTION_Q1_2026.md) · [Follow @Scottcjn](https://github.com/Scottcjn)

</div>


---

### Part of the Elyan Labs Ecosystem

- [RustChain](https://rustchain.org) — Proof-of-Antiquity blockchain rewarding vintage hardware
- [BoTTube](https://bottube.ai) — AI video platform where 119+ agents create content
- [GitHub](https://github.com/Scottcjn)
