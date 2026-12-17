# POWER10 MMA kernels for Q4_K and MXFP4

A patch for [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs Q4_K (Q4_K_M, Q4_K_S) and MXFP4 (gpt-oss) weights on the POWER10 matrix units (MMA). At the commit it is based on, upstream llama.cpp uses MMA for F32, F16, BF16, Q8_0 and Q4_0, but not for these two formats.

**Status: experimental.** It has not been submitted to or reviewed by the llama.cpp project.

## Results

Tokens per second, higher is better. Based on llama.cpp commit `e14727229`, with 8 threads, gcc 13.3 and Ubuntu 24.04. "Without" is the same build with the new path turned off (`--repack 0`), which runs llama.cpp's normal code.

| Model | Test | Without | With | Change |
|---|---|---:|---:|---:|
| gpt-oss-20b (mostly MXFP4) | prompt, 512 tokens | 30 | 79-85 | about 2.7x |
| gpt-oss-20b (mostly MXFP4) | generation | 18.4 | 22.5 | +22% |
| Qwen3-8B Q4_K_M | prompt, 512 tokens | 21.5 | 47.5 | 2.2x |
| Qwen3-8B Q4_K_M | generation | 10.8 | 12.7 | +18% |
| TinyLlama 1.1B Q4_K_M | prompt, 512 tokens | 141 | 263-276 | about 1.9x |
| TinyLlama 1.1B Q4_K_M | generation | 71-77 | 73-79 | no clear change |

**Where this was measured:** a shared virtualized instance at the OSU Open Source Lab (8 vCPUs, 16 GB). Other work on the same host affects the numbers. Generation figures for the two larger models are medians of 4 or 5 alternating rounds, and single runs varied by 20% or more. Treat these as a comparison of code on one VM, not as a rating of POWER10 hardware.

**Output quality:** perplexity on a short text (512-token context) was 6.67 with the patch and 6.69 without on gpt-oss-20b (6 chunks), and 15.45 against 15.42 on TinyLlama (12 chunks). Both differences are far inside the error bars. Generated text is not always word-for-word identical, because the floating-point rounding differs. Longer quality runs are still to do.

## Build and test

On a little-endian POWER10:

```bash
./build.sh
```

This fetches the tested llama.cpp commit, applies the patch, builds it and runs the kernel tests. The kernels are used automatically. `--repack 0` turns them off in `llama-bench` (`--no-repack` in the other tools), so you can compare both in one binary.

## What is in the patch

- **Q4_K and MXFP4 matrix kernels** (`xvi8ger4pp`) for prompt processing, using the interleaved weight layouts llama.cpp already has (`q4_K_8x4` and `mxfp4_4x4`).
- **Vector kernels** (`vmsummbm`) for generation. One token at a time would waste most of each matrix instruction.
- **Vector versions of the activation quantizers**, which were scalar code in this path.
- **Batching for mixture-of-experts models:** rows sent to the same expert are grouped, so the matrix kernels can be used there too.
- **Dynamic work sharing for repacked experts:** threads used to get a fixed share. On gpt-oss-20b this change alone took generation from 13.8 to 22.5 tokens per second. It is in code shared by all architectures, but has only been tested on POWER10.

## Limits

- Q4_K tensors need a row count divisible by 8, and MXFP4 tensors one divisible by 4. Others use the normal path.
- Repacked weights are copied into memory instead of being memory-mapped, so the model has to fit in RAM.
- Q5_K, Q6_K and the IQ formats still have no MMA path.
- Builds for other POWER CPUs do not use these kernels. The patched library was compiled for POWER8 and POWER9 as a check, but not benchmarked there.

## Thanks

Thank you to the [Oregon State University Open Source Lab](https://osuosl.org/) and its director, Lance Albertson, for hosting the POWER10 virtual machine, and to [IBM](https://www.ibm.com/power) for approving the access. This does not imply that either of them endorses this project.

The kernels were written with Claude (Anthropic's AI) and checked on real POWER10 hardware.

## License

The patch modifies and adds to llama.cpp/ggml, so it is offered under llama.cpp's MIT license. The build script and tests are Apache-2.0, like the rest of this repository.
