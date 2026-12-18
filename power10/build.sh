#!/bin/bash
# Fetch the tested llama.cpp commit, apply the POWER10 MMA patch, build it and run the kernel tests.
# Usage: ./build.sh [work directory]      Needs git, cmake, ninja and gcc on a little-endian POWER10.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${1:-$HERE/work}
COMMIT=e14727229fb6b5abacc03f2e4d77e02a3f30b861
CPU=power10   # the tests check the POWER10 kernels; other CPUs use llama.cpp's own code

mkdir -p "$WORK" && cd "$WORK"
if [ ! -d llama.cpp ]; then
    git init -q llama.cpp
    git -C llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$COMMIT"
    git -C llama.cpp checkout -q FETCH_HEAD
    git -C llama.cpp apply "$HERE/llama.cpp-power10-mma.patch"
fi

cmake -S llama.cpp -B "build-$CPU" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=OFF -DGGML_CPU_POWERPC_CPUTYPE="$CPU" -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF
ninja -C "build-$CPU" llama-bench llama-completion

for t in test_q4_k test_q6_k test_mxfp4; do
    "${CXX:-g++}" -std=c++17 -O2 -mcpu="$CPU" -Illama.cpp/ggml/include -Illama.cpp/ggml/src -Illama.cpp/ggml/src/ggml-cpu \
        "$HERE/tests/$t.cpp" -o "build-$CPU/$t" \
        -Wl,--start-group $(find "build-$CPU" -name 'libggml*.a') -Wl,--end-group -fopenmp -lm
    "./build-$CPU/$t" | grep -v '^PASS'
done
echo "Done. Try: $WORK/build-$CPU/bin/llama-bench -m model.gguf --repack 0,1"
