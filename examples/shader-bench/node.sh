#!/bin/bash
# Builds with CUDA and runs what is being worked on; run from the top of the source tree. ARCH: 75 = Turing.
set -e
B=build-cuda
[ -f $B/build.ninja ] || cmake -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${ARCH:-75} -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF > $B.log 2>&1 || { tail -20 $B.log; exit 1; }
make() { ninja -j 10 -C $B "$@" > $B.log 2>&1 || { grep -E "error|Error" -A6 $B.log | head -60; exit 1; }; }
time make ggml-cuda ggml-cpu test-attn-blocks-cuda test-llama-archs llama-attn-cut
g++ -std=c++17 -O2 -Iggml/include examples/shader-bench/rows_bench.cpp -L$B/bin -lggml -lggml-base -Wl,-rpath,$PWD/$B/bin -o $B/bin/rows_bench
M=$B/tests/test-models-attn; mkdir -p $M; $B/bin/test-llama-archs -a "^(llama|qwen3|gemma3)$" -s 1 -o $M > $B.log 2>&1 || tail -5 $B.log; ls $M
timeout 900 $B/bin/test-attn-blocks-cuda $M/*-dense.gguf 2>&1 | tail -60
$B/bin/rows_bench 2> /dev/null
