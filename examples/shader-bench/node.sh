#!/bin/bash
# Builds with CUDA and runs what is being worked on; run from the top of the source tree. ARCH: 75 = Turing.
set -e
B=build-cuda
[ -f $B/build.ninja ] || cmake -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${ARCH:-75} -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF > $B.log 2>&1 || { tail -20 $B.log; exit 1; }
make() { ninja -j 10 -C $B "$@" > $B.log 2>&1 || { grep -E "error|Error" -A6 $B.log | head -60; exit 1; }; }
time make ggml-cuda ggml-cpu
g++ -std=c++17 -O2 -Iggml/include examples/shader-bench/rows_bench.cpp -L$B/bin -lggml -lggml-base -Wl,-rpath,$PWD/$B/bin -o $B/bin/rows_bench
$B/bin/rows_bench 2> /dev/null
