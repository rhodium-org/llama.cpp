#!/bin/bash
# Builds with CUDA, tests guided blocks and times whole tokens on the card; run from the top of the source tree.
# ARCH: 75 = Turing. MODEL: Qwen2.5-1.5B-Instruct as Q4_K_M. BENCH=1: also the attention kernels alone
B=build-cuda M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} S=examples/shader-bench
[ -f $B/build.ninja ] || cmake -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${ARCH:-75} -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF > $B.log 2>&1 || { tail -20 $B.log; exit 1; }
ninja -j 10 -C $B ggml-cuda ggml-cpu test-attn-blocks-cuda test-llama-archs llama-attn-cut > $B.log 2>&1 || { grep -E "error|Error" -A6 $B.log | head -60; exit 1; }; echo "built $(date +%T)"
[ -z "$BENCH" ] || g++ -std=c++17 -O2 -Iggml/include $S/rows_bench.cpp -L$B/bin -lggml -lggml-base -Wl,-rpath,$PWD/$B/bin -o $B/bin/rows_bench && $B/bin/rows_bench 2> /dev/null | grep -v "^q8_0.*119808"
T=$B/tests/test-models-attn; mkdir -p $T; $B/bin/test-llama-archs -a "^(llama|qwen3|gemma3)$" -s 1 -o $T > $B.log 2>&1 || tail -5 $B.log
timeout 900 $B/bin/test-attn-blocks-cuda $T/*-dense.gguf 2>&1 | grep -v ggml_cuda_init | tail -60
# 6000 tokens, and 30000 once, twice and four times. The model was trained for 32768: beyond that it is for speed only
export STATE=$B/state; awk '{ printf "6000"; for (i = 2; i <= 6001; ++i) printf " %s", $i; print "" }' $S/tokens.txt > $B/short.txt
# where the time goes that the kernels do not need
for r in 1 4; do for c in b1 b0.25; do NGL=99 STEP=1000 REPEAT=$r LLAMA_ATTN_BLOCKS_STATS=1 $B/bin/llama-attn-cut $M $S/tokens.txt f16 64 $c 2>&1 | grep -E "ATTN_BLOCKS|^b" | cut -c1-120; done; done
for k in ${KV:-f16 q8_0}; do
  STATE=$B/short $S/card_tokens.sh $B/bin/llama-attn-cut $M $B/short.txt $k "0:1" exact b1 b0.25 b0.125
  $S/card_tokens.sh $B/bin/llama-attn-cut $M $S/tokens.txt $k "0:1 0:2 0:4" exact b1 b0.25 b0.125
done
