#!/bin/bash
# Builds the server and the attention tests for NVIDIA cards, runs the tests on the processor and collects what goes into the images of
# .devops/attn-server.Dockerfile. Runs in nvidia/cuda:*-devel-ubuntu24.04 from the top of the source tree.
# usage: attn-image-build.sh <output folder>. ARCHS: the cards, 75 = Turing, 86 = Ampere. CCACHE_DIR: keeps compiled files
# tl: implements llama-fork/REQ-0033
set -euo pipefail
OUT=$1 B=build-attn-image
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends ccache cmake g++ git libssl-dev ninja-build > /dev/null
git config --global --add safe.directory "$PWD"
ccache --max-size 2G
# the processor part is for AVX2, the default without GGML_NATIVE
cmake -S . -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${ARCHS:-75-real;86-real}" \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
CARD_TESTS="test-llama-archs test-attn-blocks-cuda test-attn-read" TOOLS="llama-completion llama-attn-cut"
cmake --build $B --target llama-server $TOOLS $CARD_TESTS test-output-elim test-ffn-coarse test-attn-blocks test-attn-cut test-attn-options test-flash-attn-gqa
ccache --show-stats
# there is no driver here, the stub of the toolkit says that there is no card
mkdir -p $B/stub && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so $B/stub/libcuda.so.1
LD_LIBRARY_PATH=$PWD/$B/stub${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ctest --test-dir $B -R 'attn|ffn-coarse|output-elim' --no-tests=error --output-on-failure --timeout 1800
mkdir -p "$OUT/server" "$OUT/test"
cp -P $B/bin/*.so* "$OUT/server/"
cp $B/bin/llama-server LICENSE "$OUT/server/"
for x in $TOOLS $CARD_TESTS; do cp $B/bin/$x "$OUT/test/"; done
# libraries that only the tools need
for f in "$OUT"/server/*completion*.so*; do [ -e "$f" ] && mv "$f" "$OUT/test/"; done
cp scripts/attn-card-tests.sh "$OUT/test/"
LD_LIBRARY_PATH=$PWD/$B/stub "$OUT/server/llama-server" --version
