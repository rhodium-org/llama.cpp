#!/bin/sh
# The attention tests on the card of this machine, with the programs beside this file. Fails without a card.
# tl: implements llama-fork/REQ-0032
set -eu
D=$(cd "$(dirname "$0")" && pwd) M=$(mktemp -d)
"$D/test-llama-archs" -a "^(llama|qwen3|gemma3|qwen35)$" -s 1 -o "$M" > "$M/archs.log" 2>&1 || { tail -20 "$M/archs.log"; exit 1; }
"$D/test-attn-blocks-cuda" "$M/llama-dense.gguf" "$M/qwen3-dense.gguf" "$M/qwen35-dense.gguf" "$M/gemma3-dense.gguf" > "$M/blocks.log" 2>&1 || { tail -60 "$M/blocks.log"; exit 1; }
grep -v ggml_cuda_init "$M/blocks.log"
if grep -q SKIPPED "$M/blocks.log"; then echo "no card, nothing was tested"; exit 1; fi
# the hybrid model and the kernels must have been tested, not only the rest
for x in '^kernels: [1-9]' ', hybrid$' '^OK$'; do grep -q "$x" "$M/blocks.log" || { echo "missing in the log: $x"; exit 1; }; done
"$D/test-attn-read" "$M/llama-dense.gguf" "$M/qwen3-dense.gguf" > "$M/read.log" 2>&1 || { tail -40 "$M/read.log"; exit 1; }
tail -20 "$M/read.log"
echo "all passed on the card"
