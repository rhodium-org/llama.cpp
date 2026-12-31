#!/bin/bash
# Whole tokens on a card with everything there: ms per token with the normal attention and with guided blocks.
# usage: card_tokens.sh llama-attn-cut model.gguf tokens.txt f16|q8_0 "conversation:times..." config...   (times: how often it is put into the memory)
set -e
T=$1 M=$2 TOK=$3 KV=$4 SIZES=$5; shift 5
export NGL=99 STEP=1000 STATE=${STATE:-/tmp/card}
for s in $SIZES; do
  for round in 1 2; do FIRST=${s%:*} REPEAT=${s#*:} $T $M $TOK $KV 64 "$@" 2> /dev/null | awk -v kv=$KV -v r=$round '{ n=$3; printf "%s%s %s", (NR==1 ? kv " " n " round " r ":" : ""), " " $1, $4 } END { print "" }'; done
done
