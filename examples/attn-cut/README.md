# llama.cpp/examples/attn-cut

Experimental. In a long chat a model spends most of its time looking back at earlier tokens. This branch has three ways to do that
faster while it writes a reply. Reading a prompt is not changed by any of them.

| Option | What it does | Result | Where |
|---|---|---|---|
| (always on) | Query heads that share keys and values read them once instead of once each | exact | CPU |
| `--attn-blocks SHARE` | Reads only a share of the past, in guided random blocks of 32 tokens | approximate below 1 | CPU, NVIDIA cards |
| `--attn-cut SHARE` | Scores every key, but reads only the values that matter | approximate | CPU |

**Recommended: `--attn-blocks 0.25`.** The other two are older or simpler steps on the way there.

## Guided blocks

Every block of 32 tokens remembers how much attention it got when it was last read. For each new token the first block, the newest
tokens and every block that lately held at least 5% of a head's attention are read for certain, with the block after it. The rest is
drawn at random: likely if a block held some attention, with a small chance otherwise. A drawn block counts 1/probability, so the
expected result stays that of the full attention. A share of 1 reads everything.

Every chat has a memory of its own, so chats may take turns or be computed together, as in `llama-server`. The first token after a cut,
a shift, a restored state or another text is computed from everything. Chats of fewer than about 300 tokens are always read in full.

On a card the engine's own CUDA attention reads the blocks; they are chosen on the processor, once per token for all layers.

### Speed

Qwen2.5-1.5B-Instruct, ms per generated token, everything included, two rounds. 60000 and 120000 tokens are for speed only: the model was
trained for 32768, and there the same chat was put into the memory two and four times.

Laptop (Intel i5-8265U, 4 threads, 4-bit feed-forward weights, the rest Q8_0):

| Memory | Tokens before | Main project | Shared reads | Blocks, all | Blocks, 25% | Blocks, 12.5% | 0.1% cut, sampled |
|---|---|---|---|---|---|---|---|
| F16 | 5126 | 101 | 70 | 65-66 | 54 | 52-60 | 67-68 |
| F16 | 6833 | 116-117 | 75-76 | 71-73 | 56-57 | 52-54 | 74 |
| F16 | 29983 | 463-467 | 172-176 | 156 | 76-77 | - | - |
| F16 | 59966 | 931-938 | 290-296 | 270-281 | 110-111 | - | - |
| F16 | 119932 | 1865-1869 | 588-637 | 496-498 | 169-171 | - | - |
| Q8_0 | 5126 | 97-98 | 78 | 67 | 54-56 | 52-61 | 63-64 |
| Q8_0 | 6833 | 114-115 | 88 | 73-74 | 57 | 53-54 | 69-70 |
| Q8_0 | 29983 | 355-361 | 224-225 | 151-153 | 78-79 | - | - |
| Q8_0 | 59966 | 669-686 | 427-440 | 258-265 | 109-111 | - | - |
| Q8_0 | 119932 | 1302-1374 | 769-782 | 487-498 | 168-185 | - | - |

A token in an empty chat takes about 50 ms, so short chats gain little. `GGML_CPU_FA_GQA=0` switches the shared reads off.

RTX 2060 with the whole model on the card (Q4_K_M):

To follow with the final timings.

### Replies

26 chats of 2700 to 30000 tokens, complete replies, read by two AI readers who did not know which was which. The yardstick is the exact
attention with another number of threads, which changes only the rounding and still the wording of most replies.

| Attention | Same next token | 16 chats, facts of 57 | Quality 0-2 | 4 longest, facts of 18 | Quality | 6 questions on a whole document, points of 31 | Quality |
|---|---|---|---|---|---|---|---|
| exact, other rounding | 97.5% | 51 | 1.38 | 15 | 1.12 | 22 | 1.33 |
| blocks, 25% | 95.9% | 52 | 1.50 | 15 | 1.00 | 25.5 | 1.33 |
| blocks, 12.5% | 93.3% | 50 | 1.44 | 14 | 0.62 | 22 | 0.58 |
| 0.1% cut, sampled | 97.5% | 51 | 1.44 | 15 | 0.88 | 23 | 1.50 |

So a quarter answers as well as other rounding does. An eighth is enough for questions about single facts, not for questions about a whole
document.

## The cut

`--attn-cut SHARE` drops every value with less than this share of the head's attention. With `--attn-cut-sample` such a value is kept with
probability `weight/SHARE` and counted with the weight `SHARE`, so the expected sum stays the same. Attention weights are positive and add
up to one, so the sum does not suffer from the cancelling that makes sampling the weights of a layer useless. All keys are still scored, so
the time grows with the chat, only more slowly, and with shared reads the exact attention is about as fast. It takes one chat at a time.

## The tool

Reads each long chat once and continues it with several configurations from the same state:

```sh
llama-attn-cut model.gguf tokens.txt f16 100 exact b0.25 b0.125 0.001s t3    # tokens.txt: count, then token ids
```

`b` = blocks, a number = cut, `s` = sampled, `t3` = exact with 3 threads, `noflash` = exact without flash attention. Environment: `NGL` puts
the model on a card, `STATE` keeps what was read, `REPEAT` makes a chat longer for timing; the top of `attn-cut.cpp` explains them.
`LLAMA_ATTN_BLOCKS_STATS=1` prints how much was read, and on which device.

## Limits

- One small model. Quality was read only up to 30000 tokens, and there on four chats.
- Single new tokens, F16 and Q8_0 memory; on a card any memory type with a kernel for it, the same for keys and values. Sliding windows are
  left alone on a card. Everything not covered keeps the normal attention, and the log says so once.
- On a card with separate memories per chat (not the default), a chat is read in full after a shift until the hole is filled.
- NVIDIA Turing and newer. Tested on one card, an RTX 2060. Other cards keep the normal attention.

The shared-read kernel comes from [xerootg/llama.cpp#12](https://github.com/xerootg/llama.cpp/pull/12). Every experiment, text, reply and
score is in [llm-sampling-study](https://github.com/rhodium-org/llm-sampling-study); why each part exists and how it is tested is in the graph
in [idd](../../idd).
