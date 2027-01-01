# llama.cpp/examples/attn-cut

Experimental. In a long chat a model spends most of its time looking back at earlier tokens, while it writes a reply and while it reads a
long prompt. This branch has ways to do both faster.

| Option | What it does | Result | Where |
|---|---|---|---|
| (always on) | Query heads that share keys and values read them once instead of once each, for replies and prompts | exact | CPU |
| `--attn-blocks SHARE` | Reads only a share of the past, in guided random blocks of 32 tokens | approximate below 1 | CPU, NVIDIA cards |
| `--read-far N` | Reads a long prompt with a fixed amount of the past for each token | approximate | CPU, cards that take lists of rows |
| `--attn-cut SHARE` | Scores every key, but reads only the values that matter | approximate | CPU |

The approximate ways are off until asked for. With them the replies keep as many facts, but more of them say something else than the normal
reply does. Over everything that was judged blind, in this engine and in a second one,
[ferrous-llm](https://github.com/rhodium-org/llm-sampling-study/tree/ferrous-v1/engines/ferrous-llm):

| | Replies in 100 that keep the meaning | The same with other rounding only | Judged |
|---|---|---|---|
| `--attn-blocks 0.25` | 54 | 61 | 144 replies |
| `--read-far 4096` | 49 | 65 | 92 replies |
| both | 46 | 65 | 92 replies |

**So use them where time matters more than that:** `--attn-blocks 0.25` in long chats on a processor, and on a card from about 60000 tokens
on, or from 30000 with an 8-bit memory; `--read-far 4096` when a long prompt takes too long to read. What was lost is in [Replies to long
texts](#replies-to-long-texts). The cut is an older step on the way there.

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

AMD Ryzen 7 PRO 4750G, 8 threads, without a card, Q4_K_M, two rounds on a computer that also does other work:

| Memory | Tokens before | Main project | Shared reads | Blocks, all | Blocks, 25% |
|---|---|---|---|---|---|
| F16 | 6833 | 72-95 | 64-87 | 71-80 | 58-69 |
| F16 | 29983 | 685-703 | 149-156 | 136-151 | 80-88 |
| F16 | 59966 | 1363-1369 | 257-265 | 268-276 | 105-115 |
| F16 | 119932 | 2649-2820 | 457-474 | 452-492 | 157-161 |

RTX 2060 with the whole model on the card (Q4_K_M):

| Memory | Tokens before | Normal | Blocks, 25% | Blocks, 12.5% |
|---|---|---|---|---|
| F16 | 6000 | 6.0-6.1 | 5.7 (1.06x) | 5.5-5.6 (1.09x) |
| F16 | 30000 | 8.3-8.5 | 7.3-7.4 (1.15x) | 6.8 (1.23x) |
| F16 | 60000 | 11.3-11.4 | 8.5 (1.34x) | 7.6-7.7 (1.49x) |
| F16 | 120000 | 17.2 | 11.1-11.4 (1.53x) | 9.1 (1.88x) |
| Q8_0 | 6000 | 7.1-7.2 | 6.1-6.2 (1.16x) | 5.9-6.0 (1.21x) |
| Q8_0 | 30000 | 14.1-14.2 | 8.6-8.7 (1.63x) | 7.4 (1.91x) |
| Q8_0 | 60000 | 22.7-22.9 | 11.3 (2.02x) | 9.0 (2.54x) |
| Q8_0 | 120000 | 40.3-40.5 | 16.7 (2.42x) | 11.9-12.0 (3.38x) |

### Replies

26 chats of 2700 to 30000 tokens, complete replies, read blind by language models: the table is by two readers of Claude Opus 5.6, which also
wrote this code. Claude Sonnet 5.6 read the same sheets and comes to the same conclusions. The yardstick is the exact attention with another
number of threads, which changes only the rounding and still the wording of most replies.

| Attention | Same next token | 16 chats, facts of 57 | Quality 0-2 | 4 longest, facts of 18 | Quality | 6 questions on a whole document, points of 31 | Quality |
|---|---|---|---|---|---|---|---|
| exact, other rounding | 97.5% | 51 | 1.38 | 15 | 1.12 | 22 | 1.33 |
| blocks, 25% | 95.9% | 52 | 1.50 | 15 | 1.00 | 25.5 | 1.33 |
| blocks, 12.5% | 93.3% | 50 | 1.44 | 14 | 0.62 | 22 | 0.58 |
| 0.1% cut, sampled | 97.5% | 51 | 1.44 | 15 | 0.88 | 23 | 1.50 |

So in these chats a quarter answers as well as other rounding does; the small loss of meaning shows only over more replies. An eighth is
enough for questions about single facts, not for questions about a whole document.

## Reading long prompts

Normally every token of a prompt looks at every earlier one, so the time to read grows with the square of the length. With `--read-far N` it
looks at the first 256 tokens, the newest 1024, and N from in between, in blocks of 32:

- One half is where its words were mentioned before: the blocks that hold the rarest words of the batch that is being read. A name that comes up
  again leads back to what was said about it.
- The other half is random: the same number of blocks from every doubling of the distance, so they get thinner the further back they are. A block
  counts 1/probability, but at most 16 times. Every layer draws its own.

That is a fixed amount per token, so the time to read grows in proportion to the length. The last batch, which holds the end of the prompt and
asks for output, looks at everything, and so does every token of the reply. Prompts of fewer than about 12000 tokens are read normally (6000 with
`--read-far 1024`).

### Speed

From beginning to end, Qwen2.5-1.5B-Instruct. RTX 2060: the whole model on the card, two rounds. Ryzen: 8 threads, two rounds. Laptop: 4 threads, once.
"Normal" is the exact attention of this branch, with shared reads on a processor.

| | Tokens | Normal | `--read-far 4096` | `--read-far 1024` |
|---|---|---|---|---|
| RTX 2060 | 30000 | 13.1 s | 11.9 s (1.1x) | 9.4 s (1.4x) |
| RTX 2060 | 60000 | 41-42 s | 25 s (1.6x) | 19 s (2.2x) |
| RTX 2060 | 120000 | 149 s | 53 s (2.8x) | 38 s (3.9x) |
| Ryzen 7 PRO 4750G | 29982 | 5.5-5.6 min, main project 7.4-7.5 min | 3.6-3.7 min | 2.8-2.9 min |
| Laptop | 29982 | 17.5 min, main project 21.0 min | 11.1 min | 8.8 min |

The gain grows with the length, because normal reading slows down and this does not: on the card 1024 far tokens stay at 3200 tokens per second.

## Replies to long texts

Complete replies, read blind by two different models, Claude Opus 5.6 and Claude Sonnet 5.6. Points, and how many replies keep the meaning of the
normal one. The yardstick is again the exact attention with other rounding. The long texts did not shape the rules, and what would count as good
enough was written down before: nine tenths of the points that other rounding gets.

| Read / answered | 16 chats of 12000 to 30000 tokens, 1.5B model | Six texts of 60000 tokens, 7B model | Six texts of 120000 tokens, 7B model |
|---|---|---|---|
| everything / normal, other rounding | 49 of 64, 12 of 16 | 106 of 120, 20 of 30 | 102 of 121, 14 of 30 |
| `--read-far 4096` / normal | 50, 10.5 | 103, 11 | 108, 12 |
| everything / `--attn-blocks 0.25` | 46, 10.5 | 106, 17 | 98.5, 14 |
| `--read-far 4096` / `--attn-blocks 0.25` | 50, 9 | 101.5, 12.5 | 99, 10.5 |

All three pass: the replies keep the facts. Whether they also say the same as the normal reply is a stricter question, and there something
is lost. Over the twelve long texts 57% of the replies keep the meaning with other rounding, 52% with guided blocks and 38% after
`--read-far 4096`, alone or with guided blocks. The loss with `--read-far` is more than chance (p 0.01 and 0.02). The one with guided blocks
could be chance in these texts (p 0.19), but over all 144 replies in two engines it probably is not: 8 in 100, 95% interval 1 to 14, p 0.04.
Most of the others differ in some content and still answer in the same way; broken ones are 0.5 of 60 with other rounding and with
`--read-far 4096`, 1 with guided blocks, 3.5 with both. At 120000 tokens this model is at its limit: rounding alone changes every second
reply. What was misread stays in the memory for the rest of the chat.

**Both at once are weaker at one thing:** a question that collects statements about something from all over a long text. There both together got 34
of 48 points, each alone 39 and 40, other rounding 40. Letting the newest words of the chat lead the reply to such places was tried and did not help.

With fewer far tokens more is lost (the same readers, always answered with the normal attention):

| How the text was read | 16 chats of 12000 to 30000 tokens | Three texts of 60000 | Three texts of 120000 |
|---|---|---|---|
| everything, other rounding | 49 of 64, 12.5 of 16 | 54 of 60, 11.5 of 15 | 49.5 of 61, 5 of 15 |
| `--read-far 4096` | 50, 11 | 51, 6.5 | 53.5, 5 |
| `--read-far 1024` | 45, 5.5 | 48, 6.5 | 47, 6 |
| first version: 1024, all at random, each counting in full | 49, 8.5 | 47, 5.5 | 42.5, 2.5 |

To keep what was read, exactly or not, use `--prompt-cache` or `--slot-save-path`.

Close relatives: Star Attention (NVIDIA, 2024), where a token sees its own block and the first one, and butterfly patterns, where the distance
doubles from stage to stage. On this model a fixed butterfly was hardly better than no far tokens at all.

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
the model on a card, `READ_FAR` reads the chat with `--read-far`, `STATE` keeps what was read, `REPEAT` makes a chat longer for timing; the top of `attn-cut.cpp` explains them.
`LLAMA_ATTN_BLOCKS_STATS=1` prints how much was read, and on which device.

## Limits

- Two models, Qwen2.5-1.5B-Instruct up to 30000 tokens and Qwen2.5-7B-Instruct-1M at 60000 and 120000, and the readers are language models.
- Blocks: single new tokens, F16 and Q8_0 memory; on a card any memory type with a kernel for it, the same for keys and values. Sliding
  windows are left alone on a card. Everything not covered keeps the normal attention, and the log says so once.
- `--read-far`: one chat per batch, no sliding windows, and no separate memories for several chats (`--no-kv-unified`). Where it cannot be used, the
  log says so. A program that restores a chat with its own code has to call `llama_state_seq_set_tokens`, or its words are not known.
- On a card with separate memories per chat (not the default), a chat is read in full after a shift until the hole is filled.
- NVIDIA Turing and newer. Tested on one card, an RTX 2060. Other cards keep the normal attention.

The shared-read kernel comes from [xerootg/llama.cpp#12](https://github.com/xerootg/llama.cpp/pull/12). Every experiment, text, reply and
score is in [llm-sampling-study](https://github.com/rhodium-org/llm-sampling-study); why each part exists and how it is tested is in the graph
in [idd](../../idd).
