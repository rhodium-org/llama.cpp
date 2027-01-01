# llama.cpp/examples/attn-cut

Experimental. In a long chat a model spends most of its time looking back at earlier tokens, while it writes a reply and while it reads a
long prompt. This branch has ways to do both faster.

| Option | What it does | Result | Where |
|---|---|---|---|
| (always on) | Query heads that share keys and values read them once instead of once each, for replies and prompts | exact | CPU |
| `--attn-blocks SHARE` | Reads only a share of the past, in guided random blocks of 32 tokens | approximate below 1 | CPU, NVIDIA cards |
| `--read-far N` | Reads a long prompt with a fixed amount of the past for each token | approximate | CPU, cards that take lists of rows |
| `--attn-cut SHARE` | Scores every key, but reads only the values that matter | approximate | CPU |

**Recommended: `--attn-blocks 0.25`,** and `--read-far 4096` when a long prompt takes too long to read. Both may be used at once, with one weak spot,
see [Both at once](#both-at-once). The cut is an older step on the way there.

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

So a quarter answers as well as other rounding does. An eighth is enough for questions about single facts, not for questions about a whole
document.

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

From beginning to end, Qwen2.5-1.5B-Instruct. RTX 2060: the whole model on the card, two rounds. Laptop: as above, once each way.

| | Tokens | Normal | `--read-far 4096` | `--read-far 1024` |
|---|---|---|---|---|
| RTX 2060 | 30000 | 13.1 s | 11.9 s (1.1x) | 9.4 s (1.4x) |
| RTX 2060 | 60000 | 41.9 s | 25.4 s (1.7x) | 18.8 s (2.2x) |
| RTX 2060 | 120000 | 149 s | 53 s (2.8x) | 38 s (3.9x) |
| Laptop | 29982 | 21.0 min as the main project does, 17.5 min with shared reads | not timed yet | 9.3 min |

On the laptop it reads 54 to 56 tokens per second with 1024 far tokens, after 7000 tokens and after 30000; without them the speed falls from 44
to 15.

### Replies

Complete replies, always written with the normal attention, read blind by two different models, Claude Opus 5.6 and Claude Sonnet 5.6. The
yardstick is again the exact attention with other rounding.

16 chats of 12000 to 30000 tokens, 1.5B model. 8 of them had four facts hidden at different depths, 4 asked about everything that was read:

| How the text was read | Points of 64 | Quality 0-2 | Meaning of the normal reply kept |
|---|---|---|---|
| everything, other rounding | 49 | 1.09 | 12.5 of 16 |
| `--read-far 4096` | 50 | 1.12 | 11 |
| `--read-far 1024` | 45 | 0.94 | 5.5 |

Three texts of 60000 tokens and three of 120000 that no rule had seen, with five questions each, Qwen2.5-7B-Instruct-1M:

| How the text was read | 60000 tokens: points of 60 | Quality | Meaning kept | 120000 tokens: points of 61 | Quality | Meaning kept |
|---|---|---|---|---|---|---|
| everything, other rounding | 54 | 1.43 | 11.5 of 15 | 49.5 | 1.27 | 5 of 15 |
| `--read-far 4096` | 51 | 1.33 | 6.5 | 53.5 | 1.23 | 5 |
| `--read-far 1024` | 48 | 1.47 | 6.5 | 47 | 1.23 | 6 |
| the first version, 1024, see below | 47 | 1.17 | 5.5 | 42.5 | 0.87 | 2.5 |

At 120000 tokens this model is at its limit: rounding alone changes two replies of three. Three more texts of each length are being read.

So with 4096 far tokens the replies keep the facts that other rounding keeps. With 1024 they lose some in very long texts, mostly those that
connect several places. What is misread stays in the memory for the rest of the chat. To keep what was read, exactly or not, use `--prompt-cache`
or `--slot-save-path`.

The first version drew all far blocks at random and let a block count as often as 1/probability, hundreds of times at the far end of a long
text. In the texts of 120000 tokens it lost the most.

Close relatives: Star Attention (NVIDIA, 2024), where a token sees its own block and the first one, and butterfly patterns, where the distance
doubles from stage to stage. On this model a fixed butterfly was hardly better than no far tokens at all.

### Both at once

`--read-far 4096 --attn-blocks 0.25`, read blind in the same sheets:

| | 12000 to 30000 tokens, of 64 points | 60000, of 60 | 120000, of 61 |
|---|---|---|---|
| everything read and answered, other rounding | 49 | 54 | 49.5 |
| `--attn-blocks 0.25` alone | 46 | 52 | 49.5 |
| `--read-far 4096` alone | 50 | 51 | 53.5 |
| both | 50 | 51 | 49 |

**The weak spot** is a question that collects statements about one thing from all over a text of 60000 tokens or more. There both together gave 15
of 24 points, `--read-far 4096` alone 18, `--attn-blocks 0.25` alone 20 and other rounding 22. Such questions are better answered without
`--attn-blocks`.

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
