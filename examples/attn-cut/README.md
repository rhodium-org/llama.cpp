# llama.cpp/examples/attn-cut

Experimental, CPU. In a long conversation most past tokens get almost none of the attention of a head, but their values are
read anyway. `--attn-cut SHARE` still scores all keys, then reads only the values with at least this share of the head's
attention. With `--attn-cut-sample` the tokens below the cut are not dropped but sampled: each is kept with probability
`weight/SHARE` and counted with the weight `SHARE`, so the expected sum stays the same. Attention weights are positive and add
up to one, so the sum does not suffer from the cancelling that makes sampling the weights of a layer useless.

This tool reads each long conversation once and continues it with several configurations from the same state:

```sh
llama-attn-cut model.gguf tokens.txt f16 100 exact 0.001 0.001s    # s = sampled; tokens.txt: count, then token ids
```

## Results

Qwen2.5-1.5B-Instruct (4-bit feed-forward weights, the rest Q8_0), Intel i5-8265U, 4 threads. Median ms per generated token,
range of two rounds:

| KV cache | Tokens before | Exact | 0.001 sampled | 0.0001 sampled |
|---|---|---|---|---|
| F16  | 5126 | 105.2-105.5 | 66.7      | 71.1-71.2 |
| F16  | 6833 | 127.4-135.0 | 73.3-75.8 | 78.3-82.2 |
| Q8_0 | 5126 | 98.0-104.1  | 64.0      | 67.9-76.6 |
| Q8_0 | 6833 | 113.6-113.7 | 68.7-68.9 | 72.0-72.6 |

A token in an empty context takes about 50 ms, so short conversations gain little.

16 conversations of 5100 to 7400 tokens. The last question needs facts from the first message (57 in all), with long documents
in between. Complete replies, cut at 100 tokens, read blind against those of the exact attention by one AI reader:

| F16 cache | Same token | Meaning same / differs / broken | Facts recalled | Quality (0-2) |
|---|---|---|---|---|
| exact           | -     | 16 / 0 / 0 | 53 of 57 | 1.56 |
| 0.0001 dropped  | 95.7% | 12 / 2 / 2 | 50 | 1.44 |
| 0.0001 sampled  | 96.3% | 13 / 2 / 1 | 53 | 1.56 |
| 0.001 dropped   | 94.7% | 12 / 2 / 2 | 50 | 1.31 |
| 0.001 sampled   | 96.8% | 13 / 2 / 1 | 52 | 1.62 |

For scale: the exact attention with a Q8_0 instead of an F16 cache changed the meaning of 2 of 8 replies. The differences
between sampling and dropping all point the same way but are too small for 16 conversations to prove. In an earlier reading of
8 conversations the larger cuts lost facts: 25 (0.01 sampled), 22 (0.01 dropped) and 19 (0.05 sampled) of 27.

## Limits

- All keys are still scored, so the time still grows with the conversation, only more slowly.
- Single new tokens on the CPU only. Prompts are read with the exact attention. With layers on a GPU leave it off.
- The exact attention of the CPU backend, which the times above are compared with, reads the keys and values again for every query head,
  also where 6 heads share them. An exact version that reads them once for all 6 was much faster on a GPU (../shader-bench); on the CPU it
  is untested, and the gain of the cut over it would be smaller.
- F16 and Q8_0 caches, head sizes that are a multiple of 32. Everything else keeps the normal attention.
- One model and one CPU.

The GPU version is in [shader-bench](../shader-bench).
