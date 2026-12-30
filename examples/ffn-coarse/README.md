# llama.cpp/examples/ffn-coarse

Experimental. `--ffn-coarse SHARE` reads the feed-forward weights at 2 bits and adds a 4-bit correction for the
SHARE of the inputs with the largest `|x| * size of the correction`. The inputs are known before the product, so nothing
has to be predicted. The correction is stored by column, so the columns that are not used are not read.

Use a model with F16 feed-forward weights; the two parts are made from it when the context is created.

This tool times a model along given tokens, or continues on its own choices (`n_gen > 0`):

```sh
llama-quantize --tensor-type "ffn_(up|gate|down)=f16" model-f16.gguf model-ffn-f16.gguf Q8_0
llama-ffn-coarse model-ffn-f16.gguf tokens.txt 0.15 [n_threads] [max_lines] [n_gen]
```

## Results

Qwen2.5-1.5B-Instruct, Intel i5-8265U, 4 threads. All other weights are Q8_0; only the feed-forward format differs. The
standard formats were made without an importance matrix. Median ms per token in two rounds. "Same token" is the agreement
with the F16 model along its own replies (994 tokens). "Meaning" is a blind reading of 32 complete replies against those of
the F16 feed-forward model: same / notable difference / different or broken (one judge, replies cut at 120 tokens).

| Feed-forward weights | Bits read | Same token | Meaning | ms per token |
|---|---|---|---|---|
| Q2_K                 | 2.6 | 62% | 1 / 5 / 26  | 43.8-44.0 |
| coarse, SHARE = 0.10 | 2.7 | 83% | 19 / 11 / 2 | 43.6-43.8 |
| coarse, SHARE = 0.15 | 2.9 | 86% | 27 / 4 / 1  | 46.0-46.1 |
| coarse, SHARE = 0.25 | 3.3 | 88% | not read    | 50.3-50.5 |
| Q3_K                 | 3.4 | 87% | 26 / 5 / 1  | 53.7-54.0 |
| Q4_0                 | 4.5 | 92% | not read    | 51.6-51.7 |
| Q4_K                 | 4.5 | 93% | 29 / 3 / 0  | 51.8-52.0 |
| F16                  | 16  | -   | -           | 117.5-117.9 |

SHARE = 0.15 is about 11% faster per token than Q4_K and 14% faster than Q3_K. Its replies keep their meaning about as
often as those of Q3_K; their own quality was scored a little below Q4_K (1.50 against 1.72 of 2).

## Limits

- Takes more memory: 6.25 bits per weight (861 MiB here, Q4_K about 620 MiB), and the F16 weights stay mapped.
- Tested on one model and one CPU. Without AVX2 a slow reference path is used.
- Not combined with LoRA. Matrices whose input size is not a multiple of 32 stay as they are.
- The product runs one token at a time, so long prompts do not gain from batching.
