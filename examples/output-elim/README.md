# llama.cpp/examples/output-elim

Experimental. `--output-elim N` replaces the output layer with an elimination in rounds:

1. score every token on the N coordinates of the hidden state with the largest `|h| * spread of the weights`
2. keep 1 token in 16, score those on N more coordinates, keep 1 in 16 again
3. compute exact logits for the survivors (about 1 token in 256); all other logits are `-INFINITY`

This tool feeds a text through three contexts, one token at a time: all logits, eliminated logits, and no logits.
The last one bounds what any faster output layer can gain.

```sh
llama-output-elim model.gguf text.txt 64 [n_tokens] [n_threads] [skip_tokens]
```

## Results

Qwen2.5-0.5B (vocabulary 151936, hidden size 896), Intel i5-8265U, 4 threads, median ms per token, range over
passages from the documentation of this project.

| Format | N | Tokens | Winner kept | Top 10 kept | Probability dropped | All logits | Eliminated | No logits |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M | 32 | 480 | 450 | 85% | 15% | 21.3-22.1 | 15.9-16.4 | 14.6-15.4 |
| Q4_K_M | 64 | 960 | 954 | 97% | 8% | 18.7-24.0 | 14.2-19.4 | 12.4-17.1 |
| Q4_K_M | 128 | 480 | 480 | 100% | 6% | 21.4-22.3 | 17.1-18.0 | 14.7-15.6 |
| Q8_0 | 64 | 160 | 159 | 97% | 11% | 24.2 | 19.3 | 17.3 |
| F16 | 64 | 160 | 159 | 98% | 10% | 42.1 | 32.6 | 29.9 |

The Q4_K_M file averages 6.3 bits per weight: most matrices of this model have rows of 896 weights, which do not fit the
K formats, so llama-quantize falls back to Q5_0 and Q8_0.

With N = 64 and Q4_K_M, generation is about 1.3x faster; an output layer that cost nothing would give about 1.45x.
The same token as with all logits was chosen at 933 of 960 positions. In 21 of the 27 others the winner was still
kept: the full path quantizes the hidden state and this one does not, which can swap two close tokens.

32 complete replies of the instruction-tuned model, read blind: all 32 kept their meaning, 28 were the same word for word. The texts,
the replies and the scores are in [llm-sampling-study](https://github.com/rhodium-org/llm-sampling-study).

## Critical response as the second cut

`--output-elim-optimism I` replaces the fixed cut after the second round. The response `r` of a token is the
probability that it ends above the current leader once the unread coordinates are added, `r_b` is the average response
of the vocabulary, and a token is kept if `r > (1 + I*r_b)/(2 + I - r_b)`. This is the critical response of the
"secret optimist" variant of stochastic search (H. J. Grech-Cini, *Locating Facial Features*, PhD thesis, University of
Reading, 1995, appendix).

Q4_K_M, N = 64, 960 tokens, same setup as above:

| Second cut | Exact logits, mean / median | Winner kept | Output layer, ms | Speedup |
|---|---|---|---|---|
| fixed | 592 / 592 | 954 | 1.9 | 1.29x |
| I = 100 | 122 / 45 | 906 | 2.2 | 1.25x |
| I = 1000 | 366 / 147 | 937 | 2.4 | 1.25x |
| I = 10000 | 691 / 342 | 951 | 2.5 | 1.24x |
| I = 100000 | 911 / 529 | 957 | 2.6 | 1.24x |

The dial works, but it is not faster than the fixed cut: exact logits cost little (122 or 911 of them differ by
about 0.4 ms), and finding the leader across all threads costs more than it saves. The fixed cut stays the default.

## Limits

- Dropped tokens have no probability. Greedy and top-k sampling with a small k are close to the full output layer;
  sampling from the whole distribution, perplexity and embeddings of logits are not.
- The gain shrinks as the output layer becomes a smaller part of the model.
- Runs on the CPU and needs n_embd * n_vocab bytes of extra memory (130 MiB here).
- Falls back to all logits for a LoRA, bias or scaling on the output, and for an output matrix that is not readable
  from host memory (on another device, or repacked and not tied to the token embeddings).
