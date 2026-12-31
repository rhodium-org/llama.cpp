# llama.cpp/examples/shader-bench

Experimental. Do the CPU approximations of this branch also pay off on a GPU? The kernels are written as Vulkan compute
shaders and timed with the GPU's own clock on real weights, activations, keys and values of Qwen2.5-1.5B-Instruct.
Every result is checked against the exact answer. It is a benchmark, not a part of the Vulkan backend.

```sh
./build.sh
python capture.py model_dir tokens.txt    # real inputs, writes d/
python mkmlp.py model_dir/model.safetensors
python bench.py attn
python bench.py mlp
```

The runner refuses software renderers. Method and baseline share layout and style, and all choices are made on the GPU.

## Results

Intel UHD Graphics 620 (integrated, shares memory with the CPU), 4 layers, median of 40 runs, two rounds.

Attention for one new token after 5126 tokens, F16 keys and values:

| | Values read | Error | ms |
|---|---|---|---|
| exact                 | 100%     | 0.000       | 3.93-3.94 |
| cut 0.001, dropped    | 0.7-1.1% | 0.05-0.09   | 2.54-2.55 |
| cut 0.001, sampled    | 1.6-2.3% | 0.01-0.02   | 2.62-2.63 |
| cut 0.01, sampled     | 0.4-0.6% | 0.06-0.13   | 2.53-2.57 |

Reading the values falls from 1.5 to 0.2 ms. Scoring all keys (1.7 ms) is now the largest part.

Feed-forward matrices (12 matrices, 4 layers):

| | Error | ms |
|---|---|---|
| standard 4-bit          | 0.09 | 4.8-4.9 |
| 2-bit only              | 0.34 | 4.2-4.3 |
| coarse, SHARE = 0.10    | 0.17 | 5.5 |
| coarse, SHARE = 0.15    | 0.15 | 5.8 |
| coarse, SHARE = 0.25    | 0.12 | 6.5 |

The coarse weights do not pay off here: this GPU is limited by arithmetic, so half the bits save little time.

For scale: with the Vulkan backend of llama.cpp this model takes 124 ms per token in an empty context and 151 ms after 4096
tokens, so on this GPU the attention cut would save only a few percent of a token. The CPU takes about 50 ms in an empty context.
Nothing here says what a discrete GPU would do: its balance of memory speed and arithmetic is different.
