#pragma once

#include "ggml.h"

#include <cstdint>
#include <map>
#include <vector>

// Attention for one new token that reads the past in whole blocks of neighbouring cells, once for all query heads that share
// a key/value head. With share = 1 every block is read and the result is exact. Below that, blocks are drawn at random:
// for certain if they held at least 5% of a head's attention lately, likely if they held some, with a small chance otherwise. A drawn block counts
// 1/probability, so that the expected sums stay those of the full attention. The newest cells are always read.
// The first token after anything but a plain continuation (another conversation, a shift) is computed from all blocks.
struct llama_attn_blocks {
    static constexpr int64_t W = 32; // cells per block

    float share = -1.0f; // of the cells to read, 0..1, negative = off

    // nullptr if this attention is not covered, the arguments are those of ggml_flash_attn_ext and ggml_flash_attn_ext_rows
    ggml_tensor * build(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, ggml_tensor * kv_rows, float scale, int il) const;

    struct pick { int32_t block; float weight; };

    // draws about want of the blocks 1..u.size()-1 with probabilities in proportion to u, block 0 is always taken
    static void draw(const std::vector<float> & u, double want, uint32_t seed, std::vector<pick> & out);

    // what is remembered between two tokens
    struct layer {
        const llama_attn_blocks * self = nullptr;
        float    scale = 0.0f;
        int64_t  n_vis = 0;                    // cells the last token saw
        uint32_t print = 0;                    // fingerprint of the first and the newest key it saw
        std::vector<float> mem;                // [head][block] share of the attention when the block was last read
        int64_t  n_mem = 0;                    // blocks per head in mem
        std::vector<std::vector<pick>> picks;  // [key head] blocks of the current token
    };

private:
    mutable bool warned = false;
    mutable std::map<int, layer> layers; // has to live as long as the graphs
};
