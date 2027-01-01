#pragma once

#include "ggml.h"
#include "llama-attn-words.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

struct llama_attn_blocks_card;

// Attention for one new token that reads the past in whole blocks of neighbouring cells, once for all query heads that share
// a key/value head. With share = 1 every block is read and the result is exact. Below that, blocks are drawn at random:
// for certain if they held at least 5% of a head's attention lately, likely if they held some, with a small chance otherwise. A drawn block counts
// 1/probability, so that the expected sums stay those of the full attention. The newest cells are always read.
// Every chat has a memory of its own, found again by its keys, so chats may take turns or be computed together. The first
// token after anything but the plain continuation of a known chat (a new one, a cut, a shift) is computed from all blocks.
struct llama_attn_blocks {
    static constexpr int64_t W     = 32;   // cells per block
    static constexpr int64_t N_MIN = 8;    // below this many old blocks everything is read
    static constexpr float   KEEP  = 0.8f; // how much of the attention a block once had is remembered per token

    llama_attn_blocks();
    ~llama_attn_blocks();

    float share = -1.0f; // of the cells to read, 0..1, negative = off

    // blocks that are read for certain because they hold the rarest of the newest N_NEW words of the chat, each with the block after it. They
    // take a quarter of the share at most. 0 = none. For experiments, see LLAMA_ATTN_BLOCKS_WORDS
    int32_t n_words = 0;
    static constexpr int64_t N_NEW = 128;
    int64_t most_words(int64_t n_cells) const; // a quarter of the share, two blocks each

    // before every step: finds these blocks for its chats, tokens: the new one of every chat
    void look_up(const llama_kv_cache_context * kv, bool use_rows, const llama_token * tokens) const;

    // of a chat of this step, nullptr = none
    const std::vector<int32_t> * get_led(size_t chat) const { return chat < led.size() ? &led[chat] : nullptr; }

    // for keys and values on the CPU. nullptr if this attention is not covered, the arguments are those of ggml_flash_attn_ext and ggml_flash_attn_ext_rows
    ggml_tensor * build(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, ggml_tensor * kv_rows, float scale, int il) const;

    struct pick { int32_t block; float weight; };

    // draws about want of the blocks 1..u.size()-1 with probabilities in proportion to u, block 0 is always taken
    static void draw(const std::vector<float> & u, double want, uint32_t seed, std::vector<pick> & out);

    // blocks before the newest cells, which are always read
    static int64_t n_old(int64_t n_cells);

    // which blocks to read of n_cells cells. held: the largest share of a head's attention that each of the n_old old blocks held
    // lately, n_old = 0 to read everything. led: blocks that are read for certain whatever they held
    void choose(const float * held, int64_t n_old, int64_t n_cells, uint32_t seed, std::vector<pick> & out, const std::vector<int32_t> * led = nullptr) const;

    // for the statistics: what one layer read for one chat, in blocks of all key heads, how many of them because of words, and where
    static void count(const char * device, int64_t n_read, int64_t n_all, int64_t n_led);
    static void count_step(int64_t t_us, bool new_shape); // choosing for a card, all layers of a step

    // for keys and values on a graphics card, nullptr = there are none
    std::unique_ptr<llama_attn_blocks_card> card;

    // what is remembered of a chat between two tokens
    struct chat {
        int64_t  n_vis = 0;                    // cells the last token saw
        uint32_t print = 0;                    // fingerprint of the keys it saw
        uint64_t used  = 0;                    // when it was last continued
        int64_t  n_mem = 0;                    // blocks per head in mem
        std::vector<float> mem;                // [head][block] share of the attention when the block was last read
    };

    // the chats of the current step: whose memory they use, -1 = none yet, and the blocks they read
    struct plan {
        int known = -1;
        std::vector<std::vector<pick>> picks;  // [key head]
    };

    struct layer {
        const llama_attn_blocks * self = nullptr;
        float    scale = 0.0f;
        uint64_t step  = 0;
        std::vector<chat> chats;
        std::vector<plan> plans;               // [chat of this step]
    };

private:
    mutable bool warned = false;
    mutable std::map<int, layer> layers; // has to live as long as the graphs
    mutable llama_attn_words index;
    mutable std::vector<std::vector<int32_t>> led; // [chat of this step] in order
};
