#pragma once

#include "llama.h"

#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

class llama_kv_cache_context;

// Where the words of a chat were said: for every token the blocks of neighbouring cells that hold it. A name that comes up again leads back to
// what was said about it, while a long prompt is read (see llama_attn_read) and while a reply is written (see llama_attn_blocks)
struct llama_attn_words {
    static constexpr int64_t W = 32; // cells per block

    struct chat {
        uint64_t n_edits = 0, used = 0;
        std::vector<llama_token> tokens;                             // of its cells in order, negative = not known
        std::unordered_map<llama_token, std::vector<int32_t>> where; // in order

        void add(llama_token token);

        // at most n of the blocks from .. to - 1, those that hold the rarest of the newest n_new words, in order
        void find(int64_t n_new, int64_t from, int64_t to, int64_t n, std::vector<int32_t> & blocks) const;
    };

    // the chat as it is now in the memory, with the n_new newest tokens, which are all that is added if nothing else happened to it since
    // it was last asked for. use_rows: in the order of the positions, otherwise in that of the cells
    const chat & follow(const llama_kv_cache_context * kv, bool use_rows, llama_seq_id seq_id, int64_t n_cells, uint64_t n_edits, const llama_token * newest, int64_t n_new);

private:
    std::map<llama_seq_id, chat> chats;
    uint64_t n_asked = 0;
};
