#pragma once

#include "llama-graph.h"

#include <memory>
#include <vector>

class llama_kv_cache_context;

// Reading a long prompt at a cost per token that does not grow with its length. Every token looks at
//   the first FIRST tokens,
//   the NEWEST tokens before its batch and its batch,
//   far tokens from in between, in blocks of W. Part of them are the blocks that hold the rarest words of the batch, so that a name which comes
//   up again leads back to where it was mentioned; they count once and are the same in every layer. The others are random, and every layer
//   draws its own: every doubling of the distance gets the same number, so they get thinner the further back they are, and a block counts
//   1/probability, up to a limit.
// The batch that asks for output, which holds the end of the prompt, looks at everything.
struct llama_attn_read {
    static constexpr int64_t FIRST = 256, NEWEST = 1024, W = 32;

    int32_t far = -1; // negative = off
    // the most a drawn cell may count, 0 = no limit, which keeps the expected result that of the full attention. But then a block from the oldest
    // part of a very long text counts hundreds of times, and a single one can drown everything else. A limit leans towards the near past instead
    float limit = 16.0f;
    // these layers look at everything, first to last. For experiments, see LLAMA_ATTN_READ_FULL
    int32_t full_first = 0, full_last = -1;
    bool is_full(int il) const { return il >= full_first && il <= full_last; }
    // share of the far tokens that is chosen by words
    float words = 0.5f;
    // tokens: of the chat in the order of their positions, the n_tokens of the batch last, negative = not known. Finds at most n blocks, in order
    static void find(const std::vector<llama_token> & tokens, int64_t n_tokens, int64_t n, std::vector<int32_t> & blocks);

    // length of the lists for a batch, 0 = the normal attention is wanted
    int64_t n_list(int64_t n_cells, int64_t n_tokens, int64_t n_outputs) const;
    // indices into the n_cells cells of the chat in the order of their positions, -1 = padding, and what to add to the scores
    // certain: far blocks that are read in any case, in order
    void choose(int64_t n_cells, int64_t n_tokens, uint32_t seed, std::vector<int32_t> & cells, std::vector<float> & log_weights, const std::vector<int32_t> & certain = {}) const;
};

class llm_graph_input_attn_read : public llm_graph_input_i {
public:
    llm_graph_input_attn_read(const llama_attn_read & read, const llama_kv_cache_context * kv, ggml_context * ctx, const llama_ubatch & ubatch, int64_t n_list, int64_t n_layer);

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    // of a layer: rows I32 [n_list, 1], mask F16 [n_list, n_tokens, 1, 1]
    ggml_tensor * get_rows(ggml_context * ctx, int il) const;
    ggml_tensor * get_mask(ggml_context * ctx, int il) const;

    // false: this batch is read with the normal attention
    bool is_active() const { return n_list > 0; }
    // tl: implements llama-fork/REQ-0026
    bool covers(int il) const { return is_active() && !read.is_full(il); }

    // nullptr: not wanted, or not for this kind of memory
    static std::unique_ptr<llm_graph_input_attn_read> make(const llm_graph_context & g);

private:
    const llama_attn_read & read;
    const llama_kv_cache_context * kv;
    const int64_t n_list, n_tokens;
    ggml_tensor * rows = nullptr; // I32 [n_list, n_layer]
    ggml_tensor * mask = nullptr; // F16 [n_list, n_tokens, n_layer]
};
