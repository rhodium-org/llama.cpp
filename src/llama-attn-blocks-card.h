#pragma once

#include "llama-attn-blocks.h"
#include "llama-graph.h"

#include <map>
#include <string>
#include <vector>

class llama_kv_cache_context;

// Guided blocks (see llama_attn_blocks) for keys and values on an NVIDIA card. The engine's own attention kernels read the blocks:
// every key head of every chat becomes a slice of ggml_flash_attn_ext_rows with its own rows, and the mask of a drawn block carries
// log(1/probability). The kernels also report where the attention went. Blocks are chosen here, once per token for all layers, and
// what is remembered comes back with the logits, so nothing crosses the bus for single layers.
struct llama_attn_blocks_card {
    // backends: of the layers whose keys and values are on a card this works on, nullptr for the others and for layers without keys and values. n_threads: for choosing
    llama_attn_blocks_card(const llama_attn_blocks & rules, std::vector<ggml_backend_t> backends, std::vector<int64_t> n_head_kv, int n_threads);
    ~llama_attn_blocks_card();

    // before the graph of a step is built or used again: takes in what the last step reported and chooses the blocks of this one
    void prepare(const llama_kv_cache_context * kv, bool use_rows);
    // after the graph was queued: asks for its report. The caller waits for the backends before it calls prepare again
    void fetch();
    // the step failed or belongs to something else
    void drop() { active = false; }

    bool is_pending() const { return pending; }

    // the layers of one card
    struct group {
        ggml_backend_t       backend;
        std::vector<int>     layers;
        std::vector<int32_t> blocks;      // [layer][chat][key head][n_pick], -1 = none
        std::vector<float>   log_weights; // same
        std::vector<float>   divide;      // same, 1/weight
        std::vector<float>   shares;      // same, the report
    };

    // what a graph was built for
    struct shape {
        int64_t n_pick = 0, n_chats = 0; // 0 = the normal attention
        int     version = 0;             // of the set of layers
        bool operator==(const shape & o) const { return n_pick == o.n_pick && n_chats == o.n_chats && version == o.version; }
    };
    shape get_shape() const { return active ? cur : shape{ 0, 0, version }; }

    int64_t n_head_kv = 0; // of all layers in the groups
    std::vector<group> groups;

    bool covers(int il) const { return il >= 0 && il < (int) backends.size() && backends[il]; }
    void leave_out(int il, const char * why); // the layer keeps the normal attention

    // of the graph that runs now, set by its input
    std::vector<ggml_tensor *> reports; // [group]

private:
    struct chat {
        llama_pos pos     = -1; // of the last token
        int64_t   n_cells = 0;  // it saw
        uint64_t  n_edits = 0;
        std::vector<std::vector<float>> mem; // [layer*n_head_kv + key head][block] share of the attention when the block was last read
    };

    const llama_attn_blocks & rules;
    const int n_threads;
    std::vector<ggml_backend_t> backends; // [layer]
    std::map<llama_seq_id, chat> chats;

    // the current step
    struct part { llama_seq_id seq_id; bool known; };
    std::vector<part> parts; // [chat of this step]
    struct list {
        size_t  group, chat, at; // at: where it starts in the arrays of its group
        int64_t head;            // layer*n_head_kv + key head
        std::vector<float> * mem;
    };
    std::vector<list> lists;
    std::vector<std::vector<llama_attn_blocks::pick>> picks; // [list]
    shape cur;
    bool  active  = false;
    bool  pending = false;
    int   version = 0;
    bool  warned  = false;

    void regroup();
    void collect();
    template <typename F> void each_list(int64_t n_blocks, F f) const;
};

class llm_graph_input_attn_blocks : public llm_graph_input_i {
public:
    explicit llm_graph_input_attn_blocks(llama_attn_blocks_card & card) : card(card), built(card.get_shape()), inputs(card.groups.size()) {}

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    // the attention of a layer, arguments as for ggml_flash_attn_ext_rows, or nullptr: the normal attention is wanted
    ggml_tensor * build_attn(ggml_context * ctx, ggml_backend_sched_t sched, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, ggml_tensor * kv_rows, float scale, int il);

private:
    llama_attn_blocks_card & card;
    llama_attn_blocks_card::shape built;
    struct tensors {
        ggml_tensor * blocks = nullptr, * log_weights = nullptr; // [n_pick, n_head_kv, chats, layers]
        ggml_tensor * rows = nullptr, * mask = nullptr;          // [n_pick*W, n_head_kv*chats, layers]
        ggml_tensor * shares = nullptr;                          // [n_pick, n_head_kv*chats, layers]
    };
    std::vector<tensors> inputs; // [group]
};
