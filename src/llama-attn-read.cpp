#include "llama-attn-read.h"

#include "llama-attn-blocks.h"
#include "llama-cparams.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

static constexpr int64_t FIRST = llama_attn_read::FIRST, NEWEST = llama_attn_read::NEWEST, W = llama_attn_read::W;
static constexpr int64_t PAD = 256; // the kernels want lists of whole 256 rows

// what was read with lists, printed at exit with LLAMA_ATTN_READ_STATS
// tl: implements llama-fork/REQ-0020
static struct attn_read_stats {
    std::atomic<int64_t> n_list{0}, n_batch{0}, n_seen{0}, n_all{0};
    std::atomic<float> top{1.0f}; // the most a cell counted
    std::atomic<int> n_full{0};   // layers that looked at everything all the same
    std::atomic<int64_t> n_word{0}; // far blocks chosen by words, one list for all layers
    const bool on = std::getenv("LLAMA_ATTN_READ_STATS") != nullptr;
    ~attn_read_stats() {
        if (!on || n_batch == 0) { return; }
        fprintf(stderr, "ATTN_READ %lld of %lld batches with lists, %.4f of the cells of these, a cell counted up to %.0f times, %d layers in full, %lld blocks by words\n", (long long) n_list, (long long) n_batch, n_all > 0 ? (double) n_seen/n_all : 1.0, top.load(), n_full.load(), (long long) n_word);
    }
} stats;

// tl: implements llama-fork/REQ-0023
int64_t llama_attn_read::n_list(int64_t n_cells, int64_t n_tokens, int64_t n_outputs) const {
    const int64_t n = GGML_PAD(FIRST + far + NEWEST + W + n_tokens, PAD);
    // nothing to gain below twice that
    return far < 0 || n_outputs > 0 || n_tokens < 2 || n_cells < 2*n ? 0 : n;
}

// tl: implements llama-fork/REQ-0023
void llama_attn_read::choose(int64_t n_cells, int64_t n_tokens, uint32_t seed, std::vector<int32_t> & cells, std::vector<float> & log_weights, const std::vector<int32_t> & certain) const {
    cells.clear();
    log_weights.clear();
    const int64_t n_far = (n_cells - n_tokens - NEWEST - FIRST)/W, newest = FIRST + n_far*W; // blocks in between, first of the newest cells
    const auto add = [&](int64_t from, int64_t to, float lw) { for (int64_t i = from; i < to; ++i) { cells.push_back(i); log_weights.push_back(lw); } };
    add(0, FIRST, 0.0f);
    if (far > 0) {
        // distance of a block to the newest cells in units of NEWEST: below 1, 1 to 2, 2 to 4, ... each of these gets the same chance
        static thread_local std::vector<float> u;
        static thread_local std::vector<llama_attn_blocks::pick> picks;
        const auto octave = [&](int64_t b) { const int64_t d = (n_far - 1 - b)*W/NEWEST; int o = 0; while (d >> o) { ++o; } return o; };
        int64_t count[64] = {};
        for (int64_t b = 0; b < n_far; ++b) { count[octave(b)]++; }
        u.assign(n_far + 1, 0.0f); // draw always takes the first block, so there is one more that means nothing
        for (int64_t b = 0; b < n_far; ++b) { u[b + 1] = 1.0f/count[octave(b)]; }
        for (int32_t b : certain) { u[b + 1] = 0.0f; }
        const int64_t want = far/W - (int64_t) certain.size();
        picks.clear();
        if (want > 0) { llama_attn_blocks::draw(u, want, seed, picks); }
        size_t c = 0;
        int64_t n_drawn = 0;
        const auto add_certain = [&](int64_t before) { for (; c < certain.size() && certain[c] < before; ++c) { add(FIRST + certain[c]*W, FIRST + (certain[c] + 1)*W, 0.0f); } };
        for (const auto & p : picks) {
            if (p.block == 0 || n_drawn >= want) { continue; }
            n_drawn++;
            add_certain(p.block - 1);
            // tl: implements llama-fork/REQ-0025
            const float w = limit > 0.0f ? std::min(p.weight, limit) : p.weight;
            add(FIRST + (p.block - 1)*W, FIRST + p.block*W, std::log(w));
        }
        add_certain(n_far);
    }
    add(newest, n_cells, 0.0f);
}

// tl: implements llama-fork/REQ-0027
void llama_attn_read::find(const std::vector<llama_token> & tokens, int64_t n_cells, int64_t n_tokens, int64_t n, std::vector<int32_t> & blocks) {
    blocks.clear();
    const int64_t n_far = (n_cells - n_tokens - NEWEST - FIRST)/W;
    if (n <= 0 || n_far <= 0) { return; }
    std::unordered_map<llama_token, std::vector<int32_t>> where; // the blocks that hold a word of the batch
    for (int64_t i = n_cells - n_tokens; i < n_cells; ++i) { if (tokens[i] >= 0) { where[tokens[i]]; } }
    for (int64_t b = 0; b < n_far; ++b) {
        for (int64_t i = FIRST + b*W; i < FIRST + (b + 1)*W; ++i) {
            const auto it = where.find(tokens[i]);
            if (it != where.end() && (it->second.empty() || it->second.back() != b)) { it->second.push_back(b); }
        }
    }
    // the fourth power lets one name that was mentioned once win over many half common words
    std::vector<double> score(n_far, 0.0);
    for (const auto & w : where) {
        if (w.second.empty()) { continue; }
        const double rare = std::log((double) n_far/w.second.size());
        for (int32_t b : w.second) { score[b] += rare*rare*rare*rare; }
    }
    for (int64_t b = 0; b < n_far; ++b) { if (score[b] > 0.0) { blocks.push_back(b); } }
    if ((int64_t) blocks.size() > n) {
        std::nth_element(blocks.begin(), blocks.begin() + n, blocks.end(), [&](int32_t a, int32_t b) { return score[a] != score[b] ? score[a] > score[b] : a > b; });
        blocks.resize(n);
        std::sort(blocks.begin(), blocks.end());
    }
}

void llama_attn_read::remember(const llama_ubatch & ubatch) const {
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos pos = ubatch.pos[i];
        if (pos < 0) { continue; }
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            auto & text = texts[ubatch.seq_id[i][s]];
            if ((size_t) pos >= text.size()) { text.resize(pos + 1, -1); }
            text[pos] = ubatch.token ? ubatch.token[i] : -1;
        }
    }
}

llm_graph_input_attn_read::llm_graph_input_attn_read(const llama_attn_read & read, const llama_kv_cache_context * kv, ggml_context * ctx, const llama_ubatch & ubatch, int64_t n_list, int64_t n_layer) :
    read(read), kv(kv), n_list(n_list), n_tokens(ubatch.n_tokens) {
    if (n_list == 0) { return; }
    rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_list, n_layer);
    mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_list, n_tokens, n_layer);
    ggml_set_input(rows);
    ggml_set_input(mask);
    ggml_set_name(rows, "attn_inp_read_rows");
    ggml_set_name(mask, "attn_inp_read_mask");
}

static int64_t list_length(const llama_attn_read & read, const llama_kv_cache_context * kv, const llama_ubatch & ubatch, int64_t n_outputs, std::vector<int32_t> & cells) {
    if (read.far < 0 || !kv || ubatch.n_tokens < 2 || n_outputs > 0 || !kv->get_chat_rows(cells)) { return 0; }
    return read.n_list(cells.size(), ubatch.n_tokens, n_outputs);
}

std::unique_ptr<llm_graph_input_attn_read> llm_graph_input_attn_read::make(const llm_graph_context & g) {
    if (!g.cparams.attn_read || g.is_reserve || !g.cparams.fused_kv_rows || !g.cparams.kv_unified) { return nullptr; }
    const auto * kv = dynamic_cast<const llama_kv_cache_context *>(g.mctx);
    std::vector<int32_t> cells;
    const int64_t n = list_length(*g.cparams.attn_read, kv, g.ubatch, g.n_outputs, cells);
    return kv ? std::make_unique<llm_graph_input_attn_read>(*g.cparams.attn_read, kv, g.ctx0, g.ubatch, n, g.n_layer) : nullptr;
}

void llm_graph_input_attn_read::set_input(const llama_ubatch * ubatch) {
    if (read.words > 0.0f) { read.remember(*ubatch); }
    stats.n_batch++;
    if (!is_active() || !rows->buffer || !mask->buffer) { return; }
    GGML_ASSERT(ggml_backend_buffer_is_host(rows->buffer) && ggml_backend_buffer_is_host(mask->buffer));
    std::vector<int32_t> all, cells;
    std::vector<float> lw;
    GGML_ASSERT(kv->get_chat_rows(all));
    const int64_t n_cells = all.size();
    stats.n_list++;
    const ggml_fp16_t hidden = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> line(n_list);
    int n_full = 0;
    std::vector<int32_t> certain;
    if (read.words > 0.0f) {
        const auto & text = read.texts[ubatch->seq_id[0][0]];
        // without gaps in the positions, cell i of the chat holds position i
        if (ubatch->pos[n_tokens - 1] == n_cells - 1 && (int64_t) text.size() >= n_cells) { llama_attn_read::find(text, n_cells, n_tokens, (int64_t) (read.words*read.far/W), certain); }
        stats.n_word += certain.size();
    }
    for (int64_t il = 0; il < rows->ne[1]; ++il) {
        if (read.is_full(il)) { n_full++; continue; }
        read.choose(n_cells, n_tokens, (uint32_t) ubatch->pos[0]*0x9E3779B1u + (uint32_t) il*0x85EBCA6Bu, cells, lw, certain);
        GGML_ASSERT((int64_t) cells.size() <= n_list);
        stats.n_seen += cells.size();
        stats.n_all  += n_cells;
        for (float w : lw) { if (std::exp(w) > stats.top) { stats.top = std::exp(w); } }
        int32_t * r = (int32_t *) rows->data + il*n_list;
        for (int64_t i = 0; i < n_list; ++i) { r[i] = i < (int64_t) cells.size() ? all[cells[i]] : -1; }
        std::fill(line.begin(), line.end(), hidden);
        for (size_t i = 0; i < cells.size(); ++i) { line[i] = ggml_fp32_to_fp16(lw[i]); }
        // the tokens of the batch are the last cells, in order: token t does not see those after it
        for (int64_t t = 0; t < n_tokens; ++t) {
            ggml_fp16_t * m = (ggml_fp16_t *) mask->data + (il*n_tokens + t)*n_list;
            const int64_t n_seen = cells.size() - (n_tokens - 1 - t);
            memcpy(m, line.data(), n_seen*sizeof(ggml_fp16_t));
            std::fill(m + n_seen, m + n_list, hidden);
        }
    }
    stats.n_full = n_full;
}

bool llm_graph_input_attn_read::can_reuse(const llm_graph_params & params) {
    kv = dynamic_cast<const llama_kv_cache_context *>(params.mctx);
    std::vector<int32_t> cells;
    return n_tokens == params.ubatch.n_tokens && list_length(read, kv, params.ubatch, params.n_outputs, cells) == n_list;
}

ggml_tensor * llm_graph_input_attn_read::get_rows(ggml_context * ctx, int il) const {
    return ggml_view_2d(ctx, rows, n_list, 1, rows->nb[1], il*rows->nb[1]);
}

ggml_tensor * llm_graph_input_attn_read::get_mask(ggml_context * ctx, int il) const {
    return ggml_view_4d(ctx, mask, n_list, n_tokens, 1, 1, mask->nb[1], mask->nb[2], mask->nb[2], il*mask->nb[2]);
}
