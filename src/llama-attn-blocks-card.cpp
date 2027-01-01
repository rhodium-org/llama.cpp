#include "llama-attn-blocks-card.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

static constexpr int64_t W = llama_attn_blocks::W;
static_assert(W == GGML_FATTN_SHARE_ROWS, "the kernels report other blocks than are chosen here");

static constexpr int64_t N_PICK_PAD = 256/W; // the kernels want lists of whole 256 rows

// The mask holds log(weight) as a half precision number. In steps of 1/128 it can hold every value below 16 exactly, so what the
// kernel counted in can be divided out again. Tables, because this is done for tens of thousands of blocks per token
static const struct weight_tables {
    static constexpr int BITS = 12, STEPS = 128, N = 16*STEPS;
    float log_of[1 << BITS]; // of the mantissa
    float inverse[N];        // exp(-i/STEPS)
    weight_tables() {
        for (int i = 0; i < 1 << BITS; ++i) { log_of[i] = std::log(1.0f + (i + 0.5f)/(1 << BITS)); }
        for (int i = 0; i < N; ++i) { inverse[i] = std::exp(-(float) i/STEPS); }
    }
    // weight >= 1 -> index into inverse
    int index(float w) const {
        uint32_t u;
        memcpy(&u, &w, 4);
        const float l = ((int) (u >> 23) - 127)*0.693147181f + log_of[(u >> (23 - BITS)) & ((1 << BITS) - 1)];
        return std::min((int) (l*STEPS + 0.5f), N - 1);
    }
} tables;

// tl: implements llama-fork/REQ-0022
llama_attn_blocks_card::llama_attn_blocks_card(const llama_attn_blocks & rules, std::vector<ggml_backend_t> b, std::vector<int64_t> n_kv, int n_threads) : rules(rules), n_threads(n_threads), backends(std::move(b)) {
    for (size_t il = 0; il < backends.size(); ++il) {
        if (!backends[il]) { continue; }
        if (n_head_kv == 0) { n_head_kv = n_kv[il]; }
        if (n_kv[il] != n_head_kv) { leave_out(il, "another number of key heads than the first layer"); }
    }
    regroup();
}

llama_attn_blocks_card::~llama_attn_blocks_card() {
    if (pending) { for (auto & g : groups) { ggml_backend_synchronize(g.backend); } }
}

void llama_attn_blocks_card::leave_out(int il, const char * why) {
    if (!warned) { LLAMA_LOG_WARN("%s: attention blocks are not used in layer %d on %s: %s\n", __func__, il, ggml_backend_name(backends[il]), why); }
    warned = true;
    backends[il] = nullptr;
    version++; // the groups change with the next step, this graph still has the old ones
}

void llama_attn_blocks_card::regroup() {
    groups.clear();
    for (size_t il = 0; il < backends.size(); ++il) {
        if (!backends[il]) { continue; }
        auto g = std::find_if(groups.begin(), groups.end(), [&](const auto & x) { return x.backend == backends[il]; });
        if (g == groups.end()) { groups.push_back({ backends[il], {}, {}, {}, {}, {} }); g = groups.end() - 1; }
        g->layers.push_back(il);
    }
}

void llama_attn_blocks_card::fetch() {
    if (!active) { return; }
    for (size_t i = 0; i < groups.size(); ++i) {
        auto & g = groups[i];
        g.shares.resize(g.blocks.size());
        if (reports[i]) { ggml_backend_tensor_get_async(g.backend, reports[i], g.shares.data(), 0, g.shares.size()*sizeof(float)); }
    }
    active  = false;
    pending = true;
}

// Splits n lists of blocks over some threads. All of it is done while the card waits, and starting a thread takes about 10 us
template <typename F>
void llama_attn_blocks_card::each_list(int64_t n_blocks, F f) const {
    const int64_t n = lists.size(), nt = n_blocks < 20000 ? 1 : std::clamp<int64_t>(n_threads, 1, std::min<int64_t>(n, 4));
    const auto part = [&](int64_t t) { for (int64_t i = n*t/nt; i < n*(t + 1)/nt; ++i) { f(lists[i], i); } };
    std::vector<std::thread> threads;
    for (int64_t t = 1; t < nt; ++t) { threads.emplace_back(part, t); }
    part(0);
    for (auto & t : threads) { t.join(); }
}

// remembers where the attention of the last step was
// tl: implements llama-fork/REQ-0007, llama-fork/REQ-0022
void llama_attn_blocks_card::collect() {
    pending = false;
    each_list(lists.size()*cur.n_pick*4, [&](const list & l, int64_t) { // the memory is not read in order
        const auto & g = groups[l.group];
        if (!reports[l.group]) { return; }
        const bool known = parts[l.chat].known;
        for (size_t j = l.at; j < l.at + cur.n_pick && g.blocks[j] >= 0; ++j) {
            const float s = g.shares[j]*g.divide[j]; // the kernel counted the weight in
            float & y = (*l.mem)[g.blocks[j]];
            y = std::max(s, known ? llama_attn_blocks::KEEP*y : 0.0f);
        }
    });
}

// tl: implements llama-fork/REQ-0009, llama-fork/REQ-0010, llama-fork/REQ-0021, llama-fork/REQ-0022
void llama_attn_blocks_card::prepare(const llama_kv_cache_context * kv, bool use_rows) {
    const int64_t t_start = ggml_time_us();
    if (pending) { collect(); }
    active = false;
    std::vector<llama_kv_chat> now;
    if (!kv || !kv->get_chats(use_rows, now)) { return; } // not one token per chat
    if (cur.version != version) { regroup(); chats.clear(); }
    if (groups.empty()) { return; }

    parts.clear();
    int64_t n_blocks = 0;
    for (const auto & n : now) {
        auto & c = chats[n.seq_id];
        const bool known = c.n_cells > 0 && c.pos + 1 == n.pos && c.n_cells + 1 == n.n_cells && c.n_edits == n.n_edits;
        if (!known) { c.mem.assign(backends.size()*n_head_kv, {}); }
        c.pos = n.pos; c.n_cells = n.n_cells; c.n_edits = n.n_edits;
        parts.push_back({ n.seq_id, known });
    }
    // one list for every layer, chat and key head
    lists.clear();
    for (size_t ig = 0; ig < groups.size(); ++ig) {
        for (int il : groups[ig].layers) {
            for (size_t ic = 0; ic < parts.size(); ++ic) {
                for (int64_t h = 0; h < n_head_kv; ++h) {
                    lists.push_back({ ig, ic, 0, il*n_head_kv + h, &chats[parts[ic].seq_id].mem[il*n_head_kv + h] });
                    n_blocks += (now[ic].n_cells + W - 1)/W;
                }
            }
        }
    }
    if (picks.size() < lists.size()) { picks.resize(lists.size()); }
    each_list(n_blocks, [&](const list & l, int64_t i) {
        const auto & n = now[l.chat];
        const int64_t n_all = (n.n_cells + W - 1)/W, n_old = llama_attn_blocks::n_old(n.n_cells);
        const bool some = parts[l.chat].known && rules.share < 1.0f && n_old >= llama_attn_blocks::N_MIN;
        if ((int64_t) l.mem->size() < n_all) { l.mem->resize(n_all + 32, 0.0f); }
        // changes with the token, a repeated run draws the same
        const uint32_t seed = (uint32_t) n.pos*0x9E3779B1u + (uint32_t) l.head*0x85EBCA6Bu + (uint32_t) n.seq_id*0xC2B2AE35u;
        rules.choose(l.mem->data(), some ? n_old : 0, n.n_cells, seed, picks[i], rules.get_led(l.chat));
    });

    // keep the length while it fits, a new one means a new graph. Lists that are much too long leave the kernels idle
    int64_t n_need = 0, n_picked = 0;
    for (size_t i = 0; i < lists.size(); ++i) { n_need = std::max<int64_t>(n_need, picks[i].size()); n_picked += picks[i].size(); }
    const int64_t n_chats = parts.size();
    const bool keep = cur.version == version && cur.n_chats == n_chats && cur.n_pick >= n_need && cur.n_pick <= n_need + n_need/8 + N_PICK_PAD;
    if (!keep) {
        cur = { (int64_t) GGML_PAD(n_need + n_need/32, N_PICK_PAD), n_chats, version };
    }
    size_t at = 0;
    for (size_t i = 0; i < lists.size(); ++i) {
        at = i > 0 && lists[i].group == lists[i - 1].group ? at + cur.n_pick : 0;
        lists[i].at = at;
    }
    for (auto & g : groups) {
        const size_t n = g.layers.size()*n_chats*n_head_kv*cur.n_pick;
        g.blocks.resize(n); g.log_weights.resize(n); g.divide.resize(n);
    }
    each_list(n_picked*4, [&](const list & l, int64_t i) {
        auto & g = groups[l.group];
        size_t j = l.at;
        for (const auto & p : picks[i]) {
            const int w = p.weight > 1.0f ? tables.index(p.weight) : 0;
            g.blocks[j]      = p.block;
            g.log_weights[j] = (float) w/weight_tables::STEPS;
            g.divide[j]      = tables.inverse[w];
            j++;
        }
        for (; j < l.at + cur.n_pick; ++j) { g.blocks[j] = -1; g.log_weights[j] = 0.0f; g.divide[j] = 1.0f; }
    });
    reports.assign(groups.size(), nullptr);
    active = true;

    for (size_t i = 0; i < lists.size(); i += n_head_kv) {
        int64_t n_read = 0;
        for (int64_t h = 0; h < n_head_kv; ++h) { n_read += picks[i + h].size(); }
        const auto * led = rules.get_led(lists[i].chat);
        llama_attn_blocks::count(ggml_backend_name(groups[lists[i].group].backend), n_read, (now[lists[i].chat].n_cells + W - 1)/W*n_head_kv, led ? led->size()*n_head_kv : 0);
    }
    llama_attn_blocks::count_step(ggml_time_us() - t_start, !keep);
}

void llm_graph_input_attn_blocks::set_input(const llama_ubatch * /*ubatch*/) {
    if (built.n_pick == 0) { return; }
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto & t = inputs[i];
        if (!t.blocks || !t.blocks->buffer) { continue; }
        ggml_backend_tensor_set(t.blocks,      card.groups[i].blocks.data(),      0, ggml_nbytes(t.blocks));
        ggml_backend_tensor_set(t.log_weights, card.groups[i].log_weights.data(), 0, ggml_nbytes(t.log_weights));
        card.reports[i] = t.shares;
    }
}

bool llm_graph_input_attn_blocks::can_reuse(const llm_graph_params & /*params*/) {
    return built == card.get_shape();
}

// tl: implements llama-fork/REQ-0003, llama-fork/REQ-0022
ggml_tensor * llm_graph_input_attn_blocks::build_attn(ggml_context * ctx, ggml_backend_sched_t sched, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, ggml_tensor * kv_rows, float scale, int il) {
    if (built.n_pick == 0 || !card.covers(il)) { return nullptr; }
    size_t ig = 0, slot = 0;
    for (; ig < card.groups.size(); ++ig) {
        const auto & l = card.groups[ig].layers;
        slot = std::find(l.begin(), l.end(), il) - l.begin();
        if (slot < l.size()) { break; }
    }
    if (ig == card.groups.size()) { return nullptr; }

    // the keys of this layer in the cache the blocks were chosen for, and nothing else
    const ggml_tensor * cache = k;
    while (cache->view_src) { cache = cache->view_src; }
    const std::string name = "cache_k_l" + std::to_string(il);
    if (name != cache->name) { return nullptr; }

    const int64_t n_kv = k->ne[2], g = q->ne[2]/n_kv, chats = built.n_chats, slices = n_kv*chats, dk = k->ne[0], dv = v->ne[0];
    const char * why =
        n_kv != card.n_head_kv || v->ne[2] != n_kv || q->ne[2]%n_kv != 0                                        ? "the heads do not fit" :
        q->ne[1] != 1 || q->ne[3] != chats || q->nb[2] != dk*sizeof(float) || q->nb[3] != q->ne[2]*q->nb[2]     ? "the queries are not in one piece" :
        k->nb[1] != n_kv*k->nb[2] || v->nb[1] != n_kv*v->nb[2] || k->nb[2] != ggml_row_size(k->type, dk) || v->nb[2] != ggml_row_size(v->type, dv) ? "the heads of a key are not neighbours" :
        !mask || mask->type != GGML_TYPE_F16 || mask->ne[1] != 1 || mask->ne[2] != 1 || mask->ne[3] != chats    ? "another kind of mask" :
        kv_rows ? (k->ne[3] != 1 || kv_rows->ne[1] != chats ? "another kind of list" : nullptr) :
        k->ne[3] != chats || v->ne[3] != chats || k->nb[3]%k->nb[1] != 0 || k->nb[3]/k->nb[1] != v->nb[3]/v->nb[1] ? "the caches of the chats are not alike" : nullptr;
    if (why) { card.leave_out(il, why); return nullptr; }

    ggml_backend_t backend = card.groups[ig].backend;
    const int64_t n_layers = card.groups[ig].layers.size(), n_list = built.n_pick*W, stride = k->nb[3]/k->nb[1];
    auto & t = inputs[ig];
    if (!t.blocks) {
        t.blocks      = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, built.n_pick, n_kv, chats, n_layers);
        t.log_weights = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, built.n_pick, n_kv, chats, n_layers);
        t.shares      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, built.n_pick, slices, n_layers);
        ggml_set_input(t.blocks);
        ggml_set_input(t.log_weights);
        ggml_set_output(t.shares); // written beside the result of the attention
        ggml_tensor * args[] = { t.blocks, t.log_weights, mask, kv_rows };
        auto op = [&](ggml_type type) {
            ggml_tensor * r = ggml_custom_4d(ctx, type, n_list, slices, n_layers, 1, args, kv_rows ? 4 : 3, nullptr, 1, const_cast<char *>("ggml_internal_block_rows"));
            r->op_params[GGML_INTERNAL_OP_PARAMS + 0] = W;
            r->op_params[GGML_INTERNAL_OP_PARAMS + 1] = kv_rows ? 0 : stride;
            return r;
        };
        t.rows = op(GGML_TYPE_I32);
        t.mask = op(GGML_TYPE_F16);
        ggml_set_name(t.blocks, "attn_inp_blocks");
        ggml_set_name(t.log_weights, "attn_inp_block_weights");
        ggml_set_name(t.shares, "attn_block_shares");
        ggml_set_name(t.rows, "attn_block_rows");
        ggml_set_name(t.mask, "attn_block_mask");
        for (ggml_tensor * x : { t.rows, t.mask, t.shares }) { ggml_backend_sched_set_tensor_backend(sched, x, backend); }
    }

    // one row per cell and key head, one slice per chat and key head
    const int64_t n_rows = n_kv*(k->ne[1] + (kv_rows ? 0 : (chats - 1)*stride));
    ggml_tensor * qs = ggml_view_4d(ctx, q, dk, 1, g, slices, q->nb[2], q->nb[2], g*q->nb[2], 0);
    ggml_tensor * ks = ggml_view_2d(ctx, k, dk, n_rows, k->nb[2], 0);
    ggml_tensor * vs = ggml_view_2d(ctx, v, dv, n_rows, v->nb[2], 0);
    ggml_tensor * rs = ggml_view_2d(ctx, t.rows,   n_list, slices, t.rows->nb[1], slot*t.rows->nb[2]);
    ggml_tensor * ms = ggml_view_4d(ctx, t.mask,   n_list, 1, 1, slices, t.mask->nb[1], t.mask->nb[1], t.mask->nb[1], slot*t.mask->nb[2]);
    ggml_tensor * ss = ggml_view_2d(ctx, t.shares, built.n_pick, slices, t.shares->nb[1], slot*t.shares->nb[2]);

    ggml_tensor * res = ggml_flash_attn_ext_rows(ctx, qs, ks, vs, ms, rs, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(res, GGML_PREC_F32);
    ggml_flash_attn_ext_set_shares(res, ss);
    if (!ggml_backend_supports_op(backend, res)) { card.leave_out(il, "its kernels do not cover this memory type or head size"); return nullptr; }
    ggml_set_name(res, "attn_blocks");
    // [dv, heads per key head, 1, slices], in the order of the heads: the same as [dv, heads, 1, chats]
    return ggml_reshape_4d(ctx, res, dv, q->ne[2], 1, chats);
}
