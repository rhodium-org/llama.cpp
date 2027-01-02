// Guided blocks on an NVIDIA card: the kernels against plain loops, then whole (tiny, random) models.
// Usage: test-attn-blocks-cuda [model.gguf...]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const int64_t W = GGML_FATTN_SHARE_ROWS;

// ---- one operation

struct shape { int64_t d, g, kv, chats; }; // head size, query heads per key head, key heads, chats

struct result { std::vector<float> out, shares; std::vector<int32_t> rows; std::vector<ggml_fp16_t> mask; };

struct problem {
    shape s;
    ggml_type type;
    int64_t n_cache, n_kv, n_pick; // rows of the cache, cells per chat, blocks per list
    bool lists;                    // with kv_rows, otherwise every chat has a part of the cache
    std::vector<float> q, k, v, log_weights;
    std::vector<char>  kd, vd;     // as stored
    std::vector<int32_t> blocks, kv_rows;
    std::vector<ggml_fp16_t> mask;
    float scale;
};

static problem make(shape s, ggml_type type, bool lists, bool all, std::mt19937 & rng) {
    problem p;
    p.s = s; p.type = type; p.lists = lists;
    p.n_kv    = 1536;
    p.n_cache = lists ? 4096 : p.n_kv*s.chats;
    const int64_t nb = p.n_kv/W, n_live = 1500; // cells that exist, the last blocks are padding
    p.n_pick  = all ? nb : GGML_PAD(nb/3, 256/W);
    p.scale   = 1.0f/std::sqrt((float) s.d);
    std::normal_distribution<float> n;
    p.q.resize(s.d*s.g*s.kv*s.chats); p.k.resize(s.d*s.kv*p.n_cache); p.v.resize(p.k.size());
    for (auto * x : { &p.q, &p.k, &p.v }) { for (auto & y : *x) { y = n(rng); } }
    const std::pair<std::vector<float> *, std::vector<char> *> both[] = { { &p.k, &p.kd }, { &p.v, &p.vd } };
    for (auto [f, b] : both) {
        b->resize(ggml_row_size(type, s.d)*s.kv*p.n_cache);
        ggml_quantize_chunk(type, f->data(), b->data(), 0, s.kv*p.n_cache, s.d, nullptr);
        for (int64_t i = 0; i < s.kv*p.n_cache; ++i) { ggml_get_type_traits(type)->to_float(b->data() + i*ggml_row_size(type, s.d), f->data() + i*s.d, s.d); }
    }
    // some query heads look at single cells, the others all over the place
    for (int64_t h = 0; h < s.g*s.kv*s.chats; h += 2) {
        const float * key = p.k.data() + (rng()%p.n_cache*s.kv + h/s.g%s.kv)*s.d;
        for (int64_t i = 0; i < s.d; ++i) { p.q[h*s.d + i] += 1.5f*key[i]; }
    }
    if (lists) { for (int64_t i = 0; i < p.n_kv*s.chats; ++i) { p.kv_rows.push_back(i%p.n_kv < n_live ? (int32_t) (rng()%p.n_cache) : -1); } }
    for (int64_t i = 0; i < p.n_kv*s.chats; ++i) { p.mask.push_back(ggml_fp32_to_fp16(i%p.n_kv < n_live && (i + 5)%97 != 0 ? 0.0f : -INFINITY)); }
    for (int64_t l = 0; l < s.kv*s.chats; ++l) {
        std::vector<int32_t> b(nb);
        for (int64_t i = 0; i < nb; ++i) { b[i] = i; }
        if (!all) { std::shuffle(b.begin(), b.end(), rng); }
        const int64_t n_used = all ? nb : p.n_pick - l%3; // lists of different length
        for (int64_t i = 0; i < p.n_pick; ++i) {
            p.blocks.push_back(i < n_used ? b[i] : -1);
            p.log_weights.push_back(all || i%2 ? 0.0f : ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::log(1.0f + 0.01f*(rng()%2000)))));
        }
    }
    return p;
}

// tl: verifies llama-fork/REQ-0022, llama-fork/TEST-0020
static result plain(const problem & p) {
    result r;
    const auto s = p.s;
    const int64_t slices = s.kv*s.chats;
    r.out.assign(s.d*s.g*slices, 0.0f); r.shares.assign(p.n_pick*slices, 0.0f);
    for (int64_t l = 0; l < slices; ++l) {
        const int64_t kv = l%s.kv, chat = l/s.kv;
        for (int64_t h = 0; h < s.g; ++h) {
            const float * q = p.q.data() + (l*s.g + h)*s.d;
            std::vector<double> score(p.n_pick*W, -INFINITY), o(s.d, 0.0);
            std::vector<int64_t> at(score.size(), -1);
            double m = -INFINITY, sum = 0.0;
            for (int64_t i = 0; i < p.n_pick*W; ++i) {
                const int64_t b = p.blocks[l*p.n_pick + i/W];
                if (b < 0) { continue; }
                const int64_t cell = chat*p.n_kv + b*W + i%W, row = p.lists ? p.kv_rows[cell] : cell;
                const float mask = ggml_fp16_to_fp32(p.mask[cell]);
                if (row < 0 || mask == -INFINITY) { continue; }
                at[i] = row*s.kv + kv;
                double t = 0.0;
                for (int64_t j = 0; j < s.d; ++j) { t += (double) q[j]*p.k[at[i]*s.d + j]; }
                score[i] = t*p.scale + p.log_weights[l*p.n_pick + i/W];
                m = std::max(m, score[i]);
            }
            for (auto & x : score) { x = std::exp(x - m); sum += x; }
            for (int64_t i = 0; i < p.n_pick*W; ++i) { if (at[i] >= 0) { for (int64_t j = 0; j < s.d; ++j) { o[j] += score[i]/sum*p.v[at[i]*s.d + j]; } } }
            for (int64_t j = 0; j < s.d; ++j) { r.out[(l*s.g + h)*s.d + j] = o[j]; }
            for (int64_t b = 0; b < p.n_pick; ++b) {
                double x = 0.0;
                for (int64_t i = 0; i < W; ++i) { x += score[b*W + i]/sum; }
                r.shares[l*p.n_pick + b] = std::max(r.shares[l*p.n_pick + b], (float) x);
            }
        }
    }
    return r;
}

static result compute(ggml_backend_t backend, const problem & p, bool attention, bool with_shares) {
    const auto s = p.s;
    const int64_t slices = s.kv*s.chats, n_list = p.n_pick*W;
    ggml_init_params ip = { 1u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.d, 1, s.g, slices);
    ggml_tensor * k = ggml_new_tensor_2d(ctx, p.type, s.d, s.kv*p.n_cache), * v = ggml_new_tensor_2d(ctx, p.type, s.d, s.kv*p.n_cache);
    ggml_tensor * blocks = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, p.n_pick, s.kv, s.chats), * lw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, p.n_pick, s.kv, s.chats);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, p.n_kv, 1, 1, s.chats), * kv_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.n_kv, s.chats);
    ggml_tensor * shares = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.n_pick, slices);
    ggml_tensor * args[] = { blocks, lw, mask, kv_rows };
    auto op = [&](ggml_type type) {
        ggml_tensor * r = ggml_custom_4d(ctx, type, n_list, slices, 1, 1, args, p.lists ? 4 : 3, nullptr, 1, const_cast<char *>("ggml_internal_block_rows"));
        r->op_params[GGML_INTERNAL_OP_PARAMS + 0] = W;
        r->op_params[GGML_INTERNAL_OP_PARAMS + 1] = p.lists ? 0 : p.n_kv;
        return r;
    };
    ggml_tensor * rows = op(GGML_TYPE_I32), * lmask = op(GGML_TYPE_F16), * out = nullptr;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, rows);
    ggml_build_forward_expand(gf, lmask);
    if (attention) {
        out = ggml_flash_attn_ext_rows(ctx, q, k, v, ggml_reshape_4d(ctx, lmask, n_list, 1, 1, slices), rows, p.scale, 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        if (with_shares) { ggml_flash_attn_ext_set_shares(out, shares); }
        assert(ggml_backend_supports_op(backend, out));
        ggml_build_forward_expand(gf, out);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    ggml_backend_tensor_set(q, p.q.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, p.kd.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, p.vd.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(blocks, p.blocks.data(), 0, ggml_nbytes(blocks));
    ggml_backend_tensor_set(lw, p.log_weights.data(), 0, ggml_nbytes(lw));
    ggml_backend_tensor_set(mask, p.mask.data(), 0, ggml_nbytes(mask));
    if (p.lists) { ggml_backend_tensor_set(kv_rows, p.kv_rows.data(), 0, ggml_nbytes(kv_rows)); }
    assert(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    result r;
    r.rows.resize(ggml_nelements(rows)); ggml_backend_tensor_get(rows, r.rows.data(), 0, ggml_nbytes(rows));
    r.mask.resize(ggml_nelements(lmask)); ggml_backend_tensor_get(lmask, r.mask.data(), 0, ggml_nbytes(lmask));
    if (out) { r.out.resize(ggml_nelements(out)); ggml_backend_tensor_get(out, r.out.data(), 0, ggml_nbytes(out)); }
    if (out && with_shares) { r.shares.resize(ggml_nelements(shares)); ggml_backend_tensor_get(shares, r.shares.data(), 0, ggml_nbytes(shares)); }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    assert(a.size() == b.size() && !a.empty());
    double x = 0.0, y = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { assert(std::isfinite(a[i])); x += (a[i] - b[i])*(a[i] - b[i]); y += b[i]*b[i]; }
    return x/y;
}

static void test_kernels(ggml_backend_t card, ggml_backend_t cpu) {
    std::mt19937 rng(7);
    double worst_out[2] = {}, worst_share[2] = {}; // F16, Q8_0
    int n = 0;
    for (const shape s : { shape{ 128, 6, 2, 1 }, shape{ 128, 6, 2, 3 }, shape{ 128, 1, 4, 2 }, shape{ 128, 2, 4, 1 }, shape{ 128, 3, 2, 1 }, shape{ 128, 4, 8, 1 }, shape{ 128, 8, 1, 2 }, shape{ 128, 12, 1, 1 }, shape{ 64, 7, 2, 1 }, shape{ 64, 1, 3, 1 }, shape{ 256, 4, 1, 2 }, shape{ 256, 4, 4, 2 }, shape{ 256, 6, 4, 1 } }) {
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            for (bool lists : { true, false }) {
                for (bool all : { false, true }) {
                    const problem p = make(s, type, lists, all, rng);
                    const result  a = compute(card, p, true, true), b = compute(card, p, true, false), c = compute(cpu, p, false, false), e = plain(p);
                    assert(a.rows == c.rows && memcmp(a.mask.data(), c.mask.data(), a.mask.size()*sizeof(ggml_fp16_t)) == 0);
                    const double x = nmse(a.out, e.out);
                    double y = 0.0, z = 0.0;
                    for (size_t i = 0; i < a.shares.size(); ++i) { y = std::max(y, std::abs((double) a.shares[i] - e.shares[i])); z = std::max(z, (double) e.shares[i]); }
                    const bool same = memcmp(a.out.data(), b.out.data(), a.out.size()*sizeof(float)) == 0;
                    // the engine rounds the query to 8 bits for a Q8_0 memory, test-backend-ops allows 5e-4 for it
                    const double limit = type == GGML_TYPE_F16 ? 1e-5 : 5e-4, limit_share = type == GGML_TYPE_F16 ? 2e-3 : 2e-2;
                    if (!(x < limit && y < limit_share && same)) { printf("size %d, %d heads on %d, %d chats, %s, %s, %s: error %.1e, shares %.1e of up to %.2f, %s without the report\n", (int) s.d, (int) (s.g*s.kv), (int) s.kv, (int) s.chats, ggml_type_name(type), lists ? "lists" : "parts", all ? "all" : "some", x, y, z, same ? "same" : "NOT THE SAME"); }
                    assert(x < limit && y < limit_share && same && z > 0.05);
                    double & o = worst_out[type != GGML_TYPE_F16], & r = worst_share[type != GGML_TYPE_F16];
                    o = std::max(o, x); r = std::max(r, y);
                    n++;
                }
            }
        }
    }
    printf("kernels: %d cases, error up to %.1e (F16) and %.1e (Q8_0), shares up to %.1e and %.1e, the same bits with and without the report\n", n, worst_out[0], worst_out[1], worst_share[0], worst_share[1]);
}

// ---- whole models

static struct {
    int  n_ops = 0, n_attn = 0, n_host = 0; // block reads, flash attentions, those in the memory of the host
    std::vector<double> read;               // [slice] cells read in the last step, mean over the layers
} seen;

static bool watch(ggml_tensor * t, bool ask, void *) {
    const bool rows = strcmp(t->name, "attn_block_rows") == 0;
    if (ask) {
        seen.n_ops += strcmp(t->name, "attn_blocks") == 0;
        if (t->op == GGML_OP_FLASH_ATTN_EXT) { seen.n_attn++; seen.n_host += ggml_backend_buffer_is_host(t->buffer); }
        return rows;
    }
    if (rows) {
        std::vector<int32_t> r(ggml_nelements(t));
        ggml_backend_tensor_get(t, r.data(), 0, ggml_nbytes(t));
        seen.read.assign(t->ne[1], 0.0);
        for (size_t i = 0; i < r.size(); ++i) { seen.read[i/t->ne[0]%t->ne[1]] += (r[i] >= 0)/(double) t->ne[2]; }
    }
    return true;
}

struct session {
    llama_context * ctx;
    int n_vocab;
    llama_batch b;
    int n_kv_head;
    session(llama_model * model, float share, bool unified, ggml_type tk, ggml_type tv, bool watched) : n_vocab(llama_vocab_n_tokens(llama_model_get_vocab(model))), n_kv_head(llama_model_n_head_kv(model)) {
        auto p = llama_context_default_params();
        p.n_ctx = 4096; p.n_batch = p.n_ubatch = 512; p.n_threads = p.n_threads_batch = 4;
        p.n_seq_max = 2; p.kv_unified = unified; p.type_k = tk; p.type_v = tv;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        p.attn_blocks = share;
        if (watched) { p.cb_eval = watch; }
        ctx = llama_init_from_model(model, p);
        assert(ctx);
        b = llama_batch_init(512, 0, 1);
        b.n_tokens = 0;
        seen = {};
    }
    ~session() { llama_batch_free(b); llama_free(ctx); }
    void add(int chat, int from, int to, int text) {
        for (int j = from; j < to; ++j) {
            const int i = b.n_tokens++;
            b.token[i] = (7919*j + 104729*text + 13)%n_vocab; b.pos[i] = j; b.n_seq_id[i] = 1; b.seq_id[i][0] = chat; b.logits[i] = j == to - 1;
        }
    }
    void decode() { seen.read.clear(); assert(llama_decode(ctx, b) == 0); llama_synchronize(ctx); b.n_tokens = 0; }
    void prompt(int chat, int from, int to, int text) { for (int i = from; i < to; i += 100) { add(chat, i, std::min(to, i + 100), text); decode(); } }
    void logits(std::vector<float> & res, int n) { for (int j = 0; j < n; ++j) { const float * l = llama_get_logits_ith(ctx, j); res.insert(res.end(), l, l + n_vocab); } }
    // one token: which share of its cells was read, 0 = by the normal attention
    double step(int chat, int pos, int n_cells) {
        add(chat, pos, pos + 1, chat);
        decode();
        double x = 0.0;
        for (double r : seen.read) { x += r/n_cells/seen.read.size(); }
        return x;
    }
};

enum chats { ONE = 1, TURNS = 2, TOGETHER = 3 };
static const char * chats_name[] = { "", "one chat", "two in turns", "two together" };

static std::vector<float> run(llama_model * model, float share, bool unified, ggml_type tk, ggml_type tv, chats how, bool watched = true) {
    session s(model, share, unified, tk, tv, watched);
    const int n_chats = how == ONE ? 1 : 2, n_prompt = 700, n_gen = 20;
    for (int chat = 0; chat < n_chats; ++chat) { s.prompt(chat, 0, n_prompt, chat); }
    seen = {};
    std::vector<float> res;
    for (int i = n_prompt; i < n_prompt + n_gen; ++i) {
        for (int chat = 0; chat < n_chats; ++chat) {
            s.add(chat, i, i + 1, chat);
            if (how == TOGETHER && chat == 0) { continue; }
            s.decode();
            s.logits(res, how == TOGETHER ? 2 : 1);
        }
    }
    return res;
}

// tl: verifies llama-fork/REQ-0010, llama-fork/REQ-0021, llama-fork/REQ-0022, llama-fork/REQ-0031, llama-fork/TEST-0021, llama-fork/TEST-0032
static void test_edits(llama_model * model, bool unified) {
    const bool hybrid = llama_model_is_hybrid(model);
    session s(model, 0.25f, unified, GGML_TYPE_F16, GGML_TYPE_F16, true);
    llama_memory_t mem = llama_get_memory(s.ctx);
    // the end of the last block counts with separate caches
    const auto all  = [&](double x) { return x > 1.0 - 1e-6 && x < (unified ? 1.0 + 1e-6 : 1.4); };
    const auto part = [](double x) { return x > 0.1 && x < 0.6; };
    s.prompt(0, 0, 850, 0);
    // a recurrent state cannot be cut, so for a hybrid model it is saved here and brought back before the cut, like the checkpoints of the server
    std::vector<uint8_t> point(hybrid ? llama_state_seq_get_size_ext(s.ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) : 0);
    if (hybrid) { assert(llama_state_seq_get_data_ext(s.ctx, point.data(), point.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == point.size()); }
    s.prompt(0, 850, 900, 0); s.prompt(1, 0, 800, 1);
    assert(all(s.step(0, 900, 901)) && part(s.step(0, 901, 902)) && all(s.step(1, 800, 801)) && part(s.step(0, 902, 903)) && part(s.step(1, 801, 802)));
    // a cut, and the other chat does not notice
    if (hybrid) {
        assert(!llama_memory_seq_rm(mem, 0, 850, -1)); // refused, and nothing happened to the chat
        assert(part(s.step(0, 903, 904)));
        assert(llama_state_seq_set_data_ext(s.ctx, point.data(), point.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) > 0);
    }
    assert(llama_memory_seq_rm(mem, 0, 850, -1));
    assert(all(s.step(0, 850, 851)) && part(s.step(1, 802, 803)) && part(s.step(0, 851, 852)));
    // removing nothing is no edit
    llama_memory_seq_rm(mem, 0, 852, -1);
    assert(part(s.step(0, 852, 853)));
    // several tokens at once in between
    s.prompt(0, 853, 860, 0);
    assert(all(s.step(0, 860, 861)) && part(s.step(0, 861, 862)));
    // a shift
    if (!hybrid && llama_memory_can_shift(mem)) {
        llama_memory_seq_rm(mem, 0, 100, 200);
        llama_memory_seq_add(mem, 0, 200, -1, -100);
        assert(all(s.step(0, 762, 763)));
        // in a separate cache the new tokens fill the hole first, and until then the newest cells are not the last ones
        assert(unified ? part(s.step(0, 763, 764)) : all(s.step(0, 763, 764)));
    }
    // another text of the expected length in the same cells
    llama_memory_seq_rm(mem, 1, -1, -1);
    s.prompt(1, 0, 803, 5);
    assert(all(s.step(1, 803, 804)) && part(s.step(1, 804, 805)));
    // a saved state that comes back
    std::vector<uint8_t> state(llama_state_seq_get_size(s.ctx, 1));
    llama_state_seq_get_data(s.ctx, state.data(), state.size(), 1);
    assert(part(s.step(1, 805, 806)));
    assert(llama_state_seq_set_data(s.ctx, state.data(), state.size(), 1) > 0);
    assert(all(s.step(1, 805, 806)) && part(s.step(1, 806, 807)));
    // everything gone
    llama_memory_clear(mem, true);
    s.prompt(0, 0, 804, 0);
    assert(all(s.step(0, 804, 805)) && part(s.step(0, 805, 806)));
    // a short chat is read in full
    llama_memory_clear(mem, true);
    s.prompt(0, 0, 100, 0);
    assert(all(s.step(0, 100, 101)) && all(s.step(0, 101, 102)));
    assert(seen.n_host == 0);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    llama_backend_init();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_dev_get(i))), "CUDA") == 0) { dev = ggml_backend_dev_get(i); break; }
    }
    if (!dev) { printf("SKIPPED: no CUDA device\n"); return 0; }
    printf("%s\n", ggml_backend_dev_description(dev));
    static int n_warned = 0;
    llama_log_set([](ggml_log_level level, const char * s, void *) {
        if (level == GGML_LOG_LEVEL_WARN && strstr(s, "attention blocks are not used")) { n_warned++; fputs(s, stdout); }
        if (level == GGML_LOG_LEVEL_ERROR) { fputs(s, stderr); }
    }, nullptr);
    {
        ggml_backend_t card = ggml_backend_dev_init(dev, nullptr), cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        test_kernels(card, cpu);
        ggml_backend_free(card);
        ggml_backend_free(cpu);
    }
    for (int i = 1; i < argc; ++i) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 999;
        llama_model * model = llama_model_load_from_file(argv[i], mp);
        assert(model);
        const int  n_layer = llama_model_n_layer(model);
        const bool window  = llama_model_n_swa(model) > 0, hybrid = llama_model_is_hybrid(model);
        printf("%s: %d heads on %d%s\n", argv[i], llama_model_n_head(model), llama_model_n_head_kv(model), window ? ", sliding window" : hybrid ? ", hybrid" : "");
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            for (bool unified : { false, true }) {
                for (chats how : { ONE, TURNS, TOGETHER }) {
                    n_warned = 0;
                    const auto ref = run(model, -1.0f, unified, type, type, how);
                    assert(seen.n_ops == 0 && seen.n_host == 0 && n_warned == 0);
                    // the layers that look back, all but the recurrent ones of a hybrid model
                    const int n_attn = seen.n_attn, n_all = 20*n_layer*(how == TURNS ? 2 : 1);
                    assert(hybrid ? n_attn > 0 && n_attn < n_all : n_attn == n_all);
                    const auto a = run(model, 1.0f, unified, type, type, how);
                    const int n_ops = seen.n_ops, n_host = seen.n_host;
                    const auto b = run(model, 0.5f, unified, type, type, how), c = run(model, 0.5f, unified, type, type, how, false), d = run(model, 0.5f, unified, type, type, how, false);
                    printf("  %-4s %s cache, %-12s: used %4d times, difference %.1e, with half read %.1e\n", ggml_type_name(type), unified ? "unified " : "separate", chats_name[how], n_ops, nmse(a, ref), nmse(b, ref));
                    // tl: verifies llama-fork/REQ-0003, llama-fork/REQ-0022, llama-fork/TEST-0022
                    // tl: verifies llama-fork/REQ-0020, each of the four contexts says once that it does not use them
                    if (window) { assert(n_ops == 0 && n_host == 0 && n_warned == 4 && a == ref && b == ref); continue; }
                    // tl: verifies llama-fork/REQ-0021, llama-fork/REQ-0022, llama-fork/REQ-0031, llama-fork/TEST-0021, llama-fork/TEST-0032
                    assert(n_ops == n_attn && n_host == 0 && n_warned == 0);
                    assert(nmse(a, ref) < 1e-6);
                    assert(nmse(b, ref) > 1e-9 && nmse(b, ref) < 0.1); // a memory that got lost would read everything and differ in nothing
                    assert(c == d);                                     // the same choice and the same bits in every run
                }
            }
        }
        if (!window) {
            test_edits(model, true);
            test_edits(model, false);
            printf("  cuts, shifts, other texts, restored states: read in full once, then in part\n");
            // keys and values of different types: the normal attention answers on the card, and the log says so once
            n_warned = 0;
            const auto ref = run(model, -1.0f, true, GGML_TYPE_F16, GGML_TYPE_Q8_0, ONE);
            const auto a   = run(model,  0.5f, true, GGML_TYPE_F16, GGML_TYPE_Q8_0, ONE);
            assert(seen.n_ops == 0 && seen.n_attn > 0 && seen.n_host == 0 && n_warned == 1 && a == ref);
        }
        llama_model_free(model);
        // the last layer and the output on the card, the others with the processor
        // tl: verifies llama-fork/REQ-0024, llama-fork/TEST-0025
        if (!window && n_layer > 1) {
            mp.n_gpu_layers = 2;
            model = llama_model_load_from_file(argv[i], mp);
            assert(model);
            for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
                n_warned = 0;
                const auto ref = run(model, -1.0f, true, type, type, ONE);
                const int n_attn = seen.n_attn, n_host = seen.n_host;
                assert(hybrid ? n_attn > 0 : n_attn == 20*n_layer && n_host == 20*(n_layer - 1));
                const auto a = run(model, 1.0f, true, type, type, ONE);
                assert(seen.n_ops == n_attn && seen.n_host == 0 && n_warned == 0); // every layer through the blocks, none by the normal attention
                const auto b = run(model, 0.5f, true, type, type, ONE), c = run(model, 0.5f, true, type, type, ONE, false), d = run(model, 0.5f, true, type, type, ONE, false);
                printf("  %-4s one of %d layers on the card: difference %.1e, with half read %.1e\n", ggml_type_name(type), n_layer, nmse(a, ref), nmse(b, ref));
                assert(nmse(a, ref) < 1e-6);
                assert(nmse(b, ref) > 1e-9 && nmse(b, ref) < 0.1);
                assert(c == d);
            }
            llama_model_free(model);
        }
    }
    llama_backend_free();
    printf("OK\n");
}
