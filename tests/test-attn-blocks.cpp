// the implementation is included to reach its static functions
#include "../src/llama-attn-blocks.cpp"

#include "ggml-cpu.h"
#include "llama.h"

#include <random>

#undef NDEBUG
#include <cassert>

static const int64_t N_MAX = 2048;
static int64_t D = 64, H = 12, KV = 2, G = H/KV; // head size, query heads, key heads, query heads per key head

struct cache {
    ggml_type type;
    std::vector<char>  k, v;        // [cell][kv head][D]
    std::vector<float> fk, fv;
    size_t row;
    explicit cache(ggml_type t, uint32_t seed) : type(t), fk(N_MAX*KV*D), fv(N_MAX*KV*D), row(ggml_row_size(t, D)) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> n;
        for (auto & x : fk) { x = n(rng); }
        for (auto & x : fv) { x = n(rng) + 1.0f; }
        const std::pair<std::vector<float> *, std::vector<char> *> both[] = { { &fk, &k }, { &fv, &v } };
        for (auto [f, b] : both) {
            b->resize(row*KV*N_MAX);
            ggml_quantize_chunk(t, f->data(), b->data(), 0, N_MAX*KV, D, nullptr);
            for (int64_t i = 0; i < N_MAX*KV; ++i) { ggml_get_type_traits(t)->to_float(b->data() + i*row, f->data() + i*D, D); }
        }
    }
};

static const float SCALE = 0.5f;

// n visible cells of a cache with n_cells cells
static std::vector<float> run(const llama_attn_blocks & a, cache & c, std::vector<float> & q, int64_t n, int64_t n_cells, int n_threads, const std::vector<int64_t> & hidden = {}, std::vector<int32_t> rows = {}) {
    std::vector<ggml_fp16_t> m(n_cells, ggml_fp32_to_fp16(0.0f));
    for (int64_t i = n; i < n_cells; ++i) { m[i] = ggml_fp32_to_fp16(-INFINITY); }
    for (int64_t i : hidden) { m[i] = ggml_fp32_to_fp16(-INFINITY); }
    ggml_init_params ip = { 16u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, 1);
    ggml_tensor * tk = ggml_new_tensor_3d(ctx, c.type, D, KV, n_cells), * tv = ggml_new_tensor_3d(ctx, c.type, D, KV, n_cells);
    ggml_tensor * tm = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_cells, 1);
    auto perm = [&](ggml_tensor * t, void * data) { t->data = data; ggml_tensor * p = ggml_permute(ctx, t, 0, 2, 1, 3); p->data = data; return p; };
    tm->data = m.data();
    ggml_tensor * tr = rows.empty() ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_cells, 1);
    if (tr) { rows.resize(n_cells, -1); tr->data = rows.data(); }
    ggml_tensor * out = a.build(ctx, perm(tq, q.data()), perm(tk, c.k.data()), perm(tv, c.v.data()), tm, tr, SCALE, 0);
    assert(out);
    std::vector<float> parts(ggml_nelements(out->src[0])), res(H*D);
    out->src[0]->data = parts.data();
    out->data = res.data();
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_cplan pl = ggml_graph_plan(gf, n_threads, nullptr);
    std::vector<uint8_t> work(pl.work_size + 64);
    pl.work_data = work.data();
    assert(ggml_graph_compute(gf, &pl) == GGML_STATUS_SUCCESS);
    ggml_free(ctx);
    return res;
}

static std::vector<double> exact(const cache & c, const std::vector<float> & q, int64_t n, const std::vector<int64_t> & hidden = {}) {
    std::vector<double> o(H*D, 0.0);
    for (int64_t h = 0; h < H; ++h) {
        std::vector<double> w(n);
        double sum = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (int64_t j = 0; j < D; ++j) { s += (double) q[h*D + j]*c.fk[(i*KV + h/G)*D + j]; }
            w[i] = std::find(hidden.begin(), hidden.end(), i) == hidden.end() ? std::exp(s*SCALE) : 0.0;
            sum += w[i];
        }
        for (int64_t i = 0; i < n; ++i) { for (int64_t j = 0; j < D; ++j) { o[h*D + j] += w[i]/sum*c.fv[(i*KV + h/G)*D + j]; } }
    }
    return o;
}

template<class T> static double err(const std::vector<T> & a, const std::vector<double> & b) {
    double x = 0.0, y = 0.0;
    for (size_t i = 0; i < b.size(); ++i) { x += (a[i] - b[i])*(a[i] - b[i]); y += b[i]*b[i]; }
    return std::sqrt(x/y);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::mt19937 rng(1);
    std::normal_distribution<float> gauss;

    // tl: verifies llama-fork/REQ-0001, llama-fork/TEST-0001
    {
        const auto p = llama_context_default_params();
        assert(p.attn_blocks < 0.0f && p.attn_cut < 0.0f && !p.attn_cut_sample && p.ffn_coarse < 0.0f && p.n_output_elim == 0);
    }

    // what is not covered is left to the normal attention: several tokens at once, other formats, different formats, off
    // tl: verifies llama-fork/REQ-0003, llama-fork/TEST-0004
    {
        ggml_init_params ip = { 1u << 20, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        auto built = [&](float share, int64_t n_tokens, ggml_type tk, ggml_type tv, ggml_type tr = GGML_TYPE_I32, int64_t n_lists = 1) {
            llama_attn_blocks a;
            a.share = share;
            ggml_tensor * q = ggml_permute(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, n_tokens), 0, 2, 1, 3);
            ggml_tensor * k = ggml_permute(ctx, ggml_new_tensor_3d(ctx, tk, D, KV, 256), 0, 2, 1, 3);
            ggml_tensor * v = ggml_permute(ctx, ggml_new_tensor_3d(ctx, tv, D, KV, 256), 0, 2, 1, 3);
            return a.build(ctx, q, k, v, nullptr, ggml_new_tensor_2d(ctx, tr, 256, n_lists), SCALE, 0) != nullptr;
        };
        assert( built( 0.25f, 1, GGML_TYPE_F16,  GGML_TYPE_F16));
        assert(!built(-1.00f, 1, GGML_TYPE_F16,  GGML_TYPE_F16));
        assert(!built( 0.25f, 2, GGML_TYPE_F16,  GGML_TYPE_F16));
        assert(!built( 0.25f, 1, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
        assert(!built( 0.25f, 1, GGML_TYPE_F16,  GGML_TYPE_Q8_0));
        assert(!built( 0.25f, 1, GGML_TYPE_F16,  GGML_TYPE_F16, GGML_TYPE_I32, 2));
        ggml_free(ctx);
    }

    // draws follow the probabilities, and weighted sums have the right mean
    // tl: verifies llama-fork/REQ-0009, llama-fork/TEST-0007
    {
        std::vector<float> u(100), x(100);
        for (auto & a : u) { a = std::pow(rng()/4294967296.0f, 4.0f) + 0.02f; }
        for (auto & a : x) { a = rng()/4294967296.0f; }
        double mean = 0.0, all = 0.0, n = 0.0;
        for (float a : x) { all += a; }
        std::vector<llama_attn_blocks::pick> p;
        const int reps = 20000;
        for (int r = 0; r < reps; ++r) {
            llama_attn_blocks::draw(u, 20.0, r, p);
            assert(p[0].block == 0 && p.size() >= 20 && p.size() <= 22);
            n += p.size() - 1;
            for (size_t i = 0; i < p.size(); ++i) { mean += p[i].weight*x[p[i].block]/reps; assert(i == 0 || p[i].block > p[i - 1].block); }
        }
        printf("draw: %.2f blocks, mean %.3f of %.3f\n", n/reps, mean, all);
        assert(std::fabs(mean/all - 1.0) < 0.01 && std::fabs(n/reps - 20.0) < 0.1);
    }

    // a rare word of the newest tokens leads back to its block, which is read whatever it held, with the one after it
    // tl: verifies llama-fork/REQ-0030, llama-fork/TEST-0031
    {
        const int64_t n = 20000, old = llama_attn_blocks::n_old(n);
        std::vector<llama_token> text(n);
        for (int64_t i = 0; i < n; ++i) { text[i] = (i*7919 + i/97)%100; }
        text[5000] = text[n - 100] = 5000;
        text[9000] = text[n - 200] = 5001; // not among the newest 128
        llama_attn_words::chat chat;
        for (llama_token t : text) { chat.add(t); }
        llama_attn_blocks a;
        a.share = 0.25f;
        assert(a.most_words(n) == 0);
        a.n_words = 32;
        assert(a.most_words(n) == 19 && a.most_words(1000) == 0 && a.most_words(1 << 20) == 32);
        std::vector<int32_t> found;
        chat.find(llama_attn_blocks::N_NEW, 1, old, 4, found);
        assert(found.size() == 4 && std::is_sorted(found.begin(), found.end()) && std::count(found.begin(), found.end(), 5000/W) == 1 && std::count(found.begin(), found.end(), 9000/W) == 0);
        const std::vector<int32_t> led = { (int32_t) (5000/W), (int32_t) (5000/W + 1) };
        std::vector<float> held(old, 0.0f);
        std::vector<llama_attn_blocks::pick> p;
        int by_chance = 0;
        for (int s = 0; s < 200; ++s) {
            for (const auto * l : { &led, (const std::vector<int32_t> *) nullptr }) {
                a.choose(held.data(), old, n, 7919u*s + 1, p, l);
                int hit = 0;
                for (const auto & x : p) { hit += x.weight == 1.0f && (x.block == led[0] || x.block == led[1]); }
                assert(p.size() <= 0.25*n/W + 3);
                if (l) { assert(hit == 2); } else { by_chance += hit; }
            }
        }
        assert(by_chance == 0); // drawn ones count more than once
    }

    // the usual sharing, no sharing, and one key head for more query heads than are computed together
    const int64_t layouts[][3] = { { 64, 12, 2 }, { 32, 4, 4 }, { 128, 12, 1 } };
    for (const auto & layout : layouts) for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        D = layout[0]; H = layout[1]; KV = layout[2]; G = H/KV;
        cache c(type, 2), other(type, 3);
        std::vector<float> q(H*D);

        // everything read: exact for any length and number of threads, with hidden cells and unused cells at the end
        // tl: verifies llama-fork/REQ-0002, llama-fork/TEST-0003
        llama_attn_blocks full;
        full.share = 1.0f;
        for (int64_t n : { 1, 31, 32, 33, 700, 1999 }) {
            for (auto & x : q) { x = gauss(rng); }
            for (int t : { 1, 3, 4, 7 }) {
                assert(err(run(full, c, q, n, 2048, t), exact(c, q, n)) < 1e-4);
                if (n > 40) { assert(err(run(full, c, q, n, 2048, t, { 0, 5, 40 }), exact(c, q, n, { 0, 5, 40 })) < 1e-4); }
            }
        }

        // the same through a list of rows: this conversation shares the cache with another one, whose cells lie in between
        // tl: verifies llama-fork/REQ-0006, llama-fork/TEST-0005
        {
            const int64_t n = 700;
            std::vector<int32_t> rows(n);
            std::vector<int64_t> others;
            for (int64_t i = 0; i < n; ++i) { rows[i] = i + i/50*30; }
            for (int64_t i = 0, r = 0; i <= rows[n - 1]; ++i) { if (rows[r] == i) { r++; } else { others.push_back(i); } }
            for (int t : { 1, 4 }) { assert(err(run(full, c, q, n, 1024, t, {}, rows), exact(c, q, rows[n - 1] + 1, others)) < 1e-4); }
        }

        // each head follows a cell that moves on by one per token; a quarter of the cells is enough to stay close,
        // whatever the number of threads, and the first token is exact
        // tl: verifies llama-fork/REQ-0007, llama-fork/REQ-0008, llama-fork/REQ-0011, llama-fork/TEST-0006
        auto follow = [&](cache & c, int64_t t, bool jump) {
            for (int64_t h = 0; h < H; ++h) {
                const int64_t at = jump ? 40 + rng()%1400 : 100 + 110*h + t;
                for (int64_t j = 0; j < D; ++j) { q[h*D + j] = 0.6f*64/D*c.fk[(at*KV + h/G)*D + j]; }
            }
        };
        llama_attn_blocks some[2];
        some[0].share = some[1].share = 0.25f;
        double e_walk = 0.0, e_jump = 0.0;
        for (int64_t t = 0; t < 60; ++t) {
            follow(c, t, false);
            std::vector<int32_t> all(1600 + t);
            for (size_t i = 0; i < all.size(); ++i) { all[i] = i; }
            const auto a = run(some[0], c, q, 1600 + t, 2048, 4), b = run(some[1], c, q, 1600 + t, 2048, 1, {}, all);
            assert(a == b);
            const double e = err(a, exact(c, q, 1600 + t));
            if (t == 0) { assert(e < 1e-4); }
            if (std::getenv("VERBOSE")) { printf("%d %.3f\n", (int) t, e); }
            e_walk += e/60;
        }
        for (int64_t t = 60; t < 90; ++t) {
            follow(c, t, true);
            e_jump += err(run(some[0], c, q, 1600 + t, 2048, 4), exact(c, q, 1600 + t))/30;
        }

        // another conversation in the same cache, even one that looks one cell longer, is read in full
        // tl: verifies llama-fork/REQ-0010, llama-fork/TEST-0008
        follow(other, 0, true);
        assert(err(run(some[0], other, q, 1690, 2048, 4), exact(other, q, 1690)) < 1e-4);
        // even if it has the same first and the same newest key, as the first layer gives for equal tokens in equal places
        {
            cache twin = other;
            for (int64_t i : { 0, 1689 }) { std::copy_n(c.k.begin() + i*KV*c.row, KV*c.row, twin.k.begin() + i*KV*c.row); std::copy_n(c.fk.begin() + i*KV*D, KV*D, twin.fk.begin() + i*KV*D); }
            run(some[1], c, q, 1689, 2048, 4);
            run(some[1], c, q, 1690, 2048, 4);
            follow(twin, 0, true);
            assert(err(run(some[1], twin, q, 1691, 2048, 4), exact(twin, q, 1691)) < 1e-4);
        }
        // and so is the same conversation after it was cut back
        run(some[0], other, q, 1691, 2048, 4);
        follow(other, 0, true);
        assert(err(run(some[0], other, q, 1500, 2048, 4), exact(other, q, 1500)) < 1e-4);

        printf("%d values, %d heads on %d, %s: error with a quarter read %.4f when attention moves slowly, %.4f when it jumps\n", (int) D, (int) H, (int) KV, ggml_type_name(type), e_walk, e_jump);
        assert(e_walk < 0.05 && e_jump > 2*e_walk);

        // several chats take turns: each keeps its own memory, so only its first token is read in full, and it follows its own targets
        // tl: verifies llama-fork/REQ-0021, llama-fork/TEST-0019
        {
            llama_attn_blocks a;
            a.share = 0.25f;
            const auto full0 = stats.n_full.load();
            double e = 0.0;
            for (int64_t t = 0; t < 30; ++t) {
                follow(c, t, false);
                e += err(run(a, c, q, 1600 + t, 2048, 4), exact(c, q, 1600 + t))/90;
                follow(other, 7 + t, false);
                e += err(run(a, other, q, 1400 + t, 2048, 4), exact(other, q, 1400 + t))/90;
                // a third one with the same text as the first and the same length: found or not, the result has to be right
                follow(c, t, false);
                e += err(run(a, c, q, 1600 + t, 2048, 4), exact(c, q, 1600 + t))/90;
            }
            const int n_full = stats.n_full - full0;
            printf("  three chats in turns: %d of 90 tokens read in full, mean error %.4f\n", n_full, e);
            assert(n_full == 3 && e < 0.05);
            // more chats than are remembered: no mix-up, only more reading
            double many = 0.0;
            for (int64_t t = 0; t < 3; ++t) {
                for (int64_t i = 0; i < 20; ++i) {
                    follow(c, i, false);
                    many += err(run(a, c, q, 900 + 40*i + t, 2048, 4), exact(c, q, 900 + 40*i + t))/60;
                }
            }
            assert(many < 0.05);
        }

        // nothing visible gives zeros
        const auto z = run(full, c, q, 0, 64, 2);
        assert(std::all_of(z.begin(), z.end(), [](float x) { return x == 0.0f; }));
    }
    printf("OK\n");
}
