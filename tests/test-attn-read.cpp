// Reading long prompts with a fixed amount of the past, --read-far. Usage: test-attn-read [model.gguf...]

#include "../src/llama-attn-read.h"

#include "llama.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// tl: verifies llama-fork/REQ-0023, llama-fork/TEST-0024
static void test_lists() {
    llama_attn_read r;
    const int64_t F = llama_attn_read::FIRST, N = llama_attn_read::NEWEST, W = llama_attn_read::W, B = 256;
    assert(r.n_list(1 << 20, B, 0) == 0); // off
    r.far = 1024;
    r.limit = 0.0f; // with a limit the far past counts less than once
    assert(r.n_list(1 << 20, B, 1) == 0 && r.n_list(1 << 20, 1, 0) == 0 && r.n_list(4000, B, 0) == 0); // output wanted, one token, too short
    const int64_t n = r.n_list(1 << 20, B, 0);
    assert(n > 0 && n == r.n_list(10000, B, 0) && n%256 == 0); // the same for every length
    std::vector<int32_t> c;
    std::vector<float> lw;
    for (int64_t n_cells : { 6001, 10000, 40000 }) {
        std::vector<double> sum(n_cells, 0.0), near(n_cells, 0.0);
        const int R = 4000;
        for (int s = 0; s < R; ++s) {
            r.choose(n_cells, B, s*7919u + 1, c, lw);
            assert(c.size() == lw.size() && (int64_t) c.size() <= n);
            for (size_t i = 1; i < c.size(); ++i) { assert(c[i] > c[i - 1]); } // in order, nothing twice
            assert(c.front() == 0 && c.back() == n_cells - 1 && c[F - 1] == F - 1);
            for (int64_t i = 0; i < N + B; ++i) { assert(c[c.size() - 1 - i] == n_cells - 1 - i && lw[c.size() - 1 - i] == 0.0f); }
            for (size_t i = 0; i < c.size(); ++i) { sum[c[i]] += std::exp(lw[i])/R; near[c[i]] += 1.0/R; assert(lw[i] >= 0.0f); }
        }
        // on average every cell counts once: within 5 standard errors of what R draws with its chance can show
        double lo = 1e9, hi = 0.0;
        for (int64_t i = 0; i < n_cells; ++i) {
            lo = std::min(lo, sum[i]); hi = std::max(hi, sum[i]);
            assert(near[i] > 0.0 && std::abs(sum[i] - 1.0) <= 5.0*std::sqrt((1.0 - near[i])/(near[i]*R)) + 1e-6);
        }
        printf("%d cells: a cell counts %.2f to %.2f on average, chance of a block just before the newest %.2f, in the middle %.3f\n", (int) n_cells, lo, hi, near[n_cells - B - N - 2*W], near[F + (n_cells - F)/3]);
        assert(near[n_cells - B - N - 2*W] >= near[F + (n_cells - F)/3] - 0.02); // thinner further back
    }
    // tl: verifies llama-fork/REQ-0025, llama-fork/TEST-0026
    llama_attn_read lim;
    lim.far = 1024;
    assert(lim.limit == 16.0f && lim.words == 0.5f); // unless asked otherwise
    std::vector<int32_t> cl;
    std::vector<float> ll;
    int n_limited = 0;
    for (int s = 0; s < 200; ++s) {
        r.choose(120000, B, s*7919u + 1, c, lw);
        lim.choose(120000, B, s*7919u + 1, cl, ll);
        assert(cl == c && ll.size() == lw.size());
        for (size_t i = 0; i < ll.size(); ++i) { const bool over = lw[i] > std::log(16.0f); n_limited += over; assert(ll[i] == (over ? std::log(16.0f) : lw[i])); }
    }
    assert(n_limited > 0);
    printf("120000 cells: a limit of 16 holds back %.0f of 1024 far cells\n", n_limited/200.0);
    // tl: verifies llama-fork/REQ-0027, llama-fork/TEST-0028
    std::vector<llama_token> text(40000);
    for (size_t i = 0; i < text.size(); ++i) { text[i] = (i*7919 + i/97)%100; }
    text[3000] = text[39900] = 5000; // two rare words that come up again in the last batch
    text[20000] = text[39990] = 5001;
    llama_attn_words::chat chat;
    for (llama_token t : text) { chat.add(t); }
    std::vector<int32_t> found;
    const auto find = [&]() {
        chat.find(B, F/W, (40000 - B - N)/W, 8, found);
        for (auto & b : found) { b -= F/W; }
    };
    find();
    const int32_t b1 = (3000 - F)/W, b2 = (20000 - F)/W;
    assert(found.size() == 8 && std::is_sorted(found.begin(), found.end()) && std::count(found.begin(), found.end(), b1) == 1 && std::count(found.begin(), found.end(), b2) == 1);
    for (int s = 0; s < 200; ++s) {
        r.choose(40000, B, s*7919u + 1, c, lw, found);
        assert((int64_t) c.size() <= n && c.size() == (size_t) (F + r.far + 40000 - (F + (40000 - B - N - F)/W*W)));
        for (size_t i = 1; i < c.size(); ++i) { assert(c[i] > c[i - 1]); }
        for (int32_t b : found) { const auto it = std::find(c.begin(), c.end(), (int32_t) (F + b*W)); assert(it != c.end() && lw[it - c.begin()] == 0.0f && it[W - 1] == F + b*W + W - 1); }
    }
    chat = {};
    std::fill(text.end() - B, text.end(), 9999); // words that never came up
    for (llama_token t : text) { chat.add(t); }
    find();
    assert(found.empty());
    r.far = 0;
    r.choose(10000, B, 1, c, lw);
    assert((int64_t) c.size() < F + N + B + W);
}

static int n_warned = 0; // that long prompts are read normally

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

struct reader {
    llama_context * ctx;
    int n_vocab, n_seen = 0, n_least = 0; // longest and shortest list of the last batch
    static bool watch(ggml_tensor * t, bool ask, void * self) {
        if (ask && t->op == GGML_OP_FLASH_ATTN_EXT) { auto * r = (reader *) self; const int n = t->src[3]->ne[0]; r->n_seen = std::max(r->n_seen, n); r->n_least = std::min(r->n_least, n); }
        return !ask;
    }
    reader(llama_model * m, int far, ggml_type type, bool unified = true, int n_chats = 1, float blocks = -1.0f) : n_vocab(llama_vocab_n_tokens(llama_model_get_vocab(m))) {
        auto p = llama_context_default_params();
        p.n_ctx = 12288*n_chats; p.n_batch = p.n_ubatch = 256; p.n_threads = p.n_threads_batch = 4; p.kv_unified = unified; p.n_seq_max = n_chats; p.type_k = p.type_v = type;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.read_far = far; p.attn_blocks = blocks; p.cb_eval = watch; p.cb_eval_user_data = this;
        ctx = llama_init_from_model(m, p);
        assert(ctx);
    }
    ~reader() { llama_free(ctx); }
    llama_token token(int j) const { return (7919*j + 13)%n_vocab; }
    // the tokens from..to, those from changed on are others; output: of the last one
    std::vector<float> read(int from, int to, bool output, int changed = 1 << 30) {
        llama_batch b = llama_batch_init(256, 0, 1);
        n_seen = 0;
        for (int a = from; a < to; a += 256) {
            b.n_tokens = std::min(256, to - a);
            for (int i = 0; i < b.n_tokens; ++i) { const int j = a + i; b.token[i] = token(j + (j >= changed ? 77 : 0)); b.pos[i] = j; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = output && j == to - 1; }
            n_least = 1 << 30;
            assert(llama_decode(ctx, b) == 0);
        }
        llama_synchronize(ctx);
        llama_batch_free(b);
        if (!output) { return {}; }
        const float * l = llama_get_logits_ith(ctx, -1);
        return std::vector<float>(l, l + n_vocab);
    }
    std::vector<uint8_t> state() { std::vector<uint8_t> s(llama_state_seq_get_size(ctx, 0)); llama_state_seq_get_data(ctx, s.data(), s.size(), 0); return s; }
};

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double x = 0.0, y = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { assert(std::isfinite(a[i])); x += (a[i] - b[i])*(a[i] - b[i]); y += b[i]*b[i]; }
    return x/y;
}

// tl: verifies llama-fork/REQ-0023, llama-fork/REQ-0001, llama-fork/REQ-0003, llama-fork/TEST-0024
static void test_model(llama_model * m, ggml_type type) {
    const int N = 9984; // whole batches
    reader all(m, -1, type), far(m, 1024, type), again(m, 1024, type);
    all.read(0, N, false);
    assert(all.n_seen >= N);
    far.read(0, 4096, false);
    const int early = far.n_seen;
    far.read(4096, N, false);
    printf("  %-4s longest list %d cells after %d tokens, %d with everything; ", ggml_type_name(type), far.n_seen, N, all.n_seen);
    assert(early <= 5632 && far.n_seen <= 5632 && all.n_seen >= 9984);
    again.read(0, N, false);
    assert(far.state() == again.state());          // the same in every run
    assert(far.state() != all.state());            // and not the normal attention
    // a token never sees a later one: with other tokens at the end of the last batch everything before them stays the same
    reader other(m, 1024, type);
    other.read(0, N, false, N - 100);
    for (reader * r : { &again, &other }) { llama_memory_seq_rm(llama_get_memory(r->ctx), 0, N - 100, -1); }
    assert(again.state() == other.state());
    // the end of the prompt looks at everything
    const auto a = all.read(N, N + 200, true), b = far.read(N, N + 200, true);
    assert(far.n_seen >= N + 200);
    printf("difference at the end %.1e\n", nmse(b, a));
    // tl: verifies llama-fork/REQ-0027, llama-fork/TEST-0028
    set_env("LLAMA_ATTN_READ_WORDS", "0");
    reader drawn(m, 1024, type);
    set_env("LLAMA_ATTN_READ_WORDS", "");
    reader same(m, 1024, type), cut(m, 1024, type);
    drawn.read(0, N, false);
    same.read(0, N, false);
    assert(drawn.n_seen <= 5632 && same.n_seen <= 5632 && drawn.state() != same.state());
    // the words are those of the chat as it is now, also after its end was replaced
    cut.read(0, N, false, 7168);
    llama_memory_seq_rm(llama_get_memory(cut.ctx), 0, 7168, -1);
    cut.read(7168, N, false);
    assert(cut.state() == same.state());
    // tl: verifies llama-fork/REQ-0029, llama-fork/TEST-0030
    {
        reader half(m, 1024, type), on(m, 1024, type), blind(m, 1024, type);
        half.read(0, 7168, false);
        const auto state = half.state();
        std::vector<llama_token> tokens(7168);
        for (int j = 0; j < 7168; ++j) { tokens[j] = half.token(j); }
        for (reader * r : { &on, &blind }) { assert(llama_state_seq_set_data(r->ctx, state.data(), state.size(), 0) > 0); }
        assert(llama_state_seq_set_tokens(on.ctx, 0, tokens.data(), tokens.size()) && !llama_state_seq_set_tokens(on.ctx, 1, tokens.data(), tokens.size()));
        on.read(7168, N, false);
        blind.read(7168, N, false);
        assert(on.n_seen <= 5632 && on.state() == same.state() && blind.state() != same.state());
    }
    // both options in one context: the replies are those of a context that got what was read and only answers
    // tl: verifies llama-fork/REQ-0030, llama-fork/TEST-0031
    {
        set_env("LLAMA_ATTN_BLOCKS_WORDS", "32");
        reader both(m, 1024, type, true, 1, 0.25f), answers(m, -1, type, true, 1, 0.25f);
        set_env("LLAMA_ATTN_BLOCKS_WORDS", "0");
        reader chance(m, 1024, type, true, 1, 0.25f);
        both.read(0, N, false);
        chance.read(0, N, false);
        const auto state = both.state();
        assert(both.n_seen <= 5632 && state == same.state() && chance.state() == state);
        std::vector<llama_token> tokens(N);
        for (int j = 0; j < N; ++j) { tokens[j] = both.token(j); }
        assert(llama_state_seq_set_data(answers.ctx, state.data(), state.size(), 0) > 0 && llama_state_seq_set_tokens(answers.ctx, 0, tokens.data(), N));
        int n_other = 0;
        for (int j = N; j < N + 20; ++j) {
            const auto x = both.read(j, j + 1, true);
            assert(x == answers.read(j, j + 1, true));
            n_other += x != chance.read(j, j + 1, true);
        }
        assert(n_other > 10); // the words choose other blocks
    }
    // tl: verifies llama-fork/REQ-0026, llama-fork/TEST-0027
    for (const char * layers : { "0-999", "0-0" }) {
        set_env("LLAMA_ATTN_READ_FULL", layers);
        reader some(m, 1024, type), full(m, -1, type);
        set_env("LLAMA_ATTN_READ_FULL", "");
        some.read(0, N, false);
        if (strcmp(layers, "0-999") == 0) {
            full.read(0, N, false);
            assert(some.n_least >= N && some.state() == full.state());
        } else {
            assert(some.n_seen >= N && some.n_least <= 5632); // one layer sees everything, the others their lists
        }
    }
    assert(nmse(b, a) > 0.0 && nmse(b, a) < 0.2);
    // tl: verifies llama-fork/REQ-0028, llama-fork/REQ-0020, llama-fork/TEST-0029
    assert(n_warned == 0);
    if (type != GGML_TYPE_F16) { return; } // the same for every type
    {
        reader one(m, 1024, type, false);
        assert(n_warned == 0);
        one.read(0, N, false);
        assert(one.n_seen <= 5632 && one.state() == same.state());
    }
    {
        reader two(m, 1024, type, false, 2), none(m, -1, type, false, 2);
        assert(n_warned == 1);
        two.read(0, N, false);
        none.read(0, N, false);
        assert(two.n_seen >= N && two.state() == none.state());
    }
    n_warned = 0;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    test_lists();
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * s, void *) {
        n_warned += level == GGML_LOG_LEVEL_WARN && strstr(s, "--read-far does not cover") != nullptr;
        if (level == GGML_LOG_LEVEL_ERROR) { fputs(s, stderr); }
    }, nullptr);
    const bool card = llama_supports_gpu_offload();
    for (int i = 1; i < argc; ++i) {
        // tl: verifies llama-fork/REQ-0024, llama-fork/TEST-0025
        for (int ngl : card ? std::vector<int>{ 0, 2, 999 } : std::vector<int>{ 0 }) { // 2: the last layer and the output on the card
            auto mp = llama_model_default_params();
            mp.n_gpu_layers = ngl;
            llama_model * m = llama_model_load_from_file(argv[i], mp);
            assert(m && llama_model_n_layer(m) > 1);
            printf("%s%s\n", argv[i], ngl == 2 ? ", one layer on the card" : ngl ? ", on the card" : "");
            for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) { test_model(m, type); }
            llama_model_free(m);
        }
    }
    llama_backend_free();
    printf("OK\n");
}
