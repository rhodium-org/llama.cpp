// The attention options through whole (tiny, random) models: are they really used, also with the unified cache of llama-server,
// and do the exact ones give the logits of the normal attention? Usage: test-attn-options model.gguf...

#include "llama.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int n_ops = 0;

static bool count_ops(ggml_tensor * t, bool ask, void * name) {
    if (ask) { n_ops += strcmp(t->name, (const char *) name) == 0; }
    return !ask;
}

struct config {
    const char * name;
    float blocks, cut;
    bool  sample, exact;
    const char * words = "0";
};

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

enum chats { ONE = 1, TURNS = 2, TOGETHER = 3 };
static const char * chats_name[] = { "", "one chat", "two in turns", "two together" };

// logits of n_gen tokens per chat that are read one at a time after a prompt
static std::vector<float> run(llama_model * model, const config & c, bool unified, ggml_type type, chats how) {
    const int n_chats = how == ONE ? 1 : 2;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model)), n_prompt = 700, n_gen = 20;
    auto p = llama_context_default_params();
    p.n_ctx = 2048; p.n_batch = p.n_ubatch = 512; p.n_threads = p.n_threads_batch = 4;
    p.n_seq_max = 2; p.kv_unified = unified; p.type_k = p.type_v = type;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.attn_blocks = c.blocks; p.attn_cut = c.cut; p.attn_cut_sample = c.sample;
    static char op[32];
    snprintf(op, sizeof(op), "%s", c.blocks > 0.0f ? "attn_blocks" : "attn_cut");
    p.cb_eval = count_ops; p.cb_eval_user_data = op;
    set_env("LLAMA_ATTN_BLOCKS_WORDS", c.words);
    llama_context * ctx = llama_init_from_model(model, p);
    assert(ctx);
    llama_batch b = llama_batch_init(512, 0, 1);
    auto add = [&](int chat, int from, int to) {
        for (int j = from; j < to; ++j) {
            const int i = b.n_tokens++;
            b.token[i] = (7919*j + 104729*chat + 13)%n_vocab; b.pos[i] = j; b.n_seq_id[i] = 1; b.seq_id[i][0] = chat; b.logits[i] = j == to - 1;
        }
    };
    auto decode = [&]() { assert(llama_decode(ctx, b) == 0); b.n_tokens = 0; };
    b.n_tokens = 0;
    for (int chat = 0; chat < n_chats; ++chat) { for (int i = 0; i < n_prompt; i += 100) { add(chat, i, i + 100); decode(); } }
    n_ops = 0;
    std::vector<float> res;
    for (int i = n_prompt; i < n_prompt + n_gen; ++i) {
        for (int chat = 0; chat < n_chats; ++chat) {
            add(chat, i, i + 1);
            if (how == TOGETHER && chat == 0) { continue; }
            decode();
            for (int j = 0; j < (how == TOGETHER ? 2 : 1); ++j) { const float * l = llama_get_logits_ith(ctx, j); res.insert(res.end(), l, l + n_vocab); }
        }
    }
    llama_batch_free(b);
    llama_free(ctx);
    return res;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double x = 0.0, y = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { assert(std::isfinite(a[i])); x += (a[i] - b[i])*(a[i] - b[i]); y += b[i]*b[i]; }
    return x/y;
}

// tl: verifies llama-fork/REQ-0001, llama-fork/REQ-0002, llama-fork/REQ-0003, llama-fork/REQ-0006, llama-fork/REQ-0010, llama-fork/REQ-0020, llama-fork/REQ-0021, llama-fork/TEST-0018, llama-fork/TEST-0019
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf...\n", argv[0]); return 1; }
    setvbuf(stdout, nullptr, _IONBF, 0);
    llama_backend_init();
    static int n_warned = 0;
    llama_log_set([](ggml_log_level level, const char * s, void *) {
        n_warned += level == GGML_LOG_LEVEL_WARN && strstr(s, "not used for a memory of type") != nullptr;
        if (level == GGML_LOG_LEVEL_ERROR) { fputs(s, stderr); }
    }, nullptr);
    const config normal = { "normal", -1.0f, -1.0f, false, true };
    const config configs[] = {
        { "blocks, all",       1.00f, -1.0f,   false, true  },
        { "blocks, half",      0.50f, -1.0f,   false, false },
        { "blocks, words",     0.50f, -1.0f,   false, false, "8" },
        { "cut at 0",         -1.00f,  0.0f,   false, true  },
        { "cut, sampled",     -1.00f,  0.005f, true,  false },
    };
    for (int i = 1; i < argc; ++i) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file(argv[i], mp);
        assert(model);
        printf("%s: %d heads on %d\n", argv[i], llama_model_n_head(model), llama_model_n_head_kv(model));
        const int n_layer = llama_model_n_layer(model);
        n_warned = 0;
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            for (bool unified : { false, true }) {
                for (chats how : { ONE, TURNS, TOGETHER }) {
                    const auto ref = run(model, normal, unified, type, how);
                    assert(n_ops == 0); // off by default
                    std::vector<float> before;
                    for (const auto & c : configs) {
                        if (how == TOGETHER && c.cut >= 0.0f) { continue; } // the cut takes one chat at a time
                        const auto   a = run(model, c, unified, type, how);
                        const double e = nmse(a, ref);
                        printf("  %-13s %-4s %s cache, %-12s: used %4d times, difference %.1e\n", c.name, ggml_type_name(type), unified ? "unified " : "separate", chats_name[how], n_ops, e);
                        assert(n_ops == 20*n_layer*(how == TURNS ? 2 : 1));
                        assert(n_warned == 0);
                        // the normal attention rounds the query to 8 bits with a Q8_0 memory
                        if (c.exact) { assert(e < (type == GGML_TYPE_F16 ? 1e-6 : 1e-2)); }
                        // the others leave something out, for every chat: a memory that got lost would read everything and differ in nothing
                        else { assert(e > 1e-9 && e < 0.1); }
                        // the words choose other blocks, and the same ones again
                        // tl: verifies llama-fork/REQ-0030, llama-fork/TEST-0031
                        if (strcmp(c.words, "0") != 0) { assert(a != before && a == run(model, c, unified, type, how)); }
                        before = a;
                    }
                }
            }
        }
        // not covered: the normal attention answers, and the log says so once
        const auto ref = run(model, normal, true, GGML_TYPE_Q4_0, ONE);
        for (int j : { 1, 2, 4 }) {
            n_warned = 0;
            const auto a = run(model, configs[j], true, GGML_TYPE_Q4_0, ONE);
            assert(n_ops == 0 && n_warned == 1 && a == ref);
        }
        llama_model_free(model);
    }
    llama_backend_free();
    printf("OK\n");
}
