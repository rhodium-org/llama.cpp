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
};

// logits of n_gen tokens that are read one at a time after a prompt. With two chats they take turns, only the first is returned
static std::vector<float> run(llama_model * model, const config & c, bool unified, ggml_type type, int n_chats) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model)), n_prompt = 700, n_gen = 20;
    auto p = llama_context_default_params();
    p.n_ctx = 2048; p.n_batch = p.n_ubatch = 512; p.n_threads = p.n_threads_batch = 4;
    p.n_seq_max = 2; p.kv_unified = unified; p.type_k = p.type_v = type;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.attn_blocks = c.blocks; p.attn_cut = c.cut; p.attn_cut_sample = c.sample;
    static char op[32];
    snprintf(op, sizeof(op), "%s", c.blocks > 0.0f ? "attn_blocks" : "attn_cut");
    p.cb_eval = count_ops; p.cb_eval_user_data = op;
    llama_context * ctx = llama_init_from_model(model, p);
    assert(ctx);
    llama_batch b = llama_batch_init(512, 0, 1);
    auto decode = [&](int chat, int from, int to) {
        b.n_tokens = to - from;
        for (int i = 0; i < b.n_tokens; ++i) {
            b.token[i] = (7919*(from + i) + 104729*chat + 13)%n_vocab; b.pos[i] = from + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = chat; b.logits[i] = i == b.n_tokens - 1;
        }
        assert(llama_decode(ctx, b) == 0);
    };
    for (int chat = 0; chat < n_chats; ++chat) { for (int i = 0; i < n_prompt; i += 100) { decode(chat, i, i + 100); } }
    n_ops = 0;
    std::vector<float> res;
    for (int i = n_prompt; i < n_prompt + n_gen; ++i) {
        for (int chat = n_chats - 1; chat >= 0; --chat) { decode(chat, i, i + 1); }
        const float * l = llama_get_logits_ith(ctx, 0);
        res.insert(res.end(), l, l + n_vocab);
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

// tl: verifies llama-fork/REQ-0001, llama-fork/REQ-0002, llama-fork/REQ-0003, llama-fork/REQ-0006, llama-fork/REQ-0010, llama-fork/REQ-0020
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
                for (int n_chats : { 1, 2 }) {
                    const auto ref = run(model, normal, unified, type, n_chats);
                    assert(n_ops == 0); // off by default
                    for (const auto & c : configs) {
                        const auto   a = run(model, c, unified, type, n_chats);
                        const double e = nmse(a, ref);
                        printf("  %-13s %-4s %s cache, %d chats: used %4d times, difference %.1e\n", c.name, ggml_type_name(type), unified ? "unified " : "separate", n_chats, n_ops, e);
                        assert(n_ops == 20*n_layer*n_chats);
                        assert(n_warned == 0);
                        // the normal attention rounds the query to 8 bits with a Q8_0 memory
                        if (c.exact) { assert(e < (type == GGML_TYPE_F16 ? 1e-6 : 1e-2)); }
                        // the others leave something out, but blocks only while one chat goes on: two that take turns are read in full
                        else if (c.blocks > 0.0f && n_chats > 1) { assert(e < (type == GGML_TYPE_F16 ? 1e-6 : 1e-2)); }
                        else { assert(e > 1e-9 && e < 0.1); }
                    }
                }
            }
        }
        // not covered: the normal attention answers, and the log says so once
        const auto ref = run(model, normal, true, GGML_TYPE_Q4_0, 1);
        for (int j : { 1, 3 }) {
            n_warned = 0;
            const auto a = run(model, configs[j], true, GGML_TYPE_Q4_0, 1);
            assert(n_ops == 0 && n_warned == 1 && a == ref);
        }
        llama_model_free(model);
    }
    llama_backend_free();
    printf("OK\n");
}
