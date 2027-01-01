// Compares attention cuts on long conversations. Every conversation is read once with the exact attention, then each
// configuration continues from the same saved state, so that only generation differs.
// Each input line: number of tokens to read, then the token ids. Config: exact, the cut (0.001), the cut with sampling (0.001s)
// or guided blocks with the share to read (b0.25, b1 = exact; b0.25w = and the blocks that hold the newest words), or the exact attention with another number of threads (t3): that
// changes nothing but the rounding, and still many replies. It is the yardstick for all the others. On a card, where threads do not
// matter, the yardstick is noflash: the exact attention from separate operations. It keeps its values in another order, so it reads the chat itself
// env STATE=prefix: keep the state of every conversation in a file and use it if it is there, so that a long text is read once
// env REPEAT=n: put the conversation n times into the memory, one behind the other. For timing lengths that take too long to read;
// the replies mean nothing then, and neither do lengths beyond what the model was trained for
// env READ_NGL=n: read the conversations with n layers on a graphics card; the replies are still written on the CPU
// env NGL=n: everything with n layers on a graphics card
// env READ_FAR=n: read the conversations with only n tokens from in between, see --read-far; the replies look at everything
// env FFN_CPU=n: with NGL, the feed-forward weights of the first n layers and the output weights stay with the processor. Makes room on the
// card for the keys and values of a long text, and the attention is computed there all the same
// env ASK=1: conversations in a row that begin with the same text are questions about it. The text is read once, then every configuration
// reads the question in one batch, which looks at everything, and answers
// env FOLLOW=file: the output of an earlier run. Its first configuration's reply to every conversation is read behind the prompt in one batch, which
// looks at everything: how many of its tokens would be chosen again, and how likely they are. Tells ways of reading apart within seconds.
// FOLLOW_ONLY=1: nothing else, no replies. Lines: follow, config, conversation, tokens before, same tokens, tokens, mean of -log(probability)
// Output lines: config, conversation, median ms, tokens chosen as the first config at each place, tokens of the free reply

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s model.gguf tokens.txt f16|q8_0|q4_0 n_gen config... (env: N_THREADS, FIRST, STEP: conversations to run)\n", argv[0]);
        return 1;
    }
    auto env = [](const char * name, int def) { const char * v = getenv(name); return v ? atoi(v) : def; };
    const int n_thr = env("N_THREADS", 4), first = env("FIRST", 0), step = env("STEP", 1), repeat = env("REPEAT", 1);
    const char * state_file = getenv("STATE");
    const std::string kv = argv[3];
    const ggml_type type = kv == "f16" ? GGML_TYPE_F16 : kv == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
    const int n_gen = atoi(argv[4]);

    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * s, void *) { if (level >= GGML_LOG_LEVEL_ERROR) { fputs(s, stderr); } }, nullptr);
    auto mp = llama_model_default_params();
    const int ngl = env("NGL", 0);
    mp.n_gpu_layers = ngl;
    std::vector<std::string> names; // of the weights for the processor
    std::vector<llama_model_tensor_buft_override> there;
    if (ngl > 0 && env("FFN_CPU", 0) > 0) {
        names.push_back("^output\\.weight$");
        for (int il = 0; il < env("FFN_CPU", 0); ++il) { names.push_back("^blk\\." + std::to_string(il) + "\\.ffn_(gate|down|up)\\.weight$"); }
        for (const auto & n : names) { there.push_back({ n.c_str(), ggml_backend_cpu_buffer_type() }); }
        there.push_back({ nullptr, nullptr });
        mp.tensor_buft_overrides = there.data();
    }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const int read_ngl = ngl > 0 ? 0 : env("READ_NGL", 0);
    llama_model * reader = model;
    if (read_ngl > 0) {
        mp.n_gpu_layers = read_ngl;
        reader = llama_model_load_from_file(argv[1], mp);
        if (!reader) { return 1; }
    }

    std::vector<std::vector<llama_token>> conv;
    std::ifstream f(argv[2]);
    size_t longest = 0;
    int i_line = 0;
    std::vector<int> id;
    for (std::string line; std::getline(f, line); ++i_line) {
        if (i_line < first || (i_line - first)%step != 0) { continue; }
        std::istringstream in(line);
        size_t n = 0;
        in >> n;
        std::vector<llama_token> t;
        for (int x; t.size() < n && in >> x; ) { t.push_back(x); }
        longest = std::max(longest, t.size());
        conv.push_back(t);
        id.push_back(i_line);
    }

    // tokens to read before the configurations take over: all but the last, so that the first reply token is chosen by each configuration,
    // or what the questions about one text have in common
    const bool ask = env("ASK", 0) > 0;
    std::vector<int> n_read(conv.size()), text(conv.size()); // text: the first conversation about it
    for (size_t n = 0; n < conv.size(); ++n) { n_read[n] = conv[n].size() - 1; text[n] = n; }
    for (size_t n = 1; ask && n < conv.size(); ++n) {
        const auto & a = conv[n - 1], & c = conv[n];
        const int same = std::mismatch(a.begin(), a.begin() + std::min(a.size(), c.size()), c.begin()).first - a.begin();
        if (same < 1024) { continue; }
        text[n] = text[n - 1];
        n_read[n] = std::min(n_read[n - 1], same);
    }
    for (size_t n = conv.size(); ask && n-- > 1; ) { if (text[n] == text[n - 1]) { n_read[n - 1] = n_read[n]; } }

    // the replies to follow
    std::map<int, std::vector<llama_token>> follow;
    if (const char * file = getenv("FOLLOW")) {
        std::ifstream in(file);
        for (std::string l; std::getline(in, l); ) {
            std::istringstream w(l);
            std::string config, bar;
            int i, n_before, same, n;
            double ms;
            if (!(w >> config >> i >> n_before >> ms >> same >> n >> bar) || bar != "|" || follow.count(i)) { continue; }
            for (int x; w >> x; ) { follow[i].push_back(x); }
        }
        for (int i : id) { if (!follow.count(i)) { fprintf(stderr, "no reply to conversation %d in %s\n", i, file); return 1; } }
    }
    const bool follow_only = env("FOLLOW_ONLY", 0) > 0;

    // one context at a time, a card may not have room for more
    auto make = [&](const std::string & c) {
        auto cp = llama_context_default_params();
        cp.n_ctx = longest*repeat + n_gen + 8;
        cp.n_seq_max = repeat;
        cp.kv_unified = true; // the copies become one sequence
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_threads = n_thr;
        cp.n_threads_batch = env("N_THREADS_BATCH", n_thr);
        cp.type_k = cp.type_v = type;
        cp.flash_attn_type = c == "noflash" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.op_offload = ngl > 0; // otherwise nothing of the replies goes to a graphics card
        if (c[0] == 't') {
            cp.n_threads = atoi(c.c_str() + 1);
        } else if (c[0] == 'b') {
            cp.attn_blocks = atof(c.c_str() + 1);
            set_env("LLAMA_ATTN_BLOCKS_WORDS", c.back() == 'w' ? "32" : "0");
        } else if (c != "exact" && c != "noflash") {
            cp.attn_cut = atof(c.c_str());
            cp.attn_cut_sample = c.back() == 's';
        }
        llama_context * res = llama_init_from_model(model, cp);
        if (!res) { fprintf(stderr, "no context for %s\n", c.c_str()); exit(1); }
        return res;
    };
    // the conversations are read by the first configuration, or on the graphics card
    auto make_reader = [&]() {
        if (reader == model && !getenv("READ_FAR") && !getenv("READ_BATCH")) { return make(argv[5]); }
        auto cp = llama_context_default_params();
        cp.n_ctx = longest + 8;
        cp.n_batch = 512;
        cp.n_ubatch = env("READ_BATCH", 512);
        cp.n_threads = cp.n_threads_batch = n_thr;
        cp.read_far = env("READ_FAR", -1);
        cp.op_offload = ngl > 0 || reader != model;
        cp.type_k = cp.type_v = type;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.kv_unified = true;
        llama_context * res = llama_init_from_model(reader, cp);
        if (!res) { fprintf(stderr, "no context to read with\n"); exit(1); }
        return res;
    };

    llama_batch b = llama_batch_init(512, 0, 1);
    auto decode = [&](llama_context * c, const llama_token * tok, int from, int to, int pos0 = 0, bool last = true) {
        b.n_tokens = to - from;
        for (int i = from; i < to; ++i) {
            const int k = i - from;
            b.token[k] = tok[i]; b.pos[k] = pos0 + i; b.n_seq_id[k] = 1; b.seq_id[k][0] = 0; b.logits[k] = i == to - 1 && last;
        }
        if (llama_decode(c, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
        llama_synchronize(c);
        if (!last) { return (llama_token) 0; }
        const float * l = llama_get_logits_ith(c, b.n_tokens - 1);
        return (llama_token) (std::max_element(l, l + n_vocab) - l);
    };

    std::vector<uint8_t> state;
    for (size_t n = 0; n < conv.size(); ++n) {
        const auto & prompt = conv[n];
        const int n_p = prompt.size(), n_r = n_read[n];
        const std::string path = state_file ? state_file + std::string(".") + std::to_string(id[text[n]]) + "." + kv : "";
        if (text[n] == (int) n) { state = {}; }
        if (state.empty() && state_file) {
            std::ifstream in(path, std::ios::binary);
            state.assign(std::istreambuf_iterator<char>(in), {});
        }
        if (state.empty()) {
            llama_context * read_ctx = make_reader();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n_r; i += 512) { decode(read_ctx, prompt.data(), i, std::min(n_r, i + 512), 0, !ask && i + 512 >= n_r); }
            state.resize(llama_state_seq_get_size(read_ctx, 0));
            llama_state_seq_get_data(read_ctx, state.data(), state.size(), 0);
            llama_free(read_ctx);
            fprintf(stderr, "read %d tokens in %.1f s\n", n_r, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            if (state_file && !std::ofstream(path, std::ios::binary).write((const char *) state.data(), state.size())) { fprintf(stderr, "cannot write %s\n", path.c_str()); return 1; }
        }
        // the whole state once or several times, returns the position of the next token
        auto restore = [&](llama_context * c, bool read) {
            llama_memory_t mem = llama_get_memory(c);
            llama_memory_clear(mem, true);
            if (read) {
                if (repeat != 1 || ask) { fprintf(stderr, "noflash does not go with REPEAT or ASK\n"); exit(1); }
                for (int i = 0; i < n_p - 1; i += 512) { decode(c, prompt.data(), i, std::min(n_p - 1, i + 512), 0, i + 512 >= n_p - 1); }
                return n_p - 1;
            }
            for (int i = 0; i < repeat; ++i) {
                if (llama_state_seq_set_data(c, state.data(), state.size(), i) == 0) { fprintf(stderr, "state not restored\n"); exit(1); }
                if (!llama_state_seq_set_tokens(c, i, prompt.data(), n_r)) { fprintf(stderr, "no tokens for the restored state\n"); exit(1); }
                if (i > 0) {
                    llama_memory_seq_add(mem, i, -1, -1, i*n_r);
                    llama_memory_seq_cp(mem, i, 0, -1, -1);
                    llama_memory_seq_rm(mem, i, -1, -1);
                }
            }
            // the question
            if (n_r < n_p - 1) {
                if (repeat != 1 || n_p - 1 - n_r > 512) { fprintf(stderr, "a question has at most 512 tokens and does not go with REPEAT\n"); exit(1); }
                decode(c, prompt.data(), n_r, n_p - 1);
            }
            return repeat*n_r + n_p - 1 - n_r;
        };

        std::vector<llama_token> ref;
        for (int c = 0; c < argc - 5; ++c) {
            llama_context * ctx = make(argv[5 + c]);
            if (!follow.empty()) {
                const auto & r = follow[id[n]];
                const int pos = restore(ctx, false), len = std::min<int>(r.size(), 512);
                b.n_tokens = len;
                for (int i = 0; i < len; ++i) { b.token[i] = i == 0 ? prompt.back() : r[i - 1]; b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = true; }
                if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
                int same = 0;
                double nll = 0.0;
                for (int i = 0; i < len; ++i) {
                    const float * l = llama_get_logits_ith(ctx, i);
                    const float top = *std::max_element(l, l + n_vocab);
                    double sum = 0.0;
                    for (int j = 0; j < n_vocab; ++j) { sum += std::exp((double) l[j] - top); }
                    same += l[r[i]] == top;
                    nll += std::log(sum) - (l[r[i]] - top);
                }
                printf("follow %s %d %d %d %d %.4f\n", argv[5 + c], id[n], n_p*repeat, same, len, nll/len);
                fflush(stdout);
                if (follow_only) { llama_free(ctx); continue; }
            }
            std::vector<double> ms;
            int agree = 0;
            std::vector<llama_token> reply;
            // pass 0: own choices, pass 1: along the first configuration, stopped once both paths are the same
            for (int pass = 0; pass < (c == 0 ? 1 : 2); ++pass) {
                if (pass == 1 && reply == ref) { agree = ref.size(); break; }
                const int pos = restore(ctx, std::string(argv[5 + c]) == "noflash");
                std::vector<llama_token> tok = { prompt.back() };
                const int n_max = pass == 0 ? n_gen : (int) ref.size();
                for (int i = 0; i < n_max; ++i) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const llama_token next = decode(ctx, tok.data() + i, 0, 1, pos + i);
                    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    if (pass == 0) { reply.push_back(next); } else { agree += next == ref[i]; }
                    tok.push_back(pass == 0 ? next : ref[i]);
                    if (pass == 0 && llama_vocab_is_eog(vocab, next)) { break; }
                }
            }
            if (c == 0) { ref = reply; agree = ref.size(); }
            std::sort(ms.begin(), ms.end());
            printf("%s %d %d %.2f %d %d |", argv[5 + c], id[n], n_p*repeat, ms[ms.size()/2], agree, (int) ref.size());
            for (auto t : reply) { printf(" %d", t); }
            printf("\n");
            fflush(stdout);
            llama_free(ctx);
        }
    }
    llama_batch_free(b);
    if (reader != model) { llama_model_free(reader); }
    llama_model_free(model);
    llama_backend_free();
}
