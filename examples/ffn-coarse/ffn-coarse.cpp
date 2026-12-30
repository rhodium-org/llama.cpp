// Times a model along given conversations, one token at a time, and prints the token it would choose at each place.
// Each input line: index of the first timed token, then the token ids. Run it on several models and compare the output.
// With n_gen > 0 only the tokens before that index are used and the model continues on its own choices.

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.gguf tokens.txt [share=-1] [n_threads=4] [max_lines=0] [n_gen=0] > choices.txt\n", argv[0]);
        return 1;
    }
    const float share = argc > 3 ? atof(argv[3]) : -1.0f;
    const int   n_thr = argc > 4 ? atoi(argv[4]) : 4;
    const int   n_max = argc > 5 ? atoi(argv[5]) : 0;

    const int   n_gen = argc > 6 ? atoi(argv[6]) : 0;

    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * s, void *) {
        if (level >= GGML_LOG_LEVEL_WARN || std::string(s).find("matrices at 2 bits") != std::string::npos) { fputs(s, stderr); }
    }, nullptr);

    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    if (!model) { return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_threads = cp.n_threads_batch = n_thr;
    cp.ffn_coarse = share;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { return 1; }

    std::vector<double> ms;
    std::ifstream f(argv[2]);
    std::string line;
    llama_batch b = llama_batch_init(1024, 0, 1);
    auto decode = [&](const std::vector<llama_token> & tok, int from, int to) {
        b.n_tokens = to - from;
        for (int i = from; i < to; ++i) {
            const int k = i - from;
            b.token[k] = tok[i]; b.pos[k] = i; b.n_seq_id[k] = 1; b.seq_id[k][0] = 0; b.logits[k] = i == to - 1;
        }
        if (llama_decode(ctx, b) != 0) { exit(1); }
        llama_synchronize(ctx);
        const float * l = llama_get_logits_ith(ctx, b.n_tokens - 1);
        const int best = std::max_element(l, l + n_vocab) - l;
        printf("%d ", best);
        return best;
    };
    for (int n = 0; std::getline(f, line) && (n_max == 0 || n < n_max); ++n) {
        std::istringstream in(line);
        int start = 0;
        in >> start;
        std::vector<llama_token> tok;
        for (int t; in >> t; ) { tok.push_back(t); }
        llama_memory_clear(llama_get_memory(ctx), true);
        int next = decode(tok, 0, start);
        const int n_end = n_gen > 0 ? start + n_gen - 1 : (int) tok.size() - 1;
        if (n_gen > 0) { tok.resize(start); }
        for (int i = start; i < n_end; ++i) {
            if (n_gen > 0) {
                if (llama_vocab_is_eog(vocab, next)) { break; }
                tok.push_back(next);
            }
            const auto t0 = std::chrono::steady_clock::now();
            next = decode(tok, i, i + 1);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("\n");
    }
    std::sort(ms.begin(), ms.end());
    fprintf(stderr, "TIME share %g threads %d tokens %d median %.2f ms p10 %.2f p90 %.2f\n", share, n_thr, (int) ms.size(),
            ms[ms.size()/2], ms[ms.size()/10], ms[ms.size()*9/10]);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
