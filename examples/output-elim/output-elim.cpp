// Compares the eliminating output layer with the full one, one token at a time, on a given text.
// Three contexts see the same tokens: all logits, eliminated logits, and no logits (the best any output layer could do).

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string>
#include <vector>

static double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size()/2, v.end());
    return v[v.size()/2];
}

static std::vector<int> top(const float * l, int n, int k) {
    std::vector<int> id(n);
    for (int i = 0; i < n; ++i) { id[i] = i; }
    std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int a, int b) { return l[a] > l[b]; });
    id.resize(k);
    return id;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf text.txt n_coords [n_tokens=256] [n_threads=4] [skip_tokens=0] [optimism=-1]\n", argv[0]);
        return 1;
    }
    const int n_coords = atoi(argv[3]);
    const int n_tokens = argc > 4 ? atoi(argv[4]) : 256;
    const int n_thr    = argc > 5 ? atoi(argv[5]) : 4;
    const int skip     = argc > 6 ? atoi(argv[6]) : 0;

    const float optimism = argc > 7 ? atof(argv[7]) : -1.0f;

    std::ifstream f(argv[2]);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * s, void *) {
        if (level >= GGML_LOG_LEVEL_WARN || std::string(s).find("coordinates first") != std::string::npos) { fputs(s, stderr); }
    }, nullptr);

    auto mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tok(text.size() + 8);
    const int n_text = llama_tokenize(vocab, text.data(), text.size(), tok.data(), tok.size(), true, false);
    if (n_text < skip + n_tokens) { fprintf(stderr, "the text has only %d tokens\n", n_text); return 1; }

    const char * names[3] = { "all logits", "eliminated", "no logits" };
    llama_context * ctx[3];
    for (int i = 0; i < 3; ++i) {
        auto cp = llama_context_default_params();
        cp.n_ctx = n_tokens + 8;
        cp.n_threads = cp.n_threads_batch = n_thr;
        cp.n_output_elim = i == 1 ? n_coords : 0;
        cp.output_elim_optimism = optimism;
        ctx[i] = llama_init_from_model(model, cp);
        if (!ctx[i]) { return 1; }
    }

    std::vector<double> ms[3];
    int same = 0, n = 0, in10 = 0, bad = 0, kept = 0;
    double lost = 0.0;
    std::vector<double> n_exact;
    for (int t = 0; t < n_tokens; ++t) {
        for (int o = 0; o < 3; ++o) {
            const int i = (o + t)%3; // rotate the order so that no context always runs on a warm or cold cache
            llama_batch b = llama_batch_init(1, 0, 1);
            b.n_tokens = 1; b.token[0] = tok[skip + t]; b.pos[0] = t; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = i != 2;
            const auto t0 = std::chrono::steady_clock::now();
            if (llama_decode(ctx[i], b) != 0) { return 1; }
            llama_synchronize(ctx[i]);
            ms[i].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            llama_batch_free(b);
        }
        const float * a = llama_get_logits_ith(ctx[0], 0);
        const float * e = llama_get_logits_ith(ctx[1], 0);
        const auto ta = top(a, n_vocab, 10);
        const auto te = top(e, n_vocab, 1);
        double z = 0.0, z_lost = 0.0;
        for (int v = 0; v < n_vocab; ++v) {
            const double p = std::exp((double) a[v] - a[ta[0]]);
            z += p;
            if (std::isinf(e[v])) { z_lost += p; }
            else if (std::fabs(e[v] - a[v]) > 1.0f) { ++bad; }
        }
        lost += z_lost/z;
        n_exact.push_back(std::count_if(e, e + n_vocab, [](float x) { return !std::isinf(x); }));
        same += ta[0] == te[0];
        kept += !std::isinf(e[ta[0]]);
        for (int v : ta) { in10 += !std::isinf(e[v]); }
        ++n;
    }
    printf("coords %d optimism %g exact_mean %.0f exact_median %.0f threads %d tokens %d agree %d winner_kept %d top10_kept %.4f prob_lost %.6f logit_off_by_1 %d", n_coords, optimism, std::accumulate(n_exact.begin(), n_exact.end(), 0.0)/n, median(n_exact), n_thr, n, same, kept, in10/(10.0*n), lost/n, bad);
    for (int i = 0; i < 3; ++i) { printf(" | %s %.2f ms", names[i], median(ms[i])); }
    const double full = median(ms[0]), elim = median(ms[1]), none = median(ms[2]);
    printf(" | speedup %.2fx of at most %.2fx\n", full/elim, full/none);

    for (auto * c : ctx) { llama_free(c); }
    llama_model_free(model);
    llama_backend_free();
}
