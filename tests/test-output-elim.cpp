// the implementation is included to reach its static functions
#include "../src/llama-output-elim.cpp"

#include "ggml-cpu.h"

#include <random>

#undef NDEBUG
#include <cassert>

int main() {
    std::mt19937 rng(1);
    std::normal_distribution<float> g;

    // both kernels must agree
    {
        const int n = 64;
        std::vector<std::vector<int8_t>> data(8, std::vector<int8_t>(n));
        const int8_t * col[8];
        int16_t c[8];
        for (int k = 0; k < 8; ++k) {
            for (auto & x : data[k]) { x = (int) (rng()%255) - 127; }
            col[k] = data[k].data();
            c[k]   = (int) (rng()%16383) - 8191;
        }
        std::vector<int32_t> a(n, 5), b(n, 5), ref(n, 5);
        add_cols_ref(a.data(), col, c, n);
        add_cols(b.data(), col, c, n);
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < 8; ++k) { ref[i] += c[k]*data[k][i]; }
        }
        assert(a == ref && b == ref);
    }

    const int n_embd = 256;
    for (int n_vocab : { 1, 63, 1024, 5000, 32000, 40001 }) {
        ggml_init_params ip = { ggml_tensor_overhead()*2, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_vocab);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        float * wd = (float *) w->data;
        for (int i = 0; i < n_embd*n_vocab; ++i) { wd[i] = g(rng); }

        auto elim = llama_output_elim::init(w, nullptr, 64, 1000.0f, 3);
        auto strict = llama_output_elim::init(w, nullptr, 64, 0.0f, 3);
        assert(elim && strict);
        assert(std::fabs(llama_output_elim::critical_response(0.0625f, 0.0f) - 1.0f/(2.0f - 0.0625f)) < 1e-6f);
        for (int rep = 0; rep < 8; ++rep) {
            // a hidden state that points at one token, as a confident model produces
            const int win = rng()%n_vocab;
            std::vector<float> h(n_embd);
            for (int j = 0; j < n_embd; ++j) { h[j] = wd[(size_t) win*n_embd + j] + 0.3f*g(rng); }

            std::vector<float> l1(n_vocab, NAN), l3(n_vocab, NAN);
            elim->compute(h.data(), l1.data(), 0, 1);
            for (int ith = 0; ith < 3; ++ith) { elim->compute(h.data(), l3.data(), ith, 3); }
            assert(l1 == l3); // every token written, same result for any number of threads

            // the critical response cut: same result for any number of threads, exact logits, more optimism keeps more
            {
                std::vector<float> s(n_vocab, NAN), s3(n_vocab, NAN), r1(n_vocab, NAN), r3(n_vocab, NAN), few(n_vocab, NAN);
                elim->score(h.data(), s.data(), 0, 1);
                for (int ith = 0; ith < 3; ++ith) { elim->score(h.data(), s3.data(), ith, 3); }
                assert(s == s3);
                elim->finish(h.data(), s.data(), r1.data(), 0, 1);
                for (int ith = 0; ith < 3; ++ith) { elim->finish(h.data(), s.data(), r3.data(), ith, 3); }
                assert(r1 == r3);
                strict->finish(h.data(), s.data(), few.data(), 0, 1);
                int n_few = 0;
                for (int i = 0; i < n_vocab; ++i) {
                    assert(std::isinf(r1[i]) || std::fabs(r1[i] - dot_ref(wd + (size_t) i*n_embd, h.data(), n_embd)) < 0.05f);
                    assert(std::isinf(few[i]) || few[i] == r1[i]);
                    n_few += !std::isinf(few[i]);
                }
                assert(n_few >= 1);
                assert(std::max_element(r1.begin(), r1.end()) - r1.begin() == win);
            }

            int n_kept = 0;
            for (int i = 0; i < n_vocab; ++i) {
                if (std::isinf(l1[i])) { continue; }
                ++n_kept;
                const float ref = dot_ref(wd + (size_t) i*n_embd, h.data(), n_embd);
                assert(std::fabs(ref - l1[i]) < 1e-3f*std::max(1.0f, std::fabs(ref)));
            }
            assert(n_kept >= 1 && std::isfinite(l1[win]));
            assert(n_vocab < 5000 || n_kept < n_vocab/16);
            assert(std::max_element(l1.begin(), l1.end()) - l1.begin() == win);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    printf("ok\n");
}
