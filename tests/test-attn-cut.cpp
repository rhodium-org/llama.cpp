// the implementation is included to reach its static functions
#include "../src/llama-attn-cut.cpp"

#include <random>

#undef NDEBUG
#include <cassert>

int main() {
    std::mt19937 rng(1);
    std::normal_distribution<float> g;
    const int64_t n = 1000, d = 128;

    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        const size_t nb = ggml_row_size(type, d);
        std::vector<char>  k(nb*n), v(nb*n);
        std::vector<float> fk(d*n), fv(d*n), q(d);
        for (auto & x : q)  { x = g(rng); }
        for (auto & x : fk) { x = g(rng); }
        for (auto & x : fv) { x = g(rng) + 1.0f; }
        for (int64_t i = 0; i < n; ++i) {
            // exact values in the storage format
            for (auto [f, b] : { std::make_pair(&fk, &k), std::make_pair(&fv, &v) }) {
                ggml_quantize_chunk(type, f->data() + i*d, b->data() + i*nb, 0, 1, d, nullptr);
                ggml_get_type_traits(type)->to_float(b->data() + i*nb, f->data() + i*d, d);
            }
        }
        std::vector<ggml_fp16_t> mask(n, ggml_fp32_to_fp16(0.0f));
        for (int64_t i = n - 100; i < n; ++i) { mask[i] = ggml_fp32_to_fp16(-INFINITY); }

        // reference, only the first 900 cells are visible
        std::vector<double> w(n, 0.0), y(d, 0.0);
        double sum = 0.0;
        const float scale = 0.3f;
        for (int64_t i = 0; i < 900; ++i) {
            double s = 0.0;
            for (int64_t j = 0; j < d; ++j) { s += (double) q[j]*fk[i*d + j]; }
            sum += w[i] = std::exp(s*scale);
        }
        for (int64_t i = 0; i < n; ++i) { for (int64_t j = 0; j < d; ++j) { y[j] += w[i]/sum*fv[i*d + j]; } }

        std::vector<float> s(n), out(d);
        auto run = [&](float cut, bool sample, uint32_t seed) {
            llama_attn_cut c;
            c.cut = cut; c.sample = sample;
            return c.compute(q.data(), k.data(), v.data(), mask.data(), out.data(), s.data(), n, d, d, nb, nb, type, type, scale, seed);
        };
        auto err = [&](const std::vector<double> & a) {
            double e = 0.0;
            for (int64_t j = 0; j < d; ++j) { e = std::max(e, std::fabs(a[j] - y[j])); }
            return e;
        };
        auto res = [&]() { return std::vector<double>(out.begin(), out.end()); };

        // without a cut the result is exact, up to the int8 rounding of the query, and masked cells are not read
        assert(run(0.0f, false, 1) == 900);
        assert(err(res()) < (type == GGML_TYPE_F16 ? 1e-4 : 5e-2));

        // the vector code agrees with the reference code
        const std::vector<double> fast = res();
        setenv("LLAMA_ATTN_CUT_REF", "1", 1);
        assert(run(0.0f, false, 1) == 900);
        assert(err(res()) < 1e-4);
        unsetenv("LLAMA_ATTN_CUT_REF");

        // the cut drops exactly the small cells
        int64_t large = 0;
        for (double x : w) { large += x/sum >= 0.004; }
        const int64_t n_drop = run(0.004f, false, 1);
        assert(std::llabs(n_drop - large) <= (type == GGML_TYPE_F16 ? 1 : 20));
        const double e_drop = err(res());

        // sampling reads few more cells, and its mean over many seeds is much closer to the exact result than dropping
        std::vector<double> mean(d, 0.0);
        const int reps = 4000;
        for (int r = 0; r < reps; ++r) {
            const int64_t m = run(0.004f, true, r + 1);
            assert(m >= n_drop && m <= n_drop + 1.0/0.004 + 1);
            for (int64_t j = 0; j < d; ++j) { mean[j] += out[j]/reps; }
        }
        printf("%s: read %d of 900, error when dropping %.4f, of the mean sample %.4f\n", ggml_type_name(type), (int) n_drop, e_drop, err(mean));
        assert(err(mean) < 0.3*e_drop);

        // the same seed gives the same sample
        run(0.004f, true, 7);
        const auto a = out;
        run(0.004f, true, 7);
        assert(a == out);

        // nothing visible gives zeros
        std::fill(mask.begin(), mask.end(), ggml_fp32_to_fp16(-INFINITY));
        assert(run(0.0f, true, 1) == 0 && out[0] == 0.0f);
    }
    printf("OK\n");
}
