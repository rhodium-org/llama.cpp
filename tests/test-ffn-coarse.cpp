// the implementation is included to reach its static functions
#include "../src/llama-ffn-coarse.cpp"

#include <random>

#undef NDEBUG
#include <cassert>

int main() {
    std::mt19937 rng(1);
    std::normal_distribution<float> g;

    // the kernels agree with the reference, with values at the limits
    for (int rep = 0; rep < 50; ++rep) {
        const int n_group = 5;
        std::vector<uint8_t> b(n_group*64), s(n_group*8), a(64), c(64);
        std::vector<int8_t>  x(n_group*32);
        std::vector<float>   xs(n_group), y0(8, 1.0f), y1(8, 1.0f);
        std::vector<int32_t> xsum(n_group, 0), k0(128, 3), k1(128, 3);
        for (auto & v : b) { v = rep == 0 ? 255 : rng(); }
        for (auto & v : s) { v = rng(); }
        for (auto & v : a) { v = rng(); }
        for (auto & v : c) { v = rng(); }
        for (int i = 0; i < n_group*32; ++i) { x[i] = rep == 0 ? 127 : (int) (rng()%255) - 127; xsum[i/32] += x[i]; }
        for (auto & v : xs) { v = std::fabs(g(rng)); }
        coarse_ref(y0.data(), b.data(), s.data(), x.data(), xs.data(), xsum.data(), n_group);
        corr_ref(k0.data(), a.data(), c.data(), -32767, 32767, 128);
#ifdef FFN_COARSE_AVX2
        if (coarse_has_avx2) {
            coarse_avx2(y1.data(), b.data(), s.data(), x.data(), xs.data(), xsum.data(), n_group);
            corr_avx2(k1.data(), a.data(), c.data(), -32767, 32767, 128);
            // the terms can cancel, so the rounding error is relative to the largest possible sum
            float limit = 0.0f;
            for (float v : xs) { limit += 255*v*32*1.5f*127; }
            for (int i = 0; i < 8; ++i) { assert(std::fabs(y0[i] - y1[i]) <= 1e-6f*limit); }
            assert(k0 == k1);
        }
#endif
    }

    for (int n_out : { 1, 40, 512, 5000 }) {
        const int n_in = 256;
        std::vector<float> w(n_in*n_out);
        for (auto & v : w) { v = g(rng); }
        llama_coarse_mat m;
        m.init(n_in, n_out, [&](int64_t i, float * dst) { memcpy(dst, w.data() + i*n_in, n_in*sizeof(float)); }, 3);

        std::vector<float> x(n_in);
        for (auto & v : x) { v = g(rng)*std::exp(1.5f*g(rng)); } // a few large inputs, as in a model
        double ref2 = 0.0, last = INFINITY;
        std::vector<float> y(n_out, 0.0f);
        for (int i = 0; i < n_out; ++i) {
            for (int j = 0; j < n_in; ++j) { y[i] += w[i*n_in + j]*x[j]; }
            ref2 += y[i]*y[i];
        }
        for (float share : { 0.0f, 0.1f, 0.25f, 0.5f, 1.0f }) {
            std::vector<float> y1(n_out, NAN), y3(n_out, NAN);
            m.compute(x.data(), y1.data(), share, 0, 1);
            for (int ith = 0; ith < 3; ++ith) { m.compute(x.data(), y3.data(), share, ith, 3); }
            double err = 0.0;
            for (int i = 0; i < n_out; ++i) {
                assert(std::fabs(y1[i] - y3[i]) <= 1e-4f*(1.0f + std::fabs(y1[i])));
                err += (y1[i] - y[i])*(y1[i] - y[i]);
            }
            err = std::sqrt(err/ref2);
            printf("n_out %4d share %.2f relative error %.4f\n", n_out, share, err);
            if (n_out >= 512) {
                assert(err < last); // a larger share is closer
                last = err;
            }
        }
        assert(n_out < 512 || last < 0.06);

        std::vector<float> zero(n_in, 0.0f), y0(n_out, NAN);
        m.compute(zero.data(), y0.data(), 0.25f, 0, 1);
        for (float v : y0) { assert(v == 0.0f); }
    }
    printf("ok\n");
}
