#include "llama-ffn-coarse.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define FFN_COARSE_AVX2
#include <immintrin.h>
#endif

template <typename F>
static void run_parallel(int n_threads, F && fn) {
    std::vector<std::thread> workers;
    for (int ith = 0; ith < n_threads; ++ith) {
        workers.emplace_back([&, ith]() { fn(ith); });
    }
    for (auto & t : workers) {
        t.join();
    }
}

// Layout of the 2-bit values of 8 rows and 32 columns: value (row r, column c) is in byte (c/16)*32 + r*4 + c%4,
// at bit 2*((c/4)%4).
template <typename F>
void llama_coarse_mat::init(int64_t n_in_, int64_t n_out_, F && read, int n_threads) {
    n_in  = n_in_;
    n_out = n_out_;
    n_pad = GGML_PAD(n_out, align);
    GGML_ASSERT(n_in%group == 0);
    n_threads = std::max(1, n_threads);

    const int64_t n_group = n_in/group;
    base.assign(n_pad/lanes*n_group*64, 0);
    scale.assign(n_pad/lanes*n_group*lanes, 0);
    row_scale.assign(n_pad, 0.0f);
    row_corr.assign(n_pad, 0.0f);
    corr.assign(n_in*(n_pad/2), 0x88);
    col_scale.assign(n_in, 0.0f);
    col_norm.assign(n_in, 0.0f);

    std::vector<float> res(n_in*n_out); // by column
    run_parallel(n_threads, [&](int ith) {
        std::vector<float> w(n_in), s(n_group);
        const int64_t n_blk = n_pad/align;
        for (int64_t i = n_blk*ith/n_threads*align; i < std::min(n_out, n_blk*(ith + 1)/n_threads*align); ++i) {
            read(i, w.data());
            // values are scale*(q - 1.5), q = 0..3, the scale alternates with the assignment to reduce the squared error
            for (int64_t g = 0; g < n_group; ++g) {
                const float * v = w.data() + g*group;
                float a = 0.0f;
                for (int c = 0; c < group; ++c) { a += std::fabs(v[c]); }
                a /= group;
                for (int it = 0; it < 6; ++it) {
                    float num = 0.0f, den = 0.0f;
                    for (int c = 0; c < group; ++c) {
                        const float q = std::fabs(v[c]) > a ? 1.5f : 0.5f;
                        num += std::fabs(v[c])*q;
                        den += q*q;
                    }
                    a = num/den;
                }
                s[g] = a;
            }
            const float smax = *std::max_element(s.begin(), s.end());
            row_scale[i] = smax/255.0f;
            double sq = 0.0;
            for (int64_t g = 0; g < n_group; ++g) {
                const int     sq8 = smax > 0.0f ? (int) std::lround(s[g]/smax*255.0f) : 0;
                const float   sg  = sq8*row_scale[i];
                uint8_t * dst = base.data() + (i/lanes*n_group + g)*64;
                scale[(i/lanes*n_group + g)*lanes + i%lanes] = sq8;
                for (int c = 0; c < group; ++c) {
                    const float v = w[g*group + c];
                    const int   q = v >= 0.0f ? (v > sg ? 3 : 2) : (-v > sg ? 0 : 1);
                    dst[(c/16)*32 + (i%lanes)*4 + c%4] |= q << (2*((c/4)%4));
                    const float r = v - sg*(q - 1.5f);
                    res[(g*group + c)*n_out + i] = r;
                    sq += r*r;
                }
            }
            row_corr[i] = std::max(1e-20f, (float) std::sqrt(sq/n_in));
        }
    });

    run_parallel(n_threads, [&](int ith) {
        for (int64_t j = n_in*ith/n_threads; j < n_in*(ith + 1)/n_threads; ++j) {
            const float * r = res.data() + j*n_out;
            float vmax = 0.0f;
            for (int64_t i = 0; i < n_out; ++i) { vmax = std::max(vmax, std::fabs(r[i]/row_corr[i])); }
            float best = INFINITY, step = 0.0f;
            for (int k = 0; k < 14; ++k) {
                const float s = std::max(1e-20f, vmax*(0.3f + 0.05f*k)/7.5f);
                float err = 0.0f;
                for (int64_t i = 0; i < n_out; ++i) {
                    const float v = r[i]/row_corr[i];
                    const float q = std::max(-8.0f, std::min(7.0f, std::floor(v/s))) + 0.5f;
                    err += (v - q*s)*(v - q*s);
                }
                if (err < best) { best = err; step = s; }
            }
            col_scale[j] = step;
            uint8_t * dst = corr.data() + j*(n_pad/2);
            double sq = 0.0;
            for (int64_t i = 0; i < n_pad; ++i) {
                const float v = i < n_out ? r[i]/row_corr[i] : 0.0f;
                const int   q = (int) std::max(-8.0f, std::min(7.0f, std::floor(v/step))) + 8;
                uint8_t & b = dst[i/align*(align/2) + i%(align/2)];
                b = i%align < align/2 ? (b & 0xf0) | q : (b & 0x0f) | (q << 4);
                if (i < n_out) { sq += (double) r[i]*r[i]; }
            }
            col_norm[j] = std::sqrt(sq);
        }
    });
}

// y[r] += sum over the groups of x_scale*scale*row_scale*(sum q*x - 1.5*sum x), for 8 rows
static void coarse_ref(float * y, const uint8_t * base, const uint8_t * scale, const int8_t * x, const float * xs, const int32_t * xsum, int64_t n_group) {
    for (int64_t g = 0; g < n_group; ++g, base += 64, scale += 8, x += 32) {
        for (int r = 0; r < 8; ++r) {
            int32_t s = 0;
            for (int c = 0; c < 32; ++c) {
                s += ((base[(c/16)*32 + r*4 + c%4] >> (2*((c/4)%4))) & 3)*x[c];
            }
            y[r] += (s - 1.5f*xsum[g])*(scale[r]*xs[g]);
        }
    }
}

// acc[i] += c0*a[i] + c1*b[i] for the 4-bit values 0..15 of two packed columns, n is a multiple of 32
static void corr_ref(int32_t * acc, const uint8_t * a, const uint8_t * b, int16_t c0, int16_t c1, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t k  = i/32*16 + i%16;
        const int     sh = i%32 < 16 ? 0 : 4;
        acc[i] += c0*((a[k] >> sh) & 15) + c1*((b[k] >> sh) & 15);
    }
}

#ifdef FFN_COARSE_AVX2
__attribute__((target("avx2,fma")))
static void coarse_avx2(float * y, const uint8_t * base, const uint8_t * scale, const int8_t * x, const float * xs, const int32_t * xsum, int64_t n_group) {
    const __m256i m3   = _mm256_set1_epi8(3);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_loadu_ps(y);
    for (int64_t g = 0; g < n_group; ++g, base += 64, scale += 8, x += 32) {
        const __m256i b0 = _mm256_loadu_si256((const __m256i *) base);
        const __m256i b1 = _mm256_loadu_si256((const __m256i *) (base + 32));
        int32_t x4[8];
        memcpy(x4, x, 32);
        // 8 terms of at most 2*3*127 fit in 16 bits
        __m256i s =     _mm256_maddubs_epi16(_mm256_and_si256(b0, m3),                       _mm256_set1_epi32(x4[0]));
        s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 2), m3), _mm256_set1_epi32(x4[1])));
        s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 4), m3), _mm256_set1_epi32(x4[2])));
        s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 6), m3), _mm256_set1_epi32(x4[3])));
        s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_and_si256(b1, m3),                       _mm256_set1_epi32(x4[4])));
        s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b1, 2), m3), _mm256_set1_epi32(x4[5])));
        s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m3), _mm256_set1_epi32(x4[6])));
        s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b1, 6), m3), _mm256_set1_epi32(x4[7])));
        const __m256 v  = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(s, ones)), _mm256_set1_ps(1.5f*xsum[g]));
        const __m256 sc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) scale)));
        acc = _mm256_fmadd_ps(v, _mm256_mul_ps(sc, _mm256_set1_ps(xs[g])), acc);
    }
    _mm256_storeu_ps(y, acc);
}

__attribute__((target("avx2")))
static void corr_avx2(int32_t * acc, const uint8_t * a, const uint8_t * b, int16_t c0, int16_t c1, int64_t n) {
    const __m128i m15 = _mm_set1_epi8(15);
    const __m256i cc  = _mm256_set1_epi32((int32_t) (((uint32_t) (uint16_t) c1 << 16) | (uint16_t) c0));
    for (int64_t i = 0; i < n; i += 32, a += 16, b += 16, acc += 32) {
        const __m128i va = _mm_loadu_si128((const __m128i *) a);
        const __m128i vb = _mm_loadu_si128((const __m128i *) b);
        const __m128i al = _mm_and_si128(va, m15), ah = _mm_and_si128(_mm_srli_epi16(va, 4), m15);
        const __m128i bl = _mm_and_si128(vb, m15), bh = _mm_and_si128(_mm_srli_epi16(vb, 4), m15);
        const __m128i v[4] = { _mm_unpacklo_epi8(al, bl), _mm_unpackhi_epi8(al, bl), _mm_unpacklo_epi8(ah, bh), _mm_unpackhi_epi8(ah, bh) };
        for (int k = 0; k < 4; ++k) {
            __m256i * p = (__m256i *) (acc + 8*k);
            _mm256_storeu_si256(p, _mm256_add_epi32(_mm256_loadu_si256(p), _mm256_madd_epi16(_mm256_cvtepu8_epi16(v[k]), cc)));
        }
    }
}

static const bool coarse_has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif

void llama_coarse_mat::compute(const float * x, float * y, float share, int ith, int nth) const {
    const int64_t n_blk = n_pad/align;
    const int64_t i0 = n_blk*ith/nth*align;
    const int64_t i1 = n_blk*(ith + 1)/nth*align;
    if (i0 == i1) {
        return;
    }
    const int64_t n_group = n_in/group;

    std::vector<int8_t>  xq(n_in);
    std::vector<float>   xs(n_group);
    std::vector<int32_t> xsum(n_group);
    for (int64_t g = 0; g < n_group; ++g) {
        float m = 0.0f;
        for (int c = 0; c < group; ++c) { m = std::max(m, std::fabs(x[g*group + c])); }
        const float inv = m > 0.0f ? 127.0f/m : 0.0f;
        int32_t s = 0;
        for (int c = 0; c < group; ++c) {
            const float   v = x[g*group + c]*inv;
            const int32_t q = (int32_t) (v + (v >= 0.0f ? 0.5f : -0.5f));
            xq[g*group + c] = (int8_t) q;
            s += q;
        }
        xs[g]   = m/127.0f;
        xsum[g] = s;
    }

    std::vector<float> out(i1 - i0, 0.0f);
    for (int64_t i = i0; i < i1; i += lanes) {
        const uint8_t * b = base.data()  + i/lanes*n_group*64;
        const uint8_t * s = scale.data() + i/lanes*n_group*lanes;
#ifdef FFN_COARSE_AVX2
        if (coarse_has_avx2) {
            coarse_avx2(out.data() + i - i0, b, s, xq.data(), xs.data(), xsum.data(), n_group);
            continue;
        }
#endif
        coarse_ref(out.data() + i - i0, b, s, xq.data(), xs.data(), xsum.data(), n_group);
    }

    // columns with the largest |x|*size of the correction, by a histogram over the exponent and 3 bits of the mantissa
    std::vector<int32_t> cols;
    const int64_t want = std::min<int64_t>(n_in, std::llround(share*n_in));
    if (want > 0) {
        std::vector<uint16_t> bin(n_in);
        int32_t hist[2048] = { 0 };
        for (int64_t j = 0; j < n_in; ++j) {
            const float v = std::fabs(x[j])*col_norm[j];
            uint32_t u;
            memcpy(&u, &v, 4);
            bin[j] = (u >> 20) & 2047;
            hist[bin[j]]++;
        }
        int b = 2047;
        int64_t n = hist[b];
        while (b > 1 && n + hist[b - 1] <= want) { n += hist[--b]; }
        int64_t extra = want - n; // the next bin is taken in part
        cols.reserve(want + 1);
        for (int64_t j = 0; j < n_in; ++j) {
            if (bin[j] >= b || (bin[j] == b - 1 && bin[j] > 0 && extra-- > 0)) { cols.push_back(j); }
        }
    }
    std::vector<int32_t> acc;
    float   cs   = 0.0f;
    int64_t csum = 0;
    if (!cols.empty()) {
        float cmax = 0.0f;
        for (int32_t j : cols) { cmax = std::max(cmax, std::fabs(x[j])*col_scale[j]); }
        // the sum of 15*|c| over all columns has to fit in 32 bits
        const float lim = std::min(32767.0f, 2147483647.0f/15.0f/(cols.size() + 1));
        cs = cmax > 0.0f ? cmax/lim : 1.0f;
        std::vector<int16_t> c(cols.size() + 1, 0);
        for (size_t k = 0; k < cols.size(); ++k) {
            c[k] = (int16_t) std::lrint(x[cols[k]]*col_scale[cols[k]]/cs);
            csum += c[k];
        }
        if (cols.size()%2) { cols.push_back(cols.back()); }
        acc.assign(i1 - i0, 0);
        // the rows are done in parts that keep acc in the L1 cache
        for (int64_t p0 = i0; p0 < i1; p0 += 4096) {
            const int64_t n = std::min<int64_t>(4096, i1 - p0);
            for (size_t k = 0; k < cols.size(); k += 2) {
                auto col = [&](size_t l) { return corr.data() + (size_t) cols[l]*(n_pad/2) + p0/2; };
#ifdef FFN_COARSE_AVX2
                if (coarse_has_avx2) {
                    if (k + 9 < cols.size()) {
                        for (int64_t o = 0; o < std::min<int64_t>(n/2, 256); o += 64) {
                            __builtin_prefetch(col(k + 8) + o);
                            __builtin_prefetch(col(k + 9) + o);
                        }
                    }
                    corr_avx2(acc.data() + p0 - i0, col(k), col(k + 1), c[k], c[k + 1], n);
                    continue;
                }
#endif
                corr_ref(acc.data() + p0 - i0, col(k), col(k + 1), c[k], c[k + 1], n);
            }
        }
    }

    const float shift = 7.5f*csum;
    for (int64_t i = i0; i < std::min(i1, n_out); ++i) {
        y[i] = out[i - i0]*row_scale[i] + (acc.empty() ? 0.0f : (acc[i - i0] - shift)*(cs*row_corr[i]));
    }
}

std::unique_ptr<llama_ffn_coarse> llama_ffn_coarse::init(const llama_model & model, float share, int n_threads) {
    auto res = std::make_unique<llama_ffn_coarse>();
    size_t size = 0;
    int n_skip = 0;
    for (const auto & layer : model.layers) {
        for (const ggml_tensor * w : { layer.ffn_gate, layer.ffn_up, layer.ffn_down }) {
            if (w == nullptr) {
                continue;
            }
            const bool ok = w->data && w->buffer && ggml_backend_buffer_is_host(w->buffer) && w->ne[2] == 1 && w->ne[0]%llama_coarse_mat::group == 0 &&
                (w->type == GGML_TYPE_F32 || ggml_get_type_traits(w->type)->to_float != nullptr);
            if (!ok) {
                n_skip++;
                continue;
            }
            auto e = std::make_unique<entry>();
            e->share = std::min(1.0f, share);
            e->mat.init(w->ne[0], w->ne[1], [w](int64_t i, float * dst) {
                const void * src = (const char *) w->data + i*w->nb[1];
                if (w->type == GGML_TYPE_F32) {
                    memcpy(dst, src, w->ne[0]*sizeof(float));
                } else {
                    ggml_get_type_traits(w->type)->to_float(src, dst, w->ne[0]);
                }
            }, n_threads);
            size += e->mat.size();
            res->mats[w] = std::move(e);
        }
    }
    if (n_skip > 0) {
        LLAMA_LOG_WARN("%s: %d feed-forward matrices cannot be read or have an unsupported size, they stay as they are\n", __func__, n_skip);
    }
    if (res->mats.empty()) {
        return nullptr;
    }
    LLAMA_LOG_INFO("%s: %d matrices at 2 bits, 4-bit correction for %.1f%% of the inputs, size = %.1f MiB\n",
            __func__, (int) res->mats.size(), 100.0*std::min(1.0f, share), size/1024.0/1024.0);
    return res;
}

ggml_tensor * llama_ffn_coarse::build(ggml_context * ctx, ggml_tensor * w, ggml_tensor * cur) const {
    const auto it = mats.find(w);
    if (it == mats.end() || cur->type != GGML_TYPE_F32 || cur->ne[2] != 1 || cur->ne[3] != 1) {
        return nullptr;
    }
    auto fun = [](ggml_tensor * dst, int ith, int nth, void * userdata) {
        const auto * e = (const entry *) userdata;
        const ggml_tensor * x = dst->src[0];
        for (int64_t i = 0; i < x->ne[1]; ++i) {
            e->mat.compute((const float *) ((const char *) x->data + i*x->nb[1]), (float *) ((char *) dst->data + i*dst->nb[1]), e->share, ith, nth);
        }
    };
    ggml_tensor * args[] = { cur };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], cur->ne[1], 1, 1, args, 1, fun, GGML_N_TASKS_MAX, it->second.get());
}
