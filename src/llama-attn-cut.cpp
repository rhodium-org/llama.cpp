#include "llama-attn-cut.h"

#include "ggml-backend.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define ATTN_CUT_AVX2
#include <immintrin.h>
#endif

// a q8_0 block is a fp16 scale and 32 int8 values
static constexpr int64_t q8_n     = 32;
static constexpr size_t  q8_bytes = 34;

static bool type_ok(ggml_type t) {
    return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0;
}

static float block_scale(const char * b) {
    ggml_fp16_t h;
    memcpy(&h, b, 2);
    return ggml_fp16_to_fp32(h);
}

static float dot_ref(const float * q, const char * k, int64_t n, ggml_type type) {
    float s = 0.0f;
    if (type == GGML_TYPE_F16) {
        for (int64_t i = 0; i < n; ++i) { s += q[i]*ggml_fp16_to_fp32(((const ggml_fp16_t *) k)[i]); }
        return s;
    }
    for (int64_t i = 0; i < n; i += q8_n, k += q8_bytes) {
        float t = 0.0f;
        for (int c = 0; c < q8_n; ++c) { t += q[i + c]*((const int8_t *) k + 2)[c]; }
        s += t*block_scale(k);
    }
    return s;
}

static void mad_ref(float * y, const char * v, float w, int64_t n, ggml_type type) {
    if (type == GGML_TYPE_F16) {
        for (int64_t i = 0; i < n; ++i) { y[i] += w*ggml_fp16_to_fp32(((const ggml_fp16_t *) v)[i]); }
        return;
    }
    for (int64_t i = 0; i < n; i += q8_n, v += q8_bytes) {
        const float t = w*block_scale(v);
        for (int c = 0; c < q8_n; ++c) { y[i + c] += t*((const int8_t *) v + 2)[c]; }
    }
}

#ifdef ATTN_CUT_AVX2
#define ATTN_CUT_TARGET __attribute__((target("avx2,fma,f16c")))

ATTN_CUT_TARGET static inline float hsum(__m256 a) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_movehdup_ps(x)));
}

// n is a multiple of 32
ATTN_CUT_TARGET static float dot_f16(const float * q, const char * k, int64_t n) {
    __m256 s[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t i = 0; i < n; i += 32) {
        for (int j = 0; j < 4; ++j) {
            s[j] = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8*j), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (k + 2*(i + 8*j)))), s[j]);
        }
    }
    return hsum(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])));
}

// the query as int8 blocks: abs values, signs and scales
ATTN_CUT_TARGET static float dot_q8(const int8_t * q, const float * qs, const char * k, int64_t n) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 s = _mm256_setzero_ps();
    for (int64_t b = 0; b < n/q8_n; ++b, k += q8_bytes, q += q8_n) {
        const __m256i vk = _mm256_loadu_si256((const __m256i *) (k + 2));
        const __m256i vq = _mm256_loadu_si256((const __m256i *) q);
        const __m256i p  = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vq, vq), _mm256_sign_epi8(vk, vq)), ones);
        uint16_t h;
        memcpy(&h, k, 2);
        s = _mm256_fmadd_ps(_mm256_set1_ps(qs[b]*_cvtsh_ss(h)), _mm256_cvtepi32_ps(p), s);
    }
    return hsum(s);
}

ATTN_CUT_TARGET static void mad_avx2(float * y, const char * v, float w, int64_t n, ggml_type type) {
    if (type == GGML_TYPE_F16) {
        const __m256 vw = _mm256_set1_ps(w);
        for (int64_t i = 0; i < n; i += 8) {
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (v + 2*i))), _mm256_loadu_ps(y + i)));
        }
        return;
    }
    for (int64_t i = 0; i < n; i += q8_n, v += q8_bytes) {
        uint16_t h;
        memcpy(&h, v, 2);
        const __m256 vw = _mm256_set1_ps(w*_cvtsh_ss(h));
        for (int j = 0; j < 32; j += 8) {
            const __m256 t = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (v + 2 + j))));
            _mm256_storeu_ps(y + i + j, _mm256_fmadd_ps(vw, t, _mm256_loadu_ps(y + i + j)));
        }
    }
}

// s[i] = exp(s[i] - m), returns the sum. Relative error below 1e-6 for the range that matters, 0 under exp(-80)
ATTN_CUT_TARGET static double exp_avx2(float * s, float m, int64_t n) {
    double sum = 0.0;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x  = _mm256_sub_ps(_mm256_loadu_ps(s + i), _mm256_set1_ps(m));
        const __m256 ok = _mm256_cmp_ps(x, _mm256_set1_ps(-80.0f), _CMP_GT_OQ);
        const __m256 k  = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145752f), x);
        r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.42860677e-6f), r);
        __m256 p = _mm256_set1_ps(1.0f/720);
        for (const float c : { 1.0f/120, 1.0f/24, 1.0f/6, 0.5f, 1.0f, 1.0f }) { p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c)); }
        const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
        p = _mm256_and_ps(ok, _mm256_mul_ps(p, _mm256_castsi256_ps(e)));
        _mm256_storeu_ps(s + i, p);
        sum += hsum(p);
    }
    for (; i < n; ++i) { s[i] = std::exp(s[i] - m); sum += s[i]; }
    return sum;
}

static const bool cut_has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#endif

int64_t llama_attn_cut::compute(const float * q, const char * k, const char * v, const ggml_fp16_t * mask, float * out, float * s,
        int64_t n, int64_t n_k, int64_t n_v, size_t nb_k, size_t nb_v, ggml_type type_k, ggml_type type_v, float scale, uint32_t seed, const int32_t * rows) const {
#ifdef ATTN_CUT_AVX2
    const bool simd = cut_has_avx2 && n_k%32 == 0 && n_v%32 == 0 && std::getenv("LLAMA_ATTN_CUT_REF") == nullptr;
#else
    const bool simd = false;
#endif
    std::vector<int8_t> qq;
    std::vector<float>  qs;
    if (simd && type_k == GGML_TYPE_Q8_0) {
        qq.resize(n_k);
        qs.resize(n_k/q8_n);
        for (int64_t b = 0; b < n_k/q8_n; ++b) {
            float m = 0.0f;
            for (int c = 0; c < q8_n; ++c) { m = std::max(m, std::fabs(q[b*q8_n + c])); }
            qs[b] = m/127.0f;
            for (int c = 0; c < q8_n; ++c) { qq[b*q8_n + c] = m > 0.0f ? (int8_t) std::lrint(q[b*q8_n + c]*127.0f/m) : 0; }
        }
    }

    float m = -INFINITY;
    for (int64_t i = 0; i < n; ++i) {
        const float mv = rows && rows[i] < 0 ? -INFINITY : mask ? ggml_fp16_to_fp32(mask[i]) : 0.0f;
        if (mv == -INFINITY) {
            s[i] = -INFINITY;
            continue;
        }
        const char * kr = k + (rows ? rows[i] : i)*nb_k;
#ifdef ATTN_CUT_AVX2
        if (simd) {
            s[i] = (type_k == GGML_TYPE_F16 ? dot_f16(q, kr, n_k) : dot_q8(qq.data(), qs.data(), kr, n_k))*scale + mv;
        } else
#endif
        s[i] = dot_ref(q, kr, n_k, type_k)*scale + mv;
        m = std::max(m, s[i]);
    }

    std::fill(out, out + n_v, 0.0f);
    if (m == -INFINITY) {
        return 0;
    }
    double total = 0.0;
#ifdef ATTN_CUT_AVX2
    if (simd) {
        total = exp_avx2(s, m, n);
    } else
#endif
    for (int64_t i = 0; i < n; ++i) { s[i] = std::exp(s[i] - m); total += s[i]; }

    const float tau  = std::max(0.0f, cut)*(float) total;
    double      kept = 0.0;
    int64_t     n_read = 0;
    uint32_t    rng = seed*2654435761u | 1u;
    auto take = [&](int64_t i, float w) {
        const char * vr = v + (rows ? rows[i] : i)*nb_v;
        kept += w;
        n_read++;
#ifdef ATTN_CUT_AVX2
        if (simd) { mad_avx2(out, vr, w, n_v, type_v); return; }
#endif
        mad_ref(out, vr, w, n_v, type_v);
    };
    // systematic sampling: one random start, then a cell each time the running sum of the small weights passes a multiple
    // of tau. The expected count is the same as with independent draws and the variance is lower.
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    float run = tau*((rng >> 8)*(1.0f/16777216.0f));
    for (int64_t i = 0; i < n; ++i) {
        const float w = s[i];
        if (w >= tau) {
            if (w > 0.0f) { take(i, w); }
        } else if (sample) {
            run += w;
            if (run >= tau) { run -= tau; take(i, tau); }
        }
    }
    if (kept > 0.0) {
        const float inv = (float) (1.0/kept);
        for (int64_t i = 0; i < n_v; ++i) { out[i] *= inv; }
    }
    return n_read;
}

// share of the values that were read, printed at exit with LLAMA_ATTN_CUT_STATS
static struct attn_cut_stats {
    std::atomic<int64_t> n_read{0}, n_all{0};
    const bool on = std::getenv("LLAMA_ATTN_CUT_STATS") != nullptr;
    ~attn_cut_stats() {
        if (on && n_all > 0) { fprintf(stderr, "ATTN_CUT values read %.4f of %.3g\n", (double) n_read/n_all, (double) n_all); }
    }
} stats;

bool llama_attn_cut::on_host(const ggml_tensor * t) {
    const ggml_tensor * b = t->view_src ? t->view_src : t;
    return b->buffer == nullptr || ggml_backend_buffer_is_host(b->buffer);
}

ggml_tensor * llama_attn_cut::build(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, ggml_tensor * kv_rows, float scale) const {
    const bool ok = cut >= 0.0f && q->ne[1] == 1 && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 && q->type == GGML_TYPE_F32 &&
        type_ok(k->type) && type_ok(v->type) && k->nb[0] == ggml_type_size(k->type) && v->nb[0] == ggml_type_size(v->type) &&
        k->ne[0]%q8_n == 0 && v->ne[0]%q8_n == 0 && (mask == nullptr || (mask->type == GGML_TYPE_F16 && mask->ne[2] == 1)) &&
        (kv_rows == nullptr || (kv_rows->type == GGML_TYPE_I32 && kv_rows->ne[1] == 1)) && on_host(k) && on_host(v);
    if (!ok) {
        if (cut >= 0.0f && q->ne[1] == 1 && q->ne[3] == 1 && !warned) {
            warned = true;
            LLAMA_LOG_WARN("%s: the attention cut is not used for a memory of type %s on %s\n", __func__, ggml_type_name(k->type), on_host(k) ? "the CPU" : "another device");
        }
        return nullptr;
    }
    auto fun = [](ggml_tensor * dst, int ith, int nth, void * userdata) {
        const auto * op = (const op_data *) userdata;
        const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
        const ggml_fp16_t * mask = nullptr;
        const int32_t     * rows = nullptr;
        int64_t n = k->ne[1];
        for (int i = 3; i < 5; ++i) { // both are optional and told apart by their type
            const ggml_tensor * t = dst->src[i];
            if (t && t->type == GGML_TYPE_F16) { mask = (const ggml_fp16_t *) t->data; }
            if (t && t->type == GGML_TYPE_I32) { rows = (const int32_t *) t->data; n = t->ne[0]; }
        }
        const int64_t n_head = q->ne[2];
        thread_local std::vector<float> s;
        s.resize(n);
        for (int64_t h = ith; h < n_head; h += nth) {
            const float * qh = (const float *) ((const char *) q->data + h*q->nb[2]);
            uint32_t seed; // changes with the query, the same query gives the same sample
            memcpy(&seed, qh, 4);
            const int64_t r = op->cut->compute(qh,
                (const char *) k->data + h/(n_head/k->ne[2])*k->nb[2], (const char *) v->data + h/(n_head/v->ne[2])*v->nb[2],
                mask, (float *) ((char *) dst->data + h*dst->nb[1]), s.data(),
                n, k->ne[0], v->ne[0], k->nb[1], v->nb[1], k->type, v->type, op->scale, seed + (uint32_t) h, rows);
            if (stats.on) { stats.n_read += r; stats.n_all += n; }
        }
    };
    op_data * op = &ops.emplace(scale, op_data{ this, scale }).first->second;
    std::vector<ggml_tensor *> args = { q, k, v };
    for (ggml_tensor * t : { mask, kv_rows }) { if (t) { args.push_back(t); } }
    // same shape as ggml_flash_attn_ext: [n_v, n_head, 1]
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_F32, v->ne[0], q->ne[2], 1, 1, args.data(), args.size(), fun, GGML_N_TASKS_MAX, op);
    ggml_set_name(res, "attn_cut");
    return res;
}
