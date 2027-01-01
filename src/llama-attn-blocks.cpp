#include "llama-attn-blocks.h"

#include "llama-attn-blocks-card.h"
#include "llama-attn-cut.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#ifdef __SSE2__
#include <emmintrin.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define ATTN_BLOCKS_AVX2
#include <immintrin.h>
#define TARGET __attribute__((target("avx2,fma,f16c")))
#endif

static constexpr int64_t W        = llama_attn_blocks::W;
static constexpr int64_t N_NEWEST = 32;   // cells that are always read
static constexpr int64_t N_PARTS  = 24;   // the blocks are split in this many parts, whatever the number of threads
static constexpr int     G_MAX    = 8;    // heads that are computed together
static constexpr size_t  N_CHATS  = 16;   // chats that are remembered, the one that rested longest is forgotten
static constexpr float   FLOOR    = 0.3f; // chance of blocks without attention, in units of an even spread
static constexpr float   SURE     = 0.05f;
static constexpr float   KEEP     = llama_attn_blocks::KEEP;

// share of the cells that were read, printed at exit with LLAMA_ATTN_BLOCKS_STATS
// tl: implements llama-fork/REQ-0020
static struct attn_blocks_stats {
    std::atomic<int64_t> n_read{0}, n_all{0}, n_led{0}, n_full{0}, n_op{0}, n_step{0}, n_shape{0}, t_us{0};
    std::mutex mutex;
    std::map<std::string, int64_t> where; // device, how often
    const bool on = std::getenv("LLAMA_ATTN_BLOCKS_STATS") != nullptr;
    ~attn_blocks_stats() {
        if (!on || n_op == 0) { return; }
        fprintf(stderr, "ATTN_BLOCKS read %.4f of the cells, %.4f because of words, %lld of %lld in full, on", (double) n_read/n_all, (double) n_led/n_all, (long long) n_full, (long long) n_op);
        for (const auto & w : where) { fprintf(stderr, " %s", w.first.c_str()); }
        fprintf(stderr, "\n");
        if (n_step > 0) { fprintf(stderr, "ATTN_BLOCKS choosing for the card took %.3f ms per token, %lld of %lld needed a new graph\n", 1e-3*t_us/n_step, (long long) n_shape, (long long) n_step); }
    }
} stats;

void llama_attn_blocks::count_step(int64_t t_us, bool new_shape) {
    stats.t_us += t_us;
    stats.n_step++;
    stats.n_shape += new_shape;
}

void llama_attn_blocks::count(const char * device, int64_t n_read, int64_t n_all, int64_t n_led) {
    stats.n_read += n_read;
    stats.n_all  += n_all;
    stats.n_led  += n_read < n_all ? n_led : 0;
    stats.n_full += n_read == n_all;
    stats.n_op++;
    if (stats.on) {
        std::lock_guard<std::mutex> lock(stats.mutex);
        stats.where[device]++;
    }
}

llama_attn_blocks::llama_attn_blocks()  = default;
llama_attn_blocks::~llama_attn_blocks() = default;

// The two loops below run for every layer and key head of every token, on thousands of blocks, so there are versions for four blocks at once

// sum of the values below the limit and number of those at or above it
static void tally(const float * u, int64_t n, float limit, float & sum, int64_t & n_sure) {
    int64_t b = 0;
    sum = 0.0f;
    n_sure = 0;
#ifdef __SSE2__
    const __m128 l = _mm_set1_ps(limit);
    __m128  s[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
    __m128i c = _mm_setzero_si128();
    for (; b + 16 <= n; b += 16) {
        for (int i = 0; i < 4; ++i) {
            const __m128 x = _mm_loadu_ps(u + b + 4*i), below = _mm_cmplt_ps(x, l);
            s[i] = _mm_add_ps(s[i], _mm_and_ps(x, below));
            c    = _mm_sub_epi32(c, _mm_castps_si128(below));
        }
    }
    alignas(16) float   t[4];
    alignas(16) int32_t k[4];
    _mm_store_ps(t, _mm_add_ps(_mm_add_ps(s[0], s[1]), _mm_add_ps(s[2], s[3])));
    _mm_store_si128((__m128i *) k, c);
    sum    = t[0] + t[1] + t[2] + t[3];
    n_sure = b - (k[0] + k[1] + k[2] + k[3]);
#endif
    for (; b < n; ++b) { if (u[b] < limit) { sum += u[b]; } else { n_sure++; } }
}

// systematic sampling: a random start 0 <= run < 1, then a block each time the running sum of the probabilities u*f passes the next
// integer. Blocks at or above the limit are certain and do not count. u[0] belongs to block 1
static void walk(const float * u, int64_t n, float f, float limit, float run, std::vector<llama_attn_blocks::pick> & out) {
    static thread_local std::vector<llama_attn_blocks::pick> taken; // room for all of them, one is written before it is known if it counts
    if (taken.size() < (size_t) n + 1) { taken.resize(n + 1); }
    auto * o = taken.data();
    int64_t b = 0;
#ifdef __SSE2__
    const __m128 vf = _mm_set1_ps(f), l = _mm_set1_ps(limit);
    __m128 r = _mm_set1_ps(run);
    for (; b + 4 <= n; b += 4) {
        const __m128 x = _mm_loadu_ps(u + b), below = _mm_cmplt_ps(x, l), p = _mm_mul_ps(_mm_and_ps(x, below), vf);
        // running sums p0, p0+p1, p0+p1+p2, p0+p1+p2+p3 on top of r, and which of them passed an integer that the one before had not
        __m128 a = _mm_add_ps(p, _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(p), 4)));
        a = _mm_add_ps(r, _mm_add_ps(a, _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(a), 8))));
        const __m128i whole = _mm_cvttps_epi32(a);
        const __m128i same  = _mm_cmpeq_epi32(whole, _mm_slli_si128(whole, 4)); // r is below 1
        const int take = 0xf & ~_mm_movemask_ps(_mm_and_ps(_mm_castsi128_ps(same), below));
        r = _mm_sub_ps(a, _mm_cvtepi32_ps(whole));
        r = _mm_shuffle_ps(r, r, 0xff);
        if (take == 0) { continue; }
        alignas(16) float q[4];
        _mm_store_ps(q, p);
        for (int i = 0; i < 4; ++i) {
            *o = { (int32_t) (b + i + 1), q[i] > 0.0f ? 1.0f/q[i] : 1.0f };
            o += take >> i & 1;
        }
    }
    run = _mm_cvtss_f32(r);
#endif
    for (; b < n; ++b) {
        const bool sure = u[b] >= limit;
        if (!sure) { run += u[b]*f; }
        if (!sure && run < 1.0f) { continue; }
        *o++ = { (int32_t) b + 1, sure ? 1.0f : 1.0f/(u[b]*f) };
        if (!sure) { run -= 1.0f; }
    }
    out.insert(out.end(), taken.data(), o);
}

// tl: implements llama-fork/REQ-0009, llama-fork/REQ-0011
static void draw_blocks(const float * u, int64_t n, double want, float limit, uint32_t seed, std::vector<llama_attn_blocks::pick> & out) {
    out.clear();
    if (n == 0) { return; }
    // block 0 is always taken, the walk numbers the blocks from 1 on
    out.push_back({ 0, 1.0f });
    u++; n--;
    want = std::min(want, (double) n);
    // probability u*f. Those above 1 are certain, which leaves the rest a larger f, which may make more of them certain
    float f = 0.0f;
    while (true) {
        float sum;
        int64_t n_sure;
        tally(u, n, limit, sum, n_sure);
        f = sum > 0.0f && want > n_sure ? (want - n_sure)/sum : 0.0f;
        const float next = f > 0.0f ? 1.0f/f : INFINITY;
        if (!(next < limit)) { break; }
        limit = next;
    }
    seed = seed*2654435761u | 1u;
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    walk(u, n, f, limit, (seed >> 8)*(1.0f/16777216.0f), out);
}

void llama_attn_blocks::draw(const std::vector<float> & u, double want, uint32_t seed, std::vector<pick> & out) {
    draw_blocks(u.data(), u.size(), want, INFINITY, seed, out);
}

int64_t llama_attn_blocks::n_old(int64_t n_cells) { return std::max<int64_t>(0, (n_cells - N_NEWEST)/W); }

// tl: implements llama-fork/REQ-0008, llama-fork/REQ-0009, llama-fork/REQ-0022
void llama_attn_blocks::choose(const float * held, int64_t n_old, int64_t n_cells, uint32_t seed, std::vector<pick> & out, const std::vector<int32_t> * led) const {
    const int64_t n_all = (n_cells + W - 1)/W;
    out.clear();
    if (n_old > 0) {
        const double want = (double) share*n_cells/W - (double) (n_cells - n_old*W)/W - 1.0; // block 0 and the newest are read anyway
        static thread_local std::vector<float> u;
        u.resize(n_old);
        // attention may move on to the next block, and blocks that held this much of a head's attention are read for certain, even if
        // that is more than the share
        constexpr float CERTAIN = 1e6f;
        const float floor = FLOOR/n_old;
        float * x = u.data();
        x[0] = 0.0f;
        int64_t b = 1;
#ifdef __SSE2__
        const __m128 vfloor = _mm_set1_ps(floor), sure = _mm_set1_ps(SURE), certain = _mm_set1_ps(CERTAIN);
        for (; b + 4 <= n_old; b += 4) {
            const __m128 h = _mm_max_ps(_mm_loadu_ps(held + b), _mm_loadu_ps(held + b - 1)), is = _mm_cmpge_ps(h, sure);
            _mm_storeu_ps(x + b, _mm_or_ps(_mm_and_ps(is, certain), _mm_andnot_ps(is, _mm_add_ps(h, vfloor))));
        }
#endif
        for (; b < n_old; ++b) {
            const float h = held[b] > held[b - 1] ? held[b] : held[b - 1];
            x[b] = h >= SURE ? CERTAIN : h + floor;
        }
        if (led) { for (int32_t i : *led) { if (i > 0 && i < n_old) { x[i] = CERTAIN; } } }
        float sum;
        int64_t n_sure;
        tally(x, n_old, CERTAIN, sum, n_sure);
        draw_blocks(x, n_old, std::max(want, n_sure + 1.0), CERTAIN, seed, out);
    }
    for (int64_t b = n_old; b < n_all; ++b) { out.push_back({ (int32_t) b, 1.0f }); }
}

int64_t llama_attn_blocks::most_words(int64_t n_cells) const { return std::min<int64_t>(n_words, (int64_t) (share*n_cells/W/8)); }

// tl: implements llama-fork/REQ-0030
void llama_attn_blocks::look_up(const llama_kv_cache_context * kv, bool use_rows, const llama_token * tokens) const {
    led.clear();
    std::vector<llama_kv_chat> now;
    if (n_words <= 0 || share >= 1.0f || !kv || !kv->get_chats(use_rows, now)) { return; }
    static_assert(llama_attn_words::W == W, "other blocks");
    const int64_t t_start = ggml_time_us();
    use_rows = use_rows && kv->get_n_kv_rows() > 0;
    led.resize(now.size());
    std::vector<int32_t> found;
    for (size_t i = 0; i < now.size(); ++i) {
        const auto & n = now[i];
        const int64_t old = n_old(n.n_cells);
        index.follow(kv, use_rows, n.seq_id, n.n_cells, n.n_edits, tokens ? tokens + i : nullptr, 1).find(N_NEW, 1, old, most_words(n.n_cells), found);
        for (int32_t b : found) {
            if (led[i].empty() || led[i].back() < b) { led[i].push_back(b); }
            if (b + 1 < old) { led[i].push_back(b + 1); }
        }
    }
    stats.t_us += ggml_time_us() - t_start; // part of choosing
}

// one op as seen by the kernels
struct view {
    const char * k, * v;
    size_t k_cell, v_cell;    // bytes from one cell to the next
    const ggml_fp16_t * mask; // can be nullptr
    const int32_t * rows;     // nullptr, or the cache row of every cell, negative = no cell
    int64_t dk, dv, n_vis;
    ggml_type type;
    float scale;
};

// running softmax sums of one head over one part: maximum, sum of weights, weighted sum of the values
struct sums { float m, s; float * o; };

// (maximum used, sum of exp(score - maximum)) of a block, without its sampling weight
using mass = float[2];

static inline int64_t row(const view & a, int64_t c) { return a.rows ? std::max(a.rows[c], 0) : c; }
static inline float mask_of(const view & a, int64_t c) { return a.rows && a.rows[c] < 0 ? -INFINITY : a.mask ? ggml_fp16_to_fp32(a.mask[c]) : 0.0f; }

static void part_ref(const view & a, const float * q, int g, const llama_attn_blocks::pick * p, int64_t np, sums * r, mass ** b) {
    const auto to_float = ggml_get_type_traits(a.type)->to_float;
    std::vector<float> x(std::max(a.dk, a.dv));
    float s[G_MAX][W];
    for (int64_t ip = 0; ip < np; ++ip) {
        const int64_t c0 = p[ip].block*W, nc = std::min(W, a.n_vis - c0);
        for (int64_t c = 0; c < nc; ++c) {
            to_float(a.k + row(a, c0 + c)*a.k_cell, x.data(), a.dk);
            const float m = mask_of(a, c0 + c);
            for (int h = 0; h < g; ++h) {
                float t = 0.0f;
                for (int64_t i = 0; i < a.dk; ++i) { t += q[h*a.dk + i]*x[i]; }
                s[h][c] = t*a.scale + m;
            }
        }
        for (int h = 0; h < g; ++h) {
            const float mx = *std::max_element(s[h], s[h] + nc);
            if (mx > r[h].m) {
                const float f = std::exp(r[h].m - mx);
                for (int64_t i = 0; i < a.dv; ++i) { r[h].o[i] *= f; }
                r[h].s *= f;
                r[h].m = mx;
            }
            float t = 0.0f;
            for (int64_t c = 0; c < nc; ++c) { s[h][c] = s[h][c] == -INFINITY ? 0.0f : std::exp(s[h][c] - r[h].m); t += s[h][c]; }
            b[h][p[ip].block][0] = r[h].m;
            b[h][p[ip].block][1] = t;
            r[h].s += t*p[ip].weight;
        }
        for (int64_t c = 0; c < nc; ++c) {
            to_float(a.v + row(a, c0 + c)*a.v_cell, x.data(), a.dv);
            for (int h = 0; h < g; ++h) { for (int64_t i = 0; i < a.dv; ++i) { r[h].o[i] += s[h][c]*p[ip].weight*x[i]; } }
        }
    }
}

#ifdef ATTN_BLOCKS_AVX2
TARGET static inline float hsum(__m256 a) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_movehdup_ps(x)));
}

// 8 values of a row from place j on
struct row_f16 {
    TARGET static inline __m256 get(const char * p, int64_t j) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (p + 2*j))); }
};
struct row_q8_0 { // blocks of a fp16 scale and 32 int8 values
    TARGET static inline __m256 get(const char * p, int64_t j) {
        p += j/32*34;
        uint16_t d;
        memcpy(&d, p, 2);
        return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (p + 2 + j%32)))), _mm256_set1_ps(_cvtsh_ss(d)));
    }
};

// exp(x) for x <= 0, 0 below -80
TARGET static inline __m256 vexp(__m256 x) {
    const __m256 ok = _mm256_cmp_ps(x, _mm256_set1_ps(-80.0f), _CMP_GT_OQ);
    const __m256 k  = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145752f), x);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.42860677e-6f), r);
    __m256 p = _mm256_set1_ps(1.0f/720);
    for (const float c : { 1.0f/120, 1.0f/24, 1.0f/6, 0.5f, 1.0f, 1.0f }) { p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c)); }
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(ok, _mm256_mul_ps(p, _mm256_castsi256_ps(e)));
}

// G heads at once, dk and dv are multiples of 32
template<class R, int G>
TARGET static void part_avx2(const view & a, const float * q, const llama_attn_blocks::pick * p, int64_t np, sums * r, mass ** b) {
    alignas(32) float s[G][W], m[W];
    for (int64_t ip = 0; ip < np; ++ip) {
        const int64_t c0 = p[ip].block*W, nc = std::min(W, a.n_vis - c0);
        for (int64_t c = 0; c < nc; ++c) {
            const char * k = a.k + row(a, c0 + c)*a.k_cell;
            __m256 t[G][2];
            for (auto & x : t) { x[0] = x[1] = _mm256_setzero_ps(); }
            for (int64_t j = 0; j < a.dk; j += 16) {
                const __m256 x = R::get(k, j), y = R::get(k, j + 8);
                for (int h = 0; h < G; ++h) {
                    t[h][0] = _mm256_fmadd_ps(x, _mm256_loadu_ps(q + h*a.dk + j),     t[h][0]);
                    t[h][1] = _mm256_fmadd_ps(y, _mm256_loadu_ps(q + h*a.dk + j + 8), t[h][1]);
                }
            }
            m[c] = a.rows && a.rows[c0 + c] < 0 ? -INFINITY : a.mask ? _cvtsh_ss(a.mask[c0 + c]) : 0.0f;
            for (int h = 0; h < G; ++h) { s[h][c] = hsum(_mm256_add_ps(t[h][0], t[h][1]))*a.scale + m[c]; }
        }
        const float w = p[ip].weight;
        for (int h = 0; h < G; ++h) {
            for (int64_t c = nc; c < W; ++c) { s[h][c] = -INFINITY; }
            const float mx = *std::max_element(s[h], s[h] + W);
            float * o = r[h].o;
            if (mx > r[h].m) {
                const float f = std::exp(r[h].m - mx);
                for (int64_t i = 0; i < a.dv; ++i) { o[i] *= f; }
                r[h].s *= f;
                r[h].m = mx;
            }
            const __m256 vm = _mm256_set1_ps(r[h].m == -INFINITY ? 0.0f : r[h].m), vw = _mm256_set1_ps(w);
            __m256 t = _mm256_setzero_ps();
            for (int64_t c = 0; c < W; c += 8) {
                const __m256 e = vexp(_mm256_sub_ps(_mm256_load_ps(s[h] + c), vm));
                t = _mm256_add_ps(t, e);
                _mm256_store_ps(s[h] + c, _mm256_mul_ps(e, vw));
            }
            const float sum = hsum(t);
            b[h][p[ip].block][0] = r[h].m;
            b[h][p[ip].block][1] = sum;
            r[h].s += sum*w;
        }
        int64_t c = 0;
        for (; c + 4 <= nc; c += 4) {
            const char * v[4];
            for (int i = 0; i < 4; ++i) { v[i] = a.v + row(a, c0 + c + i)*a.v_cell; }
            for (int64_t j = 0; j < a.dv; j += 8) {
                const __m256 x0 = R::get(v[0], j), x1 = R::get(v[1], j), x2 = R::get(v[2], j), x3 = R::get(v[3], j);
                for (int h = 0; h < G; ++h) {
                    __m256 y = _mm256_loadu_ps(r[h].o + j);
                    y = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(s[h] + c),     y);
                    y = _mm256_fmadd_ps(x1, _mm256_broadcast_ss(s[h] + c + 1), y);
                    y = _mm256_fmadd_ps(x2, _mm256_broadcast_ss(s[h] + c + 2), y);
                    y = _mm256_fmadd_ps(x3, _mm256_broadcast_ss(s[h] + c + 3), y);
                    _mm256_storeu_ps(r[h].o + j, y);
                }
            }
        }
        for (; c < nc; ++c) {
            const char * v = a.v + row(a, c0 + c)*a.v_cell;
            for (int64_t j = 0; j < a.dv; j += 8) {
                const __m256 x = R::get(v, j);
                for (int h = 0; h < G; ++h) { _mm256_storeu_ps(r[h].o + j, _mm256_fmadd_ps(x, _mm256_broadcast_ss(s[h] + c), _mm256_loadu_ps(r[h].o + j))); }
            }
        }
    }
}

template<class R>
static void part_avx2(const view & a, const float * q, int g, const llama_attn_blocks::pick * p, int64_t np, sums * r, mass ** b) {
    switch (g) {
        case 1: return part_avx2<R, 1>(a, q, p, np, r, b);
        case 2: return part_avx2<R, 2>(a, q, p, np, r, b);
        case 3: return part_avx2<R, 3>(a, q, p, np, r, b);
        case 4: return part_avx2<R, 4>(a, q, p, np, r, b);
        case 5: return part_avx2<R, 5>(a, q, p, np, r, b);
        case 6: return part_avx2<R, 6>(a, q, p, np, r, b);
        case 7: return part_avx2<R, 7>(a, q, p, np, r, b);
        case 8: return part_avx2<R, 8>(a, q, p, np, r, b);
        default: GGML_ABORT("too many heads");
    }
}

static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#endif

static void part(const view & a, const float * q, int g, const llama_attn_blocks::pick * p, int64_t np, sums * r, mass ** b) {
#ifdef ATTN_BLOCKS_AVX2
    static const bool ref = std::getenv("LLAMA_ATTN_BLOCKS_REF") != nullptr;
    if (has_avx2 && !ref) {
        return a.type == GGML_TYPE_F16 ? part_avx2<row_f16>(a, q, g, p, np, r, b) : part_avx2<row_q8_0>(a, q, g, p, np, r, b);
    }
#endif
    part_ref(a, q, g, p, np, r, b);
}

// the cells this token may look at: the whole cache, or a list of its rows
// tl: implements llama-fork/REQ-0006
struct cells {
    const char * k; // keys of the cache of this chat
    size_t       k_cell;
    const ggml_fp16_t * mask = nullptr;
    const int32_t     * rows = nullptr;
    int64_t n;     // length of the list
    int64_t n_vis; // up to the last one that is visible

    // of chat i of this step, the optional sources are told apart by their type
    cells(const ggml_tensor * k, const ggml_tensor * a, const ggml_tensor * b, int64_t i) :
        k((const char *) k->data + (k->ne[3] > 1 ? i*k->nb[3] : 0)), k_cell(k->nb[1]), n(k->ne[1]) {
        for (const ggml_tensor * t : { a, b }) {
            if (t && t->type == GGML_TYPE_F16) { mask = (const ggml_fp16_t *) ((const char *) t->data + (t->ne[3] > 1 ? i*t->nb[3] : 0)); }
            if (t && t->type == GGML_TYPE_I32) { rows = (const int32_t *) ((const char *) t->data + i*t->nb[1]); n = t->ne[0]; }
        }
        for (n_vis = n; n_vis > 0; --n_vis) {
            if (!(rows && rows[n_vis - 1] < 0) && !(mask && ggml_fp16_to_fp32(mask[n_vis - 1]) == -INFINITY)) { break; }
        }
    }

    // fingerprint of the keys up to i: the newest 16 and 16 spread over the rest. One or two would not do: in the first layer
    // a key only depends on its token and its place, so other chats have equal ones
    uint32_t hash(int64_t i) const {
        uint32_t h = 2166136261u;
        for (int64_t j = 0; j < 32; ++j) {
            const int64_t c = j < 16 ? i*j/16 : std::max<int64_t>(0, i - (j - 16));
            const int64_t r = rows ? std::max(rows[c], 0) : c;
            const uint8_t * p = (const uint8_t *) k + r*k_cell;
            for (int b = 0; b < 64; ++b) { h = (h ^ p[b])*16777619u; }
        }
        return h;
    }
};

// one cell more than the last token saw, and the same keys as far as that can be checked cheaply
// tl: implements llama-fork/REQ-0010
static bool continues(const llama_attn_blocks::chat & l, const cells & c) {
    return l.n_vis > 0 && c.n_vis == l.n_vis + 1 && l.print == c.hash(l.n_vis - 1);
}

static int64_t n_blocks(int64_t n) { return (n + W - 1)/W; }

// whose memory belongs to these cells and which blocks to read, every thread comes to the same answer.
// taken: the memories of the other chats of this step
// tl: implements llama-fork/REQ-0007, llama-fork/REQ-0008, llama-fork/REQ-0021
static void choose(const llama_attn_blocks::layer & l, const float * q, int64_t dk, int64_t n_head, int64_t n_kv_head, const cells & c, const std::vector<llama_attn_blocks::plan> & taken, size_t n_taken, llama_attn_blocks::plan & res) {
    // n_taken is also the number of this chat in the step
    const int64_t g = n_head/n_kv_head, n_old = llama_attn_blocks::n_old(c.n_vis);
    res.known = -1;
    for (size_t i = 0; i < l.chats.size() && res.known < 0; ++i) {
        // two chats that are still the same each need their own memory
        const bool free = std::none_of(taken.begin(), taken.begin() + n_taken, [&](const auto & t) { return t.known == (int) i; });
        if (free && continues(l.chats[i], c)) { res.known = i; }
    }
    const bool some = l.self->share < 1.0f && res.known >= 0 && n_old >= llama_attn_blocks::N_MIN && n_old <= l.chats[res.known].n_mem;
    res.picks.resize(n_kv_head);
    std::vector<float> u;
    for (int64_t kv = 0; kv < n_kv_head; ++kv) {
        uint32_t seed = 0; // changes with the query, the same query gives the same blocks
        u.clear();
        if (some) {
            const auto & known = l.chats[res.known];
            u.assign(n_old, 0.0f);
            for (int64_t h = kv*g; h < (kv + 1)*g; ++h) {
                const float * m = known.mem.data() + h*known.n_mem;
                for (int64_t b = 0; b < n_old; ++b) { u[b] = std::max(u[b], m[b]); }
            }
            memcpy(&seed, q + kv*g*dk, 4);
        }
        l.self->choose(u.data(), u.size(), c.n_vis, seed + (uint32_t) kv, res.picks[kv], l.self->get_led(n_taken));
    }
}

// numbers in the partial results of one chat: [head][part] m, s, o[dv], then [head][block] mass
static int64_t n_partial(int64_t n_head, int64_t dv, int64_t nb) { return n_head*(N_PARTS*(2 + dv) + 2*nb); }

static void op_read(ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto & l = *(llama_attn_blocks::layer *) userdata;
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const int64_t n_head = q->ne[2], n_kv_head = k->ne[2], g = n_head/n_kv_head, dk = k->ne[0], dv = v->ne[0], n_chats = q->ne[3];

    thread_local std::vector<llama_attn_blocks::plan> plans;
    plans.resize(n_chats);
    for (int64_t i = 0; i < n_chats; ++i) {
        const cells c(k, dst->src[3], dst->src[4], i);
        choose(l, (const float *) ((const char *) q->data + i*q->nb[3]), dk, n_head, n_kv_head, c, plans, i, plans[i]);
        if (ith == 0) {
            const int64_t n_all = (c.n_vis + W - 1)/W*n_kv_head;
            int64_t n_read = 0;
            for (auto & p : plans[i].picks) { n_read += p.size(); }
            const auto * led = l.self->get_led(i);
            llama_attn_blocks::count("CPU", n_read, n_all, led ? led->size()*n_kv_head : 0);
        }
    }
    if (ith == 0) { l.plans = plans; } // read by the next op
    for (int64_t ic = 0; ic < n_chats; ++ic) {
        const cells c(k, dst->src[3], dst->src[4], ic);
        const int64_t nb = n_blocks(c.n);
        float * parts  = (float *) dst->data + ic*n_partial(n_head, dv, nb);
        mass  * masses = (mass *) (parts + n_head*N_PARTS*(2 + dv));
        const char * qc = (const char *) q->data + ic*q->nb[3];
        const char * vc = (const char *) v->data + (v->ne[3] > 1 ? ic*v->nb[3] : 0);
        for (int64_t ip = ith; ip < N_PARTS; ip += nth) {
            for (int64_t kv = 0; kv < n_kv_head; ++kv) {
                const auto & p = plans[ic].picks[kv];
                const int64_t i0 = p.size()*ip/N_PARTS, i1 = p.size()*(ip + 1)/N_PARTS;
                const view a = { c.k + kv*k->nb[2], vc + kv*v->nb[2], k->nb[1], v->nb[1], c.mask, c.rows, dk, dv, c.n_vis, k->type, l.scale };
                for (int64_t h0 = 0; h0 < g; h0 += G_MAX) {
                    const int ng = std::min<int64_t>(G_MAX, g - h0);
                    sums   r[G_MAX];
                    mass * b[G_MAX];
                    for (int i = 0; i < ng; ++i) {
                        const int64_t h = kv*g + h0 + i;
                        r[i] = { -INFINITY, 0.0f, parts + (h*N_PARTS + ip)*(2 + dv) + 2 };
                        std::fill(r[i].o, r[i].o + dv, 0.0f);
                        b[i] = masses + h*nb;
                    }
                    // the queries of the heads are neighbours, checked in build
                    part(a, (const float *) (qc + (kv*g + h0)*q->nb[2]), ng, p.data() + i0, i1 - i0, r, b);
                    for (int i = 0; i < ng; ++i) { r[i].o[-2] = r[i].m; r[i].o[-1] = r[i].s; }
                }
            }
        }
    }
}

// adds up the parts and remembers where the attention of each chat was
static void op_sum(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) { return; }
    auto & l = *(llama_attn_blocks::layer *) userdata;
    const ggml_tensor * p = dst->src[0], * k = dst->src[1];
    const int64_t n_head = dst->ne[1], dv = dst->ne[0], n_chats = dst->ne[3], g = n_head/k->ne[2];
    l.step++;
    for (int64_t ic = 0; ic < n_chats; ++ic) { if (l.plans[ic].known >= 0) { l.chats[l.plans[ic].known].used = l.step; } }
    for (int64_t ic = 0; ic < n_chats; ++ic) {
        const cells c(k, dst->src[2], dst->src[3], ic);
        const int64_t nb = n_blocks(c.n);
        const bool go_on = l.plans[ic].known >= 0;
        if (!go_on) { // a new chat takes a new memory, or the one that rested longest
            if (l.chats.size() < std::max<size_t>(N_CHATS, n_chats)) { l.chats.emplace_back(); l.plans[ic].known = l.chats.size() - 1; }
            else { l.plans[ic].known = std::min_element(l.chats.begin(), l.chats.end(), [](const auto & a, const auto & b) { return a.used < b.used; }) - l.chats.begin(); }
            l.chats[l.plans[ic].known] = {};
            l.chats[l.plans[ic].known].used = l.step;
        }
        auto & chat = l.chats[l.plans[ic].known];
        const float * parts = (const float *) p->data + ic*n_partial(n_head, dv, nb);
        const mass  * masses = (const mass *) (parts + n_head*N_PARTS*(2 + dv));
        if (chat.n_mem < nb) { // keeps what was measured
            std::vector<float> mem(n_head*nb, 0.0f);
            for (int64_t h = 0; h < n_head && chat.n_mem > 0; ++h) { std::copy_n(chat.mem.data() + h*chat.n_mem, chat.n_mem, mem.data() + h*nb); }
            chat.mem.swap(mem);
            chat.n_mem = nb;
        }
        for (int64_t h = 0; h < n_head; ++h) {
            const float * a = parts + h*N_PARTS*(2 + dv);
            float * o = (float *) ((char *) dst->data + ic*dst->nb[3] + h*dst->nb[1]);
            std::fill(o, o + dv, 0.0f);
            float m = -INFINITY, s = 0.0f;
            for (int64_t i = 0; i < N_PARTS; ++i) { m = std::max(m, a[i*(2 + dv)]); }
            if (m == -INFINITY) { continue; }
            for (int64_t i = 0; i < N_PARTS; ++i) {
                const float * x = a + i*(2 + dv);
                if (x[0] == -INFINITY) { continue; }
                const float f = std::exp(x[0] - m);
                s += f*x[1];
                for (int64_t j = 0; j < dv; ++j) { o[j] += f*x[2 + j]; }
            }
            for (int64_t j = 0; j < dv; ++j) { o[j] /= s; }
            for (const auto & b : l.plans[ic].picks[h/g]) {
                const mass & x = masses[h*nb + b.block];
                float & y = chat.mem[h*chat.n_mem + b.block];
                y = std::max(x[1] > 0.0f ? x[1]*std::exp(x[0] - m)/s : 0.0f, go_on ? KEEP*y : 0.0f);
            }
        }
        chat.n_vis = c.n_vis;
        chat.print = c.n_vis > 0 ? c.hash(c.n_vis - 1) : 0;
    }
}

// tl: implements llama-fork/REQ-0003
ggml_tensor * llama_attn_blocks::build(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, ggml_tensor * kv_rows, float scale, int il) const {
    const bool ok = share > 0.0f && q->ne[1] == 1 && (k->ne[3] == 1 || k->ne[3] == q->ne[3]) && v->ne[3] == k->ne[3] && q->type == GGML_TYPE_F32 &&
        (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0) && v->type == k->type && k->ne[2] == v->ne[2] && q->ne[2]%k->ne[2] == 0 &&
        k->nb[0] == ggml_type_size(k->type) && v->nb[0] == ggml_type_size(v->type) && k->ne[0]%32 == 0 && v->ne[0]%32 == 0 &&
        q->nb[0] == sizeof(float) && q->nb[2] == q->ne[0]*sizeof(float) &&
        (mask == nullptr || (mask->type == GGML_TYPE_F16 && mask->ne[1] == 1 && mask->ne[2] == 1 && (mask->ne[3] == 1 || mask->ne[3] == q->ne[3]))) &&
        (q->ne[3] == 1 || k->ne[3] > 1 || kv_rows) && // several chats: each with its own cache or its own list
        (kv_rows == nullptr || (kv_rows->type == GGML_TYPE_I32 && kv_rows->ne[1] == q->ne[3])) && llama_attn_cut::on_host(k) && llama_attn_cut::on_host(v);
    if (!ok) {
        if (share > 0.0f && q->ne[1] == 1 && !warned) {
            warned = true;
            LLAMA_LOG_WARN("%s: attention blocks are not used for a memory of type %s on %s\n", __func__, ggml_type_name(k->type), llama_attn_cut::on_host(k) ? "the CPU" : "another device");
        }
        return nullptr;
    }
    layer & l = layers[il];
    l.self  = this;
    l.scale = scale;
    const int64_t nb = n_blocks(kv_rows ? kv_rows->ne[0] : k->ne[1]);
    std::vector<ggml_tensor *> read = { q, k, v }, sum = { nullptr, k };
    for (ggml_tensor * t : { mask, kv_rows }) { if (t) { read.push_back(t); sum.push_back(t); } }
    sum[0] = ggml_custom_4d(ctx, GGML_TYPE_F32, n_partial(q->ne[2], v->ne[0], nb), q->ne[3], 1, 1, read.data(), read.size(), op_read, GGML_N_TASKS_MAX, &l);
    // same shape as ggml_flash_attn_ext: [n_v, n_head, 1, chats]
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_F32, v->ne[0], q->ne[2], 1, q->ne[3], sum.data(), sum.size(), op_sum, 1, &l);
    ggml_set_name(res, "attn_blocks");
    return res;
}
