#include "llama-output-elim.h"

#include "llama-impl.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <thread>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define OUTPUT_ELIM_AVX2
#include <immintrin.h>
#endif

// acc[i] += sum_k c[k]*col[k][i] for 8 columns, n is a multiple of 16
static void add_cols_ref(int32_t * acc, const int8_t * const * col, const int16_t * c, int64_t n) {
    for (int k = 0; k < 8; ++k) {
        for (int64_t i = 0; i < n; ++i) {
            acc[i] += (int32_t) c[k]*col[k][i];
        }
    }
}

static float dot_ref(const float * a, const float * b, int64_t n) {
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        s += a[i]*b[i];
    }
    return s;
}

#ifdef OUTPUT_ELIM_AVX2
__attribute__((target("avx2")))
static void add_cols_avx2(int32_t * acc, const int8_t * const * col, const int16_t * c, int64_t n) {
    __m256i cc[4];
    for (int k = 0; k < 4; ++k) {
        cc[k] = _mm256_set1_epi32((int32_t) (((uint32_t) (uint16_t) c[2*k + 1] << 16) | (uint16_t) c[2*k]));
    }
    for (int64_t i = 0; i < n; i += 16) {
        __m256i lo = _mm256_loadu_si256((const __m256i *) (acc + i));
        __m256i hi = _mm256_loadu_si256((const __m256i *) (acc + i + 8));
        for (int k = 0; k < 4; ++k) {
            const __m128i a = _mm_loadu_si128((const __m128i *) (col[2*k]     + i));
            const __m128i b = _mm_loadu_si128((const __m128i *) (col[2*k + 1] + i));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_unpacklo_epi8(a, b)), cc[k]));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_unpackhi_epi8(a, b)), cc[k]));
        }
        _mm256_storeu_si256((__m256i *) (acc + i),     lo);
        _mm256_storeu_si256((__m256i *) (acc + i + 8), hi);
    }
}

__attribute__((target("avx2,fma")))
static float dot_avx2(const float * a, const float * b, int64_t n) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    float t[8];
    _mm256_storeu_ps(t, _mm256_add_ps(s0, s1));
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7] + dot_ref(a + i, b + i, n - i);
}

static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif

static void add_cols(int32_t * acc, const int8_t * const * col, const int16_t * c, int64_t n) {
#ifdef OUTPUT_ELIM_AVX2
    if (has_avx2) {
        add_cols_avx2(acc, col, c, n);
        return;
    }
#endif
    add_cols_ref(acc, col, c, n);
}

static float dot(const float * a, const float * b, int64_t n) {
#ifdef OUTPUT_ELIM_AVX2
    if (has_avx2) {
        return dot_avx2(a, b, n);
    }
#endif
    return dot_ref(a, b, n);
}

static void read_row(const ggml_tensor * w, int64_t i, float * dst) {
    const void * src = (const char *) w->data + i*w->nb[1];
    if (w->type == GGML_TYPE_F32) {
        memcpy(dst, src, w->ne[0]*sizeof(float));
    } else {
        ggml_get_type_traits(w->type)->to_float(src, dst, w->ne[0]);
    }
}

std::unique_ptr<llama_output_elim> llama_output_elim::init(
        const ggml_tensor * weight, const ggml_tensor * same, int32_t n_coords, float optimism, int n_threads) {
    // a repacked or device weight has no readable rows
    auto readable = [](const ggml_tensor * t) {
        return t && t->data && t->buffer && ggml_backend_buffer_is_host(t->buffer) &&
            (t->type == GGML_TYPE_F32 || ggml_get_type_traits(t->type)->to_float != nullptr);
    };
    const ggml_tensor * w = readable(weight) ? weight : readable(same) ? same : nullptr;
    if (w == nullptr) {
        LLAMA_LOG_WARN("%s: the output matrix is not readable from host memory, computing all logits\n", __func__);
        return nullptr;
    }

    auto res = std::make_unique<llama_output_elim>();

    const int64_t n_embd  = w->ne[0];
    const int64_t n_vocab = w->ne[1];

    res->w        = w;
    res->optimism = optimism;
    res->n_embd   = n_embd;
    res->n_vocab  = n_vocab;
    res->n_coords = std::min<int64_t>(GGML_PAD(std::min(n_coords, 1024), 8), n_embd/16*8);
    res->stride   = (n_vocab + n_chunks*block - 1)/(n_chunks*block)*block;
    if (res->n_coords < 8) {
        LLAMA_LOG_WARN("%s: n_embd = %d is too small, computing all logits\n", __func__, (int) n_embd);
        return nullptr;
    }

    auto parallel = [&](auto && fn) {
        std::vector<std::thread> workers;
        for (int ith = 0; ith < n_threads; ++ith) {
            workers.emplace_back([&, ith]() { fn(ith, n_vocab*ith/n_threads, n_vocab*(ith + 1)/n_threads); });
        }
        for (auto & t : workers) {
            t.join();
        }
    };

    n_threads = std::max(1, n_threads);
    std::vector<std::vector<double>> sum(n_threads), sq(n_threads);
    std::vector<std::vector<float>>  lo(n_threads), hi(n_threads);
    parallel([&](int ith, int64_t i0, int64_t i1) {
        std::vector<float> row(n_embd);
        sum[ith].assign(n_embd, 0.0); sq[ith].assign(n_embd, 0.0);
        lo[ith].assign(n_embd, INFINITY); hi[ith].assign(n_embd, -INFINITY);
        for (int64_t i = i0; i < i1; ++i) {
            read_row(w, i, row.data());
            for (int64_t j = 0; j < n_embd; ++j) {
                sum[ith][j] += row[j];
                sq [ith][j] += (double) row[j]*row[j];
                lo [ith][j]  = std::min(lo[ith][j], row[j]);
                hi [ith][j]  = std::max(hi[ith][j], row[j]);
            }
        }
    });

    // the values are centered: that shifts all scores equally and leaves more of the int8 range
    std::vector<float> center(n_embd);
    res->scale.resize(n_embd);
    res->sd.resize(n_embd);
    for (int64_t j = 0; j < n_embd; ++j) {
        double s = 0.0, s2 = 0.0;
        float  a = INFINITY, b = -INFINITY;
        for (int ith = 0; ith < n_threads; ++ith) {
            s += sum[ith][j]; s2 += sq[ith][j];
            a = std::min(a, lo[ith][j]); b = std::max(b, hi[ith][j]);
        }
        center[j]     = 0.5f*(a + b);
        res->scale[j] = std::max((b - a)/254.0f, 1e-20f);
        res->sd[j]    = sqrt(std::max(0.0, s2/n_vocab - (s/n_vocab)*(s/n_vocab)));
    }

    res->q.assign(n_chunks*n_embd*res->stride, 0);
    parallel([&](int, int64_t i0, int64_t i1) {
        std::vector<float> row(n_embd);
        for (int64_t i = i0; i < i1; ++i) {
            read_row(w, i, row.data());
            const int64_t ib    = i/block;
            const int64_t chunk = ib%n_chunks;
            const int64_t pos   = ib/n_chunks*block + i%block;
            for (int64_t j = 0; j < n_embd; ++j) {
                const float v = std::round((row[j] - center[j])/res->scale[j]);
                res->q[(chunk*n_embd + j)*res->stride + pos] = (int8_t) std::max(-127.0f, std::min(127.0f, v));
            }
        }
    });

    LLAMA_LOG_INFO("%s: scoring %d of %d coordinates first, index = %.1f MiB\n",
            __func__, res->n_coords, (int) n_embd, res->size()/1024.0/1024.0);

    return res;
}

void llama_output_elim::compute(const float * h, float * logits, int ith, int nth) const {
    run(h, logits, true, ith, nth);
}

void llama_output_elim::score(const float * h, float * scores, int ith, int nth) const {
    run(h, scores, false, ith, nth);
}

// exact = false stops after the scores of the second round and writes them in logit units, up to a common shift
void llama_output_elim::run(const float * h, float * logits, bool exact, int ith, int nth) const {
    // coordinates ordered by how much they can separate tokens, all threads get the same order
    std::vector<float>   weight(n_embd);
    std::vector<int32_t> order(n_embd);
    std::iota(order.begin(), order.end(), 0);
    for (int64_t j = 0; j < n_embd; ++j) {
        weight[j] = std::fabs(h[j])*sd[j];
    }
    const int m = n_coords;
    auto by_weight = [&](int32_t a, int32_t b) { return weight[a] != weight[b] ? weight[a] > weight[b] : a < b; };
    std::nth_element(order.begin(), order.begin() + 2*m - 1, order.end(), by_weight);
    std::nth_element(order.begin(), order.begin() + m - 1, order.begin() + 2*m, by_weight);

    // 127*2*1024*8191 fits in int32
    float cmax = 1e-30f;
    for (int k = 0; k < 2*m; ++k) {
        cmax = std::max(cmax, std::fabs(h[order[k]]*scale[order[k]]));
    }
    std::vector<int16_t> c(2*m);
    for (int k = 0; k < 2*m; ++k) {
        c[k] = (int16_t) std::lround(h[order[k]]*scale[order[k]]/cmax*8191.0f);
    }

    std::vector<int32_t> acc(stride);
    std::vector<int32_t> tmp;
    std::vector<int32_t> keep;
    std::vector<int32_t> score;
    std::vector<float>   row(n_embd);

    // the positions with the n highest scores
    auto select = [&](const std::vector<int32_t> & s, size_t n, std::vector<int32_t> & out) {
        tmp = s;
        std::nth_element(tmp.begin(), tmp.begin() + n - 1, tmp.end(), std::greater<int32_t>());
        const int32_t thr = tmp[n - 1];
        out.clear();
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] >= thr) {
                out.push_back(i);
            }
        }
    };

    for (int chunk = ith; chunk < n_chunks; chunk += nth) {
        const int8_t * qc = q.data() + chunk*n_embd*stride;

        // the last block of the vocabulary can be partial or missing in this chunk
        for (int64_t i = 0; i < stride; i += block) {
            const int64_t t0 = token(chunk, i);
            for (int64_t t = t0; t < std::min(t0 + block, n_vocab); ++t) {
                logits[t] = -INFINITY;
            }
        }

        std::fill(acc.begin(), acc.end(), 0);
        for (int k = 0; k < m; k += 8) {
            const int8_t * col[8];
            for (int l = 0; l < 8; ++l) {
                col[l] = qc + order[k + l]*stride;
            }
            add_cols(acc.data(), col, c.data() + k, stride);
        }
        for (int64_t i = stride - block; i < stride; ++i) {
            if (token(chunk, i) >= n_vocab) {
                acc[i] = INT32_MIN;
            }
        }
        select(acc, std::max<int64_t>(1, stride/keep_frac), keep);

        score.resize(keep.size());
        for (size_t i = 0; i < keep.size(); ++i) {
            score[i] = acc[keep[i]];
        }
        for (int k = m; k < 2*m; ++k) {
            const int8_t * col = qc + order[k]*stride;
            for (size_t i = 0; i < keep.size(); ++i) {
                score[i] += (int32_t) c[k]*col[keep[i]];
            }
        }
        if (!exact) {
            for (size_t i = 0; i < keep.size(); ++i) {
                const int64_t t = token(chunk, keep[i]);
                if (t < n_vocab) {
                    logits[t] = score[i]*(cmax/8191.0f);
                }
            }
            continue;
        }

        std::vector<int32_t> last;
        select(score, std::max<size_t>(1, keep.size()/keep_frac), last);

        for (int32_t i : last) {
            const int64_t t = token(chunk, keep[i]);
            if (t < n_vocab) {
                read_row(w, t, row.data());
                logits[t] = dot(row.data(), h, n_embd);
            }
        }
    }
}

// The response of a token is the probability that it ends above the current leader once the unread coordinates are added,
// which are taken as independent with their known spread. Tokens with a response above the critical response are kept.
void llama_output_elim::finish(const float * h, const float * scores, float * logits, int ith, int nth) const {
    std::vector<float> var(n_embd);
    for (int64_t j = 0; j < n_embd; ++j) {
        var[j] = h[j]*h[j]*sd[j]*sd[j];
    }
    std::nth_element(var.begin(), var.begin() + 2*n_coords - 1, var.end(), std::greater<float>());
    const float sigma = std::sqrt(2.0f*std::accumulate(var.begin() + 2*n_coords, var.end(), 0.0f)) + 1e-20f;

    float best = -INFINITY;
    for (int64_t t = 0; t < n_vocab; ++t) {
        best = std::max(best, scores[t]);
    }

    // background response, from one token in 8; the tokens dropped in the first round count as 0
    auto response = [](float z) { return 0.5f*std::erfc(z*(float) M_SQRT1_2); }; // z = distance to the leader in sigmas
    double sum = 0.0;
    int64_t n = 0;
    for (int64_t t = 0; t < n_vocab; t += 8, ++n) {
        if (scores[t] != -INFINITY) {
            sum += response((best - scores[t])/sigma);
        }
    }
    const float r_c = critical_response(sum/n, optimism);

    // the response falls with the distance, so the cut is a distance
    float z0 = 0.0f, z1 = 12.0f;
    for (int k = 0; k < 24; ++k) {
        const float z = 0.5f*(z0 + z1);
        (response(z) > r_c ? z0 : z1) = z;
    }
    const float cut = best - z1*sigma;

    std::vector<float> row(n_embd);
    for (int64_t t0 = ith*block; t0 < n_vocab; t0 += nth*block) {
        for (int64_t t = t0; t < std::min(t0 + block, n_vocab); ++t) {
            // the leader itself is always kept
            if (scores[t] > cut || scores[t] == best) {
                read_row(w, t, row.data());
                logits[t] = dot(row.data(), h, n_embd);
            } else {
                logits[t] = -INFINITY;
            }
        }
    }
}

ggml_tensor * llama_output_elim::build(ggml_context * ctx, ggml_tensor * cur) const {
    auto fun = [](ggml_tensor * dst, int ith, int nth, void * userdata) {
        const auto * elim = (const llama_output_elim *) userdata;
        const ggml_tensor * h = dst->src[0];
        for (int64_t i = 0; i < h->ne[1]; ++i) {
            elim->compute((const float *) ((const char *) h->data + i*h->nb[1]), (float *) ((char *) dst->data + i*dst->nb[1]), ith, nth);
        }
    };
    ggml_tensor * args[] = { cur };
    if (optimism >= 0.0f) {
        auto fun_score = [](ggml_tensor * dst, int ith, int nth, void * userdata) {
            const ggml_tensor * h = dst->src[0];
            for (int64_t i = 0; i < h->ne[1]; ++i) {
                ((const llama_output_elim *) userdata)->score(
                        (const float *) ((const char *) h->data + i*h->nb[1]), (float *) ((char *) dst->data + i*dst->nb[1]), ith, nth);
            }
        };
        auto fun_finish = [](ggml_tensor * dst, int ith, int nth, void * userdata) {
            const ggml_tensor * h = dst->src[0];
            const ggml_tensor * s = dst->src[1];
            for (int64_t i = 0; i < h->ne[1]; ++i) {
                ((const llama_output_elim *) userdata)->finish(
                        (const float *) ((const char *) h->data + i*h->nb[1]), (const float *) ((const char *) s->data + i*s->nb[1]),
                        (float *) ((char *) dst->data + i*dst->nb[1]), ith, nth);
            }
        };
        auto * self = const_cast<llama_output_elim *>(this);
        ggml_tensor * scores = ggml_custom_4d(ctx, GGML_TYPE_F32, n_vocab, cur->ne[1], 1, 1, args, 1, fun_score, GGML_N_TASKS_MAX, self);
        ggml_tensor * args2[] = { cur, scores };
        return ggml_custom_4d(ctx, GGML_TYPE_F32, n_vocab, cur->ne[1], 1, 1, args2, 2, fun_finish, GGML_N_TASKS_MAX, self);
    }
    return ggml_custom_4d(ctx, GGML_TYPE_F32, n_vocab, cur->ne[1], 1, 1, args, 1, fun, GGML_N_TASKS_MAX, const_cast<llama_output_elim *>(this));
}
