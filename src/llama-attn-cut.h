#pragma once

#include "ggml.h"

#include <cstdint>
#include <map>

// Approximate attention for one new token: all keys are scored, but only the values that matter are read.
// A cell whose attention weight is below cut (a share of the total, 0..1) is dropped, or, with sampling, kept with
// probability weight/cut and then counted with weight cut, so that the expected sum does not change.
struct llama_attn_cut {
    float cut    = -1.0f; // negative = off
    bool  sample = false;

    // nullptr if this attention is not covered, the arguments are those of ggml_flash_attn_ext
    ggml_tensor * build(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, float scale) const;

    // one head, s is a buffer for n scores, returns the number of values that were read
    // k and v are rows of n_k and n_v values with strides nb_k and nb_v, mask can be nullptr
    int64_t compute(const float * q, const char * k, const char * v, const ggml_fp16_t * mask, float * out, float * s,
            int64_t n, int64_t n_k, int64_t n_v, size_t nb_k, size_t nb_v, ggml_type type_k, ggml_type type_v, float scale, uint32_t seed) const;

private:
    struct op_data {
        const llama_attn_cut * cut;
        float                  scale;
    };
    mutable std::map<float, op_data> ops; // by scale, has to live as long as the graphs
};
