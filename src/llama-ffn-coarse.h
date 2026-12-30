#pragma once

#include "ggml.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

struct llama_model;

// Approximate product with a weight matrix: every weight is read at 2 bits, then a 4-bit correction is added for the
// input values that matter most for this input. The correction is stored by column, so skipped columns are not read.
struct llama_coarse_mat {
    static constexpr int group = 32; // weights per scale
    static constexpr int lanes = 8;  // rows computed together
    static constexpr int align = 32; // rows of a column that are packed together

    // n_in must be a multiple of 32, row(i, dst) reads one row
    template <typename F> void init(int64_t n_in, int64_t n_out, F && row, int n_threads);

    // y = W x, the correction covers a share of the columns
    void compute(const float * x, float * y, float share, int ith, int nth) const;

    size_t size() const { return base.size() + scale.size() + corr.size(); }

    int64_t n_in  = 0;
    int64_t n_out = 0;
    int64_t n_pad = 0; // n_out padded to align

    std::vector<uint8_t> base;      // [n_pad/lanes][n_in/group][64] 2-bit values, 4 in a byte
    std::vector<uint8_t> scale;     // [n_pad/lanes][n_in/group][lanes]
    std::vector<float>   row_scale; // [n_pad] step of scale
    std::vector<uint8_t> corr;      // [n_in][n_pad/2] 4-bit values, 2 in a byte
    std::vector<float>   col_scale; // [n_in]
    std::vector<float>   row_corr;  // [n_pad]
    std::vector<float>   col_norm;  // [n_in] size of the correction
};

struct llama_ffn_coarse {
    // covers the gate, up and down matrices of all layers that can be read, nullptr if there are none
    static std::unique_ptr<llama_ffn_coarse> init(const llama_model & model, float share, int n_threads);

    // nullptr if w is not covered
    ggml_tensor * build(ggml_context * ctx, ggml_tensor * w, ggml_tensor * cur) const;

private:
    struct entry {
        llama_coarse_mat mat;
        float            share;
    };
    std::map<const ggml_tensor *, std::unique_ptr<entry>> mats;
};
