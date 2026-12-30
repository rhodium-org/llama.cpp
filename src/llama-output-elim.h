#pragma once

#include "ggml.h"

#include <cstdint>
#include <memory>
#include <vector>

// Approximate output layer: scores every token on the few coordinates of the hidden state that matter most,
// drops the losers, scores the rest on more coordinates, and computes exact logits for the survivors only.
// The logits of dropped tokens are -INFINITY.
struct llama_output_elim {
    static constexpr int n_chunks  = 16; // independent parts of the vocabulary, fixed so results do not depend on n_threads
    static constexpr int block     = 64; // tokens are dealt to the chunks in blocks of this size
    static constexpr int keep_frac = 16; // 1/keep_frac of the tokens survive each of the two rounds

    // returns nullptr if the weight cannot be read from host memory
    // weight: output matrix, same: another tensor that holds the same data (tied embeddings) or nullptr
    static std::unique_ptr<llama_output_elim> init(const ggml_tensor * weight, const ggml_tensor * same, int32_t n_coords, int n_threads);

    ggml_tensor * build(ggml_context * ctx, ggml_tensor * cur) const;

    // exact and eliminated logits of one hidden state
    void compute(const float * h, float * logits, int ith, int nth) const;

    size_t size() const { return q.size(); }

private:
    const ggml_tensor * w = nullptr;

    int32_t n_coords = 0;
    int64_t n_embd   = 0;
    int64_t n_vocab  = 0;
    int64_t stride   = 0; // tokens per chunk, padded

    std::vector<int8_t>  q;     // [n_chunks][n_embd][stride]
    std::vector<float>   scale; // [n_embd] step of the int8 values
    std::vector<float>   sd;    // [n_embd] spread of the weights across tokens

    int64_t token(int chunk, int64_t i) const { return (i/block*n_chunks + chunk)*block + i%block; }
};
