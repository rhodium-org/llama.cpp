#include "llama-attn-words.h"

#include "llama-kv-cache.h"

#include <algorithm>
#include <cmath>

static constexpr size_t N_CHATS = 16; // that are remembered, the one that rested longest is forgotten and indexed anew when it goes on

void llama_attn_words::chat::add(llama_token token) {
    const int32_t b = tokens.size()/W;
    tokens.push_back(token);
    if (token < 0) { return; }
    auto & blocks = where[token];
    if (blocks.empty() || blocks.back() != b) { blocks.push_back(b); }
}

// tl: implements llama-fork/REQ-0027, llama-fork/REQ-0030
void llama_attn_words::chat::find(int64_t n_new, int64_t from, int64_t to, int64_t n, std::vector<int32_t> & blocks) const {
    blocks.clear();
    if (n <= 0 || to <= from) { return; }
    std::vector<llama_token> words(tokens.end() - std::min<int64_t>(n_new, tokens.size()), tokens.end());
    std::sort(words.begin(), words.end());
    words.erase(std::unique(words.begin(), words.end()), words.end());
    // the fourth power lets one name that was mentioned once win over many half common words
    std::vector<double> score(to - from, 0.0);
    for (llama_token w : words) {
        const auto it = where.find(w);
        if (it == where.end()) { continue; }
        const auto a = std::lower_bound(it->second.begin(), it->second.end(), from), b = std::lower_bound(a, it->second.end(), to);
        if (a == b) { continue; }
        const double rare = std::log((double) (to - from)/(b - a));
        for (auto i = a; i != b; ++i) { score[*i - from] += rare*rare*rare*rare; }
    }
    for (int64_t b = from; b < to; ++b) { if (score[b - from] > 0.0) { blocks.push_back(b); } }
    if ((int64_t) blocks.size() > n) {
        std::nth_element(blocks.begin(), blocks.begin() + n, blocks.end(), [&](int32_t a, int32_t b) { const double x = score[a - from], y = score[b - from]; return x != y ? x > y : a > b; });
        blocks.resize(n);
        std::sort(blocks.begin(), blocks.end());
    }
}

const llama_attn_words::chat & llama_attn_words::follow(const llama_kv_cache_context * kv, bool use_rows, llama_seq_id seq_id, int64_t n_cells, uint64_t n_edits, const llama_token * newest, int64_t n_new) {
    auto & c = chats[seq_id];
    c.used = ++n_asked;
    if (!newest || c.n_edits != n_edits || (int64_t) c.tokens.size() + n_new != n_cells) {
        std::vector<llama_token> all;
        kv->get_tokens(seq_id, use_rows, all);
        c.tokens.clear();
        c.where.clear();
        c.n_edits = n_edits;
        for (llama_token t : all) { c.add(t); }
    } else {
        for (int64_t i = 0; i < n_new; ++i) { c.add(newest[i]); }
    }
    if (chats.size() > N_CHATS) {
        auto old = chats.begin();
        for (auto i = chats.begin(); i != chats.end(); ++i) { if (i->second.used < old->second.used) { old = i; } }
        chats.erase(old);
    }
    return c;
}
