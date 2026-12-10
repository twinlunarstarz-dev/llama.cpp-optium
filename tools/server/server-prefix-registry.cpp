#include "server-prefix-registry.h"

#include "server-sha256.h"

#include <algorithm>
#include <cstring>

namespace apc {

namespace {

void put_u32(uint8_t * p, uint32_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
    p[2] = uint8_t(v >> 16);
    p[3] = uint8_t(v >> 24);
}

std::string hex_of(const std::array<uint8_t, 32> & h) {
    static const char * d = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[2 * i]     = d[h[i] >> 4];
        s[2 * i + 1] = d[h[i] & 0xf];
    }
    return s;
}

// One chained block hash: H = sha256(parent_hash || extras || tokens).
// Identical formulation on the publish and lookup sides (ADR sec. 3, vLLM scheme:
// each block covers every token before it; divergence invalidates the suffix).
void chain_hash(const std::array<uint8_t, 32> & parent,
                const std::array<uint8_t, EXTRAS_SIZE> & extras,
                const int32_t * toks, size_t n,
                std::array<uint8_t, 32> & out) {
    std::vector<uint8_t> buf;
    buf.reserve(32 + EXTRAS_SIZE + n * sizeof(int32_t));
    buf.insert(buf.end(), parent.begin(), parent.end());
    buf.insert(buf.end(), extras.begin(), extras.end());
    const uint8_t * t = reinterpret_cast<const uint8_t *>(toks);
    buf.insert(buf.end(), t, t + n * sizeof(int32_t));
    const auto d = sha256(buf.data(), buf.size());
    out = d;
}

} // namespace

std::array<uint8_t, EXTRAS_SIZE> serialize_extras(const base_key & key, int32_t k_tag) {
    std::array<uint8_t, EXTRAS_SIZE> e{};
    size_t o = 0;
    e[o++] = uint8_t(REGISTRY_VERSION);
    std::memcpy(e.data() + o, key.model_fp.data(), key.model_fp.size()); o += key.model_fp.size();
    std::memcpy(e.data() + o, key.tok_fp.data(),   key.tok_fp.size());   o += key.tok_fp.size();
    e[o++] = key.kv_dtype_k;
    e[o++] = key.kv_dtype_v;
    put_u32(e.data() + o, uint32_t(k_tag)); o += 4;
    std::memcpy(e.data() + o, key.salt.data(), key.salt.size()); o += key.salt.size();
    put_u32(e.data() + o, key.gen); o += 4;
    e[o++] = 0; // reserved
    static_assert(EXTRAS_SIZE == 52, "extras layout must total 52 bytes (ADR sec. 3)");
    return e;
}

void registry::init(const base_key & key, const config & cfg) {
    base_       = key;
    cfg_        = cfg;
    block_size_ = std::max(BLOCK_SIZE_MIN, std::min(cfg.block_size, BLOCK_SIZE_MAX));
    invalidate();
    enabled_ = true;
}

void registry::invalidate() {
    index_.clear(); // drop raw pointers BEFORE freeing blobs
    lru_.clear();
    ram_used_ = 0;
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.bytes = 0;
    stats_.blobs = 0;
}

bool registry::would_duplicate(const int32_t * tokens, size_t n, int32_t k_tag) const {
    if (!enabled_) {
        return false;
    }
    for (const auto & ent : lru_) {
        const blob & b = *ent.b;
        if (b.k_tag != k_tag || !(b.base == base_)) {
            continue;
        }
        if (b.tokens_all.size() != n) {
            continue;
        }
        if (std::equal(b.tokens_all.begin(), b.tokens_all.end(), tokens)) {
            return true;
        }
    }
    return false;
}

lookup_result registry::lookup(const int32_t * tokens, size_t n, int32_t k_req) {
    lookup_result res;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.lookups++;
    }
    if (!enabled_ || n < (size_t) block_size_) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.misses++;
        return res;
    }

    std::lock_guard<std::mutex> lk(stats_mu_);

    const auto extras = serialize_extras(base_, k_req);
    const size_t B = (size_t) block_size_;
    const size_t n_full_blocks = n / B;

    blob * best = nullptr;
    int    best_run = 0;

    // Prefix reuse is anchored at token 0: only block-0 index candidates matter, and each
    // candidate is verified as ONE contiguous walk from block 0 (hash chain + plaintext
    // barrier per block). A candidate that fails at block j contributes run = j; there is
    // no mid-chain resume - contiguity from 0 is part of the reuse contract (ADR sec. 4).
    std::array<uint8_t, 32> h0{};
    {
        std::array<uint8_t, 32> root{}; // parent of block 0 = all zeros
        chain_hash(root, extras, tokens, B, h0);
    }

    auto it = index_.find(hex_of(h0));
    if (it != index_.end()) {
        for (blob * cand : it->second) {
            // key barriers (the hash already binds these; explicit compare = belt-and-braces)
            if (cand->k_tag != k_req || !(cand->base == base_)) {
                continue;
            }

            int run = 0;
            std::array<uint8_t, 32> parent{};
            for (size_t j = 0; j < n_full_blocks; ++j) {
                std::array<uint8_t, 32> hj{};
                chain_hash(parent, extras, tokens + j * B, B, hj);
                parent = hj;

                if (j >= cand->block_hashes.size() || cand->block_hashes[j] != hj) {
                    break; // chain divergence or collision-shaped corruption: stop here
                }

                // barrier 2: exact plaintext comparison against the request tokens
                const size_t off = j * B;
                if (off + B > cand->tokens_all.size() ||
                    !std::equal(cand->tokens_all.begin() + off, cand->tokens_all.begin() + off + B, tokens + off)) {
                    ++stats_.verify_rejects;
                    break;
                }

                run = (int) j + 1;
            }

            if (run > best_run ||
                (run == best_run && best != nullptr &&
                 (cand->touch_seq > best->touch_seq ||
                  (cand->touch_seq == best->touch_seq && cand->id > best->id)))) {
                best_run = run;
                best     = cand;
            }
        }
    }

    if (best != nullptr && best_run > 0) {
        touch(*best);
        res.hit          = true;
        res.reuse_tokens = best_run * (int) B;
        res.blob_id      = best->id;
        stats_.hits++;
        stats_.hit_blocks += (uint64_t) best_run;
        return res;
    }

    stats_.misses++;
    return res;
}

bool registry::publish(std::vector<int32_t> tokens, int32_t k_tag,
                       std::vector<uint8_t> main_state, std::vector<uint8_t> drft_state,
                       size_t other_cache_bytes, std::vector<checkpoint_snapshot> ckpts) {
    if (!enabled_) {
        return false;
    }
    const size_t n = tokens.size();
    if (n < (size_t) block_size_) {
        return false; // sub-block prompts are never publishable (nothing to reuse)
    }

    std::lock_guard<std::mutex> lk(stats_mu_);

    if (would_duplicate(tokens.data(), n, k_tag)) {
        ++stats_.pub_dup_skips;
        return true; // identical content already resident; caller's snapshot was redundant
    }

    auto nb = std::make_unique<blob>();
    nb->id         = next_id_++;
    nb->k_tag      = k_tag;
    nb->base       = base_;
    nb->tokens_all = std::move(tokens);
    nb->main_state = std::move(main_state);
    nb->drft_state = std::move(drft_state);
    nb->ckpts      = std::move(ckpts);

    const auto extras = serialize_extras(base_, k_tag);
    const size_t B = (size_t) block_size_;
    const size_t n_full_blocks = n / B;
    nb->block_hashes.reserve(n_full_blocks);
    std::array<uint8_t, 32> parent{};
    for (size_t i = 0; i < n_full_blocks; ++i) {
        std::array<uint8_t, 32> h{};
        chain_hash(parent, extras, nb->tokens_all.data() + i * B, B, h);
        parent = h;
        nb->block_hashes.push_back(h);
    }

    const size_t need = nb->nbytes();
    if (cfg_.ram_limit_bytes > 0 && need > cfg_.ram_limit_bytes) {
        ++stats_.pub_rejects;
        return false; // larger than the whole envelope: reject (mirrors legacy cache behavior)
    }

    evict_to_fit(need, other_cache_bytes);

    blob * raw = nb.get();
    lru_.push_front(blob_lru_entry{raw->id, std::move(nb)});
    ram_used_ += raw->nbytes();
    touch(*raw);
    index_add(*raw);

    ++stats_.publishes;
    return true;
}

void registry::evict_to_fit(size_t needed_bytes, size_t other_cache_bytes) {
    if (cfg_.ram_limit_bytes == 0) {
        return; // unbounded mode; joint-cap policy lives with the caller
    }
    while (!lru_.empty() && ram_used_ + needed_bytes + other_cache_bytes > cfg_.ram_limit_bytes) {
        auto & tail = lru_.back();
        index_remove(*tail.b);
        ram_used_ -= tail.b->nbytes();
        ++stats_.evictions;
        lru_.pop_back();
    }
}

void registry::index_add(blob & b) {
    for (const auto & h : b.block_hashes) {
        index_[hex_of(h)].push_back(&b);
    }
}

void registry::index_remove(blob & b) {
    for (const auto & h : b.block_hashes) {
        auto it = index_.find(hex_of(h));
        if (it == index_.end()) {
            continue;
        }
        auto & vec = it->second;
        vec.erase(std::remove(vec.begin(), vec.end(), &b), vec.end());
        if (vec.empty()) {
            index_.erase(it);
        }
    }
}

void registry::touch(blob & b) {
    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
        if (it->b.get() == &b) {
            b.touch_seq = ++touch_counter_;
            if (it != lru_.begin()) {
                blob_lru_entry ent = std::move(*it);
                lru_.erase(it);
                lru_.push_front(std::move(ent));
            }
            return;
        }
    }
}

const registry::blob * registry::get_state(uint64_t blob_id) const {
    for (const auto & ent : lru_) {
        if (ent.b->id == blob_id) {
            return ent.b.get();
        }
    }
    return nullptr;
}

bool registry::test_inject_block_hash(uint64_t blob_id, size_t block_idx, const std::array<uint8_t, 32> & h) {
    const blob * b = get_state(blob_id);
    if (!b || block_idx >= b->block_hashes.size()) {
        return false;
    }
    // mutate WITHOUT reindexing: simulates payload/index divergence (corruption)
    const_cast<blob *>(b)->block_hashes[block_idx] = h;
    return true;
}

bool registry::test_inject_block_token(uint64_t blob_id, size_t token_idx, int32_t tok) {
    const blob * b = get_state(blob_id);
    if (!b || token_idx >= b->tokens_all.size()) {
        return false;
    }
    const_cast<blob *>(b)->tokens_all[token_idx] = tok;
    return true;
}

std::vector<uint64_t> registry::test_blob_ids() const {
    std::vector<uint64_t> ids;
    ids.reserve(lru_.size());
    for (const auto & ent : lru_) {
        ids.push_back(ent.b->id);
    }
    return ids;
}

} // namespace apc
