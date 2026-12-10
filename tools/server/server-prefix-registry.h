#pragma once

// Cross-slot prefix-state registry - content-addressed KV reuse for the optium server.
// vLLM APC parity, Phase 2 (card t_0f565a7c). Design of record:
//   wiki/projects/llama-cpp-optium/prefix-cache-registry-adr-2026-12-10.md
//
// Hard invariants enforced here (do not weaken without re-running the ADR):
//   - compound key: chained sha256 over (parent-hash, extras, block tokens); extras bind
//     model fingerprint, tokenizer fingerprint, KV quant dtypes, effective expert count k,
//     per-process salt and model generation. Different k => different hidden states => the
//     hash differs; cross-k reuse is unreachable except at sha256-collision probability.
//   - barrier 2: every index hit is byte-compared against stored plaintext tokens before
//     the caller may touch any tensor.
//   - longest-full-block-prefix only: a partial trailing block is never indexed nor reused.
//   - LRU at blob granularity under a host-RAM budget riding the --cache-ram envelope.
//
// This translation unit is deliberately free of llama.h / ggml dependencies so the unit
// suite can link it standalone. Tokens are plain int32_t (llama_token is int32_t).

#include <array>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace apc {

constexpr int    REGISTRY_VERSION   = 1;
constexpr int    BLOCK_SIZE_DEFAULT = 256;
constexpr int    BLOCK_SIZE_MIN     = 64;
constexpr int    BLOCK_SIZE_MAX     = 8192;
constexpr size_t EXTRAS_SIZE        = 52; // version(1)+model_fp(16)+tok_fp(8)+dk(1)+dv(1)+k(4)+salt(16)+gen(4)+rsv(1)

// Static part of the cache key: constant for one loaded model instance.
// The per-request effective expert count travels separately as the blob/request k tag
// (it varies within one instance), but is bound into every block hash via extras.
struct base_key {
    std::array<uint8_t, 16> model_fp{};
    std::array<uint8_t,  8> tok_fp{};
    uint8_t kv_dtype_k = 0; // ggml_type of the K cache (stored as integer)
    uint8_t kv_dtype_v = 0;
    std::array<uint8_t, 16> salt{};
    uint32_t gen = 0;       // model-generation counter; bump invalidates everything

    bool operator==(const base_key & o) const {
        return model_fp == o.model_fp && tok_fp == o.tok_fp && kv_dtype_k == o.kv_dtype_k &&
               kv_dtype_v == o.kv_dtype_v && salt == o.salt && gen == o.gen;
    }
};

// Fixed-layout serialization used as the hashing "extras" segment (ADR sec. 3).
// Scalars are emitted byte-wise (endianness-independent). Layout totals 52 bytes.
std::array<uint8_t, EXTRAS_SIZE> serialize_extras(const base_key & key, int32_t k_tag);

struct config {
    int    block_size       = BLOCK_SIZE_DEFAULT;
    size_t ram_limit_bytes  = 0; // 0 = unbounded (caller enforces joint cap elsewhere)
};

struct lookup_result {
    bool        hit          = false;
    int         reuse_tokens = 0;                  // contiguous verified full-block prefix length
    uint64_t    blob_id      = 0;
    // The blob payload itself is NOT handed out: callers execute the restore through the
    // server context, which fetches state bytes via get_state().
};

struct stats {
    uint64_t lookups        = 0;
    uint64_t hits           = 0;
    uint64_t misses         = 0;
    uint64_t hit_blocks     = 0;
    uint64_t publishes      = 0;
    uint64_t pub_dup_skips  = 0;
    uint64_t pub_rejects    = 0;
    uint64_t evictions      = 0;
    uint64_t restores_ok    = 0;
    uint64_t restores_fail  = 0;
    uint64_t verify_rejects = 0;
    uint64_t est_tokens_saved = 0;
    size_t   bytes          = 0;
    size_t   blobs          = 0;
};

// POD mirror of common_prompt_checkpoint (llama-free): carries each context
// checkpoint's serialized memory fragments verbatim, exactly like the legacy
// prompt cache stashes the whole server_prompt record. A published blob must
// reproduce the end state of a fresh prefill - checkpoint set included - so
// long prompts (> checkpoint_min_step tokens) stay publishable.
struct checkpoint_snapshot {
    int64_t              n_tokens  = 0;
    int32_t              id_task   = -1;
    int64_t              pos_min   = 0;  // llama_pos == int64_t
    int64_t              pos_max   = 0;
    std::vector<uint8_t> data_tgt;
    std::vector<uint8_t> data_dft;
    std::vector<uint8_t> data_spec;

    size_t size() const {
        return sizeof(n_tokens) + sizeof(id_task) + sizeof(pos_min) + sizeof(pos_max)
             + data_tgt.size() + data_dft.size() + data_spec.size();
    }
};

class registry {
public:
    struct blob {
        uint64_t id = 0;
        int32_t  k_tag = 0;                 // effective expert count the state was computed at
        base_key base;                      // copy of the publishing base key (barrier 2 + logging)
        std::vector<int32_t>    tokens_all; // full published sequence, plaintext (barrier 2)
        std::vector<std::array<uint8_t, 32>> block_hashes; // full blocks only, chain order
        std::vector<uint8_t> main_state;    // serialized KV state bytes (target ctx)
        std::vector<uint8_t> drft_state;    // serialized KV state bytes (draft ctx, may be empty)
        std::vector<checkpoint_snapshot> ckpts; // context checkpoints carried verbatim (may be empty)
        uint64_t touch_seq = 0;             // recency marker (higher = more recent)
        size_t   nbytes() const {
            size_t ck = 0;
            for (const auto & c : ckpts) { ck += c.size(); }
            return main_state.size() + drft_state.size() + tokens_all.size() * sizeof(int32_t) + ck;
        }
    };

    void init(const base_key & key, const config & cfg);

    bool enabled() const { return enabled_; }
    void set_enabled(bool e) { enabled_ = e; }

    int  block_size() const { return block_size_; }
    const base_key & key() const { return base_; }

    // Wipe all entries (model reload / sleep cycles). Counters are preserved except sizes.
    void invalidate();

    // Lookup: longest contiguous verified full-block prefix of tokens[0..n) under the
    // requester's effective k. Returns hit=false on any miss/rejection (fail-open: the
    // caller then does a fresh prefill; there is no half-hit state).
    lookup_result lookup(const int32_t * tokens, size_t n, int32_t k_req);

    // True when an identical (key, k_tag, full token sequence) blob is already resident:
    // lets the caller skip the expensive state snapshot before publishing.
    bool would_duplicate(const int32_t * tokens, size_t n, int32_t k_tag) const;

    // Account for a publish skipped via the caller-side pre-snapshot would_duplicate()
    // check, so such skips show up in pub_dup_skips exactly like registry-internal ones.
    void note_would_duplicate() {
        std::lock_guard<std::mutex> lk(stats_mu_);
        ++stats_.pub_dup_skips;
    }

    // Publish a snapshot. State bytes are moved in. Enforces the RAM budget by evicting
    // LRU blobs first; rejects (returns false) when the new blob cannot fit even alone.
    // other_cache_bytes counts host-RAM usage of sibling caches sharing the same envelope.
    bool publish(std::vector<int32_t> tokens, int32_t k_tag,
                 std::vector<uint8_t> main_state, std::vector<uint8_t> drft_state,
                 size_t other_cache_bytes, std::vector<checkpoint_snapshot> ckpts = {});

    // Restore accounting (called by the server context after attempting the state restore).
    void note_restore_success(uint64_t reuse_tokens) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.restores_ok++;
        stats_.est_tokens_saved += reuse_tokens;
    }
    void note_restore_failure() {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.restores_fail++;
    }

    // State access for the restore executor (server context). Valid until the next
    // mutating call (single-threaded server loop guarantee; see ADR sec. 5).
    const blob * get_state(uint64_t blob_id) const;

    size_t ram_usage() const { return ram_used_; }
    size_t blob_count() const { return lru_.size(); }

    stats get_stats() const {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats s = stats_;
        s.bytes = ram_used_;
        s.blobs = lru_.size();
        return s;
    }

    // ---- test hooks (negative suite: corrupted-hash / corrupted-token injection). ----
    // Never called from production code paths. They mutate stored data WITHOUT reindexing,
    // simulating corruption; every mutation must be rejected by lookup verification.
    bool test_inject_block_hash(uint64_t blob_id, size_t block_idx, const std::array<uint8_t, 32> & h);
    bool test_inject_block_token(uint64_t blob_id, size_t token_idx, int32_t tok);
    std::vector<uint64_t> test_blob_ids() const;

private:
    struct blob_lru_entry {
        uint64_t id;
        std::unique_ptr<blob> b;
    };

    void evict_to_fit(size_t needed_bytes, size_t other_cache_bytes);
    void index_add(blob & b);
    void index_remove(blob & b);
    void touch(blob & b);

    mutable std::mutex stats_mu_;
    stats    stats_{};
    bool     enabled_     = false;
    base_key base_{};
    config   cfg_{};
    int      block_size_  = BLOCK_SIZE_DEFAULT;

    // MRU at front
    std::list<blob_lru_entry> lru_;
    std::unordered_map<std::string, std::vector<blob *>> index_; // hex(block hash) -> candidates
    size_t ram_used_ = 0;
    uint64_t next_id_ = 1;
    uint64_t touch_counter_ = 0;
};

} // namespace apc
