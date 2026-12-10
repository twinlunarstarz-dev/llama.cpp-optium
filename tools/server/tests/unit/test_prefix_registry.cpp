// Unit suite for the APC prefix-state registry + sha256 (card t_0f565a7c).
// Standalone: links only server-prefix-registry.cpp + server-sha256.cpp (no llama/ggml).
// Covers the ADR sec. 8 offline gates: golden vectors, chain semantics, key isolation,
// corrupted-index injection rejection, LRU eviction, full-block edge cases, dedup.

#include "server-prefix-registry.h"
#include "server-sha256.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fails = 0;
static int g_checks = 0;

#define CHECK(cond, ...) do { \
    ++g_checks; \
    if (!(cond)) { printf("FAIL (%s:%d): ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); ++g_fails; } \
} while (0)

using namespace apc;

static base_key make_key(uint8_t seed = 0, uint32_t gen = 1) {
    base_key k;
    for (auto & b : k.model_fp) b = uint8_t(seed + 1);
    for (auto & b : k.tok_fp)   b = uint8_t(seed + 2);
    k.kv_dtype_k = 14; // arbitrary dtype ids
    k.kv_dtype_v = 14;
    for (auto & b : k.salt)     b = uint8_t(seed + 3);
    k.gen = gen;
    return k;
}

static std::vector<int32_t> make_tokens(size_t n, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t(n);
    for (auto & x : t) x = int32_t(rng() % 100000) + 1;
    return t;
}

static std::vector<uint8_t> fake_state(size_t bytes, uint8_t fill = 7) {
    return std::vector<uint8_t>(bytes, fill);
}

int main() {
    // ---------- 1. sha256 golden vectors ----------
    CHECK(sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
    CHECK(sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    {
        const std::string m = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        CHECK(sha256_hex(m.data(), m.size()) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "sha256 448-bit");
    }
    {
        const std::string a(1000000, 'a');
        CHECK(sha256_hex(a.data(), a.size()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "sha256 1M'a'");
    }
    {
        // incremental == one-shot across awkward chunk boundaries
        const std::string m(200, 'x');
        sha256_ctx c; sha256_init(&c);
        sha256_update(&c, m.data(), 1);
        sha256_update(&c, m.data() + 1, 63);
        sha256_update(&c, m.data() + 64, 1);
        sha256_update(&c, m.data() + 65, m.size() - 65);
        uint8_t d[32]; sha256_final(&c, d);
        char hex[65];
        for (int i = 0; i < 32; ++i) sprintf(hex + 2 * i, "%02x", d[i]);
        CHECK(std::string(hex) == sha256_hex(m.data(), m.size()), "sha256 incremental boundaries");
    }

    // ---------- 2. extras layout ----------
    {
        const auto e = serialize_extras(make_key(), 16);
        CHECK(e[0] == REGISTRY_VERSION, "extras version byte");
        CHECK(e[51] == 0, "extras reserved byte");
    }

    // ---------- 3. publish + basic hit, longest-full-block semantics ----------
    const int B = 256;
    registry reg;
    reg.init(make_key(), config{B, 0});

    const auto toks = make_tokens(3 * B + 100); // 3 full blocks + partial tail
    CHECK(reg.publish(toks, 8, fake_state(1000), fake_state(0), 0), "publish 3B+100");

    {
        auto res = reg.lookup(toks.data(), toks.size(), 8);
        CHECK(res.hit, "hit same tokens same k");
        CHECK(res.reuse_tokens == 3 * B, "reuse = 3 full blocks only (partial tail excluded), got %d", res.reuse_tokens);
    }
    {
        // truncated request: still 3 full blocks available within it
        std::vector<int32_t> q(toks.begin(), toks.begin() + 3 * B + 1);
        auto res = reg.lookup(q.data(), q.size(), 8);
        CHECK(res.hit && res.reuse_tokens == 3 * B, "hit with tail+1 token");
    }
    {
        // request shorter than one divergence-free span: exact multiple boundary
        std::vector<int32_t> q(toks.begin(), toks.begin() + 2 * B);
        auto res = reg.lookup(q.data(), q.size(), 8);
        CHECK(res.hit && res.reuse_tokens == 2 * B, "hit exact 2B request");
    }
    {
        // sub-block request never hits
        std::vector<int32_t> q(toks.begin(), toks.begin() + B - 1);
        auto res = reg.lookup(q.data(), q.size(), 8);
        CHECK(!res.hit, "sub-block request misses");
    }
    {
        // single-token divergence at block 1 invalidates blocks 1..2 but keeps block 0
        std::vector<int32_t> q = toks;
        q[B] ^= 1;
        auto res = reg.lookup(q.data(), q.size(), 8);
        CHECK(res.hit && res.reuse_tokens == B, "divergence at block1 -> reuse 1B, got %d", res.reuse_tokens);
    }
    {
        // divergence at token 0 -> no reuse
        std::vector<int32_t> q = toks;
        q[0] ^= 1;
        auto res = reg.lookup(q.data(), q.size(), 8);
        CHECK(!res.hit, "divergence at token0 -> miss");
    }

    // ---------- 4. k isolation (the word-salad barrier) ----------
    {
        auto res = reg.lookup(toks.data(), toks.size(), 16);
        CHECK(!res.hit, "different k NEVER hits");
        auto res2 = reg.lookup(toks.data(), toks.size(), 0);
        CHECK(!res2.hit, "k=0 (non-MoE namespace) never hits k=8 entry");
    }

    // ---------- 5. corrupted-hash / corrupted-token injection ----------
    {
        const auto ids = reg.test_blob_ids();
        CHECK(ids.size() == 1, "one blob resident, got %zu", ids.size());
        const uint64_t id = ids[0];

        // corrupt a stored hash WITHOUT reindexing -> payload/index divergence
        std::array<uint8_t, 32> h1{};
        for (auto & b : h1) b = 0xAB;
        CHECK(reg.test_inject_block_hash(id, 1, h1), "inject bad hash");
        auto res = reg.lookup(toks.data(), toks.size(), 8);
        // block 0 still verifies; block 1 candidate rejected -> reuse limited to 1 block
        CHECK(res.hit && res.reuse_tokens == B, "corrupted hash rejects extension, reuse=%d", res.reuse_tokens);

        // integrity for later checks is rebuilt from scratch in the next block;
        // here we only verify the corruption path rejects, then move on
    }
    {
        registry reg2;
        reg2.init(make_key(), config{B, 0});
        reg2.publish(toks, 8, fake_state(1000), fake_state(0), 0);
        const uint64_t id = reg2.test_blob_ids()[0];
        // corrupt a stored token inside block 1: block 0 verifies, block 1's plaintext
        // barrier rejects -> contiguous run limited to 1 block
        CHECK(reg2.test_inject_block_token(id, B + 7, toks[B + 7] ^ 0x7f), "inject bad token");
        auto res = reg2.lookup(toks.data(), toks.size(), 8);
        CHECK(res.hit && res.reuse_tokens == B, "corrupted token rejects at its block, reuse=%d", res.reuse_tokens);
        auto st = reg2.get_stats();
        CHECK(st.verify_rejects >= 1, "verify_rejects counted, got %llu", (unsigned long long) st.verify_rejects);
    }

    // ---------- 6. base-key isolation via gen bump (model reload) ----------
    {
        reg.init(make_key(0, /*gen=*/2), config{B, 0}); // simulate reload: new gen
        auto res = reg.lookup(toks.data(), toks.size(), 8);
        CHECK(!res.hit, "gen bump invalidates everything");
        CHECK(reg.blob_count() == 0, "registry empty after invalidate");
    }

    // ---------- 7. dtype/salt/model isolation (separate instances, cross-lookup impossible;
    //             same-instance check via different base keys is covered by gen; verify
    //             serialize_extras actually binds the fields) ----------
    {
        base_key k1 = make_key(1); base_key k2 = make_key(1); k2.kv_dtype_k = 99;
        auto e1 = serialize_extras(k1, 8);
        auto e2 = serialize_extras(k2, 8);
        CHECK(e1 != e2, "dtype bound into extras");
        base_key k3 = make_key(1); k3.model_fp[0] ^= 1;
        CHECK(serialize_extras(k1, 8) != serialize_extras(k3, 8), "model_fp bound into extras");
        base_key k4 = make_key(1); k4.salt[15] ^= 1;
        CHECK(serialize_extras(k1, 8) != serialize_extras(k4, 8), "salt bound into extras");
        CHECK(serialize_extras(k1, 8) != serialize_extras(k1, 9), "k_tag bound into extras");
    }

    // ---------- 8. LRU eviction under budget churn ----------
    {
        registry r3;
        // budget: each blob ~ state bytes; use small fake states to control sizes precisely
        r3.init(make_key(5), config{B, /*ram_limit_bytes=*/ 2 * (1024 + 3 * B * 4)}); // exactly two blobs' worth
        std::vector<int32_t> t1 = make_tokens(3 * B, 101);
        std::vector<int32_t> t2 = make_tokens(3 * B, 202);
        std::vector<int32_t> t3 = make_tokens(3 * B, 303);
        const size_t one = 1024 + 3 * B * 4;
        CHECK(r3.publish(t1, 8, fake_state(1024), {}, 0), "pub t1");
        CHECK(r3.publish(t2, 8, fake_state(1024), {}, 0), "pub t2");
        CHECK(r3.ram_usage() == 2 * one, "usage 2 blobs");
        CHECK(r3.publish(t3, 8, fake_state(1024), {}, 0), "pub t3 evicts t1");
        CHECK(r3.blob_count() == 2, "still 2 blobs under cap");
        auto r1 = r3.lookup(t1.data(), t1.size(), 8);
        CHECK(!r1.hit, "evicted blob's blocks miss");
        auto r2 = r3.lookup(t2.data(), t2.size(), 8);
        CHECK(r2.hit && r2.reuse_tokens == 3 * B, "survivor t2 hits");
        auto r3r = r3.lookup(t3.data(), t3.size(), 8);
        CHECK(r3r.hit && r3r.reuse_tokens == 3 * B, "newest t3 hits");
        auto st = r3.get_stats();
        CHECK(st.evictions == 1, "one eviction counted, got %llu", (unsigned long long) st.evictions);
        // joint accounting: other_cache_bytes consumes the same envelope
        registry r4;
        r4.init(make_key(6), config{B, 2 * one});
        CHECK(r4.publish(t1, 8, fake_state(1024), {}, 0), "pub under joint budget");
        CHECK(r4.publish(t2, 8, fake_state(1024), {}, one), "publish with other=one evicts t1");
        CHECK(!r4.lookup(t1.data(), t1.size(), 8).hit, "t1 evicted by joint accounting");
        CHECK(r4.lookup(t2.data(), t2.size(), 8).hit, "t2 survives");
    }

    // ---------- 9. oversize reject + dedup ----------
    {
        registry r5;
        r5.init(make_key(7), config{B, 512}); // tiny envelope
        CHECK(!r5.publish(toks, 8, fake_state(4096), {}, 0), "oversize blob rejected");
        auto st = r5.get_stats();
        CHECK(st.pub_rejects == 1, "pub_rejects counted");

        registry r6;
        r6.init(make_key(8), config{B, 0});
        CHECK(r6.would_duplicate(toks.data(), toks.size(), 8) == false, "no dup before publish");
        CHECK(r6.publish(toks, 8, fake_state(100), {}, 0), "pub first");
        CHECK(r6.would_duplicate(toks.data(), toks.size(), 8) == true, "dup detected after publish");
        CHECK(r6.would_duplicate(toks.data(), toks.size(), 16) == false, "dup is k-scoped");
        auto st6 = r6.get_stats();
        CHECK(st6.publishes == 1, "publishes counted");
        const bool dup_ok = r6.publish(toks, 8, fake_state(100), {}, 0);
        CHECK(dup_ok, "duplicate publish treated as success");
        auto st6b = r6.get_stats();
        CHECK(st6b.pub_dup_skips == 1 && st6b.publishes == 1, "dup skip counted, no second blob");
        CHECK(r6.blob_count() == 1, "still one blob");
    }

    // ---------- 10. multi-blob overlap: two donors sharing a prefix ----------
    {
        registry r7;
        r7.init(make_key(9), config{B, 0});
        std::vector<int32_t> shared(4 * B);
        for (size_t i = 0; i < shared.size(); ++i) shared[i] = int32_t(1000 + i);
        std::vector<int32_t> d1 = shared; auto extra1 = make_tokens(B, 11); d1.insert(d1.end(), extra1.begin(), extra1.end());
        std::vector<int32_t> d2 = shared; auto extra2 = make_tokens(B, 22); d2.insert(d2.end(), extra2.begin(), extra2.end());
        CHECK(r7.publish(d1, 8, fake_state(10), {}, 0), "publish donor1");
        CHECK(r7.publish(d2, 8, fake_state(10), {}, 0), "publish donor2");
        std::vector<int32_t> req = shared; auto req_extra = make_tokens(B, 33); req.insert(req.end(), req_extra.begin(), req_extra.end());
        auto res = r7.lookup(req.data(), req.size(), 8);
        CHECK(res.hit && res.reuse_tokens == 4 * B, "shared 4B prefix reusable from either donor, got %d", res.reuse_tokens);
        // LRU touch on hit: repeated hits keep the chosen blob alive
        auto res2 = r7.lookup(req.data(), req.size(), 8);
        CHECK(res2.hit, "repeat hit");
    }

    // ---------- 11. disabled registry is inert ----------
    {
        registry r8;
        r8.init(make_key(10), config{B, 0});
        r8.set_enabled(false);
        CHECK(!r8.publish(toks, 8, fake_state(10), {}, 0), "disabled: publish refused");
        CHECK(!r8.lookup(toks.data(), toks.size(), 8).hit, "disabled: lookup misses");
    }

    // ---------- 12. context checkpoints are carried verbatim ----------
    {
        registry r9;
        r9.init(make_key(11), config{B, 0});
        std::vector<checkpoint_snapshot> ckpts(2);
        ckpts[0].n_tokens = 512; ckpts[0].id_task = 3; ckpts[0].pos_min = 0; ckpts[0].pos_max = 511;
        ckpts[0].data_tgt.assign(64, 0xAB);
        ckpts[1].n_tokens = 1024; ckpts[1].data_dft.assign(32, 0xCD); ckpts[1].data_spec.assign(16, 0xEF);
        const size_t main_bytes = 4000;
        CHECK(r9.publish(toks, 8, fake_state(main_bytes), {}, 0, std::move(ckpts)), "publish with checkpoints");
        auto res = r9.lookup(toks.data(), toks.size(), 8);
        CHECK(res.hit && res.reuse_tokens == int(toks.size() / B) * B, "hit after ckpt publish");
        const registry::blob * b = r9.get_state(res.blob_id);
        CHECK(b != nullptr, "blob retrievable");
        if (b) {
            CHECK(b->ckpts.size() == 2, "both checkpoints carried, got %zu", b->ckpts.size());
            CHECK(b->ckpts.size() > 0 && b->ckpts[0].data_tgt.size() == 64 && b->ckpts[0].data_tgt[0] == 0xAB, "ckpt0 bytes verbatim");
            CHECK(b->ckpts.size() > 1 && b->ckpts[1].data_dft.size() == 32 && b->ckpts[1].data_dft[31] == 0xCD, "ckpt1 draft bytes verbatim");
            CHECK(b->ckpts.size() > 1 && b->ckpts[1].data_spec.size() == 16, "ckpt1 spec bytes verbatim");
            // nbytes must account for checkpoint payloads (RAM envelope fidelity)
            const size_t expect = main_bytes + toks.size() * sizeof(int32_t)
                                + (64 + 32 + 16) + 2 * (sizeof(int64_t) + sizeof(int32_t) + 2 * sizeof(int64_t));
            CHECK(b->nbytes() == expect, "nbytes includes ckpt bytes, got %zu want %zu", b->nbytes(), expect);
        }
    }

    printf("\n%d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
