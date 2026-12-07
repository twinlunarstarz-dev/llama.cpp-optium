#include "llama-cpu-expert-mailbox.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#define MOE_MBOX_MAX_SLOTS 128
#define MOE_MBOX_TMAX llama_moe_mailbox::MAX_NTOK

namespace {

constexpr size_t mbox_align16(size_t v) { return (v + 15) & ~size_t(16); }

struct mbox_geom {
    size_t off_ids = 0, off_wts = 0, off_act = 0, off_y = 0, stride_bytes = 0;
};

mbox_geom make_geom(int32_t k, int32_t ncap) {
    const size_t words_ids = 32;
    const size_t words_wts = words_ids + size_t(k) * MOE_MBOX_TMAX;
    const size_t words_act = words_wts + size_t(k) * MOE_MBOX_TMAX;
    const size_t words_y   = words_act + size_t(ncap) * MOE_MBOX_TMAX;
    return {
        words_ids * 4,
        words_wts * 4,
        words_act * 4,
        words_y   * 4,
        mbox_align16(words_y + size_t(ncap) * MOE_MBOX_TMAX) * 4,
    };
}

volatile uint32_t * mbox_word(uint8_t * base, size_t off_words) {
    return reinterpret_cast<volatile uint32_t *>(base + off_words * 4);
}

uint64_t mbox_now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct mbox_executor {
    ggml_context       * ctx  = nullptr;
    ggml_cgraph        * gf   = nullptr;
    ggml_tensor        * moe  = nullptr;   // aggregated MoE output, arena-resident
    ggml_backend_sched_t sched = nullptr;  // dedicated; serialised by the worker thread
};

struct mbox_entry {
    int           slot      = -1;
    ggml_tensor  * gate_up  = nullptr;
    ggml_tensor  * down     = nullptr;
    int64_t       n_embd    = 0;
    int32_t       k         = 0;
    uint8_t      * host     = nullptr;
    mbox_geom     g{};
    std::map<int32_t, mbox_executor *> execs;
};

struct mbox_runtime {
    std::mutex mtx;
    bool  inited          = false;
    bool  worker_started  = false;
    std::map<const void *, mbox_entry *> by_key;
    std::vector<int> free_slots;
    std::array<std::atomic<mbox_entry *>, MOE_MBOX_MAX_SLOTS> entries{};   // index == slot id
    ggml_backend_t cpu_backend = nullptr;
    std::atomic_bool stop{false};
    std::thread worker;
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> busy_ns{0};
};

mbox_runtime & rt() {
    static mbox_runtime singleton;
    return singleton;
}

bool weight_is_host(ggml_tensor * t) {
    // expert weights must live in plain host memory so the worker reads them
    // without UVM faults; model tensors never land in pinned staging buffers
    return t != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer);
}

// mirrors the tail of llm_graph_context::build_moe_ffn for the cache-miss
// (raw ids) case with fused gate_up and LLM_FFN_SILU, no bias/scales/norm/lora
mbox_executor * build_executor(mbox_entry & e, int32_t ntok) {
    auto found = e.execs.find(ntok);
    if (found != e.execs.end()) {
        return found->second;
    }

    const int64_t rows_gu = e.gate_up->ne[1];
    const int64_t n_ff    = rows_gu / 2;

    const size_t bytes_gu  = size_t(rows_gu) * e.k * (size_t) ntok * 4;
    const size_t bytes_mid = size_t(n_ff)   * e.k * (size_t) ntok * 4;
    const size_t bytes_exp = size_t(e.n_embd) * e.k * (size_t) ntok * 4;
    const size_t arena_sz  = GGML_PAD(bytes_gu + bytes_mid + bytes_exp + 262144, 4096);

    ggml_context * ctx = ggml_init({ .mem_size = arena_sz, .mem_buffer = nullptr, .no_alloc = false });
    if (ctx == nullptr) {
        fprintf(stderr, "%s: mailbox executor ggml_init failed (%zu MiB)\n", __func__, arena_sz >> 20);
        return nullptr;
    }

    // alias the pinned mailbox regions; reshape/view reproduce the live graph's
    // exact nb semantics for the mul_mat_id operands
    ggml_tensor * act2d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, e.n_embd, ntok);
    act2d->data = e.host + e.g.off_act;
    act2d->ne[3] = 1;
    ggml_tensor * act = ggml_reshape_3d(ctx, act2d, e.n_embd, 1, ntok);

    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, e.k, ntok);
    ids->data = e.host + e.g.off_ids;
    ids->ne[2] = 1;
    ids->ne[3] = 1;

    ggml_tensor * wts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, e.k, ntok);
    wts->data = e.host + e.g.off_wts;
    wts->ne[3] = 1;

    ggml_tensor * gu = ggml_mul_mat_id(ctx, e.gate_up, act, ids);
    ggml_tensor * gate = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
    ggml_tensor * up   = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], n_ff * gu->nb[0]);
    ggml_tensor * mid  = ggml_swiglu_split(ctx, gate, up);
    ggml_tensor * experts = ggml_mul_mat_id(ctx, e.down, mid, ids);
    experts = ggml_mul(ctx, experts, wts);

    ggml_tensor * slices[MOE_MBOX_TMAX] = { nullptr };
    for (int32_t i = 0; i < e.k; ++i) {
        slices[i] = ggml_view_2d(ctx, experts, e.n_embd, ntok, experts->nb[2], (int64_t) i * experts->nb[1]);
    }

    ggml_tensor * moe_out = slices[0];
    for (int32_t i = 1; i < e.k; ++i) {
        moe_out = ggml_add(ctx, moe_out, slices[i]);
    }
    if (e.k == 1) {
        moe_out = ggml_cont(ctx, moe_out);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, moe_out);

    // one private single-CPU-backend scheduler per executor: shape-stable,
    // allocation happens on the first graph_compute automatically
    ggml_backend_t cpu_only = ggml_backend_cpu_init();
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu_only, nullptr, 1, 256, true, false);
    if (sched == nullptr) {
        fprintf(stderr, "moe mailbox: private scheduler init failed\n");
        ggml_free(ctx);
        return nullptr;
    }

    auto * ex = new mbox_executor{ ctx, gf, moe_out, sched };
    e.execs[ntok] = ex;
    return ex;
}

void mailbox_worker_loop() {
    mbox_runtime & R = rt();
    std::vector<uint64_t> last_seen(MOE_MBOX_MAX_SLOTS, 0);

    while (!R.stop.load(std::memory_order_relaxed)) {
        bool did_any = false;
        const uint64_t t_start = mbox_now_ns();

        for (size_t s_slot = 0; s_slot < MOE_MBOX_MAX_SLOTS; ++s_slot) {
            mbox_entry * e = R.entries[s_slot].load(std::memory_order_acquire);
            if (e == nullptr || e->host == nullptr) {
                continue;
            }
            volatile uint32_t * req  = mbox_word(e->host, 0);
            volatile uint32_t * nt_w = mbox_word(e->host, 1);
            volatile uint32_t * done = mbox_word(e->host, 16);

            const uint32_t r = *req;
            if (r == 0 || r == last_seen[e->slot]) {
                continue;
            }
            did_any = true;

            uint32_t nt_raw = *nt_w;
            const int32_t nt = nt_raw < 1 ? 1 : (nt_raw > MOE_MBOX_TMAX ? MOE_MBOX_TMAX : (int32_t) nt_raw);

            mbox_executor * ex = build_executor(*e, nt);
            if (ex == nullptr) {
                *done = r;
                last_seen[e->slot] = r;
                continue;
            }

            if (ggml_backend_sched_graph_compute(ex->sched, ex->gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "moe mailbox: graph compute failed on slot %d ntok %d\n", e->slot, nt);
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            memcpy(e->host + e->g.off_y, ex->moe->data, (size_t) e->n_embd * (size_t) nt * 4);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *done = r;
            last_seen[e->slot] = r;
            R.requests.fetch_add(1, std::memory_order_relaxed);
        }

        if (did_any) {
            R.busy_ns.fetch_add(mbox_now_ns() - t_start, std::memory_order_relaxed);
        } else {
            // graduated backoff: a request arriving mid-stream must be picked up
            // almost immediately; a truly idle worker should not burn a core
            static int spins = 0;
            if (++spins < 4096) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
                spins = 2048; // re-probe frequently instead of deep sleep
            }
        }
    }
}

} // namespace

namespace llama_moe_mailbox {

bool enabled() {
    static const bool on = [] {
        const char * s = getenv("LLAMA_MOE_MAILBOX");
        return s != nullptr && atoi(s) != 0;
    }();
    return on;
}

int acquire(const layer_cfg & cfg) {
    const bool dbg = getenv("LLAMA_MOE_MAILBOX") != nullptr && getenv("LLAMA_MOE_MBOX_DEBUG") != nullptr;
    if (!enabled()) {
        return -1;
    }
    if (cfg.gate_up == nullptr || cfg.down == nullptr || cfg.il < 0) {
        if (dbg) { fprintf(stderr, "mbox rej: null cfg il=%d\n", cfg.il); }
        return -1;
    }
    if (cfg.gate_up->ne[0] != cfg.n_embd) {
        if (dbg) { fprintf(stderr, "mbox rej: gup ne0=%lld n_embd=%lld\n", (long long) cfg.gate_up->ne[0], (long long) cfg.n_embd); }
        return -1;
    }
    if (cfg.gate_up->ne[1] % 2 != 0 || cfg.down->ne[0] != cfg.gate_up->ne[1] / 2) {
        if (dbg) { fprintf(stderr, "mbox rej: geom gup=[%lld,%lld] down0=%lld\n", (long long) cfg.gate_up->ne[0], (long long) cfg.gate_up->ne[1], (long long) cfg.down->ne[0]); }
        return -1;
    }
    if (cfg.gate_up->type != cfg.down->type) {
        if (dbg) { fprintf(stderr, "mbox rej: type mismatch %d vs %d\n", (int) cfg.gate_up->type, (int) cfg.down->type); }
        return -1;
    }
    if (!weight_is_host(cfg.gate_up) || !weight_is_host(cfg.down)) {
        if (dbg) { fprintf(stderr, "mbox rej: weights not host-resident\n"); }
        return -1;
    }
    if (cfg.k <= 0 || cfg.k > MOE_MBOX_TMAX) {
        if (dbg) { fprintf(stderr, "mbox rej: k=%d\n", (int) cfg.k); }
        return -1;
    }

    auto & R = rt();
    std::lock_guard<std::mutex> lock(R.mtx);

    auto existing = R.by_key.find(cfg.gate_up);
    if (existing != R.by_key.end()) {
        return existing->second->slot;
    }

#ifdef GGML_USE_CUDA
    if (R.free_slots.empty()) {
        fprintf(stderr, "moe mailbox: slot pool exhausted\n");
        return -1;
    }

    if (!R.inited) {
        for (int s = MOE_MBOX_MAX_SLOTS - 1; s >= 0; --s) {
            R.free_slots.push_back(s);
        }
        R.inited = true;
    }

    const int32_t slot = R.free_slots.back();
    R.free_slots.pop_back();

    const int32_t k     = cfg.k;
    const int32_t ncap  = (int32_t) cfg.n_embd;
    mbox_geom g = make_geom(k, ncap);

    uint8_t * host = (uint8_t *) calloc(1, g.stride_bytes);
    if (host == nullptr) {
        R.free_slots.push_back(slot);
        return -1;
    }
    if (!ggml_cuda_moe_mailbox_set_slot(slot, host, k, ncap)) {
        fprintf(stderr, "moe mailbox: set_slot(%d) failed; mailbox disabled\n", slot);
        free(host);
        R.free_slots.push_back(slot);
        return -1;
    }

    auto * e = new mbox_entry{ slot, cfg.gate_up, cfg.down, cfg.n_embd, k, host, g, {} };
    R.by_key[cfg.gate_up] = e;
    R.entries[slot].store(e, std::memory_order_release);

    if (!R.worker_started) {
        R.worker = std::thread(mailbox_worker_loop);
        R.worker_started = true;
    }
#else
    return -1;
#endif

    fprintf(stderr, "moe mailbox: registered il=%d slot=%d k=%d n_embd=%ld ncap=%ld stride=%zu KiB\n",
            cfg.il, slot, k, (long) cfg.n_embd, (long) ncap, g.stride_bytes >> 10);
    return slot;
}

void shutdown() {
    auto & R = rt();
    std::lock_guard<std::mutex> lock(R.mtx);
    if (R.worker_started) {
        R.stop.store(true);
        R.worker.join();
        R.worker_started = false;
    }

    for (size_t s = 0; s < MOE_MBOX_MAX_SLOTS; ++s) {
        mbox_entry * e = R.entries[s].exchange(nullptr, std::memory_order_relaxed);
        delete e;
    }
    R.by_key.clear();
}

}
