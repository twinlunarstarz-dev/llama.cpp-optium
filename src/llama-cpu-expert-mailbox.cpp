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

// caps the shared CPU backend's threadpool so the mailbox worker cannot
// oversubscribe the inference budget while the GUI stays primary
int mbox_threads() {
    static const int n = [] {
        const char * s = getenv("LLAMA_MOE_MAILBOX_THREADS");
        const int v = s != nullptr ? atoi(s) : 4;
        return v > 0 ? v : 4;
    }();
    return n;
}

// LLAMA_MOE_MBOX_STATS=<seconds>: emit periodic stderr engagement telemetry
int mbox_stats_period_s() {
    static const int p = [] {
        const char * s = getenv("LLAMA_MOE_MBOX_STATS");
        return s != nullptr ? atoi(s) : 0;
    }();
    return p;
}

struct mbox_executor {
    ggml_context       * ctx  = nullptr;
    ggml_cgraph        * gf   = nullptr;
    ggml_tensor        * moe  = nullptr;   // aggregated MoE output, arena-resident
    ggml_backend_sched_t sched = nullptr;  // dedicated; serialised by the worker thread
};

struct mbox_entry {
    int           slot      = -1;
    ggml_tensor  * gate_up  = nullptr;   // fused shape (null for split)
    ggml_tensor  * up       = nullptr;   // split shape
    ggml_tensor  * gate     = nullptr;   // split shape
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
    // registry key includes k: a lane switch to a different expert count must not
    // reuse a slot whose geometry was built for another k
    std::map<std::pair<const void *, int32_t>, mbox_entry *> by_key;
    std::vector<int> free_slots;
    std::array<std::atomic<mbox_entry *>, MOE_MBOX_MAX_SLOTS> entries{};   // index == slot id
    ggml_backend_t cpu_backend = nullptr;
    std::atomic_bool stop{false};
    std::thread worker;
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> busy_ns{0};
    std::atomic<uint64_t> builds{0};
    std::atomic<uint64_t> slot_req[MOE_MBOX_MAX_SLOTS]{};
    uint64_t             t_start_ns = 0;   // set by the worker thread at start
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

    const bool split = e.gate_up == nullptr;

    size_t bytes_out = 0;
    if (!split) {
        const int64_t rows_gu = e.gate_up->ne[1];
        const int64_t n_ff    = rows_gu / 2;
        const size_t bytes_gu  = size_t(rows_gu) * e.k * (size_t) ntok * 4;
        const size_t bytes_mid = size_t(n_ff)   * e.k * (size_t) ntok * 4;
        const size_t bytes_exp = size_t(e.n_embd) * e.k * (size_t) ntok * 4;
        bytes_out = bytes_gu + bytes_mid + bytes_exp;
    } else {
        // split tail: up/gate mmid outputs, swiglu mid (keeps operand-a shape),
        // weighted down output, then the k-way slice-add chain (each n_embd x ntok)
        const int64_t rows_up   = e.up->ne[1];
        const int64_t rows_gate = e.gate->ne[1];
        bytes_out = size_t(rows_up + rows_gate + rows_gate + 2 * e.n_embd + e.k)
                    * e.k * (size_t) ntok * 4;
    }
    const size_t arena_sz = GGML_PAD(bytes_out + 262144, 4096);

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

    ggml_tensor * experts = nullptr;
    if (!split) {
        // fused shape: v1 executor op order, unchanged
        const int64_t n_ff = e.gate_up->ne[1] / 2;
        ggml_tensor * gu = ggml_mul_mat_id(ctx, e.gate_up, act, ids);
        ggml_tensor * gate = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
        ggml_tensor * up   = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], n_ff * gu->nb[0]);
        ggml_tensor * mid  = ggml_swiglu_split(ctx, gate, up);
        experts = ggml_mul_mat_id(ctx, e.down, mid, ids);
        experts = ggml_mul(ctx, experts, wts);
    } else {
        // split shape: mirrors the classic build_moe_ffn tail op-for-op
        // (up mmid -> gate mmid -> swiglu_split(gate, up) -> down mmid -> wts mul)
        ggml_tensor * up_o   = ggml_mul_mat_id(ctx, e.up,   act, ids);
        ggml_tensor * gate_o = ggml_mul_mat_id(ctx, e.gate, act, ids);
        ggml_tensor * mid    = ggml_swiglu_split(ctx, gate_o, up_o);
        experts = ggml_mul_mat_id(ctx, e.down, mid, ids);
        experts = ggml_mul(ctx, experts, wts);
    }

    // k x view_2d slices -> add chain -> cont iff k==1 (classic tail ending).
    // dynamic sizing: k is bounded by MAX_K, not by the token cap TMAX
    std::vector<ggml_tensor *> slices(e.k, nullptr);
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

    // one shared CPU backend for all executors (the worker thread is the only
    // consumer, so access is serialised); thread count capped via env so the
    // mailbox cannot oversubscribe the box while the GUI stays primary
    auto & R = rt();
    if (R.cpu_backend == nullptr) {
        R.cpu_backend = ggml_backend_cpu_init();
        if (R.cpu_backend != nullptr) {
            ggml_backend_cpu_set_n_threads(R.cpu_backend, mbox_threads());
        }
    }
    if (R.cpu_backend == nullptr) {
        fprintf(stderr, "moe mailbox: shared cpu backend init failed\n");
        ggml_free(ctx);
        return nullptr;
    }
    ggml_backend_t be = R.cpu_backend;
    ggml_backend_sched_t sched = ggml_backend_sched_new(&be, nullptr, 1, 256, true, false);
    if (sched == nullptr) {
        fprintf(stderr, "moe mailbox: private scheduler init failed\n");
        ggml_free(ctx);
        return nullptr;
    }

    auto * ex = new mbox_executor{ ctx, gf, moe_out, sched };
    e.execs[ntok] = ex;
    R.builds.fetch_add(1, std::memory_order_relaxed);
    return ex;
}

void mailbox_worker_loop() {
    mbox_runtime & R = rt();
    R.t_start_ns = mbox_now_ns();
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
            R.slot_req[e->slot].fetch_add(1, std::memory_order_relaxed);
        }

        const int stats_s = mbox_stats_period_s();
        if (stats_s > 0) {
            static uint64_t last_emit = 0;
            const uint64_t now = mbox_now_ns();
            if (last_emit == 0 || now - last_emit >= (uint64_t) stats_s * 1000000000ULL) {
                last_emit = now;
                size_t active = 0;
                uint64_t max_slot = 0;
                for (size_t i = 0; i < MOE_MBOX_MAX_SLOTS; ++i) {
                    if (R.entries[i].load(std::memory_order_relaxed) != nullptr) {
                        ++active;
                    }
                    const uint64_t sr = R.slot_req[i].load(std::memory_order_relaxed);
                    if (sr > max_slot) {
                        max_slot = sr;
                    }
                }
                fprintf(stderr,
                        "[mbox-stats] t=%.1fs req=%llu busy_ms=%llu builds=%llu active_slots=%zu max_slot_req=%llu\n",
                        (double) (now - R.t_start_ns) / 1e9,
                        (unsigned long long) R.requests.load(std::memory_order_relaxed),
                        (unsigned long long) (R.busy_ns.load(std::memory_order_relaxed) / 1000000ULL),
                        (unsigned long long) R.builds.load(std::memory_order_relaxed),
                        active,
                        (unsigned long long) max_slot);
            }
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
    const bool fused = cfg.gate_up != nullptr;
    const bool split = !fused && cfg.up != nullptr && cfg.gate != nullptr && cfg.down != nullptr;
    if ((!fused && !split) || cfg.il < 0) {
        if (dbg) { fprintf(stderr, "mbox rej: null cfg il=%d\n", cfg.il); }
        return -1;
    }
    ggml_tensor * key = fused ? cfg.gate_up : cfg.up;
    if (fused) {
        if (cfg.down == nullptr) {
            if (dbg) { fprintf(stderr, "mbox rej: fused null down il=%d\n", cfg.il); }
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
    } else {
        // split form (what the served Qwen4 conversions carry): validate the
        // same invariants the classic path relies on, per tensor
        if (cfg.up->ne[0] != cfg.n_embd || cfg.gate->ne[0] != cfg.n_embd) {
            if (dbg) { fprintf(stderr, "mbox rej: split ne0 up=%lld gate=%lld n_embd=%lld\n", (long long) cfg.up->ne[0], (long long) cfg.gate->ne[0], (long long) cfg.n_embd); }
            return -1;
        }
        if (cfg.up->ne[1] != cfg.gate->ne[1] || cfg.down->ne[0] != cfg.up->ne[1]) {
            if (dbg) { fprintf(stderr, "mbox rej: split geom up1=%lld gate1=%lld down0=%lld\n", (long long) cfg.up->ne[1], (long long) cfg.gate->ne[1], (long long) cfg.down->ne[0]); }
            return -1;
        }
        if (cfg.up->type != cfg.gate->type || cfg.up->type != cfg.down->type) {
            if (dbg) { fprintf(stderr, "mbox rej: split type mismatch %d/%d/%d\n", (int) cfg.up->type, (int) cfg.gate->type, (int) cfg.down->type); }
            return -1;
        }
        if (!weight_is_host(cfg.up) || !weight_is_host(cfg.gate) || !weight_is_host(cfg.down)) {
            if (dbg) { fprintf(stderr, "mbox rej: split weights not host-resident\n"); }
            return -1;
        }
    }
    // NVFP4 needs an accumulator override the replay does not mirror
    const bool nvfp4 = fused
        ? cfg.gate_up->type == GGML_TYPE_NVFP4
        : cfg.up->type == GGML_TYPE_NVFP4 || cfg.gate->type == GGML_TYPE_NVFP4 || cfg.down->type == GGML_TYPE_NVFP4;
    if (nvfp4) {
        if (dbg) { fprintf(stderr, "mbox rej: nvfp4\n"); }
        return -1;
    }
    // TMAX bounds TOKENS only; k has its own cap (live presets force k=18)
    if (cfg.k <= 0 || cfg.k > MAX_K) {
        if (dbg) { fprintf(stderr, "mbox rej: k=%d\n", (int) cfg.k); }
        return -1;
    }

    auto & R = rt();
    std::lock_guard<std::mutex> lock(R.mtx);

    const auto reg_key = std::make_pair((const void *) key, cfg.k);
    auto existing = R.by_key.find(reg_key);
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

    auto * e = new mbox_entry{ slot, cfg.gate_up, cfg.up, cfg.gate, cfg.down, cfg.n_embd, k, host, g, {} };
    R.by_key[reg_key] = e;
    R.entries[slot].store(e, std::memory_order_release);

    if (!R.worker_started) {
        R.worker = std::thread(mailbox_worker_loop);
        R.worker_started = true;
    }
#else
    return -1;
#endif

    fprintf(stderr, "moe mailbox: registered il=%d slot=%d shape=%s k=%d n_embd=%ld ncap=%ld stride=%zu KiB up=%p gate=%p down=%p\n",
            cfg.il, slot, fused ? "fused" : "split", k, (long) cfg.n_embd, (long) ncap, g.stride_bytes >> 10,
            (void *) cfg.up, (void *) cfg.gate, (void *) cfg.down);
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
