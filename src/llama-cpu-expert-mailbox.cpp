#include "llama-cpu-expert-mailbox.h"

#include <chrono>
#include <ctime>

#if defined(__x86_64__) || defined(__i386__)
#include <emmintrin.h>
#endif

namespace {

// Spin budget before napping, mirrors Strata wait_req: a request that never
// comes must not burn a core indefinitely.
constexpr auto SPIN_BUDGET = std::chrono::milliseconds(2);
constexpr auto NAP_PERIOD  = std::chrono::microseconds(50);

inline void spin_once() {
#if defined(__SSE2_MATH__) || (defined(__x86_64__) && defined(__SSE2__))
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

inline uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool seq_ahead(uint32_t v, uint32_t seq) {
    return v != 0 && static_cast<int32_t>(v - seq) >= 0;
}

}

bool moe_mailbox_worker::init(std::vector<moe_mailbox_layer> layers, size_t stride,
                              moe_mailbox_compute_fn compute) {
    if (layers.empty() || !compute || stride == 0) {
        return false;
    }
    for (auto & l : layers) {
        if (!l.mb || l.k <= 0 || l.n <= 0) {
            return false;
        }
    }
    m_layers  = std::move(layers);
    m_compute = std::move(compute);
    m_stop.store(false);
    m_seq.store(0);
    (void) stride;
    m_thread = std::thread([this] { run(); });
    return true;
}

moe_mailbox_worker::~moe_mailbox_worker() {
    stop();
}

void moe_mailbox_worker::stop() {
    if (m_thread.joinable()) {
        m_stop.store(true);
        m_thread.join();
    }
}

void moe_mailbox_worker::run() {
    uint32_t last_seq = 0;
    while (!m_stop.load(std::memory_order_relaxed)) {
        const uint32_t target = m_seq.load(std::memory_order_acquire);
        if (target == last_seq || target == 0) {
            spin_once();
            std::this_thread::sleep_for(NAP_PERIOD);
            continue;
        }
        last_seq = target;

        const uint64_t t0 = now_ns();
        for (const moe_mailbox_layer & l : m_layers) {
            volatile uint32_t * req  = word(l, moe_mailbox_layer::REQ);
            volatile uint32_t * skip = word(l, moe_mailbox_layer::SKIP);

            uint32_t r = 0;
            auto started = std::chrono::steady_clock::now();
            for (;;) {
                r = *req;
                if (r == target || seq_ahead(r, target) || seq_ahead(*skip, target)) {
                    break;
                }
                if (m_stop.load(std::memory_order_relaxed)) {
                    return;
                }
                const auto elapsed = std::chrono::steady_clock::now() - started;
                if (elapsed < SPIN_BUDGET) {
                    spin_once();
                } else {
                    std::this_thread::sleep_for(NAP_PERIOD);
                }
            }
            if (r != target) {
                continue;
            }

            std::atomic_thread_fence(std::memory_order_seq_cst);
            const int32_t nt_raw = static_cast<int32_t>(*word(l, moe_mailbox_layer::NTOK));
            const int32_t nt = nt_raw < 1 ? 1 : (nt_raw > static_cast<int32_t>(moe_mailbox_layer::TMAX)
                                            ? static_cast<int32_t>(moe_mailbox_layer::TMAX) : nt_raw);
            m_compute(l, target, nt);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *word(l, moe_mailbox_layer::DONE) = target;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        m_busy_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        m_requests.fetch_add(1, std::memory_order_relaxed);
    }
}