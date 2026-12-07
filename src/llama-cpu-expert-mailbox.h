#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

// Host-pinned per-layer mailboxes for async CPU expert compute (RustingStrata shape).
// GPU dispatch kernel writes routing ids/weights/activation and raises REQ (or SKIP when
// nothing missed); the worker computes missed experts and raises DONE; the GPU combine
// kernel spins on DONE only for layers that raised REQ.

struct moe_mailbox_layer {
    static constexpr size_t REQ     = 0;
    static constexpr size_t NTOK    = 1;
    static constexpr size_t SKIP    = 2;
    static constexpr size_t VERDICT = 8;
    static constexpr size_t DONE    = 16;
    static constexpr size_t IDS     = 32;
    static constexpr size_t TMAX    = 17;

    int32_t       il            = -1;
    uint8_t      *mb            = nullptr;   // resolved base of this layer's stride
    const uint8_t *gate_w       = nullptr;   // expert weight block bases (mapped/buffer mem)
    const uint8_t *up_w         = nullptr;
    const uint8_t *down_w       = nullptr;
    size_t        gate_stride   = 0;         // bytes per expert within each block
    size_t        up_stride     = 0;
    size_t        down_stride   = 0;
    size_t        n_expert      = 0;
    int32_t       k             = 0;         // routed experts per token
    int32_t       n             = 0;         // hidden dim, f32 count
    size_t        h_off         = 0;         // word offset: normed activations, TMAX*n f32
    size_t        y_off         = 0;         // word offset: weighted results, TMAX*n f32
};

using moe_mailbox_compute_fn = std::function<void(const moe_mailbox_layer &, uint32_t seq, int32_t ntok)>;

class moe_mailbox_worker {
public:
    moe_mailbox_worker() = default;
    ~moe_mailbox_worker();

    bool init(std::vector<moe_mailbox_layer> layers, size_t stride, moe_mailbox_compute_fn compute);
    void stop();

    uint32_t next_seq() { return m_seq.fetch_add(1) + 1; }
    uint64_t busy_ns() const { return m_busy_ns.load(std::memory_order_relaxed); }
    uint64_t requests_served() const { return m_requests.load(std::memory_order_relaxed); }

    static volatile uint32_t * word(const moe_mailbox_layer & l, size_t off) {
        return reinterpret_cast<volatile uint32_t *>(l.mb + off * sizeof(uint32_t));
    }

private:
    void run();

    std::vector<moe_mailbox_layer> m_layers;
    moe_mailbox_compute_fn         m_compute;
    std::atomic_bool               m_stop     { false };
    std::atomic<uint32_t>          m_seq      { 0 };
    std::atomic<uint64_t>          m_busy_ns  { 0 };
    std::atomic<uint64_t>          m_requests { 0 };
    std::thread                    m_thread;
};