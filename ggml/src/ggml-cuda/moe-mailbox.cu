#include "moe-mailbox.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

ggml_cuda_mbox::slot_state g_slots[GGML_MOE_MBOX_MAX_SLOTS];
std::once_flag              g_tickets_once;
uint32_t                  * g_tickets = nullptr;

uint32_t * tickets_init() {
    if (g_tickets == nullptr) {
        cudaMalloc(&g_tickets, sizeof(uint32_t) * 2 * GGML_MOE_MBOX_MAX_SLOTS);
        cudaMemset(g_tickets, 0, sizeof(uint32_t) * 2 * GGML_MOE_MBOX_MAX_SLOTS);
    }
    return g_tickets;
}

inline constexpr size_t OFF_REQ = 0;
inline constexpr size_t OFF_NTOK = 4;
inline constexpr size_t OFF_DONE = 16 * 4;

__global__ void moe_dispatch_kernel(
        uint8_t * mb, uint32_t * ticket,
        const float * act, const int32_t * ids, const float * wts,
        int n_embd, int k, int ntok,
        size_t off_ids_b, size_t off_wts_b, size_t off_act_b) {
    __shared__ uint32_t t_s;
    if (threadIdx.x == 0) {
        t_s = atomicAdd(ticket, 1u) + 1u;
        *(volatile uint32_t *)(mb + OFF_NTOK) = (uint32_t) ntok;
    }
    __syncthreads();
    const uint32_t t = t_s;

    const int n_act = n_embd * ntok;
    const int n_i32 = k * ntok;
    float * dst_act = (float *)(mb + off_act_b);
    for (int i = threadIdx.x; i < n_act; i += blockDim.x) {
        dst_act[i] = act[i];
    }
    int32_t * dst_ids = (int32_t *)(mb + off_ids_b);
    for (int i = threadIdx.x; i < n_i32; i += blockDim.x) {
        dst_ids[i] = ids[i];
    }
    float * dst_wts = (float *)(mb + off_wts_b);
    for (int i = threadIdx.x; i < n_i32; i += blockDim.x) {
        dst_wts[i] = wts[i];
    }

    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile uint32_t *)(mb + OFF_REQ) = t;
    }
}

__global__ void moe_combine_kernel(
        uint8_t * mb, uint32_t * ticket, float * dst,
        int n_embd, int ntok, size_t off_y_b, int spin_limit) {
    __shared__ uint32_t t_s;
    if (threadIdx.x == 0) {
        t_s = atomicAdd(ticket, 1u) + 1u;
    }
    __syncthreads();
    const uint32_t t = t_s;

    volatile uint32_t * done = (volatile uint32_t *)(mb + OFF_DONE);
    long spins = 0;
    bool timed_out = false;
    while ((int32_t)(*done - (int32_t)t) < 0) {
        __nanosleep(64);
        if (++spins > spin_limit) {
            timed_out = true;
            break;
        }
    }
    if (timed_out && threadIdx.x == 0) {
        printf("moe-mailbox: combine spin timeout (slot ticket %u); worker stalled\n", t);
    }

    const int n = n_embd * ntok;
    const float * src_y = (const float *)(mb + off_y_b);
    if (!timed_out) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            dst[i] = src_y[i];
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            dst[i] = 0.0f;
        }
    }
}

}

extern "C" bool ggml_cuda_moe_mailbox_set_slot(int32_t slot, void * host_base, int32_t k, int32_t ncap) {
    if (slot < 0 || slot >= GGML_MOE_MBOX_MAX_SLOTS || !host_base || k <= 0 || ncap <= 0) {
        return false;
    }
    const size_t bytes = ggml_cuda_mbox::stride_words(k, ncap) * sizeof(uint32_t);

    std::call_once(g_tickets_once, tickets_init);

    auto & s = g_slots[slot];
    s.k    = k;
    s.ncap = ncap;

    cudaError_t err = cudaHostGetDevicePointer(&s.dev_base, host_base, 0);
    if (err != cudaSuccess) {
        err = cudaHostRegister(host_base, bytes, cudaHostRegisterMapped);
        if (err != cudaSuccess) {
            fprintf(stderr, "moe-mailbox: cudaHostRegister failed (%s)\n", cudaGetErrorString(err));
            return false;
        }
        err = cudaHostGetDevicePointer(&s.dev_base, host_base, 0);
        if (err != cudaSuccess) {
            fprintf(stderr, "moe-mailbox: cudaHostGetDevicePointer failed (%s)\n", cudaGetErrorString(err));
            return false;
        }
    }
    s.tickets = g_tickets + 2 * size_t(slot);
    return true;
}

ggml_cuda_mbox::slot_state * ggml_cuda_moe_mailbox_get_slot(int32_t slot) {
    if (slot < 0 || slot >= GGML_MOE_MBOX_MAX_SLOTS) {
        return nullptr;
    }
    return &g_slots[slot];
}

int ggml_cuda_mbox_spin_limit() {
    static const int limit = [] {
        const char * s = getenv("GGML_MOE_MAILBOX_SPIN");
        return s != nullptr ? atoi(s) : 50000000;
    }();
    return limit;
}

void ggml_cuda_op_moe_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * act = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const ggml_tensor * wts = dst->src[2];

    GGML_ASSERT(act->type == GGML_TYPE_F32);
    GGML_ASSERT(act->nb[1] == act->nb[0] * act->ne[0]); // contiguous rows, linear copy contract
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(wts->type == GGML_TYPE_F32);

    const int32_t slot = ggml_get_op_params_i32(dst, 0);
    auto * st = ggml_cuda_moe_mailbox_get_slot(slot);
    GGML_ASSERT(st != nullptr && st->dev_base != nullptr);

    const int64_t n_embd = act->ne[0];
    const int64_t ntok   = ids->ne[1];
    const int64_t k      = ids->ne[0];
    GGML_ASSERT(ntok >= 1 && ntok <= GGML_MOE_MBOX_TMAX);
    GGML_ASSERT(k == st->k && n_embd <= st->ncap);

    const dim3 block_dims(1024, 1, 1);
    const dim3 grid_dims(1, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(moe_dispatch_kernel, launch_params,
            (uint8_t *) st->dev_base, st->tickets,
            (const float *) act->data, (const int32_t *) ids->data, (const float *) wts->data,
            (int) n_embd, (int) k, (int) ntok,
            ggml_cuda_mbox::off_ids(k) * sizeof(uint32_t),
            ggml_cuda_mbox::off_wts(k) * sizeof(uint32_t),
            ggml_cuda_mbox::off_act(k, st->ncap) * sizeof(uint32_t));
}

void ggml_cuda_op_moe_combine(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int32_t slot = ggml_get_op_params_i32(dst, 0);
    const int32_t k    = ggml_get_op_params_i32(dst, 1);
    auto * st = ggml_cuda_moe_mailbox_get_slot(slot);
    GGML_ASSERT(st != nullptr && st->dev_base != nullptr);

    const int64_t n_embd = dst->ne[0];
    const int64_t ntok   = dst->ne[1];
    GGML_ASSERT(n_embd <= st->ncap);

    const dim3 block_dims(1024, 1, 1);
    const dim3 grid_dims(1, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(moe_combine_kernel, launch_params,
            (uint8_t *) st->dev_base, st->tickets + 1,
            (float *) dst->data,
            (int) n_embd, (int) ntok,
            ggml_cuda_mbox::off_y(k, st->ncap) * sizeof(uint32_t),
            ggml_cuda_mbox_spin_limit());
}