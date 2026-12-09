#pragma once

#include "common.cuh"
#include "ggml.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#define GGML_MOE_MBOX_TMAX 17
#define GGML_MOE_MBOX_MAX_SLOTS 128

namespace ggml_cuda_mbox {

constexpr size_t align16(size_t v) { return (v + 15) & ~size_t(15); }

// offsets in u32 words within one slot stride; mirrored by the CPU worker
constexpr size_t off_ids (int32_t k)                          { return 32; }
constexpr size_t off_wts (int32_t k)                          { return 32 + size_t(k) * GGML_MOE_MBOX_TMAX; }
constexpr size_t off_act (int32_t k, int32_t ncap)            { return off_wts(k) + size_t(k) * GGML_MOE_MBOX_TMAX; }
constexpr size_t off_y   (int32_t k, int32_t ncap)            { return off_act(k, ncap) + size_t(ncap) * GGML_MOE_MBOX_TMAX; }
constexpr size_t stride_words(int32_t k, int32_t ncap)        { return align16(off_y(k, ncap) + size_t(ncap) * GGML_MOE_MBOX_TMAX); }

struct slot_state {
    void     * dev_base = nullptr;
    uint32_t * tickets  = nullptr;   // dispatch counter at [slot*2], combine at [slot*2+1]
    int32_t   k         = 0;
    int32_t   ncap      = 0;
};

}

extern "C" bool ggml_cuda_moe_mailbox_set_slot(int32_t slot, void * host_base, int32_t k, int32_t ncap);
ggml_cuda_mbox::slot_state * ggml_cuda_moe_mailbox_get_slot(int32_t slot);

void ggml_cuda_op_moe_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_moe_combine (ggml_backend_cuda_context & ctx, ggml_tensor * dst);
