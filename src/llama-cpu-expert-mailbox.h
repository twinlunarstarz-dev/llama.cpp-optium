#pragma once

#include "ggml.h"

#include <cstdint>

// Async CPU-expert path (RustingStrata mailbox shape) for Qwen4 routed experts.
// Env-gated (LLAMA_MOE_MAILBOX=1); acquire() returns -1 whenever the classic
// build_moe_ffn path must be used instead.

namespace llama_moe_mailbox {

struct layer_cfg {
    ggml_tensor * gate_up = nullptr;   // fused expert stack [n_embd, 2*n_ff, n_expert]
    ggml_tensor * down    = nullptr;   // expert stack       [n_ff,   n_embd, n_expert] transposed layout per mul_mat_id
    int64_t       n_embd  = 0;
    int32_t       k       = 0;         // experts used per token
    int           il      = -1;
};

// decode-batch capacity served by one mailbox slot; larger batches (prefill
// ubatches, big draft verification) fall back to the classic graph path
constexpr int32_t MAX_NTOK = 17;

bool enabled();

// Registers the layer on first sight (idempotent per gate_up tensor pointer).
// Returns the slot index, or -1 when the mailbox path cannot serve this layer.
int acquire(const layer_cfg & cfg);

void shutdown();

}
