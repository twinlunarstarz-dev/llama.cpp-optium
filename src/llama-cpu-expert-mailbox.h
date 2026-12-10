#pragma once

#include "ggml.h"

#include <cstdint>

// Async CPU-expert path (RustingStrata mailbox shape) for Qwen4 routed experts.
// Env-gated (LLAMA_MOE_MAILBOX=1); acquire() returns -1 whenever the classic
// build_moe_ffn path must be used instead.

namespace llama_moe_mailbox {

struct layer_cfg {
    ggml_tensor * gate_up = nullptr;   // fused expert stack [n_embd, 2*n_ff, n_expert]
    ggml_tensor * up      = nullptr;   // split form: up expert stack   [n_embd, n_ff, n_expert]
    ggml_tensor * gate    = nullptr;   // split form: gate expert stack [n_embd, n_ff, n_expert]
    ggml_tensor * down    = nullptr;   // expert stack                  [n_ff,   n_embd, n_expert] transposed layout per mul_mat_id
    int64_t       n_embd  = 0;
    int32_t       k       = 0;         // experts used per token (bounded by MAX_K, not MAX_NTOK)
    int           il      = -1;
};

// decode-batch capacity served by one mailbox slot; larger batches (prefill
// ubatches, big draft verification) fall back to the classic graph path.
// Bounds TOKENS only - k has its own cap below.
constexpr int32_t MAX_NTOK = 17;

// maximum experts-per-token a slot may register for; independent of MAX_NTOK
// because live presets force expert_used_count above the decode batch cap
constexpr int32_t MAX_K = 64;

bool enabled();

// Registers the layer on first sight (idempotent per registry key: the routing
// tensor pointer AND k). A layer previously registered with a different k gets its
// own slot instead of reusing one sized for the wrong expert count.
// Under slot-pool pressure the registry recycles least-recently-used entries whose
// k differs from this request's k (quiescence-checked retirement), so distinct-k
// lane churn cannot exhaust the pool into permanent classic fallback.
// Returns the slot index, or -1 when the mailbox path cannot serve this layer.
int acquire(const layer_cfg & cfg);

void shutdown();

}
