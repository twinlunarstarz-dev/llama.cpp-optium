#pragma once

// Weight residency for the quantized trainer.
//
// The pager owns no arithmetic: it decides which tier each trainable tensor lives in, proves the
// tensor is materialised before a segment runs, writes the quantized payload back for tiers below
// VRAM, and carries boundary activations between segments. The update itself is
// apply_update_blockwise(); this layer only moves and accounts for bytes.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct llama_model;

typedef enum {
    LLAMA_TRAIN_TIER_VRAM = 0,
    LLAMA_TRAIN_TIER_RAM  = 1,
    LLAMA_TRAIN_TIER_NVME = 2,
} llama_train_tier;

typedef struct {
    llama_train_tier tier;
    uint32_t n_segments;        /* 3: input / recurrent / output */
    size_t   vram_budget;       /* bytes; 0 = auto */
    size_t   ram_budget;        /* bytes; 0 = auto */
    uint32_t seq, grad_accum, n_loops;
    const char * checkpoint_dir; /* required for NVME tier */
} llama_train_pager_params;

typedef struct llama_train_pager llama_train_pager;

llama_train_pager * llama_train_pager_init(const struct llama_model * model, const llama_train_pager_params * p);
void   llama_train_pager_free(llama_train_pager *);

// Make the segment's weights available for compute. Returns false if a tensor has no storage.
bool   llama_train_pager_begin_segment(llama_train_pager *, uint32_t seg);

// Persist the segment's weights after the update has been applied. NVME tier writes the payload
// and verifies its checksum on read-back; VRAM/RAM tiers only mark the journal.
bool   llama_train_pager_commit_segment(llama_train_pager *, uint32_t seg);

bool   llama_train_pager_end_step(llama_train_pager *);

// A model loaded with mmap has PROT_READ|MAP_SHARED weights: writes fault. Promotion copies a
// segment's payload into a private writable host buffer and repoints the tensor at it, so the
// in-place update is legal under any load mode. Bytes are copied, never converted.
bool   llama_train_pager_promote(llama_train_pager *, uint32_t seg, size_t * n_promoted,
                                char * err, size_t err_len);
bool   llama_train_pager_is_writable(const llama_train_pager *, uint32_t seg);

void * llama_train_pager_save_boundary(llama_train_pager *, uint32_t seg, const char * name, const void * data, size_t bytes);
void * llama_train_pager_load_boundary(llama_train_pager *, uint32_t seg, const char * name);

size_t llama_train_pager_bytes(const llama_train_pager *, size_t out[3]); /* vram, ram, disk */

// Introspection for the driver and its gates.
uint32_t llama_train_pager_n_tensors(const llama_train_pager *, uint32_t seg);
struct ggml_tensor * llama_train_pager_tensor(const llama_train_pager *, uint32_t seg, uint32_t idx);
size_t   llama_train_pager_segment_bytes(const llama_train_pager *, uint32_t seg);
uint64_t llama_train_pager_boundary_checksum(const llama_train_pager *, uint32_t seg);
int64_t  llama_train_pager_step(const llama_train_pager *);
