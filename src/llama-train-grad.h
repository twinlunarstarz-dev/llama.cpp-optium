#pragma once

// Gradient engine for quantization-native training (plan §8 M4a).
//
// Contract:
//   * The model's training graph is rebuilt in a graph_result owned by this engine, the caller's
//     loss  L = <logits, G>  is appended to it, and the whole backward is expanded over that one
//     graph. Everything therefore lives in a single ggml context and is allocated by a single
//     ggml_backend_alloc_ctx_tensors call -- the same allocation pattern ggml_opt uses, so no
//     scheduler placement or buffer aliasing sits between the graph and its gradients.
//   * Gradients are read out to host F32 immediately and accumulated in host memory owned by this
//     object. A gradient is never accumulated in device memory, and never in a tensor the backend
//     scheduler has to copy between backends.
//   * No weight is ever converted to F32: the payload of the quantized tensor is the parameter.

#include <ggml.h>

#include <cstddef>
#include <cstdint>

struct llama_context;
struct llama_batch;

struct llama_train_grad;

typedef struct {
    uint32_t seq;        // tokens per micro-batch (must equal n_ubatch == n_ctx)
    bool     cpu_only;   // true: every tensor must be host-resident and compute runs on the CPU
    bool     verbose;
    uint32_t n_threads;  // threads for the segment backend when it is the CPU backend
    bool     whole_backward; // true: expand the backward over the whole graph (needs ~98 GiB at 4B)
} llama_train_grad_params;

struct llama_train_grad * llama_train_grad_init(struct llama_context * ctx, const llama_train_grad_params * p);
void llama_train_grad_free(struct llama_train_grad * g);

// Build (once) + allocate (once) + compute the model forward for one batch, leaving the graph live.
bool llama_train_grad_forward(struct llama_train_grad * g, const struct llama_batch * batch);

// Logits of the forward just computed, copied to host (row-major, ne0 = n_vocab).
const float * llama_train_grad_logits(struct llama_train_grad * g, size_t * n_logits);

// Reverse pass: dlogits is dL/dlogits on the host, [n_vocab x n_tokens]. Accumulates dL/dw for
// every trainable tensor into host memory. The forward of the same batch must have run first.
bool llama_train_grad_backward(struct llama_train_grad * g, const float * dlogits, size_t n_dlogits);
// same contract, backward expanded one virtual-layer segment at a time (the memory-bounded path)
bool llama_train_grad_backward_segmented(struct llama_train_grad * g, const float * dlogits,
                                         size_t n_dlogits);

void llama_train_grad_zero_grads(struct llama_train_grad * g);
void llama_train_grad_free_grads(struct llama_train_grad * g);

float * llama_train_grad_grad(struct llama_train_grad * g, struct ggml_tensor * w);
int64_t llama_train_grad_offset(const struct llama_train_grad * g, struct ggml_tensor * w);

int64_t llama_train_grad_n_trainable(const struct llama_train_grad * g);
struct ggml_tensor * llama_train_grad_trainable(const struct llama_train_grad * g, int64_t i);

int64_t llama_train_grad_n_segments(const struct llama_train_grad * g);
int64_t llama_train_grad_n_elems(const struct llama_train_grad * g);
int64_t llama_train_grad_n_nonfinite(const struct llama_train_grad * g);
int64_t llama_train_grad_n_touched(const struct llama_train_grad * g);
int64_t llama_train_grad_n_tensors(const struct llama_train_grad * g);
double llama_train_grad_max_abs(const struct llama_train_grad * g);
