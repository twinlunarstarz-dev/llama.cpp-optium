// fd_probe — element-level read/perturb/read-back on a trainable payload, used to establish that
// a finite-difference step is representable in the tensor's own quantization before it is trusted.
// Contract: given a tensor name and element index, print the stored value, apply a delta through
// the same quantize path the optimiser uses, and print what the payload actually became.
#include "llama.h"
#include "llama-context.h"
#include "llama-train-grad.h"
#include <ggml-backend.h>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = argc > 2 ? llama_load_mode_from_str(argv[2]) : LLAMA_LOAD_MODE_NONE;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_threads = 8; cp.n_threads_batch = 8;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx || !ctx->opt_prepare_training()) return 2;

    llama_train_grad_params gp = { 256, true, false };
    struct llama_train_grad * eng = llama_train_grad_init(ctx, &gp);
    if (!eng) return 2;
    struct ggml_tensor * w = nullptr;
    for (int64_t i = 0; i < llama_train_grad_n_trainable(eng); ++i) {
        struct ggml_tensor * t = llama_train_grad_trainable(eng, i);
        if (strcmp(t->name, "blk.16.residual_alpha.weight") == 0) { w = t; break; }
    }
    if (!w) { printf("not found\n"); return 2; }
    printf("tensor %s type=%s ne=%lld,%lld,%lld,%lld nbytes=%zu buffer=%p data=%p\n", w->name,
           ggml_type_name(w->type), (long long) w->ne[0], (long long) w->ne[1], (long long) w->ne[2],
           (long long) w->ne[3], ggml_nbytes(w), (void *) w->buffer, (void *) w->data);
    ggml_bf16_t v;
    printf("get...\n"); fflush(stdout);
    ggml_backend_tensor_get(w, &v, 6, 2);
    float f = ggml_bf16_to_fp32(v);
    printf("before=%.6f\n", (double) f); fflush(stdout);
    ggml_bf16_t nv = ggml_fp32_to_bf16(f + 2e-3f);
    printf("set...\n"); fflush(stdout);
    ggml_backend_tensor_set(w, &nv, 6, 2);
    printf("set ok\n"); fflush(stdout);
    ggml_backend_tensor_get(w, &v, 6, 2);
    printf("after=%.6f\n", (double) ggml_bf16_to_fp32(v)); fflush(stdout);
    return 0;
}
