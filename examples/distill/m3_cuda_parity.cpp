// M3 gate (c): device twin vs CPU reference, byte for byte.
//
// Loads libggml-cuda.so at runtime (it is a dynamically loaded backend here, so the
// llama library cannot link it), runs the fused update on both sides from identical
// inputs, and compares the resulting quantized payloads and int8 residuals.

#include "llama-train-quant.h"

#include <ggml.h>
#include <ggml-cpu.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

using namespace llama_train_quant;

typedef void (*apply_raw_fn)(void *, const float *, void *, int, int64_t, int, cudaStream_t);

static uint64_t g_state = 0x243F6A8885A308D3ULL;
static float frand(void) {
    g_state ^= g_state << 13;
    g_state ^= g_state >> 7;
    g_state ^= g_state << 17;
    return (float) ((g_state >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

int main(int argc, char ** argv) {
    const char * libpath = argc > 1 ? argv[1] : "/opt/llama.cpp-optium/build/bin/libggml-cuda.so";

    void * h = dlopen(libpath, RTLD_NOW | RTLD_GLOBAL);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 2; }
    apply_raw_fn apply_raw = (apply_raw_fn) dlsym(h, "ggml_cuda_apply_update_blockwise_raw");
    if (!apply_raw) { printf("dlsym failed: %s\n", dlerror()); return 2; }

    const int64_t npr = 256, nr = 4096, n = npr * nr;
    const int64_t n_tasks = nr; // one 256-element block per row here

    const ggml_type types[4] = { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_BF16, GGML_TYPE_F16 };
    const char *    names[4] = { "q5_K", "q6_K", "bf16", "f16" };
    const int       tcode[4] = { 0, 1, 2, 3 };

    std::vector<float> f32(n), upd(n);
    int failures = 0;

    for (int ti = 0; ti < 4; ++ti) {
        const ggml_type type = types[ti];

        ggml_init_params ip = { 128ull * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w   = ggml_new_tensor_2d(ctx, type, npr, nr);
        ggml_tensor * u   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, npr, nr);
        ggml_tensor * res = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, npr, nr);

        const size_t w_bytes   = ggml_nbytes(w);
        const size_t res_bytes = ggml_nbytes(res);

        for (int64_t i = 0; i < n; ++i) { f32[i] = frand() * 2.0f; upd[i] = frand() * 0.05f; }
        std::vector<char> base(w_bytes);
        quantize_rows(type, f32.data(), npr, nr, npr, base.data(), sr_nearest());

        // ---- CPU reference ----
        std::memcpy(w->data, base.data(), w_bytes);
        std::memcpy(u->data, upd.data(), ggml_nbytes(u));
        std::memset(res->data, 0, res_bytes);
        uint64_t rng = 99;
        const bool ok_cpu = apply_update_blockwise(w, u, res, GGML_TYPE_Q8_0, 256, false, &rng);

        std::vector<char> cpu_w(w->data ? w_bytes : 0), cpu_res(res->data ? res_bytes : 0);
        std::memcpy(cpu_w.data(), w->data, w_bytes);
        std::memcpy(cpu_res.data(), res->data, res_bytes);

        // ---- device ----
        char * dw = nullptr; float * du = nullptr; char * dres = nullptr;
        cudaMalloc(&dw, w_bytes);
        cudaMalloc(&du, ggml_nbytes(u));
        cudaMalloc(&dres, res_bytes);
        cudaMemcpy(dw, base.data(), w_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(du, upd.data(), ggml_nbytes(u), cudaMemcpyHostToDevice);
        cudaMemset(dres, 0, res_bytes);

        apply_raw(dw, du, dres, tcode[ti], n_tasks, (int) (w_bytes / nr), 0);
        const cudaError_t sync = cudaDeviceSynchronize();

        std::vector<char> gpu_w(w_bytes), gpu_res(res_bytes);
        cudaMemcpy(gpu_w.data(), dw, w_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(gpu_res.data(), dres, res_bytes, cudaMemcpyDeviceToHost);

        cudaFree(dw); cudaFree(du); cudaFree(dres);

        size_t diff_w = 0, first_w = (size_t) -1;
        for (size_t i = 0; i < w_bytes; ++i) {
            if (gpu_w[i] != cpu_w[i]) { if (first_w == (size_t) -1) first_w = i; ++diff_w; }
        }
        size_t diff_r = 0;
        for (size_t i = 0; i < res_bytes; ++i) if (gpu_res[i] != cpu_res[i]) ++diff_r;

        printf("%-5s | cuda_err=%s | payload_bytes=%zu diff=%zu%s | residual_bytes=%zu diff=%zu -> %s\n",
               names[ti], cudaGetErrorString(sync),
               w_bytes, diff_w, diff_w ? " (see first offset)" : "",
               res_bytes, diff_r,
               (ok_cpu && diff_w == 0 && diff_r == 0) ? "PASS" : "FAIL");

        if (!ok_cpu || diff_w != 0 || diff_r != 0) {
            ++failures;
            if (first_w != (size_t) -1) {
                printf("        first payload difference at byte %zu (block %zu, offset %zu)\n",
                       first_w, first_w / (w_bytes / nr), first_w % (w_bytes / nr));
            }
        }
        ggml_free(ctx);
    }

    printf("\nM3 gate (c): %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
