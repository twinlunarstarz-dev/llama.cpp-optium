// Device vs CPU cost of the fused update, 1,048,576 q5_K/q6_K elements.
#include "llama-train-quant.h"
#include <ggml.h>
#include <ggml-cpu.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace llama_train_quant;
typedef void (*apply_raw_fn)(void *, const float *, void *, int, int64_t, int, void *);

int main(int argc, char ** argv) {
    const char * libpath = argc > 1 ? argv[1] : "/opt/llama.cpp-optium/build/bin/libggml-cuda.so";
    void * h = dlopen(libpath, RTLD_NOW | RTLD_GLOBAL);
    apply_raw_fn fn = h ? (apply_raw_fn) dlsym(h, "ggml_cuda_apply_update_blockwise_raw") : nullptr;
    if (!fn) { printf("device entry not found\n"); return 2; }

    const int64_t npr = 256, nr = 4096, n = npr * nr;
    const ggml_type types[2] = { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K };
    const char * names[2] = { "q5_K", "q6_K" };
    const int codes[2] = { 0, 1 };

    std::vector<float> f32(n), upd(n);
    for (int64_t i = 0; i < n; ++i) { f32[i] = (float)((i * 2654435761u) % 1000) / 500.0f - 1.0f; upd[i] = 5e-4f; }

    for (int ti = 0; ti < 2; ++ti) {
        ggml_init_params ip = { 128ull * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, types[ti], npr, nr);
        ggml_tensor * u = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, npr, nr);
        ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, npr, nr);
        const size_t wb = ggml_nbytes(w), rb = ggml_nbytes(r);
        std::vector<char> base(wb);
        quantize_rows(types[ti], f32.data(), npr, nr, npr, base.data(), sr_nearest());
        std::memcpy(u->data, upd.data(), ggml_nbytes(u));

        double best_cpu = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            std::memcpy(w->data, base.data(), wb);
            std::memset(r->data, 0, rb);
            uint64_t rng = 7;
            auto t0 = std::chrono::steady_clock::now();
            apply_update_blockwise(w, u, r, GGML_TYPE_Q8_0, 256, false, &rng);
            best_cpu = std::min(best_cpu, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }

        char * dw = nullptr; float * du = nullptr; char * dr = nullptr;
        cudaMalloc(&dw, wb); cudaMalloc(&du, ggml_nbytes(u)); cudaMalloc(&dr, rb);
        cudaMemcpy(dw, base.data(), wb, cudaMemcpyHostToDevice);
        cudaMemcpy(du, upd.data(), ggml_nbytes(u), cudaMemcpyHostToDevice);
        cudaMemset(dr, 0, rb);
        fn(dw, du, dr, codes[ti], nr, (int)(wb / nr), nullptr);

        double best_gpu = 1e30;
        for (int rep = 0; rep < 10; ++rep) {
            cudaMemcpy(dw, base.data(), wb, cudaMemcpyHostToDevice);
            auto t0 = std::chrono::steady_clock::now();
            fn(dw, du, dr, codes[ti], nr, (int)(wb / nr), nullptr);
            best_gpu = std::min(best_gpu, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        cudaFree(dw); cudaFree(du); cudaFree(dr);

        printf("%-5s | cpu %7.2f ms | cuda %6.2f ms (incl. stream sync) | %5.1fx\n",
               names[ti], best_cpu, best_gpu, best_cpu / best_gpu);
        ggml_free(ctx);
    }
    return 0;
}
