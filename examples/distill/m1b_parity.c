
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define HD 2560
#define FF 7168
#define T  64

static std::vector<float> run_out_prod(ggml_backend_t be, const std::vector<float> & wq_src,
                                       const std::vector<float> & dy, bool quantized) {
    struct ggml_init_params ip = { 512ull * 1024 * 1024, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * w  = ggml_new_tensor_2d(ctx, quantized ? GGML_TYPE_Q5_K : GGML_TYPE_F32, HD, FF);
    struct ggml_tensor * dy_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, FF, T);
    struct ggml_tensor * out = ggml_out_prod(ctx, w, ggml_transpose(ctx, dy_t));
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    if (quantized) {
        std::vector<char> qb(ggml_nbytes(w));
        const size_t got = ggml_quantize_chunk(GGML_TYPE_Q5_K, wq_src.data(), qb.data(), 0, FF, HD, nullptr);
        if (got != ggml_nbytes(w)) { printf("quantize size mismatch %zu vs %zu\n", got, ggml_nbytes(w)); exit(1); }
        ggml_backend_tensor_set(w, qb.data(), 0, qb.size());
    } else {
        ggml_backend_tensor_set(w, wq_src.data(), 0, ggml_nbytes(w));
    }
    ggml_backend_tensor_set(dy_t, dy.data(), 0, ggml_nbytes(dy_t));

    if (!ggml_backend_supports_op(be, out)) { printf("out_prod not supported on this backend\n"); exit(1); }
    ggml_backend_graph_compute(be, gf);

    std::vector<float> dst(ggml_nelements(out));
    ggml_backend_tensor_get(out, dst.data(), 0, dst.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return dst;
}

int main(void) {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", NULL);
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, NULL);
    if (!cpu || !gpu) { printf("backend init failed\n"); return 1; }

    std::vector<float> w(HD * FF), dy(FF * T);
    srand(7);
    for (auto & v : w)  v = 0.02f * ((rand() % 2000) / 1000.0f - 1.0f);
    for (auto & v : dy) v = 2.0f * ((rand() % 2000) / 1000.0f - 1.0f);

    std::vector<float> a = run_out_prod(cpu, w, dy, true);
    std::vector<float> b = run_out_prod(gpu, w, dy, true);

    double maxabs = 0, maxmag = 0;
    for (size_t i = 0; i < a.size(); i++) {
        maxabs = fmax(maxabs, fabs((double) a[i] - (double) b[i]));
        maxmag = fmax(maxmag, fabs((double) a[i]));
    }
    printf("dx q5_K x f32 at %dx%d, T=%d: max|CPU-CUDA| = %.6e  (max|value| = %.6e, rel = %.3e)\n",
           HD, FF, T, maxabs, maxmag, maxabs / (maxmag + 1e-9));
    const bool ok = maxabs / (maxmag + 1e-9) < 1e-4;
    printf(ok ? "PARITY OK\n" : "PARITY FAIL\n");
    return ok ? 0 : 1;
}
