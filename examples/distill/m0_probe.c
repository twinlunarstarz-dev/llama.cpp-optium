
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define HD 2560
#define FF 7168
#define T  512

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

static ggml_backend_t gpu;

static double bench_op(const char * name, struct ggml_tensor * (*build)(struct ggml_context *, struct ggml_tensor **),
                       double flops, int iters, size_t * bytes) {
    struct ggml_init_params ip = { 1024ull * 1024 * 1024, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * params[8] = {0};
    struct ggml_tensor * out = build(ctx, params);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) { printf("%s: alloc failed\n", name); ggml_free(ctx); return -1; }

    size_t total = 0;
    for (int i = 0; i < 8; i++) {
        if (params[i]) {
            size_t n = ggml_nbytes(params[i]);
            float * v = malloc(n);
            for (size_t k = 0; k < n / 4; k++) v[k] = 0.001f;
            ggml_backend_tensor_set(params[i], v, 0, n);
            free(v);
            total += n;
        }
    }
    if (bytes) *bytes = total;

    for (int i = 0; i < 3; i++) ggml_backend_graph_compute(gpu, gf);
    double t0 = now_s();
    for (int i = 0; i < iters; i++) ggml_backend_graph_compute(gpu, gf);
    double dt = (now_s() - t0) / iters;
    printf("%-22s %8.3f ms  %8.2f TFLOPS  %8.1f GB/s\n", name, dt * 1e3,
           flops / dt / 1e12, (double) total / dt / 1e9);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return dt;
}

static struct ggml_tensor * b_mm_f16(struct ggml_context * c, struct ggml_tensor ** p) {
    p[0] = ggml_new_tensor_2d(c, GGML_TYPE_F16, HD, FF);
    p[1] = ggml_new_tensor_2d(c, GGML_TYPE_F16, HD, T);
    return ggml_mul_mat(c, p[0], p[1]);
}
static struct ggml_tensor * b_mm_q5(struct ggml_context * c, struct ggml_tensor ** p) {
    p[0] = ggml_new_tensor_2d(c, GGML_TYPE_Q5_K, HD, FF);
    p[1] = ggml_new_tensor_2d(c, GGML_TYPE_F32, HD, T);
    return ggml_mul_mat(c, p[0], p[1]);
}
static struct ggml_tensor * b_outprod(struct ggml_context * c, struct ggml_tensor ** p) {
    p[0] = ggml_new_tensor_2d(c, GGML_TYPE_F32, HD, T);
    p[1] = ggml_new_tensor_2d(c, GGML_TYPE_F32, FF, T);
    return ggml_out_prod(c, p[0], p[1]);
}
static struct ggml_tensor * b_outprod_q5(struct ggml_context * c, struct ggml_tensor ** p) {
    p[0] = ggml_new_tensor_2d(c, GGML_TYPE_Q5_K, HD, FF);
    p[1] = ggml_new_tensor_2d(c, GGML_TYPE_F32, FF, T);
    return ggml_out_prod(c, p[0], ggml_transpose(c, p[1]));
}
static struct ggml_tensor * b_norm(struct ggml_context * c, struct ggml_tensor ** p) {
    p[0] = ggml_new_tensor_2d(c, GGML_TYPE_F32, HD, T);
    return ggml_l2_norm(c, p[0], 1e-6f);
}

static void vram_probe(void) {
    struct ggml_init_params ip = { 64ull * 1024 * 1024, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_Q5_K, 3975200000ull / 176 * 256);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) { printf("vram_probe: alloc failed\n"); ggml_free(ctx); return; }
    printf("model_sized_buffer %.3f GiB\n", (double) ggml_backend_buffer_get_size(buf) / (1ull << 30));
    ggml_backend_synchronize(gpu);
    printf("READY\n");
    fflush(stdout);
    struct timespec ts = { 4, 0 };
    nanosleep(&ts, NULL);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, NULL);
    if (!gpu) { printf("no GPU backend\n"); return 1; }

    if (argc > 1 && !strcmp(argv[1], "vram")) { vram_probe(); return 0; }

    const double flops = 2.0 * (double) HD * FF * T;
    bench_op("mul_mat f16 x f16",  b_mm_f16,  flops, 20, NULL);
    bench_op("mul_mat q5K x f32",  b_mm_q5,   flops, 20, NULL);
    bench_op("out_prod f32 (dW)",  b_outprod, flops, 20, NULL);
    bench_op("out_prod q5K (dx)",  b_outprod_q5, flops, 20, NULL);
    bench_op("l2_norm f32",        b_norm,    3.0 * HD * T, 200, NULL);

    return 0;
}
