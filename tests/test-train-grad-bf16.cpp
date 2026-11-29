// second synthetic check: a BF16 scale param broadcast-multiplied over F32 activations, the
// exact pattern Dory uses for its learned scales (residual_alpha, attn_qk_scale).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

int main() {
    struct ggml_init_params ip = { 16ull * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    const int N = 4, M = 3, T = 2;
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  N, M);
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, M, 1);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  N, T);
    ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(x, "x");
    float * pa = (float *) a->data, * px = (float *) x->data;
    ggml_bf16_t * pw = (ggml_bf16_t *) w->data;
    for (int i = 0; i < N * M; ++i) pa[i] = 0.1f * (float) (i + 1);
    for (int i = 0; i < M; ++i) pw[i] = ggml_fp32_to_bf16(0.5f + 0.1f * (float) i);
    for (int i = 0; i < N * T; ++i) px[i] = 0.01f * (float) (i + 1);

    struct ggml_tensor * y = ggml_mul_mat(ctx, a, x);
    // The model never multiplies a bf16 tensor directly: dory.cpp does
    // ggml_scale(ctx0, ggml_cast(s.alpha, GGML_TYPE_F32), c), because the CPU binary op has no
    // mixed bf16/f32 kernel. Mirroring that cast is what makes this the real pattern, and it
    // also exercises the CPY VJP that carries the gradient back into the bf16 leaf.
    struct ggml_tensor * wf = ggml_cast(ctx, w, GGML_TYPE_F32);
    struct ggml_tensor * z = ggml_mul(ctx, y, wf);
    struct ggml_tensor * G = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, T);
    struct ggml_tensor * mul = ggml_mul(ctx, z, G);
    struct ggml_tensor * loss = ggml_sum(ctx, mul);
    ggml_set_loss(loss);

    struct ggml_cgraph * g = ggml_new_graph_custom(ctx, 1024, true);
    a->flags |= GGML_TENSOR_FLAG_PARAM;
    w->flags |= GGML_TENSOR_FLAG_PARAM;
    ggml_graph_append_node(g, a);
    ggml_graph_append_node(g, w);
    ggml_graph_append_node(g, wf);
    ggml_graph_append_node(g, y);
    ggml_graph_append_node(g, z);
    ggml_graph_append_node(g, mul);
    ggml_graph_append_node(g, loss);
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        struct ggml_tensor * node = ggml_graph_node(g, i);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            struct ggml_tensor * s = node->src[j];
            if (s && !ggml_graph_has_tensor(g, s)) ggml_graph_append_leaf(g, s);
        }
    }
    printf("forward ok\n"); fflush(stdout);
    ggml_build_backward_expand(ctx, g, nullptr);
    struct ggml_tensor * gw = ggml_graph_get_grad(g, w);
    printf("grad(w)=%s ne=%lld,%lld nbytes=%zu\n", gw ? ggml_type_name(gw->type) : "null",
           gw ? (long long) gw->ne[0] : -1, gw ? (long long) gw->ne[1] : -1, gw ? ggml_nbytes(gw) : 0);
    if (!gw) return 1;
    ggml_graph_reset(g);
    float * pG = (float *) G->data;
    for (int i = 0; i < M * T; ++i) pG[i] = 1.0f + 0.5f * (float) i;
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); return 1; }
    std::vector<float> got(M);
    // The graph tensors live in the ggml context, not in a backend buffer, so the backend read
    // path asserts on tensor->buffer. Read the CPU-resident data the compute just wrote.
    memcpy(got.data(), gw->data, M * sizeof(float));
    std::vector<double> want(M, 0.0);
    for (int j = 0; j < M; ++j) for (int t = 0; t < T; ++t) {
        double yy = 0.0;
        for (int i = 0; i < N; ++i) yy += pa[i + j * N] * px[i + t * N];
        want[j] += yy * pG[j + t * M];
    }
    double maxrel = 0.0;
    for (int i = 0; i < M; ++i) {
        const double rel = std::fabs((double) got[i] - want[i]) / std::max(std::fabs(want[i]), 1e-6);
        if (rel > maxrel) maxrel = rel;
        printf("dw[%d] got=%.6f want=%.6f\n", i, (double) got[i], want[i]);
    }
    printf("max relative error %.3e -> %s\n", maxrel, maxrel <= 1e-3 ? "PASS" : "FAIL");
    ggml_backend_free(be);
    return maxrel <= 1e-3 ? 0 : 1;
}
