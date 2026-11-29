// synthetic check of the segment-graph contract: append nodes, flag params, expand the backward,
// allocate, reset, compute, read the gradients out to host memory, compare with closed form.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    struct ggml_init_params ip = { 16ull * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);

    const int N = 4, M = 3, T = 2;
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, M);   // param [4,3]
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, 1);   // param [3,1]
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);   // input [4,2]
    ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(x, "x");

    float * pa = (float *) a->data, * pw = (float *) w->data, * px = (float *) x->data;
    for (int i = 0; i < N * M; ++i) pa[i] = 0.1f * (float) (i + 1);
    for (int i = 0; i < M; ++i) pw[i] = 0.5f + 0.1f * (float) i;
    for (int i = 0; i < N * T; ++i) px[i] = 0.01f * (float) (i + 1);

    struct ggml_tensor * y = ggml_mul_mat(ctx, a, x);   // [3,2]
    struct ggml_tensor * z = ggml_mul(ctx, y, w);       // [3,2] broadcast w over columns
    ggml_set_name(y, "y"); ggml_set_name(z, "z");

    struct ggml_tensor * G = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, T);
    ggml_set_name(G, "G");
    struct ggml_tensor * mul = ggml_mul(ctx, z, G);
    struct ggml_tensor * loss = ggml_sum(ctx, mul);
    ggml_set_loss(loss);

    struct ggml_cgraph * g = ggml_new_graph_custom(ctx, 1024, true);
    a->flags |= GGML_TENSOR_FLAG_PARAM;
    w->flags |= GGML_TENSOR_FLAG_PARAM;
    ggml_graph_append_node(g, a);
    ggml_graph_append_node(g, w);
    ggml_graph_append_node(g, y);
    ggml_graph_append_node(g, z);
    ggml_graph_append_node(g, mul);
    ggml_graph_append_node(g, loss);
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        struct ggml_tensor * node = ggml_graph_node(g, i);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            struct ggml_tensor * s = node->src[j];
            if (s && !ggml_graph_has_tensor(g, s)) {
                printf("leaf %s\n", s->name);
                ggml_graph_append_leaf(g, s);
            }
        }
    }
    ggml_build_backward_expand(ctx, g, nullptr);

    struct ggml_tensor * ga = ggml_graph_get_grad(g, a);
    struct ggml_tensor * gw = ggml_graph_get_grad(g, w);
    printf("grad(a)=%s ne=%lld,%lld  grad(w)=%s ne=%lld,%lld\n", ga ? ggml_type_name(ga->type) : "null",
           ga ? (long long) ga->ne[0] : -1, ga ? (long long) ga->ne[1] : -1,
           gw ? ggml_type_name(gw->type) : "null", gw ? (long long) gw->ne[0] : -1,
           gw ? (long long) gw->ne[1] : -1);
    if (!ga || !gw) return 1;

    ggml_graph_reset(g);
    float * pG = (float *) G->data;
    for (int i = 0; i < M * T; ++i) pG[i] = 1.0f + 0.5f * (float) i;
    {
        ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!be) { printf("no cpu backend\n"); return 1; }
        if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); return 1; }
        ggml_backend_free(be);
    }

    // closed form
    std::vector<double> want_a(N * M, 0.0), want_w(M, 0.0);
    for (int j = 0; j < M; ++j) for (int t = 0; t < T; ++t) {
        double yy = 0.0;
        for (int i = 0; i < N; ++i) yy += pa[i + j * N] * px[i + t * N];
        for (int i = 0; i < N; ++i) {
            want_a[i + j * N] += px[i + t * N] * pw[j] * pG[j + t * M];
        }
        want_w[j] += yy * pG[j + t * M];
    }
    double maxrel = 0.0;
    for (int i = 0; i < N * M; ++i) {
        const double got = ((float *) ga->data)[i];
        const double rel = std::fabs(got - want_a[i]) / std::max(std::fabs(want_a[i]), 1e-6);
        if (rel > maxrel) maxrel = rel;
        if (i < 4) printf("da[%d] got=%.6f want=%.6f\n", i, got, want_a[i]);
    }
    for (int i = 0; i < M; ++i) {
        const double got = ((float *) gw->data)[i];
        const double rel = std::fabs(got - want_w[i]) / std::max(std::fabs(want_w[i]), 1e-6);
        if (rel > maxrel) maxrel = rel;
        printf("dw[%d] got=%.6f want=%.6f\n", i, got, want_w[i]);
    }
    printf("max relative error %.3e -> %s\n", maxrel, maxrel <= 1e-4 ? "PASS" : "FAIL");
    return maxrel <= 1e-4 ? 0 : 1;
}
