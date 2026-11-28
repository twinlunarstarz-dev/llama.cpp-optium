#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static const int NE = 2560;
static const float EPS = 1e-6f;

static double L_of(const std::vector<float> & x) {
    double S = 0.0;
    for (int i = 0; i < NE; ++i) S += (double) x[i] * x[i];
    const double den = std::sqrt(S + (double) EPS);
    double L = 0.0;
    for (int i = 0; i < NE; ++i) L += (double) x[i] / den;
    return L;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

    ggml_init_params ip = { 512u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NE);
    ggml_set_name(x, "x");
    ggml_set_param(x);

    ggml_tensor * y = ggml_l2_norm(ctx, x, EPS);
    ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NE);
    ggml_tensor * L = ggml_sum(ctx, ggml_mul(ctx, y, g));

    ggml_set_loss(L);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, true);
    ggml_build_forward_expand(gf, L);
    ggml_build_backward_expand(ctx, gf, nullptr);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
    if (!buf) { printf("alloc failed\n"); return 1; }

    std::vector<float> xv(NE), gv(NE, 1.0f);
    for (int i = 0; i < NE; ++i) xv[i] = std::sin(0.37f * (float) i) * 0.05f;
    for (int i = 0; i < 16; ++i) xv[i] = 0.0f;              // exact zeros, as a quantized scale vector has
    for (int i = 100; i < 116; ++i) xv[i] = 1e-8f;          // near-zero magnitudes

    ggml_tensor * dx = ggml_graph_get_grad(gf, x);
    if (!dx) { printf("no grad for x\n"); return 1; }
    ggml_tensor * dL = ggml_graph_get_grad(gf, L);
    if (!dL) { printf("no grad for L\n"); return 1; }

    ggml_backend_buffer_clear(buf, 0);
    ggml_backend_tensor_set(x, xv.data(), 0, sizeof(float) * NE);
    ggml_backend_tensor_set(g, gv.data(), 0, sizeof(float) * NE);
    std::vector<float> ones((size_t) ggml_nelements(dL), 1.0f);
    ggml_backend_tensor_set(dL, ones.data(), 0, ones.size() * sizeof(float));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); return 1; }

    std::vector<float> an(NE);
    ggml_backend_tensor_get(dx, an.data(), 0, sizeof(float) * NE);

    int nbad = 0;
    double max_rel = 0.0;
    for (int i = 0; i < NE; ++i) if (!std::isfinite(an[i])) ++nbad;
    for (int i = 0; i < NE; i += 37) {
        const double h = 1e-4 * (std::fabs((double) xv[i]) + 1e-3);
        std::vector<float> xp = xv, xm = xv;
        xp[i] = (float) ((double) xv[i] + h);
        xm[i] = (float) ((double) xv[i] - h);
        const double num = (L_of(xp) - L_of(xm)) / (2.0 * h);
        const double den = std::max(1e-8, std::fabs(num));
        const double rel = std::fabs(num - (double) an[i]) / std::max(den, std::fabs((double) an[i]) * 0.5);
        if (rel > max_rel) max_rel = rel;
    }

    printf("L2_NORM VJP at ne0=%d eps=%g: nonfinite=%d max_rel_err=%.3e -> %s\n",
           NE, (double) EPS, nbad, max_rel, (nbad == 0 && max_rel < 1e-2) ? "PASS" : "FAIL");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}
