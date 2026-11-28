#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Minimal reproduction of Dory's residual mix: the only place in the model where a learned 1-D scale is
// multiplied against a [ne0, n_tokens] activation.
//
//   alpha = |scale(w, c)|
//   mix   = a + (b - a) * alpha
//   y     = l2_norm(mix)     (rms_norm followed by scale(sqrt(ne0)), as build_gdn_l2_norm emits)
//   L     = sum(y2 * g)
//
// Each op in it was A/B'd clean against CUDA in isolation while the composed gradient in the real model
// is entirely NaN, so this composes them and checks the analytic gradient against finite differences
// taken on the graph itself: perturb one element of w, recompute the forward-only graph, read the loss.

static const int NE = 2560;
static const float EPS = 1e-6f;

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int rows = argc > 1 ? atoi(argv[1]) : 4;
    const bool bf16 = argc > 2 ? (atoi(argv[2]) != 0) : true;
    const float c    = argc > 3 ? (float) atof(argv[3]) : 1.0f;
    const bool cuda  = argc > 4 && strcmp(argv[4], "cuda") == 0;
    const int  uses  = argc > 5 ? atoi(argv[5]) : 1;

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(cuda ? GGML_BACKEND_DEVICE_TYPE_GPU
                                                            : GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

    ggml_init_params ip = { 1024u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w = ggml_new_tensor_1d(ctx, bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, NE);
    ggml_set_name(w, "alpha.weight");
    ggml_set_param(w);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, rows);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, rows);
    ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, rows);
    ggml_set_name(a, "a"); ggml_set_name(b, "b"); ggml_set_name(g, "g");

    ggml_tensor * w32   = ggml_cast(ctx, w, GGML_TYPE_F32);
    ggml_tensor * alpha = ggml_abs(ctx, ggml_scale(ctx, w32, c));

    // `uses` branches all read the same alpha, the way one physical Dory scale feeds every block that
    // shares it: several gradient contributions accumulate into one 1-D parameter.
    std::vector<ggml_tensor *> extra;
    ggml_tensor * L = nullptr;
    for (int u = 0; u < uses; ++u) {
        ggml_tensor * aa = a, * bb = b, * gg2 = g;
        if (u > 0) {
            aa  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, rows);
            bb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, rows);
            gg2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, rows);
            extra.push_back(aa); extra.push_back(bb); extra.push_back(gg2);
        }
        ggml_tensor * mix = ggml_add(ctx, aa, ggml_mul(ctx, ggml_sub(ctx, bb, aa), alpha));
        ggml_tensor * y   = ggml_scale(ctx, ggml_rms_norm(ctx, mix, EPS / (float) NE), std::sqrt((float) NE));
        ggml_tensor * y2  = ggml_scale(ctx, ggml_rms_norm(ctx, y,   EPS / (float) NE), std::sqrt((float) NE));
        ggml_tensor * Lu  = ggml_sum(ctx, ggml_mul(ctx, y2, gg2));
        L = (L == nullptr) ? Lu : ggml_add(ctx, L, Lu);
    }

    ggml_set_loss(L);
    ggml_cgraph * gf    = ggml_new_graph_custom(ctx, 16384, true);
    ggml_build_forward_expand(gf, L);
    ggml_build_backward_expand(ctx, gf, nullptr);

    ggml_cgraph * gfwd  = ggml_new_graph_custom(ctx, 16384, false);
    ggml_build_forward_expand(gfwd, L);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
    if (!buf) { printf("alloc failed\n"); return 1; }

    std::vector<float> wf(NE), af((size_t) NE * rows), bf((size_t) NE * rows), gg((size_t) NE * rows, 1.0f);
    for (int i = 0; i < NE; ++i) wf[i] = (float) (0.02 * std::sin(0.31 * i));
    for (int i = 0; i < 32; ++i) wf[i] = 0.0f;              // exact zeros, as a quantized scale vector has
    for (size_t k = 0; k < af.size(); ++k) {
        af[k] = (float) (0.5 * std::sin(0.017 * (double) k));
        bf[k] = (float) (0.5 * std::sin(0.023 * (double) k + 1.1));
    }

    ggml_tensor * dw = ggml_graph_get_grad(gf, w);
    ggml_tensor * dL = ggml_graph_get_grad(gf, L);
    if (!dw || !dL) { printf("no grad tensor\n"); return 1; }

    ggml_backend_buffer_clear(buf, 0);
    auto store_w = [&](const std::vector<float> & v) {
        if (bf16) {
            std::vector<ggml_bf16_t> b16((size_t) NE);
            ggml_fp32_to_bf16_row(v.data(), b16.data(), NE);
            ggml_backend_tensor_set(w, b16.data(), 0, sizeof(ggml_bf16_t) * NE);
        } else {
            ggml_backend_tensor_set(w, v.data(), 0, sizeof(float) * NE);
        }
    };
    store_w(wf);
    ggml_backend_tensor_set(a, af.data(), 0, af.size() * sizeof(float));
    ggml_backend_tensor_set(b, bf.data(), 0, bf.size() * sizeof(float));
    ggml_backend_tensor_set(g, gg.data(), 0, gg.size() * sizeof(float));
    for (size_t e = 0; e + 2 < extra.size(); e += 3) {
        ggml_backend_tensor_set(extra[e + 0], af.data(), 0, af.size() * sizeof(float));
        ggml_backend_tensor_set(extra[e + 1], bf.data(), 0, bf.size() * sizeof(float));
        ggml_backend_tensor_set(extra[e + 2], gg.data(), 0, gg.size() * sizeof(float));
    }
    std::vector<float> ones((size_t) ggml_nelements(dL), 1.0f);
    ggml_backend_tensor_set(dL, ones.data(), 0, ones.size() * sizeof(float));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); return 1; }

    std::vector<float> an(NE);
    ggml_backend_tensor_get(dw, an.data(), 0, sizeof(float) * NE);
    int nbad = 0;
    for (int i = 0; i < NE; ++i) if (!std::isfinite(an[i])) ++nbad;

    // finite differences on the graph itself
    auto L_at = [&](int idx, float delta) -> double {
        std::vector<float> t = wf;
        t[idx] += delta;
        store_w(t);
        if (ggml_backend_graph_compute(backend, gfwd) != GGML_STATUS_SUCCESS) return NAN;
        float v = 0.0f;
        ggml_backend_tensor_get(L, &v, 0, sizeof(float));
        return (double) v;
    };

    double max_rel = 0.0;
    int nfd = 0, shown = 0;
    const float h = bf16 ? 2e-2f : 1e-3f;
    for (int i = 33; i < NE; i += 61) {
        const double num = (L_at(i, h) - L_at(i, -h)) / (2.0 * (double) h);
        const double ana = (double) an[i];
        const double den = std::max(1e-9, std::max(std::fabs(num), std::fabs(ana)));
        const double rel = std::fabs(num - ana) / den;
        if (rel > max_rel) max_rel = rel;
        ++nfd;
        if (shown < 3) { printf("  i=%d analytic=%.6e fd=%.6e rel=%.3e\n", i, ana, num, rel); ++shown; }
    }

    printf("residual_mix dev=%s uses=%d rows=%d w=%s c=%g: grad_nonfinite=%d of %d checked=%d max_rel_err=%.3e -> %s\n",
           cuda ? "cuda" : "cpu", uses, rows, bf16 ? "bf16" : "f32", (double) c, nbad, NE, nfd, max_rel,
           (nbad == 0 && max_rel < 1e-2) ? "PASS" : "FAIL");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}
