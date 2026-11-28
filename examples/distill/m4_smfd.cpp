#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool use_inf = (argc > 1 && argv[1][0] == 'i');

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

    ggml_init_params ip = { 256u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    const int N = 64;
    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
    ggml_set_name(logits, "logits");
    ggml_set_param(logits);

    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
    ggml_tensor * y = ggml_soft_max_ext(ctx, logits, mask, 1.0f, 0.0f);
    ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
    ggml_tensor * L = ggml_sum(ctx, ggml_mul(ctx, y, g));

    ggml_set_loss(L);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, true);
    ggml_build_forward_expand(gf, L);
    ggml_build_backward_expand(ctx, gf, nullptr);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
    if (!buf) { printf("alloc failed\n"); return 1; }

    ggml_tensor * dx = ggml_graph_get_grad(gf, logits);
    ggml_tensor * dL = ggml_graph_get_grad(gf, L);
    if (!dx || !dL) { printf("no grad\n"); return 1; }

    std::vector<float> lv((size_t) N * N), mv((size_t) N * N), gv((size_t) N * N);
    for (int r = 0; r < N; ++r) for (int c = 0; c < N; ++c) {
        const size_t i = (size_t) r * N + c;
        lv[i] = 0.1f * (float) ((r * 7 + c * 3) % 11);
        gv[i] = 0.5f;
        mv[i] = (c <= r) ? 0.0f : (use_inf ? -INFINITY : -1e30f);
    }
    // row 0 stays causal; row 1 is fully masked to reproduce "this query saw nothing"
    for (int c = 0; c < N; ++c) mv[(size_t) 0 * N + c] = (use_inf ? -INFINITY : -1e30f);
    for (int c = 0; c < N; ++c) mv[(size_t) 1 * N + c] = 0.0f;

    std::vector<float> ones((size_t) ggml_nelements(dL), 1.0f);
    ggml_backend_buffer_clear(buf, 0);
    ggml_backend_tensor_set(logits, lv.data(), 0, lv.size() * sizeof(float));
    ggml_backend_tensor_set(mask,   mv.data(), 0, mv.size() * sizeof(float));
    ggml_backend_tensor_set(g,      gv.data(), 0, gv.size() * sizeof(float));
    ggml_backend_tensor_set(dL,     ones.data(), 0, ones.size() * sizeof(float));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); return 1; }

    std::vector<float> v((size_t) N * N), d((size_t) N * N);
    ggml_backend_tensor_get(y,  v.data(), 0, v.size() * sizeof(float));
    ggml_backend_tensor_get(dx, d.data(), 0, d.size() * sizeof(float));

    int nf_fwd = 0, nf_bwd = 0;
    for (size_t i = 0; i < v.size(); ++i) if (!std::isfinite(v[i])) ++nf_fwd;
    for (size_t i = 0; i < d.size(); ++i) if (!std::isfinite(d[i])) ++nf_bwd;

    printf("soft_max_back masked-row probe mask=%s: forward nonfinite=%d, backward nonfinite=%d -> %s\n",
           use_inf ? "-INFINITY" : "-1e30", nf_fwd, nf_bwd, (nf_fwd + nf_bwd == 0) ? "clean" : "NaN PRODUCED");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}
