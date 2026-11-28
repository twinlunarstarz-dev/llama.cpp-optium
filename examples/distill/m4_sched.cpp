#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// The same 15-node residual mix as m4_alpha, but driven by ggml_backend_sched over two backends so that
// part of the graph is assigned to the GPU and part to the CPU. Every real training run is split this way
// and every single-backend harness is clean, so this is the variable under test: does the scheduler's
// split itself corrupt the 1-D scale gradient?

static const int NE = 2560;
static const float EPS = 1e-6f;

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int  rows = argc > 1 ? atoi(argv[1]) : 4;
    const char * split = argc > 2 ? argv[2] : "none";   // none | mul | alpha | norm

    ggml_backend_load_all();
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev_cpu || !dev_gpu) { printf("need both backends (cpu=%p gpu=%p)\n", (void *) dev_cpu, (void *) dev_gpu); return 1; }

    // the scheduler requires the CPU backend to be last
    ggml_backend_t backends[2] = { ggml_backend_dev_init(dev_gpu, nullptr), ggml_backend_dev_init(dev_cpu, nullptr) };
    ggml_backend_buffer_type_t bufts[2] = {
        ggml_backend_get_default_buffer_type(backends[0]),
        ggml_backend_get_default_buffer_type(backends[1]),
    };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 16384, false, false);

    ggml_init_params ip = { 256u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, NE);
    ggml_set_name(w, "alpha.weight");
    ggml_set_param(w);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, rows);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, rows);
    ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, rows);
    ggml_set_name(a, "a"); ggml_set_name(b, "b"); ggml_set_name(g, "g");

    ggml_tensor * w32   = ggml_cast(ctx, w, GGML_TYPE_F32);
    ggml_tensor * sc    = ggml_scale(ctx, w32, 1.0f);
    ggml_tensor * alpha = ggml_abs(ctx, sc);
    ggml_tensor * sub   = ggml_sub(ctx, b, a);
    ggml_tensor * mul   = ggml_mul(ctx, sub, alpha);
    ggml_tensor * mix   = ggml_add(ctx, a, mul);
    ggml_tensor * nr1   = ggml_rms_norm(ctx, mix, EPS / (float) NE);
    ggml_tensor * y     = ggml_scale(ctx, nr1, std::sqrt((float) NE));
    ggml_tensor * nr2   = ggml_rms_norm(ctx, y, EPS / (float) NE);
    ggml_tensor * y2    = ggml_scale(ctx, nr2, std::sqrt((float) NE));
    ggml_tensor * L     = ggml_sum(ctx, ggml_mul(ctx, y2, g));

    // CPU has no OUT_PROD for a quantized src0, so this node is GPU-only and the scheduler must split the
    // graph around it -- the same boundary the real training graph has, where CPU aborts with
    // "no loaded backend supports node op=OUT_PROD name='grad for result_norm'".
    ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, NE, rows);
    ggml_set_name(wq, "quant.weight");
    ggml_tensor * opq = ggml_mul_mat(ctx, wq, mix);
    ggml_set_name(opq, "outprod");
    L = ggml_add(ctx, L, ggml_sum(ctx, opq));

    // CUDA's CROSS_ENTROPY_LOSS kernel rejects this shape (the same rejection the driver hit), so the
    // scheduler must run it on the CPU while the BF16 matmul gradient above stays on the GPU -- a genuine
    // two-backend split with both backward rules present.
    // CUDA has no L2_NORM for a non-contiguous row, so a transposed input forces this node onto the CPU
    // while the BF16 matmul gradient above stays on the GPU. Both backward rules exist.
    ggml_tensor * mt  = ggml_transpose(ctx, mix);
    ggml_tensor * ln  = ggml_l2_norm(ctx, mt, 1e-6f);
    ggml_set_name(ln, "l2nc");
    L = ggml_add(ctx, L, ggml_sum(ctx, ln));

    ggml_set_name(L, "L");
    ggml_set_loss(L);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16384, true);
    ggml_build_forward_expand(gf, L);
    ggml_build_backward_expand(ctx, gf, nullptr);

    if (strcmp(split, "mul")   == 0) ggml_backend_sched_set_tensor_backend(sched, mul,   backends[0]);
    if (strcmp(split, "alpha") == 0) ggml_backend_sched_set_tensor_backend(sched, alpha, backends[0]);
    if (strcmp(split, "norm")  == 0) ggml_backend_sched_set_tensor_backend(sched, nr1,   backends[0]);
    if (strcmp(split, "grad")  == 0) {
        ggml_tensor * gw = ggml_graph_get_grad(gf, w);
        if (gw) ggml_backend_sched_set_tensor_backend(sched, gw, backends[0]);
    }

    if (!ggml_backend_sched_alloc_graph(sched, gf)) { printf("alloc failed\n"); return 1; }

    std::vector<float> wf(NE), af((size_t) NE * rows), bfv((size_t) NE * rows), gg((size_t) NE * rows, 1.0f);
    for (int i = 0; i < NE; ++i) wf[i] = (float) (0.02 * std::sin(0.31 * i));
    for (int i = 0; i < 32; ++i) wf[i] = 0.0f;
    for (size_t k = 0; k < af.size(); ++k) {
        af[k]  = (float) (0.5 * std::sin(0.017 * (double) k));
        bfv[k] = (float) (0.5 * std::cos(0.013 * (double) k));
    }
    auto store = [&](ggml_tensor * t, const float * v) {
        if (t->type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> b16((size_t) ggml_nelements(t));
            ggml_fp32_to_bf16_row(v, b16.data(), ggml_nelements(t));
            ggml_backend_tensor_set(t, b16.data(), 0, b16.size() * sizeof(ggml_bf16_t));
        } else {
            ggml_backend_tensor_set(t, v, 0, (size_t) ggml_nelements(t) * sizeof(float));
        }
    };
    store(w, wf.data());
    { std::vector<char> z((size_t) ggml_nbytes(wq), 0); ggml_backend_tensor_set(wq, z.data(), 0, z.size());
    }
    ggml_backend_tensor_set(a, af.data(),  0, af.size() * sizeof(float));
    ggml_backend_tensor_set(b, bfv.data(), 0, bfv.size() * sizeof(float));
    ggml_backend_tensor_set(g, gg.data(),  0, gg.size() * sizeof(float));

    ggml_graph_reset(gf);
    const float one = 1.0f;
    ggml_tensor * gl = ggml_graph_get_grad(gf, L);
    if (!gl) { printf("no loss grad\n"); return 1; }
    ggml_backend_tensor_set(gl, &one, 0, sizeof(float));

    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); return 1; }

    ggml_tensor * gw = ggml_graph_get_grad(gf, w);
    std::vector<float> wg((size_t) ggml_nelements(gw));
    ggml_backend_tensor_get(gw, wg.data(), 0, wg.size() * sizeof(float));
    size_t nf = 0; float mx = 0.0f;
    for (float v : wg) { if (!std::isfinite(v)) ++nf; else mx = std::max(mx, std::fabs(v)); }

    float lv = 0.0f;
    ggml_backend_tensor_get(L, &lv, 0, sizeof(float));
    printf("sched split=%s rows=%d n_splits=%d n_copies=%d loss=%.9f grad_nonfinite=%zu of %zu max_abs=%g\n",
           split, rows, ggml_backend_sched_get_n_splits(sched), ggml_backend_sched_get_n_copies(sched),
           lv, nf, wg.size(), mx);

    ggml_backend_sched_free(sched);
    ggml_backend_free(backends[0]);
    ggml_backend_free(backends[0]);
    ggml_free(ctx);
    return 0;
}
