#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static ggml_backend_t g_backend = nullptr;
static ggml_backend_dev_t g_dev = nullptr;

static ggml_tensor * g_param = nullptr;
static ggml_tensor * build_test(ggml_context * ctx, int which, int * n_out) {
    if (which == 8) {
        // exactly what Dory's residual mix does to the scale: a [ne0] vector multiplied against a
        // [ne0, n_tokens] activation, whose gradient is a row-reduction over the token axis.
        const int NE = 2560, NR = 256;
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NE);
        ggml_set_param(w);
        g_param = w;
        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, NR);
        ggml_set_name(m, "mul");
        ggml_tensor * y = ggml_mul(ctx, m, w);
        *n_out = NE;
        return ggml_sum(ctx, y);
    }
    if (which == 7) {
        // Dory's norm: build_gdn_l2_norm emits an rms_norm followed by a scale of sqrt(ne0). This is the
        // one backward the fork's grad suite cannot validate (it aborts building the test graph).
        const int NE = 2560;
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, 2);
        ggml_set_param(x);
        g_param = x;
        ggml_tensor * y = ggml_scale(ctx, ggml_rms_norm(ctx, x, 1e-6f / NE), sqrtf((float) NE));
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, 2);
        ggml_set_name(g, "mul");
        *n_out = NE;
        return ggml_sum(ctx, ggml_mul(ctx, y, g));
    }
    if (which == 0) {
        const int NE = 2560;
        // two rows at the real width: the second row is all zeros, which is what a fully gated
        // attention output looks like before the residual mix
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, 2);
        ggml_set_param(x);
        g_param = x;
        ggml_tensor * y = ggml_l2_norm(ctx, x, 1e-6f);
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, 2);
        ggml_set_name(g, "mul");
        *n_out = NE;
        return ggml_sum(ctx, ggml_mul(ctx, y, g));
    }
    if (which == 1) {
        const int N = 256;
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
        ggml_set_param(x);
        g_param = x;
        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
        ggml_set_name(m, "mask");
        ggml_tensor * y = ggml_soft_max_ext(ctx, x, m, 0.0625f, 0.0f);
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
        ggml_set_name(g, "mul");
        *n_out = N;
        return ggml_sum(ctx, ggml_mul(ctx, y, g));
    }
    if (which == 3) {
        const int NE = 2560;
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NE);
        ggml_set_param(x);
        g_param = x;
        ggml_tensor * xb = ggml_cast(ctx, x, GGML_TYPE_BF16);
        ggml_set_name(xb, "xb");
        ggml_tensor * y = ggml_cast(ctx, xb, GGML_TYPE_F32);
        ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NE);
        ggml_set_name(g, "mul");
        *n_out = NE;
        return ggml_sum(ctx, ggml_mul(ctx, y, g));
    }
    if (which == 4) {
        const int NE = 2560, NB = 8;
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NE);
        ggml_set_param(x);
        g_param = x;
        ggml_tensor * y = ggml_repeat(ctx, x, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, NB));
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, NB);
        ggml_set_name(g, "mul");
        *n_out = NE;
        return ggml_sum(ctx, ggml_mul(ctx, y, g));
    }
    if (which == 6) {
        const int K = 2560, M = 4096, T = 256;
        std::vector<float> wf((size_t) K * M);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = 0.05f * std::sin(0.001f * (float) i);
        std::vector<char> wq(ggml_row_size(GGML_TYPE_Q5_K, K) * M);
        ggml_quantize_chunk(GGML_TYPE_Q5_K, wf.data(), wq.data(), 0, M, K, nullptr);
        if (ggml_tensor * wq_t = ggml_get_tensor(ctx, "wq")) ggml_backend_tensor_set(wq_t, wq.data(), 0, wq.size());
    }
    if (which == 5) {
        const int K = 2560, M = 7168, T = 256;
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, K, M);
        ggml_set_param(w);
        g_param = w;
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_set_name(x, "act");
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, T);
        ggml_set_name(g, "mul");
        *n_out = K;
        return ggml_sum(ctx, ggml_mul(ctx, y, g));
    }
    if (which == 6) {
        const int K = 2560, M = 4096, T = 256;
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, K, M);
        ggml_set_name(w, "wq");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_set_param(x);
        g_param = x;
        ggml_set_name(x, "act");
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, T);
        ggml_set_name(g, "mul");
        *n_out = K * T;
        return ggml_sum(ctx, ggml_mul(ctx, y, g));
    }
    const int N = 64, H = 32, D = 128;
    ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, N, 1);
    ggml_set_param(x);
    g_param = x;
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    ggml_set_name(pos, "pos");
    ggml_tensor * y = ggml_rope_ext(ctx, x, pos, nullptr, D, 2, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, N, 1);
    ggml_set_name(g, "mul");
    *n_out = N;
    return ggml_sum(ctx, ggml_mul(ctx, y, g));
}

static bool run_case(int which, std::vector<float> & out, const char * dev_name, std::vector<float> * xcopy) {
    g_dev = ggml_backend_dev_by_name(dev_name);
    if (!g_dev) { printf("device %s not found\n", dev_name); return false; }
    if (g_backend) ggml_backend_free(g_backend);
    g_backend = ggml_backend_dev_init(g_dev, nullptr);

    ggml_init_params ip = { 1024u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    int n = 0;
    ggml_tensor * L = build_test(ctx, which, &n);
    ggml_set_loss(L);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8192, true);
    ggml_build_forward_expand(gf, L);
    ggml_build_backward_expand(ctx, gf, nullptr);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(g_dev));
    if (!buf) { printf("%s: alloc failed\n", dev_name); return false; }
    ggml_backend_buffer_clear(buf, 0);

    ggml_tensor * param = g_param;
    ggml_tensor * dx = ggml_graph_get_grad(gf, param);
    ggml_tensor * dL = ggml_graph_get_grad(gf, L);
    if (!dx || !dL) { printf("%s: no grad\n", dev_name); return false; }

    const size_t np = (size_t) ggml_nelements(param);
    std::vector<float> pv(np);
    for (size_t i = 0; i < np; ++i) pv[i] = 0.05f * std::sin(0.37f * (float) i);
    if (xcopy && xcopy->size() == np) pv = *xcopy;
    else if (xcopy) *xcopy = pv;

    std::vector<float> gv(np, 0.5f);
    std::vector<float> ones((size_t) ggml_nelements(dL), 1.0f);
    if (param->type == GGML_TYPE_F32) ggml_backend_tensor_set(param, pv.data(), 0, np * sizeof(float));
    if (which == 0 || which == 7) {
        std::vector<float> z((size_t) np, 0.0f);
        const size_t half = (size_t) np / 2;
        ggml_backend_tensor_set(param, z.data(), half * sizeof(float), (size_t) (np - (int64_t) half) * sizeof(float));
    }

    if (ggml_tensor * m = ggml_get_tensor(ctx, "mul")) {
        const size_t nm = (size_t) ggml_nelements(m);
        std::vector<float> mv(nm, 0.5f);
        ggml_backend_tensor_set(m, mv.data(), 0, nm * sizeof(float));
    }
    if (which == 1) {
        if (ggml_tensor * m = ggml_get_tensor(ctx, "mask")) {
            const int N = 256;
            std::vector<float> mv((size_t) N * N, 0.0f);
            for (int r = 0; r < N; ++r) for (int c = 0; c < N; ++c)
                if (c > r) mv[(size_t) r * N + c] = -1e30f;
            ggml_backend_tensor_set(m, mv.data(), 0, mv.size() * sizeof(float));
        }
    }
    if (which == 6) {
        const int K = 2560, M = 4096, T = 256;
        std::vector<float> wf((size_t) K * M);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = 0.05f * std::sin(0.001f * (float) i);
        std::vector<char> wq(ggml_row_size(GGML_TYPE_Q5_K, K) * M);
        ggml_quantize_chunk(GGML_TYPE_Q5_K, wf.data(), wq.data(), 0, M, K, nullptr);
        if (ggml_tensor * wq_t = ggml_get_tensor(ctx, "wq")) ggml_backend_tensor_set(wq_t, wq.data(), 0, wq.size());
    }
    if (which == 5) {
        const int K = 2560, M = 7168, T = 256;
        std::vector<float> wf((size_t) K * M);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = 0.05f * std::sin(0.001f * (float) i);
        std::vector<char> wq(ggml_row_size(GGML_TYPE_Q5_K, K) * M);
        ggml_quantize_chunk(GGML_TYPE_Q5_K, wf.data(), wq.data(), 0, M, K, nullptr);
        ggml_backend_tensor_set(param, wq.data(), 0, wq.size());
        if (ggml_tensor * act = ggml_get_tensor(ctx, "act")) {
            std::vector<float> xf((size_t) K * T);
            for (size_t i = 0; i < xf.size(); ++i) xf[i] = 0.5f * std::cos(0.01f * (float) i);
            ggml_backend_tensor_set(act, xf.data(), 0, xf.size() * sizeof(float));
        }
    }
    if (which == 2) {
        if (ggml_tensor * pq = ggml_get_tensor(ctx, "pos")) {
            std::vector<int32_t> pvq(64);
            for (int i = 0; i < 64; ++i) pvq[i] = i;
            ggml_backend_tensor_set(pq, pvq.data(), 0, pvq.size() * sizeof(int32_t));
        }
    }

    ggml_backend_tensor_set(dL, ones.data(), 0, ones.size() * sizeof(float));

    if (ggml_backend_graph_compute(g_backend, gf) != GGML_STATUS_SUCCESS) { printf("%s: compute failed\n", dev_name); return false; }

    out.assign(np, 0.0f);
    ggml_backend_tensor_get(dx, out.data(), 0, np * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_backend_load_all();
    const char * names[9] = { "l2_norm", "soft_max", "rope", "bf16_cast", "repeat_back", "q5K_matmul", "q5K_dX", "rms_norm_scaled", "mul_bcast_grad" };
    for (int which = 0; which < 9; ++which) {
        std::vector<float> xc, cpu, cuda;
        bool okc = run_case(which, cpu, "CPU", &xc);
        bool okg = run_case(which, cuda, "CUDA0", &xc);
        if (!okc || !okg) { printf("%-9s skipped\n", names[which]); continue; }

        size_t nf_cpu = 0, nf_cuda = 0;
        double maxabs = 0.0, maxrel = 0.0;
        for (size_t i = 0; i < cpu.size(); ++i) {
            if (!std::isfinite(cpu[i]))  ++nf_cpu;
            if (!std::isfinite(cuda[i])) ++nf_cuda;
            if (std::isfinite(cpu[i]) && std::isfinite(cuda[i])) {
                const double d = std::fabs((double) cpu[i] - (double) cuda[i]);
                const double r = d / std::max(1e-6, std::fabs((double) cpu[i]));
                if (d > maxabs) maxabs = d;
                if (r > maxrel) maxrel = r;
            }
        }
        printf("%-11s cpu_nonfinite=%zu cuda_nonfinite=%zu max_abs_diff=%.3e max_rel_diff=%.3e -> %s\n",
               names[which], nf_cpu, nf_cuda, maxabs, maxrel,
               (nf_cuda == 0 && maxrel < 1e-3) ? "agree" : "DIVERGENT");
    }
    if (g_backend) ggml_backend_free(g_backend);
    return 0;
}
