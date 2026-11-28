// M3 harness: block-fused quantized update vs the F32-residual reference.
//
// Gate (a): roundtrip_same_type is byte-identical when routed through the fused path.
// Gate (b): fused (int8 residual) vs reference (F32 residual) agree element-wise
//           within 1 LSB of the type's own code grid, over 1e6 elements per type.

#include "llama-train-quant.h"

#include <ggml.h>
#include <ggml-cpu.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

using namespace llama_train_quant;

static uint64_t g_state = 0x243F6A8885A308D3ULL;
static float frand(void) {
    g_state ^= g_state << 13;
    g_state ^= g_state >> 7;
    g_state ^= g_state << 17;
    return (float) ((g_state >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

static int levels_of(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q5_K: return 32;
        case GGML_TYPE_Q6_K: return 64;
        default:             return 0;
    }
}

int main(void) {
    const int64_t n_per_row = 256;
    const int64_t n_rows    = 4096;
    const int64_t n_total   = n_per_row * n_rows;

    const ggml_type types[4] = { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_BF16, GGML_TYPE_F16 };
    const char *    names[4] = { "q5_K", "q6_K", "bf16", "f16" };

    std::vector<float> f32(n_total), upd_f32(n_total), deq_a(n_total), deq_b(n_total);

    int failures = 0;

    for (int ti = 0; ti < 4; ++ti) {
        const ggml_type type = types[ti];

        ggml_init_params ip = { 96ull * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * w   = ggml_new_tensor_2d(ctx, type, n_per_row, n_rows);
        ggml_tensor * u   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_per_row, n_rows);
        ggml_tensor * res = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_per_row, n_rows);

        const size_t w_bytes   = ggml_nbytes(w);
        const size_t res_bytes = ggml_nbytes(res);

        std::vector<char> base(w_bytes);

        for (int64_t i = 0; i < n_total; ++i) f32[i] = frand() * 2.0f;
        for (int64_t i = 0; i < n_total; ++i) upd_f32[i] = frand() * 0.05f;

        auto q = quantize_rows(type, f32.data(), n_per_row, n_rows, n_per_row, base.data(), sr_nearest());
        if (q.ec != error_code::ok) { printf("%s: quantize failed\n", names[ti]); ++failures; ggml_free(ctx); continue; }

        // ---------- gate (a): roundtrip through the fused path ----------
        std::vector<char> rt(w_bytes);
        auto rtr = roundtrip_same_type(type, base.data(), n_rows, n_per_row, rt.data(), sr_nearest());
        if (rtr.ec != error_code::ok) { printf("%s: roundtrip failed\n", names[ti]); ++failures; ggml_free(ctx); continue; }

        std::memcpy(w->data, base.data(), w_bytes);
        std::memset(u->data, 0, ggml_nbytes(u));
        std::memset(res->data, 0, res_bytes);

        uint64_t rng = 1234;
        const bool ok_a = apply_update_blockwise(w, u, res, GGML_TYPE_Q8_0, 256, false, &rng);
        const bool bytes_equal = ok_a && std::memcmp(w->data, rt.data(), w_bytes) == 0;

        size_t first_diff = (size_t) -1;
        if (!bytes_equal) {
            const char * a = (const char *) w->data;
            for (size_t i = 0; i < w_bytes; ++i) { if (a[i] != rt[i]) { first_diff = i; break; } }
        }

        // ---------- gate (b): fused vs F32-residual reference ----------
        std::vector<char>  ref(w_bytes);
        std::vector<float> ref_res(n_total, 0.0f);
        std::memcpy(ref.data(), base.data(), w_bytes);

        auto rr = apply_update_with_error_feedback(type, ref.data(), ref_res.data(),
                                                   upd_f32.data(), 1.0f, n_rows, n_per_row, sr_nearest());
        if (rr.ec != error_code::ok) { printf("%s: reference update failed\n", names[ti]); ++failures; ggml_free(ctx); continue; }

        std::memcpy(w->data, base.data(), w_bytes);
        std::memcpy(u->data, upd_f32.data(), ggml_nbytes(u));
        std::memset(res->data, 0, res_bytes);
        rng = 1234;
        const bool ok_b = apply_update_blockwise(w, u, res, GGML_TYPE_Q8_0, 256, false, &rng);

        const size_t ref_row_bytes = ggml_row_size(type, n_per_row);
        const auto * traits = ggml_get_type_traits(type);
        traits->to_float(ref.data(), deq_a.data(), n_total);
        traits->to_float(w->data,   deq_b.data(), n_total);

        const int levels = levels_of(type);
        double worst_lsb = 0.0;
        int64_t n_diff = 0;

        for (int64_t r = 0; r < n_rows; ++r) {
            const float * ra = deq_a.data() + r * n_per_row;
            const float * rb = deq_b.data() + r * n_per_row;

            double step = 0.0;
            if (levels > 0) {
                float mx = -INFINITY, mn = INFINITY;
                for (int64_t i = 0; i < n_per_row; ++i) { mx = fmaxf(mx, ra[i]); mn = fminf(mn, ra[i]); }
                step = (mx - mn) / (double) (levels - 1);
            }

            for (int64_t i = 0; i < n_per_row; ++i) {
                const double d = std::fabs((double) ra[i] - (double) rb[i]);
                if (d > 0.0) ++n_diff;
                const double lsb = (levels > 0) ? (step > 0.0 ? d / step : d) : d;
                worst_lsb = std::max(worst_lsb, lsb);
            }
        }

        const double gate_b = (levels > 0) ? 1.0 : 0.0;
        const bool ok_gate_b = ok_b && worst_lsb <= gate_b;

        printf("%-5s | gate_a bytes_equal=%s%s | gate_b max_diff_lsb=%.3f differing=%lld/%lld -> %s\n",
               names[ti], bytes_equal ? "YES" : "NO",
               (!bytes_equal && first_diff != (size_t) -1) ? " (first diff byte)" : "",
               worst_lsb, (long long) n_diff, (long long) n_total,
               ok_gate_b ? "PASS" : "FAIL");

        if (!bytes_equal || !ok_gate_b) ++failures;
        (void) ref_row_bytes;
        ggml_free(ctx);
    }

    printf("\nM3 gate: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
