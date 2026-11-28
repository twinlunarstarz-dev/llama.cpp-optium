// Cost of the fused update path per type, 1,048,576 elements.
#include "llama-train-quant.h"
#include <ggml.h>
#include <ggml-cpu.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace llama_train_quant;

int main(void) {
    const int64_t npr = 256, nr = 4096, n = npr * nr;
    const ggml_type types[4] = { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_BF16, GGML_TYPE_F16 };
    const char * names[4] = { "q5_K", "q6_K", "bf16", "f16" };

    std::vector<float> f32(n), upd(n);
    for (int64_t i = 0; i < n; ++i) { f32[i] = (float) ((i * 2654435761u) % 1000) / 500.0f - 1.0f; upd[i] = 1e-3f; }

    for (int ti = 0; ti < 4; ++ti) {
        ggml_init_params ip = { 96ull * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w   = ggml_new_tensor_2d(ctx, types[ti], npr, nr);
        ggml_tensor * u   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, npr, nr);
        ggml_tensor * res = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, npr, nr);

        std::vector<char> base(ggml_nbytes(w));
        quantize_rows(types[ti], f32.data(), npr, nr, npr, base.data(), sr_nearest());
        std::memcpy(u->data, upd.data(), ggml_nbytes(u));

        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            std::memcpy(w->data, base.data(), base.size());
            std::memset(res->data, 0, ggml_nbytes(res));
            uint64_t rng = 7;
            auto t0 = std::chrono::steady_clock::now();
            apply_update_blockwise(w, u, res, GGML_TYPE_Q8_0, 256, false, &rng);
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ms < best) best = ms;
        }
        const double gb = (double) n * 4.0 / 1e9;
        printf("%-5s %8.2f ms for %.1f M elems  -> %.0f s per 3.7 G-element pass\n",
               names[ti], best, n / 1e6, best * (3.67e9 / (double) n) / 1000.0);
        ggml_free(ctx);
    }
    return 0;
}
