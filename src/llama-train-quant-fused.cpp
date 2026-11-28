// Block-fused quantized update (v2 training path) — CPU reference.
//
// Contract: see llama-train-quant.h. The dequant -> update -> requant cycle stays
// inside one block of the weight payload; no FP32 copy of the tensor is ever
// materialised, and the error-feedback residual is stored block-scaled (int8).
//
// This file is the numerical authority for the device twins: a CUDA/Metal kernel
// must reproduce it under the same rounding policy.

#include "llama-train-quant.h"

#include <ggml.h>
#include <ggml-cpu.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace llama_train_quant {

namespace {

// Q8_0 block layout: fp16 scale followed by 32 int8 codes (34 bytes).
struct q8_block {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(q8_block) == 34, "wrong q8_0 block size");

constexpr int QK8_0 = 32;

// Identical to the counter-based hash in llama-train-quant.cpp; the two must stay
// in lockstep or stochastic runs stop being reproducible across the two paths.
inline double sr_hash(uint64_t seed, uint64_t key, int64_t counter) {
    uint64_t x = static_cast<uint64_t>(counter) + seed + key * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (x >> 11) * (1.0 / (1ULL << 53));
}

// Quantize 32 floats to one q8_0 block. Nearest rounding is byte-identical to
// ggml's quantize_row_q8_0_ref; stochastic rounding is the unbiased projection.
inline void quantize_q8_block(const float * x, q8_block & b, bool stochastic,
                              uint64_t seed, uint64_t key, int64_t & counter) {
    float amax = 0.0f;
    for (int i = 0; i < QK8_0; ++i) {
        amax = std::max(amax, std::fabs(x[i]));
    }
    const float d  = amax / 127.0f;
    const uint16_t dh = ggml_fp32_to_fp16(d);
    const float    fd = ggml_fp16_to_fp32(dh);
    const float    id = fd != 0.0f ? 1.0f / fd : 0.0f;

    b.d = dh;
    for (int i = 0; i < QK8_0; ++i) {
        const float v = x[i] * id;
        int code;
        if (!stochastic) {
            code = (int) std::lround(v);
        } else {
            const double flo  = std::floor((double) v);
            const double frac = (double) v - flo;
            code = (int) flo + (sr_hash(seed, key, counter++) < frac ? 1 : 0);
        }
        b.qs[i] = (int8_t) std::max(-127, std::min(127, code));
    }
}

inline void dequantize_q8_block(const q8_block & b, float * y) {
    const float d = ggml_fp16_to_fp32(b.d);
    for (int i = 0; i < QK8_0; ++i) {
        y[i] = d * (float) b.qs[i];
    }
}

} // namespace

bool apply_update_blockwise(
        struct ggml_tensor * w, const struct ggml_tensor * u,
        struct ggml_tensor * residual, enum ggml_type residual_type,
        uint32_t block_elems, bool stochastic, uint64_t * rng) {
    if (!w || !u || !residual || !rng) {
        return false;
    }
    if (u->type != GGML_TYPE_F32 || residual_type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (!is_supported(w->type)) {
        return false;
    }

    const int64_t n_per_row = w->ne[0];
    const int64_t n_rows    = w->ne[1];
    if (n_per_row <= 0 || n_rows <= 0 || u->ne[0] != n_per_row || u->ne[1] != n_rows) {
        return false;
    }

    const int64_t w_blck   = ggml_blck_size(w->type);
    const int64_t res_blck = ggml_blck_size(residual_type);
    if (block_elems == 0 || block_elems % w_blck != 0 || block_elems % res_blck != 0) {
        return false;
    }
    if (n_per_row % w_blck != 0 || n_per_row % res_blck != 0) {
        return false;
    }

    const auto * traits     = ggml_get_type_traits(w->type);
    const auto * traits_cpu = ggml_get_type_traits_cpu(w->type);
    if (!traits || !traits->to_float) {
        return false;
    }
    // F16/BF16 have no cpu from_float; the reference from_float_ref is exact for them
    const ggml_from_float_t from_float =
        (traits_cpu && traits_cpu->from_float) ? traits_cpu->from_float : traits->from_float_ref;
    if (!from_float) {
        return false;
    }

    const size_t w_row_bytes   = ggml_row_size(w->type, n_per_row);
    const size_t res_row_bytes = ggml_row_size(residual_type, n_per_row);

    char        * w_data   = static_cast<char *>(w->data);
    const char  * u_data   = static_cast<const char *>(u->data);
    char        * res_data = static_cast<char *>(residual->data);

    const uint64_t seed = *rng;
    const uint64_t key  = (uint64_t) w->name[0] * 1315423911ULL + (uint64_t) n_rows;

    std::vector<float> wf(block_elems), rf(block_elems), pf(block_elems), nf(block_elems);

    int64_t counter = 0;

    for (int64_t r = 0; r < n_rows; ++r) {
        char       * w_row   = w_data + r * w_row_bytes;
        char       * res_row = res_data + r * res_row_bytes;
        const float * u_row  = reinterpret_cast<const float *>(u_data) + r * n_per_row;

        for (int64_t off = 0; off < n_per_row; off += block_elems) {
            const int64_t n = std::min<int64_t>(block_elems, n_per_row - off);

            const size_t w_off   = ggml_row_size(w->type, off);
            const size_t res_off = ggml_row_size(residual_type, off);

            traits->to_float(w_row + w_off, wf.data(), n);

            for (int64_t j = 0; j < n; j += res_blck) {
                q8_block b;
                std::memcpy(&b, res_row + res_off + (j / res_blck) * sizeof(q8_block), sizeof(b));
                dequantize_q8_block(b, rf.data() + j);
            }

            for (int64_t i = 0; i < n; ++i) {
                pf[i] = wf[i] + rf[i] + u_row[off + i];
            }

            // requantize the updated block straight into the payload
            from_float(pf.data(), w_row + w_off, n);
            traits->to_float(w_row + w_off, nf.data(), n);

            // error feedback, block-scaled
            for (int64_t i = 0; i < n; ++i) {
                pf[i] -= nf[i];
            }
            for (int64_t j = 0; j < n; j += res_blck) {
                q8_block b;
                quantize_q8_block(pf.data() + j, b, stochastic, seed, key, counter);
                std::memcpy(res_row + res_off + (j / res_blck) * sizeof(q8_block), &b, sizeof(b));
            }
        }
    }

    return true;
}

bool has_cuda_update_kernel(enum ggml_type type) {
    (void) type;
    return false; // no device twin yet; the CPU path is the correctness baseline
}

// Dispatcher twin. Until the device kernel of M3 lands this is an explicit CPU
// call, not a silent fallback: callers can tell the difference via
// has_cuda_update_kernel().
void ggml_cuda_apply_update_blockwise(
        struct ggml_tensor * w, const struct ggml_tensor * u,
        struct ggml_tensor * residual, enum ggml_type residual_type,
        uint32_t block_elems, bool stochastic, uint64_t * rng) {
    apply_update_blockwise(w, u, residual, residual_type, block_elems, stochastic, rng);
}

} // namespace llama_train_quant
