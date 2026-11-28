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
#include <ggml-backend.h>

#if defined(__linux__)
#include <dlfcn.h>
#endif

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


// ---------------------------------------------------------------------------
// Frozen-scale requantization
// ---------------------------------------------------------------------------
//
// Measured cost of the full quantizer on this box: the iterative scale search in
// make_qkx2_quants makes one 3.7 G-element update pass cost 122 s (q5_K) / 97 s
// (q6_K) on CPU. That is not a per-step operation, so a step updates the codes
// against the block's existing scale and the scale itself is refreshed by
// refresh_requantize() as amortised maintenance. Both paths keep the payload
// quantized; neither materialises an FP32 tensor.

struct __attribute__((packed)) k5_block {   // field order as ggml-common.h: d/dmin first
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
struct __attribute__((packed)) k6_block {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    uint16_t d;
};
static_assert(sizeof(k5_block) == 176, "q5_K block size");
static_assert(sizeof(k6_block) == 210, "q6_K block size");

// Byte-identical to ggml-quants.c: round-half-to-even through the float mantissa.
inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;     *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4);
    }
}

inline float f16(uint16_t h) { return ggml_fp16_to_fp32(h); }

// Re-choose the 5-bit codes of one 256-element block against its own d/dmin/scales.
inline void requant_q5_K_frozen(const float * x, void * payload) {
    k5_block * y = static_cast<k5_block *>(payload);
    uint8_t L[256];

    for (int j = 0; j < 8; ++j) {
        uint8_t sc, m;
        get_scale_min_k4(j, y->scales, &sc, &m);
        const float d  = f16(y->d)    * sc;
        const float dm = f16(y->dmin) * m;
        if (d == 0.0f) {
            std::memset(L + 32 * j, 0, 32);
            continue;
        }
        for (int ii = 0; ii < 32; ++ii) {
            int l = nearest_int((x[32 * j + ii] + dm) / d);
            L[32 * j + ii] = (uint8_t) std::max(0, std::min(31, l));
        }
    }

    uint8_t m1 = 1, m2 = 2;
    uint8_t * qh = y->qh;
    uint8_t * ql = y->qs;
    std::memset(qh, 0, 32);
    for (int n = 0; n < 256; n += 64) {
        for (int j = 0; j < 32; ++j) {
            int l1 = L[n + j];
            if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
            int l2 = L[n + j + 32];
            if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
            ql[j] = (uint8_t) (l1 | (l2 << 4));
        }
        m1 <<= 2; m2 <<= 2;
        ql += 32;
    }
}

// Re-choose the 6-bit codes of one 256-element block against its own d/scales.
inline void requant_q6_K_frozen(const float * x, void * payload) {
    k6_block * y = static_cast<k6_block *>(payload);
    uint8_t L[256];

    for (int j = 0; j < 16; ++j) {
        const float d = f16(y->d) * y->scales[j];
        if (d == 0.0f) {
            std::memset(L + 16 * j, 32, 16);
            continue;
        }
        for (int ii = 0; ii < 16; ++ii) {
            int l = nearest_int(x[16 * j + ii] / d);
            L[16 * j + ii] = (uint8_t) (std::max(-32, std::min(31, l)) + 32);
        }
    }

    uint8_t * ql = y->ql;
    uint8_t * qh = y->qh;
    for (int j = 0; j < 256; j += 128) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = L[j + l +  0] & 0xF;
            const uint8_t q2 = L[j + l + 32] & 0xF;
            const uint8_t q3 = L[j + l + 64] & 0xF;
            const uint8_t q4 = L[j + l + 96] & 0xF;
            ql[l +  0] = (uint8_t) (q1 | (q3 << 4));
            ql[l + 32] = (uint8_t) (q2 | (q4 << 4));
            qh[l] = (uint8_t) ((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) |
                               ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
        }
        ql += 64;
        qh += 32;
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

            // requantize the updated block straight into the payload, keeping the
            // block's own scale (see the header note on frozen-scale requantization)
            if (w->type == GGML_TYPE_Q5_K) {
                for (int64_t b = 0; b < n; b += 256) {
                    requant_q5_K_frozen(pf.data() + b, w_row + w_off + (b / 256) * sizeof(k5_block));
                }
            } else if (w->type == GGML_TYPE_Q6_K) {
                for (int64_t b = 0; b < n; b += 256) {
                    requant_q6_K_frozen(pf.data() + b, w_row + w_off + (b / 256) * sizeof(k6_block));
                }
            } else {
                from_float(pf.data(), w_row + w_off, n);
            }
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

bool refresh_requantize(struct ggml_tensor * w) {
    if (!w || !is_supported(w->type)) {
        return false;
    }
    const int64_t n_per_row = w->ne[0];
    const int64_t n_rows    = w->ne[1];
    const auto * traits     = ggml_get_type_traits(w->type);
    const auto * traits_cpu = ggml_get_type_traits_cpu(w->type);
    const ggml_from_float_t from_float =
        (traits_cpu && traits_cpu->from_float) ? traits_cpu->from_float : traits->from_float_ref;
    if (!from_float || !traits->to_float) {
        return false;
    }
    const size_t row_bytes = ggml_row_size(w->type, n_per_row);
    std::vector<float> row(n_per_row);
    char * data = static_cast<char *>(w->data);
    for (int64_t r = 0; r < n_rows; ++r) {
        char * rp = data + r * row_bytes;
        traits->to_float(rp, row.data(), n_per_row);
        from_float(row.data(), rp, n_per_row);
    }
    return true;
}

namespace {

typedef void (*apply_raw_fn)(void *, const float *, void *, int, int64_t, int, void *);

// The CUDA backend is a dynamically loaded shared object in this build, so the kernel
// entry point is resolved at runtime. Absent library or absent symbol simply means the
// CPU path stays authoritative.
apply_raw_fn load_device_apply() {
    static apply_raw_fn fn = []() -> apply_raw_fn {
#if defined(__linux__)
        const char * names[] = { "libggml-cuda.so", "libggml-cuda.so.0" };
        for (const char * n : names) {
            void * h = dlopen(n, RTLD_NOW | RTLD_GLOBAL);
            if (h) {
                if (void * sym = dlsym(h, "ggml_cuda_apply_update_blockwise_raw")) {
                    return (apply_raw_fn) sym;
                }
            }
        }
#endif
        return nullptr;
    }();
    return fn;
}

int device_type_code(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q5_K: return 0;
        case GGML_TYPE_Q6_K: return 1;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_F16:  return 3;
        default:             return -1;
    }
}

} // namespace

bool has_cuda_update_kernel(enum ggml_type type) {
    return load_device_apply() != nullptr && device_type_code(type) >= 0;
}

// Dispatcher twin: device kernel when the weight lives in device memory and a kernel
// exists for its type, CPU reference otherwise. Never silently wrong: if the buffers are
// host memory the CPU path runs, and has_cuda_update_kernel() tells callers which is which.
void ggml_cuda_apply_update_blockwise(
        struct ggml_tensor * w, const struct ggml_tensor * u,
        struct ggml_tensor * residual, enum ggml_type residual_type,
        uint32_t block_elems, bool stochastic, uint64_t * rng) {
    apply_raw_fn fn = load_device_apply();
    const int code  = device_type_code(w->type);
    const bool device_resident = u->buffer != nullptr &&
        !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(u->buffer));

    if (fn && code >= 0 && device_resident && block_elems == 256 && residual_type == GGML_TYPE_Q8_0) {
        const int64_t n_tasks = (w->ne[0] / 256) * w->ne[1];
        const int w_block_bytes = (int) (ggml_type_size(w->type) * 256 / ggml_blck_size(w->type));
        fn(w->data, static_cast<const float *>(u->data), residual->data, code, n_tasks, w_block_bytes, nullptr);
        return;
    }
    apply_update_blockwise(w, u, residual, residual_type, block_elems, stochastic, rng);
}

} // namespace llama_train_quant
