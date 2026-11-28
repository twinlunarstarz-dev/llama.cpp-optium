// Block-fused quantized update — CUDA twin of llama_train_quant::apply_update_blockwise.
//
// Bit-exactness with the CPU reference is a requirement, not an aspiration, so every
// arithmetic step uses an explicitly rounded intrinsic: nvcc contracts a*b+c into a
// single fma by default, which would change the rounding of `d*q - m` and
// `(x + dm)/d`, and with them the chosen code. The mantissa-trick rounding of
// ggml's nearest_int() is reproduced literally.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int QK_K   = 256;
constexpr int QK8_0  = 32;

__device__ __forceinline__ float half_at(const uint8_t * p, int off) {
    return __half2float(*reinterpret_cast<const __half *>(p + off));
}

__device__ __forceinline__ int q_nearest_int(float fval) {
    const float val = __fadd_rn(fval, 12582912.f);
    const int i = __float_as_int(val);
    return (i & 0x007fffff) - 0x00400000;
}

__device__ __forceinline__ void q_scale_min(const uint8_t * q, int j, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;      *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// q5_K layout: d(2) dmin(2) scales(12) qh(32) qs(128)
__device__ void dequant_q5_K(const uint8_t * b, float * y) {
    const uint8_t * qs = b + 48;
    const uint8_t * qh = b + 16;
    const uint8_t * sc = b + 4;
    const float d  = half_at(b, 0);
    const float mn = half_at(b, 2);

    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t s, m;
        q_scale_min(sc, is + 0, &s, &m);
        const float d1 = __fmul_rn(d, (float) s), m1 = __fmul_rn(mn, (float) m);
        q_scale_min(sc, is + 1, &s, &m);
        const float d2 = __fmul_rn(d, (float) s), m2 = __fmul_rn(mn, (float) m);
        for (int l = 0; l < 32; ++l) {
            y[j + l] = __fsub_rn(__fmul_rn(d1, (float) ((qs[l] & 0xF) + (qh[l] & u1 ? 16 : 0))), m1);
        }
        for (int l = 0; l < 32; ++l) {
            y[j + 32 + l] = __fsub_rn(__fmul_rn(d2, (float) ((qs[l] >> 4) + (qh[l] & u2 ? 16 : 0))), m2);
        }
        qs += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
}

__device__ void requant_q5_K_frozen(const float * x, uint8_t * b) {
    uint8_t L[QK_K];
    const uint8_t * sc = b + 4;
    const float d  = half_at(b, 0);
    const float mn = half_at(b, 2);

    for (int j = 0; j < 8; ++j) {
        uint8_t s, m;
        q_scale_min(sc, j, &s, &m);
        const float dj = __fmul_rn(d, (float) s);
        const float mj = __fmul_rn(mn, (float) m);
        if (dj == 0.0f) {
            for (int ii = 0; ii < 32; ++ii) L[32 * j + ii] = 0;
            continue;
        }
        for (int ii = 0; ii < 32; ++ii) {
            const int l = q_nearest_int(__fdiv_rn(__fadd_rn(x[32 * j + ii], mj), dj));
            L[32 * j + ii] = (uint8_t) max(0, min(31, l));
        }
    }

    uint8_t * qh = b + 16;
    uint8_t * qs = b + 48;
    uint8_t m1 = 1, m2 = 2;
    for (int i = 0; i < 32; ++i) qh[i] = 0;
    for (int n = 0; n < QK_K; n += 64) {
        for (int j = 0; j < 32; ++j) {
            int l1 = L[n + j];      if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
            int l2 = L[n + j + 32]; if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
            qs[j] = (uint8_t) (l1 | (l2 << 4));
        }
        m1 <<= 2; m2 <<= 2;
        qs += 32;
    }
}

// q6_K layout: ql(128) qh(64) scales(16 int8) d(2)
__device__ void dequant_q6_K(const uint8_t * b, float * y) {
    const float d = half_at(b, 208);
    const uint8_t * ql = b;
    const uint8_t * qh = b + 128;
    const int8_t  * sc = reinterpret_cast<const int8_t *>(b + 192);

    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int) ((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int) ((ql[l +  0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[n + l]      = __fmul_rn(__fmul_rn(d, (float) sc[is + 0]), (float) q1);
            y[n + l + 32] = __fmul_rn(__fmul_rn(d, (float) sc[is + 2]), (float) q2);
            y[n + l + 64] = __fmul_rn(__fmul_rn(d, (float) sc[is + 4]), (float) q3);
            y[n + l + 96] = __fmul_rn(__fmul_rn(d, (float) sc[is + 6]), (float) q4);
        }
        ql += 64; qh += 32; sc += 8;
    }
}

__device__ void requant_q6_K_frozen(const float * x, uint8_t * b) {
    uint8_t L[QK_K];
    const float d = half_at(b, 208);
    const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192);

    for (int j = 0; j < 16; ++j) {
        const float dj = __fmul_rn(d, (float) sc[j]);
        if (dj == 0.0f) {
            for (int ii = 0; ii < 16; ++ii) L[16 * j + ii] = 32;
            continue;
        }
        for (int ii = 0; ii < 16; ++ii) {
            const int l = q_nearest_int(__fdiv_rn(x[16 * j + ii], dj));
            L[16 * j + ii] = (uint8_t) (max(-32, min(31, l)) + 32);
        }
    }

    uint8_t * ql = b;
    uint8_t * qh = b + 128;
    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = L[n + l +  0] & 0xF;
            const uint8_t q2 = L[n + l + 32] & 0xF;
            const uint8_t q3 = L[n + l + 64] & 0xF;
            const uint8_t q4 = L[n + l + 96] & 0xF;
            ql[l +  0] = (uint8_t) (q1 | (q3 << 4));
            ql[l + 32] = (uint8_t) (q2 | (q4 << 4));
            qh[l] = (uint8_t) ((L[n + l] >> 4) | ((L[n + l + 32] >> 4) << 2) |
                               ((L[n + l + 64] >> 4) << 4) | ((L[n + l + 96] >> 4) << 6));
        }
        ql += 64; qh += 32;
    }
}

__device__ __forceinline__ float dequant_q8_elem(const uint8_t * blk, int i) {
    const float d = __half2float(*reinterpret_cast<const __half *>(blk));
    return __fmul_rn(d, (float) reinterpret_cast<const int8_t *>(blk + 2)[i]);
}

__device__ __forceinline__ void quantize_q8_block(const float * x, uint8_t * blk) {
    float amax = 0.0f;
    for (int i = 0; i < QK8_0; ++i) {
        const float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    const float d  = __fdiv_rn(amax, 127.0f);
    const __half dh = __float2half_rn(d);   // same rounding as ggml_fp32_to_fp16
    const float fd  = __half2float(dh);
    const float id  = fd != 0.0f ? __fdiv_rn(1.0f, fd) : 0.0f;

    *reinterpret_cast<__half *>(blk) = dh;
    for (int i = 0; i < QK8_0; ++i) {
        const long c = lroundf(__fmul_rn(x[i], id));
        reinterpret_cast<int8_t *>(blk + 2)[i] = (int8_t) max(-127L, min(127L, c));
    }
}

// One thread per 256-element block.
__global__ void k_apply_update(
        int64_t n_tasks, uint8_t * w, const float * u, uint8_t * res,
        const int type, const int w_block_bytes) {
    const int64_t t = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (t >= n_tasks) return;

    float wf[QK_K], rf[QK_K], pf[QK_K], nf[QK_K];
    uint8_t * wb   = w   + t * w_block_bytes;
    uint8_t * rb   = res + t * 8 * 34;
    const float * ub = u + t * QK_K;

    if (type == 0) {
        dequant_q5_K(wb, wf);
    } else if (type == 1) {
        dequant_q6_K(wb, wf);
    } else if (type == 2) {
        const __nv_bfloat16 * wbh = reinterpret_cast<const __nv_bfloat16 *>(wb);
        for (int i = 0; i < QK_K; ++i) wf[i] = __bfloat162float(wbh[i]);
    } else {
        const __half * wh = reinterpret_cast<const __half *>(wb);
        for (int i = 0; i < QK_K; ++i) wf[i] = __half2float(wh[i]);
    }

    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < QK8_0; ++i) rf[32 * k + i] = dequant_q8_elem(rb + k * 34, i);
    }

    for (int i = 0; i < QK_K; ++i) pf[i] = __fadd_rn(__fadd_rn(wf[i], rf[i]), ub[i]);

    if (type == 0) {
        requant_q5_K_frozen(pf, wb);
        dequant_q5_K(wb, nf);
    } else if (type == 1) {
        requant_q6_K_frozen(pf, wb);
        dequant_q6_K(wb, nf);
    } else if (type == 2) {
        for (int i = 0; i < QK_K; ++i) {
            const __nv_bfloat16 v = __float2bfloat16_rn(pf[i]);
            reinterpret_cast<__nv_bfloat16 *>(wb)[i] = v;
            nf[i] = __bfloat162float(v);
        }
    } else {
        for (int i = 0; i < QK_K; ++i) {
            const __half v = __float2half_rn(pf[i]);
            reinterpret_cast<__half *>(wb)[i] = v;
            nf[i] = __half2float(v);
        }
    }

    for (int i = 0; i < QK_K; ++i) pf[i] = __fsub_rn(pf[i], nf[i]);
    for (int k = 0; k < 8; ++k) quantize_q8_block(pf + 32 * k, rb + k * 34);
}

} // namespace

extern "C" void ggml_cuda_apply_update_blockwise_raw(
        void * w, const float * u, void * residual, int type,
        int64_t n_tasks, int w_block_bytes, cudaStream_t stream) {
    if (n_tasks <= 0) return;
    const int threads = 128;
    const int blocks  = (int) ((n_tasks + threads - 1) / threads);
    k_apply_update<<<blocks, threads, 0, stream>>>(
        n_tasks, (uint8_t *) w, u, (uint8_t *) residual, type, w_block_bytes);
    // the caller owns no CUDA context here, so the entry point is synchronous
    cudaStreamSynchronize(stream);
}
