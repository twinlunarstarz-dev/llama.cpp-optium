#include "situ.cuh"

#define CUDA_SITU_BLOCK_SIZE 256

// The gate/up operands are VIEWs of the fused gate_up projection: nb[0] is the element
// stride (4) but the row stride is larger, so a row is contiguous while rows are not.
// Indexing per row keeps the inner loop coalesced and division-free.
static __global__ void situ_f32(
        const float * __restrict__ x,
        const float * __restrict__ up,
        float * __restrict__ dst,
        const int ne0, const int ne1, const int ne2, const int ne3,
        const int64_t sx1, const int64_t sx2, const int64_t sx3,
        const int64_t su1, const int64_t su2, const int64_t su3,
        const float s0, const float s2, const float s5, const float s7) {
    const int nrows = ne1*ne2*ne3;

    for (int row = blockIdx.x; row < nrows; row += gridDim.x) {
        int r = row;
        const int i1 = r % ne1; r /= ne1;
        const int i2 = r % ne2; r /= ne2;
        const int i3 = r;

        const float * xr  = x  + i1*sx1 + i2*sx2 + i3*sx3;
        const float * upr = up + i1*su1 + i2*su2 + i3*su3;
        float       * dr  = dst + (int64_t) row*ne0;

        for (int i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
            const float xi  = xr[i0];
            const float ui  = upr[i0];
            const float act = (s2*tanhf(xi*s0))*(1.0f/(1.0f + expf(-xi)));
            const float u   = (s5 == 0.0f) ? ui : s7*tanhf(ui*s5);
            dr[i0] = act*u;
        }
    }
}

static void situ_f32_cuda(const ggml_tensor * x, const ggml_tensor * up, ggml_tensor * dst,
                          const float s0, const float s2, const float s5, const float s7, cudaStream_t stream) {
    const int ne0 = (int) dst->ne[0];
    const int ne1 = (int) dst->ne[1];
    const int ne2 = (int) dst->ne[2];
    const int ne3 = (int) dst->ne[3];

    const int64_t sx1 = x->nb[1]  / sizeof(float), sx2 = x->nb[2]  / sizeof(float), sx3 = x->nb[3]  / sizeof(float);
    const int64_t su1 = up->nb[1] / sizeof(float), su2 = up->nb[2] / sizeof(float), su3 = up->nb[3] / sizeof(float);

    const int nrows = ne1*ne2*ne3;
    const int num_blocks = nrows < 65535 ? nrows : 65535;
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(num_blocks, CUDA_SITU_BLOCK_SIZE, 0, stream);

    ggml_cuda_kernel_launch(situ_f32, launch_params, (const float *) x->data, (const float *) up->data, (float *) dst->data,
                            ne0, ne1, ne2, ne3, sx1, sx2, sx3, su1, su2, su3, s0, s2, s5, s7);
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx,
                       const ggml_tensor * x,
                       const ggml_tensor * up,
                       ggml_tensor * dst,
                       const float s0, const float s2, const float s5, const float s7) {
    GGML_ASSERT(x->type  == GGML_TYPE_F32);
    GGML_ASSERT(up->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(x, up));
    GGML_ASSERT(ggml_are_same_shape(x, dst));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(x->nb[0]  == sizeof(float));
    GGML_ASSERT(up->nb[0] == sizeof(float));

    situ_f32_cuda(x, up, dst, s0, s2, s5, s7, ctx.stream());
}
