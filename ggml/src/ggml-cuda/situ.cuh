#pragma once
#include "common.cuh"

// Inkling 2 situ FFN activation, fused end to end:
//   SCALE(x, s0) -> TANH -> SCALE(_, s2) -> MUL with SIGMOID(x)
//   [ SCALE(up, s5) -> TANH -> SCALE(_, s7) ] -> MUL
void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx,
                       const ggml_tensor * x,
                       const ggml_tensor * up,
                       ggml_tensor * dst,
                       float s0, float s2, float s5, float s7);
