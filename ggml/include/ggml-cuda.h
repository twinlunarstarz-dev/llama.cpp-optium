#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);
GGML_BACKEND_API bool ggml_backend_cuda_buffer_pin_resident(ggml_backend_buffer_t buffer);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

// async CPU-expert mailbox (RustingStrata shape): maps a host block so the CUDA
// dispatch/combine kernels can read/write it zero-copy, for one layer slot.
GGML_BACKEND_API bool ggml_cuda_moe_mailbox_set_slot(int32_t slot, void * host_base, int32_t k, int32_t ncap);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

enum ggml_cuda_graph_reset_reason {
    GGML_CUDA_GRAPH_RESET_NEW_KEY = 0,
    GGML_CUDA_GRAPH_RESET_POINTER_OR_SHAPE,
    GGML_CUDA_GRAPH_RESET_TOPOLOGY,
    GGML_CUDA_GRAPH_RESET_UPDATE_FAILURE,
    GGML_CUDA_GRAPH_RESET_INCOMPATIBLE,
    GGML_CUDA_GRAPH_RESET_REASON_COUNT,
};

struct ggml_backend_cuda_metrics {
    uint64_t mmid_mmvq;
    uint64_t mmid_mmq;
    uint64_t mmid_mmf;
    uint64_t mmid_cpu_fallback;
    uint64_t mmid_id_roundtrip_us;
    uint64_t graph_reuse;
    uint64_t graph_recapture;
    uint64_t graph_reset[GGML_CUDA_GRAPH_RESET_REASON_COUNT];
    uint64_t counter_overflow;
};

GGML_BACKEND_API bool ggml_backend_cuda_get_metrics(ggml_backend_t backend, struct ggml_backend_cuda_metrics * out);
GGML_BACKEND_API bool ggml_backend_cuda_get_metrics_delta(ggml_backend_t backend, const struct ggml_backend_cuda_metrics * baseline, struct ggml_backend_cuda_metrics * out);
GGML_BACKEND_API void ggml_backend_cuda_reset_metrics(ggml_backend_t backend);

// Disable CUDA graph capture/replay for all CUDA backends in this process.
// The MoE expert-cache issues dynamic H2D staged copies from the sched eval
// callback; those copies are captured into the graph and replayed with stale
// slot offsets, producing silently corrupted expert weights. Callers that
// enable such dynamic per-ubatch copies must disable graphs.
GGML_BACKEND_API void ggml_backend_cuda_disable_graphs(bool disabled);

#ifdef  __cplusplus
}
#endif
