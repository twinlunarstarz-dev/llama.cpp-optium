#include "llama.h"
#include "llama-train-pager.h"

#include <ggml-backend.h>

#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char * model_path = "/mnt/ssd-512/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf";
    for (int i = 1; i < argc; ++i) if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    printf("load_mode = %s\n", llama_load_mode_name(mp.load_mode));

    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { printf("load failed\n"); return 1; }

    llama_train_pager_params p = {};
    p.tier = LLAMA_TRAIN_TIER_RAM;
    p.n_segments = 3;
    p.seq = 256;
    p.checkpoint_dir = nullptr;
    llama_train_pager * pager = llama_train_pager_init(model, &p);
    if (!pager) { printf("pager init failed\n"); return 1; }

    const uint32_t seg = 2;
    const uint32_t n = llama_train_pager_n_tensors(pager, seg);
    ggml_tensor * t0 = llama_train_pager_tensor(pager, seg, 0);
    if (!t0) { printf("no tensor\n"); return 1; }
    const size_t nb = ggml_nbytes(t0);
    std::vector<unsigned char> before(nb);
    memcpy(before.data(), t0->data, nb);

    const bool writable_before = llama_train_pager_is_writable(pager, seg);
    printf("gate a: seg %u tensors=%u first=%s mapped_readonly=%d writable_before=%d -> %s\n",
           seg, n, t0->name, writable_before ? 0 : 1, (int) writable_before,
           writable_before ? "FAIL (expected a read-only mapped model)" : "PASS");

    size_t promoted = 0;
    char err[256] = {};
    const bool ok = llama_train_pager_promote(pager, seg, &promoted, err, sizeof(err));
    printf("gate b: promote ok=%d promoted=%zu/%u err=%s\n", (int) ok, promoted, n, err[0] ? err : "none");
    printf("gate b: %s\n", (ok && promoted > 0) ? "PASS" : "FAIL");

    const bool writable_after = llama_train_pager_is_writable(pager, seg);
    printf("gate c: writable_after=%d -> %s\n", (int) writable_after, writable_after ? "PASS" : "FAIL");

    const bool same = memcmp(before.data(), t0->data, nb) == 0;
    printf("gate d: payload preserved across promotion bytes=%zu identical=%d -> %s\n",
           nb, (int) same, same ? "PASS" : "FAIL");

    unsigned char * w = (unsigned char *) t0->data;
    const unsigned char orig = w[0];
    w[0] = (unsigned char) (orig ^ 0x5a);
    const bool wrote = w[0] == (unsigned char) (orig ^ 0x5a);
    w[0] = orig;
    printf("gate e: in-place write to the promoted payload accepted=%d -> %s\n", (int) wrote, wrote ? "PASS" : "FAIL");

    const char * buft = ggml_backend_buft_name(ggml_backend_buffer_get_type(t0->buffer));
    printf("buffer type after promotion: %s\n", buft ? buft : "?");

    const bool pass = !writable_before && ok && promoted > 0 && writable_after && same && wrote;
    printf("M4 mmap gate: %s\n", pass ? "PASS" : "FAIL");

    llama_train_pager_free(pager);
    llama_model_free(model);
    llama_backend_free();
    return pass ? 0 : 1;
}
