// M4 gate (2/3): the pager accounts for every byte of the quantized payload and moves it
// between tiers without arithmetic.
#include "llama-train-pager.h"
#include "llama.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    const char * model_path = argc > 1 ? argv[1]
        : "/mnt/ssd-512/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf";
    const char * ckpt = argc > 2 ? argv[2] : "/home/twinfinz/.hermes/cache/scratch/m4_pager";

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // host resident: the RAM tier, which is the honest default when a card is absent
    struct llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { printf("model load failed\n"); return 2; }

    int failures = 0;

    // --- RAM tier: discovery and accounting against the known file payload -------------
    llama_train_pager_params p = {};
    p.tier = LLAMA_TRAIN_TIER_RAM;
    p.n_segments = 3;
    p.seq = 256;
    p.grad_accum = 1;
    p.n_loops = 2;
    llama_train_pager * pager = llama_train_pager_init(model, &p);
    if (!pager) { printf("pager init failed\n"); return 2; }

    size_t bytes[3] = {0, 0, 0};
    const size_t total = llama_train_pager_bytes(pager, bytes);
    uint32_t n_tensors = 0, seg_tensors[3] = {0,0,0};
    size_t seg_bytes[3] = {0,0,0};
    for (uint32_t s = 0; s < 3; ++s) {
        seg_tensors[s] = llama_train_pager_n_tensors(pager, s);
        seg_bytes[s]   = llama_train_pager_segment_bytes(pager, s);
        n_tensors += seg_tensors[s];
    }
    printf("pager: tensors=%u segs=%u/%u/%u bytes(vram=%zu ram=%zu disk=%zu) total=%zu\n",
           n_tensors, seg_tensors[0], seg_tensors[1], seg_tensors[2],
           bytes[0], bytes[1], bytes[2], total);

    const bool count_ok = n_tensors == 507;
    const bool sum_ok   = seg_bytes[0] + seg_bytes[1] + seg_bytes[2] == total;
    const bool ram_ok   = bytes[1] == total && bytes[0] == 0;
    printf("gate a: tensors=507? %s | segment bytes sum to total? %s | host-resident classified as ram? %s\n",
           count_ok ? "PASS" : "FAIL", sum_ok ? "PASS" : "FAIL", ram_ok ? "PASS" : "FAIL");
    failures += !(count_ok && sum_ok && ram_ok);

    // --- segment lifecycle --------------------------------------------------------------
    bool life = llama_train_pager_begin_segment(pager, 0);
    life = life && llama_train_pager_commit_segment(pager, 0);
    life = life && llama_train_pager_end_step(pager);
    const bool step_ok = llama_train_pager_step(pager) == 1;
    const bool refuse_ok = !llama_train_pager_begin_segment(pager, 3); // out of range
    printf("gate b: begin/commit/end_step=%s step=%lld out_of_range_refused=%s\n",
           life ? "PASS" : "FAIL", (long long) llama_train_pager_step(pager),
           refuse_ok ? "PASS" : "FAIL");
    failures += !(life && step_ok && refuse_ok);
    llama_train_pager_free(pager);

    // --- boundary handoff ---------------------------------------------------------------
    p.tier = LLAMA_TRAIN_TIER_RAM;
    pager = llama_train_pager_init(model, &p);
    const size_t n = 4096;
    std::vector<float> act(n);
    for (size_t i = 0; i < n; ++i) act[i] = (float) i * 0.5f;
    void * stored = llama_train_pager_save_boundary(pager, 0, "l_out", act.data(), n * sizeof(float));
    void * loaded = llama_train_pager_load_boundary(pager, 1, "l_out");
    void * missing = llama_train_pager_load_boundary(pager, 0, "not_there");
    const bool boundary_ok = stored != nullptr && loaded == nullptr && missing == nullptr;
    const uint64_t ck = llama_train_pager_boundary_checksum(pager, 0);
    printf("gate c: save(seg0)=%p load(seg1)=%p load(missing)=%p checksum=%016llx -> %s\n",
           stored, loaded, missing, (unsigned long long) ck,
           (boundary_ok && ck != 0) ? "PASS" : "FAIL");
    failures += !(boundary_ok && ck != 0);
    llama_train_pager_free(pager);

    // --- NVME tier: refuses without a directory, writes a verifiable payload with one -----
    llama_train_pager_params bad = p;
    bad.tier = LLAMA_TRAIN_TIER_NVME;
    bad.checkpoint_dir = nullptr;
    const bool nvme_refused = llama_train_pager_init(model, &bad) == nullptr;

    bad.checkpoint_dir = ckpt;
    llama_train_pager * np = llama_train_pager_init(model, &bad);
    size_t nb[3] = {0,0,0};
    llama_train_pager_bytes(np, nb);
    const bool wrote = np && llama_train_pager_begin_segment(np, 0) &&
                       llama_train_pager_commit_segment(np, 0) && llama_train_pager_end_step(np);
    const size_t seg0 = llama_train_pager_segment_bytes(np, 0);
    std::string path = std::string(ckpt) + "/seg_0.bin";
    FILE * f = std::fopen(path.c_str(), "rb");
    size_t on_disk = 0;
    if (f) { std::fseek(f, 0, SEEK_END); on_disk = (size_t) std::ftell(f); std::fclose(f); }
    const bool disk_ok = wrote && on_disk == seg0;
    printf("gate d: nvme_no_dir_refused=%s wrote=%s disk=%zu expected=%zu disk_bytes_reported=%zu -> %s\n",
           nvme_refused ? "yes" : "no", wrote ? "yes" : "no", on_disk, seg0, nb[2],
           (nvme_refused && disk_ok && nb[2] == total) ? "PASS" : "FAIL");
    failures += !(nvme_refused && disk_ok);
    llama_train_pager_free(np);

    llama_model_free(model);
    printf("\nM4 gate (2/3) pager: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
