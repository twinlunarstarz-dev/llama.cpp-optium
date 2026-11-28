#include "llama-train-pager.h"

#include "llama-model.h"

#include <ggml-backend.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

uint64_t fnv1a(const void * data, size_t bytes) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

bool is_device_resident(const ggml_tensor * t) {
    return t->buffer != nullptr && !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(t->buffer));
}

} // namespace

struct llama_train_pager {
    const llama_model * model = nullptr;
    llama_train_pager_params p = {};

    std::vector<ggml_tensor *> tensors;                  // all trainable, in discovery order
    std::vector<std::vector<ggml_tensor *>> segments;    // partitioned for the pager
    std::vector<size_t> seg_bytes;

    std::unordered_map<std::string, std::vector<uint8_t>> boundaries;

    FILE * journal = nullptr;
    int64_t step = 0;
    size_t bytes_vram = 0;
    size_t bytes_ram  = 0;
    size_t bytes_disk = 0;
};

static std::string seg_path(const llama_train_pager * pager, uint32_t seg) {
    return std::string(pager->p.checkpoint_dir) + "/seg_" + std::to_string(seg) + ".bin";
}

static std::string journal_path(const llama_train_pager * pager) {
    return std::string(pager->p.checkpoint_dir) + "/journal.txt";
}

llama_train_pager * llama_train_pager_init(const struct llama_model * model, const llama_train_pager_params * p) {
    if (model == nullptr || p == nullptr || p->n_segments == 0) {
        return nullptr;
    }
    if (p->tier == LLAMA_TRAIN_TIER_NVME && (p->checkpoint_dir == nullptr || p->checkpoint_dir[0] == '\0')) {
        return nullptr; // the NVME tier has nowhere to put the weights
    }

    const llama_model_base * arch = dynamic_cast<const llama_model_base *>(model);
    if (arch == nullptr) {
        return nullptr;
    }

    llama_train_pager * pager = new llama_train_pager();
    pager->model = model;
    pager->p  = *p;

    std::vector<ggml_tensor *> trainable;
    arch->collect_trainable(trainable);
    if (trainable.empty()) {
        delete pager;
        return nullptr;
    }
    pager->tensors = trainable;

    // Contiguous partition: discovery order is block order, so a segment owns a run of blocks.
    pager->segments.resize(p->n_segments);
    pager->seg_bytes.assign(p->n_segments, 0);
    const size_t per = (trainable.size() + p->n_segments - 1) / p->n_segments;
    for (size_t i = 0; i < trainable.size(); ++i) {
        const uint32_t seg = (uint32_t) (i / per < p->n_segments ? i / per : p->n_segments - 1);
        pager->segments[seg].push_back(trainable[i]);
        pager->seg_bytes[seg] += ggml_nbytes(trainable[i]);
    }

    for (ggml_tensor * t : trainable) {
        const size_t n = ggml_nbytes(t);
        if (is_device_resident(t)) {
            pager->bytes_vram += n;
        } else {
            pager->bytes_ram += n;
        }
        if (p->tier == LLAMA_TRAIN_TIER_NVME) {
            pager->bytes_disk += n;
        }
    }

    if (p->checkpoint_dir != nullptr && p->checkpoint_dir[0] != '\0') {
        pager->journal = std::fopen(journal_path(pager).c_str(), "a");
    }
    return pager;
}

void llama_train_pager_free(llama_train_pager * pager) {
    if (pager == nullptr) return;
    if (pager->journal != nullptr) std::fclose(pager->journal);
    delete pager;
}

bool llama_train_pager_begin_segment(llama_train_pager * pager, uint32_t seg) {
    if (pager == nullptr || seg >= pager->segments.size()) return false;

    // A tensor with no storage cannot be computed on, and a silent skip would train a fraction of
    // what the caller believes it is training.
    for (const ggml_tensor * t : pager->segments[seg]) {
        if (t->data == nullptr) return false;
    }

    if (pager->p.tier == LLAMA_TRAIN_TIER_NVME) {
        // Refresh the payload from disk when a checkpoint for this segment exists.
        FILE * f = std::fopen(seg_path(pager, seg).c_str(), "rb");
        if (f != nullptr) {
            for (ggml_tensor * t : pager->segments[seg]) {
                const size_t n = ggml_nbytes(t);
                if (std::fread(t->data, 1, n, f) != n) { std::fclose(f); return false; }
            }
            std::fclose(f);
        }
    }
    return true;
}

bool llama_train_pager_commit_segment(llama_train_pager * pager, uint32_t seg) {
    if (pager == nullptr || seg >= pager->segments.size()) return false;

    uint64_t h = 0xcbf29ce484222325ULL;
    for (const ggml_tensor * t : pager->segments[seg]) {
        if (t->data == nullptr) return false;
        const uint8_t * b = (const uint8_t *) t->data;
        for (size_t i = 0; i < ggml_nbytes(t); ++i) { h ^= b[i]; h *= 0x100000001b3ULL; }
    }

    if (pager->p.tier == LLAMA_TRAIN_TIER_NVME) {
        FILE * f = std::fopen(seg_path(pager, seg).c_str(), "wb");
        if (f == nullptr) return false;
        for (const ggml_tensor * t : pager->segments[seg]) {
            const size_t n = ggml_nbytes(t);
            if (std::fwrite(t->data, 1, n, f) != n) { std::fclose(f); return false; }
        }
        if (std::fclose(f) != 0) return false;
    }

    if (pager->journal != nullptr) {
        std::fprintf(pager->journal, "commit step=%lld seg=%u bytes=%zu checksum=%016llx\n",
                     (long long) pager->step, seg, pager->seg_bytes[seg], (unsigned long long) h);
        std::fflush(pager->journal);
    }
    return true;
}

bool llama_train_pager_end_step(llama_train_pager * pager) {
    if (pager == nullptr) return false;
    if (pager->journal != nullptr) {
        std::fprintf(pager->journal, "step=%lld done segs=%u vram=%zu ram=%zu disk=%zu\n",
                     (long long) pager->step, (uint32_t) pager->segments.size(),
                     pager->bytes_vram, pager->bytes_ram, pager->bytes_disk);
        std::fflush(pager->journal);
    }
    ++pager->step;
    return true;
}

void * llama_train_pager_save_boundary(llama_train_pager * pager, uint32_t seg, const char * name, const void * data, size_t bytes) {
    if (pager == nullptr || name == nullptr || data == nullptr) return nullptr;
    std::string key = std::to_string(seg) + "/" + name;
    auto & slot = pager->boundaries[key];
    slot.resize(bytes);
    std::memcpy(slot.data(), data, bytes);
    return slot.data();
}

void * llama_train_pager_load_boundary(llama_train_pager * pager, uint32_t seg, const char * name) {
    if (pager == nullptr || name == nullptr) return nullptr;
    auto it = pager->boundaries.find(std::to_string(seg) + "/" + name);
    return it == pager->boundaries.end() ? nullptr : it->second.data();
}

size_t llama_train_pager_bytes(const llama_train_pager * pager, size_t out[3]) {
    if (pager == nullptr || out == nullptr) return 0;
    out[0] = pager->bytes_vram;
    out[1] = pager->bytes_ram;
    out[2] = pager->bytes_disk;
    return out[0] + out[1] + out[2];
}

uint32_t llama_train_pager_n_tensors(const llama_train_pager * pager, uint32_t seg) {
    if (pager == nullptr || seg >= pager->segments.size()) return 0;
    return (uint32_t) pager->segments[seg].size();
}

size_t llama_train_pager_segment_bytes(const llama_train_pager * pager, uint32_t seg) {
    if (pager == nullptr || seg >= pager->segments.size()) return 0;
    return pager->seg_bytes[seg];
}

uint64_t llama_train_pager_boundary_checksum(const llama_train_pager * pager, uint32_t seg) {
    if (pager == nullptr) return 0;
    std::string prefix = std::to_string(seg) + "/";
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const auto & kv : pager->boundaries) {
        if (kv.first.compare(0, prefix.size(), prefix) != 0) continue;
        uint64_t kh = fnv1a(kv.second.data(), kv.second.size());
        h ^= kh;
        h *= 0x100000001b3ULL;
    }
    return h;
}

int64_t llama_train_pager_step(const llama_train_pager * pager) {
    return pager == nullptr ? -1 : pager->step;
}
