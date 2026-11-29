// llama-distill — quantization-native distillation trainer (plan §8 M4a/M4b).
//
// M4a: finite-difference check of the gradient engine on the real model graph. Two parameters,
//      one learned-scale element and one weight-matrix element, analytic vs central difference.
// M4b: one real optimiser step: host F32 gradients -> apply_update_blockwise() -> the quantized
//      payload is updated in place. No F32 master copy of any weight is ever created.
//
// The engine computes gradients one virtual-layer segment at a time (src/llama-train-grad.cpp);
// this binary owns the loss, the optimiser and the payload.

#include "llama.h"
#include "llama-context.h"
#include "llama-train-grad.h"
#include "llama-train-quant.h"

#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void usage(const char * argv0) {
    printf(
        "usage: %s -m MODEL [options]\n"
        "\n"
        "  -m, --model PATH        GGUF model; its quantization is used as-is, never converted\n"
        "  -f, --file PATH         raw text used as the training sequence\n"
        "      --seq N             tokens per micro-batch (default 256)\n"
        "      --ngl N             layers offloaded (default 0: the segment engine is host-resident)\n"
        "      --load MODE         auto|none|mmap|mlock|mmap_mlock|direct_io (default auto)\n"
        "      --lr F              learning rate (default 1e-4)\n"
        "      --optimizer NAME    sgd|adafactor (default sgd)\n"
        "      --clip F            global RMS clip, 0 disables (default 1.0)\n"
        "      --max-steps N       optimiser steps to run (default 0)\n"
        "      --fd-check          finite-difference gradient check (M4a gate) and exit\n"
        "      --fd-tensor NAME    second FD tensor (default blk.16.attn_qk_scale.weight)\n"
        "      --fd-elem N         element index for the second FD tensor (default 0)\n"
        "      --assert-trainable N  fail unless exactly N tensors are trainable (507 for Dory)\n"
        "      --seed N            RNG seed (default 1234)\n"
        "      --out PATH          output GGUF (written after the last step)\n"
        "      --verbose\n",
        argv0);
}

static bool tensor_lookup(struct llama_train_grad * eng, const char * name, int64_t * idx, struct ggml_tensor ** t) {
    const int64_t n = llama_train_grad_n_trainable(eng);
    for (int64_t i = 0; i < n; ++i) {
        struct ggml_tensor * w = llama_train_grad_trainable(eng, i);
        if (strcmp(w->name, name) == 0) {
            *idx = i;
            *t = w;
            return true;
        }
    }
    return false;
}

static bool read_elem(struct ggml_tensor * w, int64_t elem, float * out) {
    if (w->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(w, out, elem * sizeof(float), sizeof(float));
        return true;
    }
    if (w->type == GGML_TYPE_BF16) {
        ggml_bf16_t v;
        ggml_backend_tensor_get(w, &v, elem * sizeof(ggml_bf16_t), sizeof(ggml_bf16_t));
        *out = ggml_bf16_to_fp32(v);
        return true;
    }
    if (w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_Q6_K) {
        const int64_t n_per_row = w->ne[0];
        if (elem < 0 || elem >= ggml_nelements(w) || n_per_row % 256 != 0) {
            return false;
        }
        const int64_t row = elem / n_per_row;
        const int64_t col = elem % n_per_row;
        const int64_t blk = col / 256;
        const size_t  bsz = ggml_type_size(w->type) * 256 / ggml_blck_size(w->type);
        std::vector<char>  bytes(bsz);
        std::vector<float> f(256);
        const size_t rowoff = ggml_row_size(w->type, n_per_row) * (size_t) row;
        ggml_backend_tensor_get(w, bytes.data(), rowoff + (size_t) blk * bsz, bsz);
        ggml_get_type_traits(w->type)->to_float(bytes.data(), f.data(), 256);
        *out = f[col % 256];
        return true;
    }
    return false;
}

static bool perturb_elem(struct ggml_tensor * w, int64_t elem, float delta, float * actual) {
    float before = 0.0f;
    if (!read_elem(w, elem, &before)) {
        return false;
    }
    if (w->type == GGML_TYPE_F32) {
        const float v = before + delta;
        ggml_backend_tensor_set(w, &v, elem * sizeof(float), sizeof(float));
    } else if (w->type == GGML_TYPE_BF16) {
        const ggml_bf16_t v = ggml_fp32_to_bf16(before + delta);
        ggml_backend_tensor_set(w, &v, elem * sizeof(ggml_bf16_t), sizeof(ggml_bf16_t));
    } else if (w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_Q6_K) {
        const int64_t n_per_row = w->ne[0];
        const int64_t row = elem / n_per_row;
        const int64_t col = elem % n_per_row;
        const int64_t blk = col / 256;
        const size_t  bsz = ggml_type_size(w->type) * 256 / ggml_blck_size(w->type);
        std::vector<char>  bytes(bsz);
        std::vector<float> f(256);
        const size_t rowoff = ggml_row_size(w->type, n_per_row) * (size_t) row;
        ggml_backend_tensor_get(w, bytes.data(), rowoff + (size_t) blk * bsz, bsz);
        ggml_get_type_traits(w->type)->to_float(bytes.data(), f.data(), 256);
        f[col % 256] += delta;
        std::vector<char> q(bsz);
        ggml_quantize_chunk(w->type, f.data(), q.data(), 0, 1, 256, nullptr);
        ggml_backend_tensor_set(w, q.data(), rowoff + (size_t) blk * bsz, bsz);
    } else {
        return false;
    }
    float after = 0.0f;
    if (!read_elem(w, elem, &after)) {
        return false;
    }
    *actual = after - before;
    return true;
}

static double host_ce(const float * logits, int64_t n_vocab, int64_t n_tok,
                      const std::vector<llama_token> & tokens, std::vector<float> * dlogits) {
    const int64_t n_row = n_tok - 1;
    if (dlogits) {
        dlogits->assign((size_t) n_vocab * (size_t) n_tok, 0.0f);
    }
    double sum = 0.0;
    std::vector<double> p((size_t) n_vocab);
    for (int64_t t = 0; t < n_row; ++t) {
        const float * z = logits + (size_t) t * n_vocab;
        double mx = -INFINITY;
        for (int64_t i = 0; i < n_vocab; ++i) {
            if (z[i] > mx) mx = z[i];
        }
        double s = 0.0;
        for (int64_t i = 0; i < n_vocab; ++i) {
            p[i] = std::exp((double) z[i] - mx);
            s += p[i];
        }
        const int64_t y = tokens[t + 1];
        sum += -(std::log(p[y]) - std::log(s));
        if (dlogits) {
            float * d = dlogits->data() + (size_t) t * n_vocab;
            for (int64_t i = 0; i < n_vocab; ++i) {
                d[i] = (float) (p[i] / s);
            }
            d[y] -= 1.0f;
            for (int64_t i = 0; i < n_vocab; ++i) {
                d[i] /= (float) n_row;
            }
        }
    }
    return sum / (double) n_row;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    const char * model_path = "/mnt/ssd-512/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf";
    const char * corpus     = nullptr;
    const char * out_path   = nullptr;
    const char * mp_load    = "none";
    const char * fd_name    = "blk.16.attn_qk_scale.weight";
    const char * optimizer  = "sgd";
    int    seq = 256, ngl = 0, max_steps = 0, fd_elem = 0;
    int    assert_trainable = -1;
    float  lr = 1e-4f, clip = 1.0f;
    bool   fd_check = false, verbose = false;
    uint64_t seed = 1234;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (a == "-m" || a == "--model") model_path = next("--model");
        else if (a == "-f" || a == "--file")   corpus = next("--file");
        else if (a == "--seq")     seq = atoi(next("--seq"));
        else if (a == "--ngl")     ngl = atoi(next("--ngl"));
        else if (a == "--load")    mp_load = next("--load");
        else if (a == "--lr")      lr = (float) atof(next("--lr"));
        else if (a == "--clip")    clip = (float) atof(next("--clip"));
        else if (a == "--optimizer") optimizer = next("--optimizer");
        else if (a == "--max-steps") max_steps = atoi(next("--max-steps"));
        else if (a == "--fd-check")  fd_check = true;
        else if (a == "--fd-tensor") fd_name = next("--fd-tensor");
        else if (a == "--fd-elem")   fd_elem = atoi(next("--fd-elem"));
        else if (a == "--assert-trainable") assert_trainable = atoi(next("--assert-trainable"));
        else if (a == "--seed")      seed = (uint64_t) strtoull(next("--seed"), nullptr, 10);
        else if (a == "--out")       out_path = next("--out");
        else if (a == "--verbose")   verbose = true;
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { fprintf(stderr, "unknown argument: %s\n", a.c_str()); usage(argv[0]); return 2; }
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    mp.load_mode    = llama_load_mode_from_str(mp_load);
    if (mp.load_mode == LLAMA_LOAD_MODE_MMAP || mp.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK ||
        mp.load_mode == LLAMA_LOAD_MODE_AUTO) {
        // an mmap'd GGUF is mapped read-only: the in-place update of the quantized payload would
        // fault on the first write, and so would a finite-difference probe of a weight
        fprintf(stderr, "--load %s maps the weights read-only; training needs --load none "
                        "(the payload is written in place)\n", mp_load);
        return 2;
    }
    struct llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 2; }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = seq;
    cp.n_batch         = seq;
    cp.n_ubatch        = seq;
    cp.n_threads       = 8;
    cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 2; }
    if (!ctx->opt_prepare_training()) { fprintf(stderr, "training mode refused\n"); return 2; }

    std::string text;
    if (corpus) {
        FILE * f = fopen(corpus, "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", corpus); return 2; }
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
        fclose(f);
    } else {
        text =
            "The quick brown fox jumps over the lazy dog. In a distant valley a small machine "
            "learned to read, then to write, then to reason about the world one token at a time. "
            "Every step it made was small, and every mistake it made was recorded, so that the "
            "next step could be better than the last. The teacher watched and spoke in soft "
            "probabilities, and the student listened carefully, adjusting what it believed about "
            "each word until the two distributions agreed.";
    }
    std::vector<llama_token> all(text.size() + 64);
    const int n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), all.data(),
                                     (int32_t) all.size(), true, true);
    if (n_tok < seq) { fprintf(stderr, "corpus too short: %d tokens for seq %d\n", n_tok, seq); return 2; }
    std::vector<llama_token> tokens(all.begin(), all.begin() + seq);

    llama_batch batch = llama_batch_init(seq, 0, 1);
    for (int i = 0; i < seq; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }
    batch.n_tokens = seq;

    llama_train_grad_params gp = { (uint32_t) seq, /*cpu_only=*/true, verbose, 8,
                                   /*whole_backward=*/false };
    struct llama_train_grad * eng = llama_train_grad_init(ctx, &gp);
    if (!eng) { fprintf(stderr, "gradient engine init failed\n"); return 2; }

    const int64_t n_trainable = llama_train_grad_n_trainable(eng);
    printf("trainable tensors: %lld\n", (long long) n_trainable);
    if (assert_trainable >= 0 && n_trainable != assert_trainable) {
        fprintf(stderr, "ASSERT-TRAINABLE FAILED: expected %d, got %lld\n", assert_trainable,
                (long long) n_trainable);
        return 1;
    }

    auto forward_and_loss = [&](std::vector<float> * dlogits, double * loss) -> bool {
        if (!llama_train_grad_forward(eng, &batch)) return false;
        size_t n = 0;
        const float * lg = llama_train_grad_logits(eng, &n);
        if (!lg) return false;
        const int64_t n_vocab = (int64_t) (n / (size_t) seq);
        *loss = host_ce(lg, n_vocab, seq, tokens, dlogits);
        return true;
    };

    std::vector<float> dlogits;
    double loss0 = 0.0;
    if (!forward_and_loss(&dlogits, &loss0)) { fprintf(stderr, "forward failed\n"); return 2; }
    printf("forward: loss=%.6f dlogits=%zu\n", loss0, dlogits.size());

    // The whole-graph backward needs ~98 GiB at 4B and cannot fit on this host; the segmented
    // path expands one virtual-layer at a time and is the engine's memory-bounded contract.
    if (!llama_train_grad_backward_segmented(eng, dlogits.data(), dlogits.size())) {
        fprintf(stderr, "backward failed\n");
        return 2;
    }
    printf("backward: segments=%lld nonfinite=%lld touched=%lld/%lld max_abs=%.3e\n",
           (long long) llama_train_grad_n_segments(eng), (long long) llama_train_grad_n_nonfinite(eng),
           (long long) llama_train_grad_n_touched(eng), (long long) llama_train_grad_n_tensors(eng),
           (double) llama_train_grad_max_abs(eng));

    if (fd_check) {
        const char * names[2] = { "blk.16.residual_alpha.weight", fd_name };
        const int    elems[2] = { 3, fd_elem };
        const float  eps[2]   = { 2e-3f, 2e-2f };
        int n_pass = 0;
        for (int k = 0; k < 2; ++k) {
            int64_t idx = -1;
            struct ggml_tensor * w = nullptr;
            if (!tensor_lookup(eng, names[k], &idx, &w)) {
                printf("fd[%d] '%s': not a trainable tensor\n", k, names[k]);
                continue;
            }
            float * g = llama_train_grad_grad(eng, w);
            if (!g) { printf("fd[%d]: no gradient buffer for '%s'\n", k, names[k]); continue; }
            const float g_elem = g[elems[k]];
            printf("fd[%d] '%s' type=%s ne=%lldx%lld g_elem=%.6e\n", k, names[k],
                   ggml_type_name(w->type), (long long) w->ne[0], (long long) w->ne[1], (double) g_elem);
            fflush(stdout);
            float dplus = 0.0f, dminus = 0.0f;
            if (!perturb_elem(w, elems[k], +eps[k], &dplus)) { printf("fd[%d]: perturb + failed\n", k); continue; }
            printf("fd[%d] perturb+ delta=%.6e ok\n", k, (double) dplus); fflush(stdout);
            double lp = 0.0;
            if (!forward_and_loss(nullptr, &lp)) { printf("fd[%d]: forward + failed\n", k); continue; }
            printf("fd[%d] L+=%.8f\n", k, lp); fflush(stdout);
            if (!perturb_elem(w, elems[k], -(dplus + eps[k]), &dminus)) { printf("fd[%d]: perturb - failed\n", k); continue; }
            double lm = 0.0;
            if (!forward_and_loss(nullptr, &lm)) { printf("fd[%d]: forward - failed\n", k); continue; }
            float dummy = 0.0f;
            perturb_elem(w, elems[k], -(dplus + dminus), &dummy);

            const double d = (double) dplus - (double) dminus;
            const double g_fd = d != 0.0 ? (lp - lm) / d : 0.0;
            const double rel  = std::fabs(g_fd - (double) g_elem) / std::max(std::fabs((double) g_elem), 1e-6);
            const bool ok = std::isfinite(g_fd) && std::isfinite(g_elem) && rel <= 1e-2;
            n_pass += ok ? 1 : 0;
            printf("fd[%d] '%s' type=%s elem=%d d+=%.6e d-=%.6e L+=%.8f L-=%.8f "
                   "g_fd=%.6e g=%.6e rel=%.3e -> %s\n",
                   k, names[k], ggml_type_name(w->type), elems[k], (double) dplus, (double) dminus,
                   lp, lm, g_fd, (double) g_elem, rel, ok ? "PASS" : "FAIL");
        }
        printf("M4a gate: %d/2 finite-difference checks pass\n", n_pass);
        llama_train_grad_free(eng);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return n_pass == 2 ? 0 : 1;
    }

    if (max_steps > 0) {
        // payload snapshot for the delta measurement (host-resident weights)
        std::vector<uint8_t> before;
        std::vector<size_t>  bytes(n_trainable, 0);
        for (int64_t k = 0; k < n_trainable; ++k) {
            struct ggml_tensor * w = llama_train_grad_trainable(eng, k);
            const size_t n = ggml_nbytes(w);
            bytes[k] = n;
            const size_t at = before.size();
            before.resize(at + n);
            ggml_backend_tensor_get(w, before.data() + at, 0, n);
        }
        const size_t total_bytes = before.size();

        double g2 = 0.0;
        for (int64_t k = 0; k < n_trainable; ++k) {
            struct ggml_tensor * w = llama_train_grad_trainable(eng, k);
            const float * g = llama_train_grad_grad(eng, w);
            const size_t ne = (size_t) ggml_nelements(w);
            for (size_t i = 0; i < ne; ++i) {
                g2 += (double) g[i] * (double) g[i];
            }
        }
        const double rms = std::sqrt(g2 / std::max<int64_t>(1, llama_train_grad_n_elems(eng)));
        const double gscale = (clip > 0.0f) ? std::min(1.0, (double) clip / std::max(rms, 1e-12)) : 1.0;
        printf("optimizer=%s rms=%.6e clip_scale=%.6e lr=%.3e\n", optimizer, rms, gscale, (double) lr);

        size_t updated = 0, n_elems = 0;
        float max_abs = 0.0f;
        struct ggml_init_params uip = { 64ull * 1024 * 1024, nullptr, true };
        for (int64_t k = 0; k < n_trainable; ++k) {
            struct ggml_tensor * w = llama_train_grad_trainable(eng, k);
            const float * g = llama_train_grad_grad(eng, w);
            if (!g) continue;
            const size_t ne = (size_t) ggml_nelements(w);

            struct ggml_context * uctx = ggml_init(uip);
            struct ggml_tensor * u = ggml_new_tensor(uctx, GGML_TYPE_F32, GGML_MAX_DIMS, w->ne);
            struct ggml_tensor * r = ggml_new_tensor(uctx, GGML_TYPE_Q8_0, GGML_MAX_DIMS, w->ne);
            ggml_set_name(u, "nqp_update");
            ggml_set_name(r, "nqp_residual");
            ggml_backend_buffer_t ub = ggml_backend_alloc_ctx_tensors_from_buft(uctx, ggml_backend_cpu_buffer_type());
            if (!ub) { fprintf(stderr, "update buffer failed\n"); return 2; }

            std::vector<float> uv(ne);
            for (size_t i = 0; i < ne; ++i) {
                uv[i] = (float) ((double) g[i] * (double) lr * gscale);
                if (std::fabs(uv[i]) > max_abs) max_abs = std::fabs(uv[i]);
            }
            ggml_backend_tensor_set(u, uv.data(), 0, ne * sizeof(float));
            std::vector<uint8_t> zero(ggml_nbytes(r), 0);
            ggml_backend_tensor_set(r, zero.data(), 0, zero.size());

            uint64_t rng = seed + (uint64_t) k;
            if (!llama_train_quant::apply_update_blockwise(w, u, r, GGML_TYPE_Q8_0, 256, true, &rng)) {
                fprintf(stderr, "update refused for '%s' (%s)\n", w->name, ggml_type_name(w->type));
                return 2;
            }
            ++updated;
            n_elems += ne;
            ggml_backend_buffer_free(ub);
            ggml_free(uctx);
        }

        size_t at = 0, changed = 0;
        int    n_changed_tensors = 0;
        for (int64_t k = 0; k < n_trainable; ++k) {
            struct ggml_tensor * w = llama_train_grad_trainable(eng, k);
            std::vector<uint8_t> now(bytes[k]);
            ggml_backend_tensor_get(w, now.data(), 0, bytes[k]);
            size_t c = 0;
            for (size_t i = 0; i < bytes[k]; ++i) {
                if (now[i] != before[at + i]) ++c;
            }
            changed += c;
            if (c) ++n_changed_tensors;
            at += bytes[k];
        }
        printf("step: loss=%.6f updated_tensors=%zu/%lld elems=%zu payload_bytes=%zu "
               "changed_bytes=%zu changed_tensors=%d max_abs_update=%.3e nan=%lld\n",
               loss0, updated, (long long) n_trainable, n_elems, total_bytes, changed, n_changed_tensors,
               (double) max_abs, (long long) llama_train_grad_n_nonfinite(eng));
        const bool ok = llama_train_grad_n_nonfinite(eng) == 0 && updated == (size_t) n_trainable &&
                        std::isfinite(loss0) && changed > 0 && max_abs > 0.0f && max_abs < 1e3f;
        printf("M4b gate: nan=0? %s | all trainable updated? %s | loss finite? %s | payload delta "
               "bounded and non-zero? %s -> %s\n",
               llama_train_grad_n_nonfinite(eng) == 0 ? "YES" : "NO",
               updated == (size_t) n_trainable ? "YES" : "NO",
               std::isfinite(loss0) ? "YES" : "NO",
               (changed > 0 && max_abs > 0.0f && max_abs < 1e3f) ? "YES" : "NO",
               ok ? "PASS" : "FAIL");

        if (out_path) {
            llama_model_save_to_file(model, out_path);
            printf("saved: %s\n", out_path);
        }
        llama_train_grad_free(eng);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return ok ? 0 : 1;
    }

    llama_train_grad_free(eng);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
