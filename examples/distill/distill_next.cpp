// llama-distill — quantization-native distillation trainer.
//
//   M4a  --fd-check        finite-difference check of the gradient engine on the real graph
//   M4b  --max-steps N     N real optimiser steps, quantized payload updated in place
//   M4c  --audit-ops       count CPU-assigned nodes in the training graph (0 required to train)
//   M5/M6                  teacher top-K cache, KL + CE loss, Adafactor, checkpoint and exact resume
//
// Invariants: no weight is ever converted to F32. Gradients live in host F32 memory owned by the
// engine; updates are applied by apply_update_blockwise() directly on the quantized payload.

#include "llama.h"
#include "llama-context.h"
#include "llama-train-grad.h"
#include "llama-train-quant.h"

#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// args
// ---------------------------------------------------------------------------

struct args {
    std::string model   = "/mnt/ssd-512/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf";
    std::string corpus;
    std::string dataset;
    std::string teacher;
    std::string out;
    std::string save;
    std::string state;
    std::string resume;
    std::string resume_state;
    std::string load = "none";
    std::string fd_tensor = "output.weight";
    std::string optimizer = "adafactor";
    int seq = 512, ngl = 0, max_steps = 0, fd_elem = 0, grad_accum = 1, loops = 2, k = 8;
    int limit = 0, save_every = 50, warmup = 10, val_every = 50;
    int assert_trainable = 507;
    float lr = 1e-4f, clip = 1.0f, alpha = 0.5f, rel_step = 0.01f;
    bool fd_check = false, audit = false, verbose = false, probe = false, dump_graph = false;
    bool diff_mode = false;
    bool fd_curve  = false;
    bool fd_rep    = false;
    bool fd_dir    = false;
    bool fd_ulp    = false;
    bool segment = false;
    uint64_t seed = 1234;
};

static void usage(const char * a0) {
    printf("usage: %s [options]\n"
           "  -m, --model PATH        student GGUF (quantization used as-is)\n"
           "  -f, --file PATH         raw text sequence (single-batch modes)\n"
           "      --dataset PATH      messages[] JSONL corpus\n"
           "      --teacher PATH      teacher top-K cache shard from llama-logits\n"
           "      --seq N             tokens per sequence (default 512)\n"
           "      --ngl N             layers offloaded (0 = host segment engine)\n"
           "      --load MODE         must be 'none' for training\n"
           "      --lr F --alpha F --k K --grad-accum N --loops N\n"
           "      --optimizer NAME    sgd|adafactor\n"
           "      --max-steps N       optimiser steps\n"
           "      --fd-check [--fd-tensor NAME --fd-elem N]\n"
           "      --fd-curve          print the loss along one payload element (no backward)\n"
           "      --audit-ops         report CPU-assigned nodes in the training graph\n"
           "      --save PATH --save-every N --state PATH\n"
           "      --resume PATH --resume-state PATH\n"
           "      --probe             forward only, print loss and logits statistics\n"
           "      --limit N --seed N --assert-trainable N --verbose\n", a0);
}

static bool parse_args(int argc, char ** argv, args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", w); return nullptr; }
            return argv[++i];
        };
        const char * v = nullptr;
        if (k == "-m" || k == "--model") { if (!(v = next("--model"))) return false; a.model = v; }
        else if (k == "-f" || k == "--file") { if (!(v = next("--file"))) return false; a.corpus = v; }
        else if (k == "--dataset") { if (!(v = next("--dataset"))) return false; a.dataset = v; }
        else if (k == "--teacher") { if (!(v = next("--teacher"))) return false; a.teacher = v; }
        else if (k == "--out") { if (!(v = next("--out"))) return false; a.out = v; }
        else if (k == "--save") { if (!(v = next("--save"))) return false; a.save = v; }
        else if (k == "--state") { if (!(v = next("--state"))) return false; a.state = v; }
        else if (k == "--resume") { if (!(v = next("--resume"))) return false; a.resume = v; }
        else if (k == "--resume-state") { if (!(v = next("--resume-state"))) return false; a.resume_state = v; }
        else if (k == "--load") { if (!(v = next("--load"))) return false; a.load = v; }
        else if (k == "--fd-tensor") { if (!(v = next("--fd-tensor"))) return false; a.fd_tensor = v; }
        else if (k == "--optimizer") { if (!(v = next("--optimizer"))) return false; a.optimizer = v; }
        else if (k == "--seq") { if (!(v = next("--seq"))) return false; a.seq = atoi(v); }
        else if (k == "--ngl") { if (!(v = next("--ngl"))) return false; a.ngl = atoi(v); }
        else if (k == "--max-steps") { if (!(v = next("--max-steps"))) return false; a.max_steps = atoi(v); }
        else if (k == "--fd-elem") { if (!(v = next("--fd-elem"))) return false; a.fd_elem = atoi(v); }
        else if (k == "--grad-accum") { if (!(v = next("--grad-accum"))) return false; a.grad_accum = atoi(v); }
        else if (k == "--loops") { if (!(v = next("--loops"))) return false; a.loops = atoi(v); }
        else if (k == "--k") { if (!(v = next("--k"))) return false; a.k = atoi(v); }
        else if (k == "--limit") { if (!(v = next("--limit"))) return false; a.limit = atoi(v); }
        else if (k == "--save-every") { if (!(v = next("--save-every"))) return false; a.save_every = atoi(v); }
        else if (k == "--warmup") { if (!(v = next("--warmup"))) return false; a.warmup = atoi(v); }
        else if (k == "--assert-trainable") { if (!(v = next("--assert-trainable"))) return false; a.assert_trainable = atoi(v); }
        else if (k == "--lr") { if (!(v = next("--lr"))) return false; a.lr = (float) atof(v); }
        else if (k == "--clip") { if (!(v = next("--clip"))) return false; a.clip = (float) atof(v); }
        else if (k == "--alpha") { if (!(v = next("--alpha"))) return false; a.alpha = (float) atof(v); }
        else if (k == "--rel-step") { if (!(v = next("--rel-step"))) return false; a.rel_step = (float) atof(v); }
        else if (k == "--seed") { if (!(v = next("--seed"))) return false; a.seed = strtoull(v, nullptr, 10); }
        else if (k == "--fd-check") a.fd_check = true;
        else if (k == "--fd-curve") a.fd_curve = true;
        else if (k == "--fd-rep") a.fd_rep = true;
        else if (k == "--fd-dir") a.fd_dir = true;
        else if (k == "--fd-ulp") a.fd_ulp = true;
        else if (k == "--audit-ops") a.audit = true;
        else if (k == "--probe") a.probe = true;
        else if (k == "--dump-graph") a.dump_graph = true;
        else if (k == "--segments") a.segment = true;
        else if (k == "--diff-modes") a.diff_mode = true;
        else if (k == "--verbose") a.verbose = true;
        else if (k == "-h" || k == "--help") { usage(argv[0]); return false; }
        else { fprintf(stderr, "unknown argument: %s\n", k.c_str()); return false; }
    }
    return true;
}

// ---------------------------------------------------------------------------
// teacher cache
// ---------------------------------------------------------------------------

struct kd_rec {
    uint32_t T = 0, K = 0;
    std::vector<uint32_t> ids;
    std::vector<uint16_t> lp;
    std::vector<float>    lse;
};

static bool load_teacher(const std::string & path, std::map<uint64_t, kd_rec> & out, int k_keep) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open teacher cache %s\n", path.c_str()); return false; }
    uint32_t magic = 0, ver = 0;
    if (fread(&magic, 4, 1, f) != 1 || fread(&ver, 4, 1, f) != 1 || magic != 0x314C4C44 || ver != 1) {
        fprintf(stderr, "%s is not a llama-logits cache\n", path.c_str());
        fclose(f);
        return false;
    }
    for (;;) {
        uint64_t sid = 0; uint32_t T = 0; uint16_t K = 0;
        if (fread(&sid, 8, 1, f) != 1 || fread(&T, 4, 1, f) != 1 || fread(&K, 2, 1, f) != 1) break;
        kd_rec r; r.T = T; r.K = K;
        r.ids.resize((size_t) T * K); r.lp.resize((size_t) T * K); r.lse.resize(T);
        if (fread(r.ids.data(), 4, r.ids.size(), f) != r.ids.size() ||
            fread(r.lp.data(), 2, r.lp.size(), f) != r.lp.size() ||
            fread(r.lse.data(), 4, r.lse.size(), f) != r.lse.size()) break;
        if (k_keep > 0 && (int) r.K > k_keep) {
            const uint32_t K2 = (uint32_t) k_keep;
            std::vector<uint32_t> ids((size_t) T * K2);
            std::vector<uint16_t> lp((size_t) T * K2);
            for (uint32_t t = 0; t < T; ++t) {
                memcpy(&ids[(size_t) t * K2], &r.ids[(size_t) t * K], K2 * 4);
                memcpy(&lp[(size_t) t * K2],  &r.lp[(size_t) t * K],  K2 * 2);
            }
            r.ids.swap(ids); r.lp.swap(lp); r.K = (uint16_t) K2;
        }
        out[sid] = std::move(r);
    }
    fclose(f);
    printf("teacher cache: %zu sequences\n", out.size());
    return !out.empty();
}

// ---------------------------------------------------------------------------
// payload hashing / checkpoint state
// ---------------------------------------------------------------------------

static uint64_t fnv1a(uint64_t h, const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static uint64_t payload_hash(struct llama_train_grad * eng, int64_t n) {
    uint64_t h = 1469598103934665603ull;
    std::vector<uint8_t> buf;
    for (int64_t i = 0; i < n; ++i) {
        struct ggml_tensor * w = llama_train_grad_trainable(eng, i);
        buf.resize(ggml_nbytes(w));
        ggml_backend_tensor_get(w, buf.data(), 0, buf.size());
        h = fnv1a(h, buf.data(), buf.size());
    }
    return h;
}

// ---------------------------------------------------------------------------
// dataset: messages[] JSONL -> exact token ids (the same ids the teacher saw)
// ---------------------------------------------------------------------------

struct json_msg { std::string role, content; };

// minimal extractor for {"messages":[{"role":"..","content":".."},..]}
static bool parse_record(const std::string & line, std::vector<json_msg> & out) {
    out.clear();
    size_t p = 0;
    while (true) {
        const size_t r = line.find("\"role\"", p);
        if (r == std::string::npos) break;
        const size_t rc = line.find(':', r);
        const size_t rq0 = line.find('"', rc);
        const size_t rq1 = line.find('"', rq0 + 1);
        if (rc == std::string::npos || rq0 == std::string::npos || rq1 == std::string::npos) break;
        json_msg m; m.role = line.substr(rq0 + 1, rq1 - rq0 - 1);
        const size_t c = line.find("\"content\"", rq1);
        if (c == std::string::npos) break;
        const size_t cc = line.find(':', c);
        size_t q0 = cc + 1;
        while (q0 < line.size() && (line[q0] == ' ' || line[q0] == '\t')) ++q0;
        if (q0 >= line.size() || line[q0] != '"') break;
        ++q0;
        std::string s;
        for (size_t i = q0; i < line.size(); ++i) {
            if (line[i] == '\\' && i + 1 < line.size()) {
                const char e = line[i + 1];
                if (e == 'n') s += '\n';
                else if (e == 't') s += '\t';
                else if (e == 'r') s += '\r';
                else if (e == 'u') {
                    if (i + 5 < line.size()) {
                        const std::string hex = line.substr(i + 2, 4);
                        const unsigned cp = (unsigned) strtoul(hex.c_str(), nullptr, 16);
                        if (cp < 0x80) s += (char) cp;
                        else if (cp < 0x800) { s += (char) (0xC0 | (cp >> 6)); s += (char) (0x80 | (cp & 0x3F)); }
                        else { s += (char) (0xE0 | (cp >> 12)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
                        i += 4;
                    }
                } else s += e;
                ++i;
            } else if (line[i] == '"') {
                break;
            } else {
                s += line[i];
            }
        }
        m.content = s;
        out.push_back(m);
        p = rq1;
    }
    return !out.empty();
}

static std::string render_record(const std::vector<json_msg> & msgs) {
    std::string s;
    for (const auto & m : msgs) {
        if (m.content.empty()) continue;
        s += m.role;
        s += ": ";
        s += m.content;
        s += "\n\n";
    }
    return s;
}

struct batch_rec {
    std::vector<llama_token> ids;
};

static bool load_dataset(const std::string & path, const struct llama_vocab * vocab, int seq, int limit,
                         std::vector<batch_rec> & out, const std::string & emit_ids) {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) { fprintf(stderr, "cannot open dataset %s\n", path.c_str()); return false; }
    char * line = nullptr;
    size_t cap = 0;
    ssize_t n;
    FILE * idf = emit_ids.empty() ? nullptr : fopen(emit_ids.c_str(), "w");
    while ((n = getline(&line, &cap, f)) != -1) {
        std::vector<json_msg> msgs;
        if (!parse_record(std::string(line, (size_t) n), msgs)) continue;
        const std::string text = render_record(msgs);
        if (text.size() < 32) continue;
        std::vector<llama_token> ids(text.size() + 32);
        const int ntok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), ids.data(),
                                        (int32_t) ids.size(), true, true);
        if (ntok < 16) continue;
        ids.resize(ntok);
        if ((int) ids.size() > seq) ids.resize(seq);
        batch_rec r; r.ids = ids;
        out.push_back(std::move(r));
        if (idf) {
            for (size_t i = 0; i < ids.size(); ++i) fprintf(idf, "%d%s", ids[i], i + 1 == ids.size() ? "" : " ");
            fprintf(idf, "\n");
        }
        if (limit > 0 && (int) out.size() >= limit) break;
    }
    free(line);
    fclose(f);
    if (idf) fclose(idf);
    return !out.empty();
}

// ---------------------------------------------------------------------------
// loss: alpha * KL(teacher||student) + (1-alpha) * CE(hard next token)
// ---------------------------------------------------------------------------

struct loss_out {
    double ce = 0.0, kl = 0.0, total = 0.0;
    int64_t n_pos = 0;
};

static void compute_loss(const float * logits, int64_t n_vocab, const std::vector<llama_token> & ids,
                         const kd_rec * kd, float alpha, std::vector<float> & dlogits, loss_out & lo) {
    const int64_t T = (int64_t) ids.size();
    dlogits.assign((size_t) n_vocab * (size_t) T, 0.0f);
    lo = loss_out();
    std::vector<double> p((size_t) n_vocab);
    std::vector<double> q((size_t) n_vocab);
    for (int64_t t = 0; t + 1 < T; ++t) {
        const float * z = logits + (size_t) t * n_vocab;
        double mx = -INFINITY;
        for (int64_t i = 0; i < n_vocab; ++i) if (z[i] > mx) mx = z[i];
        double s = 0.0;
        for (int64_t i = 0; i < n_vocab; ++i) { p[i] = std::exp((double) z[i] - mx); s += p[i]; }
        const double lse = mx + std::log(s);
        for (int64_t i = 0; i < n_vocab; ++i) p[i] /= s;

        const int64_t y = ids[t + 1];
        lo.ce += lse - (double) z[y];

        // teacher distribution at this position
        std::fill(q.begin(), q.end(), 0.0);
        double qsum = 0.0;
        if (kd && t < (int64_t) kd->T) {
            const uint32_t K = kd->K;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t id = kd->ids[(size_t) t * K + k];
                if (id >= (uint32_t) n_vocab) continue;
                const double lp = ggml_fp16_to_fp32(*(const ggml_fp16_t *) &kd->lp[(size_t) t * K + k]);
                q[id] = std::exp(lp);
                qsum += q[id];
                lo.kl += q[id] * (lp - (std::log(p[id]) ));
            }
            const double tail = std::max(0.0, 1.0 - qsum);
            // the tail mass is spread evenly over the remainder, so sum(q) == 1 exactly and the KL
            // of the tail is counted instead of silently dropped
            int64_t n_rest = 0;
            double sum_log_p_rest = 0.0;
            for (int64_t i = 0; i < n_vocab; ++i) {
                if (q[i] == 0.0) { ++n_rest; sum_log_p_rest += std::log(std::max(p[i], 1e-30)); }
            }
            if (n_rest > 0 && tail > 0.0) {
                const double rest = tail / (double) n_rest;
                for (int64_t i = 0; i < n_vocab; ++i) if (q[i] == 0.0) q[i] = rest;
                lo.kl += tail * std::log(rest) - rest * sum_log_p_rest;
            }
        } else {
            lo.kl += 0.0;
        }

        float * d = dlogits.data() + (size_t) t * n_vocab;
        for (int64_t i = 0; i < n_vocab; ++i) {
            const double g_ce = p[i] - (i == y ? 1.0 : 0.0);
            const double g_kl = p[i] - q[i];
            d[i] += (float) ((1.0 - (double) alpha) * g_ce + (double) alpha * g_kl);
        }
        ++lo.n_pos;
    }
    if (lo.n_pos > 0) {
        const float inv = 1.0f / (float) lo.n_pos;
        for (auto & v : dlogits) v *= inv;
        lo.ce /= (double) lo.n_pos;
        lo.kl /= (double) lo.n_pos;
        lo.total = (1.0 - (double) alpha) * lo.ce + (double) alpha * lo.kl;
    }
}

// ---------------------------------------------------------------------------
// optimiser state
// ---------------------------------------------------------------------------

struct opt_state {
    std::vector<std::vector<float>> v;   // Adafactor second moment, one vector per trainable tensor
    int64_t step = 0;
    bool empty() const { return v.empty(); }
};

static bool save_state(const std::string & path, const opt_state & st, int64_t n,
                       struct llama_train_grad * eng) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint32_t magic = 0x31545344; // DST1
    fwrite(&magic, 4, 1, f);
    fwrite(&st.step, 8, 1, f);
    fwrite(&n, 8, 1, f);
    for (int64_t i = 0; i < n; ++i) {
        struct ggml_tensor * w = llama_train_grad_trainable(eng, i);
        const uint32_t nl = (uint32_t) strlen(w->name);
        const uint64_t ne = (uint64_t) ggml_nelements(w);
        fwrite(&nl, 4, 1, f);
        fwrite(w->name, 1, nl, f);
        fwrite(&ne, 8, 1, f);
        if (!st.empty() && i < (int64_t) st.v.size()) {
            fwrite(st.v[i].data(), sizeof(float), st.v[i].size(), f);
        } else {
            std::vector<float> zero(ne);
            fwrite(zero.data(), sizeof(float), zero.size(), f);
        }
    }
    fclose(f);
    return true;
}

static bool load_state(const std::string & path, opt_state & st, int64_t n,
                       struct llama_train_grad * eng) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open state %s\n", path.c_str()); return false; }
    uint32_t magic = 0; int64_t n_in = 0;
    if (fread(&magic, 4, 1, f) != 1 || magic != 0x31545344) { fclose(f); return false; }
    if (fread(&st.step, 8, 1, f) != 1 || fread(&n_in, 8, 1, f) != 1 || n_in != n) {
        fprintf(stderr, "state has %lld tensors, model has %lld\n", (long long) n_in, (long long) n);
        fclose(f);
        return false;
    }
    st.v.resize((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        uint32_t nl = 0; uint64_t ne = 0;
        if (fread(&nl, 4, 1, f) != 1) { fclose(f); return false; }
        std::vector<char> nm(nl + 1);
        if (fread(nm.data(), 1, nl, f) != nl) { fclose(f); return false; }
        nm[nl] = 0;
        if (fread(&ne, 8, 1, f) != 1) { fclose(f); return false; }
        struct ggml_tensor * w = llama_train_grad_trainable(eng, i);
        if (strcmp(nm.data(), w->name) != 0) {
            fprintf(stderr, "state tensor %lld is '%s', model has '%s'\n", (long long) i, nm.data(), w->name);
            fclose(f);
            return false;
        }
        st.v[i].resize((size_t) ne);
        if (fread(st.v[i].data(), sizeof(float), st.v[i].size(), f) != st.v[i].size()) {
            fclose(f);
            return false;
        }
    }
    fclose(f);
    return true;
}


// ---------------------------------------------------------------------------
// one optimiser step: host gradients -> Adafactor/SGD -> in-place payload update
// ---------------------------------------------------------------------------

struct step_stats {
    double rms = 0.0, clip_scale = 1.0, max_abs_update = 0.0;
    size_t updated = 0, n_elems = 0;
    int64_t nan = 0;
};

static bool apply_step(const args & a, opt_state & st, struct llama_train_grad * eng, int64_t n,
                       step_stats & s) {
    double g2 = 0.0;
    size_t ne_total = 0;
    for (int64_t i = 0; i < n; ++i) {
        struct ggml_tensor * w = llama_train_grad_trainable(eng, i);
        const float * g = llama_train_grad_grad(eng, w);
        const size_t ne = (size_t) ggml_nelements(w);
        for (size_t j = 0; j < ne; ++j) g2 += (double) g[j] * (double) g[j];
        ne_total += ne;
    }
    s.rms = std::sqrt(g2 / std::max<size_t>(1, ne_total));
    s.clip_scale = (a.clip > 0.0f) ? std::min(1.0, (double) a.clip / std::max(s.rms, 1e-12)) : 1.0;
    s.nan = llama_train_grad_n_nonfinite(eng);

    const bool adafactor = (a.optimizer == "adafactor");
    if (adafactor && st.v.size() != (size_t) n) {
        st.v.resize((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            st.v[i].assign((size_t) ggml_nelements(llama_train_grad_trainable(eng, i)), 0.0f);
        }
    }
    const double beta2 = adafactor ? 1.0 - std::pow((double) st.step + 1.0, -0.8) : 0.0;

    struct ggml_init_params uip = { 64ull * 1024 * 1024, nullptr, true };
    for (int64_t i = 0; i < n; ++i) {
        struct ggml_tensor * w = llama_train_grad_trainable(eng, i);
        const float * g = llama_train_grad_grad(eng, w);
        if (!g) continue;
        const size_t ne = (size_t) ggml_nelements(w);

        std::vector<float> u(ne);
        if (adafactor) {
            double u2 = 0.0;
            for (size_t j = 0; j < ne; ++j) {
                st.v[i][j] = (float) (beta2 * (double) st.v[i][j] +
                                      (1.0 - beta2) * (double) g[j] * (double) g[j]);
                u[j] = (float) ((double) g[j] / std::sqrt((double) st.v[i][j] + 1e-30));
                u2 += (double) u[j] * (double) u[j];
            }
            const double rms_u = std::sqrt(u2 / std::max<size_t>(1, ne));
            const double scale = std::max(1.0, rms_u / (double) a.rel_step);
            for (size_t j = 0; j < ne; ++j) {
                u[j] = (float) ((double) u[j] / scale * (double) a.lr);
            }
        } else {
            for (size_t j = 0; j < ne; ++j) {
                u[j] = (float) ((double) g[j] * (double) a.lr * s.clip_scale);
            }
        }

        struct ggml_context * uctx = ggml_init(uip);
        struct ggml_tensor * ut = ggml_new_tensor(uctx, GGML_TYPE_F32, GGML_MAX_DIMS, w->ne);
        struct ggml_tensor * rt = ggml_new_tensor(uctx, GGML_TYPE_Q8_0, GGML_MAX_DIMS, w->ne);
        ggml_set_name(ut, "nqp_update");
        ggml_set_name(rt, "nqp_residual");
        ggml_backend_buffer_t ub = ggml_backend_alloc_ctx_tensors_from_buft(uctx, ggml_backend_cpu_buffer_type());
        if (!ub) { ggml_free(uctx); return false; }
        ggml_backend_tensor_set(ut, u.data(), 0, ne * sizeof(float));
        std::vector<uint8_t> zero(ggml_nbytes(rt), 0);
        ggml_backend_tensor_set(rt, zero.data(), 0, zero.size());

        uint64_t rng = a.seed + (uint64_t) st.step * 1000003ull + (uint64_t) i;
        if (!llama_train_quant::apply_update_blockwise(w, ut, rt, GGML_TYPE_Q8_0, 256, true, &rng)) {
            fprintf(stderr, "update refused for '%s' (%s)\n", w->name, ggml_type_name(w->type));
            ggml_backend_buffer_free(ub);
            ggml_free(uctx);
            return false;
        }
        for (size_t j = 0; j < ne; ++j) {
            const double v = std::fabs((double) u[j]);
            if (v > s.max_abs_update) s.max_abs_update = v;
        }
        ++s.updated;
        s.n_elems += ne;
        ggml_backend_buffer_free(ub);
        ggml_free(uctx);
    }
    return true;
}

// ---------------------------------------------------------------------------
// finite-difference probe on the quantized payload
// ---------------------------------------------------------------------------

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
    const auto * tr = ggml_get_type_traits(w->type);
    const int64_t nblk = ggml_blck_size(w->type);
    const int64_t n_per_row = w->ne[0];
    if (!tr || !tr->to_float || nblk <= 0 || n_per_row % nblk != 0 ||
        elem < 0 || elem >= ggml_nelements(w)) {
        return false;
    }
    const int64_t row = elem / n_per_row, col = elem % n_per_row, blk = col / nblk;
    const size_t bsz = ggml_type_size(w->type);
    std::vector<char> bytes(bsz);
    std::vector<float> f((size_t) nblk);
    const size_t rowoff = ggml_row_size(w->type, n_per_row) * (size_t) row;
    ggml_backend_tensor_get(w, bytes.data(), rowoff + (size_t) blk * bsz, bsz);
    tr->to_float(bytes.data(), f.data(), nblk);
    *out = f[(size_t) (col % nblk)];
    return true;
}

static bool perturb_elem(struct ggml_tensor * w, int64_t elem, float delta, float * actual) {
    float before = 0.0f;
    if (!read_elem(w, elem, &before)) return false;
    if (w->type == GGML_TYPE_F32) {
        const float v = before + delta;
        ggml_backend_tensor_set(w, &v, elem * sizeof(float), sizeof(float));
    } else if (w->type == GGML_TYPE_BF16) {
        const ggml_bf16_t v = ggml_fp32_to_bf16(before + delta);
        ggml_backend_tensor_set(w, &v, elem * sizeof(ggml_bf16_t), sizeof(ggml_bf16_t));
    } else {
        const int64_t nblk = ggml_blck_size(w->type);
        const int64_t n_per_row = w->ne[0];
        const int64_t row = elem / n_per_row, col = elem % n_per_row, blk = col / nblk;
        const size_t bsz = ggml_type_size(w->type);
        std::vector<char> bytes(bsz), q(bsz);
        std::vector<float> f((size_t) nblk);
        const size_t rowoff = ggml_row_size(w->type, n_per_row) * (size_t) row;
        ggml_backend_tensor_get(w, bytes.data(), rowoff + (size_t) blk * bsz, bsz);
        ggml_get_type_traits(w->type)->to_float(bytes.data(), f.data(), nblk);
        f[(size_t) (col % nblk)] += delta;
        ggml_quantize_chunk(w->type, f.data(), q.data(), 0, 1, nblk, nullptr);
        ggml_backend_tensor_set(w, q.data(), rowoff + (size_t) blk * bsz, bsz);
    }
    float after = 0.0f;
    if (!read_elem(w, elem, &after)) return false;
    *actual = after - before;
    return true;
}

// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    args a;
    if (!parse_args(argc, argv, a)) return 2;
    // llama_context rounds n_ctx up to a multiple of 256, and opt_prepare_training requires
    // n_ubatch == n_ctx: pad here so the two agree
    a.seq = (a.seq + 255) / 256 * 256;

    llama_backend_init();

    const std::string model_path = a.resume.empty() ? a.model : a.resume;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = a.ngl;
    mp.load_mode    = llama_load_mode_from_str(a.load.c_str());
    if (mp.load_mode == LLAMA_LOAD_MODE_MMAP || mp.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK ||
        mp.load_mode == LLAMA_LOAD_MODE_AUTO) {
        fprintf(stderr, "--load %s maps the weights read-only and training writes the quantized "
                        "payload in place: pass --load none\n", a.load.c_str());
        return 2;
    }
    struct llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 2; }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = a.seq; cp.n_batch = a.seq; cp.n_ubatch = a.seq;
    cp.n_threads = 8; cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 2; }
    if (!ctx->opt_prepare_training()) { fprintf(stderr, "training mode refused\n"); return 2; }

    llama_batch batch = llama_batch_init(a.seq, 0, 1);
    auto set_batch = [&](const std::vector<llama_token> & ids) {
        const int n = std::min((int) ids.size(), a.seq);
        for (int i = 0; i < n; ++i) {
            batch.token[i] = ids[i]; batch.pos[i] = i; batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0; batch.logits[i] = 1;
        }
        batch.n_tokens = n;
    };

    std::vector<llama_token> seed_ids;
    {
        const std::string txt = "training graph audit";
        std::vector<llama_token> ids(txt.size() + 16);
        const int n = llama_tokenize(vocab, txt.c_str(), (int32_t) txt.size(), ids.data(),
                                     (int32_t) ids.size(), true, false);
        ids.resize(std::max(1, n));
        while ((int) ids.size() < a.seq) ids.push_back(ids.back());
        ids.resize(a.seq);
        seed_ids = ids;
    }

    llama_train_grad_params gp = { (uint32_t) a.seq, /*cpu_only=*/a.ngl == 0, a.verbose, 8,
                                   /*whole_backward=*/!a.segment };
    struct llama_train_grad * eng = llama_train_grad_init(ctx, &gp);
    if (!eng) { fprintf(stderr, "gradient engine init failed\n"); return 2; }
    const int64_t n_trainable = llama_train_grad_n_trainable(eng);
    printf("trainable tensors: %lld (expected %d)\n", (long long) n_trainable, a.assert_trainable);
    if (a.assert_trainable > 0 && n_trainable != a.assert_trainable) {
        fprintf(stderr, "ASSERT-TRAINABLE FAILED\n");
        return 1;
    }

    auto forward_only = [&](const std::vector<llama_token> & ids, const kd_rec * kd, loss_out & lo) -> bool {
        set_batch(ids);
        if (!llama_train_grad_forward(eng, &batch)) return false;
        size_t nl = 0;
        const float * lg = llama_train_grad_logits(eng, &nl);
        if (!lg) return false;
        const int64_t n_vocab = (int64_t) (nl / (size_t) std::max<size_t>(1, ids.size()));
        std::vector<float> dlogits;
        compute_loss(lg, n_vocab, ids, kd, a.alpha, dlogits, lo);
        return true;
    };

    auto forward_backward = [&](const std::vector<llama_token> & ids, const kd_rec * kd, loss_out & lo) -> bool {
        set_batch(ids);
        if (!llama_train_grad_forward(eng, &batch)) return false;
        size_t nl = 0;
        const float * lg = llama_train_grad_logits(eng, &nl);
        if (!lg) return false;
        const int64_t n_vocab = (int64_t) (nl / (size_t) std::max<size_t>(1, ids.size()));
        std::vector<float> dlogits;
        compute_loss(lg, n_vocab, ids, kd, a.alpha, dlogits, lo);
        return a.segment
                   ? llama_train_grad_backward_segmented(eng, dlogits.data(), dlogits.size())
                   : llama_train_grad_backward(eng, dlogits.data(), dlogits.size());
    };

    if (a.dump_graph) {
        loss_out lo;
        if (!forward_only(seed_ids, nullptr, lo)) return 2;
        const int n = ctx->opt_dump_graph("/home/twinfinz/.hermes/workspace/dory-qat/graph.txt");
        printf("dumped %d nodes\n", n);
        return 0;
    }

    if (a.audit) {
        loss_out lo;
        if (!forward_only(seed_ids, nullptr, lo)) { fprintf(stderr, "forward failed\n"); return 2; }
        int n_nodes = 0, n_cpu = 0;
        const int rc = ctx->opt_audit_ops(&n_nodes, &n_cpu);
        printf("audit-ops: nodes=%d cpu_assigned=%d\n", n_nodes, n_cpu);
        printf("M4c audit gate: %s\n", (rc == 0 && n_cpu == 0) ? "PASS" : "FAIL");
        return n_cpu == 0 ? 0 : 1;
    }

    std::vector<batch_rec> data;
    if (!a.dataset.empty()) {
        const std::string emit = a.dataset + ".ids";
        if (!load_dataset(a.dataset, vocab, a.seq, a.limit, data, emit)) {
            fprintf(stderr, "dataset load failed\n");
            return 2;
        }
        printf("dataset: %zu sequences (ids written to %s)\n", data.size(), emit.c_str());
    } else if (!a.corpus.empty()) {
        FILE * f = fopen(a.corpus.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", a.corpus.c_str()); return 2; }
        std::string txt;
        char buf[8192];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) txt.append(buf, n);
        fclose(f);
        std::vector<llama_token> ids(txt.size() + 32);
        const int ntok = llama_tokenize(vocab, txt.c_str(), (int32_t) txt.size(), ids.data(),
                                        (int32_t) ids.size(), true, true);
        if (ntok < a.seq) { fprintf(stderr, "text too short (%d < %d)\n", ntok, a.seq); return 2; }
        ids.resize(a.seq);
        batch_rec r; r.ids = ids;
        data.push_back(std::move(r));
    } else {
        batch_rec r; r.ids = seed_ids;
        data.push_back(std::move(r));
    }

    std::map<uint64_t, kd_rec> teacher;
    if (!a.teacher.empty() && !load_teacher(a.teacher, teacher, a.k)) {
        fprintf(stderr, "teacher cache load failed\n");
        return 2;
    }

    std::vector<int> order(data.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
    {
        uint64_t s = a.seed;
        for (size_t i = order.size(); i > 1; --i) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            const size_t j = (size_t) (s >> 33) % i;
            std::swap(order[i - 1], order[j]);
        }
    }

    opt_state st;
    if (!a.resume_state.empty() && !load_state(a.resume_state, st, n_trainable, eng)) {
        fprintf(stderr, "resume state failed\n");
        return 2;
    }
    const int64_t step0 = st.step;

    if (a.probe && a.max_steps == 0 && !a.fd_check) {
        const int idx = order[0];
        const kd_rec * kd = nullptr;
        auto it = teacher.find((uint64_t) idx);
        if (it != teacher.end()) kd = &it->second;
        llama_train_grad_zero_grads(eng);
        loss_out lo;
        if (!forward_backward(data[idx].ids, kd, lo)) return 2;
        printf("probe: ce=%.6f kl=%.6f total=%.6f nan=%lld max_abs=%.3e\n", lo.ce, lo.kl, lo.total,
               (long long) llama_train_grad_n_nonfinite(eng), llama_train_grad_max_abs(eng));
        return 0;
    }

    if (a.diff_mode) {
        const int idx = order[0];
        const std::vector<llama_token> & ids = data[idx].ids;
        set_batch(ids);
        if (!llama_train_grad_forward(eng, &batch)) return 2;
        size_t nl = 0;
        const float * lg = llama_train_grad_logits(eng, &nl);
        if (!lg) return 2;
        const int64_t n_vocab = (int64_t) (nl / (size_t) ids.size());
        std::vector<float> dlogits;
        loss_out lo;
        compute_loss(lg, n_vocab, ids, nullptr, a.alpha, dlogits, lo);
        {
            // which layout do the logits actually have? a negative cross entropy means the
            // position stride is wrong
            struct ggml_tensor * lt = nullptr;
            (void) lt;
            double ceA = 0.0, ceB = 0.0;
            const int64_t T = (int64_t) ids.size();
            for (int64_t t = 0; t + 1 < T; ++t) {
                double mxA = -INFINITY, mxB = -INFINITY;
                for (int64_t i = 0; i < n_vocab; ++i) {
                    const double a = lg[t * n_vocab + i];
                    const double b = lg[i * T + t];
                    if (a > mxA) mxA = a;
                    if (b > mxB) mxB = b;
                }
                double sA = 0.0, sB = 0.0;
                for (int64_t i = 0; i < n_vocab; ++i) {
                    sA += std::exp((double) lg[t * n_vocab + i] - mxA);
                    sB += std::exp((double) lg[i * T + t] - mxB);
                }
                const double lseA = mxA + std::log(sA), lseB = mxB + std::log(sB);
                ceA += -(lseA - (double) lg[t * n_vocab + ids[t + 1]]);
                ceB += -(lseB - (double) lg[(int64_t) ids[t + 1] * T + t]);
            }
            printf("layout check: ce[V-fastest]=%.4f ce[T-fastest]=%.4f\n",
                   ceA / (double) (T - 1), ceB / (double) (T - 1));
        }
        printf("reference: %zu logits, ce=%.6f\n", nl, lo.ce);

        llama_train_grad_zero_grads(eng);
        if (!llama_train_grad_backward(eng, dlogits.data(), dlogits.size())) return 2;
        std::vector<float> whole(llama_train_grad_n_elems(eng));
        for (int64_t t = 0; t < llama_train_grad_n_trainable(eng); ++t) {
            struct ggml_tensor * w = llama_train_grad_trainable(eng, t);
            const float * gp = llama_train_grad_grad(eng, w);
            const size_t off = (size_t) llama_train_grad_offset(eng, w);
            const size_t ne = (size_t) ggml_nelements(w);
            memcpy(whole.data() + off, gp, ne * sizeof(float));
        }
        printf("whole: max_abs=%.3e nonfinite=%lld\n", llama_train_grad_max_abs(eng),
               (long long) llama_train_grad_n_nonfinite(eng));

        llama_train_grad_zero_grads(eng);
        if (!llama_train_grad_backward_segmented(eng, dlogits.data(), dlogits.size())) return 2;
        printf("segment: max_abs=%.3e nonfinite=%lld\n", llama_train_grad_max_abs(eng),
               (long long) llama_train_grad_n_nonfinite(eng));

        int n_bad = 0;
        double worst_rel = 0.0;
        std::string worst_name;
        for (int64_t t = 0; t < llama_train_grad_n_trainable(eng); ++t) {
            struct ggml_tensor * w = llama_train_grad_trainable(eng, t);
            const float * gs = llama_train_grad_grad(eng, w);
            const size_t off = (size_t) llama_train_grad_offset(eng, w);
            const size_t ne = (size_t) ggml_nelements(w);
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < ne; ++i) {
                const double a1 = whole[off + i], b1 = gs[i];
                num += (a1 - b1) * (a1 - b1);
                den += a1 * a1;
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            if (rel > 1e-3) {
                if (n_bad < 12) {
                    printf("  differs: %-38s rel=%.3e\n", w->name, rel);
                }
                ++n_bad;
            }
            if (rel > worst_rel) { worst_rel = rel; worst_name = w->name; }
        }
        printf("diff: %d/%lld tensors differ by >1e-3 rel; worst '%s' rel=%.3e\n", n_bad,
               (long long) llama_train_grad_n_trainable(eng), worst_name.c_str(), worst_rel);
        return n_bad == 0 ? 0 : 1;
    }

    if (a.fd_curve) {
        // No backward: walk the payload element through a range of values and print the loss at
        // each. A finite difference is only meaningful if the loss is a smooth function of the
        // payload element, so this establishes the ground truth the analytic gradient is checked
        // against, independently of any VJP.
        struct ggml_tensor * w = nullptr;
        for (int64_t i = 0; i < n_trainable; ++i) {
            struct ggml_tensor * t = llama_train_grad_trainable(eng, i);
            if (a.fd_tensor == t->name) { w = t; break; }
        }
        if (!w) { printf("fd-curve '%s': not trainable\n", a.fd_tensor.c_str()); return 1; }
        float v0 = 0.0f;
        if (!read_elem(w, a.fd_elem, &v0)) { printf("fd-curve: read failed\n"); return 1; }
        const float eps0 = std::max(std::fabs(v0) * 2e-2f, 2e-3f);
        printf("fd-curve '%s' elem=%d %s v0=%.9e eps0=%.6e\n", w->name, a.fd_elem,
               ggml_type_name(w->type), (double) v0, (double) eps0);
        int mult[9] = { -16, -8, -4, -1, 0, 1, 4, 8, 16 };
        if (a.fd_rep) { for (int i = 0; i < 9; ++i) mult[i] = 0; }
        double vv[9] = {0}, ll[9] = {0};
        for (int i = 0; i < 9; ++i) {
            float cur = 0.0f;
            if (!read_elem(w, a.fd_elem, &cur)) return 1;
            float got = 0.0f;
            if (!perturb_elem(w, a.fd_elem, (v0 + (float) mult[i] * eps0) - cur, &got)) return 1;
            float now = 0.0f;
            if (!read_elem(w, a.fd_elem, &now)) return 1;
            loss_out lo;
            if (!forward_only(data[0].ids, nullptr, lo)) return 2;
            vv[i] = (double) now;
            ll[i] = lo.ce;
            printf("  m=%+3d v=%.9e ce=%.10f\n", mult[i], vv[i], ll[i]);
        }
        float cur = 0.0f;
        if (read_elem(w, a.fd_elem, &cur)) {
            float got = 0.0f;
            perturb_elem(w, a.fd_elem, v0 - cur, &got);
        }
        for (int i = 0; i + 1 < 9; ++i) {
            const double d = vv[i + 1] - vv[i];
            if (d != 0.0) {
                printf("  slope[%+3d..%+3d] = %.6e\n", mult[i], mult[i + 1], (ll[i + 1] - ll[i]) / d);
            }
        }
        const double dc = vv[8] - vv[0];
        printf("fd-curve central(-16..+16) = %.6e\n", dc != 0.0 ? (ll[8] - ll[0]) / dc : 0.0);
        return 0;
    }

    if (a.fd_dir) {
        // Directional finite difference over a whole trainable tensor.
        // A single-element difference is unusable on the learned scales: the loss is a
        // deterministic but strongly oscillating function of one scale element (measured: nine
        // identical forwards agree to 1e-10, while +/-1 BF16 ulp steps move the loss by ~1e-3 in
        // either direction). A random-sign direction makes the gradient term add coherently and
        // the oscillation incoherently, so the check resolves the gradient instead of the noise.
        // Predicted dL = sum_i g_i * (v+_i - v-_i)/2 ; measured dL = (L+ - L-)/2.
        struct ggml_tensor * w = nullptr;
        for (int64_t i = 0; i < n_trainable; ++i) {
            struct ggml_tensor * t = llama_train_grad_trainable(eng, i);
            if (a.fd_tensor == t->name) { w = t; break; }
        }
        if (!w) { printf("fd-dir '%s': not trainable\n", a.fd_tensor.c_str()); return 1; }
        const size_t ne = (size_t) ggml_nelements(w);

        llama_train_grad_zero_grads(eng);
        set_batch(data[0].ids);
        if (!llama_train_grad_forward(eng, &batch)) return 2;
        size_t nl = 0;
        const float * lg = llama_train_grad_logits(eng, &nl);
        if (!lg) return 2;
        const int64_t nv = (int64_t) (nl / (size_t) std::max<size_t>(1, data[0].ids.size()));
        std::vector<float> dl;
        loss_out lo;
        compute_loss(lg, nv, data[0].ids, nullptr, 0.0f, dl, lo);
        const bool bw = a.segment
            ? llama_train_grad_backward_segmented(eng, dl.data(), dl.size())
            : llama_train_grad_backward(eng, dl.data(), dl.size());
        if (!bw) return 2;
        const float * g = llama_train_grad_grad(eng, w);

        std::vector<float> v0(ne);
        for (size_t i = 0; i < ne; ++i) {
            if (!read_elem(w, (int64_t) i, &v0[i])) { printf("fd-dir: read failed\n"); return 1; }
        }
        // deterministic Rademacher direction
        std::vector<float> u(ne);
        {
            uint64_t st = 0x9e3779b97f4a7c15ull ^ a.seed;
            for (size_t i = 0; i < ne; ++i) {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                u[i] = (st & 1) ? 1.0f : -1.0f;
            }
        }
        const float hrel = a.rel_step;
        std::vector<double> dv(ne, 0.0);
        loss_out lp, lm;
        for (int sgn = 0; sgn < 2; ++sgn) {
            const float s = sgn == 0 ? 1.0f : -1.0f;
            for (size_t i = 0; i < ne; ++i) {
                float cur = 0.0f;
                if (!read_elem(w, (int64_t) i, &cur)) return 1;
                const float target = v0[i] * (1.0f + s * hrel * u[i]);
                float got = 0.0f;
                if (!perturb_elem(w, (int64_t) i, target - cur, &got)) return 1;
                float now = 0.0f;
                if (!read_elem(w, (int64_t) i, &now)) return 1;
                dv[i] += s * ((double) now - (double) v0[i]) * 0.5;
            }
            if (sgn == 0) { if (!forward_only(data[0].ids, nullptr, lp)) return 2; }
            else          { if (!forward_only(data[0].ids, nullptr, lm)) return 2; }
        }
        for (size_t i = 0; i < ne; ++i) {
            float cur = 0.0f;
            if (!read_elem(w, (int64_t) i, &cur)) return 1;
            float got = 0.0f;
            perturb_elem(w, (int64_t) i, v0[i] - cur, &got);
        }

        double pred = 0.0, gn = 0.0, an = 0.0;
        for (size_t i = 0; i < ne; ++i) {
            pred += (double) g[i] * dv[i];
            gn   += (double) g[i] * (double) g[i];
            an   += dv[i] * dv[i];
        }
        const double meas = ((double) lp.ce - (double) lm.ce) * 0.5;
        const double rel  = std::fabs(meas - pred) / std::max(std::fabs(pred), 1e-12);
        const bool ok = std::isfinite(meas) && std::isfinite(pred) && rel <= 1e-2;
        printf("fd-dir '%s' %s ne=%zu hrel=%.3e |g|=%.6e |dv|=%.6e\n", w->name,
               ggml_type_name(w->type), ne, (double) hrel, std::sqrt(gn), std::sqrt(an));
        printf("fd-dir L+=%.10f L-=%.10f measured_dL=%.6e predicted_dL=%.6e rel=%.3e -> %s\n",
               lp.ce, lm.ce, meas, pred, rel, ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    if (a.fd_ulp) {
        // Walk one BF16 payload element by exact multiples of its ulp. The question this answers
        // is whether the loss is smooth at the resolution the optimizer can actually address:
        // if +1 ulp and -1 ulp move the loss by the same amount, the element is differentiable
        // there and a secant is meaningful; if they move it by opposite amounts, the loss is
        // jagged at that resolution and no single-element finite difference can resolve it.
        struct ggml_tensor * w = nullptr;
        for (int64_t i = 0; i < n_trainable; ++i) {
            struct ggml_tensor * t = llama_train_grad_trainable(eng, i);
            if (a.fd_tensor == t->name) { w = t; break; }
        }
        if (!w) { printf("fd-ulp '%s': not trainable\n", a.fd_tensor.c_str()); return 1; }
        if (w->type != GGML_TYPE_BF16) { printf("fd-ulp: %s is not bf16\n", ggml_type_name(w->type)); return 1; }
        uint16_t raw = 0;
        ggml_backend_tensor_get(w, &raw, (size_t) a.fd_elem * sizeof(uint16_t), sizeof(uint16_t));
        const int ks[7] = { -4, -2, -1, 0, 1, 2, 4 };
        double vv[7] = {0}, ll[7] = {0};
        printf("fd-ulp '%s' elem=%d raw=%u\n", w->name, a.fd_elem, (unsigned) raw);
        for (int i = 0; i < 7; ++i) {
            const uint16_t r = (uint16_t) ((int) raw + ks[i]);
            ggml_backend_tensor_set(w, &r, (size_t) a.fd_elem * sizeof(uint16_t), sizeof(uint16_t));
            ggml_bf16_t b; b.bits = r;
            loss_out lo;
            if (!forward_only(data[0].ids, nullptr, lo)) return 2;
            vv[i] = (double) ggml_bf16_to_fp32(b);
            ll[i] = lo.ce;
            printf("  k=%+2d v=%.9e ce=%.10f\n", ks[i], vv[i], ll[i]);
        }
        ggml_backend_tensor_set(w, &raw, (size_t) a.fd_elem * sizeof(uint16_t), sizeof(uint16_t));
        for (int i = 0; i + 1 < 7; ++i) {
            const double d = vv[i + 1] - vv[i];
            printf("  secant[%+2d..%+2d] = %.6e\n", ks[i], ks[i + 1], d != 0.0 ? (ll[i + 1] - ll[i]) / d : 0.0);
        }
        printf("fd-ulp central(-4..+4) = %.6e\n", vv[6] != vv[0] ? (ll[6] - ll[0]) / (vv[6] - vv[0]) : 0.0);
        return 0;
    }

    if (a.fd_check) {
        // Gate M4a: the analytic VJP of one learned-scale element and one weight-matrix element,
        // checked against central differences taken on the real graph. Two properties of the probe
        // matter, and both were wrong in the first attempt:
        //   * the loss whose finite difference is taken must be the loss whose gradient was seeded,
        //     so the KD term is excluded (alpha = 0). With a teacher mix the seeded dL/dlogits is not
        //     dCE/dlogits and the comparison measures nothing;
        //   * the step must be representable in the payload. A BF16 value near 1 has an ulp of
        //     7.8e-3, so a 2e-3 step rounds away and the difference is identically zero. The step is
        //     therefore raised until the payload actually moves by at least half of it.
        const float fd_alpha = 0.0f;
        const std::string names[2] = { std::string("blk.16.residual_alpha.weight"), a.fd_tensor };
        const int   elems[2] = { 3, a.fd_elem };
        int n_pass = 0;
        for (int k = 0; k < 2; ++k) {
            struct ggml_tensor * w = nullptr;
            for (int64_t i = 0; i < n_trainable; ++i) {
                struct ggml_tensor * t = llama_train_grad_trainable(eng, i);
                if (names[k] == t->name) { w = t; break; }
            }
            if (!w) { printf("fd[%d] '%s': not trainable\n", k, names[k].c_str()); continue; }

            // gradient of the same loss the finite difference uses
            llama_train_grad_zero_grads(eng);
            set_batch(data[0].ids);
            if (!llama_train_grad_forward(eng, &batch)) return 2;
            size_t nl = 0;
            const float * lg = llama_train_grad_logits(eng, &nl);
            if (!lg) return 2;
            const int64_t n_vocab_fd =
                (int64_t) (nl / (size_t) std::max<size_t>(1, data[0].ids.size()));
            std::vector<float> dl_fd;
            loss_out lo_fd;
            compute_loss(lg, n_vocab_fd, data[0].ids, nullptr, fd_alpha, dl_fd, lo_fd);
            const bool bw = a.segment
                ? llama_train_grad_backward_segmented(eng, dl_fd.data(), dl_fd.size())
                : llama_train_grad_backward(eng, dl_fd.data(), dl_fd.size());
            if (!bw) return 2;
            const float g_elem = llama_train_grad_grad(eng, w)[elems[k]];

            float v0 = 0.0f;
            if (!read_elem(w, elems[k], &v0)) { printf("fd[%d]: read failed\n", k); continue; }

            auto move_to = [&](float target, float * delta) -> bool {
                float cur = 0.0f;
                if (!read_elem(w, elems[k], &cur)) return false;
                float got = 0.0f;
                if (!perturb_elem(w, elems[k], target - cur, &got)) return false;
                *delta = (cur + got) - v0;
                return true;
            };

            float eps = std::max(std::fabs(v0) * 2e-2f, 2e-3f);
            float dplus = 0.0f, dminus = 0.0f, restore = 0.0f;
            bool representable = false;
            for (int tries = 0; tries < 8 && !representable; ++tries) {
                if (!move_to(v0 + eps, &dplus)) break;
                if (!move_to(v0 - eps, &dminus)) break;
                if (!move_to(v0, &restore)) break;
                representable = std::fabs(dplus - dminus) >= 0.5f * eps;
                if (!representable) eps *= 2.0f;
            }
            if (!representable) {
                printf("fd[%d] '%s': step not representable in %s (eps=%.3e) -> FAIL\n", k,
                       names[k].c_str(), ggml_type_name(w->type), (double) eps);
                continue;
            }

            loss_out l1, l2;
            if (!move_to(v0 + eps, &dplus)) { printf("fd[%d]: perturb+ failed\n", k); continue; }
            if (!forward_only(data[0].ids, nullptr, l1)) return 2;
            if (!move_to(v0 - eps, &dminus)) { printf("fd[%d]: perturb- failed\n", k); continue; }
            if (!forward_only(data[0].ids, nullptr, l2)) return 2;
            if (!move_to(v0, &restore)) { printf("fd[%d]: restore failed\n", k); continue; }

            const double d = (double) dplus - (double) dminus;
            const double g_fd = d != 0.0 ? ((double) l1.ce - (double) l2.ce) / d : 0.0;
            const double rel = std::fabs(g_fd - (double) g_elem) / std::max(std::fabs((double) g_elem), 1e-6);
            const bool ok = std::isfinite(g_fd) && std::isfinite((double) g_elem) && rel <= 1e-2;
            n_pass += ok ? 1 : 0;
            printf("fd[%d] '%s' %s ne=%lldx%lld eps=%.6e d+=%.6e d-=%.6e L+=%.8f L-=%.8f g=%.6e g_fd=%.6e "
                   "rel=%.3e -> %s\n", k, names[k].c_str(), ggml_type_name(w->type),
                   (long long) w->ne[0], (long long) w->ne[1], (double) eps, (double) dplus,
                   (double) dminus, l1.ce, l2.ce, (double) g_elem, g_fd, rel, ok ? "PASS" : "FAIL");
        }
        printf("M4a gate: %d/2 pass\n", n_pass);
        return n_pass == 2 ? 0 : 1;
    }

    // ---- training loop ----
    const int64_t n_steps = a.max_steps;
    const int64_t n_val = std::max<int64_t>(1, (int64_t) data.size() / 20);
    const int64_t n_train = (int64_t) data.size() - n_val;
    printf("train=%lld val=%lld grad_accum=%d optimizer=%s lr=%.3e alpha=%.2f\n",
           (long long) n_train, (long long) n_val, a.grad_accum, a.optimizer.c_str(), (double) a.lr,
           (double) a.alpha);

    double last_total = 0.0;
    for (int64_t step = step0; step < step0 + n_steps; ++step) {
        llama_train_grad_zero_grads(eng);
        loss_out acc;
        for (int ga = 0; ga < a.grad_accum; ++ga) {
            const int64_t at = (step * a.grad_accum + ga) % std::max<int64_t>(1, n_train);
            const int idx = order[(size_t) at];
            const kd_rec * kd = nullptr;
            auto it = teacher.find((uint64_t) idx);
            if (it != teacher.end()) kd = &it->second;
            loss_out lo;
            if (!forward_backward(data[idx].ids, kd, lo)) {
                fprintf(stderr, "step %lld: backward failed\n", (long long) step);
                return 2;
            }
            acc.ce += lo.ce; acc.kl += lo.kl; acc.total += lo.total; acc.n_pos += 1;
        }
        if (acc.n_pos > 0) {
            acc.ce /= acc.n_pos; acc.kl /= acc.n_pos; acc.total /= acc.n_pos;
        }
        last_total = acc.total;

        // gradient accumulation divides by the number of micro-batches
        if (a.grad_accum > 1) {
            for (int64_t i = 0; i < n_trainable; ++i) {
                struct ggml_tensor * w = llama_train_grad_trainable(eng, i);
                float * g = llama_train_grad_grad(eng, w);
                const size_t ne = (size_t) ggml_nelements(w);
                const float s = 1.0f / (float) a.grad_accum;
                for (size_t j = 0; j < ne; ++j) g[j] *= s;
            }
        }

        st.step = step;
        step_stats s;
        if (!apply_step(a, st, eng, n_trainable, s)) {
            fprintf(stderr, "step %lld: update failed\n", (long long) step);
            return 2;
        }
        st.step = step + 1;

        const uint64_t h = payload_hash(eng, n_trainable);
        printf("step %lld: ce=%.6f kl=%.6f total=%.6f rms=%.3e max_abs_update=%.3e nan=%lld "
               "updated=%zu/%lld hash=%016llx\n", (long long) step, acc.ce, acc.kl, acc.total, s.rms,
               s.max_abs_update, (long long) s.nan, s.updated, (long long) n_trainable,
               (unsigned long long) h);

        if (a.save_every > 0 && (step + 1) % a.save_every == 0) {
            if (!a.save.empty()) {
                llama_model_save_to_file(model, a.save.c_str());
                printf("saved model %s\n", a.save.c_str());
            }
            if (!a.state.empty()) {
                if (!save_state(a.state, st, n_trainable, eng)) fprintf(stderr, "state save failed\n");
                else printf("saved state %s (step %lld)\n", a.state.c_str(), (long long) st.step);
            }
        }
    }

    // ---- validation: mean CE and mean KD-KL on the held-out tail ----
    {
        double vce = 0.0, vkl = 0.0;
        int64_t nv = 0;
        for (int64_t i = n_train; i < (int64_t) data.size(); ++i) {
            const int idx = order[(size_t) i];
            const kd_rec * kd = nullptr;
            auto it = teacher.find((uint64_t) idx);
            if (it != teacher.end()) kd = &it->second;
            loss_out lo;
            if (!forward_only(data[idx].ids, kd, lo)) return 2;
            vce += lo.ce; vkl += lo.kl; ++nv;
        }
        if (nv) printf("val: ce=%.6f kl=%.6f n=%lld\n", vce / nv, vkl / nv, (long long) nv);
    }

    if (!a.out.empty()) {
        llama_model_save_to_file(model, a.out.c_str());
        printf("saved: %s\n", a.out.c_str());
    }
    if (!a.state.empty()) {
        save_state(a.state, st, n_trainable, eng);
        printf("saved state %s (step %lld)\n", a.state.c_str(), (long long) st.step);
    }
    printf("final: hash=%016llx loss=%.6f\n", (unsigned long long) payload_hash(eng, n_trainable),
           last_total);

    llama_batch_free(batch);
    llama_train_grad_free(eng);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
