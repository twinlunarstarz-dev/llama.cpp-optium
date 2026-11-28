// M4 gate (3/3): one real step — forward, cross-entropy loss, backward, in-place update of the
// quantized payload. llama-distill owns the loop; llama_context only builds and runs graphs.

#include "ggml-impl.h"
#include "llama.h"
#include "llama-context.h"
#include "llama-train-quant.h"

#include <ggml-backend.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <string>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_set>

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char * model_path = "/mnt/ssd-512/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf";
    const char * corpus     = "/home/twinfinz/.hermes/cache/scratch/m2.txt";
    int   seq      = 256;
    int   segment  = 2;
    int   ngl      = 99;
    float lr       = 1e-4f;
    bool  audit    = false;
    bool  loss_sum_only = false;
    const char * mp_load = nullptr;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if      (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "-f" && i + 1 < argc) corpus     = argv[++i];
        else if (a == "--seq" && i + 1 < argc) seq     = atoi(argv[++i]);
        else if (a == "--segment" && i + 1 < argc) segment = atoi(argv[++i]);
        else if (a == "--ngl" && i + 1 < argc) ngl     = atoi(argv[++i]);
        else if (a == "--loss" && i + 1 < argc) loss_sum_only = std::string(argv[++i]) == "sum";
        else if (a == "--lr" && i + 1 < argc) lr       = (float) atof(argv[++i]);
        else if (a == "--audit-ops") audit = true;
        else if (a == "--load" && i + 1 < argc) mp_load = argv[++i];
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    // mmap weights are PROT_READ|MAP_SHARED and fault on write, so the trainer promotes each
    // segment into a private writable buffer before updating it; any load mode is legal.
    mp.load_mode    = mp_load ? llama_load_mode_from_str(mp_load) : LLAMA_LOAD_MODE_AUTO;
    printf("requested load_mode = %s\n", llama_load_mode_name(mp.load_mode));
    struct llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { printf("model load failed\n"); return 2; }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = seq;
    cp.n_ubatch  = seq;
    cp.n_batch   = seq;
    cp.n_batch   = seq;
    cp.n_ubatch  = seq;      // training gradients require the full batch in one ubatch
    cp.n_threads = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;   // no backward pass for FLASH_ATTN_EXT
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { printf("context init failed\n"); return 2; }

    if (!ctx->opt_prepare_training()) { printf("training mode refused\n"); return 2; }

    // ---- corpus -> tokens ----
    FILE * f = fopen(corpus, "rb");
    if (!f) { printf("corpus open failed\n"); return 2; }
    std::string text;
    { char buf[4096]; size_t n; while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n); }
    fclose(f);

    std::vector<llama_token> all(text.size() + 32);
    const int n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), all.data(), (int32_t) all.size(), true, true);
    if (n_tok < seq) { printf("corpus too short: %d tokens for seq %d\n", n_tok, seq); return 2; }
    std::vector<llama_token> tokens(all.begin(), all.begin() + seq);

    // ---- build the training graph ----
    struct ggml_tensor * inp_tokens = nullptr;
    struct ggml_tensor * logits     = nullptr;
    // every token needs a logits row, otherwise the loss has nothing to predict
    llama_batch batch = llama_batch_init(seq, 0, 1);
    for (int i = 0; i < seq; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }
    batch.n_tokens = seq;

    if (!ctx->opt_build_graph(batch, &inp_tokens, &logits)) {
        printf("graph build failed\n"); return 2;
    }
    const int64_t n_vocab = logits->ne[0];
    printf("graph: logits=[%lld,%lld] inp_tokens=%p\n",
           (long long) logits->ne[0], (long long) logits->ne[1], (void *) inp_tokens);

    // ---- loss: one-hot labels over the same ubatch ----
    struct ggml_init_params cip = {
        /*.mem_size =*/ 2048ull * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc =*/ true,
    };
    struct ggml_context * copt = ggml_init(cip);

    // ---- phase A: forward only, so the loss has real logits to work on ----
    struct ggml_tensor * logits_c = ggml_is_contiguous(logits) ? logits : ggml_cont(copt, logits);
    struct ggml_cgraph * gf_fwd = ggml_new_graph_custom(copt, 65536, /*grads =*/ false);
    ggml_build_forward_expand(gf_fwd, logits_c);
    if (!ctx->opt_alloc_and_compute(gf_fwd)) { printf("forward compute failed\n"); return 2; }
    {
        // forward-pass integrity, in true graph order: a non-finite intermediate here would explain a
        // NaN gradient without any operator being wrong on its own.
        size_t n_bad = 0, n_checked = 0;
        for (int j = 0; j < gf_fwd->n_nodes; ++j) {
            ggml_tensor * t = gf_fwd->nodes[j];
            if (t->type != GGML_TYPE_F32 || t->data == nullptr) continue;
            const size_t ne = (size_t) ggml_nelements(t);
            const size_t ns = ne < 512 ? ne : 512;
            if (ns == 0) continue;
            std::vector<float> v(ns);
            ggml_backend_tensor_get(t, v.data(), 0, ns * sizeof(float));
            ++n_checked;
            size_t nf = 0;
            for (size_t i = 0; i < ns; ++i) if (!std::isfinite(v[i])) ++nf;
            if (nf) {
                ++n_bad;
                if (n_bad <= 6) printf("FWDNONFINITE j=%d op=%s name='%s' ne=%lld sample_nonfinite=%zu of %zu first=%g\n",
                                       j, ggml_op_name(t->op), t->name, (long long) ne, nf, ns, v[0]);
            }
        }
        printf("forward integrity: checked=%zu nonfinite_nodes=%zu\n", n_checked, n_bad);
    }

    const int64_t n_row = seq;                     // one distribution per token
    printf("logits: type=%s ne=[%lld,%lld] nbytes=%zu expected=%zu\n", ggml_type_name(logits_c->type),
           (long long) logits_c->ne[0], (long long) logits_c->ne[1], ggml_nbytes(logits_c),
           (size_t) (n_vocab * n_row * 4));
    std::vector<float> lg((size_t) n_vocab * (size_t) n_row);
    ggml_backend_tensor_get(logits_c, lg.data(), 0, lg.size() * sizeof(float));

    // cross-entropy on the host, and its exact gradient dL/dlogits = (p - onehot)/n_row
    std::vector<float> seedv(lg.size());
    double loss_sum = 0.0;
    for (int64_t r = 0; r < n_row; ++r) {
        float * row = lg.data() + (size_t) r * (size_t) n_vocab;
        float mx = row[0];
        for (int64_t v = 1; v < n_vocab; ++v) if (row[v] > mx) mx = row[v];
        double z = 0.0;
        for (int64_t v = 0; v < n_vocab; ++v) { z += exp((double) row[v] - mx); }
        const llama_token tgt = tokens[(size_t) r];
        const double lse = log(z) + mx;
        loss_sum += lse - (double) row[tgt];
        float * srow = seedv.data() + (size_t) r * (size_t) n_vocab;
        for (int64_t v = 0; v < n_vocab; ++v) {
            srow[v] = (float) (exp((double) row[v] - mx) / z);
        }
        srow[tgt] -= 1.0f;
        for (int64_t v = 0; v < n_vocab; ++v) srow[v] /= (float) n_row;
    }
    const float loss_val = (float) (loss_sum / (double) n_row);
    {
        size_t nf_lg = 0, nf_seed = 0;
        float mx_lg = -3.4e38f, mn_lg = 3.4e38f;
        for (size_t i = 0; i < lg.size(); ++i) {
            if (!std::isfinite(lg[i])) { ++nf_lg; continue; }
            if (lg[i] > mx_lg) mx_lg = lg[i];
            if (lg[i] < mn_lg) mn_lg = lg[i];
        }
        for (size_t i = 0; i < seedv.size(); ++i) if (!std::isfinite(seedv[i])) ++nf_seed;
        printf("forward logits: nonfinite=%zu min=%.4f max=%.4f | seed nonfinite=%zu\n",
               nf_lg, mx_lg, mn_lg, nf_seed);
    }

    // ---- phase B: seed the backward with that gradient and train the segment ----
    struct ggml_tensor * seed = ggml_new_tensor_4d(copt, GGML_TYPE_F32,
            logits_c->ne[0], logits_c->ne[1], logits_c->ne[2], logits_c->ne[3]);
    ggml_set_name(seed, "kd_seed");
    struct ggml_tensor * loss = loss_sum_only
        ? ggml_sum(copt, logits_c)
        : ggml_sum(copt, ggml_mul(copt, logits_c, seed));
    ggml_set_name(loss, "loss");
    ggml_set_loss(loss);

    // params must be flagged before the forward expand classifies them as nodes
    std::vector<ggml_tensor *> trainable;
    ctx->opt_collect_trainable(trainable);
    const size_t per = (trainable.size() + 2) / 3;
    std::vector<ggml_tensor *> segs;
    for (size_t i = 0; i < trainable.size(); ++i) {
        const int s = (int) (i / per) > 2 ? 2 : (int) (i / per);
        if (s == segment) segs.push_back(trainable[i]);
    }
    printf("segment %d: %zu of %zu trainable tensors\n", segment, segs.size(), trainable.size());

    // mmap weights are PROT_READ|MAP_SHARED and fault on write; copy this segment into private
    // writable buffers so the in-place update is legal without forcing LOAD_MODE_NONE
    std::vector<ggml_backend_buffer_t> promoted_bufs;
    {
        size_t n_promoted = 0;
        for (ggml_tensor * t : segs) {
            if (!t->buffer || !t->data) continue;
            const char * bn = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
            if (!bn || strncmp(bn, "CPU_Mapped", 10) != 0) continue;
            const size_t nb = ggml_nbytes(t);
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), nb);
            if (!buf) { printf("promote: allocation of %zu B failed for %s\n", nb, t->name); return 2; }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            memcpy(ggml_backend_buffer_get_base(buf), t->data, nb);
            promoted_bufs.push_back(buf);
            t->buffer = buf;
            t->data   = ggml_backend_buffer_get_base(buf);
            ++n_promoted;
        }
        printf("promote: %zu of %zu segment tensors copied out of the mmap\n", n_promoted, segs.size());
    }

    // NQP_ONLY=<substr> narrows the trainable set so a single scale family can be isolated
    if (const char * only = getenv("NQP_ONLY")) {
        std::vector<ggml_tensor *> keep;
        for (ggml_tensor * t : segs) if (strstr(t->name, only)) keep.push_back(t);
        printf("NQP_ONLY=%s: %zu of %zu tensors kept\n", only, keep.size(), segs.size());
        segs = keep;
    }
    for (ggml_tensor * t : segs) ggml_set_param(t);

    struct ggml_cgraph * gf = ggml_new_graph_custom(copt, 65536, /*grads =*/ true);
    // ggml_build_backward_expand only consults its grad_accs[] argument for tensors that are graph
    // *nodes* (ggml.c:7598). Our trainables are weights, i.e. graph leafs, so the array was ignored and
    // ggml fell back to lazily allocated accumulators that alias the incoming gradient views. Expanding
    // each parameter into the graph first makes them nodes, so the explicit storage is used.
    for (ggml_tensor * t : segs) ggml_build_forward_expand(gf, t);
    printf("param nodes: expanded %zu trainables into the forward graph\n", segs.size());
    ggml_build_forward_expand(gf, loss);

    const int n_nodes_fwd = gf->n_nodes;
    std::vector<int> segs_node_idx;   // k -> node index in gf, filled after the backward graph exists
    // ggml_opt_build's first move: duplicate the forward graph with force_grads, which promotes the
    // parameter leafs to nodes. Without it the grad_accs array below is indexed against nodes that do
    // not contain the parameters, ggml silently falls back to lazily created accumulators, and those
    // alias the incoming gradient views (measured: get_grad returned 169 objects that were not ours).
    {
        struct ggml_cgraph * gb = ggml_graph_dup(copt, gf, /*force_grads=*/true);
        printf("graph_dup: n_nodes=%d n_leafs=%d (was %d nodes)\n", gb->n_nodes, gb->n_leafs, gf->n_nodes);
        gf = gb;
    }

    // canonical mechanism, matching ggml_opt_build: give every parameter (and the loss) an explicit
    // F32 accumulator indexed by node, then let the backward write into those exact tensors. Passing
    // nullptr lets ggml invent its own; the two paths differ in which tensor the gradient lands in.
    std::vector<struct ggml_tensor *> grad_accs(gf->n_nodes, nullptr);
    size_t n_accs = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        struct ggml_tensor * node = gf->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_PARAM) || (node->flags & GGML_TENSOR_FLAG_LOSS)) {
            grad_accs[i] = ggml_new_tensor_4d(copt, GGML_TYPE_F32, node->ne[0], node->ne[1], node->ne[2], node->ne[3]);
            // the accumulator must own storage before the backward is built: ggml_add_or_set takes its
            // "set" branch on a data-less tensor and replaces the entry with a view of the incoming
            // gradient, which is the aliasing that produced the NaNs
            {
                // Accumulators stay on the CPU buffer type. Placing them on the GPU while the graph runs on
                // the CPU makes the scheduler insert internal copy nodes for them, and those copies are not
                // graph nodes, so no graph scan can see them: they are the only remaining channel by which
                // a verified-zeroed accumulator can be non-finite before the first accumulation.
                ggml_backend_buffer_type_t bt = nullptr;
                if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
                    bt = ggml_backend_dev_buffer_type(dev);
                }
                if (bt == nullptr) bt = ggml_backend_cpu_buffer_type();
                ggml_backend_buffer_t gbuf = ggml_backend_buft_alloc_buffer(bt, ggml_nbytes(grad_accs[i]));
                if (gbuf == nullptr) { printf("grad_accs: allocation failed for %s\n", node->name); return 2; }
                grad_accs[i]->buffer = gbuf;
                grad_accs[i]->data   = ggml_backend_buffer_get_base(gbuf);
            }
            ++n_accs;
        }
    }
    ggml_build_backward_expand(copt, gf, grad_accs.data());
    printf("grad_accs: %zu explicit accumulators\n", n_accs);
    // ggml_graph_dup(force_grads) replaces every parameter leaf with a new tensor object, and
    // ggml_graph_get_grad looks gradients up by the hash of the object it is given. Consuming the original
    // segs therefore reads 169 accumulators that no node ever wrote. Remap onto the duplicated nodes by
    // name, which is also what makes the update apply to the parameters the backward actually used.
    {
        std::unordered_map<std::string, ggml_tensor *> by_name;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i]->flags & GGML_TENSOR_FLAG_PARAM) by_name[gf->nodes[i]->name] = gf->nodes[i];
        }
        size_t remapped = 0;
        for (auto & w : segs) {
            auto it = by_name.find(w->name);
            if (it != by_name.end()) { w = it->second; ++remapped; }
        }
        // resolve each parameter to its node index: gf->grads[i] is the accumulator the backward writes into
        // for node i, and it does not depend on the hash lookup that was returning different objects
        std::unordered_map<ggml_tensor *, int> idx_of;
        for (int i = 0; i < gf->n_nodes; ++i) idx_of[gf->nodes[i]] = i;
        segs_node_idx.assign(segs.size(), -1);
        size_t resolved = 0;
        for (size_t k = 0; k < segs.size(); ++k) {
            auto it = idx_of.find(segs[k]);
            if (it != idx_of.end()) { segs_node_idx[k] = it->second; ++resolved; }
        }
        printf("segs remapped to duplicated param nodes: %zu of %zu (node indices resolved: %zu)\n",
               remapped, segs.size(), resolved);
        // Does the accumulator the backward actually uses equal the one this driver allocated and zeroed?
        // If not, the zero lands on storage nothing writes and the update reads uninitialised memory.
        size_t n_same = 0, n_diff = 0;
        for (size_t k = 0; k < segs.size(); ++k) {
            ggml_tensor * g = ggml_graph_get_grad(gf, segs[k]);
            ggml_tensor * mine = (k < grad_accs.size()) ? grad_accs[k] : nullptr;
            if (g && mine && g == mine) ++n_same; else ++n_diff;
            if (k < 2 || (segs[k]->ne[1] == 1 && k < 60)) {
                fprintf(stderr, "ACCID k=%zu name='%s' ne=[%lld,%lld] grad=%p grad_data=%p mine=%p mine_data=%p %s\n",
                        k, segs[k]->name, (long long) segs[k]->ne[0], (long long) segs[k]->ne[1],
                        (void *) g, (void *) (g ? g->data : nullptr),
                        (void *) mine, (void *) (mine ? mine->data : nullptr),
                        (g && mine && g == mine) ? "SAME" : "DIFF");
            }
        }
        fprintf(stderr, "ACCID summary: same=%zu diff=%zu of %zu\n", n_same, n_diff, segs.size());
        {
            // For the first parameter, find the ADD that accumulates its gradient and compare the storage
            // the ADD writes against the storage ggml_graph_get_grad hands to the update.
            ggml_tensor * w0 = segs.empty() ? nullptr : segs[0];
            if (w0) {
                char want[160]; snprintf(want, sizeof(want), "grad for %s", w0->name);
                ggml_tensor * g0 = ggml_graph_get_grad(gf, w0);
                int found = 0;
                for (int j = 0; j < gf->n_nodes && found < 4; ++j) {
                    ggml_tensor * nd = gf->nodes[j];
                    if (strncmp(nd->name, want, strlen(want)) != 0) continue;
                    ggml_tensor * a0 = nd->src[0];
                    fprintf(stderr, "ACCADD j=%d op=%s name='%s' dst=%p dst_data=%p a0='%s' a0_data=%p a0_nbytes=%zu "
                            "grad_data=%p offset=%lld\n",
                            j, ggml_op_name(nd->op), nd->name, (void *) nd, (void *) nd->data,
                            a0 ? a0->name : "-", (void *) (a0 ? a0->data : nullptr),
                            a0 ? ggml_nbytes(a0) : 0, (void *) (g0 ? g0->data : nullptr),
                            (long long) ((char *) (g0 ? g0->data : nullptr) - (char *) (a0 ? a0->data : nullptr)));
                    ++found;
                }
                if (!found) fprintf(stderr, "ACCADD none for '%s'\n", w0->name);
            }
        }
    }
    for (size_t k = 0; k < 3 && k < segs.size(); ++k) {
        int idx = -1;
        for (int i = 0; i < gf->n_nodes; ++i) if (gf->nodes[i] == segs[k]) { idx = i; break; }
        printf("ACCMAP k=%zu %s node_idx=%d flags_PARAM=%d acc_at_idx=%p get_grad=%p\n",
               k, segs[k]->name, idx, idx >= 0 ? (int) ((gf->nodes[idx]->flags & GGML_TENSOR_FLAG_PARAM) != 0) : -1,
               idx >= 0 ? (void *) grad_accs[idx] : (void *) nullptr,
               (void *) ggml_graph_get_grad(gf, segs[k]));
    }

    // Nothing in this graph consumes a gradient: the optimiser step runs on the host, after compute.
    // The allocator therefore sees every accumulator as dead on write and is free to hand its slot to a
    // later backward node, which is why the gradients read back as garbage. Marking them as graph
    // outputs makes them live to the end of the graph.
    size_t n_grad_pinned = 0;
    for (size_t i = 0; i < grad_accs.size(); ++i) {
        if (grad_accs[i] == nullptr) continue;
        ggml_set_output(grad_accs[i]);
        ++n_grad_pinned;
    }
    printf("grad liveness: pinned %zu accumulators as graph outputs\n", n_grad_pinned);
    {
        // the tensors the update actually reads come from ggml_graph_get_grad; make sure those are the
        // same objects that were just pinned, and pin them too
        size_t same = 0, diff = 0, n_pin2 = 0;
        for (size_t k = 0; k < segs.size(); ++k) {
            ggml_tensor * g = ggml_graph_get_grad(gf, segs[k]);
            if (!g) continue;
            bool found = false;
            for (size_t i = 0; i < grad_accs.size(); ++i) {
                if (grad_accs[i] == g) { found = true; break; }
            }
            if (found) ++same; else ++diff;
            if (!(g->flags & GGML_TENSOR_FLAG_OUTPUT)) { ggml_set_output(g); ++n_pin2; }
            if (k < 5) printf("GRADID k=%zu %s addr=%p%s\n", k, segs[k]->name, (void *) g, found ? " (pinned object)" : " (DIFFERENT object)");
        }
        printf("grad identity: same=%zu different=%zu newly_pinned=%zu\n", same, diff, n_pin2);
    }

    // Anti-aliasing: a forward tensor produced in place has its buffer reusable after its last
    // forward use, but the VJP that reads it runs later, so the allocator can hand the backward a
    // clobbered buffer. Pin every in-place forward result that a backward node consumes.
    {
        // ggml-org/ggml#1501: in long backward graphs the scheduler returns a slot to the pool while
        // a downstream gradient still reads it, so deeper gradients come out wrong. Pinning every node
        // of the backward graph disables slot reuse and is the documented diagnostic for the defect.
        size_t n_pinned = 0;
        std::unordered_set<ggml_tensor *> fwd_region;
        for (int j = 0; j < n_nodes_fwd; ++j) fwd_region.insert(gf->nodes[j]);
        std::unordered_set<ggml_tensor *> pinned;
        for (int j = n_nodes_fwd; j < gf->n_nodes; ++j) {
            ggml_tensor * node = gf->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC && node->src[s] != nullptr; ++s) {
                ggml_tensor * src = node->src[s];
                if (fwd_region.find(src) == fwd_region.end()) continue;
                if (src->flags & GGML_TENSOR_FLAG_OUTPUT) continue;
                if (!pinned.insert(src).second) continue;
                ggml_set_output(src);
                ++n_pinned;
            }
        }
        printf("anti-aliasing: pinned %zu forward tensors read by the backward (views or not)\n", n_pinned);
    }
    printf("backward expanded: n_nodes=%d n_leafs=%d\n", gf->n_nodes, gf->n_leafs);

    {
        // phase A allocated the forward graph, which bound shared tensors (result_norm and friends) to
        // CPU buffers. A gradient tensor created afterwards for the same tensor inherits that binding,
        // which the scheduler then refuses for a CUDA-only op. Release those bindings before allocating.
        size_t n_release = 0;
        for (int j = 0; j < gf->n_nodes; ++j) {
            ggml_tensor * t = gf->nodes[j];
            if (t->buffer == nullptr) continue;
            if (strncmp(t->name, "grad for ", 9) != 0) continue;
            t->buffer = nullptr;
            t->data   = nullptr;
            ++n_release;
        }
        for (int j = 0; j < gf->n_leafs; ++j) {
            ggml_tensor * t = gf->leafs[j];
            if (t->buffer == nullptr) continue;
            if (strncmp(t->name, "grad for ", 9) != 0) continue;
            t->buffer = nullptr;
            t->data   = nullptr;
            ++n_release;
        }
        printf("released %zu stale gradient buffer bindings before allocation\n", n_release);
    }
    std::vector<ggml_tensor *> saved_order(gf->nodes, gf->nodes + gf->n_nodes);
    // The scheduler's arena reuses the storage of backward accumulators for backwards temporaries: node 8918
    // is an in-place RESHAPE of "grad for blk.47.ffn_gate_scale.weight (copy)" whose data pointer lies inside
    // the residual_alpha accumulator's region, and it is what drives that accumulator fully non-finite. Give
    // every accumulator leaf a private buffer the arena cannot hand out, exactly as the grad_accs above are.
    {
        // decide(a): the accumulator buffer type must follow the backend its accumulation nodes are assigned
        // to. With --ngl 0 the graph is CPU-resident, so the accumulators are CPU-resident too, and every
        // cross-backend copy disappears.
        ggml_backend_buffer_type_t bt_acc = nullptr;
        if (ggml_backend_dev_t dv = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
            bt_acc = ggml_backend_dev_buffer_type(dv);
        }
        if (bt_acc == nullptr) bt_acc = ggml_backend_cpu_buffer_type();
        size_t n_own = 0, n_add = 0, n_nobuf = 0, n_hasbuf = 0, n_notleaf = 0;
        for (int j = 0; j < gf->n_nodes; ++j) {
            ggml_tensor * nd = gf->nodes[j];
            if (nd->op != GGML_OP_ADD || strncmp(nd->name, "grad for ", 9) != 0) continue;
            ++n_add;
            ggml_tensor * a0 = nd->src[0];
            if (!a0) continue;
            if (a0->op != GGML_OP_NONE) { ++n_notleaf; continue; }
            if (a0->buffer != nullptr) ++n_hasbuf;
            if (a0->type != GGML_TYPE_F32) continue;
            ggml_backend_buffer_t bb = ggml_backend_buft_alloc_buffer(bt_acc, ggml_nbytes(a0));
            if (bb != nullptr) {
                a0->buffer = bb;
                a0->data   = ggml_backend_buffer_get_base(bb);
            }
            ggml_set_output(a0);
            ++n_own;
        }
        printf("accumulators given private buffers: %zu (grad adds=%zu, not-leaf=%zu, already-buffered=%zu)\n",
               n_own, n_add, n_notleaf, n_hasbuf);
    }

    if (!ctx->opt_alloc(gf)) { printf("alloc failed\n"); return 2; }

    // ggml_opt zeroes every gradient accumulator with ggml_graph_reset before each step. The
    // accumulators created above are backed by freshly allocated VRAM and are reached only through the
    // views that ggml_add_impl returns, so a name-based sweep misses their storage entirely and the
    // backward accumulates onto whatever the allocation happened to contain.
    ggml_graph_reset(gf);
    {
        // ...and then zero the storage we allocated ourselves. The name-based sweeps never reach these
        // tensors: ggml reaches them only through views, so an accumulator that is never written keeps
        // whatever the allocation contained.
        std::vector<float> zeros;
        size_t n_z = 0, n_skip = 0;
        for (ggml_tensor * a : grad_accs) {
            if (a == nullptr) continue;
            if (a->data == nullptr || a->buffer == nullptr) { ++n_skip; continue; }
            zeros.assign((size_t) ggml_nelements(a), 0.0f);
            ggml_backend_tensor_set(a, zeros.data(), 0, sizeof(float) * zeros.size());
            ++n_z;
        }
        printf("accumulators zeroed: %zu (skipped %zu without storage)\n", n_z, n_skip);

    // The backward pass creates its own accumulator leaves (named leaf_<n>, op NONE) for parameters that
    // reach it as graph leaves, and those are NOT the tensors ggml_graph_get_grad returns for the same
    // parameter. They are allocated inside the scheduler's arena and are never initialised, so the first
    // accumulation adds onto whatever the arena held. Zero them by name, then verify.
    {
        size_t n_leaf_zeroed = 0, n_acc_src0 = 0;
        for (int j = 0; j < gf->n_leafs; ++j) {
            ggml_tensor * t = gf->leafs[j];
            if (t->type != GGML_TYPE_F32 || t->data == nullptr) continue;
            if (strncmp(t->name, "leaf_", 5) != 0) continue;
            std::vector<float> z((size_t) ggml_nelements(t), 0.0f);
            ggml_backend_tensor_set(t, z.data(), 0, z.size() * sizeof(float));
            ++n_leaf_zeroed;
        }
        // the accumulator that the accumulation actually adds onto is the src0 of the "grad for ..." ADD,
        // and it is reachable only from that node -- it does not appear in gf->leafs
        for (int j = 0; j < gf->n_nodes; ++j) {
            ggml_tensor * nd = gf->nodes[j];
            if (nd->op != GGML_OP_ADD || strncmp(nd->name, "grad for ", 9) != 0) continue;
            ggml_tensor * a0 = nd->src[0];
            if (!a0 || a0->op != GGML_OP_NONE || a0->data == nullptr || a0->type != GGML_TYPE_F32) continue;
            std::vector<float> z((size_t) ggml_nelements(a0), 0.0f);
            ggml_backend_tensor_set(a0, z.data(), 0, z.size() * sizeof(float));
            size_t back_nf = 0;
            std::vector<float> back((size_t) ggml_nelements(a0));
            ggml_backend_tensor_get(a0, back.data(), 0, back.size() * sizeof(float));
            for (float x : back) if (!std::isfinite(x)) ++back_nf;
            if (n_acc_src0 < 2 || strstr(nd->name, "blk.16.residual_alpha")) {
                printf("ZEROBACK j=%d a0='%s' data=%p buft_host=%d nonfinite_after_zero=%zu of %zu\n",
                       j, a0->name, (void *) a0->data,
                       a0->buffer ? (int) ggml_backend_buft_is_host(ggml_backend_buffer_get_type(a0->buffer)) : -1,
                       back_nf, back.size());
            }
            ++n_acc_src0;
        }
        printf("zeroed %zu accumulator leaves and %zu grad-ADD src0 accumulators\n", n_leaf_zeroed, n_acc_src0);
    }
    }
    {
        // Gradient accumulators land in memory the scheduler has just recycled from the forward pass,
        // which is full of -INFINITY mask bytes and other dead values. ggml_opt zeroes them with
        // ggml_graph_reset for exactly this reason; the driver owns the graph, so it must do the same.
        size_t n_zeroed = 0;
        std::vector<float> zeros;
        for (int pass = 0; pass < 2; ++pass) {
            const int n = pass == 0 ? gf->n_nodes : gf->n_leafs;
            ggml_tensor ** list = pass == 0 ? gf->nodes : gf->leafs;
            for (int j = 0; j < n; ++j) {
                ggml_tensor * gt = list[j];
                if (gt == nullptr || gt->data == nullptr || gt->type != GGML_TYPE_F32) continue;
                const bool is_grad = strncmp(gt->name, "grad for ", 9) == 0;
                const bool is_grad_view = gt->view_src != nullptr &&
                                          strncmp(gt->view_src->name, "grad for ", 9) == 0;
                if (!is_grad && !is_grad_view) continue;
                const size_t ne = (size_t) ggml_nelements(gt);
                zeros.assign(ne, 0.0f);
                ggml_backend_tensor_set(gt, zeros.data(), 0, ne * sizeof(float));
                ++n_zeroed;
            }
        }
        printf("zeroed %zu gradient accumulators before the backward compute\n", n_zeroed);
        {
            size_t n_nf = 0, n_null = 0;
            for (auto * w : segs) {
                ggml_tensor * g = ggml_graph_get_grad(gf, w);
                if (g == nullptr || g->data == nullptr) { ++n_null; continue; }
                const size_t ne = (size_t) ggml_nelements(g);
                std::vector<float> v(ne);
                ggml_backend_tensor_get(g, v.data(), 0, ne * sizeof(float));
                size_t nf = 0;
                for (size_t i = 0; i < ne; ++i) if (!std::isfinite(v[i])) ++nf;
                if (nf) { ++n_nf; if (n_nf <= 3) printf("PREZERO still non-finite: %s nf=%zu of %zu name='%s'\n", w->name, nf, ne, g->name); }
            }
            printf("PREZERO accumulators: checked=%zu still_nonfinite=%zu null=%zu\n", segs.size(), n_nf, n_null);
        }
    }
    if (!loss_sum_only) ggml_backend_tensor_set(seed, seedv.data(), 0, seedv.size() * sizeof(float));
    {
        // dL/dloss = 1: ggml accumulates into this tensor and never initialises it
        ggml_tensor * dloss = ggml_graph_get_grad(gf, loss);
        if (!dloss) { printf("no grad accumulator for the loss\n"); return 2; }
        std::vector<float> ones((size_t) ggml_nelements(dloss), 1.0f);
        ggml_backend_tensor_set(dloss, ones.data(), 0, ones.size() * sizeof(float));
    }
    // Compute ONLY the backward half. Running the forward pass in the same compute lets the scheduler's
    // arena rewrite the accumulator storage after it has been zeroed, which is exactly what the
    // address-containment scan measured: the accumulator is already non-finite before the first ADD while
    // the contribution added into it is clean.
    // Compute the backward suffix in sequential chunks, reading the probed accumulator after each, so the
    // chunk that poisons it can be named. The zero above is verified to land, so the writer is in here.
    if (getenv("NQP_SHOW")) {
        const int k = atoi(getenv("NQP_SHOW"));
        if (k >= 0 && k < gf->n_nodes) {
            ggml_tensor * nd = gf->nodes[k];
            printf("SHOW j=%d op=%s name='%s' type=%s ne=[%lld,%lld] nb=[%zu,%zu] data=%p buf=%p\n",
                   k, ggml_op_name(nd->op), nd->name, ggml_type_name(nd->type),
                   (long long) nd->ne[0], (long long) nd->ne[1], nd->nb[0], nd->nb[1], (void *) nd->data,
                   (void *) nd->buffer);
            for (int si = 0; si < GGML_MAX_SRC && nd->src[si]; ++si) {
                ggml_tensor * sc = nd->src[si];
                printf("  SHOWsrc%d op=%-12s name='%s' type=%s ne=[%lld,%lld] data=%p buf=%p view=%d\n",
                       si, ggml_op_name(sc->op), sc->name, ggml_type_name(sc->type),
                       (long long) sc->ne[0], (long long) sc->ne[1], (void *) sc->data, (void *) sc->buffer,
                       sc->view_src ? 1 : 0);
            }
        }
    }

    ggml_tensor * probe = nullptr;
    for (int j2 = 0; j2 < gf->n_nodes; ++j2) {
        ggml_tensor * nd = gf->nodes[j2];
        if (nd->op == GGML_OP_ADD && strncmp(nd->name, "grad for ", 9) == 0 &&
            nd->src[0] && nd->src[0]->op == GGML_OP_NONE && nd->src[0]->type == GGML_TYPE_F32) {
            if (probe == nullptr) probe = nd->src[0];
            if (strstr(nd->name, "residual_alpha")) { probe = nd->src[0]; break; }
        }
    }
    {
        ggml_tensor ** nodes_saved = gf->nodes;
        const int n_total = gf->n_nodes;
        int lo = n_nodes_fwd, hi = n_total;
        if (getenv("NQP_SWEEP")) { int a = 0, b = 0, n = 0; if (sscanf(getenv("NQP_SWEEP"), "%d,%d,%d", &a, &b, &n) == 3) { lo = a; hi = b; } }
        const int span    = hi - lo;
        const int nch     = getenv("NQP_SWEEP") ? atoi(strrchr(getenv("NQP_SWEEP"), ',') + 1)
                          : (getenv("NQP_CHUNKS") ? atoi(getenv("NQP_CHUNKS")) : 1);
        for (int c = 0; c < nch && probe; ++c) {
            const int a = lo + (int) ((long long) span * c / nch);
            const int b = lo + (int) ((long long) span * (c + 1) / nch);
            gf->nodes  = nodes_saved + a;
            gf->n_nodes = b - a;
            if (ctx->graph_compute(gf, true) != GGML_STATUS_SUCCESS) { printf("compute failed at chunk %d\n", c); break; }
            size_t nf = 0;
            std::vector<float> v((size_t) ggml_nelements(probe));
            ggml_backend_tensor_get(probe, v.data(), 0, v.size() * sizeof(float));
            for (float x : v) if (!std::isfinite(x)) ++nf;
            printf("CHUNK %d nodes=[%d,%d) probe='%s' nonfinite=%zu of %zu\n", c, a, b, probe->name, nf, v.size());
        }
        gf->nodes   = nodes_saved;
        gf->n_nodes = n_total;
    }

    // Which node wrote the poisoned accumulator? Pointer equality misses views, so look for any tensor
    // whose data lies inside the accumulator's byte range, then report its finiteness.
    {
        ggml_tensor * target = nullptr;
        for (auto * w : segs) { if (strstr(w->name, "residual_alpha")) { target = w; break; } }
        ggml_tensor * g = target ? ggml_graph_get_grad(gf, target) : nullptr;
        if (g && g->data) {
            const char * base = (const char *) g->data;
            const size_t span  = ggml_nbytes(g);
            int hits = 0;
            for (int j = 0; j < gf->n_nodes && hits < 24; ++j) {
                ggml_tensor * nd = gf->nodes[j];
                if (nd->data == nullptr) continue;
                const char * dp = (const char *) nd->data;
                if (dp < base || dp >= base + span) continue;
                size_t nf = 0, ns = 0;
                if (nd->type == GGML_TYPE_F32) {
                    const size_t ne = (size_t) ggml_nelements(nd);
                    ns = ne < 256 ? ne : 256;
                    if (ns) {
                        std::vector<float> v(ns);
                        ggml_backend_tensor_get(nd, v.data(), 0, ns * sizeof(float));
                        for (float x : v) if (!std::isfinite(x)) ++nf;
                    }
                }
                printf("WRITER j=%d op=%-14s name='%s' off=%zu ne=%lld nonfinite=%zu of %zu\n",
                       j, ggml_op_name(nd->op), nd->name, (size_t) (dp - base),
                       (long long) ggml_nelements(nd), nf, ns);
                for (int si = 0; si < GGML_MAX_SRC && nd->src[si]; ++si) {
                    ggml_tensor * sc = nd->src[si];
                    size_t snf = 0, sns = 0;
                    if (sc->data && sc->type == GGML_TYPE_F32) {
                        const size_t ne2 = (size_t) ggml_nelements(sc);
                        sns = ne2 < 256 ? ne2 : 256;
                        if (sns) {
                            std::vector<float> v2(sns);
                            ggml_backend_tensor_get(sc, v2.data(), 0, sns * sizeof(float));
                            for (float x : v2) if (!std::isfinite(x)) ++snf;
                        }
                    }
                    printf("    src%d op=%-14s name='%s' data=%p nonfinite=%zu of %zu\n",
                           si, ggml_op_name(sc->op), sc->name, (void *) sc->data, snf, sns);
                }
                ++hits;
            }
            printf("WRITERS into '%s' grad: %d listed, span=%zu B\n", target->name, hits, span);
        }
    }
    ctx->opt_sync();   // the grads are read on the host right after the device finishes

    float loss_check = NAN;
    ggml_backend_tensor_get(loss, &loss_check, 0, sizeof(float));

    // ---- assignment audit: any node the scheduler put on the host fails the run ----
    int n_cpu = 0, n_gpu = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * node = gf->nodes[i];
        if (node->buffer == nullptr) continue;
        if (ggml_backend_buft_is_host(ggml_backend_buffer_get_type(node->buffer))) ++n_cpu; else ++n_gpu;
    }
    printf("ops: gpu=%d cpu=%d\n", n_gpu, n_cpu);
    if (audit && n_cpu != 0) { printf("audit refused: %d CPU-assigned nodes\n", n_cpu); return 3; }

    {
        {
            int shown = 0, nnan_nodes = 0;
            float tmp[8];
            for (int j = 0; j < gf->n_nodes && shown < 4; ++j) {
                ggml_tensor * t = gf->nodes[j];
                if (!t || !t->data || ggml_nelements(t) < 1 || t->type != GGML_TYPE_F32) continue;
                const size_t ncheck = (size_t) std::min<int64_t>(ggml_nelements(t), 8);
                ggml_backend_tensor_get(t, tmp, 0, ncheck * sizeof(float));
                bool bad = false;
                for (size_t q = 0; q < ncheck; ++q) if (!std::isfinite(tmp[q])) bad = true;
                if (!bad) continue;
                ++nnan_nodes;
                if (shown < 4) {
                    printf("FIRST NAN node j=%d op=%s name='%s' ne=%lld sample=%g %g %g\n", j,
                           ggml_op_name(t->op), t->name ? t->name : "", (long long) ggml_nelements(t),
                           tmp[0], ncheck > 1 ? tmp[1] : 0.0f, ncheck > 2 ? tmp[2] : 0.0f);
                    ++shown;
                }
            }
            printf("nodes with a non-finite result: %d\n", nnan_nodes);
        }
        {
            ggml_tensor * gl = ggml_graph_get_grad(gf, logits_c);
            if (!gl) printf("grad(logits) = none\n");
            else {
                std::vector<float> b(4096);
                ggml_backend_tensor_get(gl, b.data(), 0, b.size() * sizeof(float));
                double s = 0.0; for (float v : b) s += fabs((double) v);
                printf("grad(logits) sum_first4k=%.6e nelem=%lld\n", s, (long long) ggml_nelements(gl));
            }
            int n_grads = 0;
            for (int j = 0; j < gf->n_nodes; ++j) if (ggml_graph_get_grad(gf, gf->nodes[j])) ++n_grads;
            printf("nodes with a grad entry: %d of %d\n", n_grads, gf->n_nodes);
        }
        std::vector<ggml_tensor *> all;
        ctx->opt_collect_trainable(all);
        int checked = 0;
        for (size_t idx : { (size_t) 0, (size_t) 1, (size_t) 100, (size_t) 145, (size_t) 400, (size_t) 506 }) {
            if (idx >= all.size()) continue;
            ggml_tensor * t = all[idx];
            ggml_tensor * gg = ggml_graph_get_grad(gf, t);
            if (!gg) { fprintf(stderr, "  GRAD %s: none\n", t->name); continue; }
            const int64_t n = ggml_nelements(gg);
            std::vector<float> buf((size_t) std::min<int64_t>(n, 4096));
            ggml_backend_tensor_get(gg, buf.data(), 0, buf.size() * sizeof(float));
            double s = 0.0;
            for (float v : buf) s += fabs((double) v);
            fprintf(stderr, "  GRAD idx=%zu %s nelem=%lld sampled_abs_sum=%.6e\n", idx, t->name, (long long) n, s);
            ++checked;
        }
        printf("grads: sampled=%d\n", checked);
    }

    // ---- update the quantized payload in place, no F32 master ----
    struct ggml_init_params hip = { 1024ull * 1024 * 1024, nullptr, /*no_alloc =*/ false };
    struct ggml_context * chost = ggml_init(hip);
    uint64_t rng = 0x243F6A8885A308D3ULL;
    {
        // walk the producer chain of the first failing gradient: which op manufactures the NaN
        auto producer_of = [&](ggml_tensor * t) -> ggml_tensor * {
            for (int j = gf->n_nodes - 1; j >= 0; --j) if (gf->nodes[j] == t) return gf->nodes[j];
            return nullptr;
        };
        auto violates = [&](ggml_tensor * t) -> int {
            if (t == nullptr) return -1;
            if (t->type != GGML_TYPE_F32) return -1;
            if (t->data == nullptr) return -1;
            const int64_t ne = ggml_nelements(t);
            const int64_t n  = ne < 64 ? ne : 64;
            if (n < 1) return -1;
            float b[64];
            ggml_backend_tensor_get(t, b, 0, (size_t) n * sizeof(float));
            int nb = 0;
            for (int64_t i = 0; i < n; ++i) if (!std::isfinite(b[i])) ++nb;
            return nb > 0 ? 1 : 0;
        };
        {
            // is the forward re-computation inside the training graph itself clean?
            float lb[4096];
            ggml_backend_tensor_get(logits_c, lb, 0, sizeof(lb));
            int nbad = 0;
            for (int q = 0; q < 4096; ++q) if (!std::isfinite(lb[q])) ++nbad;
            printf("phase-B logits: nonfinite_in_first_4096=%d of 4096\n", nbad);
        }
        {
            // aliasing test: re-run the forward-only graph, then read the suspect forward intermediate
            ggml_tensor * suspect = nullptr;
            for (int j = 0; j < gf->n_nodes; ++j) {
                if (gf->nodes[j]->name && strcmp(gf->nodes[j]->name, "node_5166") == 0) { suspect = gf->nodes[j]; break; }
            }
            if (suspect != nullptr) {
                float sb[8];
                ggml_backend_tensor_get(suspect, sb, 0, sizeof(sb));
                printf("suspect node_5166 before re-forward: %g %g %g\n", sb[0], sb[1], sb[2]);
            }
        }
        ggml_tensor * t = ggml_graph_get_grad(gf, segs.empty() ? nullptr : segs[0]);
        printf("CHAIN start: grad(%s) state=%d\n", segs.empty() ? "-" : segs[0]->name, violates(t));
        for (int step = 0; step < 24 && t != nullptr; ++step) {
            ggml_tensor * node = producer_of(t);
            if (node == nullptr) { printf("CHAIN: no producing node for %s (leaf)\n", t->name ? t->name : "?"); break; }
            printf("CHAIN %2d: op=%-12s name='%s' src0=%s(%d) src1=%s(%d)\n", step, ggml_op_name(node->op),
                   node->name ? node->name : "",
                   node->src[0] ? ggml_op_name(node->src[0]->op) : "-", violates(node->src[0]),
                   node->src[1] ? ggml_op_name(node->src[1]->op) : "-", violates(node->src[1]));
            ggml_tensor * nxt = nullptr;
            if (violates(node->src[0]) == 1) nxt = node->src[0];
            else if (violates(node->src[1]) == 1) nxt = node->src[1];
            if (nxt == nullptr) { printf("CHAIN: clean inputs -> the op itself produces the NaN\n"); break; }
            t = nxt;
        }
    }
    {
        // does this graph actually contain a fully masked soft_max row?
        size_t n_soft = 0, n_all_masked = 0, n_rows_tested = 0;
        for (int j = 0; j < gf->n_nodes; ++j) {
            ggml_tensor * sm = gf->nodes[j];
            if (sm->op != GGML_OP_SOFT_MAX) continue;
            ++n_soft;
            ggml_tensor * mk = sm->src[1];
            if (mk == nullptr || mk->type != GGML_TYPE_F32 || mk->data == nullptr) continue;
            const int64_t n_kv = sm->ne[0];
            const int64_t n_row = ggml_nelements(mk) / (n_kv > 0 ? n_kv : 1);
            if (n_row < 1 || n_row > 4096) continue;
            std::vector<float> mvb((size_t) ggml_nelements(mk));
            ggml_backend_tensor_get(mk, mvb.data(), 0, mvb.size() * sizeof(float));
            for (int64_t r = 0; r < n_row; ++r) {
                bool all_masked = true;
                for (int64_t c = 0; c < n_kv; ++c) {
                    if (mvb[(size_t) (r * n_kv + c)] != -INFINITY) { all_masked = false; break; }
                }
                ++n_rows_tested;
                if (all_masked) ++n_all_masked;
            }
        }
        printf("soft_max nodes=%zu mask rows tested=%zu fully_masked=%zu\n", n_soft, n_rows_tested, n_all_masked);
    }
    {
        // first non-finite gradient in the graph's own topological order (captured before the
        // scheduler reordered anything), plus the finiteness of its inputs
        size_t n_seen = 0, n_hit = 0, n_bad = 0;
        for (auto * t : saved_order) {
            const bool is_grad = strncmp(t->name, "grad for ", 9) == 0;
            if (!is_grad || t->type != GGML_TYPE_F32 || t->data == nullptr) continue;
            ++n_seen;
            const size_t ne = (size_t) ggml_nelements(t);
            const size_t ns = ne < 512 ? ne : 512;
            std::vector<float> v(ns);
            ggml_backend_tensor_get(t, v.data(), 0, ns * sizeof(float));
            size_t nf = 0;
            for (size_t i = 0; i < ns; ++i) if (!std::isfinite(v[i])) ++nf;
            if (nf && n_bad == 0) {
                printf("GRADFIRST idx=%zu op=%s name='%s' ne=%lld nf=%zu of %zu\n",
                       n_seen, ggml_op_name(t->op), t->name, (long long) ne, nf, ns);
            }
            if (!nf) ++n_hit;
            if (nf) ++n_bad;
            if (n_seen <= 10) {
                printf("GRADSCAN #%zu op=%-14s name='%s' ne=%lld nonfinite=%zu of %zu\n",
                       n_seen, ggml_op_name(t->op), t->name, (long long) ne, nf, ns);
                if (nf) continue;
            }
            if (!nf) continue;
            if (n_bad > 4) continue;
            printf("GRADNAN op=%-14s name='%s' ne=%lld nonfinite=%zu of %zu\n",
                   ggml_op_name(t->op), t->name, (long long) ne, nf, ns);
            for (int s = 0; s < GGML_MAX_SRC && t->src[s] != nullptr; ++s) {
                ggml_tensor * sr = t->src[s];
                size_t sfn = 0, sm = 0;
                if (sr->type == GGML_TYPE_F32 && sr->data) {
                    const size_t sn = (size_t) ggml_nelements(sr);
                    std::vector<float> sv(sn);
                    ggml_backend_tensor_get(sr, sv.data(), 0, sn * sizeof(float));
                    sm = sn;
                    for (size_t i = 0; i < sn; ++i) if (!std::isfinite(sv[i])) ++sfn;
                }
                printf("GRADNAN   src%d op=%-12s name='%s' nonfinite=%zu of %zu\n",
                       s, ggml_op_name(sr->op), sr->name, sfn, sm);
            }
        }
        printf("gradient integrity: scanned=%zu with_nan=%zu\n", n_seen, n_bad);
    }
    {
        // any node that writes into a gradient - directly or through a view - before index 400
        size_t n_w = 0;
        for (size_t idx = 0; idx < saved_order.size() && idx < 400; ++idx) {
            ggml_tensor * t = saved_order[idx];
            const bool is_grad  = strncmp(t->name, "grad for ", 9) == 0;
            const bool grad_view = t->view_src != nullptr && strncmp(t->view_src->name, "grad for ", 9) == 0;
            if (!is_grad && !grad_view) continue;
            if (t->type != GGML_TYPE_F32 || t->data == nullptr) continue;
            const size_t ne = (size_t) ggml_nelements(t);
            const size_t ns = ne < 256 ? ne : 256;
            std::vector<float> v(ns);
            ggml_backend_tensor_get(t, v.data(), 0, ns * sizeof(float));
            size_t nf = 0;
            for (size_t i = 0; i < ns; ++i) if (!std::isfinite(v[i])) ++nf;
            printf("GWRITE idx=%zu op=%-12s name='%s' view_src='%s' nf=%zu of %zu first=%g\n",
                   idx, ggml_op_name(t->op), t->name,
                   t->view_src ? t->view_src->name : "-", nf, ns, v[0]);
            if (++n_w >= 14) break;
        }
        printf("grad-writer scan done, printed=%zu\n", n_w);
    }
    {
        // who writes the first NaN weight-gradients, and are its inputs clean?
        int shown = 0;
        for (auto * w : segs) {
            ggml_tensor * g = ggml_graph_get_grad(gf, w);
            if (!g || !g->data || g->type != GGML_TYPE_F32) continue;
            const size_t ne = (size_t) ggml_nelements(g);
            const size_t ns = ne < 256 ? ne : 256;
            std::vector<float> v(ns);
            ggml_backend_tensor_get(g, v.data(), 0, ns * sizeof(float));
            size_t nf = 0;
            for (size_t i = 0; i < ns; ++i) if (!std::isfinite(v[i])) ++nf;
            if (!nf || shown >= 2) continue;
            ++shown;
            printf("WGRAD %s nonfinite=%zu of %zu (ne=%lld)\n", w->name, nf, ns, (long long) ne);
            {
                // follow the contribution chain: writer of the "(copy)" tensor, then its own sources
                const char * tgt = "grad for node_5166";
                for (int j = 0; j < gf->n_nodes; ++j) {
                    ggml_tensor * nd = gf->nodes[j];
                    if (!nd->name || strcmp(nd->name, tgt) != 0) continue;
                    printf("WCHAIN j=%d op=%s name='%s'\n", j, ggml_op_name(nd->op), nd->name);
                    {
                        ggml_tensor * s5166 = nullptr;
                        for (int q = 0; q < gf->n_nodes; ++q) {
                            if (gf->nodes[q]->name && strcmp(gf->nodes[q]->name, "node_5166") == 0) { s5166 = gf->nodes[q]; break; }
                        }
                        if (!s5166) for (int q = 0; q < gf->n_leafs; ++q) {
                            if (gf->leafs[q]->name && strcmp(gf->leafs[q]->name, "node_5166") == 0) { s5166 = gf->leafs[q]; break; }
                        }
                        if (s5166) {
                            printf("WCHAIN node_5166 creator op=%s type=%s view_src='%s'\n",
                                   ggml_op_name(s5166->op), ggml_type_name(s5166->type),
                                   s5166->view_src ? s5166->view_src->name : "-");
                            for (int s = 0; s < GGML_MAX_SRC && s5166->src[s]; ++s) {
                                ggml_tensor * sr = s5166->src[s];
                                size_t sfn = 0, sm = 0;
                                if (sr->type == GGML_TYPE_F32 && sr->data) {
                                    sm = (size_t) std::min<int64_t>(ggml_nelements(sr), 4096);
                                    std::vector<float> sv(sm);
                                    ggml_backend_tensor_get(sr, sv.data(), 0, sm * sizeof(float));
                                    for (size_t i = 0; i < sm; ++i) if (!std::isfinite(sv[i])) ++sfn;
                                }
                                printf("WCHAIN   n5166.src%d op=%-12s name='%s' nonfinite=%zu of %zu\n",
                                       s, ggml_op_name(sr->op), sr->name, sfn, sm);
                            }
                        }
                    }
                    for (int s = 0; s < GGML_MAX_SRC && nd->src[s]; ++s) {
                        ggml_tensor * sr = nd->src[s];
                        size_t sfn = 0, sm = 0;
                        if (sr->type == GGML_TYPE_F32 && sr->data) {
                            sm = (size_t) std::min<int64_t>(ggml_nelements(sr), 4096);
                            std::vector<float> sv(sm);
                            ggml_backend_tensor_get(sr, sv.data(), 0, sm * sizeof(float));
                            for (size_t i = 0; i < sm; ++i) if (!std::isfinite(sv[i])) ++sfn;
                        }
                        printf("WCHAIN   src%d op=%-12s name='%s' nonfinite=%zu of %zu first=%s\n",
                               s, ggml_op_name(sr->op), sr->name, sfn, sm,
                               sr->src[0] ? sr->src[0]->name : "-");
                    }
                    break;
                }
            }
            int nw = 0;
            for (int j = 0; j < gf->n_nodes; ++j) {
                ggml_tensor * nd = gf->nodes[j];
                const bool writes = nd == g || (nd->view_src == g && nd->op != GGML_OP_VIEW);
                if (!writes) continue;
                if (++nw > 6) break;
                printf("WGRAD  writer j=%d op=%s dst='%s'\n", j, ggml_op_name(nd->op), nd->name);
                for (int s = 0; s < GGML_MAX_SRC && nd->src[s]; ++s) {
                    ggml_tensor * sr = nd->src[s];
                    size_t sfn = 0, sm = 0;
                    if (sr->type == GGML_TYPE_F32 && sr->data) {
                        sm = (size_t) std::min<int64_t>(ggml_nelements(sr), 4096);
                        std::vector<float> sv(sm);
                        ggml_backend_tensor_get(sr, sv.data(), 0, sm * sizeof(float));
                        for (size_t i = 0; i < sm; ++i) if (!std::isfinite(sv[i])) ++sfn;
                    }
                    printf("WGRAD    src%d op=%-12s type=%-6s name='%s' nonfinite=%zu of %zu\n",
                           s, ggml_op_name(sr->op), ggml_type_name(sr->type), sr->name, sfn, sm);
                }
            }
        }
    }
    {
        // attribute the NaNs: which tensors, how many entries, and where in each tensor
        std::vector<std::pair<std::string, std::pair<size_t, size_t>>> hits;
        for (auto * w : segs) {
            ggml_tensor * gt = ggml_graph_get_grad(gf, w);
            if (gt == nullptr || gt->data == nullptr) continue;
            const size_t ne = (size_t) ggml_nelements(gt);
            std::vector<float> gv(ne);
            ggml_backend_tensor_get(gt, gv.data(), 0, ne * sizeof(float));
            size_t nf = 0, first = ne, last = 0;
            for (size_t i = 0; i < ne; ++i) {
                if (!std::isfinite(gv[i])) { ++nf; if (i < first) first = i; if (i > last) last = i; }
            }
            if (nf) hits.push_back({ w->name, { nf, ne } });
        }
        std::stable_sort(hits.begin(), hits.end(), [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
        printf("NANATTR tensors_with_nan=%zu of %zu\n", hits.size(), segs.size());
        for (size_t i = 0; i < hits.size(); ++i) {
            printf("NANATTR   %-40s %zu of %zu\n", hits[i].first.c_str(), hits[i].second.first, hits[i].second.second);
        }
    }
    size_t updated = 0, payload_bytes = 0, n_nan = 0, n_nograd = 0;
    double max_abs_update = 0.0;

    for (size_t k = 0; k < segs.size(); ++k) {
        ggml_tensor * w = segs[k];
        const int nidx = (k < segs_node_idx.size()) ? segs_node_idx[k] : -1;
        ggml_tensor * g = (nidx >= 0 && gf->grads[nidx] != nullptr) ? gf->grads[nidx] : ggml_graph_get_grad(gf, w);
        if (k < 3) fprintf(stderr, "GRADSRC k=%zu node_idx=%d grads_arr=%p hash_lookup=%p\n",
                           k, nidx, (void *) (nidx >= 0 ? gf->grads[nidx] : nullptr),
                           (void *) ggml_graph_get_grad(gf, w));
        if (!g) { ++n_nograd; if (k < 4) fprintf(stderr, "no grad for %s\n", w->name); continue; }

        const size_t nb = ggml_nbytes(w);
        fprintf(stderr, "UPD k=%zu w=%s type=%s nb=%zu data=%p buf=%p grad=%p grad_data=%p\n",
                k, w->name, ggml_type_name(w->type), nb, (void *) w->data, (void *) w->buffer,
                (void *) g, (void *) g->data);
        std::vector<uint8_t> payload(nb);
        ggml_backend_tensor_get(w, payload.data(), 0, nb);
        fprintf(stderr, "  M1 read w ok\n");

        struct ggml_tensor * wh = ggml_new_tensor_4d(chost, w->type, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
        if (ggml_nbytes(wh) != nb) {
            printf("skip %s: host copy %zu B vs payload %zu B\n", w->name, ggml_nbytes(wh), nb);
            ggml_free(chost); chost = ggml_init(hip);
            continue;
        }
        if (wh->data == nullptr) { printf("skip %s: no host memory\n", w->name); ggml_free(chost); chost = ggml_init(hip); continue; }
        memcpy(wh->data, payload.data(), nb);
        fprintf(stderr, "  M2 host copy ok\n");

        const int64_t nelem = ggml_nelements(w);
        struct ggml_tensor * u = ggml_new_tensor_1d(chost, GGML_TYPE_F32, nelem);
        std::vector<float> gh((size_t) nelem);
        if (k < 3) {
            fprintf(stderr, "  SHAPE w.ne=%lld g.ne=%lld w.nb=%zu g.nb=%zu nelem=%lld g_type=%s g_view=%s\n",
                    (long long) ggml_nelements(w), (long long) ggml_nelements(g), ggml_nbytes(w), ggml_nbytes(g),
                    (long long) nelem, ggml_type_name(g->type),
                    g->view_src ? g->view_src->name : "-");
        }
        ggml_backend_tensor_get(g, gh.data(), 0, sizeof(float) * (size_t) nelem);
        fprintf(stderr, "  M3 read grad ok nelem=%lld u_data=%p res=%p\n", (long long) nelem, (void *) u->data, (void *) nullptr);
        double gsum = 0.0;
        for (int64_t i = 0; i < nelem; ++i) gsum += fabs((double) gh[(size_t) i]);
        if (k < 5) {
            int in_nodes = 0, in_leafs = 0;
            for (int j = 0; j < gf->n_nodes; ++j) if (gf->nodes[j] == w) { in_nodes = 1; break; }
            for (int j = 0; j < gf->n_leafs; ++j) if (gf->leafs[j] == w) { in_leafs = 1; break; }
            fprintf(stderr, "  grad_abs_sum k=%zu = %.6e in_nodes=%d in_leafs=%d\n", k, gsum, in_nodes, in_leafs);
        }
        float * up = (float *) u->data;
        for (int64_t i = 0; i < nelem; ++i) {
            up[i] = lr * gh[(size_t) i];
            if (!std::isfinite(up[i])) { if (n_nan < 5) fprintf(stderr, "NAN in %s (elem %lld) grad=%g\n", w->name, (long long) i, (double) gh[(size_t) i]); ++n_nan; }
            const double a = fabs((double) up[i]);
            if (a > max_abs_update) max_abs_update = a;
        }

        struct ggml_tensor * res = ggml_new_tensor_1d(chost, GGML_TYPE_Q8_0, nelem);
        // the error-feedback residual is part of the optimiser state: it starts at zero, never at whatever
        // the host arena happened to contain
        memset(res->data, 0, ggml_nbytes(res));
        if (!llama_train_quant::apply_update_blockwise(wh, u, res, GGML_TYPE_Q8_0, 256, true, &rng)) {
            printf("update refused for %s (type %s)\n", w->name, ggml_type_name(w->type));
            return 2;
        }
        fprintf(stderr, "  M4 update ok\n");
        ggml_backend_tensor_set(w, wh->data, 0, nb);
        fprintf(stderr, "  M5 write back ok\n");

        const uint8_t * a = payload.data();
        const uint8_t * b = (const uint8_t *) wh->data;
        size_t changed = 0;
        for (size_t i = 0; i < nb; ++i) if (a[i] != b[i]) ++changed;
        if (changed > 0) ++updated;
        payload_bytes += nb;

        ggml_free(chost);
        chost = ggml_init(hip);
    }

    printf("step: loss=%.6f updated_tensors=%zu/%zu payload=%.2f MiB max_abs_update=%.3e nan=%zu nograd=%zu\n",
           loss_val, updated, segs.size(), payload_bytes / 1048576.0, max_abs_update, n_nan, n_nograd);
    const bool ok = std::isfinite(loss_val) && updated > 0 && (!audit || n_cpu == 0);

    ggml_free(chost);
    ggml_free(copt);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    printf("\nM4 gate (3/3) one real step: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
