// Gradient engine for quantization-native training. See llama-train-grad.h for the contract.

#include "llama-train-grad.h"

#include "llama-batch.h"
#include "llama-vocab.h"
#include "llama-context.h"
#include "llama-graph.h"

#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#define NQP_CTX_BYTES (2048ull * 1024 * 1024)

struct llama_train_grad {
    llama_context * ctx = nullptr;
    llama_train_grad_params params = {};

    ggml_backend_t backend = nullptr;

    std::vector<struct ggml_tensor *> trainable;
    std::vector<size_t>               off;
    std::vector<size_t>               numel;

    std::vector<float> grad;
    std::vector<float> stage;
    std::vector<float> logits_host;

    // the driver-owned graph
    struct llm_graph_result * res     = nullptr;
    struct ggml_cgraph      * gf      = nullptr;
    struct ggml_context     * copt    = nullptr;
    ggml_backend_buffer_t     buf     = nullptr;
    struct ggml_tensor      * gout    = nullptr;
    struct ggml_tensor      * mul     = nullptr;
    struct ggml_tensor      * loss    = nullptr;
    struct ggml_tensor      * logits  = nullptr;
    struct ggml_tensor      * tokens  = nullptr;
    const llama_ubatch      * ubatch  = nullptr;

    int64_t n_nodes_fwd    = 0;
    int64_t n_tokens_built = -1;
    std::vector<llama_token> tokens_built;
    bool    built          = false;

    int64_t n_nonfinite = 0;
    int64_t n_touched    = 0;
    int64_t n_seen       = 0;
    double  max_abs      = 0.0;
};

static bool tensor_to_host(struct ggml_tensor * t, float * dst) {
    if (t == nullptr || dst == nullptr) {
        return false;
    }
    if (t->type != GGML_TYPE_F32) {
        LLAMA_LOG_ERROR("%s: gradient of '%s' is %s, expected F32\n", __func__, t->name,
                        ggml_type_name(t->type));
        return false;
    }
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, dst, 0, ggml_nbytes(t));
        return true;
    }
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                float * row = dst + (((i3 * t->ne[2] + i2) * t->ne[1] + i1) * t->ne[0]);
                const size_t o = i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                ggml_backend_tensor_get(t, row, o, t->ne[0] * sizeof(float));
            }
        }
    }
    return true;
}

static void unflag_all(const std::vector<struct ggml_tensor *> & trainable) {
    for (auto * w : trainable) {
        w->flags &= ~GGML_TENSOR_FLAG_PARAM;
    }
}

struct llama_train_grad * llama_train_grad_init(struct llama_context * ctx, const llama_train_grad_params * p) {
    if (!ctx || !p) {
        return nullptr;
    }
    auto * g = new llama_train_grad();
    g->ctx    = ctx;
    g->params = *p;

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(
        g->params.cpu_only ? GGML_BACKEND_DEVICE_TYPE_CPU : GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        LLAMA_LOG_ERROR("%s: no %s backend registered\n", __func__, g->params.cpu_only ? "CPU" : "GPU");
        delete g;
        return nullptr;
    }
    g->backend = ggml_backend_dev_init(dev, nullptr);
    if (!g->backend) {
        LLAMA_LOG_ERROR("%s: could not initialise the backend\n", __func__);
        delete g;
        return nullptr;
    }
    if (g->params.cpu_only) {
        auto set_threads = (ggml_backend_set_n_threads_t)
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                              "ggml_backend_cpu_set_n_threads");
        if (set_threads && g->params.n_threads > 0) {
            set_threads(g->backend, (int) g->params.n_threads);
        }
    }

    ctx->opt_collect_trainable(g->trainable);
    if (g->trainable.empty()) {
        LLAMA_LOG_ERROR("%s: no trainable tensors\n", __func__);
        delete g;
        return nullptr;
    }
    size_t total = 0;
    for (auto * t : g->trainable) {
        g->off.push_back(total);
        g->numel.push_back((size_t) ggml_nelements(t));
        total += (size_t) ggml_nelements(t);
    }
    LLAMA_LOG_INFO("%s: %zu trainable tensors, %zu elements (%.2f MiB of host F32 gradients)\n",
                   __func__, g->trainable.size(), total, total * sizeof(float) / (1024.0 * 1024.0));
    return g;
}

void llama_train_grad_free(struct llama_train_grad * g) {
    if (!g) {
        return;
    }
    unflag_all(g->trainable);
    if (g->buf) {
        ggml_backend_buffer_free(g->buf);
        g->buf = nullptr;
    }
    // g->copt is the graph context handed out by g->res->get_ctx(); deleting the result frees it.
    // Freeing it here as well is a double free at teardown ("free(): double free detected in
    // tcache 2"). The rebuild path above already relies on the result owning it.
    g->copt = nullptr;
    if (g->res) {
        g->ctx->opt_free_graph_own(g->res);
        g->res = nullptr;
    }
    if (g->backend) {
        ggml_backend_free(g->backend);
    }
    delete g;
}

// Build the model's graph in our own context, append the loss, expand the backward and allocate the
// lot in one call.
static bool build(struct llama_train_grad * g, const struct llama_batch * batch) {
    const int64_t max_nodes = 65536;
    // flag the parameters before the graph is built so ggml visits them as parameter nodes in the
    // forward position it expects (a parameter appended after its consumers gets no gradient)
    for (auto * w : g->trainable) {
        if (w->view_src == nullptr && w->op == GGML_OP_NONE) {
            w->flags |= GGML_TENSOR_FLAG_PARAM;
        }
    }
    if (!g->ctx->opt_build_graph_own(*batch, max_nodes, &g->res, &g->gf, &g->tokens, &g->logits,
                                     &g->ubatch)) {
        LLAMA_LOG_ERROR("%s: could not build the training graph\n", __func__);
        return false;
    }
    g->logits = g->res->get_logits();
    g->copt   = g->res->get_ctx();
    if (!ggml_graph_alloc_grads(g->gf)) {
        LLAMA_LOG_ERROR("%s: could not allocate the grads arrays\n", __func__);
        return false;
    }

    // the forward part ends here; the segment path slices only these nodes
    g->n_nodes_fwd = ggml_graph_n_nodes(g->gf);

    if (!g->params.whole_backward) {
        // segment mode: only the forward graph is allocated, one segment's backward at a time
        ggml_backend_buffer_type_t buft0 = ggml_backend_cpu_buffer_type();
        g->buf = ggml_backend_alloc_ctx_tensors_from_buft(g->copt, buft0);
        if (!g->buf) {
            LLAMA_LOG_ERROR("%s: could not allocate the forward graph\n", __func__);
            return false;
        }
        g->n_tokens_built = (int64_t) batch->n_tokens;
        g->built          = true;
        LLAMA_LOG_INFO("%s: forward graph %d nodes, %.2f MiB\n", __func__,
                       ggml_graph_n_nodes(g->gf),
                       ggml_backend_buffer_get_size(g->buf) / (1024.0 * 1024.0));
        return true;
    }

    g->gout = ggml_new_tensor(g->copt, GGML_TYPE_F32, GGML_MAX_DIMS, g->logits->ne);
    ggml_set_name(g->gout, "nqp_gout");
    ggml_graph_append_leaf(g->gf, g->gout);

    for (auto * w : g->trainable) {
        if (w->view_src != nullptr || w->op != GGML_OP_NONE) {
            LLAMA_LOG_ERROR("%s: '%s' is not a plain weight\n", __func__, w->name);
            continue;
        }
        if (!ggml_graph_has_tensor(g->gf, w)) {
            LLAMA_LOG_ERROR("%s: '%s' is not in the graph\n", __func__, w->name);
        }
    }

    g->mul  = ggml_mul(g->copt, g->logits, g->gout);
    g->loss = ggml_sum(g->copt, g->mul);
    ggml_set_name(g->mul,  "nqp_mul");
    ggml_set_name(g->loss, "nqp_loss");
    ggml_set_loss(g->loss);
    if (!ggml_graph_append_node(g->gf, g->mul) || !ggml_graph_append_node(g->gf, g->loss)) {
        LLAMA_LOG_ERROR("%s: could not append the loss\n", __func__);
        return false;
    }

    ggml_build_backward_expand(g->copt, g->gf, nullptr);

    for (int i = 0; i < ggml_graph_n_nodes(g->gf); ++i) {
        struct ggml_tensor * acc = ggml_graph_get_grad_acc(g->gf, ggml_graph_node(g->gf, i));
        if (acc && !ggml_graph_has_tensor(g->gf, acc)) {
            ggml_graph_append_leaf(g->gf, acc);
        }
    }

    ggml_backend_buffer_type_t buft = g->params.cpu_only
        ? ggml_backend_cpu_buffer_type()
        : ggml_backend_get_default_buffer_type(g->backend);
    {
        // report what the graph needs, so an allocation failure is a number and not a mystery
        size_t need = 0, n_t = 0, n_grad = 0;
        for (struct ggml_tensor * t = ggml_get_first_tensor(g->copt); t; t = ggml_get_next_tensor(g->copt, t)) {
            if (t->data != nullptr || t->view_src != nullptr) {
                continue;
            }
            need += ggml_nbytes(t);
            ++n_t;
            if (t->type == GGML_TYPE_F32 && ggml_graph_has_tensor(g->gf, t)) {
                ++n_grad;
            }
        }
        LLAMA_LOG_INFO("%s: %zu fresh tensors need %.2f MiB (of which %zu are graph nodes)\n",
                       __func__, n_t, need / (1024.0 * 1024.0), n_grad);
    }
    g->buf = ggml_backend_alloc_ctx_tensors_from_buft(g->copt, buft);
    if (!g->buf) {
        LLAMA_LOG_ERROR("%s: could not allocate the graph (%zu nodes)\n", __func__,
                        (size_t) ggml_graph_n_nodes(g->gf));
        return false;
    }
    g->n_tokens_built = (int64_t) batch->n_tokens;
    g->built          = true;
    LLAMA_LOG_INFO("%s: graph %d nodes, %.2f MiB buffer\n", __func__,
                   ggml_graph_n_nodes(g->gf),
                   ggml_backend_buffer_get_size(g->buf) / (1024.0 * 1024.0));
    return true;
}

bool llama_train_grad_forward(struct llama_train_grad * g, const struct llama_batch * batch) {
    if (!g || !batch) {
        return false;
    }
    std::vector<llama_token> want(batch->token, batch->token + batch->n_tokens);
    bool same = g->built && g->n_tokens_built == (int64_t) batch->n_tokens &&
                g->tokens_built == want;
    if (!same) {
        if (g->built) {
            unflag_all(g->trainable);
            ggml_backend_buffer_free(g->buf);
            g->buf = nullptr;
            g->ctx->opt_free_graph_own(g->res);
            g->res   = nullptr;
            g->built = false;
        }
        if (!build(g, batch)) {
            return false;
        }
        g->tokens_built = want;
    }
    g->res->set_inputs(g->ubatch);

    ggml_graph_reset(g->gf);
    if (!g->ctx->opt_compute(g->gf)) {
        LLAMA_LOG_ERROR("%s: forward compute failed\n", __func__);
        return false;
    }

    if (g->params.verbose || true) {
        LLAMA_LOG_INFO("%s: logits '%s' ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] type=%s "
                       "contiguous=%d nbytes=%zu\n", __func__, g->logits->name,
                       (long long) g->logits->ne[0], (long long) g->logits->ne[1],
                       (long long) g->logits->ne[2], (long long) g->logits->ne[3],
                       g->logits->nb[0], g->logits->nb[1], g->logits->nb[2], g->logits->nb[3],
                       ggml_type_name(g->logits->type), (int) ggml_is_contiguous(g->logits),
                       ggml_nbytes(g->logits));
    }
    g->logits_host.resize((size_t) ggml_nelements(g->logits));
    if (!tensor_to_host(g->logits, g->logits_host.data())) {
        return false;
    }
    if (g->params.verbose) {
        LLAMA_LOG_INFO("%s: forward %d nodes, logits %zu\n", __func__, ggml_graph_n_nodes(g->gf),
                       g->logits_host.size());
    }
    return true;
}

const float * llama_train_grad_logits(struct llama_train_grad * g, size_t * n) {
    if (!g) return nullptr;
    if (n) *n = g->logits_host.size();
    return g->logits_host.data();
}


// ---------------------------------------------------------------------------
// segment backward: the same VJP, expanded one virtual-layer segment at a time so that only one
// segment's accumulators exist at any moment (a whole-model backward needs ~98 GiB at seq 256)
// ---------------------------------------------------------------------------

static bool segment_backward(struct llama_train_grad * g, const float * dlogits, size_t n_dlogits,
                             bool verbose) {
    if (!g->built || !dlogits) {
        return false;
    }
    const size_t n_logits = (size_t) ggml_nelements(g->res->get_logits());
    if (n_dlogits != n_logits) {
        LLAMA_LOG_ERROR("%s: dlogits has %zu elements, logits have %zu\n", __func__, n_dlogits, n_logits);
        return false;
    }
    if (g->grad.empty()) {
        g->grad.assign(g->off.back() + g->numel.back(), 0.0f);
        LLAMA_LOG_INFO("%s: host gradient buffer %.2f MiB\n", __func__,
                       g->grad.size() * sizeof(float) / (1024.0 * 1024.0));
    }

    struct ggml_cgraph * full = g->gf;
    struct ggml_tensor * logits = g->res->get_logits();
    const int n_nodes = (int) g->n_nodes_fwd;

    // boundaries: every virtual layer ends at its l_out-<il> node, the head is the rest
    std::vector<int> cuts;
    for (int i = 0; i < n_nodes; ++i) {
        if (strncmp(ggml_graph_node(full, i)->name, "l_out-", 6) == 0) {
            cuts.push_back(i);
        }
    }
    if (cuts.empty()) {
        LLAMA_LOG_ERROR("%s: no layer boundaries in the graph\n", __func__);
        return false;
    }

    std::vector<float> upstream((size_t) ggml_nelements(logits));
    memcpy(upstream.data(), dlogits, upstream.size() * sizeof(float));

    const int n_seg = (int) cuts.size() + 1;
    for (int seg = n_seg - 1; seg >= 0; --seg) {
        const int i1 = seg == (int) cuts.size() ? n_nodes - 1 : cuts[seg];
        const int i0 = seg == 0 ? 0 : cuts[seg - 1] + 1;

        struct ggml_tensor * seg_out = ggml_graph_node(full, i1);
        struct ggml_tensor * seg_in  = seg == 0 ? nullptr : ggml_graph_node(full, cuts[seg - 1]);

        struct ggml_init_params ip = { (size_t) (256ull * 1024 * 1024), nullptr, true };
        struct ggml_context * copt = ggml_init(ip);
        if (!copt) {
            return false;
        }
        struct ggml_cgraph * sg = ggml_new_graph_custom(copt, (i1 - i0 + 1) * 64 + 16384, true);

        struct ggml_tensor * gout = ggml_new_tensor(copt, GGML_TYPE_F32, GGML_MAX_DIMS, seg_out->ne);
        ggml_set_name(gout, "seg_gout");
        ggml_graph_append_leaf(sg, gout);

        std::vector<struct ggml_tensor *> flagged;
        // the segment input is a parameter of this segment: its gradient is what the previous
        // segment needs, and nothing else in the graph computes it
        if (seg_in) {
            seg_in->flags |= GGML_TENSOR_FLAG_PARAM;
            flagged.push_back(seg_in);
            if (!ggml_graph_append_node(sg, seg_in)) {
                LLAMA_LOG_WARN("%s: seg %d: could not add the input node\n", __func__, seg);
            }
        }
        for (int i = i0; i <= i1; ++i) {
            struct ggml_tensor * node = ggml_graph_node(full, i);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                struct ggml_tensor * src = node->src[j];
                if (!src || src->op != GGML_OP_NONE || src->view_src != nullptr) {
                    continue;
                }
                bool trainable = false;
                for (size_t k = 0; k < g->trainable.size(); ++k) {
                    if (g->trainable[k] == src) { trainable = true; break; }
                }
                if (!trainable) {
                    continue;
                }
                if (ggml_graph_has_tensor(sg, src)) {
                    if (!(src->flags & GGML_TENSOR_FLAG_PARAM)) {
                        src->flags |= GGML_TENSOR_FLAG_PARAM;
                        flagged.push_back(src);
                    }
                    continue;
                }
                if (!ggml_graph_append_node(sg, src)) {
                    // already visited as something else; promoting keeps it a node
                    if (!ggml_graph_promote_leaf(sg, src)) {
                        LLAMA_LOG_WARN("%s: seg %d: weight '%s' stays a leaf\n", __func__, seg, src->name);
                        continue;
                    }
                }
                src->flags |= GGML_TENSOR_FLAG_PARAM;
                flagged.push_back(src);
            }
        }

        for (int i = i0; i <= i1; ++i) {
            struct ggml_tensor * node = ggml_graph_node(full, i);
            if (ggml_graph_has_tensor(sg, node)) {
                // a weight that the full graph already visits as a node was added as a parameter
                continue;
            }
            if (!ggml_graph_append_node(sg, node)) {
                LLAMA_LOG_ERROR("%s: seg %d: node %d ('%s') does not fit\n", __func__, seg, i, node->name);
                return false;
            }
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                struct ggml_tensor * src = node->src[j];
                if (src && !ggml_graph_has_tensor(sg, src)) {
                    ggml_graph_append_leaf(sg, src);
                }
            }
        }

        struct ggml_tensor * mul  = ggml_mul(copt, seg_out, gout);
        struct ggml_tensor * loss = ggml_sum(copt, mul);
        ggml_set_loss(loss);
        if (!ggml_graph_append_node(sg, mul) || !ggml_graph_append_node(sg, loss)) {
            ggml_free(copt);
            return false;
        }
        if (flagged.empty()) {
            seg_out->flags |= GGML_TENSOR_FLAG_PARAM;
            flagged.push_back(seg_out);
        }

        ggml_build_backward_expand(copt, sg, nullptr);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(copt, ggml_backend_cpu_buffer_type());
        if (!buf) {
            LLAMA_LOG_ERROR("%s: seg %d: could not allocate the segment graph\n", __func__, seg);
            ggml_free(copt);
            return false;
        }
        ggml_graph_reset(sg);
        ggml_backend_tensor_set(gout, upstream.data(), 0, ggml_nbytes(gout));

        const enum ggml_status st = ggml_backend_graph_compute(g->backend, sg);
        if (st != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: seg %d: compute returned %d\n", __func__, seg, (int) st);
            for (auto * t : flagged) t->flags &= ~GGML_TENSOR_FLAG_PARAM;
            ggml_backend_buffer_free(buf);
            ggml_free(copt);
            return false;
        }

        for (auto * w : flagged) {
            bool trainable = false;
            size_t k = 0;
            for (; k < g->trainable.size(); ++k) {
                if (g->trainable[k] == w) { trainable = true; break; }
            }
            if (!trainable) {
                continue;
            }
            struct ggml_tensor * gt = ggml_graph_get_grad(sg, w);
            if (!gt) {
                continue;
            }
            const size_t n = g->numel[k];
            if ((size_t) ggml_nelements(gt) != n && g->params.verbose) {
                LLAMA_LOG_WARN("%s: '%s' grad ne=[%lld,%lld,%lld,%lld] but the weight has %zu elements\n",
                               __func__, w->name, (long long) gt->ne[0], (long long) gt->ne[1],
                               (long long) gt->ne[2], (long long) gt->ne[3], n);
            }
            g->stage.resize(n);
            if (!tensor_to_host(gt, g->stage.data())) {
                for (auto * t : flagged) t->flags &= ~GGML_TENSOR_FLAG_PARAM;
                ggml_backend_buffer_free(buf);
                ggml_free(copt);
                return false;
            }
            float * dst = g->grad.data() + g->off[k];
            ++g->n_touched;
            for (size_t i = 0; i < n; ++i) {
                const float v = g->stage[i];
                dst[i] += v;
                if (!std::isfinite(v)) {
                    ++g->n_nonfinite;
                } else if (std::fabs(v) > g->max_abs) {
                    g->max_abs = std::fabs(v);
                }
            }
        }

        if (seg_in) {
            struct ggml_tensor * gin = ggml_graph_get_grad(sg, seg_in);
            if (!gin) {
                LLAMA_LOG_ERROR("%s: seg %d: no gradient for the segment input '%s'\n", __func__, seg,
                                seg_in->name);
                for (auto * t : flagged) t->flags &= ~GGML_TENSOR_FLAG_PARAM;
                ggml_backend_buffer_free(buf);
                ggml_free(copt);
                return false;
            }
            upstream.resize((size_t) ggml_nelements(seg_in));
            if (!tensor_to_host(gin, upstream.data())) {
                for (auto * t : flagged) t->flags &= ~GGML_TENSOR_FLAG_PARAM;
                ggml_backend_buffer_free(buf);
                ggml_free(copt);
                return false;
            }
        }

        if (verbose) {
            LLAMA_LOG_INFO("%s: seg %3d/%d nodes[%d,%d] out='%s' nonfinite=%lld max_abs=%.3e\n",
                           __func__, seg, n_seg - 1, i0, i1, seg_out->name, (long long) g->n_nonfinite,
                           g->max_abs);
        }
        for (auto * t : flagged) {
            t->flags &= ~GGML_TENSOR_FLAG_PARAM;
        }
        ggml_backend_buffer_free(buf);
        ggml_free(copt);
    }
    g->n_seen = (int64_t) g->trainable.size();
    return true;
}

bool llama_train_grad_backward_segmented(struct llama_train_grad * g, const float * dlogits,
                                         size_t n_dlogits) {
    return g && segment_backward(g, dlogits, n_dlogits, g->params.verbose);
}

bool llama_train_grad_backward(struct llama_train_grad * g, const float * dlogits, size_t n_dlogits) {
    if (!g || !g->built || !dlogits) {
        return false;
    }
    const size_t n_logits = (size_t) ggml_nelements(g->logits);
    if (n_dlogits != n_logits) {
        LLAMA_LOG_ERROR("%s: dlogits has %zu elements, logits have %zu\n", __func__, n_dlogits, n_logits);
        return false;
    }
    if (g->grad.empty()) {
        g->grad.assign(g->off.back() + g->numel.back(), 0.0f);
        LLAMA_LOG_INFO("%s: host gradient buffer %.2f MiB\n", __func__,
                       g->grad.size() * sizeof(float) / (1024.0 * 1024.0));
    }

    // reset zeroes every accumulator and seeds the loss gradient with 1, which is what the loss
    // <logits, dlogits> needs: its gradient with respect to the logits is exactly dlogits
    ggml_graph_reset(g->gf);
    ggml_backend_tensor_set(g->gout, dlogits, 0, ggml_nbytes(g->gout));

    if (!g->ctx->opt_compute(g->gf)) {
        LLAMA_LOG_ERROR("%s: backward compute failed\n", __func__);
        return false;
    }

    int64_t touched = 0;
    for (size_t k = 0; k < g->trainable.size(); ++k) {
        struct ggml_tensor * w  = g->trainable[k];
        struct ggml_tensor * gt = ggml_graph_get_grad(g->gf, w);
        if (!gt) {
            continue;
        }
        const size_t n = g->numel[k];
        g->stage.resize(n);
        if (!tensor_to_host(gt, g->stage.data())) {
            return false;
        }
        float * dst = g->grad.data() + g->off[k];
        ++touched;
        for (size_t i = 0; i < n; ++i) {
            const float v = g->stage[i];
            dst[i] += v;
            if (!std::isfinite(v)) {
                ++g->n_nonfinite;
            } else if (std::fabs(v) > g->max_abs) {
                g->max_abs = std::fabs(v);
            }
        }
    }
    g->n_touched = touched;
    g->n_seen    = (int64_t) g->trainable.size();
    if (g->params.verbose) {
        LLAMA_LOG_INFO("%s: backward read %lld/%zu tensors, nonfinite=%lld max_abs=%.3e\n", __func__,
                       (long long) touched, g->trainable.size(), (long long) g->n_nonfinite, g->max_abs);
    }
    return true;
}

void llama_train_grad_zero_grads(struct llama_train_grad * g) {
    if (!g) return;
    std::fill(g->grad.begin(), g->grad.end(), 0.0f);
    g->n_nonfinite = 0;
    g->max_abs     = 0.0;
    g->n_touched   = 0;
}

void llama_train_grad_free_grads(struct llama_train_grad * g) {
    if (!g) return;
    std::vector<float>().swap(g->grad);
}

float * llama_train_grad_grad(struct llama_train_grad * g, struct ggml_tensor * w) {
    if (!g || g->grad.empty()) return nullptr;
    for (size_t k = 0; k < g->trainable.size(); ++k) {
        if (g->trainable[k] == w) {
            return g->grad.data() + g->off[k];
        }
    }
    return nullptr;
}

int64_t llama_train_grad_offset(const struct llama_train_grad * g, struct ggml_tensor * w) {
    if (!g) return -1;
    for (size_t k = 0; k < g->trainable.size(); ++k) {
        if (g->trainable[k] == w) {
            return (int64_t) g->off[k];
        }
    }
    return -1;
}

int64_t llama_train_grad_n_trainable(const struct llama_train_grad * g) {
    return g ? (int64_t) g->trainable.size() : 0;
}

struct ggml_tensor * llama_train_grad_trainable(const struct llama_train_grad * g, int64_t i) {
    if (!g || i < 0 || i >= (int64_t) g->trainable.size()) return nullptr;
    return g->trainable[i];
}

int64_t llama_train_grad_n_segments(const struct llama_train_grad * g) {
    return g ? 1 : 0;
}

int64_t llama_train_grad_n_elems(const struct llama_train_grad * g) {
    return g && !g->grad.empty() ? (int64_t) g->grad.size() : 0;
}

int64_t llama_train_grad_n_nonfinite(const struct llama_train_grad * g) {
    return g ? g->n_nonfinite : 0;
}

int64_t llama_train_grad_n_touched(const struct llama_train_grad * g) {
    return g ? g->n_touched : 0;
}

int64_t llama_train_grad_n_tensors(const struct llama_train_grad * g) {
    return g ? g->n_seen : 0;
}

double llama_train_grad_max_abs(const struct llama_train_grad * g) {
    return g ? g->max_abs : 0.0;
}
