// M4 gate (1/3): ggml_graph_split — segment boundaries are what let a step fit in VRAM.
//
// Builds a three-segment chain, splits it, and proves: the split covers every node exactly once,
// no segment depends on a node that follows it, and executing the segments in order reproduces the
// whole-graph output bit for bit.

#include "ggml-impl.h"
#include <ggml.h>
#include <ggml-cpu.h>
#include <ggml-backend.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

static uint64_t g_state = 0x9E3779B97F4A7C15ULL;
static float frand(void) {
    g_state ^= g_state << 13; g_state ^= g_state >> 7; g_state ^= g_state << 17;
    return (float) ((g_state >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

static void fill(struct ggml_tensor * t) {
    float * p = (float *) t->data;
    for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = frand();
}

static struct ggml_cgraph * build(struct ggml_context * ctx, struct ggml_tensor ** x_out,
                                 struct ggml_tensor ** a_out, struct ggml_tensor ** b_out,
                                 struct ggml_tensor ** n1_out, struct ggml_tensor ** n2_out,
                                 struct ggml_tensor ** out) {
    const int64_t n = 64;
    struct ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);
    struct ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);
    struct ggml_tensor * w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);
    struct ggml_tensor * w3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);

    struct ggml_tensor * a = ggml_mul_mat(ctx, w1, x);        ggml_set_name(a, "seg_a");
    struct ggml_tensor * n1 = ggml_l2_norm(ctx, a, 1e-6f);    ggml_set_name(n1, "seg0_out");
    struct ggml_tensor * b = ggml_mul_mat(ctx, w2, n1);       ggml_set_name(b, "seg_b");
    struct ggml_tensor * n2 = ggml_l2_norm(ctx, b, 1e-6f);    ggml_set_name(n2, "seg1_out");
    struct ggml_tensor * c = ggml_mul_mat(ctx, w3, n2);       ggml_set_name(c, "seg_c");
    struct ggml_tensor * o = ggml_l2_norm(ctx, c, 1e-6f);     ggml_set_name(o, "seg2_out");

    struct ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, o);

    *x_out = x; *a_out = a; *b_out = b; *n1_out = n1; *n2_out = n2; *out = o;
    return g;
}

static int node_index(struct ggml_cgraph * g, const char * name) {
    for (int i = 0; i < g->n_nodes; ++i) if (strcmp(g->nodes[i]->name, name) == 0) return i;
    return -1;
}

int main(void) {
    int failures = 0;
    const int64_t n = 64;

    struct ggml_init_params ip = { 64ull * 1024 * 1024, NULL, /*no_alloc =*/ false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor *x, *a, *b, *n1, *n2, *out;
    struct ggml_cgraph * g = build(ctx, &x, &a, &b, &n1, &n2, &out);

    ggml_backend_t cpu = ggml_backend_cpu_init();

    // ---- reference: the whole graph in one pass ----
    fill(x);
    ggml_backend_graph_compute(cpu, g);
    const int64_t n_out = ggml_nelements(out);
    float * ref = (float *) malloc(sizeof(float) * (size_t) n_out);
    memcpy(ref, out->data, sizeof(float) * (size_t) n_out);

    // ---- split ----
    const char * names[2] = { "seg0_out", "seg1_out" };
    struct ggml_cgraph ** segs = NULL;
    const int n_seg = ggml_graph_split(ctx, g, names, 2, &segs);
    printf("split: n_seg=%d (expect 3), n_nodes=%d\n", n_seg, g->n_nodes);
    if (n_seg != 3) return 1;

    // 1. coverage: every node exactly once, in the original order
    int covered = 0, dup = 0, order_ok = 1, last = -1;
    for (int s = 0; s < n_seg; ++s) {
        for (int i = 0; i < segs[s]->n_nodes; ++i) {
            const int idx = node_index(g, segs[s]->nodes[i]->name);
            if (idx < 0) { dup = 1; }
            if (idx <= last) order_ok = 0;
            last = idx;
            ++covered;
        }
    }
    const int coverage_ok = (covered == g->n_nodes) && !dup && order_ok;
    printf("gate a: coverage=%d/%d no_duplicates=%d topological=%d -> %s\n",
           covered, g->n_nodes, !dup, order_ok, coverage_ok ? "PASS" : "FAIL");
    failures += !coverage_ok;

    // 2. no segment may consume a node produced after it
    int forward_refs = 0;
    for (int s = 0; s < n_seg; ++s) {
        for (int i = 0; i < segs[s]->n_leafs; ++i) {
            const int idx = node_index(g, segs[s]->leafs[i]->name);
            int produced_in = -1;
            for (int t = 0; t < n_seg; ++t) {
                for (int k = 0; k < segs[t]->n_nodes; ++k) {
                    if (segs[t]->nodes[k] == segs[s]->leafs[i]) { produced_in = t; break; }
                }
                if (produced_in >= 0) break;
            }
            if (produced_in >= s) { ++forward_refs; }
        }
    }
    printf("gate b: forward_references=%d -> %s\n", forward_refs, forward_refs == 0 ? "PASS" : "FAIL");
    failures += forward_refs != 0;

    // 3. segments in order reproduce the whole-graph output exactly
    fill(x);
    ggml_backend_graph_compute(cpu, segs[0]);
    memset(a->data, 0, ggml_nbytes(a));            // segment 0's interior, not a boundary
    ggml_backend_graph_compute(cpu, segs[1]);
    memset(n1->data, 0, ggml_nbytes(n1));          // everything segment 2 must not need
    memset(b->data,  0, ggml_nbytes(b));
    ggml_backend_graph_compute(cpu, segs[2]);

    int differing = 0;
    const float * got = (const float *) out->data;
    float max_abs = 0.0f;
    for (int64_t i = 0; i < n_out; ++i) {
        const float d = fabsf(got[i] - ref[i]);
        if (d != 0.0f) { ++differing; if (d > max_abs) max_abs = d; }
    }
    printf("gate c: segmented vs whole graph: differing=%d/%lld max_abs=%.3e -> %s\n",
           differing, (long long) n_out, max_abs, differing == 0 ? "PASS" : "FAIL");
    failures += differing != 0;

    // 4. malformed splits are refused rather than half-applied
    struct ggml_cgraph ** bad = NULL;
    const char * missing[2] = { "seg0_out", "no_such_node" };
    const char * wrong_order[2] = { "seg1_out", "seg0_out" };
    const char * at_end[1] = { "seg2_out" };
    const int r1 = ggml_graph_split(ctx, g, missing, 2, &bad);
    const int r2 = ggml_graph_split(ctx, g, wrong_order, 2, &bad);
    const int r3 = ggml_graph_split(ctx, g, at_end, 1, &bad);
    const int refusals_ok = (r1 == -1 && r2 == -1 && r3 == -1);
    printf("gate d: missing=%d out_of_order=%d boundary_at_end=%d -> %s\n",
           r1, r2, r3, refusals_ok ? "PASS" : "FAIL");
    failures += !refusals_ok;

    free(ref);
    ggml_backend_free(cpu);
    ggml_free(ctx);
    printf("\nM4 gate (1/3) graph split: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
