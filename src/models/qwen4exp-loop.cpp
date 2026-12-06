#include "models.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <list>
#include <set>

int llama_model_qwen4exp_loop::layer_phys(int il) const {
    if (!has_loop) {
        return il;
    }
    if (il < n_phys)           { return il; }
    if (il < (int) n_slot_mtp) { return core_start + (il - n_phys) % (core_end - core_start); }
    return n_phys + (il - n_slot_mtp);
}

void llama_model_qwen4exp_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen4exp::load_arch_hparams(ml);

    n_phys = hparams.n_layer();

    // the sidecar may carry the loop; the command line overrides it
    uint32_t start  = 0;
    uint32_t end    = 0;
    uint32_t passes = 1;
    ml.get_key(LLM_KV_LOOP_START, start,  false);
    ml.get_key(LLM_KV_LOOP_END,   end,    false);
    ml.get_key(LLM_KV_LOOP_COUNT, passes, false);

    if (params.loop_start  >= 0) { start  = (uint32_t) params.loop_start; }
    if (params.loop_end    >= 0) { end    = (uint32_t) params.loop_end;   }
    if (params.loop_passes >= 0) { passes = (uint32_t) params.loop_passes; }

    if (params.loop_adapter) {
        adapter_path = params.loop_adapter;
    }

    if (passes <= 1) {
        // one pass is the stock model: no slot is repeated and the adapter, if attached, is inert
        return;
    }

    if (start == 0 && end == 0) {
        throw std::runtime_error("qwen4exp loop: --loop-passes needs --loop-start and --loop-end");
    }
    if (start >= end || end > (uint32_t) n_phys) {
        throw std::runtime_error(format("qwen4exp loop: invalid core [%u, %u) for %d layers",
                start, end, n_phys));
    }
    if (hparams.n_layer_nextn > 1) {
        throw std::runtime_error(format("qwen4exp loop: %u MTP blocks are not supported", hparams.n_layer_nextn));
    }

    core_start = start;
    core_end   = end;
    n_passes   = passes;
    has_loop   = true;

    const uint32_t span   = core_end - core_start;
    const uint32_t n_slot = n_phys + (passes - 1)*span;
    if (n_slot + hparams.n_layer_nextn > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("qwen4exp loop: %u cache slots exceed the maximum of %d",
                n_slot + hparams.n_layer_nextn, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() sizes the layers and the memory.
    // the MTP slots copy from [n_phys, ...), so they are filled first: the loop-slot
    // copies would overwrite those source indices otherwise
    n_slot_mtp          = n_slot;
    hparams.n_layer_all = n_slot + hparams.n_layer_nextn;
    auto copy_slot = [&](int il, int p) {
        hparams.n_head_arr[il]           = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]        = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]             = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]         = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il]    = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]          = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]         = hparams.is_recr_impl[p];
        hparams.is_indexer_full_impl[il] = hparams.is_indexer_full_impl[p];
        hparams.rope_pattern[il]         = hparams.rope_pattern[p];
        hparams.dsv4_compress_ratios[il] = hparams.dsv4_compress_ratios[p];
    };
    for (int il = n_slot_mtp; il < (int) hparams.n_layer_all; ++il) {
        copy_slot(il, layer_phys(il));
    }
    for (int il = n_phys; il < n_slot_mtp; ++il) {
        copy_slot(il, layer_phys(il));
    }

    LLAMA_LOG_INFO("%s: loop core [%u, %u) x %u passes -> %u cache slots over %d physical layers\n",
            __func__, core_start, core_end, n_passes, n_slot, n_phys);
}

void llama_model_qwen4exp_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen4exp::load_arch_tensors(ml);
}

void llama_model_qwen4exp_loop::post_arch_tensors(llama_model_loader &) {
    // the loop slots share the physical weights, see llama_model_qwen4exp::load_arch_tensors
    if (adapter_path.empty()) {
        if (has_loop) {
            LLAMA_LOG_WARN("%s: loop without --loop-adapter, the core runs without the recurrence weights\n", __func__);
        }
        return;
    }

    // let the gguf reader build the context and load the data, it owns both afterwards
    gguf_init_params gp = { /*.no_alloc =*/ false, /*.ctx =*/ &adapter_ctx };
    gguf_context * gctx = gguf_init_from_file(adapter_path.c_str(), gp);
    if (!gctx || !adapter_ctx) {
        throw std::runtime_error(format("%s: failed to open loop adapter '%s'", __func__, adapter_path.c_str()));
    }

    auto fail = [&](const std::string & what) {
        gguf_free(gctx);
        ggml_free(adapter_ctx);
        adapter_ctx = nullptr;
        throw std::runtime_error(format("%s: loop adapter '%s' %s", __func__, adapter_path.c_str(), what.c_str()));
    };

    auto get_u32 = [&](const char * key, uint32_t & out) {
        const int id = gguf_find_key(gctx, key);
        if (id < 0 || gguf_get_kv_type(gctx, id) != GGUF_TYPE_UINT32) {
            return false;
        }
        out = gguf_get_val_u32(gctx, id);
        return true;
    };

    const int arch_id = gguf_find_key(gctx, "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gctx, arch_id) != GGUF_TYPE_STRING) {
        fail("has no general.architecture");
    }
    if (strcmp(gguf_get_val_str(gctx, arch_id), "qwen4exp") != 0) {
        fail("is not a qwen4exp adapter");
    }

    uint32_t a_start = 0, a_end = 0, a_pass = 1, a_hc = 0, a_embd = 0;
    if (!get_u32("loop.start", a_start) || !get_u32("loop.end", a_end) || !get_u32("loop.count", a_pass)) {
        fail("has no loop.start/loop.end/loop.count");
    }
    get_u32("loop.hc_count",    a_hc);
    get_u32("loop.hidden_size", a_embd);

    if (a_hc   && a_hc   != hparams.dsv4_hc_mult) { fail("was trained for a different hyper-connection count"); }
    if (a_embd && a_embd != hparams.n_embd)       { fail("was trained for a different hidden size"); }
    if (has_loop && (a_start != core_start || a_end != core_end)) {
        fail("core does not match --loop-start/--loop-end");
    }
    if (has_loop && a_pass < n_passes) {
        fail("has fewer trained passes than --loop-passes");
    }

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    if (n_tensors <= 0) {
        fail("holds no tensors");
    }
    uint32_t declared = 0;
    if (get_u32("loop.tensor_count", declared) && (int64_t) declared != n_tensors) {
        fail("tensor count does not match its metadata");
    }

    for (const char * must : { "loop.entry.entry_a", "loop.entry.entry_b" }) {
        if (gguf_find_tensor(gctx, must) < 0) {
            fail(std::string("has no ") + must);
        }
    }
    for (uint32_t il = a_start; il < a_end; ++il) {
        const std::string prefix = "loop.blk." + std::to_string(il) + ".";
        bool found = false;
        for (int64_t i = 0; i < n_tensors && !found; ++i) {
            found = strncmp(gguf_get_tensor_name(gctx, i), prefix.c_str(), prefix.size()) == 0;
        }
        if (!found) {
            fail(format("has no tensors for core layer %u", il));
        }
    }

    size_t total = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = ggml_get_tensor(adapter_ctx, gguf_get_tensor_name(gctx, i));
        if (!t) {
            fail(format("cannot map tensor %s", gguf_get_tensor_name(gctx, i)));
        }
        adapter_tensors[gguf_get_tensor_name(gctx, i)] = t;
        total += ggml_nbytes(t);
    }

    if (!has_loop) {
        // attached but inert: remember the core the sidecar describes
        core_start = a_start;
        core_end   = a_end;
    }

    LLAMA_LOG_INFO("%s: loop adapter loaded: %d tensors, %.2f MiB, core [%u, %u) x %u, passes %u\n",
            __func__, (int) n_tensors, total/1024.0/1024.0, a_start, a_end, a_pass, n_passes);

    build_loop_ops(gctx, fail);

    gguf_free(gctx);
}

// fold one row of base + pass-slot + rem-slot gate values into out
static void qwen4exp_loop_fold_gate(const float * base, const float * pass, const float * rem,
        int64_t n, int pi, int ri, bool do_tanh, float * out) {
    for (int64_t i = 0; i < n; ++i) {
        float v = base ? base[i] : 0.0f;
        if (pass && pi >= 0) { v += pass[(int64_t) pi*n + i]; }
        if (rem  && ri >= 0) { v += rem [(int64_t) ri*n + i]; }
        out[i] = do_tanh ? std::tanh(v) : v;
    }
}

static bool qwen4exp_loop_all_zero(const ggml_tensor * t) {
    const float * d = (const float *) ggml_get_data(t);
    const int64_t n = ggml_nelements(t);
    for (int64_t i = 0; i < n; ++i) {
        if (d[i] != 0.0f) {
            return false;
        }
    }
    return true;
}

void llama_model_qwen4exp_loop::build_loop_ops(gguf_context * gctx,
        const std::function<void(const std::string &)> & fail) {
    if (!has_loop || n_passes <= 1) {
        // the sidecar stays validated and inert, the graph never reads it
        return;
    }

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t n_embd = hparams.n_embd;
    const int64_t hcd    = hc * n_embd;

    auto get_str  = [&](const char * key, std::string & out) {
        const int id = gguf_find_key(gctx, key);
        if (id < 0 || gguf_get_kv_type(gctx, id) != GGUF_TYPE_STRING) { return false; }
        out = gguf_get_val_str(gctx, id);
        return true;
    };
    auto get_bool = [&](const char * key, bool & out) {
        const int id = gguf_find_key(gctx, key);
        if (id < 0 || gguf_get_kv_type(gctx, id) != GGUF_TYPE_BOOL) { return false; }
        out = gguf_get_val_bool(gctx, id);
        return true;
    };
    auto get_f32  = [&](const char * key, float & out) {
        const int id = gguf_find_key(gctx, key);
        if (id < 0 || gguf_get_kv_type(gctx, id) != GGUF_TYPE_FLOAT32) { return false; }
        out = gguf_get_val_f32(gctx, id);
        return true;
    };
    auto get_u32k = [&](const char * key, uint32_t & out) {
        const int id = gguf_find_key(gctx, key);
        if (id < 0 || gguf_get_kv_type(gctx, id) != GGUF_TYPE_UINT32) { return false; }
        out = gguf_get_val_u32(gctx, id);
        return true;
    };

    std::string mode;
    if (get_str("loop.mode", mode) && mode != "gated_workspace") {
        fail("has loop.mode '" + mode + "', only gated_workspace is supported");
    }
    std::string mixer_source;
    if (get_str("loop.mixer_source", mixer_source) && mixer_source != "core_exit") {
        fail("has loop.mixer_source '" + mixer_source + "', only core_exit is supported");
    }
    get_str("loop.s_hat_mode",         s_hat_mode);
    get_str("loop.loop_cd_ref",        loop_cd_ref);
    get_str("loop.loop_cd_rms_mode",   loop_cd_rms_mode);
    get_bool("loop.loop_cd_rms_match", loop_cd_rms_match);
    if (s_hat_mode != "rms_match" && s_hat_mode != "mul_ref_rms") {
        fail("has unknown loop.s_hat_mode '" + s_hat_mode + "'");
    }
    if (loop_cd_ref != "first" && loop_cd_ref != "prev") {
        fail("has unknown loop.loop_cd_ref '" + loop_cd_ref + "'");
    }
    if (loop_cd_rms_mode != "per_stream" && loop_cd_rms_mode != "global") {
        fail("has unknown loop.loop_cd_rms_mode '" + loop_cd_rms_mode + "'");
    }
    get_bool("loop.delta_rms_match",       delta_rms_match);
    get_bool("loop.per_pass_conditioning", per_pass_cond);
    get_f32 ("loop.lora_alpha",            lora_alpha);
    get_f32 ("loop.loop_cd_omega",         loop_cd_omega);
    get_u32k("loop.entry_rank",            entry_rank);
    get_u32k("loop.mixer_rank",            mixer_rank);
    get_u32k("loop.max_trained_passes",    max_trained_passes);

    if (max_trained_passes && n_passes > max_trained_passes) {
        fail(format("is trained for %u passes, --loop-passes %u would need multi-horizon gates it does not carry",
                max_trained_passes, n_passes));
    }

    auto at = [&](const char * name, const char * what) -> ggml_tensor * {
        const auto it = adapter_tensors.find(name);
        if (it == adapter_tensors.end()) {
            fail(std::string("has no tensor ") + name + " (" + what + ")");
            return nullptr;
        }
        return it->second;
    };
    auto total_ne = [&](ggml_tensor * t) {
        int64_t n = 1;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) { n *= t->ne[i]; }
        return n;
    };

    ggml_tensor * entry_a_src = at("loop.entry.entry_a",      "workspace entry");
    ggml_tensor * entry_b_src = at("loop.entry.entry_b",      "workspace entry");
    ggml_tensor * norm_a_src  = at("loop.entry.norm_a", "workspace entry");
    ggml_tensor * norm_s_src  = at("loop.entry.norm_s", "workspace entry");
    if (entry_a_src->ne[0] != 2*hcd || (int64_t) entry_rank != entry_a_src->ne[1]) {
        fail("entry_a does not match the entry rank or the hyper-connection width");
    }
    if (entry_b_src->ne[0] != (int64_t) entry_rank || entry_b_src->ne[1] != hcd) {
        fail("entry_b does not match the entry rank or the hyper-connection width");
    }
    if (total_ne(norm_a_src) != hcd || total_ne(norm_s_src) != hcd) {
        fail("entry norms do not match the hyper-connection width");
    }

    ggml_tensor * g_mix_base   = at("loop.entry.g_mix_base",   "workspace entry");
    ggml_tensor * g_mix_pass_t = at("loop.entry.g_mix_pass",   "workspace entry");
    ggml_tensor * g_mix_rem_t  = at("loop.entry.g_mix_rem",    "workspace entry");
    ggml_tensor * g_state_base = at("loop.entry.g_state_base", "workspace entry");
    ggml_tensor * g_state_pass = at("loop.entry.g_state_pass", "workspace entry");
    ggml_tensor * g_state_rem  = at("loop.entry.g_state_rem",  "workspace entry");
    const int64_t n_slots = g_state_pass->ne[1];
    if (g_mix_pass_t->ne[1] != n_slots || g_mix_rem_t->ne[1] != n_slots ||
        g_state_rem->ne[1]  != n_slots || total_ne(g_mix_base) != hcd || total_ne(g_state_base) != hcd) {
        fail("entry gates do not match the pass-slot layout");
    }
    if (n_slots < (int64_t) n_passes - 1) {
        fail(format("carries %d gate slots, %u passes need %u", (int) n_slots, n_passes, n_passes - 1));
    }
    // slot pi/ri of a pass gate: trained slots are the first ones, everything past the
    // trained horizon is clamped onto the last trained slot
    const uint32_t cap = std::min<uint32_t>((uint32_t) (n_slots - 1),
            max_trained_passes >= 2 ? max_trained_passes - 2 : 0);

    // materialise every op weight into one backend buffer next to the core layers
    struct ggml_init_params ip = {
        /*.mem_size   =*/ 4*1024*1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    loop_ctx = ggml_init(ip);
    if (!loop_ctx) {
        fail("cannot create the loop op context");
    }
    std::list<std::vector<float>> host_bufs;
    std::vector<std::pair<ggml_tensor *, const void *>> copies;
    auto mk = [&](const std::string & name, std::vector<int64_t> ne) {
        ggml_tensor * t = ggml_new_tensor(loop_ctx, GGML_TYPE_F32, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        return t;
    };
    // every tensor the graph reads must live in loop_buf: the sidecar host context is
    // released right after the copies are in
    entry_a = mk("loop.entry.entry_a", { 2*hcd, entry_rank });
    copies.emplace_back(entry_a, ggml_get_data(entry_a_src));
    entry_b = mk("loop.entry.entry_b", { entry_rank, hcd });
    copies.emplace_back(entry_b, ggml_get_data(entry_b_src));
    entry_norm_a = mk("loop.entry.norm_a", { n_embd, hc });
    copies.emplace_back(entry_norm_a, ggml_get_data(norm_a_src));
    entry_norm_s = mk("loop.entry.norm_s", { n_embd, hc });
    copies.emplace_back(entry_norm_s, ggml_get_data(norm_s_src));

    // workspace-entry gate pair per extra pass: the state gate always squashes, the mix
    // gate squashes only when the deltas are rms-matched
    const float * gs_b = (const float *) ggml_get_data(g_state_base);
    const float * gs_p = (const float *) ggml_get_data(g_state_pass);
    const float * gs_r = (const float *) ggml_get_data(g_state_rem);
    const float * gm_b = (const float *) ggml_get_data(g_mix_base);
    const float * gm_p = (const float *) ggml_get_data(g_mix_pass_t);
    const float * gm_r = (const float *) ggml_get_data(g_mix_rem_t);
    pass_gates.resize(n_passes - 1);
    for (uint32_t s = 0; s < n_passes - 1; ++s) {
        const int pi = per_pass_cond ? (int) std::min<uint32_t>(s, cap) : 0;
        const int ri = per_pass_cond ? (int) std::min<uint32_t>(n_passes - 2 - s, cap) : 0;
        const bool use_pass = per_pass_cond;
        auto & g = pass_gates[s];
        g.gs_tanh = mk(format("loop.entry.gs_tanh.%u", s), { n_embd, hc });
        host_bufs.emplace_back().resize(hcd);
        qwen4exp_loop_fold_gate(gs_b, use_pass ? gs_p : nullptr, use_pass ? gs_r : nullptr,
                hcd, pi, ri, true, host_bufs.back().data());
        copies.emplace_back(g.gs_tanh, host_bufs.back().data());
        g.gm_eff  = mk(format("loop.entry.gm_eff.%u", s), { n_embd, hc });
        host_bufs.emplace_back().resize(hcd);
        qwen4exp_loop_fold_gate(gm_b, use_pass ? gm_p : nullptr, use_pass ? gm_r : nullptr,
                hcd, pi, ri, delta_rms_match, host_bufs.back().data());
        copies.emplace_back(g.gm_eff, host_bufs.back().data());
    }

    // cross-pass mixers, keyed by physical layer
    std::map<uint32_t, std::map<std::string, ggml_tensor *>> mixer_parts;
    for (const auto & [name, t] : adapter_tensors) {
        if (name.rfind("loop.blk.", 0) != 0 || name.find(".mixer.") == std::string::npos) {
            continue;
        }
        const size_t p1 = name.find('.', 9);
        const int phys = std::atoi(name.c_str() + 9);
        if (p1 == std::string::npos || name.compare(p1 + 1, 6, "mixer.") != 0) {
            continue;
        }
        mixer_parts[phys][name.substr(p1 + 7)] = t;
    }
    for (auto & [phys, parts] : mixer_parts) {
        const char * need[] = { "gamma", "gamma_pass", "gamma_rem",
                                "delta_kappa", "dkappa_pass", "dkappa_rem",
                                "mix_a", "mix_b", "norm.weight" };
        for (const char * k : need) {
            if (!parts.count(k)) {
                fail(format("mixer layer %u has no %s", phys, k));
            }
        }
        loop_mixer mw;
        mw.mix_a = mk(format("loop.blk.%u.mixer.mix_a", phys), { hcd, mixer_rank });
        copies.emplace_back(mw.mix_a, ggml_get_data(parts["mix_a"]));
        mw.mix_b = mk(format("loop.blk.%u.mixer.mix_b", phys), { mixer_rank, hcd });
        copies.emplace_back(mw.mix_b, ggml_get_data(parts["mix_b"]));
        if (mw.mix_a->ne[0] != hcd || (int64_t) mixer_rank != mw.mix_a->ne[1]) {
            fail(format("mixer %u mix_a does not match the mixer rank", phys));
        }
        if (mw.mix_b->ne[0] != (int64_t) mixer_rank || mw.mix_b->ne[1] != hcd) {
            fail(format("mixer %u mix_b does not match the mixer rank", phys));
        }
        ggml_tensor * norm_src = parts["norm.weight"];
        if (total_ne(norm_src) != hcd) {
            fail(format("mixer %u norm does not match the hyper-connection width", phys));
        }
        mw.norm = mk(format("loop.blk.%u.mixer.norm", phys), { n_embd, hc });
        copies.emplace_back(mw.norm, ggml_get_data(norm_src));
        const float * ga_b = (const float *) ggml_get_data(parts["gamma"]);
        const float * ga_p = (const float *) ggml_get_data(parts["gamma_pass"]);
        const float * ga_r = (const float *) ggml_get_data(parts["gamma_rem"]);
        const float * dk_b = (const float *) ggml_get_data(parts["delta_kappa"]);
        const float * dk_p = (const float *) ggml_get_data(parts["dkappa_pass"]);
        const float * dk_r = (const float *) ggml_get_data(parts["dkappa_rem"]);
        for (uint32_t s = 0; s < n_passes - 1; ++s) {
            const int pi = per_pass_cond ? (int) std::min<uint32_t>(s, cap) : 0;
            const int ri = per_pass_cond ? (int) std::min<uint32_t>(n_passes - 2 - s, cap) : 0;
            const bool use_pass = per_pass_cond;
            mw.g_eff.push_back(mk(format("loop.blk.%u.mixer.g_eff.%u", phys, s), { n_embd, hc }));
            host_bufs.emplace_back().resize(hcd);
            qwen4exp_loop_fold_gate(ga_b, use_pass ? ga_p : nullptr, use_pass ? ga_r : nullptr,
                    hcd, pi, ri, delta_rms_match, host_bufs.back().data());
            copies.emplace_back(mw.g_eff.back(), host_bufs.back().data());
            mw.op_dk.push_back(mk(format("loop.blk.%u.mixer.op_dk.%u", phys, s), { n_embd, hc }));
            host_bufs.emplace_back().resize(hcd);
            qwen4exp_loop_fold_gate(dk_b, use_pass ? dk_p : nullptr, use_pass ? dk_r : nullptr,
                    hcd, pi, ri, delta_rms_match, host_bufs.back().data());
            for (int64_t i = 0; i < hcd; ++i) {
                host_bufs.back().data()[i] += 1.0f;
            }
            copies.emplace_back(mw.op_dk.back(), host_bufs.back().data());
        }
        mixers[phys] = mw;
    }

    // per-projection lora overlays on the shared core weights; a pair whose lora_b is all
    // zero is an exact no-op and is dropped
    struct pair_t { ggml_tensor * a = nullptr; ggml_tensor * b = nullptr;
                    ggml_tensor * pd = nullptr; ggml_tensor * rd = nullptr; };
    std::map<std::pair<int, std::string>, pair_t> pairs;
    for (const auto & [name, t] : adapter_tensors) {
        if (name.rfind("loop.blk.", 0) != 0 || name.find(".mixer.") != std::string::npos) {
            continue;
        }
        const size_t p1 = name.find('.', 9);
        if (p1 == std::string::npos) {
            continue;
        }
        const size_t p2 = name.rfind('.');
        if (p2 <= p1 + 1) {
            continue;
        }
        const std::string module = name.substr(p1 + 1, p2 - p1 - 1);
        const std::string leaf   = name.substr(p2 + 1);
        const int phys = std::atoi(name.c_str() + 9);
        if (leaf != "lora_a" && leaf != "lora_b" && leaf != "pass_delta" && leaf != "rem_delta") {
            continue;
        }
        auto & p = pairs[{ phys, module }];
        if      (leaf == "lora_a")     { p.a  = t; }
        else if (leaf == "lora_b")     { p.b  = t; }
        else if (leaf == "pass_delta") { p.pd = t; }
        else                           { p.rd = t; }
    }

    static const std::set<std::string> wired = {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
        "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn.out_proj",
    };
    size_t n_overlays = 0;
    size_t n_inert    = 0;
    for (auto & [key, p] : pairs) {
        const auto & [phys, module] = key;
        if (!p.b) {
            fail(format("layer %d module %s has a lora_a but no lora_b", phys, module.c_str()));
        }
        if (qwen4exp_loop_all_zero(p.b)) {
            n_inert++;
            continue;
        }
        if (!wired.count(module)) {
            fail(format("layer %d module '%s' carries a live lora overlay, which the graph does not wire",
                    phys, module.c_str()));
        }
        if (!p.a) {
            fail(format("layer %d module %s has a lora_b but no lora_a", phys, module.c_str()));
        }
        const int64_t rank = p.b->ne[0];
        const bool coda = (uint32_t) phys >= core_end;
        uint32_t coda_rank = 0;
        get_u32k("loop.coda_lora_rank", coda_rank);
        const float scale = lora_alpha / (float) (coda && coda_rank ? coda_rank : (uint32_t) rank);
        loop_lora lr;
        lr.n_out = p.b->ne[1];
        if (p.a->ne[1] != rank) {
            fail(format("layer %d module %s lora_a does not match the lora rank", phys, module.c_str()));
        }
        lr.a = mk(format("loop.blk.%d.%s.lora_a", phys, module.c_str()), { p.a->ne[0], rank });
        copies.emplace_back(lr.a, ggml_get_data(p.a));
        lr.b = mk(format("loop.blk.%d.%s.lora_b", phys, module.c_str()), { rank, lr.n_out });
        copies.emplace_back(lr.b, ggml_get_data(p.b));
        if (coda) {
            host_bufs.emplace_back().resize(rank);
            for (int64_t r = 0; r < rank; ++r) {
                host_bufs.back().data()[r] = scale;
            }
            lr.gate.push_back(mk(format("loop.blk.%d.%s.gate", phys, module.c_str()), { rank, 1 }));
            copies.emplace_back(lr.gate.back(), host_bufs.back().data());
        } else {
            const float * pd = p.pd ? (const float *) ggml_get_data(p.pd) : nullptr;
            const float * rd = p.rd ? (const float *) ggml_get_data(p.rd) : nullptr;
            for (uint32_t s = 0; s < n_passes - 1; ++s) {
                const int pi = per_pass_cond ? (int) std::min<uint32_t>(s, cap) : 0;
                const int ri = per_pass_cond ? (int) std::min<uint32_t>(n_passes - 2 - s, cap) : 0;
                host_bufs.emplace_back().resize(rank);
                for (int64_t r = 0; r < rank; ++r) {
                    float v = 1.0f;
                    if (per_pass_cond && pd) { v += pd[(int64_t) pi*rank + r]; }
                    if (per_pass_cond && rd) { v += rd[(int64_t) ri*rank + r]; }
                    host_bufs.back().data()[r] = v * scale;
                }
                lr.gate.push_back(mk(format("loop.blk.%d.%s.gate.%u", phys, module.c_str(), s), { rank, 1 }));
                copies.emplace_back(lr.gate.back(), host_bufs.back().data());
            }
        }
        loras[key] = lr;
        n_overlays++;
    }

    const ggml_backend_buffer_type_t buft = select_buft(core_start);
    loop_buf = ggml_backend_alloc_ctx_tensors_from_buft(loop_ctx, buft);
    if (!loop_buf) {
        fail("cannot allocate the loop op weights");
    }
    ggml_backend_buffer_set_usage(loop_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto & c : copies) {
        ggml_backend_tensor_set(c.first, c.second, 0, ggml_nbytes(c.first));
    }
    host_bufs.clear();

    // the graph reads only the folded copies, the sidecar host copy is dead weight now
    size_t bytes = ggml_backend_buffer_get_size(loop_buf);
    adapter_tensors.clear();
    ggml_free(adapter_ctx);
    adapter_ctx = nullptr;
    loop_ready = true;

    LLAMA_LOG_INFO("%s: loop core ops ready: T=%u, entry rank %u, %d mixers rank %u, "
            "%zu overlays active / %zu inert, %.1f MiB on %s\n",
            __func__, n_passes, entry_rank, (int) mixers.size(), mixer_rank,
            n_overlays, n_inert, bytes/1024.0/1024.0, ggml_backend_buft_name(buft));
}

llama_model_qwen4exp_loop::~llama_model_qwen4exp_loop() {
    if (loop_buf) {
        ggml_backend_buffer_free(loop_buf);
    }
    if (loop_ctx) {
        ggml_free(loop_ctx);
    }
    if (adapter_ctx) {
        ggml_free(adapter_ctx);
    }
}
