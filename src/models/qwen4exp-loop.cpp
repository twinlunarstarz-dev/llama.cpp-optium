#include "models.h"
#include "llama-impl.h"

#include <cstring>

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

    gguf_free(gctx);
}

llama_model_qwen4exp_loop::~llama_model_qwen4exp_loop() {
    if (adapter_ctx) {
        ggml_free(adapter_ctx);
    }
}
