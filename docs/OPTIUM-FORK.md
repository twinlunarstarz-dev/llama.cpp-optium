# Optium fork modifications vs upstream llama.cpp

**Authoritative inventory of every fork-specific modification in `llama.cpp-optium`.**

| | |
|---|---|
| Fork branch / commit | `master` @ `d835ac83a` — "fix(moe): bound expert aggregation over effective runtime n_expert_used" (2026-12-10) |
| Upstream comparison ref | local `upstream/master` @ `2ed8d0971` — "moe-cache: pipelined direct I/O reads of the uploaded experts (#33698)" (2026-12-06). **Never `git fetch`**: the upstream remote is a `blob:none` partial clone; fetching has caused storm incidents before. |
| Merge base | `72a780e6a` (2026-12-03) |
| Fork delta size | 390 commits (`git log --oneline upstream/master..master \| wc -l` → 390) |
| Method | Two-tree comparisons of the two refs (a symbol/flag/env present in the fork tip and absent from the upstream tip = fork delta), cross-checked against the 390-commit range for attribution SHAs. Behaviors were read from code on `master`, not from commit messages. Items that could not be fully pinned are marked **UNVERIFIED**. |
| Doc date / author | 2026-12-10, BotZ Agent (documentation-writer), kanban card `t_332fa62d` |
| Push policy | Docs-only change; commits land locally on `master`. Pushing to `origin` (twinlunarstarz-dev/llama.cpp-optium) is ORCHESTRATOR-ONLY. |

Line numbers cite files **on `master` @ `d835ac83a`** unless stated otherwise. Wiki references are Obsidian notes under `wiki/projects/llama-cpp-optium/` (the "why"); this page is the "what".

---

## 1. Build and deploy differences

### 1.1 Build system

* No new top-level CMake options were added by the fork (the only `option()` delta vs the upstream ref is upstream-only `LLAMA_CONNECT`). Fork build changes are additive sources and backend defaults:
  * `src/CMakeLists.txt` gains the MoE CPU-expert mailbox and the quantized-training subsystem: `llama-cpu-expert-mailbox.cpp`, `llama-train-quant.cpp`, `llama-train-quant-fused.cpp`, `llama-train-pager.cpp`, `llama-train-grad.cpp` (plus the remaining `llama-train-*` translation units; see §7.7).
  * `ggml/CMakeLists.txt`: **CUDA graph replay defaults ON** in the fork (`GGML_CUDA_GRAPHS_DEFAULT` OFF→ON, explicit `-DGGML_CUDA_GRAPHS*` overrides remain authoritative) — commit `9919cce76` "perf(cuda): enable graph replay by default".
* Fork-only source files (absent from the upstream ref):
  * `src/llama-cpu-expert-mailbox.{h,cpp}` — async CPU-expert mailbox (§7.1).
  * `src/llama-moe-profile.h`, `src/llama-moe-tier-policy.h` — MoE profile/hot-seed format and tiered-placement policy headers (§7.3). Note: named `strata`/`basalt` placement modes were **reverted** by `fe8e72f79`; the policy header remains for the solver-based tiered path.
  * `src/llama-train-{checkpoint,grad,identity,pager,quant,quant-fused,state}.{h,cpp}` — NQP quantized-training subsystem (§7.7).
  * `ggml/src/ggml-cuda/{moe-mailbox.cu,moe-mailbox.hpp,apply-update.cu,diagmask.cu,diagmask.cuh,mmq-bonsai-load.cuh,vecdotq-p100.cuh}` — mailbox CUDA worker, fused training update, Bonsai MMQ loader helper, Pascal/Turing vec-dot kernels.
  * `tools/server/server-vram.{h,cpp}` — VRAM admission control for `--models-dir` routers (§5.6).
  * `tools/loop-convert.py`, `tools/ui/`, `examples/distill/` and assorted fork examples.
  * Root: `Optimization-Goals.md` (`747731bed`), `README_KV_AUDIT_SUMMARY.md`, `benchmark-llama.cpp.sh`, `integration/` (FreeToken stack docs + patchers), `scripts/apply-*-speedups.py` materializer scripts.
* Fork-authored design/tuning docs (no upstream counterpart): `docs/architecture-sequential-loading-v2.md`, `docs/moe-tuning-verified.md`, `docs/ternary-training-architecture.md`, `docs/ternary-training-status-2026-09-19.md`.
* Model conversion tooling: qwen4exp loop-adapter converter from alesha_v3 / vLLM loop checkpoints (`1f24f7f01`, maps `core_steps.<i>.*`→layer `cs+i`, `coda.<j>.*`→`ce+j`, validated against the sushi sidecar spec); qwen4exp adapter-GGUF lineage `b1de67ad3`, `1ef17e053`, `88c87130d`.

### 1.2 Deployment topology (operational, not repo code)

From `wiki/projects/llama-cpp-optium/current-state.md` (deployment facts; verify live state before relying on them):

* Builds live at `/opt/llama.cpp-optium`; service runs as a systemd **user** unit `llama-cpp.service`; deploys rsync rebuilt binaries into `/opt` and restart the service. Verify deployed binaries by exported symbols/behavior, never by `--version` alone (build stamp can lag HEAD — QA finding I-1 in `dynamic-expert-count-validation-2026-12-09.md`).
* Production uses the `--models-dir` router: the parent process spawns **per-model child servers** on dynamic ports; inference happens in children. Consequence: the parent's `/health` reports the parent's (empty) queue, so `moe` stats read zeros there — observe via the child's `/health` or journalctl (current-state.md, 2026-12-09 entry).
* Presets live in `/models/models.ini`; preset key for lazy loading is `lazy-mode` (not `lazy-load`) — `qwen4-35b-a3b-port-2026-12-04.md`.
* Branch hygiene (user directive 2026-12-10): work lands on `master`; feature branches deleted after merge; pushes only to twinlunarstarz-dev remotes.

---

## 2. Custom CLI flags

All new flags also get a standard `LLAMA_ARG_*` environment alias via `common_arg::set_env` (mechanism, not per-flag magic). Ground truth: help strings in `common/arg.cpp` on `master`.

### 2.1 Flags added by the fork

| Flag | Type / default | Effect | Sources |
|---|---|---|---|
| `--sequential`, `--sequential-load` / `--no-sequential`, `--no-sequential-load` | bool, disabled (`common/common.h:610`) | Stream layers from disk, auto-fit GPU VRAM, layer-by-layer paging — run models larger than aggregate RAM+VRAM. mmap + direct-I/O source tiers, multi-GPU routing, overlapped transfer/compute. Env `LLAMA_ARG_SEQUENTIAL`. | `common/arg.cpp:2518-2525`; introduced `7d9d3b142` (re-applied `9329c5326`); design doc `docs/architecture-sequential-loading-v2.md`; README bullet cites AirLLM + FlashML FreeToken inspiration |
| `--host-buffer` / `--no-host` | bool, host buffer enabled (`no_host=false`, `common/common.h:609`) | Bypass the host buffer allowing extra buffers to be used. Env `LLAMA_ARG_NO_HOST`. Also a `llama_model_task.no_host` field (`include/llama.h:359`). | `common/arg.cpp:2510-2516`. Introduction SHA **UNVERIFIED** (in-range `-S` only hits revert `fe8e72f79`; likely arrived via a merge line) |
| `--moe-profile PATH` | string, empty/off (`common/common.h:620`) | Record per-expert activation counts of the MoE cache to JSON (merged with existing file); `auto` = `<cache dir>/moe-profiles/<model>.json`. Requires `--moe-cache-mib`. Env `LLAMA_ARG_MOE_PROFILE`. Format header `src/llama-moe-profile.h`; flush knob `LLAMA_MOE_PROFILE_FLUSH_S` (`src/llama-moe-cache.cpp:804`). | `common/arg.cpp:2895-2900` |
| `--moe-hot PATH` | string, empty/off (`common/common.h:621`) | Seed **and pin** the MoE cache from a profile written by `--moe-profile` (`auto` resolves like `--moe-profile`). Requires `--moe-cache-mib`. Env `LLAMA_ARG_MOE_HOT`. Fields `llama.h:368,424`. | `common/arg.cpp:2902-2907` |
| `--moe-ram-mib N` | int, **0 = tiered placement disabled** (`common/common.h:624`) | Hard RAM cap (MiB) for the MoE CPU arena [EXPERIMENTAL]. When >0 and `--moe-cache-mib` unset, the VRAM expert cache size is derived from it (`common/common.cpp:1361-1373`). Env `LLAMA_ARG_MOE_RAM_MIB`. **Doc bug:** the flag help text claims "(default: 4096)" (`common/arg.cpp:2911`) while the struct default is 0; deployments set 4096 explicitly (current-state.md "Config in force"). | `common/arg.cpp:2910-2919`; solver `llama_moe_solve_early` `include/llama.h:1813-1824` (earliest in-range touch `487f6de0c`) |
| `--moe-placement MODE` | string, `auto` (`common/common.h:625`) | Expert placement mode: `auto` (pre-load solver) or `plan:<json>` (explicit plan) [EXPERIMENTAL]. Env `LLAMA_ARG_MOE_PLACEMENT`. | `common/arg.cpp:2921-2926` |
| `--moe-pin-decode BOOL` | bool, **true** (`common/common.h:626`) | Keep decode/attention layers in VRAM [EXPERIMENTAL]. Env `LLAMA_ARG_MOE_PIN_DECODE`. | `common/arg.cpp:2929-2934` |
| `--moe-k-cap N` | int (server-only example), 0 = model `n_expert` (`common/common.h:671`) | Cap for per-request `kv_overrides.expert_used_count` overrides; clamp is `[1, min(cap, n_expert)]` with a warning, never silent. Env `LLAMA_ARG_MOE_K_CAP`. | `common/arg.cpp:3795-3800`; feature `9a70c5166`; clamp `tools/server/server-context.cpp:2863-2879` |
| `--loop-adapter FNAME` | path, none (`common/common.h:629`) | Looped (recurrent-depth) adapter GGUF sidecar — **qwen4exp only**. Layers `[loop_start, loop_end)` run `loop_passes` times; every pass re-reads the same weights and keeps its own KV/recurrent state. Env `LLAMA_ARG_LOOP_ADAPTER`. | `common/arg.cpp:3163-3168`; `include/llama.h:372-377`; variant `b1de67ad3`; converter `1f24f7f01`; tensor naming `1ef17e053` |
| `--loop-start N` | int, -1 = unused/from metadata (`common/common.h:630`) | First layer of the looped core. Env `LLAMA_ARG_LOOP_START`. | `common/arg.cpp:3170-3175`; args wired `54060d648` (kept out of the speculative draft) |
| `--loop-end N` | int, -1 (`common/common.h:631`) | One past the last layer of the looped core. Env `LLAMA_ARG_LOOP_END`. | `common/arg.cpp:3177-3182` |
| `--loop-passes N` | int, 1 (`common/common.h:632`) | Passes over the looped core (1 = run once). T-pass looped core with workspace entry + cross-pass mixers: `88c87130d`; k-pool inputs allocated for non-consuming graph variants: `1f04a4396`. Env `LLAMA_ARG_LOOP_PASSES`. | `common/arg.cpp:3184-3189` |
| `--passes N` | int, 1 (`common/common.h:470`), max 16 | Best-of-N hidden candidates selected by a same-model judge; `N=1` preserves normal generation. Originally "Feat: Multipass model inferencing" `5588182f7`; ported to current server API via merge chain (`94c5dfe77` et al.). | `common/arg.cpp:1738-1745` |
| `--lmcache HOST:PORT` | string (server-only), disabled | LMCache bundled-daemon endpoint for cross-process prompt-prefix state reuse (generic object protocol, not LMCache's tiered-storage engine); failures fall back to the local prompt cache. Text prompts only; multimodal states intentionally not exported. Commit `22293c2a8`. Usage examples in root `README.md`. | `common/arg.cpp:3827-3832` |

Fork behavior tweaks to *existing* flags worth knowing:

* `--moe-cache-mib`: sizing skips the mmproj reserve under lazy mode and pins MoE staging by default (`f25a8fbf8`); managed probe buffers are no longer subtracted when sizing (`18c778635`); `SIZE_MAX` = auto semantics (`include/llama.h:420`).
* Draft-holdback waiver under unified memory (`21919ec33`, rationale comment `common/common.cpp:1895-1902`).

### 2.2 Verified NON-deltas (present identically in both trees)

The following were checked flag-by-flag against `common/arg.cpp` on **both** refs and are **not** fork deltas (they exist upstream at `2ed8d0971`; several were originally fork work since upstreamed or ported both ways — e.g. the fork ported upstream `--ple/--shard` extra GGUF shards as `759871627` referencing PR #31185, and the MoE-cache subsystem is documented upstream in `docs/moe-cache.md`):

`--op-offload`/`--no-op-offload`, `--ple`/`--shard`, `-ncmoe`/`--n-cpu-moe`, `-ncffn`/`--n-cpu-ffn`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--spec-draft-device`/`-devd`/`--device-draft`, `--models-dir`, `--models-preset`, `-lzm`/`--lazy-mode` (`common/arg.cpp:2799` on master).

Conversely, these exist **only upstream** (fork lacks them): `--connect`/`--connect-code`, `--allow-unauthenticated-tools`, `--models-memory-margin`, `--tts-speaker-text`, `--tts-voice`, `--ui-agent`, `--ui-mcp-proxy-allow-private-urls`, `--media-allow-private-urls`.

---

## 3. Environment variables

Set-diff method: every `getenv("…")` literal in the fork tree vs the upstream ref (excluding `vendor/`). Below, "site" is the first authoritative usage on `master`. Glosses marked *(inferred)* are derived from the call-site context only.

### 3.1 Primary knobs (called out by name; semantics verified in code)

| Env var | Default | Semantics | Site |
|---|---|---|---|
| `LLAMA_MOE_MAILBOX` | **unset = mailbox OFF** | Master gate for the async CPU-expert mailbox path. Unset or `0` ⇒ `enabled()` false and `acquire()` returns -1, forcing the classic `build_moe_ffn` graph path. Non-zero turns it on (process-lifetime static). | `src/llama-cpu-expert-mailbox.h:8-9`, `.cpp:461-466` |
| `LLAMA_MOE_MBOX_DEBUG` | unset | Verbose mailbox stderr tracing; only active when set **together with** `LLAMA_MOE_MAILBOX` (both must be non-null). | `src/llama-cpu-expert-mailbox.cpp:194,470` |
| `LLAMA_MOE_CACHE_RESERVE_MIB` | unset = computed reserve | Overrides the VRAM bytes kept free for compute/mmproj/draft when sizing the MoE cache. Base reserve estimate is 896 MiB when unspecified; any `v >= 0` is accepted (MiB). Explicit escape hatch for small cards. | `src/llama-context.cpp:745-758`; rationale comment `common/common.cpp:1895-1902` |
| `LLAMA_MOE_AGE_SWITCH_MS` | 60000 (ms) | MoE k-lane aging threshold: a deferred task whose `expert_used_count` lane is not running and which has waited past this threshold becomes the "worst aged waiter" eligible for force-admission at the next safe (lane-idle) boundary. Values ≤ 0 fall back to 60000. | `tools/server/server-queue.cpp:241-249` (getenv at :243), worst-waiter scan `:261-281`, force-admit `:118-137`, gate half `:363` |
| `LLAMA_MOE_MAILBOX_THREADS` | built-in default *(inferred: worker thread count)* | Mailbox CPU worker threads. | `src/llama-cpu-expert-mailbox.cpp:63` |
| `LLAMA_MOE_MBOX_STATS` | unset | `<seconds>`: emit periodic stderr engagement telemetry for the mailbox. | `src/llama-cpu-expert-mailbox.cpp:70` (comment) |
| `GGML_MOE_MAILBOX_SPIN` | built-in default *(inferred: spin/wait tuning)* | Spin behavior of the CUDA-side mailbox worker. | `ggml/src/ggml-cuda/moe-mailbox.cu:137` |

### 3.2 MoE cache / placement tuning (all fork-only)

| Env var | Site | Gloss |
|---|---|---|
| `LLAMA_MOE_MODE` | `src/llama-moe-cache.cpp:262` | Selects cache regime; value logged at init. Named `strata`/`basalt` placement modes were reverted (`fe8e72f79`) — currently accepted values **UNVERIFIED**; note `docs/moe-tuning-verified.md` still references `moe-mode = strata` (possibly stale). |
| `LLAMA_MOE_STAGE_EXPERTS` | `src/llama-moe-cache.cpp:595` | Experts staged per batch (default 32). |
| `LLAMA_MOE_WARM_MIB` / `LLAMA_MOE_WARM_RING_MIB` | `src/llama-context.cpp:851` / `src/llama-model-loader.cpp:3884` | Warm-ring budgets (MiB) for expert warming. |
| `LLAMA_MOE_CPU_BATCH_MAX` | `src/llama-moe-cache.cpp:1524` | Cap for CPU-computed cache misses per batch. |
| `LLAMA_MOE_PROMOTE_WINDOW` | `src/llama-moe-cache.cpp:256` | Repeat-miss promotion window (tokens) for the VRAM bank. |
| `LLAMA_MOE_NO_PIN` / `LLAMA_MOE_NO_WARM` | `src/llama-moe-cache.cpp:1207` / `src/llama-model-loader.cpp:4479` | Disable expert pinning / warm-up respectively. |
| `LLAMA_MOE_TAP` | `src/llama-moe-cache.cpp:1162` | Enable cache tap instrumentation (non-zero). |
| `LLAMA_MOE_PROFILE_FLUSH_S` | `src/llama-moe-cache.cpp:804` | Profile flush interval (seconds); deployment used 300 (current-state.md). |
| `LLAMA_MOE_ARENA` / `LLAMA_MOE_ARENA_DEBUG` | `src/llama-model-loader.cpp:39` | MoE arena sizing / debug. |
| `LLAMA_MOE_RAM_FRACTION` | `src/llama-model-loader.cpp:49` | Fraction of RAM budget for MoE arenas. |
| `LLAMA_MOE_DISK_LRU_MIB` | `src/llama-model-loader.cpp:4397` | Disk-backed expert LRU budget (MiB). |
| `LLAMA_MOE_PRELOAD` | `src/llama-model.cpp:2182` | Preload experts at load. |
| `LLAMA_MOE_KEEP_PAGECACHE` | `src/llama-model-loader.cpp:3453` (comment) | Page cache is **kept by default** (fix for `POSIX_FADV_DONTNEED` destroying it); set `0` to restore old drop-after-read behavior. |
| `LLAMA_MOE_CPU_BRANCH` / `LLAMA_MOE_CPU_SPLIT` | `src/llama-moe-cache.cpp:892` / `:756` | Route some routed experts to CPU (`<n|fraction>`) instead of upload/compute paths. |
| `LLAMA_MOE_REBIND` | `src/llama-model-loader.cpp:4267` | Rebind cached expert tensors *(inferred)*. |
| `LLAMA_MOE_STAGE_ALL_MIB` / `_STAGE_PARALLEL` / `_STAGE_PINNED` / `_STAGE_WORKERS` | `src/llama-context.cpp:1035` / `:3293` / `:3136` (comment) / grep site | Staging pipeline controls: full-stage budget, parallelism, pinned-staging opt-out (`=0`), worker count. |
| `LLAMA_MOE_LOOKAHEAD` (+`_DEPTH`, `_MAXTOK`, `_MIB`) | `src/llama-context.cpp:3289-3291` | Loop-aware expert lookahead prefetch (design: wiki `loop-aware-lookahead-2026-12-07.md`; branch unmerged as of writing). |
| `LLAMA_MOE_DEBUG` | `src/llama-context.cpp:3194` | General MoE debug logging. |

### 3.3 Sequential loading

| Env var | Site | Gloss |
|---|---|---|
| `LLAMA_SEQUENTIAL_HOST_CACHE_MB` | `integration/apply_freetoken_v1.py:227` (patch target) | Bounded host-side weight cache (MB) for sequential mode. |
| `GGML_SEQUENTIAL_CHUNK_MB` | `ggml/src/ggml-backend.cpp:1334` | Streaming chunk size (MiB). |
| `GGML_SEQUENTIAL_PREFETCH_DEPTH` | `ggml/src/ggml-backend.cpp:1374` | Prefetch depth for streaming windows. |

### 3.4 Server / router

| Env var | Site | Gloss |
|---|---|---|
| `LLAMA_SERVER_CHILD_MODE` | `tools/server/server-models.cpp:2424` | Set to `download` in `--models-dir` child processes that should download their model (`LLAMA_ARG_HF_REPO`, sidecar env `LLAMA_ARG_MMPROJ_AUTO`, `LLAMA_ARG_SPEC_TYPE` also injected). |
| `LLAMA_SERVER_ROUTER_PORT` | `tools/server/server-models.cpp:2420` | Parent router port handed to each child. Introduction SHA **UNVERIFIED** (arrived via merge lines; hardening commits `9bcc3413c`, `f47052790`). |
| `LLAMA_SERVER_UTILITY_PARALLEL` | `scripts/apply-aggressive-runtime-speedups.py:95` (patch target) | Parallel slots for embedding/rerank utility workloads. |
| `LLAMA_SERVER_GPU_AGENT_CACHE_SEQS` | `scripts/apply-gpu-agent-cache.py:325` (patch target) | Sequences kept KV-resident on GPU for agent workloads (`8082678a7`, `7e82d7ea7`, `c362b9283`). |

### 3.5 CUDA / UVM / kernel

| Env var | Site | Gloss |
|---|---|---|
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | `common/common.cpp:1902`, `ggml/src/ggml-cuda/ggml-cuda.cu:898` | Enables UVM paths; also waives the draft-file MoE-cache holdback (`21919ec33`) and allows server VRAM-admission bypass (`f3a996961`). |
| `GGML_CUDA_UVM_CLEAR_DEVICE` | `ggml/src/ggml-cuda/ggml-cuda.cu:898` | When **unset**, unified-memory buffers are zeroed from the host so an idle KV cache stops evicting weights (`b1c69598c`, `f464fc1a5`); set it to opt out. |
| `GGML_CUDA_REGISTER_HOST` | `ggml/src/ggml-cuda/ggml-cuda.cu:167` | Host-register expert spans for mmap-backed accelerators (Fable `f5/host-register` lineage, README). |
| `GGML_SCHED_PREFETCH_EXPERTS` | `ggml/src/ggml-backend.cpp:4335` | Scheduler-side expert prefetch (Fable `prefetch-experts` lineage). |
| `GGML_CUDA_NCCL_BF16_THRESHOLD` | `ggml/src/ggml-cuda/ggml-cuda.cu:1130` | BF16 crossover point for NCCL allreduce (heuristic tuned for RTX 4090/PCIe 4.0; `401017efb`; wiki `allreduce-sync-optimization.md`). |
| `GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH` | `ggml/src/ggml-cuda/mmq.cu:452` | Max batch for PTQ1.0 MMQ path (Prism ternary). |
| `GGML_CUDA_TRACE_MMQ`, `GGML_CUDA_SOFTMAX_DEBUG`, `GGML_CUDA_FATTN_DEBUG`, `GGML_MMID_DEBUG` | `mmq.cu:150`, `softmax.cu:364`, `fattn.cu:790`, `ggml-cuda.cu:2221` | Kernel debug tracers. |
| `GGML_CUDA_SCHED_BENCHMARK` | `tests/test-backend-sched-cuda.cpp:102` | Scheduler benchmark mode in tests. |
| `Q1_0_G128_LLOYD` | `ggml/src/ggml-cuda/cpy-utils.cuh:266` (comment) | `=0` disables Lloyd scale on the ternary KV write path (CPU parity default applies Lloyd). |
| `GGML_SPLIT_PROF`, `GGML_CPU_OP_PROF` | `ggml/src/ggml-backend.cpp:3457`, `ggml/src/ggml-cpu/ggml-cpu.c:3136` | Per-backend / per-op wall-clock profiling (ported from `moe-decode-instrumentation.patch`, `b2fff9b6e`). |
| `GGML_HEXAGON_FA_HEAD_SPLIT` | `ggml/src/ggml-hexagon/ggml-hexagon.cpp:8379` | Hexagon FA head split. |
| `GGML_OPENCL_*_MC3` family (`GGML_OPENCL_Q4K_MC3`, `_DQ`, `_LDS`, `Q40/Q41/Q5K/Q6K_MC3`, `GGML_OPENCL_MC3_PROBE`) | OpenCL backend sources | MC3 kernel probes/experiments *(inferred from names + call sites)*. |

### 3.6 Training (NQP) and misc debug

| Env var | Site | Gloss |
|---|---|---|
| `NQP_LOOPS`, `NQP_SCALE_MODE` | nqp driver sources | Looped-graph traversal count; scale-construction mode for gradient A/B probes. |
| `LLAMA_TRAINABLE_ASSERT` | `src/llama-context.cpp:4876` | Assert on trainable-tensor paths. |
| `LLAMA_DEBUG_DIGEST`, `LLAMA_DEBUG_HEAD`, `LLAMA_DEBUG_SLICES` | `common/debug.cpp:188,215,199` | Env-gated tensor digest output for CPU/GPU divergence checks (`29b9c146c`). |
| `LLAMA_VRAM_DEBUG` | `tools/server/server-models.cpp:1798` | VRAM accounting debug in the router. |
| `SPC_STATS` | `common/speculative.cpp:870` | Speculative-decoding stats every 8 calls. |

Full fork-only env list (75 names) was produced by set-diff; anything not tabulated above is a niche probe covered by the rows' families. Upstream-only env vars (large `GGML_OPENCL_*`/`GGML_VK_*` sets, `LLAMA_MOE_CACHE_DIRECT_IO`, `LLAMA_MOE_RANDOM_ROUTING`, etc.) belong to §9 divergences, not to this fork.

---

## 4. Server and API extensions

### 4.1 Public C API additions (`include/llama.h`, all verified absent from the upstream ref)

| Symbol | Line (master) | Purpose |
|---|---|---|
| `llama_kv_override_set(ctx, key, value)` / `llama_kv_override_get(ctx, key)` + `enum llama_kv_override_error` (`OK=0`, `ERROR_UNKNOWN_KEY=1`, `ERROR_INVALID_VALUE=2`) | `include/llama.h:1163-1175` | Generic per-context KV/model override envelope. First key: `"expert_used_count"` (MoE experts routed per token). Value 0 clears. Consumed at the **next graph build**; never mutates a decode already in flight. Implementation `src/llama-context.cpp:5290-5310`. Feature commit `9a70c5166`. |
| `llama_model_n_expert(model)` / `llama_model_n_expert_used(model)` | `include/llama.h:641-642` | Load-time total / default-used expert counts; feed the server's `moe_n_expert` / `moe_default_k` (`tools/server/server-context.cpp:1241-1247`). |
| `llama_memory_defrag`, `llama_memory_defrag_sequence`, `llama_memory_defrag_all`, `llama_memory_is_sequence_fragmented`, `llama_memory_get_sequence_fragmentation` | `include/llama.h:855-871` | KV-cache compaction/defragmentation + fragmentation introspection. Earliest in-range touch `91281914e` ("RAM-only upstream-style prompt cache + KV defrag API"). |
| `llama_n_seq_max_resident(ctx)` | `include/llama.h:613` | Largest resident sequence count; touched by `60f215260`. |
| `llama_moe_solve_early(path_model, tensor_split, n_devices, moe_ram_mib, mode, pin_decode, profile_path, out_overrides, …)` | `include/llama.h:1813-1824` | Runs the MoE tiered-placement solver **before** model loading to produce `tensor_buft_overrides` for `common_fit_params`; reads all shards to inventory tensors. |
| `llama_set_warmup(ctx, bool)` (DEPRECATED wrapper) | `include/llama.h:1192` | Present on master, absent upstream; introduction SHA **UNVERIFIED** (no non-merge commit in range touches the string — arrived via a merge line). |
| `llama_model_task` fields: `sequential_load`, `moe_ram_mib`, `moe_placement`, `moe_pin_decode`, `moe_hot`, `pin_weights_resident`, `loop_adapter/start/end/passes`, `no_host` | `include/llama.h:359-377` | Loader plumbing for §2.1 flags; MoE/loop fields marked [EXPERIMENTAL]. |
| `llama_context_params`: `moe_cache_reserve`, `moe_profile`, `moe_hot`; `moe_cache_size` gained `SIZE_MAX = auto` | `include/llama.h:420-424` | Cache-sizing surface (upstream shares `moe_cache_size`/`moe_cache_cpu_share`; `moe_cache_reserve`/profile/hot are fork additions). |

### 4.2 ggml-level additions

* `GGML_OP_MOE_DISPATCH` / `GGML_OP_MOE_COMBINE` (`ggml/include/ggml.h:613-614`) — fork-only ops wiring the mailbox to the CPU expert worker (`49b391f8c`; executor v2 with split-expert-shape + MAX_K cap + shared capped CPU backend `4490cdce1`). Absent from upstream `ggml.h`.
* Trellis types TRL1-TRL6 / TRELLIS ops: commits exist in history (`5ca7a9215`, `cbf8d8abc`, `15d6d02a0`, `c5abf7fe6`) but the content is **NOT in the master tree** (case-insensitive grep finds no TRELLIS source; the feature arrived only through ancestry-only merge `b9470f7c4`). Do not document as available.

### 4.3 `kv_overrides` request envelope and `expert_used_count` semantics

Wire shape: any completion request may carry top-level `"kv_overrides": {"expert_used_count": N}`. The OAI chat endpoint passes unrecognized top-level body keys through to the full schema eval (validation doc req 4).

* **Parsing**: declarative schema field, `tools/server/server-schema.cpp:241-252` — only `expert_used_count` supported; must be an integer else HTTP 400; unknown keys ignored (documented in the schema description). Task envelope comment `tools/server/server-task.h:75-76`.
* **Defaults** (`tools/server/server-context.cpp:2861-2881`, resolved at queue admission):
  * cap = `max(1, min(--moe-k-cap, n_expert))` when `--moe-k-cap > 0`, else model `n_expert`;
  * field absent ⇒ `k = moe_default_k > 0 ? moe_default_k : 8`, where `moe_default_k = llama_model_n_expert_used(model)` (load-time hparams; `server-context.cpp:1241-1247`);
  * clamps: `k < 1` → 1 with `SRV_WRN`; `k > cap` → cap with `SRV_WRN`; final `k = max(1, min(k, n_expert))`. Clamps are always logged, never silent. Child tasks inherit the parent's resolved k.
* **Snapshot, never mid-request mutation**: k is resolved once in the pre-dispatch hook → `task.moe_k_effective` → `slot.moe_k_current` at launch; the admission gate makes mixed-k lanes structurally impossible while any runner exists (validation doc req 2, PASS).
* **Application point**: the target-model decode loop applies the admitted lane width each ubatch via `llama_kv_override_set(ctx_tgt, "expert_used_count", lane_k)` from `moe_active_k_snapshot()` (`tools/server/server-context.cpp:4349-4357`). The draft/spec context is a separate `llama_context` and keeps its load-time expert count. Graph side: expert aggregation bounds over the **effective runtime** `n_expert_used` (`src/llama-graph.cpp:2660-2672` — the exact defect fixed by `d835ac83a`; slicing by load-time `hparams.n_expert_used(il)` read OOB views when the override lowered k and dropped contributions when it raised k).
* **k-lane scheduling** (`tools/server/server-queue.{h,cpp}`, fields at `server-queue.h:35-51`): same-k requests run concurrently; foreign-k requests defer (`n_defers_k`, `queue_depth_by_k` counters). Promotion order: aged force-admit first, then slot-pinned promotable, then oldest-enqueued FIFO (`server-queue.cpp:97-200`). **True aging admission** (QA MAJOR-1 fix, `47cf6afbc`): an aged minority-k waiter is force-admitted at the next *safe* boundary — a release boundary where the lane is fully idle; the gate-side block keeps same-k arrivals from refilling behind the waiter, so the boundary is reached within bounded drain even under saturation (minority k cannot starve); running tasks always finish (never preempted mid-decode). Legacy behavior (pre-first-participant) preserves the old pop-deferred path via `moe_lanes_seen` (`server-queue.cpp:100-117`).
* **Mailbox interaction**: registry keys are `(routing-tensor pointer, k)` so distinct-k lanes get distinct slots sized for the right width; `k > MAX_K (64)` ⇒ `acquire()` returns -1 ⇒ classic fallback. Slot pool recycles LRU entries whose k differs from the current request (quiescence-checked) so dynamic-k churn cannot exhaust the pool into permanent fallback (`src/llama-cpu-expert-mailbox.h:34-41`, fix wave `47cf6afbc`).
* **Observability**: `/health` carries an additive `moe` block (§4.5); stderr logs lane switches, force-admits with `waited = N ms` (M-4a fix), and clamp warnings.

### 4.4 Router / `--models-dir` topology extensions

* Children are spawned with a free port, rendered args, and injected env (`tools/server/server-models.cpp:2411-2444`): `LLAMA_SERVER_ROUTER_PORT`, and for download-mode children `LLAMA_SERVER_CHILD_MODE=download` + `LLAMA_ARG_HF_REPO` + sidecar switches.
* VRAM admission control: fork-only `tools/server/server-vram.{h,cpp}`; `server_models::vram_active()` gates loading on `base_params.vram_admission && server_vram::instance().available()`; bypass under `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` (`f3a996961`). Preset options that change memory footprint participate in the admission probe via explicit tables `vram_probe_keep()` and `VRAM_OPTS[]` (`tools/server/server-models.cpp:~1550-1626`) — including `--moe-ram-mib`, `--moe-placement`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--n-cpu-moe`, `--n-cpu-ffn`, KV/rope/split options.
* Router hardening/perf commits: don't proxy to an unloading child (`9bcc3413c`); defer instead of suspending live requests under KV pressure (`e38efcd3b`); hold oversized incoming requests instead of preempting (`58d0a8498`); report KV-pool self-eviction instead of silent context loss (`eae5819bb`); mmproj identity guard + router switch safety (`f47052790`); shared per-step token-budget fairness policy (`41e92eb94`, `cac3d8560`); lazy recurrent physical-row pool with honest slot capacity (`912b88768`, `a4695e4c5`, test `fc6e5cdca`); KV disk-cache quota over shared swap root (`655cfb357`).

### 4.5 `/health` MoE block

`GET /health` (and `/v1/health`, public routes `tools/server/server.cpp:271-272`) returns an strictly additive payload `{"status":"ok","moe":{…}}` built at `tools/server/server-context.cpp:5372-5384` from `server_queue::moe_stats_json()` (`tools/server/server-queue.cpp:283-315`):

```json
{"enabled": bool,            // any MoE-participant task seen yet (moe_lanes_seen)
 "active_k": int,            // currently admitted lane width
 "running_by_k": {"k": n},   // runners per k
 "queue_depth_by_k": {"k": n},
 "n_switches": int, "n_defers_k": int, "n_age_promotions": int,
 "max_waited_ms": int,       // longest current deferred wait
 "age_switch_ms": int}       // aging threshold in effect (default 60000)
```

Safe during sleeping (queue state only). Caveat: under `--models-dir`, the parent's queue is empty, so this block reads zeros on the parent — query the child server (current-state.md). Baseline builds without the feature return plain `{"status":"ok"}` (validation doc R3/live capture).

---

## 5. Model-preset integration

* The preset machinery itself (`--models-dir`, `--models-preset`, ini parsing) is **upstream** — present in both trees (§2.2). What the fork adds around it:
  1. **Fork flags are preset citizens**: `--moe-ram-mib`, `--moe-placement`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--n-cpu-moe/-ffn`, `-cmoe` etc. appear in the VRAM-probe keep-table and `VRAM_OPTS[]` signature table (`tools/server/server-models.cpp:~1550-1626`), and preset options resolve by `LLAMA_ARG_*` env name **or** any CLI alias (negated forms included) so cache signatures and admission accounting don't silently miss (`vram_preset_opt()` comment, same region). Every fork flag in §2.1 has an `LLAMA_ARG_*` name usable in `models.ini`.
  2. **Child env injection** for router mode (§4.4).
  3. **Load-time default k for dyn-k**: presets/deployments pin the BF16 model's load-time `expert_used_count` (via `--override-kv` metadata) so requests **without** the field fall back to that k — verified live 2026-12-09: "preset fallback k=16 honored (load-time default + warmup moe_k=16; child proc gets --override-kv int:16)" (current-state.md). Fallback chain when nothing is configured: `moe_default_k` (hparams) → 8 (§4.3).
  4. Deployment preset example (operational config, not repo defaults — current-state.md "Config in force"): `ctx-size=262144`, `ubatch-size=256`, `moe-ram-mib=4096`, `cache-ram=1024`, `lazy-mode=on`, `sequential-load=true`, `tensor-split=22g,11g`, `split-mode=layer`, `load-mode=dio`, `spec-type=draft-mtp`, `moe-pin-decode=true`, `moe-profile=auto`.
* Key-naming gotcha: the lazy-loading preset key is `lazy-mode`, not `lazy-load` (`qwen4-35b-a3b-port-2026-12-04.md`).

---

## 6. Performance subsystems and their default state

### 6.1 MoE CPU-expert mailbox — **default OFF (env-gated)**

State that plainly: **the mailbox is off unless `LLAMA_MOE_MAILBOX` is set non-zero** (`src/llama-cpu-expert-mailbox.cpp:461-466`); with it off, `acquire()` returns -1 and everything rides the classic `build_moe_ffn` graph path (`src/llama-cpu-expert-mailbox.h:8-9`). Capacity constants: `MAX_NTOK = 17` decode tokens per slot, `MAX_K = 64` experts per token (`.h:26,30`); larger batches fall back to the classic path. Worker skeleton `db7a5a4d8` → op wiring `49b391f8c` → private schedulers + host-residency gate + mbox debug `033f019fb` → batch-cap/publication-race fix `3fb9dd98b` → v2 executor (split shapes, MAX_K cap, shared capped CPU backend, engagement telemetry) `4490cdce1` → merge `f0d847eaf` → LRU eviction + true aging + waited-ms observability `47cf6afbc`. Live status as of the 2026-12-07 measurement window: patched builds showed **no regression mailbox-OFF** and mailbox-ON never engaged (272/272 gate evals nil handles — the VRAM expert cache it overlaps was never built); numerics gates byte-identical (wiki `moe-mailbox-window-2026-12-07.md`, `moe-mailbox-v2-design-2026-12-07.md`, `moe-mailbox-overlap-design-2026-12-06.md`).

### 6.2 Per-request dynamic expert count (dyn-k) — default OFF unless requested

Inactive unless a client sends `kv_overrides.expert_used_count` (§4.3). History: introduced `9a70c5166` (P1, 17 files +429/−24); quarantined 2026-12-09 after runtime-override misbehavior on Qwen4-35B-A3B-+BF16 (word-salad for k≠16, decode stall on k switch-back; evidence wiki `dyn-k-runtime-defect-2026-12-09.md`); root-caused to load-time-bounded expert aggregation and **fixed + unquarantined 2026-12-10** by `d835ac83a` (bound over effective runtime `n_expert_used`; comment `src/llama-graph.cpp:2660-2672`). Live prod matrix PASS at k = none/4/8/18/32/64 plus a concurrent pair. Client-side orchestration (Hermes plugin `dyn-expert-moe`, caps qwen4=256 client-side, provider gate `optium_fork: true`) lives outside this repo and was staged-only as of writing (current-state.md).

### 6.3 Tiered MoE placement — default OFF

`--moe-ram-mib` defaults 0 = disabled (`common/common.h:624`); whole subsystem marked [EXPERIMENTAL] in `include/llama.h:364-368`. Solver runs pre-load (`llama_moe_solve_early`); profile/hot seeding via `--moe-profile`/`--moe-hot`. Named `strata`/`basalt` modes reverted (`fe8e72f79`) — kept Inkling support, CUDA placement fix and kernel work from that line. Capacity limits measured in wiki `moe-tiered-placement-limits.md`, `moe-cache-capacity-limits.md`.

### 6.4 Sequential loading — opt-in

`--sequential` (§2.1). Direct-I/O source tier + bounded host cache `05f980730`; per-backend split budgets `673a02ab9`; multi-GPU fixes `c7e1b7f7b`, `1dabfb096`; VRAM partition + streaming windows `ffed47df6`; RAM/disk weight tiers `4d0f56b4f`; FreeToken integration stack (phases `cad3057b0`…`62ef4af0f`, CI/validation harnesses, docs `integration/FREETOKEN_STACK.md`). Design: `docs/architecture-sequential-loading-v2.md`.

### 6.5 Server KV/scheduling performance

GPU agent cache materializer + inactive-agent KV residency + cross-slot-switch state persistence (`8082678a7`, `7e82d7ea7`, `c362b9283`); KV hot-path allocation/mask bookkeeping reductions (`67ea0ed23`, mirror `a69dd5eac`); q8/q5 KV FlashAttention compiled by default (`695812296`); speculative: verification synchronized once per batch (`36b9ed564`), stop-at-EOG preserving reusable prefix (`50fa6fef4`), ngram power-of-two masks (`e11f1f59a`, `1e88da76a`), initialized cached speculative state (`12439ac97`); grammar: completed stack treated as end-of-sequence instead of aborting (`9b6f9d4e5`); LoRA: crash fix for ternary/rotated-basis models (`64541727d`) and `adapter.type=taardis-lora` acceptance implying rotated_basis so old builds refuse V3 loudly (`7c27936e9`, `53913a212`/`c2428c0a0`); wide-MoE scheduler `graph_inputs` growth (`b31cd758d`); NCCL allreduce optimization (`401017efb`).

### 6.6 Kernels and quantization

* Indexed-bias FLASH_ATTN_EXT surface: ggml API `9fc6bc8a8`, CUDA reads `e92a03127`/`080f961a2`, CPU accept `8541de286` (port of #33016), per-head mask tests `ae0714bc9`, vec-kernel per-head mask `422624100`; non-contiguous SCALE handling `0ce8ceaf5`/`64b8c8f3f`, softcap fusion guard `a05ed58bf`, view-assert drops `09375036c`/`78b1b0fc9`.
* Flash-Next MoE decode speedup ~3x + illegal-launch fix (`6b86e7547`).
* Ternary stack (TAARDIS): fused ternary GEMV `def329ef5`; q1_t decode kernel evolution `3296519a5`→`fc38e2f97`→`42637f063`→`e20d966c1`→`5ee48085c`; Q1_T_g128 weight type + AVX2 `e08f1f86c` (+ shuffle fixes `6787a9640`, `02e0fd195`); ternary KV types Q1_0_g128 (~4x vs q8) `54379f34b`, Q1_T_g128 (1.75 bpw) `3e38dbec9`, rotated-trit q1_r_g128 k1 KV (+38% quality, pure ternary, no graph change) `7463aa641`; forge rotation golden tests + converter KV table + loader guard + graph hook `7f79b8a1c`; CUDA dequant+cuBLAS paths `1c390e33b` (enum 43), `6ebe9e66e` (enum 44), SET_ROWS KV write `d89b8ddc4`, `0e5e1ada1`, tests `53958b0f6`, `a4a828e5a`; enum renames vs upstream: `LLAMA_FTYPE_MOSTLY_Q1_0_g128 = 42`, `Q1_T_g128 = 43`, plus Prism `PQ2_0 = 141`, `PQ2_0_LEGACY = 142`, `PTQ1_0 = 143` (`include/llama.h:158-166` region on master — note upstream uses 42 for F8_E4M3, so enum values **diverge** between trees); Hadamard generator exposure `dcf4df05a`; Lloyd-scale KV write parity `7eaf55964`; fattn-vec scratch fixes `d81d0f9fa`, `aa8865870`.
* UVM host-zeroing so idle KV stops evicting weights (`b1c69598c`, refined `f464fc1a5`; opt-out `GGML_CUDA_UVM_CLEAR_DEVICE`).
* Turing-specific: full 8-warp block for Q2_0 decode (`1295391d9`, replayed `518389162`); gated-delta-net MMA kernels are Ampere+-only — RTX 2060 falls back to slow SIMT (diagnosis, wiki current-state 2026-12-06; kernels tracked in `turing-gdn-kernels-2026-12-06.md`, branch unmerged).
* Bonsai PQ2/PTQ1 support + CUDA dispatch/MTP fallback completion + Hadamard/Prism alignment + MMQ kernels enabled (`6e73a59de`, `076991f0f`, `997e16572`, `60c5fdc5c`; loader helper `ggml/src/ggml-cuda/mmq-bonsai-load.cuh`).
* CUDA graph replay default ON (§1.1); q8/q5 FA default (§6.5).

### 6.7 Quantized training (NQP) — foundations, workflow WIP

Fork-only subsystem `src/llama-train-*` + `ggml/src/ggml-cuda/apply-update.cu`. Milestones: measurement probe M0 `9f3903b12`; L2_NORM VJP via rms_norm identity M1 `6ff827b58`; CUDA OUT_PROD for quantized src0 (135x vs CPU fallback) M1b `7d32b5818`; trainable discovery 507/507, SIGMOID VJP M2 `5b9bfc128`; block-fused + frozen-scale requantized updates M3 `69afe613a`, `f42730e20`, device-twin fused in-place update 11-13x faster than CPU `ee1e1bd9a`; `ggml_graph_split` segmentation d03a52d37; NVMe train pager fe1168bd1; writable-weights promotion fee591b9a; M4 gradient-engine campaign `47ca9baf5`…`fd47e73d8` ending "**M4b — one real optimiser step, gate passed**" (segmented backward; engine no longer double-frees graph context). Related: differentiable-graph promotion `6d5e04709`, teacher/student corpus pipeline (`172a5415c`…`d25b82b11`), finetune executable integration (`153f2b4cd`), bounded stochastic rounding `f5094fbd9`. In-repo status docs: `docs/ternary-training-architecture.md`, `docs/ternary-training-status-2026-09-19.md`; README bullet: higher-level training workflow still under development.

### 6.8 Model-support ports

* **Qwen4 / Qwen4Exp (Qwen3.8-Flash-Next)**: upstream PR #33626 cherry-pick `be394b462`, build fixes `a4ec51865`, merged-tensor port `4eacaf664`; arch addition `9f35ccce7` + fix series (`67cc5d4fc`, `5e62ee512`, `dbcce3be2` sequential+dio path, `d220b2744`, `3348b7d09`, `ef573d558` recurrent-state rollback, `feb6c0654` `-sm tensor`, `335728d63` indexer V-cache skip); looped-core variant §2.1; DFlash hc-stream collapse fix `373654656` (deployed + verified live 2026-12-06, wiki `dflash-hc-fix-2026-12-06.md`).
* **Dory**: core architecture `45d3e428b`/`f873ebbac`, metadata registration `0bd0c0bdd`, BF16 scale CPU placement fixes `6c7b75c81`/`9e2f3be39`, physical-block weight placement for repeated execution layers `f6dce9feb`, auto-fit corrections `3834b4ae1`; the `dory-support` branch merge is ancestry-only (`7355fa128`) because evolved form was already in HEAD.
* **Inkling2**: mtmd vision encoder/projector `03c792e57`, DSpark markov-head RNN state `f2bc75751`, draft-block context carry `849994802`, row-clamp kernel fusion `37dc3a6f2`; situ-FFN activation fusion measured neutral and excluded (`cecb58a40` wip; ancestry-only merge `7784e62b0`).
* **DeepSeek V4**: sync `bc000d61d`, validation `4012e1180`/`94abc6349`.
* **Fable MoE prefill**: host-visible expert-ID compaction, expert-weight prefetch, accelerator registration for mmap-backed spans (branch lineage `b8b0faf04` et al.; upstream branches cited in README).
* Upstream-PR backports into the fork line include MoE-cache graph-node reserve #32636, zero-block MMQ guard #32566, Pascal mvq-fusion gate #32239 (`477263193`), `--ple/--shard` #31185 (`759871627`), indexed-bias #33016 (`8541de286`).

---

## 7. Ancestry-only WIP merges (content NOT applied — excluded from this inventory)

These merge commits are reachable from `master` but deliberately took **no content** (each preserved under a `backup/consolidation/*` or `backup/pre-consolidation/*` tag). None of their features should be assumed present:

| Merge | Subject | Tag |
|---|---|---|
| `7784e62b0` | wip/situ-fusion-neutral (measured neutral) | `backup/consolidation/wip/situ-fusion-neutral` |
| `97a04a4f3` | wip/mtp-ngram-chaining (known perf regressions) | `backup/consolidation/wip/mtp-ngram-chaining` |
| `b9470f7c4` | feat/nariq-trellis (TRL1-6 + sm_75 kernels) | `backup/consolidation/feat/nariq-trellis` |
| `73f654f9a` | perf/uvm-clear-host (superseded by direct commits `b1c69598c`/`f464fc1a5`) | `backup/consolidation/perf/uvm-clear-host` |
| `6d5ccb39a` | rebase/b2-replay | `backup/consolidation/rebase/b2-replay` |
| `b595d7503` | rebase/b1-merge (upstream `72a780e6a` merge line; cutover gated on B3/B4) | `backup/consolidation/rebase/b1-merge` |
| `5868a2580` | port-c943331 (content evolved in master) | `backup/consolidation/port-c943331` |
| `7355fa128` | dory-support (66 conflicts; evolved form in HEAD) | `backup/pre-consolidation/dory-support` |
| `2cc2a72fe` | optium/p0-candidate (224 conflicts vs evolved dory code) | `backup/pre-consolidation/optium-p0-candidate` |

Tree-level spot checks confirm absence where claimed: no TRELLIS sources, no `situ_fusion`/`mtp_ngram`/`ngram_chain` symbols anywhere in `src/`+`common/` on master.

---

## 8. Known limitations and caveats

1. **Dyn-k verified band: k ∈ [4, 64] for Qwen4-35B-A3B-+BF16.** Live prod matrix PASS at k = none/4/8/18/32/64 (2026-12-10, `d835ac83a`); caps pinned qwen4→64, floors qwen4→4. Outside the band: k=256 (full width) degenerates — treated as physics, capped out; k=2 weak — floored (wiki `current-state.md` 2026-12-10 entry). The **server-side** `--moe-k-cap` is a single int per server instance; model-specific caps live client-side (validation doc note N1), consistent with one-model-per-child topology.
**MAX_K = 64**: requests above 64 experts/token always ride the classic path (`src/llama-cpu-expert-mailbox.h:30`)**.
3. **Non-generation tasks and lanes (QA M-3)**: EMBEDDING/RERANK/DECISION tasks join lanes at their resolved k, but the `llama_kv_override_set` application point exists only in the target decode loop — those tasks occupy lanes while their encode runs at the last-set/default width. Benign for a perf knob; whether P4 changed this is **UNVERIFIED** (finding recorded 2026-12-09 in `dynamic-expert-count-validation-2026-12-09.md`).
4. **Version stamps lag HEAD**: built binaries can report an older configure-time commit (I-1). Verify deployments by symbols/behavior.
5. **Parent `/health` moe stats are zeros** under `--models-dir` (children do the work) — §4.5.
6. **`--moe-ram-mib` help-text/default mismatch** — §2.1 (help says 4096, struct default 0).
7. **`docs/moe-tuning-verified.md` references `moe-mode = strata`** while named strata/basalt modes were reverted (`fe8e72f79`); treat that doc's mode line as possibly stale — current `LLAMA_MOE_MODE` acceptance **UNVERIFIED**.
8. **Enum divergence**: fork `LLAMA_FTYPE_MOSTLY_*` values 42/43 mean Q1_0_g128/Q1_T_g128, whereas the upstream ref uses 42 for F8_E4M3 (§6.6). GGUFs/configs are not interchangeable across the trees at those enum values.
9. **Untracked local artifacts** in the checkout (`examples/logits-dump/`, `tools/hermes_corpus.py`) are not part of any commit referenced here.

---

## 9. Divergences: present upstream, absent from the fork

Not fork modifications, but known gaps at the compared refs (reconciliation tracked in wiki `rebase-plan.md`):

* Server modules absent from the fork tree though present at the merge base and upstream tip: `server-realtime.{cpp,h}`, `server-connect.{cpp,h}`, `server-models-sched.{cpp,h}`, `server-slot-sched.{cpp,h}`, `tools/connect/`. Because the corresponding merge lines are ancestry-only (§7), whether these were deliberately dropped or never taken is **UNVERIFIED** — do not assume intentional removal.
* `enum llama_dflash_variant` (values NONE/-1, DFLASH, DFLASH2, DSPARK, LILICORR) and the `llama_batch_ext` deprecation commentary exist upstream only.
* Upstream-only flags (§2.2 end), upstream-only env knobs (large `GGML_OPENCL_*`/`GGML_VK_*` sets incl. `GGML_VK_KEEPALIVE`, `GGML_RPC_NO_BACKEND_COMMUNICATOR`, `LLAMA_MOE_CACHE_DIRECT_IO`, `LLAMA_MOE_RANDOM_ROUTING`, hexagon options), upstream-only CMake options (`LLAMA_CONNECT`, `GGML_HRX`, SYCL XMX, Adreno bin kernels), upstream docs `docs/moe-cache.md`, `docs/tts-norm-patterns.md`.

---

## 10. Verification appendix

Commands used for this inventory (run 2026-12-10 in `/opt/llama.cpp-optium`, no network fetches):

```
git rev-parse HEAD master upstream/master          # d835ac83a / d835ac83a / 2ed8d0971
git merge-base upstream/master master              # 72a780e6a
git log --oneline upstream/master..master | wc -l  # 390
git diff --stat upstream/master...master -- common/arg.cpp include/llama.h tools/server/ src/
# two-tree symbol/flag/env set-diffs:
git show master:common/arg.cpp   vs git show upstream/master:common/arg.cpp   (option-name sets)
git grep getenv(...) over each ref (':!vendor')                              (env-name sets)
git grep -c <symbol> <ref> -- include/llama.h                                 (API presence per ref)
git ls-tree --name-only <ref> <dir>                                           (file presence per dir)
git log --oneline upstream/master..master -S"<pattern>"                       (attribution; merges skipped)
git cat-file -e 72a780e6a:<path>                                              (merge-base presence)
```

Behavioral citations were read directly from `master` working-tree files at the line numbers given. Everything not carrying a `file:line`, commit SHA, or wiki-note citation in this page is either omitted on purpose or marked **UNVERIFIED**.
