# llama.cpp

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?filter=v*&color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v0)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/issues?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3Aallozaur%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Alhez%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## llama.cpp-optium fork

This repository tracks upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) and adds experimental functionality for large-model inference on memory-constrained, heterogeneous systems. Upstream behavior remains the default unless a fork-specific option is enabled.

### Optium fork extensions

The complete, citation-backed inventory of fork modifications vs upstream — build/deploy differences, every custom CLI flag, environment variable, public C API addition, server extension (the `kv_overrides.expert_used_count` envelope, MoE k-lane scheduling, the `/health` `moe` block), performance subsystems and their default states, and known limitations — is documented in **[docs/OPTIUM-FORK.md](docs/OPTIUM-FORK.md)**. Headlines not covered below: per-request dynamic MoE expert count (dyn-k), the env-gated CPU-expert mailbox (default OFF), tiered MoE placement, qwen4exp looped-core execution, and router VRAM admission.

### Additional functionality

- **Sequential storage-backed loading** - inspired by [AirLLM](https://github.com/lyogavin/airllm)'s layer-wise inference for models larger than accelerator memory, then extended with heterogeneous MoE serving techniques from [FlashML FreeToken](https://github.com/FlashML-org/FreeToken). `--sequential` / `--sequential-load` streams model weights through bounded host and per-device windows so a model does not need to fit in aggregate RAM and VRAM. The implementation supports mmap and direct-I/O source tiers, multi-GPU routing, automatic fitting, split-scoped allocation, and overlapped CUDA transfer/compute where supported. See [the architecture document](docs/architecture-sequential-loading-v2.md), [FreeToken integration notes](integration/FREETOKEN_STACK.md), and [general integration notes](integration/README.md).
- **Fable MoE prefill optimizations** - ported from Fable's [`thecodacus/llama.cpp`](https://github.com/thecodacus/llama.cpp) fork, specifically the [`fable5/host-register`](https://github.com/thecodacus/llama.cpp/tree/fable5/host-register) and [`fable5/prefetch-experts`](https://github.com/thecodacus/llama.cpp/tree/fable5/prefetch-experts) branches. The local integration adds host-visible expert-ID compaction, expert-weight prefetch, and accelerator registration for mmap-backed spans to reduce MoE prefill transfer and residency overhead. Sequential/direct-I/O mode remains separate from whole-model pinning.
- **Multi-pass generation** - originally implemented in this fork in [`5588182f7`](https://github.com/twinlunarstarz-dev/llama.cpp-optium/commit/5588182f70e9c8700019fb4a50899dde2a403ba3). `--passes N` generates hidden same-model candidates and selects a result with a same-model judge. `N=1` preserves normal generation.
- **Extended speculative and MTP placement** - based on llama.cpp's upstream speculative-decoding framework and selective MTP loading from [PR #26296](https://github.com/ggml-org/llama.cpp/pull/26296). This fork preserves local model-loader and router support for MTP draft loading, draft-device selection, separate draft KV types, and backend draft sampling across direct server and `models.ini` deployments.
- **Optional LMCache daemon reuse** - integrates the generic object protocol from [LMCache](https://github.com/LMCache/LMCache). `--lmcache HOST:PORT` or `lmcache = HOST:PORT` in a model preset stores versioned llama.cpp sequence-state objects in LMCache's bundled TCP daemon for cross-process prompt-prefix reuse. This is generic CPU-RAM object reuse, not LMCache's vLLM/SGLang connectors or tiered-storage engine. Failures fall back to the normal local prompt cache and prefill path. See [server options](tools/server/README.md#server-specific-params).
- **Quantized training foundations** - originally developed in this fork in [`6d5e04709`](https://github.com/twinlunarstarz-dev/llama.cpp-optium/commit/6d5e04709b1583620f5f5cb205fe64da582dda18), building on llama.cpp and ggml tensor/quantization primitives. It includes quantized training primitives, stable tensor identity, and transactional checkpoint state used by the fork's ongoing full-parameter 4-bit GGUF training work. The higher-level training workflow is still under development.
- **CUDA and scheduler tuning** - combines local work with selected upstream llama.cpp fixes. Fork-specific work includes wide-MoE scheduler growth, sequential external-allocation handling, CUDA graph and prefetch integration, and configurable NCCL BF16 crossover behavior; the current tree continues to track [upstream llama.cpp](https://github.com/ggml-org/llama.cpp) for CUDA, Flash Attention, and scheduler improvements.

### LMCache example

Start an LMCache bundled daemon separately, then point `llama-server` at it:

```sh
llama-server -m model.gguf --lmcache 127.0.0.1:65432
```

For router deployments, the same option can be set per model or globally in `models.ini`:

```ini
[*]
lmcache = 127.0.0.1:65432
```

Use `cache-ram = 0` with `lmcache` for remote-only prompt-state reuse, or retain a nonzero `cache-ram` value to use both the local and remote caches. Text prompts are supported; multimodal prompt states are intentionally not exported.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
