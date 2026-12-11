<p align="center">
  <img src="assets/logo.svg" alt="Triskelor" width="180">
</p>

<h1 align="center">Triskelor</h1>

<p align="center">Run a 35B mixture-of-experts model on a laptop's CPU, iGPU and NPU at once.</p>

<p align="center">CPU &nbsp;+&nbsp; Radeon iGPU &nbsp;+&nbsp; XDNA2 NPU</p>

<p align="center">One model. Three processors. About 15 GB of RAM.</p>

<p align="center">
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/docs-online-31708e?logo=readthedocs&logoColor=white" alt="docs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-5b4bd6?logo=apache&logoColor=white" alt="license"></a>
  <a href="docs/building.md"><img src="https://img.shields.io/badge/C%2B%2B-20-00599c?logo=cplusplus&logoColor=white" alt="C++20"></a>
  <a href="docs/building.md#engine"><img src="https://img.shields.io/badge/platform-Windows%2011-0078d4?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI+PHBhdGggZD0iTTAgMGgxMXYxMUgwem0xMyAwaDExdjExSDEzem0tMTMgMTNoMTF2MTFIMHptMTMgMGgxMXYxMUgxM3oiLz48L3N2Zz4=" alt="platform"></a>
  <a href="https://ryzenai.docs.amd.com/"><img src="https://img.shields.io/badge/NPU-AMD%20XDNA2-ed1c24?logo=amd&logoColor=white" alt="NPU"></a>
  <a href="https://huggingface.co/HaianCao/Triskelor-Qwen4-35B-A3B"><img src="https://img.shields.io/badge/weights-Hugging%20Face-ffcc4d?logo=huggingface&logoColor=black" alt="weights"></a>
  <a href="https://github.com/HaianCao/Triskelor/releases"><img src="https://img.shields.io/badge/release-v1.0.0-e8743b?logo=github&logoColor=white" alt="release"></a>
</p>

Triskelor is a C++ inference engine, written from scratch, for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on an AMD Ryzen AI laptop. No llama.cpp, no PyTorch, no ONNX Runtime: its own kernels for AVX-512, [Direct3D 12 compute](https://learn.microsoft.com/windows/win32/direct3d12/direct3d-12-graphics) and the [XDNA2 NPU](https://github.com/Xilinx/mlir-aie), its own model format, tokenizer, chat template and HTTP server.

## Features

- **All three processors.** Routed experts and dense prefill on the NPU; output head, recurrence and sparse attention of prefill on the iGPU; the rest on the CPU, overlapped with the NPU.
- **Experts streamed from SSD.** A pinned cache of up to 7,281 experts in RAM, with next-layer prediction and read-ahead, so 18 GB of expert weights need not fit in memory.
- **Compact model.** 4.5-bit experts and dense weights (calibrated per input column), 4-bit n-gram table, int8 K/V cache.
- **Speculative decoding** with the model's multi-token-prediction head, exact under sampling.
- **Text, images and video** input (vision encoder on the CPU).
- **OpenAI and Anthropic compatible server** (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`), tool calls, streaming, prompt-state reuse.
- **Terminal chat** with reasoning effort levels.

## Performance

Measured on a Ryzen AI 7 350 (XDNA2 NPU, Radeon 860M, 32 GB LPDDR5X), Windows 11, plugged in, NPU in turbo mode. Details and method: [docs/performance.md](docs/performance.md).

| context | slots | decode | decode with MTP | server RAM |
|---|---|---|---|---|
| 32k | 7281 | 19.2 tok/s | 26.3 tok/s | 15.2 GB |
| 64k | 7281 | 18.1 tok/s | 25.7 tok/s | 15.6 GB |
| 128k | 7281 | 16.8 tok/s | 23.4 tok/s | 16.4 GB |
| 256k | 6530 | 14.6 tok/s | 19.5 tok/s | 17.0 GB |

Prefill runs at 200–250 tokens/s. The MTP column is greedy decoding of a text that repeats parts of its input; under sampling the gain is smaller (code +14–35%, prose within ±10%).

Quality against the bf16 checkpoint: perplexity +2.4% for the 4.5-bit weights, a further +0.16% for the int8 K/V cache.

## Requirements

| | |
|---|---|
| Processor | AMD Ryzen AI with an XDNA2 NPU and a Radeon iGPU (tested: Ryzen AI 7 350) |
| Memory | 32 GB |
| Disk | about 33 GB for the model, on an NVMe SSD |
| OS | Windows 11 with the [AMD NPU driver](https://ryzenai.docs.amd.com/) |
| Build | [Visual Studio 2022 or 2026 Build Tools](https://visualstudio.microsoft.com/downloads/) (Desktop C++, LLVM OpenMP, Windows SDK), Python ≥ 3.10, [XRT Windows SDK 2.21.75](https://github.com/Xilinx/XRT/releases/tag/2.21.75) (auto-installed into `third_party\XRT` by `scripts\setup.ps1`, or reused from `C:\Xilinx\XRT`) |

## Quick start

1. **One-command setup, build and model download**

```powershell
git clone https://github.com/HaianCao/Triskelor.git
cd Triskelor
.\scripts\setup.ps1 -Build -DownloadModel
```

This checks the AMD NPU driver and Visual Studio toolchain, downloads XRT Windows SDK 2.21.75 (SHA-256 verified) into `third_party\XRT` if not already at `C:\Xilinx\XRT`, creates `.venv` from [requirements.txt](requirements.txt), builds `build\triskelor.exe`, and downloads the weights and compiled NPU designs from [Hugging Face](https://huggingface.co/HaianCao/Triskelor-Qwen4-35B-A3B) into `models\triskelor`.

<details>
<summary>Or run each step manually</summary>

```powershell
git clone https://github.com/HaianCao/Triskelor.git
cd Triskelor
.\scripts\setup.ps1
.\scripts\build.cmd --target triskelor
.\.venv\Scripts\hf download HaianCao/Triskelor-Qwen4-35B-A3B --local-dir models\triskelor
```

</details>

2. **Chat**

```powershell
.\build\triskelor.exe models\triskelor\qwen4-35b-a3b --chat --npu models\triskelor\npu --mtp
```

3. **Or serve an API**

```powershell
.\build\triskelor.exe models\triskelor\qwen4-35b-a3b --serve --npu models\triskelor\npu --mtp --max-ctx 131072
```

Then point any OpenAI client at `http://127.0.0.1:8000/v1`, or open that address in a browser for the built-in chat page.

Run `triskelor.exe` without arguments for every option. For stable speed numbers set the NPU to turbo mode: `xrt-smi configure --pmode turbo`.

## Documentation

| | |
|---|---|
| [Architecture](docs/architecture.md) | what runs where, and why |
| [Building](docs/building.md) | engine, NPU designs, tests |
| [Server API](docs/api.md) | endpoints, parameters, state reuse, security |
| [Model format](docs/model-format.md) | the `.myllm` layout and how to export it |
| [Performance](docs/performance.md) | measurements, memory limits, environment switches |
| [Design notes](docs/design-notes.md) | what was tried, what worked and what did not |

## Repository layout

```
src/app          program: command line, chat, server, generation loop
src/model        Qwen4 layers: gated DeltaNet, sparse attention, MoE, vision, expert cache
src/kernels_cpu  AVX-512 kernels
src/gpu          Direct3D 12 kernels and HLSL shaders
src/npu          XRT host code
src/kernels_npu  AIE kernels and design generators (mlir-aie)
src/host         model files, tokenizer, chat template, JSON
tools            export and quantization pipeline, reference model
tests            unit tests (C++) and end-to-end checks (Python)
```

## Built with

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) — the model
- [mlir-aie / IRON](https://github.com/Xilinx/mlir-aie) — NPU kernel toolchain
- [Xilinx Runtime (XRT)](https://github.com/Xilinx/XRT) — NPU host API
- [Direct3D 12](https://learn.microsoft.com/windows/win32/direct3d12/direct3d-12-graphics) and [DirectX Shader Compiler](https://github.com/microsoft/DirectXShaderCompiler) — iGPU compute
- [AVX-512](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html) and [LLVM OpenMP](https://openmp.llvm.org/) — CPU kernels
- [Windows Imaging Component](https://learn.microsoft.com/windows/win32/wic/-wic-lh) and [Media Foundation](https://learn.microsoft.com/windows/win32/medfound/microsoft-media-foundation-sdk) — image and video decoding

Ideas it implements: [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [Hyper-Connections](https://arxiv.org/abs/2409.19606), [speculative decoding](https://arxiv.org/abs/2211.17192).

## Limitations

- One model (Qwen4-35B-A3B) and one machine class. Slot counts and a few thresholds were measured on the tested laptop.
- One request at a time; others wait in a queue.
- Decoding on the NPU path is not bit-reproducible: which experts run on the NPU depends on the cache state.
- Windows only.

## License

[Apache-2.0](LICENSE). The model weights keep the license of Qwen4-35B-A3B (Apache-2.0). See [NOTICE](NOTICE).
