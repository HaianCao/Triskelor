# Building

## Engine

Requirements: Visual Studio 2022 or 2026 (or Build Tools, with Desktop development with C++, C++ CMake tools, LLVM/OpenMP runtime, and Windows 10/11 SDK for `dxc.exe`), Python ≥ 3.10, and [XRT Windows SDK 2.21.75](https://github.com/Xilinx/XRT/releases/tag/2.21.75). Only Release builds work: the XRT DLL shipped with the driver needs the release C++ runtime.

Run the setup script once to verify tools, download XRT SDK into `third_party\XRT` (reusing `C:\Xilinx\XRT` if already installed), create `.venv` from `requirements.lock` (exact versions with hashes, for CPython 3.13), and build:

```powershell
.\scripts\setup.ps1 -Build
```

Useful `setup.ps1` flags:

| flag | effect |
|---|---|
| `-Build` | build `triskelor.exe` (or all targets when combined with `-Dev`) |
| `-DownloadModel` | download `HaianCao/Triskelor-Qwen4-35B-A3B` into `-ModelDir` (default `models\triskelor`) |
| `-Dev` | also install `requirements-dev.txt` (adds PyTorch, Transformers, PyAV, pytest; version ranges, not locked) |
| `-Unlocked` | use the version ranges of `requirements.txt` instead of `requirements.lock` (automatic on a Python other than 3.13) |
| `-ModelRevision <commit>` | Hugging Face commit to download (default: the tested one pinned in `setup.ps1`) |
| `-NpuToolchain` | clone and configure pinned `mlir-aie` (requires CPython 3.13) |
| `-XrtRoot <path>` | use or install XRT SDK at a custom path |

Or invoke the build script directly after setup:

```powershell
.\scripts\build.cmd
```

The program is `build\triskelor.exe`. Extra arguments are passed to `cmake --build`:

```powershell
.\scripts\build.cmd --target triskelor
```

`CMakeLists.txt` checks `XRT_ROOT`, `C:\Xilinx\XRT`, and `third_party\XRT` automatically. Without XRT the build succeeds and `--npu` is unavailable (pass `-DXE_REQUIRE_NPU=ON` to fail if XRT is missing). Other CMake options: `-DXE_OPENMP_LLVM=OFF` (MSVC OpenMP), `-DTRISKELOR_TESTS=OFF`, `-DXRT_ROOT=...`.

## NPU designs

The compiled designs come with the model on Hugging Face. Build them only to change the kernels. Windows XRT SDK 2.21.75 ships `pyxrt` bindings for **CPython 3.13**, so rebuilding NPU kernels requires Python 3.13 and [mlir-aie](https://github.com/Xilinx/mlir-aie) (tested at commit `a08e3aba76a1232724acee81e4436e57110f695f`, `mlir-aie==1.4.6.dev116+g0b57a9b`, `llvm-aie==22.0.0.2026120415+f09f544d`).

Install the pinned NPU kernel toolchain and rebuild all 8 designs (`build\npu\` by default):

```powershell
.\scripts\setup.ps1 -NpuToolchain
.\scripts\build_npu.cmd
```

If you use an existing `mlir-aie` checkout, set `$env:MLIR_AIE_DIR = "C:\path\to\mlir-aie"` instead (`scripts\npu_env.cmd` auto-detects `third_party\mlir-aie` when `MLIR_AIE_DIR` is unset). From `src\kernels_npu`:

| design | script | arguments | used for |
|---|---|---|---|
| `ffnx5_g64` | `expert_ffn.py` | `--cols 5 --xper 1` | experts at decode |
| `ffnx8_g64` | `expert_ffn.py` | `--cols 8 --xper 1` | with `--npu-cols 8` |
| `ep8_g64` | `expert_pf2.py` | `--cols 8` | experts at prefill |
| `gp_k8_n8192_g64`, `gp_k8_n4096_g64`, `gp_k16_n2048_g64` | `gemm_pf.py` | `--ktot K --ntot N` | dense projections at prefill |
| `hcd_k32_n256_g64`, `hcu_k1_n8192_g64` | `gemm_pf.py` | `--mode 1` / `--mode 2` | hyper-connection pairs |

`$env:Q4G = "64"` selects 64-wide quantization groups (suffix `_g64`). With `--xclbin-path` and `--insts-path` a script only compiles; without them it also runs the design and compares it with the reference.

```powershell
$env:Q4G = "64"
..\..\scripts\npu_env.cmd gemm_pf.py -d npu2 --ktot 8 --ntot 8192 --xclbin-path ..\..\kernels\gp_k8_n8192_g64.xclbin --insts-path ..\..\kernels\gp_k8_n8192_g64.bin
```

A missing design is not an error: that part runs on the CPU.

`experts_pin.i32` in the design directory lists the experts to keep resident (int32 values `layer * 256 + expert`, most used first).

## Tests

Install the core Python dependencies (`.\scripts\setup.ps1`, or `pip install --require-hashes -r requirements.lock`) for the PyTorch-free reference model, golden generators, and server checks, or `-Dev` (`pip install -r requirements-dev.txt`) for Hugging Face PyTorch/Transformers parity tests (`test_ref_model.py` HF comparison, `template_check.py`, `tools/vision_hf_check.py`).

C++ unit tests compare the layers with golden data produced by the reference model (`tools/ref_model.py`, needs PyTorch-free NumPy only):

```powershell
python tests\python\make_gdn_golden.py --help
.\build\test_gdn.exe <golden dir>
.\build\test_moe.exe <golden dir>
.\build\test_qsa.exe <golden dir> <budget used to make it>
```

End-to-end checks against a running server:

```powershell
python tests\python\server_check.py http://127.0.0.1:8000/v1
python tests\python\api_check.py http://127.0.0.1:8000/v1
python tests\python\prefix_check.py 8000 A B B C B
```

`tests\python\test_ref_model.py` and `test_export_small.py` run without any model. The CPU path (no `--npu`, `XE_NO_IGPU=1`) is deterministic and is the one to compare bit for bit.
