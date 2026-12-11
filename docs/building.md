# Building

## Engine

Requirements: Visual Studio 2022 or its Build Tools (CMake and Ninja included), Windows SDK 10.0.26100 (for `dxc.exe`), and the XRT SDK at `C:\Xilinx\XRT`. Only Release builds work: the XRT DLL shipped with the driver needs the release C++ runtime.

```powershell
.\scripts\build.cmd
```

The program is `build\triskelor.exe`. Extra arguments are passed to `cmake --build`:

```powershell
.\scripts\build.cmd --target triskelor
```

Without XRT the build succeeds and `--npu` is unavailable. CMake options: `-DXE_OPENMP_LLVM=OFF` (MSVC OpenMP), `-DTRISKELOR_TESTS=OFF`, `-DXRT_ROOT=...`.

## NPU designs

The compiled designs come with the model on Hugging Face. Build them only to change the kernels. You need [mlir-aie](https://github.com/Xilinx/mlir-aie) for Windows; set `MLIR_AIE_DIR` to its checkout and run inside its environment:

```powershell
$env:MLIR_AIE_DIR = "C:\path\to\mlir-aie"
```

`scripts\npu_env.cmd` runs a Python command in the Visual Studio and IRON environments. From `src\kernels_npu`:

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
