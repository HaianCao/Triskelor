@echo off
REM Build all 8 NPU designs (Q4G=64) into the target directory (default: build\npu).
REM Usage: scripts\build_npu.cmd [out_dir]
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "OUT=%~1"
if not defined OUT set "OUT=%ROOT%\build\npu"
if not exist "%OUT%" mkdir "%OUT%" || exit /b 1

set "Q4G=64"
pushd "%ROOT%\src\kernels_npu" || exit /b 1

echo [1/8] ffnx5_g64
call "%ROOT%\scripts\npu_env.cmd" expert_ffn.py -d npu2 --cols 5 --xper 1 --xclbin-path "%OUT%\ffnx5_g64.xclbin" --insts-path "%OUT%\ffnx5_g64.bin" || goto :fail

echo [2/8] ffnx8_g64
call "%ROOT%\scripts\npu_env.cmd" expert_ffn.py -d npu2 --cols 8 --xper 1 --xclbin-path "%OUT%\ffnx8_g64.xclbin" --insts-path "%OUT%\ffnx8_g64.bin" || goto :fail

echo [3/8] ep8_g64
call "%ROOT%\scripts\npu_env.cmd" expert_pf2.py -d npu2 --cols 8 --xclbin-path "%OUT%\ep8_g64.xclbin" --insts-path "%OUT%\ep8_g64.bin" || goto :fail

echo [4/8] gp_k8_n8192_g64
call "%ROOT%\scripts\npu_env.cmd" gemm_pf.py -d npu2 --ktot 8 --ntot 8192 --xclbin-path "%OUT%\gp_k8_n8192_g64.xclbin" --insts-path "%OUT%\gp_k8_n8192_g64.bin" || goto :fail

echo [5/8] gp_k8_n4096_g64
call "%ROOT%\scripts\npu_env.cmd" gemm_pf.py -d npu2 --ktot 8 --ntot 4096 --xclbin-path "%OUT%\gp_k8_n4096_g64.xclbin" --insts-path "%OUT%\gp_k8_n4096_g64.bin" || goto :fail

echo [6/8] gp_k16_n2048_g64
call "%ROOT%\scripts\npu_env.cmd" gemm_pf.py -d npu2 --ktot 16 --ntot 2048 --xclbin-path "%OUT%\gp_k16_n2048_g64.xclbin" --insts-path "%OUT%\gp_k16_n2048_g64.bin" || goto :fail

echo [7/8] hcd_k32_n256_g64
call "%ROOT%\scripts\npu_env.cmd" gemm_pf.py -d npu2 --mode 1 --xclbin-path "%OUT%\hcd_k32_n256_g64.xclbin" --insts-path "%OUT%\hcd_k32_n256_g64.bin" || goto :fail

echo [8/8] hcu_k1_n8192_g64
call "%ROOT%\scripts\npu_env.cmd" gemm_pf.py -d npu2 --mode 2 --xclbin-path "%OUT%\hcu_k1_n8192_g64.xclbin" --insts-path "%OUT%\hcu_k1_n8192_g64.bin" || goto :fail

popd
echo Built all 8 NPU designs into %OUT%
exit /b 0

:fail
popd
exit /b 1
