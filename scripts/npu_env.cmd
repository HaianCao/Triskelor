@echo off
REM Run a Python script inside the Visual Studio and mlir-aie (IRON) environments, for building
REM the NPU designs. Set MLIR_AIE_DIR to the mlir-aie checkout, or run setup.ps1 -NpuToolchain.
REM Usage: npu_env.cmd script.py args...
setlocal
if not defined MLIR_AIE_DIR (
  if exist "%~dp0..\third_party\mlir-aie\iron_env.cmd" (
    for %%I in ("%~dp0..\third_party\mlir-aie") do set "MLIR_AIE_DIR=%%~fI"
  )
)
if not defined MLIR_AIE_DIR (
  echo Set MLIR_AIE_DIR to your mlir-aie checkout, or run scripts\setup.ps1 -NpuToolchain
  exit /b 1
)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -property installationPath`) do set "VS=%%i"
if not defined VS (echo Visual Studio 2022/2026 or its Build Tools were not found & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
call "%MLIR_AIE_DIR%\iron_env.cmd" >nul || exit /b 1
python %*
