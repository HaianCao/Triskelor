@echo off
REM Run a Python script inside the Visual Studio and mlir-aie (IRON) environments, for building
REM the NPU designs. Set MLIR_AIE_DIR to the mlir-aie checkout.
REM Usage: npu_env.cmd script.py args...
if not defined MLIR_AIE_DIR (echo Set MLIR_AIE_DIR to your mlir-aie checkout & exit /b 1)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -property installationPath`) do set "VS=%%i"
if not defined VS (echo Visual Studio 2022 or its Build Tools were not found & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
call "%MLIR_AIE_DIR%\iron_env.cmd" >nul || exit /b 1
python %*
