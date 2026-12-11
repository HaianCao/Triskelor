@echo off
REM Build Triskelor (Release, MSVC, Ninja) into build\. Extra arguments go to "cmake --build",
REM e.g.  scripts\build.cmd --target triskelor
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -property installationPath`) do set "VS=%%i"
if not defined VS (echo Visual Studio 2022/2026 or its Build Tools were not found & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CMAKE_DIR=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "PATH=%CMAKE_DIR%\CMake\bin;%CMAKE_DIR%\Ninja;%PATH%"
for %%I in ("%~dp0..") do set "ROOT=%%~fI"

if defined XRT_ROOT (
  if exist "%XRT_ROOT%\share\cmake\XRT" set "XRT_FOUND_DIR=%XRT_ROOT%"
)
if not defined XRT_FOUND_DIR if exist "C:\Xilinx\XRT\share\cmake\XRT" set "XRT_FOUND_DIR=C:\Xilinx\XRT"
if not defined XRT_FOUND_DIR if exist "%ROOT%\third_party\XRT\share\cmake\XRT" set "XRT_FOUND_DIR=%ROOT%\third_party\XRT"
if defined XRT_FOUND_DIR set "XRT_CMAKE=%XRT_FOUND_DIR:\=/%"

if defined XRT_CMAKE (
  cmake -S "%ROOT%" -B "%ROOT%\build" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DXRT_ROOT=%XRT_CMAKE%" || exit /b 1
) else (
  cmake -S "%ROOT%" -B "%ROOT%\build" -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
)
cmake --build "%ROOT%\build" %* || exit /b 1
