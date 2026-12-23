<#
.SYNOPSIS
Reproducible Windows 11 environment setup for Triskelor.

.DESCRIPTION
Verifies the AMD NPU driver, Visual Studio C++ toolchain (MSVC, CMake, Ninja, Windows SDK dxc.exe,
LLVM OpenMP runtime), installs XRT Windows SDK 2.21.75 into third_party\XRT if not already present,
creates a local Python .venv from requirements.lock (exact versions with hashes; CPython 3.13) or,
with -Unlocked or another Python, from requirements.txt, and optionally sets up
the mlir-aie NPU kernel toolchain, builds triskelor.exe, and downloads weights from Hugging Face.
#>
[CmdletBinding()]
param(
    [switch]$Build,
    [switch]$DownloadModel,
    [string]$ModelDir = "models\triskelor",
    [string]$ModelRevision = "",  # Hugging Face commit to download; default: the one this release was tested with
    [switch]$Unlocked,  # use the version ranges of requirements.txt instead of requirements.lock
    [switch]$Dev,
    [switch]$NpuToolchain,
    [switch]$SkipXrt,
    [switch]$SkipPython,
    [string]$XrtRoot = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$XrtUrl = "https://github.com/Xilinx/XRT/releases/download/2.21.75/xrt_windows_sdk.zip"
$XrtSha256 = "CCC244C2C423588972ADE76142CDC01049477AAA39A35BE97E782B97EB7C5295"
# Weights and compiled NPU designs this version of the engine was tested with (commit of the Hub repo)
$ModelRepo = "HaianCao/Triskelor-Qwen4-35B-A3B"
$DefaultModelRevision = "32137380e03bbfd0e7831ba2d264c11fa5a4cbd1"

function Write-Step([string]$Msg) {
    Write-Host ""
    Write-Host "==> $Msg" -ForegroundColor Cyan
}

function Write-Ok([string]$Msg) {
    Write-Host "    [OK] $Msg" -ForegroundColor Green
}

function Write-WarnMsg([string]$Msg) {
    Write-Host "    [WARN] $Msg" -ForegroundColor Yellow
}

function Test-XrtSdk([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    return (Test-Path (Join-Path $Path "share\cmake\XRT\XRTConfig.cmake")) -or
           (Test-Path (Join-Path $Path "share\cmake\XRT"))
}

function Find-PythonCommand {
    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($pyCmd) {
        foreach ($ver in @("-3.13", "-3.12", "-3.11", "-3.10", "-3")) {
            try {
                $exe = & $pyCmd.Source $ver -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($exe)) {
                    $v = & $exe.Trim() -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
                    $majMin = & $exe.Trim() -c "import sys; print(int(sys.version_info >= (3, 10)))"
                    if ($majMin.Trim() -eq "1") {
                        return @{ Exe = $exe.Trim(); Version = $v.Trim() }
                    }
                }
            } catch {
            }
        }
    }
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        try {
            $majMin = & $pythonCmd.Source -c "import sys; print(int(sys.version_info >= (3, 10)))" 2>$null
            if ($LASTEXITCODE -eq 0 -and $majMin.Trim() -eq "1") {
                $v = & $pythonCmd.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
                return @{ Exe = $pythonCmd.Source; Version = $v.Trim() }
            }
        } catch {
        }
    }
    return $null
}

function Install-XrtSdk([string]$TargetDir) {
    $thirdPartyDir = Join-Path $RepoRoot "third_party"
    New-Item -ItemType Directory -Force -Path $thirdPartyDir | Out-Null

    $zipPath = Join-Path $thirdPartyDir "xrt_windows_sdk.zip"
    $extractTmp = Join-Path $thirdPartyDir "_xrt_extract"

    Write-Host "    Downloading XRT Windows SDK 2.21.75..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing -Uri $XrtUrl -OutFile $zipPath

    $actualHash = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToUpperInvariant()
    if ($actualHash -ne $XrtSha256) {
        Remove-Item -Force -ErrorAction SilentlyContinue $zipPath
        throw "XRT SDK SHA-256 mismatch! Expected $XrtSha256, got $actualHash"
    }
    Write-Ok "Verified SHA-256 ($XrtSha256)"

    if (Test-Path $extractTmp) {
        Remove-Item -Recurse -Force $extractTmp
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $extractTmp)

    $extractedXrt = Join-Path $extractTmp "xrt_sdk\xrt"
    if (-not (Test-Path $extractedXrt)) {
        throw "Unexpected archive layout in xrt_windows_sdk.zip (missing xrt_sdk\xrt)"
    }

    if (Test-Path $TargetDir) {
        Remove-Item -Recurse -Force $TargetDir
    }
    $targetParent = Split-Path -Parent $TargetDir
    if (-not [string]::IsNullOrWhiteSpace($targetParent)) {
        New-Item -ItemType Directory -Force -Path $targetParent | Out-Null
    }
    Move-Item -Path $extractedXrt -Destination $TargetDir
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $extractTmp
    Remove-Item -Force -ErrorAction SilentlyContinue $zipPath
    Write-Ok "Installed XRT SDK 2.21.75 to $TargetDir"
}

# 1. NPU driver check
Write-Step "Checking AMD Ryzen AI NPU driver"
$xrtSmi = "C:\Windows\System32\AMD\xrt-smi.exe"
if (Test-Path $xrtSmi) {
    Write-Ok "Found $xrtSmi"
    try {
        $examine = & $xrtSmi examine 2>&1 | Out-String
        $verLine = ($examine -split "`r?`n" | Where-Object { $_ -match 'NPU|Driver|XRT|Version|Phoenix|Strix|Krackan' } | Select-Object -First 4) -join " | "
        if ($verLine) {
            Write-Host "    $verLine"
        }
    } catch {
        Write-WarnMsg "Could not query xrt-smi examine: $_"
    }
    Write-Host "    Tip: before benchmarking or chatting, run: xrt-smi configure --pmode turbo"
} else {
    Write-WarnMsg "AMD NPU driver not detected at $xrtSmi."
    Write-WarnMsg "Install the AMD Ryzen AI NPU driver from https://ryzenai.docs.amd.com/ to use --npu."
}

# 2. Visual Studio & Windows SDK check
Write-Step "Checking Visual Studio C++ Build Tools and Windows SDK"
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = $null
$vsReady = $false
if (Test-Path $vswhere) {
    $vsPath = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null | Select-Object -First 1)
    if (-not $vsPath) {
        $vsPath = (& $vswhere -latest -products * -property installationPath 2>$null | Select-Object -First 1)
    }
    if ($vsPath) {
        $vsPath = $vsPath.Trim()
        $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $vcvars) {
            Write-Ok "Visual Studio found at $vsPath"
            $vsReady = $true
        } else {
            Write-WarnMsg "Visual Studio at $vsPath is missing VC++ x64 build tools (vcvars64.bat)."
        }

        $cmakeBin = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
        $ninjaBin = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
        if ((Test-Path $cmakeBin) -and (Test-Path $ninjaBin)) {
            Write-Ok "CMake and Ninja found inside Visual Studio"
        } else {
            Write-WarnMsg "C++ CMake tools for Windows not found inside $vsPath"
        }

        $libomp = Get-ChildItem -Path (Join-Path $vsPath "VC\Redist\MSVC") -Recurse -Filter "libomp140.x86_64.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($libomp) {
            Write-Ok "LLVM OpenMP runtime found ($($libomp.FullName))"
        } else {
            Write-WarnMsg "libomp140.x86_64.dll not found under $vsPath\VC\Redist\MSVC (enable 'C++ Clang Compiler' / LLVM OpenMP in VS Installer, or build with -DXE_OPENMP_LLVM=OFF)."
        }
    }
}
if (-not $vsReady) {
    Write-WarnMsg "Visual Studio 2022/2026 with 'Desktop development with C++' was not found."
    Write-Host "    Install via winget: winget install -e --id Microsoft.VisualStudio.2022.BuildTools"
    if ($Build) {
        throw "Cannot run -Build without Visual Studio C++ build tools."
    }
}

$dxc = Get-ChildItem -Path (Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin\10.*\x64\dxc.exe") -ErrorAction SilentlyContinue |
       Sort-Object FullName -Descending | Select-Object -First 1
if ($dxc) {
    Write-Ok "Windows SDK dxc.exe found ($($dxc.FullName))"
} else {
    $dxcOnPath = Get-Command dxc.exe -ErrorAction SilentlyContinue
    if ($dxcOnPath) {
        Write-Ok "dxc.exe found on PATH ($($dxcOnPath.Source))"
    } else {
        Write-WarnMsg "Windows SDK dxc.exe not found under Windows Kits\10\bin\10.*\x64"
        if ($Build) {
            throw "Cannot compile Direct3D 12 shaders without Windows SDK dxc.exe."
        }
    }
}

# 3. XRT Windows SDK
$resolvedXrt = $null
if (-not $SkipXrt) {
    Write-Step "Resolving Xilinx XRT Windows SDK (2.21.75)"
    $localXrt = Join-Path $RepoRoot "third_party\XRT"
    if (-not [string]::IsNullOrWhiteSpace($XrtRoot)) {
        if (Test-XrtSdk $XrtRoot) {
            $resolvedXrt = (Resolve-Path $XrtRoot).Path
            Write-Ok "Using provided XRT SDK at $resolvedXrt"
        } else {
            Install-XrtSdk $XrtRoot
            $resolvedXrt = (Resolve-Path $XrtRoot).Path
        }
    } elseif (Test-XrtSdk $env:XRT_ROOT) {
        $resolvedXrt = (Resolve-Path $env:XRT_ROOT).Path
        Write-Ok "Using XRT_ROOT from environment: $resolvedXrt"
    } elseif (Test-XrtSdk "C:\Xilinx\XRT") {
        $resolvedXrt = "C:\Xilinx\XRT"
        Write-Ok "Using system XRT SDK at $resolvedXrt"
    } elseif (Test-XrtSdk $localXrt) {
        $resolvedXrt = $localXrt
        Write-Ok "Using local XRT SDK at $resolvedXrt"
    } else {
        Install-XrtSdk $localXrt
        $resolvedXrt = $localXrt
    }
    $env:XRT_ROOT = $resolvedXrt
}

# 4. Python .venv
$venvDir = Join-Path $RepoRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$venvHf = Join-Path $venvDir "Scripts\hf.exe"
if (-not $SkipPython) {
    Write-Step "Setting up Python virtual environment (.venv)"
    $pyInfo = Find-PythonCommand
    if (-not $pyInfo) {
        throw "Python >= 3.10 not found. Install Python 3.13 via: winget install -e --id Python.Python.3.13"
    }
    Write-Ok "Using Python $($pyInfo.Version) ($($pyInfo.Exe))"

    if (-not (Test-Path $venvPython)) {
        & $pyInfo.Exe -m venv $venvDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv" }
        Write-Ok "Created $venvDir"
    } else {
        Write-Ok "Reusing existing $venvDir"
    }

    & $venvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

    # requirements.lock pins every package to an exact version and hash; it was resolved with
    # CPython 3.13, the interpreter the CI uses. Other interpreters (or -Unlocked) use the ranges.
    $lockFile = Join-Path $RepoRoot "requirements.lock"
    $useLock = (-not $Unlocked) -and (Test-Path $lockFile) -and $pyInfo.Version.StartsWith("3.13.")
    if ($useLock) {
        & $venvPython -m pip install --require-hashes -r $lockFile
        if ($LASTEXITCODE -ne 0) { throw "pip install -r requirements.lock failed" }
        Write-Ok "Installed pinned Python dependencies from requirements.lock"
    } else {
        $why = if ($Unlocked) { "-Unlocked" } else { "Python $($pyInfo.Version) is not 3.13" }
        Write-WarnMsg "Not using requirements.lock ($why): versions follow the ranges of requirements.txt."
    }
    # -Dev adds PyTorch and Transformers on top (version ranges; the pinned packages stay as they are)
    $reqFile = if ($Dev) { Join-Path $RepoRoot "requirements-dev.txt" } elseif (-not $useLock) { Join-Path $RepoRoot "requirements.txt" } else { $null }
    if ($reqFile) {
        & $venvPython -m pip install -r $reqFile
        if ($LASTEXITCODE -ne 0) { throw "pip install -r $reqFile failed" }
        Write-Ok "Installed Python dependencies from $(Split-Path -Leaf $reqFile)"
    }
}

# 5. Optional NPU kernel toolchain (mlir-aie / IRON)
if ($NpuToolchain) {
    Write-Step "Setting up NPU kernel toolchain (mlir-aie / IRON)"
    $npuScript = Join-Path $PSScriptRoot "setup_npu_toolchain.ps1"
    if ($resolvedXrt) {
        & $npuScript -XrtRoot $resolvedXrt
    } else {
        & $npuScript
    }
    if ($LASTEXITCODE -ne 0) { throw "NPU toolchain setup failed" }
}

# 6. Optional C++ build
if ($Build) {
    Write-Step "Building Triskelor (Release)"
    $buildCmd = Join-Path $PSScriptRoot "build.cmd"
    if ($Dev) {
        & $buildCmd
    } else {
        & $buildCmd --target triskelor
    }
    if ($LASTEXITCODE -ne 0) { throw "Build failed with exit code $LASTEXITCODE" }

    $exePath = Join-Path $RepoRoot "build\triskelor.exe"
    if (-not (Test-Path $exePath)) {
        throw "Build completed but $exePath was not produced"
    }
    Write-Ok "Built $exePath"
}

# 7. Optional Hugging Face model download
if ($DownloadModel) {
    $revision = if ($ModelRevision) { $ModelRevision } else { $DefaultModelRevision }
    Write-Step "Downloading $ModelRepo at revision $($revision.Substring(0, [Math]::Min(10, $revision.Length))) (~33 GB)"
    $resolvedModelDir = if ([System.IO.Path]::IsPathRooted($ModelDir)) { $ModelDir } else { Join-Path $RepoRoot $ModelDir }
    $hfExe = if (Test-Path $venvHf) { $venvHf } else {
        $cmd = Get-Command hf -ErrorAction SilentlyContinue
        if ($cmd) { $cmd.Source } else { throw "hf CLI not found. Run setup.ps1 without -SkipPython first." }
    }
    & $hfExe download $ModelRepo --revision $revision --local-dir $resolvedModelDir
    if ($LASTEXITCODE -ne 0) { throw "Model download failed with exit code $LASTEXITCODE" }

    $hdr = Join-Path $resolvedModelDir "qwen4-35b-a3b\header.json"
    $xcl = Join-Path $resolvedModelDir "npu\ffnx5_g64.xclbin"
    if (-not (Test-Path $hdr) -or -not (Test-Path $xcl)) {
        throw "Download finished but expected model files were not found under $resolvedModelDir"
    }
    Write-Ok "Model and NPU designs verified at $resolvedModelDir"
}

Write-Step "Setup complete"
$modelRel = $ModelDir
Write-Host "  Next steps:"
if (-not $Build) {
    Write-Host "    1. Build the engine:       .\scripts\build.cmd --target triskelor"
}
if (-not $DownloadModel) {
    Write-Host "    2. Download model weights: .\scripts\setup.ps1 -DownloadModel -SkipXrt -SkipPython"
}
Write-Host "    3. Enable NPU turbo mode:  xrt-smi configure --pmode turbo"
Write-Host "    4. Start terminal chat:    .\build\triskelor.exe $modelRel\qwen4-35b-a3b --chat --npu $modelRel\npu --mtp"
Write-Host "    5. Or start API server:    .\build\triskelor.exe $modelRel\qwen4-35b-a3b --serve --npu $modelRel\npu --mtp --max-ctx 131072"
