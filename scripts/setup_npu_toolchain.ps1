<#
.SYNOPSIS
Sets up the pinned mlir-aie / IRON toolchain needed only when rebuilding NPU (.xclbin) designs.

.DESCRIPTION
Windows XRT SDK 2.21.75 ships pyxrt bindings for CPython 3.13, so this script requires Python 3.13.
It clones Xilinx/mlir-aie at the verified commit into third_party\mlir-aie (or $env:MLIR_AIE_DIR),
initializes submodules, and runs utils\iron_setup.py --xrt-root <XRT>.
#>
[CmdletBinding()]
param(
    [string]$XrtRoot = "",
    [string]$MlirAieDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$MlirAieRepo = "https://github.com/Xilinx/mlir-aie.git"
# Verified working commit with mlir-aie==1.4.6.dev116+g0b57a9b & llvm-aie==22.0.0.2026120415+f09f544d
$MlirAieCommit = "a08e3aba76a1232724acee81e4436e57110f695f"

function Find-Python313 {
    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($pyCmd) {
        try {
            $exe = & $pyCmd.Source -3.13 -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($exe)) {
                return $exe.Trim()
            }
        } catch {
        }
    }
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        try {
            $mm = & $pythonCmd.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $mm.Trim() -eq "3.13") {
                return $pythonCmd.Source
            }
        } catch {
        }
    }
    return $null
}

function Test-XrtSdk([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    return Test-Path (Join-Path $Path "share\cmake\XRT")
}

$py313 = Find-Python313
if (-not $py313) {
    throw "CPython 3.13 is required by Windows XRT 2.21.75 (pyxrt). Install via: winget install -e --id Python.Python.3.13"
}
Write-Host "    [OK] Python 3.13: $py313" -ForegroundColor Green

$gitCmd = Get-Command git -ErrorAction SilentlyContinue
if (-not $gitCmd) {
    throw "git is required. Install via: winget install -e --id Git.Git"
}

$resolvedXrt = $null
$localXrt = Join-Path $RepoRoot "third_party\XRT"
if (Test-XrtSdk $XrtRoot) {
    $resolvedXrt = (Resolve-Path $XrtRoot).Path
} elseif (Test-XrtSdk $env:XRT_ROOT) {
    $resolvedXrt = (Resolve-Path $env:XRT_ROOT).Path
} elseif (Test-XrtSdk "C:\Xilinx\XRT") {
    $resolvedXrt = "C:\Xilinx\XRT"
} elseif (Test-XrtSdk $localXrt) {
    $resolvedXrt = $localXrt
} else {
    Write-Host "    XRT SDK not found; invoking setup.ps1 -SkipPython to install third_party\XRT..."
    & (Join-Path $PSScriptRoot "setup.ps1") -SkipPython
    if ($LASTEXITCODE -ne 0 -or -not (Test-XrtSdk $localXrt)) {
        throw "Failed to install XRT SDK into $localXrt"
    }
    $resolvedXrt = $localXrt
}
Write-Host "    [OK] XRT SDK: $resolvedXrt" -ForegroundColor Green

if ([string]::IsNullOrWhiteSpace($MlirAieDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:MLIR_AIE_DIR)) {
        $MlirAieDir = $env:MLIR_AIE_DIR
    } else {
        $MlirAieDir = Join-Path $RepoRoot "third_party\mlir-aie"
    }
}

if (-not (Test-Path (Join-Path $MlirAieDir ".git"))) {
    Write-Host "    Cloning $MlirAieRepo into $MlirAieDir..."
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $MlirAieDir) | Out-Null
    & $gitCmd.Source clone $MlirAieRepo $MlirAieDir
    if ($LASTEXITCODE -ne 0) { throw "git clone mlir-aie failed" }
}

Push-Location $MlirAieDir
try {
    & $gitCmd.Source fetch origin
    if ($LASTEXITCODE -ne 0) { throw "git fetch origin failed" }
    & $gitCmd.Source checkout $MlirAieCommit
    if ($LASTEXITCODE -ne 0) { throw "git checkout $MlirAieCommit failed" }
    & $gitCmd.Source submodule update --init --recursive
    if ($LASTEXITCODE -ne 0) { throw "git submodule update failed" }

    Write-Host "    Running iron_setup.py --xrt-root $resolvedXrt ..."
    & $py313 utils\iron_setup.py --xrt-root $resolvedXrt
    if ($LASTEXITCODE -ne 0) { throw "iron_setup.py failed" }
} finally {
    Pop-Location
}

Write-Host "    [OK] mlir-aie ready at $MlirAieDir (commit $MlirAieCommit)" -ForegroundColor Green
Write-Host "    To rebuild all 8 NPU designs: .\scripts\build_npu.cmd"
