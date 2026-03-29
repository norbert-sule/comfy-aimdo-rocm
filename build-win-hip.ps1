$ErrorActionPreference = "Stop"

# --- Locate ROCm/HIP SDK ---
$rocmPath = $null
foreach ($envVar in @("HIP_PATH", "ROCM_PATH")) {
    $val = [Environment]::GetEnvironmentVariable($envVar)
    if ($val -and (Test-Path (Join-Path $val "include\hip\hip_runtime.h"))) {
        $rocmPath = $val
        break
    }
}
# Also check Python venv (torch ships _rocm_sdk_core on some installs)
if (-not $rocmPath) {
    $spec = python -c "import importlib.util; s=importlib.util.find_spec('_rocm_sdk_core'); print(s.submodule_search_locations[0] if s else '')" 2>$null
    if ($spec -and (Test-Path (Join-Path $spec "..\include\hip\hip_runtime.h"))) {
        $rocmPath = (Resolve-Path (Join-Path $spec "..")).Path
    }
}
if (-not $rocmPath) {
    Write-Error "ROCm/HIP SDK not found. Set HIP_PATH or ROCM_PATH."
    exit 1
}
Write-Host "Using ROCm SDK at: $rocmPath"

$clangExe = Join-Path $rocmPath "bin\clang.exe"
if (-not (Test-Path $clangExe)) {
    Write-Error "clang not found at $clangExe"
    exit 1
}

# --- Build Detours ---
if (-not (Test-Path "C:\Detours\lib.X64\detours.lib")) {
    Write-Host "Building Microsoft Detours..."
    git clone --depth 1 https://github.com/microsoft/Detours.git C:\Detours

    $vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
    $vcvars = "$vsPath\VC\Auxiliary\Build\vcvars64.bat"

    cmd.exe /c "call `"$vcvars`" && cd /d C:\Detours && nmake"
}

# --- Collect sources ---
$srcs = @()
$srcs += Get-ChildItem "src\*.c" | ForEach-Object { $_.FullName }
$srcs += Get-ChildItem "src-win\*.c" | ForEach-Object { $_.FullName }

# --- Compile ---
$rspContent = @"
--target=x86_64-pc-windows-msvc
-shared
-O3
-DAIMDO_HIP
-Isrc
-I$rocmPath\include
-IC:\Detours\include
-LC:\Detours\lib.X64
-L$rocmPath\lib
$($srcs -join "`n")
-lamdhip64
-ldxgi
-ldxguid
-ldetours
-lonecore
-o comfy_aimdo\aimdo-hip.dll
"@

$rspFile = "build-hip.rsp"
$rspContent | Out-File -Encoding ascii $rspFile

Write-Host "Compiling with clang..."
& $clangExe "@$rspFile"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Compilation failed"
    exit 1
}

Remove-Item $rspFile
Write-Host "Built comfy_aimdo\aimdo-hip.dll"
