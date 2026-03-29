$ErrorActionPreference = "Stop"

# --- Locate CUDA SDK ---
$cudaPath = $env:CUDA_PATH
if (-not $cudaPath) {
    # Common default locations
    foreach ($candidate in @(
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9",
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"
    )) {
        if (Test-Path (Join-Path $candidate "include\cuda.h")) {
            $cudaPath = $candidate
            break
        }
    }
}
if (-not $cudaPath -or -not (Test-Path (Join-Path $cudaPath "include\cuda.h"))) {
    Write-Error "CUDA SDK not found. Set CUDA_PATH or install the CUDA Toolkit."
    exit 1
}
Write-Host "Using CUDA SDK at: $cudaPath"

# --- Build Detours ---
if (-not (Test-Path "C:\Detours\lib.X64\detours.lib")) {
    Write-Host "Building Microsoft Detours..."
    git clone --depth 1 https://github.com/microsoft/Detours.git C:\Detours

    $vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
    $vcvars = "$vsPath\VC\Auxiliary\Build\vcvars64.bat"

    cmd.exe /c "call `"$vcvars`" && cd /d C:\Detours && nmake"
}

# --- Locate MSVC ---
$vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
if (-not $vsPath) {
    Write-Error "Visual Studio not found."
    exit 1
}
$vcvars = "$vsPath\VC\Auxiliary\Build\vcvars64.bat"

# --- Compile ---
$buildCmd = @"
call "$vcvars"
cl.exe /LD /O2 ^
    src\*.c src-win\*.c ^
    /Isrc /I"$cudaPath\include" /IC:\Detours\include ^
    /Fe:comfy_aimdo\aimdo-cuda.dll ^
    /link /LIBPATH:"$cudaPath\lib\x64" /LIBPATH:C:\Detours\lib.X64 ^
    cuda.lib cudart.lib dxgi.lib dxguid.lib detours.lib onecore.lib
"@

$batFile = [IO.Path]::Combine([IO.Path]::GetTempPath(), "build_cuda_$([System.IO.Path]::GetRandomFileName()).bat")
"@echo off`n$buildCmd" | Set-Content $batFile -Encoding ASCII

Write-Host "Compiling with MSVC..."
cmd.exe /c $batFile
$exitCode = $LASTEXITCODE
Remove-Item $batFile
if ($exitCode -ne 0) {
    Write-Error "Compilation failed"
    exit 1
}

Write-Host "Built comfy_aimdo\aimdo-cuda.dll"
