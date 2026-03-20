# AMD ROCm Port — Implementation Notes

## Summary

comfy-aimdo now ships both `aimdo-cuda.so` (NVIDIA) and `aimdo-hip.so` (AMD) in a single wheel. `control.py` detects the GPU vendor at runtime via `torch.version.hip` and loads the correct backend.

## How It Works

### Conditional Compilation via `-DAIMDO_HIP`

`src/plat.h` now has an `#ifdef AIMDO_HIP` block at the top that:
- Includes `<hip/hip_runtime.h>` instead of `<cuda.h>`
- Maps all CUDA types to HIP equivalents via `#define` macros (e.g., `CUdeviceptr` → `hipDeviceptr_t`)
- Maps all CUDA functions to HIP equivalents (e.g., `cuMemCreate` → `hipMemCreate`)
- Provides inline wrapper functions for APIs with incompatible signatures (`cuMemAllocHost`, `cuGetErrorString`) or deprecated status (`cuCtxSetCurrent`, `cuCtxGetCurrent`)

This allows all `src/*.c` files to compile unchanged for HIP — the same code, different backend.

### HIP Allocator Interception

The only new source file is `src-hip/pyt-hip-plug-alloc.c`. On CUDA, `pyt-cu-plug-alloc-async.c` exports `cudaMalloc`/`cudaFree` symbols. On HIP, the new file overrides `hipMalloc`/`hipFree` via symbol interposition and resolves originals with `dlsym(RTLD_NEXT, ...)`.

The `cudaMalloc`/`cudaFree` exports in `pyt-cu-plug-alloc-async.c` are guarded by `!defined(AIMDO_HIP)` to prevent conflicts.

### Source File Compilation Matrix

| Source file | CUDA build | HIP build |
|---|---|---|
| `src/debug.c` | Yes | Yes (via -DAIMDO_HIP) |
| `src/control.c` | Yes | Yes (via -DAIMDO_HIP) |
| `src/hostbuf.c` | Yes | Yes (via -DAIMDO_HIP) |
| `src/vrambuf.c` | Yes | Yes (via -DAIMDO_HIP) |
| `src/model-vbar.c` | Yes | Yes (via -DAIMDO_HIP) |
| `src/pyt-cu-plug-alloc.c` | Yes | Yes (via -DAIMDO_HIP) |
| `src/pyt-cu-plug-alloc-async.c` | Yes | Yes (cudaMalloc exports guarded out) |
| `src-hip/pyt-hip-plug-alloc.c` | No | Yes |
| `src-posix/model-mmap.c` | Yes | Yes |

### Runtime Backend Selection

```python
# control.py
def _detect_backend():
    import torch
    if hasattr(torch.version, 'hip') and torch.version.hip is not None:
        return "aimdo-hip.so"
    return "aimdo-cuda.so"
```

Falls back to `aimdo.so` if the named file doesn't exist (backward compatibility).

## New Files

- `src-hip/pyt-hip-plug-alloc.c` — HIP allocator interception (dlsym-based)
- `build-linux-docker-hip` — Local HIP build script
- `docker/rocm-on-manylinux.Dockerfile` — ROCm build container

## Modified Files

- `src/plat.h` — Added `#ifdef AIMDO_HIP` block with CUDA→HIP mappings
- `src/pyt-cu-plug-alloc-async.c` — Added `!defined(AIMDO_HIP)` guard on cudaMalloc exports
- `build-linux-docker` — Output renamed to `aimdo-cuda.so`, added `-Isrc` and `-ldl`
- `comfy_aimdo/control.py` — Runtime backend detection
- `setup.py` — Updated `has_ext_modules` for new filenames
- `.github/workflows/build-wheels.yml` — Added ROCm build step
- `README.md` — Updated to reflect AMD support

## Known Risks & Limitations

1. **Page alignment**: `CUDA_PAGE_SIZE` is hardcoded to 2MB. This is standard for AMD too, but if issues arise, query `hipMemGetAllocationGranularity()` at runtime.

2. **GPU support floor**: VMM requires GFX9+ (Vega/RDNA1+). Older GPUs will fail at `hipMemCreate()`.

3. **ROCm version floor**: VMM APIs are stable from ROCm 5.4+.

4. **Deprecated context APIs**: `hipCtxSetCurrent`/`hipCtxGetCurrent` are deprecated in HIP. We wrap them with `#pragma GCC diagnostic` to suppress warnings. Equivalent for single-context usage.

5. **dlsym interception**: The `hipMalloc`/`hipFree` override via symbol interposition requires `-ldl` at link time and `RTLD_GLOBAL` loading (mode=258 in ctypes).

## Follow-ups

- Query `hipMemGetAllocationGranularity()` at runtime instead of hardcoding 2MB page size
- Add CI testing on actual AMD hardware
- Graceful error messages on unsupported GPUs (pre-GFX9)
- Investigate Windows ROCm/ZLUDA support if demand arises

## Testing

On a system with AMD GPU and ROCm installed:

```bash
# Build locally
./build-linux-docker-hip

# Verify
python -c "
import torch; print('HIP version:', torch.version.hip)
import comfy_aimdo.control as ctrl
ctrl.init()
ctrl.init_device(0)
print('Backend is AMD:', ctrl.is_amd())
print('OK')
"

# Full test
python examples/example.py
```

Verify CUDA build still works by renaming `aimdo-hip.so` away and confirming CUDA path loads.
