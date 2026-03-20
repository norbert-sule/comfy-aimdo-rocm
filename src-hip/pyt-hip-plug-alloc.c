#define _GNU_SOURCE
#include "plat.h"
#include <dlfcn.h>
#include <pthread.h>

/*
 * HIP allocator interception.
 *
 * This file replaces src/pyt-cu-plug-alloc-async.c's Linux cudaMalloc/cudaFree
 * exports for the HIP build. On HIP there is no separate driver API, so we
 * resolve the original hipMalloc/hipFree via dlsym(RTLD_NEXT, ...) and
 * override them via symbol interposition.
 */

/* ---------- resolve original HIP functions ---------- */

static hipError_t (*true_hipMalloc)(void**, size_t) = NULL;
static hipError_t (*true_hipFree)(void*) = NULL;
static hipError_t (*true_hipMallocAsync)(void**, size_t, hipStream_t) = NULL;
static hipError_t (*true_hipFreeAsync)(void*, hipStream_t) = NULL;

static pthread_once_t resolve_once = PTHREAD_ONCE_INIT;

static void resolve_originals(void) {
    true_hipMalloc      = dlsym(RTLD_NEXT, "hipMalloc");
    true_hipFree        = dlsym(RTLD_NEXT, "hipFree");
    true_hipMallocAsync = dlsym(RTLD_NEXT, "hipMallocAsync");
    true_hipFreeAsync   = dlsym(RTLD_NEXT, "hipFreeAsync");
}

static inline void ensure_resolved(void) {
    pthread_once(&resolve_once, resolve_originals);
}

/* ---------- context helper ---------- */

static inline void ensure_ctx(void) {
    CUcontext ctx = NULL;

    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) {
        cuCtxSetCurrent(aimdo_cuda_ctx);
    }
}

/* ---------- override hipMalloc ---------- */

hipError_t hipMalloc(void** devPtr, size_t size) {
    ensure_resolved();

    if (!devPtr) {
        return hipErrorInvalidValue;
    }

    ensure_ctx();
    return aimdo_cuda_malloc((CUdeviceptr*)devPtr, size,
                             (CUresult (*)(CUdeviceptr*, size_t))true_hipMalloc) ?
                hipErrorOutOfMemory : hipSuccess;
}

/* ---------- override hipFree ---------- */

hipError_t hipFree(void* devPtr) {
    ensure_resolved();
    ensure_ctx();
    return (hipError_t)aimdo_cuda_free((CUdeviceptr)devPtr,
                                       (CUresult (*)(CUdeviceptr))true_hipFree);
}

/* ---------- override hipMallocAsync ---------- */

hipError_t hipMallocAsync(void** devPtr, size_t size, hipStream_t stream) {
    ensure_resolved();

    if (!devPtr) {
        return hipErrorInvalidValue;
    }

    ensure_ctx();
    return aimdo_cuda_malloc_async((CUdeviceptr*)devPtr, size,
                                   (CUstream)stream,
                                   (CUresult (*)(CUdeviceptr*, size_t, CUstream))true_hipMallocAsync) ?
                hipErrorOutOfMemory : hipSuccess;
}

/* ---------- override hipFreeAsync ---------- */

hipError_t hipFreeAsync(void* devPtr, hipStream_t stream) {
    ensure_resolved();
    ensure_ctx();
    return (hipError_t)aimdo_cuda_free_async((CUdeviceptr)devPtr,
                                             (CUstream)stream,
                                             (CUresult (*)(CUdeviceptr, CUstream))true_hipFreeAsync);
}
