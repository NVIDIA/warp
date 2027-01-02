// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#if WP_ENABLE_CUDA

#include "cuda_util.h"
#include "error.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wingdi.h>  // needed for OpenGL includes
#elif defined(__linux__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <iterator>
#include <queue>
#include <unordered_set>
#include <vector>

// the minimum CUDA version required from the driver
#define WP_CUDA_DRIVER_VERSION 12000

// the minimum CUDA Toolkit version required to build Warp
#define WP_CUDA_TOOLKIT_VERSION 12000

// check if the CUDA Toolkit is too old
#if CUDA_VERSION < WP_CUDA_TOOLKIT_VERSION
#error Building Warp requires CUDA Toolkit version 12.0 or higher
#endif

// Avoid including <cudaGLTypedefs.h>, which requires OpenGL headers to be installed.
// We define our own GL types, based on the spec here: https://www.khronos.org/opengl/wiki/OpenGL_Type
namespace wp {
typedef uint32_t GLuint;
typedef uint32_t GLenum;
}

// function prototypes adapted from <cudaGLTypedefs.h>
typedef CUresult(CUDAAPI* PFN_cuGraphicsGLRegisterBuffer_v3000)(
    CUgraphicsResource* pCudaResource, wp::GLuint buffer, unsigned int Flags
);
typedef CUresult(CUDAAPI* PFN_cuGraphicsGLRegisterImage_v3000)(
    CUgraphicsResource* pCudaResource, wp::GLuint image, wp::GLenum target, unsigned int Flags
);

// function prototypes adapted from <cudaProfilerTypedefs.h>. We declare these locally to avoid
// including the header, which pulls in <cudaProfiler.h>; that header ships only in the separate
// cuda_profiler_api redist component, not the cuda_cudart component used by the builder images.
typedef CUresult(CUDAAPI* PFN_cuProfilerStart_v4000)(void);
typedef CUresult(CUDAAPI* PFN_cuProfilerStop_v4000)(void);

#if CUDA_VERSION < 12030
// An external capture can use graph edge data even when Warp was built with older headers.
// These CUDA 12.3 driver declarations let us select the queries by driver version.
typedef struct CUgraphEdgeData_st {
    unsigned char from_port;
    unsigned char to_port;
    unsigned char type;
    unsigned char reserved[5];
} CUgraphEdgeData;
constexpr unsigned char CU_GRAPH_DEPENDENCY_TYPE_DEFAULT = 0;
typedef CUresult(CUDAAPI* PFN_cuStreamGetCaptureInfo_v12030)(
    CUstream, CUstreamCaptureStatus*, cuuint64_t*, CUgraph*, const CUgraphNode**, const CUgraphEdgeData**, size_t*
);
typedef CUresult(CUDAAPI* PFN_cuStreamUpdateCaptureDependencies_v12030)(
    CUstream, CUgraphNode*, const CUgraphEdgeData*, size_t, unsigned int
);
typedef CUresult(CUDAAPI* PFN_cuGraphNodeGetDependentNodes_v12030)(
    CUgraphNode, CUgraphNode*, CUgraphEdgeData*, size_t*
);
#endif


// function pointers to driver API entry points
// these are explicitly versioned according to cudaTypedefs.h from CUDA Toolkit WP_CUDA_TOOLKIT_VERSION

#if CUDA_VERSION >= 13000
#define PFN_cuGetProcAddress  PFN_cuGetProcAddress_v12000
#endif

static PFN_cuGetProcAddress_v12000 pfn_cuGetProcAddress;
static PFN_cuDriverGetVersion_v2020 pfn_cuDriverGetVersion;
static PFN_cuGetErrorName_v6000 pfn_cuGetErrorName;
static PFN_cuGetErrorString_v6000 pfn_cuGetErrorString;
static PFN_cuInit_v2000 pfn_cuInit;
static PFN_cuDeviceGet_v2000 pfn_cuDeviceGet;
static PFN_cuDeviceGetCount_v2000 pfn_cuDeviceGetCount;
static PFN_cuDeviceGetName_v2000 pfn_cuDeviceGetName;
static PFN_cuDeviceGetAttribute_v2000 pfn_cuDeviceGetAttribute;
static PFN_cuDeviceGetUuid_v11040 pfn_cuDeviceGetUuid;
static PFN_cuDevicePrimaryCtxRetain_v7000 pfn_cuDevicePrimaryCtxRetain;
static PFN_cuDevicePrimaryCtxRelease_v11000 pfn_cuDevicePrimaryCtxRelease;
static PFN_cuDeviceCanAccessPeer_v4000 pfn_cuDeviceCanAccessPeer;
static PFN_cuMemGetInfo_v3020 pfn_cuMemGetInfo;
#if CUDA_VERSION >= 12080
static PFN_cuMemcpyBatchAsync_v12080 pfn_cuMemcpyBatchAsync;
#endif
static PFN_cuCtxGetCurrent_v4000 pfn_cuCtxGetCurrent;
static PFN_cuCtxSetCurrent_v4000 pfn_cuCtxSetCurrent;
static PFN_cuCtxPushCurrent_v4000 pfn_cuCtxPushCurrent;
static PFN_cuCtxPopCurrent_v4000 pfn_cuCtxPopCurrent;
static PFN_cuCtxSynchronize_v2000 pfn_cuCtxSynchronize;
static PFN_cuCtxGetDevice_v2000 pfn_cuCtxGetDevice;
static PFN_cuCtxCreate_v3020 pfn_cuCtxCreate;
static PFN_cuCtxDestroy_v4000 pfn_cuCtxDestroy;
static PFN_cuCtxEnablePeerAccess_v4000 pfn_cuCtxEnablePeerAccess;
static PFN_cuCtxDisablePeerAccess_v4000 pfn_cuCtxDisablePeerAccess;
static PFN_cuStreamCreate_v2000 pfn_cuStreamCreate;
static PFN_cuStreamDestroy_v4000 pfn_cuStreamDestroy;
static PFN_cuStreamQuery_v2000 pfn_cuStreamQuery;
static PFN_cuStreamSynchronize_v2000 pfn_cuStreamSynchronize;
static PFN_cuStreamWaitEvent_v3020 pfn_cuStreamWaitEvent;
static PFN_cuStreamGetCtx_v9020 pfn_cuStreamGetCtx;
static PFN_cuStreamGetCaptureInfo_v11030 pfn_cuStreamGetCaptureInfo;
static PFN_cuStreamUpdateCaptureDependencies_v11030 pfn_cuStreamUpdateCaptureDependencies;
static PFN_cuStreamCreateWithPriority_v5050 pfn_cuStreamCreateWithPriority;
static PFN_cuStreamGetPriority_v5050 pfn_cuStreamGetPriority;
static PFN_cuEventCreate_v2000 pfn_cuEventCreate;
static PFN_cuEventDestroy_v4000 pfn_cuEventDestroy;
static PFN_cuEventQuery_v2000 pfn_cuEventQuery;
static PFN_cuEventRecord_v2000 pfn_cuEventRecord;
static PFN_cuEventRecordWithFlags_v11010 pfn_cuEventRecordWithFlags;
static PFN_cuEventSynchronize_v2000 pfn_cuEventSynchronize;
static PFN_cuStreamGetCaptureInfo_v12030 pfn_cuStreamGetCaptureInfoWithData;
static PFN_cuStreamUpdateCaptureDependencies_v12030 pfn_cuStreamUpdateCaptureDependenciesWithData;
static PFN_cuGraphNodeGetDependentNodes_v12030 pfn_cuGraphNodeGetDependentNodesWithData;
#if CUDA_VERSION >= 12030
static PFN_cuGraphAddNode_v12030 pfn_cuGraphAddNode;
#endif
static PFN_cuGraphNodeGetDependentNodes_v10000 pfn_cuGraphNodeGetDependentNodes;
static PFN_cuGraphNodeGetType_v10000 pfn_cuGraphNodeGetType;
static PFN_cuModuleLoadDataEx_v2010 pfn_cuModuleLoadDataEx;
static PFN_cuModuleUnload_v2000 pfn_cuModuleUnload;
static PFN_cuModuleGetFunction_v2000 pfn_cuModuleGetFunction;
static PFN_cuLaunchKernel_v4000 pfn_cuLaunchKernel;
static PFN_cuOccupancyMaxPotentialBlockSize_v6050 pfn_cuOccupancyMaxPotentialBlockSize;
static PFN_cuOccupancyMaxActiveClusters_v11070 pfn_cuOccupancyMaxActiveClusters;
static PFN_cuMemcpyPeerAsync_v4000 pfn_cuMemcpyPeerAsync;
static PFN_cuPointerGetAttribute_v4000 pfn_cuPointerGetAttribute;
static PFN_cuGraphicsMapResources_v3000 pfn_cuGraphicsMapResources;
static PFN_cuGraphicsUnmapResources_v3000 pfn_cuGraphicsUnmapResources;
static PFN_cuGraphicsResourceGetMappedPointer_v3020 pfn_cuGraphicsResourceGetMappedPointer;
static PFN_cuGraphicsGLRegisterBuffer_v3000 pfn_cuGraphicsGLRegisterBuffer;
static PFN_cuGraphicsGLRegisterImage_v3000 pfn_cuGraphicsGLRegisterImage;
static PFN_cuGraphicsSubResourceGetMappedArray_v3000 pfn_cuGraphicsSubResourceGetMappedArray;
static PFN_cuGraphicsUnregisterResource_v3000 pfn_cuGraphicsUnregisterResource;
static PFN_cuModuleGetGlobal_v3020 pfn_cuModuleGetGlobal;
static PFN_cuFuncSetAttribute_v9000 pfn_cuFuncSetAttribute;
static PFN_cuFuncGetAttribute_v2020 pfn_cuFuncGetAttribute;
static PFN_cuIpcGetEventHandle_v4010 pfn_cuIpcGetEventHandle;
static PFN_cuIpcOpenEventHandle_v4010 pfn_cuIpcOpenEventHandle;
static PFN_cuIpcGetMemHandle_v4010 pfn_cuIpcGetMemHandle;
static PFN_cuIpcOpenMemHandle_v11000 pfn_cuIpcOpenMemHandle;
static PFN_cuIpcCloseMemHandle_v4010 pfn_cuIpcCloseMemHandle;

// Profiler control functions
static PFN_cuProfilerStart_v4000 pfn_cuProfilerStart;
static PFN_cuProfilerStop_v4000 pfn_cuProfilerStop;

// Texture functions
static PFN_cuArrayCreate_v3020 pfn_cuArrayCreate;
static PFN_cuArrayDestroy_v2000 pfn_cuArrayDestroy;
static PFN_cuArray3DCreate_v3020 pfn_cuArray3DCreate;
static PFN_cuArray3DGetDescriptor_v3020 pfn_cuArray3DGetDescriptor;
static PFN_cuMemcpy2D_v3020 pfn_cuMemcpy2D;
static PFN_cuMemcpy2DAsync_v3020 pfn_cuMemcpy2DAsync;
static PFN_cuMemcpy3D_v3020 pfn_cuMemcpy3D;
static PFN_cuMemcpy3DAsync_v3020 pfn_cuMemcpy3DAsync;
static PFN_cuTexObjectCreate_v5000 pfn_cuTexObjectCreate;
static PFN_cuTexObjectDestroy_v5000 pfn_cuTexObjectDestroy;
static PFN_cuMipmappedArrayCreate_v5000 pfn_cuMipmappedArrayCreate;
static PFN_cuMipmappedArrayDestroy_v5000 pfn_cuMipmappedArrayDestroy;
static PFN_cuMipmappedArrayGetLevel_v5000 pfn_cuMipmappedArrayGetLevel;

static bool cuda_driver_initialized = false;

bool ContextGuard::always_restore = false;

CudaTimingState* g_cuda_timing_state = NULL;


static inline int get_major(int version) { return version / 1000; }

static inline int get_minor(int version) { return (version % 1000) / 10; }

// Get versioned driver entry point. The version argument should match the function pointer type.
// For example, to initialize PFN_cuCtxCreate_v3020 use version 3020.
static bool get_driver_entry_point(const char* name, int version, void** pfn)
{
    if (!pfn_cuGetProcAddress || !name || !pfn)
        return false;

#if CUDA_VERSION < 12000
    CUresult r = pfn_cuGetProcAddress(name, pfn, version, CU_GET_PROC_ADDRESS_DEFAULT);
#else
    CUresult r = pfn_cuGetProcAddress(name, pfn, version, CU_GET_PROC_ADDRESS_DEFAULT, NULL);
#endif

    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "Warp CUDA error: Failed to get driver entry point '%s' (CUDA error %u)\n", name, unsigned(r));
        return false;
    }

    return true;
}

bool init_cuda_driver()
{
#if defined(_WIN32)
    static HMODULE hCudaDriver = LoadLibraryA("nvcuda.dll");
    if (hCudaDriver == NULL) {
        fprintf(
            stderr,
            "Warp CUDA warning: Could not find or load the NVIDIA CUDA driver. GPU execution will not be available.\n"
        );
        return false;
    }
    pfn_cuGetProcAddress = (PFN_cuGetProcAddress)GetProcAddress(hCudaDriver, "cuGetProcAddress");
#elif defined(__linux__)
    static void* hCudaDriver = dlopen("libcuda.so", RTLD_NOW);
    if (hCudaDriver == NULL) {
        // WSL and possibly other systems might require the .1 suffix
        hCudaDriver = dlopen("libcuda.so.1", RTLD_NOW);
        if (hCudaDriver == NULL) {
            fprintf(
                stderr,
                "Warp CUDA warning: Could not find or load the NVIDIA CUDA driver. GPU execution will not be "
                "available.\n"
            );
            return false;
        }
    }
    pfn_cuGetProcAddress = (PFN_cuGetProcAddress)dlsym(hCudaDriver, "cuGetProcAddress");
#endif

    if (!pfn_cuGetProcAddress) {
        fprintf(stderr, "Warp CUDA error: Failed to get function cuGetProcAddress\n");
        return false;
    }

    // check the CUDA driver version and report an error if it's too low
    int driver_version = 0;
    if (get_driver_entry_point("cuDriverGetVersion", 2020, &(void*&)pfn_cuDriverGetVersion)
        && check_cu(pfn_cuDriverGetVersion(&driver_version))) {
        if (driver_version < WP_CUDA_DRIVER_VERSION) {
            fprintf(
                stderr,
                "Warp CUDA error: Warp requires CUDA driver %d.%d or higher, but the current driver only supports CUDA "
                "%d.%d\n",
                get_major(WP_CUDA_DRIVER_VERSION), get_minor(WP_CUDA_DRIVER_VERSION), get_major(driver_version),
                get_minor(driver_version)
            );
            return false;
        }
    } else {
        fprintf(stderr, "Warp CUDA warning: Unable to determine CUDA driver version\n");
    }

    // initialize driver entry points
    get_driver_entry_point("cuGetErrorString", 6000, &(void*&)pfn_cuGetErrorString);
    get_driver_entry_point("cuGetErrorName", 6000, &(void*&)pfn_cuGetErrorName);
    get_driver_entry_point("cuInit", 2000, &(void*&)pfn_cuInit);
    get_driver_entry_point("cuDeviceGet", 2000, &(void*&)pfn_cuDeviceGet);
    get_driver_entry_point("cuDeviceGetCount", 2000, &(void*&)pfn_cuDeviceGetCount);
    get_driver_entry_point("cuDeviceGetName", 2000, &(void*&)pfn_cuDeviceGetName);
    get_driver_entry_point("cuDeviceGetAttribute", 2000, &(void*&)pfn_cuDeviceGetAttribute);
    get_driver_entry_point("cuDeviceGetUuid", 11040, &(void*&)pfn_cuDeviceGetUuid);
    get_driver_entry_point("cuDevicePrimaryCtxRetain", 7000, &(void*&)pfn_cuDevicePrimaryCtxRetain);
    get_driver_entry_point("cuDevicePrimaryCtxRelease", 11000, &(void*&)pfn_cuDevicePrimaryCtxRelease);
    get_driver_entry_point("cuDeviceCanAccessPeer", 4000, &(void*&)pfn_cuDeviceCanAccessPeer);
    get_driver_entry_point("cuMemGetInfo", 3020, &(void*&)pfn_cuMemGetInfo);
#if CUDA_VERSION >= 12080
    if (driver_version >= 12080)
        get_driver_entry_point("cuMemcpyBatchAsync", 12080, &(void*&)pfn_cuMemcpyBatchAsync);
#endif
    get_driver_entry_point("cuCtxSetCurrent", 4000, &(void*&)pfn_cuCtxSetCurrent);
    get_driver_entry_point("cuCtxGetCurrent", 4000, &(void*&)pfn_cuCtxGetCurrent);
    get_driver_entry_point("cuCtxPushCurrent", 4000, &(void*&)pfn_cuCtxPushCurrent);
    get_driver_entry_point("cuCtxPopCurrent", 4000, &(void*&)pfn_cuCtxPopCurrent);
    get_driver_entry_point("cuCtxSynchronize", 2000, &(void*&)pfn_cuCtxSynchronize);
    get_driver_entry_point("cuCtxGetDevice", 2000, &(void*&)pfn_cuCtxGetDevice);
    get_driver_entry_point("cuCtxCreate", 3020, &(void*&)pfn_cuCtxCreate);
    get_driver_entry_point("cuCtxDestroy", 4000, &(void*&)pfn_cuCtxDestroy);
    get_driver_entry_point("cuCtxEnablePeerAccess", 4000, &(void*&)pfn_cuCtxEnablePeerAccess);
    get_driver_entry_point("cuCtxDisablePeerAccess", 4000, &(void*&)pfn_cuCtxDisablePeerAccess);
    get_driver_entry_point("cuStreamCreate", 2000, &(void*&)pfn_cuStreamCreate);
    get_driver_entry_point("cuStreamDestroy", 4000, &(void*&)pfn_cuStreamDestroy);
    get_driver_entry_point("cuStreamQuery", 2000, &(void*&)pfn_cuStreamQuery);
    get_driver_entry_point("cuStreamSynchronize", 2000, &(void*&)pfn_cuStreamSynchronize);
    get_driver_entry_point("cuStreamWaitEvent", 3020, &(void*&)pfn_cuStreamWaitEvent);
    get_driver_entry_point("cuStreamGetCtx", 9020, &(void*&)pfn_cuStreamGetCtx);
    get_driver_entry_point("cuStreamGetCaptureInfo", 11030, &(void*&)pfn_cuStreamGetCaptureInfo);
    get_driver_entry_point("cuStreamUpdateCaptureDependencies", 11030, &(void*&)pfn_cuStreamUpdateCaptureDependencies);
    get_driver_entry_point("cuStreamCreateWithPriority", 5050, &(void*&)pfn_cuStreamCreateWithPriority);
    get_driver_entry_point("cuStreamGetPriority", 5050, &(void*&)pfn_cuStreamGetPriority);
    get_driver_entry_point("cuEventCreate", 2000, &(void*&)pfn_cuEventCreate);
    get_driver_entry_point("cuEventDestroy", 4000, &(void*&)pfn_cuEventDestroy);
    get_driver_entry_point("cuEventQuery", 2000, &(void*&)pfn_cuEventQuery);
    get_driver_entry_point("cuEventRecord", 2000, &(void*&)pfn_cuEventRecord);
    get_driver_entry_point("cuEventRecordWithFlags", 11010, &(void*&)pfn_cuEventRecordWithFlags);
    get_driver_entry_point("cuEventSynchronize", 2000, &(void*&)pfn_cuEventSynchronize);
    if (driver_version >= 12030) {
        get_driver_entry_point("cuStreamGetCaptureInfo", 12030, &(void*&)pfn_cuStreamGetCaptureInfoWithData);
        get_driver_entry_point(
            "cuStreamUpdateCaptureDependencies", 12030, &(void*&)pfn_cuStreamUpdateCaptureDependenciesWithData
        );
        get_driver_entry_point(
            "cuGraphNodeGetDependentNodes", 12030, &(void*&)pfn_cuGraphNodeGetDependentNodesWithData
        );
#if CUDA_VERSION >= 12030
        get_driver_entry_point("cuGraphAddNode", 12030, &(void*&)pfn_cuGraphAddNode);
#endif
    }
    get_driver_entry_point("cuGraphNodeGetDependentNodes", 10000, &(void*&)pfn_cuGraphNodeGetDependentNodes);
    get_driver_entry_point("cuGraphNodeGetType", 10000, &(void*&)pfn_cuGraphNodeGetType);
    get_driver_entry_point("cuModuleLoadDataEx", 2010, &(void*&)pfn_cuModuleLoadDataEx);
    get_driver_entry_point("cuModuleUnload", 2000, &(void*&)pfn_cuModuleUnload);
    get_driver_entry_point("cuModuleGetFunction", 2000, &(void*&)pfn_cuModuleGetFunction);
    get_driver_entry_point("cuLaunchKernel", 4000, &(void*&)pfn_cuLaunchKernel);
    get_driver_entry_point("cuOccupancyMaxPotentialBlockSize", 6050, &(void*&)pfn_cuOccupancyMaxPotentialBlockSize);
    get_driver_entry_point("cuOccupancyMaxActiveClusters", 11070, &(void*&)pfn_cuOccupancyMaxActiveClusters);
    get_driver_entry_point("cuMemcpyPeerAsync", 4000, &(void*&)pfn_cuMemcpyPeerAsync);
    get_driver_entry_point("cuPointerGetAttribute", 4000, &(void*&)pfn_cuPointerGetAttribute);
    get_driver_entry_point("cuGraphicsMapResources", 3000, &(void*&)pfn_cuGraphicsMapResources);
    get_driver_entry_point("cuGraphicsUnmapResources", 3000, &(void*&)pfn_cuGraphicsUnmapResources);
    get_driver_entry_point("cuGraphicsResourceGetMappedPointer", 3020, &(void*&)pfn_cuGraphicsResourceGetMappedPointer);
    get_driver_entry_point("cuGraphicsGLRegisterBuffer", 3000, &(void*&)pfn_cuGraphicsGLRegisterBuffer);
    get_driver_entry_point("cuGraphicsGLRegisterImage", 3000, &(void*&)pfn_cuGraphicsGLRegisterImage);
    get_driver_entry_point(
        "cuGraphicsSubResourceGetMappedArray", 3000, &(void*&)pfn_cuGraphicsSubResourceGetMappedArray
    );
    get_driver_entry_point("cuGraphicsUnregisterResource", 3000, &(void*&)pfn_cuGraphicsUnregisterResource);
    get_driver_entry_point("cuModuleGetGlobal", 3020, &(void*&)pfn_cuModuleGetGlobal);
    get_driver_entry_point("cuFuncSetAttribute", 9000, &(void*&)pfn_cuFuncSetAttribute);
    get_driver_entry_point("cuFuncGetAttribute", 2020, &(void*&)pfn_cuFuncGetAttribute);
    get_driver_entry_point("cuIpcGetEventHandle", 4010, &(void*&)pfn_cuIpcGetEventHandle);
    get_driver_entry_point("cuIpcOpenEventHandle", 4010, &(void*&)pfn_cuIpcOpenEventHandle);
    get_driver_entry_point("cuIpcGetMemHandle", 4010, &(void*&)pfn_cuIpcGetMemHandle);
    get_driver_entry_point("cuIpcOpenMemHandle", 11000, &(void*&)pfn_cuIpcOpenMemHandle);
    get_driver_entry_point("cuIpcCloseMemHandle", 4010, &(void*&)pfn_cuIpcCloseMemHandle);

    // Profiler control functions
    get_driver_entry_point("cuProfilerStart", 4000, &(void*&)pfn_cuProfilerStart);
    get_driver_entry_point("cuProfilerStop", 4000, &(void*&)pfn_cuProfilerStop);

    // Texture functions
    get_driver_entry_point("cuArrayCreate", 3020, &(void*&)pfn_cuArrayCreate);
    get_driver_entry_point("cuArrayDestroy", 2000, &(void*&)pfn_cuArrayDestroy);
    get_driver_entry_point("cuArray3DCreate", 3020, &(void*&)pfn_cuArray3DCreate);
    get_driver_entry_point("cuArray3DGetDescriptor", 3020, &(void*&)pfn_cuArray3DGetDescriptor);
    get_driver_entry_point("cuMemcpy2D", 3020, &(void*&)pfn_cuMemcpy2D);
    get_driver_entry_point("cuMemcpy2DAsync", 3020, &(void*&)pfn_cuMemcpy2DAsync);
    get_driver_entry_point("cuMemcpy3D", 3020, &(void*&)pfn_cuMemcpy3D);
    get_driver_entry_point("cuMemcpy3DAsync", 3020, &(void*&)pfn_cuMemcpy3DAsync);
    get_driver_entry_point("cuTexObjectCreate", 5000, &(void*&)pfn_cuTexObjectCreate);
    get_driver_entry_point("cuTexObjectDestroy", 5000, &(void*&)pfn_cuTexObjectDestroy);
    get_driver_entry_point("cuMipmappedArrayCreate", 5000, &(void*&)pfn_cuMipmappedArrayCreate);
    get_driver_entry_point("cuMipmappedArrayDestroy", 5000, &(void*&)pfn_cuMipmappedArrayDestroy);
    get_driver_entry_point("cuMipmappedArrayGetLevel", 5000, &(void*&)pfn_cuMipmappedArrayGetLevel);

    if (pfn_cuInit)
        cuda_driver_initialized = check_cu(pfn_cuInit(0));

    return cuda_driver_initialized;
}

bool is_cuda_driver_initialized() { return cuda_driver_initialized; }

bool check_cuda_result(cudaError_t code, const char* func, const char* file, int line)
{
    if (code == cudaSuccess)
        return true;

    wp::set_error_string(
        "Warp CUDA error %u: %s (in function %s, %s:%d)", unsigned(code), cudaGetErrorString(code), func, file, line
    );
    // Clear the recorded error so later CUDA and CUB calls do not fail on it.
    // Sticky errors, such as illegal memory accesses, stay set.
    cudaGetLastError();
    return false;
}

bool check_cu_result(CUresult result, const char* func, const char* file, int line)
{
    if (result == CUDA_SUCCESS)
        return true;

    const char* errString = NULL;
    if (pfn_cuGetErrorString)
        pfn_cuGetErrorString(result, &errString);

    if (errString)
        wp::set_error_string(
            "Warp CUDA error %u: %s (in function %s, %s:%d)", unsigned(result), errString, func, file, line
        );
    else
        wp::set_error_string("Warp CUDA error %u (in function %s, %s:%d)", unsigned(result), func, file, line);

    return false;
}

bool get_capture_dependencies(CUstream stream, std::vector<CUgraphNode>& dependencies_ret)
{
    CUstreamCaptureStatus status;
    size_t num_dependencies = 0;
    const CUgraphNode* dependencies = NULL;
    dependencies_ret.clear();
    if (check_cu(cuStreamGetCaptureInfo_f(stream, &status, NULL, NULL, &dependencies, &num_dependencies))) {
        if (dependencies && num_dependencies > 0)
            dependencies_ret.insert(dependencies_ret.begin(), dependencies, dependencies + num_dependencies);
        return true;
    }
    return false;
}

static bool is_graph_completion_edge(const CUgraphEdgeData& edge)
{
    return edge.type == CU_GRAPH_DEPENDENCY_TYPE_DEFAULT && edge.from_port == 0 && edge.to_port == 0;
}

// CUDA owns these arrays until the next call that operates on the stream.
struct CaptureDependencies {
    uint64_t id;
    const CUgraphNode* nodes;
    size_t count;
    const CUgraphEdgeData* edges = nullptr;

    bool query(CUstream stream)
    {
        CUstreamCaptureStatus status;
        CUresult result;
        if (pfn_cuStreamGetCaptureInfoWithData && pfn_cuStreamUpdateCaptureDependenciesWithData)
            result = pfn_cuStreamGetCaptureInfoWithData(stream, &status, &id, nullptr, &nodes, &edges, &count);
        else
            result = cuStreamGetCaptureInfo_f(stream, &status, &id, nullptr, &nodes, &count);
        return check_cu(result) && status == CU_STREAM_CAPTURE_STATUS_ACTIVE;
    }

    bool has_non_default_edges() const { return edges && !std::all_of(edges, edges + count, is_graph_completion_edge); }
};

void replace_capture_dependencies(
    CUstream stream, uint64_t capture_id, const std::vector<CUgraphNode>& replaced, CUgraphNode replacement
)
{
    // Preserve the entire frontier for pending early launches, even if this reduces memory reuse.
    // A path through the free can delay the next kernel even when the early-launch edge is intact.
    CaptureDependencies deps;
    if (!deps.query(stream) || deps.id != capture_id || deps.count == 0 || deps.has_non_default_edges())
        return;

    const auto is_replaced
        = [&replaced](CUgraphNode node) { return std::find(replaced.begin(), replaced.end(), node) != replaced.end(); };
    if (std::none_of(deps.nodes, deps.nodes + deps.count, is_replaced))
        return;

    std::vector<CUgraphNode> new_nodes { replacement };
    std::remove_copy_if(deps.nodes, deps.nodes + deps.count, std::back_inserter(new_nodes), is_replaced);
    check_cu(cuStreamUpdateCaptureDependencies_f(
        stream, new_nodes.data(), new_nodes.size(), CU_STREAM_SET_CAPTURE_DEPENDENCIES
    ));
}

bool join_capture_streams(CUstream stream, CUgraph graph, bool external)
{
    std::vector<CUgraphNode> leaves;
    CaptureDependencies deps;
    if (!get_graph_leaf_nodes(graph, leaves) || !deps.query(stream))
        return false;

    std::unordered_set<CUgraphNode> joined;
    for (size_t i = 0; i < deps.count; ++i)
        joined.insert(deps.nodes[i]);
    auto unjoined_end
        = std::remove_if(leaves.begin(), leaves.end(), [&](CUgraphNode node) { return joined.count(node); });
    if (unjoined_end == leaves.begin())
        return true;

    // An external owner may continue recording. Save the exact frontier before the
    // join invalidates CUDA's arrays, including an intentionally empty frontier.
    std::vector<CUgraphNode> saved_nodes;
    std::vector<CUgraphEdgeData> saved_edges;
    if (external && deps.count) {
        saved_nodes.assign(deps.nodes, deps.nodes + deps.count);
        if (deps.edges)
            saved_edges.assign(deps.edges, deps.edges + deps.count);
    }

    if (!check_cu(cuStreamUpdateCaptureDependencies_f(
            stream, leaves.data(), unjoined_end - leaves.begin(), CU_STREAM_ADD_CAPTURE_DEPENDENCIES
        )))
        return false;

    // CUDA exempts dependencies explicitly removed with SET from its unjoined-stream check.
    if (external) {
        if (!saved_edges.empty())
            return check_cu(pfn_cuStreamUpdateCaptureDependenciesWithData(
                stream, saved_nodes.data(), saved_edges.data(), saved_nodes.size(), CU_STREAM_SET_CAPTURE_DEPENDENCIES
            ));
        return check_cu(cuStreamUpdateCaptureDependencies_f(
            stream, saved_nodes.data(), saved_nodes.size(), CU_STREAM_SET_CAPTURE_DEPENDENCIES
        ));
    }
    return true;
}

static bool get_graph_nodes(cudaGraph_t graph, std::vector<cudaGraphNode_t>& nodes)
{
    if (!graph)
        return false;

    size_t node_count = 0;
    if (!check_cuda(cudaGraphGetNodes(graph, NULL, &node_count)))
        return false;

    nodes.resize(node_count);
    return check_cuda(cudaGraphGetNodes(graph, nodes.data(), &node_count));
}

bool get_graph_leaf_nodes(cudaGraph_t graph, std::vector<cudaGraphNode_t>& leaf_nodes_ret)
{
    std::vector<cudaGraphNode_t> nodes;
    if (!get_graph_nodes(graph, nodes))
        return false;

    leaf_nodes_ret.clear();

    for (cudaGraphNode_t node : nodes) {
        size_t dependent_count;

        if (!check_cu(cuGraphNodeGetDependentNodes_f(node, NULL, &dependent_count)))
            return false;

        if (dependent_count == 0)
            leaf_nodes_ret.push_back(node);
    }

    return true;
}

// Reuse the query buffers across nodes in a graph traversal.
struct GraphDependents {
    std::vector<cudaGraphNode_t> nodes;
    std::vector<CUgraphEdgeData> edges;

    bool query(cudaGraphNode_t node)
    {
        size_t count = 0;
        if (!check_cu(cuGraphNodeGetDependentNodes_f(node, NULL, &count)))
            return false;

        nodes.resize(count);
        if (count == 0)
            return true;

        // CUDA rejects queries that would discard non-default edge data.
        if (pfn_cuGraphNodeGetDependentNodesWithData) {
            edges.resize(count);
            return check_cu(pfn_cuGraphNodeGetDependentNodesWithData(node, nodes.data(), edges.data(), &count));
        }
        return check_cu(cuGraphNodeGetDependentNodes_f(node, nodes.data(), &count));
    }

    bool is_completion_edge(size_t index) const
    {
        return !pfn_cuGraphNodeGetDependentNodesWithData || is_graph_completion_edge(edges[index]);
    }

    bool has_completion_edge() const
    {
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (is_completion_edge(i))
                return true;
        }
        return false;
    }
};

bool get_graph_free_dependencies(
    cudaGraph_t graph, cudaGraphNode_t alloc_node, std::vector<cudaGraphNode_t>& dependencies_ret
)
{
    // Without the allocation node, any recorded node could be a user. Waiting for
    // graph leaves alone would miss kernels whose successors can launch early.
    if (!alloc_node)
        return get_graph_nodes(graph, dependencies_ret);

    std::queue<cudaGraphNode_t> frontier { { alloc_node } };
    std::unordered_set<cudaGraphNode_t> visited { alloc_node };
    GraphDependents deps;

    dependencies_ret.clear();

    while (!frontier.empty()) {
        cudaGraphNode_t node = frontier.front();
        frontier.pop();

        if (!deps.query(node))
            return false;

        // A programmatic dependency can launch a kernel before its predecessor finishes.
        // Wait directly for each node whose completion no successor already waits for.
        // One completion edge is enough because the free waits for that successor
        // directly or through its descendants.
        if (!deps.has_completion_edge())
            dependencies_ret.push_back(node);

        for (cudaGraphNode_t dep : deps.nodes) {
            if (visited.insert(dep).second)
                frontier.push(dep);
        }
    }

    return true;
}

static NodeDependencyResult
graph_node_depends_on(cudaGraphNode_t argument, cudaGraphNode_t referent, bool require_referent_completion)
{
    if (!argument || !referent)
        return NODE_DEPENDENCY_RESULT_ERROR;

    std::queue<cudaGraphNode_t> frontier { { referent } };
    std::unordered_set<cudaGraphNode_t> visited { referent };
    GraphDependents deps;

    while (!frontier.empty()) {
        cudaGraphNode_t node = frontier.front();
        frontier.pop();

        if (node == argument)
            return NODE_DEPENDENCY_RESULT_DEPENDENT;

        if (!deps.query(node))
            return NODE_DEPENDENCY_RESULT_ERROR;

        for (size_t i = 0; i < deps.nodes.size(); ++i) {
            // Once a successor waits for the referent to finish, all its descendants run after that completion.
            if (require_referent_completion && node == referent && !deps.is_completion_edge(i))
                continue;

            cudaGraphNode_t dep = deps.nodes[i];
            if (visited.insert(dep).second)
                frontier.push(dep);
        }
    }

    return NODE_DEPENDENCY_RESULT_INDEPENDENT;
}

NodeDependencyResult graph_node_depends_on(cudaGraphNode_t argument, cudaGraphNode_t referent)
{
    return graph_node_depends_on(argument, referent, false);
}

// determine the status of an allocation at the given query node
GraphAllocQueryResult graph_alloc_query(cudaGraphNode_t alloc_node, cudaGraphNode_t query_node)
{
    if (!alloc_node || !query_node)
        return GRAPH_ALLOC_QUERY_RESULT_ERROR;

    CUgraphNodeType alloc_node_type;
    if (!check_cu(cuGraphNodeGetType_f(alloc_node, &alloc_node_type)))
        return GRAPH_ALLOC_QUERY_RESULT_ERROR;
    if (alloc_node_type != CU_GRAPH_NODE_TYPE_MEM_ALLOC)
        return GRAPH_ALLOC_QUERY_RESULT_ERROR;

    // get the allocation pointer so we can locate the matching free node (if any)
    cudaMemAllocNodeParams alloc_params;
    if (!check_cuda(cudaGraphMemAllocNodeGetParams(alloc_node, &alloc_params)))
        return GRAPH_ALLOC_QUERY_RESULT_ERROR;
    void* alloc_ptr = alloc_params.dptr;

    // BFS from the alloc node to locate the matching free node and to
    // determine whether the query node is a descendant of the alloc.
    std::queue<cudaGraphNode_t> frontier { { alloc_node } };
    std::unordered_set<cudaGraphNode_t> visited { alloc_node };
    GraphDependents deps;
    cudaGraphNode_t free_node = NULL;
    bool query_reachable = false;

    while (!frontier.empty()) {
        cudaGraphNode_t node = frontier.front();
        frontier.pop();

        // record if the query node is reachable from the alloc
        if (node == query_node)
            query_reachable = true;

        // record the first free node that matches the alloc pointer
        // - there should only be one free for this alloc, we're not tackling
        //   double-free errors here.
        // - after the alloc is freed, subsequent alloc and free nodes can reuse
        //   the same pointer value, but we don't care about those.
        if (!free_node && node != alloc_node) {
            CUgraphNodeType node_type;
            if (!check_cu(cuGraphNodeGetType_f(node, &node_type)))
                return GRAPH_ALLOC_QUERY_RESULT_ERROR;
            if (node_type == CU_GRAPH_NODE_TYPE_MEM_FREE) {
                void* free_ptr = NULL;
                if (!check_cuda(cudaGraphMemFreeNodeGetParams(node, &free_ptr)))
                    return GRAPH_ALLOC_QUERY_RESULT_ERROR;
                if (free_ptr == alloc_ptr)
                    free_node = node;
            }
        }

        if (!deps.query(node))
            return GRAPH_ALLOC_QUERY_RESULT_ERROR;

        for (cudaGraphNode_t dep : deps.nodes) {
            if (visited.insert(dep).second)
                frontier.push(dep);
        }
    }

    if (!query_reachable) {
        // query node does not depend on alloc, so allocation is inaccessible
        return GRAPH_ALLOC_QUERY_RESULT_INACCESSIBLE;
    }

    if (!free_node) {
        // alloc is never freed in the graph
        return GRAPH_ALLOC_QUERY_RESULT_AVAILABLE;
    }

    // Query node depends on the alloc and a free node was found, so we need to check
    // the relationship between the query node and the free node:
    // - If the query node depends on the free node, then the allocation is guaranteed
    //   to be freed before the query node is reached.
    // - If the free node waits for the query node to finish, then the allocation
    //   is available for the entire execution of the query node.
    // - Otherwise, the free and query nodes can overlap, leading to potential use-after-free errors.

    // check if the query node executes after the free node
    NodeDependencyResult q_after_f = graph_node_depends_on(query_node, free_node);
    if (q_after_f == NODE_DEPENDENCY_RESULT_ERROR)
        return GRAPH_ALLOC_QUERY_RESULT_ERROR;
    if (q_after_f == NODE_DEPENDENCY_RESULT_DEPENDENT)
        return GRAPH_ALLOC_QUERY_RESULT_FREED;

    // Check if the free node waits for the query node to finish.
    NodeDependencyResult f_after_q = graph_node_depends_on(free_node, query_node, /*require_referent_completion=*/true);
    if (f_after_q == NODE_DEPENDENCY_RESULT_ERROR)
        return GRAPH_ALLOC_QUERY_RESULT_ERROR;
    if (f_after_q == NODE_DEPENDENCY_RESULT_DEPENDENT)
        return GRAPH_ALLOC_QUERY_RESULT_AVAILABLE;

    return GRAPH_ALLOC_QUERY_RESULT_USE_AFTER_FREE;
}

#define DRIVER_ENTRY_POINT_ERROR driver_entry_point_error(__FUNCTION__)

static CUresult driver_entry_point_error(const char* function)
{
    fprintf(stderr, "Warp CUDA error: Function %s: a suitable driver entry point was not found\n", function);
    return (CUresult)cudaErrorCallRequiresNewerDriver;  // this matches what cudart would do
}

CUresult cuDriverGetVersion_f(int* version)
{
    return pfn_cuDriverGetVersion ? pfn_cuDriverGetVersion(version) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuGetErrorName_f(CUresult result, const char** pstr)
{
    return pfn_cuGetErrorName ? pfn_cuGetErrorName(result, pstr) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuGetErrorString_f(CUresult result, const char** pstr)
{
    return pfn_cuGetErrorString ? pfn_cuGetErrorString(result, pstr) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuInit_f(unsigned int flags) { return pfn_cuInit ? pfn_cuInit(flags) : DRIVER_ENTRY_POINT_ERROR; }

CUresult cuDeviceGet_f(CUdevice* dev, int ordinal)
{
    return pfn_cuDeviceGet ? pfn_cuDeviceGet(dev, ordinal) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuDeviceGetCount_f(int* count)
{
    if (pfn_cuDeviceGetCount)
        return pfn_cuDeviceGetCount(count);

    // allow calling this function even if CUDA is not available
    if (count)
        *count = 0;

    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName_f(char* name, int len, CUdevice dev)
{
    return pfn_cuDeviceGetName ? pfn_cuDeviceGetName(name, len, dev) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuDeviceGetAttribute_f(int* value, CUdevice_attribute attrib, CUdevice dev)
{
    return pfn_cuDeviceGetAttribute ? pfn_cuDeviceGetAttribute(value, attrib, dev) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuDeviceGetUuid_f(CUuuid* uuid, CUdevice dev)
{
    return pfn_cuDeviceGetUuid ? pfn_cuDeviceGetUuid(uuid, dev) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuDevicePrimaryCtxRetain_f(CUcontext* ctx, CUdevice dev)
{
    return pfn_cuDevicePrimaryCtxRetain ? pfn_cuDevicePrimaryCtxRetain(ctx, dev) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuDevicePrimaryCtxRelease_f(CUdevice dev)
{
    return pfn_cuDevicePrimaryCtxRelease ? pfn_cuDevicePrimaryCtxRelease(dev) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuDeviceCanAccessPeer_f(int* can_access, CUdevice dev, CUdevice peer_dev)
{
    return pfn_cuDeviceCanAccessPeer ? pfn_cuDeviceCanAccessPeer(can_access, dev, peer_dev) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuMemGetInfo_f(size_t* free, size_t* total)
{
    return pfn_cuMemGetInfo ? pfn_cuMemGetInfo(free, total) : DRIVER_ENTRY_POINT_ERROR;
}

#if CUDA_VERSION >= 12080
CUresult cuMemcpyBatchAsync_f(
    CUdeviceptr* dsts,
    CUdeviceptr* srcs,
    size_t* sizes,
    size_t count,
    CUmemcpyAttributes* attrs,
    size_t* attrsIdxs,
    size_t numAttrs,
    size_t* failIdx,
    CUstream hStream
)
{
    return pfn_cuMemcpyBatchAsync
        ? pfn_cuMemcpyBatchAsync(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, failIdx, hStream)
        : DRIVER_ENTRY_POINT_ERROR;
}
#endif

CUresult cuCtxGetCurrent_f(CUcontext* ctx)
{
    return pfn_cuCtxGetCurrent ? pfn_cuCtxGetCurrent(ctx) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuCtxSetCurrent_f(CUcontext ctx)
{
    return pfn_cuCtxSetCurrent ? pfn_cuCtxSetCurrent(ctx) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuCtxPushCurrent_f(CUcontext ctx)
{
    return pfn_cuCtxPushCurrent ? pfn_cuCtxPushCurrent(ctx) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuCtxPopCurrent_f(CUcontext* ctx)
{
    return pfn_cuCtxPopCurrent ? pfn_cuCtxPopCurrent(ctx) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuCtxSynchronize_f() { return pfn_cuCtxSynchronize ? pfn_cuCtxSynchronize() : DRIVER_ENTRY_POINT_ERROR; }

CUresult cuProfilerStart_f() { return pfn_cuProfilerStart ? pfn_cuProfilerStart() : DRIVER_ENTRY_POINT_ERROR; }

CUresult cuProfilerStop_f() { return pfn_cuProfilerStop ? pfn_cuProfilerStop() : DRIVER_ENTRY_POINT_ERROR; }

CUresult cuCtxGetDevice_f(CUdevice* dev)
{
    return pfn_cuCtxGetDevice ? pfn_cuCtxGetDevice(dev) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuCtxCreate_f(CUcontext* ctx, unsigned int flags, CUdevice dev)
{
    return pfn_cuCtxCreate ? pfn_cuCtxCreate(ctx, flags, dev) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuCtxDestroy_f(CUcontext ctx) { return pfn_cuCtxDestroy ? pfn_cuCtxDestroy(ctx) : DRIVER_ENTRY_POINT_ERROR; }

CUresult cuCtxEnablePeerAccess_f(CUcontext peer_ctx, unsigned int flags)
{
    return pfn_cuCtxEnablePeerAccess ? pfn_cuCtxEnablePeerAccess(peer_ctx, flags) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuCtxDisablePeerAccess_f(CUcontext peer_ctx)
{
    return pfn_cuCtxDisablePeerAccess ? pfn_cuCtxDisablePeerAccess(peer_ctx) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuStreamCreate_f(CUstream* stream, unsigned int flags)
{
    return pfn_cuStreamCreate ? pfn_cuStreamCreate(stream, flags) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuStreamDestroy_f(CUstream stream)
{
    return pfn_cuStreamDestroy ? pfn_cuStreamDestroy(stream) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuStreamQuery_f(CUstream stream)
{
    return pfn_cuStreamQuery ? pfn_cuStreamQuery(stream) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuStreamSynchronize_f(CUstream stream)
{
    return pfn_cuStreamSynchronize ? pfn_cuStreamSynchronize(stream) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuStreamWaitEvent_f(CUstream stream, CUevent event, unsigned int flags)
{
    return pfn_cuStreamWaitEvent ? pfn_cuStreamWaitEvent(stream, event, flags) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuStreamGetCtx_f(CUstream stream, CUcontext* pctx)
{
    return pfn_cuStreamGetCtx ? pfn_cuStreamGetCtx(stream, pctx) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuStreamGetCaptureInfo_f(
    CUstream stream,
    CUstreamCaptureStatus* captureStatus_out,
    cuuint64_t* id_out,
    CUgraph* graph_out,
    const CUgraphNode** dependencies_out,
    size_t* numDependencies_out
)
{
    return pfn_cuStreamGetCaptureInfo
        ? pfn_cuStreamGetCaptureInfo(
              stream, captureStatus_out, id_out, graph_out, dependencies_out, numDependencies_out
          )
        : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuStreamUpdateCaptureDependencies_f(
    CUstream stream, CUgraphNode* dependencies, size_t numDependencies, unsigned int flags
)
{
    return pfn_cuStreamUpdateCaptureDependencies
        ? pfn_cuStreamUpdateCaptureDependencies(stream, dependencies, numDependencies, flags)
        : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuStreamCreateWithPriority_f(CUstream* phStream, unsigned int flags, int priority)
{
    return pfn_cuStreamCreateWithPriority ? pfn_cuStreamCreateWithPriority(phStream, flags, priority)
                                          : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuStreamGetPriority_f(CUstream hStream, int* priority)
{
    return pfn_cuStreamGetPriority ? pfn_cuStreamGetPriority(hStream, priority) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuEventCreate_f(CUevent* event, unsigned int flags)
{
    return pfn_cuEventCreate ? pfn_cuEventCreate(event, flags) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuEventDestroy_f(CUevent event)
{
    return pfn_cuEventDestroy ? pfn_cuEventDestroy(event) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuEventQuery_f(CUevent event) { return pfn_cuEventQuery ? pfn_cuEventQuery(event) : DRIVER_ENTRY_POINT_ERROR; }

CUresult cuEventRecord_f(CUevent event, CUstream stream)
{
    return pfn_cuEventRecord ? pfn_cuEventRecord(event, stream) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuEventRecordWithFlags_f(CUevent event, CUstream stream, unsigned int flags)
{
    return pfn_cuEventRecordWithFlags ? pfn_cuEventRecordWithFlags(event, stream, flags) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuEventSynchronize_f(CUevent event)
{
    return pfn_cuEventSynchronize ? pfn_cuEventSynchronize(event) : DRIVER_ENTRY_POINT_ERROR;
}

#if CUDA_VERSION >= 12030
CUresult cuGraphAddNode_f(
    CUgraphNode* phGraphNode,
    CUgraph hGraph,
    const CUgraphNode* dependencies,
    const CUgraphEdgeData* dependencyData,
    size_t numDependencies,
    CUgraphNodeParams* nodeParams
)
{
    return pfn_cuGraphAddNode
        ? pfn_cuGraphAddNode(phGraphNode, hGraph, dependencies, dependencyData, numDependencies, nodeParams)
        : DRIVER_ENTRY_POINT_ERROR;
}
#endif

CUresult cuGraphNodeGetDependentNodes_f(CUgraphNode hNode, CUgraphNode* dependentNodes, size_t* numDependentNodes)
{
    return pfn_cuGraphNodeGetDependentNodes ? pfn_cuGraphNodeGetDependentNodes(hNode, dependentNodes, numDependentNodes)
                                            : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuGraphNodeGetType_f(CUgraphNode hNode, CUgraphNodeType* type)
{
    return pfn_cuGraphNodeGetType ? pfn_cuGraphNodeGetType(hNode, type) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuModuleLoadDataEx_f(
    CUmodule* module, const void* image, unsigned int numOptions, CUjit_option* options, void** optionValues
)
{
    return pfn_cuModuleLoadDataEx ? pfn_cuModuleLoadDataEx(module, image, numOptions, options, optionValues)
                                  : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuModuleUnload_f(CUmodule hmod)
{
    return pfn_cuModuleUnload ? pfn_cuModuleUnload(hmod) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuModuleGetFunction_f(CUfunction* hfunc, CUmodule hmod, const char* name)
{
    return pfn_cuModuleGetFunction ? pfn_cuModuleGetFunction(hfunc, hmod, name) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuLaunchKernel_f(
    CUfunction f,
    unsigned int gridDimX,
    unsigned int gridDimY,
    unsigned int gridDimZ,
    unsigned int blockDimX,
    unsigned int blockDimY,
    unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void** kernelParams,
    void** extra
)
{
    return pfn_cuLaunchKernel ? pfn_cuLaunchKernel(
                                    f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes,
                                    hStream, kernelParams, extra
                                )
                              : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuOccupancyMaxPotentialBlockSize_f(
    int* minGridSize,
    int* blockSize,
    CUfunction func,
    CUoccupancyB2DSize blockSizeToDynamicSMemSize,
    size_t dynamicSMemSize,
    int blockSizeLimit
)
{
    return pfn_cuOccupancyMaxPotentialBlockSize
        ? pfn_cuOccupancyMaxPotentialBlockSize(
              minGridSize, blockSize, func, blockSizeToDynamicSMemSize, dynamicSMemSize, blockSizeLimit
          )
        : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuMemcpyPeerAsync_f(
    CUdeviceptr dst_ptr, CUcontext dst_ctx, CUdeviceptr src_ptr, CUcontext src_ctx, size_t n, CUstream stream
)
{
    return pfn_cuMemcpyPeerAsync ? pfn_cuMemcpyPeerAsync(dst_ptr, dst_ctx, src_ptr, src_ctx, n, stream)
                                 : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuPointerGetAttribute_f(void* data, CUpointer_attribute attribute, CUdeviceptr ptr)
{
    return pfn_cuPointerGetAttribute ? pfn_cuPointerGetAttribute(data, attribute, ptr) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuGraphicsMapResources_f(unsigned int count, CUgraphicsResource* resources, CUstream stream)
{
    return pfn_cuGraphicsMapResources ? pfn_cuGraphicsMapResources(count, resources, stream) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuGraphicsUnmapResources_f(unsigned int count, CUgraphicsResource* resources, CUstream hStream)
{
    return pfn_cuGraphicsUnmapResources ? pfn_cuGraphicsUnmapResources(count, resources, hStream)
                                        : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuGraphicsResourceGetMappedPointer_f(CUdeviceptr* pDevPtr, size_t* pSize, CUgraphicsResource resource)
{
    return pfn_cuGraphicsResourceGetMappedPointer ? pfn_cuGraphicsResourceGetMappedPointer(pDevPtr, pSize, resource)
                                                  : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuGraphicsGLRegisterBuffer_f(CUgraphicsResource* pCudaResource, unsigned int buffer, unsigned int flags)
{
    return pfn_cuGraphicsGLRegisterBuffer ? pfn_cuGraphicsGLRegisterBuffer(pCudaResource, (wp::GLuint)buffer, flags)
                                          : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuGraphicsGLRegisterImage_f(
    CUgraphicsResource* pCudaResource, unsigned int image, unsigned int target, unsigned int flags
)
{
    return pfn_cuGraphicsGLRegisterImage ? pfn_cuGraphicsGLRegisterImage(pCudaResource, image, target, flags)
                                         : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuGraphicsSubResourceGetMappedArray_f(
    CUarray* pArray, CUgraphicsResource resource, unsigned int arrayIndex, unsigned int mipLevel
)
{
    return pfn_cuGraphicsSubResourceGetMappedArray
        ? pfn_cuGraphicsSubResourceGetMappedArray(pArray, resource, arrayIndex, mipLevel)
        : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuGraphicsUnregisterResource_f(CUgraphicsResource resource)
{
    return pfn_cuGraphicsUnregisterResource ? pfn_cuGraphicsUnregisterResource(resource) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuModuleGetGlobal_f(CUdeviceptr* dptr, size_t* bytes, CUmodule hmod, const char* name)
{
    return pfn_cuModuleGetGlobal ? pfn_cuModuleGetGlobal(dptr, bytes, hmod, name) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuOccupancyMaxActiveClusters_f(int* numClusters, CUfunction func, const CUlaunchConfig* config)
{
    return pfn_cuOccupancyMaxActiveClusters ? pfn_cuOccupancyMaxActiveClusters(numClusters, func, config)
                                            : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuFuncSetAttribute_f(CUfunction hfunc, CUfunction_attribute attrib, int value)
{
    return pfn_cuFuncSetAttribute ? pfn_cuFuncSetAttribute(hfunc, attrib, value) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuFuncGetAttribute_f(int* pi, CUfunction_attribute attrib, CUfunction hfunc)
{
    return pfn_cuFuncGetAttribute ? pfn_cuFuncGetAttribute(pi, attrib, hfunc) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuIpcGetEventHandle_f(CUipcEventHandle* pHandle, CUevent event)
{
    return pfn_cuIpcGetEventHandle ? pfn_cuIpcGetEventHandle(pHandle, event) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuIpcOpenEventHandle_f(CUevent* phEvent, CUipcEventHandle handle)
{
    return pfn_cuIpcOpenEventHandle ? pfn_cuIpcOpenEventHandle(phEvent, handle) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuIpcGetMemHandle_f(CUipcMemHandle* pHandle, CUdeviceptr dptr)
{
    return pfn_cuIpcGetMemHandle ? pfn_cuIpcGetMemHandle(pHandle, dptr) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuIpcOpenMemHandle_f(CUdeviceptr* pdptr, CUipcMemHandle handle, unsigned int flags)
{
    return pfn_cuIpcOpenMemHandle ? pfn_cuIpcOpenMemHandle(pdptr, handle, flags) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuIpcCloseMemHandle_f(CUdeviceptr dptr)
{
    return pfn_cuIpcCloseMemHandle ? pfn_cuIpcCloseMemHandle(dptr) : DRIVER_ENTRY_POINT_ERROR;
}

// Texture functions
CUresult cuArrayCreate_f(CUarray* pHandle, const CUDA_ARRAY_DESCRIPTOR* pAllocateArray)
{
    return pfn_cuArrayCreate ? pfn_cuArrayCreate(pHandle, pAllocateArray) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuArrayDestroy_f(CUarray hArray)
{
    return pfn_cuArrayDestroy ? pfn_cuArrayDestroy(hArray) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuArray3DCreate_f(CUarray* pHandle, const CUDA_ARRAY3D_DESCRIPTOR* pAllocateArray)
{
    return pfn_cuArray3DCreate ? pfn_cuArray3DCreate(pHandle, pAllocateArray) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuArray3DGetDescriptor_f(CUDA_ARRAY3D_DESCRIPTOR* pArrayDescriptor, CUarray hArray)
{
    return pfn_cuArray3DGetDescriptor ? pfn_cuArray3DGetDescriptor(pArrayDescriptor, hArray) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuMemcpy2D_f(const CUDA_MEMCPY2D* pCopy)
{
    return pfn_cuMemcpy2D ? pfn_cuMemcpy2D(pCopy) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuMemcpy2DAsync_f(const CUDA_MEMCPY2D* pCopy, CUstream hStream)
{
    return pfn_cuMemcpy2DAsync ? pfn_cuMemcpy2DAsync(pCopy, hStream) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuMemcpy3D_f(const CUDA_MEMCPY3D* pCopy)
{
    return pfn_cuMemcpy3D ? pfn_cuMemcpy3D(pCopy) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuMemcpy3DAsync_f(const CUDA_MEMCPY3D* pCopy, CUstream hStream)
{
    return pfn_cuMemcpy3DAsync ? pfn_cuMemcpy3DAsync(pCopy, hStream) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuTexObjectCreate_f(
    CUtexObject* pTexObject,
    const CUDA_RESOURCE_DESC* pResDesc,
    const CUDA_TEXTURE_DESC* pTexDesc,
    const CUDA_RESOURCE_VIEW_DESC* pResViewDesc
)
{
    return pfn_cuTexObjectCreate ? pfn_cuTexObjectCreate(pTexObject, pResDesc, pTexDesc, pResViewDesc)
                                 : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuTexObjectDestroy_f(CUtexObject texObject)
{
    return pfn_cuTexObjectDestroy ? pfn_cuTexObjectDestroy(texObject) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuMipmappedArrayCreate_f(
    CUmipmappedArray* pHandle, const CUDA_ARRAY3D_DESCRIPTOR* pMipmappedArrayDesc, unsigned int numMipmapLevels
)
{
    return pfn_cuMipmappedArrayCreate ? pfn_cuMipmappedArrayCreate(pHandle, pMipmappedArrayDesc, numMipmapLevels)
                                      : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuMipmappedArrayDestroy_f(CUmipmappedArray hMipmappedArray)
{
    return pfn_cuMipmappedArrayDestroy ? pfn_cuMipmappedArrayDestroy(hMipmappedArray) : DRIVER_ENTRY_POINT_ERROR;
}

CUresult cuMipmappedArrayGetLevel_f(CUarray* pLevelArray, CUmipmappedArray hMipmappedArray, unsigned int level)
{
    return pfn_cuMipmappedArrayGetLevel ? pfn_cuMipmappedArrayGetLevel(pLevelArray, hMipmappedArray, level)
                                        : DRIVER_ENTRY_POINT_ERROR;
}

#endif  // WP_ENABLE_CUDA
