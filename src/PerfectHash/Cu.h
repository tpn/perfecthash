/*++

Copyright (c) 2017-2023 Trent Nelson <trent@trent.me>

Module Name:

    Cu.h

Abstract:

    This is the header file for the NVIDIA CUDA component.  It defines types
    and functions exposed by the CUDA API, such that it can be used dynamically
    at runtime if nvcuda.dll is present.

--*/

#pragma once

//
// We share this module with the PerfectHashCuda component, which doesn't use
// the precompiled header infrastructure, so, we need to include stdafx.h within
// this guard.
//

#ifdef _PERFECT_HASH_INTERNAL_BUILD
#include "stdafx.h"
#endif

#ifdef PH_COMPAT
#ifdef PH_CUDA
//EXTERN_C_BEGIN
#include <cuda.h>
//EXTERN_C_END
#endif
#endif

//
// Define CUDA Device API Typedefs.
//

typedef LONG CU_DEVICE;
typedef ULONG_PTR CU_DEVICE_POINTER;
typedef CU_DEVICE *PCU_DEVICE;
typedef CU_DEVICE **PPCU_DEVICE;
typedef CU_DEVICE_POINTER *PCU_DEVICE_POINTER;
typedef CU_DEVICE_POINTER **PPCU_DEVICE_POINTER;

struct CU_CONTEXT;
typedef struct CU_CONTEXT *PCU_CONTEXT;
typedef struct CU_CONTEXT **PPCU_CONTEXT;

struct CU_MODULE;
typedef struct CU_MODULE *PCU_MODULE;
typedef struct CU_MODULE **PPCU_MODULE;

struct CU_EVENT;
typedef struct CU_EVENT *PCU_EVENT;
typedef struct CU_EVENT **PPCU_EVENT;

struct _CU_STREAM;
typedef struct _CU_STREAM *CU_STREAM;
typedef struct _CU_STREAM **PCU_STREAM;

#if 0
#ifndef PH_CU
#define CU_RESULT cudaError_t
#define CU_STREAM cudaStream_t
#define CU_EVENT cudaEvent_t
#endif
#endif

struct CU_FUNCTION;
typedef struct CU_FUNCTION *PCU_FUNCTION;
typedef struct CU_FUNCTION **PPCU_FUNCTION;

struct CU_LINK_STATE;
typedef struct CU_LINK_STATE *PCU_LINK_STATE;
typedef struct CU_LINK_STATE **PPCU_LINK_STATE;

#define CUDACBCALLTYPE __stdcall

#ifndef PH_CU

//
// Keep the driver ABI available even when building without the SDK.
// See https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html
//

typedef enum _Return_type_success_(return == 0) _CU_RESULT {
    CUDA_SUCCESS                              = 0,
    CUDA_ERROR_INVALID_VALUE                  = 1,
    CUDA_ERROR_OUT_OF_MEMORY                  = 2,
    CUDA_ERROR_NOT_INITIALIZED                = 3,
    CUDA_ERROR_DEINITIALIZED                  = 4,
    CUDA_ERROR_PROFILER_DISABLED              = 5,
    CUDA_ERROR_PROFILER_NOT_INITIALIZED       = 6,
    CUDA_ERROR_PROFILER_ALREADY_STARTED       = 7,
    CUDA_ERROR_PROFILER_ALREADY_STOPPED       = 8,
    CUDA_ERROR_NO_DEVICE                      = 100,
    CUDA_ERROR_INVALID_DEVICE                 = 101,
    CUDA_ERROR_INVALID_IMAGE                  = 200,
    CUDA_ERROR_INVALID_CONTEXT                = 201,
    CUDA_ERROR_CONTEXT_ALREADY_CURRENT        = 202,
    CUDA_ERROR_MAP_FAILED                     = 205,
    CUDA_ERROR_UNMAP_FAILED                   = 206,
    CUDA_ERROR_ARRAY_IS_MAPPED                = 207,
    CUDA_ERROR_ALREADY_MAPPED                 = 208,
    CUDA_ERROR_NO_BINARY_FOR_GPU              = 209,
    CUDA_ERROR_ALREADY_ACQUIRED               = 210,
    CUDA_ERROR_NOT_MAPPED                     = 211,
    CUDA_ERROR_NOT_MAPPED_AS_ARRAY            = 212,
    CUDA_ERROR_NOT_MAPPED_AS_POINTER          = 213,
    CUDA_ERROR_ECC_UNCORRECTABLE              = 214,
    CUDA_ERROR_UNSUPPORTED_LIMIT              = 215,
    CUDA_ERROR_CONTEXT_ALREADY_IN_USE         = 216,
    CUDA_ERROR_INVALID_SOURCE                 = 300,
    CUDA_ERROR_FILE_NOT_FOUND                 = 301,
    CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND = 302,
    CUDA_ERROR_SHARED_OBJECT_INIT_FAILED      = 303,
    CUDA_ERROR_OPERATING_SYSTEM               = 304,
    CUDA_ERROR_INVALID_HANDLE                 = 400,
    CUDA_ERROR_NOT_FOUND                      = 500,
    CUDA_ERROR_NOT_READY                      = 600,
    CUDA_ERROR_LAUNCH_FAILED                  = 700,
    CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES        = 701,
    CUDA_ERROR_LAUNCH_TIMEOUT                 = 702,
    CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING  = 703,
    CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED    = 704,
    CUDA_ERROR_PEER_ACCESS_NOT_ENABLED        = 705,
    CUDA_ERROR_PEER_MEMORY_ALREADY_REGISTERED = 706,
    CUDA_ERROR_PEER_MEMORY_NOT_REGISTERED     = 707,
    CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE         = 708,
    CUDA_ERROR_CONTEXT_IS_DESTROYED           = 709,
    CUDA_ERROR_ASSERT                         = 710,
    CUDA_ERROR_TOO_MANY_PEERS                 = 711,
    CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED = 712,
    CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED     = 713,
    CUDA_ERROR_UNKNOWN                        = 999
} CU_RESULT;

typedef enum _CU_LIMIT {
    CU_LIMIT_STACK_SIZE                       = 0x00,
    CU_LIMIT_PRINTF_FIFO_SIZE                 = 0x01,
    CU_LIMIT_MALLOC_HEAP_SIZE                 = 0x02,
    CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH           = 0x03,
    CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT = 0x04,
    CU_LIMIT_MAX_L2_FETCH_GRANULARITY         = 0x05,
    CU_LIMIT_MAX
} CU_LIMIT;

typedef enum _Enum_is_bitflag_ _CU_CTX_CREATE_FLAGS {
    CU_CTX_SCHED_AUTO           = 0x00,
    CU_CTX_SCHED_SPIN           = 0x01,
    CU_CTX_SCHED_YIELD          = 0x02,
    CU_CTX_SCHED_BLOCKING_SYNC  = 0x04,
    CU_CTX_BLOCKING_SYNC        = 0x04,
    CU_CTX_MAP_HOST             = 0x08,
    CU_CTX_LMEM_RESIZE_TO_MAX   = 0x10,
    CU_CTX_SCHED_MASK           = 0x07,
    CU_CTX_PRIMARY              = 0x20,
    CU_CTX_FLAGS_MASK           = 0x3f
} CU_CTX_CREATE_FLAGS;

typedef enum _Enum_is_bitflag_ _CU_EVENT_FLAGS {
    CU_EVENT_DEFAULT            = 0x0,
    CU_EVENT_BLOCKING_SYNC      = 0x1,
    CU_EVENT_DISABLE_TIMING     = 0x2,
    CU_EVENT_INTERPROCESS       = 0x4
} CU_EVENT_FLAGS;

typedef enum _Enum_is_bitflag_ _CU_STREAM_FLAGS {
    CU_STREAM_DEFAULT           =   0x0,
    CU_STREAM_NON_BLOCKING      =   0x1
} CU_STREAM_FLAGS;

typedef enum _Enum_is_bitflag_ _CU_MEM_ATTACH_FLAGS {
    CU_MEM_ATTACH_GLOBAL        = 0x1,
    CU_MEM_ATTACH_HOST          = 0x2,
    CU_MEM_ATTACH_SINGLE        = 0x4
} CU_MEM_ATTACH_FLAGS;

typedef enum _Enum_is_bitflag_ _CU_STREAM_WAIT_VALUE {
    CU_STREAM_WAIT_VALUE_GEQ   = 0x0,
    CU_STREAM_WAIT_VALUE_EQ    = 0x1,
    CU_STREAM_WAIT_VALUE_AND   = 0x2,
    CU_STREAM_WAIT_VALUE_FLUSH = 1<<30
} CU_STREAM_WAIT_VALUE;

typedef enum _Enum_is_bitflag_ _CU_STREAM_WRITE_VALUE {
    CU_STREAM_WRITE_VALUE_DEFAULT           = 0x0,
    CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER = 0x1
} CU_STREAM_WRITE_VALUE;

typedef enum _CU_STREAM_BATCH_MEM_OP_TYPE {
    CU_STREAM_MEM_OP_WAIT_VALUE_32          = 1,
    CU_STREAM_MEM_OP_WRITE_VALUE_32         = 2,
    CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES    = 3
} CU_STREAM_BATCH_MEM_OP_TYPE;
typedef CU_STREAM_BATCH_MEM_OP_TYPE *PCU_STREAM_BATCH_MEM_OP_TYPE;

typedef enum _CU_JIT_INPUT_TYPE {
    CU_JIT_INPUT_CUBIN = 0,
    CU_JIT_INPUT_PTX,
    CU_JIT_INPUT_FATBINARY,
    CU_JIT_INPUT_OBJECT,
    CU_JIT_INPUT_LIBRARY,
    CU_JIT_NUM_INPUT_TYPES
} CU_JIT_INPUT_TYPE;
typedef CU_JIT_INPUT_TYPE *PCU_JIT_INPUT_TYPE;

//
// Disable padding warnings.
//

#pragma warning(push)
#pragma warning(disable: 4820)

typedef union _CU_STREAM_BATCH_MEM_OP_PARAMS {
    CU_STREAM_BATCH_MEM_OP_TYPE Operation;
    struct {
        CU_STREAM_BATCH_MEM_OP_TYPE Operation;
        PCU_DEVICE_POINTER Address;
        ULONG Value;
        ULONG Padding2;
        CU_STREAM_WAIT_VALUE Flags;
        ULONG Padding3;
        PCU_DEVICE_POINTER Alias;
    } Wait;
    struct {
        CU_STREAM_BATCH_MEM_OP_TYPE Operation;
        PCU_DEVICE_POINTER Address;
        ULONG Value;
        ULONG Padding1;
        CU_STREAM_WRITE_VALUE Flags;
        ULONG Padding2;
        PCU_DEVICE_POINTER Alias;
    } Write;
    struct {
        CU_STREAM_BATCH_MEM_OP_TYPE Operation;
        ULONG Flags;
    } FlushRemoteWrites;
    ULONG64 Padding[6];
} CU_STREAM_BATCH_MEM_OP_PARAMS;
typedef CU_STREAM_BATCH_MEM_OP_PARAMS *PCU_STREAM_BATCH_MEM_OP_PARAMS;

#pragma warning(pop)

typedef enum _CU_JIT_OPTION {
    CU_JIT_MAX_REGISTERS = 0,
    CU_JIT_THREADS_PER_BLOCK,
    CU_JIT_WALL_TIME,
    CU_JIT_INFO_LOG_BUFFER,
    CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
    CU_JIT_ERROR_LOG_BUFFER,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
    CU_JIT_OPTIMIZATION_LEVEL,
    CU_JIT_TARGET_FROM_CUCONTEXT,
    CU_JIT_TARGET,
    CU_JIT_FALLBACK_STRATEGY,
    CU_JIT_GENERATE_DEBUG_INFO,
    CU_JIT_LOG_VERBOSE,
    CU_JIT_GENERATE_LINE_INFO,
    CU_JIT_CACHE_MODE,
    CU_JIT_NEW_SM3X_OPT,
    CU_JIT_FAST_COMPILE,
    CU_JIT_GLOBAL_SYMBOL_NAMES,
    CU_JIT_GLOBAL_SYMBOL_ADDRESSES,
    CU_JIT_GLOBAL_SYMBOL_COUNT,
    CU_JIT_NUM_OPTIONS
} CU_JIT_OPTION;
typedef CU_JIT_OPTION *PCU_JIT_OPTION;
typedef CU_JIT_OPTION **PPCU_JIT_OPTION;

typedef enum _CU_DEVICE_ATTRIBUTE {
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X = 2,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y = 3,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z = 4,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X = 5,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y = 6,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z = 7,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8,
    CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY = 9,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10,
    CU_DEVICE_ATTRIBUTE_MAX_PITCH = 11,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK = 12,
    CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13,
    CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT = 14,
    CU_DEVICE_ATTRIBUTE_GPU_OVERLAP = 15,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT = 17,
    CU_DEVICE_ATTRIBUTE_INTEGRATED = 18,
    CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY = 19,
    CU_DEVICE_ATTRIBUTE_COMPUTE_MODE = 20,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH = 21,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH = 22,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT = 23,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH = 24,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT = 25,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH = 26,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_ARRAY_WIDTH = 27,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_ARRAY_HEIGHT = 28,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_ARRAY_NUMSLICES = 29,
    CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT = 30,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS = 31,
    CU_DEVICE_ATTRIBUTE_ECC_ENABLED = 32,
    CU_DEVICE_ATTRIBUTE_PCI_BUS_ID = 33,
    CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID = 34,
    CU_DEVICE_ATTRIBUTE_TCC_DRIVER = 35,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36,
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39,
    CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT = 40,
    CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING = 41,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH = 42,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS = 43,
    CU_DEVICE_ATTRIBUTE_CAN_TEX2D_GATHER = 44,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_WIDTH = 45,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_HEIGHT = 46,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH_ALTERNATE = 47,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT_ALTERNATE = 48,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH_ALTERNATE = 49,
    CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID = 50,
    CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT = 51,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_WIDTH = 52,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_WIDTH = 53,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_LAYERS = 54,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_WIDTH = 55,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_WIDTH = 56,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_HEIGHT = 57,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_WIDTH = 58,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_HEIGHT = 59,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_DEPTH = 60,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_WIDTH = 61,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_LAYERS = 62,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_WIDTH = 63,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_HEIGHT = 64,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_LAYERS = 65,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_WIDTH = 66,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_WIDTH = 67,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_LAYERS = 68,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LINEAR_WIDTH = 69,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_WIDTH = 70,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_HEIGHT = 71,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_PITCH = 72,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH = 73,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_HEIGHT = 74,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_MIPMAPPED_WIDTH = 77,
    CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED = 78,
    CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED = 79,
    CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED = 80,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR = 82,
    CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY = 83,
    CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD = 84,
    CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID = 85,
    CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED = 86,
    CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO = 87,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS = 88,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS = 89,
    CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED = 90,
    CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM = 91,
    CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS = 92,
    CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS = 93,
    CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR = 94,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 95,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH = 96,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97,
    CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES = 98,
    CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED = 99,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 100,
    CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST = 101,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED = 102,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED = 103,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED = 104,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED = 105,
    CU_DEVICE_ATTRIBUTE_MAX
} CU_DEVICE_ATTRIBUTE;

typedef enum _Enum_is_bitflag_ _CU_OCCUPANCY_FLAGS {
    CU_OCCUPANCY_DEFAULT                  = 0x0,
    CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE = 0x1
} CU_OCCUPANCY_FLAGS;

typedef CU_DEVICE_ATTRIBUTE *PCU_DEVICE_ATTRIBUTE;

#else

typedef enum cudaError_enum CU_RESULT;
typedef enum CUdevice_attribute_enum CU_DEVICE_ATTRIBUTE;
typedef enum CUlimit_enum CU_LIMIT;
typedef enum CUctx_flags_enum CU_CTX_CREATE_FLAGS;
typedef enum CUevent_flags_enum CU_EVENT_FLAGS;
typedef enum CUmemAttach_flags_enum CU_MEM_ATTACH_FLAGS;
typedef enum CUstream_flags_enum CU_STREAM_FLAGS;
typedef enum CUjit_option_enum CU_JIT_OPTION;
typedef CU_JIT_OPTION *PCU_JIT_OPTION;
typedef enum CUjitInputType_enum CU_JIT_INPUT_TYPE;
typedef enum CUstreamWaitValue_flags_enum CU_STREAM_WAIT_VALUE;
typedef enum CUstreamWriteValue_flags_enum CU_STREAM_WRITE_VALUE;
typedef enum CUstreamBatchMemOpType_enum CU_STREAM_BATCH_MEM_OP_TYPE;
typedef enum CUoccupancy_flags_enum CU_OCCUPANCY_FLAGS;
typedef union CUstreamBatchMemOpParams_union CU_STREAM_BATCH_MEM_OP_PARAMS;
typedef CU_STREAM_BATCH_MEM_OP_PARAMS *PCU_STREAM_BATCH_MEM_OP_PARAMS;

#endif

#define CU_SUCCEEDED(Result) (Result == CUDA_SUCCESS)
#define CU_FAILED(Result) (Result != CUDA_SUCCESS)

#include "CuDeviceAttributes.h"

//
// Older CUDA headers lack these optional driver attributes.
//

#define PH_CU_MEM_DECOMPRESS_ALGORITHM_MASK ((CU_DEVICE_ATTRIBUTE)136)
#define PH_CU_MEM_DECOMPRESS_MAXIMUM_LENGTH ((CU_DEVICE_ATTRIBUTE)137)

#define CU_MEMHOSTALLOC_PORTABLE        0x01
#define CU_MEMHOSTALLOC_DEVICEMAP       0x02
#define CU_MEMHOSTALLOC_WRITECOMBINED   0x04
#define CU_MEMHOSTREGISTER_PORTABLE     0x01
#define CU_MEMHOSTREGISTER_DEVICEMAP    0x02
#define CU_MEMHOSTREGISTER_IOMEMORY     0x04
#define CU_MEMPEERREGISTER_DEVICEMAP    0x02

typedef union _CU_MEM_HOST_ALLOC_FLAGS {
    struct _Struct_size_bytes_(sizeof(ULONG)) {
        ULONG Portable:1;
        ULONG DeviceMap:1;
        ULONG WriteCombined:1;
    };
    LONG AsLong;
    ULONG AsULong;
} CU_MEM_HOST_ALLOC_FLAGS;
C_ASSERT(sizeof(CU_MEM_HOST_ALLOC_FLAGS) == sizeof(ULONG));

typedef union _CU_MEM_HOST_REGISTER_FLAGS {
    struct _Struct_size_bytes_(sizeof(ULONG)) {
        ULONG Portable:1;
        ULONG DeviceMap:1;
        ULONG IoMemory:1;
    };
    LONG AsLong;
    ULONG AsULong;
} CU_MEM_HOST_REGISTER_FLAGS;
C_ASSERT(sizeof(CU_MEM_HOST_REGISTER_FLAGS) == sizeof(ULONG));

//
// Initialization.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_INIT)(
    _In_ ULONG Flags
    );
typedef CU_INIT *PCU_INIT;

//
// Errors.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_GET_ERROR_NAME)(
    _In_ CU_RESULT Error,
    _Outptr_result_z_ PCSZ *ErrorString
    );
typedef CU_GET_ERROR_NAME *PCU_GET_ERROR_NAME;

typedef
_Must_inspect_result_
CU_RESULT
(CU_GET_ERROR_STRING)(
    _In_ CU_RESULT Error,
    _Outptr_result_z_ PCSZ *ErrorString
    );
typedef CU_GET_ERROR_STRING *PCU_GET_ERROR_STRING;

//
// Driver Version.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_DRIVER_GET_VERSION)(
    _Out_ PLONG DriverVersion
    );
typedef CU_DRIVER_GET_VERSION *PCU_DRIVER_GET_VERSION;

//
// Device Management.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_DEVICE_GET)(
    _Out_ PCU_DEVICE Device,
    _In_ LONG Ordinal
    );
typedef CU_DEVICE_GET *PCU_DEVICE_GET;

typedef
_Must_inspect_result_
CU_RESULT
(CU_DEVICE_GET_COUNT)(
    _Out_ PLONG Count
    );
typedef CU_DEVICE_GET_COUNT *PCU_DEVICE_GET_COUNT;

typedef
_Must_inspect_result_
CU_RESULT
(CU_DEVICE_GET_NAME)(
    _Out_writes_z_(SizeOfNameBufferInBytes) PCHAR NameBuffer,
    _In_ LONG SizeOfNameBufferInBytes,
    _In_ CU_DEVICE Device
    );
typedef CU_DEVICE_GET_NAME *PCU_DEVICE_GET_NAME;

typedef
_Must_inspect_result_
CU_RESULT
(CU_DEVICE_TOTAL_MEMORY)(
    _Out_ PSIZE_T TotalMemoryInBytes,
    _In_ CU_DEVICE Device
    );
typedef CU_DEVICE_TOTAL_MEMORY *PCU_DEVICE_TOTAL_MEMORY;

typedef
_Must_inspect_result_
CU_RESULT
(CU_DEVICE_COMPUTE_CAPABILITY)(
    _Out_ PLONG Major,
    _Out_ PLONG Minor,
    _In_ CU_DEVICE Device
    );
typedef CU_DEVICE_COMPUTE_CAPABILITY *PCU_DEVICE_COMPUTE_CAPABILITY;

typedef
_Must_inspect_result_
CU_RESULT
(CU_DEVICE_GET_ATTRIBUTE)(
    _Out_ PLONG AttributeValuePointer,
    _In_ CU_DEVICE_ATTRIBUTE Attribute,
    _In_ CU_DEVICE Device
    );
typedef CU_DEVICE_GET_ATTRIBUTE *PCU_DEVICE_GET_ATTRIBUTE;

//
// Context Management.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_CTX_CREATE)(
    _Out_ PCU_CONTEXT *ContextPointer,
    _In_ CU_CTX_CREATE_FLAGS Flags,
    _In_ CU_DEVICE Device
    );
typedef CU_CTX_CREATE *PCU_CTX_CREATE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_CTX_DESTROY)(
    _In_ _Post_invalid_ PCU_CONTEXT Context
    );
typedef CU_CTX_DESTROY *PCU_CTX_DESTROY;

typedef
_Must_inspect_result_
CU_RESULT
(CU_CTX_PUSH_CURRENT)(
    _In_ PCU_CONTEXT Context
    );
typedef CU_CTX_PUSH_CURRENT *PCU_CTX_PUSH_CURRENT;

typedef
_Must_inspect_result_
CU_RESULT
(CU_CTX_POP_CURRENT)(
    _Outptr_opt_result_maybenull_ PPCU_CONTEXT ContextPointer
    );
typedef CU_CTX_POP_CURRENT *PCU_CTX_POP_CURRENT;

typedef
_Must_inspect_result_
CU_RESULT
(CU_CTX_SET_CURRENT)(
    _In_ PCU_CONTEXT Context
    );
typedef CU_CTX_SET_CURRENT *PCU_CTX_SET_CURRENT;

typedef
_Must_inspect_result_
CU_RESULT
(CU_CTX_GET_CURRENT)(
    _Out_ PCU_CONTEXT *Context
    );
typedef CU_CTX_GET_CURRENT *PCU_CTX_GET_CURRENT;

typedef
_Must_inspect_result_
CU_RESULT
(CU_CTX_GET_DEVICE)(
    _Out_ PCU_DEVICE Device
    );
typedef CU_CTX_GET_DEVICE *PCU_CTX_GET_DEVICE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_CTX_SYNCHRONIZE)(
    VOID
    );
typedef CU_CTX_SYNCHRONIZE *PCU_CTX_SYNCHRONIZE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_CTX_GET_STREAM_PRIORITY_RANGE)(
    _Out_ PULONG LeastPriority,
    _Out_ PULONG GreatestPriority
    );
typedef CU_CTX_GET_STREAM_PRIORITY_RANGE *PCU_CTX_GET_STREAM_PRIORITY_RANGE;

//
// Module Management.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_MODULE_LOAD)(
    _Outptr_result_maybenull_ PPCU_MODULE ModulePointer,
    _In_ PCSZ Path
    );
typedef CU_MODULE_LOAD *PCU_MODULE_LOAD;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MODULE_UNLOAD)(
    _In_ _Post_invalid_ PCU_MODULE Module
    );
typedef CU_MODULE_UNLOAD *PCU_MODULE_UNLOAD;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MODULE_LOAD_DATA_EX)(
    _Out_ PPCU_MODULE ModulePointer,
    _In_z_ PCHAR Image,
    _In_ LONG NumberOfOptions,
    _In_reads_(NumberOfOptions) PCU_JIT_OPTION Options,
    _Out_writes_(NumberOfOptions) PVOID *OptionValuesPointer
    );
typedef CU_MODULE_LOAD_DATA_EX *PCU_MODULE_LOAD_DATA_EX;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MODULE_GET_FUNCTION)(
    _Out_ PPCU_FUNCTION FunctionPointer,
    _In_ PCU_MODULE Module,
    _In_ PCSZ FunctioName
    );
typedef CU_MODULE_GET_FUNCTION *PCU_MODULE_GET_FUNCTION;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MODULE_GET_GLOBAL)(
    _Out_ PPCU_DEVICE_POINTER DevicePtrPointer,
    _Out_ PSIZE_T SizeInBytes,
    _In_ PCU_MODULE Module,
    _In_ PCSZ Name
    );
typedef CU_MODULE_GET_GLOBAL *PCU_MODULE_GET_GLOBAL;

//
// Stream Management.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_CREATE)(
    _Out_ CU_STREAM *Stream,
    _In_ CU_STREAM_FLAGS Flags
    );
typedef CU_STREAM_CREATE *PCU_STREAM_CREATE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_CREATE_WITH_PRIORITY)(
    _Out_ CU_STREAM *Stream,
    _In_ CU_STREAM_FLAGS Flags,
    _In_ ULONG Priority
    );
typedef CU_STREAM_CREATE_WITH_PRIORITY *PCU_STREAM_CREATE_WITH_PRIORITY;

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_DESTROY)(
    _In_ _Post_invalid_ CU_STREAM Stream
    );
typedef CU_STREAM_DESTROY *PCU_STREAM_DESTROY;

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_QUERY)(
    _In_ CU_STREAM Stream
    );
typedef CU_STREAM_QUERY *PCU_STREAM_QUERY;

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_SYNCHRONIZE)(
    _In_ CU_STREAM Stream
    );
typedef CU_STREAM_SYNCHRONIZE *PCU_STREAM_SYNCHRONIZE;

typedef
_Must_inspect_result_
CU_RESULT
(CALLBACK CU_STREAM_CALLBACK)(
    _In_opt_ CU_STREAM Stream,
    _In_ CU_RESULT Status,
    _In_opt_ PVOID UserData
    );
typedef CU_STREAM_CALLBACK *PCU_STREAM_CALLBACK;

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_ADD_CALLBACK)(
    _In_ CU_STREAM Stream,
    _In_ PCU_STREAM_CALLBACK Callback,
    _In_opt_ PVOID UserData,
    _In_ ULONG Flags
    );
typedef CU_STREAM_ADD_CALLBACK *PCU_STREAM_ADD_CALLBACK;

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_ATTACH_MEM_ASYNC)(
    _In_ CU_STREAM Stream,
    _In_ CU_DEVICE_POINTER Address,
    _In_ _Pre_ _Field_range_(==, 0) SIZE_T Length,
    _In_ CU_MEM_ATTACH_FLAGS Flags
    );
typedef CU_STREAM_ATTACH_MEM_ASYNC *PCU_STREAM_ATTACH_MEM_ASYNC;

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_WAIT_EVENT)(
    _In_ PCU_STREAM Stream,
    _In_ PCU_EVENT Event,
    _In_ ULONG Unused
    );
typedef CU_STREAM_WAIT_EVENT *PCU_STREAM_WAIT_EVENT;

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_WAIT_VALUE_32)(
    _In_ CU_STREAM Stream,
    _In_ PCU_DEVICE_POINTER Address,
    _In_ ULONG Value,
    _In_ CU_STREAM_WAIT_VALUE Flags
    );
typedef CU_STREAM_WAIT_VALUE_32 *PCU_STREAM_WAIT_VALUE_32;

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_WRITE_VALUE_32)(
    _In_ CU_STREAM Stream,
    _In_ PCU_DEVICE_POINTER Address,
    _In_ ULONG Value,
    _In_ CU_STREAM_WRITE_VALUE Flags
    );
typedef CU_STREAM_WRITE_VALUE_32 *PCU_STREAM_WRITE_VALUE_32;

typedef
_Must_inspect_result_
CU_RESULT
(CU_STREAM_BATCH_MEM_OP)(
    _In_ CU_STREAM Stream,
    _In_ ULONG Count,
    _In_reads_(Count) PCU_STREAM_BATCH_MEM_OP_PARAMS Params,
    _In_ ULONG Flags
    );
typedef CU_STREAM_BATCH_MEM_OP *PCU_STREAM_BATCH_MEM_OP;

//
// Event Management.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_EVENT_CREATE)(
    _Outptr_result_maybenull_ PPCU_EVENT EventPointer,
    _In_ CU_EVENT_FLAGS Flags
    );
typedef CU_EVENT_CREATE *PCU_EVENT_CREATE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_EVENT_DESTROY)(
    _In_ _Post_invalid_ PCU_EVENT Event
    );
typedef CU_EVENT_DESTROY *PCU_EVENT_DESTROY;

typedef
_Must_inspect_result_
CU_RESULT
(CU_EVENT_ELAPSED_TIME)(
    _Out_ PFLOAT Milliseconds,
    _In_ PCU_EVENT StartEvent,
    _In_ PCU_EVENT EndEvent
    );
typedef CU_EVENT_ELAPSED_TIME *PCU_EVENT_ELAPSED_TIME;

typedef
_Must_inspect_result_
CU_RESULT
(CU_EVENT_QUERY)(
    _In_ PCU_EVENT Event
    );
typedef CU_EVENT_QUERY *PCU_EVENT_QUERY;

typedef
_Must_inspect_result_
CU_RESULT
(CU_EVENT_RECORD)(
    _In_ PCU_EVENT Event,
    _In_ PCU_STREAM Stream
    );
typedef CU_EVENT_RECORD *PCU_EVENT_RECORD;

typedef
_Must_inspect_result_
CU_RESULT
(CU_EVENT_SYNCHRONIZE)(
    _In_ PCU_EVENT Event
    );
typedef CU_EVENT_SYNCHRONIZE *PCU_EVENT_SYNCHRONIZE;

//
// Memory Management.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEM_ALLOC)(
    _Out_ PCU_DEVICE_POINTER DevicePointer,
    _In_ SIZE_T SizeInBytes
    );
typedef CU_MEM_ALLOC *PCU_MEM_ALLOC;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEM_FREE)(
    _In_ CU_DEVICE_POINTER DevicePointer
    );
typedef CU_MEM_FREE *PCU_MEM_FREE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEM_HOST_ALLOC)(
    _Outptr_result_nullonfailure_ PVOID *pHostPointer,
    _In_ SIZE_T SizeInBytes,
    _In_ CU_MEM_HOST_ALLOC_FLAGS Flags
    );
typedef CU_MEM_HOST_ALLOC *PCU_MEM_HOST_ALLOC;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEM_ALLOC_MANAGED)(
    _Out_ PCU_DEVICE_POINTER DevicePointer,
    _In_ SIZE_T SizeInBytes,
    _In_ CU_MEM_ATTACH_FLAGS Flags
    );
typedef CU_MEM_ALLOC_MANAGED *PCU_MEM_ALLOC_MANAGED;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEM_PREFETCH_ASYNC)(
    _In_ CU_DEVICE_POINTER DevicePointer,
    _In_ SIZE_T Count,
    _In_ CU_DEVICE DestDevice,
    _In_ PCU_STREAM Stream
    );
typedef CU_MEM_PREFETCH_ASYNC *PCU_MEM_PREFETCH_ASYNC;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEM_HOST_GET_DEVICE_POINTER)(
    _Out_ PCU_DEVICE_POINTER DevicePointer,
    _In_ PVOID HostPointer,
    _In_ LONG Unused
    );
typedef CU_MEM_HOST_GET_DEVICE_POINTER *PCU_MEM_HOST_GET_DEVICE_POINTER;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEM_HOST_REGISTER)(
    _In_ PVOID HostPointer,
    _In_ SIZE_T SizeInBytes,
    _In_ CU_MEM_HOST_REGISTER_FLAGS Flags
    );
typedef CU_MEM_HOST_REGISTER *PCU_MEM_HOST_REGISTER;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEM_HOST_UNREGISTER)(
    _In_ PVOID HostPointer
    );
typedef CU_MEM_HOST_UNREGISTER *PCU_MEM_HOST_UNREGISTER;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEM_FREE_HOST)(
    _In_ _Post_invalid_ PVOID HostPointer
    );
typedef CU_MEM_FREE_HOST *PCU_MEM_FREE_HOST;

//
// Memcpy Functions.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEMCPY_HOST_TO_DEVICE)(
    _In_ CU_DEVICE_POINTER DestDevicePointer,
    _In_reads_bytes_(ByteCount) PVOID SourceHostPointer,
    _In_ SIZE_T ByteCount
    );
typedef CU_MEMCPY_HOST_TO_DEVICE *PCU_MEMCPY_HOST_TO_DEVICE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEMCPY_DEVICE_TO_HOST)(
    _Out_writes_(ByteCount) PVOID DestHostPointer,
    _In_ CU_DEVICE_POINTER SourceDevicePointer,
    _In_ SIZE_T ByteCount
    );
typedef CU_MEMCPY_DEVICE_TO_HOST *PCU_MEMCPY_DEVICE_TO_HOST;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEMCPY_HOST_TO_DEVICE_ASYNC)(
    _In_ CU_DEVICE_POINTER DestDevicePointer,
    _In_reads_bytes_(ByteCount) PVOID SourceHostPointer,
    _In_ SIZE_T ByteCount,
    _In_opt_ CU_STREAM Stream
    );
typedef CU_MEMCPY_HOST_TO_DEVICE_ASYNC *PCU_MEMCPY_HOST_TO_DEVICE_ASYNC;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEMCPY_DEVICE_TO_HOST_ASYNC)(
    _Out_writes_bytes_(ByteCount) PVOID DestHostPointer,
    _In_ CU_DEVICE_POINTER SourceDevicePointer,
    _In_ SIZE_T ByteCount,
    _In_opt_ CU_STREAM Stream
    );
typedef CU_MEMCPY_DEVICE_TO_HOST_ASYNC *PCU_MEMCPY_DEVICE_TO_HOST_ASYNC;

//
// Memset Functions.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEMSET_D8_ASYNC)(
    _Out_writes_(NumberOfElements * sizeof(Element)) PVOID Address,
    _In_ BYTE Element,
    _In_ SIZE_T NumberOfElements,
    _In_ CU_STREAM Stream
    );
typedef CU_MEMSET_D8_ASYNC *PCU_MEMSET_D8_ASYNC;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEMSET_D16_ASYNC)(
    _Out_writes_(NumberOfElements * sizeof(Element)) PVOID Address,
    _In_ USHORT Element,
    _In_ SIZE_T NumberOfElements,
    _In_ CU_STREAM Stream
    );
typedef CU_MEMSET_D16_ASYNC *PCU_MEMSET_D16_ASYNC;

typedef
_Must_inspect_result_
CU_RESULT
(CU_MEMSET_D32_ASYNC)(
    _Out_writes_(NumberOfElements * sizeof(Element)) PVOID Address,
    _In_ ULONG Element,
    _In_ SIZE_T NumberOfElements,
    _In_ CU_STREAM Stream
    );
typedef CU_MEMSET_D32_ASYNC *PCU_MEMSET_D32_ASYNC;

//
// Functions.
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_LAUNCH_KERNEL)(
    _In_ PCU_FUNCTION Function,
    _In_ ULONG GridDimX,
    _In_ ULONG GridDimY,
    _In_ ULONG GridDimZ,
    _In_ ULONG BlockDimX,
    _In_ ULONG BlockDimY,
    _In_ ULONG BlockDimZ,
    _In_ ULONG SharedMemoryInBytes,
    _In_ CU_STREAM Stream,
    _In_opt_ PVOID *KernelParameters,
    _In_opt_ PVOID *Extra
    );
typedef CU_LAUNCH_KERNEL *PCU_LAUNCH_KERNEL;

//
// Occupancy
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_OCCUPANCY_MAX_ACTIVE_BLOCKS_PER_MULTIPROCESSOR)(
    _Out_ LONG *NumBlocks,
    _In_ PCU_FUNCTION Function,
    _In_ LONG BlockSize,
    _In_ SIZE_T DynamicSharedMemorySize
    );
typedef CU_OCCUPANCY_MAX_ACTIVE_BLOCKS_PER_MULTIPROCESSOR
      *PCU_OCCUPANCY_MAX_ACTIVE_BLOCKS_PER_MULTIPROCESSOR;

typedef
_Must_inspect_result_
CU_RESULT
(CU_OCCUPANCY_MAX_ACTIVE_BLOCKS_PER_MULTIPROCESSOR_WITH_FLAGS)(
    _Out_ LONG *NumBlocks,
    _In_ PCU_FUNCTION Function,
    _In_ LONG BlockSize,
    _In_ SIZE_T DynamicSharedMemorySize,
    _In_ CU_OCCUPANCY_FLAGS OccupancyFlags
    );
typedef CU_OCCUPANCY_MAX_ACTIVE_BLOCKS_PER_MULTIPROCESSOR_WITH_FLAGS
      *PCU_OCCUPANCY_MAX_ACTIVE_BLOCKS_PER_MULTIPROCESSOR_WITH_FLAGS;

typedef
SIZE_T
(CUDACBCALLTYPE CU_OCCUPANCY_B2D_SIZE)(
    _In_ LONG Blocksize
    );
typedef CU_OCCUPANCY_B2D_SIZE *PCU_OCCUPANCY_B2D_SIZE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_OCCUPANCY_MAX_POTENTIAL_BLOCK_SIZE)(
    _Out_ LONG *MinimumGridSize,
    _Out_ LONG *BlockSize,
    _In_ PCU_FUNCTION Function,
    _In_opt_ PCU_OCCUPANCY_B2D_SIZE OccupancyBlockSizeToDynamicMemSize,
    _In_ SIZE_T DynamicSharedMemorySize,
    _In_ LONG BlockSizeLimit
    );
typedef CU_OCCUPANCY_MAX_POTENTIAL_BLOCK_SIZE
      *PCU_OCCUPANCY_MAX_POTENTIAL_BLOCK_SIZE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_OCCUPANCY_MAX_POTENTIAL_BLOCK_SIZE_WITH_FLAGS)(
    _Out_ LONG *MinimumGridSize,
    _Out_ LONG *BlockSize,
    _In_ PCU_FUNCTION Function,
    _In_opt_ PCU_OCCUPANCY_B2D_SIZE OccupancyBlockSizeToDynamicMemSize,
    _In_ SIZE_T DynamicSharedMemorySize,
    _In_ LONG BlockSizeLimit,
    _In_ CU_OCCUPANCY_FLAGS OccupancyFlags
    );
typedef CU_OCCUPANCY_MAX_POTENTIAL_BLOCK_SIZE_WITH_FLAGS
      *PCU_OCCUPANCY_MAX_POTENTIAL_BLOCK_SIZE_WITH_FLAGS;

//
// Link Management
//

typedef
_Must_inspect_result_
CU_RESULT
(CU_LINK_CREATE)(
    _In_ ULONG NumberOfOptions,
    _In_reads_(NumberOfOptions) PCU_JIT_OPTION Options,
    _In_reads_(NumberOfOptions) PVOID *OptionValues,
    _Out_ PCU_LINK_STATE *LinkState
    );
typedef CU_LINK_CREATE *PCU_LINK_CREATE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_LINK_ADD_DATA)(
    _In_ PCU_LINK_STATE LinkState,
    _In_ CU_JIT_INPUT_TYPE JitInputType,
    _In_reads_(SizeInBytes) PCHAR Data,
    _In_ SIZE_T SizeInBytes,
    _In_opt_ PCHAR Name,
    _In_ ULONG NumberOfOptions,
    _In_reads_(NumberOfOptions) PCU_JIT_OPTION Options,
    _In_reads_(NumberOfOptions) PVOID *OptionValues
    );
typedef CU_LINK_ADD_DATA *PCU_LINK_ADD_DATA;

typedef
_Must_inspect_result_
CU_RESULT
(CU_LINK_ADD_FILE)(
    _In_ PCU_LINK_STATE LinkState,
    _In_ CU_JIT_INPUT_TYPE JitInputType,
    _In_ PCSZ Path,
    _In_ ULONG NumberOfOptions,
    _In_reads_(NumberOfOptions) PCU_JIT_OPTION Options,
    _In_reads_(NumberOfOptions) PVOID *OptionValues
    );
typedef CU_LINK_ADD_FILE *PCU_LINK_ADD_FILE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_LINK_COMPLETE)(
    _In_ PCU_LINK_STATE LinkState,
    _Out_writes_bytes_(*SizeInBytes) PVOID *Module,
    _Out_ SIZE_T *SizeInBytes
    );
typedef CU_LINK_COMPLETE *PCU_LINK_COMPLETE;

typedef
_Must_inspect_result_
CU_RESULT
(CU_LINK_DESTROY)(
    _In_ PCU_LINK_STATE LinkState
    );
typedef CU_LINK_DESTROY *PCU_LINK_DESTROY;

//
// Define the CU_FUNCTION_TABLE X-macro.  Each macro receives (Upper, Name) as
// as its parameters, where Upper represents the pointer type name (excluding
// the leading 'PCU'), and name is the capitalized name of the function, e.g.:
//
//      (INIT, Init)
//      (GET_ERROR_NAME, GetErrorName)
//

#define CU_FUNCTION_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY)          \
                                                                   \
    FIRST_ENTRY(                                                   \
        INIT,                                                      \
        Init                                                       \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        GET_ERROR_NAME,                                            \
        GetErrorName                                               \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        GET_ERROR_STRING,                                          \
        GetErrorString                                             \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        DRIVER_GET_VERSION,                                        \
        DriverGetVersion                                           \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        DEVICE_GET,                                                \
        DeviceGet                                                  \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        DEVICE_GET_COUNT,                                          \
        DeviceGetCount                                             \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        DEVICE_GET_NAME,                                           \
        DeviceGetName                                              \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        DEVICE_TOTAL_MEMORY,                                       \
        DeviceTotalMem                                             \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        DEVICE_COMPUTE_CAPABILITY,                                 \
        DeviceComputeCapability                                    \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        DEVICE_GET_ATTRIBUTE,                                      \
        DeviceGetAttribute                                         \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        CTX_SET_CURRENT,                                           \
        CtxSetCurrent                                              \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        CTX_GET_CURRENT,                                           \
        CtxGetCurrent                                              \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        CTX_GET_DEVICE,                                            \
        CtxGetDevice                                               \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        CTX_SYNCHRONIZE,                                           \
        CtxSynchronize                                             \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        CTX_GET_STREAM_PRIORITY_RANGE,                             \
        CtxGetStreamPriorityRange                                  \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        LINK_COMPLETE,                                             \
        LinkComplete                                               \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        LINK_DESTROY,                                              \
        LinkDestroy                                                \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MODULE_LOAD,                                               \
        ModuleLoad                                                 \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MODULE_UNLOAD,                                             \
        ModuleUnload                                               \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MODULE_LOAD_DATA_EX,                                       \
        ModuleLoadDataEx                                           \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MODULE_GET_FUNCTION,                                       \
        ModuleGetFunction                                          \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        STREAM_CREATE,                                             \
        StreamCreate                                               \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        STREAM_CREATE_WITH_PRIORITY,                               \
        StreamCreateWithPriority                                   \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        STREAM_QUERY,                                              \
        StreamQuery                                                \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        STREAM_SYNCHRONIZE,                                        \
        StreamSynchronize                                          \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        STREAM_ADD_CALLBACK,                                       \
        StreamAddCallback                                          \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        STREAM_ATTACH_MEM_ASYNC,                                   \
        StreamAttachMemAsync                                       \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        STREAM_WAIT_EVENT,                                         \
        StreamWaitEvent                                            \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        STREAM_WAIT_VALUE_32,                                      \
        StreamWaitValue32                                          \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        STREAM_WRITE_VALUE_32,                                     \
        StreamWriteValue32                                         \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        STREAM_BATCH_MEM_OP,                                       \
        StreamBatchMemOp                                           \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        EVENT_CREATE,                                              \
        EventCreate                                                \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        EVENT_ELAPSED_TIME,                                        \
        EventElapsedTime                                           \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        EVENT_QUERY,                                               \
        EventQuery                                                 \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        EVENT_RECORD,                                              \
        EventRecord                                                \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        EVENT_SYNCHRONIZE,                                         \
        EventSynchronize                                           \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MEM_PREFETCH_ASYNC,                                        \
        MemPrefetchAsync                                           \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MEM_HOST_UNREGISTER,                                       \
        MemHostUnregister                                          \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MEM_HOST_ALLOC,                                            \
        MemHostAlloc                                               \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MEM_ALLOC_MANAGED,                                         \
        MemAllocManaged                                            \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MEM_FREE_HOST,                                             \
        MemFreeHost                                                \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MEMSET_D8_ASYNC,                                           \
        MemsetD8Async                                              \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MEMSET_D16_ASYNC,                                          \
        MemsetD16Async                                             \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        MEMSET_D32_ASYNC,                                          \
        MemsetD32Async                                             \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        OCCUPANCY_MAX_ACTIVE_BLOCKS_PER_MULTIPROCESSOR,            \
        OccupancyMaxActiveBlocksPerMultiprocessor                  \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        OCCUPANCY_MAX_ACTIVE_BLOCKS_PER_MULTIPROCESSOR_WITH_FLAGS, \
        OccupancyMaxActiveBlocksPerMultiprocessorWithFlags         \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        OCCUPANCY_MAX_POTENTIAL_BLOCK_SIZE,                        \
        OccupancyMaxPotentialBlockSize                             \
    )                                                              \
                                                                   \
    ENTRY(                                                         \
        OCCUPANCY_MAX_POTENTIAL_BLOCK_SIZE_WITH_FLAGS,             \
        OccupancyMaxPotentialBlockSizeWithFlags                    \
    )                                                              \
                                                                   \
    LAST_ENTRY(                                                    \
        LAUNCH_KERNEL,                                             \
        LaunchKernel                                               \
    )

#define CU_FUNCTION_TABLE_ENTRY(ENTRY)     \
    CU_FUNCTION_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_CU_FUNCTION_STRUCT(Upper, Name) \
    PCU_##Upper Name;


//
// Define the CU_FUNCTION_V2_TABLE X-macro.  This is identical to the table
// above, except the _v2 versions of functions will be loaded.
//

#define CU_FUNCTION_V2_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
                                                             \
    ENTRY(                                                   \
        CTX_CREATE,                                          \
        CtxCreate                                            \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        CTX_DESTROY,                                         \
        CtxDestroy                                           \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        CTX_POP_CURRENT,                                     \
        CtxPopCurrent                                        \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        CTX_PUSH_CURRENT,                                    \
        CtxPushCurrent                                       \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        EVENT_DESTROY,                                       \
        EventDestroy                                         \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        LINK_CREATE,                                         \
        LinkCreate                                           \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        LINK_ADD_DATA,                                       \
        LinkAddData                                          \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        LINK_ADD_FILE,                                       \
        LinkAddFile                                          \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        MEM_HOST_GET_DEVICE_POINTER,                         \
        MemHostGetDevicePointer                              \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        MEM_HOST_REGISTER,                                   \
        MemHostRegister                                      \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        MEM_ALLOC,                                           \
        MemAlloc                                             \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        MEM_FREE,                                            \
        MemFree                                              \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        MEMCPY_HOST_TO_DEVICE,                               \
        MemcpyHtoD                                           \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        MEMCPY_DEVICE_TO_HOST,                               \
        MemcpyDtoH                                           \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        MEMCPY_HOST_TO_DEVICE_ASYNC,                         \
        MemcpyHtoDAsync                                      \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        MEMCPY_DEVICE_TO_HOST_ASYNC,                         \
        MemcpyDtoHAsync                                      \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        MODULE_GET_GLOBAL,                                   \
        ModuleGetGlobal                                      \
    )                                                        \
                                                             \
    ENTRY(                                                   \
        STREAM_DESTROY,                                      \
        StreamDestroy                                        \
    )

#define CU_FUNCTION_V2_TABLE_ENTRY(ENTRY)     \
    CU_FUNCTION_V2_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_CU_FUNCTION_V2_STRUCT(Upper, Name) \
    PCU_##Upper Name;

typedef struct _CU_FUNCTIONS {
    CU_FUNCTION_TABLE_ENTRY(EXPAND_AS_CU_FUNCTION_STRUCT)
    CU_FUNCTION_V2_TABLE_ENTRY(EXPAND_AS_CU_FUNCTION_STRUCT)
} CU_FUNCTIONS;
typedef CU_FUNCTIONS *PCU_FUNCTIONS;

//
// Dimensions helper.
//

typedef struct _CU_DIM3 {
    ULONG X;
    ULONG Y;
    ULONG Z;
    ULONG Padding;
} CU_DIM3;
typedef CU_DIM3 *PCU_DIM3;

//
// Declare CU component and define vtbl methods.
//

DECLARE_COMPONENT(Cu, CU);

//
// Vtbl functions.
//

typedef
_Must_inspect_result_
_Success_(return >= 0)
CU_RESULT
(STDAPICALLTYPE LOAD_CU_DEVICE_ATTRIBUTES)(
    _In_ struct _CU *Cu,
    _Inout_ PCU_DEVICE_ATTRIBUTES AttributesPointer,
    _In_ CU_DEVICE Device
    );
typedef LOAD_CU_DEVICE_ATTRIBUTES *PLOAD_CU_DEVICE_ATTRIBUTES;

//
// CU vtbl.
//

typedef struct _CU_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(CU);
    PLOAD_CU_DEVICE_ATTRIBUTES LoadCuDeviceAttributes;
} CU_VTBL;
typedef CU_VTBL *PCU_VTBL;

//
// Private non-vtbl methods.
//

typedef
HRESULT
(NTAPI CU_INITIALIZE)(
    _In_ struct _CU *Cu
    );
typedef CU_INITIALIZE *PCU_INITIALIZE;

typedef
VOID
(NTAPI CU_RUNDOWN)(
    _In_ _Post_ptr_invalid_ struct _CU *Cu
    );
typedef CU_RUNDOWN *PCU_RUNDOWN;

//
// Occupancy stats per function.
//

typedef struct _CU_OCCUPANCY {

    //
    // Obtained via Cu->OccupancyMaxActiveBlocksPerMultiprocessorWithFlags.
    //

    LONG NumBlocks;

    //
    // Obtained via Cu->OccupancyMaxPotentialBlockSizeWithFlags.
    //

    LONG MinimumGridSize;
    LONG BlockSize;

    //
    // Pad out to an 8-byte boundary.
    //

    ULONG Padding;
} CU_OCCUPANCY;
typedef CU_OCCUPANCY *PCU_OCCUPANCY;

//
// PerfectHashCuda
//

typedef
VOID
(PERFECT_HASH_CUDA_GRAPH_FUNCTION)(
    _Inout_ struct _GRAPH *Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );
typedef PERFECT_HASH_CUDA_GRAPH_FUNCTION
      *PPERFECT_HASH_CUDA_GRAPH_FUNCTION;

typedef
VOID
(PERFECT_HASH_CUDA_HOST_GRAPH_FUNCTION)(
    _Inout_ struct _GRAPH *Graph
    );
typedef PERFECT_HASH_CUDA_HOST_GRAPH_FUNCTION
      *PPERFECT_HASH_CUDA_HOST_GRAPH_FUNCTION;

typedef
VOID
(PERFECT_HASH_CUDA_HASH_KEYS)(
    _Inout_ struct _GRAPH *Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );
typedef PERFECT_HASH_CUDA_HASH_KEYS *PPERFECT_HASH_CUDA_HASH_KEYS;

typedef
VOID
(PERFECT_HASH_CUDA_ADD_HASHED_KEYS)(
    _Inout_ struct _GRAPH *Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );
typedef PERFECT_HASH_CUDA_ADD_HASHED_KEYS
      *PPERFECT_HASH_CUDA_ADD_HASHED_KEYS;

typedef
HRESULT
(PERFECT_HASH_CUDA_ADD_KEYS)(
    _Inout_ struct _GRAPH *Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );
typedef PERFECT_HASH_CUDA_ADD_KEYS *PPERFECT_HASH_CUDA_ADD_KEYS;

typedef
HRESULT
(PERFECT_HASH_CUDA_ASSIGN)(
    _Inout_ struct _GRAPH *Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );
typedef PERFECT_HASH_CUDA_ASSIGN *PPERFECT_HASH_CUDA_ASSIGN;

//
// Use CUDA atomic counter types on both sides of the module boundary.
// The host descriptor allocation also owns the endpoint readback and
// up to PH_ENDPOINT_L2_NUM_SETS counters immediately after the summary.
// It survives any failure to drain the graph's stream.
//

typedef struct _CU_ENDPOINT_SUMMARY {
    unsigned long long Concentration;
    unsigned long long WindowLines;
    unsigned long long WindowPages;
    unsigned long long Misses;
    unsigned int SameLine;
    unsigned int SamePage;
    unsigned int SameLargePage;
    unsigned int UsedLines;
} CU_ENDPOINT_SUMMARY;

typedef struct _CU_ENDPOINT_STAGING {
    ULONGLONG ScoredAttempt;
    ULONG ScoredLines;
    ULONG NeedsDtlb;
    CU_ENDPOINT_SUMMARY Summary;
} CU_ENDPOINT_STAGING, *PCU_ENDPOINT_STAGING;

#define CU_ENDPOINT_STAGING_BYTES (sizeof(CU_ENDPOINT_STAGING) + \
    PH_ENDPOINT_L2_NUM_SETS * sizeof(unsigned int))

#define CU_ENDPOINT_HOST(Graph)                                 \
    ((PCU_ENDPOINT_STAGING)((Graph)->CuDeviceGraphStaging + 1))

typedef enum _CU_COVERAGE_OPERATION {
    CuCoveragePrepare,
    CuCoverageUpload,
    CuCoverageCalculate,
    CuCoverageCopy,

    //
    // Reserve a separate operation range for hosts that provide
    // endpoint staging after the graph descriptor. A host with a
    // descriptor alone must never address that storage.
    //

    CuCoverageScoreEndpoints = 0x100,
    CuCoverageCompleteEndpoints,
    CuCoverageFinishDtlb
} CU_COVERAGE_OPERATION;

//
// Each probe contributes at most two sectors and two lines. Each count
// fits in 16 bits. The low 32 bits of the score hold the original draw.
//

#define PH_CU_MAX_RANK_SUBSET_KEYS 4096u
#define PH_CU_MAX_RANK_SUBSET_ATTEMPTS 262144u
#define PH_CU_RANK_SUBSET_BYTES(Budget, Count)               \
    ((Budget) * sizeof(ULONGLONG) + (Count) * sizeof(ULONG))

//
// Allow for a fixed summary even on graphs with very small frontiers.
//

#define CU_COVERAGE_SCRATCH_BYTES(Info)                                      \
    ALIGN_UP_XMMWORD(max((Info)->CuVertexLocksSizeInBytes, (ULONGLONG)4096))

//
// Place K immutable subset indices in the last K words of the spare's
// scratch.  In Graph.cu, frontier A can use V words, but frontier B
// gets at most N entries from GraphCuPeelNeighborVertex, one per key.
// Also preserve all coverage details until selection.  Return zero to
// use the host hash if either region would overlap the map.
//

FORCEINLINE
ULONGLONG
CuCoverageMapOffset(
    _In_ ULONG Vertices,
    _In_ ULONG NumberOfKeys,
    _In_ ULONG Count,
    _In_ ULONGLONG Capacity,
    _In_ ULONGLONG DetailEnd
    )
{
    ULONGLONG Offset;
    ULONGLONG FrontierEnd;
    ULONGLONG Bytes;

    Bytes = (ULONGLONG)Count * sizeof(ULONG);
    if (!Count || Count > NumberOfKeys || NumberOfKeys > Vertices ||
        Bytes > Capacity) {
        return 0;
    }

    Offset = Capacity - Bytes;
    FrontierEnd = ((ULONGLONG)Vertices + NumberOfKeys) * sizeof(ULONG);
    if (Offset < FrontierEnd || Offset < DetailEnd) {
        return 0;
    }
    return Offset;
}

#define USES_CU_COVERAGE(Graph)                                      \
    (WantsAssignedMemoryCoverage(Graph) ||                           \
     (WantsAssignedMemoryCoverageForKeysSubset(Graph) &&             \
      (Graph)->Vtbl->CalculateAssignedMemoryCoverageForKeysSubset == \
          GraphCuFinalizeCoverage))

typedef
HRESULT
(PERFECT_HASH_CUDA_COVERAGE)(
    _Inout_ struct _GRAPH *Graph,
    _In_ CU_COVERAGE_OPERATION Operation
    );
typedef PERFECT_HASH_CUDA_COVERAGE *PPERFECT_HASH_CUDA_COVERAGE;

HRESULT
GraphCuScoreEndpoints(
    _Inout_ struct _GRAPH *Graph,
    _In_ CU_COVERAGE_OPERATION Operation
    );

VOID
STDAPICALLTYPE
GraphCuFinalizeCoverage(
    _In_ struct _GRAPH *Graph
    );

HRESULT
GraphCuCopyAssigned(
    _In_ struct _GRAPH *Graph
    );

typedef
HRESULT
(PERFECT_HASH_CUDA_VERIFY)(
    _Inout_ struct _GRAPH *Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );
typedef PERFECT_HASH_CUDA_VERIFY *PPERFECT_HASH_CUDA_VERIFY;

typedef
HRESULT
(PERFECT_HASH_CUDA_IS_GRAPH_ACYCLIC)(
    _Inout_ struct _GRAPH *Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );
typedef PERFECT_HASH_CUDA_IS_GRAPH_ACYCLIC
      *PPERFECT_HASH_CUDA_IS_GRAPH_ACYCLIC;

typedef
SIZE_T
(PERFECT_HASH_CUDA_COUNT_NONEMPTY)(
    _In_ struct _GRAPH *Graph,
    _In_ PLONG Values,
    _In_ SIZE_T NumberOfValues
    );
typedef PERFECT_HASH_CUDA_COUNT_NONEMPTY
      *PPERFECT_HASH_CUDA_COUNT_NONEMPTY;

//
// Define the PERFECT_HASH_CUDA_FUNCTION_TABLE X-macro.
//

#define PERFECT_HASH_CUDA_FUNCTION_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
                                                                         \
    FIRST_ENTRY(ADD_KEYS, AddKeys)                                       \
                                                                         \
    ENTRY(ASSIGN, Assign)                                                \
                                                                         \
    ENTRY(VERIFY, Verify)                                                \
    ENTRY(COVERAGE, AssignedCoverage)                                    \
                                                                         \
    LAST_ENTRY(IS_GRAPH_ACYCLIC, IsAcyclic)

#define PERFECT_HASH_CUDA_FUNCTION_TABLE_ENTRY(ENTRY)     \
    PERFECT_HASH_CUDA_FUNCTION_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_PERFECT_HASH_CUDA_FUNCTION_STRUCT(Upper, Name) \
    PPERFECT_HASH_CUDA_##Upper Name;

typedef struct _PERFECT_HASH_CUDA_FUNCTIONS {
    PERFECT_HASH_CUDA_FUNCTION_TABLE_ENTRY(
        EXPAND_AS_PERFECT_HASH_CUDA_FUNCTION_STRUCT)
} PERFECT_HASH_CUDA_FUNCTIONS;
typedef PERFECT_HASH_CUDA_FUNCTIONS *PPERFECT_HASH_CUDA_FUNCTIONS;

//
// Define the CU structure that encapsulates all CUDA Driver functionality.
//

DEFINE_UNUSED_STATE(CU);
DEFINE_UNUSED_FLAGS(CU);

#define PERFECT_HASH_CU_JIT_LOG_BUFFER_SIZE_IN_BYTES 1024
#define PERFECT_HASH_CU_DEFAULT_BLOCKS_PER_GRID 16
#define PERFECT_HASH_CU_DEFAULT_THREADS_PER_BLOCK 128
#define PERFECT_HASH_CU_DEFAULT_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS 1500

extern CHAR JitInfoLogBuffer[PERFECT_HASH_CU_JIT_LOG_BUFFER_SIZE_IN_BYTES];
extern CHAR JitErrorLogBuffer[PERFECT_HASH_CU_JIT_LOG_BUFFER_SIZE_IN_BYTES];

typedef struct _Struct_size_bytes_(SizeOfStruct) _CU {
    COMMON_COMPONENT_HEADER(CU);

    //
    // Number of nvcuda function pointers.
    //

    ULONG NumberOfCuFunctions;

    //
    // Reserved for the former cuRAND host API. Keep the layout stable.
    //

    ULONG ReservedCuRandCount;

    //
    // Number of PerfectHashCuda.dll function pointers.
    //

    ULONG NumberOfPerfectHashCudaFunctions;

    //
    // Driver Version.
    //

    LONG DriverVersionRaw;
    USHORT DriverMajor;
    USHORT DriverMinor;

    ULONG Padding1;

    //
    // Number of CUDA devices present on the system.
    //

    LONG NumberOfDevices;

    //
    // Pad out to 8-byte boundary.
    //

    ULONG Padding2;

    //
    // nvcuda.dll module.
    //

    HMODULE NvCudaModule;

    //
    // Reserved cuRAND host module slot.
    //

    HMODULE ReservedCuRandModule;

    //
    // PerfectHashCuda.dll module.
    //

    HMODULE PerfectHashCudaModule;

    //
    // Function pointers.
    //

    union {

        //
        // Inline the Cu functions for convenience.
        //

        struct {
            CU_FUNCTION_TABLE_ENTRY(EXPAND_AS_CU_FUNCTION_STRUCT)
            CU_FUNCTION_V2_TABLE_ENTRY(EXPAND_AS_CU_FUNCTION_STRUCT)
        };

        CU_FUNCTIONS CuFunctions;
    };

    //
    // Preserve the offsets of the solver entry points after retiring the
    // three host cuRAND functions.
    //

    PVOID ReservedCuRandFunctions[3];

    union {

        //
        // Inline the PerfectHashCuda functions for convenience.
        //

        struct {
            PERFECT_HASH_CUDA_FUNCTION_TABLE_ENTRY(
                EXPAND_AS_PERFECT_HASH_CUDA_FUNCTION_STRUCT)
        };

        PERFECT_HASH_CUDA_FUNCTIONS PerfectHashCudaFunctions;
    };

    //
    // The Cu vtbl interface.
    //

    CU_VTBL Interface;

} CU;
typedef CU *PCU;

//
// Decls
//

#if defined(PH_USE_CUDA) && defined(_PERFECT_HASH_INTERNAL_BUILD)
struct _PH_PILOT_MPHF_TABLE;

static inline
BOOLEAN
IsCudaPilotMphfEnabled(
    VOID
    )
{
#ifdef PH_WINDOWS
    CHAR Value[2];

    return (GetEnvironmentVariableA("PERFECT_HASH_PILOT_CUDA",
                                    Value,
                                    ARRAYSIZE(Value)) == 1 &&
            Value[0] == '1');
#else
    const char *Value = getenv("PERFECT_HASH_PILOT_CUDA");

    return (Value && Value[0] == '1' && Value[1] == '\0');
#endif
}

HRESULT
CuCreatePilotMphf(
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) LPCVOID Keys,
    _In_ ULONGLONG NumberOfKeys,
    _In_ ULONG KeySizeInBytes,
    _In_ ULONGLONG BaseSeed,
    _Outptr_ struct _PH_PILOT_MPHF_TABLE **TablePointer
    );
#endif

extern CU_INITIALIZE CuInitialize;
extern CU_RUNDOWN CuRundown;
extern LOAD_CU_DEVICE_ATTRIBUTES LoadCuDeviceAttributes;

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
