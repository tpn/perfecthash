/*++

Copyright (c) 2020-2023 Trent Nelson <trent@trent.me>

Module Name:

    PerfectHashCu.h

Abstract:

    This is the private header file for PerfectHash-specific parts of the
    NVIDIA CUDA component.

--*/

#pragma once

#include "stdafx.h"
#include "CuLocality.h"

//
// Defaults
//

#define PERFECT_HASH_CU_BLOCKS_PER_GRID 1024
#define PERFECT_HASH_CU_THREADS_PER_BLOCK 128
#define PERFECT_HASH_CU_WDDM_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS 1500
#define PERFECT_HASH_CU_RANDOM_NUMBER_BATCH_SIZE 16384
#define PERFECT_HASH_CU_RNG_DEFAULT PerfectHashCuRngPhilox43210Id

//
// Error handling function and helper macro.
//

typedef
_Success_(return >= 0)
_Check_return_opt_
HRESULT
(NTAPI PERFECT_HASH_PRINT_CU_ERROR)(
    _In_ PCU Cu,
    _In_ PCSZ FunctionName,
    _In_ PCSZ FileName,
    _In_ ULONG LineNumber,
    _In_ CU_RESULT Error
    );
typedef PERFECT_HASH_PRINT_CU_ERROR *PPERFECT_HASH_PRINT_CU_ERROR;
extern PERFECT_HASH_PRINT_CU_ERROR PerfectHashPrintCuError;

#define CU_ERROR(Name, CuResult)             \
    PerfectHashPrintCuError(Cu,              \
                            #Name,           \
                            __FILE__,        \
                            __LINE__,        \
                            (ULONG)CuResult)

#define CU_CHECK(CuResult, Name)                   \
    if (CU_FAILED(CuResult)) {                     \
        CU_ERROR(Name, CuResult);                  \
        Result = PH_E_CUDA_DRIVER_API_CALL_FAILED; \
        goto Error;                                \
    }

#ifndef PH_WINDOWS
#define CU_PRINT_JIT_ERROR_LOG_BUFFER()            \
    fprintf(stderr, "%s\n", &JitErrorLogBuffer[0])
#else
#define CU_PRINT_JIT_ERROR_LOG_BUFFER()   \
        PRINT_CSTR(&JitErrorLogBuffer[0])
#endif

#define CU_LINK_CHECK(CuResult, Name)              \
    if (CU_FAILED(CuResult)) {                     \
        CU_ERROR(Name, CuResult);                  \
        CU_PRINT_JIT_ERROR_LOG_BUFFER();           \
        Result = PH_E_CUDA_DRIVER_API_CALL_FAILED; \
        goto Error;                                \
    }

//
// CUDA device information.
//

typedef struct _PH_CU_DEVICE {

    //
    // Ordinal of the device.
    //

    LONG Ordinal;

    //
    // Device driver handle.
    //

    CU_DEVICE Handle;

    //
    // Name of the device.
    //

    STRING Name;
    CHAR NameBuffer[32];

    //
    // Device attributes.
    //

    CU_DEVICE_ATTRIBUTES Attributes;

} PH_CU_DEVICE;
typedef PH_CU_DEVICE *PPH_CU_DEVICE;

typedef struct _PH_CU_DEVICES {
    LONG NumberOfDevices;
    LONG Padding;

    _Writable_elements_(NumberOfDevices)
    PPH_CU_DEVICE Devices;
} PH_CU_DEVICES;
typedef PH_CU_DEVICES *PPH_CU_DEVICES;

//
// Define an X-macro for the CUDA kernels.
//
// The entry callback parameters are as follows.
//
//  1. The name of the kernel.
//  2. The number of blocks per grid.
//  3. The number of threads per block.
//  4. Runtime target in milliseconds for WDDM drivers only.
//

#if 0
#define PERFECT_HASH_CUDA_KERNELS_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
                                                                        \
    FIRST_ENTRY(                                                        \
        LoadKeyStats,                                                   \
        PERFECT_HASH_CU_BLOCKS_PER_GRID,                                \
        PERFECT_HASH_CU_THREADS_PER_BLOCK,                              \
        PERFECT_HASH_CU_WDDM_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS      \
    )                                                                   \
                                                                        \
    ENTRY(                                                              \
        HashKeys,                                                       \
        PERFECT_HASH_CU_BLOCKS_PER_GRID,                                \
        PERFECT_HASH_CU_THREADS_PER_BLOCK,                              \
        PERFECT_HASH_CU_WDDM_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS      \
    )                                                                   \
                                                                        \
    ENTRY(                                                              \
        AddKeysToGraph,                                                 \
        PERFECT_HASH_CU_BLOCKS_PER_GRID,                                \
        PERFECT_HASH_CU_THREADS_PER_BLOCK,                              \
        PERFECT_HASH_CU_WDDM_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS      \
    )                                                                   \
                                                                        \
    LAST_ENTRY(                                                         \
        IsGraphAcyclic,                                                 \
        PERFECT_HASH_CU_BLOCKS_PER_GRID,                                \
        PERFECT_HASH_CU_THREADS_PER_BLOCK,                              \
        PERFECT_HASH_CU_WDDM_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS      \
    )
#else
#define PERFECT_HASH_CUDA_KERNELS_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
                                                                        \
    FIRST_ENTRY(                                                        \
        HashKeys,                                                       \
        PERFECT_HASH_CU_BLOCKS_PER_GRID,                                \
        PERFECT_HASH_CU_THREADS_PER_BLOCK,                              \
        PERFECT_HASH_CU_WDDM_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS      \
    )

#define PERFECT_HASH_CUDA_KERNELS_TABLE_ENTRY(ENTRY)     \
    PERFECT_HASH_CUDA_KERNELS_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_CUDA_KERNEL_ENUM(Name, BlocksPerGrid, ThreadsPerBlock, \
                                   RuntimeTargetInMilliseconds)          \
    PerfectHashCudaKernel##Name##Id,
#endif

typedef enum _PERFECT_HASH_CUDA_KERNEL_ID {

    PerfectHashCudaKernelNullId = 0,

    PERFECT_HASH_CUDA_KERNELS_TABLE_ENTRY(EXPAND_AS_CUDA_KERNEL_ENUM)

    PerfectHashCudaKernelInvalidId,

} PERFECT_HASH_CUDA_KERNEL_ID;

extern const STRING PerfectHashCuKernelNames[];
static const BYTE NumberOfPerfectHashCuKernels =
    PerfectHashCudaKernelInvalidId - 1;

static
INLINE
const STRING*
PerfectHashGetCudaKernelName(
    _In_ PERFECT_HASH_CUDA_KERNEL_ID Id
    )
{
    return &PerfectHashCuKernelNames[Id];
}

//
// Each CUDA kernel is represented by the following PH_CU_KERNEL structure.  It
// captures the kernel name and the kernel entry point, as well as occupancy
// stats and kernel launch parameters.  Each device participating in solving
// gets a unique instance of this structure for each kernel (as different
// devices may have different capabilities and thus different launch
// parameters).
//

typedef struct _PH_CU_KERNEL {
    const STRING* Name;
    PCU_FUNCTION Function;
    CU_OCCUPANCY Occupancy;
    CU_STREAM Stream;
    PERFECT_HASH_CUDA_KERNEL_ID Id;
    ULONG BlocksPerGrid;
    ULONG ThreadsPerBlock;
    ULONG RuntimeTargetInMilliseconds;
} PH_CU_KERNEL, *PPH_CU_KERNEL;

//
// The optional screening entry points accept the same private packet.
// V1 accepts up to 32 candidates. V2 also accepts 33 to 128 candidates
// with at most 64 rows and 32,768 vertices. These limits are part of the
// V2 contract. V3 uses the V2 limits and requires Reserved to contain
// the same nonzero stride as Stride for logical attempts. V1 and V2
// require Reserved == 0 and use Stride only for RNG subsequences.
//

#define PH_CU_MAX_CANDIDATES 32u
#define PH_CU_MAX_WIDE_CANDIDATES 128u
#define PH_CU_MAX_WIDE_ROWS 64u
#define PH_CU_MAX_WIDE_VERTICES                               \
    ((16u << 20) / (PH_CU_MAX_WIDE_ROWS * sizeof(ULONGLONG)))
#define PH_CU_WIDEN_AFTER_ATTEMPTS 1024u
#define PH_CU_MAX_WIDE_DEVICES 8u

typedef struct _PH_CU_CANDIDATE {
    ULONG Seeds[5];
    ULONG Deleted;
    ULONG VertexCollision;
    ULONG WarpCollision;
} PH_CU_CANDIDATE, *PPH_CU_CANDIDATE;

typedef struct _PH_CU_BATCH {
    ULONG SizeOfStruct;
    ULONG Reserved;
    ULONGLONG Seed;
    ULONGLONG Subsequence;
    ULONGLONG Offset;
    ULONGLONG Attempt;
    ULONG Stride;
    ULONG NumberOfSeeds;
    ULONG SeedMasks[5];
    ULONG HashShift;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    union {
        ULONG VertexMask;
        ULONG Bank2Vertices;
    };
    ULONG Bank1Vertices;
    ULONG NumberOfVertices;
    ULONG NumberOfKeys;
    ULONG Normalize;
    ULONG Bipartite;
    ULONG FastRange;
    ULONG Width;
    ULONG Rows;
    PULONG Keys;
    PVOID Vertices;
    PPH_CU_CANDIDATE Results;
} PH_CU_BATCH, *PPH_CU_BATCH;

#define PH_CU_BATCH_RESULT_BYTES                     \
    (sizeof(PH_CU_CANDIDATE) * PH_CU_MAX_CANDIDATES)

C_ASSERT(sizeof(PH_CU_CANDIDATE) == 32);
C_ASSERT(sizeof(PVOID) != 8 || sizeof(PH_CU_BATCH) == 136);
C_ASSERT(FIELD_OFFSET(PH_CU_BATCH, Bank2Vertices) == 76);
C_ASSERT(FIELD_OFFSET(PH_CU_BATCH, Bank1Vertices) == 80);

typedef
HRESULT
(PH_CU_LAUNCH_BATCH)(
    _In_ PPH_CU_BATCH Batch,
    _In_ CU_STREAM Stream
    );
typedef PH_CU_LAUNCH_BATCH *PPH_CU_LAUNCH_BATCH;

struct _GRAPH;

typedef
_Success_(return == S_OK)
HRESULT
(PH_CU_RANK_SUBSET)(
    _In_ struct _GRAPH *Graph,
    _In_ PPH_CU_BATCH Batch,
    _In_ CU_STREAM Stream,
    _In_ ULONG Budget,
    _Out_ PPH_CU_CANDIDATE Winner,
    _Out_ PULONG Attempt
    );
typedef PH_CU_RANK_SUBSET *PPH_CU_RANK_SUBSET;

typedef struct _PH_CU_FIXED_SEED1_SEARCH {
    ULONG SizeOfStruct;
    ULONG NumberOfKeys;
    ULONG NumberOfVertices;
    ULONG HashShift;
    ULONG NumberOfDevices;
    ULONG Reserved;
    ULONGLONG BaseSeed;
    ULONGLONG MaxAttempts;
    ULONGLONG TimeoutMilliseconds;
    const ULONG *HostKeys;
    const LONG *DeviceOrdinals;
    volatile ULONG *StopFlag;
} PH_CU_FIXED_SEED1_SEARCH, *PPH_CU_FIXED_SEED1_SEARCH;

typedef struct _PH_CU_FIXED_SEED1_RESULT {
    ULONG SizeOfStruct;
    ULONG Found;
    ULONG Seed1;
    ULONG Seed2;
    ULONG Seed3;
    ULONG WinningDeviceOrdinal;
    ULONGLONG TotalAttempts;
    ULONGLONG Seed1CandidatesScored;
    ULONGLONG ContractedPairs;
} PH_CU_FIXED_SEED1_RESULT, *PPH_CU_FIXED_SEED1_RESULT;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PH_CU_SEARCH_FIXED_SEED1_CONTRACTION)(
    _In_ PPH_CU_FIXED_SEED1_SEARCH Search,
    _Out_ PPH_CU_FIXED_SEED1_RESULT OutResult
    );
typedef PH_CU_SEARCH_FIXED_SEED1_CONTRACTION
      *PPH_CU_SEARCH_FIXED_SEED1_CONTRACTION;

//
// cuEventRecord takes its stream handle by value. The legacy driver
// slot in Cu.h adds an extra indirection. Use the same native signature
// for the solver and the recording probe.
//

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_RECORD_EVENT)(
    _In_ PCU_EVENT Event,
    _In_ CU_STREAM Stream
    );
typedef PH_CU_RECORD_EVENT *PPH_CU_RECORD_EVENT;

//
// Optional driver query for allocation identity on a shared primary.
//

#define PH_CU_POINTER_ATTRIBUTE_BUFFER_ID 7

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_POINTER_GET_ATTRIBUTES)(
    _In_ ULONG Count,
    _In_reads_(Count) PULONG Attributes,
    _In_reads_(Count) PVOID *Data,
    _In_ CU_DEVICE_POINTER Address
    );
typedef PH_CU_POINTER_GET_ATTRIBUTES *PPH_CU_POINTER_GET_ATTRIBUTES;

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_ALLOCATE_ASYNC)(
    _Out_ PCU_DEVICE_POINTER Address,
    _In_ SIZE_T Bytes,
    _In_ PVOID Pool,
    _In_ CU_STREAM Stream
    );
typedef PH_CU_ALLOCATE_ASYNC *PPH_CU_ALLOCATE_ASYNC;

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_FREE_ASYNC)(
    _In_ CU_DEVICE_POINTER Address,
    _In_ CU_STREAM Stream
    );
typedef PH_CU_FREE_ASYNC *PPH_CU_FREE_ASYNC;

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_DESTROY_POOL)(
    _In_ PVOID Pool
    );
typedef PH_CU_DESTROY_POOL *PPH_CU_DESTROY_POOL;

typedef struct _PH_CU_BUFFER {
    CU_DEVICE_POINTER Address;
    ULONGLONG Id;
    BOOL Deferred;
    ULONG Padding;
} PH_CU_BUFFER, *PPH_CU_BUFFER;

//
// Aligned graph allocations, held with their heap when teardown cannot
// confirm completion of transfers on the owning stream.
//

typedef struct _PH_CU_HOST_ARRAYS {
    PALLOCATOR Allocator;
    PVOID Addresses[8];
} PH_CU_HOST_ARRAYS, *PPH_CU_HOST_ARRAYS;

//
// Only the thread that pushed a frame may recover it. The synchronous
// coordinator shares one record across graph and device teardown. Each
// worker has a local record, with a separate one for nested batch calls.
//

typedef struct _PH_CU_CALLER_FRAME {
    struct _PH_CU_DEVICE_CONTEXT *Pending;
    PCU_CONTEXT Previous;
} PH_CU_CALLER_FRAME, *PPH_CU_CALLER_FRAME;

//
// Keep the first-bank seeds and the plugin's contracted pairs until
// this worker changes shape, refreshes the bank or releases the graph.
//

typedef struct _PH_CU_LINK64_RETRY {
    PVOID State;
    VOID (*Destroy)(_In_opt_ PVOID State);
    ULONG Draws;
    ULONG Seed1;
    ULONG Seed3;
    ULONG Seed4;
    HRESULT Verdict;
    BOOLEAN LinkIsClear;
    BYTE Padding[3];
    LARGE_INTEGER ElapsedMicroseconds;
} PH_CU_LINK64_RETRY, *PPH_CU_LINK64_RETRY;

typedef
HRESULT
(PH_CU_PREPARE_LINK64)(
    _Inout_ struct _GRAPH *Graph,
    _Inout_ PPH_CU_LINK64_RETRY Retry
    );
typedef PH_CU_PREPARE_LINK64 *PPH_CU_PREPARE_LINK64;

FORCEINLINE
VOID
ReleaseChm02Retry(
    _Inout_ PPH_CU_LINK64_RETRY Retry
    )
{
    if (Retry->State) {
        Retry->Destroy(Retry->State);
        Retry->State = NULL;
    }
    Retry->Draws = 0;
    Retry->Verdict = S_FALSE;
}

//
// Each unique device in the system that will be participating in graph solving
// will have an instance of PH_CU_DEVICE_CONTEXT allocated.  This structure is
// responsible for encapsulating a per-device CUDA context, plus references to
// the CUDA module and graph solving kernel entry function.
//

typedef struct _PH_CU_DEVICE_CONTEXT {

    //
    // Pointer to an RTL instance.
    //

    PRTL Rtl;

    //
    // Device ordinal and driver handle.  Invariant: these two fields will
    // always match the corresponding fields in the Device member.
    //

    LONG Ordinal;
    CU_DEVICE Handle;

    //
    // Parent device this context points at.
    //

    PPH_CU_DEVICE Device;

    //
    // Pointer to the parent CU instance.
    //

    PCU Cu;

    //
    // CUDA context and module.
    //

    PCU_CONTEXT Context;
    PCU_MODULE Module;

#define EXPAND_AS_FIRST_CUDA_KERNEL(Name, BlocksPerGrid, ThreadsPerBlock, \
                                    RuntimeTargetInMilliseconds)          \
    union {                                                               \
        PH_CU_KERNEL Name##Kernel;                                        \
        PH_CU_KERNEL FirstKernel;                                         \
    };

#define EXPAND_AS_CUDA_KERNEL(Name, BlocksPerGrid, ThreadsPerBlock, \
                              RuntimeTargetInMilliseconds)          \
    PH_CU_KERNEL Name##Kernel;

#define EXPAND_AS_LAST_CUDA_KERNEL(Name, BlocksPerGrid, ThreadsPerBlock, \
                                   RuntimeTargetInMilliseconds)          \
    union {                                                              \
        PH_CU_KERNEL Name##Kernel;                                       \
        PH_CU_KERNEL LastKernel;                                         \
    };

    PERFECT_HASH_CUDA_KERNELS_TABLE(
        EXPAND_AS_FIRST_CUDA_KERNEL,
        EXPAND_AS_CUDA_KERNEL,
        EXPAND_AS_LAST_CUDA_KERNEL
    )

    //
    // Owned nonblocking stream for uploads and the associated solver.
    //

    CU_STREAM Stream;

    //
    // Base address of the keys currently copied to the device.
    //

    CU_DEVICE_POINTER KeysBaseAddress;

    //
    // Size of the keys array in bytes.
    //

    SIZE_T KeysSizeInBytes;

    //
    // Device address of the CU_DEVICE_ATTRIBUTES struct.
    //

    CU_DEVICE_POINTER DeviceAttributes;

    //
    // Device address of the GRAPH_INFO structure.
    //

    CU_DEVICE_POINTER DeviceGraphInfoAddress;

    //
    // Number of solving contexts associated with this device.
    //

    ULONG NumberOfSolveContexts;
    BOOL PendingBatch;

    //
    // Base address of array of device graphs (one per solve context).
    //

    struct _GRAPH *DeviceGraphs;

    //
    // Scratch is owned by this record. Repeated ordinals use only their
    // first record for cooperative launches.
    //

    CU_DEVICE_POINTER BatchScratch;
    SIZE_T BatchBytes;
    ULONG BatchWidth;
    BOOLEAN RundownFailed;
    BOOLEAN BuffersProcessed;
    BOOLEAN TriedWideBatch;
    BOOLEAN WideBatch;
    PPH_CU_POINTER_GET_ATTRIBUTES PointerGetAttributes;
    PPH_CU_CALLER_FRAME Caller;

    //
    // Optional stream-ordered allocations from a worker-owned pool.
    // The application can set a different current pool on this device.
    //

    PVOID MemoryPool;
    PPH_CU_ALLOCATE_ASYNC AllocateAsync;
    PPH_CU_FREE_ASYNC FreeAsync;
    PPH_CU_DESTROY_POOL DestroyPool;

    //
    // Upload sources outlive a failed submission or wait. The keys
    // object owns its array or file mapping. Linked PTX also requires
    // private copies of the device attributes and per-size graph info.
    //

    PPERFECT_HASH_KEYS PendingKeys;
    PVOID PendingAttributes;
    PVOID PendingGraphInfo;

    //
    // An unpublished direct output must outlive any queued DMA even
    // when both the winner wait and its recovery wait report errors.
    //

    PVOID PendingOutput;
    SIZE_T PendingOutputSize;
    PH_CU_HOST_ARRAYS PendingHost[2];

    //
    // One serialized worker per record. Track at most two graphs of
    // seven arrays each plus the graph descriptors, device attributes,
    // keys, graph info and both scratch allocations during a batch
    // upgrade. The device record outlives its graphs, even if rundown
    // cannot make their context current.
    //

    PH_CU_BUFFER Buffers[2 * 7 + 6];
    PH_CU_CANDIDATE BatchResults[PH_CU_MAX_WIDE_CANDIDATES];
    PH_CU_LINK64_RETRY Retry;

    //
    // Optional locality services. Each independent worker owns one domain
    // stream and its matching VMM mappings, indexed by the buffer slots
    // above. Keep the ordinary stream available for placement failures.
    //

    PCPH_CU_LOCALITY_INTERFACE Locality;
    PH_CU_LOCALITY_INFO LocalityInfo;
    PH_CU_PARTITION_SET Domain;
    PH_CU_LARGE_ALLOCATION Mappings[2 * 7 + 6];
    CU_STREAM DefaultStream;
    CU_STREAM *WorkerStream;

    //
    // A staged upload lives through its stream wait. In-place keys live
    // through the entire solve, including any subsequent graph resizes.
    //

    PVOID StagedKeys;
    SIZE_T StagedBytes;
    BOOLEAN KeysRegistered;
    BOOLEAN KeysInPlace;
    BYTE Padding[6];

} PH_CU_DEVICE_CONTEXT;
typedef PH_CU_DEVICE_CONTEXT *PPH_CU_DEVICE_CONTEXT;

CU_RESULT
InitializeChm02MemoryPool(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext
    );

CU_RESULT
DrainChm02RundownStream(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _Out_opt_ PBOOLEAN Drained
    );

CU_RESULT
DisableChm02Partition(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext
    );

CU_RESULT
AllocateChm02Buffer(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _Out_ PCU_DEVICE_POINTER Address,
    _In_ SIZE_T Bytes
    );

CU_RESULT
FreeChm02Buffer(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _In_ CU_DEVICE_POINTER Address
    );

VOID
FreeChm02Buffers(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _In_ ULONG Count,
    _Inout_updates_(Count) PCU_DEVICE_POINTER Buffers
    );

CU_RESULT
PushChm02Context(
    _In_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _Inout_ PPH_CU_CALLER_FRAME Caller
    );

CU_RESULT
PushChm02CallerContext(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext
    );

HRESULT
PopChm02CallerContext(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext
    );

BOOLEAN
RestoreChm02CallerContext(
    _Inout_ PPH_CU_CALLER_FRAME Caller
    );

BOOLEAN
PushChm02RundownContext(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _In_ ULONG Attempts
    );

HRESULT
PopChm02Context(
    _In_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _Inout_ PPH_CU_CALLER_FRAME Caller
    );

typedef struct _PH_CU_DEVICE_CONTEXTS {
    LONG NumberOfDeviceContexts;
    LONG Padding;

    //
    // Keep the ordered prefix in this heap allocation. Worker layout
    // checks construct a temporary runtime context on the caller's stack.
    //

    PH_CU_CANDIDATE Batch[PH_CU_MAX_WIDE_CANDIDATES * PH_CU_MAX_WIDE_DEVICES];
    PH_CU_DEVICE_CONTEXT DeviceContexts[ANYSIZE_ARRAY];
} PH_CU_DEVICE_CONTEXTS;
typedef PH_CU_DEVICE_CONTEXTS *PPH_CU_DEVICE_CONTEXTS;

//
// A PERFECT_HASH_CONTEXT will have a single instance of PH_CU_RUNTIME_CONTEXT.
//

typedef union _PH_CU_RUNTIME_FLAGS {
    struct {
        ULONG Initialized:1;
        ULONG WantsRandomHostSeeds:1;
        ULONG SawCuRngSeed:1;
        ULONG SawCuConcurrency:1;
        ULONG HasLink64Context:1;
        ULONG Unused:27;
    };
    ULONG AsULong;
} PH_CU_RUNTIME_FLAGS, *PPH_CU_RUNTIME_FLAGS;

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_PRIMARY_RETAIN)(
    _Out_ PCU_CONTEXT *Context,
    _In_ CU_DEVICE Device
    );
typedef PH_CU_PRIMARY_RETAIN *PPH_CU_PRIMARY_RETAIN;

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_PRIMARY_RELEASE)(
    _In_ CU_DEVICE Device
    );
typedef PH_CU_PRIMARY_RELEASE *PPH_CU_PRIMARY_RELEASE;

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_MEMORY_INFO)(
    _Out_ PSIZE_T FreeBytes,
    _Out_ PSIZE_T TotalBytes
    );
typedef PH_CU_MEMORY_INFO *PPH_CU_MEMORY_INFO;

typedef struct _PH_CU_RUNTIME_CONTEXT {
    PCU Cu;
    PH_CU_RUNTIME_FLAGS Flags;
    ULONG NumberOfDevices;
    ULONG NumberOfContexts;
    ULONG NumberOfRandomHostSeeds;
    PERFECT_HASH_TABLE_CREATE_FLAGS GraphFlags;
    PCUNICODE_STRING CuRngName;
    PERFECT_HASH_CU_RNG_ID CuRngId;
    volatile LONG DiscardPool;
    ULONGLONG CuRngSeed;
    ULONGLONG CuRngSubsequence;
    ULONGLONG CuRngOffset;
    PVALUE_ARRAY Ordinals;
    PVALUE_ARRAY BlocksPerGrid;
    PVALUE_ARRAY ThreadsPerBlock;
    PVALUE_ARRAY KernelRuntimeTarget;
    PUNICODE_STRING CuPtxPath;
    PUNICODE_STRING CuCudaDevRuntimeLibPath;
    PPERFECT_HASH_PATH PtxPath;
    PPERFECT_HASH_PATH RuntimeLibPath;

    //
    // CUDA devices.
    //

    PH_CU_DEVICES CuDevices;

    //
    // CUDA device contexts.
    //

    PPH_CU_DEVICE_CONTEXTS CuDeviceContexts;
    PH_CU_CALLER_FRAME Caller;
    PPH_CU_PRIMARY_RETAIN PrimaryRetain;
    PPH_CU_PRIMARY_RELEASE PrimaryRelease;

    PPH_CU_LAUNCH_BATCH LaunchBatch;
    PPH_CU_LAUNCH_BATCH LaunchWideBatch;
    PPH_CU_MEMORY_INFO MemoryInfo;
    PPH_CU_POINTER_GET_ATTRIBUTES PointerGetAttributes;

    //
    // A single coordinator owns the prefix, including across spare swaps.
    // The scheduler can fall back to ordered scalar attempts at any time.
    //

    PH_CU_CALLER_FRAME BatchCaller;
    PPH_CU_DEVICE_CONTEXT BatchDevices[PH_CU_MAX_CANDIDATES];
    PPH_CU_CANDIDATE Current;
    ULONG DeviceCount;
    ULONG Cursor;
    ULONG Available;
    BOOLEAN Ordered;
    BOOLEAN UseBatch;
    BOOLEAN LaunchOverrides;
    BOOLEAN ValidateBatch;
    PPH_CU_LAUNCH_BATCH LaunchShardBatch;
    PPH_CU_RANK_SUBSET RankSubset;
    PPH_CU_SEARCH_FIXED_SEED1_CONTRACTION SearchFixedSeed1Contraction;
    BOOLEAN RankedSubset;
    BYTE Padding[7];
    PPH_CU_PREPARE_LINK64 PrepareLink64;
    PPH_CU_LOCALITY_GET_INTERFACE GetLocality;

} PH_CU_RUNTIME_CONTEXT, *PPH_CU_RUNTIME_CONTEXT;

//
// Each solver GPU thread gets an instance of PH_CU_SOLVE_CONTEXT.  This
// structure ties together the host and device graphs, as well as the device
// context.
//

typedef struct _PH_CU_SOLVE_CONTEXT {

    //
    // Pointer to the owning device context.
    //

    PPH_CU_DEVICE_CONTEXT DeviceContext;

    //
    // Stream borrows the device-context stream. Keep the existing offsets.
    //

    union {
        CU_STREAM Stream;
        CU_STREAM Stream1;
        CU_STREAM FirstStream;
    };
    CU_STREAM Stream2;
    CU_STREAM Stream3;
    union {
        CU_STREAM Stream4;
        CU_STREAM LastStream;
    };

    //
    // Host and device graph instances.
    //

    struct _GRAPH *HostGraph;
    struct _GRAPH *DeviceGraph;

    //
    // Spare host and device graphs.
    //

    struct _GRAPH *HostSpareGraph;
    struct _GRAPH *DeviceSpareGraph;

} PH_CU_SOLVE_CONTEXT;
typedef PH_CU_SOLVE_CONTEXT *PPH_CU_SOLVE_CONTEXT;

typedef struct _PH_CU_SOLVE_CONTEXTS {
    ULONG NumberOfSolveContexts;
    ULONG Padding;

    PH_CU_SOLVE_CONTEXT SolveContexts[ANYSIZE_ARRAY];
} PH_CU_SOLVE_CONTEXTS;
typedef PH_CU_SOLVE_CONTEXTS *PPH_CU_SOLVE_CONTEXTS;


_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CreateCuInstance(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _COM_Outptr_ PCU *CuInstance
    );

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CreateCuRuntimeContext(
    _In_ PCU Cu,
    _Out_ PPH_CU_RUNTIME_CONTEXT *CuRuntimeContextPointer
    );

HRESULT
DestroyCuRuntimeContext(
    _Inout_ PPH_CU_RUNTIME_CONTEXT *CuRuntimeContextPointer
    );

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CheckChm02WorkerLayout(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS Parameters
    );

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
InitializeCuRuntimeContext(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters,
    _Inout_ PPH_CU_RUNTIME_CONTEXT CuRuntimeContext
    );

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CreatePerfectHashCuDevices(
    _In_ PCU Cu,
    _In_ PALLOCATOR Allocator,
    _Inout_ PPH_CU_DEVICES Devices
    );

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CuDeviceContextInitializeKernels(
    _In_ PPH_CU_DEVICE_CONTEXT CuDeviceContext
    );

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
