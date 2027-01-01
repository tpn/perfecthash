/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Link64.cu

Abstract:

    Host entry points for the Link64 solver.  This module selects the
    kernel specialization for a request's hash function and layout, sizes
    each launch, and queues the build, resolve and verify kernels on the
    caller's stream.  Its device image holds only the build and resolve
    kernels; the optional ones come from Link64Extra.cu.  It also
    provides a serial host solver that applies the same link rule, for
    use as a test oracle and for tables too small to repay a kernel
    launch.

    See Link64.cuh for the algorithm and PerfectHashCudaLink64.h for the
    interface.

--*/

#include "Link64Private.cuh"

#define LINK64_DEFAULT_THREADS 256u
#define LINK64_SCREEN_THREADS 256u
#define LINK64_MAXIMUM_LAUNCH_THREADS 0x80000000ull

//
// Leave room in a block's shared memory for the stop word and alignment.
//

#define LINK64_SCREEN_RESERVED_BYTES 64u

#define LINK64_CUDA_CALL(Call)                       \
    do {                                             \
        const cudaError_t Status_ = (Call);          \
        if (Status_ == cudaErrorMemoryAllocation) {  \
            return PH_E_CUDA_OUT_OF_MEMORY;          \
        }                                            \
        if (Status_ != cudaSuccess) {                \
            return PH_E_CUDA_DRIVER_API_CALL_FAILED; \
        }                                            \
    } while (0)

//
// Cache the per-device values every launch needs.  Occupancy depends on
// the kernel image, so remember it for each kernel and block size.
//

typedef struct _LINK64_OCCUPANCY {
    PVOID Kernel;
    int Device;
    ULONG Threads;
    ULONG SharedBytes;
    ULONG BlocksPerMultiprocessor;
} LINK64_OCCUPANCY;

typedef struct _LINK64_DEVICE {
    int Initialized;
    int MultiprocessorCount;
    int MaximumSharedBytes;
} LINK64_DEVICE;

static LINK64_OCCUPANCY Link64Occupancy[128];
static ULONG Link64OccupancyCount;
static LINK64_DEVICE Link64Devices[32];
static std::mutex Link64Mutex;

HOST
static
HRESULT
Link64GetDevice(
    _Out_ int &Device,
    _Out_ LINK64_DEVICE &Attributes
    )
{
    LINK64_DEVICE Local = {};

    LINK64_CUDA_CALL(cudaGetDevice(&Device));

    {
        std::lock_guard<std::mutex> Lock(Link64Mutex);

        if ((ULONG)Device < ARRAYSIZE(Link64Devices) &&
            Link64Devices[Device].Initialized) {
            Attributes = Link64Devices[Device];
            return S_OK;
        }
    }

    LINK64_CUDA_CALL(cudaDeviceGetAttribute(
        &Local.MultiprocessorCount, cudaDevAttrMultiProcessorCount, Device));
    LINK64_CUDA_CALL(cudaDeviceGetAttribute(
        &Local.MaximumSharedBytes, cudaDevAttrMaxSharedMemoryPerBlockOptin,
        Device));
    Local.Initialized = 1;
    if (Local.MultiprocessorCount < 1) {
        Local.MultiprocessorCount = 1;
    }

    if ((ULONG)Device < ARRAYSIZE(Link64Devices)) {
        std::lock_guard<std::mutex> Lock(Link64Mutex);

        Link64Devices[Device] = Local;
    }
    Attributes = Local;
    return S_OK;
}

HOST
static
HRESULT
Link64GetOccupancy(
    _In_ PVOID Kernel,
    _In_ int Device,
    _In_ ULONG Threads,
    _In_ ULONG SharedBytes,
    _Out_ ULONG &BlocksPerMultiprocessor
    )
{
    int Blocks = 0;
    ULONG Index;

    {
        std::lock_guard<std::mutex> Lock(Link64Mutex);

        for (Index = 0; Index < Link64OccupancyCount; Index++) {
            const LINK64_OCCUPANCY &Entry = Link64Occupancy[Index];

            if (Entry.Kernel == Kernel && Entry.Device == Device &&
                Entry.Threads == Threads &&
                Entry.SharedBytes == SharedBytes) {
                BlocksPerMultiprocessor = Entry.BlocksPerMultiprocessor;
                return S_OK;
            }
        }
    }

    LINK64_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &Blocks, Kernel, (int)Threads, (size_t)SharedBytes));
    if (Blocks < 1) {
        return PH_E_NOT_IMPLEMENTED;
    }
    BlocksPerMultiprocessor = (ULONG)Blocks;

    {
        std::lock_guard<std::mutex> Lock(Link64Mutex);

        if (Link64OccupancyCount < ARRAYSIZE(Link64Occupancy)) {
            LINK64_OCCUPANCY &Entry = Link64Occupancy[Link64OccupancyCount++];

            Entry.Kernel = Kernel;
            Entry.Device = Device;
            Entry.Threads = Threads;
            Entry.SharedBytes = SharedBytes;
            Entry.BlocksPerMultiprocessor = BlocksPerMultiprocessor;
        }
    }
    return S_OK;
}

//
// Choose a grid for WorkItems.  Never launch more blocks than can be
// resident at once, as a thread that waits for a slot contributes
// nothing to a grid-stride loop.  KeysPerThread narrows the grid further
// so that a stopped build abandons a larger share of the keys.
//

HOST
static
HRESULT
Link64PlanLaunch(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ PVOID Kernel,
    _In_ ULONG WorkItems,
    _In_ ULONG KeysPerThread,
    _Out_ ULONG &Blocks,
    _Out_ ULONG &Threads
    )
{
    int Device = 0;
    LINK64_DEVICE Attributes = {};
    ULONG PerMultiprocessor = 0;
    ULONG Multiprocessors;
    ULONGLONG Resident;
    ULONGLONG Needed;
    HRESULT Result;

    Threads = Request->ThreadsPerBlock ? Request->ThreadsPerBlock :
                                         LINK64_DEFAULT_THREADS;
    if (KeysPerThread == 0) {
        KeysPerThread = 1;
    }

    Result = Link64GetDevice(Device, Attributes);
    if (FAILED(Result)) {
        return Result;
    }
    Result = Link64GetOccupancy(Kernel, Device, Threads, 0, PerMultiprocessor);
    if (FAILED(Result)) {
        return Result;
    }

    Multiprocessors = Request->MultiprocessorCount ?
        Request->MultiprocessorCount : (ULONG)Attributes.MultiprocessorCount;
    Resident = (ULONGLONG)Multiprocessors * PerMultiprocessor;

    //
    // Keep a launch to 2^31 threads, whatever the caller says of the
    // device.  The 32-bit key loops add the thread count to an index
    // below 2^31 and rely on the sum not wrapping.
    //

    if (Resident > LINK64_MAXIMUM_LAUNCH_THREADS / Threads) {
        Resident = LINK64_MAXIMUM_LAUNCH_THREADS / Threads;
    }

    Needed = ((ULONGLONG)WorkItems + (ULONGLONG)Threads * KeysPerThread - 1) /
             ((ULONGLONG)Threads * KeysPerThread);
    if (Needed == 0) {
        Needed = 1;
    }
    Blocks = (ULONG)(Needed < Resident ? Needed : Resident);
    return S_OK;
}

HOST
static
VOID
Link64LoadSeeds(
    _In_ const ULONG *Source,
    _Out_ GRAPH_SEEDS &GraphSeeds
    )
{
    ULONG Index;

    GraphSeeds = {};
    GraphSeeds.NumberOfSeeds = PH_CU_LINK64_MAX_SEEDS;
    for (Index = 0; Index < PH_CU_LINK64_MAX_SEEDS; Index++) {
        GraphSeeds.Seeds[Index] = Source[Index];
    }
}

HOST
static
bool
Link64IsBipartite(
    _In_ ULONG Layout
    )
{
    return Layout != PH_CU_LINK64_LAYOUT_CLASSIC_POW2;
}

//
// Check that a layout's bank sizes account for every vertex, and that
// its mask stays inside a bank.  The kernels index the forest by these
// fields without further checks.  The last argument is the second bank
// of a FastRange layout and the vertex mask of the others.
//

HOST
static
HRESULT
Link64ValidateLayout(
    _In_ ULONG Layout,
    _In_ ULONG NumberOfVertices,
    _In_ ULONG Bank1Vertices,
    _In_ ULONG Bank2VerticesOrMask
    )
{
    switch (Layout) {
        case PH_CU_LINK64_LAYOUT_FAST_RANGE:
            if (!Bank1Vertices || !Bank2VerticesOrMask ||
                (ULONGLONG)Bank1Vertices + Bank2VerticesOrMask !=
                NumberOfVertices) {
                return E_INVALIDARG;
            }
            break;

        case PH_CU_LINK64_LAYOUT_BIPARTITE_POW2:
            if (!Bank1Vertices || Bank1Vertices != NumberOfVertices >> 1 ||
                Bank2VerticesOrMask >= Bank1Vertices) {
                return E_INVALIDARG;
            }
            break;

        case PH_CU_LINK64_LAYOUT_CLASSIC_POW2:
            if (NumberOfVertices > PH_CU_LINK64_MAX_SIGNED_VERTICES) {
                return PH_E_NOT_IMPLEMENTED;
            }
            if (Bank2VerticesOrMask >= NumberOfVertices) {
                return E_INVALIDARG;
            }
            break;

        default:
            return E_INVALIDARG;
    }
    return S_OK;
}

//
// Validate a request.  The device also needs its status block, and its
// scratch when the pre-strip is on.  The host solver needs neither.
//

HOST
HRESULT
Link64ValidateRequest(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ bool OnDevice
    )
{
    HRESULT Result;

    if (!Request || Request->SizeOfStruct != sizeof(*Request) ||
        !IsValidPhCuLink64Flags(&Request->Flags) ||
        !Request->Keys || !Request->Link || !Request->Assigned ||
        !Request->NumberOfKeys || !Request->NumberOfVertices ||
        Request->NumberOfKeys > INT32_MAX ||
        (Request->AssignedBytes != sizeof(USHORT) &&
         Request->AssignedBytes != sizeof(ULONG)) ||
        (Request->AssignedMask & (Request->AssignedMask + 1u)) != 0) {
        return E_INVALIDARG;
    }
    if (OnDevice && (!Request->Status ||
                     (Request->Flags.Prestrip && !Request->Scratch))) {
        return E_INVALIDARG;
    }

    //
    // Every key index must survive the mask, or no assignment exists.
    //

    if (Request->NumberOfKeys - 1u > Request->AssignedMask) {
        return E_INVALIDARG;
    }

    if (!IsGoodPerfectHashHashFunctionId(Request->HashFunctionId)) {
        return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
    }

    Result = Link64ValidateLayout(Request->Layout,
                                  Request->NumberOfVertices,
                                  Request->Bank1Vertices,
                                  Request->Bank2Vertices);
    if (FAILED(Result)) {
        return Result;
    }

    //
    // Refuse seeds whose final shift could index past a bank.  The screen
    // kernel asks the same question of each candidate, so it never selects
    // seeds that are refused here.
    //

    if (!Link64SeedsFitLayout(Request->HashFunctionId, Request->Layout,
                              Request->NumberOfVertices,
                              Request->Bank1Vertices, Request->Seeds)) {
        return E_INVALIDARG;
    }

    //
    // An assigned value narrower than the mask could not reproduce every
    // index the mask admits.
    //

    if (Request->AssignedBytes == sizeof(USHORT) &&
        Request->AssignedMask > 0xffffu) {
        return E_INVALIDARG;
    }
    return S_OK;
}

HOST
static
SIZE_T
Link64BitmapWords(
    _In_ ULONG NumberOfVertices
    )
{
    return ((SIZE_T)NumberOfVertices + 31u) >> 5;
}

EXTERN_C
HOST
HRESULT
PhCuLink64SubmitBuild(
    _In_ PPH_CU_LINK64_REQUEST Request
    )
{
    bool Prestrip;
    cudaStream_t Stream;
    LINK64_SHAPE Shape;
    GRAPH_SEEDS GraphSeeds;
    PLINK64 Link;
    uint32_t *Seen;
    uint32_t *Many = nullptr;
    ULONG *Abort;
    PVOID Kernel;
    ULONG Blocks;
    ULONG Threads;
    HRESULT Result;

    Result = Link64ValidateRequest(Request, true);
    if (FAILED(Result)) {
        return Result;
    }
    Prestrip = Request->Flags.Prestrip;
    Stream = (cudaStream_t)Request->Stream;
    Shape = { Request->Bank1Vertices, { Request->VertexMask } };
    Link = (PLINK64)Request->Link;
    Seen = (uint32_t *)Request->Scratch;
    Abort = &Request->Status->Abort;
    Link64LoadSeeds(Request->Seeds, GraphSeeds);

    if (!Request->Flags.LinkIsClear) {
        LINK64_CUDA_CALL(cudaMemsetAsync(
            Link, 0, (SIZE_T)Request->NumberOfVertices * sizeof(LINK64),
            Stream));
    }
    LINK64_CUDA_CALL(cudaMemsetAsync(Request->Status, 0,
                                     sizeof(*Request->Status), Stream));

    if (Prestrip) {
        const SIZE_T Words = Link64BitmapWords(Request->NumberOfVertices);
        PVOID Args[] = {
            &Shape,
            &Request->NumberOfKeys,
            &Request->Keys,
            &Seen,
            &Many,
            &GraphSeeds
        };

        Many = Seen + Words;
        LINK64_CUDA_CALL(cudaMemsetAsync(Seen, 0,
                                         2 * Words * sizeof(uint32_t),
                                         Stream));

        Kernel = Link64ExtraMarkKernel(Request->HashFunctionId,
                                       Request->Layout);
        if (!Kernel) {
            return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
        }
        Result = Link64PlanLaunch(Request, Kernel, Request->NumberOfKeys, 1,
                                  Blocks, Threads);
        if (FAILED(Result)) {
            return Result;
        }
        LINK64_CUDA_CALL(cudaLaunchKernel(Kernel, dim3(Blocks), dim3(Threads),
                                          Args, 0, Stream));
    }

    {
        PVOID Args[] = {
            &Shape,
            &Request->NumberOfKeys,
            &Request->Keys,
            &Link,
            &Many,
            &Abort,
            &GraphSeeds
        };

        if (Prestrip) {
            Kernel = Link64ExtraBuildKernel(Request->HashFunctionId,
                                            Request->Layout);
        } else {
            Kernel = Link64Select(
                Request->HashFunctionId, Request->Layout,
                [](auto Id, auto Kind) {
                    constexpr auto Hash = decltype(Id)::value;
                    constexpr auto Layout = decltype(Kind)::value;

                    return (PVOID)Link64BuildKernel<Hash, Layout, false>;
                });
        }
        if (!Kernel) {
            return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
        }
        Result = Link64PlanLaunch(Request, Kernel, Request->NumberOfKeys,
                                  Request->MinimumKeysPerThread,
                                  Blocks, Threads);
        if (FAILED(Result)) {
            return Result;
        }
        LINK64_CUDA_CALL(cudaLaunchKernel(Kernel, dim3(Blocks), dim3(Threads),
                                          Args, 0, Stream));
    }
    return S_OK;
}

template<typename AssignedType>
HOST
static
HRESULT
Link64SubmitResolveTyped(
    _In_ PPH_CU_LINK64_REQUEST Request
    )
{
    const bool Prestrip = Request->Flags.Prestrip;
    cudaStream_t Stream = (cudaStream_t)Request->Stream;
    LINK64_SHAPE Shape = { Request->Bank1Vertices, { Request->VertexMask } };
    GRAPH_SEEDS GraphSeeds;
    PLINK64 Link = (PLINK64)Request->Link;
    AssignedType *Assigned = (AssignedType *)Request->Assigned;
    const uint32_t *Seen = (const uint32_t *)Request->Scratch;
    const uint32_t *Many = Prestrip ?
        Seen + Link64BitmapWords(Request->NumberOfVertices) : nullptr;
    const ULONG *Abort = &Request->Status->Abort;
    PVOID Kernel;
    ULONG Blocks;
    ULONG Threads;
    HRESULT Result;

    Link64LoadSeeds(Request->Seeds, GraphSeeds);

    if (Link64IsBipartite(Request->Layout)) {
        const ULONG Bank2 = Request->NumberOfVertices - Request->Bank1Vertices;

        {
            PVOID Args[] = {
                &Request->Bank1Vertices,
                &Link,
                &Assigned,
                &Request->AssignedMask,
                &Abort
            };

            Kernel = (PVOID)Link64ResolveBankAKernel<AssignedType>;
            Result = Link64PlanLaunch(Request, Kernel, Request->Bank1Vertices,
                                      1, Blocks, Threads);
            if (FAILED(Result)) {
                return Result;
            }
            LINK64_CUDA_CALL(cudaLaunchKernel(Kernel, dim3(Blocks),
                                              dim3(Threads), Args, 0,
                                              Stream));
        }
        if (Bank2) {
            PVOID Args[] = {
                &Request->Bank1Vertices,
                &Request->NumberOfVertices,
                &Link,
                &Assigned,
                &Request->AssignedMask,
                &Abort
            };

            Kernel = (PVOID)Link64ResolveBankBKernel<AssignedType>;
            Result = Link64PlanLaunch(Request, Kernel, Bank2, 1, Blocks,
                                      Threads);
            if (FAILED(Result)) {
                return Result;
            }
            LINK64_CUDA_CALL(cudaLaunchKernel(Kernel, dim3(Blocks),
                                              dim3(Threads), Args, 0,
                                              Stream));
        }
    } else {
        PVOID Args[] = {
            &Request->NumberOfVertices,
            &Link,
            &Assigned,
            &Request->AssignedMask,
            &Abort
        };

        Kernel = (PVOID)Link64ResolveSignedKernel<AssignedType>;
        Result = Link64PlanLaunch(Request, Kernel, Request->NumberOfVertices,
                                  1, Blocks, Threads);
        if (FAILED(Result)) {
            return Result;
        }
        LINK64_CUDA_CALL(cudaLaunchKernel(Kernel, dim3(Blocks), dim3(Threads),
                                          Args, 0, Stream));
    }

    if (Prestrip) {
        PVOID Args[] = {
            &Shape,
            &Request->NumberOfKeys,
            &Request->Keys,
            &Many,
            &Assigned,
            &Request->AssignedMask,
            &Abort,
            &GraphSeeds
        };

        Kernel = Link64ExtraFixupKernel(Request->HashFunctionId,
                                        Request->Layout,
                                        sizeof(AssignedType));
        if (!Kernel) {
            return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
        }
        Result = Link64PlanLaunch(Request, Kernel, Request->NumberOfKeys, 1,
                                  Blocks, Threads);
        if (FAILED(Result)) {
            return Result;
        }
        LINK64_CUDA_CALL(cudaLaunchKernel(Kernel, dim3(Blocks), dim3(Threads),
                                          Args, 0, Stream));
    }

    if (Request->Flags.Verify) {
        PVOID Args[] = {
            &Shape,
            &Request->NumberOfKeys,
            &Request->Keys,
            &Assigned,
            &Request->AssignedMask,
            &Request->Status,
            &GraphSeeds
        };

        Kernel = Link64ExtraVerifyKernel(Request->HashFunctionId,
                                         Request->Layout,
                                         sizeof(AssignedType));
        if (!Kernel) {
            return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
        }
        Result = Link64PlanLaunch(Request, Kernel, Request->NumberOfKeys, 1,
                                  Blocks, Threads);
        if (FAILED(Result)) {
            return Result;
        }
        LINK64_CUDA_CALL(cudaLaunchKernel(Kernel, dim3(Blocks), dim3(Threads),
                                          Args, 0, Stream));
    }
    return S_OK;
}

EXTERN_C
HOST
HRESULT
PhCuLink64SubmitResolve(
    _In_ PPH_CU_LINK64_REQUEST Request
    )
{
    HRESULT Result;

    Result = Link64ValidateRequest(Request, true);
    if (FAILED(Result)) {
        return Result;
    }
    if (Request->AssignedBytes == sizeof(USHORT)) {
        return Link64SubmitResolveTyped<USHORT>(Request);
    }
    return Link64SubmitResolveTyped<ULONG>(Request);
}

EXTERN_C
HOST
HRESULT
PhCuLink64Submit(
    _In_ PPH_CU_LINK64_REQUEST Request
    )
{
    HRESULT Result;

    Result = PhCuLink64SubmitBuild(Request);
    if (FAILED(Result)) {
        return Result;
    }
    return PhCuLink64SubmitResolve(Request);
}

HOST
static
HRESULT
Link64CollectStatus(
    _In_ PPH_CU_LINK64_STATUS DeviceStatus,
    _In_ cudaStream_t Stream,
    _Out_ PPH_CU_LINK64_STATUS Status
    )
{
    memset(Status, 0, sizeof(*Status));

    //
    // A pageable destination completes before the call returns, so the
    // caller's block is never the target of a transfer still in flight.
    //

    LINK64_CUDA_CALL(cudaMemcpyAsync(Status, DeviceStatus, sizeof(*Status),
                                     cudaMemcpyDefault, Stream));
    LINK64_CUDA_CALL(cudaStreamSynchronize(Stream));
    return S_OK;
}

EXTERN_C
HOST
HRESULT
PhCuLink64Collect(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Out_ PPH_CU_LINK64_STATUS Status
    )
{
    HRESULT Result;

    if (!Request || !Status || Request->SizeOfStruct != sizeof(*Request) ||
        !Request->Status || !IsValidPhCuLink64Flags(&Request->Flags)) {
        return E_INVALIDARG;
    }

    Result = Link64CollectStatus(Request->Status,
                                 (cudaStream_t)Request->Stream, Status);
    if (FAILED(Result)) {
        return Result;
    }

    switch (Status->Abort) {
        case PH_CU_LINK64_ABORT_NONE:
            break;
        case PH_CU_LINK64_ABORT_SELF_LOOP:
            return PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
        default:
            return PH_E_GRAPH_CYCLIC_FAILURE;
    }
    if (Status->VerifyFailures) {
        return PH_E_TABLE_VERIFICATION_FAILED;
    }
    return S_OK;
}

EXTERN_C
HOST
HRESULT
PhCuLink64Solve(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Out_ PPH_CU_LINK64_STATUS Status
    )
{
    HRESULT Result;

    if (!Request || !Status || Request->SizeOfStruct != sizeof(*Request)) {
        return E_INVALIDARG;
    }

    //
    // A tiny table the host can address directly is solved in place.  The
    // device would spend longer launching than the host spends solving.
    //
    // The device route runs after whatever the caller has queued on the
    // request's stream, such as the copy that fills the keys.  Wait for
    // that work here, so the host reads and writes the caller's buffers
    // at the same point in the stream's order.
    //

    if (Request->Flags.HostAddressable &&
        Request->NumberOfKeys <= PH_CU_LINK64_HOST_SOLVE_MAXIMUM_KEYS) {
        Result = Link64ValidateRequest(Request, false);
        if (FAILED(Result)) {
            return Result;
        }
        memset(Status, 0, sizeof(*Status));
        LINK64_CUDA_CALL(cudaStreamSynchronize(
            (cudaStream_t)Request->Stream));
        Result = PhCuLink64SolveHost(Request);
        if (Result == PH_E_GRAPH_CYCLIC_FAILURE) {
            Status->Abort = PH_CU_LINK64_ABORT_CYCLE;
        } else if (Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE) {
            Status->Abort = PH_CU_LINK64_ABORT_SELF_LOOP;
        } else if (Result == PH_E_TABLE_VERIFICATION_FAILED) {
            Status->VerifyFailures = 1;
        }
        return Result;
    }

    Result = PhCuLink64Submit(Request);
    if (FAILED(Result)) {
        return Result;
    }
    return PhCuLink64Collect(Request, Status);
}

//
// Screen.
//

EXTERN_C
HOST
ULONG
PhCuLink64ScreenMaximumVertices(
    VOID
    )
{
    int Device = 0;
    LINK64_DEVICE Attributes = {};

    if (FAILED(Link64GetDevice(Device, Attributes)) ||
        Attributes.MaximumSharedBytes <= (int)LINK64_SCREEN_RESERVED_BYTES) {
        return 0;
    }
    return ((ULONG)Attributes.MaximumSharedBytes -
            LINK64_SCREEN_RESERVED_BYTES) / sizeof(uint32_t);
}

EXTERN_C
HOST
HRESULT
PhCuLink64SubmitScreen(
    _In_ PPH_CU_LINK64_SCREEN Screen
    )
{
    cudaStream_t Stream;
    LINK64_SHAPE Shape;
    PVOID Kernel;
    ULONG Threads;
    ULONG SharedBytes;
    ULONG MaximumVertices;
    HRESULT Result;

    if (!Screen || Screen->SizeOfStruct != sizeof(*Screen) ||
        !Link64ScreenFlagsValid(Screen) ||
        !Screen->Keys || !Screen->SeedTable || !Screen->Verdicts ||
        !Screen->Status || !Screen->NumberOfKeys ||
        !Screen->NumberOfVertices || !Screen->NumberOfCandidates) {
        return E_INVALIDARG;
    }
    if (!IsGoodPerfectHashHashFunctionId(Screen->HashFunctionId)) {
        return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
    }
    MaximumVertices = PhCuLink64ScreenMaximumVertices();
    if (Screen->NumberOfVertices > MaximumVertices) {
        return PH_E_NOT_IMPLEMENTED;
    }
    Result = Link64ValidateLayout(Screen->Layout, Screen->NumberOfVertices,
                                  Screen->Bank1Vertices,
                                  Screen->Bank2Vertices);
    if (FAILED(Result)) {
        return Result;
    }

    Stream = (cudaStream_t)Screen->Stream;
    Shape = { Screen->Bank1Vertices, { Screen->VertexMask } };
    Threads = Screen->ThreadsPerBlock ? Screen->ThreadsPerBlock :
                                        LINK64_SCREEN_THREADS;
    SharedBytes = Screen->NumberOfVertices * sizeof(uint32_t);

    Kernel = Link64ExtraScreenKernel(Screen->HashFunctionId, Screen->Layout);
    if (!Kernel) {
        return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
    }

    //
    // The opt-in limit belongs to the kernel on this device. Use one
    // limit so a smaller concurrent screen cannot lower it before a
    // larger launch. Each grid requests only its own storage below.
    //

    LINK64_CUDA_CALL(cudaFuncSetAttribute(
        Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)(MaximumVertices * sizeof(uint32_t))));

    LINK64_CUDA_CALL(cudaMemsetAsync(Screen->Status, 0,
                                     sizeof(*Screen->Status), Stream));
    {
        PVOID Args[] = {
            &Shape,
            &Screen->NumberOfKeys,
            &Screen->NumberOfVertices,
            &Screen->Keys,
            &Screen->SeedTable,
            &Screen->Verdicts,
            &Screen->Status
        };

        LINK64_CUDA_CALL(cudaLaunchKernel(Kernel,
                                          dim3(Screen->NumberOfCandidates),
                                          dim3(Threads), Args, SharedBytes,
                                          Stream));
    }
    return S_OK;
}

EXTERN_C
HOST
HRESULT
PhCuLink64CollectScreen(
    _In_ PPH_CU_LINK64_SCREEN Screen,
    _Out_ PPH_CU_LINK64_STATUS Status
    )
{
    HRESULT Result;

    if (!Screen || !Status || Screen->SizeOfStruct != sizeof(*Screen) ||
        !Screen->Status || !Link64ScreenFlagsValid(Screen)) {
        return E_INVALIDARG;
    }
    Result = Link64CollectStatus(Screen->Status,
                                 (cudaStream_t)Screen->Stream, Status);
    if (FAILED(Result)) {
        return Result;
    }

    //
    // The kernel keeps the complement of the lowest acyclic candidate so
    // that a cleared block means no candidate won.
    //

    Status->Winner = Status->Winner ? ~Status->Winner :
                                      PH_CU_LINK64_SCREEN_NO_WINNER;
    return Status->Winner == PH_CU_LINK64_SCREEN_NO_WINNER ?
        PH_E_GRAPH_CYCLIC_FAILURE : S_OK;
}

EXTERN_C
HOST
HRESULT
PhCuLink64Screen(
    _In_ PPH_CU_LINK64_SCREEN Screen,
    _Out_ PPH_CU_LINK64_STATUS Status
    )
{
    HRESULT Result;

    if (!Status) {
        return E_INVALIDARG;
    }
    Result = PhCuLink64SubmitScreen(Screen);
    if (FAILED(Result)) {
        return Result;
    }
    return PhCuLink64CollectScreen(Screen, Status);
}

//
// Host reference.
//

template<bool Signed>
HOST
static
uint32_t
Link64HostFind(
    _Inout_ PLINK64 Link,
    _In_ uint32_t Vertex,
    _Inout_ uint32_t &Sum,
    _Inout_ uint32_t &Negate
    )
{
    for (;;) {
        const LINK64 Word = Link[Vertex];
        const uint32_t Parent = Link64Parent<Signed>(Word);
        LINK64 Above;
        LINK64 Halved;
        uint32_t Grand;
        uint32_t Delta = 0;
        uint32_t Sign = 0;

        if (Parent == 0) {
            return Vertex;
        }
        Above = Link[Parent - 1u];
        Grand = Link64Parent<Signed>(Above);
        if (Grand == 0) {
            Link64Compose<Signed>(Word, Sum, Negate);
            return Parent - 1u;
        }
        Link64Compose<Signed>(Word, Delta, Sign);
        Link64Compose<Signed>(Above, Delta, Sign);
        Halved = Link64Pack(Grand | Sign, Delta);
        Link[Vertex] = Halved;
        Link64Compose<Signed>(Halved, Sum, Negate);
        Vertex = Grand - 1u;
    }
}

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout>
HOST
static
HRESULT
Link64SolveHostTyped(
    _In_ PPH_CU_LINK64_REQUEST Request
    )
{
    constexpr bool Signed = Layout == PhCuGraphLayout::ClassicPow2;
    const LINK64_SHAPE Shape = {
        Request->Bank1Vertices,
        { Request->VertexMask }
    };
    const ULONG NumberOfVertices = Request->NumberOfVertices;
    const ULONG Mask = Request->AssignedMask;
    PLINK64 Link = (PLINK64)Request->Link;
    GRAPH_SEEDS GraphSeeds;
    ULONG Index;

    Link64LoadSeeds(Request->Seeds, GraphSeeds);
    memset(Link, 0, (SIZE_T)NumberOfVertices * sizeof(LINK64));

    for (Index = 0; Index < Request->NumberOfKeys; Index++) {
        const auto Pair = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            &Shape, Request->Keys[Index], GraphSeeds);
        uint32_t SumFirst = 0;
        uint32_t SumSecond = 0;
        uint32_t NegateFirst = 0;
        uint32_t NegateSecond = 0;
        uint32_t First;
        uint32_t Second;
        uint32_t High;
        uint32_t Low;
        uint32_t Delta;
        uint32_t Sign = 0;

        if (Pair.Vertex1 >= NumberOfVertices ||
            Pair.Vertex2 >= NumberOfVertices) {
            return E_INVALIDARG;
        }
        if constexpr (Signed) {
            if (Pair.Vertex1 == Pair.Vertex2) {
                return PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
            }
        }

        First = Link64HostFind<Signed>(Link, Pair.Vertex1, SumFirst,
                                       NegateFirst);
        Second = Link64HostFind<Signed>(Link, Pair.Vertex2, SumSecond,
                                        NegateSecond);
        if (First == Second) {
            return PH_E_GRAPH_CYCLIC_FAILURE;
        }

        if constexpr (Signed) {
            const uint32_t Constant = Index - SumFirst - SumSecond;
            const bool SecondIsHigh = Second > First;
            const uint32_t NegateHigh = SecondIsHigh ? NegateSecond :
                                                       NegateFirst;

            High = SecondIsHigh ? Second : First;
            Low = SecondIsHigh ? First : Second;
            Delta = NegateHigh ? (0u - Constant) : Constant;
            Sign = (NegateFirst ^ NegateSecond) ^ LINK64_SIGN_BIT;
        } else {
            const uint32_t Constant = SumFirst - SumSecond - Index;

            if (Second > First) {
                High = Second;
                Low = First;
                Delta = Constant;
            } else {
                High = First;
                Low = Second;
                Delta = 0u - Constant;
            }
        }
        Link[High] = Link64Pack((Low + 1u) | Sign, Delta);
    }

    for (Index = 0; Index < NumberOfVertices; Index++) {
        uint32_t Sum = 0;
        uint32_t Negate = 0;
        uint32_t Value;

        (void)Link64HostFind<Signed>(Link, Index, Sum, Negate);
        if constexpr (Signed) {
            Value = Sum;
        } else {
            Value = Index < Request->Bank1Vertices ? Sum : 0u - Sum;
        }
        Value &= Mask;
        if (Request->AssignedBytes == sizeof(USHORT)) {
            ((PUSHORT)Request->Assigned)[Index] = (USHORT)Value;
        } else {
            ((PULONG)Request->Assigned)[Index] = Value;
        }
    }

    if (Request->Flags.Verify) {
        for (Index = 0; Index < Request->NumberOfKeys; Index++) {
            const auto Pair = GraphCuHashKey<LINK64_HASH_TYPES, HashId,
                                             Layout>(
                &Shape, Request->Keys[Index], GraphSeeds);
            uint32_t Sum;

            if (Request->AssignedBytes == sizeof(USHORT)) {
                Sum = (uint32_t)((PUSHORT)Request->Assigned)[Pair.Vertex1] +
                      (uint32_t)((PUSHORT)Request->Assigned)[Pair.Vertex2];
            } else {
                Sum = ((PULONG)Request->Assigned)[Pair.Vertex1] +
                      ((PULONG)Request->Assigned)[Pair.Vertex2];
            }
            if ((Sum & Mask) != Index) {
                return PH_E_TABLE_VERIFICATION_FAILED;
            }
        }
    }
    return S_OK;
}

typedef HRESULT (LINK64_SOLVE_HOST)(_In_ PPH_CU_LINK64_REQUEST Request);

EXTERN_C
HOST
HRESULT
PhCuLink64SolveHost(
    _In_ PPH_CU_LINK64_REQUEST Request
    )
{
    LINK64_SOLVE_HOST *Solve;
    HRESULT Result;

    Result = Link64ValidateRequest(Request, false);
    if (FAILED(Result)) {
        return Result;
    }

    Solve = (LINK64_SOLVE_HOST *)Link64Select(
        Request->HashFunctionId, Request->Layout,
        [](auto Id, auto Kind) {
            constexpr auto Hash = decltype(Id)::value;
            constexpr auto Layout = decltype(Kind)::value;

            return (PVOID)Link64SolveHostTyped<Hash, Layout>;
        });
    if (!Solve) {
        return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
    }
    return Solve(Request);
}

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout>
HOST
static
VOID
Link64HashKeyTyped(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG Key,
    _Out_ PULONG Vertex1,
    _Out_ PULONG Vertex2
    )
{
    const LINK64_SHAPE Shape = {
        Request->Bank1Vertices,
        { Request->VertexMask }
    };
    GRAPH_SEEDS GraphSeeds;
    LINK64_VERTEX_PAIR Pair;

    Link64LoadSeeds(Request->Seeds, GraphSeeds);
    Pair = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
        &Shape, Key, GraphSeeds);

    *Vertex1 = Pair.Vertex1;
    *Vertex2 = Pair.Vertex2;
}

typedef VOID (LINK64_HASH_KEY)(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG Key,
    _Out_ PULONG Vertex1,
    _Out_ PULONG Vertex2
    );

EXTERN_C
HOST
BOOLEAN
PhCuLink64HashKey(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ ULONG Key,
    _Out_ PULONG Vertex1,
    _Out_ PULONG Vertex2
    )
{
    LINK64_HASH_KEY *Hash;

    if (!Request || !Vertex1 || !Vertex2 ||
        Request->SizeOfStruct != sizeof(*Request) ||
        !IsValidPhCuLink64Flags(&Request->Flags)) {
        return FALSE;
    }
    Hash = (LINK64_HASH_KEY *)Link64Select(
        Request->HashFunctionId, Request->Layout,
        [](auto Id, auto Kind) {
            constexpr auto Hash = decltype(Id)::value;
            constexpr auto Layout = decltype(Kind)::value;

            return (PVOID)Link64HashKeyTyped<Hash, Layout>;
        });
    if (!Hash) {
        return FALSE;
    }
    Hash(Request, Key, Vertex1, Vertex2);
    return TRUE;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab filetype=cuda formatoptions=croql   :
