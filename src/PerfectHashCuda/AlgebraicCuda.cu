/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    AlgebraicCuda.cu

Abstract:

    CUDA solvers and batched lookup kernels for the Rot31 and TwoEq64
    families.

    Rot31 needs three launches per seed and no per-wave iteration.  One
    thread per key inserts its edge into the lock-free affine union-find of
    AlgebraicRot31.h.  A link and a pin are single compare-and-swaps of the
    same root word, so the kernel needs no barrier between them.  One
    thread per vertex then resolves its value.  A seed fails when an edge
    closes a cycle with no net rotation and a nonzero residual, or
    contradicts a value that another cycle already fixed.

    Threads share the Rot31 words and the counter flags.  Every such access
    is an atomic operation on the whole object, relaxed and device-scope.

    TwoEq64 accumulates three power sums per bucket with atomic additions,
    then peels alternating banks as described in AlgebraicTwoEq64.h.  One
    thread per bucket of the active bank reads only its own bucket and
    issues atomic additions only to the other bank.  The host reads one
    counter after each half-wave.  Assignment replays the half-waves in
    reverse, with one thread per bucket solving its one or two equations.

    Both solvers compute the same table as the host solvers for a given
    key set and seed.

--*/

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <math.h>

#define PH_CU
#include <PerfectHash/PerfectHashCudaLocality.h>

#include <PerfectHash/PerfectHashAlgebraicCuda.h>

#define PH_ROT31_INLINE static __device__ __forceinline__
#include "../PerfectHashAlgebraic/AlgebraicRot31.h"

#define PH_TWOEQ64_INLINE static __device__ __forceinline__
#include "../PerfectHashAlgebraic/AlgebraicTwoEq64.h"

namespace {

const uint32_t ThreadsPerBlock = 256;

//
// Device counters.  One 64-bit count of peeled edges followed by flags.
//

typedef enum _COUNTER_FLAG {
    FlagAbort = 0,
    FlagPinned = 1,
    FlagInvariant = 2,
    FlagMismatches = 3,
    FlagCount = 4
} COUNTER_FLAG;

typedef struct _COUNTERS {
    unsigned long long PeeledEdges;
    uint32_t Flags[FlagCount];
} COUNTERS, *PCOUNTERS;

//
// Several threads may raise one flag while others poll it.
//

static __device__ __forceinline__
uint32_t
ReadFlag(
    _In_ uint32_t *Flag
    )
{
#if PH_ALGEBRAIC_DEVICE_ATOMIC_BUILTINS
    return __nv_atomic_load_n(Flag,
                              __NV_ATOMIC_RELAXED,
                              __NV_THREAD_SCOPE_DEVICE);
#else
    return atomicAdd(Flag, 0u);
#endif
}

static __device__ __forceinline__
void
RaiseFlag(
    _Inout_ uint32_t *Flag
    )
{
#if PH_ALGEBRAIC_DEVICE_ATOMIC_BUILTINS
    __nv_atomic_store_n(Flag,
                        1u,
                        __NV_ATOMIC_RELAXED,
                        __NV_THREAD_SCOPE_DEVICE);
#else
    (void)atomicExch(Flag, 1u);
#endif
}

static __device__ __forceinline__
uint64_t
ReadKey(
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t Index
    )
{
    if (KeySizeInBytes == 8) {
        return ((const uint64_t *)Keys)[Index];
    }

    return ((const uint32_t *)Keys)[Index];
}

//
// Add a per-thread count to a shared counter with one atomic per warp.
// Every thread of the block must call this.
//

static __device__ __forceinline__
void
AddToCounter(
    _Inout_ unsigned long long *Counter,
    _In_ uint32_t Value
    )
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t Total = __reduce_add_sync(0xffffffffu, Value);

    if ((threadIdx.x & 31) == 0 && Total != 0) {
        atomicAdd(Counter, (unsigned long long)Total);
    }
#else
    if (Value != 0) {
        atomicAdd(Counter, (unsigned long long)Value);
    }
#endif
}

//
// Rot31.
//

__global__
void
Rot31InitializeKernel(
    _Out_writes_(Vertices) uint64_t *Words,
    _In_ uint32_t Vertices
    )
{
    uint32_t Vertex = blockIdx.x * blockDim.x + threadIdx.x;

    if (Vertex < Vertices) {
        Words[Vertex] = PhRot31PackWord(Vertex, 0, 0);
    }
}

__global__
void
Rot31InsertKernel(
    _Inout_ uint64_t *Words,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t NumberOfKeys,
    _In_ uint64_t Seed,
    _In_ uint32_t Vertices1,
    _In_ uint32_t Vertices2,
    _Inout_ PCOUNTERS Counters
    )
{
    PH_ALGEBRAIC_EDGE Edge;
    PH_ROT31_EDGE_RESULT Result;
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index >= NumberOfKeys) {
        return;
    }

    //
    // Another thread already proved this seed unsolvable.
    //

    if (ReadFlag(&Counters->Flags[FlagAbort]) != 0) {
        return;
    }

    Edge = PhAlgebraicHashKey(ReadKey(Keys, KeySizeInBytes, Index),
                              Seed,
                              Vertices1,
                              Vertices2);

    Result = PhRot31AddEdge(Words,
                            Edge.Vertex1,
                            Edge.Vertex2,
                            PhRot31ShiftFromThird(Edge.Third),
                            Index);

    if (Result == PhRot31EdgeInconsistent) {
        RaiseFlag(&Counters->Flags[FlagAbort]);
    } else if (Result == PhRot31EdgePinned) {
        atomicAdd(&Counters->Flags[FlagPinned], 1u);
    }
}

__global__
void
Rot31ResolveKernel(
    _Inout_ uint64_t *Words,
    _Out_writes_(Vertices) uint32_t *Table,
    _In_ uint32_t Vertices
    )
{
    uint32_t Vertex = blockIdx.x * blockDim.x + threadIdx.x;

    if (Vertex < Vertices) {
        Table[Vertex] = PhRot31Resolve(Words, Vertex);
    }
}

__global__
void
Rot31VerifyKernel(
    _In_ PH_ROT31_VIEW View,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t NumberOfKeys,
    _Inout_ PCOUNTERS Counters
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < NumberOfKeys &&
        PhRot31Index(View, ReadKey(Keys, KeySizeInBytes, Index)) != Index) {
        atomicAdd(&Counters->Flags[FlagMismatches], 1u);
    }
}

//
// TwoEq64.
//

__global__
void
TwoEq64AccumulateKernel(
    _Inout_ PPH_TWOEQ64_STATE States,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t NumberOfKeys,
    _In_ uint64_t Seed,
    _In_ uint32_t Buckets1,
    _In_ uint32_t Buckets2
    )
{
    PH_ALGEBRAIC_EDGE Edge;
    unsigned long long CountSum;
    unsigned long long SumSquares;
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index >= NumberOfKeys) {
        return;
    }

    Edge = PhAlgebraicHashKey(ReadKey(Keys, KeySizeInBytes, Index),
                              Seed,
                              Buckets1,
                              Buckets2);

    CountSum = PhTwoEq64CountSumDelta(Index);
    SumSquares = PhTwoEq64SumSquaresDelta(Index);

    atomicAdd((unsigned long long *)&States[Edge.Vertex1].CountSum,
              CountSum);
    atomicAdd((unsigned long long *)&States[Edge.Vertex1].SumSquares,
              SumSquares);
    atomicAdd((unsigned long long *)&States[Edge.Vertex2].CountSum,
              CountSum);
    atomicAdd((unsigned long long *)&States[Edge.Vertex2].SumSquares,
              SumSquares);
}

static __device__ __forceinline__
void
TwoEq64RemoveEdge(
    _Inout_ PPH_TWOEQ64_STATE States,
    _In_ uint32_t Bucket,
    _In_ uint32_t Ordinal
    )
{
    atomicAdd((unsigned long long *)&States[Bucket].CountSum,
              0ull - PhTwoEq64CountSumDelta(Ordinal));
    atomicAdd((unsigned long long *)&States[Bucket].SumSquares,
              0ull - PhTwoEq64SumSquaresDelta(Ordinal));
}

__global__
void
TwoEq64PeelKernel(
    _Inout_ PPH_TWOEQ64_STATE States,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t NumberOfKeys,
    _In_ uint64_t Seed,
    _In_ uint32_t Buckets1,
    _In_ uint32_t Buckets2,
    _In_ uint32_t SlopeShift,
    _In_ uint32_t SecondBank,
    _In_ uint32_t Wave,
    _Inout_ PCOUNTERS Counters
    )
/*++

Routine Description:

    Run one half-wave.  Each thread owns one bucket of the active bank and
    peels it if it has one edge, or two edges with distinct slopes.

Arguments:

    States - Supplies the bucket sums and receives the peel records.

    Keys, KeySizeInBytes, NumberOfKeys, Seed - Supply the edges.

    Buckets1, Buckets2 - Supply the bank sizes.

    SlopeShift - Supplies 32 minus the slope width.

    SecondBank - Supplies nonzero to peel the second bank.

    Wave - Supplies the half-wave number, starting at one.

    Counters - Receives the number of edges peeled and the invariant flag.

Return Value:

    None.

--*/
{
    PH_ALGEBRAIC_EDGE Edge1;
    PH_ALGEBRAIC_EDGE Edge2;
    PPH_TWOEQ64_STATE State;
    uint64_t CountSum;
    uint32_t Offset = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t Size = (SecondBank ? Buckets2 : Buckets1);
    uint32_t Bucket = (SecondBank ? Buckets1 : 0) + Offset;
    uint32_t Degree;
    uint32_t Ordinal1;
    uint32_t Ordinal2 = PH_TWOEQ64_NO_EDGE;
    uint32_t Peeled = 0;
    bool Peelable = false;

    if (Offset < Size) {
        State = &States[Bucket];
        CountSum = State->CountSum;
        Degree = (uint32_t)CountSum;

        if (Degree == 1) {
            Ordinal1 = (uint32_t)(CountSum >> 32);
            Peelable = (Ordinal1 < NumberOfKeys);
        } else if (Degree == 2) {
            PhTwoEq64DecodePair((uint32_t)(CountSum >> 32),
                                State->SumSquares,
                                &Ordinal1,
                                &Ordinal2);
            Peelable = (Ordinal1 < NumberOfKeys && Ordinal2 < NumberOfKeys);
        }

        if (Degree == 1 || Degree == 2) {

            //
            // An ordinal out of range or an edge that does not end at
            // this bucket means the sums are corrupt.
            //

            if (!Peelable) {
                RaiseFlag(&Counters->Flags[FlagInvariant]);
            } else {
                Edge1 = PhAlgebraicHashKey(
                    ReadKey(Keys, KeySizeInBytes, Ordinal1),
                    Seed,
                    Buckets1,
                    Buckets2
                );
                Edge2 = Edge1;
                if (Degree == 2) {
                    Edge2 = PhAlgebraicHashKey(
                        ReadKey(Keys, KeySizeInBytes, Ordinal2),
                        Seed,
                        Buckets1,
                        Buckets2
                    );
                    Peelable = ((Edge1.Third >> SlopeShift) !=
                                (Edge2.Third >> SlopeShift));
                }

                if ((SecondBank ? Edge1.Vertex2 : Edge1.Vertex1) != Bucket ||
                    (SecondBank ? Edge2.Vertex2 : Edge2.Vertex1) != Bucket) {
                    RaiseFlag(&Counters->Flags[FlagInvariant]);
                    Peelable = false;
                }
            }
        }

        if (Peelable) {
            TwoEq64RemoveEdge(States,
                              SecondBank ? Edge1.Vertex1 : Edge1.Vertex2,
                              Ordinal1);
            if (Degree == 2) {
                TwoEq64RemoveEdge(States,
                                  SecondBank ? Edge2.Vertex1 : Edge2.Vertex2,
                                  Ordinal2);
            }

            State->SumSquares = (uint64_t)Ordinal1 |
                                ((uint64_t)Ordinal2 << 32);
            State->CountSum = PH_TWOEQ64_PEELED | Wave;
            Peeled = Degree;
        }
    }

    AddToCounter(&Counters->PeeledEdges, Peeled);
}

__global__
void
TwoEq64AssignKernel(
    _In_ const PH_TWOEQ64_STATE *States,
    _Inout_ uint64_t *Table,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t Seed,
    _In_ uint32_t Buckets1,
    _In_ uint32_t Buckets2,
    _In_ uint32_t SlopeShift,
    _In_ uint32_t SecondBank,
    _In_ uint32_t Wave
    )
/*++

Routine Description:

    Assign every bucket peeled in one half-wave.  The buckets it reads lie
    in the other bank and were either peeled later, and so are final, or
    never peeled, and so are zero.

Arguments:

    States - Supplies the peel records.

    Table - Supplies the buckets assigned so far and receives this
        half-wave's buckets.

    Keys, KeySizeInBytes, Seed - Supply the edges.

    Buckets1, Buckets2 - Supply the bank sizes.

    SlopeShift - Supplies 32 minus the slope width.

    SecondBank - Supplies nonzero when the half-wave peeled the second
        bank.

    Wave - Supplies the half-wave number.

Return Value:

    None.

--*/
{
    PH_ALGEBRAIC_EDGE Edge1;
    PH_ALGEBRAIC_EDGE Edge2;
    PH_TWOEQ64_BUCKET Other;
    uint64_t Record;
    uint32_t Offset = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t Size = (SecondBank ? Buckets2 : Buckets1);
    uint32_t Bucket = (SecondBank ? Buckets1 : 0) + Offset;
    uint32_t Ordinal1;
    uint32_t Ordinal2;
    uint32_t Slope1;
    uint32_t Slope2;
    uint32_t Residual1;
    uint32_t Residual2;

    if (Offset >= Size ||
        (uint32_t)States[Bucket].CountSum != (PH_TWOEQ64_PEELED | Wave)) {
        return;
    }

    Record = States[Bucket].SumSquares;
    Ordinal1 = (uint32_t)Record;
    Ordinal2 = (uint32_t)(Record >> 32);

    Edge1 = PhAlgebraicHashKey(ReadKey(Keys, KeySizeInBytes, Ordinal1),
                               Seed,
                               Buckets1,
                               Buckets2);
    Slope1 = Edge1.Third >> SlopeShift;
    Other = PhTwoEq64UnpackBucket(
        Table[SecondBank ? Edge1.Vertex1 : Edge1.Vertex2]
    );
    Residual1 = PhTwoEq64Residual(Ordinal1, Slope1, Other);

    if (Ordinal2 == PH_TWOEQ64_NO_EDGE) {
        Table[Bucket] = PhTwoEq64PackBucket(PhTwoEq64SolveOne(Residual1));
        return;
    }

    Edge2 = PhAlgebraicHashKey(ReadKey(Keys, KeySizeInBytes, Ordinal2),
                               Seed,
                               Buckets1,
                               Buckets2);
    Slope2 = Edge2.Third >> SlopeShift;
    Other = PhTwoEq64UnpackBucket(
        Table[SecondBank ? Edge2.Vertex1 : Edge2.Vertex2]
    );
    Residual2 = PhTwoEq64Residual(Ordinal2, Slope2, Other);
    Table[Bucket] = PhTwoEq64PackBucket(
        PhTwoEq64SolveTwo(Residual1, Slope1, Residual2, Slope2)
    );
}

__global__
void
TwoEq64VerifyKernel(
    _In_ PH_TWOEQ64_VIEW View,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t NumberOfKeys,
    _Inout_ PCOUNTERS Counters
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < NumberOfKeys &&
        PhTwoEq64Index(View, ReadKey(Keys, KeySizeInBytes, Index)) != Index) {
        atomicAdd(&Counters->Flags[FlagMismatches], 1u);
    }
}

//
// Batched lookups.  One thread per key.
//

template<typename KEY>
__global__
void
Rot31LookupKernel(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Count) const KEY *Keys,
    _In_ uint32_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Count) {
        Indexes[Index] = PhRot31Index(View, Keys[Index]);
    }
}

template<typename KEY>
__global__
void
TwoEq64LookupKernel(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Count) const KEY *Keys,
    _In_ uint32_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Count) {
        Indexes[Index] = PhTwoEq64Index(View, Keys[Index]);
    }
}

//
// Batched lookups, four consecutive keys per thread.  Each thread reads
// its keys and writes its indexes with 16-byte accesses, and has all
// eight table reads in flight at once.  Keys and Indexes must be aligned
// to 16 bytes.
//

#define LOOKUP_GROUP 4

__device__ __forceinline__
void
LoadKeyGroup(
    _In_reads_(LOOKUP_GROUP) const uint32_t *Keys,
    _Out_writes_(LOOKUP_GROUP) uint64_t *Group
    )
{
    uint4 Packed = *(const uint4 *)Keys;

    Group[0] = Packed.x;
    Group[1] = Packed.y;
    Group[2] = Packed.z;
    Group[3] = Packed.w;
}

__device__ __forceinline__
void
LoadKeyGroup(
    _In_reads_(LOOKUP_GROUP) const uint64_t *Keys,
    _Out_writes_(LOOKUP_GROUP) uint64_t *Group
    )
{
    ulonglong2 Low = *(const ulonglong2 *)Keys;
    ulonglong2 High = *(const ulonglong2 *)(Keys + 2);

    Group[0] = Low.x;
    Group[1] = Low.y;
    Group[2] = High.x;
    Group[3] = High.y;
}

template<typename KEY>
__global__
void
Rot31LookupGroupKernel(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Groups * LOOKUP_GROUP) const KEY *Keys,
    _In_ uint32_t Groups,
    _Out_writes_(Groups * LOOKUP_GROUP) uint32_t *Indexes
    )
{
    PH_ALGEBRAIC_EDGE Edges[LOOKUP_GROUP];
    uint64_t Group[LOOKUP_GROUP];
    uint32_t Values1[LOOKUP_GROUP];
    uint32_t Values2[LOOKUP_GROUP];
    uint32_t Results[LOOKUP_GROUP];
    uint32_t Item;
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index >= Groups) {
        return;
    }

    LoadKeyGroup(Keys + (size_t)Index * LOOKUP_GROUP, Group);

    for (Item = 0; Item < LOOKUP_GROUP; Item++) {
        Edges[Item] = PhAlgebraicHashKey(Group[Item],
                                         View.Seed,
                                         View.Vertices1,
                                         View.Vertices2);
    }

    for (Item = 0; Item < LOOKUP_GROUP; Item++) {
        Values1[Item] = View.Table[Edges[Item].Vertex1];
        Values2[Item] = View.Table[Edges[Item].Vertex2];
    }

    for (Item = 0; Item < LOOKUP_GROUP; Item++) {
        Results[Item] = PhAlgebraicSubP(
            PhAlgebraicRot31(Values1[Item],
                             PhRot31ShiftFromThird(Edges[Item].Third)),
            Values2[Item]
        );
    }

    *(uint4 *)(Indexes + (size_t)Index * LOOKUP_GROUP) =
        make_uint4(Results[0], Results[1], Results[2], Results[3]);
}

template<typename KEY>
__global__
void
TwoEq64LookupGroupKernel(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Groups * LOOKUP_GROUP) const KEY *Keys,
    _In_ uint32_t Groups,
    _Out_writes_(Groups * LOOKUP_GROUP) uint32_t *Indexes
    )
{
    PH_ALGEBRAIC_EDGE Edges[LOOKUP_GROUP];
    uint64_t Group[LOOKUP_GROUP];
    uint64_t Words1[LOOKUP_GROUP];
    uint64_t Words2[LOOKUP_GROUP];
    uint32_t Results[LOOKUP_GROUP];
    uint32_t Item;
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index >= Groups) {
        return;
    }

    LoadKeyGroup(Keys + (size_t)Index * LOOKUP_GROUP, Group);

    for (Item = 0; Item < LOOKUP_GROUP; Item++) {
        Edges[Item] = PhAlgebraicHashKey(Group[Item],
                                         View.Seed,
                                         View.Buckets1,
                                         View.Buckets2);
    }

    for (Item = 0; Item < LOOKUP_GROUP; Item++) {
        Words1[Item] = View.Table[Edges[Item].Vertex1];
        Words2[Item] = View.Table[Edges[Item].Vertex2];
    }

    for (Item = 0; Item < LOOKUP_GROUP; Item++) {
        Results[Item] = PhTwoEq64Combine(
            Words1[Item],
            Words2[Item],
            Edges[Item].Third >> View.SlopeShift
        );
    }

    *(uint4 *)(Indexes + (size_t)Index * LOOKUP_GROUP) =
        make_uint4(Results[0], Results[1], Results[2], Results[3]);
}

//
// Host side.
//

typedef struct _WORKSPACE {
    PH_CU_LOCALITY_INFO Info;
    PH_CU_PARTITION_SET Partitions;
    PH_CU_LARGE_ALLOCATION PartitionAllocation;
    int Device;
    uint32_t Domain;
    PCOUNTERS Counters;
    PCOUNTERS HostCounters;
    size_t Capacity;
    void *Scratch;
    void *Staging;
    size_t StagingCapacity;
} WORKSPACE, *PWORKSPACE;

typedef struct _SOLVE {
    PPH_ALGEBRAIC_BUILD Build;
    PPH_ALGEBRAIC_CUDA_STAGES Stages;
    PWORKSPACE Workspace;
    cudaStream_t Stream;
    const void *Keys;
    void *Table;
    uint32_t NumberOfKeys;
    cudaError_t StageError;
    bool Coherent;
} SOLVE, *PSOLVE;

uint32_t
BlocksFor(
    _In_ uint64_t Count
    )
{
    return (uint32_t)((Count + ThreadsPerBlock - 1) / ThreadsPerBlock);
}

int32_t
StatusFromCuda(
    _In_ cudaError_t Error
    )
{
    if (Error == cudaSuccess) {
        return PhAlgebraicSuccess;
    }

    if (Error == cudaErrorMemoryAllocation) {
        return PhAlgebraicOutOfMemory;
    }

    return PhAlgebraicRuntimeError;
}

//
// Stop a solve at the first failed CUDA call.  A kernel launch reports
// through the calling thread's last error.  A failure is a runtime error
// and never a verdict on the seed.
//

#define CHECK_CUDA(Call)                         \
    do {                                         \
        cudaError_t CheckedError = (Call);       \
        if (CheckedError != cudaSuccess) {       \
            return StatusFromCuda(CheckedError); \
        }                                        \
    } while (0)

#define CHECK_LAUNCH() CHECK_CUDA(cudaGetLastError())

//
// When stage times are requested, wait for the stream and charge the
// elapsed time to one stage.  The solve keeps the first failed wait and
// checks it after the stage with CHECK_CUDA(Solve->StageError).
//

class STAGE_TIMER {
public:

    STAGE_TIMER(PSOLVE Solve, double PH_ALGEBRAIC_CUDA_STAGES::*Field) :
        Solve_(Solve), Field_(Field)
    {
        if (Solve_->Stages != NULL) {
            Start_ = std::chrono::steady_clock::now();
        }
    }

    ~STAGE_TIMER()
    {
        if (Solve_->Stages != NULL) {
            cudaError_t Error = cudaStreamSynchronize(Solve_->Stream);

            if (Solve_->StageError == cudaSuccess) {
                Solve_->StageError = Error;
            }

            Solve_->Stages->*Field_ +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - Start_
                ).count();
        }
    }

private:

    PSOLVE Solve_;
    double PH_ALGEBRAIC_CUDA_STAGES::*Field_;
    std::chrono::steady_clock::time_point Start_;
};

cudaError_t
ReadCounters(
    _In_ PSOLVE Solve
    )
{
    cudaError_t Error;

    Error = cudaMemcpyAsync(Solve->Workspace->HostCounters,
                            Solve->Workspace->Counters,
                            sizeof(COUNTERS),
                            cudaMemcpyDeviceToHost,
                            Solve->Stream);
    if (Error != cudaSuccess) {
        return Error;
    }

    return cudaStreamSynchronize(Solve->Stream);
}

int32_t
SolveRot31OnDevice(
    _In_ PSOLVE Solve,
    _In_ uint64_t Seed
    )
/*++

Routine Description:

    Try one seed.  Enqueue initialization, insertion and resolution, then
    read the counters once.

Arguments:

    Solve - Supplies the device buffers.

    Seed - Supplies the hash seed.

Return Value:

    PhAlgebraicSuccess, PhAlgebraicNoSolution or PhAlgebraicRuntimeError.

--*/
{
    PPH_ALGEBRAIC_BUILD Build = Solve->Build;
    PCOUNTERS Counters = Solve->Workspace->Counters;
    uint64_t *Words = (uint64_t *)Solve->Workspace->Scratch;
    uint32_t Vertices = Build->Size1 + Build->Size2;

    {
        STAGE_TIMER Timer(Solve, &PH_ALGEBRAIC_CUDA_STAGES::InitializeMs);

        CHECK_CUDA(cudaMemsetAsync(Counters,
                                   0,
                                   sizeof(COUNTERS),
                                   Solve->Stream));
        Rot31InitializeKernel<<<BlocksFor(Vertices),
                                ThreadsPerBlock,
                                0,
                                Solve->Stream>>>(Words, Vertices);
        CHECK_LAUNCH();
    }

    CHECK_CUDA(Solve->StageError);

    {
        STAGE_TIMER Timer(Solve, &PH_ALGEBRAIC_CUDA_STAGES::InsertMs);

        Rot31InsertKernel<<<BlocksFor(Solve->NumberOfKeys),
                            ThreadsPerBlock,
                            0,
                            Solve->Stream>>>(Words,
                                             Solve->Keys,
                                             Build->KeySizeInBytes,
                                             Solve->NumberOfKeys,
                                             Seed,
                                             Build->Size1,
                                             Build->Size2,
                                             Counters);
        CHECK_LAUNCH();
    }

    CHECK_CUDA(Solve->StageError);

    //
    // Resolution is safe to enqueue before the verdict is known.  A failed
    // seed leaves a valid forest and its table is discarded.
    //

    {
        STAGE_TIMER Timer(Solve, &PH_ALGEBRAIC_CUDA_STAGES::AssignMs);

        Rot31ResolveKernel<<<BlocksFor(Vertices),
                             ThreadsPerBlock,
                             0,
                             Solve->Stream>>>(Words,
                                              (uint32_t *)Solve->Table,
                                              Vertices);
        CHECK_LAUNCH();
    }

    CHECK_CUDA(Solve->StageError);
    CHECK_CUDA(ReadCounters(Solve));

    if (Solve->Workspace->HostCounters->Flags[FlagAbort] != 0) {
        return PhAlgebraicNoSolution;
    }

    Build->PinnedCycles = Solve->Workspace->HostCounters->Flags[FlagPinned];
    return PhAlgebraicSuccess;
}

int32_t
SolveTwoEq64OnDevice(
    _In_ PSOLVE Solve,
    _In_ uint64_t Seed
    )
/*++

Routine Description:

    Try one seed.  Accumulate the power sums, run half-waves until every
    edge is peeled or both banks stall, then replay them in reverse.

Arguments:

    Solve - Supplies the device buffers.

    Seed - Supplies the hash seed.

Return Value:

    PhAlgebraicSuccess, PhAlgebraicNoSolution, PhAlgebraicInvariantFailed
    or PhAlgebraicRuntimeError.

--*/
{
    PPH_ALGEBRAIC_BUILD Build = Solve->Build;
    PCOUNTERS Counters = Solve->Workspace->Counters;
    PCOUNTERS HostCounters = Solve->Workspace->HostCounters;
    PPH_TWOEQ64_STATE States = (PPH_TWOEQ64_STATE)Solve->Workspace->Scratch;
    uint64_t *Table = (uint64_t *)Solve->Table;
    uint64_t Buckets = (uint64_t)Build->Size1 + Build->Size2;
    uint64_t Previous = 0;
    uint32_t SlopeShift = 32 - Build->SlopeBits;
    uint32_t Wave;
    uint32_t Waves = 0;
    uint32_t Idle = 0;
    uint32_t SecondBank;
    bool InvariantFailed = false;

    {
        STAGE_TIMER Timer(Solve, &PH_ALGEBRAIC_CUDA_STAGES::InitializeMs);

        CHECK_CUDA(cudaMemsetAsync(Counters,
                                   0,
                                   sizeof(COUNTERS),
                                   Solve->Stream));
        CHECK_CUDA(cudaMemsetAsync(States,
                                   0,
                                   Buckets * sizeof(*States),
                                   Solve->Stream));
        if (Solve->Coherent) {
            CHECK_CUDA(cudaStreamSynchronize(Solve->Stream));
            memset(Table, 0, Buckets * sizeof(*Table));
        } else {
            CHECK_CUDA(cudaMemsetAsync(Table,
                                       0,
                                       Buckets * sizeof(*Table),
                                       Solve->Stream));
        }
    }

    CHECK_CUDA(Solve->StageError);

    {
        STAGE_TIMER Timer(Solve, &PH_ALGEBRAIC_CUDA_STAGES::InsertMs);

        TwoEq64AccumulateKernel<<<BlocksFor(Solve->NumberOfKeys),
                                  ThreadsPerBlock,
                                  0,
                                  Solve->Stream>>>(States,
                                                   Solve->Keys,
                                                   Build->KeySizeInBytes,
                                                   Solve->NumberOfKeys,
                                                   Seed,
                                                   Build->Size1,
                                                   Build->Size2);
        CHECK_LAUNCH();
    }

    CHECK_CUDA(Solve->StageError);

    {
        STAGE_TIMER Timer(Solve, &PH_ALGEBRAIC_CUDA_STAGES::PeelMs);

        for (Wave = 1; Wave < PH_TWOEQ64_PEELED; Wave++) {
            SecondBank = ((Wave & 1) == 0);

            TwoEq64PeelKernel<<<BlocksFor(SecondBank ?
                                          Build->Size2 : Build->Size1),
                                ThreadsPerBlock,
                                0,
                                Solve->Stream>>>(States,
                                                 Solve->Keys,
                                                 Build->KeySizeInBytes,
                                                 Solve->NumberOfKeys,
                                                 Seed,
                                                 Build->Size1,
                                                 Build->Size2,
                                                 SlopeShift,
                                                 SecondBank,
                                                 Wave,
                                                 Counters);
            CHECK_LAUNCH();
            CHECK_CUDA(ReadCounters(Solve));

            if (HostCounters->Flags[FlagInvariant] != 0) {
                InvariantFailed = true;
                break;
            }

            if (HostCounters->PeeledEdges == Solve->NumberOfKeys) {
                Waves = Wave;
                break;
            }

            //
            // Two idle half-waves in a row cover both banks.
            //

            if (HostCounters->PeeledEdges == Previous) {
                if (++Idle == 2) {
                    break;
                }
            } else {
                Idle = 0;
            }

            Previous = HostCounters->PeeledEdges;
        }
    }

    CHECK_CUDA(Solve->StageError);

    if (InvariantFailed) {
        return PhAlgebraicInvariantFailed;
    }

    if (Waves == 0) {
        return PhAlgebraicNoSolution;
    }

    {
        STAGE_TIMER Timer(Solve, &PH_ALGEBRAIC_CUDA_STAGES::AssignMs);

        for (Wave = Waves; Wave >= 1; Wave--) {
            SecondBank = ((Wave & 1) == 0);

            TwoEq64AssignKernel<<<BlocksFor(SecondBank ?
                                            Build->Size2 : Build->Size1),
                                  ThreadsPerBlock,
                                  0,
                                  Solve->Stream>>>(States,
                                                   Table,
                                                   Solve->Keys,
                                                   Build->KeySizeInBytes,
                                                   Seed,
                                                   Build->Size1,
                                                   Build->Size2,
                                                   SlopeShift,
                                                   SecondBank,
                                                   Wave);
            CHECK_LAUNCH();
        }
    }

    CHECK_CUDA(Solve->StageError);
    Build->Waves = Waves;
    return PhAlgebraicSuccess;
}

int32_t
VerifyOnDevice(
    _In_ PSOLVE Solve
    )
{
    PPH_ALGEBRAIC_BUILD Build = Solve->Build;
    PCOUNTERS Counters = Solve->Workspace->Counters;

    {
        STAGE_TIMER Timer(Solve, &PH_ALGEBRAIC_CUDA_STAGES::VerifyMs);

        CHECK_CUDA(cudaMemsetAsync(Counters,
                                   0,
                                   sizeof(COUNTERS),
                                   Solve->Stream));

        if (Build->Family == PhAlgebraicFamilyRot31) {
            Rot31VerifyKernel<<<BlocksFor(Solve->NumberOfKeys),
                                ThreadsPerBlock,
                                0,
                                Solve->Stream>>>(
                PhRot31MakeView(Build, Solve->Table),
                Solve->Keys,
                Build->KeySizeInBytes,
                Solve->NumberOfKeys,
                Counters
            );
        } else {
            TwoEq64VerifyKernel<<<BlocksFor(Solve->NumberOfKeys),
                                  ThreadsPerBlock,
                                  0,
                                  Solve->Stream>>>(
                PhTwoEq64MakeView(Build, Solve->Table),
                Solve->Keys,
                Build->KeySizeInBytes,
                Solve->NumberOfKeys,
                Counters
            );
        }

        CHECK_LAUNCH();
    }

    CHECK_CUDA(Solve->StageError);
    CHECK_CUDA(ReadCounters(Solve));

    return (Solve->Workspace->HostCounters->Flags[FlagMismatches] == 0 ?
            PhAlgebraicSuccess : PhAlgebraicInvariantFailed);
}

int32_t
CheckDistinctDeviceKeys(
    _In_ PSOLVE Solve
    )
/*++

Routine Description:

    After every seed failed, copy device keys back and look for a repeat.

Arguments:

    Solve - Supplies the device keys.

Return Value:

    PhAlgebraicNoSolution, PhAlgebraicDuplicateKeys, PhAlgebraicOutOfMemory
    or PhAlgebraicRuntimeError.

--*/
{
    PPH_ALGEBRAIC_BUILD Build = Solve->Build;
    size_t SizeInBytes = (size_t)Build->NumberOfKeys * Build->KeySizeInBytes;
    void *HostKeys;
    int32_t Status;

    HostKeys = malloc(SizeInBytes);
    if (HostKeys == NULL) {
        return PhAlgebraicOutOfMemory;
    }

    if (cudaMemcpyAsync(HostKeys,
                        Solve->Keys,
                        SizeInBytes,
                        cudaMemcpyDeviceToHost,
                        Solve->Stream) != cudaSuccess ||
        cudaStreamSynchronize(Solve->Stream) != cudaSuccess) {
        free(HostKeys);
        return PhAlgebraicRuntimeError;
    }

    Status = PhAlgebraicCheckDistinctKeys(HostKeys,
                                          Build->KeySizeInBytes,
                                          Build->NumberOfKeys);
    free(HostKeys);
    return (Status == PhAlgebraicSuccess ? PhAlgebraicNoSolution : Status);
}

//
// The solver owns one device range. Keeping the counters, scratch and
// any staged keys and table in it lets an explicit partition place every
// page beside the stream's multiprocessors.
//

bool
ReleaseStorage(
    _Inout_ PWORKSPACE Workspace
    )
{
    //
    // A partial release can leave a reservation without a mapping.
    // Never reuse the old capacity after a failed resize.
    //

    Workspace->Capacity = 0;
    if (Workspace->PartitionAllocation.Address != 0) {
        if (FAILED(PhCuLargeFree(&Workspace->PartitionAllocation))) {
            return false;
        }
    } else if (Workspace->Counters) {
        //
        // A reported error can follow a successful free. Do not submit
        // this address again if the allocator has already recycled it.
        //

        void *Counters = Workspace->Counters;

        Workspace->Counters = NULL;
        return cudaFree(Counters) == cudaSuccess;
    }
    Workspace->Counters = NULL;
    return true;
}

bool
ReleaseStaging(
    _Inout_ PWORKSPACE Workspace
    )
{
    if (Workspace->Staging != NULL) {
        if (cudaHostUnregister(Workspace->Staging) != cudaSuccess) {
            return false;
        }
        PhCuLocalityFreeHost(Workspace->Staging, Workspace->StagingCapacity);
        Workspace->Staging = NULL;
        Workspace->StagingCapacity = 0;
    }
    return true;
}

bool
ReleaseWorkspace(
    _Inout_ PWORKSPACE Workspace
    )
{
    bool Released = ReleaseStorage(Workspace);
    bool Unregistered = ReleaseStaging(Workspace);

    if (!Released) {
        (void)ReleaseStorage(Workspace);
    }
    if (!Unregistered) {
        (void)ReleaseStaging(Workspace);
    }
    if (Workspace->HostCounters != NULL) {
        cudaFreeHost(Workspace->HostCounters);
    }
    if (Workspace->Partitions.NumberOfPartitions != 0) {
        PhCuPartitionDestroy(&Workspace->Partitions);
    }
    memset(Workspace, 0, sizeof(*Workspace));
    return Released && Unregistered;
}

//
// A single range can serve both transfers. The upload precedes every
// kernel, and the download follows all of them on the same stream. Keep
// ordinary copies when there is no remote node or placement is unavailable.
//

bool
PrepareStaging(
    _Inout_ PWORKSPACE Workspace,
    _In_ size_t Bytes
    )
{
    PPH_CU_LOCALITY_INFO Info = &Workspace->Info;
    void *Address = NULL;

    if (Workspace->StagingCapacity >= Bytes || Info->HostNumaNode < 0 ||
        (!Info->IsCoherentHost &&
         Info->NumberOfAllowedCpus == Info->NumberOfBindableCpus)) {
        return true;
    }

    if (!ReleaseStaging(Workspace)) {
        return false;
    }
    if (PhCuLocalityAllocateHost(Info,
                                  Bytes,
                                  PH_CU_HOST_FLAG_BIND,
                                  &Address) == S_OK) {
        if (cudaHostRegister(Address, Bytes, 0) == cudaSuccess) {
            Workspace->Staging = Address;
            Workspace->StagingCapacity = Bytes;
            return true;
        }
        (void)cudaGetLastError();
    }
    PhCuLocalityFreeHost(Address, Bytes);
    return true;
}

int32_t
PrepareWorkspace(
    _Inout_ PSOLVE Solve,
    _In_ PPH_ALGEBRAIC_CUDA_BUILD Request,
    _In_ size_t KeysBytes,
    _Out_ bool *Copy
    )
{
    PWORKSPACE Workspace = Solve->Workspace;
    PPH_ALGEBRAIC_BUILD Build = Solve->Build;
    uint32_t Domain = Request->LocalityDomainPlusOne;
    uint64_t Elements = (uint64_t)Build->Size1 + Build->Size2;
    constexpr size_t ScratchAlignment = 128;
    constexpr size_t ScratchOffset =
        (sizeof(COUNTERS) + ScratchAlignment - 1) & ~(ScratchAlignment - 1);
    uint64_t ScratchBytes;
    uint64_t Bytes;
    uint8_t *Base;
    HRESULT Result;
    cudaError_t Error;
    int Device;
    const void *Pointers[] = {Build->Keys, Build->Table};
    uint32_t Index;

    CHECK_CUDA(cudaGetDevice(&Device));

    //
    // A device-only pointer cannot be used for a CPU staging copy or
    // duplicate check. Reject a mismatched address space before launch.
    //

    for (Index = 0; Index < 2; Index++) {
        const void *Pointer = Pointers[Index];
        cudaPointerAttributes Attributes;

        Error = cudaPointerGetAttributes(&Attributes, Pointer);
#if CUDART_VERSION < 11000
        if (!Request->DevicePointers && Error == cudaErrorInvalidValue) {
            (void)cudaGetLastError();
            continue;
        }
#endif
        if (Error != cudaSuccess) {
            return StatusFromCuda(Error);
        }
        if (Request->DevicePointers) {
            if (Attributes.devicePointer != Pointer ||
                (Attributes.type == cudaMemoryTypeDevice &&
                 Attributes.device != Device)) {
                return PhAlgebraicInvalidArgument;
            }
        } else if (Attributes.type == cudaMemoryTypeDevice) {
            return PhAlgebraicInvalidArgument;
        }
    }

    if (Workspace->HostCounters == NULL) {
        if (FAILED(PhCuLocalityQuery(Device, &Workspace->Info))) {
            Workspace->Info = {};
            Workspace->Info.HostNumaNode = -1;
        }
        if (Domain != 0) {
            if (FAILED(PhCuPartitionCreate(Device,
                                            0,
                                            0,
                                            &Workspace->Partitions)) ||
                !Workspace->Partitions.SplitByLocalityDomain ||
                Domain > Workspace->Partitions.NumberOfPartitions) {
                ReleaseWorkspace(Workspace);
                return PhAlgebraicRuntimeError;
            }
        }

        Error = cudaMallocHost((void **)&Workspace->HostCounters,
                               sizeof(COUNTERS));
        if (Error != cudaSuccess) {
            ReleaseWorkspace(Workspace);
            return StatusFromCuda(Error);
        }
        Workspace->Device = Device;
        Workspace->Domain = Domain;
    } else if (Workspace->Device != Device || Workspace->Domain != Domain) {
        return PhAlgebraicInvalidArgument;
    }

    //
    // A named domain requires device memory even for small inputs. Use
    // direct host access on coherent systems only for ordinary streams.
    //

    if (Domain != 0) {
        Solve->Stream = (cudaStream_t)
            Workspace->Partitions.Partitions[Domain - 1].Stream;
    }

    Solve->Coherent = !Request->DevicePointers && Domain == 0 &&
                      PhCuLocalityUseHost(&Workspace->Info,
                                          Build->NumberOfKeys);
    *Copy = !Request->DevicePointers && !Solve->Coherent;

    //
    // Start scratch on a fresh cache line. Otherwise a 16-byte TwoEq64
    // bucket can straddle two sectors after the 24-byte counter block.
    // Put the keys last since a 32-bit key array can end on a half word.
    //

    ScratchBytes = Elements * (Build->Family == PhAlgebraicFamilyRot31 ?
                              sizeof(uint64_t) : sizeof(PH_TWOEQ64_STATE));
    Bytes = ScratchOffset + ScratchBytes;
    if (*Copy) {
        Bytes += (uint64_t)Build->TableSizeInBytes + KeysBytes;
    }
    if (Bytes > SIZE_MAX) {
        return PhAlgebraicInvalidArgument;
    }

    if (Workspace->Capacity < Bytes) {
        if (!ReleaseStorage(Workspace)) {
            return PhAlgebraicRuntimeError;
        }
        if (Domain != 0) {
            Result = PhCuPartitionAllocate(
                &Workspace->Partitions,
                Domain - 1,
                Bytes,
                &Workspace->PartitionAllocation
            );
            if (FAILED(Result)) {
                return Result == PH_E_CUDA_OUT_OF_MEMORY ?
                       PhAlgebraicOutOfMemory : PhAlgebraicRuntimeError;
            }
            Workspace->Counters =
                (PCOUNTERS)Workspace->PartitionAllocation.Address;
        } else {
            CHECK_CUDA(cudaMalloc((void **)&Workspace->Counters,
                                  (size_t)Bytes));
        }
        Workspace->Capacity = (size_t)Bytes;
    }

    Base = (uint8_t *)Workspace->Counters + ScratchOffset;
    Workspace->Scratch = Base;
    if (*Copy) {
        if (!PrepareStaging(Workspace,
                            KeysBytes > Build->TableSizeInBytes ?
                            KeysBytes : Build->TableSizeInBytes)) {
            return PhAlgebraicRuntimeError;
        }
        Solve->Table = Base + ScratchBytes;
        Solve->Keys = Base + ScratchBytes + Build->TableSizeInBytes;
    } else {
        Solve->Table = Build->Table;
        Solve->Keys = Build->Keys;
    }
    return PhAlgebraicSuccess;
}

} // namespace

extern "C"
int32_t
PhCudaAlgebraicCreateWorkspace(
    _Out_ void **Workspace
    )
{
    PWORKSPACE Created;

    if (Workspace == NULL) {
        return PhAlgebraicInvalidArgument;
    }

    Created = (PWORKSPACE)calloc(1, sizeof(*Created));
    *Workspace = Created;
    return (Created == NULL ? PhAlgebraicOutOfMemory : PhAlgebraicSuccess);
}

extern "C"
void
PhCudaAlgebraicDestroyWorkspace(
    _In_opt_ void *Workspace
    )
{
    if (Workspace != NULL) {
        ReleaseWorkspace((PWORKSPACE)Workspace);
        free(Workspace);
    }
}

extern "C"
int32_t
PhCudaAlgebraicBuild(
    _Inout_ PPH_ALGEBRAIC_CUDA_BUILD Request
    )
/*++

Routine Description:

    Build a table on the current device, or report its size when the table
    pointer is NULL.

Arguments:

    Request - Supplies the request described in PerfectHashAlgebraicCuda.h
        and receives the result.

Return Value:

    A PH_ALGEBRAIC_STATUS value.

--*/
{
    PPH_ALGEBRAIC_BUILD Build;
    WORKSPACE Local;
    SOLVE Solve;
    PWORKSPACE Workspace;
    size_t Capacity;
    size_t KeysSizeInBytes;
    bool Copy = false;
    uint32_t Attempt;
    int32_t Status;
    cudaError_t Error;
    cudaError_t LastError;

    if (Request == NULL ||
        Request->Build.SizeOfStruct != sizeof(Request->Build) ||
        Request->DevicePointers > 1 ||
        Request->LocalityDomainPlusOne > PH_CU_MAX_PARTITIONS ||
        (Request->LocalityDomainPlusOne &&
         (Request->DevicePointers || Request->Stream))) {
        return PhAlgebraicInvalidArgument;
    }

    Build = &Request->Build;
    Capacity = Build->TableSizeInBytes;
    Status = PhAlgebraicGetGeometry(Build);
    if (Status != PhAlgebraicSuccess || Build->Table == NULL) {
        return Status;
    }

    if (Capacity < Build->TableSizeInBytes) {
        Build->TableSizeInBytes = Capacity;
        return PhAlgebraicInvalidArgument;
    }

    //
    // Discard any earlier error on this thread so that it is not charged
    // to this build.
    //

    cudaGetLastError();

    memset(&Local, 0, sizeof(Local));
    Workspace = (Request->Workspace != NULL ?
                 (PWORKSPACE)Request->Workspace : &Local);

    memset(&Solve, 0, sizeof(Solve));
    Solve.Build = Build;
    Solve.Stages = Request->Stages;
    if (Solve.Stages != NULL) {
        *Solve.Stages = {};
    }
    Solve.Workspace = Workspace;
    Solve.Stream = (cudaStream_t)Request->Stream;
    Solve.NumberOfKeys = (uint32_t)Build->NumberOfKeys;

    KeysSizeInBytes = (size_t)Build->NumberOfKeys * Build->KeySizeInBytes;
    Status = PrepareWorkspace(&Solve, Request, KeysSizeInBytes, &Copy);
    if (Status != PhAlgebraicSuccess) {
        goto End;
    }

    if (Copy) {
        STAGE_TIMER Timer(&Solve, &PH_ALGEBRAIC_CUDA_STAGES::TransferMs);
        const void *Source = Build->Keys;

        if (Workspace->Staging != NULL) {
            if (cudaStreamSynchronize(Solve.Stream) != cudaSuccess) {
                Status = PhAlgebraicRuntimeError;
                goto End;
            }
            memcpy(Workspace->Staging, Source, KeysSizeInBytes);
            Source = Workspace->Staging;
        }
        Error = cudaMemcpyAsync((void *)Solve.Keys,
                                Source,
                                KeysSizeInBytes,
                                cudaMemcpyHostToDevice,
                                Solve.Stream);
        if (Error != cudaSuccess) {
            Status = PhAlgebraicRuntimeError;
            goto End;
        }
    }

    if (Solve.StageError != cudaSuccess) {
        Status = StatusFromCuda(Solve.StageError);
        goto End;
    }

    Build->Attempts = 0;
    Build->FailedAttempts = 0;
    Build->Waves = 0;
    Build->PinnedCycles = 0;
    Status = PhAlgebraicNoSolution;

    for (Attempt = 0; Attempt < Build->MaxAttempts; Attempt++) {
        Build->Seed = PhAlgebraicSeedForAttempt(Build->BaseSeed, Attempt);
        Build->Attempts++;

        if (Build->Family == PhAlgebraicFamilyRot31) {
            Status = SolveRot31OnDevice(&Solve, Build->Seed);
        } else {
            Status = SolveTwoEq64OnDevice(&Solve, Build->Seed);
        }

        if (Status != PhAlgebraicNoSolution) {
            break;
        }

        Build->FailedAttempts++;
    }

    if (Status == PhAlgebraicNoSolution) {
        if (Request->DevicePointers) {
            Status = CheckDistinctDeviceKeys(&Solve);
        } else {
            Status = PhAlgebraicCheckDistinctKeys(Build->Keys,
                                                   Build->KeySizeInBytes,
                                                   Build->NumberOfKeys);
            if (Status == PhAlgebraicSuccess) {
                Status = PhAlgebraicNoSolution;
            }
        }
    }

    if (Status == PhAlgebraicSuccess &&
        (Build->Flags & PH_ALGEBRAIC_BUILD_FLAG_VERIFY)) {
        Status = VerifyOnDevice(&Solve);
    }

    if (Status == PhAlgebraicSuccess && Copy) {
        STAGE_TIMER Timer(&Solve, &PH_ALGEBRAIC_CUDA_STAGES::TransferMs);

        Error = cudaMemcpyAsync(Workspace->Staging ?
                                Workspace->Staging : Build->Table,
                                Solve.Table,
                                Build->TableSizeInBytes,
                                cudaMemcpyDeviceToHost,
                                Solve.Stream);
        if (Error != cudaSuccess) {
            Status = PhAlgebraicRuntimeError;
        }
    }

End:

    //
    // Leave nothing pending on the stream.  A CUDA failure that surfaces
    // here outranks success and any verdict on the seeds.
    //

    Error = cudaStreamSynchronize(Solve.Stream);
    if (Error == cudaSuccess) {
        Error = Solve.StageError;
    } else {
        //
        // An earlier asynchronous error can interrupt the wait. Drain
        // queued copies before workspace reuse and report the first error.
        //

        (void)cudaStreamSynchronize(Solve.Stream);
    }

    LastError = cudaGetLastError();
    if (Error == cudaSuccess) {
        Error = LastError;
    }

    if (Error != cudaSuccess &&
        (Status == PhAlgebraicSuccess ||
         Status == PhAlgebraicNoSolution ||
         Status == PhAlgebraicDuplicateKeys)) {
        Status = StatusFromCuda(Error);
    }

    if (Status == PhAlgebraicSuccess && Copy && Workspace->Staging) {
        memcpy(Build->Table, Workspace->Staging, Build->TableSizeInBytes);
    }

    if (Workspace == &Local && !ReleaseWorkspace(&Local)) {
        return PhAlgebraicRuntimeError;
    }

    return Status;
}

namespace {

//
// Split a batch into aligned groups of four and a remainder of single
// keys.  Unaligned batches use single keys throughout.
//

uint64_t
GroupedCount(
    _In_ const void *Keys,
    _In_ const uint32_t *Indexes,
    _In_ uint64_t Count
    )
{
    if ((((uintptr_t)Keys | (uintptr_t)Indexes) & 15) != 0) {
        return 0;
    }

    return Count - (Count % LOOKUP_GROUP);
}

template<typename KEY>
int32_t
LaunchRot31Lookup(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Count) const KEY *Keys,
    _In_ uint64_t Count,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_opt_ cudaStream_t Stream
    )
{
    uint64_t Grouped = GroupedCount(Keys, Indexes, Count);

    (void)cudaGetLastError();
    if (Grouped != 0) {
        Rot31LookupGroupKernel<KEY><<<BlocksFor(Grouped / LOOKUP_GROUP),
                                      ThreadsPerBlock,
                                      0,
                                      Stream>>>(
            View, Keys, (uint32_t)(Grouped / LOOKUP_GROUP), Indexes
        );
        CHECK_LAUNCH();
    }

    if (Grouped != Count) {
        Rot31LookupKernel<KEY><<<BlocksFor(Count - Grouped),
                                 ThreadsPerBlock,
                                 0,
                                 Stream>>>(
            View, Keys + Grouped, (uint32_t)(Count - Grouped),
            Indexes + Grouped
        );
        CHECK_LAUNCH();
    }
    return PhAlgebraicSuccess;
}

template<typename KEY>
int32_t
LaunchTwoEq64Lookup(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Count) const KEY *Keys,
    _In_ uint64_t Count,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_opt_ cudaStream_t Stream
    )
{
    uint64_t Grouped = GroupedCount(Keys, Indexes, Count);

    (void)cudaGetLastError();
    if (Grouped != 0) {
        TwoEq64LookupGroupKernel<KEY><<<BlocksFor(Grouped / LOOKUP_GROUP),
                                        ThreadsPerBlock,
                                        0,
                                        Stream>>>(
            View, Keys, (uint32_t)(Grouped / LOOKUP_GROUP), Indexes
        );
        CHECK_LAUNCH();
    }

    if (Grouped != Count) {
        TwoEq64LookupKernel<KEY><<<BlocksFor(Count - Grouped),
                                   ThreadsPerBlock,
                                   0,
                                   Stream>>>(
            View, Keys + Grouped, (uint32_t)(Count - Grouped),
            Indexes + Grouped
        );
        CHECK_LAUNCH();
    }
    return PhAlgebraicSuccess;
}

} // namespace

extern "C"
int32_t
PhCudaRot31Lookup(
    _In_ PH_ROT31_VIEW View,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t Count,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_opt_ void *Stream
    )
{
    if (View.Table == NULL || Keys == NULL || Indexes == NULL ||
        Count > 0xffffffffull ||
        (KeySizeInBytes != 4 && KeySizeInBytes != 8)) {
        return PhAlgebraicInvalidArgument;
    }

    if (Count == 0) {
        return PhAlgebraicSuccess;
    }

    if (View.Vertices1 == 0 || View.Vertices2 == 0 ||
        (uint64_t)View.Vertices1 + View.Vertices2 >
            PH_ALGEBRAIC_ROT31_MAX_VERTICES ||
        ((uintptr_t)Keys & (KeySizeInBytes - 1)) != 0 ||
        ((uintptr_t)Indexes & 3) != 0 ||
        ((uintptr_t)View.Table & (sizeof(*View.Table) - 1)) != 0) {
        return PhAlgebraicInvalidArgument;
    }

    if (KeySizeInBytes == 8) {
        return LaunchRot31Lookup(View, (const uint64_t *)Keys, Count,
                                 Indexes, (cudaStream_t)Stream);
    }
    return LaunchRot31Lookup(View, (const uint32_t *)Keys, Count,
                             Indexes, (cudaStream_t)Stream);
}

extern "C"
int32_t
PhCudaTwoEq64Lookup(
    _In_ PH_TWOEQ64_VIEW View,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t Count,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_opt_ void *Stream
    )
{
    if (View.Table == NULL || Keys == NULL || Indexes == NULL ||
        Count > 0xffffffffull ||
        (KeySizeInBytes != 4 && KeySizeInBytes != 8)) {
        return PhAlgebraicInvalidArgument;
    }

    if (Count == 0) {
        return PhAlgebraicSuccess;
    }

    if (View.Buckets1 == 0 || View.Buckets2 == 0 ||
        (uint64_t)View.Buckets1 + View.Buckets2 > UINT32_MAX ||
        View.SlopeShift < 32 - PH_ALGEBRAIC_TWOEQ64_MAX_SLOPE_BITS ||
        View.SlopeShift >= 32 ||
        ((uintptr_t)Keys & (KeySizeInBytes - 1)) != 0 ||
        ((uintptr_t)Indexes & 3) != 0 ||
        ((uintptr_t)View.Table & (sizeof(*View.Table) - 1)) != 0) {
        return PhAlgebraicInvalidArgument;
    }

    if (KeySizeInBytes == 8) {
        return LaunchTwoEq64Lookup(View, (const uint64_t *)Keys, Count,
                                   Indexes, (cudaStream_t)Stream);
    }
    return LaunchTwoEq64Lookup(View, (const uint32_t *)Keys, Count,
                               Indexes, (cudaStream_t)Stream);
}
