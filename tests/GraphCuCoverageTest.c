/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphCuCoverageTest.c

Abstract:

    Compare the CUDA coverage summary and deferred detail arrays with the
    scalar and AVX2 CPU implementations on identical inputs.

--*/

//
// Linking PerfectHashCuda propagates PH_CUDA, which selects the device
// headers.  This C client needs the same host types as GraphCu.c.
//

#undef PH_CUDA
#include "stdafx.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

extern PERFECT_HASH_CUDA_COVERAGE GraphCuAssignedCoverageV3;

#define MAX_HOT_KEYS 65536u
#define MAX_BYTES ((MAX_HOT_KEYS + 1) * CACHE_LINE_SIZE)

typedef struct _TEST_COUNTS {
    ULONG LargePages[MAX_BYTES / LARGE_PAGE_SIZE + 1];
    union {
        ULONG SubsetPages[MAX_BYTES / PAGE_SIZE + 1];
        USHORT Pages[MAX_BYTES / PAGE_SIZE + 1];
    };
    union {
        ULONG SubsetLines[MAX_BYTES / CACHE_LINE_SIZE];
        BYTE Lines[MAX_BYTES / CACHE_LINE_SIZE];
    };
    ULONG Sectors[MAX_BYTES / GPU_SECTOR_SIZE];
} TEST_COUNTS, *PTEST_COUNTS;

static GRAPH Cpu;
static GRAPH Gpu;
static GRAPH Staging;
static GRAPH_INFO Info;
static TEST_COUNTS Expected;
static TEST_COUNTS Actual;
static DECLSPEC_ALIGN(64) union {
    ULONG Wide[MAX_BYTES / sizeof(ULONG)];
    USHORT Narrow[MAX_BYTES / sizeof(USHORT)];
} Input;

#define CHECK(Expression)                                                   \
    do {                                                                    \
        if (!(Expression)) {                                                \
            fprintf(stderr, "%s:%d %s (vertices=%u, keys=%u, trial=%u)\n", \
                    __FILE__, __LINE__, #Expression,                        \
                    (unsigned)Gpu.NumberOfVertices,                          \
                    (unsigned)Gpu.NumberOfKeys, (unsigned)Gpu.Attempt);      \
            return 1;                                                       \
        }                                                                   \
    } while (0)

#define CUDA_CHECK(Call)                                                    \
    do {                                                                    \
        cudaError_t Error = (Call);                                         \
        if (Error != cudaSuccess) {                                         \
            fprintf(stderr, "%s failed: %s\n", #Call,                       \
                    cudaGetErrorString(Error));                              \
            return 1;                                                       \
        }                                                                   \
    } while (0)

static
BOOLEAN
HostSupportsAvx2(
    VOID
    )
{
#if defined(_MSC_VER) && defined(_M_X64)
    INT Registers[4];

    __cpuid(Registers, 0);
    if (Registers[0] < 7) {
        return FALSE;
    }
    __cpuid(Registers, 1);
    if ((Registers[2] & 0x18800000) != 0x18800000 ||
        (_xgetbv(0) & 6) != 6) {
        return FALSE;
    }
    __cpuidex(Registers, 7, 0);
    return (Registers[1] & (1 << 5)) != 0;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt");
#else
    return FALSE;
#endif
}

//
// The keys themselves are the outer vertices of a star.  Vertex zero
// receives more hits than fit in a normal line or page counter.
//

static
HRESULT
STDAPICALLTYPE
HashStar(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _In_ ULONG Count,
    _In_ PULONG Seeds,
    _Out_ PULONGLONG Hash
    )
{
    (void)Table;
    (void)Count;
    (void)Seeds;
    *Hash = (ULONGLONG)Key << 32;
    return S_OK;
}

static
HRESULT
STDAPICALLTYPE
MaskVertex(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Vertex,
    _Out_ PULONG Masked
    )
{
    (void)Table;
    *Masked = Vertex;
    return S_OK;
}

static
VOID
ResetCoverage(
    _Inout_ PGRAPH Graph,
    _Out_ PTEST_COUNTS Counts,
    _In_ BYTE Fill
    )
{
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED16_MEMORY_COVERAGE Coverage16;

    //
    // Initialize the same coverage member and pointers as GraphCuLoadInfo.
    //

    memset(Counts, Fill, sizeof(*Counts));
    if (IsUsingAssigned16(Graph)) {
        Coverage16 = &Graph->Assigned16MemoryCoverage;
        memset(Coverage16, 0, sizeof(*Coverage16));
        Coverage16->TotalNumberOfPages = Info.AssignedArrayNumberOfPages;
        Coverage16->TotalNumberOfLargePages =
            Info.AssignedArrayNumberOfLargePages;
        Coverage16->TotalNumberOfCacheLines =
            Info.AssignedArrayNumberOfCacheLines;
        Coverage16->TotalNumberOfGpuSectors =
            Info.AssignedArrayNumberOfGpuSectors;
        Coverage16->TotalNumberOfGpuCacheLines =
            Info.AssignedArrayNumberOfGpuCacheLines;
        Coverage16->NumberOfAssignedPerPage = Counts->Pages;
        Coverage16->NumberOfAssignedPerLargePage = Counts->LargePages;
        Coverage16->NumberOfAssignedPerCacheLine = Counts->Lines;
        return;
    }

    Coverage = &Graph->AssignedMemoryCoverage;
    memset(Coverage, 0, sizeof(*Coverage));
    Coverage->TotalNumberOfPages = Info.AssignedArrayNumberOfPages;
    Coverage->TotalNumberOfLargePages = Info.AssignedArrayNumberOfLargePages;
    Coverage->TotalNumberOfCacheLines = Info.AssignedArrayNumberOfCacheLines;
    Coverage->TotalNumberOfGpuSectors = Info.AssignedArrayNumberOfGpuSectors;
    Coverage->TotalNumberOfGpuCacheLines =
        Info.AssignedArrayNumberOfGpuCacheLines;
    Coverage->NumberOfAssignedPerLargePage = Counts->LargePages;
    if (WantsAssignedMemoryCoverageForKeysSubset(Graph)) {
        Coverage->NumberOfAssignedPerPage = (PUSHORT)Counts->SubsetPages;
        Coverage->NumberOfAssignedPerCacheLine = (PBYTE)Counts->SubsetLines;
        Coverage->SubsetHitsPerGpuSector = Counts->Sectors;
    } else {
        Coverage->NumberOfAssignedPerPage = Counts->Pages;
        Coverage->NumberOfAssignedPerCacheLine = Counts->Lines;
    }
}

static
INT
CompareSummary(
    VOID
    )
{
    ASSIGNED_MEMORY_COVERAGE Left;
    ASSIGNED_MEMORY_COVERAGE Right;
    ASSIGNED16_MEMORY_COVERAGE Left16;
    ASSIGNED16_MEMORY_COVERAGE Right16;

    //
    // Compare every fixed field, including all double representations and
    // unused histogram bins.  CopyCoverage clears only the host pointers.
    //

    if (IsUsingAssigned16(&Gpu)) {
        CopyCoverage16(&Left16, &Cpu.Assigned16MemoryCoverage);
        CopyCoverage16(&Right16, &Gpu.Assigned16MemoryCoverage);
        CHECK(!memcmp(&Left16, &Right16, sizeof(Left16)));
    } else {
        CopyCoverage(&Left, &Cpu.AssignedMemoryCoverage);
        CopyCoverage(&Right, &Gpu.AssignedMemoryCoverage);
        CHECK(!memcmp(&Left, &Right, sizeof(Left)));
    }
    return 0;
}

static
INT
CompareDetails(
    VOID
    )
{
    CHECK(!memcmp(Expected.LargePages, Actual.LargePages,
                  Info.NumberOfAssignedPerLargePageSizeInBytes));
    CHECK(!memcmp(Expected.SubsetPages, Actual.SubsetPages,
                  Info.NumberOfAssignedPerPageSizeInBytes));
    CHECK(!memcmp(Expected.SubsetLines, Actual.SubsetLines,
                  Info.NumberOfAssignedPerCacheLineSizeInBytes));
    CHECK(!memcmp(Expected.Sectors, Actual.Sectors,
                  Info.SubsetHitsPerGpuSectorSizeInBytes));
    return 0;
}

static
INT
RunCase(
    _In_ ULONG Vertices,
    _In_ BOOLEAN Narrow,
    _In_ BOOLEAN Mixed,
    _In_ ULONG HotKeys,
    _In_ ULONG KeyCount,
    _In_ cudaStream_t Stream
    )
{
    static PERFECT_HASH_TABLE_VTBL Vtbl;
    static PERFECT_HASH_TABLE Table;
    static PERFECT_HASH_CONTEXT Context;
    static PH_CU_SOLVE_CONTEXT SolveContext;
    static GRAPH Spare;
    static KEYS_SUBSET Subset;
    static ULONG Keys[MAX_HOT_KEYS + 1];
    static ULONG Hot[MAX_HOT_KEYS];
    static VERTEX_PAIR Pairs[MAX_HOT_KEYS + 1];
    static ULONG HostAssigned[MAX_BYTES / sizeof(ULONG)];
    const ULONG Neighbors[] = { 3, 9, 17, 33 };
    ULONG Bytes;
    ULONG EmittedBytes;
    ULONG Trial;
    ULONG Index;
    ULONG Random = 17;
    ULONG Value;
    SIZE_T LocksSize;

    memset(&Info, 0, sizeof(Info));
    memset(&Cpu, 0, sizeof(Cpu));
    memset(&Gpu, 0, sizeof(Gpu));
    Vtbl.SeededHash = HashStar;
    Vtbl.MaskHash = MaskVertex;
    Table.Vtbl = &Vtbl;
    Table.State.UsingAssigned16 = Narrow || Mixed;
    Context.Table = &Table;
    Context.KeysSubset = HotKeys ? &Subset : NULL;
    SolveContext.Stream = (CU_STREAM)Stream;
    Gpu.CuSolveContext = &SolveContext;
    Gpu.Flags.IsCuGraph = TRUE;
    Gpu.Flags.UsingAssigned16 = Cpu.Flags.UsingAssigned16 = Narrow;
    Gpu.Flags.WantsAssignedMemoryCoverage = !HotKeys;
    Gpu.Flags.WantsAssignedMemoryCoverageForKeysSubset =
        Cpu.Flags.WantsAssignedMemoryCoverageForKeysSubset = (HotKeys != 0);
    Gpu.Info = Cpu.Info = &Info;
    Gpu.Context = Cpu.Context = &Context;
    Gpu.CuDeviceGraphStaging = &Staging;
    Gpu.Assigned = HostAssigned;
    if (Narrow) {
        Cpu.Assigned16 = Input.Narrow;
    } else {
        Cpu.Assigned = Input.Wide;
    }

    if (HotKeys) {
        //
        // Span the full key range. Neither a prefix nor the raw key
        // values can serve as the device vertex-pair indices.
        //

        Gpu.NumberOfKeys = KeyCount;
        Gpu.HostKeys = Keys;
        Subset.NumberOfValues = HotKeys;
        Subset.Values = Hot;
        for (Index = 0; Index < KeyCount; Index++) {
            if (HotKeys == KeyCount) {
                Keys[Index] = Index * 2 + 1;
            } else {
                Keys[Index] = Index < ARRAYSIZE(Neighbors) ?
                              Neighbors[Index] : Index * 16 + 1;
            }
            Pairs[Index].Vertex1 = 0;
            Pairs[Index].Vertex2 = Keys[Index];
        }
        for (Index = 0; Index < HotKeys; Index++) {
            Hot[Index] = Keys[Index < HotKeys / 2 ?
                              Index : KeyCount - HotKeys + Index];
        }
        Vertices = Keys[KeyCount - 1] + 1;
        Info.VertexPairsSizeInBytes = Gpu.NumberOfKeys * sizeof(*Pairs);
        CUDA_CHECK(cudaMalloc(&Gpu.CuDeviceVertexPairs,
                              Info.VertexPairsSizeInBytes));
        CUDA_CHECK(cudaMemcpyAsync(Gpu.CuDeviceVertexPairs, Pairs,
                                   Info.VertexPairsSizeInBytes,
                                   cudaMemcpyHostToDevice, Stream));
    }

    Cpu.NumberOfVertices = Gpu.NumberOfVertices = Vertices;
    Bytes = Vertices * (Narrow ? sizeof(USHORT) : sizeof(ULONG));
    EmittedBytes = Mixed ? Bytes / 2 : Bytes;
    CHECK(Bytes <= MAX_BYTES);
    Info.AssignedSizeInBytes = Bytes;
    Info.AssignedArrayNumberOfPages = 1 + (Bytes - 1) / PAGE_SIZE;
    Info.AssignedArrayNumberOfLargePages = 1 + (Bytes - 1) / LARGE_PAGE_SIZE;
    Info.AssignedArrayNumberOfCacheLines = 1 + (Bytes - 1) / CACHE_LINE_SIZE;
    Info.AssignedArrayNumberOfGpuSectors =
        1 + (EmittedBytes - 1) / GPU_SECTOR_SIZE;
    Info.AssignedArrayNumberOfGpuCacheLines =
        1 + (EmittedBytes - 1) / GPU_CACHE_LINE_SIZE;
    Info.NumberOfAssignedPerPageSizeInBytes =
        Info.AssignedArrayNumberOfPages *
        (HotKeys ? sizeof(ULONG) : sizeof(USHORT));
    Info.NumberOfAssignedPerLargePageSizeInBytes =
        Info.AssignedArrayNumberOfLargePages * sizeof(ULONG);
    Info.NumberOfAssignedPerCacheLineSizeInBytes =
        Info.AssignedArrayNumberOfCacheLines *
        (HotKeys ? sizeof(ULONG) : sizeof(BYTE));
    Info.SubsetHitsPerGpuSectorSizeInBytes = HotKeys ?
        Info.AssignedArrayNumberOfGpuSectors * sizeof(ULONG) : 0;
    Info.CuVertexLocksSizeInBytes = (ULONGLONG)Vertices * 8;

    if (HotKeys) {
        //
        // A value missing from the table must select the host hash path,
        // never a neighboring edge.  Also reject an oversized map before
        // accessing its values or writing beyond the reserved space.
        //

        ResetCoverage(&Gpu, &Actual, 0xcc);
        Subset.NumberOfValues = KeyCount + 1;
        CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoveragePrepare) == S_FALSE);
        Subset.NumberOfValues = HotKeys;
        Hot[0] = 0;
        CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoveragePrepare) == S_FALSE);
        Hot[0] = Keys[0];
        if (HotKeys == KeyCount) {
            //
            // V == 2N and K == N.  The map fits exactly after V + N.
            // Reject a shorter allocation or overlapping detail arrays.
            //

            HostAssigned[0] = 0xffffffffu;
            Gpu.NumberOfVertices++;
            CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoveragePrepare) ==
                  S_FALSE);
            CHECK(HostAssigned[0] == 0xffffffffu);
            Gpu.NumberOfVertices--;
            Info.SubsetHitsPerGpuSectorSizeInBytes += Vertices * 8;
            CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoveragePrepare) ==
                  S_FALSE);
            Info.SubsetHitsPerGpuSectorSizeInBytes -= Vertices * 8;
            Info.AssignedSizeInBytes = (HotKeys - 1) * sizeof(ULONG);
            CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoveragePrepare) ==
                  S_FALSE);
            CHECK(HostAssigned[0] == 0xffffffffu);
            Info.AssignedSizeInBytes = Bytes;
        }
        CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoveragePrepare) == S_OK);
    }

    LocksSize = CU_COVERAGE_SCRATCH_BYTES(&Info);
    CUDA_CHECK(cudaMalloc((PVOID *)&Gpu.CuVertexLocks, LocksSize));
    CUDA_CHECK(cudaMemsetAsync(Gpu.CuVertexLocks, 0xa5, LocksSize, Stream));
    //
    // Poison padding after the 70-vertex odd-sector case.  Allocate every
    // other input at its exact size so memcheck also catches tail reads.
    //

    if (Vertices == 70) {
        CUDA_CHECK(cudaMalloc(&Gpu.CuDeviceAssigned,
                              Bytes + GPU_CACHE_LINE_SIZE));
        CUDA_CHECK(cudaMemsetAsync((PBYTE)Gpu.CuDeviceAssigned + Bytes,
                                   0xff, GPU_CACHE_LINE_SIZE, Stream));
    } else {
        CUDA_CHECK(cudaMalloc(&Gpu.CuDeviceAssigned, Bytes));
    }

    //
    // A host with only a descriptor has no endpoint staging tail.
    // Reject the old endpoint operation codes before touching it.
    //

    CHECK(GraphCuAssignedCoverageV3(&Gpu, (CU_COVERAGE_OPERATION)4) ==
          E_INVALIDARG);
    CHECK(GraphCuAssignedCoverageV3(&Gpu, (CU_COVERAGE_OPERATION)5) ==
          E_INVALIDARG);

    if (HotKeys) {
        CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoverageUpload) == S_OK);
        CUDA_CHECK(cudaMemsetAsync(Gpu.CuVertexLocks, 0xa5,
                                   (Vertices + KeyCount) * sizeof(ULONG),
                                   Stream));
        if (HotKeys == KeyCount) {
            SIZE_T Offset;

            Offset = (Vertices + KeyCount) * sizeof(ULONG);
            CUDA_CHECK(cudaMemcpyAsync(HostAssigned,
                                       (PBYTE)Gpu.CuVertexLocks + Offset,
                                       HotKeys * sizeof(ULONG),
                                       cudaMemcpyDeviceToHost,
                                       Stream));
            CUDA_CHECK(cudaStreamSynchronize(Stream));
            for (Index = 0; Index < HotKeys; Index++) {
                CHECK(HostAssigned[Index] == Index);
            }
        }
        if (HotKeys == 17) {
            //
            // Exercise the primary with only its own scratch.  All edge
            // indices must come from the paired spare's allocation.
            //

            Gpu.CuHostSpareGraph = &Spare;
            CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoverageUpload) ==
                  E_INVALIDARG);
            CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoverageCalculate) ==
                  E_UNEXPECTED);
            Spare.CuVertexLocks = Gpu.CuVertexLocks;
            CUDA_CHECK(cudaMalloc((PVOID *)&Gpu.CuVertexLocks,
                                  CU_COVERAGE_SCRATCH_BYTES(&Info)));
        }
    }

    //
    // Reuse dirty device scratch.  On the full-to-empty transition,
    // also retain the host summary and poison only the detail arrays.
    //

    for (Trial = 0; Trial < (HotKeys ? 2u : 4u); Trial++) {
        Gpu.Attempt = Cpu.Attempt = (1ULL << 33) + Trial + 1;
        Gpu.SolutionNumber = Cpu.SolutionNumber = (1ULL << 32) + Trial;
        ResetCoverage(&Cpu, &Expected, 0);
        if (HotKeys || Trial != 1) {
            ResetCoverage(&Gpu, &Actual, 0xcc);
        } else {
            memset(&Actual, 0xcc, sizeof(Actual));
        }
        memset(HostAssigned, 0xcc, Bytes);
        if (HotKeys) {
            GraphCalculateAssignedMemoryCoverageForKeysSubset(&Cpu);
        } else {
            for (Index = 0; Index < Vertices; Index++) {
                Random = Random * 1664525u + 1013904223u;
                Value = (Trial == 0 || (Trial == 2 && (Random >> 31)) ||
                         (Trial == 3 && Index == Vertices - 1)) ?
                        0x80008000u : 0;
                if (Narrow) {
                    Input.Narrow[Index] = (USHORT)Value;
                } else {
                    Input.Wide[Index] = Value;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(Gpu.CuDeviceAssigned, &Input, Bytes,
                                       cudaMemcpyHostToDevice, Stream));
            if (Narrow) {
                GraphCalculateAssigned16MemoryCoverage(&Cpu);
            } else {
                GraphCalculateAssignedMemoryCoverage(&Cpu);
            }
        }
        CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoverageCalculate) == S_OK);
        GraphCuFinalizeCoverage(&Gpu);
        CHECK(CompareSummary() == 0);
        CHECK(((PBYTE)HostAssigned)[0] == 0xcc);
        CHECK(Actual.Lines[0] == 0xcc);
        CHECK(Actual.Pages[0] == 0xcccc);
        CHECK(Actual.LargePages[0] == 0xcccccccc);
        CHECK(Actual.Sectors[0] == 0xcccccccc);
        CHECK(GraphCuAssignedCoverageV3(&Gpu, CuCoverageCopy) == S_OK);
        CHECK(CompareDetails() == 0);
        if (!Narrow && !HotKeys && HostSupportsAvx2()) {
            ResetCoverage(&Cpu, &Expected, 0);
            GraphCalculateAssignedMemoryCoverage_AVX2(&Cpu);
            CHECK(CompareSummary() == 0);
            CHECK(CompareDetails() == 0);
        }
    }

    CUDA_CHECK(cudaFree(Gpu.CuDeviceAssigned));
    CUDA_CHECK(cudaFree(Gpu.CuVertexLocks));
    if (Gpu.CuHostSpareGraph) {
        CUDA_CHECK(cudaFree(Spare.CuVertexLocks));
    }
    if (HotKeys) {
        CUDA_CHECK(cudaFree(Gpu.CuDeviceVertexPairs));
    }
    return 0;
}

INT
main(
    VOID
    )
{
    const ULONG Sizes[] = {
        1, 8, 16, 17, 31, 33, 70, 72, 1025, 65537, 1048585
    };
    ULONG Index;
    INT Devices = 0;
    cudaStream_t Stream;
    cudaError_t DeviceCountResult;

    //
    // A word count that wraps at 32 bits must not admit a short buffer.
    //

    CHECK(!CuCoverageMapOffset(0xffffff00u, 255, 2, 4096, 272));
    CHECK(!CuCoverageMapOffset(32, 48, 33, 4096, 272));
    CHECK(CuCoverageMapOffset(0x80000000u, 0x40000000u, 0x40000000u,
                              1ULL << 34, 272) == (3ULL << 32));

    DeviceCountResult = cudaGetDeviceCount(&Devices);
    if (DeviceCountResult == cudaErrorNoDevice ||
        DeviceCountResult == cudaErrorInsufficientDriver ||
        (DeviceCountResult == cudaSuccess && Devices == 0)) {
        return 77;
    }
    CUDA_CHECK(DeviceCountResult);
    CUDA_CHECK(cudaStreamCreateWithFlags(&Stream, cudaStreamNonBlocking));
    for (Index = 0; Index < ARRAYSIZE(Sizes); Index++) {
        CHECK(!RunCase(Sizes[Index], FALSE, FALSE, 0, 0, Stream));
        CHECK(!RunCase(Sizes[Index], TRUE, FALSE, 0, 0, Stream));
        CHECK(!RunCase(Sizes[Index], FALSE, TRUE, 0, 0, Stream));
    }
    CHECK(!RunCase(0, FALSE, FALSE, 1024, 1024, Stream));
    CHECK(!RunCase(0, FALSE, FALSE, 5, 6, Stream));
    CHECK(!RunCase(0, FALSE, FALSE, 5, MAX_HOT_KEYS + 1, Stream));
    //
    // The first line gets 19 visits.  It affects maxima but falls
    // beyond the last bin of the 32-bit CPU histogram.
    //

    CHECK(!RunCase(0, FALSE, FALSE, 17, 18, Stream));
    CHECK(!RunCase(0, FALSE, FALSE, MAX_HOT_KEYS, MAX_HOT_KEYS + 1, Stream));
    CUDA_CHECK(cudaStreamDestroy(Stream));
    CUDA_CHECK(cudaDeviceReset());
    return 0;
}
