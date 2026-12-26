/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Coverage.cu

Abstract:

    CUDA graph coverage dispatch.  Each graph owns its scratch space and
    retains its counts until the graph is reused or selected as the winner.

--*/

#include <cub/block/block_radix_sort.cuh>
#include <cuda.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#define PH_CU

#include <PerfectHash/PerfectHash.h>

EXTERN_C_BEGIN
#include "../PerfectHash/CuDeviceAttributes.h"
#include "../PerfectHash/stdafx.h"
EXTERN_C_END

#include "Coverage.cuh"

//
// KeysSubset contains key values, whereas VertexPairs is indexed by edge.
// Resolve the mapping once per graph load.  An exact match is mandatory.
// An absent key or noncanonical input can still use the CPU subset routine,
// which hashes values directly and does not require host Assigned data.
//

static
HRESULT
PrepareCoverageIndices(
    _Inout_ PGRAPH Graph
    )
{
    const KEYS_SUBSET *Subset = Graph->Context->KeysSubset;
    const ULONG Count = Subset->NumberOfValues;
    const ULONG NumberOfKeys = Graph->NumberOfKeys;
    const ULONG *Keys = Graph->HostKeys;
    const bool Dense = Count >= NumberOfKeys / 128;
    ULONG *Host = Graph->Assigned;
    ULONG Edge = 0;
    ULONG Index;

    //
    // Host Assigned is idle until the first winner or tracing read.  During
    // LoadInfo it can stage one ULONG per subset key.  Merge dense sorted
    // inputs and use binary search for sparse subsets.
    //

    for (Index = 0; Index < Count; Index++) {
        const ULONG Key = Subset->Values[Index];

        if (Dense) {
            while (Edge < NumberOfKeys && Keys[Edge] < Key) {
                Edge++;
            }
        } else {
            ULONG Limit = NumberOfKeys;

            Edge = 0;
            while (Edge < Limit) {
                const ULONG Middle = Edge + (Limit - Edge) / 2;

                if (Keys[Middle] < Key) {
                    Edge = Middle + 1;
                } else {
                    Limit = Middle;
                }
            }
        }
        if (Edge == NumberOfKeys || Keys[Edge] != Key) {
            return S_FALSE;
        }
        Host[Index] = Edge;
    }

    return S_OK;
}

template<typename CoverageType>
static
void
StoreCoverage(
    _In_ const COVERAGE_SUMMARY &Summary,
    _Inout_ CoverageType *Coverage,
    _In_ bool Subset
    )
{
    ULONG Index;

    memcpy(Coverage->NumberOfAssignedPerCacheLineCounts,
           Summary.Lines,
           sizeof(Coverage->NumberOfAssignedPerCacheLineCounts));
    memcpy(Coverage->NumberOfAssignedPerGpuSectorCounts,
           Summary.Sectors,
           sizeof(Coverage->NumberOfAssignedPerGpuSectorCounts));

    Coverage->NumberOfUsedPages = Summary.UsedPages;
    Coverage->NumberOfUsedLargePages = Summary.UsedLargePages;
    Coverage->NumberOfUsedGpuCacheLines = Summary.UsedGpuLines;
    Coverage->MaxAssignedPerGpuCacheLineCount = Summary.MaxGpuLine;
    if (Subset) {
        Coverage->NumberOfUsedCacheLines = Summary.UsedLines;
        Coverage->NumberOfUsedGpuSectors = Summary.UsedSectors;
        Coverage->MaxAssignedPerCacheLineCount = Summary.MaxLine;
        Coverage->MaxAssignedPerGpuSectorCount = Summary.MaxSector;
        Coverage->NumberOfAssignedPerCacheLineCounts[0] =
            Coverage->TotalNumberOfCacheLines - Summary.UsedLines;
        Coverage->NumberOfAssignedPerGpuSectorCounts[0] =
            Coverage->TotalNumberOfGpuSectors - Summary.UsedSectors;

        Coverage->NumberOfKeysWithVerticesMappingToSamePage = Summary.SamePage;
        Coverage->NumberOfKeysWithVerticesMappingToSameLargePage =
            Summary.SameLargePage;
        Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine =
            Summary.SameLine;
        Coverage->NumberOfKeysWithVerticesMappingToSameGpuCacheLine =
            Summary.SameGpuLine;
        Coverage->NumberOfKeysWithVerticesMappingToSameGpuSector =
            Summary.SameSector;
        return;
    }

    Coverage->FirstCacheLineUsed =
        Summary.FirstInverted ? ~Summary.FirstInverted : 0;
    Coverage->LastCacheLineUsed = Summary.Last;
    Coverage->FirstPageUsed =
        Coverage->FirstCacheLineUsed / (PAGE_SIZE / CACHE_LINE_SIZE);
    Coverage->LastPageUsed = Summary.Last / (PAGE_SIZE / CACHE_LINE_SIZE);
    Coverage->FirstLargePageUsed =
        Coverage->FirstCacheLineUsed / (LARGE_PAGE_SIZE / CACHE_LINE_SIZE);
    Coverage->LastLargePageUsed =
        Summary.Last / (LARGE_PAGE_SIZE / CACHE_LINE_SIZE);
    Coverage->NumberOfEmptyPages =
        Coverage->TotalNumberOfPages - Summary.UsedPages;
    Coverage->NumberOfEmptyLargePages =
        Coverage->TotalNumberOfLargePages - Summary.UsedLargePages;
    Coverage->NumberOfEmptyCacheLines = Summary.Lines[0];
    Coverage->NumberOfUsedCacheLines =
        Coverage->TotalNumberOfCacheLines - Summary.Lines[0];
    Coverage->NumberOfEmptyGpuSectors = Summary.Sectors[0];
    Coverage->NumberOfUsedGpuSectors =
        Coverage->TotalNumberOfGpuSectors - Summary.Sectors[0];
    Coverage->NumberOfEmptyGpuCacheLines =
        Coverage->TotalNumberOfGpuCacheLines - Summary.UsedGpuLines;

    Coverage->TotalNumberOfAssigned = 0;
    Coverage->MaxAssignedPerCacheLineCount = 0;
    Coverage->MaxAssignedPerGpuSectorCount = 0;
    for (Index = 1; Index < ARRAYSIZE(Summary.Lines); Index++) {
        if (Summary.Lines[Index]) {
            Coverage->TotalNumberOfAssigned += Index * Summary.Lines[Index];
            Coverage->MaxAssignedPerCacheLineCount = Index;
        }
    }
    for (Index = 1; Index < ARRAYSIZE(Summary.Sectors); Index++) {
        if (Summary.Sectors[Index]) {
            Coverage->MaxAssignedPerGpuSectorCount = Index;
        }
    }
}

//
// The host checks this export before passing endpoint operations to V3.
//

EXTERN_C
#ifdef PH_WINDOWS
__declspec(dllexport)
#endif
BOOLEAN
GraphCuSupportsEndpointCoverage(
    VOID
    )
{
    return TRUE;
}

template<typename CoverageType>
static
void
StoreEndpointCoverage(
    _Inout_ CoverageType *Coverage,
    _In_ const CU_ENDPOINT_SUMMARY &Summary,
    _In_ uint32_t Lines,
    _In_ uint32_t Windows
    )
{
    Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine = Summary.SameLine;
    Coverage->NumberOfKeysWithVerticesMappingToSamePage = Summary.SamePage;
    Coverage->NumberOfKeysWithVerticesMappingToSameLargePage =
        Summary.SameLargePage;
    Coverage->NumberOfEndpointUsedCacheLines = Summary.UsedLines;
    Coverage->NumberOfEndpointEmptyCacheLines = Lines - Summary.UsedLines;
    Coverage->WindowedEndpointCacheLines =
        (double)Summary.WindowLines / Windows;
    Coverage->WindowedEndpointPages = (double)Summary.WindowPages / Windows;
    Coverage->EndpointReadConcentration = Summary.Concentration;
    Coverage->SimulatedDtlbMisses = Summary.Misses;
}

static
HRESULT
CalculateEndpoints(
    _Inout_ PGRAPH Graph,
    _In_ CU_COVERAGE_OPERATION Operation
    )
{
    const bool Complete = Operation == CuCoverageCompleteEndpoints;
    const bool Finish = Operation == CuCoverageFinishDtlb;
    const auto *Context = Graph->Context;
    const auto Type = Context->BestCoverageType;
    const bool Narrow = IsUsingAssigned16(Graph);
    const bool Emit16 = Narrow || Context->Table->State.UsingAssigned16;
    const uint32_t Shift = Emit16 ? ASSIGNED16_SHIFT : ASSIGNED_SHIFT;
    const uint32_t Count = Context->KeysSubset ?
                           Context->KeysSubset->NumberOfValues :
                           Graph->NumberOfKeys;
    const uint32_t Lines = (uint32_t)BYTES_TO_CACHE_LINES(
        (uint64_t)Graph->NumberOfVertices << Shift
    );
    const uint32_t PageShift = Graph->Info->EndpointPageShift;
    const uint32_t Size = min(Count, PH_ENDPOINT_WINDOW_MAX_KEYS);
    const uint32_t Step = max(1u, Size >> 1);
    const uint32_t Windows = 1 + (Count - Size + Step - 1) / Step;
    const uint32_t Entries = Context->BestCoverageDtlbEntries ?
        Context->BestCoverageDtlbEntries : DEFAULT_BEST_COVERAGE_DTLB_ENTRIES;
    const bool Dtlb = Type == BestCoverageTypeLowestSimulatedDtlbMissesId ||
                      Type == BestCoverageTypeHighestSimulatedDtlbMissesId;
    const bool Window = (
        Type == BestCoverageTypeLowestWindowedEndpointPagesId ||
        Type == BestCoverageTypeHighestWindowedEndpointPagesId ||
        Type == BestCoverageTypeLowestWindowedEndpointCacheLinesId ||
        Type == BestCoverageTypeHighestWindowedEndpointCacheLinesId
    );
    const bool Score = !Finish && (
        Complete || Type == BestCoverageTypeLowestHardwareLocalityScoreId ||
        Type == BestCoverageTypeHighestHardwareLocalityScoreId
    );
    const bool Histogram = !Finish && (Complete || (!Window && !Dtlb));
    const uint32_t Active = min(Lines, PH_ENDPOINT_L2_NUM_SETS);
    const size_t Header = sizeof(CU_ENDPOINT_SUMMARY);
    const size_t Transfer = Header + (Score ? Active * sizeof(uint32_t) : 0);
    const size_t Bytes = Transfer +
                         (Histogram ? (size_t)Lines * sizeof(uint32_t) : 0);
    const size_t Capacity = CU_COVERAGE_SCRATCH_BYTES(Graph->Info);
    const size_t Frontier = (size_t)Graph->NumberOfVertices * sizeof(uint32_t);
    const size_t Offset = Finish ? Capacity - Header :
                          (Bytes <= Frontier ? 0 : 2 * Frontier);
    cudaStream_t Stream = (cudaStream_t)Graph->CuSolveContext->Stream;
    ENDPOINT_STREAM Input;
    CU_ENDPOINT_SUMMARY *Device;
    uint32_t *Sets;
    uint32_t *Hits;
    PCU_ENDPOINT_STAGING Host;
    bool AlreadyScored;
    bool ExceedsCapacity;
    unsigned long long RankedMisses;

    static_assert(offsetof(CU_ENDPOINT_STAGING, Summary) +
                  sizeof(CU_ENDPOINT_SUMMARY) == sizeof(CU_ENDPOINT_STAGING));

    //
    // Reverse assignment can still consume neighbors in frontier B.
    // Use only frontier A or the padding after *both* frontiers on
    // tiny graphs. After copying the winner's assigned details, use
    // the final header-sized slot before the persistent subset map.
    //

    if (!Graph->CuVertexLocks || !Graph->CuDeviceVertexPairs ||
        !Graph->CuDeviceGraphStaging || !Count || !Lines ||
        PageShift < CACHE_LINE_SHIFT ||
        Offset > Capacity || Bytes > Capacity - Offset ||
        (Context->KeysSubset && !Graph->EndpointSubsetEdges)) {
        return E_UNEXPECTED;
    }
    Host = CU_ENDPOINT_HOST(Graph);
    Host->ScoredLines = Score ? Lines : 0;
    Device = (CU_ENDPOINT_SUMMARY *)((uint8_t *)Graph->CuVertexLocks + Offset);
    Sets = Score ? (uint32_t *)(Device + 1) : nullptr;
    Hits = (uint32_t *)((uint8_t *)Device + Transfer);
    Input.Pairs = Graph->CuDeviceVertexPairs;
    Input.Narrow = Narrow;
    Input.Indices = Graph->EndpointSubsetEdges;
    if (Graph->EndpointLocalityScratch) {
        Input.Pairs = Graph->EndpointSubsetEdges;
        Input.Narrow = false;
        Input.Indices = nullptr;
    }
    Input.Count = Count;
    Input.LineShift = CACHE_LINE_SHIFT - Shift;
    Input.PageShift = PageShift - Shift;
    //
    // Reuse a ranked DTLB result on promotion. Otherwise defer this
    // serial pass to the selected winner, outside the registration lock.
    // Eager tracing still receives complete metrics on every solution.
    //

    AlreadyScored = Complete && Graph->Attempt &&
                    Host->ScoredAttempt == Graph->Attempt;
    RankedMisses = AlreadyScored && Dtlb ? Host->Summary.Misses : 0;
    ExceedsCapacity = ((Graph->NumberOfVertices - 1) >> Input.PageShift) >=
                      Entries;
    Host->NeedsDtlb = AlreadyScored && !Dtlb && ExceedsCapacity;
    if (cudaMemsetAsync(Device, 0, Bytes, Stream) != cudaSuccess) {
        return PH_E_CUDA_ERROR;
    }
    if (Histogram) {
        GraphCuEndpointHitsKernel<<<(Count + 255) / 256, 256, 0, Stream>>>(
            Input, Hits, Device
        );
        if (cudaGetLastError() != cudaSuccess) {
            return PH_E_CUDA_ERROR;
        }
        GraphCuEndpointFoldKernel<<<(Lines + 255) / 256, 256, 0, Stream>>>(
            Hits, Lines, Sets, Device
        );
        if (cudaGetLastError() != cudaSuccess) {
            return PH_E_CUDA_ERROR;
        }
    }
    if (!Finish && (Window || Dtlb || Score)) {
        GraphCuEndpointWindowsKernel
            <<<Windows, PH_ENDPOINT_WINDOW_MAX_KEYS, 0, Stream>>>(
                Input, Size, Step, Device
            );
        if (cudaGetLastError() != cudaSuccess) {
            return PH_E_CUDA_ERROR;
        }
    }
    if (ExceedsCapacity && !AlreadyScored && (Complete || Dtlb || Finish)) {
        uint32_t DtlbEntries = Entries;
        void *Args[] = { &Input, &DtlbEntries, &Device };

        //
        // Winner replay runs on the caller's thread. Check this launch
        // directly without consuming an unrelated pending CUDA error.
        //

        if (cudaLaunchKernel(GraphCuEndpointDtlbKernel,
                             dim3(1), dim3(32), Args, 0, Stream) !=
            cudaSuccess) {
            return PH_E_CUDA_ERROR;
        }
    }
    if (cudaMemcpyAsync(&Host->Summary, Device, Transfer,
                        cudaMemcpyDeviceToHost, Stream) != cudaSuccess ||
        cudaStreamSynchronize(Stream) != cudaSuccess) {
        return PH_E_CUDA_ERROR;
    }
    if (Finish) {
        return S_OK;
    }
    if (AlreadyScored && Dtlb) {
        Host->Summary.Misses = RankedMisses;
    }
    if (Narrow) {
        StoreEndpointCoverage(&Graph->Assigned16MemoryCoverage,
                              Host->Summary, Lines, Windows);
    } else {
        StoreEndpointCoverage(&Graph->AssignedMemoryCoverage,
                              Host->Summary, Lines, Windows);
    }
    return S_OK;
}

//
// The peeling frontiers are dead after assignment. Reuse the allocation
// for counts until reset. In FindBestGraph the spare owns the pair's
// immutable edge map. Each graph still owns its own coverage results.
//

EXTERN_C
HRESULT
GraphCuAssignedCoverageV3(
    _Inout_ PGRAPH Graph,
    _In_ CU_COVERAGE_OPERATION Operation
    )
{
    const GRAPH_INFO *Info = Graph->Info;
    const bool Subset = WantsAssignedMemoryCoverageForKeysSubset(Graph);
    const bool Narrow = IsUsingAssigned16(Graph);
    const bool Mixed = !Narrow && Graph->Context->Table->State.UsingAssigned16;
    const size_t Capacity = CU_COVERAGE_SCRATCH_BYTES(Info);
    const size_t SectorBytes = (size_t)Info->SubsetHitsPerGpuSectorSizeInBytes;
    const size_t LargeBytes =
        (size_t)Info->NumberOfAssignedPerLargePageSizeInBytes;
    const size_t PageBytes = (size_t)Info->NumberOfAssignedPerPageSizeInBytes;
    const size_t LineBytes =
        (size_t)Info->NumberOfAssignedPerCacheLineSizeInBytes;
    const size_t Prefix = sizeof(COVERAGE_SUMMARY) + SectorBytes + LargeBytes;
    const size_t DetailEnd = Prefix + PageBytes + LineBytes;
    const uint32_t NumberOfPages = Info->AssignedArrayNumberOfPages;
    const uint32_t NumberOfLines = Info->AssignedArrayNumberOfCacheLines;
    const uint32_t NumberOfSectors = Info->AssignedArrayNumberOfGpuSectors;
    cudaStream_t Stream = (cudaStream_t)Graph->CuSolveContext->Stream;
    uint8_t *Base = (uint8_t *)Graph->CuVertexLocks;
    COVERAGE_SUMMARY *Device = (COVERAGE_SUMMARY *)Base;
    COVERAGE_SUMMARY Summary;
    const uint32_t *Indices = nullptr;
    uint32_t *Sectors;
    uint32_t *LargePages;
    uint8_t *Pages;
    uint8_t *Lines;
    size_t MapOffset = Capacity;

    if (Operation == CuCoverageScoreEndpoints ||
        Operation == CuCoverageCompleteEndpoints ||
        Operation == CuCoverageFinishDtlb) {
        return CalculateEndpoints(Graph, Operation);
    }

    if (Subset && !Graph->EndpointSubsetEdges) {
        const KEYS_SUBSET *Keys = Graph->Context->KeysSubset;

        //
        // Round zero scans vertices directly.  The apply loops in
        // Graph.cu enqueue at most one neighbor per peeled order slot.
        // Reserve all V + N words even on a cyclic attempt.  Check the
        // identical layout before staging, uploading or using the map.
        //

        MapOffset = CuCoverageMapOffset(
            Graph->NumberOfVertices,
            Graph->NumberOfKeys,
            Keys ? Keys->NumberOfValues : 0,
            Capacity,
            DetailEnd
        );
        if (Narrow || !MapOffset || !Graph->Assigned ||
            Capacity - MapOffset > Info->AssignedSizeInBytes) {
            return Operation == CuCoveragePrepare ? S_FALSE : E_INVALIDARG;
        }
    }
    if (Operation == CuCoveragePrepare) {
        return Subset ? PrepareCoverageIndices(Graph) : E_INVALIDARG;
    }
    if (!Base || DetailEnd > Capacity) {
        return E_UNEXPECTED;
    }
    if (Operation == CuCoverageUpload) {
        if (!Subset || (Graph->CuHostSpareGraph &&
                        Graph->CuHostSpareGraph != Graph)) {
            return E_INVALIDARG;
        }
        if (cudaMemcpyAsync(Base + MapOffset,
                            Graph->Assigned,
                            Capacity - MapOffset,
                            cudaMemcpyHostToDevice,
                            Stream) != cudaSuccess ||
            cudaStreamSynchronize(Stream) != cudaSuccess) {
            return PH_E_CUDA_ERROR;
        }
        return S_OK;
    }

    Sectors = (uint32_t *)(Device + 1);
    LargePages = (uint32_t *)(Base + sizeof(*Device) + SectorBytes);
    Pages = Base + Prefix;
    Lines = Pages + PageBytes;

    if (Operation == CuCoverageCopy) {
        //
        // Read the union member initialized by GraphCuLoadInfo.  The
        // pointer offsets match, but the two C++ layouts differ.
        //

        const cudaMemcpyKind Kind = cudaMemcpyDeviceToHost;
        PVOID HostPages;
        PVOID HostLargePages;
        PVOID HostLines;
        PULONG HostSectors = NULL;
        bool Copied;

        if (Narrow) {
            const auto &Host = Graph->Assigned16MemoryCoverage;

            HostPages = Host.NumberOfAssignedPerPage;
            HostLargePages = Host.NumberOfAssignedPerLargePage;
            HostLines = Host.NumberOfAssignedPerCacheLine;
            HostSectors = Host.SubsetHitsPerGpuSector;
        } else {
            const auto &Host = Graph->AssignedMemoryCoverage;

            HostPages = Host.NumberOfAssignedPerPage;
            HostLargePages = Host.NumberOfAssignedPerLargePage;
            HostLines = Host.NumberOfAssignedPerCacheLine;
            HostSectors = Host.SubsetHitsPerGpuSector;
        }
        if (!HostPages || !HostLargePages || !HostLines ||
            (Subset && !HostSectors)) {
            return E_UNEXPECTED;
        }

        //
        // Drain even a partially submitted copy sequence on failure.
        //

        Copied = (
            cudaMemcpyAsync(HostPages, Pages, PageBytes, Kind, Stream) ==
                cudaSuccess &&
            cudaMemcpyAsync(HostLargePages, LargePages, LargeBytes,
                            Kind, Stream) == cudaSuccess &&
            cudaMemcpyAsync(HostLines, Lines, LineBytes, Kind, Stream) ==
                cudaSuccess &&
            (!Subset || cudaMemcpyAsync(HostSectors,
                                        Sectors, SectorBytes, Kind, Stream) ==
                                        cudaSuccess)
        );

        return cudaStreamSynchronize(Stream) == cudaSuccess && Copied ?
               S_OK : PH_E_CUDA_ERROR;
    }
    if (Operation != CuCoverageCalculate) {
        return E_INVALIDARG;
    }
    if (!Graph->CuDeviceGraphStaging) {
        return E_UNEXPECTED;
    }

    if (Subset && !Graph->EndpointSubsetEdges) {
        const GRAPH *Spare = Graph->CuHostSpareGraph;
        const uint8_t *Owner = Spare ? (const uint8_t *)Spare->CuVertexLocks :
                                       Base;

        if (!Owner) {
            return E_UNEXPECTED;
        }
        Indices = (const uint32_t *)(Owner + MapOffset);
    }

    //
    // Every atomic accumulator starts at zero, including the entire array
    // of sector visits. A single warp overwrites each 4 KiB subset page.
    //

    if (cudaMemsetAsync(Base, 0,
                        Prefix + ((Subset && PAGE_SHIFT > 12) ? PageBytes : 0),
                        Stream) != cudaSuccess) {
        return PH_E_CUDA_ERROR;
    }

    if (Subset) {
        const uint32_t Count = Graph->Context->KeysSubset->NumberOfValues;
        const uint32_t Blocks = (Count - 1) / 256 + 1;
        const uint32_t FoldBlocks = (NumberOfLines - 1) / 512 + 1;

        const uint32_t Shift = Narrow || Mixed ? ASSIGNED16_SHIFT :
                                                  ASSIGNED_SHIFT;
        ENDPOINT_STREAM Input = {};

        Input.Pairs = Graph->CuDeviceVertexPairs;
        Input.Indices = Indices ? Indices : Graph->EndpointSubsetEdges;
        Input.Count = Count;
        Input.Narrow = Narrow;
        if (Graph->EndpointSubsetEdges && Graph->EndpointLocalityScratch) {
            Input.Pairs = Graph->EndpointSubsetEdges;
            Input.Indices = nullptr;
            Input.Narrow = false;
        }
        GraphCuCoveragePairsKernel<<<Blocks, 256, 0, Stream>>>(
            Input, Shift, Sectors, Device
        );
        if (cudaGetLastError() != cudaSuccess) {
            return PH_E_CUDA_ERROR;
        }
        GraphCuCoverageSubsetKernel<<<FoldBlocks, 256, 0, Stream>>>(
            Sectors, NumberOfSectors, NumberOfLines, Device, LargePages,
            (uint32_t *)Pages, (uint32_t *)Lines
        );
    } else if (Narrow) {
        GraphCuCoverageKernel<uint16_t, false>
            <<<NumberOfPages, 256, 0, Stream>>>(
                (const uint16_t *)Graph->CuDeviceAssigned,
                Graph->NumberOfVertices, Device, LargePages,
                (uint16_t *)Pages, Lines
            );
    } else if (Mixed) {
        GraphCuCoverageKernel<uint32_t, true>
            <<<NumberOfPages, 256, 0, Stream>>>(
                (const uint32_t *)Graph->CuDeviceAssigned,
                Graph->NumberOfVertices, Device, LargePages,
                (uint16_t *)Pages, Lines
            );
    } else {
        GraphCuCoverageKernel<uint32_t, false>
            <<<NumberOfPages, 256, 0, Stream>>>(
                (const uint32_t *)Graph->CuDeviceAssigned,
                Graph->NumberOfVertices, Device, LargePages,
                (uint16_t *)Pages, Lines
            );
    }

    //
    // Reuse the idle descriptor mirror for the assigned summary.
    // A failed stream wait can outlive this call. Rundown retains
    // the mirror until the transfer completes.
    //

    static_assert(sizeof(ASSIGNED_MEMORY_COVERAGE) >= sizeof(Summary));
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&Graph->CuDeviceGraphStaging->AssignedMemoryCoverage,
                        Device,
                        sizeof(Summary),
                        cudaMemcpyDeviceToHost,
                        Stream) != cudaSuccess ||
        cudaStreamSynchronize(Stream) != cudaSuccess) {
        return PH_E_CUDA_ERROR;
    }

    memcpy(&Summary, &Graph->CuDeviceGraphStaging->AssignedMemoryCoverage,
           sizeof(Summary));
    if (Narrow) {
        StoreCoverage(Summary, &Graph->Assigned16MemoryCoverage, Subset);
    } else {
        StoreCoverage(Summary, &Graph->AssignedMemoryCoverage, Subset);
    }
    return S_OK;
}
