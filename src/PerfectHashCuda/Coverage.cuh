/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Coverage.cuh

Abstract:

    Per-candidate reduction of assigned values and hot-key visits.  The
    summary is the only result transferred before graph selection.

--*/

#pragma once

//
// Align the following array of sector counters for vector loads.
//

typedef struct alignas(16) _COVERAGE_SUMMARY {
    uint32_t Lines[33];
    uint32_t Sectors[17];
    uint32_t UsedGpuLines;
    uint32_t MaxGpuLine;
    uint32_t FirstInverted;
    uint32_t Last;
    uint32_t UsedPages;
    uint32_t UsedLargePages;
    uint32_t UsedLines;
    uint32_t UsedSectors;
    uint32_t MaxLine;
    uint32_t MaxSector;
    uint32_t SameSector;
    uint32_t SameLine;
    uint32_t SameGpuLine;
    uint32_t SamePage;
    uint32_t SameLargePage;
} COVERAGE_SUMMARY, *PCOVERAGE_SUMMARY;

template<typename AssignedType, bool Mixed>
__global__
void
GraphCuCoverageKernel(
    _In_ const AssignedType *Assigned,
    _In_ uint32_t NumberOfVertices,
    _Inout_ COVERAGE_SUMMARY *Summary,
    _Inout_ uint32_t *LargePages,
    _Out_ uint16_t *Pages,
    _Out_ uint8_t *Lines
    )
{
    constexpr uint32_t PageSize = PAGE_SIZE / sizeof(AssignedType);
    constexpr uint32_t LineSize = CACHE_LINE_SIZE / sizeof(AssignedType);
    constexpr uint32_t SectorSize = GPU_SECTOR_SIZE /
                                    (Mixed ? 2 : sizeof(AssignedType));
    constexpr uint32_t TileSize = 4 * SectorSize;
    constexpr uint32_t LinesPerTile = TileSize / LineSize;
    constexpr uint32_t LinesPerPage = PAGE_SIZE / CACHE_LINE_SIZE;
    constexpr uint32_t FullMask = 0xffffffffu;
    const uint32_t Thread = threadIdx.x;
    const uint32_t Lane = Thread % 32;
    const uint32_t Page = blockIdx.x;
    const uint32_t Origin = Page * PageSize;
    constexpr uint32_t SectorOffset = LineSize + 1;
    constexpr uint32_t TotalBins = SectorOffset + SectorSize + 1;
    __shared__ uint32_t Histogram[TotalBins];
    __shared__ COVERAGE_SUMMARY Block;
    __shared__ uint32_t PageCount;
    __shared__ uint8_t Counts[LinesPerPage];
    uint32_t Sum = 0;
    uint32_t FirstInverted = 0;
    uint32_t Last = 0;
    uint32_t Used = 0;
    uint32_t Maximum = 0;
    uint32_t Tile;
    uint32_t Index;

    if (Thread < TotalBins) {
        Histogram[Thread] = 0;
    }
    if (Thread == 0) {
        Block.FirstInverted = 0;
        Block.Last = 0;
        Block.UsedGpuLines = 0;
        Block.MaxGpuLine = 0;
        PageCount = 0;
    }
    __syncthreads();

    //
    // Each warp handles one emitted 128-byte GPU line per iteration.  For
    // mixed-width solves 64 ULONGs become 64 USHORTs on the GPU, but CPU
    // lines and pages still count the ULONGs.  Keep every lane in the
    // ballot and predicate only the reads, including the last partial line.
    //

    #pragma unroll 4
    for (Tile = Thread / 32; Tile < PageSize / TileSize; Tile += 8) {
        const uint32_t Base = Origin + Tile * TileSize;
        const uint32_t Vertex = Base + Lane;
        const uint32_t Low = __ballot_sync(
            FullMask, Vertex < NumberOfVertices && Assigned[Vertex] != 0
        );
        uint32_t High = 0;
        uint32_t Count;

        if (TileSize == 64) {
            High = __ballot_sync(
                FullMask,
                Vertex + 32 < NumberOfVertices && Assigned[Vertex + 32] != 0
            );
        }

        //
        // Lanes 0..3 handle sectors, followed by two or four CPU lines.
        //

        if (Lane < 4 + LinesPerTile) {
            const bool Sector = Lane < 4;
            const uint32_t Size = Sector ? SectorSize : LineSize;
            const uint32_t Start = Sector ? Lane * SectorSize :
                                            (Lane - 4) * LineSize;
            const uint32_t Mask = (Start < 32 ? Low : High) >> (Start & 31);
            const uint32_t Value = __popc(Mask & (FullMask >> (32 - Size)));

            if (Base + Start < NumberOfVertices) {
                atomicAdd(&Histogram[Value + (Sector ? SectorOffset : 0)], 1u);
                if (!Sector) {
                    Counts[Tile * LinesPerTile + Lane - 4] = (uint8_t)Value;
                }
            }
        }

        Count = __popc(Low) + __popc(High);
        if (Count != 0) {
            const uint32_t Begin = Low ? __ffs(Low) - 1u : 31u + __ffs(High);
            const uint32_t End = High ? 63u - __clz(High) : 31u - __clz(Low);

            //
            // Inverting the index lets a zero-initialized atomicMax select
            // the first used line.  No nonempty mask sets a zero sentinel.
            //

            FirstInverted = max(FirstInverted, ~((Base + Begin) / LineSize));
            Last = (Base + End) / LineSize;
            Sum += Count;
            Used++;
            Maximum = max(Maximum, Count);
        }
    }

    if (Lane == 0 && Sum != 0) {
        atomicAdd(&PageCount, Sum);
        atomicMax(&Block.FirstInverted, FirstInverted);
        atomicMax(&Block.Last, Last);
        atomicAdd(&Block.UsedGpuLines, Used);
        atomicMax(&Block.MaxGpuLine, Maximum);
    }
    __syncthreads();

    //
    // Flush coalesced detail counts.  Cover every line on hosts with
    // larger pages, including those with more lines than CTA threads.
    //

    for (Index = Thread; Index < LinesPerPage; Index += 256) {
        if (Origin + Index * LineSize < NumberOfVertices) {
            Lines[Page * LinesPerPage + Index] = Counts[Index];
        }
    }
    if (Thread < TotalBins && Histogram[Thread] != 0) {
        uint32_t *Bin = Thread < SectorOffset ?
                        &Summary->Lines[Thread] :
                        &Summary->Sectors[Thread - SectorOffset];

        atomicAdd(Bin, Histogram[Thread]);
    }
    if (Thread == 0) {
        const uint32_t LargePage = Page / (LARGE_PAGE_SIZE / PAGE_SIZE);

        Pages[Page] = (uint16_t)PageCount;
        if (PageCount != 0) {
            atomicMax(&Summary->FirstInverted, Block.FirstInverted);
            atomicMax(&Summary->Last, Block.Last);
            atomicAdd(&Summary->UsedGpuLines, Block.UsedGpuLines);
            atomicMax(&Summary->MaxGpuLine, Block.MaxGpuLine);
            atomicAdd(&Summary->UsedPages, 1u);
            if (atomicAdd(&LargePages[LargePage], PageCount) == 0) {
                atomicAdd(&Summary->UsedLargePages, 1u);
            }
        }
    }
}

//
// Each thread processes one subset key.  Even invalid tail lanes participate
// in warp votes.  The CPU oracle counts both visits when both vertices hit
// the same sector.  Subset solves always use 32-bit vertices and assignments.
//

__global__
void
GraphCuCoveragePairsKernel(
    _In_ const uint2 *Pairs,
    _In_reads_(Count) const uint32_t *Indices,
    _In_ uint32_t Count,
    _Inout_ uint32_t *Sectors,
    _Inout_ COVERAGE_SUMMARY *Summary
    )
{
    const uint32_t Index = blockDim.x * blockIdx.x + threadIdx.x;
    const bool Valid = Index < Count;
    const uint32_t Shift = GPU_SECTOR_SHIFT - ASSIGNED_SHIFT;
    uint2 Pair;
    uint32_t Difference = 0;
    uint32_t SectorMask;
    uint32_t LineMask;
    uint32_t GpuLineMask;
    uint32_t PageMask;
    uint32_t LargePageMask;

    if (Valid) {
        Pair = Pairs[Indices[Index]];
        Difference = Pair.x ^ Pair.y;
        atomicAdd(&Sectors[Pair.x >> Shift], 1u);
        atomicAdd(&Sectors[Pair.y >> Shift], 1u);
    }

    SectorMask = __ballot_sync(~0u, Valid && (Difference >> Shift) == 0);
    LineMask = __ballot_sync(
        ~0u, Valid && (Difference >> (CACHE_LINE_SHIFT - ASSIGNED_SHIFT)) == 0
    );
    GpuLineMask = __ballot_sync(
        ~0u,
        Valid && (Difference >> (GPU_CACHE_LINE_SHIFT - ASSIGNED_SHIFT)) == 0
    );
    PageMask = __ballot_sync(
        ~0u, Valid && (Difference >> (PAGE_SHIFT - ASSIGNED_SHIFT)) == 0
    );
    LargePageMask = __ballot_sync(
        ~0u, Valid && (Difference >> (LARGE_PAGE_SHIFT - ASSIGNED_SHIFT)) == 0
    );

    if ((threadIdx.x & 31u) == 0) {
        if (SectorMask) {
            atomicAdd(&Summary->SameSector, __popc(SectorMask));
        }
        if (LineMask) {
            atomicAdd(&Summary->SameLine, __popc(LineMask));
        }
        if (GpuLineMask) {
            atomicAdd(&Summary->SameGpuLine, __popc(GpuLineMask));
        }
        if (PageMask) {
            atomicAdd(&Summary->SamePage, __popc(PageMask));
        }
        if (LargePageMask) {
            atomicAdd(&Summary->SameLargePage, __popc(LargePageMask));
        }
    }
}

template<bool Maximum>
__device__
__forceinline__
uint32_t
GraphCuCoverageReduceWarp(
    _In_ uint32_t Value
    )
{
#if __CUDA_ARCH__ >= 800
    return Maximum ? __reduce_max_sync(~0u, Value) :
                     __reduce_add_sync(~0u, Value);
#else
    uint32_t Delta;
    uint32_t Other;

    #pragma unroll
    for (Delta = 16; Delta != 0; Delta >>= 1) {
        Other = __shfl_xor_sync(~0u, Value, Delta);
        Value = Maximum ? max(Value, Other) : Value + Other;
    }
    return Value;
#endif
}

//
// One lane reads four sector counts, covering a GPU cache line.  A warp
// therefore covers 4 KiB.  The caller clears LargePages, and also Pages
// when the host page size exceeds 4 KiB.  Hits above 16 affect the maxima
// and usage counts but have no bin.  Derive empty bins from totals - used.
//

__global__
void
GraphCuCoverageSubsetKernel(
    _In_reads_(NumberOfSectors) const uint32_t *Sectors,
    _In_ uint32_t NumberOfSectors,
    _In_ uint32_t NumberOfLines,
    _Inout_ COVERAGE_SUMMARY *Summary,
    _Inout_ uint32_t *LargePages,
    _Inout_ uint32_t *Pages,
    _Out_writes_(NumberOfLines) uint32_t *Lines
    )
{
    __shared__ COVERAGE_SUMMARY Local;
    const uint32_t Index = blockDim.x * blockIdx.x + threadIdx.x;
    const uint32_t Lane = threadIdx.x & 31u;
    const uint32_t Start = Index * 4u;
    const uint32_t Page = Index >> (PAGE_SHIFT - GPU_CACHE_LINE_SHIFT);
    const uint32_t Large = Index >> (LARGE_PAGE_SHIFT - GPU_CACHE_LINE_SHIFT);
    uint32_t Visits[4];
    uint32_t Part;
    uint32_t Hits;
    uint32_t UsedSectors = 0;
    uint32_t UsedLines = 0;
    uint32_t UsedGpuLines;
    uint32_t MaxSector = 0;
    uint32_t MaxLine = 0;
    uint32_t MaxGpuLine;
    uint32_t GpuHits = 0;
    uint32_t PageHits;

    static_assert(PAGE_SHIFT >= 12 && PAGE_SHIFT <= LARGE_PAGE_SHIFT,
                  "GPU line groups must fit in a page");

    if (threadIdx.x <= 16) {
        Local.Sectors[threadIdx.x] = 0;
        Local.Lines[threadIdx.x] = 0;
    }
    if (threadIdx.x == 0) {
        Local.UsedSectors = Local.UsedLines = Local.UsedGpuLines = 0;
        Local.MaxSector = Local.MaxLine = Local.MaxGpuLine = 0;
        Local.UsedPages = Local.UsedLargePages = 0;
    }

    if (Start + 3 < NumberOfSectors) {
        const uint4 Quad = *reinterpret_cast<const uint4 *>(&Sectors[Start]);

        Visits[0] = Quad.x;
        Visits[1] = Quad.y;
        Visits[2] = Quad.z;
        Visits[3] = Quad.w;
    } else {
        #pragma unroll
        for (Part = 0; Part < 4; Part++) {
            Visits[Part] = (Start + Part < NumberOfSectors ?
                            Sectors[Start + Part] : 0);
        }
    }

    __syncthreads();

    #pragma unroll
    for (Part = 0; Part < 4; Part++) {
        Hits = Visits[Part];
        MaxSector = max(MaxSector, Hits);
        UsedSectors += (Hits != 0);
        if (Hits && Hits <= 16) {
            atomicAdd(&Local.Sectors[Hits], 1u);
        }
    }
    #pragma unroll
    for (Part = 0; Part < 2; Part++) {
        Hits = Visits[Part * 2] + Visits[Part * 2 + 1];
        GpuHits += Hits;
        MaxLine = max(MaxLine, Hits);
        UsedLines += (Hits != 0);
        if (Hits && Hits <= 16) {
            atomicAdd(&Local.Lines[Hits], 1u);
        }
        if (Index * 2 + Part < NumberOfLines) {
            Lines[Index * 2 + Part] = Hits;
        }
    }

    PageHits = GraphCuCoverageReduceWarp<false>(GpuHits);
    UsedSectors = GraphCuCoverageReduceWarp<false>(UsedSectors);
    UsedLines = GraphCuCoverageReduceWarp<false>(UsedLines);
    UsedGpuLines = __popc(__ballot_sync(~0u, GpuHits != 0));
    MaxSector = GraphCuCoverageReduceWarp<true>(MaxSector);
    MaxLine = GraphCuCoverageReduceWarp<true>(MaxLine);
    MaxGpuLine = GraphCuCoverageReduceWarp<true>(GpuHits);

    if (Lane == 0 && (Index * 2 < NumberOfLines)) {
#if PAGE_SHIFT == 12
        Pages[Page] = PageHits;
        if (PageHits) {
            atomicAdd(&Local.UsedPages, 1u);
        }
#else
        if (PageHits && atomicAdd(&Pages[Page], PageHits) == 0) {
            atomicAdd(&Local.UsedPages, 1u);
        }
#endif
        if (PageHits && atomicAdd(&LargePages[Large], PageHits) == 0) {
            atomicAdd(&Local.UsedLargePages, 1u);
        }
        if (PageHits) {
            atomicAdd(&Local.UsedSectors, UsedSectors);
            atomicAdd(&Local.UsedLines, UsedLines);
            atomicAdd(&Local.UsedGpuLines, UsedGpuLines);
            atomicMax(&Local.MaxSector, MaxSector);
            atomicMax(&Local.MaxLine, MaxLine);
            atomicMax(&Local.MaxGpuLine, MaxGpuLine);
        }
    }
    __syncthreads();
    if (threadIdx.x <= 16) {
        const uint32_t Bin = threadIdx.x;

        if (Local.Sectors[Bin]) {
            atomicAdd(&Summary->Sectors[Bin], Local.Sectors[Bin]);
        }
        if (Local.Lines[Bin]) {
            atomicAdd(&Summary->Lines[Bin], Local.Lines[Bin]);
        }
    }
    if (threadIdx.x == 0 && Local.UsedSectors) {
        atomicAdd(&Summary->UsedSectors, Local.UsedSectors);
        atomicAdd(&Summary->UsedLines, Local.UsedLines);
        atomicAdd(&Summary->UsedGpuLines, Local.UsedGpuLines);
        atomicAdd(&Summary->UsedPages, Local.UsedPages);
        atomicAdd(&Summary->UsedLargePages, Local.UsedLargePages);
        atomicMax(&Summary->MaxSector, Local.MaxSector);
        atomicMax(&Summary->MaxLine, Local.MaxLine);
        atomicMax(&Summary->MaxGpuLine, Local.MaxGpuLine);
    }
}
