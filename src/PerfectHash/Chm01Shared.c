/*++

Copyright (c) 2023-2024 Trent Nelson <trent@trent.me>

Module Name:

    Chm01Shared.c

Abstract:

    Logic shared between the PH_WINDOWS and PH_COMPAT Chm01 implementations.

--*/

#include "stdafx.h"
#include "Chm01.h"
#include "Chm01Private.h"
#include "GraphKeyDelta.h"
#include <float.h>

//
// Try the same explicit large-page allocation as the retained table.
// A requested flag or a nonzero GetLargePageMinimum alone does not mean
// the host has huge pages available.
//

static
ULONG
PhChm01PageSize(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONGLONG Bytes
    )
{
    ULONG PageSize;
#ifdef PH_WINDOWS
    SYSTEM_INFO SystemInfo;

    GetSystemInfo(&SystemInfo);
    PageSize = SystemInfo.dwPageSize;
#else
    long Size = sysconf(_SC_PAGESIZE);

    PageSize = Size > 0 ? (ULONG)Size : 4096;
#endif

#if defined(PH_WINDOWS) || defined(PH_LINUX)
    //
    // Shards must search identical layouts, regardless of whether a
    // transient large-page reservation succeeds on any given worker.
    //

    if (Table->CuAttemptStride) {
        return 4096;
    }

    if (Table->TableCreateFlags.TryLargePagesForTableData &&
        PageSize == 4096 && Bytes <= SIZE_MAX) {
        SIZE_T Large = GetLargePageMinimum();
        PVOID Probe;

        if (Large && Bytes <= SIZE_MAX - (Large - 1)) {
            Bytes = ALIGN_UP(Bytes, Large);
            Probe = VirtualAlloc(NULL, (SIZE_T)Bytes,
                                 MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                                 PAGE_READWRITE);
            if (Probe) {
                VirtualFree(Probe, VFS((SIZE_T)Bytes), MEM_RELEASE);
                PageSize = (ULONG)Large;
            }
        }
    }
#else
    UNREFERENCED_PARAMETER(Table);
    UNREFERENCED_PARAMETER(Bytes);
#endif
    return PageSize;
}

static
BOOLEAN
PhChm01FastRangeAssigned16(
    _In_ PPERFECT_HASH_TABLE Table
    )
{
    return (Table->GraphImpl == 3 &&
            Table->Keys->NumberOfKeys.QuadPart <= 65536 &&
            !BestMemoryCoverageForKeysSubset(Table->Context) &&
            !Table->TableCreateFlags.DoNotTryUseHash16Impl);
}

//
// Allow for roundoff in the ratio and its product with the key count.
// For example, 1.10 * 21440 can be just above 23584.  Rounding that
// up a line would move a bank already at +33 lines to the next page.
//

static
ULONGLONG
PhChm01AlignBank(
    _In_ DOUBLE Count,
    _In_ ULONGLONG Alignment
    )
{
    ULONGLONG Whole = (ULONGLONG)Count;

    if (Count - (DOUBLE)Whole > Count * (4.0 * DBL_EPSILON)) {
        Whole++;
    }
    return ALIGN_UP(Whole, Alignment);
}

HRESULT
PhChm01InitializeFastRangeBanks(
    _Inout_ PPERFECT_HASH_TABLE Table,
    _In_ PPH_FAST_RANGE_OPTIONS Options
    )
{
    ULONG Keys = Table->Keys->NumberOfKeys.LowPart;
    BOOLEAN Assigned16 = PhChm01FastRangeAssigned16(Table);
    ULONG Bytes = Assigned16 ? 2 : 4;
    ULONGLONG Alignment = 64 / Bytes;
    ULONGLONG First;
    ULONGLONG Second;
    DOUBLE Ratio1 = Options->Ratio1;
    DOUBLE Ratio2 = Options->Ratio2;
    DOUBLE Count1;
    DOUBLE Count2;

    if (!Keys) {
        return E_INVALIDARG;
    }

    if (!Options->Preset && !Options->Elements1 && !Options->Elements2 &&
        !Ratio1 && !Ratio2) {
        ULONGLONG Requested = Table->RequestedNumberOfTableElements.QuadPart;

        //
        // Preserve the original symmetric dimensions, including explicit
        // initial resizes and the legacy single-count size cache.
        //

        if (Requested && !Table->Context->InitialResizes) {
            if (Requested > 0xffffffffULL) {
                return PH_E_TOO_MANY_VERTICES;
            }
            First = ALIGN_UP((Requested + 1) >> 1, 16ULL);
            if (First <= Keys) {
                First = ALIGN_UP(Keys + 8ULL, 16ULL);
            }
        } else {
            First = PhChm01ComputeInitialFastRangeVertices(Keys) / 2;
        }
        if (Table->State.UsingCacheSkew) {
            First = PhChm01SkewBank(ALIGN_UP(First, Alignment), Assigned16);
        }
        Second = First;
    } else {
        if (Options->Preset) {
            ULONGLONG ProbeBytes;
            ULONG PageSize;

            //
            // Allow two lines of rounding and a page of skew when probing
            // for large pages before applying the DTLB limit.
            //

            PhChm01PresetCounts(Options->Preset, Keys, Bytes, 0,
                                &Count1, &Count2);
            ProbeBytes = (ULONGLONG)((Count1 + Count2) * Bytes) +
                         2 * CACHE_LINE_SIZE + 4096;
            PageSize = PhChm01PageSize(Table, ProbeBytes);
            PhChm01PresetCounts(Options->Preset, Keys, Bytes, PageSize,
                                &Count1, &Count2);
        } else {
            if (Options->Elements1) {
                Ratio1 = (DOUBLE)Options->Elements1 / Keys;
            }
            if (Options->Elements2) {
                Ratio2 = (DOUBLE)Options->Elements2 / Keys;
            }
            if (!Ratio2) {
                Ratio2 = max(1.10 / Ratio1, 1.05);
            } else if (!Ratio1) {
                Ratio1 = max(1.10 / Ratio2, 0.10);
            }

            Count1 = Options->Elements1 ? Options->Elements1 : Ratio1 * Keys;
            Count2 = Options->Elements2 ? Options->Elements2 : Ratio2 * Keys;
        }
        if (!(Count1 <= 4294967295.0 && Count2 <= 4294967295.0)) {
            return PH_E_TOO_MANY_VERTICES;
        }

        First = PhChm01AlignBank(Count1, Alignment);
        Second = PhChm01AlignBank(Count2, Alignment);
        if (Table->State.UsingCacheSkew) {
            First = PhChm01SkewBank(First, Assigned16);
        }
    }

    if (First + Second > 0xffffffffULL) {
        return PH_E_TOO_MANY_VERTICES;
    }
    Table->Bank1Elements = (ULONG)First;
    Table->Bank2Elements = (ULONG)Second;
    Table->RequestedNumberOfTableElements.QuadPart = First + Second;
    return S_OK;
}

HRESULT
PhChm01ResizeFastRangeBanks(
    _Inout_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Count
    )
{
    BOOLEAN Skew = (Table->State.UsingCacheSkew != FALSE);
    BOOLEAN Assigned16 = PhChm01FastRangeAssigned16(Table);
    ULONG Index;

    //
    // Legacy symmetric tables always grew in 16-element steps, regardless
    // of the output width. Keep that sequence for pinned seeds.
    //

    if (Assigned16 && !Skew && Table->Bank1Elements == Table->Bank2Elements) {
        PPERFECT_HASH_TABLE_CREATE_PARAMETERS Params =
            Table->TableCreateParameters;

        Assigned16 = FALSE;
        for (Index = 0; Index < Params->NumberOfElements; Index++) {
            PPERFECT_HASH_TABLE_CREATE_PARAMETER Param = &Params->Params[Index];

            if ((Param->Id >= TableCreateParameterFastRangeBank1RatioId &&
                 Param->Id <= TableCreateParameterFastRangeBank2ElementsId) ||
                (Param->Id == TableCreateParameterFastRangeAsymmetryPresetId &&
                 Param->AsULong != FastRangePresetNone)) {
                Assigned16 = TRUE;
                break;
            }
        }
    }

    while (Count--) {
        if (!PhChm01GrowFastRangeBanks(&Table->Bank1Elements,
                                        &Table->Bank2Elements,
                                        Assigned16,
                                        Skew)) {
            return PH_I_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE;
        }
    }
    Table->RequestedNumberOfTableElements.QuadPart =
        (ULONGLONG)Table->Bank1Elements + Table->Bank2Elements;
    return S_OK;
}

PREPARE_GRAPH_INFO PrepareGraphInfoChm01;

_Use_decl_annotations_
HRESULT
PrepareGraphInfoChm01(
    PPERFECT_HASH_TABLE Table,
    PGRAPH_INFO Info,
    PGRAPH_INFO PrevInfo
    )
/*++

Routine Description:

    Prepares the GRAPH_INFO structure for a given table.

    N.B. This routine was created by lifting all of the logic from the body of
         the CreatePerfectHashTableImplChm01() routine, which is where it was
         originally based.  It could do with an overhaul; it uses way too many
         local variables unnecessarily, for example.

Arguments:

    Table - Supplies a pointer to the table.

    Info - Supplies a pointer to the graph info structure to prepare.

    PrevInfo - Optionally supplies a pointer to the previous info structure
        if this is not the first time the routine is being called.

Return Value:

    S_OK - Graph info prepared successfully.

    The following error codes may also be returned.  Note that this list is not
    guaranteed to be exhaustive; that is, error codes other than the ones listed
    below may also be returned.

    E_POINTER - Table or Info were NULL.

    E_UNEXPECTED - Catastrophic internal error.

    PH_E_TOO_MANY_KEYS - Too many keys.

    PH_E_TOO_MANY_EDGES - Too many edges.

    PH_E_TOO_MANY_TOTAL_EDGES - Too many total edges.

    PH_E_TOO_MANY_VERTICES - Too many vertices.

--*/
{
    PRTL Rtl;
    HRESULT Result = S_OK;
    BYTE AssignedShift;
    BYTE GpuAssignedShift;
    ULONG GraphImpl;
    ULONG NumberOfKeys;
    BOOLEAN UseAssigned16;
    BOOLEAN UseSubsetCoverage;
    BOOLEAN UseTableAssigned16;
    BOOLEAN UsingBipartite;
    BOOLEAN UsingFastRange;
    USHORT NumberOfBitmaps;
    PGRAPH_DIMENSIONS Dim;
    SYSTEM_INFO SystemInfo;
    PCSTRING TypeNames;
    PGRAPH_INFO_ON_DISK GraphInfoOnDisk;
    PTABLE_INFO_ON_DISK TableInfoOnDisk;
    ULONG NumberOfEdgeMaskBits;
    ULONG NumberOfVertexMaskBits;
    ULONGLONG NextSizeInBytes;
    ULONGLONG FirstSizeInBytes;
    ULONGLONG OrderSizeInBytes;
    ULONGLONG EdgesSizeInBytes;
    ULONGLONG Vertices3SizeInBytes;
    ULONGLONG ValuesSizeInBytes;
    ULONGLONG AssignedSizeInBytes;
    ULONGLONG VertexPairsSizeInBytes;
    ULONGLONG PeeledVerticesSizeInBytes = 0;
    PPERFECT_HASH_CONTEXT Context;
    ULARGE_INTEGER AllocSize;
    ULARGE_INTEGER NumberOfEdges;
    ULARGE_INTEGER NumberOfVertices;
    ULARGE_INTEGER TotalNumberOfEdges;
    ULARGE_INTEGER DeletedEdgesBitmapBufferSizeInBytes;
    ULARGE_INTEGER VisitedVerticesBitmapBufferSizeInBytes;
    ULARGE_INTEGER AssignedBitmapBufferSizeInBytes;
    ULARGE_INTEGER IndexBitmapBufferSizeInBytes;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    PTRAILING_ZEROS_32 TrailingZeros32;
    PTRAILING_ZEROS_64 TrailingZeros64;
    PPOPULATION_COUNT_32 PopulationCount32;
    PROUND_UP_POWER_OF_TWO_32 RoundUpPowerOfTwo32;
    PROUND_UP_NEXT_POWER_OF_TWO_32 RoundUpNextPowerOfTwo32;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(Info)) {
        return E_POINTER;
    }

    //
    // Initialize aliases.
    //

    Rtl = Table->Rtl;
    Context = Table->Context;
    GraphImpl = Table->GraphImpl;
    GraphInfoOnDisk = Context->GraphInfoOnDisk;
    TableInfoOnDisk = &GraphInfoOnDisk->TableInfoOnDisk;
    TypeNames = Table->CTypeNames;
    TrailingZeros32 = Rtl->TrailingZeros32;
    TrailingZeros64 = Rtl->TrailingZeros64;
    PopulationCount32 = Rtl->PopulationCount32;
    RoundUpPowerOfTwo32 = Rtl->RoundUpPowerOfTwo32;
    RoundUpNextPowerOfTwo32 = Rtl->RoundUpNextPowerOfTwo32;
    TableCreateFlags.AsULongLong = Table->TableCreateFlags.AsULongLong;

    //
    // If a previous Info struct pointer has been passed, copy the current
    // Info contents into it.
    //

    if (ARGUMENT_PRESENT(PrevInfo)) {
        CopyInline(PrevInfo, Info, sizeof(*PrevInfo));
    }

    //
    // Clear our Info struct and wire up the PrevInfo pointer (which may be
    // NULL).
    //

    ZeroStructPointerInline(Info);
    Info->PrevInfo = PrevInfo;

    //
    // Ensure the number of keys are under MAX_ULONG, then take a local copy.
    //

    if (Table->Keys->NumberOfKeys.HighPart) {
        return PH_E_TOO_MANY_KEYS;
    }

    UsingFastRange = (TableCreateFlags.UseFastRange != FALSE);
    UsingBipartite = (
        TableCreateFlags.UseBipartiteGraph != FALSE ||
        UsingFastRange
    );

    if (UsingBipartite &&
        (GraphImpl != 3 ||
         !IsGoodPerfectHashHashFunctionId(Table->HashFunctionId))) {
        return PH_E_NOT_IMPLEMENTED;
    }

    //
    // Purely multiplicative/rotational hash families always map key 0 to
    // (Vertex1 = 0, Vertex2 = 0), which is an unsolvable self-loop in a
    // non-bipartite 2-graph regardless of seeds or table resizes.  Fail fast
    // instead of spinning through every resize threshold.  In bipartite mode
    // (v1 in [0, H), v2 in [H, 2H)), key 0 maps to (0, H) with 0 != H and is
    // natively solvable across all multiplicative/rotational hash families.
    //

    if (!UsingBipartite &&
        !SkipKeysVerification(Table->Keys) &&
        Table->Keys->Stats.KeysBitmap.Flags.HasZero != FALSE &&
        IsGoodPerfectHashHashFunctionId(Table->HashFunctionId)) {
        return PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
    }

    NumberOfKeys = Table->Keys->NumberOfKeys.LowPart;

    if (TableCreateFlags.UseKeyDeltaPreFilter) {
        Result = GraphInitializeKeyDeltas(Table, Info);
        if (FAILED(Result)) {
            return Result;
        }
    }

    //
    // FastRange uses one edge per key.  Other modes round the edge count
    // up to a power of two.
    //

    NumberOfEdges.QuadPart = NumberOfKeys;

    if (UsingFastRange) {
        if (NumberOfEdges.QuadPart == 0) {
            NumberOfEdges.QuadPart = 1;
        }
    } else {

        //
        // Make sure we have at least 8 edges; this ensures the assigned array
        // will consume at least one cache line, which is required for our memory
        // coverage routine (see Graph.c) to work correctly, as it operates on
        // cache line sized strides.
        //

        if (NumberOfEdges.QuadPart < 8) {
            NumberOfEdges.QuadPart = 8;
        }
    }

    //
    // Determine the number of vertices.  If we've reached here due to a resize
    // event, Table->RequestedNumberOfTableElements will be non-zero, and takes
    // precedence.  Otherwise, determine the vertices heuristically.
    //

    if (UsingFastRange) {
        NumberOfVertices.QuadPart =
            (ULONGLONG)Table->Bank1Elements + Table->Bank2Elements;
        Table->State.UsingAsymmetricBipartite =
            (Table->Bank1Elements != Table->Bank2Elements);
    } else if (Table->RequestedNumberOfTableElements.QuadPart) {
        NumberOfVertices = Table->RequestedNumberOfTableElements;

        //
        // Round the vertex count up to a power of two.
        //

        NumberOfVertices.QuadPart = (
            RoundUpPowerOfTwo32(NumberOfVertices.LowPart)
        );

        //
        // If we're clamping number of edges, use number of keys rounded up
        // to a power of two.  Otherwise, use the number of vertices shifted
        // right by one (divided by two).
        //

        if (Table->TableCreateFlags.ClampNumberOfEdges) {
            NumberOfEdges.QuadPart = RoundUpPowerOfTwo32(NumberOfKeys);
        } else {
            NumberOfEdges.QuadPart = NumberOfVertices.QuadPart >> 1ULL;
        }
    } else {

        //
        // Round up the edges to a power of 2.
        //

        NumberOfEdges.QuadPart = RoundUpPowerOfTwo32(NumberOfEdges.LowPart);

        //
        // Make sure we haven't overflowed.
        //

        if (NumberOfEdges.HighPart) {
            Result = PH_E_TOO_MANY_EDGES;
            goto Error;
        }

        //
        // For the number of vertices, round the number of edges up to the
        // next power of 2.
        //

        NumberOfVertices.QuadPart = (
            RoundUpNextPowerOfTwo32(NumberOfEdges.LowPart)
        );
    }

    //
    // Another sanity check we haven't exceeded MAX_ULONG.
    //

    if (NumberOfVertices.HighPart) {
        Result = PH_E_TOO_MANY_VERTICES;
        goto Error;
    }

    //
    // The r-graph (r = 2) nature of this implementation results in various
    // arrays having twice the number of elements indicated by the edge count.
    // Capture this number now, as we need it in various size calculations.
    //

    TotalNumberOfEdges.QuadPart = NumberOfEdges.QuadPart;
    TotalNumberOfEdges.QuadPart <<= 1ULL;

    //
    // Another overflow sanity check.
    //

    if (TotalNumberOfEdges.HighPart) {
        Result = PH_E_TOO_MANY_TOTAL_EDGES;
        goto Error;
    }

    //
    // Make sure vertices > edges.
    //

    if (NumberOfVertices.QuadPart <= NumberOfEdges.QuadPart) {
        Result = PH_E_NUM_VERTICES_LESS_THAN_OR_EQUAL_NUM_EDGES;
        goto Error;
    }

    //
    // Peeling writes one entry per key into arrays sized by edge count.
    //

    if (NumberOfEdges.QuadPart < NumberOfKeys) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PrepareGraphInfoChm01_FewerEdgesThanKeys, Result);
        goto Error;
    }

    //
    // Unclamped power-of-two graphs have two vertices per edge.
    //

    if (!UsingFastRange && !Table->TableCreateFlags.ClampNumberOfEdges) {

        if ((NumberOfVertices.QuadPart >> 1) != NumberOfEdges.QuadPart) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(PrepareGraphInfoChm01_NumEdgesNotNumVerticesDiv2, Result);
            goto Error;
        }
    }

    //
    // UseAssigned16 tracks whether the 16-bit graph solver infrastructure
    // (USHORT vertex IDs <= 65535, NumberOfEdges <= 32768, SHORT Order16 <=
    // 32767, and key-subset coverage inactive) can run.
    // UseTableAssigned16 tracks whether the final Assigned output table uses
    // 16-bit USHORT elements: in FastRange mode, 16-bit modular wraparound
    // addition (uint16_t)(a + b) extends 16-bit table output all the way up
    // to NumberOfKeys <= 65,536 even when NumberOfVertices > 65,536.
    //

    UseSubsetCoverage = BestMemoryCoverageForKeysSubset(Context);

    if ((GraphImpl == 3) &&
        ((NumberOfVertices.LowPart - 1) <= 0x0000ffff) &&
        (NumberOfEdges.LowPart <= 0x00008000) &&
        (NumberOfKeys <= 0x00007fff) &&
        !UseSubsetCoverage &&
        (TableCreateFlags.DoNotTryUseHash16Impl == FALSE)) {

        UseAssigned16 = TRUE;
        AssignedShift = ASSIGNED16_SHIFT;
    } else {
        UseAssigned16 = FALSE;
        AssignedShift = ASSIGNED_SHIFT;
    }

    UseTableAssigned16 = (
        UseAssigned16 ||
        (UsingFastRange && PhChm01FastRangeAssigned16(Table))
    );

    Table->State.UsingBipartite = UsingBipartite;
    Table->State.UsingFastRange = UsingFastRange;

    if (UseTableAssigned16) {
        Table->State.UsingAssigned16 = TRUE;
        CompletePerfectHashTableInitialization(Table);
        Table->Vtbl->Index = PerfectHashTableIndex16ImplChm01;
        Table->Vtbl->FastIndex = NULL;
        Table->Vtbl->SlowIndex = NULL;
    } else {
        Table->State.UsingAssigned16 = FALSE;
        CompletePerfectHashTableInitialization(Table);
    }

    //
    // Calculate the size required for our bitmap buffers.
    //

    DeletedEdgesBitmapBufferSizeInBytes.QuadPart = ALIGN_UP_POINTER(
        ALIGN_UP(TotalNumberOfEdges.QuadPart, 8) >> 3
    );

    if (DeletedEdgesBitmapBufferSizeInBytes.HighPart) {
        Result = PH_E_TOO_MANY_BITS_FOR_BITMAP;
        PH_ERROR(PrepareGraphInfoChm01_DeletedEdgesBitmap, Result);
        goto Error;
    }

    VisitedVerticesBitmapBufferSizeInBytes.QuadPart = ALIGN_UP_POINTER(
        ALIGN_UP(NumberOfVertices.QuadPart, 8) >> 3
    );

    if (VisitedVerticesBitmapBufferSizeInBytes.HighPart) {
        Result = PH_E_TOO_MANY_BITS_FOR_BITMAP;
        PH_ERROR(PrepareGraphInfoChm01_VisitedVerticesBitmap, Result);
        goto Error;
    }

    AssignedBitmapBufferSizeInBytes.QuadPart = ALIGN_UP_POINTER(
        ALIGN_UP(NumberOfVertices.QuadPart, 8) >> 3
    );

    if (AssignedBitmapBufferSizeInBytes.HighPart) {
        Result = PH_E_TOO_MANY_BITS_FOR_BITMAP;
        PH_ERROR(PrepareGraphInfoChm01_AssignedBitmap, Result);
        goto Error;
    }

    IndexBitmapBufferSizeInBytes.QuadPart = ALIGN_UP_POINTER(
        ALIGN_UP(NumberOfVertices.QuadPart, 8) >> 3
    );

    if (IndexBitmapBufferSizeInBytes.HighPart) {
        Result = PH_E_TOO_MANY_BITS_FOR_BITMAP;
        PH_ERROR(PrepareGraphInfoChm01_IndexBitmap, Result);
        goto Error;
    }

    //
    // Calculate the sizes required for each of the arrays.
    //

    if (GraphImpl == 1 || GraphImpl == 2) {

        EdgesSizeInBytes = ALIGN_UP_YMMWORD(
            RTL_ELEMENT_SIZE(GRAPH, Edges) * TotalNumberOfEdges.QuadPart
        );

        NextSizeInBytes = ALIGN_UP_YMMWORD(
            RTL_ELEMENT_SIZE(GRAPH, Next) * TotalNumberOfEdges.QuadPart
        );

        FirstSizeInBytes = ALIGN_UP_YMMWORD(
            RTL_ELEMENT_SIZE(GRAPH, First) * NumberOfVertices.QuadPart
        );

        Vertices3SizeInBytes = 0;

        if (TableCreateFlags.HashAllKeysFirst == FALSE) {
            VertexPairsSizeInBytes = 0;
        } else {
            VertexPairsSizeInBytes = ALIGN_UP_ZMMWORD(
                RTL_ELEMENT_SIZE(GRAPH, VertexPairs) * (ULONGLONG)NumberOfKeys
            );
        }

    } else {

        ASSERT(GraphImpl == 3);

        EdgesSizeInBytes = 0;
        NextSizeInBytes = 0;
        FirstSizeInBytes = 0;

        if (!UseAssigned16) {

            VertexPairsSizeInBytes = ALIGN_UP_YMMWORD(
                RTL_ELEMENT_SIZE(GRAPH, VertexPairs) *
                (ULONGLONG)NumberOfKeys
            );

            Vertices3SizeInBytes = ALIGN_UP_YMMWORD(
                RTL_ELEMENT_SIZE(GRAPH, Vertices3) *
                NumberOfVertices.QuadPart
            );

        } else {

            VertexPairsSizeInBytes = ALIGN_UP_YMMWORD(
                RTL_ELEMENT_SIZE(GRAPH, Vertex16Pairs) *
                (ULONGLONG)NumberOfKeys
            );

            Vertices3SizeInBytes = ALIGN_UP_YMMWORD(
                RTL_ELEMENT_SIZE(GRAPH, Vertices163) *
                NumberOfVertices.QuadPart
            );

        }

        DeletedEdgesBitmapBufferSizeInBytes.QuadPart = 0;
        if (Table->AlgorithmId == PerfectHashChm01AlgorithmId) {
            VisitedVerticesBitmapBufferSizeInBytes.QuadPart = 0;
            IndexBitmapBufferSizeInBytes.QuadPart = 0;
        }
    }

    if (!UseAssigned16) {

        OrderSizeInBytes = ALIGN_UP_YMMWORD(
            RTL_ELEMENT_SIZE(GRAPH, Order) * NumberOfEdges.QuadPart
        );

        AssignedSizeInBytes = ALIGN_UP(
            RTL_ELEMENT_SIZE(GRAPH, Assigned) * NumberOfVertices.QuadPart,
            CACHE_LINE_SIZE
        );

    } else {

        OrderSizeInBytes = ALIGN_UP_YMMWORD(
            RTL_ELEMENT_SIZE(GRAPH, Order16) * NumberOfEdges.QuadPart
        );

        AssignedSizeInBytes = ALIGN_UP(
            RTL_ELEMENT_SIZE(GRAPH, Assigned16) * NumberOfVertices.QuadPart,
            CACHE_LINE_SIZE
        );

    }

    if (GraphImpl == 3) {
        if (!UseAssigned16) {
            PeeledVerticesSizeInBytes = ALIGN_UP_YMMWORD(
                RTL_ELEMENT_SIZE(GRAPH, PeeledVertices) *
                NumberOfEdges.QuadPart
            );
        } else {
            PeeledVerticesSizeInBytes = ALIGN_UP_YMMWORD(
                RTL_ELEMENT_SIZE(GRAPH, PeeledVertices16) *
                NumberOfEdges.QuadPart
            );
        }
    }

    //
    // Calculate the size required for the values array.  This is used as part
    // of verification, where we essentially do Insert(Key, Key) in combination
    // with bitmap tracking of assigned indices, which allows us to detect if
    // there are any colliding indices, and if so, what was the previous key
    // that mapped to the same index.
    //

    ValuesSizeInBytes = ALIGN_UP_YMMWORD(
        RTL_ELEMENT_SIZE(GRAPH, Values) * NumberOfVertices.QuadPart
    );

    //
    // Calculate the number of cache lines, pages and large pages covered by
    // the assigned array, plus the respective buffer sizes for each array in
    // the ASSIGNED_MEMORY_COVERAGE structure that captures counts.
    //
    // N.B. We don't use AssignedSizeInBytes here as it is subject to being
    //      aligned up to a YMMWORD boundary, and thus, may not represent the
    //      exact number of cache lines used strictly for vertices.
    //

    //
    // Element counts.
    //

    Info->AssignedArrayNumberOfPages = (ULONG)(
        BYTES_TO_PAGES(NumberOfVertices.QuadPart << AssignedShift)
    );

    Info->AssignedArrayNumberOfLargePages = (ULONG)(
        BYTES_TO_LARGE_PAGES(NumberOfVertices.QuadPart << AssignedShift)
    );

    Info->AssignedArrayNumberOfCacheLines = (ULONG)(
        BYTES_TO_CACHE_LINES(NumberOfVertices.QuadPart << AssignedShift)
    );

    GpuAssignedShift = UseTableAssigned16 ? ASSIGNED16_SHIFT : AssignedShift;

    Info->AssignedArrayNumberOfGpuSectors = (ULONG)(
        BYTES_TO_GPU_SECTORS(NumberOfVertices.QuadPart << GpuAssignedShift)
    );

    Info->AssignedArrayNumberOfGpuCacheLines = (ULONG)(
        BYTES_TO_GPU_CACHE_LINES(NumberOfVertices.QuadPart << GpuAssignedShift)
    );

    Info->SubsetHitsPerGpuSectorSizeInBytes = (
        UseSubsetCoverage ?
            ((ULONGLONG)Info->AssignedArrayNumberOfGpuSectors *
             sizeof(ULONG)) :
            0ULL
    );

    //
    // Capture the system allocation granularity.  This is used to align the
    // backing memory maps used for the table array.
    //

    GetSystemInfo(&SystemInfo);
    Info->AllocationGranularity = SystemInfo.dwAllocationGranularity;

    Info->EndpointLocalityScratchSizeInBytes = (
        (FindBestMemoryCoverage(Context) &&
         (Context->BestGraphShortlistCount ||
          DoesBestCoverageTypeRequireHostVertexPairs(Context->BestCoverageType)))
            ? GetEndpointLocalityScratchSizeInBytes(
                  (ULONG)BYTES_TO_CACHE_LINES(
                      NumberOfVertices.QuadPart << GpuAssignedShift
                  )
              )
            : 0ULL
    );

    if (Info->EndpointLocalityScratchSizeInBytes) {
        ULONG Shift;

        //
        // Model the intended output mapping.  The table allocation may
        // happen only after the winning graph has been selected.
        //

        if (TableCreateFlags.TryLargePagesForTableData ||
            Table->Flags.TableDataUsesLargePages) {
            Shift = LARGE_PAGE_SHIFT;
        } else {
            for (Shift = 12; Shift <= 16; Shift++) {
                if ((1u << Shift) == SystemInfo.dwPageSize) {
                    break;
                }
            }
            if (Shift > 16) {
                Shift = PAGE_SHIFT;
            }
        }
        Info->EndpointPageShift = Shift;
        if (Context->BestGraphShortlistCount) {
            ULONGLONG Bytes;
            ULONGLONG Stamps;

            //
            // One past the last overlapping window to see each line/page.
            //

            Bytes = NumberOfVertices.QuadPart << GpuAssignedShift;
            Stamps = BYTES_TO_CACHE_LINES(Bytes) + 1 + ((Bytes - 1) >> Shift);
            Info->EndpointLocalityScratchSizeInBytes +=
                ALIGN_UP(Stamps * sizeof(ULONG), YMMWORD_ALIGNMENT);
        }
        if (Context->KeysSubset) {
            Info->EndpointLocalityScratchSizeInBytes += ALIGN_UP(
                (ULONGLONG)Context->KeysSubset->NumberOfValues * sizeof(ULONG),
                YMMWORD_ALIGNMENT
            );
        }
    }

    //
    // Array sizes for the number of assigned per page, large page and cache
    // line.
    //

    if (!UseAssigned16) {

        Info->NumberOfAssignedPerPageSizeInBytes = (
            Info->AssignedArrayNumberOfPages *
            (UseSubsetCoverage ? sizeof(ULONG) : sizeof(ASSIGNED_PAGE_COUNT))
        );

        Info->NumberOfAssignedPerLargePageSizeInBytes = (
            Info->AssignedArrayNumberOfLargePages *
            RTL_ELEMENT_SIZE(ASSIGNED_MEMORY_COVERAGE,
                             NumberOfAssignedPerLargePage)
        );

        Info->NumberOfAssignedPerCacheLineSizeInBytes = (
            Info->AssignedArrayNumberOfCacheLines *
            (UseSubsetCoverage ? sizeof(ULONG) :
                                 sizeof(ASSIGNED_CACHE_LINE_COUNT))
        );

    } else {

        Info->NumberOfAssignedPerPageSizeInBytes = (
            Info->AssignedArrayNumberOfPages *
            RTL_ELEMENT_SIZE(ASSIGNED16_MEMORY_COVERAGE,
                             NumberOfAssignedPerPage)
        );

        Info->NumberOfAssignedPerLargePageSizeInBytes = (
            Info->AssignedArrayNumberOfLargePages *
            RTL_ELEMENT_SIZE(ASSIGNED16_MEMORY_COVERAGE,
                             NumberOfAssignedPerLargePage)
        );

        Info->NumberOfAssignedPerCacheLineSizeInBytes = (
            Info->AssignedArrayNumberOfCacheLines *
            RTL_ELEMENT_SIZE(ASSIGNED16_MEMORY_COVERAGE,
                             NumberOfAssignedPerCacheLine)
        );

    }

    //
    // Calculate the total size required for the underlying arrays, bitmap
    // buffers and assigned array counts, rounded up to the nearest page size.
    //

    AllocSize.QuadPart = ROUND_TO_PAGES(
        EdgesSizeInBytes +
        NextSizeInBytes +
        OrderSizeInBytes +
        FirstSizeInBytes +
        Vertices3SizeInBytes +
        AssignedSizeInBytes +
        VertexPairsSizeInBytes +
        ValuesSizeInBytes +
        PeeledVerticesSizeInBytes +

        Info->NumberOfAssignedPerPageSizeInBytes +
        Info->NumberOfAssignedPerLargePageSizeInBytes +
        Info->NumberOfAssignedPerCacheLineSizeInBytes +
        Info->SubsetHitsPerGpuSectorSizeInBytes +
        Info->EndpointLocalityScratchSizeInBytes +

        //
        // Begin bitmaps.
        //

        DeletedEdgesBitmapBufferSizeInBytes.QuadPart +
        VisitedVerticesBitmapBufferSizeInBytes.QuadPart +
        AssignedBitmapBufferSizeInBytes.QuadPart +
        IndexBitmapBufferSizeInBytes.QuadPart +

        //
        // End bitmaps.
        //

        //
        // Keep a dummy 0 at the end such that the last item above can use an
        // addition sign at the end of it, which minimizes the diff churn when
        // adding a new size element.
        //

        0

    );

    //
    // Capture the number of bitmaps here, where it's close to the lines above
    // that indicate how many bitmaps we're dealing with.  The number of bitmaps
    // accounted for above should match this number.  Visually confirm this any
    // time a new bitmap buffer is accounted for.
    //
    // N.B. We ASSERT() in InitializeGraph() if we detect a mismatch between
    //      Info->NumberOfBitmaps and a local counter incremented each time
    //      we initialize a bitmap.
    //

    NumberOfBitmaps = 4;

    //
    // Initialize the GRAPH_INFO structure with all the sizes captured earlier.
    // (We zero it first just to ensure any of the padding fields are cleared.)
    //

    Info->Context = Context;
    Info->AllocSize = AllocSize.QuadPart;
    Info->NumberOfBitmaps = NumberOfBitmaps;
    Info->SizeOfGraphStruct = sizeof(GRAPH);
    Info->EdgesSizeInBytes = EdgesSizeInBytes;
    Info->NextSizeInBytes = NextSizeInBytes;
    Info->OrderSizeInBytes = OrderSizeInBytes;
    Info->FirstSizeInBytes = FirstSizeInBytes;
    Info->Vertices3SizeInBytes = Vertices3SizeInBytes;
    Info->AssignedSizeInBytes = AssignedSizeInBytes;
    Info->VertexPairsSizeInBytes = VertexPairsSizeInBytes;
    Info->ValuesSizeInBytes = ValuesSizeInBytes;
    Info->PeeledVerticesSizeInBytes = PeeledVerticesSizeInBytes;

    Info->DeletedEdgesBitmapBufferSizeInBytes = (
        DeletedEdgesBitmapBufferSizeInBytes.QuadPart
    );

    Info->VisitedVerticesBitmapBufferSizeInBytes = (
        VisitedVerticesBitmapBufferSizeInBytes.QuadPart
    );

    Info->AssignedBitmapBufferSizeInBytes = (
        AssignedBitmapBufferSizeInBytes.QuadPart
    );

    Info->IndexBitmapBufferSizeInBytes = (
        IndexBitmapBufferSizeInBytes.QuadPart
    );

    //
    // Copy the dimensions over.
    //

    Dim = &Info->Dimensions;
    Dim->NumberOfEdges = NumberOfEdges.LowPart;
    Dim->TotalNumberOfEdges = TotalNumberOfEdges.LowPart;
    Dim->NumberOfVertices = NumberOfVertices.LowPart;

    Dim->NumberOfEdgesPowerOf2Exponent = (BYTE)(
        TrailingZeros64(RoundUpPowerOfTwo32(NumberOfEdges.LowPart))
    );

    Dim->NumberOfEdgesNextPowerOf2Exponent = (BYTE)(
        TrailingZeros64(RoundUpNextPowerOfTwo32(NumberOfEdges.LowPart))
    );

    Dim->NumberOfVerticesPowerOf2Exponent = (BYTE)(
        TrailingZeros64(RoundUpPowerOfTwo32(NumberOfVertices.LowPart))
    );

    Dim->NumberOfVerticesNextPowerOf2Exponent = (BYTE)(
        TrailingZeros64(RoundUpNextPowerOfTwo32(NumberOfVertices.LowPart))
    );

    //
    // Initialize the edge and vertex masks and the table data type.
    //

    if (UsingFastRange) {

        Info->EdgeMask = UseTableAssigned16 ? 0x0000ffffUL : 0xffffffffUL;
        Info->VertexMask = Table->Bank2Elements;

        Table->TableDataArrayType = UseTableAssigned16 ? ShortType : LongType;

    } else {

        ULONG_PTR EdgeValue;

        Info->EdgeMask = NumberOfEdges.LowPart - 1;
        Info->VertexMask = NumberOfVertices.LowPart - 1;

        NumberOfEdgeMaskBits = PopulationCount32(Info->EdgeMask);
        NumberOfVertexMaskBits = PopulationCount32(Info->VertexMask);

        //
        // Each mask must have as many bits set as the corresponding
        // power-of-two exponent recorded above.
        //

        if (NumberOfEdgeMaskBits != Dim->NumberOfEdgesPowerOf2Exponent) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(PrepareGraphInfoChm01_EdgeMaskPopcountMismatch, Result);
            goto Error;
        }

        if (NumberOfVertexMaskBits != Dim->NumberOfVerticesPowerOf2Exponent) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(PrepareGraphInfoChm01_VertexMaskPopcountMismatch, Result);
            goto Error;
        }

        //
        // Select a data type that can represent the edge count.
        //

        EdgeValue = (ULONG_PTR)1 << NumberOfEdgeMaskBits;
        Result = GetContainingType(Rtl, EdgeValue, &Table->TableDataArrayType);
        if (FAILED(Result)) {
            PH_ERROR(PrepareGraphInfoChm01_GetContainingType, Result);
            goto Error;
        }
    }

    Table->TableDataArrayTypeName = &TypeNames[Table->TableDataArrayType];
    Table->ValueType = LongType;
    Table->TableValuesArrayTypeName = &TypeNames[LongType];
    Table->KeysArrayTypeName = &TypeNames[LongType];
    Table->SeedTypeName = &TypeNames[LongType];
    Table->IndexTypeName = &TypeNames[LongType];
    Table->ValueTypeName = &TypeNames[Table->ValueType];
    Table->KeySizeTypeName = &TypeNames[Table->Keys->KeySizeType];
    Table->OriginalKeySizeTypeName =
        &TypeNames[Table->Keys->OriginalKeySizeType];

    //
    // Set the table dimensions, shifts, masks and folds for the hash and
    // mask routines.
    //
    // N.B. If you change these fields, you'll probably need to change something
    //      in LoadPerfectHashTableImplChm01() too.
    //

    Table->IndexModulus = NumberOfEdges.LowPart;
    Table->HashSize = NumberOfVertices.LowPart;
    Table->IndexSize = NumberOfEdges.LowPart;

    if (UsingFastRange) {
        Table->HashShift = 0;
        Table->IndexShift = 0;
        Table->IndexMask = UseTableAssigned16 ? 0x0000ffffUL : 0xffffffffUL;
        Table->HashFold = 0;
        Table->IndexFold = 0;
    } else if (UsingBipartite) {
        Table->HashModulus = NumberOfVertices.LowPart >> 1;
        Table->HashShift = 32 - Rtl->TrailingZeros32(Table->HashModulus);
        Table->IndexShift = 32 - Rtl->TrailingZeros32(Table->IndexSize);
        Table->HashMask = (Table->HashModulus - 1);
        Table->IndexMask = (Table->IndexSize - 1);
        Table->HashFold = Table->HashShift >> 3;
        Table->IndexFold = Table->IndexShift >> 3;
    } else {
        Table->HashModulus = NumberOfVertices.LowPart;
        Table->HashShift = 32 - Rtl->TrailingZeros32(Table->HashSize);
        Table->IndexShift = 32 - Rtl->TrailingZeros32(Table->IndexSize);
        Table->HashMask = (Table->HashSize - 1);
        Table->IndexMask = (Table->IndexSize - 1);
        Table->HashFold = Table->HashShift >> 3;
        Table->IndexFold = Table->IndexShift >> 3;
    }

    //
    // Fill out the in-memory representation of the on-disk table/graph info.
    // This is a smaller subset of data needed in order to load a previously
    // solved graph as a perfect hash table.  The data will eventually be
    // written into the NTFS stream :Info.
    //

    ZeroStructPointerInline(GraphInfoOnDisk);
    TableInfoOnDisk->Magic.LowPart = TABLE_INFO_ON_DISK_MAGIC_LOWPART;
    TableInfoOnDisk->Magic.HighPart = TABLE_INFO_ON_DISK_MAGIC_HIGHPART;
    TableInfoOnDisk->SizeOfStruct = sizeof(*GraphInfoOnDisk);
    TableInfoOnDisk->Flags.AsULong = 0;
    TableInfoOnDisk->Flags.UsingAssigned16 = (UseTableAssigned16 != FALSE);
    TableInfoOnDisk->Flags.UsingBipartite = (UsingBipartite != FALSE);
    TableInfoOnDisk->Flags.UsingFastRange = (UsingFastRange != FALSE);
    TableInfoOnDisk->Flags.UsingCacheSkew = Table->State.UsingCacheSkew;
    TableInfoOnDisk->Flags.UsingAsymmetricBipartite =
        Table->State.UsingAsymmetricBipartite;
    TableInfoOnDisk->Flags.CuratedHashSetV2 = TRUE;
    TableInfoOnDisk->Concurrency = Context->MaximumConcurrency;
    TableInfoOnDisk->AlgorithmId = Context->AlgorithmId;
    TableInfoOnDisk->MaskFunctionId = Context->MaskFunctionId;
    TableInfoOnDisk->HashFunctionId = Context->HashFunctionId;
    TableInfoOnDisk->KeySizeInBytes = Table->Keys->KeySizeInBytes;
    TableInfoOnDisk->OriginalKeySizeInBytes = (
        Table->Keys->OriginalKeySizeInBytes
    );
    TableInfoOnDisk->HashSize = Table->HashSize;
    TableInfoOnDisk->IndexSize = Table->IndexSize;
    TableInfoOnDisk->HashShift = Table->HashShift;
    TableInfoOnDisk->IndexShift = Table->IndexShift;
    TableInfoOnDisk->HashMask = Table->HashMask;
    TableInfoOnDisk->IndexMask = Table->IndexMask;
    TableInfoOnDisk->HashFold = Table->HashFold;
    TableInfoOnDisk->IndexFold = Table->IndexFold;
    TableInfoOnDisk->HashModulus = Table->HashModulus;
    TableInfoOnDisk->IndexModulus = Table->IndexModulus;
    TableInfoOnDisk->TableDataArrayType = Table->TableDataArrayType;
    TableInfoOnDisk->NumberOfKeys.QuadPart = (
        Table->Keys->NumberOfKeys.QuadPart
    );
    TableInfoOnDisk->NumberOfSeeds = (
        HashRoutineNumberOfSeeds[Table->HashFunctionId]
    );
    TableInfoOnDisk->AssignedElementSizeInBytes = UseTableAssigned16 ? 2 : 4;

    //
    // This will change based on masking type and whether or not the caller
    // has provided a value for NumberOfTableElements.  For now, keep it as
    // the number of vertices.
    //

    TableInfoOnDisk->NumberOfTableElements.QuadPart = (
        NumberOfVertices.QuadPart
    );

    //
    // Dimensions has ULONG alignment. CopyInline assumes DWORD64 alignment.
    //

    GraphInfoOnDisk->Dimensions = *Dim;

    //
    // Capture ratios.
    //

    Table->KeysToEdgesRatio = UsingFastRange
        ? 1.0
        : Table->Keys->KeysToEdgesRatio;

    Table->KeysToVerticesRatio = (DOUBLE)(
        ((DOUBLE)Table->Keys->NumberOfKeys.QuadPart) /
        ((DOUBLE)NumberOfVertices.QuadPart)
    );

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}


//
// Prepare writes into a private sibling of the destination. In particular,
// a cached table size can make the first attempt target the last good pair.
// Never open those files for writing before a new solve has succeeded.
//

static
HRESULT
CreateBinaryStagingDirectory(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PPERFECT_HASH_DIRECTORY Directory
    )
{
    ULONG Index;
    BYTE Random[16];
    HRESULT Result;
    WCHAR Buffer[] = L"PhStage_0000000000000000";
    UNICODE_STRING Name = RTL_CONSTANT_STRING(Buffer);
    PPERFECT_HASH_PATH Path = NULL;

    //
    // Use OS randomness so a retry in a new process cannot replay the
    // same staging name. Keep this independent of the solver's RNG.
    //

#ifdef PH_WINDOWS
    Result = RtlGenerateRandomBytes(Table->Rtl, sizeof(Random), Random);
    if (FAILED(Result)) {
        return Result;
    }
#else
    {
        INT File;
        ssize_t Count;
        SIZE_T Offset = 0;

        File = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
        if (File == -1) {
            SetLastError(errno);
            return PH_E_FAILED_TO_GENERATE_RANDOM_BYTES;
        }
        while (Offset < sizeof(Random)) {
            Count = read(File, Random + Offset, sizeof(Random) - Offset);
            if (Count == -1 && errno == EINTR) {
                continue;
            }
            if (Count <= 0) {
                SetLastError(Count == 0 ? EIO : errno);
                close(File);
                return PH_E_FAILED_TO_GENERATE_RANDOM_BYTES;
            }
            Offset += (SIZE_T)Count;
        }
        close(File);
    }
#endif

    for (Index = 0; Index < ARRAYSIZE(Random); Index++) {
        Buffer[8 + Index] = (WCHAR)(L'A' + (Random[Index] & 15));
    }

    Result = Table->Vtbl->CreateInstance(Table,
                                         NULL,
                                         &IID_PERFECT_HASH_PATH,
                                         (PVOID *)&Path);
    if (FAILED(Result)) {
        return Result;
    }

    Result = Path->Vtbl->Create(Path,
                                Table->OutputPath,
                                NULL,
                                NULL,
                                &Name,
                                NULL,
                                NULL,
                                NULL,
                                NULL,
                                NULL);
    if (SUCCEEDED(Result)) {
        Result = Directory->Vtbl->Create(Directory, Path, NULL);
        if (FAILED(Result)) {
            if (DirectoryWasCreatedByUs(Directory)) {
                ULONG Error = GetLastError();

                RemoveDirectoryW(Path->FullPath.Buffer);
                SetLastError(Error);
            }
        } else if (!DirectoryWasCreatedByUs(Directory)) {
            //
            // Never reuse a directory that predates this create.
            //

            Result = PH_E_SYSTEM_CALL_FAILED;
        }
    }

    RELEASE(Path);
    return Result;
}

PREPARE_TABLE_OUTPUT_DIRECTORY PrepareTableOutputDirectory;

_Use_decl_annotations_
HRESULT
PrepareTableOutputDirectory(
    PPERFECT_HASH_TABLE Table
    )
{
    HRESULT Result = S_OK;
    ULONG NumberOfResizeEvents;
    ULARGE_INTEGER NumberOfTableElements;
    PPERFECT_HASH_CONTEXT Context;
    PPERFECT_HASH_PATH OutputPath = NULL;
    PPERFECT_HASH_DIRECTORY OutputDir = NULL;
    PPERFECT_HASH_DIRECTORY BaseOutputDirectory;
    PCUNICODE_STRING BaseOutputDirectoryPath;
    PCUNICODE_STRING DirectorySuffix = NULL;
    const UNICODE_STRING Native64 = RTL_CONSTANT_STRING(L"Native64");
    const UNICODE_STRING EmptyString = { 0 };

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    //
    // Array loads have neither an input path nor retained file keys.
    // They are supported by the in-memory path only.
    //

    if (!Table->Keys->File || !Table->Keys->OriginalKeyArrayBaseAddress) {
        return PH_E_INVALID_TABLE_CREATE_FLAGS;
    }

    //
    // Invariant check: if Table->OutputDirectory is set, ensure the table
    // requires renames after table resize events.
    //

    if (Table->OutputDirectory) {
        if (!TableResizeRequiresRename(Table)) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(PrepareTableOutputDirectory_NoRenameRequired, Result);
            goto Error;
        }
    }

    //
    // Initialize aliases.
    //

    Context = Table->Context;
    BaseOutputDirectory = Context->BaseOutputDirectory;
    BaseOutputDirectoryPath = &BaseOutputDirectory->Path->FullPath;
    NumberOfResizeEvents = (ULONG)Context->NumberOfTableResizeEvents;
    NumberOfTableElements.QuadPart = (
        Table->TableInfoOnDisk->NumberOfTableElements.QuadPart
    );

    //
    // Native tables skip several generators. Keep them separate from
    // projected tables so an earlier Python, Rust, CUDA or C++ header
    // cannot appear to describe the new keys. The additional directory
    // suffix is excluded from the table name used by the build files.
    //

    if (Table->Keys->KeySizeInBytes == sizeof(ULONGLONG)) {
        DirectorySuffix = &Native64;
    }

    Result = PerfectHashTableCreatePath(Table,
                                        Table->Keys->File->Path,
                                        &NumberOfResizeEvents,
                                        &NumberOfTableElements,
                                        Table->AlgorithmId,
                                        Table->HashFunctionId,
                                        Table->MaskFunctionId,
                                        BaseOutputDirectoryPath,
                                        NULL,           // NewBaseName
                                        DirectorySuffix,
                                        &EmptyString,   // NewExtension
                                        NULL,           // NewStreamName
                                        &OutputPath,
                                        NULL);

    if (FAILED(Result)) {
        PH_ERROR(PrepareTableOutputDirectory_CreatePath, Result);
        goto Error;
    }

    ASSERT(IsValidUnicodeString(&OutputPath->FullPath));

    //
    // Release the existing output path, if applicable.  (This will already
    // have a value if we're being called for the second or more time due to
    // a resize event.)
    //

    RELEASE(Table->OutputPath);

    Table->OutputPath = OutputPath;

#if !defined(PH_WINDOWS) && defined(PATH_MAX)
    //
    // A directory rename only checks the directory name. The staged pair
    // can fit even when the published path to <name>.pht1:Info would
    // exceed the limit. Include the slash, dot, colon and terminating NUL.
    //

    if (Table->TableCreateFlags.BinaryOnly) {
        SIZE_T Length = (OutputPath->FullPath.Length +
                         OutputPath->BaseName.Length) / sizeof(WCHAR);

        if (Length + sizeof("/.pht1:Info") > PATH_MAX) {
            Result = PH_E_STRING_BUFFER_OVERFLOW;
            goto Error;
        }
    }
#endif

    //
    // Either create a new directory instance if this is our first pass, or
    // schedule a rename if not.
    //

    if (!Table->OutputDirectory) {

        PERFECT_HASH_DIRECTORY_CREATE_FLAGS DirectoryCreateFlags = { 0 };

        //
        // No output directory has been set; this is the first attempt at
        // trying to solve the graph.  Create a new directory instance, then
        // issue a Create() call against the output path we constructed above.
        //

        Result = Table->Vtbl->CreateInstance(Table,
                                             NULL,
                                             &IID_PERFECT_HASH_DIRECTORY,
                                             (PVOID *)&OutputDir);

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashDirectoryCreateInstance, Result);
            goto Error;
        }

        if (Table->TableCreateFlags.BinaryOnly) {
            Result = CreateBinaryStagingDirectory(Table, OutputDir);
        } else {
            Result = OutputDir->Vtbl->Create(OutputDir,
                                             OutputPath,
                                             &DirectoryCreateFlags);
        }

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashDirectoryCreate, Result);
            RELEASE(OutputDir);
            goto Error;
        }

        //
        // Directory creation was successful.
        //

        Table->OutputDirectory = OutputDir;

    } else if (!Table->TableCreateFlags.BinaryOnly) {

        //
        // Directory already exists; a resize event must have occurred.
        // Schedule a rename of the directory to the output path constructed
        // above.
        //

        OutputDir = Table->OutputDirectory;
        Result = OutputDir->Vtbl->ScheduleRename(OutputDir, OutputPath);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashDirectoryScheduleRename, Result);
            goto Error;
        }

    }

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

_Use_decl_annotations_
HRESULT
LoadPerfectHashTableImplChm01(
    PPERFECT_HASH_TABLE Table
    )
/*++

Routine Description:

    Loads a previously created perfect hash table.

Arguments:

    Table - Supplies a pointer to a partially-initialized PERFECT_HASH_TABLE
        structure.

Return Value:

    S_OK - Table was loaded successfully.

--*/
{
    PTABLE_INFO_ON_DISK OnDisk;

    OnDisk = Table->TableInfoOnDisk;

    Table->HashSize = OnDisk->HashSize;
    Table->IndexSize = OnDisk->IndexSize;
    Table->HashShift = OnDisk->HashShift;
    Table->IndexShift = OnDisk->IndexShift;
    Table->HashMask = OnDisk->HashMask;
    Table->IndexMask = OnDisk->IndexMask;
    Table->HashFold = OnDisk->HashFold;
    Table->IndexFold = OnDisk->IndexFold;
    Table->HashModulus = OnDisk->HashModulus;
    Table->IndexModulus = OnDisk->IndexModulus;

    return S_OK;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
