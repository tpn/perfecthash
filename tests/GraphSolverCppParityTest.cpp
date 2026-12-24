/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphSolverCppParityTest.cpp

Abstract:

    Compare scalar graph hash dispatch to the C hash routines.  Check
    exact peel order and assigned values as a packed hub reaches degree
    256, including promotion on the final edge of the input.

--*/

#ifndef EXTERN_C_BEGIN
#define EXTERN_C_BEGIN extern "C" {
#define EXTERN_C_END }
#endif

EXTERN_C_BEGIN
#include "stdafx.h"

extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;
extern GRAPH_ADD_KEYS GraphAddKeys3;
extern GRAPH_ADD_KEYS GraphAddKeys16;
extern GRAPH_ADD_KEYS GraphHashKeysThenAdd3;
extern GRAPH_ADD_KEYS GraphHashKeysThenAdd16;
extern GRAPH_ADD_EDGE GraphAddEdge3;
extern GRAPH_IS_ACYCLIC GraphPeelWithCycles3;
extern GRAPH_ASSIGN GraphAssignWithCycles3;
extern GRAPH_IS_ACYCLIC GraphIsAcyclic3;
extern GRAPH_ASSIGN GraphAssign3;
extern GRAPH_ASSIGN GraphAssign16;
EXTERN_C_END

#include <stdio.h>
#include <string.h>

namespace {

static GRAPH Graph;
static GRAPH_INFO Info;
static PERFECT_HASH_TABLE Table;
static PERFECT_HASH_KEYS Input;
static PERFECT_HASH_CONTEXT Context;

constexpr ULONG Vertices = 1024;

#ifdef PH_WINDOWS
//
// GraphAssign zeroes the assignment array via the context's RTL on Windows.
//

static
VOID
NTAPI
FillBytes(
    _Out_writes_bytes_all_(Length) PVOID Destination,
    _In_ ULONG_PTR Length,
    _In_ BYTE Fill
    )
{
    memset(Destination, Fill, Length);
}
#endif

static
ULONG
NTAPI
CountBits(
    _In_ PRTL_BITMAP Bitmap
    )
{
    ULONG Count = 0;
    ULONG Index;

    for (Index = 0; Index < Bitmap->SizeOfBitMap; Index++) {
        Count += (Bitmap->Buffer[Index >> 5] >> (Index & 31)) & 1u;
    }
    return Count;
}

static
VOID
PrepareGraph(
    _In_ bool Use16
    )
{
    static RTL Rtl;

#ifdef PH_WINDOWS
    Rtl.RtlFillMemory = FillBytes;
#endif
    Rtl.RtlNumberOfSetBits = CountBits;
    Context.Rtl = &Rtl;
    memset(&Graph, 0, sizeof(Graph));
    memset(&Table, 0, sizeof(Table));
    Context.Table = &Table;
    Table.Context = &Context;
    Context.Frequency.QuadPart = 1000000;
    Info.Context = &Context;
    Graph.Context = &Context;
    Graph.Info = &Info;
    Graph.KeysFileName = L"<parity>";
    Graph.Impl = 3;
    Graph.NumberOfVertices = Vertices;
    Graph.Flags.UsingAssigned16 = Use16;
    Graph.Vtbl = &Graph.Interface;
    Graph.Vtbl->HashKeys = Use16 ? GraphHashKeys16 : GraphHashKeys;
    Table.AlgorithmId = PerfectHashChm01AlgorithmId;
    Table.State.UsingAssigned16 = Use16;
}

static
bool
CheckPackedLimit(
    VOID
    )
{
    PrepareGraph(false);
    Graph.NumberOfKeys = 1u << 24;
    if (GraphUsePackedVertices3(&Graph, &Table)) {
        return false;
    }
    Graph.NumberOfKeys--;
    if (!GraphUsePackedVertices3(&Graph, &Table)) {
        return false;
    }
    Table.AlgorithmId = PerfectHashChm02AlgorithmId;
    return !GraphUsePackedVertices3(&Graph, &Table);
}

static
bool
CheckHashPairs(
    _In_ bool Use16,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashId,
    _In_ bool Bipartite,
    _In_ bool FastRange
    )
{
    constexpr ULONG Count = 32;
    KEY Keys[Count];
    VERTEX_PAIR Pairs[Count] = {};
    VERTEX16_PAIR Pairs16[Count] = {};
    ULONG Index;

    PrepareGraph(Use16);
    Table.HashFunctionId = HashId;
    Table.State.UsingBipartite = Bipartite;
    Table.State.UsingFastRange = FastRange;
    if (FastRange) {
        Table.Bank1Elements = 320;
        Table.Bank2Elements = 704;
    } else {
        Table.Bank1Elements = Bipartite ? 512 : 1024;
        Table.HashMask = Table.Bank1Elements - 1;
    }
    Graph.Seed1 = 0x9e3779b1u;
    Graph.Seed2 = 0x85ebca77u;
    Graph.Seed3 = (13u << 16) | (7u << 8) | (Bipartite ? 23u : 22u);
    Graph.Seed4 = 0x27d4eb2fu;
    Graph.Seed5 = 0xc2b2ae3du;
    if (Use16) {
        Graph.Vertex16Pairs = Pairs16;
    } else {
        Graph.VertexPairs = Pairs;
    }
    Graph.NumberOfKeys = Count;
    for (Index = 0; Index < Count; Index++) {
        Keys[Index] = (Index + 1) * 0xdecafbadu;
    }
    if (Graph.Vtbl->HashKeys(&Graph, Count, Keys) != S_OK) {
        return false;
    }
    for (Index = 0; Index < Count; Index++) {
        if (Use16) {
            if (Pairs16[Index].AsULong != PhChm01HashPair16(
                    &Table, Keys[Index], Graph.Seeds, (USHORT)Table.HashMask)) {
                return false;
            }
        } else if (Pairs[Index].AsULongLong != PhChm01HashPair32(
                       &Table, Keys[Index], Graph.Seeds, Table.HashMask)) {
            return false;
        }
    }
    if (FastRange) {

        //
        // The disjoint-bank shortcut requires two nonempty ranges.
        // With empty banks both endpoints map to zero.
        //

        Table.Bank1Elements = 0;
        Table.Bank2Elements = 0;
        if (Graph.Vtbl->HashKeys(&Graph, Count, Keys) !=
            PH_E_GRAPH_VERTEX_COLLISION_FAILURE) {
            return false;
        }
    }
    return true;
}

static
REFIID
InterfaceId(
    _In_ const GUID &Id
    )
{
#ifdef PH_WINDOWS
    return Id;
#else
    return &Id;
#endif
}

//
// Graph creation precedes file preparation. The invalid inputs must
// fail here, before Chm01 calls SetInfo on the first worker graph.
//

static
HRESULT
TryCreateGraph(
    _In_opt_ PPERFECT_HASH_TABLE ActiveTable = &Table
    )
{
    HRESULT Result;
    PERFECT_HASH_TLS_CONTEXT Local;
    PERFECT_HASH_TLS_CONTEXT Saved;
    PPERFECT_HASH_TLS_CONTEXT Tls;
    PICLASSFACTORY Factory = nullptr;
    PGRAPH Instance = nullptr;

    Result = PerfectHashDllGetClassObject(
        InterfaceId(CLSID_PERFECT_HASH),
        InterfaceId(IID_PERFECT_HASH_ICLASSFACTORY),
        PPV(&Factory)
    );
    if (FAILED(Result)) {
        return Result;
    }

    Tls = PerfectHashTlsGetOrSetContext(&Local);
    Saved = *Tls;
    Tls->Table = ActiveTable;
    Tls->TableCreateFlags = Table.TableCreateFlags;
    Result = Factory->Vtbl->CreateInstance(
        Factory,
        nullptr,
        InterfaceId(IID_PERFECT_HASH_GRAPH),
        PPV(&Instance)
    );
    *Tls = Saved;
    PerfectHashTlsClearContextIfActive(&Local);
    if (Instance) {
        Instance->Vtbl->Release(Instance);
    }
    Factory->Vtbl->Release(Factory);
    return Result;
}

static
bool
CheckOriginalHashMode(
    VOID
    )
{
    PrepareGraph(false);
    if (TryCreateGraph(nullptr) != E_UNEXPECTED) {
        return false;
    }
    Table.TableCreateFlags.UseOriginalSeededHashRoutines = TRUE;
    Table.GraphImpl = DEFAULT_GRAPH_IMPL_VERSION;
    if (TryCreateGraph() != PH_E_INVALID_GRAPH_IMPL) {
        return false;
    }
    Table.GraphImpl = 2;
    if (TryCreateGraph() != PH_E_INVALID_GRAPH_IMPL ||
        GraphSetInfo(&Graph, &Info) != PH_E_INVALID_GRAPH_IMPL) {
        return false;
    }
    Table.GraphImpl = 1;
    return TryCreateGraph() == S_OK;
}

static
bool
CheckSubsetInput(
    VOID
    )
{
    constexpr HRESULT Invalid =
        PH_E_INVALID_TABLE_CREATE_PARAMETERS_FOR_FIND_BEST_GRAPH;
    KEYS_SUBSET Subset = {};
    ULONG Probe = 0;
    bool Success;

    PrepareGraph(false);
    Table.GraphImpl = DEFAULT_GRAPH_IMPL_VERSION;
    Context.State.BestMemoryCoverageForKeysSubset = TRUE;
    Context.KeysSubset = &Subset;
    Subset.NumberOfValues = 1;
    Success = TryCreateGraph() == Invalid;

    Subset.Values = &Probe;
    Subset.NumberOfValues = 0x80000000u;
    Success = Success && TryCreateGraph() == Invalid;
    Subset.NumberOfValues = 0;
    Success = Success && TryCreateGraph() == Invalid;
    Subset.NumberOfValues = 1;
    Subset.ValueSizeInBytes = 1;
    Success = Success && TryCreateGraph() == Invalid;
    Subset.ValueSizeInBytes = sizeof(Probe);
    Success = Success && TryCreateGraph() == S_OK;

    //
    // A pooled graph accepts a valid request, then gets a new subset
    // through SetInfo without repeating the factory call.
    //

    Success = Success && GraphSetInfo(&Graph, &Info) == S_OK;
    Subset.Values = nullptr;
    Success = Success && GraphSetInfo(&Graph, &Info) == Invalid;
    Context.State.BestMemoryCoverageForKeysSubset = FALSE;
    Context.KeysSubset = nullptr;
    return Success;
}

static
bool
CheckCoincidentProbe(
    VOID
    )
{
    static PERFECT_HASH_TABLE_VTBL Vtbl;
    KEYS_SUBSET Subset = {};
    ULONG Probe = 0;
    ULONG LineHits = 0;
    ULONG PageHits = 0;
    ULONG LargePageHits = 0;
    PASSIGNED_MEMORY_COVERAGE Coverage;

    //
    // Zero is a valid nonmember. Both reads touch vertex zero.
    //

    PrepareGraph(false);
    Table.HashFunctionId = PerfectHashHashMultiplyShiftRFunctionId;
    Table.HashMask = Vertices - 1;
    Table.Vtbl = &Vtbl;
    Vtbl.SeededHash = PerfectHashTableSeededHashMultiplyShiftR;
    Vtbl.MaskHash = PerfectHashTableMaskHashAnd;
    Graph.Seed1 = 1;
    Graph.Seed2 = 3;
    Graph.Seed3 = 31u << 8;
    Graph.NumberOfSeeds = 3;
    Subset.Values = &Probe;
    Subset.NumberOfValues = 1;
    Context.KeysSubset = &Subset;
    Coverage = &Graph.AssignedMemoryCoverage;
    Coverage->TotalNumberOfPages = 1;
    Coverage->TotalNumberOfLargePages = 1;
    Coverage->TotalNumberOfCacheLines = 1;
    Coverage->SubsetHitsPerCacheLine = &LineHits;
    Coverage->SubsetHitsPerPage = &PageHits;
    Coverage->NumberOfAssignedPerLargePage = &LargePageHits;

    GraphCalculateAssignedMemoryCoverageForKeysSubset(&Graph);
    Context.KeysSubset = nullptr;
    return LineHits == 2 && PageHits == 2 && LargePageHits == 2 &&
           Coverage->NumberOfUsedCacheLines == 1 &&
           Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine == 1;
}

template<typename Element>
static
bool
CheckBadAssignments(
    _Inout_ Element *Assigned,
    _In_ PGRAPH_VERIFY Verify
    )
{
    Element First = Assigned[1];

    //
    // Swapping two leaves preserves uniqueness but changes both ordinals.
    //

    Assigned[1] = Assigned[2];
    Assigned[2] = First;
    if (Verify(&Graph) != PH_E_TABLE_VERIFICATION_FAILED) {
        return false;
    }

    //
    // Map a single key to (0, 512). The bad sum is outside the bitmap.
    //

    Graph.NumberOfKeys = 1;
    Table.State.UsingBipartite = TRUE;
    Table.State.UsingFastRange = TRUE;
    Table.Bank1Elements = Vertices / 2;
    Table.Bank2Elements = Vertices / 2;
    Table.IndexMask = ~0u;
    Graph.Seed1 = 0;
    Graph.Seed2 = 0;
    Assigned[0] = (Element)Vertices;
    Assigned[Vertices / 2] = 0;
    return Verify(&Graph) == PH_E_TABLE_VERIFICATION_FAILED;
}

//
// Peel edge 6 from a triangle (0, 1, 3) beside a square (2, 4, 7, 5).
// Corrupt the second component to check rollback after the first closes.
// The scratch buffers have exactly one live entry outside the core.
//

static
bool
CheckCycleScratch(
    _In_ bool Packed,
    _In_ bool Promoted
    )
{
    constexpr VERTEX First[] =  { 0, 1, 3, 2, 4, 6, 7, 5 };
    constexpr VERTEX Second[] = { 1, 2, 4, 0, 5, 3, 0, 6 };
    constexpr ULONG Count = ARRAYSIZE(First);
    VERTEX_PAIR Pairs[Count];
    VERTEX3 State[Count] = {};
    VERTEX3 Saved[Count];
    VERTEX Leaves[Count];
    LONG Order[Count];
    ASSIGNED Values[Count];
    ULONG Edge;
    ULONG Trial;

    PrepareGraph(false);
    Graph.NumberOfKeys = Count;
    Graph.NumberOfVertices = Count;
    Graph.VertexPairs = Pairs;
    Graph.Vertices3 = State;
    Graph.PeeledVertices = Leaves;
    Graph.Order = Order;
    Graph.Assigned = Values;
    Graph.Flags.UsingPackedVertices3 = Packed;
    Graph.Flags.AttemptPromotedVertices3 = Promoted;
    Graph.Attempt = 8;
    Info.AssignedSizeInBytes = sizeof(Values);
    Table.IndexMask = Count - 1;
    for (Edge = 0; Edge < Count; ++Edge) {
        Pairs[Edge].Vertex1 = First[Edge];
        Pairs[Edge].Vertex2 = Second[Edge];
        if (Edge != 6) {
            GraphAddEdge3(&Graph, Edge, First[Edge], Second[Edge]);
        }
    }

    //
    // Exercise zero, out-of-range and nonincident XORs, then a loop.
    // Each rejection must preserve the post-peel graph and tree suffix.
    //

    for (Trial = 0; Trial < 5; ++Trial) {
        constexpr ULONG Incident[] = { 0, 16, 2, 7, 7 };
        HRESULT Result;

        Graph.Flags.Vertices3Dirty = TRUE;
        Graph.Flags.Shrinking = FALSE;
        Graph.DeletedEdgeCount = 0;
        if (Packed && !Promoted) {
            Graph.PackedVertices3[3] = (2u << 24) | Incident[Trial];
        } else {
            State[3].Edges = Incident[Trial];
        }
        Pairs[5].Vertex1 = (Trial == 3 ? 3 : First[5]);
        memcpy(Saved, State, sizeof(State));
        GraphAddEdge3(&Graph, 6, 7, 0);
        Result = GraphPeelWithCycles3(&Graph);
        if (Graph.OrderIndex != 7 || Graph.DeletedEdgeCount != 1 ||
            Leaves[7] != 7 || Order[7] != 6 || Graph.Flags.IsAcyclic) {
            return false;
        }
        if (Trial < 4) {
            if (Result != PH_E_GRAPH_CYCLIC_FAILURE ||
                !Graph.Flags.Vertices3Dirty ||
                memcmp(Saved, State, sizeof(State))) {
                return false;
            }
        } else if (Result != S_OK || Graph.Flags.Vertices3Dirty ||
                   GraphAssignWithCycles3(&Graph) != S_OK) {
            return false;
        }
    }

    for (Edge = 0; Edge < Count; ++Edge) {
        if (((Values[First[Edge]] + Values[Second[Edge]]) & 7u) != Edge ||
            State[Edge].Combined.AsULongLong != 0) {
            return false;
        }
    }
    return Values[0] == 1 && Values[3] == 0;
}

static
bool
CheckStar(
    _In_ bool Use16,
    _In_ bool HashFirst,
    _In_ ULONG Count
    )
{
    constexpr ULONG Capacity = 257;
    KEY Keys[Capacity];
    ULONGLONG Visited[Vertices / 64] = {};
    ULONGLONG Bitmap[512 / 64] = {};
    PGRAPH_VERIFY Verify = Use16 ? GraphVerify16 : GraphVerify;
    ULONG Index;
    ULONG Pass;
    PGRAPH_ADD_KEYS Add;
    PGRAPH_ASSIGN Assign;
    PGRAPH_IS_ACYCLIC Peel;

    //
    // Each key K maps to (K, 0). Start with the hub packed on Chm01
    // and check promotion at degree 256 against the native 16-bit path.
    //

    PrepareGraph(Use16);
    Graph.NumberOfKeys = Count;
    Graph.Flags.UsingPackedVertices3 = GraphUsePackedVertices3(&Graph, &Table);
    Graph.VisitedVerticesBitmap.Buffer = (PULONG)Visited;
    Graph.VisitedVerticesBitmap.SizeOfBitMap = Vertices;
    Graph.Seed1 = 1;
    Graph.Seed2 = 1;
    Graph.Seed3 = 31u << 8;
    Table.HashFunctionId = PerfectHashHashMultiplyShiftRFunctionId;
    Table.HashMask = Vertices - 1;
    Table.IndexMask = 511;
    Graph.AssignedBitmap.Buffer = (PULONG)Bitmap;
    Graph.AssignedBitmap.SizeOfBitMap = Table.IndexMask + 1;
    Info.AssignedBitmapBufferSizeInBytes = sizeof(Bitmap);
    Input.KeyArrayBaseAddress = Keys;
    Table.Keys = &Input;
    for (Index = 0; Index < Count; Index++) {
        Keys[Index] = Index + 1;
    }
    if (Use16) {
        static VERTEX16_PAIR Pairs[Capacity];
        static VERTEX163 State[Vertices];
        static VERTEX16 Leaves[Capacity];
        static SHORT Order[Capacity];
        static ASSIGNED16 Assigned[Vertices];

        Graph.Vertex16Pairs = Pairs;
        Graph.Vertices163 = State;
        Graph.PeeledVertices16 = Leaves;
        Graph.Order16 = Order;
        Graph.Assigned16 = Assigned;
        Info.AssignedSizeInBytes = sizeof(Assigned);
        memset(State, 0, sizeof(State));
        Add = HashFirst ? GraphHashKeysThenAdd16 : GraphAddKeys16;
        Assign = GraphAssign16;
        Peel = GraphIsAcyclic16;
    } else {
        static VERTEX_PAIR Pairs[Capacity];
        static VERTEX3 State[Vertices];
        static VERTEX Leaves[Capacity];
        static LONG Order[Capacity];
        static ASSIGNED Assigned[Vertices];

        Graph.VertexPairs = Pairs;
        Graph.Vertices3 = State;
        Graph.PeeledVertices = Leaves;
        Graph.Order = Order;
        Graph.Assigned = Assigned;
        Info.AssignedSizeInBytes = sizeof(Assigned);
        memset(State, 0, sizeof(State));
        Add = HashFirst ? GraphHashKeysThenAdd3 : GraphAddKeys3;
        Assign = GraphAssign3;
        Peel = GraphIsAcyclic3;
    }

    //
    // A self-loop after three good edges must permit immediate reuse.
    //

    Keys[3] = 0;
    if (Add(&Graph, Count, Keys) != PH_E_GRAPH_VERTEX_COLLISION_FAILURE ||
        Graph.Flags.Vertices3Dirty) {
        return false;
    }
    Keys[3] = 4;
    if (Add(&Graph, Count, Keys) != S_OK ||
        !Graph.Flags.Vertices3Dirty ||
        Graph.Flags.UsingPackedVertices3 != !Use16 ||
        Graph.Flags.AttemptPromotedVertices3 != (!Use16 && Count >= 256) ||
        Peel(&Graph) != S_OK || Graph.Flags.Vertices3Dirty ||
        Graph.DeletedEdgeCount != Count) {
        return false;
    }

    //
    // Ascending leaves peel first, then the hub peels the last edge.
    // Reverse assignment gives the hub Count-1. With no saved leaves,
    // the visited bitmap path starts with the other endpoint instead.
    //

    for (Index = 0; Index < Count; Index++) {
        LONG Recorded = Use16 ? Graph.Order16[Index] : Graph.Order[Index];

        if ((ULONG)Recorded != Count - Index - 1) {
            return false;
        }
    }
    for (Pass = 0; Pass < 2; Pass++) {
        ULONG Hub = Pass ? 0 : Count - 1;

        if (Pass) {
            if (Use16) {
                Graph.PeeledVertices16 = nullptr;
            } else {
                Graph.PeeledVertices = nullptr;
            }
        }
        if (Assign(&Graph) != S_OK || Verify(&Graph) != S_OK) {
            return false;
        }

        //
        // Repeat a key, then verify the original input again. Each pass
        // must clear the bitmap left by the previous verification.
        //

        Keys[0] = Keys[1];
        if (Verify(&Graph) !=
            PH_E_COLLISIONS_ENCOUNTERED_DURING_GRAPH_VERIFICATION) {
            return false;
        }
        Keys[0] = 1;
        if (Verify(&Graph) != S_OK) {
            return false;
        }
        for (Index = 0; Index < Vertices; Index++) {
            ULONG Actual = Use16 ? Graph.Assigned16[Index] :
                                   Graph.Assigned[Index];
            ULONG Expected = Index == 0 ? Hub :
                             Index <= Count ? (Index - 1 - Hub) & 511u : 0;
            if (Actual != Expected) {
                return false;
            }
        }
    }
    return Use16 ? CheckBadAssignments(Graph.Assigned16, Verify) :
                   CheckBadAssignments(Graph.Assigned, Verify);
}

}

INT
main(
    VOID
    )
{
#define HASH_ID(Name) PerfectHashHash##Name##FunctionId,
    constexpr PERFECT_HASH_HASH_FUNCTION_ID Hashes[] = {
        PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(HASH_ID)
    };
#undef HASH_ID
    ULONG Width;
    ULONG Mode;
    ULONG Count;
    ULONG Index;

    if (!CheckOriginalHashMode()) {
        fprintf(stderr, "Invalid original hash mode handling failed\n");
        return 1;
    }
    if (!CheckSubsetInput()) {
        fprintf(stderr, "Invalid subset handling failed\n");
        return 1;
    }
    if (!CheckCoincidentProbe()) {
        fprintf(stderr, "Coincident nonmember probe failed\n");
        return 1;
    }
    if (!CheckCycleScratch(true, false) ||
        !CheckCycleScratch(true, true) ||
        !CheckCycleScratch(false, false)) {
        fprintf(stderr, "Cycle scratch handling failed\n");
        return 1;
    }
    if (!CheckPackedLimit()) {
        fprintf(stderr, "Invalid packed vertex cutoff\n");
        return 1;
    }
    for (Width = 16; Width <= 32; Width += 16) {
        for (Index = 0; Index < ARRAYSIZE(Hashes); Index++) {
            for (Mode = 0; Mode < 3; Mode++) {
                if (!CheckHashPairs(Width == 16, Hashes[Index],
                                    Mode != 0, Mode == 2)) {
                    fprintf(stderr, "Hash %u layout %u width %u failed\n",
                            (unsigned)Hashes[Index], (unsigned)Mode,
                            (unsigned)Width);
                    return 1;
                }
            }
        }
        for (Mode = 0; Mode < 2; Mode++) {
            for (Count = 255; Count <= 257; Count++) {
                if (!CheckStar(Width == 16, Mode != 0, Count)) {
                    fprintf(stderr, "Star %u hash first %u width %u failed\n",
                            (unsigned)Count, (unsigned)Mode, (unsigned)Width);
                    return 1;
                }
            }
        }
    }
    return 0;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
