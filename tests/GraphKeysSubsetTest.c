/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    GraphKeysSubsetTest.c

Abstract:

    Unit tests for assigned memory coverage calculations across key-subset and
    full-table CPU cache-line, GPU 32-byte sector, and GPU 128-byte cache-line
    metrics (scalar Assigned32, AVX2 Assigned32, and Assigned16).

--*/

#include "stdafx.h"

#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

#if defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("xsave")))
#endif
static
ULONGLONG
ReadHostXcr0(
    VOID
    )
{
    return (ULONGLONG)_xgetbv(0);
}
#endif

static
BOOLEAN
HostSupportsAvx2(
    VOID
    )
{
#if defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64)
#if defined(_MSC_VER)
    INT CpuInfo[4] = { 0, 0, 0, 0 };

    __cpuid(CpuInfo, 0);
    if (CpuInfo[0] < 7) {
        return FALSE;
    }

    __cpuid(CpuInfo, 1);
    if ((CpuInfo[2] & (1 << 27)) == 0 || (CpuInfo[2] & (1 << 28)) == 0) {
        return FALSE;
    }

    if ((ReadHostXcr0() & 0x6ULL) != 0x6ULL) {
        return FALSE;
    }

    __cpuidex(CpuInfo, 7, 0);
    return ((CpuInfo[1] & (1 << 5)) != 0 ? TRUE : FALSE);
#else
    ULONG Eax = 0;
    ULONG Ebx = 0;
    ULONG Ecx = 0;
    ULONG Edx = 0;

    if (__get_cpuid_max(0, NULL) < 7) {
        return FALSE;
    }

    if (!__get_cpuid(1, &Eax, &Ebx, &Ecx, &Edx)) {
        return FALSE;
    }

    if ((Ecx & (1u << 27)) == 0 || (Ecx & (1u << 28)) == 0) {
        return FALSE;
    }

    if ((ReadHostXcr0() & 0x6ULL) != 0x6ULL) {
        return FALSE;
    }

    if (!__get_cpuid_count(7, 0, &Eax, &Ebx, &Ecx, &Edx)) {
        return FALSE;
    }

    return ((Ebx & (1u << 5)) != 0 ? TRUE : FALSE);
#endif
#else
    return TRUE;
#endif
}

//
// Each key joins vertex zero to a different 64-byte cache line, forming an
// acyclic star. The center exceeds both the cache-line BYTE and page USHORT
// limits.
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
    *Hash = (ULONGLONG)(Key * (CACHE_LINE_SIZE / sizeof(ULONG))) << 32;
    return S_OK;
}

//
// Maps key 1 -> (0, 3) [same 32B GPU sector 0],
//      key 2 -> (0, 9) [different 32B sector (0 vs 1), same 64B line 0],
//      key 3 -> (0, 17) [different 64B line (0 vs 1), same 128B GPU line 0],
//      key 4 -> (0, 33) [different 128B GPU line (0 vs 1)].
//

static
HRESULT
STDAPICALLTYPE
HashGpuLocalityCases(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _In_ ULONG Count,
    _In_ PULONG Seeds,
    _Out_ PULONGLONG Hash
    )
{
    ULONG HighVertex;

    (void)Table;
    (void)Count;
    (void)Seeds;

    if (Key == 1) {
        HighVertex = 3;
    } else if (Key == 2) {
        HighVertex = 9;
    } else if (Key == 3) {
        HighVertex = 17;
    } else {
        HighVertex = 33;
    }

    *Hash = ((ULONGLONG)HighVertex << 32);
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
INT
TestStarSubsetBackwardsCompat(
    VOID
    )
{
    static PERFECT_HASH_CONTEXT Context;
    static PERFECT_HASH_TABLE Table;
    static PERFECT_HASH_TABLE_VTBL Vtbl;
    static GRAPH Graph;
    static KEYS_SUBSET Subset;
    static ULONG Keys[65536];
    static ULONG Lines[ARRAYSIZE(Keys) + 1];
    static ULONG Pages[((ARRAYSIZE(Keys) * CACHE_LINE_SIZE) >> PAGE_SHIFT) + 1];
    static ULONG LargePages[
        ((ARRAYSIZE(Keys) * CACHE_LINE_SIZE) >> LARGE_PAGE_SHIFT) + 1
    ];
    PASSIGNED_MEMORY_COVERAGE Coverage;
    ULONG ExpectedGpuCacheLines;
    ULONG Index;

    ZeroStruct(Context);
    ZeroStruct(Table);
    ZeroStruct(Vtbl);
    ZeroStruct(Graph);
    ZeroStruct(Subset);
    ZeroMemory(Lines, sizeof(Lines));
    ZeroMemory(Pages, sizeof(Pages));
    ZeroMemory(LargePages, sizeof(LargePages));

    Coverage = &Graph.AssignedMemoryCoverage;

    for (Index = 0; Index < ARRAYSIZE(Keys); Index++) {
        Keys[Index] = Index + 1;
    }
    Subset.Values = Keys;
    Subset.NumberOfValues = ARRAYSIZE(Keys);
    Vtbl.SeededHash = HashStar;
    Vtbl.MaskHash = MaskVertex;
    Table.Vtbl = &Vtbl;
    Context.Table = &Table;
    Context.KeysSubset = &Subset;
    Graph.Context = &Context;
    Coverage->TotalNumberOfPages = ARRAYSIZE(Pages);
    Coverage->TotalNumberOfLargePages = ARRAYSIZE(LargePages);
    Coverage->TotalNumberOfCacheLines = ARRAYSIZE(Lines);
    Coverage->SubsetHitsPerPage = Pages;
    Coverage->NumberOfAssignedPerLargePage = LargePages;
    Coverage->SubsetHitsPerCacheLine = Lines;

    GraphCalculateAssignedMemoryCoverageForKeysSubset(&Graph);

    ExpectedGpuCacheLines = (ARRAYSIZE(Lines) + 1) >> 1;
    if (Coverage->MaxAssignedPerCacheLineCount != ARRAYSIZE(Keys) ||
        Coverage->NumberOfUsedCacheLines != ARRAYSIZE(Lines) ||
        Coverage->NumberOfGpuCacheLinesUsedByKeysSubset !=
            ExpectedGpuCacheLines ||
        Coverage->MaxAssignedPerGpuCacheLineCountForKeysSubset !=
            (ARRAYSIZE(Keys) + 1) ||
        Coverage->NumberOfAssignedPerCacheLineCounts[1] != ARRAYSIZE(Keys) ||
        Coverage->NumberOfUsedPages != ARRAYSIZE(Pages) ||
        Coverage->NumberOfUsedLargePages != ARRAYSIZE(LargePages) ||
        Lines[0] != ARRAYSIZE(Keys) ||
        Pages[0] !=
            ARRAYSIZE(Keys) + (1u << (PAGE_SHIFT - CACHE_LINE_SHIFT)) - 1) {
        return 1;
    }
    for (Index = 0;
         Index < ARRAYSIZE(Coverage->NumberOfAssignedPerCacheLineCounts);
         Index++) {
        if (Index != 1 &&
            Coverage->NumberOfAssignedPerCacheLineCounts[Index] != 0) {
            return 1;
        }
    }
    return 0;
}

static
INT
TestGpuSectorSubsetLocality(
    VOID
    )
{
    static PERFECT_HASH_CONTEXT Context;
    static PERFECT_HASH_TABLE Table;
    static PERFECT_HASH_TABLE_VTBL Vtbl;
    static GRAPH Graph;
    static KEYS_SUBSET Subset;
    static ULONG Keys[4] = { 1, 2, 3, 4 };
    static ULONG Sectors[8];
    static ULONG Lines[4];
    static ULONG Pages[1];
    static ULONG LargePages[1];
    PASSIGNED_MEMORY_COVERAGE Coverage;

    ZeroStruct(Context);
    ZeroStruct(Table);
    ZeroStruct(Vtbl);
    ZeroStruct(Graph);
    ZeroStruct(Subset);
    ZeroMemory(Sectors, sizeof(Sectors));
    ZeroMemory(Lines, sizeof(Lines));
    ZeroMemory(Pages, sizeof(Pages));
    ZeroMemory(LargePages, sizeof(LargePages));

    Coverage = &Graph.AssignedMemoryCoverage;
    Subset.Values = Keys;
    Subset.NumberOfValues = ARRAYSIZE(Keys);
    Vtbl.SeededHash = HashGpuLocalityCases;
    Vtbl.MaskHash = MaskVertex;
    Table.Vtbl = &Vtbl;
    Context.Table = &Table;
    Context.KeysSubset = &Subset;
    Graph.Context = &Context;

    Coverage->TotalNumberOfPages = 1;
    Coverage->TotalNumberOfLargePages = 1;
    Coverage->TotalNumberOfCacheLines = 4;
    Coverage->TotalNumberOfGpuSectors = 8;
    Coverage->TotalNumberOfGpuCacheLines = 2;
    Coverage->SubsetHitsPerPage = Pages;
    Coverage->NumberOfAssignedPerLargePage = LargePages;
    Coverage->SubsetHitsPerCacheLine = Lines;
    Coverage->SubsetHitsPerGpuSector = Sectors;

    GraphCalculateAssignedMemoryCoverageForKeysSubset(&Graph);

    //
    // Vertices visited:
    //   key 1: 0 (sec 0), 3  (sec 0) -> same GPU sector, 64B line, 128B line
    //   key 2: 0 (sec 0), 9  (sec 1) -> same 64B line & 128B line
    //   key 3: 0 (sec 0), 17 (sec 2) -> same 128B line (line 0)
    //   key 4: 0 (sec 0), 33 (sec 4) -> different 128B line (line 0 vs 1)
    //
    // Sector hits: sec 0 = 5 (4x v0 + v3), sec 1 = 1 (v9), sec 2 = 1 (v17),
    //              sec 4 = 1 (v33) -> 4 used GPU sectors, max = 5.
    // 128B GPU line hits: line 0 = 7, line 1 = 1 -> 2 used GPU lines, max = 7.
    //

    if (Coverage->NumberOfGpuSectorsUsedByKeysSubset != 4 ||
        Coverage->MaxAssignedPerGpuSectorCountForKeysSubset != 5 ||
        Coverage->NumberOfGpuCacheLinesUsedByKeysSubset != 2 ||
        Coverage->MaxAssignedPerGpuCacheLineCountForKeysSubset != 7 ||
        Coverage->NumberOfKeysWithVerticesMappingToSameGpuSector != 1 ||
        Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine != 2 ||
        Coverage->NumberOfKeysWithVerticesMappingToSameGpuCacheLine != 3) {
        return 2;
    }

    if (!DoesBestCoverageTypeRequireKeysSubset(
            BestCoverageTypeLowestNumberOfGpuSectorsUsedByKeysSubsetId) ||
        !DoesBestCoverageTypeRequireKeysSubset(
            BestCoverageTypeLowestNumberOfGpuCacheLinesUsedByKeysSubsetId) ||
        !DoesBestCoverageTypeRequireKeysSubset(
            BestCoverageTypeHighestMaxAssignedPerGpuSectorCountForKeysSubsetId
        ) ||
        !DoesBestCoverageTypeUseDouble(
            BestCoverageTypeHighestGpuSectorRankId)) {
        return 3;
    }

    //
    // Verify public BestCoverageType enum ABI stability: the original 38
    // predicates retain IDs 1..38 (ending at BestCoverageTypeHighestRankId),
    // with the 24 GPU predicates appended immediately after.
    //

    if ((ULONG)BestCoverageTypeHighestNumberOfEmptyPagesId != 1u ||
        (ULONG)BestCoverageTypeLowestNumberOfEmptyPagesId != 4u ||
        (ULONG)BestCoverageTypeHighestRankId != 38u ||
        (ULONG)BestCoverageTypeHighestNumberOfEmptyGpuSectorsId != 39u ||
        (ULONG)BestCoverageTypeHighestGpuSectorRankId != 62u) {
        return 30;
    }

    return 0;
}

static
INT
TestOddSectorGuardPageAndMixedFastRange(
    VOID
    )
{
    BOOLEAN HasAvx2;
    static ASSIGNED_PAGE_COUNT PageCounts[1];
    static ASSIGNED_LARGE_PAGE_COUNT LargePageCounts[1];
    static ASSIGNED_CACHE_LINE_COUNT LineCounts[2];
    static ASSIGNED16_PAGE_COUNT Page16Counts[1];
    static ASSIGNED16_LARGE_PAGE_COUNT LargePage16Counts[1];
    static ASSIGNED16_CACHE_LINE_COUNT Line16Counts[1];
    static PERFECT_HASH_TABLE MixedTable;
    static PERFECT_HASH_CONTEXT MixedContext;
    static GRAPH Graph;
    PASSIGNED_MEMORY_COVERAGE Cov;
    PASSIGNED16_MEMORY_COVERAGE Cov16;
    PBYTE GuardAlloc = NULL;
    PULONG Tight32 = NULL;
    PUSHORT Tight16 = NULL;
#if defined(_MSC_VER)
    __declspec(align(32)) static BYTE FallbackBuf[64];
    __declspec(align(32)) static ULONG MixedBuf[32];
#else
    static BYTE FallbackBuf[64] __attribute__((aligned(32)));
    static ULONG MixedBuf[32] __attribute__((aligned(32)));
#endif

    HasAvx2 = HostSupportsAvx2();

#if defined(__linux__)
    GuardAlloc = (PBYTE)mmap(NULL,
                             8192,
                             PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS,
                             -1,
                             0);
    if (GuardAlloc != MAP_FAILED) {
        if (mprotect(GuardAlloc + 4096, 4096, PROT_NONE) != 0) {
            munmap(GuardAlloc, 8192);
            GuardAlloc = NULL;
        }
    } else {
        GuardAlloc = NULL;
    }
#endif

    if (GuardAlloc != NULL) {
        Tight32 = (PULONG)(GuardAlloc + 4096 - 32);
        Tight16 = (PUSHORT)(GuardAlloc + 4096 - 32);
    } else {
        FillMemory(FallbackBuf, sizeof(FallbackBuf), 0xFF);
        Tight32 = (PULONG)FallbackBuf;
        Tight16 = (PUSHORT)FallbackBuf;
    }

    //
    // 1. Odd single 32-byte sector (8 ULONGs) directly adjacent to an
    //    unmapped PROT_NONE page (or 0xFF canary half).  Neither scalar nor
    //    AVX2 may touch bytes [32..63].
    //

    ZeroMemory(Tight32, 32);
    Tight32[0] = 100u;
    Tight32[7] = 0x80000001u;

    ZeroMemory(PageCounts, sizeof(PageCounts));
    ZeroMemory(LargePageCounts, sizeof(LargePageCounts));
    ZeroMemory(LineCounts, sizeof(LineCounts));
    ZeroStruct(Graph);
    Graph.NumberOfVertices = 8;
    Graph.Assigned = Tight32;
    Cov = &Graph.AssignedMemoryCoverage;
    Cov->TotalNumberOfPages = 1;
    Cov->TotalNumberOfLargePages = 1;
    Cov->TotalNumberOfCacheLines = 1;
    Cov->TotalNumberOfGpuSectors = 1;
    Cov->TotalNumberOfGpuCacheLines = 1;
    Cov->NumberOfAssignedPerPage = PageCounts;
    Cov->NumberOfAssignedPerLargePage = LargePageCounts;
    Cov->NumberOfAssignedPerCacheLine = LineCounts;

    GraphCalculateAssignedMemoryCoverage(&Graph);
    if (Cov->TotalNumberOfAssigned != 2 ||
        Cov->NumberOfUsedGpuSectors != 1 ||
        Cov->NumberOfEmptyGpuSectors != 0 ||
        Cov->NumberOfAssignedPerGpuSectorCounts[2] != 1 ||
        Cov->GpuSectorScore != 4ULL) {
        if (GuardAlloc != NULL) {
#if defined(__linux__)
            munmap(GuardAlloc, 8192);
#endif
        }
        return 31;
    }

    if (HasAvx2) {
        ZeroMemory(PageCounts, sizeof(PageCounts));
        ZeroMemory(LargePageCounts, sizeof(LargePageCounts));
        ZeroMemory(LineCounts, sizeof(LineCounts));
        ZeroStruct(Graph);
        Graph.NumberOfVertices = 8;
        Graph.Assigned = Tight32;
        Cov = &Graph.AssignedMemoryCoverage;
        Cov->TotalNumberOfPages = 1;
        Cov->TotalNumberOfLargePages = 1;
        Cov->TotalNumberOfCacheLines = 1;
        Cov->TotalNumberOfGpuSectors = 1;
        Cov->TotalNumberOfGpuCacheLines = 1;
        Cov->NumberOfAssignedPerPage = PageCounts;
        Cov->NumberOfAssignedPerLargePage = LargePageCounts;
        Cov->NumberOfAssignedPerCacheLine = LineCounts;

        GraphCalculateAssignedMemoryCoverage_AVX2(&Graph);
        if (Cov->TotalNumberOfAssigned != 2 ||
            Cov->NumberOfUsedGpuSectors != 1 ||
            Cov->NumberOfEmptyGpuSectors != 0 ||
            Cov->NumberOfAssignedPerGpuSectorCounts[2] != 1 ||
            Cov->GpuSectorScore != 4ULL) {
            if (GuardAlloc != NULL) {
#if defined(__linux__)
                munmap(GuardAlloc, 8192);
#endif
            }
            return 32;
        }
    }

    //
    // 2. Odd single 32-byte Assigned16 sector (16 USHORTs = 32 bytes)
    //    directly adjacent to the PROT_NONE page (or 0xFF canary half).
    //

    ZeroMemory(Tight16, 32);
    Tight16[0] = 5;
    Tight16[5] = 6;
    Tight16[15] = 7;

    ZeroMemory(Page16Counts, sizeof(Page16Counts));
    ZeroMemory(LargePage16Counts, sizeof(LargePage16Counts));
    ZeroMemory(Line16Counts, sizeof(Line16Counts));
    ZeroStruct(Graph);
    Graph.Flags.UsingAssigned16 = TRUE;
    Graph.NumberOfVertices = 16;
    Graph.Assigned16 = Tight16;
    Cov16 = &Graph.Assigned16MemoryCoverage;
    Cov16->TotalNumberOfPages = 1;
    Cov16->TotalNumberOfLargePages = 1;
    Cov16->TotalNumberOfCacheLines = 1;
    Cov16->TotalNumberOfGpuSectors = 1;
    Cov16->TotalNumberOfGpuCacheLines = 1;
    Cov16->NumberOfAssignedPerPage = Page16Counts;
    Cov16->NumberOfAssignedPerLargePage = LargePage16Counts;
    Cov16->NumberOfAssignedPerCacheLine = Line16Counts;

    GraphCalculateAssigned16MemoryCoverage(&Graph);
    if (Cov16->TotalNumberOfAssigned != 3 ||
        Cov16->NumberOfUsedGpuSectors != 1 ||
        Cov16->NumberOfEmptyGpuSectors != 0 ||
        Cov16->NumberOfAssignedPerGpuSectorCounts[3] != 1 ||
        Cov16->GpuSectorScore != 9ULL) {
        if (GuardAlloc != NULL) {
#if defined(__linux__)
            munmap(GuardAlloc, 8192);
#endif
        }
        return 33;
    }

#if defined(__linux__)
    if (GuardAlloc != NULL) {
        munmap(GuardAlloc, 8192);
    }
#endif

    //
    // 3. Mixed-width FastRange (ULONG solver graph with Table.State
    //    .UsingAssigned16 == TRUE): vertices 0 and 8 occupy two 32B ULONG
    //    halves during solving, yet map to a single 32B USHORT GPU sector!
    //

    ZeroMemory(MixedBuf, sizeof(MixedBuf));
    MixedBuf[0] = 11u;
    MixedBuf[8] = 22u;

    ZeroStruct(MixedTable);
    ZeroStruct(MixedContext);
    MixedTable.State.UsingAssigned16 = TRUE;
    MixedContext.Table = &MixedTable;

    ZeroMemory(PageCounts, sizeof(PageCounts));
    ZeroMemory(LargePageCounts, sizeof(LargePageCounts));
    ZeroMemory(LineCounts, sizeof(LineCounts));
    ZeroStruct(Graph);
    Graph.Context = &MixedContext;
    Graph.NumberOfVertices = 32;
    Graph.Assigned = MixedBuf;
    Cov = &Graph.AssignedMemoryCoverage;
    Cov->TotalNumberOfPages = 1;
    Cov->TotalNumberOfLargePages = 1;
    Cov->TotalNumberOfCacheLines = 2;
    Cov->TotalNumberOfGpuSectors = 2;
    Cov->TotalNumberOfGpuCacheLines = 1;
    Cov->NumberOfAssignedPerPage = PageCounts;
    Cov->NumberOfAssignedPerLargePage = LargePageCounts;
    Cov->NumberOfAssignedPerCacheLine = LineCounts;

    GraphCalculateAssignedMemoryCoverage(&Graph);
    if (Cov->NumberOfUsedGpuSectors != 1 ||
        Cov->NumberOfEmptyGpuSectors != 1 ||
        Cov->MaxAssignedPerGpuSectorCount != 2 ||
        Cov->NumberOfAssignedPerGpuSectorCounts[0] != 1 ||
        Cov->NumberOfAssignedPerGpuSectorCounts[2] != 1 ||
        Cov->NumberOfUsedGpuCacheLines != 1 ||
        Cov->MaxAssignedPerGpuCacheLineCount != 2 ||
        Cov->GpuSectorScore != 4ULL) {
        return 34;
    }

    if (HasAvx2) {
        ZeroMemory(PageCounts, sizeof(PageCounts));
        ZeroMemory(LargePageCounts, sizeof(LargePageCounts));
        ZeroMemory(LineCounts, sizeof(LineCounts));
        ZeroStruct(Graph);
        Graph.Context = &MixedContext;
        Graph.NumberOfVertices = 32;
        Graph.Assigned = MixedBuf;
        Cov = &Graph.AssignedMemoryCoverage;
        Cov->TotalNumberOfPages = 1;
        Cov->TotalNumberOfLargePages = 1;
        Cov->TotalNumberOfCacheLines = 2;
        Cov->TotalNumberOfGpuSectors = 2;
        Cov->TotalNumberOfGpuCacheLines = 1;
        Cov->NumberOfAssignedPerPage = PageCounts;
        Cov->NumberOfAssignedPerLargePage = LargePageCounts;
        Cov->NumberOfAssignedPerCacheLine = LineCounts;

        GraphCalculateAssignedMemoryCoverage_AVX2(&Graph);
        if (Cov->NumberOfUsedGpuSectors != 1 ||
            Cov->NumberOfEmptyGpuSectors != 1 ||
            Cov->MaxAssignedPerGpuSectorCount != 2 ||
            Cov->NumberOfAssignedPerGpuSectorCounts[0] != 1 ||
            Cov->NumberOfAssignedPerGpuSectorCounts[2] != 1 ||
            Cov->GpuSectorScore != 4ULL) {
            return 35;
        }
    }

    return 0;
}

static
INT
TestFullTableGpuCoverageScalarAvx2And16(
    VOID
    )
{
    //
    // Test 3 64-byte cache lines with an odd 5-sector (40-ULONG = 160-byte)
    // vertex count, poisoning elements [40..47] with non-zero canary values
    // to confirm neither scalar nor AVX2 reads past NumberOfVertices.
    //

#if defined(_MSC_VER)
    __declspec(align(32)) static ULONG AssignedBuf[48];
    __declspec(align(32)) static USHORT Assigned16Buf[64];
#else
    static ULONG AssignedBuf[48] __attribute__((aligned(32)));
    static USHORT Assigned16Buf[64] __attribute__((aligned(32)));
#endif
    static ASSIGNED_PAGE_COUNT PageCountsA[1];
    static ASSIGNED_LARGE_PAGE_COUNT LargePageCountsA[1];
    static ASSIGNED_CACHE_LINE_COUNT LineCountsA[3];
    static ASSIGNED_PAGE_COUNT PageCountsB[1];
    static ASSIGNED_LARGE_PAGE_COUNT LargePageCountsB[1];
    static ASSIGNED_CACHE_LINE_COUNT LineCountsB[3];
    static ASSIGNED16_PAGE_COUNT Page16Counts[1];
    static ASSIGNED16_LARGE_PAGE_COUNT LargePage16Counts[1];
    static ASSIGNED16_CACHE_LINE_COUNT Line16Counts[2];
    static GRAPH GraphScalar;
    static GRAPH GraphAvx2;
    static GRAPH Graph16;
    PASSIGNED_MEMORY_COVERAGE CovA;
    PASSIGNED_MEMORY_COVERAGE CovB;
    PASSIGNED16_MEMORY_COVERAGE Cov16;
    BOOLEAN HasAvx2;
    ULONG Index;

    HasAvx2 = HostSupportsAvx2();
    ZeroMemory(AssignedBuf, sizeof(AssignedBuf));
    ZeroMemory(PageCountsA, sizeof(PageCountsA));
    ZeroMemory(LargePageCountsA, sizeof(LargePageCountsA));
    ZeroMemory(LineCountsA, sizeof(LineCountsA));
    ZeroMemory(PageCountsB, sizeof(PageCountsB));
    ZeroMemory(LargePageCountsB, sizeof(LargePageCountsB));
    ZeroMemory(LineCountsB, sizeof(LineCountsB));
    ZeroStruct(GraphScalar);
    ZeroStruct(GraphAvx2);

    //
    // Populate sectors (each sector = 8 ULONGs):
    //   Sector 0 (0..7): all 8 non-zero (including >= 0x80000000 values)
    //   Sector 1 (8..15): 2 non-zero
    //   Sector 2 (16..23): 0 non-zero (empty)
    //   Sector 3 (24..31): 0 non-zero (empty)
    //   Sector 4 (32..39): 3 non-zero
    //   Poison [40..47] with 0xDEADBEEFu outside NumberOfVertices = 40.
    //

    for (Index = 0; Index < 8; Index++) {
        AssignedBuf[Index] = 0x80000001u + Index;
    }
    AssignedBuf[8] = 11u;
    AssignedBuf[11] = 22u;
    AssignedBuf[32] = 33u;
    AssignedBuf[35] = 44u;
    AssignedBuf[39] = 0xFFFFFFFFu;
    for (Index = 40; Index < 48; Index++) {
        AssignedBuf[Index] = 0xDEADBEEFu;
    }

    GraphScalar.NumberOfVertices = 40;
    GraphScalar.Assigned = AssignedBuf;
    CovA = &GraphScalar.AssignedMemoryCoverage;
    CovA->TotalNumberOfPages = 1;
    CovA->TotalNumberOfLargePages = 1;
    CovA->TotalNumberOfCacheLines = 3;
    CovA->TotalNumberOfGpuSectors = 5;
    CovA->TotalNumberOfGpuCacheLines = 2;
    CovA->NumberOfAssignedPerPage = PageCountsA;
    CovA->NumberOfAssignedPerLargePage = LargePageCountsA;
    CovA->NumberOfAssignedPerCacheLine = LineCountsA;

    GraphCalculateAssignedMemoryCoverage(&GraphScalar);

    if (CovA->TotalNumberOfAssigned != 13 ||
        CovA->NumberOfUsedGpuSectors != 3 ||
        CovA->NumberOfEmptyGpuSectors != 2 ||
        CovA->MaxAssignedPerGpuSectorCount != 8 ||
        CovA->NumberOfAssignedPerGpuSectorCounts[0] != 2 ||
        CovA->NumberOfAssignedPerGpuSectorCounts[2] != 1 ||
        CovA->NumberOfAssignedPerGpuSectorCounts[3] != 1 ||
        CovA->NumberOfAssignedPerGpuSectorCounts[8] != 1 ||
        CovA->NumberOfUsedGpuCacheLines != 2 ||
        CovA->NumberOfEmptyGpuCacheLines != 0 ||
        CovA->MaxAssignedPerGpuCacheLineCount != 10 ||
        CovA->GpuSectorScore != 77ULL ||
        CovA->GpuSectorRank <= 0.74 ||
        CovA->GpuSectorRank >= 0.75) {
        return 4;
    }

    if (HasAvx2) {
        GraphAvx2.NumberOfVertices = 40;
        GraphAvx2.Assigned = AssignedBuf;
        CovB = &GraphAvx2.AssignedMemoryCoverage;
        CovB->TotalNumberOfPages = 1;
        CovB->TotalNumberOfLargePages = 1;
        CovB->TotalNumberOfCacheLines = 3;
        CovB->TotalNumberOfGpuSectors = 5;
        CovB->TotalNumberOfGpuCacheLines = 2;
        CovB->NumberOfAssignedPerPage = PageCountsB;
        CovB->NumberOfAssignedPerLargePage = LargePageCountsB;
        CovB->NumberOfAssignedPerCacheLine = LineCountsB;

        GraphCalculateAssignedMemoryCoverage_AVX2(&GraphAvx2);

        if (CovB->TotalNumberOfAssigned != CovA->TotalNumberOfAssigned ||
            CovB->NumberOfUsedGpuSectors != CovA->NumberOfUsedGpuSectors ||
            CovB->NumberOfEmptyGpuSectors != CovA->NumberOfEmptyGpuSectors ||
            CovB->MaxAssignedPerGpuSectorCount !=
                CovA->MaxAssignedPerGpuSectorCount ||
            CovB->NumberOfUsedGpuCacheLines !=
                CovA->NumberOfUsedGpuCacheLines ||
            CovB->NumberOfEmptyGpuCacheLines !=
                CovA->NumberOfEmptyGpuCacheLines ||
            CovB->MaxAssignedPerGpuCacheLineCount !=
                CovA->MaxAssignedPerGpuCacheLineCount ||
            CovB->GpuSectorScore != CovA->GpuSectorScore) {
            return 5;
        }
    }

    //
    // Verify Assigned16 full-table GPU sector (16 USHORTs / 32B), 128B GPU
    // cache-line (64 USHORTs / 128B), and TotalNumberOfGpuSectors == 0
    // backwards-compatible fallback (NumberOfCacheLines << 1 = 4).
    //

    ZeroMemory(Assigned16Buf, sizeof(Assigned16Buf));
    ZeroMemory(Page16Counts, sizeof(Page16Counts));
    ZeroMemory(LargePage16Counts, sizeof(LargePage16Counts));
    ZeroMemory(Line16Counts, sizeof(Line16Counts));
    ZeroStruct(Graph16);

    for (Index = 0; Index < 16; Index++) {
        Assigned16Buf[Index] = (USHORT)(Index + 1);
    }
    Assigned16Buf[32] = 7;
    Assigned16Buf[33] = 8;
    Assigned16Buf[34] = 9;
    Assigned16Buf[35] = 10;

    Graph16.Flags.UsingAssigned16 = TRUE;
    Graph16.NumberOfVertices = 64;
    Graph16.Assigned16 = Assigned16Buf;
    Cov16 = &Graph16.Assigned16MemoryCoverage;
    Cov16->TotalNumberOfPages = 1;
    Cov16->TotalNumberOfLargePages = 1;
    Cov16->TotalNumberOfCacheLines = 2;
    Cov16->TotalNumberOfGpuSectors = 0;
    Cov16->TotalNumberOfGpuCacheLines = 0;
    Cov16->NumberOfAssignedPerPage = Page16Counts;
    Cov16->NumberOfAssignedPerLargePage = LargePage16Counts;
    Cov16->NumberOfAssignedPerCacheLine = Line16Counts;

    GraphCalculateAssigned16MemoryCoverage(&Graph16);

    if (Cov16->TotalNumberOfAssigned != 20 ||
        Cov16->NumberOfUsedGpuSectors != 2 ||
        Cov16->NumberOfEmptyGpuSectors != 2 ||
        Cov16->MaxAssignedPerGpuSectorCount != 16 ||
        Cov16->NumberOfAssignedPerGpuSectorCounts[0] != 2 ||
        Cov16->NumberOfAssignedPerGpuSectorCounts[4] != 1 ||
        Cov16->NumberOfAssignedPerGpuSectorCounts[16] != 1 ||
        Cov16->NumberOfUsedGpuCacheLines != 1 ||
        Cov16->NumberOfEmptyGpuCacheLines != 0 ||
        Cov16->MaxAssignedPerGpuCacheLineCount != 20 ||
        Cov16->GpuSectorScore != (256ULL + 16ULL)) {
        return 6;
    }

    return 0;
}

INT
main(
    VOID
    )
{
    INT Status;

    Status = TestStarSubsetBackwardsCompat();
    if (Status != 0) {
        return Status;
    }

    Status = TestGpuSectorSubsetLocality();
    if (Status != 0) {
        return Status;
    }

    Status = TestOddSectorGuardPageAndMixedFastRange();
    if (Status != 0) {
        return Status;
    }

    Status = TestFullTableGpuCoverageScalarAvx2And16();
    if (Status != 0) {
        return Status;
    }

    return 0;
}
