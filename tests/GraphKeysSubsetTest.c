/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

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
#include <unistd.h>
#endif

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_VALIDATE_CREATE_PARAMETERS)(
    _In_ PPERFECT_HASH_TABLE Table
    );
PERFECT_HASH_TABLE_VALIDATE_CREATE_PARAMETERS
    PerfectHashTableValidateCreateParameters;
extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

#if defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64)
#if defined(_MSC_VER)
#pragma warning(push, 0)
#include <intrin.h>
#pragma warning(pop)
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

    memset(&Context, 0, sizeof(Context));
    memset(&Table, 0, sizeof(Table));
    memset(&Vtbl, 0, sizeof(Vtbl));
    memset(&Graph, 0, sizeof(Graph));
    memset(&Subset, 0, sizeof(Subset));
    memset(Lines, 0, sizeof(Lines));
    memset(Pages, 0, sizeof(Pages));
    memset(LargePages, 0, sizeof(LargePages));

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

    memset(&Context, 0, sizeof(Context));
    memset(&Table, 0, sizeof(Table));
    memset(&Vtbl, 0, sizeof(Vtbl));
    memset(&Graph, 0, sizeof(Graph));
    memset(&Subset, 0, sizeof(Subset));
    memset(Sectors, 0, sizeof(Sectors));
    memset(Lines, 0, sizeof(Lines));
    memset(Pages, 0, sizeof(Pages));
    memset(LargePages, 0, sizeof(LargePages));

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
            BestCoverageTypeLowestGpuSectorsThenCacheLinesId) ||
        !DoesBestCoverageTypeRequireKeysSubset(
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
    // Verify keys-subset GPU coverage with an odd TotalNumberOfGpuSectors = 3
    // (NumberOfVertices = 20) and with the 1-sector TotalNumberOfGpuSectors = 0
    // fallback (NumberOfVertices = 8, TotalNumberOfCacheLines = 1).
    //

    memset(Pages, 0, sizeof(Pages));
    memset(LargePages, 0, sizeof(LargePages));
    memset(Lines, 0, sizeof(Lines));
    memset(Sectors, 0, sizeof(Sectors));
    memset(Coverage, 0, sizeof(*Coverage));
    Graph.NumberOfVertices = 20;
    Keys[0] = 1;
    Keys[1] = 3;
    Subset.NumberOfValues = 2;
    Coverage->TotalNumberOfPages = 1;
    Coverage->TotalNumberOfLargePages = 1;
    Coverage->TotalNumberOfCacheLines = 2;
    Coverage->TotalNumberOfGpuSectors = 3;
    Coverage->TotalNumberOfGpuCacheLines = 1;
    Coverage->SubsetHitsPerPage = Pages;
    Coverage->NumberOfAssignedPerLargePage = LargePages;
    Coverage->SubsetHitsPerCacheLine = Lines;
    Coverage->SubsetHitsPerGpuSector = Sectors;

    GraphCalculateAssignedMemoryCoverageForKeysSubset(&Graph);
    if (Coverage->NumberOfGpuSectorsUsedByKeysSubset != 2 ||
        Coverage->NumberOfAssignedPerGpuSectorCounts[0] != 1 ||
        Coverage->NumberOfAssignedPerGpuSectorCounts[1] != 1 ||
        Coverage->NumberOfAssignedPerGpuSectorCounts[3] != 1) {
        return 40;
    }

    memset(Pages, 0, sizeof(Pages));
    memset(LargePages, 0, sizeof(LargePages));
    memset(Lines, 0, sizeof(Lines));
    memset(Sectors, 0, sizeof(Sectors));
    Sectors[1] = 99u;
    memset(Coverage, 0, sizeof(*Coverage));
    Graph.NumberOfVertices = 8;
    Keys[0] = 1;
    Subset.NumberOfValues = 1;
    Coverage->TotalNumberOfPages = 1;
    Coverage->TotalNumberOfLargePages = 1;
    Coverage->TotalNumberOfCacheLines = 1;
    Coverage->TotalNumberOfGpuSectors = 0;
    Coverage->TotalNumberOfGpuCacheLines = 0;
    Coverage->SubsetHitsPerPage = Pages;
    Coverage->NumberOfAssignedPerLargePage = LargePages;
    Coverage->SubsetHitsPerCacheLine = Lines;
    Coverage->SubsetHitsPerGpuSector = Sectors;

    GraphCalculateAssignedMemoryCoverageForKeysSubset(&Graph);
    if (Coverage->NumberOfGpuSectorsUsedByKeysSubset != 1 ||
        Coverage->NumberOfAssignedPerGpuSectorCounts[2] != 1 ||
        Coverage->NumberOfAssignedPerGpuSectorCounts[0] != 0) {
        return 41;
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
    static ASSIGNED_CACHE_LINE_COUNT LineCounts[5];
    static ASSIGNED16_PAGE_COUNT Page16Counts[1];
    static ASSIGNED16_LARGE_PAGE_COUNT LargePage16Counts[1];
    static ASSIGNED16_CACHE_LINE_COUNT Line16Counts[1];
    static PERFECT_HASH_TABLE MixedTable;
    static PERFECT_HASH_CONTEXT MixedContext;
    static GRAPH Graph;
    PASSIGNED_MEMORY_COVERAGE Cov;
    PASSIGNED16_MEMORY_COVERAGE Cov16;
    PBYTE GuardAlloc = NULL;
    SIZE_T HostPageSize = 4096;
    PULONG Tight32 = NULL;
    PUSHORT Tight16 = NULL;
#if defined(_MSC_VER)
    __declspec(align(32)) static BYTE FallbackBuf[64];
    __declspec(align(32)) static ULONG MixedBuf[80];
#else
    static BYTE FallbackBuf[64] __attribute__((aligned(32)));
    static ULONG MixedBuf[80] __attribute__((aligned(32)));
#endif

    HasAvx2 = HostSupportsAvx2();

#if defined(__linux__)
    {
        LONG RawPageSize = sysconf(_SC_PAGESIZE);
        if (RawPageSize >= 4096) {
            HostPageSize = (SIZE_T)RawPageSize;
        }
    }
    GuardAlloc = (PBYTE)mmap(NULL,
                             HostPageSize * 2,
                             PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS,
                             -1,
                             0);
    if (GuardAlloc != MAP_FAILED) {
        if (mprotect(GuardAlloc + HostPageSize,
                     HostPageSize,
                     PROT_NONE) != 0) {
            munmap(GuardAlloc, HostPageSize * 2);
            GuardAlloc = NULL;
        }
    } else {
        GuardAlloc = NULL;
    }
#else
    (VOID)HostPageSize;
#endif

    if (GuardAlloc != NULL) {
        Tight32 = (PULONG)(GuardAlloc + HostPageSize - 32);
        Tight16 = (PUSHORT)(GuardAlloc + HostPageSize - 32);
    } else {
        memset(FallbackBuf, 0xFF, sizeof(FallbackBuf));
        Tight32 = (PULONG)FallbackBuf;
        Tight16 = (PUSHORT)FallbackBuf;
    }

    //
    // 1. Odd single 32-byte sector (8 ULONGs) directly adjacent to an
    //    unmapped PROT_NONE page (or 0xFF canary half).  Neither scalar nor
    //    AVX2 may touch bytes [32..63].
    //

    memset(Tight32, 0, 32);
    Tight32[0] = 100u;
    Tight32[7] = 0x80000001u;

    memset(PageCounts, 0, sizeof(PageCounts));
    memset(LargePageCounts, 0, sizeof(LargePageCounts));
    memset(LineCounts, 0, sizeof(LineCounts));
    memset(&Graph, 0, sizeof(Graph));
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
            munmap(GuardAlloc, HostPageSize * 2);
#endif
        }
        return 31;
    }

    if (HasAvx2) {
        memset(PageCounts, 0, sizeof(PageCounts));
        memset(LargePageCounts, 0, sizeof(LargePageCounts));
        memset(LineCounts, 0, sizeof(LineCounts));
        memset(&Graph, 0, sizeof(Graph));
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
                munmap(GuardAlloc, HostPageSize * 2);
#endif
            }
            return 32;
        }
    }

    //
    // 2. Odd single 32-byte Assigned16 sector (16 USHORTs = 32 bytes)
    //    directly adjacent to the PROT_NONE page (or 0xFF canary half).
    //

    memset(Tight16, 0, 32);
    Tight16[0] = 5;
    Tight16[5] = 6;
    Tight16[15] = 7;

    memset(Page16Counts, 0, sizeof(Page16Counts));
    memset(LargePage16Counts, 0, sizeof(LargePage16Counts));
    memset(Line16Counts, 0, sizeof(Line16Counts));
    memset(&Graph, 0, sizeof(Graph));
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
            munmap(GuardAlloc, HostPageSize * 2);
#endif
        }
        return 33;
    }

#if defined(__linux__)
    if (GuardAlloc != NULL) {
        munmap(GuardAlloc, HostPageSize * 2);
    }
#endif

    //
    // 3. Mixed-width FastRange across 5 host cache lines (72 vertices, ULONG
    //    solver graph with Table.State.UsingAssigned16 == TRUE) so both the
    //    (CacheLineIndex & 3) == 3 128-byte GPU cache-line flush (line 0:
    //    vertices 0..63) and the IsLastCacheLine flush (line 1: vertices
    //    64..71) execute across scalar and AVX2.
    //

    memset(MixedBuf, 0, sizeof(MixedBuf));
    MixedBuf[0] = 11u;
    MixedBuf[8] = 22u;
    MixedBuf[48] = 33u;
    MixedBuf[64] = 44u;

    memset(&MixedTable, 0, sizeof(MixedTable));
    memset(&MixedContext, 0, sizeof(MixedContext));
    MixedTable.State.UsingAssigned16 = TRUE;
    MixedContext.Table = &MixedTable;

    memset(PageCounts, 0, sizeof(PageCounts));
    memset(LargePageCounts, 0, sizeof(LargePageCounts));
    memset(LineCounts, 0, sizeof(LineCounts));
    memset(&Graph, 0, sizeof(Graph));
    Graph.Context = &MixedContext;
    Graph.NumberOfVertices = 72;
    Graph.Assigned = MixedBuf;
    Cov = &Graph.AssignedMemoryCoverage;
    Cov->TotalNumberOfPages = 1;
    Cov->TotalNumberOfLargePages = 1;
    Cov->TotalNumberOfCacheLines = 5;
    Cov->TotalNumberOfGpuSectors = 5;
    Cov->TotalNumberOfGpuCacheLines = 2;
    Cov->NumberOfAssignedPerPage = PageCounts;
    Cov->NumberOfAssignedPerLargePage = LargePageCounts;
    Cov->NumberOfAssignedPerCacheLine = LineCounts;

    GraphCalculateAssignedMemoryCoverage(&Graph);
    if (Cov->NumberOfUsedGpuSectors != 3 ||
        Cov->NumberOfEmptyGpuSectors != 2 ||
        Cov->MaxAssignedPerGpuSectorCount != 2 ||
        Cov->NumberOfAssignedPerGpuSectorCounts[0] != 2 ||
        Cov->NumberOfAssignedPerGpuSectorCounts[1] != 2 ||
        Cov->NumberOfAssignedPerGpuSectorCounts[2] != 1 ||
        Cov->NumberOfUsedGpuCacheLines != 2 ||
        Cov->NumberOfEmptyGpuCacheLines != 0 ||
        Cov->MaxAssignedPerGpuCacheLineCount != 3 ||
        Cov->GpuSectorScore != 6ULL) {
        return 34;
    }

    if (HasAvx2) {
        memset(PageCounts, 0, sizeof(PageCounts));
        memset(LargePageCounts, 0, sizeof(LargePageCounts));
        memset(LineCounts, 0, sizeof(LineCounts));
        memset(&Graph, 0, sizeof(Graph));
        Graph.Context = &MixedContext;
        Graph.NumberOfVertices = 72;
        Graph.Assigned = MixedBuf;
        Cov = &Graph.AssignedMemoryCoverage;
        Cov->TotalNumberOfPages = 1;
        Cov->TotalNumberOfLargePages = 1;
        Cov->TotalNumberOfCacheLines = 5;
        Cov->TotalNumberOfGpuSectors = 5;
        Cov->TotalNumberOfGpuCacheLines = 2;
        Cov->NumberOfAssignedPerPage = PageCounts;
        Cov->NumberOfAssignedPerLargePage = LargePageCounts;
        Cov->NumberOfAssignedPerCacheLine = LineCounts;

        GraphCalculateAssignedMemoryCoverage_AVX2(&Graph);
        if (Cov->NumberOfUsedGpuSectors != 3 ||
            Cov->NumberOfEmptyGpuSectors != 2 ||
            Cov->MaxAssignedPerGpuSectorCount != 2 ||
            Cov->NumberOfAssignedPerGpuSectorCounts[0] != 2 ||
            Cov->NumberOfAssignedPerGpuSectorCounts[1] != 2 ||
            Cov->NumberOfAssignedPerGpuSectorCounts[2] != 1 ||
            Cov->NumberOfUsedGpuCacheLines != 2 ||
            Cov->NumberOfEmptyGpuCacheLines != 0 ||
            Cov->MaxAssignedPerGpuCacheLineCount != 3 ||
            Cov->GpuSectorScore != 6ULL) {
            return 35;
        }
    }

    //
    // 4. Verify 1-sector TotalNumberOfGpuSectors == 0 fallback derives exact
    //    sector count from NumberOfVertices and element width without
    //    inventing a phantom empty tail sector.
    //

    memset(MixedBuf, 0, sizeof(MixedBuf));
    MixedBuf[0] = 7u;
    memset(PageCounts, 0, sizeof(PageCounts));
    memset(LargePageCounts, 0, sizeof(LargePageCounts));
    memset(LineCounts, 0, sizeof(LineCounts));
    memset(&Graph, 0, sizeof(Graph));
    Graph.NumberOfVertices = 8;
    Graph.Assigned = MixedBuf;
    Cov = &Graph.AssignedMemoryCoverage;
    Cov->TotalNumberOfPages = 1;
    Cov->TotalNumberOfLargePages = 1;
    Cov->TotalNumberOfCacheLines = 1;
    Cov->TotalNumberOfGpuSectors = 0;
    Cov->NumberOfAssignedPerPage = PageCounts;
    Cov->NumberOfAssignedPerLargePage = LargePageCounts;
    Cov->NumberOfAssignedPerCacheLine = LineCounts;

    GraphCalculateAssignedMemoryCoverage(&Graph);
    if (Cov->NumberOfUsedGpuSectors != 1 ||
        Cov->NumberOfEmptyGpuSectors != 0) {
        return 36;
    }

    if (HasAvx2) {
        memset(PageCounts, 0, sizeof(PageCounts));
        memset(LargePageCounts, 0, sizeof(LargePageCounts));
        memset(LineCounts, 0, sizeof(LineCounts));
        memset(&Graph, 0, sizeof(Graph));
        Graph.NumberOfVertices = 8;
        Graph.Assigned = MixedBuf;
        Cov = &Graph.AssignedMemoryCoverage;
        Cov->TotalNumberOfPages = 1;
        Cov->TotalNumberOfLargePages = 1;
        Cov->TotalNumberOfCacheLines = 1;
        Cov->TotalNumberOfGpuSectors = 0;
        Cov->NumberOfAssignedPerPage = PageCounts;
        Cov->NumberOfAssignedPerLargePage = LargePageCounts;
        Cov->NumberOfAssignedPerCacheLine = LineCounts;

        GraphCalculateAssignedMemoryCoverage_AVX2(&Graph);
        if (Cov->NumberOfUsedGpuSectors != 1 ||
            Cov->NumberOfEmptyGpuSectors != 0) {
            return 37;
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
    __declspec(align(32)) static USHORT Assigned16Buf[96];
#else
    static ULONG AssignedBuf[48] __attribute__((aligned(32)));
    static USHORT Assigned16Buf[96] __attribute__((aligned(32)));
#endif
    static ASSIGNED_PAGE_COUNT PageCountsA[1];
    static ASSIGNED_LARGE_PAGE_COUNT LargePageCountsA[1];
    static ASSIGNED_CACHE_LINE_COUNT LineCountsA[3];
    static ASSIGNED_PAGE_COUNT PageCountsB[1];
    static ASSIGNED_LARGE_PAGE_COUNT LargePageCountsB[1];
    static ASSIGNED_CACHE_LINE_COUNT LineCountsB[3];
    static ASSIGNED16_PAGE_COUNT Page16Counts[1];
    static ASSIGNED16_LARGE_PAGE_COUNT LargePage16Counts[1];
    static ASSIGNED16_CACHE_LINE_COUNT Line16Counts[3];
    static GRAPH GraphScalar;
    static GRAPH GraphAvx2;
    static GRAPH Graph16;
    PASSIGNED_MEMORY_COVERAGE CovA;
    PASSIGNED_MEMORY_COVERAGE CovB;
    PASSIGNED16_MEMORY_COVERAGE Cov16;
    BOOLEAN HasAvx2;
    ULONG Index;

    HasAvx2 = HostSupportsAvx2();
    memset(AssignedBuf, 0, sizeof(AssignedBuf));
    memset(PageCountsA, 0, sizeof(PageCountsA));
    memset(LargePageCountsA, 0, sizeof(LargePageCountsA));
    memset(LineCountsA, 0, sizeof(LineCountsA));
    memset(PageCountsB, 0, sizeof(PageCountsB));
    memset(LargePageCountsB, 0, sizeof(LargePageCountsB));
    memset(LineCountsB, 0, sizeof(LineCountsB));
    memset(&GraphScalar, 0, sizeof(GraphScalar));
    memset(&GraphAvx2, 0, sizeof(GraphAvx2));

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
        !(CovA->GpuSectorRank > 0.74) ||
        !(CovA->GpuSectorRank < 0.75)) {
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
            CovB->GpuSectorScore != CovA->GpuSectorScore ||
            !(CovB->GpuSectorRank == CovA->GpuSectorRank)) {
            return 5;
        }
    }

    //
    // Verify Assigned16 full-table GPU sector (16 USHORTs / 32B), 128B GPU
    // cache-line (64 USHORTs / 128B), rank, and TotalNumberOfGpuSectors == 0
    // fallback.
    //

    memset(Assigned16Buf, 0, sizeof(Assigned16Buf));
    memset(Page16Counts, 0, sizeof(Page16Counts));
    memset(LargePage16Counts, 0, sizeof(LargePage16Counts));
    memset(Line16Counts, 0, sizeof(Line16Counts));
    memset(&Graph16, 0, sizeof(Graph16));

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
        Cov16->GpuSectorScore != (256ULL + 16ULL) ||
        !(Cov16->GpuSectorRank > 0.84) ||
        !(Cov16->GpuSectorRank < 0.86)) {
        return 6;
    }

    //
    // Multi-cache-line Assigned16 with an odd GPU sector tail (70 USHORTs =
    // 5 GPU sectors across 3 host cache lines), poisoning [70..95] with 0xBEEF.
    //

    memset(Assigned16Buf, 0, sizeof(Assigned16Buf));
    memset(Page16Counts, 0, sizeof(Page16Counts));
    memset(LargePage16Counts, 0, sizeof(LargePage16Counts));
    memset(Line16Counts, 0, sizeof(Line16Counts));
    memset(&Graph16, 0, sizeof(Graph16));

    Assigned16Buf[0] = 1;
    Assigned16Buf[17] = 2;
    Assigned16Buf[64] = 3;
    Assigned16Buf[69] = 4;
    for (Index = 70; Index < 96; Index++) {
        Assigned16Buf[Index] = 0xBEEFu;
    }

    Graph16.Flags.UsingAssigned16 = TRUE;
    Graph16.NumberOfVertices = 70;
    Graph16.Assigned16 = Assigned16Buf;
    Cov16 = &Graph16.Assigned16MemoryCoverage;
    Cov16->TotalNumberOfPages = 1;
    Cov16->TotalNumberOfLargePages = 1;
    Cov16->TotalNumberOfCacheLines = 3;
    Cov16->TotalNumberOfGpuSectors = 5;
    Cov16->TotalNumberOfGpuCacheLines = 2;
    Cov16->NumberOfAssignedPerPage = Page16Counts;
    Cov16->NumberOfAssignedPerLargePage = LargePage16Counts;
    Cov16->NumberOfAssignedPerCacheLine = Line16Counts;

    GraphCalculateAssigned16MemoryCoverage(&Graph16);
    if (Cov16->TotalNumberOfAssigned != 4 ||
        Cov16->NumberOfUsedGpuSectors != 3 ||
        Cov16->NumberOfEmptyGpuSectors != 2 ||
        Cov16->NumberOfAssignedPerGpuSectorCounts[0] != 2 ||
        Cov16->NumberOfAssignedPerGpuSectorCounts[1] != 2 ||
        Cov16->NumberOfAssignedPerGpuSectorCounts[2] != 1 ||
        Cov16->NumberOfUsedGpuCacheLines != 2 ||
        Cov16->NumberOfEmptyGpuCacheLines != 0 ||
        Cov16->MaxAssignedPerGpuCacheLineCount != 2 ||
        Cov16->GpuSectorScore != 6ULL) {
        return 7;
    }

    //
    // Exercise both nonempty AVX2 partial-sector tail loops (NumberOfVertices =
    // 5 -> partial sector 0; NumberOfVertices = 13 -> full sector 0 + partial
    // sector 1) with poisoned trailing elements.
    //

    {
        static const ULONG PartialLengths[2] = { 5u, 13u };
        ULONG CaseIndex;
        ULONG VertCount;
        ULONG SectorTotal;

        for (CaseIndex = 0; CaseIndex < 2u; CaseIndex++) {
            VertCount = PartialLengths[CaseIndex];
            SectorTotal = (VertCount + 7u) >> 3;

            memset(AssignedBuf, 0, sizeof(AssignedBuf));
            AssignedBuf[0] = 10u;
            AssignedBuf[4] = 20u;
            if (VertCount > 8u) {
                AssignedBuf[8] = 30u;
                AssignedBuf[12] = 0x80000005u;
            }
            for (Index = VertCount; Index < 48u; Index++) {
                AssignedBuf[Index] = 0xDEADBEEFu;
            }

            memset(PageCountsA, 0, sizeof(PageCountsA));
            memset(LargePageCountsA, 0, sizeof(LargePageCountsA));
            memset(LineCountsA, 0, sizeof(LineCountsA));
            memset(&GraphScalar, 0, sizeof(GraphScalar));
            GraphScalar.NumberOfVertices = VertCount;
            GraphScalar.Assigned = AssignedBuf;
            CovA = &GraphScalar.AssignedMemoryCoverage;
            CovA->TotalNumberOfPages = 1;
            CovA->TotalNumberOfLargePages = 1;
            CovA->TotalNumberOfCacheLines = 1;
            CovA->TotalNumberOfGpuSectors = SectorTotal;
            CovA->TotalNumberOfGpuCacheLines = 1;
            CovA->NumberOfAssignedPerPage = PageCountsA;
            CovA->NumberOfAssignedPerLargePage = LargePageCountsA;
            CovA->NumberOfAssignedPerCacheLine = LineCountsA;
            GraphCalculateAssignedMemoryCoverage(&GraphScalar);

            if (CovA->TotalNumberOfAssigned != (VertCount > 8u ? 4u : 2u) ||
                CovA->NumberOfUsedGpuSectors != SectorTotal ||
                CovA->NumberOfEmptyGpuSectors != 0u) {
                return 10;
            }

            if (HasAvx2) {
                memset(PageCountsB, 0, sizeof(PageCountsB));
                memset(LargePageCountsB, 0, sizeof(LargePageCountsB));
                memset(LineCountsB, 0, sizeof(LineCountsB));
                memset(&GraphAvx2, 0, sizeof(GraphAvx2));
                GraphAvx2.NumberOfVertices = VertCount;
                GraphAvx2.Assigned = AssignedBuf;
                CovB = &GraphAvx2.AssignedMemoryCoverage;
                CovB->TotalNumberOfPages = 1;
                CovB->TotalNumberOfLargePages = 1;
                CovB->TotalNumberOfCacheLines = 1;
                CovB->TotalNumberOfGpuSectors = SectorTotal;
                CovB->TotalNumberOfGpuCacheLines = 1;
                CovB->NumberOfAssignedPerPage = PageCountsB;
                CovB->NumberOfAssignedPerLargePage = LargePageCountsB;
                CovB->NumberOfAssignedPerCacheLine = LineCountsB;
                GraphCalculateAssignedMemoryCoverage_AVX2(&GraphAvx2);

                if (CovB->TotalNumberOfAssigned !=
                        CovA->TotalNumberOfAssigned ||
                    CovB->NumberOfUsedGpuSectors !=
                        CovA->NumberOfUsedGpuSectors ||
                    CovB->NumberOfEmptyGpuSectors !=
                        CovA->NumberOfEmptyGpuSectors ||
                    CovB->GpuSectorScore != CovA->GpuSectorScore) {
                    return 11;
                }
            }
        }
    }

    //
    // Zero-assigned score and rank checks for Assigned32 and Assigned16.
    //

    memset(AssignedBuf, 0, sizeof(AssignedBuf));
    memset(PageCountsA, 0, sizeof(PageCountsA));
    memset(LargePageCountsA, 0, sizeof(LargePageCountsA));
    memset(LineCountsA, 0, sizeof(LineCountsA));
    memset(&GraphScalar, 0, sizeof(GraphScalar));
    GraphScalar.NumberOfVertices = 16;
    GraphScalar.Assigned = AssignedBuf;
    CovA = &GraphScalar.AssignedMemoryCoverage;
    CovA->TotalNumberOfPages = 1;
    CovA->TotalNumberOfLargePages = 1;
    CovA->TotalNumberOfCacheLines = 1;
    CovA->TotalNumberOfGpuSectors = 2;
    CovA->TotalNumberOfGpuCacheLines = 1;
    CovA->NumberOfAssignedPerPage = PageCountsA;
    CovA->NumberOfAssignedPerLargePage = LargePageCountsA;
    CovA->NumberOfAssignedPerCacheLine = LineCountsA;
    GraphCalculateAssignedMemoryCoverage(&GraphScalar);
    if (CovA->GpuSectorScore != 0ULL || !(CovA->GpuSectorRank == 0.0)) {
        return 8;
    }

    memset(Assigned16Buf, 0, sizeof(Assigned16Buf));
    memset(Page16Counts, 0, sizeof(Page16Counts));
    memset(LargePage16Counts, 0, sizeof(LargePage16Counts));
    memset(Line16Counts, 0, sizeof(Line16Counts));
    memset(&Graph16, 0, sizeof(Graph16));
    Graph16.Flags.UsingAssigned16 = TRUE;
    Graph16.NumberOfVertices = 32;
    Graph16.Assigned16 = Assigned16Buf;
    Cov16 = &Graph16.Assigned16MemoryCoverage;
    Cov16->TotalNumberOfPages = 1;
    Cov16->TotalNumberOfLargePages = 1;
    Cov16->TotalNumberOfCacheLines = 1;
    Cov16->TotalNumberOfGpuSectors = 2;
    Cov16->TotalNumberOfGpuCacheLines = 1;
    Cov16->NumberOfAssignedPerPage = Page16Counts;
    Cov16->NumberOfAssignedPerLargePage = LargePage16Counts;
    Cov16->NumberOfAssignedPerCacheLine = Line16Counts;
    GraphCalculateAssigned16MemoryCoverage(&Graph16);
    if (Cov16->GpuSectorScore != 0ULL || !(Cov16->GpuSectorRank == 0.0)) {
        return 9;
    }

    return 0;
}

#ifdef PH_WINDOWS
static
VOID
CALLBACK
NoopFinishedWorkCallback(
    _Inout_ PTP_CALLBACK_INSTANCE Instance,
    _Inout_opt_ PVOID Parameter,
    _Inout_ PTP_WORK Work
    )
{
    UNREFERENCED_PARAMETER(Instance);
    UNREFERENCED_PARAMETER(Parameter);
    UNREFERENCED_PARAMETER(Work);
}
#endif

static
INT
TestSubsetSectorTies(
    VOID
    )
{
    static PERFECT_HASH_CONTEXT Context;
    static PERFECT_HASH_TABLE Table;
    static GRAPH Incumbent;
    static GRAPH Candidate;
    static const PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Types[] = {
        BestCoverageTypeLowestNumberOfGpuSectorsUsedByKeysSubsetId,
        BestCoverageTypeLowestGpuSectorsThenCacheLinesId
    };
    PGRAPH Next;
    ULONG Index;
    HRESULT Result;
    INT Status = 0;

    Context.Table = &Table;
    Context.FixedAttempts = 4;
    Context.NewBestGraphFoundEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (!Context.NewBestGraphFoundEvent) {
        return 107;
    }
    if (!InitializeCriticalSectionAndSpinCount(
            &Context.BestGraphCriticalSection,
            4000)) {
        CloseEvent(Context.NewBestGraphFoundEvent);
        return 111;
    }
    Incumbent.Context = &Context;
    Candidate.Context = &Context;
    Incumbent.AssignedMemoryCoverage.NumberOfUsedGpuSectors = 4;
    Incumbent.AssignedMemoryCoverage.NumberOfUsedCacheLines = 3;
    Candidate.AssignedMemoryCoverage.NumberOfUsedGpuSectors = 4;

    for (Index = 0; Index < ARRAYSIZE(Types); Index++) {
        Context.BestCoverageType = Types[Index];
        Context.BestGraph = &Incumbent;
        Context.NewBestGraphCount = 1;
        Context.EqualBestGraphCount = 0;
        Context.CurrentBestGraphEqualCount = 0;

        //
        // Both predicates retain the incumbent on an exact tie.
        //

        Next = NULL;
        Candidate.AssignedMemoryCoverage.NumberOfUsedCacheLines = 3;
        Result = GraphRegisterSolved(&Candidate, &Next);
        if (Result != PH_S_CONTINUE_GRAPH_SOLVING ||
            Context.BestGraph != &Incumbent ||
            Context.EqualBestGraphCount != 1) {
            Status = 108;
            break;
        }

        //
        // Only the composite rule rewards fewer 64-byte lines.
        //

        Candidate.AssignedMemoryCoverage.NumberOfUsedCacheLines = 2;
        Result = GraphRegisterSolved(&Candidate, &Next);
        if (Types[Index] == BestCoverageTypeLowestGpuSectorsThenCacheLinesId) {
            if (Result != PH_S_USE_NEW_GRAPH_FOR_SOLVING ||
                Context.BestGraph != &Candidate || Next != &Incumbent ||
                Context.EqualBestGraphCount != 1 ||
                Context.BestGraphInfo[1].Value != 4) {
                Status = 109;
            }
        } else if (Result != PH_S_CONTINUE_GRAPH_SOLVING ||
                   Context.BestGraph != &Incumbent ||
                   Context.EqualBestGraphCount != 2) {
            Status = 110;
            break;
        }
    }

    //
    // The 16-bit fallback also compares the secondary score. A worse
    // line count with equal sectors is neither a win nor an exact tie.
    //

    if (!Status) {
        Context.BestCoverageType =
            BestCoverageTypeLowestGpuSectorsThenCacheLinesId;
        Context.BestGraph = &Incumbent;
        Context.EqualBestGraphCount = 0;
        Incumbent.Flags.UsingAssigned16 = TRUE;
        Candidate.Flags.UsingAssigned16 = TRUE;
        Incumbent.Assigned16MemoryCoverage.NumberOfUsedGpuSectors = 4;
        Incumbent.Assigned16MemoryCoverage.NumberOfUsedCacheLines = 3;
        Candidate.Assigned16MemoryCoverage.NumberOfUsedGpuSectors = 4;
        Candidate.Assigned16MemoryCoverage.NumberOfUsedCacheLines = 4;
        Next = NULL;
        Result = GraphRegisterSolved16(&Candidate, &Next);
        if (Result != PH_S_CONTINUE_GRAPH_SOLVING ||
            Context.BestGraph != &Incumbent || Context.EqualBestGraphCount) {
            Status = 112;
        }
    }

    DeleteCriticalSection(&Context.BestGraphCriticalSection);
    CloseEvent(Context.NewBestGraphFoundEvent);
    return Status;
}

static
INT
TestGraphRegistrationBoundsAndTargetFound(
    VOID
    )
{
    static PERFECT_HASH_CONTEXT RegContext;
    static PERFECT_HASH_TABLE RegTable;
    static GRAPH Winner32;
    static GRAPH Spare32;
    static GRAPH Winner16;
    static GRAPH Spare16;
    PGRAPH NextGraph = NULL;
    PTP_WORK DummyWork = NULL;
    HANDLE NewBestEvent;
    HRESULT Result;

#ifdef PH_WINDOWS
    DummyWork = CreateThreadpoolWork(NoopFinishedWorkCallback, NULL, NULL);
    if (DummyWork == NULL) {
        return 50;
    }
#endif

    NewBestEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (NewBestEvent == NULL) {
#ifdef PH_WINDOWS
        CloseThreadpoolWork(DummyWork);
#endif
        return 51;
    }

    //
    // 1. Assigned32 HighestMaxAssignedPerGpuSectorCount at exact ceiling 8
    //    with --BestCoverageTargetValue=8 must stop solving AND mark
    //    Context->State.BestCoverageTargetValueFound = TRUE.
    //

    memset(&RegContext, 0, sizeof(RegContext));
    memset(&RegTable, 0, sizeof(RegTable));
    memset(&Winner32, 0, sizeof(Winner32));
    memset(&Spare32, 0, sizeof(Spare32));
    (VOID)InitializeCriticalSectionAndSpinCount(
        &RegContext.BestGraphCriticalSection,
        4000
    );
    RegContext.Table = &RegTable;
    RegContext.Frequency.QuadPart = 1000000LL;
    RegContext.FinishedWork = DummyWork;
    RegContext.NewBestGraphFoundEvent = NewBestEvent;
    RegContext.BestCoverageType =
        BestCoverageTypeHighestMaxAssignedPerGpuSectorCountId;
    RegContext.BestCoverageAttempts = 10;
    RegContext.State.HasBestCoverageTargetValue = TRUE;
    RegContext.State.BestCoverageTargetValueIsDouble = FALSE;
    RegContext.BestCoverageTargetValue.AsULongLong = 8ULL;

    Winner32.Context = &RegContext;
    Spare32.Context = &RegContext;
    Spare32.Flags.IsSpare = TRUE;
    RegContext.SpareGraph = &Spare32;
    Winner32.NumberOfKeys = 8;
    Winner32.AssignedMemoryCoverage.TotalNumberOfGpuSectors = 4;
    Winner32.AssignedMemoryCoverage.MaxAssignedPerGpuSectorCount = 8;

    Result = GraphRegisterSolved(&Winner32, &NextGraph);
#ifdef PH_WINDOWS
    WaitForThreadpoolWorkCallbacks(DummyWork, FALSE);
#endif
    DeleteCriticalSection(&RegContext.BestGraphCriticalSection);

    if (Result != PH_S_GRAPH_SOLVING_STOPPED ||
        NextGraph != NULL ||
        RegContext.State.BestCoverageTargetValueFound == FALSE) {
        CloseEvent(NewBestEvent);
#ifdef PH_WINDOWS
        CloseThreadpoolWork(DummyWork);
#endif
        return 52;
    }

    //
    // 2. Assigned32 64-bit GpuSectorScore target 4294967296ULL (2^32) must NOT
    //    wrap to 0 and match a small score on registration.
    //

    ResetEvent(NewBestEvent);
    memset(&RegContext, 0, sizeof(RegContext));
    memset(&Winner32, 0, sizeof(Winner32));
    memset(&Spare32, 0, sizeof(Spare32));
    (VOID)InitializeCriticalSectionAndSpinCount(
        &RegContext.BestGraphCriticalSection,
        4000
    );
    RegContext.Table = &RegTable;
    RegContext.Frequency.QuadPart = 1000000LL;
    RegContext.FinishedWork = DummyWork;
    RegContext.NewBestGraphFoundEvent = NewBestEvent;
    RegContext.BestCoverageType = BestCoverageTypeHighestGpuSectorScoreId;
    RegContext.BestCoverageAttempts = 10;
    RegContext.State.HasBestCoverageTargetValue = TRUE;
    RegContext.State.BestCoverageTargetValueIsDouble = FALSE;
    RegContext.BestCoverageTargetValue.AsULongLong = 4294967296ULL;

    Winner32.Context = &RegContext;
    Spare32.Context = &RegContext;
    Spare32.Flags.IsSpare = TRUE;
    RegContext.SpareGraph = &Spare32;
    Winner32.NumberOfKeys = 8;
    Winner32.AssignedMemoryCoverage.GpuSectorScore = 64ULL;

    NextGraph = NULL;
    Result = GraphRegisterSolved(&Winner32, &NextGraph);
#ifdef PH_WINDOWS
    WaitForThreadpoolWorkCallbacks(DummyWork, FALSE);
#endif
    DeleteCriticalSection(&RegContext.BestGraphCriticalSection);

    if (Result != PH_S_USE_NEW_GRAPH_FOR_SOLVING ||
        NextGraph != &Spare32 ||
        RegContext.State.BestCoverageTargetValueFound != FALSE) {
        CloseEvent(NewBestEvent);
#ifdef PH_WINDOWS
        CloseThreadpoolWork(DummyWork);
#endif
        return 53;
    }

    //
    // 3. Assigned16 HighestNumberOfEmptyGpuSectors with NumberOfKeys >= 2
    //    stops early at TotalNumberOfGpuSectors - 1 = 3 and sets
    //    BestCoverageTargetValueFound when target is 3.
    //

    ResetEvent(NewBestEvent);
    memset(&RegContext, 0, sizeof(RegContext));
    memset(&Winner16, 0, sizeof(Winner16));
    memset(&Spare16, 0, sizeof(Spare16));
    (VOID)InitializeCriticalSectionAndSpinCount(
        &RegContext.BestGraphCriticalSection,
        4000
    );
    RegContext.Table = &RegTable;
    RegContext.Frequency.QuadPart = 1000000LL;
    RegContext.FinishedWork = DummyWork;
    RegContext.NewBestGraphFoundEvent = NewBestEvent;
    RegContext.BestCoverageType =
        BestCoverageTypeHighestNumberOfEmptyGpuSectorsId;
    RegContext.BestCoverageAttempts = 10;
    RegContext.State.HasBestCoverageTargetValue = TRUE;
    RegContext.State.BestCoverageTargetValueIsDouble = FALSE;
    RegContext.BestCoverageTargetValue.AsULongLong = 3ULL;

    Winner16.Context = &RegContext;
    Winner16.Flags.UsingAssigned16 = TRUE;
    Spare16.Context = &RegContext;
    Spare16.Flags.UsingAssigned16 = TRUE;
    Spare16.Flags.IsSpare = TRUE;
    RegContext.SpareGraph = &Spare16;
    Winner16.NumberOfKeys = 4;
    Winner16.Assigned16MemoryCoverage.TotalNumberOfGpuSectors = 4;
    Winner16.Assigned16MemoryCoverage.NumberOfEmptyGpuSectors = 3;

    NextGraph = NULL;
    Result = GraphRegisterSolved16(&Winner16, &NextGraph);
#ifdef PH_WINDOWS
    WaitForThreadpoolWorkCallbacks(DummyWork, FALSE);
#endif
    DeleteCriticalSection(&RegContext.BestGraphCriticalSection);

    if (Result != PH_S_GRAPH_SOLVING_STOPPED ||
        NextGraph != NULL ||
        RegContext.State.BestCoverageTargetValueFound == FALSE) {
        CloseEvent(NewBestEvent);
#ifdef PH_WINDOWS
        CloseThreadpoolWork(DummyWork);
#endif
        return 54;
    }

    //
    // 4. Independent ceiling stop WITHOUT any user target, plus losing-graph
    //    registration and negative-slope floating-point registration.
    //

    ResetEvent(NewBestEvent);
    memset(&RegContext, 0, sizeof(RegContext));
    memset(&Winner32, 0, sizeof(Winner32));
    memset(&Spare32, 0, sizeof(Spare32));
    (VOID)InitializeCriticalSectionAndSpinCount(
        &RegContext.BestGraphCriticalSection,
        4000
    );
    RegContext.Table = &RegTable;
    RegContext.Frequency.QuadPart = 1000000LL;
    RegContext.FinishedWork = DummyWork;
    RegContext.NewBestGraphFoundEvent = NewBestEvent;
    RegContext.BestCoverageType = BestCoverageTypeLowestSlopeId;
    RegContext.BestCoverageAttempts = 10;

    Winner32.Context = &RegContext;
    Spare32.Context = &RegContext;
    Spare32.Flags.IsSpare = TRUE;
    RegContext.SpareGraph = &Spare32;
    Winner32.NumberOfKeys = 8;
    Winner32.AssignedMemoryCoverage.Slope = -2.5;

    NextGraph = NULL;
    Result = GraphRegisterSolved(&Winner32, &NextGraph);
    if (Result != PH_S_USE_NEW_GRAPH_FOR_SOLVING || NextGraph != &Spare32) {
        DeleteCriticalSection(&RegContext.BestGraphCriticalSection);
        CloseEvent(NewBestEvent);
#ifdef PH_WINDOWS
        CloseThreadpoolWork(DummyWork);
#endif
        return 55;
    }

    //
    // Register a losing second graph (-1.25 > -2.5 for LowestSlope).
    //

    Spare32.NumberOfKeys = 8;
    Spare32.AssignedMemoryCoverage.Slope = -1.25;
    NextGraph = NULL;
    Result = GraphRegisterSolved(&Spare32, &NextGraph);
    DeleteCriticalSection(&RegContext.BestGraphCriticalSection);
    if (Result != PH_S_CONTINUE_GRAPH_SOLVING) {
        CloseEvent(NewBestEvent);
#ifdef PH_WINDOWS
        CloseThreadpoolWork(DummyWork);
#endif
        return 56;
    }

    //
    // Pure ceiling stop with HasBestCoverageTargetValue == FALSE on
    // HighestNumberOfEmptyGpuSectors, HighestNumberOfUsedGpuCacheLines, and
    // HighestNumberOfUsedGpuSectors.
    //

    ResetEvent(NewBestEvent);
    memset(&RegContext, 0, sizeof(RegContext));
    memset(&Winner16, 0, sizeof(Winner16));
    memset(&Spare16, 0, sizeof(Spare16));
    (VOID)InitializeCriticalSectionAndSpinCount(
        &RegContext.BestGraphCriticalSection,
        4000
    );
    RegContext.Table = &RegTable;
    RegContext.Frequency.QuadPart = 1000000LL;
    RegContext.FinishedWork = DummyWork;
    RegContext.NewBestGraphFoundEvent = NewBestEvent;
    RegContext.BestCoverageType =
        BestCoverageTypeHighestNumberOfEmptyGpuSectorsId;
    RegContext.BestCoverageAttempts = 10;

    Winner16.Context = &RegContext;
    Winner16.Flags.UsingAssigned16 = TRUE;
    Spare16.Context = &RegContext;
    Spare16.Flags.UsingAssigned16 = TRUE;
    Spare16.Flags.IsSpare = TRUE;
    RegContext.SpareGraph = &Spare16;
    Winner16.NumberOfKeys = 4;
    Winner16.Assigned16MemoryCoverage.TotalNumberOfGpuSectors = 4;
    Winner16.Assigned16MemoryCoverage.NumberOfEmptyGpuSectors = 3;

    NextGraph = NULL;
    Result = GraphRegisterSolved16(&Winner16, &NextGraph);
#ifdef PH_WINDOWS
    WaitForThreadpoolWorkCallbacks(DummyWork, FALSE);
#endif
    DeleteCriticalSection(&RegContext.BestGraphCriticalSection);

    if (Result != PH_S_GRAPH_SOLVING_STOPPED ||
        NextGraph != NULL ||
        RegContext.State.BestCoverageTargetValueFound != FALSE) {
        CloseEvent(NewBestEvent);
#ifdef PH_WINDOWS
        CloseThreadpoolWork(DummyWork);
#endif
        return 57;
    }

    ResetEvent(NewBestEvent);
    memset(&RegContext, 0, sizeof(RegContext));
    memset(&Winner32, 0, sizeof(Winner32));
    memset(&Spare32, 0, sizeof(Spare32));
    (VOID)InitializeCriticalSectionAndSpinCount(
        &RegContext.BestGraphCriticalSection,
        4000
    );
    RegContext.Table = &RegTable;
    RegContext.Frequency.QuadPart = 1000000LL;
    RegContext.FinishedWork = DummyWork;
    RegContext.NewBestGraphFoundEvent = NewBestEvent;
    RegContext.BestCoverageType =
        BestCoverageTypeHighestNumberOfUsedGpuCacheLinesId;
    RegContext.BestCoverageAttempts = 2;

    Winner32.Context = &RegContext;
    Spare32.Context = &RegContext;
    Spare32.Flags.IsSpare = TRUE;
    RegContext.SpareGraph = &Spare32;
    Winner32.NumberOfKeys = 2;
    Winner32.AssignedMemoryCoverage.TotalNumberOfGpuCacheLines = 1;
    Winner32.AssignedMemoryCoverage.NumberOfUsedGpuCacheLines = 1;

    NextGraph = NULL;
    Result = GraphRegisterSolved(&Winner32, &NextGraph);
#ifdef PH_WINDOWS
    WaitForThreadpoolWorkCallbacks(DummyWork, FALSE);
#endif
    DeleteCriticalSection(&RegContext.BestGraphCriticalSection);

    if (Result != PH_S_GRAPH_SOLVING_STOPPED || NextGraph != NULL) {
        CloseEvent(NewBestEvent);
#ifdef PH_WINDOWS
        CloseThreadpoolWork(DummyWork);
#endif
        return 58;
    }

    ResetEvent(NewBestEvent);
    memset(&RegContext, 0, sizeof(RegContext));
    memset(&Winner16, 0, sizeof(Winner16));
    memset(&Spare16, 0, sizeof(Spare16));
    (VOID)InitializeCriticalSectionAndSpinCount(
        &RegContext.BestGraphCriticalSection,
        4000
    );
    RegContext.Table = &RegTable;
    RegContext.Frequency.QuadPart = 1000000LL;
    RegContext.FinishedWork = DummyWork;
    RegContext.NewBestGraphFoundEvent = NewBestEvent;
    RegContext.BestCoverageType =
        BestCoverageTypeHighestNumberOfUsedGpuSectorsId;
    RegContext.BestCoverageAttempts = 2;

    Winner16.Context = &RegContext;
    Winner16.Flags.UsingAssigned16 = TRUE;
    Spare16.Context = &RegContext;
    Spare16.Flags.UsingAssigned16 = TRUE;
    Spare16.Flags.IsSpare = TRUE;
    RegContext.SpareGraph = &Spare16;
    Winner16.NumberOfKeys = 2;
    Winner16.Assigned16MemoryCoverage.TotalNumberOfGpuSectors = 1;
    Winner16.Assigned16MemoryCoverage.NumberOfUsedGpuSectors = 1;

    NextGraph = NULL;
    Result = GraphRegisterSolved16(&Winner16, &NextGraph);
#ifdef PH_WINDOWS
    WaitForThreadpoolWorkCallbacks(DummyWork, FALSE);
#endif
    DeleteCriticalSection(&RegContext.BestGraphCriticalSection);

    if (Result != PH_S_GRAPH_SOLVING_STOPPED || NextGraph != NULL) {
        CloseEvent(NewBestEvent);
#ifdef PH_WINDOWS
        CloseThreadpoolWork(DummyWork);
#endif
        return 59;
    }

    //
    // Subset ceiling clamp: a 2-key subset has at most 4 vertex endpoints, so
    // HighestNumberOfGpuCacheLinesUsedByKeysSubset must stop at 4 even in a
    // 32-line table.
    //

    {
        static KEYS_SUBSET SmallSubset;

        memset(&SmallSubset, 0, sizeof(SmallSubset));
        SmallSubset.NumberOfValues = 2;

        ResetEvent(NewBestEvent);
        memset(&RegContext, 0, sizeof(RegContext));
        memset(&Winner32, 0, sizeof(Winner32));
        memset(&Spare32, 0, sizeof(Spare32));
        (VOID)InitializeCriticalSectionAndSpinCount(
            &RegContext.BestGraphCriticalSection,
            4000
        );
        RegContext.Table = &RegTable;
        RegContext.KeysSubset = &SmallSubset;
        RegContext.Frequency.QuadPart = 1000000LL;
        RegContext.FinishedWork = DummyWork;
        RegContext.NewBestGraphFoundEvent = NewBestEvent;
        RegContext.BestCoverageType =
            BestCoverageTypeHighestNumberOfGpuCacheLinesUsedByKeysSubsetId;
        RegContext.BestCoverageAttempts = 2;

        Winner32.Context = &RegContext;
        Spare32.Context = &RegContext;
        Spare32.Flags.IsSpare = TRUE;
        RegContext.SpareGraph = &Spare32;
        Winner32.NumberOfKeys = 64;
        Winner32.AssignedMemoryCoverage.TotalNumberOfGpuCacheLines = 32;
        Winner32.AssignedMemoryCoverage.NumberOfGpuCacheLinesUsedByKeysSubset =
            4;

        NextGraph = NULL;
        Result = GraphRegisterSolved(&Winner32, &NextGraph);
#ifdef PH_WINDOWS
        WaitForThreadpoolWorkCallbacks(DummyWork, FALSE);
#endif
        DeleteCriticalSection(&RegContext.BestGraphCriticalSection);
    }

    CloseEvent(NewBestEvent);
#ifdef PH_WINDOWS
    CloseThreadpoolWork(DummyWork);
#endif

    if (Result != PH_S_GRAPH_SOLVING_STOPPED || NextGraph != NULL) {
        return 65;
    }

    return 0;
}

#ifdef PH_WINDOWS
static
PVOID
STDAPICALLTYPE
TestDtoaCalloc(
    _In_ PALLOCATOR Allocator,
    _In_ SIZE_T NumberOfElements,
    _In_ SIZE_T ElementSize
    )
{
    UNREFERENCED_PARAMETER(Allocator);
    return calloc(NumberOfElements, ElementSize);
}

static
VOID
STDAPICALLTYPE
TestDtoaFree(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Address
    )
{
    UNREFERENCED_PARAMETER(Allocator);
    free(Address);
}

static
BOOLEAN
TestDtoaFixedPointLimits(
    VOID
    )
{
    INT Mode;

    for (Mode = 3; Mode <= 9; Mode += 2) {
        INT Decimal = 0;
        INT Sign = -1;
        PCHAR End = NULL;
        PCHAR Digits;

        Digits = _dtoa(1.0, Mode, INT_MIN, &Decimal, &Sign, &End);
        if (Digits) {
            _freedtoa(Digits);
            return FALSE;
        }

        Digits = _dtoa(1.0, Mode, INT_MIN + 1, &Decimal, &Sign, &End);
        if (!Digits) {
            return FALSE;
        }
        if (*Digits || End != Digits || Decimal != INT_MAX || Sign != 0) {
            _freedtoa(Digits);
            return FALSE;
        }
        _freedtoa(Digits);
    }
    return TRUE;
}
#endif

static
INT
TestScoreTargetBackwardsCompatAndDoubleFormat(
    VOID
    )
{
    static PERFECT_HASH_TABLE ValTable;
    static PERFECT_HASH_CONTEXT ValContext;
    static PERFECT_HASH_KEYS ValKeys;
    static PERFECT_HASH_TABLE_CREATE_PARAMETER Params[6];
    static PERFECT_HASH_TABLE_CREATE_PARAMETERS CreateParams;
#ifdef PH_WINDOWS
    static ALLOCATOR_VTBL DtoaVtbl;
    static ALLOCATOR DtoaAllocator;
#endif
    static const DOUBLE DoubleInputs[4] = { 2.0, -1.0, 20.0, 0.5 };
    CHAR NumberBuf[64];
    PCHAR Cursor;
    PCHAR EndPtr;
    DOUBLE Parsed;
    ULONG Index;
    HRESULT Result;

    //
    // 1. AppendDoubleToCharBuffer must format integral doubles (2.0, -1.0,
    //    20.0) with an explicit decimal point on both POSIX and Windows _dtoa.
    //

#ifdef PH_WINDOWS
    memset(&DtoaVtbl, 0, sizeof(DtoaVtbl));
    memset(&DtoaAllocator, 0, sizeof(DtoaAllocator));
    DtoaVtbl.Calloc = TestDtoaCalloc;
    DtoaVtbl.Free = TestDtoaFree;
    DtoaAllocator.Vtbl = &DtoaVtbl;
    _dtoa_Allocator = &DtoaAllocator;
    if (!TestDtoaFixedPointLimits()) {
        _dtoa_Allocator = NULL;
        return 112;
    }
#endif

    for (Index = 0; Index < ARRAYSIZE(DoubleInputs); Index++) {
        memset(NumberBuf, 0, sizeof(NumberBuf));
        Cursor = NumberBuf;
        AppendDoubleToCharBuffer(&Cursor, DoubleInputs[Index]);
        if (!Cursor || Cursor <= NumberBuf ||
            Cursor >= NumberBuf + sizeof(NumberBuf) || *Cursor != '\0' ||
            !memchr(NumberBuf, '.', (SIZE_T)(Cursor - NumberBuf))) {
#ifdef PH_WINDOWS
            _dtoa_Allocator = NULL;
#endif
            return 60;
        }
        NumberBuf[ARRAYSIZE(NumberBuf) - 1] = '\0';
        EndPtr = NULL;
        Parsed = strtod(NumberBuf, &EndPtr);
        if (EndPtr != Cursor ||
            Parsed < DoubleInputs[Index] - 1e-6 ||
            Parsed > DoubleInputs[Index] + 1e-6) {
#ifdef PH_WINDOWS
            _dtoa_Allocator = NULL;
#endif
            return 61;
        }
    }

#ifdef PH_WINDOWS
    _dtoa_Allocator = NULL;
#endif

    //
    // 2. Legacy C callers passing HighestScore with Param->AsULong = 8 and a
    //    dirty upper DWORD (0x100000000ULL) must preserve AsULong == 8 when
    //    Flags.BestCoverageTargetValueIsULongLong is FALSE, while opting into
    //    Flags.BestCoverageTargetValueIsULongLong == TRUE (or using a newer
    //    64-bit predicate) reads the full 64-bit AsULongLong.
    //

    memset(&ValTable, 0, sizeof(ValTable));
    memset(&ValContext, 0, sizeof(ValContext));
    memset(&ValKeys, 0, sizeof(ValKeys));
    memset(Params, 0, sizeof(Params));
    memset(&CreateParams, 0, sizeof(CreateParams));

    ValKeys.NumberOfKeys.QuadPart = 64ULL;
    ValTable.Context = &ValContext;
    ValTable.Keys = &ValKeys;
    ValTable.MaskFunctionId = PerfectHashAndMaskFunctionId;
    ValTable.TableCreateParameters = &CreateParams;

    Params[0].Id = TableCreateParameterBestCoverageTypeId;
    Params[0].AsBestCoverageType = BestCoverageTypeHighestScoreId;
    Params[1].Id = TableCreateParameterBestCoverageTargetValueId;
    Params[1].AsULongLong = 0x0000000100000000ULL;
    Params[1].AsULong = 8u;

    CreateParams.SizeOfStruct = sizeof(CreateParams);
    CreateParams.NumberOfElements = 2;
    CreateParams.Params = Params;
    CreateParams.Flags.HasBestCoverageTargetValue = TRUE;
    CreateParams.Flags.BestCoverageTargetValueIsULongLong = FALSE;

    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) ||
        ValContext.BestCoverageTargetValue.AsULongLong != 8ULL) {
        return 62;
    }

    CreateParams.Flags.BestCoverageTargetValueIsULongLong = TRUE;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) ||
        ValContext.BestCoverageTargetValue.AsULongLong !=
            0x0000000100000008ULL) {
        return 63;
    }

    CreateParams.Flags.BestCoverageTargetValueIsULongLong = FALSE;
    for (Index = BestCoverageTypeHighestGpuSectorScoreId;
         Index < BestCoverageTypeInvalidId;
         Index++) {
        Params[0].AsBestCoverageType =
            (PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID)Index;
        if (!DoesBestCoverageTypeUseULongLong(Params[0].AsBestCoverageType)) {
            continue;
        }
        Result = PerfectHashTableValidateCreateParameters(&ValTable);
        if (FAILED(Result) ||
            ValContext.BestCoverageTargetValue.AsULongLong !=
                0x0000000100000008ULL) {
            return 64;
        }
    }
    Params[0].AsBestCoverageType = BestCoverageTypeHighestGpuSectorScoreId;

    //
    // A shard on this same context must ignore a prior coverage target.
    //

    ValKeys.NumberOfKeys.QuadPart = 1024;
    CreateParams.NumberOfElements = 2;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) || !ValContext.State.HasBestCoverageTargetValue) {
        return 66;
    }

    ValContext.Table = &ValTable;
    ValContext.RngId = PerfectHashRngPhilox43210Id;
    ValContext.MaximumConcurrency = 1;
    ValTable.AlgorithmId = PerfectHashChm02AlgorithmId;
    ValTable.TableCreateFlags.SkipMemoryCoverageInFirstGraphWinsMode = TRUE;
    CreateParams.Flags.AsULong = 0;
    CreateParams.NumberOfElements = 4;
    memset(Params, 0, sizeof(Params));
    Params[0].Id = TableCreateParameterCuAttemptShardId;
    Params[0].AsCuAttemptShard[1] = 8;
    Params[1].Id = TableCreateParameterCuConcurrencyId;
    Params[1].AsULong = 1;
    Params[2].Id = TableCreateParameterTableElementsId;
    Params[2].AsULongLong = 4096;
    Params[3].Id = TableCreateParameterMaxSolveAttemptsId;
    Params[3].AsULong = 9;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) || ValContext.State.HasBestCoverageTargetValue ||
        ValContext.MaxSolveAttempts != 9) {
        return 67;
    }

    //
    // Reject explicit coverage even below the minimum key count. A larger
    // unsharded retry must still stop at its first solution.
    //

    ValKeys.NumberOfKeys.QuadPart = 128;
    Params[4].Id = TableCreateParameterBestCoverageTypeId;
    Params[4].AsBestCoverageType = BestCoverageTypeHighestScoreId;
    Params[5].Id = TableCreateParameterBestCoverageTargetValueId;
    Params[5].AsULong = 1;
    CreateParams.NumberOfElements = ARRAYSIZE(Params);
    CreateParams.Flags.HasBestCoverageTargetValue = TRUE;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS) {
        return 69;
    }

    //
    // A native caller may omit the required type. Reject the shard
    // before interpreting its unsupported target.
    //

    ValContext.BestCoverageType = BestCoverageTypeNullId;
    ValTable.TableCreateFlags.FindBestGraph = TRUE;
    Params[4] = Params[5];
    CreateParams.NumberOfElements = 5;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS) {
        return 73;
    }

    ValTable.TableCreateFlags.FindBestGraph = FALSE;
    ValKeys.NumberOfKeys.QuadPart = 1024;
    CreateParams.Flags.AsULong = 0;
    CreateParams.Params = &Params[1];
    CreateParams.NumberOfElements = 3;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) || ValContext.State.HasBestCoverageTargetValue ||
        !ValContext.State.FirstSolvedGraphWins) {
        return 70;
    }

    CreateParams.Params = Params;
    CreateParams.NumberOfElements = 5;
    Params[4].Id = TableCreateParameterFixedAttemptsId;
    Params[4].AsULong = 1;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS) {
        return 71;
    }

    Params[4].Id = TableCreateParameterMaxAttemptsId;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS) {
        return 68;
    }

    Params[4].Id = TableCreateParameterMinAttemptsId;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS) {
        return 74;
    }

    CreateParams.NumberOfElements = 4;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) || !ValContext.State.FirstSolvedGraphWins ||
        ValContext.MaxSolveAttempts != 9) {
        return 75;
    }

    return 0;
}

//
// A rejected shard must not borrow either weighted mask. An ordinary
// create can supply just one byte, so the next create must not see a
// pointer into a previous caller's parameter array.
//

static
INT
TestSeedMaskContextReuse(
    VOID
    )
{
    static PERFECT_HASH_TABLE Table;
    static PERFECT_HASH_KEYS Keys;
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[5] = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };
    PPERFECT_HASH_CONTEXT Context;
    PICLASSFACTORY Factory;
    ULONG Index;
    HRESULT Result;
    INT Status = 76;

    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          PPV(&Factory));
    if (FAILED(Result)) {
        return Status;
    }
    Result = Factory->Vtbl->CreateInstance(Factory, NULL,
                                          &IID_PERFECT_HASH_CONTEXT,
                                          PPV(&Context));
    Factory->Vtbl->Release(Factory);
    if (FAILED(Result)) {
        return Status;
    }

    Context->Table = &Table;
    Context->RngId = PerfectHashRngPhilox43210Id;
    Table.Context = Context;
    Table.Rtl = Context->Rtl;
    Table.TableCreateFlags.SkipMemoryCoverageInFirstGraphWinsMode = TRUE;
    Table.Keys = &Keys;
    Table.MaskFunctionId = PerfectHashAndMaskFunctionId;
    Table.AlgorithmId = PerfectHashChm02AlgorithmId;
    Table.TableCreateParameters = &Create;
    Keys.NumberOfKeys.QuadPart = 1024;
    Create.SizeOfStruct = sizeof(Create);
    Create.Params = Params;
    Create.Flags.HasSeedMaskCounts = TRUE;
    Params[1].Id = TableCreateParameterCuConcurrencyId;
    Params[1].AsULong = Context->MaximumConcurrency;
    Params[2].Id = TableCreateParameterTableElementsId;
    Params[2].AsULongLong = 4096;
    Params[3].Id = TableCreateParameterMaxSolveAttemptsId;
    Params[3].AsULong = 9;
    Params[4].Id = TableCreateParameterCuAttemptShardId;
    Params[4].AsCuAttemptShard[1] = 8;

    for (Index = 0; Index < 2; Index++) {
        Params[0].Id = (Index == 0 ?
                        TableCreateParameterSeed3Byte1MaskCountsId :
                        TableCreateParameterSeed3Byte2MaskCountsId);
        Create.NumberOfElements = ARRAYSIZE(Params);
        Result = PerfectHashTableValidateCreateParameters(&Table);
        if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS ||
            Context->Seed3Byte1MaskCounts || Context->Seed3Byte2MaskCounts) {
            goto End;
        }

        Create.NumberOfElements--;
        Result = PerfectHashTableValidateCreateParameters(&Table);
        if (FAILED(Result) ||
            (Index == 0 ? Context->Seed3Byte1MaskCounts :
                          Context->Seed3Byte2MaskCounts) !=
                &Params[0].AsSeedMaskCounts) {
            goto End;
        }

        Result = PerfectHashContextReset(Context);
        if (FAILED(Result) ||
            Context->Seed3Byte1MaskCounts || Context->Seed3Byte2MaskCounts) {
            goto End;
        }
    }

    Status = 0;

End:
    Context->Table = NULL;
    Context->Vtbl->Release(Context);
    return Status;
}

//
// The original 38 predicates keep their IDs. The next 24 are GPU predicates.
//

C_ASSERT(BestCoverageTypeHighestNumberOfEmptyPagesId == 1);
C_ASSERT(BestCoverageTypeLowestNumberOfEmptyPagesId == 4);
C_ASSERT(BestCoverageTypeLowestNumberOfCacheLinesUsedByKeysSubsetId == 27);
C_ASSERT(BestCoverageTypeHighestRankId == 38);
C_ASSERT(BestCoverageTypeHighestNumberOfEmptyGpuSectorsId == 39);
C_ASSERT(BestCoverageTypeLowestNumberOfGpuSectorsUsedByKeysSubsetId == 55);
C_ASSERT(BestCoverageTypeHighestGpuSectorRankId == 62);
C_ASSERT(BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId == 63);
C_ASSERT(BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId == 64);
C_ASSERT(BestCoverageTypeHighestNumberOfEndpointEmptyCacheLinesId == 65);
C_ASSERT(BestCoverageTypeLowestNumberOfEndpointEmptyCacheLinesId == 66);
C_ASSERT(
    BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId ==
    67
);
C_ASSERT(
    BestCoverageTypeLowestNumberOfKeysWithVerticesMappingToSameCacheLineId ==
    68
);
C_ASSERT(BestCoverageTypeLowestWindowedEndpointCacheLinesId == 69);
C_ASSERT(BestCoverageTypeHighestWindowedEndpointCacheLinesId == 70);
C_ASSERT(BestCoverageTypeHighestHardwareLocalityScoreId == 71);
C_ASSERT(BestCoverageTypeLowestHardwareLocalityScoreId == 72);
C_ASSERT(BestCoverageTypeLowestGpuSectorsThenCacheLinesId == 79);

static
INT
TestEndpointLocalityCoverageAndSkew(
    VOID
    )
{
    ULONG Index;
    ULONG IdValue;
    ULONG ParsedId = 0;
    PCUNICODE_STRING Name;
    ULONG RepeatPass;
    ULONG SeenMask;
    ULONG LookupBefore;
    ULONG LookupAfter;
    ULONGLONG SkewedSmall32;
    ULONGLONG SkewedSmall16;
    ULONGLONG Skewed32;
    ULONGLONG Skewed16;
    ULONGLONG Half32;
    ULONGLONG Half16;
    ULONGLONG ScoreBefore;
    ULONGLONG ScoreAfter;
    ULONG UsedBefore;
    HRESULT Result;
    PPERFECT_HASH_CONTEXT RealContext;
    PICLASSFACTORY Factory;
    static PERFECT_HASH_TABLE Table32;
    static PERFECT_HASH_CONTEXT Context32;
    static PERFECT_HASH_TABLE Table16;
    static PERFECT_HASH_CONTEXT Context16;
    static PERFECT_HASH_TABLE MixedTable;
    static PERFECT_HASH_CONTEXT MixedContext;
    static PERFECT_HASH_TABLE ValTable;
    static PERFECT_HASH_KEYS ValKeys;
    PERFECT_HASH_TABLE_CREATE_PARAMETER ValParams[4];
    PERFECT_HASH_TABLE_CREATE_PARAMETERS ValCreate;
    static GRAPH Graph32;
    static GRAPH Graph32Avx;
    static GRAPH Graph16;
    static GRAPH GraphTwoLine;
    static GRAPH GraphTail;
    static GRAPH GraphMixed;
    PASSIGNED_MEMORY_COVERAGE Cov32;
    PASSIGNED_MEMORY_COVERAGE Cov32Avx;
    PASSIGNED16_MEMORY_COVERAGE Cov16;
    PASSIGNED_MEMORY_COVERAGE CovTwoLine;
    PASSIGNED_MEMORY_COVERAGE CovTail;
    PASSIGNED_MEMORY_COVERAGE CovMixed;
#if defined(_MSC_VER)
    __declspec(align(32)) static ASSIGNED Assigned32[64];
    __declspec(align(32)) static ASSIGNED16 Assigned16[128];
    __declspec(align(32)) static ASSIGNED AssignedTail[9600];
    __declspec(align(32)) static ASSIGNED AssignedMixed[68832];
    __declspec(align(32)) static BYTE ScratchBytes[32768];
    __declspec(align(32)) BYTE TailProbe[16];
#else
    static ASSIGNED Assigned32[64] __attribute__((aligned(32)));
    static ASSIGNED16 Assigned16[128] __attribute__((aligned(32)));
    static ASSIGNED AssignedTail[9600] __attribute__((aligned(32)));
    static ASSIGNED AssignedMixed[68832] __attribute__((aligned(32)));
    static BYTE ScratchBytes[32768] __attribute__((aligned(32)));
    BYTE TailProbe[16] __attribute__((aligned(32)));
#endif
    static ASSIGNED_PAGE_COUNT
        PageTail[BYTES_TO_PAGES(sizeof(AssignedTail))];
    static ASSIGNED_LARGE_PAGE_COUNT
        LargePageTail[BYTES_TO_LARGE_PAGES(sizeof(AssignedTail))];
    static ASSIGNED_PAGE_COUNT
        PageMixed[BYTES_TO_PAGES(sizeof(AssignedMixed))];
    static ASSIGNED_LARGE_PAGE_COUNT
        LargePageMixed[BYTES_TO_LARGE_PAGES(sizeof(AssignedMixed))];
    static ASSIGNED_CACHE_LINE_COUNT LineTail[600];
    static VERTEX_PAIR PairsTail[639];
    static ASSIGNED_CACHE_LINE_COUNT LineMixed[4302];
    ASSIGNED_PAGE_COUNT PageTwoLine[1];
    ASSIGNED_LARGE_PAGE_COUNT LargePageTwoLine[1];
    ASSIGNED_CACHE_LINE_COUNT LineTwoLine[2];
    ASSIGNED_PAGE_COUNT Page32[1];
    ASSIGNED_LARGE_PAGE_COUNT LargePage32[1];
    ASSIGNED_CACHE_LINE_COUNT Line32[4];
    ASSIGNED_PAGE_COUNT Page32Avx[1];
    ASSIGNED_LARGE_PAGE_COUNT LargePage32Avx[1];
    ASSIGNED_CACHE_LINE_COUNT Line32Avx[4];
    ASSIGNED16_PAGE_COUNT Page16[1];
    ASSIGNED16_LARGE_PAGE_COUNT LargePage16[1];
    ASSIGNED16_CACHE_LINE_COUNT Line16[4];
    VERTEX_PAIR PairsTwoLine[2];
    VERTEX_PAIR Pairs32[4];
    VERTEX16_PAIR Pairs16[3];
    VERTEX_PAIR PairsMixed[2];
    ASSIGNED AssignedBefore[64];

    //
    // 1. Verify predicate classification across IDs 1..78 and verify
    //    PhChm01ComputeCacheSkewedFastRangeVertices honors its > 32 KiB
    //    threshold while placing Bank 2 at +33 cache lines (+2,112 bytes mod
    //    4,096) above 32 KiB.
    //

    for (IdValue = 1u; IdValue <= 62u; IdValue++) {
        if (DoesBestCoverageTypeRequireHostVertexPairs(
                (PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID)IdValue)) {
            return 80;
        }
    }
    for (IdValue = 63u; IdValue <= 78u; IdValue++) {
        if (!DoesBestCoverageTypeRequireHostVertexPairs(
                (PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID)IdValue)) {
            return 80;
        }
    }

    SkewedSmall32 = PhChm01ComputeCacheSkewedFastRangeVertices(501u, FALSE);
    if (SkewedSmall32 != PhChm01ComputeInitialFastRangeVertices(501u)) {
        return 81;
    }

    SkewedSmall16 = PhChm01ComputeCacheSkewedFastRangeVertices(1000u, TRUE);
    if (SkewedSmall16 != 2 * 1088u) {
        return 81;
    }

    Skewed32 = PhChm01ComputeCacheSkewedFastRangeVertices(31016u, FALSE);
    Half32 = Skewed32 >> 1ULL;
    if (((Half32 * sizeof(ULONG)) & 4095ULL) != 2112ULL) {
        return 81;
    }

    Skewed16 = PhChm01ComputeCacheSkewedFastRangeVertices(31016u, TRUE);
    Half16 = Skewed16 >> 1ULL;
    if (((Half16 * sizeof(USHORT)) & 4095ULL) != 2112ULL) {
        return 82;
    }

    //
    // 2. Build a true split-bank 4-cache-line 32-bit bipartite graph (64
    //    vertices = 256 bytes: Bank 1 = [0, 32), Bank 2 = [32, 64)) on 4 keys
    //    with IndexMask = 3:
    //      Key 0 -> (0, 32)  [Bank 1 line 0, Bank 2 line 2] -> Index 1
    //      Key 1 -> (0, 48)  [Bank 1 line 0, Bank 2 line 3] -> Index 2
    //      Key 2 -> (1, 48)  [Bank 1 line 0, Bank 2 line 3] -> Index 3
    //      Key 3 -> (16, 33) [Bank 1 line 1, Bank 2 line 2] -> Index 0
    //
    //    Under Assignment A (Assigned[0]=1, Assigned[1]=2, Assigned[48]=1, and
    //    zero-valued vertices 16, 32, 33), cache lines 1 and 2 are all zeros so
    //    legacy NumberOfUsedCacheLines reports 2 and Score = 5, while
    //    endpoint-true NumberOfEndpointUsedCacheLines reports all 4 lines,
    //    WindowedEndpointCacheLines = 4.0, and HardwareLocalityScore = 80.0.
    //    Line counts 3, 1, 2, 2 give read concentration 9 + 1 + 4 + 4 = 18.
    //

    memset(Assigned32, 0, sizeof(Assigned32));
    memset(Page32, 0, sizeof(Page32));
    memset(LargePage32, 0, sizeof(LargePage32));
    memset(Line32, 0, sizeof(Line32));
    memset(&Table32, 0, sizeof(Table32));
    memset(&Context32, 0, sizeof(Context32));
    memset(&Graph32, 0, sizeof(Graph32));

    Table32.State.UsingBipartite = TRUE;
    Context32.Table = &Table32;
    Context32.State.FindBestMemoryCoverage = TRUE;
    Context32.BestCoverageType = BestCoverageTypeHighestHardwareLocalityScoreId;

    Assigned32[0] = 1u;
    Assigned32[1] = 2u;
    Assigned32[16] = 0u;
    Assigned32[32] = 0u;
    Assigned32[33] = 0u;
    Assigned32[48] = 1u;
    memcpy(AssignedBefore, Assigned32, sizeof(AssignedBefore));

    Pairs32[0].Vertex1 = 0u;
    Pairs32[0].Vertex2 = 32u;
    Pairs32[1].Vertex1 = 0u;
    Pairs32[1].Vertex2 = 48u;
    Pairs32[2].Vertex1 = 1u;
    Pairs32[2].Vertex2 = 48u;
    Pairs32[3].Vertex1 = 16u;
    Pairs32[3].Vertex2 = 33u;

    SeenMask = 0u;
    for (Index = 0; Index < 4u; Index++) {
        if (Pairs32[Index].Vertex1 >= 32u || Pairs32[Index].Vertex2 < 32u) {
            return 83;
        }
        LookupBefore = (
            (Assigned32[Pairs32[Index].Vertex1] +
             Assigned32[Pairs32[Index].Vertex2]) & 3u
        );
        SeenMask |= (1u << LookupBefore);
    }
    if (SeenMask != 0x0fu) {
        return 83;
    }

    Graph32.Context = &Context32;
    Graph32.NumberOfKeys = 4u;
    Graph32.NumberOfVertices = 64u;
    Graph32.Assigned = Assigned32;
    Graph32.VertexPairs = Pairs32;
    Graph32.EndpointLocalityScratch = ScratchBytes;
    Graph32.EndpointLocalityScratchSizeInBytes = sizeof(ScratchBytes);
    Cov32 = &Graph32.AssignedMemoryCoverage;
    Cov32->TotalNumberOfPages = 1u;
    Cov32->TotalNumberOfLargePages = 1u;
    Cov32->TotalNumberOfCacheLines = 4u;
    Cov32->TotalNumberOfGpuSectors = 8u;
    Cov32->TotalNumberOfGpuCacheLines = 2u;
    Cov32->NumberOfAssignedPerPage = Page32;
    Cov32->NumberOfAssignedPerLargePage = LargePage32;
    Cov32->NumberOfAssignedPerCacheLine = Line32;

    GraphCalculateAssignedMemoryCoverage(&Graph32);

    if (Cov32->NumberOfUsedCacheLines != 2u ||
        Cov32->Score != 5ULL ||
        Cov32->NumberOfEndpointUsedCacheLines != 4u ||
        Cov32->NumberOfEndpointEmptyCacheLines != 0u ||
        Cov32->NumberOfKeysWithVerticesMappingToSameCacheLine != 0u ||
        Cov32->WindowedEndpointCacheLines != 4.0 ||
        Cov32->EndpointReadConcentration != 18ULL ||
        Cov32->HardwareLocalityScore != 80.0) {
        return 83;
    }

    if (HostSupportsAvx2()) {
        memset(Page32Avx, 0, sizeof(Page32Avx));
        memset(LargePage32Avx, 0, sizeof(LargePage32Avx));
        memset(Line32Avx, 0, sizeof(Line32Avx));
        memset(&Graph32Avx, 0, sizeof(Graph32Avx));

        Graph32Avx.Context = &Context32;
        Graph32Avx.NumberOfKeys = 4u;
        Graph32Avx.NumberOfVertices = 64u;
        Graph32Avx.Assigned = Assigned32;
        Graph32Avx.VertexPairs = Pairs32;
        Graph32Avx.EndpointLocalityScratch = ScratchBytes;
        Graph32Avx.EndpointLocalityScratchSizeInBytes = sizeof(ScratchBytes);
        Cov32Avx = &Graph32Avx.AssignedMemoryCoverage;
        Cov32Avx->TotalNumberOfPages = 1u;
        Cov32Avx->TotalNumberOfLargePages = 1u;
        Cov32Avx->TotalNumberOfCacheLines = 4u;
        Cov32Avx->TotalNumberOfGpuSectors = 8u;
        Cov32Avx->TotalNumberOfGpuCacheLines = 2u;
        Cov32Avx->NumberOfAssignedPerPage = Page32Avx;
        Cov32Avx->NumberOfAssignedPerLargePage = LargePage32Avx;
        Cov32Avx->NumberOfAssignedPerCacheLine = Line32Avx;

        GraphCalculateAssignedMemoryCoverage_AVX2(&Graph32Avx);

        if (Cov32Avx->NumberOfEndpointUsedCacheLines != 4u ||
            Cov32Avx->NumberOfEndpointEmptyCacheLines != 0u ||
            Cov32Avx->NumberOfKeysWithVerticesMappingToSameCacheLine != 0u ||
            Cov32Avx->WindowedEndpointCacheLines != 4.0 ||
            Cov32Avx->EndpointReadConcentration != 18ULL ||
            Cov32Avx->HardwareLocalityScore != 80.0) {
            return 84;
        }
    }

    //
    // With identity key-to-edge mapping the two disjoint subsets {1, 2}
    // and {0, 3} touch lines {0, 3} and {0, 1, 2}, respectively. Count
    // zero-valued assignments too, and recover all four lines on clear.
    //

    {
        ULONG Together[] = { 1, 2 };
        ULONG Apart[] = { 0, 3 };
        KEYS_SUBSET Subset = { Together, ARRAYSIZE(Together), sizeof(ULONG) };
        PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Predicate;

        Predicate = BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId;
        Context32.KeysSubset = &Subset;
        Graph32.EndpointSubsetEdges = Together;
        if (!GraphScoreEndpointCandidate(&Graph32, Predicate) ||
            Cov32->NumberOfEndpointUsedCacheLines != 2) {
            return 107;
        }

        Subset.Values = Apart;
        Graph32.EndpointSubsetEdges = Apart;
        if (!GraphScoreEndpointCandidate(&Graph32, Predicate) ||
            Cov32->NumberOfEndpointUsedCacheLines != 3) {
            return 108;
        }

        Context32.KeysSubset = NULL;
        Graph32.EndpointSubsetEdges = NULL;
        if (!GraphScoreEndpointCandidate(&Graph32, Predicate) ||
            Cov32->NumberOfEndpointUsedCacheLines != 4 ||
            memcmp(Assigned32, AssignedBefore, sizeof(Assigned32))) {
            return 109;
        }
    }

    //
    // 3. Apply a bipartite +t / -t (mod 4) color shift (+1/-1 on Tree 1
    //    {0, 1, 32, 48}, +2/-2 on Tree 2 {16, 33}).  Verify every key's
    //    lookup index (Assigned[v1] + Assigned[v2]) & 3 is unchanged while
    //    legacy NumberOfUsedCacheLines (2 -> 3) and Score (5 -> 9) change and
    //    all endpoint-locality metrics remain at their exact values.
    //

    UsedBefore = Cov32->NumberOfUsedCacheLines;
    ScoreBefore = Cov32->Score;

    Assigned32[0] = 2u;
    Assigned32[1] = 3u;
    Assigned32[16] = 2u;
    Assigned32[32] = 3u;
    Assigned32[33] = 2u;
    Assigned32[48] = 0u;

    for (Index = 0; Index < 4u; Index++) {
        LookupBefore = (
            (AssignedBefore[Pairs32[Index].Vertex1] +
             AssignedBefore[Pairs32[Index].Vertex2]) & 3u
        );
        LookupAfter = (
            (Assigned32[Pairs32[Index].Vertex1] +
             Assigned32[Pairs32[Index].Vertex2]) & 3u
        );
        if (LookupBefore != LookupAfter) {
            return 85;
        }
    }

    memset(Page32, 0, sizeof(Page32));
    memset(LargePage32, 0, sizeof(LargePage32));
    memset(Line32, 0, sizeof(Line32));
    memset(Cov32, 0, sizeof(*Cov32));
    Cov32->TotalNumberOfPages = 1u;
    Cov32->TotalNumberOfLargePages = 1u;
    Cov32->TotalNumberOfCacheLines = 4u;
    Cov32->TotalNumberOfGpuSectors = 8u;
    Cov32->TotalNumberOfGpuCacheLines = 2u;
    Cov32->NumberOfAssignedPerPage = Page32;
    Cov32->NumberOfAssignedPerLargePage = LargePage32;
    Cov32->NumberOfAssignedPerCacheLine = Line32;

    GraphCalculateAssignedMemoryCoverage(&Graph32);
    ScoreAfter = Cov32->Score;

    if (UsedBefore != 2u ||
        Cov32->NumberOfUsedCacheLines != 3u ||
        ScoreBefore != 5ULL ||
        ScoreAfter != 9ULL ||
        Cov32->NumberOfEndpointUsedCacheLines != 4u ||
        Cov32->NumberOfEndpointEmptyCacheLines != 0u ||
        Cov32->NumberOfKeysWithVerticesMappingToSameCacheLine != 0u ||
        Cov32->WindowedEndpointCacheLines != 4.0 ||
        Cov32->EndpointReadConcentration != 18ULL ||
        Cov32->HardwareLocalityScore != 80.0) {
        return 85;
    }

    //
    // 4. Verify shared-bank Assigned16 endpoint locality calculation (32
    //    USHORT elements/line, SameCacheLine = 2, EndpointUsedLines = 3,
    //    WindowedEndpointCacheLines = 3.0, HardwareLocalityScore = 68.5).
    //

    memset(Assigned16, 0, sizeof(Assigned16));
    memset(Page16, 0, sizeof(Page16));
    memset(LargePage16, 0, sizeof(LargePage16));
    memset(Line16, 0, sizeof(Line16));
    memset(&Table16, 0, sizeof(Table16));
    memset(&Context16, 0, sizeof(Context16));
    memset(&Graph16, 0, sizeof(Graph16));

    Table16.State.UsingAssigned16 = TRUE;
    Context16.Table = &Table16;
    Context16.State.FindBestMemoryCoverage = TRUE;
    Context16.BestCoverageType = BestCoverageTypeHighestHardwareLocalityScoreId;

    Assigned16[0] = 1u;
    Assigned16[32] = 2u;
    Pairs16[0].Vertex1 = 0u;
    Pairs16[0].Vertex2 = 10u;
    Pairs16[1].Vertex1 = 10u;
    Pairs16[1].Vertex2 = 64u;
    Pairs16[2].Vertex1 = 32u;
    Pairs16[2].Vertex2 = 40u;

    for (Index = 0; Index < 3u; Index++) {
        if (Pairs16[Index].Vertex2 >= 128u) {
            return 86;
        }
    }

    Graph16.Context = &Context16;
    Graph16.Flags.UsingAssigned16 = TRUE;
    Graph16.NumberOfKeys = 3u;
    Graph16.NumberOfVertices = 128u;
    Graph16.Assigned16 = Assigned16;
    Graph16.Vertex16Pairs = Pairs16;
    Graph16.EndpointLocalityScratch = ScratchBytes;
    Graph16.EndpointLocalityScratchSizeInBytes = sizeof(ScratchBytes);
    Cov16 = &Graph16.Assigned16MemoryCoverage;
    Cov16->TotalNumberOfPages = 1u;
    Cov16->TotalNumberOfLargePages = 1u;
    Cov16->TotalNumberOfCacheLines = 4u;
    Cov16->TotalNumberOfGpuSectors = 8u;
    Cov16->TotalNumberOfGpuCacheLines = 2u;
    Cov16->NumberOfAssignedPerPage = Page16;
    Cov16->NumberOfAssignedPerLargePage = LargePage16;
    Cov16->NumberOfAssignedPerCacheLine = Line16;

    GraphCalculateAssigned16MemoryCoverage(&Graph16);

    if (Cov16->NumberOfUsedCacheLines != 2u ||
        Cov16->NumberOfEndpointUsedCacheLines != 3u ||
        Cov16->NumberOfEndpointEmptyCacheLines != 1u ||
        Cov16->NumberOfKeysWithVerticesMappingToSameCacheLine != 2u ||
        Cov16->WindowedEndpointCacheLines != 3.0 ||
        Cov16->HardwareLocalityScore != 68.5) {
        return 87;
    }

    //
    // 5. Verify genuine mixed-width FastRange geometry (68,832 vertices =
    //    2 * 34,416 banks, 4,302 solver 32-bit lines vs 2,151 emitted 16-bit
    //    64-byte lines):
    //      Pair 0: (34415, 34416) crosses the Bank 1 / Bank 2 split (34,416
    //              is an odd multiple of 16) so both endpoints share emitted
    //              16-bit line 1,075 while occupying distinct 32-bit lines!
    //      Pair 1: (0, 68831) spans Bank 1 line 0 and Bank 2 line 2,150 with
    //              Vertex2 = 68,831 > 65,535 (requiring 32-bit VertexPairs).
    //

    memset(AssignedMixed, 0, sizeof(AssignedMixed));
    memset(PageMixed, 0, sizeof(PageMixed));
    memset(LargePageMixed, 0, sizeof(LargePageMixed));
    memset(LineMixed, 0, sizeof(LineMixed));
    memset(&MixedTable, 0, sizeof(MixedTable));
    memset(&MixedContext, 0, sizeof(MixedContext));
    memset(&GraphMixed, 0, sizeof(GraphMixed));

    MixedTable.State.UsingAssigned16 = TRUE;
    MixedTable.State.UsingFastRange = TRUE;
    MixedContext.Table = &MixedTable;
    MixedContext.State.FindBestMemoryCoverage = TRUE;
    MixedContext.BestCoverageType =
        BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId;

    AssignedMixed[34415] = 1u;
    AssignedMixed[68831] = 1u;
    PairsMixed[0].Vertex1 = 34415u;
    PairsMixed[0].Vertex2 = 34416u;
    PairsMixed[1].Vertex1 = 0u;
    PairsMixed[1].Vertex2 = 68831u;

    GraphMixed.Context = &MixedContext;
    GraphMixed.NumberOfKeys = 2u;
    GraphMixed.NumberOfVertices = 68832u;
    GraphMixed.Assigned = AssignedMixed;
    GraphMixed.VertexPairs = PairsMixed;
    GraphMixed.EndpointLocalityScratch = ScratchBytes;
    GraphMixed.EndpointLocalityScratchSizeInBytes = sizeof(ScratchBytes);
    CovMixed = &GraphMixed.AssignedMemoryCoverage;
    CovMixed->TotalNumberOfPages = (ULONG)BYTES_TO_PAGES(sizeof(AssignedMixed));
    CovMixed->TotalNumberOfLargePages =
        (ULONG)BYTES_TO_LARGE_PAGES(sizeof(AssignedMixed));
    CovMixed->TotalNumberOfCacheLines = 4302u;
    CovMixed->TotalNumberOfGpuSectors = 4302u;
    CovMixed->TotalNumberOfGpuCacheLines = 1076u;
    CovMixed->NumberOfAssignedPerPage = PageMixed;
    CovMixed->NumberOfAssignedPerLargePage = LargePageMixed;
    CovMixed->NumberOfAssignedPerCacheLine = LineMixed;

    GraphCalculateAssignedMemoryCoverage(&GraphMixed);

    if (CovMixed->TotalNumberOfCacheLines != 4302u ||
        CovMixed->NumberOfEndpointUsedCacheLines != 3u ||
        CovMixed->NumberOfEndpointEmptyCacheLines != 2148u ||
        CovMixed->NumberOfKeysWithVerticesMappingToSameCacheLine != 1u) {
        return 89;
    }

    //
    // 5b. Verify ZeroInline / AllOnesInline trailing-byte clearing on
    //     non-8-byte-multiple lengths (exercising __stosq + trailing bytes on
    //     Windows x64) and repeated 2-line (TotalLines % 4 != 0) scoring with
    //     Epoch-1-poisoned scratch storage.
    //

    memset(TailProbe, 0xA5, sizeof(TailProbe));
    ZeroInline(TailProbe, 13u);
    for (Index = 0u; Index < 13u; Index++) {
        if (TailProbe[Index] != 0x00u) {
            return 89;
        }
    }
    for (Index = 13u; Index < 16u; Index++) {
        if (TailProbe[Index] != 0xA5u) {
            return 89;
        }
    }
    AllOnesInline(TailProbe, 11u);
    for (Index = 0u; Index < 11u; Index++) {
        if (TailProbe[Index] != 0xFFu) {
            return 89;
        }
    }
    if (TailProbe[11] != 0x00u ||
        TailProbe[12] != 0x00u ||
        TailProbe[13] != 0xA5u) {
        return 89;
    }

    for (Index = 0u; Index < sizeof(ScratchBytes); Index += 2u) {
        ScratchBytes[Index] = 1u;
        ScratchBytes[Index + 1u] = 0u;
    }
    PairsTwoLine[0].Vertex1 = 0u;
    PairsTwoLine[0].Vertex2 = 16u;
    PairsTwoLine[1].Vertex1 = 1u;
    PairsTwoLine[1].Vertex2 = 17u;
    Context32.State.FirstSolvedGraphWins = FALSE;
    Context32.State.FindBestMemoryCoverage = TRUE;
    Context32.BestCoverageType =
        BestCoverageTypeLowestWindowedEndpointCacheLinesId;

    for (RepeatPass = 0u; RepeatPass < 2u; RepeatPass++) {
        memset(PageTwoLine, 0, sizeof(PageTwoLine));
        memset(LargePageTwoLine, 0, sizeof(LargePageTwoLine));
        memset(LineTwoLine, 0, sizeof(LineTwoLine));
        memset(&GraphTwoLine, 0, sizeof(GraphTwoLine));
        GraphTwoLine.Context = &Context32;
        GraphTwoLine.NumberOfKeys = 2u;
        GraphTwoLine.NumberOfVertices = 32u;
        GraphTwoLine.Assigned = Assigned32;
        GraphTwoLine.VertexPairs = PairsTwoLine;
        GraphTwoLine.EndpointLocalityScratch = ScratchBytes;
        GraphTwoLine.EndpointLocalityScratchSizeInBytes = sizeof(ScratchBytes);
        CovTwoLine = &GraphTwoLine.AssignedMemoryCoverage;
        CovTwoLine->TotalNumberOfPages = 1u;
        CovTwoLine->TotalNumberOfLargePages = 1u;
        CovTwoLine->TotalNumberOfCacheLines = 2u;
        CovTwoLine->TotalNumberOfGpuSectors = 4u;
        CovTwoLine->TotalNumberOfGpuCacheLines = 1u;
        CovTwoLine->NumberOfAssignedPerPage = PageTwoLine;
        CovTwoLine->NumberOfAssignedPerLargePage = LargePageTwoLine;
        CovTwoLine->NumberOfAssignedPerCacheLine = LineTwoLine;

        GraphCalculateAssignedMemoryCoverage(&GraphTwoLine);
        if (CovTwoLine->NumberOfEndpointUsedCacheLines != 2u ||
            CovTwoLine->NumberOfEndpointEmptyCacheLines != 0u ||
            CovTwoLine->WindowedEndpointCacheLines != 2.0) {
            return 89;
        }
    }

    //
    // 6. Verify > 512-line table (600 lines = 9,600 32-bit vertices) and
    //    anchored trailing window on 639 keys (non-multiple of stride 128):
    //      Keys 0..511 touch lines {0, 1} -> 2 distinct lines in windows 0,
    //      128, 256.
    //      Keys 512..638 touch lines {10, 11} -> window 383..639 sees {0, 1,
    //      10, 11} = 4 distinct lines.
    //    Exact mean across all 4 windows = (2 + 2 + 2 + 4) / 4 = 2.5.
    //    Also verify legacy predicate gating skips endpoint calculation.
    //

    memset(AssignedTail, 0, sizeof(AssignedTail));
    memset(PageTail, 0, sizeof(PageTail));
    memset(LargePageTail, 0, sizeof(LargePageTail));
    memset(LineTail, 0, sizeof(LineTail));
    memset(&GraphTail, 0, sizeof(GraphTail));

    for (Index = 0; Index < 512u; Index++) {
        PairsTail[Index].Vertex1 = 0u;
        PairsTail[Index].Vertex2 = 16u;
    }
    for (Index = 512u; Index < 639u; Index++) {
        PairsTail[Index].Vertex1 = 160u;
        PairsTail[Index].Vertex2 = 176u;
    }

    GraphTail.Context = &Context32;
    GraphTail.NumberOfKeys = 639u;
    GraphTail.NumberOfVertices = 9600u;
    GraphTail.Assigned = AssignedTail;
    GraphTail.VertexPairs = PairsTail;
    GraphTail.EndpointLocalityScratch = ScratchBytes;
    GraphTail.EndpointLocalityScratchSizeInBytes = sizeof(ScratchBytes);
    CovTail = &GraphTail.AssignedMemoryCoverage;
    CovTail->TotalNumberOfPages = (ULONG)BYTES_TO_PAGES(sizeof(AssignedTail));
    CovTail->TotalNumberOfLargePages =
        (ULONG)BYTES_TO_LARGE_PAGES(sizeof(AssignedTail));
    CovTail->TotalNumberOfCacheLines = 600u;
    CovTail->TotalNumberOfGpuSectors = 1200u;
    CovTail->TotalNumberOfGpuCacheLines = 300u;
    CovTail->NumberOfAssignedPerPage = PageTail;
    CovTail->NumberOfAssignedPerLargePage = LargePageTail;
    CovTail->NumberOfAssignedPerCacheLine = LineTail;

    Context32.BestCoverageType = BestCoverageTypeHighestScoreId;
    GraphCalculateAssignedMemoryCoverage(&GraphTail);
    if (CovTail->NumberOfEndpointUsedCacheLines != 0u ||
        CovTail->WindowedEndpointCacheLines != 0.0) {
        return 90;
    }

    //
    // Also verify first-solved-graph-wins mode skips endpoint calculation even
    // if BestCoverageType holds an endpoint predicate ID.
    //

    memset(PageTail, 0, sizeof(PageTail));
    memset(LargePageTail, 0, sizeof(LargePageTail));
    memset(LineTail, 0, sizeof(LineTail));
    memset(CovTail, 0, sizeof(*CovTail));
    CovTail->TotalNumberOfPages = (ULONG)BYTES_TO_PAGES(sizeof(AssignedTail));
    CovTail->TotalNumberOfLargePages =
        (ULONG)BYTES_TO_LARGE_PAGES(sizeof(AssignedTail));
    CovTail->TotalNumberOfCacheLines = 600u;
    CovTail->TotalNumberOfGpuSectors = 1200u;
    CovTail->TotalNumberOfGpuCacheLines = 300u;
    CovTail->NumberOfAssignedPerPage = PageTail;
    CovTail->NumberOfAssignedPerLargePage = LargePageTail;
    CovTail->NumberOfAssignedPerCacheLine = LineTail;

    Context32.State.FirstSolvedGraphWins = TRUE;
    Context32.State.FindBestMemoryCoverage = FALSE;
    Context32.BestCoverageType =
        BestCoverageTypeLowestWindowedEndpointCacheLinesId;
    GraphCalculateAssignedMemoryCoverage(&GraphTail);
    if (CovTail->NumberOfEndpointUsedCacheLines != 0u ||
        CovTail->WindowedEndpointCacheLines != 0.0) {
        return 90;
    }
    Context32.State.FirstSolvedGraphWins = FALSE;
    Context32.State.FindBestMemoryCoverage = TRUE;

    memset(PageTail, 0, sizeof(PageTail));
    memset(LargePageTail, 0, sizeof(LargePageTail));
    memset(LineTail, 0, sizeof(LineTail));
    memset(CovTail, 0, sizeof(*CovTail));
    CovTail->TotalNumberOfPages = (ULONG)BYTES_TO_PAGES(sizeof(AssignedTail));
    CovTail->TotalNumberOfLargePages =
        (ULONG)BYTES_TO_LARGE_PAGES(sizeof(AssignedTail));
    CovTail->TotalNumberOfCacheLines = 600u;
    CovTail->TotalNumberOfGpuSectors = 1200u;
    CovTail->TotalNumberOfGpuCacheLines = 300u;
    CovTail->NumberOfAssignedPerPage = PageTail;
    CovTail->NumberOfAssignedPerLargePage = LargePageTail;
    CovTail->NumberOfAssignedPerCacheLine = LineTail;

    Context32.BestCoverageType =
        BestCoverageTypeLowestWindowedEndpointCacheLinesId;
    GraphCalculateAssignedMemoryCoverage(&GraphTail);
    if (CovTail->NumberOfEndpointUsedCacheLines != 4u ||
        CovTail->NumberOfEndpointEmptyCacheLines != 596u ||
        CovTail->WindowedEndpointCacheLines != 2.5) {
        return 91;
    }

    //
    // 7. Validate endpoint inputs on both algorithms. A rejected double
    //    target must not contaminate an integer retry with or without Reset.
    //

    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          PPV(&Factory));
    if (FAILED(Result)) {
        return 92;
    }
    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_CONTEXT,
                                           PPV(&RealContext));
    Factory->Vtbl->Release(Factory);
    if (FAILED(Result)) {
        return 92;
    }

    //
    // New names must round-trip in both directions, including the
    // Highest/Lowest prefix.
    //

    for (IdValue = 73u; IdValue <= 78u; IdValue++) {
        Result = PerfectHashLookupNameForId(RealContext->Rtl,
                                            PerfectHashBestCoverageTypeEnumId,
                                            IdValue,
                                            &Name);
        if (SUCCEEDED(Result)) {
            Result = PerfectHashLookupIdForName(
                RealContext->Rtl,
                PerfectHashBestCoverageTypeEnumId,
                Name,
                &ParsedId
            );
        }
        if (FAILED(Result) || ParsedId != IdValue) {
            RealContext->Vtbl->Release(RealContext);
            return 99;
        }
    }

    memset(&ValTable, 0, sizeof(ValTable));
    memset(&ValKeys, 0, sizeof(ValKeys));
    memset(ValParams, 0, sizeof(ValParams));
    memset(&ValCreate, 0, sizeof(ValCreate));

    RealContext->Table = &ValTable;
    RealContext->RngId = PerfectHashRngPhilox43210Id;
    ValTable.Context = RealContext;
    ValTable.Rtl = RealContext->Rtl;
    ValTable.Keys = &ValKeys;
    ValTable.AlgorithmId = PerfectHashChm01AlgorithmId;
    ValTable.HashFunctionId = PerfectHashHashMultiplyShiftRFunctionId;
    ValTable.MaskFunctionId = PerfectHashAndMaskFunctionId;
    ValTable.TableCreateFlags.HashAllKeysFirst = TRUE;
    ValTable.TableCreateFlags.FindBestGraph = TRUE;
    ValTable.TableCreateParameters = &ValCreate;
    ValKeys.NumberOfKeys.QuadPart = 1024ULL;
    ValCreate.SizeOfStruct = sizeof(ValCreate);
    ValCreate.Params = ValParams;

    //
    // Request HighestHardwareLocalityScore + double target 1234.5 +
    // a subset with a NULL Values array. Verify a clean retry.
    //

    ValParams[0].Id = TableCreateParameterBestCoverageTypeId;
    ValParams[0].AsBestCoverageType =
        BestCoverageTypeHighestHardwareLocalityScoreId;
    ValParams[1].Id = TableCreateParameterBestCoverageTargetValueId;
    ValParams[1].AsDouble = 1234.5;
    ValParams[2].Id = TableCreateParameterKeysSubsetId;
    ValParams[2].AsKeysSubset.NumberOfValues = 2u;
    ValCreate.NumberOfElements = 3u;

    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS_FOR_FIND_BEST_GRAPH ||
        IsLookingForBestCoverageTargetValue(RealContext) ||
        BestCoverageTargetValueIsDouble(RealContext)) {
        RealContext->Table = NULL;
        RealContext->Vtbl->Release(RealContext);
        return 93;
    }

    //
    // SameCacheLine must also reject a NULL array and
    // GraphImpl=1 without HashAllKeysFirst.
    //

    ValParams[0].AsBestCoverageType =
        BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId;
    ValParams[1].Id = TableCreateParameterBestCoverageAttemptsId;
    ValParams[1].AsULongLong = 1ULL;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS_FOR_FIND_BEST_GRAPH) {
        RealContext->Table = NULL;
        RealContext->Vtbl->Release(RealContext);
        return 94;
    }

    ValParams[2].Id = TableCreateParameterBestCoverageDtlbEntriesId;
    ValParams[2].AsULong = 257u;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != E_INVALIDARG) {
        RealContext->Table = NULL;
        RealContext->Vtbl->Release(RealContext);
        return 100;
    }
    ValParams[2].AsULong = 16u;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) || RealContext->BestCoverageDtlbEntries != 16u) {
        RealContext->Table = NULL;
        RealContext->Vtbl->Release(RealContext);
        return 101;
    }

    ValParams[2].Id = TableCreateParameterCuConcurrencyId;
    ValParams[2].AsULong = 1;
    ValTable.AlgorithmId = PerfectHashChm02AlgorithmId;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != S_OK ||
        RealContext->BestCoverageDtlbEntries != 64u) {
        RealContext->Table = NULL;
        RealContext->Vtbl->Release(RealContext);
        return 95;
    }

    ValTable.AlgorithmId = PerfectHashChm01AlgorithmId;
    ValTable.TableCreateFlags.HashAllKeysFirst = FALSE;
    ValParams[2].Id = TableCreateParameterGraphImplId;
    ValParams[2].AsULong = 1u;
    ValCreate.NumberOfElements = 3u;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS_FOR_FIND_BEST_GRAPH) {
        RealContext->Table = NULL;
        RealContext->Vtbl->Release(RealContext);
        return 96;
    }

    //
    // Reset context and succeed with HighestNumberOfEndpointUsedCacheLines +
    // BestCoverageAttempts=1 (no target value).
    //

    ValTable.TableCreateFlags.HashAllKeysFirst = TRUE;
    ValParams[0].AsBestCoverageType =
        BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId;
    ValCreate.NumberOfElements = 2u;
    Result = PerfectHashContextReset(RealContext);
    if (FAILED(Result)) {
        RealContext->Table = NULL;
        RealContext->Vtbl->Release(RealContext);
        return 97;
    }
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) ||
        IsLookingForBestCoverageTargetValue(RealContext) ||
        BestCoverageTargetValueIsDouble(RealContext) ||
        RealContext->BestCoverageTargetValue.AsULongLong != 0ULL) {
        RealContext->Table = NULL;
        RealContext->Vtbl->Release(RealContext);
        return 98;
    }

    RealContext->Table = NULL;
    RealContext->Vtbl->Release(RealContext);

    if (!DoesBestCoverageTypeUseDouble(
            BestCoverageTypeLowestWindowedEndpointCacheLinesId) ||
        !DoesBestCoverageTypeUseDouble(
            BestCoverageTypeHighestHardwareLocalityScoreId) ||
        DoesBestCoverageTypeUseDouble(
            BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId)) {
        return 88;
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

    {
        DOUBLE First;
        DOUBLE Second;
        ULONG Preset;

        for (Preset = FastRangePresetAuto;
             Preset <= FastRangePresetL3;
             Preset++) {
            PhChm01PresetCounts(Preset, 1000000, 4, 4096, &First, &Second);
            if (First * Second < 1.10e12 || Second > (8u << 20) / 4) {
                return 101;
            }
        }
        PhChm01PresetCounts(FastRangePresetAuto, 1000000, 4, 65536,
                            &First, &Second);
        if (First != 200000 || Second != 5500000) {
            return 102;
        }
        PhChm01PresetCounts(FastRangePresetAuto, 10000000, 4, 4096,
                            &First, &Second);
        if (First != 4400000 || Second != 25000000) {
            return 103;
        }
        PhChm01PresetCounts(FastRangePresetAuto, 16457, 2, 4096,
                            &First, &Second);
        if (First != 12288) {
            return 105;
        }
        PhChm01PresetCounts(FastRangePresetAuto, 131609, 4, 4096,
                            &First, &Second);
        if (First != 130576) {
            return 106;
        }
        if (PhChm01SkewBank(8192, FALSE) != 8192 ||
            PhChm01SkewBank(16384, TRUE) != 16384) {
            return 104;
        }
    }

    Status = TestOddSectorGuardPageAndMixedFastRange();
    if (Status != 0) {
        return Status;
    }

    Status = TestFullTableGpuCoverageScalarAvx2And16();
    if (Status != 0) {
        return Status;
    }

    Status = TestSubsetSectorTies();
    if (Status != 0) {
        return Status;
    }

    Status = TestGraphRegistrationBoundsAndTargetFound();
    if (Status != 0) {
        return Status;
    }

    Status = TestScoreTargetBackwardsCompatAndDoubleFormat();
    if (Status != 0) {
        return Status;
    }

    Status = TestSeedMaskContextReuse();
    if (Status != 0) {
        return Status;
    }

    return TestEndpointLocalityCoverageAndSkew();
}
