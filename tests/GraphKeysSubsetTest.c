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
#endif

    for (Index = 0; Index < ARRAYSIZE(DoubleInputs); Index++) {
        memset(NumberBuf, 0, sizeof(NumberBuf));
        Cursor = NumberBuf;
        AppendDoubleToCharBuffer(&Cursor, DoubleInputs[Index]);
        if (Cursor <= NumberBuf ||
            *Cursor != '\0' ||
            strchr(NumberBuf, '.') == NULL) {
#ifdef PH_WINDOWS
            _dtoa_Allocator = NULL;
#endif
            return 60;
        }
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
    //    Flags.BestCoverageTargetValueIsULongLong == TRUE (or using GPU sector
    //    score predicates) reads the full 64-bit AsULongLong.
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
    Params[0].AsBestCoverageType = BestCoverageTypeHighestGpuSectorScoreId;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) ||
        ValContext.BestCoverageTargetValue.AsULongLong !=
            0x0000000100000008ULL) {
        return 64;
    }

    //
    // A shard on this same context must ignore a prior coverage target
    // and initial resize, but still reject an explicit initial resize.
    //

    ValKeys.NumberOfKeys.QuadPart = 1024;
    Params[2].Id = TableCreateParameterInitialNumberOfTableResizesId;
    Params[2].AsULong = 1;
    CreateParams.NumberOfElements = 3;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) || !ValContext.State.HasBestCoverageTargetValue ||
        !ValContext.InitialResizes) {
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
    Params[2].Id = TableCreateParameterMaxNumberOfTableResizesId;
    Params[3].Id = TableCreateParameterAttemptsBeforeTableResizeId;
    Params[3].AsULong = 9;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) || ValContext.State.HasBestCoverageTargetValue ||
        ValContext.InitialResizes) {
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
    Params[4].Id = TableCreateParameterAutoResizeWhenKeysToEdgesRatioExceedsId;
    Params[4].AsDouble = 0.5;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS) {
        return 71;
    }

    CreateParams.NumberOfElements = 4;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) || ValTable.State.AutoResize ||
        ValTable.AutoResizeWhenKeysToEdgesRatioExceeds != 0.0) {
        return 72;
    }

    CreateParams.NumberOfElements = 5;
    Params[4].Id = TableCreateParameterInitialNumberOfTableResizesId;
    Params[4].AsULong = 1;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS) {
        return 68;
    }

    //
    // Put the shard last and allow one resize. The rejected request
    // must not resize an ordinary retry that omits the initial resize.
    //

    Params[5] = Params[0];
    Params[2].AsULong = 1;
    CreateParams.Params = &Params[1];
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (Result != PH_E_INVALID_TABLE_CREATE_PARAMETERS) {
        return 74;
    }

    Params[2].AsULong = 0;
    CreateParams.NumberOfElements = 3;
    Result = PerfectHashTableValidateCreateParameters(&ValTable);
    if (FAILED(Result) || ValContext.InitialResizes) {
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
    Params[2].Id = TableCreateParameterMaxNumberOfTableResizesId;
    Params[3].Id = TableCreateParameterAttemptsBeforeTableResizeId;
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

static
INT
TestEndpointLocalityCoverageAndSkew(
    VOID
    )
{
    ULONG Index;
    ULONGLONG Skewed32;
    ULONGLONG Skewed16;
    ULONGLONG Half32;
    ULONGLONG Half16;
    ULONGLONG ScoreBefore;
    ULONGLONG ScoreAfter;
    ULONG UsedBefore;
    ULONG EpUsedBefore;
    ULONG EpEmptyBefore;
    ULONG SameLineBefore;
    DOUBLE WinBefore;
    DOUBLE HwScoreBefore;
    GRAPH Graph32;
    GRAPH Graph32Avx;
    GRAPH Graph16;
    PASSIGNED_MEMORY_COVERAGE Cov32;
    PASSIGNED_MEMORY_COVERAGE Cov32Avx;
    PASSIGNED16_MEMORY_COVERAGE Cov16;
#if defined(_MSC_VER)
    __declspec(align(32)) static ASSIGNED Assigned32[64];
    __declspec(align(32)) static ASSIGNED16 Assigned16[128];
#else
    static ASSIGNED Assigned32[64] __attribute__((aligned(32)));
    static ASSIGNED16 Assigned16[128] __attribute__((aligned(32)));
#endif
    ASSIGNED_PAGE_COUNT Page32[1];
    ASSIGNED_LARGE_PAGE_COUNT LargePage32[1];
    ASSIGNED_CACHE_LINE_COUNT Line32[4];
    ASSIGNED_PAGE_COUNT Page32Avx[1];
    ASSIGNED_LARGE_PAGE_COUNT LargePage32Avx[1];
    ASSIGNED_CACHE_LINE_COUNT Line32Avx[4];
    ASSIGNED16_PAGE_COUNT Page16[1];
    ASSIGNED16_LARGE_PAGE_COUNT LargePage16[1];
    ASSIGNED16_CACHE_LINE_COUNT Line16[4];
    VERTEX_PAIR Pairs32[3];
    VERTEX16_PAIR Pairs16[3];

    //
    // 1. Verify PhChm01ComputeCacheSkewedFastRangeVertices places Bank 2 at
    //    +33 cache lines (+2,112 bytes mod 4,096) for both 32-bit and 16-bit.
    //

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
    // 2. Build a 4-cache-line 32-bit bipartite graph (64 vertices = 256 bytes)
    //    with 3 keys:
    //      Key 0 -> (0, 5)   [both in cache line 0 -> SameCacheLine]
    //      Key 1 -> (5, 32)  [line 0 and line 2; vertex 32 is a 0-valued root!]
    //      Key 2 -> (16, 17) [both in cache line 1 -> SameCacheLine]
    //
    //    Assigned[0]=0, Assigned[5]=0 (Wait: Key 0 = 0, Key 1 = 0? Let's make
    //    Assigned[0]=1, Assigned[5]=0 (0-valued root), Assigned[32]=0 -> no,
    //    Key 0 = 1 (1+0), Key 1 = 0 (0+0 -> vertex 32 in line 2 has 0!),
    //    Key 2 = 2 (Assigned[16]=2, Assigned[17]=0).
    //    Notice cache line 2 (vertices 32..47) is ALL ZEROS, so legacy
    //    NumberOfUsedCacheLines only sees 2 used lines (lines 0 and 1), while
    //    endpoint-true NumberOfEndpointUsedCacheLines sees 3 lines (0, 1, 2)!
    //

    memset(Assigned32, 0, sizeof(Assigned32));
    memset(Page32, 0, sizeof(Page32));
    memset(LargePage32, 0, sizeof(LargePage32));
    memset(Line32, 0, sizeof(Line32));
    memset(&Graph32, 0, sizeof(Graph32));

    Assigned32[0] = 1u;
    Assigned32[5] = 0u;
    Assigned32[32] = 0u;
    Assigned32[16] = 2u;
    Assigned32[17] = 0u;

    Pairs32[0].Vertex1 = 0u;
    Pairs32[0].Vertex2 = 5u;
    Pairs32[1].Vertex1 = 5u;
    Pairs32[1].Vertex2 = 32u;
    Pairs32[2].Vertex1 = 16u;
    Pairs32[2].Vertex2 = 17u;

    Graph32.NumberOfKeys = 3u;
    Graph32.NumberOfVertices = 64u;
    Graph32.Assigned = Assigned32;
    Graph32.VertexPairs = Pairs32;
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
        Cov32->NumberOfEndpointUsedCacheLines != 3u ||
        Cov32->NumberOfEndpointEmptyCacheLines != 1u ||
        Cov32->NumberOfKeysWithVerticesMappingToSameCacheLine != 2u ||
        Cov32->L1dSetConflictOverflowSquared != 0u) {
        return 83;
    }

    if (HostSupportsAvx2()) {
        memset(Page32Avx, 0, sizeof(Page32Avx));
        memset(LargePage32Avx, 0, sizeof(LargePage32Avx));
        memset(Line32Avx, 0, sizeof(Line32Avx));
        memset(&Graph32Avx, 0, sizeof(Graph32Avx));

        Graph32Avx.NumberOfKeys = 3u;
        Graph32Avx.NumberOfVertices = 64u;
        Graph32Avx.Assigned = Assigned32;
        Graph32Avx.VertexPairs = Pairs32;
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

        if (Cov32Avx->NumberOfEndpointUsedCacheLines !=
                Cov32->NumberOfEndpointUsedCacheLines ||
            Cov32Avx->NumberOfEndpointEmptyCacheLines !=
                Cov32->NumberOfEndpointEmptyCacheLines ||
            Cov32Avx->NumberOfKeysWithVerticesMappingToSameCacheLine !=
                Cov32->NumberOfKeysWithVerticesMappingToSameCacheLine ||
            Cov32Avx->WindowedEndpointCacheLines !=
                Cov32->WindowedEndpointCacheLines ||
            Cov32Avx->HardwareLocalityScore !=
                Cov32->HardwareLocalityScore) {
            return 84;
        }
    }

    //
    // 3. Apply a +t/-t assignment shift / tree reroot on component {0, 5, 32}:
    //      Assigned[0] = 0, Assigned[5] = 1, Assigned[32] = 2 (mod 3: 0+1=1,
    //      1+2=3===0 mod 3) -> every vertex 5, 32, 16, 17 now becomes non-zero!
    //    Legacy NumberOfUsedCacheLines & Score change, while every endpoint
    //    locality metric remains bit-for-bit identical!
    //

    UsedBefore = Cov32->NumberOfUsedCacheLines;
    ScoreBefore = Cov32->Score;
    EpUsedBefore = Cov32->NumberOfEndpointUsedCacheLines;
    EpEmptyBefore = Cov32->NumberOfEndpointEmptyCacheLines;
    SameLineBefore = Cov32->NumberOfKeysWithVerticesMappingToSameCacheLine;
    WinBefore = Cov32->WindowedEndpointCacheLines;
    HwScoreBefore = Cov32->HardwareLocalityScore;

    Assigned32[0] = 0u;
    Assigned32[5] = 1u;
    Assigned32[32] = 2u;
    Assigned32[16] = 1u;
    Assigned32[17] = 1u;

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

    if (Cov32->NumberOfUsedCacheLines == UsedBefore ||
        ScoreAfter == ScoreBefore ||
        Cov32->NumberOfEndpointUsedCacheLines != EpUsedBefore ||
        Cov32->NumberOfEndpointEmptyCacheLines != EpEmptyBefore ||
        Cov32->NumberOfKeysWithVerticesMappingToSameCacheLine !=
            SameLineBefore ||
        Cov32->WindowedEndpointCacheLines != WinBefore ||
        Cov32->HardwareLocalityScore != HwScoreBefore) {
        return 85;
    }

    //
    // 4. Verify Assigned16 endpoint locality calculation (32 elements/line).
    //

    memset(Assigned16, 0, sizeof(Assigned16));
    memset(Page16, 0, sizeof(Page16));
    memset(LargePage16, 0, sizeof(LargePage16));
    memset(Line16, 0, sizeof(Line16));
    memset(&Graph16, 0, sizeof(Graph16));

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

    Graph16.Flags.UsingAssigned16 = TRUE;
    Graph16.NumberOfKeys = 3u;
    Graph16.NumberOfVertices = 128u;
    Graph16.Assigned16 = Assigned16;
    Graph16.Vertex16Pairs = Pairs16;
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
        Cov16->NumberOfKeysWithVerticesMappingToSameCacheLine != 2u) {
        return 87;
    }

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

    Status = TestOddSectorGuardPageAndMixedFastRange();
    if (Status != 0) {
        return Status;
    }

    Status = TestFullTableGpuCoverageScalarAvx2And16();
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
