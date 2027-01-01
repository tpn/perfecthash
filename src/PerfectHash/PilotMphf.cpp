/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotMphf.cpp

Abstract:

    Implements a compact static Minimal Perfect Hash Function (MPHF) using
    PtrHash-inspired sharded skewed bucketing, 8-bit per-bucket pilots with
    bounded cuckoo displacement search, and a compact overflow-slot hole remap
    table (~2.55 bits/key for large single shards, 2.65-2.68 sharded).

    Also implements 2-stage software-prefetched ring-buffer streaming batch
    lookup for LLC/DRAM-resident tables.

--*/

//
// The SDK and shared C headers use C-only alignment and conversion
// conventions, volatile fields, unused inline helpers and getenv().
//

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4365 4505 4514 4996 5029 5220)
#if _MSC_VER >= 1950
// Older toolsets reject the SDK enum migration warning number.
#pragma warning(disable: 4865)
#endif
#endif

//
// Include the public API before the compatibility layer defines _WIN64
// on non-Windows systems in standalone builds of the solver.
//

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PerfectHash.h>

#ifndef EXTERN_C_BEGIN
#define EXTERN_C_BEGIN extern "C" {
#define EXTERN_C_END }
#endif

EXTERN_C_BEGIN
#include "PilotMphf.h"
EXTERN_C_END

#ifdef _MSC_VER
#pragma warning(pop)
// Preserve the inlining and Spectre warning policy from PerfectHash.h.
#pragma warning(disable: 4710 4711 5045)
#endif

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#ifdef PH_WINDOWS
#include <malloc.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

//
// Standalone users of the solver do not link the compatibility layer.
//

#if defined(_PERFECT_HASH_INTERNAL_BUILD) && \
    (defined(PH_WINDOWS) || defined(__linux__))
#define PH_PILOT_VIRTUAL_ALLOC
#ifdef __linux__
#include <sys/mman.h>
#endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PH_PILOT_NOINLINE __attribute__((noinline))
#define PH_PILOT_LIKELY(Expr)   __builtin_expect(!!(Expr), 1)
#define PH_PILOT_UNLIKELY(Expr) __builtin_expect(!!(Expr), 0)
#define PH_PILOT_PREFETCH_L1(Addr) __builtin_prefetch((const void *)(Addr), 0, 3)
#elif defined(_MSC_VER)
#define PH_PILOT_NOINLINE __declspec(noinline)
#define PH_PILOT_LIKELY(Expr)   (Expr)
#define PH_PILOT_UNLIKELY(Expr) (Expr)
#if defined(_M_X64) || defined(_M_IX86)
#pragma warning(push)
#pragma warning(disable: 4255 4514 4668 4820 28251)
#include <xmmintrin.h>
#pragma warning(pop)
#define PH_PILOT_PREFETCH_L1(Addr) _mm_prefetch((const char *)(Addr), _MM_HINT_T0)
#elif defined(_M_ARM64)
#define PH_PILOT_PREFETCH_L1(Addr) __prefetch((const void *)(Addr))
#else
#define PH_PILOT_PREFETCH_L1(Addr) ((void)(Addr))
#endif
#else
#define PH_PILOT_NOINLINE
#define PH_PILOT_LIKELY(Expr)   (Expr)
#define PH_PILOT_UNLIKELY(Expr) (Expr)
#define PH_PILOT_PREFETCH_L1(Addr) ((void)(Addr))
#endif

#define PH_PILOT_MAX_BUCKET_KEYS 64u
#define PH_PILOT_MAX_GLOBAL_ATTEMPTS 64u
#define PH_PILOT_MAX_CHAIN_EVICTIONS 2048u
#define PH_PILOT_PREFETCH_DISTANCE 32u
#define PH_PILOT_PREFETCH_MASK (PH_PILOT_PREFETCH_DISTANCE - 1u)

#ifdef PH_WINDOWS
C_ASSERT((PH_PILOT_MAX_THREADS - 1u) <= MAXIMUM_WAIT_OBJECTS);
#endif

FORCEINLINE
uint32_t
PhPilotCtz64(
    _In_ uint64_t Value
    )
{
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll((unsigned long long)Value);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long Index = 0;
    _BitScanForward64(&Index, Value);
    return (uint32_t)Index;
#else
    uint32_t Count = 0;
    while ((Value & 1ULL) == 0ULL) {
        Value >>= 1ULL;
        Count++;
    }
    return Count;
#endif
}

FORCEINLINE
uint32_t
PhPilotPopcnt64(
    _In_ uint64_t Value
    )
{
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll((unsigned long long)Value);
#else
    Value = Value - ((Value >> 1) & 0x5555555555555555ULL);
    Value = (Value & 0x3333333333333333ULL) +
            ((Value >> 2) & 0x3333333333333333ULL);
    return (uint32_t)((((Value + (Value >> 4)) & 0x0F0F0F0F0F0F0F0FULL) *
                       0x0101010101010101ULL) >> 56);
#endif
}

#include "PilotMphfHash.h"

typedef struct _PH_PILOT_COEFF_TABLE {
    uint64_t Values[256];
} PH_PILOT_COEFF_TABLE;

static constexpr
PH_PILOT_COEFF_TABLE
PhPilotMakeCoeffTable(
    VOID
    )
{
    PH_PILOT_COEFF_TABLE Table = {};
    uint32_t Index = 0u;

    for (; Index < ARRAYSIZE(Table.Values); Index++) {
        Table.Values[Index] = PhPilotCoeff64((uint8_t)Index);
    }
    return Table;
}

alignas(64) static constexpr PH_PILOT_COEFF_TABLE PhPilotCoeffs =
    PhPilotMakeCoeffTable();

#ifndef PH_R11_EXPORT
static constexpr
bool
PhPilotCoeffsAreOdd(
    VOID
    )
{
    uint32_t Index = 0u;

    for (; Index < ARRAYSIZE(PhPilotCoeffs.Values); Index++) {
        if ((PhPilotCoeffs.Values[Index] & 1ULL) == 0ULL) {
            return false;
        }
    }
    return true;
}

static_assert(PhPilotCoeffs.Values[0] == 0x6F68261B57E7A771ULL);
static_assert(PhPilotCoeffs.Values[255] == 0x43E4EEE575DE77D5ULL);
static_assert(PhPilotCoeffsAreOdd());
#endif

template<bool SingleShard>
FORCEINLINE
uint64_t
PhPilotPartProduct(
    _In_ uint64_t Hx,
    _In_ uint32_t NumParts
    )
{
    const uint64_t Top = Hx >> 32;

    if constexpr (SingleShard) {
        return Top;
    } else {
        return Top * NumParts;
    }
}

//
// The high half selects the shard.  Apply the quadratic skew to the low
// half to concentrate keys in early buckets, placed while slots are free.
//

template<bool SingleShard>
FORCEINLINE
uint32_t
PhPilotExtractPartAndBucket(
    _In_ uint64_t Hx,
    _In_ uint32_t NumParts,
    _In_ uint32_t BucketsPerPart,
    _Out_ uint32_t *Part
    )
{
    const uint64_t Product = PhPilotPartProduct<SingleShard>(Hx, NumParts);

    return PhPilotBucketFromProduct(Product, BucketsPerPart, Part);
}

template<bool SingleShard>
FORCEINLINE
uint32_t
PhPilotExtractRelBucket(
    _In_ uint64_t Hx,
    _In_ uint32_t NumParts,
    _In_ uint32_t BucketsPerPart
    )
{
    uint32_t Part;

    return PhPilotExtractPartAndBucket<SingleShard>(
        Hx, NumParts, BucketsPerPart, &Part
    );
}

FORCEINLINE
uint64_t
PhPilotAesCoeff(
    _In_ uint8_t Pilot
    )
{
    return (((uint64_t)Pilot + 1ULL) * 0x9E3779B97F4A7C15ULL) | 1ULL;
}

template<bool Tableless>
FORCEINLINE
uint64_t
PhPilotCoefficient(
    _In_ uint8_t Pilot
    )
{
    return Tableless ? PhPilotAesCoeff(Pilot) : PhPilotCoeffs.Values[Pilot];
}

FORCEINLINE
uint64_t
PhPilotHashKey(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ PH_KEY128 Key
    )
{
    if (Table->Flags.HardwareAes) {
        return PhAesHashHardware(&Table->AesKeys, Key.Low, Key.High);
    }
    return PhAesHashSoftware(&Table->AesKeys, Key.Low, Key.High);
}

FORCEINLINE
uint64_t
PhPilotHashKey(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint64_t Key
    )
{
    if (Table->Flags.UseAes) {
        // Rotate the second copy to spread aligned keys across columns.
        const uint64_t High = (Key >> 32) | (Key << 32);

        return PhPilotHashKey(Table, PH_KEY128{ Key, High });
    }
    return PhPilotMix64(Key ^ Table->GlobalSeed);
}

template<bool SingleShard, typename KeyType>
FORCEINLINE
PH_PILOT_RING_ENTRY
PhPilotLocate(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ KeyType Key
    )
{
    const uint64_t Hx = PhPilotHashKey(Table, Key);
    uint32_t Part;
    const uint32_t Bucket = PhPilotExtractPartAndBucket<SingleShard>(
        Hx,
        Table->NumParts,
        Table->BucketsPerPart,
        &Part
    );
    const uint64_t GlobalBucket =
        (uint64_t)Part * Table->BucketsPerPart + Bucket;

    return { Hx, GlobalBucket, Part, 0u };
}

template<bool NativeAes = false>
FORCEINLINE
uint32_t
PhPilotResolve(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ const PH_PILOT_RING_ENTRY *Entry
    )
{
    const uint8_t Pilot = Table->Pilots[Entry->GlobalBucket];
    const uint32_t Relative = PhPilotHashSlotWithCoeff(
        Entry->Hx,
        (NativeAes || Table->Flags.UseAes) ? PhPilotAesCoeff(Pilot) :
                                       PhPilotCoeffs.Values[Pilot],
        Table->SlotsPerPart
    );
    const uint64_t Slot =
        (uint64_t)Entry->Part * Table->SlotsPerPart + Relative;

    if (PH_PILOT_LIKELY(Slot < Table->NumberOfKeys)) {
        return (uint32_t)Slot;
    }
    return Table->Remap[Slot - Table->NumberOfKeys];
}

EXTERN_C_BEGIN

uint32_t
PhPilotResolveConcurrency(
    _In_ uint32_t RequestedConcurrency,
    _In_ uint32_t NumParts
    )
{
    return PhPilotResolveConcurrencyInline(RequestedConcurrency, NumParts);
}

uint32_t
PhPilotSelectProcessorGroupWeighted(
    _In_reads_(GroupCount) const uint32_t *GroupWeights,
    _In_ uint32_t GroupCount,
    _Inout_updates_(GroupCount) int64_t *CurrentWeights,
    _In_ int64_t TotalWeight
    )
{
    uint32_t GroupIndex;
    uint32_t BestGroup = 0u;
    int64_t BestWeight = INT64_MIN;
    BOOLEAN Found = FALSE;

    if (GroupCount == 0u || TotalWeight <= 0) {
        return 0u;
    }

    for (GroupIndex = 0u; GroupIndex < GroupCount; GroupIndex++) {
        if (GroupWeights[GroupIndex] == 0u) {
            continue;
        }
        CurrentWeights[GroupIndex] += (int64_t)GroupWeights[GroupIndex];
        if (!Found || CurrentWeights[GroupIndex] > BestWeight) {
            BestWeight = CurrentWeights[GroupIndex];
            BestGroup = GroupIndex;
            Found = TRUE;
        }
    }

    if (Found) {
        CurrentWeights[BestGroup] -= TotalWeight;
    }

    return BestGroup;
}

EXTERN_C_END

static
VOID
PhPilotComputeDimensions(
    _In_ uint64_t NumberOfKeys,
    _Out_ uint32_t *OutNumParts,
    _Out_ uint32_t *OutBucketsPerPart,
    _Out_ uint32_t *OutSlotsPerPart
    )
{
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;

    if (NumberOfKeys < 64ULL) {
        NumParts = PhPilotComputeNumParts(NumberOfKeys);
        BucketsPerPart = (uint32_t)NumberOfKeys;
        if (BucketsPerPart == 0u) {
            BucketsPerPart = 1u;
        }
        SlotsPerPart = (uint32_t)NumberOfKeys + 8u;
    } else if (NumberOfKeys < PH_PILOT_MULTI_SHARD_MIN_KEYS) {
        //
        // Single shard (zero cross-shard binomial variance):
        //   lambda = 3.60 keys/bucket (2.222 bits/key pilots)
        //   alpha  = 0.990 load factor (0.323 bits/key remap)
        //   Total ~= 2.545 bits/key.
        //
        NumParts = PhPilotComputeNumParts(NumberOfKeys);
        BucketsPerPart = (uint32_t)((NumberOfKeys * 10ULL + 35ULL) / 36ULL);
        SlotsPerPart = (uint32_t)((NumberOfKeys * 1000ULL + 989ULL) / 990ULL);
        if (SlotsPerPart <= (uint32_t)NumberOfKeys + 1u) {
            SlotsPerPart = (uint32_t)NumberOfKeys + 2u;
        }
    } else {
        //
        // Use slightly more buckets (3.64 keys/bucket) to reduce
        // displacement in the busiest shards.  At 98.6% mean load the
        // remap and pilots cost about 2.65 bits/key.  Rounding up to
        // whole occupancy words adds < 0.021 bits/key at 96K keys/shard.
        //
        uint64_t DenomBuckets;
        uint64_t DenomSlots;
        uint64_t RawSlots;

        NumParts = PhPilotComputeNumParts(NumberOfKeys);
        DenomBuckets = 364ULL * (uint64_t)NumParts;
        BucketsPerPart =
            (uint32_t)((NumberOfKeys * 100ULL + DenomBuckets - 1ULL) /
                       DenomBuckets);
        DenomSlots = 986ULL * (uint64_t)NumParts;
        RawSlots =
            (NumberOfKeys * 1000ULL + DenomSlots - 1ULL) / DenomSlots;
        RawSlots = (RawSlots + 63ULL) & ~63ULL;
        SlotsPerPart = (uint32_t)RawSlots;
    }

    *OutNumParts = NumParts;
    *OutBucketsPerPart = BucketsPerPart;
    *OutSlotsPerPart = SlotsPerPart;
}

typedef struct _PH_PILOT_THREAD_TASK {
    struct _PH_PILOT_BUILD_SHARED *Shared;
    uint64_t *SortedHx;
    uint8_t *SlotOwner;
    uint32_t *BucketOffsets;
    uint32_t *BucketCursor;
    uint32_t *SortedBuckets;
    uint32_t *EvictQueue;
    uint8_t *BucketPlaced;
    uint32_t ThreadIndex;
    uint32_t Reserved;
    uint64_t KeyBegin;
    uint64_t KeyEnd;
#ifdef PH_WINDOWS
    GROUP_AFFINITY Affinity;
#endif
} PH_PILOT_THREAD_TASK, *PPH_PILOT_THREAD_TASK;

typedef
VOID
(*PPH_PILOT_PHASE)(
    _Inout_ PPH_PILOT_THREAD_TASK Task
    );

typedef struct _PH_PILOT_BUILD_SHARED {
    const void *Keys;
    uint64_t NumberOfKeys;
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;
    uint32_t ThreadCount;
    size_t RowStride;
    const PH_PILOT_MPHF_TABLE *Table;
    uint32_t *ThreadPartCounts;
    uint32_t *ThreadPartOffsets;
    uint32_t *PartOffsets;
    uint64_t *AllPartHx;
    uint8_t *Pilots;
    uint64_t *GlobalOccupiedWords;
#ifdef _MSC_VER
    // Workers share this state by address. No implicit copies are used.
#pragma warning(push)
#pragma warning(disable: 5220)
#endif
    volatile LONG NextPart;
    volatile LONG AbortFlag;
    volatile LONG FirstError;
    volatile LONG ObservedGroupMaskLo;
    volatile LONG ObservedGroupMaskHi;
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    uint32_t Generation;
    uint32_t Pending;
    uint32_t Reserved;
    PPH_PILOT_PHASE Phase;
#ifdef PH_WINDOWS
    SRWLOCK Lock;
    CONDITION_VARIABLE Work;
    CONDITION_VARIABLE Done;
    HANDLE Threads[PH_PILOT_MAX_THREADS - 1u];
#else
    pthread_mutex_t Lock;
    pthread_cond_t Work;
    pthread_cond_t Done;
    pthread_t Threads[PH_PILOT_MAX_THREADS - 1u];
#endif
} PH_PILOT_BUILD_SHARED, *PPH_PILOT_BUILD_SHARED;

#define PH_PILOT_ALIGNMENT 128u
#define PH_PILOT_ROW_ENTRIES (PH_PILOT_ALIGNMENT / sizeof(uint32_t))

C_ASSERT(PH_PILOT_ROW_ENTRIES == 32u);
C_ASSERT(PH_PILOT_MULTI_SHARD_MIN_KEYS >=
         2ULL * PH_PILOT_TARGET_KEYS_PER_SHARD);

static
PVOID
PhPilotAllocateAligned(
    _In_ size_t Bytes
    )
{
#ifdef PH_WINDOWS
    return _aligned_malloc(Bytes, PH_PILOT_ALIGNMENT);
#else
    PVOID Buffer;

    if (posix_memalign(&Buffer, PH_PILOT_ALIGNMENT, Bytes) != 0) {
        return NULL;
    }
    return Buffer;
#endif
}

static
VOID
PhPilotFreeAligned(
    _Frees_ptr_opt_ PVOID Buffer
    )
{
#ifdef PH_WINDOWS
    _aligned_free(Buffer);
#else
    free(Buffer);
#endif
}

#ifdef PH_PILOT_VIRTUAL_ALLOC
static
PVOID
PhPilotTryMapTableData(
    _In_ SIZE_T Bytes,
    _In_ SIZE_T PageBytes,
    _In_ PH_PILOT_PAGE_POLICY PagePolicy
    )
{
    if (PagePolicy == PhPilotPagesDisabled) {
#ifdef MADV_NOHUGEPAGE
        PVOID Buffer;

        //
        // Keep the advice off heap pages shared with other allocations.
        //

        Buffer = VirtualAlloc(NULL,
                              Bytes,
                              MEM_COMMIT | MEM_RESERVE,
                              PAGE_READWRITE);
        if (Buffer) {
            (void)madvise(Buffer, Bytes, MADV_NOHUGEPAGE);
        }
        return Buffer;
#else
        return NULL;
#endif
    }

    if (Bytes > SIZE_MAX - (PageBytes - 1)) {
        return NULL;
    }
    return VirtualAlloc(NULL,
                        ALIGN_UP(Bytes, PageBytes),
                        MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                        PAGE_READWRITE);
}
#endif

EXTERN_C_BEGIN

HRESULT
PhPilotAllocateTableData(
    _Inout_ PPH_PILOT_MPHF_TABLE Table,
    _In_ PH_PILOT_PAGE_POLICY PagePolicy
    )
{
    const size_t Buckets = (size_t)Table->TotalBuckets;
    const size_t Count = Table->RemapCount;

#ifdef PH_PILOT_VIRTUAL_ALLOC
    const SIZE_T PageBytes = GetLargePageMinimum();
    const uint64_t RemapBytes = (uint64_t)Count * sizeof(uint32_t);

    //
    // Even a small opt-out needs a private mapping for MADV_NOHUGEPAGE.
    //

#ifdef MADV_NOHUGEPAGE
    const bool Explicit = PagePolicy != PhPilotPagesAuto;
#else
    const bool Explicit = PagePolicy == PhPilotPagesLarge;
#endif

    if (PageBytes && (Explicit || Buckets + RemapBytes >= PageBytes)) {
        const size_t Mask = sizeof(uint32_t) - 1;
        const size_t Offset = (Buckets + Mask) & ~Mask;
        size_t Bytes;
        uint8_t *Pilots;
        uint32_t *Remap;

        //
        // Keep the pilots at the mapping base and align the remap after
        // them.  The packed format and page threshold exclude padding.
        //

        if (Offset < Buckets || RemapBytes > SIZE_MAX - Offset) {
            return E_OUTOFMEMORY;
        }
        Bytes = Offset + (size_t)RemapBytes;
        Pilots = (uint8_t *)PhPilotTryMapTableData(Bytes,
                                                   PageBytes,
                                                   PagePolicy);
        if (Pilots) {
            Table->Flags.DataAllocation = PhPilotDataVirtual;
        } else if (Table->Pilots) {
            return S_OK;
        } else {
            Pilots = (uint8_t *)PhPilotAllocateAligned(Bytes);
            if (!Pilots) {
                return E_OUTOFMEMORY;
            }
            Table->Flags.DataAllocation = PhPilotDataAligned;
        }
        Remap = (uint32_t *)(Pilots + Offset);

        //
        // The optional CUDA builder already returned separate heap
        // buffers.  Copy only if we acquired a dedicated mapping.
        //

        if (Table->Pilots) {
            memcpy(Pilots, Table->Pilots, Buckets);
            memcpy(Remap, Table->Remap, (size_t)RemapBytes);
            free(Table->Pilots);
            free(Table->Remap);
        }
        Table->Pilots = Pilots;
        Table->Remap = Remap;
        return S_OK;
    }
#else
    UNREFERENCED_PARAMETER(PagePolicy);
#endif

    if (!Table->Pilots) {
        Table->Pilots = (uint8_t *)calloc(Buckets, sizeof(uint8_t));
        Table->Remap = (uint32_t *)calloc(Count ? Count : 1u, sizeof(uint32_t));
        if (!Table->Pilots || !Table->Remap) {
            return E_OUTOFMEMORY;
        }
    }
    return S_OK;
}

EXTERN_C_END

//
// Each worker owns one allocation, with the widest slice first.  The
// largest input to a single shard is below 256K keys.  SortedHx needs
// room for the heaviest admissible shard, not just the average.
//

static
HRESULT
PhPilotInitializeScratch(
    _Inout_ PPH_PILOT_THREAD_TASK Task
    )
{
    const size_t Slots = Task->Shared->SlotsPerPart;
    const size_t Buckets = Task->Shared->BucketsPerPart;
    const size_t OwnerCount = Task->Shared->ThreadCount == 1u ? Slots : 0u;
    const size_t Bytes = Slots * sizeof(uint64_t) +
                         (OwnerCount + 4u * Buckets + 3u) * sizeof(uint32_t) +
                         Buckets * sizeof(uint8_t);
    size_t Offset;
    uint8_t *Buffer;

    Buffer = (uint8_t *)PhPilotAllocateAligned(Bytes);
    if (!Buffer) {
        return E_OUTOFMEMORY;
    }

    //
    // Fault the arena locally, after processor group placement.  A 4K
    // stride also covers hosts with 16K or 64K base pages.
    //

    for (Offset = 0; Offset < Bytes; Offset += 4096u) {
        Buffer[Offset] = 0;
    }
    Buffer[Bytes - 1u] = 0;

    //
    // Reserve a dedicated owner map only for the serial path. Parallel
    // workers bind SlotOwner to reusable storage after grouping a shard.
    //

    Task->SortedHx = (uint64_t *)Buffer;
    Task->SlotOwner = (uint8_t *)(Task->SortedHx + Slots);
    Task->BucketOffsets = (uint32_t *)Task->SlotOwner + OwnerCount;
    Task->BucketCursor = Task->BucketOffsets + Buckets + 1u;
    Task->SortedBuckets = Task->BucketCursor + Buckets + 1u;
    Task->EvictQueue = Task->SortedBuckets + Buckets;
    Task->BucketPlaced = (uint8_t *)(Task->EvictQueue + Buckets + 1u);
    return S_OK;
}

FORCEINLINE
BOOLEAN
PhPilotAborted(
    _Inout_ PPH_PILOT_BUILD_SHARED Shared
    )
{
#if defined(_MSC_VER) && !defined(__clang__)
    return (ReadAcquire(&Shared->AbortFlag) != 0) ? TRUE : FALSE;
#else
    return __atomic_load_n(&Shared->AbortFlag, __ATOMIC_ACQUIRE) != 0;
#endif
}

static
int
__cdecl
PhPilotCompareKeys(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    const uint64_t A = *(const uint64_t *)Left;
    const uint64_t B = *(const uint64_t *)Right;

    return (A > B) - (A < B);
}

//
// Only on rejected inputs.  Avoid a quadratic scan if a caller supplies
// a large number of distinct keys hashing to the same bucket.
//

static
BOOLEAN
PhPilotHasDuplicates(
    _Inout_updates_(Count) uint64_t *Values,
    _In_ size_t Count
    )
{
    size_t Index;

    qsort(Values, Count, sizeof(*Values), PhPilotCompareKeys);
    for (Index = 1u; Index < Count; Index++) {
        if (Values[Index] == Values[Index - 1u]) {
            return TRUE;
        }
    }
    return FALSE;
}

typedef struct _PH_PILOT_BUCKET {
    const uint64_t *Hx;
    uint64_t *Occupied;
    uint8_t *Owners;
    uint32_t SlotsPerPart;
    uint32_t Bucket;
    uint32_t Size;
    uint32_t StartPilot;
} PH_PILOT_BUCKET, *PPH_PILOT_BUCKET;

FORCEINLINE
BOOLEAN
PhPilotSlotOccupied(
    _In_ const PH_PILOT_BUCKET *Probe,
    _In_ uint32_t Slot
    )
{
    return (Probe->Occupied[Slot >> 6] & (1ULL << (Slot & 63u))) != 0;
}

FORCEINLINE
uint32_t
PhPilotReadOwner(
    _In_ const uint8_t *Owners,
    _In_ uint32_t Slot
    )
{
    uint32_t Owner;

    memcpy(&Owner, Owners + Slot * sizeof(Owner), sizeof(Owner));
    return Owner;
}

FORCEINLINE
VOID
PhPilotWriteOwner(
    _Inout_ uint8_t *Owners,
    _In_ uint32_t Slot,
    _In_ uint32_t Owner
    )
{
    memcpy(Owners + Slot * sizeof(Owner), &Owner, sizeof(Owner));
}

FORCEINLINE
VOID
PhPilotClaimSlot(
    _In_ const PH_PILOT_BUCKET *Probe,
    _In_ uint32_t Slot
    )
{
    Probe->Occupied[Slot >> 6] |= 1ULL << (Slot & 63u);
    PhPilotWriteOwner(Probe->Owners, Slot, Probe->Bucket);
}

//
// Keep the hashes live across failed probes.  Only publish slots after
// checking both the occupancy bitmap and collisions within this bucket.
//

template<uint32_t FixedSz, bool Tableless>
FORCEINLINE
BOOLEAN
PhPilotTryPlaceFixedBucket(
    _In_ const PH_PILOT_BUCKET *Probe,
    _Inout_ uint8_t *PlacedPilot
    )
{
    static_assert(FixedSz >= 1u && FixedSz <= 4u);
    const uint64_t Hx0 = Probe->Hx[0];
    const uint64_t Hx1 = FixedSz >= 2u ? Probe->Hx[1] : 0;
    const uint64_t Hx2 = FixedSz >= 3u ? Probe->Hx[2] : 0;
    const uint64_t Hx3 = FixedSz >= 4u ? Probe->Hx[3] : 0;
    const uint32_t Slots = Probe->SlotsPerPart;
    uint32_t Step;

    for (Step = 0; Step < 256u; Step++) {
        const uint8_t Pilot = (uint8_t)(Probe->StartPilot + Step);
        const uint64_t Coeff = PhPilotCoefficient<Tableless>(Pilot);
        const uint32_t Slot0 = PhPilotHashSlotWithCoeff(Hx0, Coeff, Slots);
        uint32_t Slot1;
        uint32_t Slot2;
        uint32_t Slot3;

        if (PhPilotSlotOccupied(Probe, Slot0)) {
            continue;
        }
        if constexpr (FixedSz >= 2u) {
            Slot1 = PhPilotHashSlotWithCoeff(Hx1, Coeff, Slots);
            if (PhPilotSlotOccupied(Probe, Slot1) || Slot1 == Slot0) {
                continue;
            }
        }
        if constexpr (FixedSz >= 3u) {
            Slot2 = PhPilotHashSlotWithCoeff(Hx2, Coeff, Slots);
            if (PhPilotSlotOccupied(Probe, Slot2) ||
                Slot2 == Slot0 || Slot2 == Slot1) {
                continue;
            }
        }
        if constexpr (FixedSz >= 4u) {
            Slot3 = PhPilotHashSlotWithCoeff(Hx3, Coeff, Slots);
            if (PhPilotSlotOccupied(Probe, Slot3) ||
                Slot3 == Slot0 || Slot3 == Slot1 || Slot3 == Slot2) {
                continue;
            }
        }

        PhPilotClaimSlot(Probe, Slot0);
        if constexpr (FixedSz >= 2u) {
            PhPilotClaimSlot(Probe, Slot1);
        }
        if constexpr (FixedSz >= 3u) {
            PhPilotClaimSlot(Probe, Slot2);
        }
        if constexpr (FixedSz >= 4u) {
            PhPilotClaimSlot(Probe, Slot3);
        }
        *PlacedPilot = Pilot;
        return TRUE;
    }
    return FALSE;
}

//
// Keep the caller's eviction state out of the probe loop's register set.
// The probe is a local in PhPilotPlaceBuckets. Stores through the byte
// pointers to slot owners and pilots cannot modify the probe itself.
//

template<bool Tableless>
static
PH_PILOT_NOINLINE
BOOLEAN
PhPilotTryPlaceBucket(
    _In_ const PH_PILOT_BUCKET *__restrict Probe,
    _Inout_ uint8_t *PlacedPilot
    )
{
    const uint32_t Size = Probe->Size;
    uint32_t CandSlots[PH_PILOT_MAX_BUCKET_KEYS];
    uint32_t Step;
    uint32_t Index;
    uint32_t Previous;

    switch (Size) {
        case 1:
            return PhPilotTryPlaceFixedBucket<1, Tableless>(Probe, PlacedPilot);
        case 2:
            return PhPilotTryPlaceFixedBucket<2, Tableless>(Probe, PlacedPilot);
        case 3:
            return PhPilotTryPlaceFixedBucket<3, Tableless>(Probe, PlacedPilot);
        case 4:
            return PhPilotTryPlaceFixedBucket<4, Tableless>(Probe, PlacedPilot);
    }

    for (Step = 0; Step < 256u; Step++) {
        const uint8_t Pilot = (uint8_t)(Probe->StartPilot + Step);
        const uint64_t Coeff = PhPilotCoefficient<Tableless>(Pilot);

        for (Index = 0; Index < Size; Index++) {
            const uint32_t Slot = PhPilotHashSlotWithCoeff(
                Probe->Hx[Index],
                Coeff,
                Probe->SlotsPerPart
            );

            if (PhPilotSlotOccupied(Probe, Slot)) {
                break;
            }
            for (Previous = 0; Previous < Index; Previous++) {
                if (PH_PILOT_UNLIKELY(CandSlots[Previous] == Slot)) {
                    break;
                }
            }
            if (Previous != Index) {
                break;
            }
            CandSlots[Index] = Slot;
        }

        if (Index == Size) {
            for (Index = 0; Index < Size; Index++) {
                PhPilotClaimSlot(Probe, CandSlots[Index]);
            }
            *PlacedPilot = Pilot;
            return TRUE;
        }
    }
    return FALSE;
}

//
// Keep the placement and eviction search shared by both shard layouts.
//

template<bool Tableless>
static
HRESULT
PhPilotPlaceBuckets(
    _Inout_ PPH_PILOT_THREAD_TASK Task,
    _In_ uint32_t PartIndex,
    _In_ uint32_t MaxBucketSize,
    _Inout_updates_(Task->Shared->BucketsPerPart) uint8_t *PartPilots,
    _Inout_updates_((Task->Shared->SlotsPerPart + 63u) / 64u)
        uint64_t *PartOccupiedWords
    )
{
    PPH_PILOT_BUILD_SHARED Shared = Task->Shared;
    const uint32_t BucketsPerPart = Shared->BucketsPerPart;
    const uint32_t SlotsPerPart = Shared->SlotsPerPart;
    const uint64_t GlobalSeed = Shared->Table->GlobalSeed;
    const uint32_t *BucketOffsets = Task->BucketOffsets;
    uint64_t *SortedHx = Task->SortedHx;
    uint32_t *SortedBuckets = Task->SortedBuckets;
    uint8_t *SlotOwner = Task->SlotOwner;
    uint8_t *BucketPlaced = Task->BucketPlaced;
    uint32_t *EvictQueue = Task->EvictQueue;
    uint32_t SizeHist[PH_PILOT_MAX_BUCKET_KEYS + 2];
    uint32_t SizeOffsets[PH_PILOT_MAX_BUCKET_KEYS + 2] = {};
    uint32_t TabuRing[8];
    uint32_t *Weights = Task->BucketCursor;
    constexpr uint32_t Recent = 1u << 16;
    static_assert(PH_PILOT_MAX_BUCKET_KEYS * PH_PILOT_MAX_BUCKET_KEYS <
                  Recent);
    uint32_t BucketIndex;
    uint32_t Outer;
    uint32_t Inner;
    uint32_t TargetSize;
    uint32_t NonEmptyBuckets;
    uint32_t Running;
    uint32_t QueueCap;
    uint32_t MaxEvictions;
    uint32_t Evictions;
    uint64_t RngState;
    uint32_t TabuPos;
    uint32_t OrderIdx;

    //
    // Equal hashes are duplicates under SplitMix64. The AES caller
    // checks the original keys before reporting duplicate input.
    //

    memset(SizeHist, 0, sizeof(SizeHist));
    NonEmptyBuckets = 0u;
    for (BucketIndex = 0; BucketIndex < BucketsPerPart; BucketIndex++) {
        const uint32_t Start = BucketOffsets[BucketIndex];
        const uint32_t End = BucketOffsets[BucketIndex + 1u];
        const uint32_t Sz = End - Start;
        if (Sz == 0u) {
            continue;
        }
        if (PH_PILOT_UNLIKELY(Sz > PH_PILOT_MAX_BUCKET_KEYS)) {
            return PhPilotHasDuplicates(&SortedHx[Start], Sz) ?
                   PH_E_DUPLICATE_KEYS_DETECTED : S_FALSE;
        }
        for (Outer = Start; Outer < End; Outer++) {
            const uint64_t Ha = SortedHx[Outer];
            for (Inner = Outer + 1u; Inner < End; Inner++) {
                if (PH_PILOT_UNLIKELY(Ha == SortedHx[Inner])) {
                    return PH_E_DUPLICATE_KEYS_DETECTED;
                }
            }
        }
        Weights[BucketIndex] = Sz * Sz;
        SizeHist[Sz]++;
        NonEmptyBuckets++;
    }

    Running = 0u;
    for (TargetSize = MaxBucketSize; TargetSize >= 1u; TargetSize--) {
        SizeOffsets[TargetSize] = Running;
        Running += SizeHist[TargetSize];
    }

    for (BucketIndex = 0; BucketIndex < BucketsPerPart; BucketIndex++) {
        const uint32_t Sz =
            BucketOffsets[BucketIndex + 1u] - BucketOffsets[BucketIndex];
        if (Sz > 0u) {
            SortedBuckets[SizeOffsets[Sz]++] = BucketIndex;
        }
    }

    memset(SlotOwner, 0xFF, (size_t)SlotsPerPart * sizeof(uint32_t));
    QueueCap = BucketsPerPart + 1u;

    //
    // Successful high-load shards can displace more than one bucket
    // per 16 slots.  Allow one per eight plus slack for tiny tables.
    // Also bound each displacement chain independently.  A cycle late
    // in the search must not consume the whole remaining shard budget.
    //

    MaxEvictions = SlotsPerPart / 8u + PH_PILOT_MAX_CHAIN_EVICTIONS;
    Evictions = 0u;
    RngState = PhPilotMix64(
        GlobalSeed ^ (((uint64_t)PartIndex + 1ULL) * 0x9E3779B97F4A7C15ULL)
    );
    TabuPos = 0u;

    for (OrderIdx = 0; OrderIdx < NonEmptyBuckets; OrderIdx++) {
        const uint32_t StartEvictions = Evictions;
        uint32_t QHead = 0u;
        uint32_t QTail = 0u;

        if ((OrderIdx & 255u) == 0u && PhPilotAborted(Shared)) {
            return S_FALSE;
        }
        EvictQueue[QTail++] = SortedBuckets[OrderIdx];

        while (QHead != QTail) {
            const uint32_t Bucket = EvictQueue[QHead];
            uint32_t Start;
            uint32_t Sz;
            const uint64_t *BHx;
            PH_PILOT_BUCKET Probe;
            uint32_t MinimumCost;
            uint32_t BestCost;
            uint8_t BestPilot;
            uint32_t BestSlots[PH_PILOT_MAX_BUCKET_KEYS];
            uint8_t EvictStartPilot;
            uint32_t Step;
            uint32_t KeyOffset;

            QHead++;
            if (QHead == QueueCap) {
                QHead = 0u;
            }
            if (BucketPlaced[Bucket]) {
                continue;
            }

            Start = BucketOffsets[Bucket];
            Sz = BucketOffsets[Bucket + 1u] - Start;
            BHx = &SortedHx[Start];

            RngState = RngState * 6364136223846793005ULL +
                       1442695040888963407ULL;
            Probe = { BHx, PartOccupiedWords, SlotOwner, SlotsPerPart,
                      Bucket, Sz, (uint8_t)(RngState >> 56) };
            if (PhPilotTryPlaceBucket<Tableless>(&Probe, &PartPilots[Bucket])) {
                goto Placed;
            }

            //
            // All 256 pilots collided with already-placed buckets: choose the
            // minimum-cost collision-free (no self-collision) pilot via
            // PtrHash quadratic bucket-size weighting + 8-entry soft tabu.
            //

            if (++Evictions > MaxEvictions ||
                Evictions - StartEvictions > PH_PILOT_MAX_CHAIN_EVICTIONS ||
                ((Evictions & 255u) == 0u && PhPilotAborted(Shared))) {
                return S_FALSE;
            }

            //
            // The free pass failed, so every valid pilot displaces at
            // least one owner.  Roots run largest first.  No owner can
            // be smaller than this chain's root, even when reinserting
            // a larger bucket.  Ignore the nonnegative recency penalty
            // for this lower bound.  The first minimum wins ties.
            //

            MinimumCost = Weights[SortedBuckets[OrderIdx]] & (Recent - 1u);
            BestCost = UINT32_MAX;
            BestPilot = 0u;

            RngState = RngState * 6364136223846793005ULL +
                       1442695040888963407ULL;
            EvictStartPilot = (uint8_t)(RngState >> 56);

            for (Step = 0; Step < 256u; Step++) {
                const uint8_t Pilot = (uint8_t)(EvictStartPilot + Step);
                const uint64_t Coeff = PhPilotCoefficient<Tableless>(Pilot);
                uint32_t CandSlots[PH_PILOT_MAX_BUCKET_KEYS];
                uint32_t SeenOwners[PH_PILOT_MAX_BUCKET_KEYS];
                uint32_t Cost = 0u;
                uint32_t Previous;

                for (KeyOffset = 0; KeyOffset < Sz; KeyOffset++) {
                    const uint32_t Slot = PhPilotHashSlotWithCoeff(
                        BHx[KeyOffset],
                        Coeff,
                        SlotsPerPart
                    );
                    const uint32_t Owner = PhPilotReadOwner(SlotOwner, Slot);
                    BOOLEAN Charge = Owner != UINT32_MAX;

                    //
                    // A repeated slot invalidates this pilot.  Distinct
                    // slots of the same victim incur its cost only once.
                    //

                    for (Previous = 0; Previous < KeyOffset; Previous++) {
                        if (PH_PILOT_UNLIKELY(CandSlots[Previous] == Slot)) {
                            break;
                        }
                        if (SeenOwners[Previous] == Owner) {
                            Charge = FALSE;
                        }
                    }
                    if (Previous != KeyOffset) {
                        break;
                    }
                    if (Charge) {
                        const uint32_t Weight = Weights[Owner];

                        Cost += (Weight & (Recent - 1u)) +
                                (Weight >= Recent ? 256u : 0u);
                        if (Cost >= BestCost) {
                            break;
                        }
                    }
                    CandSlots[KeyOffset] = Slot;
                    SeenOwners[KeyOffset] = Owner;
                }

                if (KeyOffset == Sz && Cost < BestCost) {
                    BestCost = Cost;
                    BestPilot = Pilot;
                    memcpy(BestSlots, CandSlots, Sz * sizeof(uint32_t));
                    if (BestCost == MinimumCost) {
                        break;
                    }
                }
            }

            if (BestCost == UINT32_MAX) {
                return S_FALSE;
            }

            //
            // Evict each distinct victim bucket occupying BestSlots[0..Sz-1].
            //

            for (KeyOffset = 0; KeyOffset < Sz; KeyOffset++) {
                const uint32_t Victim = PhPilotReadOwner(
                    SlotOwner, BestSlots[KeyOffset]
                );
                uint64_t VictimCoeff;
                uint32_t VStart;
                uint32_t VEnd;
                uint32_t VictimKeyIndex;

                if (Victim == UINT32_MAX) {
                    continue;
                }

                VictimCoeff = PhPilotCoefficient<Tableless>(PartPilots[Victim]);
                VStart = BucketOffsets[Victim];
                VEnd = BucketOffsets[Victim + 1u];
                for (VictimKeyIndex = VStart;
                     VictimKeyIndex < VEnd;
                     VictimKeyIndex++) {
                    const uint32_t VSlot = PhPilotHashSlotWithCoeff(
                        SortedHx[VictimKeyIndex],
                        VictimCoeff,
                        SlotsPerPart
                    );
                    PartOccupiedWords[VSlot >> 6] &= ~(1ULL << (VSlot & 63u));
                    PhPilotWriteOwner(SlotOwner, VSlot, UINT32_MAX);
                }
                BucketPlaced[Victim] = 0u;
                EvictQueue[QTail] = Victim;
                QTail++;
                if (QTail == QueueCap) {
                    QTail = 0u;
                }
            }

            //
            // Commit BestPilot for Bucket.
            //

            for (KeyOffset = 0; KeyOffset < Sz; KeyOffset++) {
                PhPilotClaimSlot(&Probe, BestSlots[KeyOffset]);
            }
            PartPilots[Bucket] = BestPilot;

Placed:
            //
            // Reuse the scatter cursors for squared bucket sizes.  Count
            // occurrences in the last eight placements in the upper half.
            // A reinserted bucket can occur twice but pays the penalty once.
            //

            if (TabuPos >= 8u) {
                Weights[TabuRing[TabuPos & 7u]] -= Recent;
            }
            Weights[Bucket] += Recent;
            TabuRing[TabuPos++ & 7u] = Bucket;
            BucketPlaced[Bucket] = 1u;
        }
    }

    return S_OK;
}

//
// Solve a single shard.  The histogram has already rejected overflowing
// shards.  S_FALSE asks the caller to retry with a new global seed.
//

template<bool SingleShard>
static
HRESULT
PhPilotSolvePart(
    _Inout_ PPH_PILOT_THREAD_TASK Task,
    _In_ uint32_t PartIndex,
    _Inout_updates_(PartKeyCount) uint64_t *PartHx,
    _In_ uint32_t PartKeyCount,
    _Out_writes_(Task->Shared->BucketsPerPart) uint8_t *PartPilots,
    _Out_writes_((Task->Shared->SlotsPerPart + 63u) / 64u)
        uint64_t *PartOccupiedWords
    )
{
    PPH_PILOT_BUILD_SHARED Shared = Task->Shared;
    const uint32_t NumParts = Shared->NumParts;
    const uint32_t BucketsPerPart = Shared->BucketsPerPart;
    const uint32_t SlotsPerPart = Shared->SlotsPerPart;
    const size_t OccWordCount = (size_t)((SlotsPerPart + 63u) / 64u);
    uint32_t *BucketOffsets = Task->BucketOffsets;
    uint32_t *BucketCursor = Task->BucketCursor;
    uint64_t *SortedHx = Task->SortedHx;
    uint32_t Index;
    uint32_t BucketIndex;
    uint32_t MaxBucketSize;

    memset(PartPilots, 0, BucketsPerPart * sizeof(uint8_t));
    memset(PartOccupiedWords, 0, OccWordCount * sizeof(uint64_t));

    if (PartKeyCount == 0u) {
        return S_OK;
    }

    memset(BucketOffsets, 0, (BucketsPerPart + 1u) * sizeof(uint32_t));
    memset(Task->BucketPlaced, 0, BucketsPerPart * sizeof(uint8_t));

    //
    // Pass 1: Histogram bucket sizes within this shard.
    //

    for (Index = 0; Index < PartKeyCount; Index++) {
        const uint32_t RelBucket = PhPilotExtractRelBucket<SingleShard>(
            PartHx[Index],
            NumParts,
            BucketsPerPart
        );

        BucketOffsets[RelBucket + 1u]++;
    }

    MaxBucketSize = 0u;
    for (BucketIndex = 0; BucketIndex < BucketsPerPart; BucketIndex++) {
        const uint32_t Sz = BucketOffsets[BucketIndex + 1u];
        if (Sz > MaxBucketSize) {
            MaxBucketSize = Sz;
        }
        BucketOffsets[BucketIndex + 1u] += BucketOffsets[BucketIndex];
    }

    memcpy(BucketCursor,
           BucketOffsets,
           ((size_t)BucketsPerPart + 1u) * sizeof(uint32_t));

    //
    // Pass 2: Group keys contiguously by bucket.
    //

    for (Index = 0; Index < PartKeyCount; Index++) {
        const uint64_t Hx = PartHx[Index];
        const uint32_t RelBucket = PhPilotExtractRelBucket<SingleShard>(
            Hx,
            NumParts,
            BucketsPerPart
        );

        SortedHx[BucketCursor[RelBucket]++] = Hx;
    }

    //
    // A claim gives this worker exclusive use of the shard's scatter
    // slice. Once grouping finishes, only SortedHx is read. The old
    // slice and the unused sort tail together hold SlotsPerPart hashes.
    // Either the slice or the tail can therefore hold one 32-bit owner
    // per slot. Byte copies avoid aliasing hashes as uint32_t values.
    //

    if (!SingleShard && Shared->ThreadCount > 1u) {
        Task->SlotOwner = (uint8_t *)(
            PartKeyCount * 2u >= SlotsPerPart ? PartHx : SortedHx + PartKeyCount
        );
    }

    if (Shared->Table->Flags.UseAes) {
        return PhPilotPlaceBuckets<true>(Task,
                                         PartIndex,
                                         MaxBucketSize,
                                         PartPilots,
                                         PartOccupiedWords);
    }
    return PhPilotPlaceBuckets<false>(Task,
                                      PartIndex,
                                      MaxBucketSize,
                                      PartPilots,
                                      PartOccupiedWords);
}

FORCEINLINE
VOID
PhPilotRecordWorkerProcessorGroup(
    _Inout_ PPH_PILOT_BUILD_SHARED Shared
    )
{
#ifdef PH_WINDOWS
    PROCESSOR_NUMBER CurrentProc;
    uint32_t Group;

    memset(&CurrentProc, 0, sizeof(CurrentProc));
    GetCurrentProcessorNumberEx(&CurrentProc);
    Group = (uint32_t)CurrentProc.Group;
    if (Group < 32u) {
        InterlockedOr(&Shared->ObservedGroupMaskLo, (LONG)(1u << Group));
    } else if (Group < 64u) {
        InterlockedOr(&Shared->ObservedGroupMaskHi,
                      (LONG)(1u << (Group - 32u)));
    }
#else
    __atomic_or_fetch(&Shared->ObservedGroupMaskLo, 1L, __ATOMIC_RELAXED);
#endif
}

FORCEINLINE
int
PhPilotErrorPriority(
    _In_ HRESULT Hr
    )
{
    if (Hr == PH_E_DUPLICATE_KEYS_DETECTED) {
        return 3;
    }
    if (FAILED(Hr)) {
        return 2;
    }
    if (Hr != S_OK) {
        return 1;
    }
    return 0;
}

FORCEINLINE
VOID
PhPilotRecordWorkerError(
    _Inout_ PPH_PILOT_BUILD_SHARED Shared,
    _In_ HRESULT Hr
    )
{
#ifdef PH_WINDOWS
    for (;;) {
        const LONG Cur = InterlockedCompareExchange(&Shared->FirstError, 0, 0);
        if (PhPilotErrorPriority(Hr) <= PhPilotErrorPriority((HRESULT)Cur)) {
            break;
        }
        if (InterlockedCompareExchange(&Shared->FirstError, (LONG)Hr, Cur) == Cur) {
            break;
        }
    }
    InterlockedExchange(&Shared->AbortFlag, 1);
#else
    for (;;) {
        LONG Cur = __atomic_load_n(&Shared->FirstError, __ATOMIC_ACQUIRE);
        if (PhPilotErrorPriority(Hr) <= PhPilotErrorPriority((HRESULT)Cur)) {
            break;
        }
        if (__atomic_compare_exchange_n(&Shared->FirstError,
                                        &Cur,
                                        (LONG)Hr,
                                        0,
                                        __ATOMIC_ACQ_REL,
                                        __ATOMIC_RELAXED)) {
            break;
        }
    }
    __atomic_store_n(&Shared->AbortFlag, 1, __ATOMIC_RELEASE);
#endif
}

//
// Ashton Six, "A Hash Table for Data-Intensive Work" (IkeaHT,
// Consurgent, December 2026), sends 64-byte boxes to partition
// owners. See also DRAMHiT (2023) on batched delegation.
// https://consurgent.net/blog/2026-12-31-a-hash-table-for-data-intensive-work/
//
// Here direct scatter costs less than staging eight hashes per box.
// Apply the ownership idea after the scatter barrier. Each worker
// initializes its claimed shard's pilots and bitmap, then reuses
// the consumed hashes for slot owners in PhPilotSolvePart.
//
// Both phases partition the same key range.  The histogram counts entries
// per shard and scatter consumes the corresponding prefix sums as cursors.
//

template<typename KeyType, bool Scatter>
static
VOID
PhPilotPartitionWorker(
    _Inout_ PPH_PILOT_THREAD_TASK Task
    )
{
    PPH_PILOT_BUILD_SHARED Shared = Task->Shared;
    const KeyType *Keys = (const KeyType *)Shared->Keys;
    const uint32_t NumParts = Shared->NumParts;
    const PH_PILOT_MPHF_TABLE *Table = Shared->Table;
    uint64_t *const AllPartHx = Shared->AllPartHx;
    const size_t Row = Task->ThreadIndex * Shared->RowStride;
    uint32_t *Entries = Scatter ? Shared->ThreadPartOffsets + Row :
                                  Shared->ThreadPartCounts + Row;
    uint64_t Index;

    if constexpr (!Scatter) {
        memset(Entries, 0, (size_t)NumParts * sizeof(uint32_t));
    }
    PhPilotRecordWorkerProcessorGroup(Shared);

    for (Index = Task->KeyBegin; Index < Task->KeyEnd; Index++) {
        const uint64_t Hx = PhPilotHashKey(Table, Keys[Index]);
        const uint32_t Part =
            (uint32_t)(PhPilotPartProduct<false>(Hx, NumParts) >> 32);

        if constexpr (Scatter) {
            AllPartHx[Entries[Part]++] = Hx;
        } else {
            Entries[Part]++;
        }
    }
}

static
VOID
PhPilotSolveShardsWorker(
    _Inout_ PPH_PILOT_THREAD_TASK Task
    )
{
    PPH_PILOT_BUILD_SHARED Shared = Task->Shared;
    const uint32_t NumParts = Shared->NumParts;
    const uint32_t BucketsPerPart = Shared->BucketsPerPart;
    const uint32_t SlotsPerPart = Shared->SlotsPerPart;
    const size_t WordsPerPart = (size_t)(SlotsPerPart / 64u);

    PhPilotRecordWorkerProcessorGroup(Shared);

    for (;;) {
        long Claimed;
        uint32_t Part;
        uint32_t Start;
        uint32_t Count;
        HRESULT Hr;

        if (PhPilotAborted(Shared)) {
            break;
        }
#ifdef PH_WINDOWS
        Claimed = InterlockedIncrement(&Shared->NextPart) - 1;
#else
        Claimed = __atomic_fetch_add(&Shared->NextPart, 1L, __ATOMIC_RELAXED);
#endif
        if (Claimed < 0 || (uint32_t)Claimed >= NumParts) {
            break;
        }

        Part = (uint32_t)Claimed;
        Start = Shared->PartOffsets[Part];
        Count = Shared->PartOffsets[Part + 1u] - Start;

        //
        // First-touch scratch only when this worker has work.  A late
        // worker can find every shard already claimed by its peers.
        //

        if (Count && !Task->SortedHx &&
            FAILED(PhPilotInitializeScratch(Task))) {
            PhPilotRecordWorkerError(Shared, E_OUTOFMEMORY);
            break;
        }

        Hr = PhPilotSolvePart<false>(
            Task,
            Part,
            &Shared->AllPartHx[Start],
            Count,
            &Shared->Pilots[(size_t)Part * BucketsPerPart],
            &Shared->GlobalOccupiedWords[(size_t)Part * WordsPerPart]
        );

        if (Hr != S_OK) {
            PhPilotRecordWorkerError(Shared, Hr);
            break;
        }
    }
}

//
// Phase and Pending are published under Lock.  Generation lets late
// arrivals observe a dispatch even if they missed the wakeup.  Use a
// separate wait set for the caller so the last worker always wakes it.
//

#ifdef PH_WINDOWS
#define PH_PILOT_LOCK(S) AcquireSRWLockExclusive(&(S)->Lock)
#define PH_PILOT_UNLOCK(S) ReleaseSRWLockExclusive(&(S)->Lock)
#define PH_PILOT_WAIT(S, Cv)                                     \
    SleepConditionVariableSRW(&(S)->Cv, &(S)->Lock, INFINITE, 0)
#define PH_PILOT_WAKE_WORKERS(S) WakeAllConditionVariable(&(S)->Work)
#define PH_PILOT_WAKE_CALLER(S) WakeConditionVariable(&(S)->Done)
#else
#define PH_PILOT_LOCK(S) pthread_mutex_lock(&(S)->Lock)
#define PH_PILOT_UNLOCK(S) pthread_mutex_unlock(&(S)->Lock)
#define PH_PILOT_WAIT(S, Cv) pthread_cond_wait(&(S)->Cv, &(S)->Lock)
#define PH_PILOT_WAKE_WORKERS(S) pthread_cond_broadcast(&(S)->Work)
#define PH_PILOT_WAKE_CALLER(S) pthread_cond_signal(&(S)->Done)
#endif

static
#ifdef PH_WINDOWS
DWORD
WINAPI
#else
PVOID
#endif
PhPilotThreadProc(
    _In_ PVOID Param
    )
{
    PPH_PILOT_THREAD_TASK Task = (PPH_PILOT_THREAD_TASK)Param;
    PPH_PILOT_BUILD_SHARED Shared = Task->Shared;
    uint32_t Generation = 0u;
    PPH_PILOT_PHASE Phase;

#ifdef PH_WINDOWS
    if (Task->Affinity.Mask != 0) {
        (VOID)SetThreadGroupAffinity(GetCurrentThread(), &Task->Affinity, NULL);
    }
#endif

    PH_PILOT_LOCK(Shared);
    for (;;) {
        while (Generation == Shared->Generation) {
            PH_PILOT_WAIT(Shared, Work);
        }
        Generation = Shared->Generation;
        Phase = Shared->Phase;
        if (!Phase) {
            PVOID Scratch = Task->SortedHx;

            //
            // Acknowledge shutdown under the lock. After unlocking, the
            // worker must never touch the caller's stack, even if a join
            // fails. Only the private scratch allocation remains.
            //

            if (--Shared->Pending == 0u) {
                PH_PILOT_WAKE_CALLER(Shared);
            }
            PH_PILOT_UNLOCK(Shared);
            PhPilotFreeAligned(Scratch);
            return 0;
        }
        PH_PILOT_UNLOCK(Shared);
        Phase(Task);

        PH_PILOT_LOCK(Shared);
        if (--Shared->Pending == 0u) {
            PH_PILOT_WAKE_CALLER(Shared);
        }
    }
}

static
VOID
PhPilotRunParallelPhase(
    _Inout_ PPH_PILOT_THREAD_TASK Caller,
    _In_opt_ PPH_PILOT_PHASE Phase
    )
{
    PPH_PILOT_BUILD_SHARED Shared = Caller->Shared;

    if (Shared->ThreadCount > 1u) {
        PH_PILOT_LOCK(Shared);
        Shared->Pending = Shared->ThreadCount - 1u;
        Shared->Phase = Phase;
        Shared->Generation++;
        PH_PILOT_WAKE_WORKERS(Shared);
        PH_PILOT_UNLOCK(Shared);
    }

    //
    // A null phase shuts down the team.  The caller joins all workers.
    //

    if (!Phase) {
        return;
    }
    Phase(Caller);
    if (Shared->ThreadCount > 1u) {
        PH_PILOT_LOCK(Shared);
        while (Shared->Pending != 0u) {
            PH_PILOT_WAIT(Shared, Done);
        }
        PH_PILOT_UNLOCK(Shared);
    }
}

#ifdef PH_WINDOWS
typedef
BOOL
(WINAPI *PPH_PILOT_GET_PROCESS_DEFAULT_CPU_SETS)(
    _In_ HANDLE Process,
    _Out_writes_opt_(CpuSetIdCount) PULONG CpuSetIds,
    _In_ ULONG CpuSetIdCount,
    _Out_ PULONG RequiredIdCount
    );

//
// Honor explicit host-process CPU placement policies before distributing
// worker threads across Windows processor groups via SetThreadGroupAffinity:
//
//   1. If the host process has a non-empty SetProcessDefaultCpuSets policy,
//      leave worker affinity unset so Windows schedules workers strictly within
//      the process's allowed CPU Sets (hard thread group affinity overrides
//      conflicting CPU Set assignments).
//   2. If the host process has a single-group affinity mask that is a strict
//      subset of that group's active processors (e.g., `start /affinity 0xFF`
//      or SetProcessAffinityMask), keep inherited affinity so workers never
//      escape the restricted processor mask.
//
// Unrestricted processes (spanning all groups on Windows 11+, or assigned to a
// default primary group's full active mask on Windows 10) enable weighted
// round-robin multi-group placement.
//

static
BOOLEAN
PhPilotProcessHasCustomPlacementPolicy(
    VOID
    )
{
    HMODULE KernelModule;
    PPH_PILOT_GET_PROCESS_DEFAULT_CPU_SETS GetProcessDefaultCpuSetsFn = NULL;
    DWORD_PTR ProcessAffinityMask = 0;
    DWORD_PTR SystemAffinityMask = 0;

    KernelModule = GetModuleHandleW(L"kernel32.dll");
    if (KernelModule != NULL) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
        GetProcessDefaultCpuSetsFn =
            (PPH_PILOT_GET_PROCESS_DEFAULT_CPU_SETS)(
                GetProcAddress(KernelModule, "GetProcessDefaultCpuSets")
            );
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    }
    if (GetProcessDefaultCpuSetsFn == NULL) {
        KernelModule = GetModuleHandleW(L"KernelBase.dll");
        if (KernelModule != NULL) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
            GetProcessDefaultCpuSetsFn =
                (PPH_PILOT_GET_PROCESS_DEFAULT_CPU_SETS)(
                    GetProcAddress(KernelModule, "GetProcessDefaultCpuSets")
                );
#ifdef _MSC_VER
#pragma warning(pop)
#endif
        }
    }

    if (GetProcessDefaultCpuSetsFn != NULL) {
        ULONG RequiredIdCount = 0u;
        (VOID)GetProcessDefaultCpuSetsFn(GetCurrentProcess(),
                                         NULL,
                                         0u,
                                         &RequiredIdCount);
        if (RequiredIdCount > 0u) {
            return TRUE;
        }
    }

    if (GetProcessAffinityMask(GetCurrentProcess(),
                               &ProcessAffinityMask,
                               &SystemAffinityMask)) {
        if (ProcessAffinityMask != 0 &&
            ProcessAffinityMask != SystemAffinityMask) {
            return TRUE;
        }
    }

    return FALSE;
}

EXTERN_C_BEGIN

uint32_t
PhPilotQueryProcessorGroups(
    _Out_writes_(PH_PILOT_MAX_PROCESSOR_GROUPS) uint32_t *GroupWeights,
    _Out_writes_(PH_PILOT_MAX_PROCESSOR_GROUPS) KAFFINITY *GroupMasks,
    _Out_ int64_t *OutTotalWeight,
    _Out_ uint32_t *OutActiveGroupCount
    )
{
    uint64_t InfoStorage[512];
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX InfoBuffer =
        (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)InfoStorage;
    PVOID HeapStorage = NULL;
    DWORD BufferBytes = (DWORD)sizeof(InfoStorage);
    BOOL QueryOk;
    WORD RawGroupCount;
    uint32_t GroupCount;
    uint32_t GroupIndex;
    uint32_t ActiveGroups = 0u;
    int64_t TotalWeight = 0;
    BOOLEAN UsedExInfo = FALSE;

    memset(GroupWeights, 0, PH_PILOT_MAX_PROCESSOR_GROUPS * sizeof(uint32_t));
    memset(GroupMasks, 0, PH_PILOT_MAX_PROCESSOR_GROUPS * sizeof(KAFFINITY));
    *OutTotalWeight = 0;
    *OutActiveGroupCount = 0u;

    RawGroupCount = GetActiveProcessorGroupCount();
    if (RawGroupCount <= 1u) {
        return (uint32_t)RawGroupCount;
    }

    GroupCount = (RawGroupCount > PH_PILOT_MAX_PROCESSOR_GROUPS)
                     ? PH_PILOT_MAX_PROCESSOR_GROUPS
                     : (uint32_t)RawGroupCount;

    QueryOk = GetLogicalProcessorInformationEx(RelationGroup,
                                               InfoBuffer,
                                               &BufferBytes);
    if (!QueryOk &&
        GetLastError() == ERROR_INSUFFICIENT_BUFFER &&
        BufferBytes > (DWORD)sizeof(InfoStorage)) {
        HeapStorage = malloc((size_t)BufferBytes);
        if (HeapStorage != NULL) {
            InfoBuffer = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)HeapStorage;
            QueryOk = GetLogicalProcessorInformationEx(RelationGroup,
                                                       InfoBuffer,
                                                       &BufferBytes);
        }
    }

    if (QueryOk) {
        const BYTE *Cursor = (const BYTE *)InfoBuffer;
        const BYTE *End = Cursor + BufferBytes;

        while (Cursor +
                   FIELD_OFFSET(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Group) <=
               End) {
            const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *Entry =
                (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)Cursor;
            if (Entry->Size == 0u || Cursor + Entry->Size > End) {
                break;
            }
            if (Entry->Relationship == RelationGroup) {
                uint32_t Reported = Entry->Group.ActiveGroupCount;
                if (Reported > GroupCount) {
                    Reported = GroupCount;
                }
                for (GroupIndex = 0u; GroupIndex < Reported; GroupIndex++) {
                    const PROCESSOR_GROUP_INFO *GroupInfo =
                        &Entry->Group.GroupInfo[GroupIndex];
                    GroupWeights[GroupIndex] =
                        (uint32_t)GroupInfo->ActiveProcessorCount;
                    GroupMasks[GroupIndex] = GroupInfo->ActiveProcessorMask;
                }
                UsedExInfo = (Reported > 0u) ? TRUE : FALSE;
                break;
            }
            Cursor += Entry->Size;
        }
    }

    if (HeapStorage != NULL) {
        free(HeapStorage);
    }

    if (!UsedExInfo) {
        //
        // Intentionally disable explicit multi-group pinning rather than
        // synthesizing masks from GetActiveProcessorCount(), which can omit
        // active processors on sparse group masks.
        //
        return 0u;
    }

    for (GroupIndex = 0u; GroupIndex < GroupCount; GroupIndex++) {
        if (GroupWeights[GroupIndex] > 0u && GroupMasks[GroupIndex] != 0) {
            TotalWeight += (int64_t)GroupWeights[GroupIndex];
            ActiveGroups++;
        } else {
            GroupWeights[GroupIndex] = 0u;
            GroupMasks[GroupIndex] = 0;
        }
    }

    *OutTotalWeight = TotalWeight;
    *OutActiveGroupCount = ActiveGroups;
    return GroupCount;
}

EXTERN_C_END
#endif

static
HRESULT
PhPilotStartPool(
    _Inout_ PPH_PILOT_BUILD_SHARED Shared,
    _Out_writes_(ThreadCount) PPH_PILOT_THREAD_TASK Tasks,
    _In_ uint32_t ThreadCount
    )
{
    uint32_t ThreadIndex;
    uint64_t KeysPerThread;
#ifdef PH_WINDOWS
    uint32_t GroupWeights[PH_PILOT_MAX_PROCESSOR_GROUPS];
    KAFFINITY GroupMasks[PH_PILOT_MAX_PROCESSOR_GROUPS];
    int64_t CurrentWeights[PH_PILOT_MAX_PROCESSOR_GROUPS];
    int64_t TotalWeight = 0;
    uint32_t GroupCount = 0u;
    uint32_t ActiveGroupCount = 0u;
    BOOLEAN UseMultiGroupAffinity = FALSE;
#endif

    memset(Tasks, 0, ThreadCount * sizeof(*Tasks));
    Tasks[0].Shared = Shared;

    if (ThreadCount == 1u) {
        Shared->ThreadCount = 1u;
        Tasks[0].KeyEnd = Shared->NumberOfKeys;
        return S_OK;
    }

#ifdef PH_WINDOWS
    InitializeSRWLock(&Shared->Lock);
    InitializeConditionVariable(&Shared->Work);
    InitializeConditionVariable(&Shared->Done);

    if (!PhPilotProcessHasCustomPlacementPolicy()) {
        GroupCount = PhPilotQueryProcessorGroups(GroupWeights,
                                                 GroupMasks,
                                                 &TotalWeight,
                                                 &ActiveGroupCount);
    }
    if (GroupCount > 1u && ActiveGroupCount > 1u && TotalWeight > 0) {
        PROCESSOR_NUMBER CallerProc;
        uint32_t GroupIndex;

        memset(CurrentWeights, 0, sizeof(CurrentWeights));
        memset(&CallerProc, 0, sizeof(CallerProc));
        GetCurrentProcessorNumberEx(&CallerProc);
        if ((uint32_t)CallerProc.Group < GroupCount &&
            GroupWeights[CallerProc.Group] > 0u) {
            for (GroupIndex = 0u; GroupIndex < GroupCount; GroupIndex++) {
                CurrentWeights[GroupIndex] +=
                    (int64_t)GroupWeights[GroupIndex];
            }
            CurrentWeights[CallerProc.Group] -= TotalWeight;
        }
        UseMultiGroupAffinity = TRUE;
    }

#else
    if (pthread_mutex_init(&Shared->Lock, NULL) != 0) {
        return E_OUTOFMEMORY;
    }
    if (pthread_cond_init(&Shared->Work, NULL) != 0) {
        pthread_mutex_destroy(&Shared->Lock);
        return E_OUTOFMEMORY;
    }
    if (pthread_cond_init(&Shared->Done, NULL) != 0) {
        pthread_cond_destroy(&Shared->Work);
        pthread_mutex_destroy(&Shared->Lock);
        return E_OUTOFMEMORY;
    }
#endif

    //
    // If thread creation fails, divide the input among the workers that
    // actually started.  No worker consumes its range until dispatch.
    //

    for (ThreadIndex = 1u; ThreadIndex < ThreadCount; ThreadIndex++) {
        PPH_PILOT_THREAD_TASK Task = &Tasks[ThreadIndex];
#ifdef PH_WINDOWS
        HANDLE Thread;
#else
        pthread_attr_t Attributes;
        int Status;
#endif

        Task->Shared = Shared;
        Task->ThreadIndex = ThreadIndex;
#ifdef PH_WINDOWS
        if (UseMultiGroupAffinity) {
            const uint32_t TargetGroup = PhPilotSelectProcessorGroupWeighted(
                GroupWeights,
                GroupCount,
                CurrentWeights,
                TotalWeight
            );

            Task->Affinity.Mask = GroupMasks[TargetGroup];
            Task->Affinity.Group = (WORD)TargetGroup;
        }
        Thread = CreateThread(NULL, 0, PhPilotThreadProc, Task, 0, NULL);
        if (!Thread) {
            break;
        }
        Shared->Threads[ThreadIndex - 1u] = Thread;
#else
        //
        // The host's default pthread attributes can request detached
        // threads. Only start workers we can join before returning.
        //

        if (pthread_attr_init(&Attributes) != 0) {
            break;
        }
        Status = pthread_attr_setdetachstate(&Attributes,
                                             PTHREAD_CREATE_JOINABLE);
        if (!Status) {
            Status = pthread_create(&Shared->Threads[ThreadIndex - 1u],
                                    &Attributes,
                                    PhPilotThreadProc,
                                    Task);
        }
        pthread_attr_destroy(&Attributes);
        if (Status) {
            break;
        }
#endif
    }

    Shared->ThreadCount = ThreadIndex;
    KeysPerThread = (Shared->NumberOfKeys + Shared->ThreadCount - 1u) /
                    Shared->ThreadCount;
    for (ThreadIndex = 0; ThreadIndex < Shared->ThreadCount; ThreadIndex++) {
        PPH_PILOT_THREAD_TASK Task = &Tasks[ThreadIndex];

        Task->KeyBegin = ThreadIndex * KeysPerThread;
        Task->KeyEnd = Task->KeyBegin + KeysPerThread;
        if (Task->KeyEnd > Shared->NumberOfKeys) {
            Task->KeyEnd = Shared->NumberOfKeys;
        }
    }
    return S_OK;
}

static
HRESULT
PhPilotStopPool(
    _Inout_ PPH_PILOT_THREAD_TASK Caller,
    _In_ uint32_t RequestedThreads
    )
{
    PPH_PILOT_BUILD_SHARED Shared = Caller->Shared;
    const uint32_t Spawned = Shared->ThreadCount - 1u;
    HRESULT Result = S_OK;
    uint32_t Index;

    PhPilotRunParallelPhase(Caller, NULL);
#ifdef PH_WINDOWS
    UNREFERENCED_PARAMETER(RequestedThreads);
    if (Spawned > 0u) {
        if (WaitForMultipleObjects(Spawned,
                                   Shared->Threads,
                                   TRUE,
                                   INFINITE) == WAIT_FAILED) {
            Result = E_FAIL;
        }
        for (Index = 0u; Index < Spawned; Index++) {
            CloseHandle(Shared->Threads[Index]);
        }
    }
#else
    for (Index = 0u; Index < Spawned; Index++) {
        if (pthread_join(Shared->Threads[Index], NULL) != 0) {
            Result = E_FAIL;
        }
    }
#endif
    if (FAILED(Result)) {
        //
        // A failed wait does not establish the worker's lifetime. Wait
        // for every worker to relinquish the stack and shared locks.
        //

        PH_PILOT_LOCK(Shared);
        while (Shared->Pending != 0u) {
            PH_PILOT_WAIT(Shared, Done);
        }
        PH_PILOT_UNLOCK(Shared);
    }
#ifndef PH_WINDOWS
    if (RequestedThreads > 1u) {
        pthread_cond_destroy(&Shared->Done);
        pthread_cond_destroy(&Shared->Work);
        pthread_mutex_destroy(&Shared->Lock);
    }
#endif
    PhPilotFreeAligned(Caller->SortedHx);
    return Result;
}

static
HRESULT
PhPilotBuildRemapFromBitmap(
    _In_reads_(TotalWords) const uint64_t *GlobalOccupiedWords,
    _In_ size_t TotalWords,
    _In_ uint64_t NumberOfKeys,
    _In_ uint64_t TotalSlots,
    _Out_writes_(TotalSlots - NumberOfKeys) uint32_t *Remap
    )
{
    const uint64_t RemapSlots = TotalSlots - NumberOfKeys;
    const size_t LastWord = TotalWords - 1u;
    const uint32_t TailBits = (uint32_t)(TotalSlots & 63ULL);
    const uint64_t LastWordValidMask =
        (TailBits == 0u) ? ~0ULL : ((1ULL << TailBits) - 1ULL);
    const size_t BoundaryWord = (size_t)(NumberOfKeys >> 6);
    const uint32_t BoundaryBit = (uint32_t)(NumberOfKeys & 63ULL);
    uint64_t TotalPop = 0ULL;
    size_t WordIndex;
    size_t HoleWordIdx;
    uint64_t HoleMask;
    size_t HiWord;

    if (RemapSlots > 0ULL) {
        memset(Remap, 0, (size_t)RemapSlots * sizeof(uint32_t));
    }

    //
    // Verify total popcount across [0, TotalSlots) equals NumberOfKeys and map
    // each occupied slot >= NumberOfKeys to an unoccupied hole < NumberOfKeys.
    //

    for (WordIndex = 0; WordIndex < TotalWords; WordIndex++) {
        uint64_t Word = GlobalOccupiedWords[WordIndex];
        if (WordIndex == LastWord) {
            Word &= LastWordValidMask;
        }
        TotalPop += PhPilotPopcnt64(Word);
    }

    if (TotalPop != NumberOfKeys) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    if (RemapSlots == 0ULL) {
        return S_OK;
    }

    //
    // Cursor over unoccupied holes in [0, NumberOfKeys).
    //

    HoleWordIdx = 0u;
    HoleMask = 0ULL;

    for (HiWord = BoundaryWord; HiWord < TotalWords; HiWord++) {
        uint64_t OccMask = GlobalOccupiedWords[HiWord];
        if (HiWord == BoundaryWord && BoundaryBit > 0u) {
            OccMask &= (~0ULL << BoundaryBit);
        }
        if (HiWord == LastWord) {
            OccMask &= LastWordValidMask;
        }

        while (OccMask != 0ULL) {
            const uint32_t HiBit = PhPilotCtz64(OccMask);
            uint64_t HiSlot;
            uint32_t HoleBit;
            uint32_t HoleSlot;

            OccMask &= (OccMask - 1ULL);
            HiSlot = ((uint64_t)HiWord << 6) + (uint64_t)HiBit;

            while (HoleMask == 0ULL) {
                uint64_t FreeBits;

                if (HoleWordIdx > BoundaryWord ||
                    (HoleWordIdx == BoundaryWord && BoundaryBit == 0u)) {
                    return PH_E_INVARIANT_CHECK_FAILED;
                }
                FreeBits = ~GlobalOccupiedWords[HoleWordIdx];
                if (HoleWordIdx == BoundaryWord) {
                    FreeBits &= ((1ULL << BoundaryBit) - 1ULL);
                }
                HoleWordIdx++;
                HoleMask = FreeBits;
            }

            HoleBit = PhPilotCtz64(HoleMask);
            HoleMask &= (HoleMask - 1ULL);
            HoleSlot = (uint32_t)(
                ((uint64_t)(HoleWordIdx - 1u) << 6) + (uint64_t)HoleBit
            );

            Remap[HiSlot - NumberOfKeys] = HoleSlot;
        }
    }

    return S_OK;
}

//
// Prefix the private histogram rows into disjoint scatter cursors.  Keep
// the 99.6% ceiling high enough to tolerate variance in the smaller shards.
//

static
BOOLEAN
PhPilotPrepareScatter(
    _Inout_ PPH_PILOT_BUILD_SHARED Shared
    )
{
    uint32_t PartIndex;
    uint32_t ThreadIndex;
    uint32_t RunningTotal = 0u;

    Shared->PartOffsets[0] = 0u;
    for (PartIndex = 0; PartIndex < Shared->NumParts; PartIndex++) {
        uint32_t PartCount = 0u;

        for (ThreadIndex = 0;
             ThreadIndex < Shared->ThreadCount;
             ThreadIndex++) {
            const size_t Offset =
                (size_t)ThreadIndex * Shared->RowStride + PartIndex;

            Shared->ThreadPartOffsets[Offset] = RunningTotal + PartCount;
            PartCount += Shared->ThreadPartCounts[Offset];
        }
        if ((uint64_t)PartCount * 1000ULL >
            (uint64_t)Shared->SlotsPerPart * 996ULL) {
            return FALSE;
        }
        RunningTotal += PartCount;
        Shared->PartOffsets[PartIndex + 1u] = RunningTotal;
    }
    return TRUE;
}

//
// A shard full of duplicate keys can overflow on every attempt, before
// the per-bucket duplicate check ever runs. Reuse the scatter buffer
// after a failed phase to distinguish repeated input from a hash collision.
//

template<typename KeyType>
static
HRESULT
PhPilotDiagnoseFailure(
    _Inout_ PPH_PILOT_BUILD_SHARED Shared
    )
{
    const KeyType *Keys = (const KeyType *)Shared->Keys;
    uint64_t *Values = Shared->AllPartHx;
    size_t Count = (size_t)Shared->NumberOfKeys;
    size_t Index;

    for (Index = 0; Index < Count; Index++) {
        Values[Index] = Keys[Index];
        if (Index && Values[Index] == Values[Index - 1u]) {
            return PH_E_DUPLICATE_KEYS_DETECTED;
        }
    }
    return PhPilotHasDuplicates(Values, Count) ?
           PH_E_DUPLICATE_KEYS_DETECTED : E_FAIL;
}

template<typename KeyType>
static
HRESULT
PhPilotMphfCreateInternal(
    _In_reads_(NumberOfKeys) const KeyType *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t MaximumConcurrency,
    _In_ uint64_t BaseSeed,
    _In_ PH_PILOT_PAGE_POLICY PagePolicy,
    _In_ BOOLEAN UseAes,
    _Outptr_ PPH_PILOT_MPHF_TABLE *TablePointer
    )
{
    HRESULT Result = S_OK;
    PPH_PILOT_MPHF_TABLE Table = NULL;
    uint64_t *AllPartHx = NULL;
    uint64_t *GlobalOccupiedWords = NULL;
    PH_PILOT_BUILD_SHARED Shared;
    PH_PILOT_THREAD_TASK Tasks[PH_PILOT_MAX_THREADS];
    uint32_t *Rows = NULL;
    uint32_t RowStride;
    uint32_t *PartOffsets = NULL;
    uint32_t NumParts = 0u;
    uint32_t BucketsPerPart = 0u;
    uint32_t SlotsPerPart = 0u;
    uint64_t TotalBuckets = 0ULL;
    uint64_t TotalSlots = 0ULL;
    uint64_t RemapSlots = 0ULL;
    size_t TotalOccupiedWords = 0u;
    uint32_t ThreadCount = 1u;
    uint64_t SeedCursor;
    uint32_t Attempt;
    bool Distinct = false;

    if (!ARGUMENT_PRESENT(TablePointer)) {
        return E_POINTER;
    }
    *TablePointer = NULL;

    if (!ARGUMENT_PRESENT(Keys) || NumberOfKeys == 0ULL ||
        NumberOfKeys > (uint64_t)UINT32_MAX) {
        return E_INVALIDARG;
    }

#if defined(PH_USE_CUDA) && defined(_PERFECT_HASH_INTERNAL_BUILD)
    if (!UseAes && IsCudaPilotMphfEnabled()) {
        Result = CuCreatePilotMphf(Keys,
                                    NumberOfKeys,
                                    sizeof(KeyType),
                                    BaseSeed,
                                    &Table);
        if (FAILED(Result)) {
            return Result;
        }
        Result = PhPilotAllocateTableData(Table, PagePolicy);
        if (FAILED(Result)) {
            PhPilotMphfDestroy(Table);
            return Result;
        }
        *TablePointer = Table;
        return S_OK;
    }
#endif

    PhPilotComputeDimensions(NumberOfKeys,
                             &NumParts,
                             &BucketsPerPart,
                             &SlotsPerPart);

#ifdef PH_R11_EXPORT
    if (sizeof(KeyType) != sizeof(uint32_t) || NumberOfKeys > R11_MAX_KEYS) {
        return E_INVALIDARG;
    }
    SlotsPerPart = R11_SLOTS;
#endif

    TotalBuckets = (uint64_t)NumParts * (uint64_t)BucketsPerPart;
    TotalSlots = (uint64_t)NumParts * (uint64_t)SlotsPerPart;
    if (TotalSlots < NumberOfKeys ||
        (TotalSlots - NumberOfKeys) > (uint64_t)UINT32_MAX ||
        NumberOfKeys > (uint64_t)(SIZE_MAX / sizeof(uint64_t)) ||
        TotalBuckets > (uint64_t)(SIZE_MAX / sizeof(uint8_t)) ||
        (TotalSlots - NumberOfKeys) > (uint64_t)(SIZE_MAX / sizeof(uint32_t))) {
        return E_OUTOFMEMORY;
    }
    RemapSlots = TotalSlots - NumberOfKeys;
    if (((TotalSlots + 63ULL) / 64ULL) > (uint64_t)(SIZE_MAX / sizeof(uint64_t))) {
        return E_OUTOFMEMORY;
    }
    TotalOccupiedWords = (size_t)((TotalSlots + 63ULL) / 64ULL);
    ThreadCount = PhPilotResolveConcurrency(MaximumConcurrency, NumParts);
    RowStride = (uint32_t)((NumParts + PH_PILOT_ROW_ENTRIES - 1u) &
                           ~(PH_PILOT_ROW_ENTRIES - 1u));
    if (NumParts > 1u &&
        ((uint64_t)ThreadCount * RowStride >
             (uint64_t)(SIZE_MAX / (2u * sizeof(uint32_t))) ||
         ((uint64_t)NumParts + 1ULL) >
             (uint64_t)(SIZE_MAX / sizeof(uint32_t)))) {
        return E_OUTOFMEMORY;
    }

    Table = (PPH_PILOT_MPHF_TABLE)calloc(1, sizeof(*Table));
    if (!Table) {
        return E_OUTOFMEMORY;
    }
    Table->Flags.UseAes = UseAes;
    Table->Flags.HardwareAes = UseAes && PhAesAvailable();
    Table->TotalBuckets = TotalBuckets;
    Table->RemapCount = (uint32_t)RemapSlots;
    Result = PhPilotAllocateTableData(Table, PagePolicy);
    if (FAILED(Result)) {
        goto Error;
    }
    AllPartHx = (uint64_t *)malloc((size_t)NumberOfKeys * sizeof(uint64_t));
    GlobalOccupiedWords =
        (uint64_t *)calloc(TotalOccupiedWords, sizeof(uint64_t));

    if (!AllPartHx || !GlobalOccupiedWords) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    memset(&Shared, 0, sizeof(Shared));
    Shared.Keys = Keys;
    Shared.Table = Table;
    Shared.NumberOfKeys = NumberOfKeys;
    Shared.NumParts = NumParts;
    Shared.BucketsPerPart = BucketsPerPart;
    Shared.SlotsPerPart = SlotsPerPart;
    Shared.AllPartHx = AllPartHx;
    Shared.Pilots = Table->Pilots;
    Shared.GlobalOccupiedWords = GlobalOccupiedWords;

    if (NumParts > 1u) {
        const size_t Entries = (size_t)ThreadCount * RowStride;

        Rows = (uint32_t *)PhPilotAllocateAligned(2u * Entries * sizeof(*Rows));
        PartOffsets =
            (uint32_t *)malloc(((size_t)NumParts + 1u) * sizeof(uint32_t));
        if (!Rows || !PartOffsets) {
            Result = E_OUTOFMEMORY;
            goto Error;
        }
        Shared.RowStride = RowStride;
        Shared.ThreadPartCounts = Rows;
        Shared.ThreadPartOffsets = Rows + Entries;
        Shared.PartOffsets = PartOffsets;
    }

    Result = PhPilotStartPool(&Shared, Tasks, ThreadCount);
    if (FAILED(Result)) {
        goto Error;
    }

    SeedCursor = (BaseSeed != 0ULL) ? BaseSeed : 0x70494C4F544D5048ULL;
    Result = S_FALSE;
    for (Attempt = 1u; Attempt <= PH_PILOT_MAX_GLOBAL_ATTEMPTS; Attempt++) {
        const uint64_t GlobalSeed =
            PhPilotMix64(SeedCursor + (uint64_t)Attempt * 0x9E3779B97F4A7C15ULL);

        Table->GlobalSeed = GlobalSeed;
        if (UseAes) {
            PhAesDeriveKeys(GlobalSeed, &Table->AesKeys);
        }
        Shared.NextPart = 0;
        Shared.AbortFlag = 0;
        Shared.FirstError = S_OK;
        Shared.ObservedGroupMaskLo = 0;
        Shared.ObservedGroupMaskHi = 0;

        if (NumParts == 1u) {
            uint64_t Index;

            if (!Tasks[0].SortedHx && FAILED(PhPilotInitializeScratch(Tasks))) {
                Result = E_OUTOFMEMORY;
                break;
            }
            for (Index = 0; Index < NumberOfKeys; Index++) {
                AllPartHx[Index] = PhPilotHashKey(Table, Keys[Index]);
            }
            PhPilotRecordWorkerProcessorGroup(&Shared);
            Result = PhPilotSolvePart<true>(Tasks,
                                            0u,
                                            AllPartHx,
                                            (uint32_t)NumberOfKeys,
                                            Table->Pilots,
                                            GlobalOccupiedWords);
        } else {
            //
            // The phase barrier publishes all worker writes before we
            // inspect their results or reset state for the next attempt.
            //

            PhPilotRunParallelPhase(Tasks,
                                    PhPilotPartitionWorker<KeyType, false>);
            if (!PhPilotPrepareScatter(&Shared)) {
                continue;
            }
            PhPilotRunParallelPhase(Tasks,
                                    PhPilotPartitionWorker<KeyType, true>);
            PhPilotRunParallelPhase(Tasks, PhPilotSolveShardsWorker);
            Result = (HRESULT)Shared.FirstError;
        }

        if (Result == S_OK) {
            Table->ObservedGroupMask =
                (uint64_t)(uint32_t)Shared.ObservedGroupMaskLo |
                ((uint64_t)(uint32_t)Shared.ObservedGroupMaskHi << 32);
            Table->Attempts = Attempt;
            break;
        }
        if constexpr (sizeof(KeyType) <= sizeof(uint64_t)) {
            if (UseAes && Result == PH_E_DUPLICATE_KEYS_DETECTED) {
                //
                // Workers have finished this attempt. Check input once
                // before retrying distinct keys with fresh round keys.
                //

                if (!Distinct) {
                    if (PhPilotDiagnoseFailure<KeyType>(&Shared) ==
                        PH_E_DUPLICATE_KEYS_DETECTED) {
                        break;
                    }
                    Distinct = true;
                }
                Result = S_FALSE;
            }
        }
        if (Result != S_FALSE) {
            break;
        }
    }

    if (FAILED(PhPilotStopPool(Tasks, ThreadCount))) {
        Result = E_FAIL;
        goto Error;
    }
    if (Result == S_FALSE) {
        if constexpr (sizeof(KeyType) == sizeof(PH_KEY128)) {
            // Let the full-width planner distinguish repeated pairs.
            Result = PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED;
        } else {
            Result = Distinct ? E_FAIL : PhPilotDiagnoseFailure<KeyType>(&Shared);
        }
    }
    if (Result != S_OK) {
        goto Error;
    }

    Result = PhPilotBuildRemapFromBitmap(GlobalOccupiedWords,
                                         TotalOccupiedWords,
                                         NumberOfKeys,
                                         TotalSlots,
                                         Table->Remap);
    if (FAILED(Result)) {
        goto Error;
    }

    Table->NumberOfKeys = NumberOfKeys;
    Table->KeySizeInBytes = sizeof(KeyType);
    Table->NumParts = NumParts;
    Table->BucketsPerPart = BucketsPerPart;
    Table->SlotsPerPart = SlotsPerPart;
    Table->TotalSlots = TotalSlots;

    free(PartOffsets);
    PhPilotFreeAligned(Rows);
    free(GlobalOccupiedWords);
    free(AllPartHx);

    *TablePointer = Table;
    return S_OK;

Error:
    free(PartOffsets);
    PhPilotFreeAligned(Rows);
    free(GlobalOccupiedWords);
    free(AllPartHx);
    PhPilotMphfDestroy(Table);
    return Result;
}

EXTERN_C_BEGIN

HRESULT
PhPilotMphfCreate32(
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t MaximumConcurrency,
    _In_ uint64_t BaseSeed,
    _Outptr_ PPH_PILOT_MPHF_TABLE *TablePointer
    )
{
    return PhPilotMphfCreateInternal(Keys,
                                     NumberOfKeys,
                                     MaximumConcurrency,
                                     BaseSeed,
                                     PhPilotPagesAuto,
                                     FALSE,
                                     TablePointer);
}

HRESULT
PhPilotMphfCreate64(
    _In_reads_(NumberOfKeys) const uint64_t *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t MaximumConcurrency,
    _In_ uint64_t BaseSeed,
    _Outptr_ PPH_PILOT_MPHF_TABLE *TablePointer
    )
{
    return PhPilotMphfCreateInternal(Keys,
                                     NumberOfKeys,
                                     MaximumConcurrency,
                                     BaseSeed,
                                     PhPilotPagesAuto,
                                     FALSE,
                                     TablePointer);
}

HRESULT
PhPilotMphfCreateEx(
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) const VOID *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t MaximumConcurrency,
    _In_ uint64_t BaseSeed,
    _In_ PH_PILOT_PAGE_POLICY PagePolicy,
    _In_ BOOLEAN UseAes,
    _Outptr_ PPH_PILOT_MPHF_TABLE *TablePointer
    )
{
    if (UseAes && KeySizeInBytes == sizeof(PH_KEY128)) {
        return PhPilotMphfCreateInternal((const PH_KEY128 *)Keys,
                                         NumberOfKeys,
                                         MaximumConcurrency,
                                         BaseSeed,
                                         PagePolicy,
                                         TRUE,
                                         TablePointer);
    }
    if (KeySizeInBytes == sizeof(uint32_t)) {
        return PhPilotMphfCreateInternal((const uint32_t *)Keys,
                                         NumberOfKeys,
                                         MaximumConcurrency,
                                         BaseSeed,
                                         PagePolicy,
                                         UseAes,
                                         TablePointer);
    }
    if (KeySizeInBytes == sizeof(uint64_t)) {
        return PhPilotMphfCreateInternal((const uint64_t *)Keys,
                                         NumberOfKeys,
                                         MaximumConcurrency,
                                         BaseSeed,
                                         PagePolicy,
                                         UseAes,
                                         TablePointer);
    }
    if (TablePointer) {
        *TablePointer = NULL;
    }
    return E_INVALIDARG;
}

VOID
PhPilotMphfDestroy(
    _In_opt_ _Post_invalid_ PPH_PILOT_MPHF_TABLE Table
    )
{
    if (!Table) {
        return;
    }
    if (Table->Flags.DataAllocation == PhPilotDataSeparate) {
        free(Table->Remap);
        free(Table->Pilots);
    } else if (Table->Flags.DataAllocation == PhPilotDataAligned) {
        PhPilotFreeAligned(Table->Pilots);
#ifdef PH_PILOT_VIRTUAL_ALLOC
    } else {
        VirtualFree(Table->Pilots, 0, MEM_RELEASE);
#endif
    }
    free(Table);
}

EXTERN_C_END

template<typename KeyType>
FORCEINLINE
uint32_t
PhPilotLookupCore(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ KeyType Key
    )
{
    const PH_PILOT_RING_ENTRY Entry = Table->NumParts == 1u ?
        PhPilotLocate<true>(Table, Key) : PhPilotLocate<false>(Table, Key);

    return PhPilotResolve(Table, &Entry);
}

template<bool SingleShard, typename KeyType>
static
VOID
PhPilotLocateKeys(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const KeyType *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) PPH_PILOT_RING_ENTRY Ring
    )
{
    size_t Index;

    for (Index = 0; Index < Count; Index++) {
        Ring[Index] = PhPilotLocate<SingleShard>(Table, Keys[Index]);
        PH_PILOT_PREFETCH_L1(&Table->Pilots[Ring[Index].GlobalBucket]);
    }
}

template<bool SingleShard, bool UseAes, typename KeyType>
static
VOID
PhPilotIndexBatch(
    _In_ bool Prefetch,
    _In_ const PH_PILOT_MPHF_TABLE *Source,
    _In_reads_(Count) const KeyType *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    //
    // Snapshot the lookup fields once.  Stores through Indexes could
    // otherwise force reloads of the 32-bit table fields for each key.
    //

    PH_PILOT_MPHF_TABLE Snapshot;
    const PH_PILOT_MPHF_TABLE *Table = &Snapshot;
    PH_PILOT_RING_ENTRY Ring[PH_PILOT_PREFETCH_DISTANCE];
    size_t MainLimit;
    size_t Index;

    memcpy(&Snapshot, Source, offsetof(PH_PILOT_MPHF_TABLE, AesKeys));
    Snapshot.Flags.UseAes = UseAes;
    if constexpr (UseAes) {
        Snapshot.AesKeys = Source->AesKeys;
    }

    if (!Prefetch || Count < PH_PILOT_PREFETCH_DISTANCE * 2u) {
        for (Index = 0; Index < Count; Index++) {
            const PH_PILOT_RING_ENTRY Entry =
                PhPilotLocate<SingleShard>(Table, Keys[Index]);

            Indexes[Index] = PhPilotResolve(Table, &Entry);
        }
        return;
    }

    PhPilotLocateKeys<SingleShard>(Table,
                                   Keys,
                                   PH_PILOT_PREFETCH_DISTANCE,
                                   Ring);
    MainLimit = Count - PH_PILOT_PREFETCH_DISTANCE;
    for (Index = 0; Index < MainLimit; Index++) {
        const size_t Slot = Index & PH_PILOT_PREFETCH_MASK;
        const PH_PILOT_RING_ENTRY Current = Ring[Slot];
        const PH_PILOT_RING_ENTRY Next = PhPilotLocate<SingleShard>(
            Table,
            Keys[Index + PH_PILOT_PREFETCH_DISTANCE]
        );

        PH_PILOT_PREFETCH_L1(&Table->Pilots[Next.GlobalBucket]);
        Ring[Slot] = Next;
        Indexes[Index] = PhPilotResolve(Table, &Current);
    }

    for (Index = MainLimit; Index < Count; Index++) {
        const size_t Slot = Index & PH_PILOT_PREFETCH_MASK;

        Indexes[Index] = PhPilotResolve(Table, &Ring[Slot]);
    }
}

template<typename KeyType>
FORCEINLINE
VOID
PhPilotIndexKeys(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const KeyType *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_ bool Prefetch
    )
{
    //
    // Specialize once per batch. The portable prefetch loop must not
    // check the hash or pilot coefficient mode on each iteration.
    //

    if (sizeof(KeyType) == sizeof(PH_KEY128) || Table->Flags.UseAes) {
        if (Table->NumParts == 1u) {
            PhPilotIndexBatch<true, true>(Prefetch, Table, Keys, Count, Indexes);
        } else {
            PhPilotIndexBatch<false, true>(Prefetch, Table, Keys, Count, Indexes);
        }
    } else if (Table->NumParts == 1u) {
        PhPilotIndexBatch<true, false>(Prefetch, Table, Keys, Count, Indexes);
    } else {
        PhPilotIndexBatch<false, false>(Prefetch, Table, Keys, Count, Indexes);
    }
}

EXTERN_C_BEGIN

//
// Match the online scalar result convention so the dispatcher can
// tail-call the portable lookup without saving Index across a call.
//

int32_t
PhPilotMphfLookup32(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint32_t Key,
    _Out_ uint32_t *Index
    )
{
    *Index = PhPilotLookupCore(Table, Key);
    return S_OK;
}

uint32_t
PhPilotMphfIndex32(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint32_t Key
    )
{
    return PhPilotLookupCore(Table, Key);
}

uint32_t
PhPilotMphfIndex64(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint64_t Key
    )
{
    return PhPilotLookupCore(Table, Key);
}

//
// Keep software AES out of the hardware probe's register allocation.
// Both paths use the solver's bucket, coefficient and remap arithmetic.
//

static
PH_PILOT_NOINLINE
int32_t
PhPilotLookup128Software(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ PH_KEY128 Key,
    _Out_ uint32_t *Index
    )
{
    *Index = PhPilotLookupCore(Table, Key);
    return S_OK;
}

int32_t
PhPilotMphfLookup128(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint64_t Low,
    _In_ uint64_t High,
    _Out_ uint32_t *Index
    )
{
    const PH_KEY128 Key = { Low, High };
    PH_PILOT_RING_ENTRY Entry;

    if (PH_PILOT_UNLIKELY(!Table->Flags.HardwareAes)) {
        return PhPilotLookup128Software(Table, Key, Index);
    }

    Entry = PhPilotLocate<false>(Table, Key);

    *Index = PhPilotResolve<true>(Table, &Entry);
    return S_OK;
}

VOID
PhPilotMphfIndex128Batch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const PH_KEY128 *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    PhPilotIndexKeys(Table, Keys, Count, Indexes, true);
}

VOID
PhPilotMphfIndex32BatchScalar(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    PhPilotIndexKeys(Table, Keys, Count, Indexes, false);
}

VOID
PhPilotMphfIndex64BatchScalar(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    PhPilotIndexKeys(Table, Keys, Count, Indexes, false);
}

VOID
PhPilotMphfIndex32BatchPrefetch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    PhPilotIndexKeys(Table, Keys, Count, Indexes, true);
}

VOID
PhPilotMphfIndex64BatchPrefetch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    PhPilotIndexKeys(Table, Keys, Count, Indexes, true);
}

VOID
PhPilotLocateBatch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ const VOID *Keys,
    _In_ SIZE_T Count,
    _Out_writes_(Count) PPH_PILOT_RING_ENTRY Ring
    )
{
    if (Table->KeySizeInBytes == sizeof(uint32_t)) {
        const uint32_t *Keys32 = (const uint32_t *)Keys;

        if (Table->NumParts == 1u) {
            PhPilotLocateKeys<true>(Table, Keys32, Count, Ring);
        } else {
            PhPilotLocateKeys<false>(Table, Keys32, Count, Ring);
        }
    } else {
        const uint64_t *Keys64 = (const uint64_t *)Keys;

        if (Table->NumParts == 1u) {
            PhPilotLocateKeys<true>(Table, Keys64, Count, Ring);
        } else {
            PhPilotLocateKeys<false>(Table, Keys64, Count, Ring);
        }
    }
}

VOID
PhPilotResolveBatch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const PH_PILOT_RING_ENTRY *Ring,
    _In_ SIZE_T Count,
    _Out_writes_(Count) uint32_t *Slots
    )
{
    SIZE_T Index;

    for (Index = 0; Index < Count; Index++) {
        Slots[Index] = PhPilotResolve(Table, &Ring[Index]);
    }
}

EXTERN_C_END

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
