/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    PilotMphf.c

Abstract:

    Implements a compact static Minimal Perfect Hash Function (MPHF) using
    PtrHash-inspired sharded skewed bucketing, 8-bit per-bucket pilots with
    bounded cuckoo displacement search, and a compact overflow-slot hole remap
    table (~2.55 bits/key for large single shards, 2.65-2.68 sharded).

    Also implements 2-stage software-prefetched ring-buffer streaming batch
    lookup for LLC/DRAM-resident tables.

--*/

#include "PilotMphf.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#ifdef PH_WINDOWS
#include <malloc.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PH_PILOT_LIKELY(Expr)   __builtin_expect(!!(Expr), 1)
#define PH_PILOT_UNLIKELY(Expr) __builtin_expect(!!(Expr), 0)
#define PH_PILOT_PREFETCH_L1(Addr) __builtin_prefetch((const void *)(Addr), 0, 3)
#elif defined(_MSC_VER)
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

//
// Bijective 64-bit SplitMix64 mixer.  Because every step is invertible modulo
// 2^64, PhPilotMix64(K1 ^ Seed) == PhPilotMix64(K2 ^ Seed) iff K1 == K2.
//

FORCEINLINE
uint64_t
PhPilotMix64(
    _In_ uint64_t Value
    )
{
    Value ^= Value >> 30;
    Value *= 0xBF58476D1CE4E5B9ULL;
    Value ^= Value >> 27;
    Value *= 0x94D049BB133111EBULL;
    Value ^= Value >> 31;
    return Value;
}

FORCEINLINE
uint64_t
PhPilotCoeff64(
    _In_ uint8_t Pilot
    )
{
    uint64_t X = ((uint64_t)Pilot + 1ULL) * 0x9E3779B97F4A7C15ULL;
    X = (X ^ (X >> 30)) * 0xBF58476D1CE4E5B9ULL;
    return X | 1ULL;
}

FORCEINLINE
uint32_t
PhPilotHashSlotWithCoeff(
    _In_ uint64_t Hx,
    _In_ uint64_t Coeff,
    _In_ uint32_t SlotsPerPart
    )
{
    uint64_t Lo;
    uint64_t Hi;
    uint64_t Fold;
    uint32_t Mix32;
#if defined(_MSC_VER) && defined(_M_X64)
    Lo = _umul128(Hx ^ Coeff, Coeff, &Hi);
#elif defined(_MSC_VER) && defined(_M_ARM64)
    Lo = (Hx ^ Coeff) * Coeff;
    Hi = __umulh(Hx ^ Coeff, Coeff);
#elif defined(__SIZEOF_INT128__)
    {
        unsigned __int128 Prod =
            (unsigned __int128)(Hx ^ Coeff) * (unsigned __int128)Coeff;
        Lo = (uint64_t)Prod;
        Hi = (uint64_t)(Prod >> 64);
    }
#else
    {
        uint64_t A = Hx ^ Coeff;
        uint64_t A0 = (uint32_t)A;
        uint64_t A1 = A >> 32;
        uint64_t B0 = (uint32_t)Coeff;
        uint64_t B1 = Coeff >> 32;
        uint64_t P00 = A0 * B0;
        uint64_t P01 = A0 * B1;
        uint64_t P10 = A1 * B0;
        uint64_t P11 = A1 * B1;
        uint64_t Mid = (P00 >> 32) + (uint32_t)P01 + (uint32_t)P10;
        Lo = (P00 & 0xFFFFFFFFULL) | (Mid << 32);
        Hi = P11 + (P01 >> 32) + (P10 >> 32) + (Mid >> 32);
    }
#endif
    Fold = Lo ^ Hi;
    Mix32 = (uint32_t)(Fold >> 32) ^ (uint32_t)Fold;
    return (uint32_t)(((uint64_t)Mix32 * (uint64_t)SlotsPerPart) >> 32);
}

FORCEINLINE
VOID
PhPilotExtractPartAndBucket(
    _In_ uint64_t Hx,
    _In_ uint32_t NumParts,
    _In_ uint32_t BucketsPerPart,
    _Out_ uint32_t *OutPart,
    _Out_ uint32_t *OutRelBucket
    )
{
    const uint32_t HTop = (uint32_t)(Hx >> 32);
    uint32_t Part;
    uint32_t Rem;
    uint32_t Sq;
    uint32_t Skew;

    if (NumParts == 1u) {
        Part = 0u;
        Rem = HTop;
    } else {
        const uint64_t PartProd = (uint64_t)HTop * (uint64_t)NumParts;
        Part = (uint32_t)(PartProd >> 32);
        Rem = (uint32_t)PartProd;
    }

    //
    // PtrHash-style branch-free skewed bucket mapping: y = 0.75 * x^2 + 0.25 * x
    // concentrates ~60% of keys into early dense buckets (placed when the shard
    // is mostly empty) while leaving late buckets sparse (mostly size 1-2).
    //

    Sq = (uint32_t)(((uint64_t)Rem * (uint64_t)Rem) >> 32);
    Skew = Sq - (Sq >> 2) + (Rem >> 2);
    *OutPart = Part;
    *OutRelBucket =
        (uint32_t)(((uint64_t)Skew * (uint64_t)BucketsPerPart) >> 32);
}

FORCEINLINE
uint32_t
PhPilotLookupCore(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint64_t Key64
    )
{
    uint32_t Part;
    uint32_t RelBucket;
    uint64_t GlobalBucket;
    uint8_t Pilot;
    uint32_t RelSlot;
    uint64_t GlobalSlot;
    const uint64_t Hx = PhPilotMix64(Key64 ^ Table->GlobalSeed);

    PhPilotExtractPartAndBucket(Hx,
                                Table->NumParts,
                                Table->BucketsPerPart,
                                &Part,
                                &RelBucket);

    GlobalBucket =
        (uint64_t)Part * (uint64_t)Table->BucketsPerPart + (uint64_t)RelBucket;
    Pilot = Table->Pilots[GlobalBucket];
    RelSlot = PhPilotHashSlotWithCoeff(Hx,
                                       PhPilotCoeff64(Pilot),
                                       Table->SlotsPerPart);
    GlobalSlot =
        (uint64_t)Part * (uint64_t)Table->SlotsPerPart + (uint64_t)RelSlot;

    if (PH_PILOT_LIKELY(GlobalSlot < Table->NumberOfKeys)) {
        return (uint32_t)GlobalSlot;
    }
    return Table->Remap[GlobalSlot - Table->NumberOfKeys];
}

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
    uint32_t *SlotOwner;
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
    uint32_t KeySizeInBytes;
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;
    uint32_t ThreadCount;
    uint32_t RowStride;
    uint64_t GlobalSeed;
    uint32_t *ThreadPartCounts;
    uint32_t *ThreadPartOffsets;
    uint32_t *PartOffsets;
    uint64_t *AllPartHx;
    uint8_t *Pilots;
    uint64_t *GlobalOccupiedWords;
    volatile LONG NextPart;
    volatile LONG AbortFlag;
    volatile LONG FirstError;
    volatile LONG ObservedGroupMaskLo;
    volatile LONG ObservedGroupMaskHi;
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
    const size_t Bytes = Slots * sizeof(uint64_t) +
                         (Slots + 4u * Buckets + 3u) * sizeof(uint32_t) +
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

    Task->SortedHx = (uint64_t *)Buffer;
    Task->SlotOwner = (uint32_t *)(Task->SortedHx + Slots);
    Task->BucketOffsets = Task->SlotOwner + Slots;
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

//
// Solve a single shard.  The histogram has already rejected overflowing
// shards.  S_FALSE asks the caller to retry with a new global seed.
//

static
HRESULT
PhPilotSolvePart(
    _Inout_ PPH_PILOT_THREAD_TASK Task,
    _In_ uint32_t PartIndex,
    _In_reads_(PartKeyCount) const uint64_t *PartHx,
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
    const uint64_t GlobalSeed = Shared->GlobalSeed;
    const size_t OccWordCount = (size_t)((SlotsPerPart + 63u) / 64u);
    uint32_t *BucketOffsets = Task->BucketOffsets;
    uint32_t *BucketCursor = Task->BucketCursor;
    uint64_t *SortedHx = Task->SortedHx;
    uint32_t *SortedBuckets = Task->SortedBuckets;
    uint32_t *SlotOwner = Task->SlotOwner;
    uint8_t *BucketPlaced = Task->BucketPlaced;
    uint32_t *EvictQueue = Task->EvictQueue;
    uint32_t SizeHist[PH_PILOT_MAX_BUCKET_KEYS + 2];
    uint32_t SizeOffsets[PH_PILOT_MAX_BUCKET_KEYS + 2];
    uint32_t TabuRing[8] = {
        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
    };
    uint32_t Index;
    uint32_t BucketIndex;
    uint32_t Outer;
    uint32_t Inner;
    uint32_t TargetSize;
    uint32_t MaxBucketSize;
    uint32_t NonEmptyBuckets;
    uint32_t Running;
    uint32_t QueueCap;
    uint32_t MaxEvictions;
    uint32_t Evictions;
    uint64_t RngState;
    uint32_t TabuPos;
    uint32_t OrderIdx;
    uint64_t Coeffs[256];

    memset(PartPilots, 0, BucketsPerPart * sizeof(uint8_t));
    memset(PartOccupiedWords, 0, OccWordCount * sizeof(uint64_t));

    if (PartKeyCount == 0u) {
        return S_OK;
    }

    memset(BucketOffsets, 0, (BucketsPerPart + 1u) * sizeof(uint32_t));
    memset(BucketPlaced, 0, BucketsPerPart * sizeof(uint8_t));

    //
    // Pass 1: Histogram bucket sizes within this shard.
    //

    for (Index = 0; Index < PartKeyCount; Index++) {
        uint32_t PartIgnored;
        uint32_t RelBucket;
        PhPilotExtractPartAndBucket(PartHx[Index],
                                    NumParts,
                                    BucketsPerPart,
                                    &PartIgnored,
                                    &RelBucket);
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
        uint32_t PartIgnored;
        uint32_t RelBucket;
        const uint64_t Hx = PartHx[Index];
        PhPilotExtractPartAndBucket(Hx,
                                    NumParts,
                                    BucketsPerPart,
                                    &PartIgnored,
                                    &RelBucket);
        SortedHx[BucketCursor[RelBucket]++] = Hx;
    }

    //
    // PhPilotMix64 is bijective.  Check for exact duplicates even when
    // a bucket is too large to place, then order buckets by size.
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

    //
    // All candidate pilots use the same 256 coefficients.  Cache them
    // for the search instead of multiplying on every probe.
    //

    for (Index = 0; Index < 256u; Index++) {
        Coeffs[Index] = PhPilotCoeff64((uint8_t)Index);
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
            uint8_t StartPilot;
            BOOLEAN Placed;
            uint32_t BestCost;
            uint8_t BestPilot;
            uint32_t BestSlots[PH_PILOT_MAX_BUCKET_KEYS];
            BOOLEAN FoundValidPilot;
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

            RngState = RngState * 6364136223846793005ULL + 1442695040888963407ULL;
            StartPilot = (uint8_t)(RngState >> 56);
            Placed = FALSE;

            if (Sz == 1u) {
                //
                // Fast path for size-1 buckets (~40% of buckets, >80% of tail).
                //
                const uint64_t Hx0 = BHx[0];
                for (Step = 0; Step < 256u; Step++) {
                    const uint8_t Pilot = (uint8_t)(StartPilot + Step);
                    const uint32_t Slot = PhPilotHashSlotWithCoeff(
                        Hx0,
                        Coeffs[Pilot],
                        SlotsPerPart
                    );
                    const uint64_t Mask = 1ULL << (Slot & 63u);
                    if ((PartOccupiedWords[Slot >> 6] & Mask) == 0ULL) {
                        PartOccupiedWords[Slot >> 6] |= Mask;
                        SlotOwner[Slot] = Bucket;
                        PartPilots[Bucket] = Pilot;
                        BucketPlaced[Bucket] = 1u;
                        TabuRing[TabuPos++ & 7u] = Bucket;
                        Placed = TRUE;
                        break;
                    }
                }
            } else {
                uint32_t CandSlots[PH_PILOT_MAX_BUCKET_KEYS];
                uint32_t PrevOffset;

                for (Step = 0; Step < 256u; Step++) {
                    const uint8_t Pilot = (uint8_t)(StartPilot + Step);
                    const uint64_t Coeff = Coeffs[Pilot];
                    BOOLEAN Ok = TRUE;

                    for (KeyOffset = 0; KeyOffset < Sz; KeyOffset++) {
                        const uint32_t Slot = PhPilotHashSlotWithCoeff(
                            BHx[KeyOffset],
                            Coeff,
                            SlotsPerPart
                        );
                        if ((PartOccupiedWords[Slot >> 6] &
                             (1ULL << (Slot & 63u))) != 0ULL) {
                            Ok = FALSE;
                            break;
                        }
                        for (PrevOffset = 0; PrevOffset < KeyOffset; PrevOffset++) {
                            if (PH_PILOT_UNLIKELY(CandSlots[PrevOffset] == Slot)) {
                                Ok = FALSE;
                                break;
                            }
                        }
                        if (!Ok) {
                            break;
                        }
                        CandSlots[KeyOffset] = Slot;
                    }

                    if (Ok) {
                        for (KeyOffset = 0; KeyOffset < Sz; KeyOffset++) {
                            const uint32_t Slot = CandSlots[KeyOffset];
                            PartOccupiedWords[Slot >> 6] |= (1ULL << (Slot & 63u));
                            SlotOwner[Slot] = Bucket;
                        }
                        PartPilots[Bucket] = Pilot;
                        BucketPlaced[Bucket] = 1u;
                        TabuRing[TabuPos++ & 7u] = Bucket;
                        Placed = TRUE;
                        break;
                    }
                }
            }

            if (Placed) {
                continue;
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

            BestCost = 0xFFFFFFFFu;
            BestPilot = 0u;
            FoundValidPilot = FALSE;

            RngState = RngState * 6364136223846793005ULL + 1442695040888963407ULL;
            EvictStartPilot = (uint8_t)(RngState >> 56);

            for (Step = 0; Step < 256u; Step++) {
                const uint8_t Pilot = (uint8_t)(EvictStartPilot + Step);
                const uint64_t Coeff = Coeffs[Pilot];
                uint32_t CandSlots[PH_PILOT_MAX_BUCKET_KEYS];
                uint32_t SeenOwners[PH_PILOT_MAX_BUCKET_KEYS];
                uint32_t SeenOwnerCount = 0u;
                uint32_t Cost = 0u;
                BOOLEAN SelfCollision = FALSE;
                uint32_t PrevOffset;

                for (KeyOffset = 0; KeyOffset < Sz; KeyOffset++) {
                    uint32_t Owner;
                    const uint32_t Slot = PhPilotHashSlotWithCoeff(
                        BHx[KeyOffset],
                        Coeff,
                        SlotsPerPart
                    );
                    for (PrevOffset = 0; PrevOffset < KeyOffset; PrevOffset++) {
                        if (CandSlots[PrevOffset] == Slot) {
                            SelfCollision = TRUE;
                            break;
                        }
                    }
                    if (SelfCollision) {
                        break;
                    }
                    CandSlots[KeyOffset] = Slot;

                    Owner = SlotOwner[Slot];
                    if (Owner != 0xFFFFFFFFu) {
                        BOOLEAN DupOwner = FALSE;
                        uint32_t OwnerOffset;

                        for (OwnerOffset = 0;
                             OwnerOffset < SeenOwnerCount;
                             OwnerOffset++) {
                            if (SeenOwners[OwnerOffset] == Owner) {
                                DupOwner = TRUE;
                                break;
                            }
                        }
                        if (!DupOwner) {
                            const uint32_t OwnerSz =
                                BucketOffsets[Owner + 1u] - BucketOffsets[Owner];
                            uint32_t TabuOffset;

                            SeenOwners[SeenOwnerCount++] = Owner;
                            Cost += OwnerSz * OwnerSz;
                            for (TabuOffset = 0; TabuOffset < 8u; TabuOffset++) {
                                if (TabuRing[TabuOffset] == Owner) {
                                    Cost += 256u;
                                    break;
                                }
                            }
                            if (Cost >= BestCost) {
                                break;
                            }
                        }
                    }
                }

                if (!SelfCollision && Cost < BestCost) {
                    BestCost = Cost;
                    BestPilot = Pilot;
                    memcpy(BestSlots, CandSlots, Sz * sizeof(uint32_t));
                    FoundValidPilot = TRUE;
                    if (BestCost == 1u) {
                        break;
                    }
                }
            }

            if (!FoundValidPilot) {
                return S_FALSE;
            }

            //
            // Evict each distinct victim bucket occupying BestSlots[0..Sz-1].
            //

            for (KeyOffset = 0; KeyOffset < Sz; KeyOffset++) {
                const uint32_t Victim = SlotOwner[BestSlots[KeyOffset]];
                uint64_t VictimCoeff;
                uint32_t VStart;
                uint32_t VEnd;
                uint32_t VictimKeyIndex;

                if (Victim == 0xFFFFFFFFu) {
                    continue;
                }

                VictimCoeff = Coeffs[PartPilots[Victim]];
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
                    SlotOwner[VSlot] = 0xFFFFFFFFu;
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
                const uint32_t Slot = BestSlots[KeyOffset];
                PartOccupiedWords[Slot >> 6] |= (1ULL << (Slot & 63u));
                SlotOwner[Slot] = Bucket;
            }
            PartPilots[Bucket] = BestPilot;
            BucketPlaced[Bucket] = 1u;
            TabuRing[TabuPos++ & 7u] = Bucket;
        }
    }

    return S_OK;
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

static
VOID
PhPilotHistogramWorker(
    _Inout_ PPH_PILOT_THREAD_TASK Task
    )
{
    PPH_PILOT_BUILD_SHARED Shared = Task->Shared;
    const uint32_t NumParts = Shared->NumParts;
    const uint32_t BucketsPerPart = Shared->BucketsPerPart;
    const uint64_t GlobalSeed = Shared->GlobalSeed;
    const size_t Row = (size_t)Task->ThreadIndex * Shared->RowStride;
    uint32_t *Counts = &Shared->ThreadPartCounts[Row];
    uint64_t Index;

    memset(Counts, 0, (size_t)NumParts * sizeof(uint32_t));
    PhPilotRecordWorkerProcessorGroup(Shared);

    if (Shared->KeySizeInBytes == sizeof(uint32_t)) {
        const uint32_t *Keys32 = (const uint32_t *)Shared->Keys;
        for (Index = Task->KeyBegin; Index < Task->KeyEnd; Index++) {
            uint32_t Part;
            uint32_t RelBucket;
            const uint64_t Hx = PhPilotMix64((uint64_t)Keys32[Index] ^ GlobalSeed);
            PhPilotExtractPartAndBucket(Hx,
                                        NumParts,
                                        BucketsPerPart,
                                        &Part,
                                        &RelBucket);
            Counts[Part]++;
        }
    } else {
        const uint64_t *Keys64 = (const uint64_t *)Shared->Keys;
        for (Index = Task->KeyBegin; Index < Task->KeyEnd; Index++) {
            uint32_t Part;
            uint32_t RelBucket;
            const uint64_t Hx = PhPilotMix64(Keys64[Index] ^ GlobalSeed);
            PhPilotExtractPartAndBucket(Hx,
                                        NumParts,
                                        BucketsPerPart,
                                        &Part,
                                        &RelBucket);
            Counts[Part]++;
        }
    }
}

static
VOID
PhPilotScatterWorker(
    _Inout_ PPH_PILOT_THREAD_TASK Task
    )
{
    PPH_PILOT_BUILD_SHARED Shared = Task->Shared;
    const uint32_t NumParts = Shared->NumParts;
    const uint32_t BucketsPerPart = Shared->BucketsPerPart;
    const uint64_t GlobalSeed = Shared->GlobalSeed;
    const size_t Row = (size_t)Task->ThreadIndex * Shared->RowStride;
    uint32_t *Cursors = &Shared->ThreadPartOffsets[Row];
    uint64_t *AllPartHx = Shared->AllPartHx;
    uint64_t Index;

    PhPilotRecordWorkerProcessorGroup(Shared);

    if (Shared->KeySizeInBytes == sizeof(uint32_t)) {
        const uint32_t *Keys32 = (const uint32_t *)Shared->Keys;
        for (Index = Task->KeyBegin; Index < Task->KeyEnd; Index++) {
            uint32_t Part;
            uint32_t RelBucket;
            const uint64_t Hx = PhPilotMix64((uint64_t)Keys32[Index] ^ GlobalSeed);
            PhPilotExtractPartAndBucket(Hx,
                                        NumParts,
                                        BucketsPerPart,
                                        &Part,
                                        &RelBucket);
            AllPartHx[Cursors[Part]++] = Hx;
        }
    } else {
        const uint64_t *Keys64 = (const uint64_t *)Shared->Keys;
        for (Index = Task->KeyBegin; Index < Task->KeyEnd; Index++) {
            uint32_t Part;
            uint32_t RelBucket;
            const uint64_t Hx = PhPilotMix64(Keys64[Index] ^ GlobalSeed);
            PhPilotExtractPartAndBucket(Hx,
                                        NumParts,
                                        BucketsPerPart,
                                        &Part,
                                        &RelBucket);
            AllPartHx[Cursors[Part]++] = Hx;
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

        Hr = PhPilotSolvePart(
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
#define PH_PILOT_WAIT(S, Cv) \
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
        PH_PILOT_UNLOCK(Shared);

        if (!Phase) {
            break;
        }
        Phase(Task);

        PH_PILOT_LOCK(Shared);
        if (--Shared->Pending == 0u) {
            PH_PILOT_WAKE_CALLER(Shared);
        }
    }

    PhPilotFreeAligned(Task->SortedHx);
    return 0;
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
        if (pthread_create(&Shared->Threads[ThreadIndex - 1u],
                           NULL,
                           PhPilotThreadProc,
                           Task) != 0) {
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
VOID
PhPilotStopPool(
    _Inout_ PPH_PILOT_THREAD_TASK Caller,
    _In_ uint32_t RequestedThreads
    )
{
    PPH_PILOT_BUILD_SHARED Shared = Caller->Shared;
    const uint32_t Spawned = Shared->ThreadCount - 1u;
    uint32_t Index;

    PhPilotRunParallelPhase(Caller, NULL);
#ifdef PH_WINDOWS
    UNREFERENCED_PARAMETER(RequestedThreads);
    if (Spawned > 0u) {
        WaitForMultipleObjects(Spawned, Shared->Threads, TRUE, INFINITE);
        for (Index = 0u; Index < Spawned; Index++) {
            CloseHandle(Shared->Threads[Index]);
        }
    }
#else
    for (Index = 0u; Index < Spawned; Index++) {
        pthread_join(Shared->Threads[Index], NULL);
    }
    if (RequestedThreads > 1u) {
        pthread_cond_destroy(&Shared->Done);
        pthread_cond_destroy(&Shared->Work);
        pthread_mutex_destroy(&Shared->Lock);
    }
#endif
    PhPilotFreeAligned(Caller->SortedHx);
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
// the per-bucket duplicate check ever runs.  On exhaustion only, reuse
// the scatter buffer to distinguish bad input from a failed search.
//

static
HRESULT
PhPilotDiagnoseFailure(
    _Inout_ PPH_PILOT_BUILD_SHARED Shared
    )
{
    uint64_t *Values = Shared->AllPartHx;
    size_t Count = (size_t)Shared->NumberOfKeys;
    size_t Index;

    for (Index = 0; Index < Count; Index++) {
        Values[Index] = (Shared->KeySizeInBytes == sizeof(uint32_t)) ?
                        ((const uint32_t *)Shared->Keys)[Index] :
                        ((const uint64_t *)Shared->Keys)[Index];
        if (Index && Values[Index] == Values[Index - 1u]) {
            return PH_E_DUPLICATE_KEYS_DETECTED;
        }
    }
    return PhPilotHasDuplicates(Values, Count) ?
           PH_E_DUPLICATE_KEYS_DETECTED : E_FAIL;
}

static
HRESULT
PhPilotMphfCreateInternal(
    _In_ const void *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t MaximumConcurrency,
    _In_ uint64_t BaseSeed,
    _Outptr_ PPH_PILOT_MPHF_TABLE *TablePointer
    )
{
    HRESULT Result = S_OK;
    PPH_PILOT_MPHF_TABLE Table = NULL;
    uint8_t *Pilots = NULL;
    uint32_t *Remap = NULL;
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

    if (!ARGUMENT_PRESENT(TablePointer)) {
        return E_POINTER;
    }
    *TablePointer = NULL;

    if (!ARGUMENT_PRESENT(Keys) || NumberOfKeys == 0ULL ||
        NumberOfKeys > (uint64_t)UINT32_MAX ||
        (KeySizeInBytes != sizeof(uint32_t) &&
         KeySizeInBytes != sizeof(uint64_t))) {
        return E_INVALIDARG;
    }

#if defined(PH_USE_CUDA) && defined(_PERFECT_HASH_INTERNAL_BUILD)
    if (IsCudaPilotMphfEnabled()) {
        return CuCreatePilotMphf(Keys,
                                 NumberOfKeys,
                                 KeySizeInBytes,
                                 BaseSeed,
                                 TablePointer);
    }
#endif

    PhPilotComputeDimensions(NumberOfKeys,
                             &NumParts,
                             &BucketsPerPart,
                             &SlotsPerPart);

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
    Pilots = (uint8_t *)calloc((size_t)TotalBuckets, sizeof(uint8_t));
    Remap = (uint32_t *)calloc(RemapSlots > 0ULL ? (size_t)RemapSlots : 1u,
                               sizeof(uint32_t));
    AllPartHx = (uint64_t *)malloc((size_t)NumberOfKeys * sizeof(uint64_t));
    GlobalOccupiedWords =
        (uint64_t *)calloc(TotalOccupiedWords, sizeof(uint64_t));

    if (!Table || !Pilots || !Remap || !AllPartHx || !GlobalOccupiedWords) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    memset(&Shared, 0, sizeof(Shared));
    Shared.Keys = Keys;
    Shared.NumberOfKeys = NumberOfKeys;
    Shared.KeySizeInBytes = KeySizeInBytes;
    Shared.NumParts = NumParts;
    Shared.BucketsPerPart = BucketsPerPart;
    Shared.SlotsPerPart = SlotsPerPart;
    Shared.AllPartHx = AllPartHx;
    Shared.Pilots = Pilots;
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

        Shared.GlobalSeed = GlobalSeed;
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
            if (KeySizeInBytes == sizeof(uint32_t)) {
                const uint32_t *Keys32 = (const uint32_t *)Keys;
                for (Index = 0; Index < NumberOfKeys; Index++) {
                    AllPartHx[Index] =
                        PhPilotMix64((uint64_t)Keys32[Index] ^ GlobalSeed);
                }
            } else {
                const uint64_t *Keys64 = (const uint64_t *)Keys;
                for (Index = 0; Index < NumberOfKeys; Index++) {
                    AllPartHx[Index] = PhPilotMix64(Keys64[Index] ^ GlobalSeed);
                }
            }
            PhPilotRecordWorkerProcessorGroup(&Shared);
            Result = PhPilotSolvePart(Tasks,
                                      0u,
                                      AllPartHx,
                                      (uint32_t)NumberOfKeys,
                                      Pilots,
                                      GlobalOccupiedWords);
        } else {
            //
            // The phase barrier publishes all worker writes before we
            // inspect their results or reset state for the next attempt.
            //

            PhPilotRunParallelPhase(Tasks, PhPilotHistogramWorker);
            if (!PhPilotPrepareScatter(&Shared)) {
                continue;
            }
            PhPilotRunParallelPhase(Tasks, PhPilotScatterWorker);
            PhPilotRunParallelPhase(Tasks, PhPilotSolveShardsWorker);
            Result = (HRESULT)Shared.FirstError;
        }

        if (Result == S_OK) {
            Table->ObservedGroupMask =
                (uint64_t)(uint32_t)Shared.ObservedGroupMaskLo |
                ((uint64_t)(uint32_t)Shared.ObservedGroupMaskHi << 32);
            Table->GlobalSeed = GlobalSeed;
            Table->Attempts = Attempt;
            break;
        }
        if (Result != S_FALSE) {
            break;
        }
    }

    PhPilotStopPool(Tasks, ThreadCount);
    if (Result == S_FALSE) {
        Result = PhPilotDiagnoseFailure(&Shared);
    }
    if (Result != S_OK) {
        goto Error;
    }

    Result = PhPilotBuildRemapFromBitmap(GlobalOccupiedWords,
                                         TotalOccupiedWords,
                                         NumberOfKeys,
                                         TotalSlots,
                                         Remap);
    if (FAILED(Result)) {
        goto Error;
    }

    Table->NumberOfKeys = NumberOfKeys;
    Table->KeySizeInBytes = KeySizeInBytes;
    Table->NumParts = NumParts;
    Table->BucketsPerPart = BucketsPerPart;
    Table->SlotsPerPart = SlotsPerPart;
    Table->TotalBuckets = TotalBuckets;
    Table->TotalSlots = TotalSlots;
    Table->RemapCount = (uint32_t)RemapSlots;
    Table->Pilots = Pilots;
    Table->Remap = Remap;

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
    free(Remap);
    free(Pilots);
    free(Table);
    return Result;
}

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
                                     sizeof(uint32_t),
                                     MaximumConcurrency,
                                     BaseSeed,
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
                                     sizeof(uint64_t),
                                     MaximumConcurrency,
                                     BaseSeed,
                                     TablePointer);
}

VOID
PhPilotMphfDestroy(
    _In_opt_ _Post_invalid_ PPH_PILOT_MPHF_TABLE Table
    )
{
    if (!Table) {
        return;
    }
    free(Table->Remap);
    free(Table->Pilots);
    free(Table);
}

uint32_t
PhPilotMphfIndex32(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint32_t Key
    )
{
    return PhPilotLookupCore(Table, (uint64_t)Key);
}

uint32_t
PhPilotMphfIndex64(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint64_t Key
    )
{
    return PhPilotLookupCore(Table, Key);
}

VOID
PhPilotMphfIndex32BatchScalar(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    size_t Index;

    for (Index = 0; Index < Count; Index++) {
        Indexes[Index] = PhPilotLookupCore(Table, (uint64_t)Keys[Index]);
    }
}

VOID
PhPilotMphfIndex64BatchScalar(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    size_t Index;

    for (Index = 0; Index < Count; Index++) {
        Indexes[Index] = PhPilotLookupCore(Table, Keys[Index]);
    }
}

//
// Prepare and retire one block of the checked pipeline. Keep the exact
// construction arithmetic here, including the full 64-bit overflow slot.
//

VOID
PhPilotLocateBatch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ const VOID *Keys,
    _In_ SIZE_T Count,
    _Out_writes_(Count) PPH_PILOT_RING_ENTRY Ring
    )
{
    SIZE_T Index;

    for (Index = 0; Index < Count; Index++) {
        uint64_t Key;
        uint64_t Hx;
        uint32_t Part;
        uint32_t Bucket;
        uint64_t GlobalBucket;

        Key = Table->KeySizeInBytes == sizeof(uint32_t) ?
              ((const uint32_t *)Keys)[Index] :
              ((const uint64_t *)Keys)[Index];
        Hx = PhPilotMix64(Key ^ Table->GlobalSeed);
        PhPilotExtractPartAndBucket(Hx,
                                    Table->NumParts,
                                    Table->BucketsPerPart,
                                    &Part,
                                    &Bucket);
        GlobalBucket = (uint64_t)Part * Table->BucketsPerPart + Bucket;
        PH_PILOT_PREFETCH_L1(&Table->Pilots[GlobalBucket]);
        Ring[Index].Hx = Hx;
        Ring[Index].GlobalBucket = GlobalBucket;
        Ring[Index].Part = Part;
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
        uint8_t Pilot;
        uint32_t Relative;
        uint64_t Slot;

        Pilot = Table->Pilots[Ring[Index].GlobalBucket];
        Relative = PhPilotHashSlotWithCoeff(Ring[Index].Hx,
                                            PhPilotCoeff64(Pilot),
                                            Table->SlotsPerPart);
        Slot = (uint64_t)Ring[Index].Part * Table->SlotsPerPart + Relative;
        Slots[Index] = PH_PILOT_LIKELY(Slot < Table->NumberOfKeys) ?
                       (uint32_t)Slot :
                       Table->Remap[Slot - Table->NumberOfKeys];
    }
}

VOID
PhPilotMphfIndex32BatchPrefetch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    PH_PILOT_RING_ENTRY Ring[PH_PILOT_PREFETCH_DISTANCE];
    uint64_t GlobalSeed;
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;
    uint64_t NumberOfKeys;
    const uint8_t *Pilots;
    const uint32_t *Remap;
    size_t MainLimit;
    size_t Index;

    if (Count < PH_PILOT_PREFETCH_DISTANCE * 2u) {
        PhPilotMphfIndex32BatchScalar(Table, Keys, Count, Indexes);
        return;
    }

    GlobalSeed = Table->GlobalSeed;
    NumParts = Table->NumParts;
    BucketsPerPart = Table->BucketsPerPart;
    SlotsPerPart = Table->SlotsPerPart;
    NumberOfKeys = Table->NumberOfKeys;
    Pilots = Table->Pilots;
    Remap = Table->Remap;

    for (Index = 0; Index < PH_PILOT_PREFETCH_DISTANCE; Index++) {
        uint32_t Part;
        uint32_t RelBucket;
        uint64_t GBucket;
        const uint64_t Hx = PhPilotMix64((uint64_t)Keys[Index] ^ GlobalSeed);

        PhPilotExtractPartAndBucket(Hx,
                                    NumParts,
                                    BucketsPerPart,
                                    &Part,
                                    &RelBucket);
        GBucket =
            (uint64_t)Part * (uint64_t)BucketsPerPart + (uint64_t)RelBucket;
        PH_PILOT_PREFETCH_L1(&Pilots[GBucket]);
        Ring[Index].Hx = Hx;
        Ring[Index].GlobalBucket = GBucket;
        Ring[Index].Part = Part;
    }

    MainLimit = Count - PH_PILOT_PREFETCH_DISTANCE;
    for (Index = 0; Index < MainLimit; Index++) {
        uint32_t NextPart;
        uint32_t NextRelBucket;
        uint64_t NextGBucket;
        size_t SlotIdx;
        PH_PILOT_RING_ENTRY Cur;
        uint8_t Pilot;
        uint32_t RelSlot;
        uint64_t GlobalSlot;
        const uint64_t NextHx = PhPilotMix64(
            (uint64_t)Keys[Index + PH_PILOT_PREFETCH_DISTANCE] ^ GlobalSeed
        );

        PhPilotExtractPartAndBucket(NextHx,
                                    NumParts,
                                    BucketsPerPart,
                                    &NextPart,
                                    &NextRelBucket);
        NextGBucket =
            (uint64_t)NextPart * (uint64_t)BucketsPerPart +
            (uint64_t)NextRelBucket;
        PH_PILOT_PREFETCH_L1(&Pilots[NextGBucket]);

        SlotIdx = Index & PH_PILOT_PREFETCH_MASK;
        Cur = Ring[SlotIdx];
        Ring[SlotIdx].Hx = NextHx;
        Ring[SlotIdx].GlobalBucket = NextGBucket;
        Ring[SlotIdx].Part = NextPart;

        Pilot = Pilots[Cur.GlobalBucket];
        RelSlot = PhPilotHashSlotWithCoeff(
            Cur.Hx,
            PhPilotCoeff64(Pilot),
            SlotsPerPart
        );
        GlobalSlot =
            (uint64_t)Cur.Part * (uint64_t)SlotsPerPart + (uint64_t)RelSlot;
        Indexes[Index] = PH_PILOT_LIKELY(GlobalSlot < NumberOfKeys)
                             ? (uint32_t)GlobalSlot
                             : Remap[GlobalSlot - NumberOfKeys];
    }

    for (Index = MainLimit; Index < Count; Index++) {
        const PH_PILOT_RING_ENTRY Cur = Ring[Index & PH_PILOT_PREFETCH_MASK];
        const uint8_t Pilot = Pilots[Cur.GlobalBucket];
        const uint32_t RelSlot = PhPilotHashSlotWithCoeff(
            Cur.Hx,
            PhPilotCoeff64(Pilot),
            SlotsPerPart
        );
        const uint64_t GlobalSlot =
            (uint64_t)Cur.Part * (uint64_t)SlotsPerPart + (uint64_t)RelSlot;
        Indexes[Index] = PH_PILOT_LIKELY(GlobalSlot < NumberOfKeys)
                             ? (uint32_t)GlobalSlot
                             : Remap[GlobalSlot - NumberOfKeys];
    }
}

VOID
PhPilotMphfIndex64BatchPrefetch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    PH_PILOT_RING_ENTRY Ring[PH_PILOT_PREFETCH_DISTANCE];
    uint64_t GlobalSeed;
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;
    uint64_t NumberOfKeys;
    const uint8_t *Pilots;
    const uint32_t *Remap;
    size_t MainLimit;
    size_t Index;

    if (Count < PH_PILOT_PREFETCH_DISTANCE * 2u) {
        PhPilotMphfIndex64BatchScalar(Table, Keys, Count, Indexes);
        return;
    }

    GlobalSeed = Table->GlobalSeed;
    NumParts = Table->NumParts;
    BucketsPerPart = Table->BucketsPerPart;
    SlotsPerPart = Table->SlotsPerPart;
    NumberOfKeys = Table->NumberOfKeys;
    Pilots = Table->Pilots;
    Remap = Table->Remap;

    for (Index = 0; Index < PH_PILOT_PREFETCH_DISTANCE; Index++) {
        uint32_t Part;
        uint32_t RelBucket;
        uint64_t GBucket;
        const uint64_t Hx = PhPilotMix64(Keys[Index] ^ GlobalSeed);

        PhPilotExtractPartAndBucket(Hx,
                                    NumParts,
                                    BucketsPerPart,
                                    &Part,
                                    &RelBucket);
        GBucket =
            (uint64_t)Part * (uint64_t)BucketsPerPart + (uint64_t)RelBucket;
        PH_PILOT_PREFETCH_L1(&Pilots[GBucket]);
        Ring[Index].Hx = Hx;
        Ring[Index].GlobalBucket = GBucket;
        Ring[Index].Part = Part;
    }

    MainLimit = Count - PH_PILOT_PREFETCH_DISTANCE;
    for (Index = 0; Index < MainLimit; Index++) {
        uint32_t NextPart;
        uint32_t NextRelBucket;
        uint64_t NextGBucket;
        size_t SlotIdx;
        PH_PILOT_RING_ENTRY Cur;
        uint8_t Pilot;
        uint32_t RelSlot;
        uint64_t GlobalSlot;
        const uint64_t NextHx =
            PhPilotMix64(Keys[Index + PH_PILOT_PREFETCH_DISTANCE] ^ GlobalSeed);

        PhPilotExtractPartAndBucket(NextHx,
                                    NumParts,
                                    BucketsPerPart,
                                    &NextPart,
                                    &NextRelBucket);
        NextGBucket =
            (uint64_t)NextPart * (uint64_t)BucketsPerPart +
            (uint64_t)NextRelBucket;
        PH_PILOT_PREFETCH_L1(&Pilots[NextGBucket]);

        SlotIdx = Index & PH_PILOT_PREFETCH_MASK;
        Cur = Ring[SlotIdx];
        Ring[SlotIdx].Hx = NextHx;
        Ring[SlotIdx].GlobalBucket = NextGBucket;
        Ring[SlotIdx].Part = NextPart;

        Pilot = Pilots[Cur.GlobalBucket];
        RelSlot = PhPilotHashSlotWithCoeff(
            Cur.Hx,
            PhPilotCoeff64(Pilot),
            SlotsPerPart
        );
        GlobalSlot =
            (uint64_t)Cur.Part * (uint64_t)SlotsPerPart + (uint64_t)RelSlot;
        Indexes[Index] = PH_PILOT_LIKELY(GlobalSlot < NumberOfKeys)
                             ? (uint32_t)GlobalSlot
                             : Remap[GlobalSlot - NumberOfKeys];
    }

    for (Index = MainLimit; Index < Count; Index++) {
        const PH_PILOT_RING_ENTRY Cur = Ring[Index & PH_PILOT_PREFETCH_MASK];
        const uint8_t Pilot = Pilots[Cur.GlobalBucket];
        const uint32_t RelSlot = PhPilotHashSlotWithCoeff(
            Cur.Hx,
            PhPilotCoeff64(Pilot),
            SlotsPerPart
        );
        const uint64_t GlobalSlot =
            (uint64_t)Cur.Part * (uint64_t)SlotsPerPart + (uint64_t)RelSlot;
        Indexes[Index] = PH_PILOT_LIKELY(GlobalSlot < NumberOfKeys)
                             ? (uint32_t)GlobalSlot
                             : Remap[GlobalSlot - NumberOfKeys];
    }
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
