/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashWasmCore.c

Abstract:

    Freestanding C11 implementation of the PerfectHash WebAssembly runtime:
      - Linear-memory arena allocator (zero libc / WASI / Emscripten imports)
      - Deterministic SplitMix64 32-bit and 64-bit key and query generators
      - Injective 64-bit -> 32-bit DownsizeBitmap discovery
      - Single-threaded fixed-size Chm01 hypergraph peeling solver across all
        6 curated hash functions (Classic Pow2, Bipartite Pow2, FastRange, and
        CacheSkew, with automatic Assigned16 / Assigned32 selection)
      - Single-threaded CompactPilot (PilotMphf) ~2.6 bits/key MPHF solver for
        32-bit and full-entropy 64-bit keys
      - .phwasm1 binary table bundle loader, exporter, and bijective verifier
      - Generic table-driven throughput and dependent-latency benchmark loops
      - Fair in-WASM baselines (branchless binary search and open-addressed
        power-of-two flat hash table)

--*/

#include <PerfectHash/PerfectHashWasm.h>

#if !defined(__wasm__)
#include <stdlib.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PH_WASM_INLINE static inline __attribute__((always_inline))
#define PH_WASM_NOINLINE __attribute__((noinline))
#define PH_WASM_LIKELY(Expr) __builtin_expect(!!(Expr), 1)
#define PH_WASM_UNLIKELY(Expr) __builtin_expect(!!(Expr), 0)
#else
#define PH_WASM_INLINE static inline
#define PH_WASM_NOINLINE
#define PH_WASM_LIKELY(Expr) (Expr)
#define PH_WASM_UNLIKELY(Expr) (Expr)
#endif

#define PH_WASM_ABI_VERSION             1u
#define PH_WASM_PAGE_BYTES              65536u
#define PH_WASM_MAX_KEYS                (1u << 26)
#define PH_WASM_PILOT_MULTI_SHARD_KEYS  262144u
#define PH_WASM_PILOT_TARGET_SHARD_KEYS 98304u
#define PH_WASM_PILOT_MAX_BUCKET_KEYS   64u

//
// Memory utilities and freestanding linear-memory bump/mark arena.
//

PH_WASM_INLINE
uint32_t
PhWasmAlignUp32(
    _In_ uint32_t Value,
    _In_ uint32_t Alignment
    )
{
    uint32_t Mask;

    Mask = Alignment - 1u;
    return (Value + Mask) & ~Mask;
}

static
void
PhWasmZeroMemory(
    _Out_writes_bytes_(SizeInBytes) void *Destination,
    _In_ size_t SizeInBytes
    )
{
#if defined(__GNUC__) || defined(__clang__)
    __builtin_memset(Destination, 0, SizeInBytes);
#else
    uint8_t *Bytes;
    size_t Index;

    Bytes = (uint8_t *)Destination;
    for (Index = 0; Index < SizeInBytes; Index++) {
        Bytes[Index] = 0u;
    }
#endif
}

static
void
PhWasmCopyMemory(
    _Out_writes_bytes_(SizeInBytes) void *Destination,
    _In_reads_bytes_(SizeInBytes) const void *Source,
    _In_ size_t SizeInBytes
    )
{
#if defined(__GNUC__) || defined(__clang__)
    __builtin_memcpy(Destination, Source, SizeInBytes);
#else
    uint8_t *DstBytes;
    const uint8_t *SrcBytes;
    size_t Index;

    DstBytes = (uint8_t *)Destination;
    SrcBytes = (const uint8_t *)Source;
    for (Index = 0; Index < SizeInBytes; Index++) {
        DstBytes[Index] = SrcBytes[Index];
    }
#endif
}

#if defined(__wasm__)

void *
memset(
    void *Destination,
    int Value,
    size_t SizeInBytes
    )
{
    uint8_t *Bytes;
    uint8_t FillByte;
    size_t Index;

    Bytes = (uint8_t *)Destination;
    FillByte = (uint8_t)Value;
    for (Index = 0u; Index < SizeInBytes; Index++) {
        Bytes[Index] = FillByte;
    }
    return Destination;
}

void *
memcpy(
    void *Destination,
    const void *Source,
    size_t SizeInBytes
    )
{
    uint8_t *DstBytes;
    const uint8_t *SrcBytes;
    size_t Index;

    DstBytes = (uint8_t *)Destination;
    SrcBytes = (const uint8_t *)Source;
    for (Index = 0u; Index < SizeInBytes; Index++) {
        DstBytes[Index] = SrcBytes[Index];
    }
    return Destination;
}

extern unsigned char __heap_base;

static uint32_t PhWasmHeapBaseOffset = 0u;
static uint32_t PhWasmHeapCurrentOffset = 0u;

static
void
PhWasmEnsureHeapInitialized(
    void
    )
{
    uint32_t Base;

    if (PhWasmHeapBaseOffset == 0u) {
        Base = (uint32_t)(uintptr_t)&__heap_base;
        if (Base < 64u) {
            Base = 64u;
        }
        PhWasmHeapBaseOffset = PhWasmAlignUp32(Base, 16u);
        PhWasmHeapCurrentOffset = PhWasmHeapBaseOffset;
    }
}

uint32_t
PhWasmByteOffsetFromPointer(
    _In_ const void *Pointer
    )
{
    return (uint32_t)(uintptr_t)Pointer;
}

const void *
PhWasmPointerFromByteOffset(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_ uint32_t ByteOffset
    )
{
    (void)Table;
    return (const void *)(uintptr_t)ByteOffset;
}

void
PhWasmResetHeap(
    void
    )
{
    PhWasmEnsureHeapInitialized();
    PhWasmHeapCurrentOffset = PhWasmHeapBaseOffset;
}

uint32_t
PhWasmGetHeapMark(
    void
    )
{
    PhWasmEnsureHeapInitialized();
    return PhWasmHeapCurrentOffset;
}

void
PhWasmRewindHeap(
    _In_ uint32_t HeapMark
    )
{
    PhWasmEnsureHeapInitialized();
    if (HeapMark >= PhWasmHeapBaseOffset &&
        HeapMark <= PhWasmHeapCurrentOffset) {
        PhWasmHeapCurrentOffset = HeapMark;
    }
}

uint32_t
PhWasmGetHeapUsedBytes(
    void
    )
{
    PhWasmEnsureHeapInitialized();
    return PhWasmHeapCurrentOffset - PhWasmHeapBaseOffset;
}

void *
PhWasmAlloc(
    _In_ uint32_t SizeInBytes,
    _In_ uint32_t Alignment
    )
{
    uint32_t EffectiveAlign;
    uint32_t AlignedOffset;
    uint32_t EndOffset;
    uint32_t CurrentBytes;
    uint32_t NeededBytes;
    uint32_t PagesToGrow;
    size_t GrowResult;

    PhWasmEnsureHeapInitialized();
    EffectiveAlign = (Alignment < 8u) ? 8u : Alignment;
    if ((EffectiveAlign & (EffectiveAlign - 1u)) != 0u) {
        return NULL;
    }
    if (SizeInBytes == 0u) {
        SizeInBytes = 8u;
    }
    if (PhWasmHeapCurrentOffset > UINT32_MAX - EffectiveAlign) {
        return NULL;
    }
    AlignedOffset = PhWasmAlignUp32(PhWasmHeapCurrentOffset, EffectiveAlign);
    if (SizeInBytes > UINT32_MAX - AlignedOffset) {
        return NULL;
    }
    EndOffset = AlignedOffset + SizeInBytes;
    CurrentBytes = (uint32_t)(__builtin_wasm_memory_size(0) * PH_WASM_PAGE_BYTES);

    if (EndOffset > CurrentBytes) {
        NeededBytes = EndOffset - CurrentBytes;
        PagesToGrow = (NeededBytes + PH_WASM_PAGE_BYTES - 1u) / PH_WASM_PAGE_BYTES;
        GrowResult = __builtin_wasm_memory_grow(0, (size_t)PagesToGrow);
        if (GrowResult == (size_t)-1) {
            return NULL;
        }
    }

    PhWasmHeapCurrentOffset = EndOffset;
    return (void *)(uintptr_t)AlignedOffset;
}

#else

//
// Host native fallback arena (used when compiling PerfectHashWasmCore.c
// directly into native C unit tests with -Wall -Wextra -Werror).
//

#define PH_WASM_HOST_ARENA_CAPACITY (128u * 1024u * 1024u)

static uint8_t *PhWasmHostArenaBase = NULL;
static uint32_t PhWasmHostArenaOffset = 64u;

static
int
PhWasmEnsureHostArena(
    void
    )
{
    if (PhWasmHostArenaBase == NULL) {
        PhWasmHostArenaBase = (uint8_t *)malloc(PH_WASM_HOST_ARENA_CAPACITY);
        if (PhWasmHostArenaBase == NULL) {
            return 0;
        }
        PhWasmHostArenaOffset = 64u;
    }
    return 1;
}

static
uint32_t
PhWasmByteOffsetFromPointer(
    _In_ const void *Pointer
    )
{
    return (uint32_t)((const uint8_t *)Pointer - PhWasmHostArenaBase);
}

static
const void *
PhWasmPointerFromByteOffset(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_ uint32_t ByteOffset
    )
{
    (void)Table;
    return (const void *)(PhWasmHostArenaBase + ByteOffset);
}

void
PhWasmResetHeap(
    void
    )
{
    if (PhWasmEnsureHostArena()) {
        PhWasmHostArenaOffset = 64u;
    }
}

uint32_t
PhWasmGetHeapMark(
    void
    )
{
    if (!PhWasmEnsureHostArena()) {
        return 0u;
    }
    return PhWasmHostArenaOffset;
}

void
PhWasmRewindHeap(
    _In_ uint32_t HeapMark
    )
{
    if (PhWasmHostArenaBase != NULL &&
        HeapMark >= 64u &&
        HeapMark <= PhWasmHostArenaOffset) {
        PhWasmHostArenaOffset = HeapMark;
    }
}

uint32_t
PhWasmGetHeapUsedBytes(
    void
    )
{
    if (PhWasmHostArenaBase == NULL) {
        return 0u;
    }
    return PhWasmHostArenaOffset - 64u;
}

void *
PhWasmAlloc(
    _In_ uint32_t SizeInBytes,
    _In_ uint32_t Alignment
    )
{
    uint32_t EffectiveAlign;
    uint32_t AlignedOffset;

    if (!PhWasmEnsureHostArena()) {
        return NULL;
    }
    EffectiveAlign = (Alignment < 8u) ? 8u : Alignment;
    if ((EffectiveAlign & (EffectiveAlign - 1u)) != 0u) {
        return NULL;
    }
    if (SizeInBytes == 0u) {
        SizeInBytes = 8u;
    }
    if (PhWasmHostArenaOffset > PH_WASM_HOST_ARENA_CAPACITY - EffectiveAlign) {
        return NULL;
    }
    AlignedOffset = PhWasmAlignUp32(PhWasmHostArenaOffset, EffectiveAlign);
    if (AlignedOffset > PH_WASM_HOST_ARENA_CAPACITY ||
        SizeInBytes > PH_WASM_HOST_ARENA_CAPACITY - AlignedOffset) {
        return NULL;
    }
    PhWasmHostArenaOffset = AlignedOffset + SizeInBytes;
    return PhWasmHostArenaBase + AlignedOffset;
}

#endif

uint32_t
PhWasmGetAbiVersion(
    void
    )
{
    return PH_WASM_ABI_VERSION;
}

//
// Bit manipulation and SplitMix64 deterministic RNG helpers.
//

PH_WASM_INLINE
uint32_t
PhWasmRotr32(
    _In_ uint32_t Value,
    _In_ uint32_t Shift
    )
{
    uint32_t Masked;

    Masked = Shift & 31u;
    if (Masked == 0u) {
        return Value;
    }
    return (Value >> Masked) | (Value << (32u - Masked));
}

PH_WASM_INLINE
uint32_t
PhWasmCtz32(
    _In_ uint32_t Value
    )
{
#if defined(__GNUC__) || defined(__clang__)
    return (Value == 0u) ? 32u : (uint32_t)__builtin_ctz(Value);
#else
    uint32_t Count;

    if (Value == 0u) {
        return 32u;
    }
    Count = 0u;
    while ((Value & 1u) == 0u) {
        Value >>= 1u;
        Count++;
    }
    return Count;
#endif
}

PH_WASM_INLINE
uint32_t
PhWasmPopCount64(
    _In_ uint64_t Value
    )
{
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll((unsigned long long)Value);
#else
    Value = Value - ((Value >> 1u) & 0x5555555555555555ULL);
    Value = (Value & 0x3333333333333333ULL) +
            ((Value >> 2u) & 0x3333333333333333ULL);
    return (uint32_t)((((Value + (Value >> 4u)) & 0x0F0F0F0F0F0F0F0FULL) *
                       0x0101010101010101ULL) >> 56u);
#endif
}

PH_WASM_INLINE
uint32_t
PhWasmRoundUpPowerOfTwo32(
    _In_ uint32_t Value
    )
{
    uint32_t Result;

    if (Value <= 1u) {
        return 1u;
    }
    Result = Value - 1u;
    Result |= Result >> 1u;
    Result |= Result >> 2u;
    Result |= Result >> 4u;
    Result |= Result >> 8u;
    Result |= Result >> 16u;
    return Result + 1u;
}

PH_WASM_INLINE
uint64_t
PhWasmSplitMix64(
    _In_ uint64_t Value
    )
{
    Value ^= Value >> 30u;
    Value *= 0xBF58476D1CE4E5B9ULL;
    Value ^= Value >> 27u;
    Value *= 0x94D049BB133111EBULL;
    Value ^= Value >> 31u;
    return Value;
}

PH_WASM_INLINE
uint64_t
PhWasmNextRandom64(
    _Inout_ uint64_t *State
    )
{
    *State += 0x9E3779B97F4A7C15ULL;
    return PhWasmSplitMix64(*State);
}

PH_WASM_INLINE
uint32_t
PhWasmExtractBits64(
    _In_ uint64_t Value,
    _In_ uint64_t Bitmap
    )
{
    uint32_t Result;
    uint32_t OutBit;
    uint64_t Remaining;
    uint64_t Lsb;

    Result = 0u;
    OutBit = 0u;
    Remaining = Bitmap;
    while (Remaining != 0ULL) {
        Lsb = Remaining & (~Remaining + 1ULL);
        if ((Value & Lsb) != 0ULL) {
            Result |= (1u << OutBit);
        }
        Remaining ^= Lsb;
        OutBit++;
    }
    return Result;
}

//
// Iterative radix sort for 32-bit and 64-bit unsigned arrays (O(N), zero
// recursion stack risk in WebAssembly).
//

static
uint32_t
PhWasmRadixSort32(
    _Inout_ uint32_t *Values,
    _In_ uint32_t Count,
    _Out_writes_(Count) uint32_t *Scratch
    )
{
    uint32_t Hist[256];
    uint32_t Offsets[256];
    uint32_t Pass;
    uint32_t Shift;
    uint32_t Index;
    uint32_t Bucket;
    uint32_t Running;
    uint32_t *Src;
    uint32_t *Dst;
    uint32_t *Tmp;

    if (Count <= 1u) {
        return PhWasmStatusOk;
    }

    Src = Values;
    Dst = Scratch;
    for (Pass = 0u; Pass < 4u; Pass++) {
        Shift = Pass * 8u;
        PhWasmZeroMemory(Hist, sizeof(Hist));
        for (Index = 0u; Index < Count; Index++) {
            Bucket = (Src[Index] >> Shift) & 0xFFu;
            Hist[Bucket]++;
        }
        Running = 0u;
        for (Bucket = 0u; Bucket < 256u; Bucket++) {
            Offsets[Bucket] = Running;
            Running += Hist[Bucket];
        }
        for (Index = 0u; Index < Count; Index++) {
            Bucket = (Src[Index] >> Shift) & 0xFFu;
            Dst[Offsets[Bucket]++] = Src[Index];
        }
        Tmp = Src;
        Src = Dst;
        Dst = Tmp;
    }
    return PhWasmStatusOk;
}

static
uint32_t
PhWasmRadixSort64(
    _Inout_ uint64_t *Values,
    _In_ uint32_t Count,
    _Out_writes_(Count) uint64_t *Scratch
    )
{
    uint32_t Hist[256];
    uint32_t Offsets[256];
    uint32_t Pass;
    uint32_t Shift;
    uint32_t Index;
    uint32_t Bucket;
    uint32_t Running;
    uint64_t *Src;
    uint64_t *Dst;
    uint64_t *Tmp;

    if (Count <= 1u) {
        return PhWasmStatusOk;
    }

    Src = Values;
    Dst = Scratch;
    for (Pass = 0u; Pass < 8u; Pass++) {
        Shift = Pass * 8u;
        PhWasmZeroMemory(Hist, sizeof(Hist));
        for (Index = 0u; Index < Count; Index++) {
            Bucket = (uint32_t)((Src[Index] >> Shift) & 0xFFULL);
            Hist[Bucket]++;
        }
        Running = 0u;
        for (Bucket = 0u; Bucket < 256u; Bucket++) {
            Offsets[Bucket] = Running;
            Running += Hist[Bucket];
        }
        for (Index = 0u; Index < Count; Index++) {
            Bucket = (uint32_t)((Src[Index] >> Shift) & 0xFFULL);
            Dst[Offsets[Bucket]++] = Src[Index];
        }
        Tmp = Src;
        Src = Dst;
        Dst = Tmp;
    }
    return PhWasmStatusOk;
}

//
// Deterministic SplitMix64 distinct key and query-ring generators.
// Because SplitMix64 is a bijection over 2^64 and x -> (x * Odd) ^ (x >> 16)
// is a bijection over 2^32, stepping a counter through a 32-bit reversible
// permutation guarantees 100% distinct 32-bit keys in O(N) without collisions.
//

PH_WASM_INLINE
uint32_t
PhWasmPermute32(
    _In_ uint32_t Value,
    _In_ uint32_t Salt
    )
{
    uint32_t Mixed;

    Mixed = Value + Salt;
    Mixed ^= Mixed >> 16u;
    Mixed *= 0x7FEB352Du;
    Mixed ^= Mixed >> 15u;
    Mixed *= 0x846CA68Bu;
    Mixed ^= Mixed >> 16u;
    return Mixed;
}

static
int
PhWasmCanGenerateKeys(
    _In_ const void *OutKeys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySize
    )
{
    uint32_t Mark;
    uint32_t Offset;
    uint64_t Bytes;

    Bytes = (uint64_t)NumberOfKeys * KeySize;
    if (OutKeys == NULL || Bytes == 0u || Bytes >= INT32_MAX) {
        return 0;
    }

#if !defined(__wasm__)
    //
    // Native callers may also provide their own buffers outside the arena.
    //
    if (PhWasmHostArenaBase == NULL ||
        (uintptr_t)OutKeys - (uintptr_t)PhWasmHostArenaBase >=
            PH_WASM_HOST_ARENA_CAPACITY) {
        return 1;
    }
#endif

    Mark = PhWasmGetHeapMark();
    Offset = PhWasmByteOffsetFromPointer(OutKeys);
    return (Offset % KeySize == 0u &&
            Offset >= Mark - PhWasmGetHeapUsedBytes() &&
            Offset + Bytes <= Mark);
}

uint32_t
PhWasmGenerateKeys32(
    _In_ uint64_t Seed,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t AllowZero,
    _Out_writes_(NumberOfKeys) uint32_t *OutKeys
    )
{
    uint32_t Salt;
    uint32_t Stride;
    uint32_t Cursor;
    uint32_t Produced;
    uint32_t Candidate;

    if (!PhWasmCanGenerateKeys(OutKeys, NumberOfKeys, sizeof(*OutKeys))) {
        return PhWasmStatusInvalidArg;
    }

    Salt = (uint32_t)PhWasmSplitMix64(Seed ^ 0xA5A5F0F033CC55AAULL);
    Stride = ((uint32_t)(PhWasmSplitMix64(Seed) >> 32u) | 1u);
    Cursor = 1u;
    Produced = 0u;

    while (Produced < NumberOfKeys) {
        Candidate = PhWasmPermute32(Cursor, Salt);
        Cursor += Stride;
        if (!AllowZero && Candidate == 0u) {
            continue;
        }
        OutKeys[Produced++] = Candidate;
    }

    return PhWasmStatusOk;
}

uint32_t
PhWasmGenerateKeys64(
    _In_ uint64_t Seed,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t DownsizeFriendly,
    _Out_writes_(NumberOfKeys) uint64_t *OutKeys
    )
{
    uint32_t Salt32;
    uint32_t Stride32;
    uint32_t Cursor32;
    uint32_t Index;
    uint32_t Core32;
    uint64_t Scattered;
    uint64_t Counter;

    if (!PhWasmCanGenerateKeys(OutKeys, NumberOfKeys, sizeof(*OutKeys))) {
        return PhWasmStatusInvalidArg;
    }

    if (DownsizeFriendly != 0u) {
        //
        // Scatter a bijective non-zero 32-bit value across 32 non-contiguous
        // bit positions in [0..63] with constant tag bits in the remaining
        // planes (modeling sparse 64-bit handles, pointers, and object IDs).
        //
        Salt32 = (uint32_t)PhWasmSplitMix64(Seed ^ 0x517CC1B727220A95ULL);
        Stride32 = ((uint32_t)(PhWasmSplitMix64(Seed) >> 32u) | 1u);
        Cursor32 = 1u;
        Index = 0u;
        while (Index < NumberOfKeys) {
            Core32 = PhWasmPermute32(Cursor32, Salt32);
            Cursor32 += Stride32;
            if (Core32 == 0u) {
                continue;
            }
            Scattered = 0x4000800010000004ULL;
            Scattered |= ((uint64_t)(Core32 & 0x000000FFu)) << 3u;
            Scattered |= ((uint64_t)((Core32 >> 8u) & 0x000000FFu)) << 19u;
            Scattered |= ((uint64_t)((Core32 >> 16u) & 0x000000FFu)) << 35u;
            Scattered |= ((uint64_t)((Core32 >> 24u) & 0x000000FFu)) << 51u;
            OutKeys[Index++] = Scattered;
        }
        return PhWasmStatusOk;
    }

    //
    // Full-entropy 64-bit keys via bijective SplitMix64 counter stream.
    //
    Counter = Seed ^ 0xD6E8FEB86659FD93ULL;
    for (Index = 0u; Index < NumberOfKeys; Index++) {
        OutKeys[Index] = PhWasmSplitMix64(Counter + (uint64_t)Index * 0x9E3779B97F4A7C15ULL);
    }
    return PhWasmStatusOk;
}

uint32_t
PhWasmPrepareQueries32(
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t QueryCount,
    _In_ uint64_t ShuffleSeed,
    _Out_writes_(QueryCount) uint32_t *OutQueries
    )
{
    uint64_t Rng;
    uint32_t Index;
    uint32_t SwapIndex;
    uint32_t Temp;

    if (Keys == NULL || OutQueries == NULL ||
        NumberOfKeys == 0u || QueryCount == 0u) {
        return PhWasmStatusInvalidArg;
    }

    for (Index = 0u; Index < QueryCount; Index++) {
        SwapIndex = (NumberOfKeys <= QueryCount)
            ? (Index % NumberOfKeys)
            : (uint32_t)(((uint64_t)Index * 2654435761ULL) % NumberOfKeys);
        OutQueries[Index] = Keys[SwapIndex];
    }

    Rng = ShuffleSeed ^ 0xC2B2AE3D27D4EB4FULL;
    for (Index = QueryCount - 1u; Index > 0u; Index--) {
        SwapIndex = (uint32_t)(((PhWasmNextRandom64(&Rng) >> 32u) *
                                (uint64_t)(Index + 1u)) >> 32u);
        Temp = OutQueries[Index];
        OutQueries[Index] = OutQueries[SwapIndex];
        OutQueries[SwapIndex] = Temp;
    }
    return PhWasmStatusOk;
}

uint32_t
PhWasmPrepareQueries64(
    _In_reads_(NumberOfKeys) const uint64_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t QueryCount,
    _In_ uint64_t ShuffleSeed,
    _Out_writes_(QueryCount) uint64_t *OutQueries
    )
{
    uint64_t Rng;
    uint32_t Index;
    uint32_t SwapIndex;
    uint64_t Temp;

    if (Keys == NULL || OutQueries == NULL ||
        NumberOfKeys == 0u || QueryCount == 0u) {
        return PhWasmStatusInvalidArg;
    }

    for (Index = 0u; Index < QueryCount; Index++) {
        SwapIndex = (NumberOfKeys <= QueryCount)
            ? (Index % NumberOfKeys)
            : (uint32_t)(((uint64_t)Index * 2654435761ULL) % NumberOfKeys);
        OutQueries[Index] = Keys[SwapIndex];
    }

    Rng = ShuffleSeed ^ 0x165667B19E3779F9ULL;
    for (Index = QueryCount - 1u; Index > 0u; Index--) {
        SwapIndex = (uint32_t)(((PhWasmNextRandom64(&Rng) >> 32u) *
                                (uint64_t)(Index + 1u)) >> 32u);
        Temp = OutQueries[Index];
        OutQueries[Index] = OutQueries[SwapIndex];
        OutQueries[SwapIndex] = Temp;
    }
    return PhWasmStatusOk;
}

//
// 64-bit -> 32-bit injective DownsizeBitmap discovery.
//

static
uint32_t
PhWasmTryDownsizeBitmap(
    _In_reads_(NumberOfKeys) const uint64_t *Keys64,
    _In_ uint32_t NumberOfKeys,
    _In_ uint64_t Bitmap,
    _In_ uint32_t RequireNonZero,
    _Out_writes_(NumberOfKeys) uint32_t *OutDownsized,
    _Out_writes_(NumberOfKeys) uint32_t *SortBuf,
    _Out_writes_(NumberOfKeys) uint32_t *SortScratch
    )
{
    uint32_t Index;
    uint32_t Value;

    if (Bitmap == 0ULL || PhWasmPopCount64(Bitmap) > 32u) {
        return 0u;
    }

    for (Index = 0u; Index < NumberOfKeys; Index++) {
        Value = PhWasmExtractBits64(Keys64[Index], Bitmap);
        if (RequireNonZero && Value == 0u) {
            return 0u;
        }
        OutDownsized[Index] = Value;
        SortBuf[Index] = Value;
    }

    PhWasmRadixSort32(SortBuf, NumberOfKeys, SortScratch);
    for (Index = 1u; Index < NumberOfKeys; Index++) {
        if (SortBuf[Index] == SortBuf[Index - 1u]) {
            return 0u;
        }
    }
    return 1u;
}

static
uint32_t
PhWasmFindDownsizeBitmap64(
    _In_reads_(NumberOfKeys) const uint64_t *Keys64,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t RequireNonZero,
    _In_ uint64_t RngSeed,
    _Out_writes_(NumberOfKeys) uint32_t *OutDownsized,
    _Out_ uint64_t *OutBitmap
    )
{
    uint32_t HeapMark;
    uint32_t *SortBuf;
    uint32_t *SortScratch;
    uint64_t *Sorted64;
    uint64_t *Scratch64;
    uint64_t OrAll;
    uint64_t AndAll;
    uint64_t VaryingMask;
    uint64_t AdjacentDiffMask;
    uint64_t Candidate;
    uint64_t Rng;
    uint32_t Index;
    uint32_t Trial;
    uint32_t Inner;
    uint32_t Bit;

    HeapMark = PhWasmGetHeapMark();
    SortBuf = (uint32_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint32_t), 8u);
    SortScratch = (uint32_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint32_t), 8u);
    Sorted64 = (uint64_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint64_t), 8u);
    Scratch64 = (uint64_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint64_t), 8u);
    if (!SortBuf || !SortScratch || !Sorted64 || !Scratch64) {
        PhWasmRewindHeap(HeapMark);
        return PhWasmStatusOutOfMemory;
    }

    //
    // Verify 64-bit input uniqueness first.  If a non-zero downsized key is
    // required (Classic non-bipartite Chm01), literal 64-bit key 0 can never
    // map to a non-zero value under any bit extraction mask.
    //
    PhWasmCopyMemory(Sorted64, Keys64, (size_t)NumberOfKeys * sizeof(uint64_t));
    PhWasmRadixSort64(Sorted64, NumberOfKeys, Scratch64);
    if (RequireNonZero && Sorted64[0] == 0ULL) {
        PhWasmRewindHeap(HeapMark);
        return PhWasmStatusZeroKeyUnsupported;
    }
    AdjacentDiffMask = 0ULL;
    for (Index = 1u; Index < NumberOfKeys; Index++) {
        if (Sorted64[Index] == Sorted64[Index - 1u]) {
            PhWasmRewindHeap(HeapMark);
            return PhWasmStatusDuplicateKeys;
        }
        AdjacentDiffMask |= ((Sorted64[Index] ^ Sorted64[Index - 1u]) &
                             ~((Sorted64[Index] ^ Sorted64[Index - 1u]) - 1ULL));
    }

    OrAll = 0ULL;
    AndAll = ~0ULL;
    for (Index = 0u; Index < NumberOfKeys; Index++) {
        OrAll |= Keys64[Index];
        AndAll &= Keys64[Index];
    }
    VaryingMask = OrAll ^ AndAll;

    //
    // Fast paths: low 32 bits, high 32 bits, or exact VaryingMask (<= 32 bits).
    //
    if (PhWasmTryDownsizeBitmap(Keys64, NumberOfKeys, 0x00000000FFFFFFFFULL,
                                RequireNonZero, OutDownsized, SortBuf, SortScratch)) {
        *OutBitmap = 0x00000000FFFFFFFFULL;
        PhWasmRewindHeap(HeapMark);
        return PhWasmStatusOk;
    }
    if (PhWasmPopCount64(VaryingMask) <= 32u) {
        Candidate = VaryingMask;
        if (RequireNonZero && (AndAll != 0ULL) && PhWasmPopCount64(Candidate) < 32u) {
            Candidate |= (AndAll & (~AndAll + 1ULL));
        }
        if (PhWasmTryDownsizeBitmap(Keys64, NumberOfKeys, Candidate,
                                    RequireNonZero, OutDownsized, SortBuf, SortScratch)) {
            *OutBitmap = Candidate;
            PhWasmRewindHeap(HeapMark);
            return PhWasmStatusOk;
        }
    }
    if (PhWasmTryDownsizeBitmap(Keys64, NumberOfKeys, 0xFFFFFFFF00000000ULL,
                                RequireNonZero, OutDownsized, SortBuf, SortScratch)) {
        *OutBitmap = 0xFFFFFFFF00000000ULL;
        PhWasmRewindHeap(HeapMark);
        return PhWasmStatusOk;
    }

    //
    // If <= 32 bits are ever set across all keys and VaryingMask above did not
    // succeed, no 32-bit subset of OrAll can succeed either.
    //
    if (PhWasmPopCount64(OrAll) <= 32u) {
        PhWasmRewindHeap(HeapMark);
        return PhWasmStatusDownsizeFailed;
    }

    //
    // Randomized 32-bit subset search seeded with required adjacent-diff bits.
    //
    Rng = RngSeed ^ 0x94D049BB133111EBULL;
    for (Trial = 0u; Trial < 96u; Trial++) {
        Candidate = (PhWasmPopCount64(AdjacentDiffMask) <= 32u) ? AdjacentDiffMask : 0ULL;
        for (Inner = 0u;
             Inner < 256u && PhWasmPopCount64(Candidate) < 32u;
             Inner++) {
            Bit = (uint32_t)(PhWasmNextRandom64(&Rng) & 63ULL);
            if (((OrAll >> Bit) & 1ULL) != 0ULL || Trial >= 48u || Inner >= 128u) {
                Candidate |= (1ULL << Bit);
            }
        }
        if (PhWasmTryDownsizeBitmap(Keys64, NumberOfKeys, Candidate,
                                    RequireNonZero, OutDownsized, SortBuf, SortScratch)) {
            *OutBitmap = Candidate;
            PhWasmRewindHeap(HeapMark);
            return PhWasmStatusOk;
        }
    }

    PhWasmRewindHeap(HeapMark);
    return PhWasmStatusDownsizeFailed;
}

//
// Chm01 vertex computation and sizing helpers (exact parity with Chm01Shared.c
// and Chm01FileWorkCppHeaderOnlyFile.c).
//

PH_WASM_INLINE
uint32_t
PhWasmComputeInitialFastRangeHalf(
    _In_ uint32_t NumberOfKeys
    )
{
    uint32_t Half;

    Half = PhWasmAlignUp32(
        NumberOfKeys + ((NumberOfKeys + 19u) / 20u) + 8u,
        16u
    );
    if (Half < 16u) {
        Half = 16u;
    }
    return Half;
}

PH_WASM_INLINE
uint32_t
PhWasmSkewBank(
    _In_ uint32_t Bank,
    _In_ uint32_t Assigned16
    )
{
    uint32_t Page;
    uint32_t Target;

    Page = Assigned16 ? 2048u : 1024u;
    Target = Assigned16 ? 1056u : 528u;
    if (Bank > 8u * Page) {
        Bank += (Target - Bank) & (Page - 1u);
    }
    return Bank;
}

PH_WASM_INLINE
void
PhWasmChm01VerticesForHash(
    _In_ uint32_t HashFunctionId,
    _In_ uint32_t Flags,
    _In_ uint32_t Key,
    _In_ uint32_t Seed1,
    _In_ uint32_t Seed2,
    _In_ uint32_t Seed3,
    _In_ uint32_t Seed4,
    _In_ uint32_t Seed5,
    _In_ uint32_t HashMask,
    _In_ uint32_t Bank1Elements,
    _In_ uint32_t Bank2Elements,
    _Out_ uint32_t *OutVertex1,
    _Out_ uint32_t *OutVertex2
    )
{
    uint32_t Seed3Byte1;
    uint32_t Seed3Byte2;
    uint32_t Seed3Byte3;
    uint32_t U1;
    uint32_t U2;
    uint32_t P1;
    uint32_t P2;
    uint32_t V1;
    uint32_t V2;
    uint32_t Bank2Base;

    Seed3Byte1 = Seed3 & 0x1Fu;
    Seed3Byte2 = (Seed3 >> 8u) & 0x1Fu;
    Seed3Byte3 = (Seed3 >> 16u) & 0x1Fu;

    if ((Flags & PH_WASM_FLAG_FASTRANGE) != 0u) {
        switch (HashFunctionId) {
            case PhWasmHashMultiplyShiftR:
                U1 = PhWasmRotr32(Key * Seed1, Seed3Byte1);
                U2 = PhWasmRotr32(Key * Seed2, Seed3Byte2);
                break;
            case PhWasmHashMultiplyShiftRX:
                U1 = Key * Seed1;
                U2 = Key * Seed2;
                break;
            case PhWasmHashMulshrolate2RX:
                U1 = PhWasmRotr32(Key * Seed1, Seed3Byte2);
                U2 = PhWasmRotr32(Key * Seed2, Seed3Byte3);
                break;
            case PhWasmHashXorShiftMultiplyRX:
                U1 = (Key ^ (Key >> Seed3Byte2)) * Seed1;
                U2 = (Key ^ (Key >> Seed3Byte3)) * Seed2;
                break;
            case PhWasmHashMultiplyXorShiftMultiplyRX:
                P1 = Key * Seed1;
                P2 = Key * Seed2;
                U1 = (P1 ^ (P1 >> Seed3Byte2)) * Seed4;
                U2 = (P2 ^ (P2 >> Seed3Byte3)) * Seed5;
                break;
            case PhWasmHashMulshrolate4RX:
            default:
                U1 = PhWasmRotr32(Key * Seed1, Seed3Byte2) * Seed4;
                U2 = PhWasmRotr32(Key * Seed2, Seed3Byte3) * Seed5;
                break;
        }
        V1 = (uint32_t)(((uint64_t)U1 * (uint64_t)Bank1Elements) >> 32u);
        V2 = Bank1Elements +
             (uint32_t)(((uint64_t)U2 * (uint64_t)Bank2Elements) >> 32u);
        *OutVertex1 = V1;
        *OutVertex2 = V2;
        return;
    }

    Bank2Base = ((Flags & PH_WASM_FLAG_BIPARTITE) != 0u) ? (HashMask + 1u) : 0u;
    switch (HashFunctionId) {
        case PhWasmHashMultiplyShiftR:
            V1 = ((Key * Seed1) >> Seed3Byte1) & HashMask;
            V2 = Bank2Base + (((Key * Seed2) >> Seed3Byte2) & HashMask);
            break;
        case PhWasmHashMultiplyShiftRX:
            V1 = (Key * Seed1) >> Seed3Byte1;
            V2 = Bank2Base + ((Key * Seed2) >> Seed3Byte1);
            break;
        case PhWasmHashMulshrolate2RX:
            V1 = PhWasmRotr32(Key * Seed1, Seed3Byte2) >> Seed3Byte1;
            V2 = Bank2Base + (PhWasmRotr32(Key * Seed2, Seed3Byte3) >> Seed3Byte1);
            break;
        case PhWasmHashXorShiftMultiplyRX:
            V1 = ((Key ^ (Key >> Seed3Byte2)) * Seed1) >> Seed3Byte1;
            V2 = Bank2Base + (((Key ^ (Key >> Seed3Byte3)) * Seed2) >> Seed3Byte1);
            break;
        case PhWasmHashMultiplyXorShiftMultiplyRX:
            P1 = Key * Seed1;
            P2 = Key * Seed2;
            V1 = ((P1 ^ (P1 >> Seed3Byte2)) * Seed4) >> Seed3Byte1;
            V2 = Bank2Base + (((P2 ^ (P2 >> Seed3Byte3)) * Seed5) >> Seed3Byte1);
            break;
        case PhWasmHashMulshrolate4RX:
        default:
            V1 = (PhWasmRotr32(Key * Seed1, Seed3Byte2) * Seed4) >> Seed3Byte1;
            V2 = Bank2Base + ((PhWasmRotr32(Key * Seed2, Seed3Byte3) * Seed5) >> Seed3Byte1);
            break;
    }
    *OutVertex1 = V1;
    *OutVertex2 = V2;
}

static
void
PhWasmDrawChm01Seeds(
    _Inout_ uint64_t *Rng,
    _In_ uint32_t HashFunctionId,
    _In_ uint32_t Flags,
    _In_ uint32_t HashShift,
    _In_ uint32_t Attempt,
    _Out_ uint32_t *OutSeed1,
    _Out_ uint32_t *OutSeed2,
    _Out_ uint32_t *OutSeed3,
    _Out_ uint32_t *OutSeed4,
    _Out_ uint32_t *OutSeed5
    )
{
    uint64_t DrawA;
    uint64_t DrawB;
    uint64_t DrawC;
    uint32_t Seed1;
    uint32_t Seed2;
    uint32_t Seed4;
    uint32_t Seed5;
    uint32_t Byte1;
    uint32_t Byte2;
    uint32_t Byte3;
    uint32_t RawFallback;

    DrawA = PhWasmNextRandom64(Rng);
    DrawB = PhWasmNextRandom64(Rng);
    DrawC = PhWasmNextRandom64(Rng);

    Seed1 = (uint32_t)DrawA;
    Seed2 = (uint32_t)(DrawA >> 32u);
    Seed4 = (uint32_t)DrawB;
    Seed5 = (uint32_t)(DrawB >> 32u);

    RawFallback = ((Flags & PH_WASM_FLAG_DISABLE_ODD) != 0u) ||
                  (Attempt >= 64u && ((Attempt & 3u) == 3u));

    if (!RawFallback) {
        Seed1 |= 1u;
        Seed2 |= 1u;
        Seed4 |= 1u;
        Seed5 |= 1u;

        //
        // In Classic non-bipartite mode on MultiplyShiftRX, alternate Seed2 to
        // singly-even on even attempts so 0x80000000 cannot form a guaranteed
        // self-loop across two odd multipliers sharing the same right shift.
        //
        if ((Flags & (PH_WASM_FLAG_BIPARTITE | PH_WASM_FLAG_FASTRANGE)) == 0u &&
            HashFunctionId == PhWasmHashMultiplyShiftRX &&
            ((Attempt & 1u) == 0u)) {
            Seed2 = (Seed2 & ~3u) | 2u;
        }
    }

    if ((Flags & PH_WASM_FLAG_FASTRANGE) != 0u) {
        Byte1 = 1u + ((uint32_t)(DrawC & 0xFFu) % 31u);
        Byte2 = 1u + ((uint32_t)((DrawC >> 8u) & 0xFFu) % 31u);
        Byte3 = 1u + ((uint32_t)((DrawC >> 16u) & 0xFFu) % 31u);
        if (Byte2 == Byte1 && HashFunctionId == PhWasmHashMultiplyShiftR) {
            Byte2 = (Byte2 % 31u) + 1u;
        }
        if (Byte3 == Byte2) {
            Byte3 = (Byte3 % 31u) + 1u;
        }
    } else if (HashFunctionId == PhWasmHashMultiplyShiftR) {
        Byte1 = (uint32_t)(DrawC & 0xFFu) % (HashShift + 1u);
        Byte2 = (uint32_t)((DrawC >> 8u) & 0xFFu) % (HashShift + 1u);
        if (!RawFallback &&
            (Flags & PH_WASM_FLAG_BIPARTITE) == 0u &&
            Byte1 == Byte2) {
            Byte2 = (Byte2 + 1u) % (HashShift + 1u);
        }
        Byte3 = 0u;
    } else {
        //
        // Non-FastRange RX hashes MUST clamp Byte1 = HashShift for bounds safety.
        //
        Byte1 = HashShift;
        if (RawFallback) {
            Byte2 = (uint32_t)((DrawC >> 8u) & 0x1Fu);
            Byte3 = (uint32_t)((DrawC >> 16u) & 0x1Fu);
        } else {
            Byte2 = 1u + ((uint32_t)((DrawC >> 8u) & 0xFFu) % 31u);
            Byte3 = 1u + ((uint32_t)((DrawC >> 16u) & 0xFFu) % 31u);
            if ((Flags & PH_WASM_FLAG_BIPARTITE) == 0u && Byte3 == Byte2) {
                Byte3 = (Byte3 % 31u) + 1u;
            }
        }
    }

    if (HashFunctionId != PhWasmHashMulshrolate4RX &&
        HashFunctionId != PhWasmHashMultiplyXorShiftMultiplyRX) {
        Seed4 = 0u;
        Seed5 = 0u;
    }

    *OutSeed1 = Seed1;
    *OutSeed2 = Seed2;
    *OutSeed3 = (Byte1 & 0x1Fu) | ((Byte2 & 0x1Fu) << 8u) | ((Byte3 & 0x1Fu) << 16u);
    *OutSeed4 = Seed4;
    *OutSeed5 = Seed5;
}

static
uint32_t
PhWasmSolveChm01Internal(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t HashFunctionId,
    _In_ uint32_t Flags,
    _In_ uint32_t MaxSolveAttempts,
    _In_ uint64_t RngSeed,
    _In_ uint32_t OverrideBank1Elements,
    _In_ uint32_t OverrideBank2Elements,
    _In_opt_ const uint32_t *PinnedSeeds,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    )
{
    uint32_t BaseHeapMark;
    uint32_t ScratchHeapMark;
    uint32_t EffectiveFlags;
    uint32_t UsingFastRange;
    uint32_t UsingBipartite;
    uint32_t UsingCacheSkew;
    uint32_t UsingAssigned16;
    uint32_t NumberOfEdges;
    uint32_t NumberOfVertices;
    uint32_t Bank1Elements;
    uint32_t Bank2Elements;
    uint32_t HashShift;
    uint32_t HashMask;
    uint32_t IndexMask;
    uint32_t AssignedBytes;
    uint32_t TableBytes;
    uint64_t TotalVertices64;
    uint64_t TableBytes64;
    uint64_t DownsizeBitmap;
    PH_WASM_TABLE_DESCRIPTOR *Table;
    void *TableData;
    uint32_t *WorkKeys32;
    uint32_t *SortBuf;
    uint32_t *SortScratch;
    uint32_t *XorEdge;
    uint32_t *EdgeEndpointXor;
    uint32_t *Degree;
    uint32_t *Queue;
    uint32_t *PeelEdge;
    uint32_t *PeelVertex;
    uint8_t *Visited;
    uint32_t *AssignedTemp;
    uint64_t Rng;
    uint32_t Attempt;
    uint32_t AttemptLimit;
    uint32_t Status;
    uint32_t Index;
    uint32_t Seed1;
    uint32_t Seed2;
    uint32_t Seed3;
    uint32_t Seed4;
    uint32_t Seed5;
    uint32_t SelfLoop;
    uint32_t V1;
    uint32_t V2;
    uint32_t QueueHead;
    uint32_t QueueTail;
    uint32_t PeeledCount;
    uint32_t CurrentV;
    uint32_t EdgeIdx;
    uint32_t OtherV;
    uint32_t AssignedValue;
    uint32_t PinnedShift1;
    uint64_t BankCap64;
    uint16_t *Out16;

    if (OutTable == NULL) {
        return PhWasmStatusInvalidArg;
    }
    *OutTable = NULL;

    if (Keys == NULL || NumberOfKeys == 0u ||
        NumberOfKeys > PH_WASM_MAX_KEYS ||
        (KeySizeInBytes != 4u && KeySizeInBytes != 8u)) {
        return PhWasmStatusInvalidArg;
    }
    if (HashFunctionId < PhWasmHashMultiplyShiftR ||
        HashFunctionId > PhWasmHashMultiplyXorShiftMultiplyRX) {
        return PhWasmStatusUnsupportedHash;
    }

    EffectiveFlags = Flags;
    UsingCacheSkew = ((EffectiveFlags & PH_WASM_FLAG_CACHE_SKEW) != 0u);
    if (UsingCacheSkew) {
        EffectiveFlags |= PH_WASM_FLAG_FASTRANGE;
    }
    UsingFastRange = ((EffectiveFlags & PH_WASM_FLAG_FASTRANGE) != 0u);
    if (UsingFastRange) {
        EffectiveFlags |= PH_WASM_FLAG_BIPARTITE;
    }
    UsingBipartite = ((EffectiveFlags & PH_WASM_FLAG_BIPARTITE) != 0u);

    if (UsingFastRange) {
        UsingAssigned16 = (NumberOfKeys <= 65536u) ? 1u : 0u;
        if (OverrideBank1Elements != 0u || OverrideBank2Elements != 0u) {
            if (OverrideBank1Elements == 0u ||
                OverrideBank2Elements == 0u ||
                OverrideBank1Elements < NumberOfKeys ||
                OverrideBank2Elements < NumberOfKeys) {
                return PhWasmStatusInvalidArg;
            }
            TotalVertices64 = (uint64_t)OverrideBank1Elements +
                              (uint64_t)OverrideBank2Elements;
            if (TotalVertices64 > 0x3FFFFFFFULL) {
                return PhWasmStatusInvalidArg;
            }
            Bank1Elements = OverrideBank1Elements;
            Bank2Elements = OverrideBank2Elements;
        } else {
            Bank1Elements = PhWasmComputeInitialFastRangeHalf(NumberOfKeys);
            if (UsingAssigned16) {
                Bank1Elements = PhWasmAlignUp32(Bank1Elements, 32u);
            }
            Bank2Elements = Bank1Elements;
            if (UsingCacheSkew) {
                Bank1Elements = PhWasmSkewBank(Bank1Elements, UsingAssigned16);
            }
        }
        NumberOfEdges = NumberOfKeys;
        NumberOfVertices = Bank1Elements + Bank2Elements;
        HashShift = 0u;
        HashMask = 0u;
        IndexMask = UsingAssigned16 ? 0x0000FFFFu : 0xFFFFFFFFu;
    } else {
        if (OverrideBank1Elements != 0u || OverrideBank2Elements != 0u) {
            if (UsingBipartite) {
                if (OverrideBank1Elements < 8u ||
                    OverrideBank1Elements != OverrideBank2Elements ||
                    OverrideBank1Elements < NumberOfKeys ||
                    OverrideBank1Elements > 0x40000000u ||
                    (OverrideBank1Elements & (OverrideBank1Elements - 1u)) != 0u) {
                    return PhWasmStatusInvalidArg;
                }
                NumberOfEdges = OverrideBank1Elements;
            } else {
                if (OverrideBank2Elements != 0u ||
                    OverrideBank1Elements < 16u ||
                    (OverrideBank1Elements >> 1u) < NumberOfKeys ||
                    OverrideBank1Elements > 0x80000000u ||
                    (OverrideBank1Elements & (OverrideBank1Elements - 1u)) != 0u) {
                    return PhWasmStatusInvalidArg;
                }
                NumberOfEdges = OverrideBank1Elements >> 1u;
            }
        } else {
            NumberOfEdges = (NumberOfKeys < 8u)
                ? 8u
                : PhWasmRoundUpPowerOfTwo32(NumberOfKeys);
        }
        if (NumberOfEdges == 0u || NumberOfEdges > 0x40000000u) {
            return PhWasmStatusInvalidArg;
        }
        NumberOfVertices = NumberOfEdges << 1u;
        UsingAssigned16 = ((NumberOfVertices - 1u) <= 0xFFFFu &&
                           NumberOfEdges <= 0x8000u &&
                           NumberOfKeys <= 0x7FFFu) ? 1u : 0u;
        if (UsingBipartite) {
            Bank1Elements = NumberOfVertices >> 1u;
            Bank2Elements = Bank1Elements;
            HashShift = 32u - PhWasmCtz32(Bank1Elements);
            HashMask = Bank1Elements - 1u;
        } else {
            Bank1Elements = NumberOfVertices;
            Bank2Elements = 0u;
            HashShift = 32u - PhWasmCtz32(NumberOfVertices);
            HashMask = NumberOfVertices - 1u;
        }
        IndexMask = NumberOfEdges - 1u;
        if (PinnedSeeds != NULL &&
            HashFunctionId != PhWasmHashMultiplyShiftR) {
            PinnedShift1 = PinnedSeeds[2] & 0x1Fu;
            BankCap64 = (uint64_t)HashMask + 1ULL;
            if (PinnedShift1 == 0u ||
                (1ULL << (32u - PinnedShift1)) > BankCap64) {
                return PhWasmStatusInvalidArg;
            }
        }
    }

    if (UsingAssigned16) {
        EffectiveFlags |= PH_WASM_FLAG_ASSIGNED16;
        AssignedBytes = 2u;
    } else {
        EffectiveFlags &= ~PH_WASM_FLAG_ASSIGNED16;
        AssignedBytes = 4u;
    }

    TableBytes64 = (uint64_t)NumberOfVertices * (uint64_t)AssignedBytes;
    if (TableBytes64 > (uint64_t)UINT32_MAX) {
        return PhWasmStatusInvalidArg;
    }
    TableBytes = (uint32_t)TableBytes64;
    BaseHeapMark = PhWasmGetHeapMark();

    //
    // Allocate persistent table descriptor and table payload BEFORE scratch so
    // rewinding to ScratchHeapMark reclaims all solver workspaces cleanly.
    //
    Table = (PH_WASM_TABLE_DESCRIPTOR *)PhWasmAlloc(
        sizeof(PH_WASM_TABLE_DESCRIPTOR),
        16u
    );
    TableData = PhWasmAlloc(TableBytes, 16u);
    if (Table == NULL || TableData == NULL) {
        PhWasmRewindHeap(BaseHeapMark);
        return PhWasmStatusOutOfMemory;
    }

    ScratchHeapMark = PhWasmGetHeapMark();
    WorkKeys32 = (uint32_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint32_t), 8u);
    if (WorkKeys32 == NULL) {
        PhWasmRewindHeap(BaseHeapMark);
        return PhWasmStatusOutOfMemory;
    }

    DownsizeBitmap = 0ULL;
    if (KeySizeInBytes == 8u) {
        EffectiveFlags |= PH_WASM_FLAG_KEYS_64BIT | PH_WASM_FLAG_KEYS_DOWNSIZED;
        Status = PhWasmFindDownsizeBitmap64(
            (const uint64_t *)Keys,
            NumberOfKeys,
            UsingBipartite ? 0u : 1u,
            RngSeed,
            WorkKeys32,
            &DownsizeBitmap
        );
        if (Status != PhWasmStatusOk) {
            PhWasmRewindHeap(BaseHeapMark);
            return Status;
        }
    } else {
        EffectiveFlags &= ~(PH_WASM_FLAG_KEYS_64BIT | PH_WASM_FLAG_KEYS_DOWNSIZED);
        PhWasmCopyMemory(WorkKeys32, Keys, (size_t)NumberOfKeys * sizeof(uint32_t));
        SortBuf = (uint32_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint32_t), 8u);
        SortScratch = (uint32_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint32_t), 8u);
        if (SortBuf == NULL || SortScratch == NULL) {
            PhWasmRewindHeap(BaseHeapMark);
            return PhWasmStatusOutOfMemory;
        }
        for (Index = 0u; Index < NumberOfKeys; Index++) {
            if (!UsingBipartite && WorkKeys32[Index] == 0u) {
                PhWasmRewindHeap(BaseHeapMark);
                return PhWasmStatusZeroKeyUnsupported;
            }
            SortBuf[Index] = WorkKeys32[Index];
        }
        PhWasmRadixSort32(SortBuf, NumberOfKeys, SortScratch);
        for (Index = 1u; Index < NumberOfKeys; Index++) {
            if (SortBuf[Index] == SortBuf[Index - 1u]) {
                PhWasmRewindHeap(BaseHeapMark);
                return PhWasmStatusDuplicateKeys;
            }
        }
    }

    XorEdge = (uint32_t *)PhWasmAlloc(NumberOfVertices * sizeof(uint32_t), 8u);
    EdgeEndpointXor = (uint32_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint32_t), 8u);
    Degree = (uint32_t *)PhWasmAlloc(NumberOfVertices * sizeof(uint32_t), 8u);
    Queue = (uint32_t *)PhWasmAlloc(NumberOfVertices * sizeof(uint32_t), 8u);
    PeelEdge = (uint32_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint32_t), 8u);
    PeelVertex = (uint32_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint32_t), 8u);
    Visited = (uint8_t *)PhWasmAlloc(NumberOfVertices, 8u);
    AssignedTemp = (uint32_t *)PhWasmAlloc(NumberOfVertices * sizeof(uint32_t), 8u);

    if (!XorEdge || !EdgeEndpointXor || !Degree || !Queue ||
        !PeelEdge || !PeelVertex || !Visited || !AssignedTemp) {
        PhWasmRewindHeap(BaseHeapMark);
        return PhWasmStatusOutOfMemory;
    }

    AttemptLimit = (PinnedSeeds != NULL)
        ? 1u
        : ((MaxSolveAttempts == 0u) ? 256u : MaxSolveAttempts);
    Rng = (RngSeed == 0ULL) ? 0x123456789ABCDEF0ULL : RngSeed;

    for (Attempt = 0u; Attempt < AttemptLimit; Attempt++) {
        if (PinnedSeeds != NULL) {
            Seed1 = PinnedSeeds[0];
            Seed2 = PinnedSeeds[1];
            Seed3 = PinnedSeeds[2];
            Seed4 = PinnedSeeds[3];
            Seed5 = PinnedSeeds[4];
        } else {
            PhWasmDrawChm01Seeds(
                &Rng,
                HashFunctionId,
                EffectiveFlags,
                HashShift,
                Attempt,
                &Seed1,
                &Seed2,
                &Seed3,
                &Seed4,
                &Seed5
            );
        }

        PhWasmZeroMemory(XorEdge, (size_t)NumberOfVertices * sizeof(uint32_t));
        PhWasmZeroMemory(Degree, (size_t)NumberOfVertices * sizeof(uint32_t));

        SelfLoop = 0u;
        for (Index = 0u; Index < NumberOfKeys; Index++) {
            PhWasmChm01VerticesForHash(
                HashFunctionId,
                EffectiveFlags,
                WorkKeys32[Index],
                Seed1,
                Seed2,
                Seed3,
                Seed4,
                Seed5,
                HashMask,
                Bank1Elements,
                Bank2Elements,
                &V1,
                &V2
            );
            if (PH_WASM_UNLIKELY(
                    V1 >= NumberOfVertices || V2 >= NumberOfVertices)) {
                PhWasmRewindHeap(BaseHeapMark);
                return PhWasmStatusInvalidArg;
            }
            if (PH_WASM_UNLIKELY(V1 == V2)) {
                SelfLoop = 1u;
                break;
            }

            EdgeEndpointXor[Index] = V1 ^ V2;
            XorEdge[V1] ^= Index;
            Degree[V1]++;
            XorEdge[V2] ^= Index;
            Degree[V2]++;
        }

        if (SelfLoop) {
            continue;
        }

        QueueHead = 0u;
        QueueTail = 0u;
        for (Index = 0u; Index < NumberOfVertices; Index++) {
            if (Degree[Index] == 1u) {
                Queue[QueueTail++] = Index;
            }
        }

        PeeledCount = 0u;
        while (QueueHead < QueueTail) {
            CurrentV = Queue[QueueHead++];
            if (Degree[CurrentV] != 1u) {
                continue;
            }
            EdgeIdx = XorEdge[CurrentV];
            OtherV = EdgeEndpointXor[EdgeIdx] ^ CurrentV;
            PeelEdge[PeeledCount] = EdgeIdx;
            PeelVertex[PeeledCount] = CurrentV;
            PeeledCount++;
            Degree[CurrentV] = 0u;
            XorEdge[OtherV] ^= EdgeIdx;
            Degree[OtherV]--;
            if (Degree[OtherV] == 1u) {
                Queue[QueueTail++] = OtherV;
            }
        }

        if (PeeledCount != NumberOfKeys) {
            continue;
        }

        //
        // Graph is acyclic. Assign vertex values in reverse peel order.
        //
        PhWasmZeroMemory(Visited, NumberOfVertices);
        PhWasmZeroMemory(AssignedTemp, (size_t)NumberOfVertices * sizeof(uint32_t));
        for (Index = NumberOfKeys; Index > 0u; Index--) {
            EdgeIdx = PeelEdge[Index - 1u];
            CurrentV = PeelVertex[Index - 1u];
            OtherV = EdgeEndpointXor[EdgeIdx] ^ CurrentV;
            if (!Visited[OtherV]) {
                AssignedTemp[OtherV] = 0u;
                Visited[OtherV] = 1u;
            }
            AssignedValue = (EdgeIdx - AssignedTemp[OtherV]) & IndexMask;
            AssignedTemp[CurrentV] = AssignedValue;
            Visited[CurrentV] = 1u;
        }

        if (UsingAssigned16) {
            Out16 = (uint16_t *)TableData;
            for (Index = 0u; Index < NumberOfVertices; Index++) {
                Out16[Index] = (uint16_t)AssignedTemp[Index];
            }
        } else {
            PhWasmCopyMemory(
                TableData,
                AssignedTemp,
                (size_t)NumberOfVertices * sizeof(uint32_t)
            );
        }

        PhWasmZeroMemory(Table, sizeof(*Table));
        Table->AlgorithmId = PhWasmAlgorithmChm01;
        Table->HashFunctionId = HashFunctionId;
        Table->Flags = EffectiveFlags & ~0x80000000u;
        Table->KeySizeInBytes = 4u;
        Table->OriginalKeySizeInBytes = KeySizeInBytes;
        Table->AssignedElementSizeInBytes = AssignedBytes;
        Table->NumberOfKeys = NumberOfKeys;
        Table->NumberOfTableElements = NumberOfVertices;
        Table->Bank1Elements = Bank1Elements;
        Table->Bank2Elements = Bank2Elements;
        Table->HashMask = HashMask;
        Table->IndexMask = IndexMask;
        Table->Seed1 = Seed1;
        Table->Seed2 = Seed2;
        Table->Seed3 = Seed3;
        Table->Seed4 = Seed4;
        Table->Seed5 = Seed5;
        Table->SolveAttempts = Attempt + 1u;
        Table->DownsizeBitmap = DownsizeBitmap;
        Table->TableDataByteOffset = PhWasmByteOffsetFromPointer(TableData);
        Table->RemapDataByteOffset = 0u;
        Table->TableBytes = TableBytes;
        Table->BitsPerKeyX100 = (uint32_t)(
            ((uint64_t)TableBytes * 800ULL + (NumberOfKeys / 2u)) / NumberOfKeys
        );

        PhWasmRewindHeap(ScratchHeapMark);
        *OutTable = Table;
        return PhWasmStatusOk;
    }

    PhWasmRewindHeap(BaseHeapMark);
    return PhWasmStatusSolveFailed;
}

uint32_t
PhWasmSolveChm01(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t HashFunctionId,
    _In_ uint32_t Flags,
    _In_ uint32_t MaxSolveAttempts,
    _In_ uint64_t RngSeed,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    )
{
    return PhWasmSolveChm01Internal(
        Keys,
        NumberOfKeys,
        KeySizeInBytes,
        HashFunctionId,
        Flags,
        MaxSolveAttempts,
        RngSeed,
        0u,
        0u,
        NULL,
        OutTable
    );
}

uint32_t
PhWasmBuildChm01FromSeeds(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t HashFunctionId,
    _In_ uint32_t Flags,
    _In_ uint32_t Seed1,
    _In_ uint32_t Seed2,
    _In_ uint32_t Seed3,
    _In_ uint32_t Seed4,
    _In_ uint32_t Seed5,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    )
{
    uint32_t PinnedSeeds[5];

    PinnedSeeds[0] = Seed1;
    PinnedSeeds[1] = Seed2;
    PinnedSeeds[2] = Seed3;
    PinnedSeeds[3] = Seed4;
    PinnedSeeds[4] = Seed5;

    return PhWasmSolveChm01Internal(
        Keys,
        NumberOfKeys,
        KeySizeInBytes,
        HashFunctionId,
        Flags,
        1u,
        0ULL,
        0u,
        0u,
        PinnedSeeds,
        OutTable
    );
}

uint32_t
PhWasmBuildChm01FromSeedsEx(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t HashFunctionId,
    _In_ uint32_t Flags,
    _In_ uint32_t Bank1Elements,
    _In_ uint32_t Bank2Elements,
    _In_ uint32_t Seed1,
    _In_ uint32_t Seed2,
    _In_ uint32_t Seed3,
    _In_ uint32_t Seed4,
    _In_ uint32_t Seed5,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    )
{
    uint32_t PinnedSeeds[5];

    PinnedSeeds[0] = Seed1;
    PinnedSeeds[1] = Seed2;
    PinnedSeeds[2] = Seed3;
    PinnedSeeds[3] = Seed4;
    PinnedSeeds[4] = Seed5;

    return PhWasmSolveChm01Internal(
        Keys,
        NumberOfKeys,
        KeySizeInBytes,
        HashFunctionId,
        Flags,
        1u,
        0ULL,
        Bank1Elements,
        Bank2Elements,
        PinnedSeeds,
        OutTable
    );
}

//
// CompactPilot (PilotMphf) hash math and single-worker solver (exact parity
// with PilotMphfHash.h and PilotMphf.cpp).
//

PH_WASM_INLINE
uint64_t
PhWasmPilotCoeff64(
    _In_ uint8_t Pilot
    )
{
    uint64_t Value;

    Value = ((uint64_t)Pilot + 1ULL) * 0x9E3779B97F4A7C15ULL;
    Value = (Value ^ (Value >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    return Value | 1ULL;
}

static uint64_t PhWasmPilotCoeffTable[256];
static uint32_t PhWasmPilotCoeffsReady = 0u;

static
void
PhWasmEnsurePilotCoeffs(
    void
    )
{
    uint32_t Index;

    if (!PhWasmPilotCoeffsReady) {
        for (Index = 0u; Index < 256u; Index++) {
            PhWasmPilotCoeffTable[Index] = PhWasmPilotCoeff64((uint8_t)Index);
        }
        PhWasmPilotCoeffsReady = 1u;
    }
}

PH_WASM_INLINE
uint32_t
PhWasmPilotHashSlotWithCoeff(
    _In_ uint64_t Hx,
    _In_ uint64_t Coeff,
    _In_ uint32_t SlotsPerPart
    )
{
    uint64_t Lo;
    uint64_t Hi;
    uint64_t Fold;
    uint32_t Mix32;
#if defined(__SIZEOF_INT128__) && !defined(__wasm__)
    __uint128_t Prod;

    Prod = (__uint128_t)(Hx ^ Coeff) * (__uint128_t)Coeff;
    Lo = (uint64_t)Prod;
    Hi = (uint64_t)(Prod >> 64u);
#else
    uint64_t ValA;
    uint64_t A0;
    uint64_t A1;
    uint64_t B0;
    uint64_t B1;
    uint64_t P00;
    uint64_t P01;
    uint64_t P10;
    uint64_t P11;
    uint64_t Mid;

    ValA = Hx ^ Coeff;
    A0 = (uint32_t)ValA;
    A1 = ValA >> 32u;
    B0 = (uint32_t)Coeff;
    B1 = Coeff >> 32u;
    P00 = A0 * B0;
    P01 = A0 * B1;
    P10 = A1 * B0;
    P11 = A1 * B1;
    Mid = (P00 >> 32u) + (uint32_t)P01 + (uint32_t)P10;
    Lo = (P00 & 0xFFFFFFFFULL) | (Mid << 32u);
    Hi = P11 + (P01 >> 32u) + (P10 >> 32u) + (Mid >> 32u);
#endif
    Fold = Lo ^ Hi;
    Mix32 = (uint32_t)(Fold >> 32u) ^ (uint32_t)Fold;
    return (uint32_t)(((uint64_t)Mix32 * (uint64_t)SlotsPerPart) >> 32u);
}

PH_WASM_INLINE
uint32_t
PhWasmPilotExtractPartAndBucket(
    _In_ uint64_t Hx,
    _In_ uint32_t NumParts,
    _In_ uint32_t BucketsPerPart,
    _Out_ uint32_t *OutPart
    )
{
    uint64_t Top;
    uint64_t Product;
    uint32_t Rem;
    uint32_t Sq;
    uint32_t Skew;

    Top = Hx >> 32u;
    Product = (NumParts <= 1u) ? Top : (Top * (uint64_t)NumParts);
    Rem = (uint32_t)Product;
    Sq = (uint32_t)(((uint64_t)Rem * (uint64_t)Rem) >> 32u);
    Skew = Sq - (Sq >> 2u) + (Rem >> 2u);
    *OutPart = (uint32_t)(Product >> 32u);
    return (uint32_t)(((uint64_t)Skew * (uint64_t)BucketsPerPart) >> 32u);
}

static
void
PhWasmPilotComputeDimensions(
    _In_ uint32_t NumberOfKeys,
    _Out_ uint32_t *OutNumParts,
    _Out_ uint32_t *OutBucketsPerPart,
    _Out_ uint32_t *OutSlotsPerPart
    )
{
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;
    uint64_t DenomBuckets;
    uint64_t DenomSlots;
    uint64_t RawSlots;

    if (NumberOfKeys < PH_WASM_PILOT_MULTI_SHARD_KEYS) {
        NumParts = 1u;
    } else {
        NumParts = NumberOfKeys / PH_WASM_PILOT_TARGET_SHARD_KEYS;
        if (NumParts == 0u) {
            NumParts = 1u;
        }
    }

    if (NumberOfKeys < 64u) {
        BucketsPerPart = (NumberOfKeys == 0u) ? 1u : NumberOfKeys;
        SlotsPerPart = NumberOfKeys + 8u;
    } else if (NumberOfKeys < PH_WASM_PILOT_MULTI_SHARD_KEYS) {
        BucketsPerPart = (uint32_t)(((uint64_t)NumberOfKeys * 10ULL + 35ULL) / 36ULL);
        SlotsPerPart = (uint32_t)(((uint64_t)NumberOfKeys * 1000ULL + 989ULL) / 990ULL);
        if (SlotsPerPart <= NumberOfKeys + 1u) {
            SlotsPerPart = NumberOfKeys + 2u;
        }
    } else {
        DenomBuckets = 364ULL * (uint64_t)NumParts;
        BucketsPerPart = (uint32_t)(
            ((uint64_t)NumberOfKeys * 100ULL + DenomBuckets - 1ULL) / DenomBuckets
        );
        DenomSlots = 986ULL * (uint64_t)NumParts;
        RawSlots = ((uint64_t)NumberOfKeys * 1000ULL + DenomSlots - 1ULL) / DenomSlots;
        RawSlots = (RawSlots + 63ULL) & ~63ULL;
        SlotsPerPart = (uint32_t)RawSlots;
    }

    *OutNumParts = NumParts;
    *OutBucketsPerPart = BucketsPerPart;
    *OutSlotsPerPart = SlotsPerPart;
}

static
uint32_t
PhWasmPilotPlacePart(
    _In_ const uint64_t *PartHx,
    _In_ uint32_t PartKeyCount,
    _In_ uint32_t PartIndex,
    _In_ uint32_t NumParts,
    _In_ uint32_t BucketsPerPart,
    _In_ uint32_t SlotsPerPart,
    _In_ uint64_t GlobalSeed,
    _Out_writes_(BucketsPerPart) uint8_t *PartPilots,
    _Out_writes_((SlotsPerPart + 63u) / 64u) uint64_t *OccupiedWords,
    _Out_writes_(SlotsPerPart) uint32_t *SlotOwner,
    _Out_writes_(PartKeyCount) uint64_t *SortedHx,
    _Out_writes_(BucketsPerPart + 1u) uint32_t *BucketOffsets,
    _Out_writes_(BucketsPerPart + 1u) uint32_t *BucketCursor,
    _Out_writes_(BucketsPerPart) uint32_t *SortedBuckets,
    _Out_writes_(BucketsPerPart + 1u) uint32_t *EvictQueue,
    _Out_writes_(BucketsPerPart) uint8_t *BucketPlaced
    )
{
    uint32_t SizeHist[PH_WASM_PILOT_MAX_BUCKET_KEYS + 2u];
    uint32_t SizeOffsets[PH_WASM_PILOT_MAX_BUCKET_KEYS + 2u];
    uint32_t CandSlots[PH_WASM_PILOT_MAX_BUCKET_KEYS];
    uint32_t BestSlots[PH_WASM_PILOT_MAX_BUCKET_KEYS];
    uint32_t EvictOwners[PH_WASM_PILOT_MAX_BUCKET_KEYS];
    uint32_t TabuRing[8];
    uint32_t TabuPos;
    uint32_t OccupiedWordCount;
    uint32_t Index;
    uint32_t DummyPart;
    uint32_t Bucket;
    uint32_t Running;
    uint32_t Size;
    uint32_t MaxBucketSize;
    uint32_t NonEmptyBuckets;
    uint32_t OrderIndex;
    uint32_t QueueHead;
    uint32_t QueueTail;
    uint32_t QueueCap;
    uint32_t Evictions;
    uint32_t MaxEvictions;
    uint32_t Begin;
    uint32_t End;
    uint32_t StartPilot;
    uint32_t Step;
    uint8_t Pilot;
    uint64_t Coeff;
    uint32_t Slot;
    uint32_t Prev;
    uint32_t Placed;
    uint32_t BestWeight;
    uint8_t BestPilot;
    uint32_t BestFound;
    uint32_t Penalty;
    uint32_t Owner;
    uint32_t OwnerSize;
    uint32_t TabuHit;
    uint32_t TabuIdx;
    uint32_t EvictCount;
    uint32_t OwnerBegin;
    uint32_t OwnerEnd;
    uint8_t OldPilot;
    uint64_t OldCoeff;
    uint32_t OldSlot;
    uint64_t RngState;

    OccupiedWordCount = (SlotsPerPart + 63u) >> 6u;
    PhWasmZeroMemory(PartPilots, BucketsPerPart);
    PhWasmZeroMemory(OccupiedWords, (size_t)OccupiedWordCount * sizeof(uint64_t));
    PhWasmZeroMemory(BucketOffsets, (size_t)(BucketsPerPart + 1u) * sizeof(uint32_t));
    PhWasmZeroMemory(BucketPlaced, BucketsPerPart);
    for (Index = 0u; Index < SlotsPerPart; Index++) {
        SlotOwner[Index] = 0xFFFFFFFFu;
    }

    for (Index = 0u; Index < PartKeyCount; Index++) {
        Bucket = PhWasmPilotExtractPartAndBucket(
            PartHx[Index],
            NumParts,
            BucketsPerPart,
            &DummyPart
        );
        BucketOffsets[Bucket + 1u]++;
    }

    MaxBucketSize = 0u;
    for (Bucket = 0u; Bucket < BucketsPerPart; Bucket++) {
        Size = BucketOffsets[Bucket + 1u];
        if (Size > PH_WASM_PILOT_MAX_BUCKET_KEYS) {
            return PhWasmStatusSolveFailed;
        }
        if (Size > MaxBucketSize) {
            MaxBucketSize = Size;
        }
        BucketOffsets[Bucket + 1u] += BucketOffsets[Bucket];
        BucketCursor[Bucket] = BucketOffsets[Bucket];
    }

    for (Index = 0u; Index < PartKeyCount; Index++) {
        Bucket = PhWasmPilotExtractPartAndBucket(
            PartHx[Index],
            NumParts,
            BucketsPerPart,
            &DummyPart
        );
        SortedHx[BucketCursor[Bucket]++] = PartHx[Index];
    }

    //
    // Check intra-bucket hash collisions / duplicate keys and histogram sizes.
    //
    PhWasmZeroMemory(SizeHist, sizeof(SizeHist));
    NonEmptyBuckets = 0u;
    for (Bucket = 0u; Bucket < BucketsPerPart; Bucket++) {
        Begin = BucketOffsets[Bucket];
        End = BucketOffsets[Bucket + 1u];
        Size = End - Begin;
        if (Size == 0u) {
            continue;
        }
        for (Index = Begin; Index < End; Index++) {
            for (Prev = Begin; Prev < Index; Prev++) {
                if (SortedHx[Index] == SortedHx[Prev]) {
                    return PhWasmStatusDuplicateKeys;
                }
            }
        }
        SizeHist[Size]++;
        NonEmptyBuckets++;
    }

    Running = 0u;
    for (Size = MaxBucketSize; Size >= 1u; Size--) {
        SizeOffsets[Size] = Running;
        Running += SizeHist[Size];
    }
    for (Bucket = 0u; Bucket < BucketsPerPart; Bucket++) {
        Size = BucketOffsets[Bucket + 1u] - BucketOffsets[Bucket];
        if (Size > 0u) {
            SortedBuckets[SizeOffsets[Size]++] = Bucket;
        }
    }

    for (TabuIdx = 0u; TabuIdx < 8u; TabuIdx++) {
        TabuRing[TabuIdx] = 0xFFFFFFFFu;
    }
    TabuPos = 0u;
    QueueCap = BucketsPerPart + 1u;
    MaxEvictions = BucketsPerPart * 4u;
    if (MaxEvictions < 2048u) {
        MaxEvictions = 2048u;
    }
    if (MaxEvictions > 24576u) {
        MaxEvictions = 24576u;
    }
    Evictions = 0u;
    RngState = GlobalSeed ^ ((uint64_t)(PartIndex + 1u) * 0x9E3779B97F4A7C15ULL);

    for (OrderIndex = 0u; OrderIndex < NonEmptyBuckets; OrderIndex++) {
        QueueHead = 0u;
        QueueTail = 0u;
        EvictQueue[QueueTail++] = SortedBuckets[OrderIndex];

        while (QueueHead != QueueTail) {
            Bucket = EvictQueue[QueueHead];
            QueueHead = (QueueHead + 1u) % QueueCap;
            if (BucketPlaced[Bucket]) {
                continue;
            }

            Begin = BucketOffsets[Bucket];
            End = BucketOffsets[Bucket + 1u];
            Size = End - Begin;
            StartPilot = (uint32_t)(
                PhWasmSplitMix64(RngState ^ ((uint64_t)Bucket * 0xBF58476D1CE4E5B9ULL)) & 0xFFULL
            );

            Placed = 0u;
            for (Step = 0u; Step < 256u; Step++) {
                Pilot = (uint8_t)(StartPilot + Step);
                Coeff = PhWasmPilotCoeffTable[Pilot];
                for (Index = 0u; Index < Size; Index++) {
                    Slot = PhWasmPilotHashSlotWithCoeff(
                        SortedHx[Begin + Index],
                        Coeff,
                        SlotsPerPart
                    );
                    if ((OccupiedWords[Slot >> 6u] & (1ULL << (Slot & 63u))) != 0ULL) {
                        break;
                    }
                    for (Prev = 0u; Prev < Index; Prev++) {
                        if (CandSlots[Prev] == Slot) {
                            break;
                        }
                    }
                    if (Prev != Index) {
                        break;
                    }
                    CandSlots[Index] = Slot;
                }
                if (Index == Size) {
                    for (Index = 0u; Index < Size; Index++) {
                        Slot = CandSlots[Index];
                        OccupiedWords[Slot >> 6u] |= (1ULL << (Slot & 63u));
                        SlotOwner[Slot] = Bucket;
                    }
                    PartPilots[Bucket] = Pilot;
                    BucketPlaced[Bucket] = 1u;
                    Placed = 1u;
                    break;
                }
            }

            if (Placed) {
                continue;
            }

            //
            // Bounded cuckoo eviction with 8-bucket tabu ring and quadratic
            // bucket-size eviction cost.
            //
            if (Evictions >= MaxEvictions) {
                return PhWasmStatusSolveFailed;
            }
            Evictions++;
            TabuRing[TabuPos & 7u] = Bucket;
            TabuPos++;

            StartPilot = (uint32_t)(PhWasmNextRandom64(&RngState) & 0xFFULL);
            BestWeight = 0xFFFFFFFFu;
            BestPilot = 0u;
            BestFound = 0u;

            for (Step = 0u; Step < 256u; Step++) {
                Pilot = (uint8_t)(StartPilot + Step);
                Coeff = PhWasmPilotCoeffTable[Pilot];
                Penalty = 0u;
                TabuHit = 0u;

                for (Index = 0u; Index < Size; Index++) {
                    Slot = PhWasmPilotHashSlotWithCoeff(
                        SortedHx[Begin + Index],
                        Coeff,
                        SlotsPerPart
                    );
                    for (Prev = 0u; Prev < Index; Prev++) {
                        if (CandSlots[Prev] == Slot) {
                            TabuHit = 1u;
                            break;
                        }
                    }
                    if (TabuHit) {
                        break;
                    }
                    CandSlots[Index] = Slot;
                    if ((OccupiedWords[Slot >> 6u] & (1ULL << (Slot & 63u))) != 0ULL) {
                        Owner = SlotOwner[Slot];
                        for (TabuIdx = 0u; TabuIdx < 8u; TabuIdx++) {
                            if (TabuRing[TabuIdx] == Owner) {
                                TabuHit = 1u;
                                break;
                            }
                        }
                        if (TabuHit) {
                            break;
                        }
                        OwnerSize = BucketOffsets[Owner + 1u] - BucketOffsets[Owner];
                        Penalty += OwnerSize * OwnerSize;
                    }
                }

                if (!TabuHit && Penalty < BestWeight) {
                    BestWeight = Penalty;
                    BestPilot = Pilot;
                    BestFound = 1u;
                    for (Index = 0u; Index < Size; Index++) {
                        BestSlots[Index] = CandSlots[Index];
                    }
                    if (Penalty == 1u) {
                        break;
                    }
                }
            }

            if (!BestFound) {
                return PhWasmStatusSolveFailed;
            }

            //
            // Evict conflicting owner buckets and claim BestSlots for Bucket.
            //
            EvictCount = 0u;
            for (Index = 0u; Index < Size; Index++) {
                Slot = BestSlots[Index];
                if ((OccupiedWords[Slot >> 6u] & (1ULL << (Slot & 63u))) != 0ULL) {
                    Owner = SlotOwner[Slot];
                    if (Owner != 0xFFFFFFFFu && BucketPlaced[Owner]) {
                        BucketPlaced[Owner] = 0u;
                        EvictOwners[EvictCount++] = Owner;
                        OldPilot = PartPilots[Owner];
                        OldCoeff = PhWasmPilotCoeffTable[OldPilot];
                        OwnerBegin = BucketOffsets[Owner];
                        OwnerEnd = BucketOffsets[Owner + 1u];
                        for (Prev = OwnerBegin; Prev < OwnerEnd; Prev++) {
                            OldSlot = PhWasmPilotHashSlotWithCoeff(
                                SortedHx[Prev],
                                OldCoeff,
                                SlotsPerPart
                            );
                            OccupiedWords[OldSlot >> 6u] &= ~(1ULL << (OldSlot & 63u));
                            SlotOwner[OldSlot] = 0xFFFFFFFFu;
                        }
                    }
                }
            }

            for (Index = 0u; Index < Size; Index++) {
                Slot = BestSlots[Index];
                OccupiedWords[Slot >> 6u] |= (1ULL << (Slot & 63u));
                SlotOwner[Slot] = Bucket;
            }
            PartPilots[Bucket] = BestPilot;
            BucketPlaced[Bucket] = 1u;

            for (Index = 0u; Index < EvictCount; Index++) {
                EvictQueue[QueueTail] = EvictOwners[Index];
                QueueTail = (QueueTail + 1u) % QueueCap;
            }
        }
    }

    return PhWasmStatusOk;
}

uint32_t
PhWasmSolveCompactPilot(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t MaxSolveAttempts,
    _In_ uint64_t BaseSeed,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    )
{
    uint32_t BaseHeapMark;
    uint32_t ScratchHeapMark;
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;
    uint32_t TotalBuckets;
    uint32_t TotalSlots;
    uint32_t RemapCount;
    uint32_t PilotsPaddedBytes;
    uint32_t RemapBytes;
    uint32_t TableBytes;
    PH_WASM_TABLE_DESCRIPTOR *Table;
    uint8_t *Pilots;
    uint32_t *Remap;
    uint64_t *AllHx;
    uint32_t *PartCounts;
    uint32_t *PartOffsets;
    uint32_t *PartCursor;
    uint64_t *GlobalOccupied;
    uint32_t PartWords;
    uint32_t *SlotOwner;
    uint64_t *SortedHx;
    uint32_t *BucketOffsets;
    uint32_t *BucketCursor;
    uint32_t *SortedBuckets;
    uint32_t *EvictQueue;
    uint8_t *BucketPlaced;
    const uint32_t *Keys32;
    const uint64_t *Keys64;
    uint32_t Attempt;
    uint32_t AttemptLimit;
    uint64_t GlobalSeed;
    uint32_t Index;
    uint64_t RawKey;
    uint64_t Hx;
    uint32_t Part;
    uint32_t Status;
    uint32_t HoleCursor;
    uint32_t OverflowSlot;
    uint32_t PartLocalSlot;
    uint32_t HolePart;
    uint32_t HoleLocal;

    if (OutTable == NULL) {
        return PhWasmStatusInvalidArg;
    }
    *OutTable = NULL;

    if (Keys == NULL || NumberOfKeys == 0u ||
        NumberOfKeys > PH_WASM_MAX_KEYS ||
        (KeySizeInBytes != 4u && KeySizeInBytes != 8u)) {
        return PhWasmStatusInvalidArg;
    }

    PhWasmEnsurePilotCoeffs();
    PhWasmPilotComputeDimensions(
        NumberOfKeys,
        &NumParts,
        &BucketsPerPart,
        &SlotsPerPart
    );
    TotalBuckets = NumParts * BucketsPerPart;
    TotalSlots = NumParts * SlotsPerPart;
    RemapCount = TotalSlots - NumberOfKeys;
    PilotsPaddedBytes = PhWasmAlignUp32(TotalBuckets, 4u);
    RemapBytes = RemapCount * (uint32_t)sizeof(uint32_t);
    TableBytes = TotalBuckets + RemapBytes;

    BaseHeapMark = PhWasmGetHeapMark();
    Table = (PH_WASM_TABLE_DESCRIPTOR *)PhWasmAlloc(
        sizeof(PH_WASM_TABLE_DESCRIPTOR),
        16u
    );
    Pilots = (uint8_t *)PhWasmAlloc(PilotsPaddedBytes + RemapBytes, 16u);
    if (Table == NULL || Pilots == NULL) {
        PhWasmRewindHeap(BaseHeapMark);
        return PhWasmStatusOutOfMemory;
    }
    Remap = (uint32_t *)(Pilots + PilotsPaddedBytes);

    ScratchHeapMark = PhWasmGetHeapMark();
    PartWords = (SlotsPerPart + 63u) >> 6u;
    AllHx = (uint64_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint64_t), 8u);
    PartCounts = (uint32_t *)PhWasmAlloc((NumParts + 1u) * sizeof(uint32_t), 8u);
    PartOffsets = (uint32_t *)PhWasmAlloc((NumParts + 1u) * sizeof(uint32_t), 8u);
    PartCursor = (uint32_t *)PhWasmAlloc((NumParts + 1u) * sizeof(uint32_t), 8u);
    GlobalOccupied = (uint64_t *)PhWasmAlloc(
        NumParts * PartWords * sizeof(uint64_t),
        8u
    );
    SlotOwner = (uint32_t *)PhWasmAlloc(SlotsPerPart * sizeof(uint32_t), 8u);
    SortedHx = (uint64_t *)PhWasmAlloc(SlotsPerPart * sizeof(uint64_t), 8u);
    BucketOffsets = (uint32_t *)PhWasmAlloc((BucketsPerPart + 1u) * sizeof(uint32_t), 8u);
    BucketCursor = (uint32_t *)PhWasmAlloc((BucketsPerPart + 1u) * sizeof(uint32_t), 8u);
    SortedBuckets = (uint32_t *)PhWasmAlloc(BucketsPerPart * sizeof(uint32_t), 8u);
    EvictQueue = (uint32_t *)PhWasmAlloc((BucketsPerPart + 1u) * sizeof(uint32_t), 8u);
    BucketPlaced = (uint8_t *)PhWasmAlloc(BucketsPerPart, 8u);

    if (!AllHx || !PartCounts || !PartOffsets || !PartCursor ||
        !GlobalOccupied || !SlotOwner || !SortedHx || !BucketOffsets ||
        !BucketCursor || !SortedBuckets || !EvictQueue || !BucketPlaced) {
        PhWasmRewindHeap(BaseHeapMark);
        return PhWasmStatusOutOfMemory;
    }

    Keys32 = (const uint32_t *)Keys;
    Keys64 = (const uint64_t *)Keys;
    AttemptLimit = (MaxSolveAttempts == 0u) ? 64u : MaxSolveAttempts;

    for (Attempt = 0u; Attempt < AttemptLimit; Attempt++) {
        GlobalSeed = PhWasmSplitMix64(
            ((BaseSeed == 0ULL) ? 0x243F6A8885A308D3ULL : BaseSeed) +
            (uint64_t)Attempt * 0x9E3779B97F4A7C15ULL
        );

        if (NumParts == 1u) {
            for (Index = 0u; Index < NumberOfKeys; Index++) {
                RawKey = (KeySizeInBytes == 4u) ? (uint64_t)Keys32[Index] : Keys64[Index];
                AllHx[Index] = PhWasmSplitMix64(RawKey ^ GlobalSeed);
            }
            PartOffsets[0] = 0u;
            PartOffsets[1] = NumberOfKeys;
        } else {
            PhWasmZeroMemory(PartCounts, (size_t)(NumParts + 1u) * sizeof(uint32_t));
            for (Index = 0u; Index < NumberOfKeys; Index++) {
                RawKey = (KeySizeInBytes == 4u) ? (uint64_t)Keys32[Index] : Keys64[Index];
                Hx = PhWasmSplitMix64(RawKey ^ GlobalSeed);
                PhWasmPilotExtractPartAndBucket(Hx, NumParts, BucketsPerPart, &Part);
                PartCounts[Part]++;
            }
            PartOffsets[0] = 0u;
            Status = PhWasmStatusOk;
            for (Part = 0u; Part < NumParts; Part++) {
                if (PartCounts[Part] > SlotsPerPart) {
                    Status = PhWasmStatusSolveFailed;
                    break;
                }
                PartOffsets[Part + 1u] = PartOffsets[Part] + PartCounts[Part];
                PartCursor[Part] = PartOffsets[Part];
            }
            if (Status != PhWasmStatusOk) {
                continue;
            }
            for (Index = 0u; Index < NumberOfKeys; Index++) {
                RawKey = (KeySizeInBytes == 4u) ? (uint64_t)Keys32[Index] : Keys64[Index];
                Hx = PhWasmSplitMix64(RawKey ^ GlobalSeed);
                PhWasmPilotExtractPartAndBucket(Hx, NumParts, BucketsPerPart, &Part);
                AllHx[PartCursor[Part]++] = Hx;
            }
        }

        Status = PhWasmStatusOk;
        for (Part = 0u; Part < NumParts; Part++) {
            Status = PhWasmPilotPlacePart(
                AllHx + PartOffsets[Part],
                PartOffsets[Part + 1u] - PartOffsets[Part],
                Part,
                NumParts,
                BucketsPerPart,
                SlotsPerPart,
                GlobalSeed,
                Pilots + Part * BucketsPerPart,
                GlobalOccupied + Part * PartWords,
                SlotOwner,
                SortedHx,
                BucketOffsets,
                BucketCursor,
                SortedBuckets,
                EvictQueue,
                BucketPlaced
            );
            if (Status == PhWasmStatusDuplicateKeys) {
                PhWasmRewindHeap(BaseHeapMark);
                return PhWasmStatusDuplicateKeys;
            }
            if (Status != PhWasmStatusOk) {
                break;
            }
        }

        if (Status != PhWasmStatusOk) {
            continue;
        }

        //
        // Build direct overflow-slot -> hole Remap table for slots >= NumberOfKeys.
        //
        PhWasmZeroMemory(Remap, RemapBytes);
        HoleCursor = 0u;
        for (OverflowSlot = NumberOfKeys; OverflowSlot < TotalSlots; OverflowSlot++) {
            Part = OverflowSlot / SlotsPerPart;
            PartLocalSlot = OverflowSlot - Part * SlotsPerPart;
            if (((GlobalOccupied + Part * PartWords)[PartLocalSlot >> 6u] &
                 (1ULL << (PartLocalSlot & 63u))) != 0ULL) {
                while (HoleCursor < NumberOfKeys) {
                    HolePart = HoleCursor / SlotsPerPart;
                    HoleLocal = HoleCursor - HolePart * SlotsPerPart;
                    if (((GlobalOccupied + HolePart * PartWords)[HoleLocal >> 6u] &
                         (1ULL << (HoleLocal & 63u))) == 0ULL) {
                        break;
                    }
                    HoleCursor++;
                }
                if (HoleCursor >= NumberOfKeys) {
                    Status = PhWasmStatusSolveFailed;
                    break;
                }
                Remap[OverflowSlot - NumberOfKeys] = HoleCursor;
                HoleCursor++;
            }
        }
        if (Status != PhWasmStatusOk) {
            continue;
        }

        PhWasmZeroMemory(Table, sizeof(*Table));
        Table->AlgorithmId = PhWasmAlgorithmCompactPilot;
        Table->HashFunctionId = PhWasmHashNull;
        Table->Flags = (KeySizeInBytes == 8u) ? PH_WASM_FLAG_KEYS_64BIT : 0u;
        Table->KeySizeInBytes = KeySizeInBytes;
        Table->OriginalKeySizeInBytes = KeySizeInBytes;
        Table->AssignedElementSizeInBytes = 1u;
        Table->NumberOfKeys = NumberOfKeys;
        Table->NumberOfTableElements = TotalBuckets;
        Table->SolveAttempts = Attempt + 1u;
        Table->GlobalSeed = GlobalSeed;
        Table->NumParts = NumParts;
        Table->BucketsPerPart = BucketsPerPart;
        Table->SlotsPerPart = SlotsPerPart;
        Table->RemapCount = RemapCount;
        Table->TableDataByteOffset = PhWasmByteOffsetFromPointer(Pilots);
        Table->RemapDataByteOffset = PhWasmByteOffsetFromPointer(Remap);
        Table->TableBytes = TableBytes;
        Table->BitsPerKeyX100 = (uint32_t)(
            ((uint64_t)TableBytes * 800ULL + (NumberOfKeys / 2u)) / NumberOfKeys
        );

        PhWasmRewindHeap(ScratchHeapMark);
        *OutTable = Table;
        return PhWasmStatusOk;
    }

    PhWasmRewindHeap(BaseHeapMark);
    return PhWasmStatusSolveFailed;
}

//
// .phwasm1 binary bundle serialization and deserialization.
//

uint32_t
PhWasmExportBundleSize(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_ uint32_t IncludeKeys
    )
{
    uint32_t TablePayloadBytes;
    uint32_t KeysPayloadBytes;

    if (Table == NULL) {
        return 0u;
    }

    if (Table->AlgorithmId == PhWasmAlgorithmChm01) {
        TablePayloadBytes = PhWasmAlignUp32(
            Table->NumberOfTableElements * Table->AssignedElementSizeInBytes,
            8u
        );
    } else if (Table->AlgorithmId == PhWasmAlgorithmCompactPilot) {
        TablePayloadBytes = PhWasmAlignUp32(
            PhWasmAlignUp32(Table->NumberOfTableElements, 4u) +
            Table->RemapCount * (uint32_t)sizeof(uint32_t),
            8u
        );
    } else {
        return 0u;
    }

    KeysPayloadBytes = IncludeKeys
        ? (Table->NumberOfKeys * Table->OriginalKeySizeInBytes)
        : 0u;

    return (uint32_t)sizeof(PH_WASM_BUNDLE_HEADER) +
           TablePayloadBytes +
           KeysPayloadBytes;
}

uint32_t
PhWasmExportBundle(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_opt_ const void *Keys,
    _In_ uint32_t IncludeKeys,
    _Out_writes_bytes_(BufferSizeInBytes) uint8_t *OutBuffer,
    _In_ uint32_t BufferSizeInBytes,
    _Out_ uint32_t *OutBytesWritten
    )
{
    PH_WASM_BUNDLE_HEADER Header;
    uint32_t TotalSize;
    uint32_t RawTableBytes;
    uint32_t TablePayloadBytes;
    uint32_t KeysPayloadBytes;
    uint32_t PilotsPadded;
    const void *TableData;
    const void *RemapData;

    if (OutBytesWritten == NULL) {
        return PhWasmStatusInvalidArg;
    }
    *OutBytesWritten = 0u;

    if (Table == NULL || OutBuffer == NULL ||
        (IncludeKeys && Keys == NULL)) {
        return PhWasmStatusInvalidArg;
    }

    TotalSize = PhWasmExportBundleSize(Table, IncludeKeys);
    if (TotalSize == 0u || BufferSizeInBytes < TotalSize) {
        return PhWasmStatusInvalidArg;
    }

    KeysPayloadBytes = IncludeKeys
        ? (Table->NumberOfKeys * Table->OriginalKeySizeInBytes)
        : 0u;
    TablePayloadBytes = TotalSize -
        (uint32_t)sizeof(PH_WASM_BUNDLE_HEADER) -
        KeysPayloadBytes;

    PhWasmZeroMemory(OutBuffer, TotalSize);
    PhWasmZeroMemory(&Header, sizeof(Header));

    Header.Magic = PH_WASM_BUNDLE_MAGIC;
    Header.Version = PH_WASM_BUNDLE_VERSION;
    Header.AlgorithmId = Table->AlgorithmId;
    Header.HashFunctionId = Table->HashFunctionId;
    Header.Flags = (Table->Flags & ~PH_WASM_FLAG_EMBEDDED_KEYS) |
                   (IncludeKeys ? PH_WASM_FLAG_EMBEDDED_KEYS : 0u);
    Header.KeySizeInBytes = Table->KeySizeInBytes;
    Header.OriginalKeySizeInBytes = Table->OriginalKeySizeInBytes;
    Header.AssignedElementSizeInBytes = Table->AssignedElementSizeInBytes;
    Header.NumberOfKeys = Table->NumberOfKeys;
    Header.NumberOfTableElements = Table->NumberOfTableElements;
    Header.Bank1Elements = Table->Bank1Elements;
    Header.Bank2Elements = Table->Bank2Elements;
    Header.HashMask = Table->HashMask;
    Header.IndexMask = Table->IndexMask;
    Header.Seed1 = Table->Seed1;
    Header.Seed2 = Table->Seed2;
    Header.Seed3 = Table->Seed3;
    Header.Seed4 = Table->Seed4;
    Header.Seed5 = Table->Seed5;
    Header.SolveAttempts = Table->SolveAttempts;
    Header.DownsizeBitmap = Table->DownsizeBitmap;
    Header.GlobalSeed = Table->GlobalSeed;
    Header.NumParts = Table->NumParts;
    Header.BucketsPerPart = Table->BucketsPerPart;
    Header.SlotsPerPart = Table->SlotsPerPart;
    Header.RemapCount = Table->RemapCount;
    Header.TotalBuckets = (uint64_t)Table->NumParts * Table->BucketsPerPart;
    Header.TotalSlots = (uint64_t)Table->NumParts * Table->SlotsPerPart;
    Header.TablePayloadBytes = TablePayloadBytes;
    Header.KeysPayloadBytes = KeysPayloadBytes;

    PhWasmCopyMemory(OutBuffer, &Header, sizeof(Header));
    TableData = PhWasmPointerFromByteOffset(Table, Table->TableDataByteOffset);

    if (Table->AlgorithmId == PhWasmAlgorithmChm01) {
        RawTableBytes = Table->NumberOfTableElements * Table->AssignedElementSizeInBytes;
        PhWasmCopyMemory(
            OutBuffer + sizeof(Header),
            TableData,
            RawTableBytes
        );
    } else {
        PilotsPadded = PhWasmAlignUp32(Table->NumberOfTableElements, 4u);
        PhWasmCopyMemory(
            OutBuffer + sizeof(Header),
            TableData,
            Table->NumberOfTableElements
        );
        if (Table->RemapCount > 0u) {
            RemapData = PhWasmPointerFromByteOffset(Table, Table->RemapDataByteOffset);
            PhWasmCopyMemory(
                OutBuffer + sizeof(Header) + PilotsPadded,
                RemapData,
                (size_t)Table->RemapCount * sizeof(uint32_t)
            );
        }
    }

    if (KeysPayloadBytes > 0u) {
        PhWasmCopyMemory(
            OutBuffer + sizeof(Header) + TablePayloadBytes,
            Keys,
            KeysPayloadBytes
        );
    }

    *OutBytesWritten = TotalSize;
    return PhWasmStatusOk;
}

uint32_t
PhWasmLoadBundle(
    _In_reads_bytes_(BundleSizeInBytes) const uint8_t *BundleBytes,
    _In_ uint32_t BundleSizeInBytes,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable,
    _Out_opt_ uint32_t *OutEmbeddedKeysOffset
    )
{
    PH_WASM_BUNDLE_HEADER Header;
    uint32_t BaseHeapMark;
    uint32_t ExpectedTotal;
    uint32_t RawTableBytes;
    uint32_t PilotsPadded;
    uint32_t RemapBytes;
    uint32_t ShiftByte1;
    uint64_t ExpectedKeysBytes64;
    uint64_t RawTableBytes64;
    uint64_t BankCapacity64;
    uint64_t IndexCapacity64;
    uint64_t TotalBuckets64;
    uint64_t TotalSlots64;
    uint64_t PilotsPadded64;
    uint64_t RemapBytes64;
    PH_WASM_TABLE_DESCRIPTOR *Table;
    uint8_t *PayloadCopy;
    void *KeysCopy;

    if (OutTable == NULL) {
        return PhWasmStatusInvalidArg;
    }
    *OutTable = NULL;
    if (OutEmbeddedKeysOffset != NULL) {
        *OutEmbeddedKeysOffset = 0u;
    }

    if (BundleBytes == NULL || BundleSizeInBytes < sizeof(PH_WASM_BUNDLE_HEADER)) {
        return PhWasmStatusCorruptBundle;
    }

    PhWasmCopyMemory(&Header, BundleBytes, sizeof(Header));
    if (Header.Magic != PH_WASM_BUNDLE_MAGIC ||
        Header.Version != PH_WASM_BUNDLE_VERSION ||
        Header.NumberOfKeys == 0u ||
        (Header.OriginalKeySizeInBytes != 4u && Header.OriginalKeySizeInBytes != 8u)) {
        return PhWasmStatusCorruptBundle;
    }

    if (Header.TablePayloadBytes > BundleSizeInBytes - sizeof(Header) ||
        Header.KeysPayloadBytes > BundleSizeInBytes - sizeof(Header) - Header.TablePayloadBytes) {
        return PhWasmStatusCorruptBundle;
    }
    ExpectedKeysBytes64 =
        (uint64_t)Header.NumberOfKeys * Header.OriginalKeySizeInBytes;
    if (ExpectedKeysBytes64 >= INT32_MAX ||
        Header.NumberOfKeys > PH_WASM_MAX_KEYS) {
        return PhWasmStatusCorruptBundle;
    }
    if (Header.KeysPayloadBytes > 0u) {
        if ((Header.Flags & PH_WASM_FLAG_EMBEDDED_KEYS) == 0u ||
            (uint64_t)Header.KeysPayloadBytes != ExpectedKeysBytes64) {
            return PhWasmStatusCorruptBundle;
        }
    } else if ((Header.Flags & PH_WASM_FLAG_EMBEDDED_KEYS) != 0u) {
        return PhWasmStatusCorruptBundle;
    }
    ExpectedTotal = (uint32_t)sizeof(Header) +
                    Header.TablePayloadBytes +
                    Header.KeysPayloadBytes;
    if (BundleSizeInBytes < ExpectedTotal) {
        return PhWasmStatusCorruptBundle;
    }

    BaseHeapMark = PhWasmGetHeapMark();
    Table = (PH_WASM_TABLE_DESCRIPTOR *)PhWasmAlloc(
        sizeof(PH_WASM_TABLE_DESCRIPTOR),
        16u
    );
    PayloadCopy = (uint8_t *)PhWasmAlloc(Header.TablePayloadBytes, 16u);
    if (Table == NULL || PayloadCopy == NULL) {
        PhWasmRewindHeap(BaseHeapMark);
        return PhWasmStatusOutOfMemory;
    }
    PhWasmCopyMemory(PayloadCopy, BundleBytes + sizeof(Header), Header.TablePayloadBytes);

    PhWasmZeroMemory(Table, sizeof(*Table));
    Table->AlgorithmId = Header.AlgorithmId;
    Table->HashFunctionId = Header.HashFunctionId;
    Table->Flags = Header.Flags;
    Table->KeySizeInBytes = Header.KeySizeInBytes;
    Table->OriginalKeySizeInBytes = Header.OriginalKeySizeInBytes;
    Table->AssignedElementSizeInBytes = Header.AssignedElementSizeInBytes;
    Table->NumberOfKeys = Header.NumberOfKeys;
    Table->NumberOfTableElements = Header.NumberOfTableElements;
    Table->Bank1Elements = Header.Bank1Elements;
    Table->Bank2Elements = Header.Bank2Elements;
    Table->HashMask = Header.HashMask;
    Table->IndexMask = Header.IndexMask;
    Table->Seed1 = Header.Seed1;
    Table->Seed2 = Header.Seed2;
    Table->Seed3 = Header.Seed3;
    Table->Seed4 = Header.Seed4;
    Table->Seed5 = Header.Seed5;
    Table->SolveAttempts = Header.SolveAttempts;
    Table->DownsizeBitmap = Header.DownsizeBitmap;
    Table->GlobalSeed = Header.GlobalSeed;
    Table->NumParts = Header.NumParts;
    Table->BucketsPerPart = Header.BucketsPerPart;
    Table->SlotsPerPart = Header.SlotsPerPart;
    Table->RemapCount = Header.RemapCount;
    Table->TableDataByteOffset = PhWasmByteOffsetFromPointer(PayloadCopy);

    if (Header.AlgorithmId == PhWasmAlgorithmChm01) {
        //
        // Each key is an edge in a forest.  It must have fewer edges than
        // vertices, even when a native producer uses asymmetric banks.
        //
        if (Header.HashFunctionId < PhWasmHashMultiplyShiftR ||
            Header.HashFunctionId > PhWasmHashMultiplyXorShiftMultiplyRX ||
            Header.KeySizeInBytes != 4u ||
            Header.NumberOfKeys >= Header.NumberOfTableElements ||
            (Header.AssignedElementSizeInBytes != 2u &&
             Header.AssignedElementSizeInBytes != 4u) ||
            (((Header.Flags & PH_WASM_FLAG_ASSIGNED16) != 0u) !=
             (Header.AssignedElementSizeInBytes == 2u)) ||
            (Header.AssignedElementSizeInBytes == 2u &&
             Header.NumberOfKeys > 65536u)) {
            PhWasmRewindHeap(BaseHeapMark);
            return PhWasmStatusCorruptBundle;
        }
        if (Header.OriginalKeySizeInBytes == 4u) {
            if (Header.DownsizeBitmap != 0ULL) {
                PhWasmRewindHeap(BaseHeapMark);
                return PhWasmStatusCorruptBundle;
            }
        } else if (Header.DownsizeBitmap != 0ULL &&
                   PhWasmPopCount64(Header.DownsizeBitmap) > 32u) {
            PhWasmRewindHeap(BaseHeapMark);
            return PhWasmStatusCorruptBundle;
        }
        RawTableBytes64 =
            (uint64_t)Header.NumberOfTableElements * Header.AssignedElementSizeInBytes;
        if (RawTableBytes64 > (uint64_t)Header.TablePayloadBytes ||
            RawTableBytes64 > (uint64_t)UINT32_MAX) {
            PhWasmRewindHeap(BaseHeapMark);
            return PhWasmStatusCorruptBundle;
        }

        if ((Header.Flags & PH_WASM_FLAG_FASTRANGE) != 0u) {
            if ((Header.Flags & PH_WASM_FLAG_BIPARTITE) == 0u ||
                Header.Bank1Elements == 0u ||
                Header.Bank2Elements == 0u ||
                (uint64_t)Header.Bank1Elements + Header.Bank2Elements !=
                    (uint64_t)Header.NumberOfTableElements ||
                Header.IndexMask !=
                    ((Header.AssignedElementSizeInBytes == 2u)
                        ? 0x0000FFFFu
                        : 0xFFFFFFFFu)) {
                PhWasmRewindHeap(BaseHeapMark);
                return PhWasmStatusCorruptBundle;
            }
        } else {
            BankCapacity64 = (uint64_t)Header.HashMask + 1ULL;
            IndexCapacity64 = (uint64_t)Header.IndexMask + 1ULL;
            if (Header.HashMask == 0u ||
                (BankCapacity64 & (BankCapacity64 - 1ULL)) != 0ULL ||
                Header.IndexMask == 0u ||
                (IndexCapacity64 & (IndexCapacity64 - 1ULL)) != 0ULL ||
                IndexCapacity64 < (uint64_t)Header.NumberOfKeys ||
                IndexCapacity64 > (uint64_t)Header.NumberOfTableElements ||
                (Header.AssignedElementSizeInBytes == 2u &&
                 IndexCapacity64 > 65536ULL)) {
                PhWasmRewindHeap(BaseHeapMark);
                return PhWasmStatusCorruptBundle;
            }
            if ((Header.Flags & PH_WASM_FLAG_BIPARTITE) != 0u) {
                if ((uint64_t)Header.Bank1Elements != BankCapacity64 ||
                    (uint64_t)Header.Bank2Elements != BankCapacity64 ||
                    BankCapacity64 * 2ULL !=
                        (uint64_t)Header.NumberOfTableElements) {
                    PhWasmRewindHeap(BaseHeapMark);
                    return PhWasmStatusCorruptBundle;
                }
            } else if ((uint64_t)Header.Bank1Elements != BankCapacity64 ||
                       Header.Bank2Elements != 0u ||
                       BankCapacity64 !=
                           (uint64_t)Header.NumberOfTableElements) {
                PhWasmRewindHeap(BaseHeapMark);
                return PhWasmStatusCorruptBundle;
            }

            if (Header.HashFunctionId != PhWasmHashMultiplyShiftR) {
                ShiftByte1 = Header.Seed3 & 0x1Fu;
                if (ShiftByte1 == 0u ||
                    (1ULL << (32u - ShiftByte1)) > BankCapacity64) {
                    PhWasmRewindHeap(BaseHeapMark);
                    return PhWasmStatusCorruptBundle;
                }
            }
        }

        RawTableBytes = (uint32_t)RawTableBytes64;
        Table->TableBytes = RawTableBytes;
    } else if (Header.AlgorithmId == PhWasmAlgorithmCompactPilot) {
        if (Header.NumParts == 0u ||
            Header.BucketsPerPart == 0u ||
            Header.SlotsPerPart == 0u ||
            Header.KeySizeInBytes != Header.OriginalKeySizeInBytes ||
            Header.DownsizeBitmap != 0ULL) {
            PhWasmRewindHeap(BaseHeapMark);
            return PhWasmStatusCorruptBundle;
        }
        TotalBuckets64 = (uint64_t)Header.NumParts * Header.BucketsPerPart;
        TotalSlots64 = (uint64_t)Header.NumParts * Header.SlotsPerPart;
        if (TotalBuckets64 != (uint64_t)Header.NumberOfTableElements ||
            TotalBuckets64 * PH_WASM_PILOT_MAX_BUCKET_KEYS <
                Header.NumberOfKeys ||
            TotalSlots64 < (uint64_t)Header.NumberOfKeys ||
            TotalSlots64 - (uint64_t)Header.NumberOfKeys !=
                (uint64_t)Header.RemapCount) {
            PhWasmRewindHeap(BaseHeapMark);
            return PhWasmStatusCorruptBundle;
        }

        PhWasmEnsurePilotCoeffs();
        PilotsPadded64 = ((TotalBuckets64 + 3ULL) & ~3ULL);
        RemapBytes64 = (uint64_t)Header.RemapCount * sizeof(uint32_t);
        if (PilotsPadded64 + RemapBytes64 > (uint64_t)Header.TablePayloadBytes ||
            TotalBuckets64 + RemapBytes64 > (uint64_t)UINT32_MAX) {
            PhWasmRewindHeap(BaseHeapMark);
            return PhWasmStatusCorruptBundle;
        }
        PilotsPadded = (uint32_t)PilotsPadded64;
        RemapBytes = (uint32_t)RemapBytes64;
        Table->RemapDataByteOffset = PhWasmByteOffsetFromPointer(PayloadCopy + PilotsPadded);
        Table->TableBytes = Header.NumberOfTableElements + RemapBytes;
    } else {
        PhWasmRewindHeap(BaseHeapMark);
        return PhWasmStatusCorruptBundle;
    }

    Table->BitsPerKeyX100 = (uint32_t)(
        ((uint64_t)Table->TableBytes * 800ULL + (Table->NumberOfKeys / 2u)) /
        Table->NumberOfKeys
    );

    if (Header.KeysPayloadBytes > 0u && OutEmbeddedKeysOffset != NULL) {
        KeysCopy = PhWasmAlloc(Header.KeysPayloadBytes, 8u);
        if (KeysCopy == NULL) {
            PhWasmRewindHeap(BaseHeapMark);
            return PhWasmStatusOutOfMemory;
        }
        PhWasmCopyMemory(
            KeysCopy,
            BundleBytes + sizeof(Header) + Header.TablePayloadBytes,
            Header.KeysPayloadBytes
        );
        *OutEmbeddedKeysOffset = PhWasmByteOffsetFromPointer(KeysCopy);
    }

    *OutTable = Table;
    return PhWasmStatusOk;
}

//
// Single-key lookup, full bijective verification, and specialized generic
// table-driven throughput and dependent-latency benchmark loops.
//

PH_WASM_INLINE
uint32_t
PhWasmCompactPilotLookupInline(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_ const uint8_t *Pilots,
    _In_ const uint32_t *Remap,
    _In_ uint64_t RawKey
    )
{
    uint64_t Hx;
    uint32_t Part;
    uint32_t Bucket;
    uint32_t GlobalBucket;
    uint8_t Pilot;
    uint32_t Relative;
    uint32_t Slot;

    Hx = PhWasmSplitMix64(RawKey ^ Table->GlobalSeed);
    Bucket = PhWasmPilotExtractPartAndBucket(
        Hx,
        Table->NumParts,
        Table->BucketsPerPart,
        &Part
    );
    GlobalBucket = Part * Table->BucketsPerPart + Bucket;
    Pilot = Pilots[GlobalBucket];
    Relative = PhWasmPilotHashSlotWithCoeff(
        Hx,
        PhWasmPilotCoeffTable[Pilot],
        Table->SlotsPerPart
    );
    Slot = Part * Table->SlotsPerPart + Relative;
    if (PH_WASM_LIKELY(Slot < Table->NumberOfKeys)) {
        return Slot;
    }
    return Remap[Slot - Table->NumberOfKeys];
}

PH_WASM_INLINE
uint32_t
PhWasmChm01LookupDownsizedInline(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_ const void *TableData,
    _In_ uint32_t DownsizedKey
    )
{
    uint32_t V1;
    uint32_t V2;
    uint32_t Low;
    uint32_t High;
    const uint16_t *Data16;
    const uint32_t *Data32;

    PhWasmChm01VerticesForHash(
        Table->HashFunctionId,
        Table->Flags,
        DownsizedKey,
        Table->Seed1,
        Table->Seed2,
        Table->Seed3,
        Table->Seed4,
        Table->Seed5,
        Table->HashMask,
        Table->Bank1Elements,
        Table->Bank2Elements,
        &V1,
        &V2
    );

    if ((Table->Flags & PH_WASM_FLAG_ASSIGNED16) != 0u) {
        Data16 = (const uint16_t *)TableData;
        Low = Data16[V1];
        High = Data16[V2];
    } else {
        Data32 = (const uint32_t *)TableData;
        Low = Data32[V1];
        High = Data32[V2];
    }
    return (Low + High) & Table->IndexMask;
}

uint32_t
PhWasmLookup32(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_ uint32_t Key
    )
{
    const void *TableData;
    const uint32_t *RemapData;

    TableData = PhWasmPointerFromByteOffset(Table, Table->TableDataByteOffset);
    if (Table->AlgorithmId == PhWasmAlgorithmCompactPilot) {
        RemapData = (const uint32_t *)PhWasmPointerFromByteOffset(
            Table,
            Table->RemapDataByteOffset
        );
        return PhWasmCompactPilotLookupInline(
            Table,
            (const uint8_t *)TableData,
            RemapData,
            (uint64_t)Key
        );
    }
    return PhWasmChm01LookupDownsizedInline(Table, TableData, Key);
}

uint32_t
PhWasmLookup64(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_ uint64_t Key
    )
{
    const void *TableData;
    const uint32_t *RemapData;
    uint32_t Downsized;

    TableData = PhWasmPointerFromByteOffset(Table, Table->TableDataByteOffset);
    if (Table->AlgorithmId == PhWasmAlgorithmCompactPilot) {
        RemapData = (const uint32_t *)PhWasmPointerFromByteOffset(
            Table,
            Table->RemapDataByteOffset
        );
        return PhWasmCompactPilotLookupInline(
            Table,
            (const uint8_t *)TableData,
            RemapData,
            Key
        );
    }
    Downsized = (Table->DownsizeBitmap != 0ULL)
        ? PhWasmExtractBits64(Key, Table->DownsizeBitmap)
        : (uint32_t)Key;
    return PhWasmChm01LookupDownsizedInline(Table, TableData, Downsized);
}

uint32_t
PhWasmVerifyTable(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys
    )
{
    uint32_t ScratchMark;
    uint64_t MaxIndexBound64;
    uint64_t BitmapWords64;
    uint32_t BitmapWords;
    uint64_t *SeenBitmap;
    const uint32_t *Keys32;
    const uint64_t *Keys64;
    uint32_t Index;
    uint32_t Slot;
    uint64_t BitMask;

    if (Table == NULL || Keys == NULL || NumberOfKeys != Table->NumberOfKeys) {
        return PhWasmStatusInvalidArg;
    }

    if (Table->AlgorithmId == PhWasmAlgorithmCompactPilot) {
        MaxIndexBound64 = (uint64_t)NumberOfKeys;
    } else if ((Table->Flags & PH_WASM_FLAG_FASTRANGE) != 0u) {
        MaxIndexBound64 = (uint64_t)NumberOfKeys;
    } else {
        MaxIndexBound64 = (uint64_t)Table->IndexMask + 1ULL;
    }

    BitmapWords64 = (MaxIndexBound64 + 63ULL) >> 6ULL;
    if (BitmapWords64 == 0ULL ||
        BitmapWords64 > (uint64_t)(UINT32_MAX / sizeof(uint64_t))) {
        return PhWasmStatusCorruptBundle;
    }
    BitmapWords = (uint32_t)BitmapWords64;
    ScratchMark = PhWasmGetHeapMark();
    SeenBitmap = (uint64_t *)PhWasmAlloc(BitmapWords * (uint32_t)sizeof(uint64_t), 8u);
    if (SeenBitmap == NULL) {
        return PhWasmStatusOutOfMemory;
    }
    PhWasmZeroMemory(SeenBitmap, (size_t)BitmapWords * sizeof(uint64_t));

    Keys32 = (const uint32_t *)Keys;
    Keys64 = (const uint64_t *)Keys;
    for (Index = 0u; Index < NumberOfKeys; Index++) {
        Slot = (Table->OriginalKeySizeInBytes == 8u)
            ? PhWasmLookup64(Table, Keys64[Index])
            : PhWasmLookup32(Table, Keys32[Index]);
        if ((uint64_t)Slot >= MaxIndexBound64) {
            PhWasmRewindHeap(ScratchMark);
            return PhWasmStatusVerifyFailed;
        }
        BitMask = 1ULL << (Slot & 63u);
        if ((SeenBitmap[Slot >> 6u] & BitMask) != 0ULL) {
            PhWasmRewindHeap(ScratchMark);
            return PhWasmStatusVerifyFailed;
        }
        SeenBitmap[Slot >> 6u] |= BitMask;
    }

    PhWasmRewindHeap(ScratchMark);
    return PhWasmStatusOk;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchThroughput32(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_reads_(QueryCount) const uint32_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    )
{
    const void *TableData;
    const uint8_t *Pilots;
    const uint32_t *Remap;
    uint32_t Acc;
    uint32_t Round;
    uint32_t Index;

    TableData = PhWasmPointerFromByteOffset(Table, Table->TableDataByteOffset);
    Acc = 0u;

    if (Table->AlgorithmId == PhWasmAlgorithmCompactPilot) {
        Pilots = (const uint8_t *)TableData;
        Remap = (const uint32_t *)PhWasmPointerFromByteOffset(
            Table,
            Table->RemapDataByteOffset
        );
        for (Round = 0u; Round < Rounds; Round++) {
            for (Index = 0u; Index < QueryCount; Index++) {
                Acc += PhWasmCompactPilotLookupInline(
                    Table,
                    Pilots,
                    Remap,
                    (uint64_t)Queries[Index]
                );
            }
            Acc ^= Round;
        }
        return Acc;
    }

    for (Round = 0u; Round < Rounds; Round++) {
        for (Index = 0u; Index < QueryCount; Index++) {
            Acc += PhWasmChm01LookupDownsizedInline(
                Table,
                TableData,
                Queries[Index]
            );
        }
        Acc ^= Round;
    }
    return Acc;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchThroughput64(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_reads_(QueryCount) const uint64_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    )
{
    const void *TableData;
    const uint8_t *Pilots;
    const uint32_t *Remap;
    uint64_t Bitmap;
    uint32_t Acc;
    uint32_t Round;
    uint32_t Index;
    uint32_t Downsized;

    TableData = PhWasmPointerFromByteOffset(Table, Table->TableDataByteOffset);
    Acc = 0u;

    if (Table->AlgorithmId == PhWasmAlgorithmCompactPilot) {
        Pilots = (const uint8_t *)TableData;
        Remap = (const uint32_t *)PhWasmPointerFromByteOffset(
            Table,
            Table->RemapDataByteOffset
        );
        for (Round = 0u; Round < Rounds; Round++) {
            for (Index = 0u; Index < QueryCount; Index++) {
                Acc += PhWasmCompactPilotLookupInline(
                    Table,
                    Pilots,
                    Remap,
                    Queries[Index]
                );
            }
            Acc ^= Round;
        }
        return Acc;
    }

    Bitmap = Table->DownsizeBitmap;
    for (Round = 0u; Round < Rounds; Round++) {
        for (Index = 0u; Index < QueryCount; Index++) {
            Downsized = (Bitmap != 0ULL)
                ? PhWasmExtractBits64(Queries[Index], Bitmap)
                : (uint32_t)Queries[Index];
            Acc += PhWasmChm01LookupDownsizedInline(
                Table,
                TableData,
                Downsized
            );
        }
        Acc ^= Round;
    }
    return Acc;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchLatency32(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_reads_(QueryMask + 1u) const uint32_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    )
{
    const void *TableData;
    const uint8_t *Pilots;
    const uint32_t *Remap;
    uint32_t State;
    uint32_t Step;
    uint32_t Key;

    TableData = PhWasmPointerFromByteOffset(Table, Table->TableDataByteOffset);
    State = 0u;

    if (Table->AlgorithmId == PhWasmAlgorithmCompactPilot) {
        Pilots = (const uint8_t *)TableData;
        Remap = (const uint32_t *)PhWasmPointerFromByteOffset(
            Table,
            Table->RemapDataByteOffset
        );
        for (Step = 0u; Step < Steps; Step++) {
            Key = Queries[(State + Step) & QueryMask];
            State = PhWasmCompactPilotLookupInline(
                Table,
                Pilots,
                Remap,
                (uint64_t)Key
            ) ^ (State >> 3u);
        }
        return State;
    }

    for (Step = 0u; Step < Steps; Step++) {
        Key = Queries[(State + Step) & QueryMask];
        State = PhWasmChm01LookupDownsizedInline(Table, TableData, Key) ^
                (State >> 3u);
    }
    return State;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchLatency64(
    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,
    _In_reads_(QueryMask + 1u) const uint64_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    )
{
    const void *TableData;
    const uint8_t *Pilots;
    const uint32_t *Remap;
    uint64_t Bitmap;
    uint32_t State;
    uint32_t Step;
    uint64_t Key;
    uint32_t Downsized;

    TableData = PhWasmPointerFromByteOffset(Table, Table->TableDataByteOffset);
    State = 0u;

    if (Table->AlgorithmId == PhWasmAlgorithmCompactPilot) {
        Pilots = (const uint8_t *)TableData;
        Remap = (const uint32_t *)PhWasmPointerFromByteOffset(
            Table,
            Table->RemapDataByteOffset
        );
        for (Step = 0u; Step < Steps; Step++) {
            Key = Queries[(State + Step) & QueryMask];
            State = PhWasmCompactPilotLookupInline(
                Table,
                Pilots,
                Remap,
                Key
            ) ^ (State >> 3u);
        }
        return State;
    }

    Bitmap = Table->DownsizeBitmap;
    for (Step = 0u; Step < Steps; Step++) {
        Key = Queries[(State + Step) & QueryMask];
        Downsized = (Bitmap != 0ULL)
            ? PhWasmExtractBits64(Key, Bitmap)
            : (uint32_t)Key;
        State = PhWasmChm01LookupDownsizedInline(Table, TableData, Downsized) ^
                (State >> 3u);
    }
    return State;
}

//
// Fair in-WASM baselines:
//   1. Branchless sorted lower-bound binary search
//   2. Power-of-two open-addressed linear-probing flat hash table (<= 50% load)
//

uint32_t
PhWasmBuildSortedBaseline32(
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _Out_writes_(NumberOfKeys) uint32_t *OutSortedKeys
    )
{
    uint32_t ScratchMark;
    uint32_t *Scratch;

    if (Keys == NULL || OutSortedKeys == NULL || NumberOfKeys == 0u) {
        return PhWasmStatusInvalidArg;
    }
    ScratchMark = PhWasmGetHeapMark();
    Scratch = (uint32_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint32_t), 8u);
    if (Scratch == NULL) {
        return PhWasmStatusOutOfMemory;
    }
    PhWasmCopyMemory(OutSortedKeys, Keys, (size_t)NumberOfKeys * sizeof(uint32_t));
    PhWasmRadixSort32(OutSortedKeys, NumberOfKeys, Scratch);
    PhWasmRewindHeap(ScratchMark);
    return PhWasmStatusOk;
}

uint32_t
PhWasmBuildSortedBaseline64(
    _In_reads_(NumberOfKeys) const uint64_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _Out_writes_(NumberOfKeys) uint64_t *OutSortedKeys
    )
{
    uint32_t ScratchMark;
    uint64_t *Scratch;

    if (Keys == NULL || OutSortedKeys == NULL || NumberOfKeys == 0u) {
        return PhWasmStatusInvalidArg;
    }
    ScratchMark = PhWasmGetHeapMark();
    Scratch = (uint64_t *)PhWasmAlloc(NumberOfKeys * sizeof(uint64_t), 8u);
    if (Scratch == NULL) {
        return PhWasmStatusOutOfMemory;
    }
    PhWasmCopyMemory(OutSortedKeys, Keys, (size_t)NumberOfKeys * sizeof(uint64_t));
    PhWasmRadixSort64(OutSortedKeys, NumberOfKeys, Scratch);
    PhWasmRewindHeap(ScratchMark);
    return PhWasmStatusOk;
}

PH_WASM_INLINE
uint32_t
PhWasmLowerBound32(
    _In_reads_(NumberOfKeys) const uint32_t *SortedKeys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t Target
    )
{
    uint32_t Base;
    uint32_t Length;
    uint32_t Half;

    Base = 0u;
    Length = NumberOfKeys;
    while (Length > 1u) {
        Half = Length >> 1u;
        Base += (SortedKeys[Base + Half - 1u] < Target) ? Half : 0u;
        Length -= Half;
    }
    return Base;
}

PH_WASM_INLINE
uint32_t
PhWasmLowerBound64(
    _In_reads_(NumberOfKeys) const uint64_t *SortedKeys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint64_t Target
    )
{
    uint32_t Base;
    uint32_t Length;
    uint32_t Half;

    Base = 0u;
    Length = NumberOfKeys;
    while (Length > 1u) {
        Half = Length >> 1u;
        Base += (SortedKeys[Base + Half - 1u] < Target) ? Half : 0u;
        Length -= Half;
    }
    return Base;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchBinarySearchThroughput32(
    _In_reads_(NumberOfKeys) const uint32_t *SortedKeys,
    _In_ uint32_t NumberOfKeys,
    _In_reads_(QueryCount) const uint32_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    )
{
    uint32_t Acc;
    uint32_t Round;
    uint32_t Index;

    Acc = 0u;
    for (Round = 0u; Round < Rounds; Round++) {
        for (Index = 0u; Index < QueryCount; Index++) {
            Acc += PhWasmLowerBound32(SortedKeys, NumberOfKeys, Queries[Index]);
        }
        Acc ^= Round;
    }
    return Acc;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchBinarySearchLatency32(
    _In_reads_(NumberOfKeys) const uint32_t *SortedKeys,
    _In_ uint32_t NumberOfKeys,
    _In_reads_(QueryMask + 1u) const uint32_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    )
{
    uint32_t State;
    uint32_t Step;
    uint32_t Key;

    State = 0u;
    for (Step = 0u; Step < Steps; Step++) {
        Key = Queries[(State + Step) & QueryMask];
        State = PhWasmLowerBound32(SortedKeys, NumberOfKeys, Key) ^ (State >> 3u);
    }
    return State;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchBinarySearchThroughput64(
    _In_reads_(NumberOfKeys) const uint64_t *SortedKeys,
    _In_ uint32_t NumberOfKeys,
    _In_reads_(QueryCount) const uint64_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    )
{
    uint32_t Acc;
    uint32_t Round;
    uint32_t Index;

    Acc = 0u;
    for (Round = 0u; Round < Rounds; Round++) {
        for (Index = 0u; Index < QueryCount; Index++) {
            Acc += PhWasmLowerBound64(SortedKeys, NumberOfKeys, Queries[Index]);
        }
        Acc ^= Round;
    }
    return Acc;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchBinarySearchLatency64(
    _In_reads_(NumberOfKeys) const uint64_t *SortedKeys,
    _In_ uint32_t NumberOfKeys,
    _In_reads_(QueryMask + 1u) const uint64_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    )
{
    uint32_t State;
    uint32_t Step;
    uint64_t Key;

    State = 0u;
    for (Step = 0u; Step < Steps; Step++) {
        Key = Queries[(State + Step) & QueryMask];
        State = PhWasmLowerBound64(SortedKeys, NumberOfKeys, Key) ^ (State >> 3u);
    }
    return State;
}

uint32_t
PhWasmFlatHashCapacity(
    _In_ uint32_t NumberOfKeys
    )
{
    uint32_t Target;

    Target = (NumberOfKeys < 8u) ? 16u : (NumberOfKeys << 1u);
    return PhWasmRoundUpPowerOfTwo32(Target);
}

PH_WASM_INLINE
uint32_t
PhWasmFibHash32(
    _In_ uint32_t Key,
    _In_ uint32_t Shift
    )
{
    return ((Key ^ (Key >> 16u)) * 0x9E3779B9u) >> Shift;
}

PH_WASM_INLINE
uint32_t
PhWasmFibHash64(
    _In_ uint64_t Key,
    _In_ uint32_t Shift
    )
{
    uint64_t Mixed;

    Mixed = (Key ^ (Key >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    return (uint32_t)((Mixed ^ (Mixed >> 27u)) >> (Shift + 32u));
}

uint32_t
PhWasmBuildFlatHash32(
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t Capacity,
    _Out_writes_(Capacity) uint32_t *OutSlotsKey,
    _Out_writes_(Capacity) uint32_t *OutSlotsValue,
    _Out_writes_(Capacity) uint8_t *OutOccupied
    )
{
    uint32_t Mask;
    uint32_t Shift;
    uint32_t Index;
    uint32_t Slot;
    uint32_t Key;

    if (Keys == NULL || OutSlotsKey == NULL || OutSlotsValue == NULL ||
        OutOccupied == NULL || Capacity < NumberOfKeys * 2u ||
        (Capacity & (Capacity - 1u)) != 0u) {
        return PhWasmStatusInvalidArg;
    }

    PhWasmZeroMemory(OutOccupied, Capacity);
    Mask = Capacity - 1u;
    Shift = 32u - PhWasmCtz32(Capacity);

    for (Index = 0u; Index < NumberOfKeys; Index++) {
        Key = Keys[Index];
        Slot = PhWasmFibHash32(Key, Shift) & Mask;
        while (OutOccupied[Slot]) {
            Slot = (Slot + 1u) & Mask;
        }
        OutOccupied[Slot] = 1u;
        OutSlotsKey[Slot] = Key;
        OutSlotsValue[Slot] = Index;
    }
    return PhWasmStatusOk;
}

PH_WASM_INLINE
uint32_t
PhWasmFlatHashLookup32(
    _In_reads_(Capacity) const uint32_t *SlotsKey,
    _In_reads_(Capacity) const uint32_t *SlotsValue,
    _In_reads_(Capacity) const uint8_t *Occupied,
    _In_ uint32_t Mask,
    _In_ uint32_t Shift,
    _In_ uint32_t Key
    )
{
    uint32_t Slot;

    Slot = PhWasmFibHash32(Key, Shift) & Mask;
    while (Occupied[Slot]) {
        if (PH_WASM_LIKELY(SlotsKey[Slot] == Key)) {
            return SlotsValue[Slot];
        }
        Slot = (Slot + 1u) & Mask;
    }
    return 0xFFFFFFFFu;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchFlatHashThroughput32(
    _In_reads_(Capacity) const uint32_t *SlotsKey,
    _In_reads_(Capacity) const uint32_t *SlotsValue,
    _In_reads_(Capacity) const uint8_t *Occupied,
    _In_ uint32_t Capacity,
    _In_reads_(QueryCount) const uint32_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    )
{
    uint32_t Mask;
    uint32_t Shift;
    uint32_t Acc;
    uint32_t Round;
    uint32_t Index;

    Mask = Capacity - 1u;
    Shift = 32u - PhWasmCtz32(Capacity);
    Acc = 0u;
    for (Round = 0u; Round < Rounds; Round++) {
        for (Index = 0u; Index < QueryCount; Index++) {
            Acc += PhWasmFlatHashLookup32(
                SlotsKey,
                SlotsValue,
                Occupied,
                Mask,
                Shift,
                Queries[Index]
            );
        }
        Acc ^= Round;
    }
    return Acc;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchFlatHashLatency32(
    _In_reads_(Capacity) const uint32_t *SlotsKey,
    _In_reads_(Capacity) const uint32_t *SlotsValue,
    _In_reads_(Capacity) const uint8_t *Occupied,
    _In_ uint32_t Capacity,
    _In_reads_(QueryMask + 1u) const uint32_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    )
{
    uint32_t Mask;
    uint32_t Shift;
    uint32_t State;
    uint32_t Step;
    uint32_t Key;

    Mask = Capacity - 1u;
    Shift = 32u - PhWasmCtz32(Capacity);
    State = 0u;
    for (Step = 0u; Step < Steps; Step++) {
        Key = Queries[(State + Step) & QueryMask];
        State = PhWasmFlatHashLookup32(
            SlotsKey,
            SlotsValue,
            Occupied,
            Mask,
            Shift,
            Key
        ) ^ (State >> 3u);
    }
    return State;
}

uint32_t
PhWasmBuildFlatHash64(
    _In_reads_(NumberOfKeys) const uint64_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t Capacity,
    _Out_writes_(Capacity) uint64_t *OutSlotsKey,
    _Out_writes_(Capacity) uint32_t *OutSlotsValue,
    _Out_writes_(Capacity) uint8_t *OutOccupied
    )
{
    uint32_t Mask;
    uint32_t Shift;
    uint32_t Index;
    uint32_t Slot;
    uint64_t Key;

    if (Keys == NULL || OutSlotsKey == NULL || OutSlotsValue == NULL ||
        OutOccupied == NULL || Capacity < NumberOfKeys * 2u ||
        (Capacity & (Capacity - 1u)) != 0u) {
        return PhWasmStatusInvalidArg;
    }

    PhWasmZeroMemory(OutOccupied, Capacity);
    Mask = Capacity - 1u;
    Shift = 32u - PhWasmCtz32(Capacity);

    for (Index = 0u; Index < NumberOfKeys; Index++) {
        Key = Keys[Index];
        Slot = PhWasmFibHash64(Key, Shift) & Mask;
        while (OutOccupied[Slot]) {
            Slot = (Slot + 1u) & Mask;
        }
        OutOccupied[Slot] = 1u;
        OutSlotsKey[Slot] = Key;
        OutSlotsValue[Slot] = Index;
    }
    return PhWasmStatusOk;
}

PH_WASM_INLINE
uint32_t
PhWasmFlatHashLookup64(
    _In_reads_(Capacity) const uint64_t *SlotsKey,
    _In_reads_(Capacity) const uint32_t *SlotsValue,
    _In_reads_(Capacity) const uint8_t *Occupied,
    _In_ uint32_t Mask,
    _In_ uint32_t Shift,
    _In_ uint64_t Key
    )
{
    uint32_t Slot;

    Slot = PhWasmFibHash64(Key, Shift) & Mask;
    while (Occupied[Slot]) {
        if (PH_WASM_LIKELY(SlotsKey[Slot] == Key)) {
            return SlotsValue[Slot];
        }
        Slot = (Slot + 1u) & Mask;
    }
    return 0xFFFFFFFFu;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchFlatHashThroughput64(
    _In_reads_(Capacity) const uint64_t *SlotsKey,
    _In_reads_(Capacity) const uint32_t *SlotsValue,
    _In_reads_(Capacity) const uint8_t *Occupied,
    _In_ uint32_t Capacity,
    _In_reads_(QueryCount) const uint64_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    )
{
    uint32_t Mask;
    uint32_t Shift;
    uint32_t Acc;
    uint32_t Round;
    uint32_t Index;

    Mask = Capacity - 1u;
    Shift = 32u - PhWasmCtz32(Capacity);
    Acc = 0u;
    for (Round = 0u; Round < Rounds; Round++) {
        for (Index = 0u; Index < QueryCount; Index++) {
            Acc += PhWasmFlatHashLookup64(
                SlotsKey,
                SlotsValue,
                Occupied,
                Mask,
                Shift,
                Queries[Index]
            );
        }
        Acc ^= Round;
    }
    return Acc;
}

PH_WASM_NOINLINE
uint32_t
PhWasmBenchFlatHashLatency64(
    _In_reads_(Capacity) const uint64_t *SlotsKey,
    _In_reads_(Capacity) const uint32_t *SlotsValue,
    _In_reads_(Capacity) const uint8_t *Occupied,
    _In_ uint32_t Capacity,
    _In_reads_(QueryMask + 1u) const uint64_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    )
{
    uint32_t Mask;
    uint32_t Shift;
    uint32_t State;
    uint32_t Step;
    uint64_t Key;

    Mask = Capacity - 1u;
    Shift = 32u - PhWasmCtz32(Capacity);
    State = 0u;
    for (Step = 0u; Step < Steps; Step++) {
        Key = Queries[(State + Step) & QueryMask];
        State = PhWasmFlatHashLookup64(
            SlotsKey,
            SlotsValue,
            Occupied,
            Mask,
            Shift,
            Key
        ) ^ (State >> 3u);
    }
    return State;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
