/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashWasm.h

Abstract:

    Public ABI header for the freestanding WebAssembly (wasm32) PerfectHash
    runtime, solver, binary bundle (.phwasm1) container, and in-WASM lookup
    benchmark loops.

    All functions operate over linear memory without libc, WASI, or Emscripten
    runtime dependencies so modules compile directly via Clang + wasm-ld
    (--target=wasm32-unknown-unknown -O3 -msimd128 -nostdlib).

--*/

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__wasm__)
#define PH_WASM_EXPORT(Name) __attribute__((export_name(#Name)))
#elif defined(__GNUC__) || defined(__clang__)
#define PH_WASM_EXPORT(Name) __attribute__((visibility("default")))
#else
#define PH_WASM_EXPORT(Name)
#endif

#ifndef _In_
#define _In_
#endif
#ifndef _In_opt_
#define _In_opt_
#endif
#ifndef _Out_
#define _Out_
#endif
#ifndef _Out_opt_
#define _Out_opt_
#endif
#ifndef _Inout_
#define _Inout_
#endif
#ifndef _In_reads_
#define _In_reads_(Count)
#endif
#ifndef _In_reads_bytes_
#define _In_reads_bytes_(Count)
#endif
#ifndef _Out_writes_
#define _Out_writes_(Count)
#endif
#ifndef _Out_writes_bytes_
#define _Out_writes_bytes_(Count)
#endif

#define PH_WASM_BUNDLE_MAGIC   0x31574850u
#define PH_WASM_BUNDLE_VERSION 1u

typedef enum _PH_WASM_STATUS {
    PhWasmStatusOk = 0,
    PhWasmStatusInvalidArg = 1,
    PhWasmStatusOutOfMemory = 2,
    PhWasmStatusDuplicateKeys = 3,
    PhWasmStatusZeroKeyUnsupported = 4,
    PhWasmStatusDownsizeFailed = 5,
    PhWasmStatusSolveFailed = 6,
    PhWasmStatusCorruptBundle = 7,
    PhWasmStatusVerifyFailed = 8,
    PhWasmStatusUnsupportedHash = 9
} PH_WASM_STATUS;

typedef enum _PH_WASM_ALGORITHM_ID {
    PhWasmAlgorithmNull = 0,
    PhWasmAlgorithmChm01 = 1,
    PhWasmAlgorithmCompactPilot = 2
} PH_WASM_ALGORITHM_ID;

typedef enum _PH_WASM_HASH_FUNCTION_ID {
    PhWasmHashNull = 0,
    PhWasmHashMultiplyShiftR = 1,
    PhWasmHashMultiplyShiftRX = 2,
    PhWasmHashMulshrolate2RX = 3,
    PhWasmHashMulshrolate4RX = 4,
    PhWasmHashXorShiftMultiplyRX = 5,
    PhWasmHashMultiplyXorShiftMultiplyRX = 6
} PH_WASM_HASH_FUNCTION_ID;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// Chm01 options and table metadata shared by descriptors and .phwasm1
// bundles.  In WASM the three Chm01 exports take one i32 by value.
// Give the union the calling convention of AsULong so Clang does not
// pass the address of a copy.  The C++ adapters below pass the same
// word explicitly because transparent_union is a C extension.
//
// Take function pointers in the calling language.  On wasm32, C++
// pointers refer to adapters with a different calling convention.
// For callbacks shared by C and C++, use uint32_t or PCPH_WASM_FLAGS.
//

#if defined(__wasm__) && defined(__clang__) && !defined(__cplusplus)
typedef union __attribute__((transparent_union)) _PH_WASM_FLAGS {
#else
typedef union _PH_WASM_FLAGS {
#endif
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bit 0.  Partition the vertex space into two disjoint banks.
        //

        uint32_t Bipartite:1;

        //
        // Bit 1.  Use Lemire FastRange32 to reduce each hash to its bank.
        // Implies Bipartite.
        //

        uint32_t FastRange:1;

        //
        // Bit 2.  Store Chm01 assignments as uint16_t instead of uint32_t.
        //

        uint32_t Assigned16:1;

        //
        // Bit 3.  Skew the FastRange bank boundary for asymmetric cache
        // placement.  Implies FastRange.
        //

        uint32_t CacheSkew:1;

        //
        // Bit 4.  The .phwasm1 bundle includes the original keys payload.
        //

        uint32_t EmbeddedKeys:1;

        //
        // Bit 5.  The original keys are 64-bit uint64_t values.
        //

        uint32_t Keys64Bit:1;

        //
        // Bit 6.  DownsizeBitmap selects the bits used to downsize 64-bit
        // keys to 32-bit values for hashing.
        //

        uint32_t KeysDownsized:1;

        //
        // Bit 7.  Draw raw random multipliers without forcing odd seeds.
        //

        uint32_t DisableOdd:1;

        //
        // Bits 8 through 31 are unused and must be zero.
        //

        uint32_t Unused:24;
    };
} PH_WASM_FLAGS, *PPH_WASM_FLAGS;
typedef const PH_WASM_FLAGS *PCPH_WASM_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_WASM_FLAGS) == sizeof(uint32_t),
    "PH_WASM_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_WASM_FLAGS) == sizeof(uint32_t),
    "PH_WASM_FLAGS size mismatch."
);
#endif

static inline
int
IsValidPhWasmFlags(
    _In_ PCPH_WASM_FLAGS Flags
    )
{
#ifdef __cplusplus
    //
    // The low byte comes first in the WASM ABI.  Inspect the bytes so
    // callers can initialize either integer member or the bit fields.
    //

    const unsigned char *Bytes;

    Bytes = reinterpret_cast<const unsigned char *>(Flags);
    return Flags != NULL && (Bytes[1] | Bytes[2] | Bytes[3]) == 0;
#else
    return Flags != NULL && Flags->Unused == 0u;
#endif
}

//
// Fixed 136-byte little-endian binary header for .phwasm1 table bundles.
// Followed by TablePayloadBytes (padded to 8 bytes) and optional
// KeysPayloadBytes (uint32_t[NumberOfKeys] or uint64_t[NumberOfKeys]).
//

typedef struct _PH_WASM_BUNDLE_HEADER {
    uint32_t Magic;
    uint32_t Version;
    uint32_t AlgorithmId;
    uint32_t HashFunctionId;
    PH_WASM_FLAGS Flags;
    uint32_t KeySizeInBytes;
    uint32_t OriginalKeySizeInBytes;
    uint32_t AssignedElementSizeInBytes;
    uint32_t NumberOfKeys;
    uint32_t NumberOfTableElements;
    uint32_t Bank1Elements;
    uint32_t Bank2Elements;
    uint32_t HashMask;
    uint32_t IndexMask;
    uint32_t Seed1;
    uint32_t Seed2;
    uint32_t Seed3;
    uint32_t Seed4;
    uint32_t Seed5;
    uint32_t SolveAttempts;
    uint64_t DownsizeBitmap;
    uint64_t GlobalSeed;
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;
    uint32_t RemapCount;
    uint64_t TotalBuckets;
    uint64_t TotalSlots;
    uint32_t TablePayloadBytes;
    uint32_t KeysPayloadBytes;
} PH_WASM_BUNDLE_HEADER, *PPH_WASM_BUNDLE_HEADER;
typedef const PH_WASM_BUNDLE_HEADER *PCPH_WASM_BUNDLE_HEADER;

#if defined(__cplusplus)
static_assert(
    sizeof(PH_WASM_BUNDLE_HEADER) == 136u,
    "PH_WASM_BUNDLE_HEADER must remain exactly 136 bytes."
);
static_assert(
    offsetof(PH_WASM_BUNDLE_HEADER, Flags) == 16u,
    "PH_WASM_BUNDLE_HEADER flags offset mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_WASM_BUNDLE_HEADER) == 136u,
    "PH_WASM_BUNDLE_HEADER must remain exactly 136 bytes."
);
_Static_assert(
    offsetof(PH_WASM_BUNDLE_HEADER, Flags) == 16u,
    "PH_WASM_BUNDLE_HEADER flags offset mismatch."
);
#endif

//
// 120-byte live table descriptor exposed in WASM linear memory so JavaScript
// and the dynamic RawDog WASM bytecode emitter can read table geometry and
// linear-memory byte offsets without per-field FFI calls.
//

typedef struct _PH_WASM_TABLE_DESCRIPTOR {
    uint32_t AlgorithmId;
    uint32_t HashFunctionId;
    PH_WASM_FLAGS Flags;
    uint32_t KeySizeInBytes;
    uint32_t OriginalKeySizeInBytes;
    uint32_t AssignedElementSizeInBytes;
    uint32_t NumberOfKeys;
    uint32_t NumberOfTableElements;
    uint32_t Bank1Elements;
    uint32_t Bank2Elements;
    uint32_t HashMask;
    uint32_t IndexMask;
    uint32_t Seed1;
    uint32_t Seed2;
    uint32_t Seed3;
    uint32_t Seed4;
    uint32_t Seed5;
    uint32_t SolveAttempts;
    uint64_t DownsizeBitmap;
    uint64_t GlobalSeed;
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;
    uint32_t RemapCount;
    uint32_t TableDataByteOffset;
    uint32_t RemapDataByteOffset;
    uint32_t TableBytes;
    uint32_t BitsPerKeyX100;
} PH_WASM_TABLE_DESCRIPTOR, *PPH_WASM_TABLE_DESCRIPTOR;
typedef const PH_WASM_TABLE_DESCRIPTOR *PCPH_WASM_TABLE_DESCRIPTOR;

#if defined(__cplusplus)
static_assert(
    sizeof(PH_WASM_TABLE_DESCRIPTOR) == 120u,
    "PH_WASM_TABLE_DESCRIPTOR must remain 120 bytes."
);
static_assert(
    offsetof(PH_WASM_TABLE_DESCRIPTOR, Flags) == 8u,
    "PH_WASM_TABLE_DESCRIPTOR flags offset mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_WASM_TABLE_DESCRIPTOR) == 120u,
    "PH_WASM_TABLE_DESCRIPTOR must remain 120 bytes."
);
_Static_assert(
    offsetof(PH_WASM_TABLE_DESCRIPTOR, Flags) == 8u,
    "PH_WASM_TABLE_DESCRIPTOR flags offset mismatch."
);
#endif

PH_WASM_EXPORT(PhWasmGetAbiVersion)
uint32_t
PhWasmGetAbiVersion(
    void
    );

PH_WASM_EXPORT(PhWasmResetHeap)
void
PhWasmResetHeap(
    void
    );

PH_WASM_EXPORT(PhWasmGetHeapMark)
uint32_t
PhWasmGetHeapMark(
    void
    );

PH_WASM_EXPORT(PhWasmRewindHeap)
void
PhWasmRewindHeap(
    _In_ uint32_t HeapMark
    );

PH_WASM_EXPORT(PhWasmAlloc)
void *
PhWasmAlloc(
    _In_ uint32_t SizeInBytes,
    _In_ uint32_t Alignment
    );

PH_WASM_EXPORT(PhWasmGetHeapUsedBytes)
uint32_t
PhWasmGetHeapUsedBytes(
    void
    );

PH_WASM_EXPORT(PhWasmGenerateKeys32)
uint32_t
PhWasmGenerateKeys32(
    _In_ uint64_t Seed,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t AllowZero,
    _Out_writes_(NumberOfKeys) uint32_t *OutKeys
    );

PH_WASM_EXPORT(PhWasmGenerateKeys64)
uint32_t
PhWasmGenerateKeys64(
    _In_ uint64_t Seed,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t DownsizeFriendly,
    _Out_writes_(NumberOfKeys) uint64_t *OutKeys
    );

PH_WASM_EXPORT(PhWasmPrepareQueries32)
uint32_t
PhWasmPrepareQueries32(
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t QueryCount,
    _In_ uint64_t ShuffleSeed,
    _Out_writes_(QueryCount) uint32_t *OutQueries
    );

PH_WASM_EXPORT(PhWasmPrepareQueries64)
uint32_t
PhWasmPrepareQueries64(
    _In_reads_(NumberOfKeys) const uint64_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t QueryCount,
    _In_ uint64_t ShuffleSeed,
    _Out_writes_(QueryCount) uint64_t *OutQueries
    );

#if !defined(__wasm__) || !defined(__cplusplus)

PH_WASM_EXPORT(PhWasmSolveChm01)
uint32_t
PhWasmSolveChm01(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t HashFunctionId,
    _In_ PH_WASM_FLAGS Flags,
    _In_ uint32_t MaxSolveAttempts,
    _In_ uint64_t RngSeed,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    );

PH_WASM_EXPORT(PhWasmBuildChm01FromSeeds)
uint32_t
PhWasmBuildChm01FromSeeds(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t HashFunctionId,
    _In_ PH_WASM_FLAGS Flags,
    _In_ uint32_t Seed1,
    _In_ uint32_t Seed2,
    _In_ uint32_t Seed3,
    _In_ uint32_t Seed4,
    _In_ uint32_t Seed5,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    );

PH_WASM_EXPORT(PhWasmBuildChm01FromSeedsEx)
uint32_t
PhWasmBuildChm01FromSeedsEx(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t HashFunctionId,
    _In_ PH_WASM_FLAGS Flags,
    _In_ uint32_t Bank1Elements,
    _In_ uint32_t Bank2Elements,
    _In_ uint32_t Seed1,
    _In_ uint32_t Seed2,
    _In_ uint32_t Seed3,
    _In_ uint32_t Seed4,
    _In_ uint32_t Seed5,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    );

#else

//
// Clang C++ cannot declare a transparent union. Keep the public by-value
// type and forward its representation to the C exports as an i32.
//

namespace PhWasmAbi
{
    uint32_t
    PhWasmSolveChm01(
        const void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
        uint64_t, PPH_WASM_TABLE_DESCRIPTOR *
        );
    uint32_t
    PhWasmBuildChm01FromSeeds(
        const void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, uint32_t, uint32_t, uint32_t, PPH_WASM_TABLE_DESCRIPTOR *
        );
    uint32_t
    PhWasmBuildChm01FromSeedsEx(
        const void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
        PPH_WASM_TABLE_DESCRIPTOR *
        );
}

extern "C++" {

inline
uint32_t
PhWasmSolveChm01(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t HashFunctionId,
    _In_ PH_WASM_FLAGS Flags,
    _In_ uint32_t MaxSolveAttempts,
    _In_ uint64_t RngSeed,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    ) noexcept
{
    return PhWasmAbi::PhWasmSolveChm01(
        Keys, NumberOfKeys, KeySizeInBytes, HashFunctionId,
        __builtin_bit_cast(uint32_t, Flags),
        MaxSolveAttempts, RngSeed, OutTable
    );
}

inline
uint32_t
PhWasmBuildChm01FromSeeds(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t HashFunctionId,
    _In_ PH_WASM_FLAGS Flags,
    _In_ uint32_t Seed1,
    _In_ uint32_t Seed2,
    _In_ uint32_t Seed3,
    _In_ uint32_t Seed4,
    _In_ uint32_t Seed5,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    ) noexcept
{
    return PhWasmAbi::PhWasmBuildChm01FromSeeds(
        Keys, NumberOfKeys, KeySizeInBytes, HashFunctionId,
        __builtin_bit_cast(uint32_t, Flags),
        Seed1, Seed2, Seed3, Seed4, Seed5, OutTable
    );
}

inline
uint32_t
PhWasmBuildChm01FromSeedsEx(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t HashFunctionId,
    _In_ PH_WASM_FLAGS Flags,
    _In_ uint32_t Bank1Elements,
    _In_ uint32_t Bank2Elements,
    _In_ uint32_t Seed1,
    _In_ uint32_t Seed2,
    _In_ uint32_t Seed3,
    _In_ uint32_t Seed4,
    _In_ uint32_t Seed5,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    ) noexcept
{
    return PhWasmAbi::PhWasmBuildChm01FromSeedsEx(
        Keys, NumberOfKeys, KeySizeInBytes, HashFunctionId,
        __builtin_bit_cast(uint32_t, Flags),
        Bank1Elements, Bank2Elements,
        Seed1, Seed2, Seed3, Seed4, Seed5, OutTable
    );
}

}

#endif

PH_WASM_EXPORT(PhWasmSolveCompactPilot)
uint32_t
PhWasmSolveCompactPilot(
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint32_t MaxSolveAttempts,
    _In_ uint64_t BaseSeed,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable
    );

PH_WASM_EXPORT(PhWasmLoadBundle)
uint32_t
PhWasmLoadBundle(
    _In_reads_bytes_(BundleSizeInBytes) const uint8_t *BundleBytes,
    _In_ uint32_t BundleSizeInBytes,
    _Out_ PH_WASM_TABLE_DESCRIPTOR **OutTable,
    _Out_opt_ uint32_t *OutEmbeddedKeysOffset
    );

PH_WASM_EXPORT(PhWasmExportBundleSize)
uint32_t
PhWasmExportBundleSize(
    _In_ PCPH_WASM_TABLE_DESCRIPTOR Table,
    _In_ uint32_t IncludeKeys
    );

PH_WASM_EXPORT(PhWasmExportBundle)
uint32_t
PhWasmExportBundle(
    _In_ PCPH_WASM_TABLE_DESCRIPTOR Table,
    _In_opt_ const void *Keys,
    _In_ uint32_t IncludeKeys,
    _Out_writes_bytes_(BufferSizeInBytes) uint8_t *OutBuffer,
    _In_ uint32_t BufferSizeInBytes,
    _Out_ uint32_t *OutBytesWritten
    );

PH_WASM_EXPORT(PhWasmVerifyTable)
uint32_t
PhWasmVerifyTable(
    _In_ PCPH_WASM_TABLE_DESCRIPTOR Table,
    _In_ const void *Keys,
    _In_ uint32_t NumberOfKeys
    );

PH_WASM_EXPORT(PhWasmLookup32)
uint32_t
PhWasmLookup32(
    _In_ PCPH_WASM_TABLE_DESCRIPTOR Table,
    _In_ uint32_t Key
    );

PH_WASM_EXPORT(PhWasmLookup64)
uint32_t
PhWasmLookup64(
    _In_ PCPH_WASM_TABLE_DESCRIPTOR Table,
    _In_ uint64_t Key
    );

PH_WASM_EXPORT(PhWasmBenchThroughput32)
uint32_t
PhWasmBenchThroughput32(
    _In_ PCPH_WASM_TABLE_DESCRIPTOR Table,
    _In_reads_(QueryCount) const uint32_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    );

PH_WASM_EXPORT(PhWasmBenchThroughput64)
uint32_t
PhWasmBenchThroughput64(
    _In_ PCPH_WASM_TABLE_DESCRIPTOR Table,
    _In_reads_(QueryCount) const uint64_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    );

PH_WASM_EXPORT(PhWasmBenchLatency32)
uint32_t
PhWasmBenchLatency32(
    _In_ PCPH_WASM_TABLE_DESCRIPTOR Table,
    _In_reads_(QueryMask + 1u) const uint32_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    );

PH_WASM_EXPORT(PhWasmBenchLatency64)
uint32_t
PhWasmBenchLatency64(
    _In_ PCPH_WASM_TABLE_DESCRIPTOR Table,
    _In_reads_(QueryMask + 1u) const uint64_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    );

//
// Fair in-WASM baselines compiled at identical -O3 optimization level:
//   1. Branchless sorted lower-bound binary search (4 B/key or 8 B/key)
//   2. Open-addressed power-of-two linear-probing flat hash table (50% load)
//

PH_WASM_EXPORT(PhWasmBuildSortedBaseline32)
uint32_t
PhWasmBuildSortedBaseline32(
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _Out_writes_(NumberOfKeys) uint32_t *OutSortedKeys
    );

PH_WASM_EXPORT(PhWasmBuildSortedBaseline64)
uint32_t
PhWasmBuildSortedBaseline64(
    _In_reads_(NumberOfKeys) const uint64_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _Out_writes_(NumberOfKeys) uint64_t *OutSortedKeys
    );

PH_WASM_EXPORT(PhWasmBenchBinarySearchThroughput32)
uint32_t
PhWasmBenchBinarySearchThroughput32(
    _In_reads_(NumberOfKeys) const uint32_t *SortedKeys,
    _In_ uint32_t NumberOfKeys,
    _In_reads_(QueryCount) const uint32_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    );

PH_WASM_EXPORT(PhWasmBenchBinarySearchLatency32)
uint32_t
PhWasmBenchBinarySearchLatency32(
    _In_reads_(NumberOfKeys) const uint32_t *SortedKeys,
    _In_ uint32_t NumberOfKeys,
    _In_reads_(QueryMask + 1u) const uint32_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    );

PH_WASM_EXPORT(PhWasmBenchBinarySearchThroughput64)
uint32_t
PhWasmBenchBinarySearchThroughput64(
    _In_reads_(NumberOfKeys) const uint64_t *SortedKeys,
    _In_ uint32_t NumberOfKeys,
    _In_reads_(QueryCount) const uint64_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    );

PH_WASM_EXPORT(PhWasmBenchBinarySearchLatency64)
uint32_t
PhWasmBenchBinarySearchLatency64(
    _In_reads_(NumberOfKeys) const uint64_t *SortedKeys,
    _In_ uint32_t NumberOfKeys,
    _In_reads_(QueryMask + 1u) const uint64_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    );

PH_WASM_EXPORT(PhWasmFlatHashCapacity)
uint32_t
PhWasmFlatHashCapacity(
    _In_ uint32_t NumberOfKeys
    );

PH_WASM_EXPORT(PhWasmBuildFlatHash32)
uint32_t
PhWasmBuildFlatHash32(
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t Capacity,
    _Out_writes_(Capacity) uint32_t *OutSlotsKey,
    _Out_writes_(Capacity) uint32_t *OutSlotsValue,
    _Out_writes_(Capacity) uint8_t *OutOccupied
    );

PH_WASM_EXPORT(PhWasmBenchFlatHashThroughput32)
uint32_t
PhWasmBenchFlatHashThroughput32(
    _In_reads_(Capacity) const uint32_t *SlotsKey,
    _In_reads_(Capacity) const uint32_t *SlotsValue,
    _In_reads_(Capacity) const uint8_t *Occupied,
    _In_ uint32_t Capacity,
    _In_reads_(QueryCount) const uint32_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    );

PH_WASM_EXPORT(PhWasmBenchFlatHashLatency32)
uint32_t
PhWasmBenchFlatHashLatency32(
    _In_reads_(Capacity) const uint32_t *SlotsKey,
    _In_reads_(Capacity) const uint32_t *SlotsValue,
    _In_reads_(Capacity) const uint8_t *Occupied,
    _In_ uint32_t Capacity,
    _In_reads_(QueryMask + 1u) const uint32_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    );

PH_WASM_EXPORT(PhWasmBuildFlatHash64)
uint32_t
PhWasmBuildFlatHash64(
    _In_reads_(NumberOfKeys) const uint64_t *Keys,
    _In_ uint32_t NumberOfKeys,
    _In_ uint32_t Capacity,
    _Out_writes_(Capacity) uint64_t *OutSlotsKey,
    _Out_writes_(Capacity) uint32_t *OutSlotsValue,
    _Out_writes_(Capacity) uint8_t *OutOccupied
    );

PH_WASM_EXPORT(PhWasmBenchFlatHashThroughput64)
uint32_t
PhWasmBenchFlatHashThroughput64(
    _In_reads_(Capacity) const uint64_t *SlotsKey,
    _In_reads_(Capacity) const uint32_t *SlotsValue,
    _In_reads_(Capacity) const uint8_t *Occupied,
    _In_ uint32_t Capacity,
    _In_reads_(QueryCount) const uint64_t *Queries,
    _In_ uint32_t QueryCount,
    _In_ uint32_t Rounds
    );

PH_WASM_EXPORT(PhWasmBenchFlatHashLatency64)
uint32_t
PhWasmBenchFlatHashLatency64(
    _In_reads_(Capacity) const uint64_t *SlotsKey,
    _In_reads_(Capacity) const uint32_t *SlotsValue,
    _In_reads_(Capacity) const uint8_t *Occupied,
    _In_ uint32_t Capacity,
    _In_reads_(QueryMask + 1u) const uint64_t *Queries,
    _In_ uint32_t QueryMask,
    _In_ uint32_t Steps
    );

#ifdef __cplusplus
}
#endif
