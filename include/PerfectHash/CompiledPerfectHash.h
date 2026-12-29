/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CompiledPerfectHash.h

Abstract:

    This is the main public header file for the compiled perfect hash library.
    It defines structures and functions related to loading and using compiled
    perfect hash tables.

--*/

#ifndef _COMPILED_PERFECT_HASH_H_
#define _COMPILED_PERFECT_HASH_H_

#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_ARM64) && \
    defined(PH_ENABLE_MSVC_ARM64_SVE2_BITPERM) && \
    ((0 - PH_ENABLE_MSVC_ARM64_SVE2_BITPERM - 1) == 1 || \
     (PH_ENABLE_MSVC_ARM64_SVE2_BITPERM + 0) != 0)
#define CPH_MSVC_ARM64_SVE2_BITPERM 1
#else
#define CPH_MSVC_ARM64_SVE2_BITPERM 0
#endif

#if (defined(__ARM_FEATURE_SVE2_BITPERM) || CPH_MSVC_ARM64_SVE2_BITPERM) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#include <arm_sve.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

//
// Static inline C versions of rotate and bit extraction.
//

//
// Equivalent to _rotl intrinsic on x64.
//

static inline
uint32_t
RotateLeft32_C(
    uint32_t Value,
    uint32_t Count
    )
{
    Count &= 31u;
    return (Value << Count) | (Value >> ((0u - Count) & 31u));
}

//
// Equivalent to _rotr intrinsic on x64.
//

static inline
uint32_t
RotateRight32_C(
    uint32_t Value,
    uint32_t Count
    )
{
    Count &= 31u;
    return (Value >> Count) | (Value << ((0u - Count) & 31u));
}

//
// Equivalent to _rotl64 intrinsic on x64.
//

static inline
uint64_t
RotateLeft64_C(
    uint64_t Value,
    uint64_t Count
    )
{
    Count &= 63u;
    return (Value << Count) | (Value >> ((0u - Count) & 63u));
}

//
// Equivalent to _rotr64 intrinsic on x64.
//

static inline
uint64_t
RotateRight64_C(
    uint64_t Value,
    uint64_t Count
    )
{
    Count &= 63u;
    return (Value >> Count) | (Value << ((0u - Count) & 63u));
}

//
// Equivalent to _pext_u64 intrinsic on x64.
//

static inline
uint64_t
ExtractBits64_C(
    uint64_t Value,
    uint64_t Mask
    )
{
    uint64_t Result = 0;
    uint64_t BitPosition = 0;

    while (Mask != 0) {
        if (Mask & 1) {
            Result |= (Value & 1) << BitPosition;
            BitPosition++;
        }

        Mask >>= 1;
        Value >>= 1;
    }

    return Result;
}

//
// Software CRC32C (Castagnoli) fallback.
//

static inline
uint32_t
Crc32cU8_C(
    uint32_t Crc,
    uint8_t Value
    )
{
    uint32_t Index;
    uint32_t Mask;

    Crc ^= Value;
    for (Index = 0; Index < 8; Index++) {
        Mask = (uint32_t)-(int)(Crc & 1);
        Crc = (Crc >> 1) ^ (0x82F63B78u & Mask);
    }
    return Crc;
}

static inline
uint32_t
Crc32u32_C(
    uint32_t Crc,
    uint32_t Value
    )
{
    Crc = Crc32cU8_C(Crc, (uint8_t)Value);
    Crc = Crc32cU8_C(Crc, (uint8_t)(Value >> 8));
    Crc = Crc32cU8_C(Crc, (uint8_t)(Value >> 16));
    Crc = Crc32cU8_C(Crc, (uint8_t)(Value >> 24));
    return Crc;
}

//
// Platform-dependent defines.
//

#ifdef _WIN32

#include <sal.h>

//
// The intrinsics headers trigger a lot of warnings when /Wall is on.
//

#pragma warning(push)
#pragma warning(disable: 4255 4514 4668 4820 28251)
#include <intrin.h>
#if defined(_M_IX86) || defined(_M_X64)
#include <mmintrin.h>
#endif
#pragma warning(pop)

#if defined(_M_ARM64)
#define RotateRight32 _rotr
#define RotateLeft32  _rotl
#define RotateRight64 _rotr64
#define RotateLeft64  _rotl64
#if (defined(__ARM_FEATURE_SVE2_BITPERM) || CPH_MSVC_ARM64_SVE2_BITPERM) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
static inline
uint64_t
ExtractBits64Sve2BitPerm(
    uint64_t Value,
    uint64_t Mask
    )
{
    svuint64_t Vec;
    svuint64_t Extracted;

    Vec = svdup_n_u64(Value);
    Extracted = svbext_n_u64(Vec, Mask);
    return svlastb_u64(svptrue_pat_b64(SV_VL1), Extracted);
}
#define ExtractBits64 ExtractBits64Sve2BitPerm
#else
#define ExtractBits64 ExtractBits64_C
#endif
#define Crc32u32      __crc32cw
// PMCCNTR_EL0: S3_3_C9_C13_0, matching Windows ReadTimeStampCounter().
#define __rdtsc() ((uint64_t)_ReadStatusReg(0x5ce8))
#endif

#define DEBUGBREAK __debugbreak
#define CPHCALLTYPE __stdcall
#ifndef FORCEINLINE
#define FORCEINLINE __forceinline
#endif
#elif defined(__linux__) || defined(__APPLE__)
#define CPHCALLTYPE
#if defined(__clang__) || defined(__GNUC__)
#   if defined(__aarch64__) || defined(__arm64__)

#define RotateRight32 RotateRight32_C
#define RotateLeft32  RotateLeft32_C
#define RotateRight64 RotateRight64_C
#define RotateLeft64  RotateLeft64_C
#if (defined(__ARM_FEATURE_SVE2_BITPERM) || CPH_MSVC_ARM64_SVE2_BITPERM) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
static inline
uint64_t
ExtractBits64Sve2BitPerm(
    uint64_t Value,
    uint64_t Mask
    )
{
    svuint64_t Vec;
    svuint64_t Extracted;

    Vec = svdup_n_u64(Value);
    Extracted = svbext_n_u64(Vec, Mask);
    return svlastb_u64(svptrue_pat_b64(SV_VL1), Extracted);
}
#define ExtractBits64 ExtractBits64Sve2BitPerm
#else
#define ExtractBits64 ExtractBits64_C
#endif
#define Crc32u32      Crc32u32_C

#   else // !arm64
#       include <x86intrin.h>

#define RotateRight32 _rotr
#define RotateLeft32  _rotl
#define RotateRight64 RotateRight64_C
#define RotateLeft64  RotateLeft64_C
#ifdef __BMI2__
#define ExtractBits64 _pext_u64
#else
#define ExtractBits64 ExtractBits64_C
#endif
#ifdef __SSE4_2__
#define Crc32u32      _mm_crc32_u32
#else
#define Crc32u32      Crc32u32_C
#endif

#   endif // arm64
#else
#error Unrecognized compiler.
#endif

#ifndef PH_UNITY
#include "no_sal2.h"
#endif
#ifndef FORCEINLINE
#define FORCEINLINE static inline __attribute__((always_inline))
#define DEBUGBREAK __builtin_trap
#endif
#else
#error Unsupported platform.
#endif

#if defined(COMPILED_PERFECT_HASH_DLL_BUILD)
#define CPHAPI __declspec(dllexport)
#elif defined(COMPILED_PERFECT_HASH_EXE_BUILD)
#define CPHAPI __declspec(dllimport)
#else
#define CPHAPI
#endif

#if defined(COMPILED_PERFECT_HASH_DLL_BUILD)
#define CPHAPI __declspec(dllexport)
#elif defined(COMPILED_PERFECT_HASH_EXE_BUILD)
#define CPHAPI __declspec(dllimport)
#else
#define CPHAPI
#endif

#if defined(_WIN32) && defined(_M_X64)

#define RotateRight32 _rotr
#define RotateLeft32  _rotl
#define RotateRight64 _rotr64
#define RotateLeft64  _rotl64
#define ExtractBits64 _pext_u64
#define Crc32u32      _mm_crc32_u32

//
// Define start/end markers for IACA.
//

#define IACA_VC_START() __writegsbyte(111, 111)
#define IACA_VC_END()   __writegsbyte(222, 222)

#else
#define IACA_VC_START()
#define IACA_VC_END()
#endif

#ifdef __APPLE__
#ifdef __arm64__
#include <time.h>
#define __rdtsc() clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
#endif
#endif

#ifdef __linux__
#if defined(__aarch64__) || defined(__arm64__)
#include <time.h>
static inline uint64_t
__rdtsc(void)
{
    struct timespec ts;
#if defined(CLOCK_MONOTONIC_RAW)
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return ((uint64_t)ts.tv_sec * 1000000000ull) + (uint64_t)ts.tv_nsec;
}
#endif
#endif
//
// Define the main functions exposed by a compiled perfect hash table: index,
// lookup, insert and delete.
//

typedef
CPHAPI
CPHINDEX
(CPHCALLTYPE COMPILED_PERFECT_HASH_TABLE_INDEX)(
    _In_ CPHKEY Key
    );
/*++

Routine Description:

    Looks up given key in a compiled perfect hash table and returns its index.

    N.B. If the given key did not appear in the original set from which the
         hash table was created, the behavior of this routine is undefined.
         (In practice, the key will hash to either an existing key's location
         or an empty slot, so there is potential for returning a non-unique
         index.)

Arguments:

    Key - Supplies the key to look up.

Return Value:

    The index associated with the given key.

--*/
typedef COMPILED_PERFECT_HASH_TABLE_INDEX *PCOMPILED_PERFECT_HASH_TABLE_INDEX;

typedef
CPHAPI
CPHVALUE
(CPHCALLTYPE COMPILED_PERFECT_HASH_TABLE_LOOKUP)(
    _In_ CPHKEY Key
    );
/*++

Routine Description:

    Looks up given key in a compiled perfect hash table and returns the value
    present.  If no insertion has taken place for this key, this routine
    guarantees to return 0 as the value.

    N.B. If the given key did not appear in the original set from which the
         hash table was created, the behavior of this routine is undefined.
         (In practice, the value returned will be the value for some other
         key in the table that hashes to the same location, or, potentially,
         an empty slot in the table.)

Arguments:

    Key - Supplies the key to look up.

Return Value:

    The value at the given location.

--*/
typedef COMPILED_PERFECT_HASH_TABLE_LOOKUP *PCOMPILED_PERFECT_HASH_TABLE_LOOKUP;


typedef
CPHAPI
CPHVALUE
(CPHCALLTYPE COMPILED_PERFECT_HASH_TABLE_INSERT)(
    _In_ CPHKEY Key,
    _In_ CPHVALUE Value
    );
/*++

Routine Description:

    Inserts value at key into a compiled hash table, and returns the previously
    set value (which will be 0 if no prior insert occurred).

    N.B. If the given key did not appear in the original set from which the
         hash table was created, the behavior of this routine is undefined.
         (In practice, the key will hash to either an existing key's location
         or an empty slot, so there is potential to corrupt the table in the
         sense that previously inserted values will be trampled over.)

Arguments:

    Key - Supplies the key for which the value will be inserted.

    Value - Supplies the value to insert.

Return Value:

    Previous value at the relevant table location prior to this insertion.

--*/
typedef COMPILED_PERFECT_HASH_TABLE_INSERT
      *PCOMPILED_PERFECT_HASH_TABLE_INSERT;


typedef
CPHAPI
CPHVALUE
(CPHCALLTYPE COMPILED_PERFECT_HASH_TABLE_DELETE)(
    _In_ CPHKEY Key
    );
/*++

Routine Description:

    Deletes a key from a perfect hash table, optionally returning the value
    prior to deletion back to the caller.  Deletion simply clears the value
    associated with the key, and thus, is a simple O(1) operation.  Deleting
    a key that has not yet been inserted has no effect other than potentially
    returning 0 as the previous value.  That is, a caller can safely issue
    deletes of keys regardless of whether or not said keys were inserted first.

    N.B. If the given key did not appear in the original set from which the
         hash table was created, the behavior of this routine is undefined.
         (In practice, the key will hash to either an existing key's location
         or an empty slot, so there is potential to corrupt the table in the
         sense that a previously inserted value for an unrelated, valid key
         will be cleared.)

Arguments:

    Key - Supplies the key to delete.

Return Value:

    Previous value at the given key's location prior to deletion.  If no prior
    insertion, the previous value is guaranteed to be 0.

--*/
typedef COMPILED_PERFECT_HASH_TABLE_DELETE *PCOMPILED_PERFECT_HASH_TABLE_DELETE;

typedef
CPHAPI
CPHVALUE
(CPHCALLTYPE COMPILED_PERFECT_HASH_TABLE_INTERLOCKED_INCREMENT)(
    _In_ CPHKEY Key
    );
/*++

Routine Description:

    Increments the value associated with a key.

Arguments:

    Key - Supplies the key to increment.

Return Value:

    The value at the given key after the increment.

--*/
typedef COMPILED_PERFECT_HASH_TABLE_INTERLOCKED_INCREMENT
      *PCOMPILED_PERFECT_HASH_TABLE_INTERLOCKED_INCREMENT;

//
// With embedded keys, IndexBsearchBranchless and IndexLinear share the
// Index signature and return (CPHINDEX)-1 on a miss. Use the original key
// width even when Index internally downsizes its input. Search-based
// increments return zero without writing on a miss. As with Index, the
// perfect hash callbacks require an original key.
//
// Increment* has the same signature as InterlockedIncrement*. By default
// it updates TableValues non-atomically for a single writer. On Windows
// x64 the exported Increment* callbacks can use per-thread counters instead.
// Their return value then reflects the local count, not the aggregate.
//

typedef COMPILED_PERFECT_HASH_TABLE_INTERLOCKED_INCREMENT
        COMPILED_PERFECT_HASH_TABLE_INCREMENT,
       *PCOMPILED_PERFECT_HASH_TABLE_INCREMENT;

#ifdef _WIN32
//
// Supply Count zeroed rows, each with a reserved 64-byte header followed
// by a private copy of TableValues. Count must be a power of two. Align
// the buffer and row stride to 64 bytes. When every row is claimed, extra
// threads use an interlocked increment of the shared table. Configure only
// with callbacks stopped. Pass (NULL, 0, 0) to detach, then sum the rows
// into the shared table and release the caller-owned buffer.
//

typedef
BOOLEAN
(CPHCALLTYPE COMPILED_PERFECT_HASH_CONFIGURE_THREAD_COUNTERS)(
    _In_opt_ PVOID Buffer,
    _In_ ULONG StrideInBytes,
    _In_ ULONG Count
    );
#endif

//
// Typedefs of methods for testing and benchmarking.
//

typedef
_Success_(return == 0)
ULONG
(CPHCALLTYPE TEST_COMPILED_PERFECT_HASH_TABLE)(
    _In_opt_ BOOLEAN DebugBreakOnFailure
    );
/*++

Routine Description:

    Tests a compiled perfect hash table for correctness.

Arguments:

    DebugBreakOnFailure - Supplies a boolean flag that indicates whether or
        not a __debugbreak() should be issued as soon as a test fails.

Return Value:

    The number of failed tests.  If 0, all tests passed.

--*/
typedef TEST_COMPILED_PERFECT_HASH_TABLE *PTEST_COMPILED_PERFECT_HASH_TABLE;

typedef
ULONG
(CPHCALLTYPE BENCHMARK_FULL_COMPILED_PERFECT_HASH_TABLE)(
    _In_ ULONG Seconds
    );
/*++

Routine Description:

    Benchmarks the time it takes to insert all keys into a table, lookup the
    inserted value, then delete all keys.

Arguments:

    Seconds - TBD.

Return Value:

    Number of cycles.

--*/
typedef BENCHMARK_FULL_COMPILED_PERFECT_HASH_TABLE
      *PBENCHMARK_FULL_COMPILED_PERFECT_HASH_TABLE;

typedef
ULONG
(CPHCALLTYPE BENCHMARK_INDEX_COMPILED_PERFECT_HASH_TABLE)(
    _In_ ULONG Seconds
    );
/*++

Routine Description:

    Benchmarks the time it takes to perform just the Index() operation.

Arguments:

    Seconds - TBD.

Return Value:

    Number of cycles.

--*/
typedef BENCHMARK_INDEX_COMPILED_PERFECT_HASH_TABLE
      *PBENCHMARK_INDEX_COMPILED_PERFECT_HASH_TABLE;

#ifdef __cplusplus
} // extern "C"
#endif

#endif // _COMPILED_PERFECT_HASH_H_

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
