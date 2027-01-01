/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashOnlineJit.h

Abstract:

    This header exposes a minimal public API for runtime creation of
    perfect hash tables with 32-bit, 64-bit or 128-bit keys via
    online mode. RawDog JIT supports all three widths. LLVM JIT supports
    conventional, non-bipartite CHM tables with 32-bit or downsized
    64-bit keys.

    CHM01 and CHM02 support 64-bit inputs that downsize to 32 bits.
    CompactPilot supports full-width 64-bit keys
    for CPU batch lookup, CUDA lookup, NVRTC source and direct PTX emission.

    Lookups on a stable table may run concurrently. Finish all lookups
    before compiling or releasing that table, since recompilation can
    replace its executable code. Concurrent compiles on one table can
    return PH_E_TABLE_LOCKED. Finish all compiles before releasing it.

--*/

#pragma once

#if defined(__CUDACC_RTC__)
#if __has_include(<stdint.h>)
#include <stdint.h>
#elif !defined(PERFECTHASH_CUDA_NO_NVRTC_STDINT_ALIASES)
using uint8_t = unsigned char;
using uint16_t = unsigned short;
using int32_t = int;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
#endif
#else
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
#include <string.h>
#endif
#endif

//
// Keep this API usable as a standalone header on non-Windows systems.
//

#if defined(_MSC_VER) && !defined(__CUDACC_RTC__)
#include <sal.h>
#endif
#ifndef _In_
#define PH_ONLINE_JIT_DEFINED_IN
#define _In_
#endif
#ifndef _In_opt_
#define PH_ONLINE_JIT_DEFINED_IN_OPT
#define _In_opt_
#endif
#ifndef _In_reads_
#define PH_ONLINE_JIT_DEFINED_IN_READS
#define _In_reads_(Count)
#endif
#ifndef _In_reads_bytes_
#define PH_ONLINE_JIT_DEFINED_IN_READS_BYTES
#define _In_reads_bytes_(Count)
#endif
#ifndef _In_reads_opt_
#define PH_ONLINE_JIT_DEFINED_IN_READS_OPT
#define _In_reads_opt_(Count)
#endif
#ifndef _Inout_
#define PH_ONLINE_JIT_DEFINED_INOUT
#define _Inout_
#endif
#ifndef _Out_
#define PH_ONLINE_JIT_DEFINED_OUT
#define _Out_
#endif
#ifndef _Out_opt_
#define PH_ONLINE_JIT_DEFINED_OUT_OPT
#define _Out_opt_
#endif
#ifndef _Out_writes_
#define PH_ONLINE_JIT_DEFINED_OUT_WRITES
#define _Out_writes_(Count)
#endif
#ifndef _When_
#define PH_ONLINE_JIT_DEFINED_WHEN
#define _When_(Predicate, Annotation)
#endif
#ifndef _Out_writes_bytes_
#define PH_ONLINE_JIT_DEFINED_OUT_WRITES_BYTES
#define _Out_writes_bytes_(Count)
#endif
#ifndef _Out_writes_bytes_opt_
#define PH_ONLINE_JIT_DEFINED_OUT_WRITES_BYTES_OPT
#define _Out_writes_bytes_opt_(Count)
#endif
#ifndef _Out_writes_opt_
#define PH_ONLINE_JIT_DEFINED_OUT_WRITES_OPT
#define _Out_writes_opt_(Count)
#endif
#ifndef _Outptr_
#define PH_ONLINE_JIT_DEFINED_OUTPTR
#define _Outptr_
#endif
#ifndef _Outptr_result_maybenull_
#define PH_ONLINE_JIT_DEFINED_OUTPTR_RESULT_MAYBENULL
#define _Outptr_result_maybenull_
#endif
#ifndef _Pre_satisfies_
#define PH_ONLINE_JIT_DEFINED_PRE_SATISFIES
#define _Pre_satisfies_(Predicate)
#endif
#ifndef _Success_
#define PH_ONLINE_JIT_DEFINED_SUCCESS
#define _Success_(Predicate)
#endif

#ifdef __cplusplus
extern "C" {
#endif

#if (defined(_WIN32) || defined(_WIN64)) && !defined(PH_COMPAT)
#if defined(PERFECT_HASH_ONLINE_JIT_BUILD)
#define PH_ONLINE_JIT_API __declspec(dllexport)
#elif defined(PERFECT_HASH_ONLINE_JIT_STATIC)
#define PH_ONLINE_JIT_API
#else
#define PH_ONLINE_JIT_API __declspec(dllimport)
#endif
#elif defined(__ELF__) && defined(_PERFECT_HASH_INTERNAL_BUILD) && \
      defined(PERFECT_HASH_ONLINE_JIT_BUILD)
//
// A second library in global scope may assume the portable Pilot mapping.
// Bind calls within the shared library to its own table implementation.
//
#define PH_ONLINE_JIT_API __attribute__((visibility("protected")))
#elif defined(__GNUC__) || defined(__clang__)
#define PH_ONLINE_JIT_API __attribute__((visibility("default")))
#else
#define PH_ONLINE_JIT_API
#endif

typedef struct PH_ONLINE_JIT_CONTEXT PH_ONLINE_JIT_CONTEXT;
typedef struct PH_ONLINE_JIT_TABLE PH_ONLINE_JIT_TABLE;

typedef struct PH_ONLINE_JIT_TABLE_INFO {
    uint32_t KeySizeInBytes;
    uint32_t OriginalKeySizeInBytes;
    uint32_t AssignedElementSizeInBytes;
    uint32_t HashFunctionId;
    uint32_t MaskFunctionId;
    uint32_t HashMask;
    uint32_t IndexMask;
    uint32_t Seed1;
    uint32_t Seed2;
    uint32_t Seed3;
    uint32_t Seed4;
    uint32_t Seed5;
    uint64_t NumberOfKeys;
    uint64_t NumberOfTableElements;
    uint64_t DownsizeBitmap;
} PH_ONLINE_JIT_TABLE_INFO;

typedef enum PH_ONLINE_JIT_HASH_FUNCTION {
    PhOnlineJitHashMultiplyShiftR = 0,
    PhOnlineJitHashMultiplyShiftRX = 1,
    PhOnlineJitHashMulshrolate2RX = 2,
    PhOnlineJitHashMulshrolate4RX = 3,
    PhOnlineJitHashXorShiftMultiplyRX = 4,
    PhOnlineJitHashMultiplyXorShiftMultiplyRX = 5,
} PH_ONLINE_JIT_HASH_FUNCTION;

typedef enum PH_ONLINE_JIT_BACKEND {
    PhOnlineJitBackendAuto = 0,
    PhOnlineJitBackendRawDogJit,
    PhOnlineJitBackendLlvmJit,
} PH_ONLINE_JIT_BACKEND;

typedef enum PH_ONLINE_JIT_MAX_ISA {
    PhOnlineJitMaxIsaAuto = 0,
    PhOnlineJitMaxIsaAvx,
    PhOnlineJitMaxIsaAvx2,
    PhOnlineJitMaxIsaAvx512,
    PhOnlineJitMaxIsaNeon,
    PhOnlineJitMaxIsaSve,
    PhOnlineJitMaxIsaSve2,
} PH_ONLINE_JIT_MAX_ISA;

//
// ABI 4 passes input flags by pointer. NULL supplies all-zero defaults.
// Zero-initialize each union before setting fields. The validators require
// a non-NULL pointer and check the flag word independently of the table.
// In C++ they copy the representation into the bit fields so callers may
// initialize either the fields or the unsigned word.
//

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// Table layout and solver options for the online constructors.
//

typedef union _PH_ONLINE_JIT_CREATE_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bit 0. CHM sorts a private copy and returns ascending rank by
        // default. CompactPilot ignores this option and assigns its own
        // slots. Select at most one of the three order options.
        //

        uint32_t SortKeys:1;

        //
        // Bit 1. Return input ordinals instead of sorted ranks. Only CHM
        // supports this option.
        //

        uint32_t PreserveKeyOrder:1;

        //
        // Bit 2. CHM requires strictly ascending input and skips sorting.
        // CompactPilot checks (High, Low) order for 128-bit keys and ignores
        // this option for 32-bit and 64-bit keys.
        //

        uint32_t KeysAreSorted:1;

        //
        // Bit 3. Force 32-bit CHM assigned elements even when 16 bits suffice.
        //

        uint32_t NoAssigned16:1;

        //
        // Bit 4. Split the CHM graph into two banks so a zero key has distinct
        // endpoints.
        //

        uint32_t Bipartite:1;

        //
        // Bit 5. Use Lemire reduction for arbitrary CHM bank sizes. This
        // implies Bipartite.
        //

        uint32_t FastRange:1;

        //
        // Bit 6. Solve with the compact bucket and pilot layout. It assigns
        // its own slots and accepts no CHM solver options.
        //

        uint32_t CompactPilot:1;

        //
        // Bit 7. Disable normalization of the CHM multipliers and shift or
        // rotate counts.
        //

        uint32_t DisableOddSeeds:1;

        //
        // Bit 8. Solve CHM on the GPU with Chm02. For a zero key use Bipartite
        // or FastRange. CPU and CUDA lookups are independent of this choice.
        //

        uint32_t CudaSolve:1;

        //
        // Bit 9. Reserved for ABI compatibility. Must be zero.
        //

        uint32_t Reserved:1;

        //
        // Bit 10. Skew the first bank for cache placement. Both skew options
        // imply FastRange and are mutually exclusive.
        //

        uint32_t CacheSkew:1;

        //
        // Bit 11. Suppress automatic skew, including with custom bank sizing.
        //

        uint32_t DisableCacheSkew:1;

        //
        // Bit 12. Request large pages even for small lookup buffers and allow
        // FastRange to size banks for them. Allocation is best effort. Linux
        // may accept transparent huge page advice before backing the mapping.
        // 128-bit CompactPilot rejects both page overrides, including when
        // PilotAes hashes the original key directly.
        //

        uint32_t LargePages:1;

        //
        // Bit 13. Request ordinary pages. Incompatible with LargePages and
        // CudaSolve. Without either page override, CHM01 and CompactPilot can
        // try large pages once the lookup buffer reaches the system large page
        // size.
        //

        uint32_t DisableLargePages:1;

        //
        // Bit 14. Try the low limb first for 128-bit CompactPilot. On
        // collision retry the normal projection planner with the original
        // keys.
        //

        uint32_t PilotTryLow64:1;

        //
        // Bit 15. Try a folded word first for 128-bit CompactPilot, with the
        // same retry and membership guarantees. Select at most one first
        // attempt.
        //

        uint32_t PilotTryFold:1;

        //
        // Bit 16. Use two pre-whitened AES rounds and arithmetic pilot
        // coefficients for CPU CompactPilot at any key width. Incompatible
        // with either projection shortcut and CUDA export.
        //

        uint32_t PilotAes:1;

        //
        // Bits 17 through 31 are unused and must be zero.
        //

        uint32_t Unused:15;
    };
} PH_ONLINE_JIT_CREATE_FLAGS, *PPH_ONLINE_JIT_CREATE_FLAGS;
typedef const PH_ONLINE_JIT_CREATE_FLAGS *PCPH_ONLINE_JIT_CREATE_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_ONLINE_JIT_CREATE_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_CREATE_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_ONLINE_JIT_CREATE_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_CREATE_FLAGS size mismatch."
);
#endif

#if defined(__CUDACC_RTC__)
__device__
#endif
static inline
int
IsValidPhOnlineJitCreateFlags(
    _In_ PCPH_ONLINE_JIT_CREATE_FLAGS Flags
    )
{
#ifdef __cplusplus
    PH_ONLINE_JIT_CREATE_FLAGS Copy;
#endif

    if (!Flags) {
        return 0;
    }

#ifdef __cplusplus
    Copy.SortKeys = 0;
    memcpy(&Copy, Flags, sizeof(Copy));
    Flags = &Copy;
#endif

    return Flags->Unused == 0 &&
           Flags->Reserved == 0 &&
           Flags->SortKeys + Flags->PreserveKeyOrder +
               Flags->KeysAreSorted <= 1 &&
           !(Flags->CacheSkew && Flags->DisableCacheSkew) &&
           !(Flags->LargePages && Flags->DisableLargePages) &&
           !(Flags->CudaSolve && Flags->DisableLargePages) &&
           Flags->PilotAes + Flags->PilotTryLow64 + Flags->PilotTryFold <= 1 &&
           (Flags->CompactPilot ?
            !(Flags->PreserveKeyOrder || Flags->NoAssigned16 ||
              Flags->Bipartite || Flags->FastRange || Flags->DisableOddSeeds ||
              Flags->CudaSolve || Flags->CacheSkew || Flags->DisableCacheSkew) :
            !(Flags->PilotAes || Flags->PilotTryLow64 || Flags->PilotTryFold));
}

typedef enum _PH_ONLINE_JIT_FAST_RANGE_PRESET {
    PhOnlineJitFastRangePresetNone = 0,
    PhOnlineJitFastRangePresetAuto,
    PhOnlineJitFastRangePresetL1,
    PhOnlineJitFastRangePresetL2,
    PhOnlineJitFastRangePresetL3
} PH_ONLINE_JIT_FAST_RANGE_PRESET;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// Code generation options for PhOnlineJitCompileTableEx.
//

typedef union _PH_ONLINE_JIT_COMPILE_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bit 0. Require the requested batch width. Failure preserves the
        // previously installed implementation.
        //

        uint32_t StrictVectorWidth:1;

        //
        // Bit 1. Request software prefetch during batch lookup.
        //

        uint32_t PrefetchBatch:1;

        //
        // Bit 2. Request a 32-key RawDog prefetch ring for CompactPilot at
        // width 16 or automatic width. Implies PrefetchBatch. Requires AVX2,
        // AVX-512, NEON or SVE2.
        //

        uint32_t DeepPrefetchBatch:1;

        //
        // Bits 3 through 31 are unused and must be zero.
        //

        uint32_t Unused:29;
    };
} PH_ONLINE_JIT_COMPILE_FLAGS, *PPH_ONLINE_JIT_COMPILE_FLAGS;
typedef const PH_ONLINE_JIT_COMPILE_FLAGS *PCPH_ONLINE_JIT_COMPILE_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_ONLINE_JIT_COMPILE_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_COMPILE_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_ONLINE_JIT_COMPILE_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_COMPILE_FLAGS size mismatch."
);
#endif

#if defined(__CUDACC_RTC__)
__device__
#endif
static inline
int
IsValidPhOnlineJitCompileFlags(
    _In_ PCPH_ONLINE_JIT_COMPILE_FLAGS Flags
    )
{
#ifdef __cplusplus
    PH_ONLINE_JIT_COMPILE_FLAGS Copy;
#endif

    if (!Flags) {
        return 0;
    }

#ifdef __cplusplus
    Copy.StrictVectorWidth = 0;
    memcpy(&Copy, Flags, sizeof(Copy));
    Flags = &Copy;
#endif

    return Flags->Unused == 0;
}

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// CUDA source emission options for PhOnlineJitGetCudaSourceEx.
//

typedef union _PH_ONLINE_JIT_CUDA_SOURCE_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bit 0. Emit lookup helpers without the standalone grid-stride
        // kernels.
        //

        uint32_t OmitKernels:1;

        //
        // Bit 1. Leave table storage to the caller instead of embedding the
        // payload in the source.
        //

        uint32_t OmitTableData:1;

        //
        // Bits 2 through 31 are unused and must be zero.
        //

        uint32_t Unused:30;
    };
} PH_ONLINE_JIT_CUDA_SOURCE_FLAGS, *PPH_ONLINE_JIT_CUDA_SOURCE_FLAGS;
typedef const PH_ONLINE_JIT_CUDA_SOURCE_FLAGS *PCPH_ONLINE_JIT_CUDA_SOURCE_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_ONLINE_JIT_CUDA_SOURCE_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_CUDA_SOURCE_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_ONLINE_JIT_CUDA_SOURCE_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_CUDA_SOURCE_FLAGS size mismatch."
);
#endif

#if defined(__CUDACC_RTC__)
__device__
#endif
static inline
int
IsValidPhOnlineJitCudaSourceFlags(
    _In_ PCPH_ONLINE_JIT_CUDA_SOURCE_FLAGS Flags
    )
{
#ifdef __cplusplus
    PH_ONLINE_JIT_CUDA_SOURCE_FLAGS Copy;
#endif

    if (!Flags) {
        return 0;
    }

#ifdef __cplusplus
    Copy.OmitKernels = 0;
    memcpy(&Copy, Flags, sizeof(Copy));
    Flags = &Copy;
#endif

    return Flags->Unused == 0;
}

#define PH_ONLINE_JIT_METRICS_ALGORITHM_PILOT_MPHF     100u
#define PH_ONLINE_JIT_HASH_ABI_VERSION                 4u

//
// NVRTC can use the public layouts and inline helpers. Omit declarations
// for the host library, which cannot be called from a kernel.
//

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
uint32_t
PhOnlineJitGetHashAbiVersion(
    void
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitOpen(
    PH_ONLINE_JIT_CONTEXT **ContextPointer
    );

PH_ONLINE_JIT_API
void
PhOnlineJitClose(
    PH_ONLINE_JIT_CONTEXT *Context
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetMaxConcurrency(
    PH_ONLINE_JIT_CONTEXT *Context,
    uint32_t MaxConcurrency
    );
#endif

//
// Configure a positive CPU CHM attempt limit (default 4096).
// On exhaustion CPU and CUDA first-winner searches return a null table and
// PH_ONLINE_JIT_E_MAXIMUM_SOLVE_ATTEMPTS_REACHED (0xE0040082).
//

#define PH_ONLINE_JIT_CPU_DEFAULT_MAX_SOLVE_ATTEMPTS 4096u
#define PH_ONLINE_JIT_E_MAXIMUM_SOLVE_ATTEMPTS_REACHED ((int32_t)0xE0040082u)

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetMaxSolveAttempts(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ uint32_t MaxSolveAttempts
    );
#endif

//
// Configure subsequent CudaSolve creations. Defaults are device 0, one
// solver, Philox43210 and 128 attempts. The default allows
// periodic raw seed draws after 64 attempts. A budget of at least 68
// attempts is needed to reach the first such draw.
// DeviceOrdinal must be nonnegative. Creation checks device visibility.
// CuConcurrency (1..65535) must fit the host and online concurrency limits.
// Solvers retain the selected device's primary context. No CPU solvers
// participate. MaxSolveAttempts must be positive.
//

#define PH_ONLINE_JIT_CUDA_DEFAULT_MAX_SOLVE_ATTEMPTS 128u

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetCudaSolveOptions(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ int32_t DeviceOrdinal,
    _In_ uint32_t CuConcurrency,
    _In_ uint32_t MaxSolveAttempts
    );

//
// Configure subsequent CHM creations on this context, including projected
// keys. Supply positive elements-per-key ratios (zero derives that leg)
// or a PH_ONLINE_JIT_FAST_RANGE_PRESET. Either implies FastRange and is
// incompatible with CompactPilot. Three zeros restore the defaults.
// An invalid request leaves the previous configuration intact.
//
// Unequal banks are supported by the RawDog scalar and SIMD backends,
// CUDA source generation, the CUDA runtime and device view, and direct
// and reusable PTX and cubin lookups.
//

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetFastRangeOptions(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ double Bank1Ratio,
    _In_ double Bank2Ratio,
    _In_ uint32_t Preset
    );
#endif

typedef enum _PH_ONLINE_JIT_BEST_COVERAGE_TYPE {
    PhOnlineJitBestCoverageNone = 0,
    PhOnlineJitBestCoverageHighestScore = 1,
    PhOnlineJitBestCoverageHighestRank = 2,
    PhOnlineJitBestCoverageLowestEndpointUsedCacheLines = 3,
    PhOnlineJitBestCoverageHighestEndpointReadConcentration = 4,
    PhOnlineJitBestCoverageLowestWindowedEndpointCacheLines = 5,
    PhOnlineJitBestCoverageHighestHardwareLocalityScore = 6,
    PhOnlineJitBestCoverageLowestWindowedEndpointPages = 7,
    PhOnlineJitBestCoverageLowestSimulatedDtlbMisses = 8,
    PhOnlineJitBestCoverageHighestSameCacheLineKeys = 9,
    PhOnlineJitBestCoverageHighestGpuSectorScore = 10,
    PhOnlineJitBestCoverageLowestGpuSectorsThenCacheLines = 11,
    PhOnlineJitBestCoverageLowestCacheLinesForKeysSubset = 12,
    PhOnlineJitBestCoverageLowestGpuSectorsForKeysSubset = 13
} PH_ONLINE_JIT_BEST_COVERAGE_TYPE;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// Search options for PhOnlineJitSetBestGraphOptions32 and its 64-bit peer.
//

typedef union _PH_ONLINE_JIT_BEST_GRAPH_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bit 0. Draw a fixed number of graphs using the supplied attempt
        // budget.
        //

        uint32_t FixedAttempts:1;

        //
        // Bit 1. Time distinct CPU finalists from a three-entry shortlist and
        // the primary winner.
        //

        uint32_t TuneBestGraph:1;

        //
        // Bit 2. Include the score in tuning. Implies TuneBestGraph and
        // requires LowestWindowedEndpointCacheLines with three shortlist
        // entries.
        //

        uint32_t TuneWithScore:1;

        //
        // Bit 3. Keep five entries instead of three when tuning without a
        // score.
        //

        uint32_t Shortlist5:1;

        //
        // Bits 4 through 31 are unused and must be zero.
        //

        uint32_t Unused:28;
    };
} PH_ONLINE_JIT_BEST_GRAPH_FLAGS, *PPH_ONLINE_JIT_BEST_GRAPH_FLAGS;
typedef const PH_ONLINE_JIT_BEST_GRAPH_FLAGS *PCPH_ONLINE_JIT_BEST_GRAPH_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_ONLINE_JIT_BEST_GRAPH_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_BEST_GRAPH_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_ONLINE_JIT_BEST_GRAPH_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_BEST_GRAPH_FLAGS size mismatch."
);
#endif

#if defined(__CUDACC_RTC__)
__device__
#endif
static inline
int
IsValidPhOnlineJitBestGraphFlags(
    _In_ PCPH_ONLINE_JIT_BEST_GRAPH_FLAGS Flags
    )
{
#ifdef __cplusplus
    PH_ONLINE_JIT_BEST_GRAPH_FLAGS Copy;
#endif

    if (!Flags) {
        return 0;
    }

#ifdef __cplusplus
    Copy.FixedAttempts = 0;
    memcpy(&Copy, Flags, sizeof(Copy));
    Flags = &Copy;
#endif

    return Flags->Unused == 0 &&
           (!Flags->Shortlist5 ||
            (Flags->TuneBestGraph && !Flags->TuneWithScore));
}

//
// Configure FindBestGraph for subsequent CHM creations, even for small
// tables. AttemptBudget must be positive and replaces the first-winner
// limit. It caps total attempts and new best graphs. FixedAttempts
// requests a fixed number of draws. Exhaustion without a solution returns
// 0xE0040081 and a null table. CompactPilot returns E_INVALIDARG while
// best-graph options are active.
//
// TuneBestGraph uses three shortlist slots (five with Shortlist5).
// The primary winner participates separately if distinct. CPU timing
// runs only when more than one distinct finalist remains. TuneWithScore
// implies tuning and requires LowestWindowedEndpointCacheLines with three
// slots. CudaSolve supports search but returns PH_E_NOT_IMPLEMENTED for
// tuning.
//
// CHM01 tuning, LowestWindowedEndpointPages and LowestSimulatedDtlbMisses
// use the system page size for scoring and skip the automatic large-page
// request unless LargePages is set. Linux may promote ordinary mappings
// independently. DisableLargePages advises against promotion of the
// retained table only. Actual backing can differ during finalist timing.
//
// Supply strictly increasing probes in the original key width. The context
// copies them. A nonempty subset requires a matching 32- or 64-bit create.
// Each 64-bit creation projects probes with that table's downsize bitmap.
// Bits outside that bitmap are discarded, so a nonmember probe may alias
// an input key. A 64-bit table that cannot downsize returns
// PH_E_NOT_IMPLEMENTED (0xE0040230). Unordered or duplicate probes,
// including duplicates after projection, return PH_E_INVALID_KEYS_SUBSET
// (0xE004034E). Other invalid settings return E_INVALIDARG and a failed
// copy returns E_OUTOFMEMORY.
//
// Endpoint predicates score the subset if present.
// LowestGpuSectorsThenCacheLines and the two ForKeysSubset predicates
// require a subset. Table construction and key order still use all keys.
//
// Serialize changes with creates on this context. Invalid settings leave
// prior options intact. None with zero flags and count, or Clear, restores
// first-graph-wins and releases the copy. Existing tables are unaffected.
//

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetBestGraphOptions32(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ uint32_t BestCoverageType,
    _In_ uint32_t AttemptBudget,
    _In_opt_ PCPH_ONLINE_JIT_BEST_GRAPH_FLAGS BestGraphFlags,
    _In_reads_opt_(KeysSubsetCount) const uint32_t *KeysSubset,
    _In_ uint64_t KeysSubsetCount
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetBestGraphOptions64(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ uint32_t BestCoverageType,
    _In_ uint32_t AttemptBudget,
    _In_opt_ PCPH_ONLINE_JIT_BEST_GRAPH_FLAGS BestGraphFlags,
    _In_reads_opt_(KeysSubsetCount) const uint64_t *KeysSubset,
    _In_ uint64_t KeysSubsetCount
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitClearBestGraphOptions(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetDeterministicRngSeed(
    PH_ONLINE_JIT_CONTEXT *Context,
    uint64_t RngSeed,
    uint32_t Enabled
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetCreateSeeds(
    PH_ONLINE_JIT_CONTEXT *Context,
    const uint32_t *Seeds,
    uint32_t SeedCount
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable32(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint32_t *Keys,
    uint64_t NumberOfKeys,
    PH_ONLINE_JIT_TABLE **TablePointer
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable32Ex(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint32_t *Keys,
    uint64_t NumberOfKeys,
    _In_opt_ PCPH_ONLINE_JIT_CREATE_FLAGS Flags,
    PH_ONLINE_JIT_TABLE **TablePointer
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable64(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint64_t *Keys,
    uint64_t NumberOfKeys,
    PH_ONLINE_JIT_TABLE **TablePointer
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable64Ex(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint64_t *Keys,
    uint64_t NumberOfKeys,
    _In_opt_ PCPH_ONLINE_JIT_CREATE_FLAGS Flags,
    PH_ONLINE_JIT_TABLE **TablePointer
    );

//
// Supply one arbitrary uint32_t per strictly increasing input key.
// The CPU solver borrows Values during creation. Set MaxConcurrency
// to one and specify KeysAreSorted and FastRange. Best-graph search,
// CudaSolve and CompactPilot are unavailable. A 64-bit key set must
// downsize to 32 bits. Index and compiled functions still return ranks.
// PhOnlineJitReleaseTable releases both ranks and output labels.
//

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable32WithOutputs32(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint32_t *Keys,
    uint64_t NumberOfKeys,
    _In_opt_ PCPH_ONLINE_JIT_CREATE_FLAGS Flags,
    const uint32_t *Values,
    PH_ONLINE_JIT_TABLE **TablePointer
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable64WithOutputs32(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint64_t *Keys,
    uint64_t NumberOfKeys,
    _In_opt_ PCPH_ONLINE_JIT_CREATE_FLAGS Flags,
    const uint32_t *Values,
    PH_ONLINE_JIT_TABLE **TablePointer
    );

//
// Unchecked lookup for known members only. Key is the original key
// (zero-extended for a 32-bit table). Every output value is legal,
// including repeats, zero and UINT32_MAX. Success does not prove
// membership.
//

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetOutput32(
    PH_ONLINE_JIT_TABLE *Table,
    uint64_t Key,
    uint32_t *Value
    );

//
// Look up known members in input order. Match the original key width.
// Keys and Values must be disjoint and may be NULL for an empty batch.
// RawDog AVX2 and AVX-512 batches read the output labels directly.
// Other configurations use scalar lookup. Index APIs still return ranks.
//

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetOutput32BatchForKeys32(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Values
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetOutput32BatchForKeys64(
    PH_ONLINE_JIT_TABLE *Table,
    const uint64_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Values
    );

//
// Borrow Count read-only labels, one per vertex, until table release.
// Add the labels at the two absolute FastRange vertices modulo 2^32.
// Do not apply the rank mask or free the returned pointer.
//

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetOutputLabels32(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t **Labels,
    size_t *Count
    );
#endif

//
// Wide keys use numeric limbs, least significant word first. Extract
// Mask.Low, then Mask.High in increasing bit order. LowBits is the
// population count of Mask.Low. With a nonzero Seed and zero masks,
// use PhFoldKey128. PilotTryLow64 selects the entire low limb.
// PilotTryFold uses that same mask with the multiplier below as
// Seed and projects Key.Low ^ (Key.High * Seed) modulo 2^64.
//

#define PH_ONLINE_JIT_PILOT_FOLD_MULTIPLIER 0x9E3779B97F4A7C15ULL

typedef struct _PH_KEY128 {
    uint64_t Low;
    uint64_t High;
} PH_KEY128, *PPH_KEY128;

typedef struct _PH_DOWNSIZE_PLAN128 {
    PH_KEY128 Mask;
    uint64_t Seed;
    uint32_t LowBits;
    uint32_t OutputBits;
} PH_DOWNSIZE_PLAN128, *PPH_DOWNSIZE_PLAN128;

#define PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED ((int32_t)0xE004041Fu)

//
// Plan an injective projection onto 32 or 64 bits. If present, Projected
// receives NumberOfKeys uint32_t or uint64_t elements in input order.
// Use disjoint buffers. Duplicate keys return 0xE0040211. If no candidate
// separates all keys, return PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED.
// Retry a 32-bit search with 64 bits. Plans are independent of context
// and input lifetimes.
// A successful plan covers this set only. Projection is not membership.
//

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhDownsizeKeys128(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_reads_(NumberOfKeys) const PH_KEY128 *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t OutputBits,
    _Out_ PH_DOWNSIZE_PLAN128 *Plan,
    _Out_writes_bytes_opt_(NumberOfKeys * (OutputBits / 8)) void *Projected
    );
#endif

//
// Use the same unsigned arithmetic for host and device. Mix each input
// before truncating so changes in either high half reach the low bits.
//

#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
static inline
uint64_t
PhFoldKey128(
    PH_KEY128 Key,
    uint64_t Seed
    )
{
    uint64_t Value;

    Value = Key.High ^ Seed;
    Value = (Value ^ (Value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    Value ^= Value >> 27;
    Value ^= Key.Low;
    Value = (Value ^ (Value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    Value = (Value ^ (Value >> 27)) * 0x94D049BB133111EBULL;
    return Value ^ (Value >> 31);
}

//
// Use CHM on 32-bit projections (bipartite to handle zero), or specify
// CompactPilot for a 64-bit projection. CHM also accepts CudaSolve.
// Both constructors return PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED if the
// projection search fails before solving. CHM first-winner exhaustion
// returns PH_ONLINE_JIT_E_MAXIMUM_SOLVE_ATTEMPTS_REACHED. Other
// unsuccessful searches can return 0xE0040081.
// CHM assigns ascending (High, Low) ordinals by default and with SortKeys.
// Only CHM accepts PreserveKeyOrder to request input ordinals.
// CompactPilot assigns its own slots. For 128-bit CompactPilot keys
// only the automatic page policy is supported. Explicit page flags
// return E_INVALIDARG. Both layouts support uncompiled lookup or
// RawDog JIT. Explicit LLVM JIT is unsupported for 128-bit tables.
// KeysAreSorted validates (High, Low) order and preserves the original
// ordinals for CHM even when a projection reorders the keys. The table
// owns the keys in slot order. CompileTable, GetTableInfo and CUDA
// source or PTX export apply to the inner projected table. PilotAes
// first hashes both limbs directly. GetDownsizePlan128 then returns
// PH_E_NOT_IMPLEMENTED unless a collision required a projection.
// CUDA exports return PH_E_NOT_IMPLEMENTED in either AES case. Use Find128
// for checked probes. Misses return success with index UINT32_MAX.
//

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitCreateTable128(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_reads_(NumberOfKeys) const PH_KEY128 *Keys,
    _In_ uint64_t NumberOfKeys,
    _Outptr_ PH_ONLINE_JIT_TABLE **TablePointer
    );

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitCreateTable128Ex(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_reads_(NumberOfKeys) const PH_KEY128 *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_opt_ PCPH_ONLINE_JIT_CREATE_FLAGS Flags,
    _Outptr_ PH_ONLINE_JIT_TABLE **TablePointer
    );

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitGetDownsizePlan128(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _Out_ PH_DOWNSIZE_PLAN128 *Plan
    );

//
// Unchecked slots for members of a 128-bit table. For nonmembers the
// slot is unspecified. Use Find128 or Find128Batch to check membership.
// Index128 accepts one key by value and requires a non-null output.
//

_Success_(return == 0)
PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex128(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ PH_KEY128 Key,
    _Out_ uint32_t *Index
    );

//
// For a batch, use disjoint input and output buffers. A zero count
// permits null buffers.
//

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitIndex128Batch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _When_(NumberOfKeys != 0, _In_reads_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _In_reads_opt_(0)) const PH_KEY128 *Keys,
    _In_ size_t NumberOfKeys,
    _When_(NumberOfKeys != 0, _Out_writes_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _Out_writes_opt_(0)) uint32_t *Indexes
    );

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitFind128(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ PH_KEY128 Key,
    _Out_ uint32_t *Index
    );

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitFind128Batch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _When_(NumberOfKeys != 0, _In_reads_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _In_reads_opt_(0)) const PH_KEY128 *Keys,
    _In_ size_t NumberOfKeys,
    _When_(NumberOfKeys != 0, _Out_writes_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _Out_writes_opt_(0)) uint32_t *Indexes
    );

//
// CompactPilot lookup works without compilation. Auto and RawDogJit compile
// a native probe for the original key width on supported x64 and ARM64
// builds. If RawDog was omitted or executable memory is unavailable,
// Auto can select portable lookup on a table with no installed code.
// It reports Auto as the effective backend. An explicit request for an
// unavailable backend (including LLVM) does not fall back.
//
// VectorWidth specifies a logical batch size (1, 2, 4, 8 or 16). Zero
// keeps the default logical batch size of 16 on either path. For an
// explicit width, portable lookup reports 1 and rejects strict requests
// above 1. Native batches can span multiple instructions or scalar
// probes. JitMaxIsa limits instruction selection. A cap for a different
// architecture selects the integer probe. On ARM64, request
// PhOnlineJitMaxIsaSve2 explicitly to enable SVE2 when available.
//
// PrefetchBatch requests software prefetch for PhOnlineJitIndex32Batch,
// PhOnlineJitIndex64Batch and PhOnlineJitIndex128Batch. Projected 128-bit
// keys follow the prefetch policy for their 32- or 64-bit projection.
// CHM tables use the portable prefetch pipeline when requested and supported.
//
// Large CompactPilot tables also request prefetch automatically. For
// prefetch requests (including BatchPrefetch calls) of 64 or more 32-
// or 64-bit keys, CompactPilot uses the portable pipeline if the native
// probe lacks prefetch. With a one-vector SVE2 lead, SplitMix64 also
// switches to the portable pipeline while PilotAes keeps the native
// probe. Direct 128-bit AES tables always use installed code when present.
// Shorter batches can use native probes. D32 keeps its 32-key lookahead.
// With VAES and AVX-512, large direct 128-bit tables at logical width
// 16 select D32 automatically, including with PrefetchBatch alone.
// PhOnlineJitLookupExact32 and PhOnlineJitLookupExact64 use the installed
// batch producer when available, regardless of its prefetch support.
//
// Finish all lookups before recompiling the same table. During a successful
// recompile the old entry point is freed. A failure leaves it installed.
//

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCompileTable(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_TABLE *Table,
    PH_ONLINE_JIT_BACKEND Backend,
    uint32_t VectorWidth,
    PH_ONLINE_JIT_MAX_ISA JitMaxIsa
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCompileTableEx(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_TABLE *Table,
    PH_ONLINE_JIT_BACKEND Backend,
    uint32_t VectorWidth,
    PH_ONLINE_JIT_MAX_ISA JitMaxIsa,
    _In_opt_ PCPH_ONLINE_JIT_COMPILE_FLAGS Flags,
    PH_ONLINE_JIT_BACKEND *EffectiveBackend,
    uint32_t *EffectiveVectorWidth
    );

//
// Emits a standalone CUDA C++17 / NVRTC translation unit defining a generated
// namespace (`perfecthash::generated::online_jit_table`) for CHM01/CHM02 tables
// and compact `PilotMphf` tables (`CompactPilot`,
// supporting 32-bit and full-width 64-bit keys), with:
//   - Self-contained NVRTC integer/size type aliases under `__CUDACC_RTC__`
//     (preserving any `<stddef.h>` / `<stdint.h>` headers supplied by the
//     caller, with an opt-out `PERFECTHASH_CUDA_NO_NVRTC_STDINT_ALIASES`) and
//     strict ISO C++17 compatibility when
//     `OmitKernels` is set.
//   - Constants `table_data_bytes` and `required_smem_bytes` (8-byte rounded).
//   - Overridable `PERFECTHASH_CUDA_TABLE_STORAGE` for embedded tables
//     (defaults to `static __device__ constexpr` under CUDA and
//     `inline constexpr` under host C++; overriding it, e.g. to
//     `static __constant__`, sets `PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL`
//     to `0` unless explicitly defined by the caller, switching embedded-table
//     loads from `__ldg` to generic address-space indexing).
//   - Generic address-space `index_from_key(key, table)` (safe for host,
//     global, shared, or constant pointers) and read-only global-memory
//     `load_global_table_value` / `index_from_key_global` (`__ldg`).
//     CHM01/CHM02 fragments additionally expose `slot_pair_type`,
//     `slot_pair_from_key`, `hash_mask`, `index_mask`, and `downsize_bitmap`;
//     `PilotMphf` fragments omit those two-slot CHM01 symbols and instead
//     expose `pilot_bucket_info_type`, `pilot_bucket_from_key`,
//     `pilot_finalize_slot`, and `pilot_finalize_slot_global`.
//   - Device shared-memory staging helpers `load_table_to_smem(smem, global)`
//     and `index_from_key_smem(key, smem)` (guarded under CUDA compilation).
//   - Unless `OmitKernels` is set, two grid-
//     stride kernels: `PERFECTHASH_ONLINE_JIT_INDEX_KERNEL_NAME` (defaults to
//     `index_kernel`, hoisted MLP: 4 items/thread for CHM, 8 items/thread for
//     `PilotMphf`) and `PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME`
//     (defaults to `index_smem_kernel`, 8 items/thread). Launching
//     `index_smem_kernel` requires at least `required_smem_bytes` of dynamic
//     shared memory (and opting into
//     `cudaFuncAttributeMaxDynamicSharedMemorySize` /
//     `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` when exceeding the
//     device default per-block limit); under-allocated launches safely write
//     `0xFFFFFFFFu` instead of performing out-of-bounds shared-memory writes.
//

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetCudaSource(
    PH_ONLINE_JIT_TABLE *Table,
    char **SourceText,
    size_t *SourceSize
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetCudaSourceEx(
    PH_ONLINE_JIT_TABLE *Table,
    _In_opt_ PCPH_ONLINE_JIT_CUDA_SOURCE_FLAGS Flags,
    char **SourceText,
    size_t *SourceSize
    );

PH_ONLINE_JIT_API
void
PhOnlineJitFreeCudaSource(
    char *SourceText
    );
#endif

//
// Emit PTX without a CUDA toolkit or driver. Pass NULL Options for defaults,
// or zero-initialize, set SizeOfStruct to sizeof(*Options) and leave Reserved
// zero. A zero target selects sm_80. Use a documented baseline SM target
// supported by the driver. ItemsPerThread accepts 1 (default), 2, 4 or 8.
// SymbolPrefix defaults to "ph" and must be an ASCII C identifier of at most
// 128 characters.
//
// The NUL-terminated module defines <prefix>_index_kernel and
// <prefix>_index_smem_kernel. Launch a 1D grid of 1D blocks with arguments
// (Keys, Indices, uint64_t Count, TableData [, OrderedKeys]). Use 64-bit
// device pointers to non-overlapping arrays of original-width keys, uint32_t
// outputs and the 4-byte aligned payload from PhOnlineJitGetCudaTableData.
// Allocate at least TableDataSizeInBytes of dynamic shared memory for the
// smem kernel. An undersized launch writes UINT32_MAX for each query.
//
// CheckMembership requires OrderedKeys[slot] in original key width and
// returns UINT32_MAX for misses. Otherwise only build keys have defined
// results. For 128-bit tables created by PhOnlineJitCreateTable128[Ex], PTX
// is emitted for the inner 32-bit or 64-bit projected table, so Keys and
// OrderedKeys carry projected words rather than 128-bit keys.
// BakeDevicePointers embeds TableDataDeviceVa and (when checking membership)
// OrderedKeysDeviceVa and removes both pointer arguments. Keep those
// allocations valid in the launching context. StreamIo requests streaming
// loads and stores for the query and result arrays.
//
// OmitKernels emits only a device function fragment, without a module
// header. Append one or more uniquely prefixed fragments after the caller's
// .version, .target and .address_size 64 directives. The .func ABI is
// (.param .b32 Result) <prefix>_lookup(.param .b32 or .b64 Key,
// .param .b64 TableData [, .param .b64 OrderedKeys]), with the same pointer
// omissions for baked addresses. Key has the original key width.
//
// DirectOnly omits the shared-memory kernel. Parameterized adds a final
// by-value PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR argument to each kernel.
// Pass the address of the host snapshot from PhOnlineJitGetCudaTableDescriptor
// as that entry in the driver's kernelParams array. Use the payload, ordered
// keys and shared-memory size for that same table on every launch.
//
// Reuse a module or an offline cubin assembled from it only for byte-identical
// PTX and a compatible target. Code still specializes the hash and range
// operations, widths, extraction plan, single vs. multiple pilot parts and
// launch options. Seeds, masks, sizes and offsets are read from the snapshot.
// Parameterized cannot be combined with BakeDevicePointers. Neither
// Parameterized nor DirectOnly can be combined with OmitKernels.
//
// On success release *PtxText with PhOnlineJitFreeCudaPtx. The optional
// PtxSize excludes the terminating NUL.
//

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// PTX capabilities and emission options. The emitter checks combinations.
//

typedef union _PH_ONLINE_JIT_CUDA_PTX_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bit 0. Emit only the device lookup function for inclusion in a
        // module.
        //

        uint32_t OmitKernels:1;

        //
        // Bit 1. Embed device addresses and omit their pointer parameters.
        //

        uint32_t BakeDevicePointers:1;

        //
        // Bit 2. Use streaming loads and stores for query and result arrays.
        //

        uint32_t StreamIo:1;

        //
        // Bit 3. Compare each candidate against the ordered build key and
        // return UINT32_MAX for a miss.
        //

        uint32_t CheckMembership:1;

        //
        // Bit 4. Pass a table descriptor by value to each kernel. Requires
        // kernels and runtime table pointers.
        //

        uint32_t Parameterized:1;

        //
        // Bit 5. Emit the direct kernel without the shared-memory variant.
        // Requires kernels.
        //

        uint32_t DirectOnly:1;

        //
        // Bits 6 through 31 are unused and must be zero.
        //

        uint32_t Unused:26;
    };
} PH_ONLINE_JIT_CUDA_PTX_FLAGS, *PPH_ONLINE_JIT_CUDA_PTX_FLAGS;
typedef const PH_ONLINE_JIT_CUDA_PTX_FLAGS *PCPH_ONLINE_JIT_CUDA_PTX_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_ONLINE_JIT_CUDA_PTX_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_CUDA_PTX_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_ONLINE_JIT_CUDA_PTX_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_CUDA_PTX_FLAGS size mismatch."
);
#endif

#if defined(__CUDACC_RTC__)
__device__
#endif
static inline
int
IsValidPhOnlineJitCudaPtxFlags(
    _In_ PCPH_ONLINE_JIT_CUDA_PTX_FLAGS Flags
    )
{
#ifdef __cplusplus
    PH_ONLINE_JIT_CUDA_PTX_FLAGS Copy;
#endif

    if (!Flags) {
        return 0;
    }

#ifdef __cplusplus
    Copy.OmitKernels = 0;
    memcpy(&Copy, Flags, sizeof(Copy));
    Flags = &Copy;
#endif

    return Flags->Unused == 0;
}

typedef struct _PH_ONLINE_JIT_CUDA_PTX_OPTIONS {
    uint32_t SizeOfStruct;
    PH_ONLINE_JIT_CUDA_PTX_FLAGS Flags;
    uint32_t TargetSmMajor;
    uint32_t TargetSmMinor;
    uint32_t ItemsPerThread;
    uint32_t Reserved;
    const char *SymbolPrefix;
    uint64_t TableDataDeviceVa;
    uint64_t OrderedKeysDeviceVa;
} PH_ONLINE_JIT_CUDA_PTX_OPTIONS, *PPH_ONLINE_JIT_CUDA_PTX_OPTIONS;

//
// Write the individual PTX capabilities without initializing CUDA. Return
// zero on success or E_POINTER for a NULL output. Combination rules still
// apply when selecting options for PhOnlineJitGetCudaPtxEx.
//

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetCudaPtxSupportedFlags(
    _Out_ PPH_ONLINE_JIT_CUDA_PTX_FLAGS SupportedFlags
    );

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitGetCudaPtxEx(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_opt_ const PH_ONLINE_JIT_CUDA_PTX_OPTIONS *Options,
    _Out_ char **PtxText,
    _Out_opt_ size_t *PtxSize
    );

PH_ONLINE_JIT_API
void
PhOnlineJitFreeCudaPtx(
    _In_opt_ char *PtxText
    );

//
// Exports the runtime table payload used by both CUDA emitters.
// For CHM01/CHM02 tables, returns the `uint16_t` or `uint32_t` Assigned array.
// For `CompactPilot` tables, returns a packed byte
// buffer (`TableDataElementSize = 1`) containing little-endian
// `uint32_t Remap[RemapCount]` at byte offset 0 followed immediately by
// `uint8_t Pilots[TotalBuckets]`
// (`TableDataSize = RemapCount * 4 + TotalBuckets`).
//

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetCudaTableData(
    PH_ONLINE_JIT_TABLE *Table,
    void **TableData,
    size_t *TableDataSize,
    uint32_t *TableDataElementSize,
    size_t *NumberOfTableElements
    );

PH_ONLINE_JIT_API
void
PhOnlineJitFreeCudaTableData(
    void *TableData
    );
#endif

//
// Set SizeOfStruct to sizeof(PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR) before
// calling. The result is a pointer-free snapshot for the precompiled kernels
// in PerfectHashOnlineJitCudaRuntime.cuh. Pair it with the unchanged device
// copy of PhOnlineJitGetCudaTableData from the same table. Both snapshots
// are independent of the table lifetime.
//
// HashAbiVersion identifies the public hash IDs used in Info.HashFunctionId.
// Flags contains only Bipartite, FastRange and CompactPilot create flags.
// For CHM, SecondOffset is zero or the second vertex partition's base.
// With FastRange, SecondOffset and Info.HashMask are the two bank sizes.
// Their sum is Info.NumberOfTableElements. Either bank may be larger.
// For PilotMphf, Info.HashMask gives the number of buckets per part and
// Info.Seed1, Info.Seed2 are the low and high words of the global seed.
//

#define PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE   0u
#define PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS   1u
#define PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX 2u
#define PH_ONLINE_JIT_CUDA_DOWNSIZE_WIDE   3u

typedef struct _PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR {
    uint32_t SizeOfStruct;
    PH_ONLINE_JIT_CREATE_FLAGS Flags;
    PH_ONLINE_JIT_TABLE_INFO Info;
    uint64_t TableDataSizeInBytes;
    uint32_t SecondOffset;
    uint32_t NumParts;
    uint32_t SlotsPerPart;
    uint32_t RemapCount;
    uint16_t DownsizeMode;
    uint16_t HashAbiVersion;
    uint32_t RunCount;
    uint32_t RunShift[4];
    uint32_t RunMask[4];
    uint64_t MoveMask[6];
} PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR, *PPH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR;

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetCudaTableDescriptor(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _Inout_ PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *Descriptor
    );

//
// Import the packed CompactPilot bytes from GetCudaTableData for CPU
// lookup or compilation. Copies the data and checks geometry and remap
// bounds. Uses the default page policy. The caller remains responsible
// for the key-to-slot mapping.
// Release the result with PhOnlineJitReleaseTable.
//

_Success_(return == 0)
PH_ONLINE_JIT_API
int32_t
PhOnlineJitImportCompactPilot(
    _In_ const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *Descriptor,
    _In_reads_bytes_(TableDataSize) const void *TableData,
    _In_ size_t TableDataSize,
    _Outptr_result_maybenull_ PH_ONLINE_JIT_TABLE **TablePointer
    );
#endif

#define PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT ((int32_t)0x80070057u)
#define PH_ONLINE_JIT_CUDA_E_OUT_OF_MEMORY ((int32_t)0x8007000Eu)
#define PH_ONLINE_JIT_CUDA_E_DUPLICATE_KEYS ((int32_t)0xE0040211u)
#define PH_ONLINE_JIT_CUDA_E_NO_SOLUTION ((int32_t)0x80004005u)
#define PH_ONLINE_JIT_CUDA_E_RUNTIME ((int32_t)0xE0040398u)
#define PH_ONLINE_JIT_CUDA_E_INVARIANT ((int32_t)0xE0040236u)
#define PH_ONLINE_JIT_CUDA_E_RELEASE ((int32_t)0x80004004u)

//
// Link the following CompactPilot entry points with PerfectHashCuda.
// Return values are zero on success or a negative status above. Initialize
// each options, resource or output structure to zero and set SizeOfStruct
// to its size. NULL Options selects the defaults.
//
// Keys must name NumberOfKeys distinct uint32_t, uint64_t or PH_KEY128
// elements (1 through UINT32_MAX, subject to the CUB limit). Use naturally
// aligned, non-overlapping allocations on the current device. Stream is a
// cudaStream_t, with NULL selecting the default stream. Queue input writes
// before creation on this stream. Construction synchronizes the stream for
// solver decisions and completes all input reads before returning. It uses
// one mapped host status word and copies no keys or tables across the bus.
// Stream capture is unsupported.
//
// Each build flag requests a dense column with NumberOfKeys elements.
// Supply a device destination with the corresponding flag to retain
// ownership, or leave it NULL for table-owned storage. OrderedKeys[Slot]
// is the exact input key and SlotToRowId[Slot] is its zero-based input row.
// Caller outputs are unspecified on failure. HostControl may point to an
// exclusive mapped, pinned host uint32_t for the duration of creation.
// NULL requests a temporary allocation. BaseSeed selects the solver seed.
//
// The default resource uses cudaMallocAsync and cudaFreeAsync. Supply
// a custom resource if PerfectHashCuda was built with CUDA before 11.2
// or the device lacks memory-pool support (cudaDevAttrMemoryPoolsSupported).
// A custom resource supplies both nonthrowing callbacks for scratch and
// result buffers. AllocAsync returns a fresh aligned device region or NULL.
// FreeAsync accepts the original address, size and alignment (256 bytes)
// on the supplied stream and returns zero on success. It assumes ownership
// even on error. The library copies the callbacks. Keep Context alive
// until release and through any asynchronous use by the resource.
//
// GetCudaDeviceTable returns a borrowed snapshot. The caller must order
// release after all uses of table-owned memory, on the same device and
// CUDA context. Its stream may differ from the build stream. Release
// accepts NULL. A successful release or E_RELEASE consumes the handle,
// including when a deallocation fails. Other errors allow a retry.
//

#if defined(_WIN32) && !defined(PH_COMPAT)
#if defined(PERFECT_HASH_CUDA_PILOT_BUILD)
#define PH_ONLINE_JIT_CUDA_API __declspec(dllexport)
#else
#define PH_ONLINE_JIT_CUDA_API __declspec(dllimport)
#endif
#else
#define PH_ONLINE_JIT_CUDA_API PH_ONLINE_JIT_API
#endif

typedef struct _PH_ONLINE_JIT_CUDA_TABLE PH_ONLINE_JIT_CUDA_TABLE;

typedef struct _PH_ONLINE_JIT_CUDA_MEMORY_RESOURCE {
    uint32_t SizeOfStruct;
    uint32_t Reserved;
    void *Context;
    void *(*AllocAsync)(
        size_t Bytes,
        size_t Alignment,
        void *Stream,
        void *Context
        );
    int32_t (*FreeAsync)(
        void *Pointer,
        size_t Bytes,
        size_t Alignment,
        void *Stream,
        void *Context
        );
} PH_ONLINE_JIT_CUDA_MEMORY_RESOURCE;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// Optional output columns for device-resident CompactPilot creation.
//

typedef union _PH_ONLINE_JIT_CUDA_BUILD_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bit 0. Store the original input key at each assigned slot.
        //

        uint32_t OrderedKeys:1;

        //
        // Bit 1. Store the zero-based input row at each assigned slot.
        //

        uint32_t SlotToRowId:1;

        //
        // Bits 2 through 31 are unused and must be zero.
        //

        uint32_t Unused:30;
    };
} PH_ONLINE_JIT_CUDA_BUILD_FLAGS, *PPH_ONLINE_JIT_CUDA_BUILD_FLAGS;
typedef const PH_ONLINE_JIT_CUDA_BUILD_FLAGS *PCPH_ONLINE_JIT_CUDA_BUILD_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_ONLINE_JIT_CUDA_BUILD_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_CUDA_BUILD_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_ONLINE_JIT_CUDA_BUILD_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_CUDA_BUILD_FLAGS size mismatch."
);
#endif

#if defined(__CUDACC_RTC__)
__device__
#endif
static inline
int
IsValidPhOnlineJitCudaBuildFlags(
    _In_ PCPH_ONLINE_JIT_CUDA_BUILD_FLAGS Flags
    )
{
#ifdef __cplusplus
    PH_ONLINE_JIT_CUDA_BUILD_FLAGS Copy;
#endif

    if (!Flags) {
        return 0;
    }

#ifdef __cplusplus
    Copy.OrderedKeys = 0;
    memcpy(&Copy, Flags, sizeof(Copy));
    Flags = &Copy;
#endif

    return Flags->Unused == 0;
}

typedef struct _PH_ONLINE_JIT_CUDA_BUILD_OPTIONS {
    uint32_t SizeOfStruct;
    PH_ONLINE_JIT_CUDA_BUILD_FLAGS Flags;
    uint64_t BaseSeed;
    void *Stream;
    const PH_ONLINE_JIT_CUDA_MEMORY_RESOURCE *Resource;
    uint32_t *HostControl;
    void *OrderedKeys;
    uint32_t *SlotToRowId;
} PH_ONLINE_JIT_CUDA_BUILD_OPTIONS;

typedef struct _PH_ONLINE_JIT_CUDA_DEVICE_TABLE {
    uint32_t SizeOfStruct;
    uint32_t Reserved;
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor;
    const void *TableData;
    const void *OrderedKeys;
    const uint32_t *SlotToRowId;
} PH_ONLINE_JIT_CUDA_DEVICE_TABLE;

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_CUDA_API
int32_t
PhOnlineJitCreateTableFromDeviceKeys32Ex(
    const uint32_t *Keys,
    uint64_t NumberOfKeys,
    const PH_ONLINE_JIT_CUDA_BUILD_OPTIONS *Options,
    PH_ONLINE_JIT_CUDA_TABLE **TablePointer
    );

PH_ONLINE_JIT_CUDA_API
int32_t
PhOnlineJitCreateTableFromDeviceKeys64Ex(
    const uint64_t *Keys,
    uint64_t NumberOfKeys,
    const PH_ONLINE_JIT_CUDA_BUILD_OPTIONS *Options,
    PH_ONLINE_JIT_CUDA_TABLE **TablePointer
    );

//
// Plan is a host projection, e.g. from PhDownsizeKeys128. Distinct
// device keys must also project distinctly. The builder rejects either
// collision as E_DUPLICATE_KEYS. OrderedKeys (16 bytes per key) is always
// built. Leave Options->OrderedKeys NULL for table-owned storage. A
// caller-provided buffer requires Options->Flags.OrderedKeys to be set.
// Use device_view128::make on the resulting snapshot. In WIDE mode
// MoveMask[0..4] holds Mask.Low, Mask.High, Seed, LowBits, OutputBits.
// CompactPilot hashes the projected word zero-extended to 64 bits.
//

PH_ONLINE_JIT_CUDA_API
int32_t
PhOnlineJitCreateTableFromDeviceKeys128Ex(
    const PH_KEY128 *Keys,
    uint64_t NumberOfKeys,
    const PH_DOWNSIZE_PLAN128 *Plan,
    const PH_ONLINE_JIT_CUDA_BUILD_OPTIONS *Options,
    PH_ONLINE_JIT_CUDA_TABLE **TablePointer
    );

PH_ONLINE_JIT_CUDA_API
int32_t
PhOnlineJitGetCudaDeviceTable(
    const PH_ONLINE_JIT_CUDA_TABLE *Table,
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE *DeviceTable
    );

PH_ONLINE_JIT_CUDA_API
int32_t
PhOnlineJitReleaseCudaTable(
    PH_ONLINE_JIT_CUDA_TABLE *Table,
    void *Stream
    );
#endif

//
// Flags reports the effective layout, independent of the on-disk flag word.
// CHM reports Bipartite, FastRange and CacheSkew. Pilot reports CompactPilot
// and PilotAes. AssignedElementSizeInBytes gives the actual element width.
//

typedef struct PH_ONLINE_JIT_TABLE_METRICS {
    uint32_t SizeOfStruct;
    uint32_t AlgorithmId;
    uint32_t HashFunctionId;
    uint32_t MaskFunctionId;
    uint32_t AssignedElementSizeInBytes;
    PH_ONLINE_JIT_CREATE_FLAGS Flags;
    uint64_t NumberOfKeys;
    uint64_t NumberOfTableElements;
    uint64_t TableDataSizeInBytes;
    uint64_t NumberOfAttempts;
    uint64_t NumberOfFailedAttempts;
    uint64_t NumberOfSolutionsFound;
} PH_ONLINE_JIT_TABLE_METRICS;

//
// Note: For `CompactPilot` tables,
// `PhOnlineJitGetTableInfo` sets `AssignedElementSizeInBytes = 1` and
// `NumberOfTableElements = RemapCount * 4 + TotalBuckets` (the packed byte
// count matching `PhOnlineJitGetCudaTableData`), whereas
// `PhOnlineJitGetTableMetrics` reports `NumberOfTableElements = TotalBuckets`
// alongside `TableDataSizeInBytes = RemapCount * 4 + TotalBuckets`. Both
// `PhOnlineJitGetTableInfo` and `PhOnlineJitGetTableMetrics` report the public
// `PH_ONLINE_JIT_HASH_FUNCTION` enum in `HashFunctionId` (note:
// `PhOnlineGetRawTableMetrics` reports the raw internal `PERFECT_HASH_TABLE`
// `HashFunctionId` for internal callers).
//

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetTableInfo(
    PH_ONLINE_JIT_TABLE *Table,
    PH_ONLINE_JIT_TABLE_INFO *TableInfo
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetTableMetrics(
    PH_ONLINE_JIT_TABLE *Table,
    PH_ONLINE_JIT_TABLE_METRICS *Metrics
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineGetRawTableMetrics(
    void *RawPerfectHashTable,
    PH_ONLINE_JIT_TABLE_METRICS *Metrics
    );
#endif

//
// Read-only CPU cache topology and recommended lookup worker placement.
// Never modifies process or thread affinity. Zero-initialize AffinityInfo
// and set SizeOfStruct to sizeof(*AffinityInfo) (or leave it zero).
//
// On Windows and Linux, PermittedCpuCount counts logical processors allowed
// by the caller's current thread/process affinity or CPU Sets. When at least
// one permitted processor is found, HasRecommendation
// is set, RecommendedCpuId identifies the single highest-ranked permitted
// logical processor (flat index on Linux, Group * 64 + Index on Windows),
// and RecommendedGroupMask holds the bitmask within RecommendedProcessorGroup
// of all permitted processors sharing the recommended core class and L3 slice
// capacity (useful when binding a multi-thread lookup worker pool to one CCD).
//
// On hosts with unequal shared L3 cache slices (such as dual-CCD AMD 3D
// V-Cache processors), AsymmetricL3 is set:
// working sets less than or equal to L2MaxCoreSizeInBytes prefer the smaller
// higher-clocked Frequency L3 slice, whereas larger working sets set
// PreferLargeL3 and prefer the larger 3D
// V-Cache L3 slice. On platforms without per-CPU affinity discovery (such as
// macOS), the call still succeeds with Flags.AsULong == 0 and
// RecommendedCpuId set to UINT32_MAX.
//

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// Processor placement reported by the CPU affinity queries.
//

typedef union _PH_ONLINE_JIT_CPU_AFFINITY_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bit 0. The recommended processor is available to the caller.
        //

        uint32_t HasRecommendation:1;

        //
        // Bit 1. Permitted processors have different shared L3 capacities.
        //

        uint32_t AsymmetricL3:1;

        //
        // Bit 2. The working set favors processors with the larger L3 slice.
        //

        uint32_t PreferLargeL3:1;

        //
        // Bits 3 through 31 are unused and must be zero.
        //

        uint32_t Unused:29;
    };
} PH_ONLINE_JIT_CPU_AFFINITY_FLAGS, *PPH_ONLINE_JIT_CPU_AFFINITY_FLAGS;
typedef const PH_ONLINE_JIT_CPU_AFFINITY_FLAGS *PCPH_ONLINE_JIT_CPU_AFFINITY_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_ONLINE_JIT_CPU_AFFINITY_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_CPU_AFFINITY_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_ONLINE_JIT_CPU_AFFINITY_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_JIT_CPU_AFFINITY_FLAGS size mismatch."
);
#endif

#if defined(__CUDACC_RTC__)
__device__
#endif
static inline
int
IsValidPhOnlineJitCpuAffinityFlags(
    _In_ PCPH_ONLINE_JIT_CPU_AFFINITY_FLAGS Flags
    )
{
#ifdef __cplusplus
    PH_ONLINE_JIT_CPU_AFFINITY_FLAGS Copy;
#endif

    if (!Flags) {
        return 0;
    }

#ifdef __cplusplus
    Copy.HasRecommendation = 0;
    memcpy(&Copy, Flags, sizeof(Copy));
    Flags = &Copy;
#endif

    return Flags->Unused == 0;
}

typedef struct PH_ONLINE_JIT_CPU_AFFINITY_INFO {
    uint32_t SizeOfStruct;
    PH_ONLINE_JIT_CPU_AFFINITY_FLAGS Flags;
    uint64_t WorkingSetSizeInBytes;
    uint64_t RecommendedGroupMask;
    uint32_t RecommendedCpuId;
    uint16_t RecommendedProcessorGroup;
    uint8_t RecommendedGroupProcessorIndex;
    uint8_t Reserved;
    uint32_t PermittedCpuCount;
    uint32_t RecommendedMatchingCpuCount;
    uint32_t L1DataCacheSizeInBytes;
    uint32_t L2MaxCoreSizeInBytes;
    uint32_t L3MinSliceSizeInBytes;
    uint32_t L3MaxSliceSizeInBytes;
    uint32_t RecommendedL3SizeInBytes;
    uint32_t Reserved2;
} PH_ONLINE_JIT_CPU_AFFINITY_INFO;

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
int32_t
PhOnlineJitQueryRecommendedCpuAffinityForSize(
    uint64_t WorkingSetSizeInBytes,
    PH_ONLINE_JIT_CPU_AFFINITY_INFO *AffinityInfo
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetTableRecommendedCpuAffinity(
    const PH_ONLINE_JIT_TABLE *Table,
    PH_ONLINE_JIT_CPU_AFFINITY_INFO *AffinityInfo
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineCreateRawTableWithConcurrency(
    void *RawPerfectHashOnline,
    uint32_t AlgorithmId,
    uint32_t HashFunctionId,
    uint32_t MaskFunctionId,
    uint32_t KeySizeInBytes,
    uint64_t NumberOfKeys,
    void *KeysArray,
    void *KeysLoadFlags,
    void *TableCreateFlags,
    void *TableCreateParameters,
    uint32_t MaximumConcurrency,
    void **RawPerfectHashTablePointer
    );

//
// Borrow the native RawDog or LLVM entry for a compiled 32-bit CHM
// table. Calls are unchecked, just like PhOnlineJitIndex32 on a member.
// The entry is immutable until recompilation or PhOnlineJitReleaseTable.
// Keep the table alive and wait for all readers of a retired entry before
// recompiling or releasing it. Publishing a new pointer alone cannot
// retire the old code or its assigned array safely.
//
// Returns E_INVALIDARG for null arguments and PH_E_NOT_IMPLEMENTED for
// other key widths, CompactPilot or an uncompiled table. On failure,
// a supplied output pointer receives NULL.
//

typedef uint32_t (*PH_ONLINE_JIT_INDEX32_FN)(uint32_t Key);

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitGetScalarIndex32Function(
    _In_ const PH_ONLINE_JIT_TABLE *Table,
    _Out_ PH_ONLINE_JIT_INDEX32_FN *FunctionPointer
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32(
    PH_ONLINE_JIT_TABLE *Table,
    uint32_t Key,
    uint32_t *Index
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex64(
    PH_ONLINE_JIT_TABLE *Table,
    uint64_t Key,
    uint32_t *Index
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32x2(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    uint32_t *Indexes
    );

//
// Index64 is unchecked. For exact membership, provide the original
// NumberOfKeys keys in slot order, i.e. OrderedKeys[Index64(Key)] = Key.
// On a miss, including a projected alias, Find64 returns success and
// writes UINT32_MAX to *Index.
//

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitFind64(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ uint64_t Key,
    _In_ const uint64_t *OrderedKeys,
    _Out_ uint32_t *Index
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32x4(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    uint32_t *Indexes
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32x8(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    uint32_t *Indexes
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32x16(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    uint32_t *Indexes
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32Batch(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex64Batch(
    PH_ONLINE_JIT_TABLE *Table,
    const uint64_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32BatchPrefetch(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    );

//
// Per-call streaming hint for asymmetric FastRange CHM with 32-bit keys.
// Prefetch only Bank 2 at a 64-key lead, regardless of which bank is
// larger. Shorter calls use direct loads. If rounding made the banks
// equal, use PhOnlineJitIndex32BatchPrefetch instead. Unsupported layouts
// and key widths return PH_E_NOT_IMPLEMENTED. A supported table accepts
// null buffers when NumberOfKeys is zero. This call leaves the table's
// batch policy unchanged. Measure before use, especially if keys repeat.
//

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32BatchStreaming(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    );

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex64BatchPrefetch(
    PH_ONLINE_JIT_TABLE *Table,
    const uint64_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    );
#endif

//
// Exact membership with caller-owned verification data in *slot* order.
// Zero-initialize Verify, set SizeOfStruct to sizeof(*Verify), leave
// Reserved zero and set NumberOfSlots to the table's key count.
// Supply exactly one layout:
//
//   Keys only       Return the slot (sorted rank for sorted CHM keys).
//   Keys and Rows   Return Rows[Slot].
//   Entries only    Return the interleaved entry's Row.
//
// Keys and Entries use the original key width, even for downsized CHM.
// For each member K, store K and its optional row at Index(K). CompactPilot
// slots generally differ from input ordinals. Reserve UINT32_MAX for misses.
// Optional Tags[Slot] must equal PH_ONLINE_JIT_TAG8(K) for the unsigned
// key of the original width. Cast signed 32-bit values to uint32_t before
// computing tags to avoid sign extension. A tag match still requires a
// full key comparison. All verification arrays span NumberOfSlots entries.
//
// Supports CompactPilot and Chm01/Chm02 with an AND mask, a curated
// hash function and at most 32 bits after downsizing. Projected 128-bit
// tables and other unsupported configurations return PH_E_NOT_IMPLEMENTED.
//
// All layouts use the compiled CompactPilot or CHM batch producer when
// available. Otherwise lookups use the portable pipeline.
// Keep the table and inputs immutable and separate from the output during
// a call. For zero queries the probe, verification and output pointers
// may be NULL.
//

typedef struct _PH_ONLINE_JIT_ENTRY32 {
    uint32_t Key;
    uint32_t Row;
} PH_ONLINE_JIT_ENTRY32, *PPH_ONLINE_JIT_ENTRY32;

typedef struct _PH_ONLINE_JIT_ENTRY64 {
    uint64_t Key;
    uint32_t Row;
    uint32_t Reserved;
} PH_ONLINE_JIT_ENTRY64, *PPH_ONLINE_JIT_ENTRY64;

typedef struct _PH_ONLINE_JIT_VERIFY {
    uint32_t SizeOfStruct;
    uint32_t Reserved;
    size_t NumberOfSlots;
    const void *Keys;
    const uint32_t *Rows;
    const void *Entries;
    const uint8_t *Tags;
} PH_ONLINE_JIT_VERIFY, *PPH_ONLINE_JIT_VERIFY;

#define PH_ONLINE_JIT_TAG8(Key)                                  \
    ((uint8_t)(((uint64_t)(Key) * 0x9E3779B97F4A7C15ULL) >> 56))

//
// Build packed verification entries once, with Row equal to the slot.
// Supply the original set of distinct member keys in any order and a
// separate, aligned array of PH_ONLINE_JIT_ENTRY32 or PH_ONLINE_JIT_ENTRY64
// with NumberOfKeys elements matching KeySizeInBytes. Duplicate slots
// return E_INVALIDARG. The table alone cannot verify the supplied set.
// Use Entries only after a successful return.
//

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitPrepareExactEntries(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ const void *Keys,
    _In_ size_t NumberOfKeys,
    _In_ size_t KeySizeInBytes,
    _Out_writes_bytes_(NumberOfKeys * KeySizeInBytes * 2) void *Entries
    );

PH_ONLINE_JIT_API
_Success_(return == 0)
_Pre_satisfies_(NumberOfKeys == 0 || (Keys && Verify && Rows))
int32_t
PhOnlineJitLookupExact32(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_reads_opt_(NumberOfKeys) const uint32_t *Keys,
    _In_ size_t NumberOfKeys,
    _In_opt_ const PH_ONLINE_JIT_VERIFY *Verify,
    _Out_writes_opt_(NumberOfKeys) uint32_t *Rows
    );

PH_ONLINE_JIT_API
_Success_(return == 0)
_Pre_satisfies_(NumberOfKeys == 0 || (Keys && Verify && Rows))
int32_t
PhOnlineJitLookupExact64(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_reads_opt_(NumberOfKeys) const uint64_t *Keys,
    _In_ size_t NumberOfKeys,
    _In_opt_ const PH_ONLINE_JIT_VERIFY *Verify,
    _Out_writes_opt_(NumberOfKeys) uint32_t *Rows
    );
#endif

#ifdef PH_ONLINE_JIT_DEFINED_IN
#undef _In_
#undef PH_ONLINE_JIT_DEFINED_IN
#endif
#ifdef PH_ONLINE_JIT_DEFINED_IN_OPT
#undef _In_opt_
#undef PH_ONLINE_JIT_DEFINED_IN_OPT
#endif
#ifdef PH_ONLINE_JIT_DEFINED_IN_READS
#undef _In_reads_
#undef PH_ONLINE_JIT_DEFINED_IN_READS
#endif
#ifdef PH_ONLINE_JIT_DEFINED_IN_READS_BYTES
#undef _In_reads_bytes_
#undef PH_ONLINE_JIT_DEFINED_IN_READS_BYTES
#endif
#ifdef PH_ONLINE_JIT_DEFINED_IN_READS_OPT
#undef _In_reads_opt_
#undef PH_ONLINE_JIT_DEFINED_IN_READS_OPT
#endif
#ifdef PH_ONLINE_JIT_DEFINED_INOUT
#undef _Inout_
#undef PH_ONLINE_JIT_DEFINED_INOUT
#endif
#ifdef PH_ONLINE_JIT_DEFINED_OUT
#undef _Out_
#undef PH_ONLINE_JIT_DEFINED_OUT
#endif
#ifdef PH_ONLINE_JIT_DEFINED_OUT_OPT
#undef _Out_opt_
#undef PH_ONLINE_JIT_DEFINED_OUT_OPT
#endif
#ifdef PH_ONLINE_JIT_DEFINED_OUT_WRITES
#undef _Out_writes_
#undef PH_ONLINE_JIT_DEFINED_OUT_WRITES
#endif
#ifdef PH_ONLINE_JIT_DEFINED_WHEN
#undef _When_
#undef PH_ONLINE_JIT_DEFINED_WHEN
#endif
#ifdef PH_ONLINE_JIT_DEFINED_OUT_WRITES_BYTES
#undef _Out_writes_bytes_
#undef PH_ONLINE_JIT_DEFINED_OUT_WRITES_BYTES
#endif
#ifdef PH_ONLINE_JIT_DEFINED_OUT_WRITES_BYTES_OPT
#undef _Out_writes_bytes_opt_
#undef PH_ONLINE_JIT_DEFINED_OUT_WRITES_BYTES_OPT
#endif
#ifdef PH_ONLINE_JIT_DEFINED_OUT_WRITES_OPT
#undef _Out_writes_opt_
#undef PH_ONLINE_JIT_DEFINED_OUT_WRITES_OPT
#endif
#ifdef PH_ONLINE_JIT_DEFINED_OUTPTR
#undef _Outptr_
#undef PH_ONLINE_JIT_DEFINED_OUTPTR
#endif
#ifdef PH_ONLINE_JIT_DEFINED_OUTPTR_RESULT_MAYBENULL
#undef _Outptr_result_maybenull_
#undef PH_ONLINE_JIT_DEFINED_OUTPTR_RESULT_MAYBENULL
#endif
#ifdef PH_ONLINE_JIT_DEFINED_PRE_SATISFIES
#undef _Pre_satisfies_
#undef PH_ONLINE_JIT_DEFINED_PRE_SATISFIES
#endif
#ifdef PH_ONLINE_JIT_DEFINED_SUCCESS
#undef _Success_
#undef PH_ONLINE_JIT_DEFINED_SUCCESS
#endif

#ifndef __CUDACC_RTC__
PH_ONLINE_JIT_API
void
PhOnlineJitReleaseTable(
    PH_ONLINE_JIT_TABLE *Table
    );
#endif

#ifdef __cplusplus
}
#endif
