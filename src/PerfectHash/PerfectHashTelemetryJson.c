/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashTelemetryJson.c

Abstract:

    Serialize each completed table solve as a bounded UTF-8 JSON line.
    The caller owns the stream across the entire table or bulk create.

--*/

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif

#include "stdafx.h"
#include "PerfectHashTelemetryJson.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef PH_WINDOWS
#include <fcntl.h>
#include <sys/stat.h>
#if defined(__APPLE__) && (!defined(F_SETNOSIGPIPE) || !defined(F_GETNOSIGPIPE))
#error "Darwin builds require F_SETNOSIGPIPE and F_GETNOSIGPIPE."
#endif
#if !defined(F_SETNOSIGPIPE) || !defined(F_GETNOSIGPIPE)
#include <pthread.h>
#include <signal.h>
#endif
#endif

typedef struct _JSON_BUFFER {
    PCHAR Cursor;
    PCHAR End;
} JSON_BUFFER, *PJSON_BUFFER;

static const CHAR HexDigits[] = "0123456789ABCDEF";

//
// A NULL cursor records overflow. Discard the whole row before writing
// anything to the stream if any append failed. Keep the bounds check
// and integer conversion out of line to avoid duplicating both for
// each field in JsonResultFields.
//

static
DECLSPEC_NOINLINE
VOID
JsonAppend(
    _Inout_ PJSON_BUFFER Line,
    _In_reads_bytes_(Length) PCCHAR Text,
    _In_ SIZE_T Length
    )
{
    if (!Line->Cursor || Length > (SIZE_T)(Line->End - Line->Cursor)) {
        Line->Cursor = NULL;
        return;
    }
    memcpy(Line->Cursor, Text, Length);
    Line->Cursor += Length;
}

static
VOID
JsonText(
    _Inout_ PJSON_BUFFER Line,
    _In_z_ PCSZ Text
    )
{
    JsonAppend(Line, Text, strlen(Text));
}

static
DECLSPEC_NOINLINE
VOID
JsonInteger(
    _Inout_ PJSON_BUFFER Line,
    _In_ ULONGLONG Value
    )
{
    CHAR Digits[20];
    PCHAR End = Digits + sizeof(Digits);
    PCHAR Cursor = End;

    do {
        *--Cursor = (CHAR)('0' + Value % 10);
        Value /= 10;
    } while (Value);

    JsonAppend(Line, Cursor, (SIZE_T)(End - Cursor));
}

static
VOID
JsonDouble(
    _Inout_ PJSON_BUFFER Line,
    _In_ DOUBLE Value
    )
{
    INT Count;
    INT Index;
    INT Fraction;
    ULONGLONG Bits;
    CHAR Text[64];

    //
    // JSON has no NaN or infinity. Check the exponent directly so this
    // also works when the compiler assumes finite floating-point values.
    //

    memcpy(&Bits, &Value, sizeof(Bits));
    if (((Bits >> 52) & 0x7ff) == 0x7ff) {
        Value = 0.0;
    }
    Count = snprintf(Text, sizeof(Text), "%.17g", Value);
    if (Count <= 0 || (SIZE_T)Count >= sizeof(Text)) {
        Line->Cursor = NULL;
        return;
    }

    //
    // %g never groups digits. Replace the possibly multibyte decimal
    // separator between the integer and fraction without changing the
    // process or thread locale. Preserve the floating-point JSON type
    // even when %g printed only the integer part.
    //

    Index = (Text[0] == '-');
    while (Index < Count && Text[Index] >= '0' && Text[Index] <= '9') {
        Index++;
    }
    JsonAppend(Line, Text, (SIZE_T)Index);
    if (Index == Count) {
        JsonText(Line, ".0");
    } else if (Text[Index] == 'e') {
        JsonAppend(Line, Text + Index, (SIZE_T)(Count - Index));
    } else {
        Fraction = Index + 1;
        while (Fraction < Count &&
               (Text[Fraction] < '0' || Text[Fraction] > '9')) {
            Fraction++;
        }
        JsonText(Line, ".");
        JsonAppend(Line, Text + Fraction, (SIZE_T)(Count - Fraction));
    }
}

#ifndef PH_WINDOWS

//
// POSIX argv and directory entries carry each non-ASCII byte in a low
// surrogate. Recover valid UTF-8 sequences, consuming just the first byte
// on malformed input. Native wide input already contains Unicode scalars.
//

static
ULONG
JsonPosixScalar(
    _In_reads_(Count) PCWCHAR Text,
    _In_ SIZE_T Count,
    _Inout_ PSIZE_T Index
    )
{
    ULONG Code;
    ULONG Byte;
    ULONG Minimum;
    SIZE_T Offset;
    SIZE_T Extra;

    Byte = (BYTE)Text[*Index];
    if (Byte >= 0xc2 && Byte <= 0xdf) {
        Code = Byte & 0x1f;
        Minimum = 0x80;
        Extra = 1;
    } else if (Byte >= 0xe0 && Byte <= 0xef) {
        Code = Byte & 0x0f;
        Minimum = 0x800;
        Extra = 2;
    } else if (Byte >= 0xf0 && Byte <= 0xf4) {
        Code = Byte & 0x07;
        Minimum = 0x10000;
        Extra = 3;
    } else {
        return 0xfffd;
    }

    if (Extra >= Count - *Index) {
        return 0xfffd;
    }
    for (Offset = 1; Offset <= Extra; Offset++) {
        Byte = (ULONG)Text[*Index + Offset];
        if (Byte < 0xdc80 || Byte > 0xdcbf) {
            return 0xfffd;
        }
        Code = (Code << 6) | (Byte & 0x3f);
    }
    if (Code < Minimum || Code > 0x10ffff ||
        (Code >= 0xd800 && Code <= 0xdfff)) {
        return 0xfffd;
    }

    *Index += Extra;
    return Code;
}

#endif

static
VOID
JsonString(
    _Inout_ PJSON_BUFFER Line,
    _In_reads_opt_(Count) PCWCHAR Text,
    _In_ SIZE_T Count
    )
{
    SIZE_T Index;
    ULONG Code;
    PCHAR Cursor;
#ifdef PH_WINDOWS
    ULONG Low;
#endif

    if (!Text) {
        if (Count) {
            Line->Cursor = NULL;
        } else {
            JsonText(Line, "\"\"");
        }
        return;
    }

    JsonText(Line, "\"");
    Cursor = Line->Cursor;
    for (Index = 0; Index < Count; Index++) {

        //
        // The longest expansion for one scalar is a six-byte escape.
        //

        if (!Cursor || Line->End - Cursor < 6) {
            Line->Cursor = NULL;
            return;
        }
        Code = (ULONG)Text[Index];
#ifdef PH_WINDOWS
        if (Code >= 0xd800 && Code <= 0xdbff && Index + 1 < Count) {
            Low = (ULONG)Text[Index + 1];
            if (Low >= 0xdc00 && Low <= 0xdfff) {
                Index++;
                Code = 0x10000 + ((Code - 0xd800) << 10) + (Low - 0xdc00);
            }
        }
#else
        if (IsEscapedPosixByte(Code)) {
            Code = JsonPosixScalar(Text, Count, &Index);
        }
#endif
        if (Code > 0x10ffff || (Code >= 0xd800 && Code <= 0xdfff)) {
            Code = 0xfffd;
        }

        if (Code == '"' || Code == '\\') {
            *Cursor++ = '\\';
            *Cursor++ = (CHAR)Code;
        } else if (Code < 0x20) {
            *Cursor++ = '\\';
            switch (Code) {
                case '\b':
                    *Cursor++ = 'b';
                    break;
                case '\f':
                    *Cursor++ = 'f';
                    break;
                case '\n':
                    *Cursor++ = 'n';
                    break;
                case '\r':
                    *Cursor++ = 'r';
                    break;
                case '\t':
                    *Cursor++ = 't';
                    break;
                default:
                    *Cursor++ = 'u';
                    *Cursor++ = '0';
                    *Cursor++ = '0';
                    *Cursor++ = HexDigits[Code >> 4];
                    *Cursor++ = HexDigits[Code & 15];
                    break;
            }
        } else if (Code < 0x80) {
            *Cursor++ = (CHAR)Code;
        } else {
            if (Code < 0x800) {
                *Cursor++ = (CHAR)(0xc0 | (Code >> 6));
            } else {
                if (Code < 0x10000) {
                    *Cursor++ = (CHAR)(0xe0 | (Code >> 12));
                } else {
                    *Cursor++ = (CHAR)(0xf0 | (Code >> 18));
                    *Cursor++ = (CHAR)(0x80 | ((Code >> 12) & 0x3f));
                }
                *Cursor++ = (CHAR)(0x80 | ((Code >> 6) & 0x3f));
            }
            *Cursor++ = (CHAR)(0x80 | (Code & 0x3f));
        }
    }
    Line->Cursor = Cursor;
    JsonText(Line, "\"");
}

static
VOID
JsonEnumName(
    _Inout_ PJSON_BUFFER Line,
    _In_opt_ PCUNICODE_STRING Name
    )
{
    if (Name) {
        JsonString(Line, Name->Buffer, Name->Length / sizeof(WCHAR));
    } else {
        JsonText(Line, "\"N/A\"");
    }
}

static
VOID
JsonComputerName(
    _Inout_ PJSON_BUFFER Line,
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    WCHAR Name[MAX_COMPUTERNAME_LENGTH + 1];
#ifdef PH_WINDOWS
    DWORD Count = ARRAYSIZE(Name);

    UNREFERENCED_PARAMETER(Context);
    if (!GetComputerNameW(Name, &Count)) {
        Count = 0;
    }
#else
    SIZE_T Count = Context->ComputerName.Length;
    SIZE_T Index;
    BYTE Byte;

    for (Index = 0; Index < Count; Index++) {
        Byte = (BYTE)Context->ComputerName.Buffer[Index];
        Name[Index] = (WCHAR)(Byte < 0x80 ? Byte : 0xdc00 | Byte);
    }
#endif
    JsonString(Line, Name, Count);
}

static
VOID
JsonSeeds(
    _Inout_ PJSON_BUFFER Line,
    _In_reads_(Count) const ULONG Seeds[8],
    _In_ ULONG Count
    )
{
    ULONG Index;

    JsonText(Line, "[");
    for (Index = 0; Index < Count; Index++) {
        if (Index) {
            JsonText(Line, ",");
        }
        JsonInteger(Line, Seeds[Index]);
    }
    JsonText(Line, "]");
}

//
// Keep solve status names available even in builds without the embedded
// message catalog. Use the hexadecimal value for unrecognized codes.
//

static
PCSZ
JsonResultName(
    _In_ PRTL Rtl,
    _In_ HRESULT Code,
    _In_z_ PCSZ Hex
    )
{
    PCSZ Name;

#define JSON_RESULT(Symbol) case Symbol: return #Symbol

    switch (Code) {
        JSON_RESULT(S_OK);
        JSON_RESULT(S_FALSE);
        JSON_RESULT(PH_S_GRAPH_SOLVED);
        JSON_RESULT(PH_S_GRAPH_NOT_SOLVED);
        JSON_RESULT(PH_S_CONTINUE_GRAPH_SOLVING);
        JSON_RESULT(PH_S_STOP_GRAPH_SOLVING);
        JSON_RESULT(PH_S_GRAPH_VERIFICATION_SKIPPED);
        JSON_RESULT(PH_S_GRAPH_SOLVING_STOPPED);
        JSON_RESULT(PH_S_USE_NEW_GRAPH_FOR_SOLVING);
        JSON_RESULT(PH_S_NO_KEY_SIZE_EXTRACTED_FROM_FILENAME);
        JSON_RESULT(PH_S_MAX_ATTEMPTS_REACHED);
        JSON_RESULT(PH_S_FIXED_ATTEMPTS_REACHED);
        JSON_RESULT(PH_S_FUNCTION_HOOK_CALLBACK_DLL_INITIALIZED);
        JSON_RESULT(PH_S_TABLE_CREATE_PARAMETER_NOT_FOUND);
        JSON_RESULT(PH_S_CU_KERNEL_RUNTIME_TARGET_REACHED);
        JSON_RESULT(PH_I_CREATE_TABLE_ROUTINE_RECEIVED_SHUTDOWN_EVENT);
        JSON_RESULT(PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION);
        JSON_RESULT(PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED);
        JSON_RESULT(PH_I_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE);
        JSON_RESULT(PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS);
        JSON_RESULT(PH_I_LOW_MEMORY);
        JSON_RESULT(PH_I_OUT_OF_MEMORY);
        JSON_RESULT(PH_I_TABLE_CREATED_BUT_VALUES_ARRAY_ALLOC_FAILED);
        JSON_RESULT(PH_I_SOLVE_TIMEOUT_EXPIRED);
        JSON_RESULT(PH_I_CUDA_OUT_OF_MEMORY);
        JSON_RESULT(PH_E_CTRL_C_PRESSED);
        JSON_RESULT(PH_E_INVALID_ALGORITHM_ID);
        JSON_RESULT(PH_E_INVALID_HASH_FUNCTION_ID);
        JSON_RESULT(PH_E_INVALID_MASK_FUNCTION_ID);
        JSON_RESULT(PH_E_INVALID_TABLE_CREATE_FLAGS);
        JSON_RESULT(PH_E_INVALID_TABLE_CREATE_PARAMETERS);
        JSON_RESULT(PH_E_DUPLICATE_KEYS_DETECTED);
        JSON_RESULT(PH_E_TOO_MANY_KEYS);
        JSON_RESULT(PH_E_KEYS_NOT_SORTED);
        JSON_RESULT(PH_E_TABLE_NOT_CREATED);
        JSON_RESULT(PH_E_TABLE_VERIFICATION_FAILED);
        JSON_RESULT(PH_E_TABLE_COMPILATION_FAILED);
        JSON_RESULT(PH_E_GRAPH_VERTEX_COLLISION_FAILURE);
        JSON_RESULT(PH_E_GRAPH_CYCLIC_FAILURE);
        JSON_RESULT(PH_E_NOT_IMPLEMENTED);
        JSON_RESULT(PH_E_SYSTEM_CALL_FAILED);
        JSON_RESULT(PH_E_INVARIANT_CHECK_FAILED);
        JSON_RESULT(PH_E_SOLVE_TIMEOUT_EXPIRED);
        JSON_RESULT(PH_E_CUDA_OUT_OF_MEMORY);
        JSON_RESULT(PH_E_CUDA_ERROR);
        JSON_RESULT(PH_E_CUDA_DRIVER_API_CALL_FAILED);
        default:
            break;
    }

#undef JSON_RESULT

    if (PerfectHashGetErrorCodeString(Rtl, Code, &Name) == S_OK && Name) {
        return Name;
    }
    return Hex;
}

static
VOID
JsonResultFields(
    _Inout_ PJSON_BUFFER Line,
    _In_ PRTL Rtl,
    _In_ PCPERFECT_HASH_TABLE_CREATE_RESULTS Results
    )
{
    ULONG Code;
    ULONG Index;
    PCSZ Name;
    CHAR Hex[] = "0x00000000";

    Code = (ULONG)Results->TableCreateResult;
    for (Index = 0; Index < 8; Index++) {
        Hex[9 - Index] = HexDigits[Code & 15];
        Code >>= 4;
    }
    Name = JsonResultName(Rtl, Results->TableCreateResult, Hex);
    JsonText(Line, ",\"table_create_result\":\"");
    JsonText(Line, Name);
    JsonText(Line, "\",\"table_create_hresult\":\"");
    JsonText(Line, Hex);
    JsonText(Line, "\"");

#define JSON_INTEGER(Key, Field)           \
    do {                                   \
        JsonText(Line, ",\"" Key "\":");   \
        JsonInteger(Line, Results->Field); \
    } while (0)

#define JSON_DOUBLE(Key, Field)           \
    do {                                  \
        JsonText(Line, ",\"" Key "\":");  \
        JsonDouble(Line, Results->Field); \
    } while (0)

#define JSON_FLAG(Key, Field)                                    \
    do {                                                         \
        JsonText(Line, ",\"" Key "\":");                         \
        JsonText(Line, Results->Flags.Field ? "true" : "false"); \
    } while (0)

    JSON_FLAG("solution_found", SolutionFound);
    JsonText(Line, ",\"algorithm\":");
    JsonEnumName(Line, AlgorithmNames[Results->AlgorithmId]);
    JsonText(Line, ",\"hash_function\":");
    JsonEnumName(Line, HashFunctionNames[Results->HashFunctionId]);
    JsonText(Line, ",\"mask_function\":");
    JsonEnumName(Line, MaskFunctionNames[Results->MaskFunctionId]);
    JSON_INTEGER("maximum_concurrency", MaximumConcurrency);
    JSON_INTEGER("key_size_in_bytes", KeySizeInBytes);
    JSON_INTEGER("original_key_size_in_bytes", OriginalKeySizeInBytes);
    JSON_INTEGER("number_of_keys", NumberOfKeys);
    JSON_INTEGER("number_of_edges", NumberOfEdges);
    JSON_INTEGER("number_of_vertices", NumberOfVertices);
    JSON_INTEGER("number_of_keys_in_subset", NumberOfKeysInSubset);
    JSON_FLAG("first_graph_wins", FirstGraphWins);
    JSON_FLAG("find_best_graph", FindBestGraph);
    JSON_FLAG("find_best_memory_coverage_for_keys_subset",
              FindBestMemoryCoverageForKeysSubset);
    JsonText(Line, ",\"best_coverage_type\":\"");
    Index = (Results->Flags.FindBestGraph ?
             (ULONG)Results->BestCoverageTypeId : 0);
    JsonText(Line, BestCoverageTypeNamesA[Index].Buffer);
    JsonText(Line, "\"");
    JsonText(Line, ",\"rng_name\":");
    JsonEnumName(Line, RngNames[Results->RngId]);
    JSON_INTEGER("rng_flags", RngFlags.AsULong);
    JSON_INTEGER("rng_start_seed", RngStartSeed);
    JSON_INTEGER("rng_start_subsequence", RngStartSubsequence);
    JSON_INTEGER("rng_start_offset", RngStartOffset);
    JSON_INTEGER("rng_winning_seed", RngWinningSeed);
    JSON_INTEGER("rng_winning_subsequence", RngWinningSubsequence);
    JSON_INTEGER("rng_winning_offset", RngWinningOffset);
    JSON_INTEGER("rng_winning_current_offset", RngWinningCurrentOffset);
    JSON_INTEGER("number_of_seeds", NumberOfSeeds);
    JsonText(Line, ",\"seeds\":");
    JsonSeeds(Line,
              Results->Seeds,
              Results->Flags.SolutionFound ? Results->NumberOfSeeds : 0);
    JSON_INTEGER("number_of_user_seeds", NumberOfUserSeeds);
    JsonText(Line, ",\"user_seeds\":");
    JsonSeeds(Line, Results->UserSeeds, Results->NumberOfUserSeeds);
    JSON_FLAG("low_memory", LowMemory);
    JSON_FLAG("out_of_memory", OutOfMemory);
    JSON_FLAG("other_memory_issue", OtherMemoryIssue);
    JSON_FLAG("used_assigned16", UsedAssigned16);
    JSON_FLAG("used_avx2_hash_function", UsedAvx2HashFunction);
    JSON_FLAG("used_avx512_hash_function", UsedAvx512HashFunction);
    JSON_FLAG("used_neon_hash_function", UsedNeonHashFunction);
    JSON_FLAG("used_jit_hash_function", UsedJitHashFunction);
    JSON_FLAG("used_avx2_memory_coverage_function",
              UsedAvx2MemoryCoverageFunction);
    JSON_FLAG("keys_bitmap_has_zero", KeysBitmapHasZero);
    JSON_FLAG("keys_bitmap_contiguous", KeysBitmapContiguous);
    JSON_INTEGER("fixed_attempts", FixedAttempts);
    JSON_INTEGER("min_attempts", MinAttempts);
    JSON_INTEGER("max_attempts", MaxAttempts);
    JSON_INTEGER("attempts", Attempts);
    JSON_INTEGER("failed_attempts", FailedAttempts);
    JSON_INTEGER("number_of_solutions_found", NumberOfSolutionsFound);
    JSON_INTEGER("first_attempt_solved", FirstAttemptSolved);
    JSON_INTEGER("attempt_that_found_best_graph", AttemptThatFoundBestGraph);
    JSON_INTEGER("new_best_graph_count", NewBestGraphCount);
    JSON_INTEGER("equal_best_graph_count", EqualBestGraphCount);
    JSON_INTEGER("best_coverage_attempts", BestCoverageAttempts);
    JSON_INTEGER("predicted_attempts", PredictedAttempts);
    JSON_DOUBLE("solutions_found_ratio", SolutionsFoundRatio);
    JSON_DOUBLE("solve_duration_in_seconds", SolveDurationInSeconds);
    JSON_INTEGER("vertex_collision_failures", VertexCollisionFailures);
    JSON_INTEGER("warp_vertex_collision_failures", WarpVertexCollisionFailures);
    JSON_INTEGER("cyclic_graph_failures", CyclicGraphFailures);
    JSON_INTEGER("highest_deleted_edges_count", HighestDeletedEdgesCount);
    JSON_INTEGER("number_of_table_resize_events", NumberOfTableResizeEvents);
    JSON_INTEGER("number_of_empty_vertices", NumberOfEmptyVertices);
    JSON_INTEGER("number_of_collisions_during_assignment",
                 NumberOfCollisionsDuringAssignment);
    JSON_INTEGER("maximum_graph_traversal_depth", MaximumGraphTraversalDepth);
    JSON_INTEGER("gpu_add_keys_success_but_cpu_add_keys_failures",
                 GpuAddKeysSuccessButCpuAddKeysFailures);
    JSON_INTEGER("gpu_is_acyclic_but_cpu_is_cyclic_failures",
                 GpuIsAcyclicButCpuIsCyclicFailures);
    JSON_INTEGER("gpu_and_cpu_add_keys_success", GpuAndCpuAddKeysSuccess);
    JSON_INTEGER("gpu_and_cpu_is_acyclic_success", GpuAndCpuIsAcyclicSuccess);
    JSON_INTEGER("add_keys_elapsed_cycles", AddKeysElapsedCycles);
    JSON_INTEGER("hash_keys_elapsed_cycles", HashKeysElapsedCycles);
    JSON_INTEGER("add_hashed_keys_elapsed_cycles", AddHashedKeysElapsedCycles);
    JSON_INTEGER("add_keys_elapsed_microseconds", AddKeysElapsedMicroseconds);
    JSON_INTEGER("hash_keys_elapsed_microseconds", HashKeysElapsedMicroseconds);
    JSON_INTEGER("add_hashed_keys_elapsed_microseconds",
                 AddHashedKeysElapsedMicroseconds);
    JSON_INTEGER("solve_microseconds", SolveMicroseconds);
    JSON_INTEGER("verify_microseconds", VerifyMicroseconds);
    JSON_INTEGER("cu_add_keys_microseconds", CuAddKeysMicroseconds);
    JSON_INTEGER("cu_is_acyclic_microseconds", CuIsAcyclicMicroseconds);
    JSON_INTEGER("cu_assign_microseconds", CuAssignMicroseconds);
    JSON_INTEGER("cu_verify_microseconds", CuVerifyMicroseconds);
    if (Results->Flags.BestCoverageValueIsDouble) {
        JSON_DOUBLE("best_coverage_value", BestCoverageValueAsDouble);
    } else {
        JSON_INTEGER("best_coverage_value", BestCoverageValue);
    }
    JSON_INTEGER("score", Score);
    JSON_DOUBLE("rank", Rank);
    JSON_DOUBLE("slope", Slope);
    JSON_DOUBLE("intercept", Intercept);
    JSON_DOUBLE("correlation_coefficient", CorrelationCoefficient);
    JSON_DOUBLE("predicted_number_of_filled_cache_lines",
                PredictedNumberOfFilledCacheLines);
    JSON_INTEGER("total_number_of_pages", TotalNumberOfPages);
    JSON_INTEGER("total_number_of_large_pages", TotalNumberOfLargePages);
    JSON_INTEGER("total_number_of_cache_lines", TotalNumberOfCacheLines);
    JSON_INTEGER("number_of_used_pages", NumberOfUsedPages);
    JSON_INTEGER("number_of_used_large_pages", NumberOfUsedLargePages);
    JSON_INTEGER("number_of_used_cache_lines", NumberOfUsedCacheLines);
    JSON_INTEGER("number_of_empty_pages", NumberOfEmptyPages);
    JSON_INTEGER("number_of_empty_large_pages", NumberOfEmptyLargePages);
    JSON_INTEGER("number_of_empty_cache_lines", NumberOfEmptyCacheLines);
    JSON_INTEGER("total_number_of_assigned", TotalNumberOfAssigned);
    JSON_DOUBLE("windowed_endpoint_cache_lines", WindowedEndpointCacheLines);
    JSON_DOUBLE("windowed_endpoint_pages", WindowedEndpointPages);
    JSON_INTEGER("endpoint_read_concentration", EndpointReadConcentration);
    JSON_INTEGER("simulated_dtlb_misses", SimulatedDtlbMisses);

#undef JSON_FLAG
#undef JSON_DOUBLE
#undef JSON_INTEGER
}

static
CHAR
AsciiLower(
    _In_ CHAR Character
    )
{
    if (Character >= 'A' && Character <= 'Z') {
        return (CHAR)(Character + ('a' - 'A'));
    }
    return Character;
}

#ifdef PH_WINDOWS

static
BOOLEAN
HasMatchingBulkExtensionW(
    _In_z_ PCWSTR Name,
    _In_ BOOLEAN TextKeys
    )
{
    PCSZ Suffix;
    SIZE_T NameLength;
    SIZE_T SuffixLength;
    SIZE_T Index;

    Suffix = TextKeys ? ".txt" : ".keys";
    NameLength = wcslen(Name);
    SuffixLength = strlen(Suffix);
    if (NameLength < SuffixLength) {
        return FALSE;
    }
    for (Index = 0; Index < SuffixLength; Index++) {
        WCHAR Character = Name[NameLength - SuffixLength + Index];

        if (Character > 0x7f ||
            AsciiLower((CHAR)Character) != Suffix[Index]) {
            return FALSE;
        }
    }
    return TRUE;
}

static
HRESULT
CheckSameWindowsFiles(
    _In_z_ PCWSTR LeftPath,
    _In_z_ PCWSTR RightPath,
    _In_ BOOLEAN Directory,
    _Out_ PBOOLEAN Same
    )
{
    DWORD Flags;
    DWORD Error;
    HANDLE LeftHandle;
    HANDLE RightHandle;
    BY_HANDLE_FILE_INFORMATION LeftInfo;
    BY_HANDLE_FILE_INFORMATION RightInfo;

    *Same = FALSE;
    Flags = Directory ? FILE_FLAG_BACKUP_SEMANTICS : FILE_ATTRIBUTE_NORMAL;
    LeftHandle = CreateFileW(LeftPath,
                             0,
                             FILE_SHARE_READ | FILE_SHARE_WRITE |
                                 FILE_SHARE_DELETE,
                             NULL,
                             OPEN_EXISTING,
                             Flags,
                             NULL);
    if (LeftHandle == INVALID_HANDLE_VALUE) {
        Error = GetLastError();
        if (Error == ERROR_FILE_NOT_FOUND || Error == ERROR_PATH_NOT_FOUND) {
            return S_OK;
        }
        return PH_E_SYSTEM_CALL_FAILED;
    }
    RightHandle = CreateFileW(RightPath,
                              0,
                              FILE_SHARE_READ | FILE_SHARE_WRITE |
                                  FILE_SHARE_DELETE,
                              NULL,
                              OPEN_EXISTING,
                              Flags,
                              NULL);
    if (RightHandle == INVALID_HANDLE_VALUE) {
        Error = GetLastError();
        CloseHandle(LeftHandle);
        if (Error == ERROR_FILE_NOT_FOUND || Error == ERROR_PATH_NOT_FOUND) {
            return S_OK;
        }
        return PH_E_SYSTEM_CALL_FAILED;
    }
    if (!GetFileInformationByHandle(LeftHandle, &LeftInfo) ||
        !GetFileInformationByHandle(RightHandle, &RightInfo)) {
        CloseHandle(RightHandle);
        CloseHandle(LeftHandle);
        return PH_E_SYSTEM_CALL_FAILED;
    }
    *Same = (LeftInfo.dwVolumeSerialNumber ==
                 RightInfo.dwVolumeSerialNumber &&
             LeftInfo.nFileIndexHigh == RightInfo.nFileIndexHigh &&
             LeftInfo.nFileIndexLow == RightInfo.nFileIndexLow);
    CloseHandle(RightHandle);
    CloseHandle(LeftHandle);
    return S_OK;
}

static
HRESULT
RejectIfSameWindowsInputW(
    _In_z_ PCWSTR OutputPath,
    _In_ PCUNICODE_STRING InputPath
    )
{
    PWSTR InputCopy;
    SIZE_T InputChars;
    BOOLEAN Same = FALSE;
    HRESULT Result;

    InputChars = InputPath->Length / sizeof(WCHAR);
    InputCopy = (PWSTR)malloc((InputChars + 1) * sizeof(WCHAR));
    if (!InputCopy) {
        return E_OUTOFMEMORY;
    }
    memcpy(InputCopy, InputPath->Buffer, InputPath->Length);
    InputCopy[InputChars] = L'\0';
    Result = CheckSameWindowsFiles(OutputPath, InputCopy, FALSE, &Same);
    free(InputCopy);
    if (FAILED(Result)) {
        return Result;
    }
    return Same ? E_INVALIDARG : S_OK;
}

static
HRESULT
CheckTelemetryInputConflictW(
    _In_z_ PCWSTR OutputPath,
    _In_ PCUNICODE_STRING KeysPath,
    _In_opt_ PCWSTR KeysSubsetPathW,
    _In_opt_ PCUNICODE_STRING BulkDirectoryPath,
    _In_ BOOLEAN TextKeys
    )
{
    PWSTR DirCopy;
    PWSTR ParentCopy;
    PCWSTR BaseName;
    PCWSTR Cursor;
    SIZE_T DirChars;
    SIZE_T ParentChars;
    DWORD Attributes;
    BOOLEAN Same = FALSE;
    HRESULT Result;

    Attributes = GetFileAttributesW(OutputPath);
    if (Attributes != INVALID_FILE_ATTRIBUTES &&
        (Attributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        return E_INVALIDARG;
    }

    Result = RejectIfSameWindowsInputW(OutputPath, KeysPath);
    if (FAILED(Result)) {
        return Result;
    }

    if (KeysSubsetPathW) {
        Result = CheckSameWindowsFiles(OutputPath,
                                       KeysSubsetPathW,
                                       FALSE,
                                       &Same);
        if (FAILED(Result)) {
            return Result;
        }
        if (Same) {
            return E_INVALIDARG;
        }
    }

    if (!BulkDirectoryPath) {
        return S_OK;
    }

    BaseName = OutputPath;
    for (Cursor = OutputPath; *Cursor != L'\0'; Cursor++) {
        if (*Cursor == L'\\' || *Cursor == L'/') {
            BaseName = Cursor + 1;
        }
    }
    if (!HasMatchingBulkExtensionW(BaseName, TextKeys)) {
        return S_OK;
    }

    DirChars = BulkDirectoryPath->Length / sizeof(WCHAR);
    DirCopy = (PWSTR)malloc((DirChars + 1) * sizeof(WCHAR));
    if (!DirCopy) {
        return E_OUTOFMEMORY;
    }
    memcpy(DirCopy, BulkDirectoryPath->Buffer, BulkDirectoryPath->Length);
    DirCopy[DirChars] = L'\0';

    if (BaseName == OutputPath) {
        Result = CheckSameWindowsFiles(L".", DirCopy, TRUE, &Same);
    } else {
        ParentChars = (SIZE_T)(BaseName - OutputPath);
        if (ParentChars > 1 &&
            !(ParentChars == 3 && OutputPath[1] == L':')) {
            ParentChars--;
        }
        ParentCopy = (PWSTR)malloc((ParentChars + 1) * sizeof(WCHAR));
        if (!ParentCopy) {
            free(DirCopy);
            return E_OUTOFMEMORY;
        }
        memcpy(ParentCopy, OutputPath, ParentChars * sizeof(WCHAR));
        ParentCopy[ParentChars] = L'\0';
        Result = CheckSameWindowsFiles(ParentCopy, DirCopy, TRUE, &Same);
        free(ParentCopy);
    }
    free(DirCopy);
    if (FAILED(Result)) {
        return Result;
    }
    return Same ? E_INVALIDARG : S_OK;
}

#else

static
BOOLEAN
HasMatchingBulkExtensionPosix(
    _In_z_ PCSZ Name,
    _In_ BOOLEAN TextKeys
    )
{
    PCSZ Suffix;
    SIZE_T NameLength;
    SIZE_T SuffixLength;
    SIZE_T Index;

    Suffix = TextKeys ? ".txt" : ".keys";
    NameLength = strlen(Name);
    SuffixLength = strlen(Suffix);
    if (NameLength < SuffixLength) {
        return FALSE;
    }
    if (!TextKeys) {
        return strcmp(Name + NameLength - SuffixLength, Suffix) == 0;
    }
    for (Index = 0; Index < SuffixLength; Index++) {
        if (AsciiLower(Name[NameLength - SuffixLength + Index]) !=
            Suffix[Index]) {
            return FALSE;
        }
    }
    return TRUE;
}

static
HRESULT
StatPosixOptional(
    _In_z_ PCSZ Path,
    _Out_ struct stat *Status,
    _Out_ PBOOLEAN Exists
    )
{
    if (stat(Path, Status) == 0) {
        *Exists = TRUE;
        return S_OK;
    }
    *Exists = FALSE;
    memset(Status, 0, sizeof(*Status));
    if (errno == ENOENT || errno == ENOTDIR) {
        return S_OK;
    }
    return PH_E_SYSTEM_CALL_FAILED;
}

static
HRESULT
ConvertCountedWideToPosixPath(
    _In_ PCUNICODE_STRING Wide,
    _Outptr_ PSTR *Utf8Path
    )
{
    PWSTR Copy;
    PSTR Converted;

    *Utf8Path = NULL;
    Copy = (PWSTR)malloc(Wide->Length + sizeof(WCHAR));
    if (!Copy) {
        return E_OUTOFMEMORY;
    }
    memcpy(Copy, Wide->Buffer, Wide->Length);
    Copy[Wide->Length / sizeof(WCHAR)] = L'\0';
    Converted = CreateStringFromWide(Copy);
    free(Copy);
    if (!Converted) {
        return GetLastError() == ENOMEM ? E_OUTOFMEMORY : E_INVALIDARG;
    }
    *Utf8Path = Converted;
    return S_OK;
}

static
HRESULT
RejectIfSamePosixInput(
    _In_ BOOLEAN OutExists,
    _In_ const struct stat *OutStatus,
    _In_ PCUNICODE_STRING InputPath
    )
{
    PSTR InputUtf8 = NULL;
    struct stat InStatus;
    BOOLEAN InExists = FALSE;
    HRESULT Result;

    if (!OutExists) {
        return S_OK;
    }
    Result = ConvertCountedWideToPosixPath(InputPath, &InputUtf8);
    if (FAILED(Result)) {
        return Result;
    }
    Result = StatPosixOptional(InputUtf8, &InStatus, &InExists);
    free(InputUtf8);
    if (FAILED(Result)) {
        return Result;
    }
    if (InExists &&
        OutStatus->st_dev == InStatus.st_dev &&
        OutStatus->st_ino == InStatus.st_ino) {
        return E_INVALIDARG;
    }
    return S_OK;
}

static
HRESULT
CheckTelemetryInputConflictPosix(
    _In_z_ PCSZ OutputPath,
    _In_ PCUNICODE_STRING KeysPath,
    _In_opt_ PCWSTR KeysSubsetPathW,
    _In_opt_ PCUNICODE_STRING BulkDirectoryPath,
    _In_ BOOLEAN TextKeys
    )
{
    PSTR SubsetUtf8;
    PSTR DirUtf8 = NULL;
    PSTR ParentCopy;
    PCSZ Slash;
    PCSZ BaseName;
    SIZE_T ParentLength;
    struct stat OutStatus;
    struct stat SubsetStatus;
    struct stat DirStatus;
    struct stat ParentStatus;
    BOOLEAN OutExists = FALSE;
    BOOLEAN SubsetExists = FALSE;
    BOOLEAN DirExists = FALSE;
    BOOLEAN ParentExists = FALSE;
    HRESULT Result;

    Result = StatPosixOptional(OutputPath, &OutStatus, &OutExists);
    if (FAILED(Result)) {
        return Result;
    }
    if (OutExists && S_ISDIR(OutStatus.st_mode)) {
        return E_INVALIDARG;
    }

    Result = RejectIfSamePosixInput(OutExists, &OutStatus, KeysPath);
    if (FAILED(Result)) {
        return Result;
    }

    if (OutExists && KeysSubsetPathW) {
        SubsetUtf8 = CreateStringFromWide(KeysSubsetPathW);
        if (!SubsetUtf8) {
            return GetLastError() == ENOMEM ? E_OUTOFMEMORY : E_INVALIDARG;
        }
        Result = StatPosixOptional(SubsetUtf8, &SubsetStatus, &SubsetExists);
        free(SubsetUtf8);
        if (FAILED(Result)) {
            return Result;
        }
        if (SubsetExists &&
            OutStatus.st_dev == SubsetStatus.st_dev &&
            OutStatus.st_ino == SubsetStatus.st_ino) {
            return E_INVALIDARG;
        }
    }

    if (!BulkDirectoryPath) {
        return S_OK;
    }

    Slash = strrchr(OutputPath, '/');
    BaseName = Slash ? Slash + 1 : OutputPath;
    if (!HasMatchingBulkExtensionPosix(BaseName, TextKeys)) {
        return S_OK;
    }

    Result = ConvertCountedWideToPosixPath(BulkDirectoryPath, &DirUtf8);
    if (FAILED(Result)) {
        return Result;
    }
    Result = StatPosixOptional(DirUtf8, &DirStatus, &DirExists);
    free(DirUtf8);
    if (FAILED(Result) || !DirExists) {
        return Result;
    }

    if (!Slash) {
        Result = StatPosixOptional(".", &ParentStatus, &ParentExists);
    } else if (Slash == OutputPath) {
        Result = StatPosixOptional("/", &ParentStatus, &ParentExists);
    } else {
        ParentLength = (SIZE_T)(Slash - OutputPath);
        ParentCopy = (PSTR)malloc(ParentLength + 1);
        if (!ParentCopy) {
            return E_OUTOFMEMORY;
        }
        memcpy(ParentCopy, OutputPath, ParentLength);
        ParentCopy[ParentLength] = '\0';
        Result = StatPosixOptional(ParentCopy, &ParentStatus, &ParentExists);
        free(ParentCopy);
    }
    if (FAILED(Result)) {
        return Result;
    }
    if (ParentExists &&
        ParentStatus.st_dev == DirStatus.st_dev &&
        ParentStatus.st_ino == DirStatus.st_ino) {
        return E_INVALIDARG;
    }
    return S_OK;
}

#endif

HRESULT
VerifyTelemetryJsonNotInput(
    _In_ PPERFECT_HASH_TELEMETRY_JSON Output,
    _In_ PCUNICODE_STRING KeysPath
    )
{
    if (!Output->Opened || Output->Stdout || !Output->Path) {
        return S_OK;
    }
#ifdef PH_WINDOWS
    return RejectIfSameWindowsInputW(Output->Path, KeysPath);
#else
    {
        struct stat OutStatus;

        if (fstat(Output->File, &OutStatus) != 0) {
            return PH_E_SYSTEM_CALL_FAILED;
        }
        return RejectIfSamePosixInput(TRUE, &OutStatus, KeysPath);
    }
#endif
}

//
// Open and truncate the requested JSONL report file after input preflight
// succeeds and after verifying the destination does not collide with an
// input keys file, subset file, or bulk input wildcard. Track whether this
// invocation created a new file so an early abort removes only newly created
// zero-byte reports.
//

HRESULT
OpenTelemetryJson(
    _Out_ PPERFECT_HASH_TELEMETRY_JSON Output,
    _In_opt_ PCUNICODE_STRING Path,
    _In_ PCUNICODE_STRING KeysPath,
    _In_opt_ PCWSTR KeysSubsetPathW,
    _In_opt_ PCUNICODE_STRING BulkDirectoryPath,
    _In_ BOOLEAN TextKeys
    )
{
    PWSTR Copy;
    HRESULT ConflictResult;

    memset(Output, 0, sizeof(*Output));
    if (!Path) {
        return S_OK;
    }
    if (Path->Length == sizeof(WCHAR) && Path->Buffer[0] == L'-') {
        Output->Stdout = TRUE;
#ifdef PH_WINDOWS
        Output->File = GetStdHandle(STD_OUTPUT_HANDLE);
        if (!Output->File || Output->File == INVALID_HANDLE_VALUE) {
            return PH_E_SYSTEM_CALL_FAILED;
        }
#else
        Output->File = STDOUT_FILENO;
#endif
        Output->Opened = TRUE;
        return S_OK;
    }

    Copy = (PWSTR)malloc(Path->Length + sizeof(WCHAR));
    if (!Copy) {
        return E_OUTOFMEMORY;
    }
    memcpy(Copy, Path->Buffer, Path->Length);
    Copy[Path->Length / sizeof(WCHAR)] = L'\0';

#ifdef PH_WINDOWS
    ConflictResult = CheckTelemetryInputConflictW(Copy,
                                                  KeysPath,
                                                  KeysSubsetPathW,
                                                  BulkDirectoryPath,
                                                  TextKeys);
    if (FAILED(ConflictResult)) {
        free(Copy);
        return ConflictResult;
    }
    Output->Path = Copy;
    Output->File = CreateFileW(Output->Path,
                               GENERIC_WRITE,
                               FILE_SHARE_READ,
                               NULL,
                               CREATE_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL,
                               NULL);
    if (Output->File != INVALID_HANDLE_VALUE) {
        Output->Opened = TRUE;
        Output->Created = (GetLastError() != ERROR_ALREADY_EXISTS);
        return S_OK;
    }
#else
    Output->Path = CreateStringFromWide(Copy);
    free(Copy);
    if (!Output->Path) {
        return GetLastError() == ENOMEM ? E_OUTOFMEMORY : E_INVALIDARG;
    }
    ConflictResult = CheckTelemetryInputConflictPosix(Output->Path,
                                                      KeysPath,
                                                      KeysSubsetPathW,
                                                      BulkDirectoryPath,
                                                      TextKeys);
    if (FAILED(ConflictResult)) {
        free(Output->Path);
        Output->Path = NULL;
        return ConflictResult;
    }
    Output->File = open(Output->Path, O_WRONLY | O_CREAT | O_EXCL, 0666);
    if (Output->File >= 0) {
        Output->Opened = TRUE;
        Output->Created = TRUE;
        return S_OK;
    }
    if (errno == EEXIST) {
        Output->File = open(Output->Path, O_WRONLY | O_TRUNC);
        if (Output->File >= 0) {
            Output->Opened = TRUE;
            return S_OK;
        }
    }
#endif

    free(Output->Path);
    Output->Path = NULL;
    return PH_E_SYSTEM_CALL_FAILED;
}

static
BOOLEAN
DoesRegularTelemetrySizeMatchCommitted(
    _In_ PPERFECT_HASH_TELEMETRY_JSON Output
    )
{
    if (Output->Stdout || !Output->Opened) {
        return TRUE;
    }
#ifdef PH_WINDOWS
    if (GetFileType(Output->File) == FILE_TYPE_DISK) {
        LARGE_INTEGER FileSize;

        if (!GetFileSizeEx(Output->File, &FileSize) ||
            (ULONGLONG)FileSize.QuadPart != Output->CommittedBytes) {
            return FALSE;
        }
    }
#else
    {
        struct stat Status;

        if (fstat(Output->File, &Status) != 0) {
            return FALSE;
        }
        if (S_ISREG(Status.st_mode) &&
            (ULONGLONG)Status.st_size != Output->CommittedBytes) {
            return FALSE;
        }
    }
#endif
    return TRUE;
}

static
VOID
RollbackPartialJsonWrite(
    _Inout_ PPERFECT_HASH_TELEMETRY_JSON Output
    )
{
    if (Output->Stdout || !Output->Opened) {
        return;
    }
#ifdef PH_WINDOWS
    {
        LARGE_INTEGER Offset;

        Offset.QuadPart = (LONGLONG)Output->CommittedBytes;
        if (SetFilePointerEx(Output->File, Offset, NULL, FILE_BEGIN)) {
            (void)SetEndOfFile(Output->File);
        }
    }
#else
    if (ftruncate(Output->File, (off_t)Output->CommittedBytes) == 0) {
        (void)lseek(Output->File, (off_t)Output->CommittedBytes, SEEK_SET);
    }
#endif
}

static
HRESULT
WriteJsonLine(
    _Inout_ PPERFECT_HASH_TELEMETRY_JSON Output,
    _In_reads_bytes_(Length) PCCHAR Text,
    _In_ SIZE_T Length
    )
{
    SIZE_T Remaining = Length;
#ifdef PH_WINDOWS
    DWORD Written;
#else
    ssize_t Written;
#if defined(F_SETNOSIGPIPE) && defined(F_GETNOSIGPIPE)
    INT OldNoSigPipe;
    BOOLEAN RestoreNoSigPipe = FALSE;
#else
    sigset_t PipeMask;
    sigset_t OldMask;
    sigset_t BeforePending;
    sigset_t AfterPending;
    BOOLEAN RestorePipeMask = FALSE;
    BOOLEAN PipeMaskBlocked = FALSE;
    BOOLEAN WasPipePending = FALSE;
    INT ConsumedSignal = 0;
#endif
#endif

    //
    // Reject writing if a generated output file collided with this descriptor
    // and modified its size after OpenTelemetryJson initialized the stream.
    //

    if (!DoesRegularTelemetrySizeMatchCommitted(Output)) {
        return E_INVALIDARG;
    }

#ifndef PH_WINDOWS
#if defined(F_SETNOSIGPIPE) && defined(F_GETNOSIGPIPE)

    //
    // Darwin delivers broken-pipe SIGPIPE at the process level, which can
    // terminate an unmasked solver worker thread even when the writer thread
    // blocks SIGPIPE. Suppress descriptor-level SIGPIPE generation directly.
    //

    OldNoSigPipe = fcntl(Output->File, F_GETNOSIGPIPE);
    if (OldNoSigPipe == 0 &&
        fcntl(Output->File, F_SETNOSIGPIPE, 1) == 0) {
        RestoreNoSigPipe = TRUE;
    }
#else
    sigemptyset(&PipeMask);
    sigaddset(&PipeMask, SIGPIPE);
    if (pthread_sigmask(SIG_BLOCK, &PipeMask, &OldMask) == 0) {
        PipeMaskBlocked = TRUE;
        if (sigismember(&OldMask, SIGPIPE) == 0) {
            RestorePipeMask = TRUE;
        }
        sigemptyset(&BeforePending);
        if (sigpending(&BeforePending) == 0 &&
            sigismember(&BeforePending, SIGPIPE) == 1) {
            WasPipePending = TRUE;
        }
    }
#endif
#endif

    //
    // Use unbuffered writes for both stdout and files. A short write
    // must complete before we can report the row to the callback; if a
    // write fails mid-record, truncate regular files back to the last
    // committed newline offset so prior rows remain valid JSONL.
    //

    while (Remaining) {
#ifdef PH_WINDOWS
        if (!WriteFile(Output->File, Text, (DWORD)Remaining, &Written, NULL) ||
            !Written) {
            RollbackPartialJsonWrite(Output);
            return PH_E_SYSTEM_CALL_FAILED;
        }
#else
        Written = write(Output->File, Text, Remaining);
        if (Written < 0 && errno == EINTR) {
            continue;
        }
        if (Written <= 0) {
            RollbackPartialJsonWrite(Output);
#if defined(F_SETNOSIGPIPE) && defined(F_GETNOSIGPIPE)
            if (RestoreNoSigPipe) {
                (void)fcntl(Output->File, F_SETNOSIGPIPE, 0);
            }
#else
            if (PipeMaskBlocked) {
                sigemptyset(&AfterPending);
                if (!WasPipePending &&
                    sigpending(&AfterPending) == 0 &&
                    sigismember(&AfterPending, SIGPIPE) == 1) {
                    (void)sigwait(&PipeMask, &ConsumedSignal);
                }
                if (RestorePipeMask) {
                    (void)pthread_sigmask(SIG_SETMASK, &OldMask, NULL);
                }
            }
#endif
            return PH_E_SYSTEM_CALL_FAILED;
        }
#endif
        Remaining -= (SIZE_T)Written;
        Text += Written;
    }

#ifndef PH_WINDOWS
#if defined(F_SETNOSIGPIPE) && defined(F_GETNOSIGPIPE)
    if (RestoreNoSigPipe) {
        (void)fcntl(Output->File, F_SETNOSIGPIPE, 0);
    }
#else
    if (RestorePipeMask) {
        (void)pthread_sigmask(SIG_SETMASK, &OldMask, NULL);
    }
#endif
#endif

    Output->CommittedBytes += (ULONGLONG)Length;
    Output->Committed = TRUE;
    return S_OK;
}

HRESULT
WriteTelemetryJson(
    _Inout_ PPERFECT_HASH_TELEMETRY_JSON Output,
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PCUNICODE_STRING KeysPath,
    _In_opt_ PCUNICODE_STRING Remark,
    _In_ PCPERFECT_HASH_TABLE_CREATE_RESULTS Results,
    _In_ BOOLEAN BulkCreate
    )
{
    HRESULT Result;
    JSON_BUFFER Line;
    PCHAR Buffer;
    PCWSTR Path;
    PCWSTR Command;
    SIZE_T Capacity;
    SIZE_T PathChars;
    SIZE_T NameStart;
    SIZE_T NameEnd;
    SIZE_T RemarkChars;
    SIZE_T CommandChars;
    SIZE_T Index;

    if (!Output->Stdout && !Output->Path) {
        return S_OK;
    }

    Path = KeysPath->Buffer;
    PathChars = KeysPath->Length / sizeof(WCHAR);
#ifndef PH_WINDOWS
    while (PathChars > 1 && Path[0] == L'/' && Path[1] == L'/') {
        Path++;
        PathChars--;
    }
#endif
    NameStart = 0;
    NameEnd = PathChars;
    for (Index = 0; Index < PathChars; Index++) {
        if (Path[Index] == PATHSEP || Path[Index] == L'/') {
            NameStart = Index + 1;
            NameEnd = PathChars;
        } else if (Path[Index] == L'.' && Index > NameStart) {
            NameEnd = Index;
        }
    }
    Command = Context->CommandLineW;
    CommandChars = Command ? wcslen(Command) : 0;
    RemarkChars = Remark ? Remark->Length / sizeof(WCHAR) : 0;

    //
    // A control character can require six UTF-8 bytes. Allow 4 KiB for
    // the fixed fields plus another KiB for full-width counters, seeds
    // and enum names. All source lengths are bounded by UNICODE_STRING
    // or the saved command line limit.
    //

    Capacity = 16384 + 6 * (PathChars + (NameEnd - NameStart) +
                            RemarkChars + CommandChars +
                            MAX_COMPUTERNAME_LENGTH);
    Buffer = (PCHAR)malloc(Capacity);
    if (!Buffer) {
        return E_OUTOFMEMORY;
    }
    Line.Cursor = Buffer;
    Line.End = Buffer + Capacity;

    JsonText(&Line, "{\"schema_version\":1,\"type\":\"table_result\"");
    JsonText(&Line, ",\"command\":");
    JsonText(&Line, BulkCreate ? "\"bulk_create\"" : "\"table_create\"");
    JsonText(&Line, ",\"keys_name\":");
    JsonString(&Line, Path + NameStart, NameEnd - NameStart);
    JsonText(&Line, ",\"keys_full_path\":");
    JsonString(&Line, Path, PathChars);
    JsonText(&Line, ",\"remark\":");
    JsonString(&Line, Remark ? Remark->Buffer : NULL, RemarkChars);
    JsonText(&Line, ",\"command_line\":");
    JsonString(&Line, Command, CommandChars);
    JsonText(&Line, ",\"computer_name\":");
    JsonComputerName(&Line, Context);
    JsonResultFields(&Line, Context->Rtl, Results);
    JsonText(&Line, "}\n");

    if (!Line.Cursor) {
        Result = PH_E_STRING_BUFFER_OVERFLOW;
    } else if (CtrlCPressed) {
        Result = PH_E_CTRL_C_PRESSED;
    } else {
        Result = WriteJsonLine(Output, Buffer, (SIZE_T)(Line.Cursor - Buffer));
    }
    free(Buffer);
    return Result;
}

HRESULT
CloseTelemetryJson(
    _Inout_ PPERFECT_HASH_TELEMETRY_JSON Output,
    _In_ BOOLEAN Aborted
    )
{
    HRESULT Result = S_OK;
    BOOLEAN Remove;

    if (!Output->Path) {
        return S_OK;
    }
    if (!Output->Opened) {
        free(Output->Path);
        Output->Path = NULL;
        return S_OK;
    }
    Remove = (Aborted &&
              Output->Created &&
              !Output->Committed &&
              DoesRegularTelemetrySizeMatchCommitted(Output));
#ifdef PH_WINDOWS
    if (!CloseHandle(Output->File)) {
        Result = PH_E_SYSTEM_CALL_FAILED;
    }
    if (Remove && !DeleteFileW(Output->Path)) {
        Result = PH_E_SYSTEM_CALL_FAILED;
    }
#else
    if (close(Output->File) != 0) {
        Result = PH_E_SYSTEM_CALL_FAILED;
    }
    if (Remove && unlink(Output->Path) != 0) {
        Result = PH_E_SYSTEM_CALL_FAILED;
    }
#endif
    free(Output->Path);
    Output->Path = NULL;
    return Result;
}
