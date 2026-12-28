/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    ExtractArg.c

Abstract:

    This module implements the various argument extraction routines.

--*/

#include "stdafx.h"

//
// Forward decls.
//

double wstrtod(wchar_t *string, wchar_t **endPtr);

static
BOOLEAN
TryParseULongLongFromUnicodeString(
    _In_ PCUNICODE_STRING String,
    _Out_ PULONGLONG ValuePointer
    )
{
    ULONG Base;
    ULONG Digit;
    WCHAR Current;
    PCWSTR Cursor;
    USHORT Remaining;
    BOOLEAN SawDigit;
    ULONGLONG RunningTotal;

    if (ValuePointer == NULL) {
        return FALSE;
    }

    *ValuePointer = 0;
    if (String == NULL || String->Buffer == NULL || String->Length == 0) {
        return FALSE;
    }

    Cursor = String->Buffer;
    Remaining = String->Length / sizeof(WCHAR);
    if (Remaining == 0) {
        return FALSE;
    }

    if (*Cursor == L'+') {
        Cursor++;
        Remaining--;
    } else if (*Cursor == L'-') {
        return FALSE;
    }

    Base = 10;
    if (Remaining >= 2 && Cursor[0] == L'0') {
        if (Cursor[1] == L'x' || Cursor[1] == L'X') {
            Base = 16;
            Cursor += 2;
            Remaining -= 2;
        } else if (Cursor[1] == L'o' || Cursor[1] == L'O') {
            Base = 8;
            Cursor += 2;
            Remaining -= 2;
        } else if (Cursor[1] == L'b' || Cursor[1] == L'B') {
            Base = 2;
            Cursor += 2;
            Remaining -= 2;
        }
    }

    if (Remaining == 0) {
        return FALSE;
    }

    SawDigit = FALSE;
    RunningTotal = 0;
    while (Remaining > 0) {
        Current = *Cursor;
        if (Current >= L'0' && Current <= L'9') {
            Digit = (ULONG)(Current - L'0');
        } else if (Current >= L'A' && Current <= L'Z') {
            Digit = (ULONG)(Current - L'A' + 10);
        } else if (Current >= L'a' && Current <= L'z') {
            Digit = (ULONG)(Current - L'a' + 10);
        } else {
            return FALSE;
        }

        if (Digit >= Base) {
            return FALSE;
        }

        if (RunningTotal > ((~0ULL) - (ULONGLONG)Digit) / (ULONGLONG)Base) {
            return FALSE;
        }

        RunningTotal = (RunningTotal * (ULONGLONG)Base) + (ULONGLONG)Digit;
        SawDigit = TRUE;
        Cursor++;
        Remaining--;
    }

    if (!SawDigit) {
        return FALSE;
    }

    *ValuePointer = RunningTotal;
    return TRUE;
}

//
// Helper macro for defining local UNICODE_STRING structures.
//

#ifndef RCS
#define RCS RTL_CONSTANT_STRING
#endif

#define DECL_ARG(Name) const UNICODE_STRING Name = RCS(L"" #Name)

//
// Helper macro for Rtl->RtlEqualUnicodeString() comparison.
//

#define IS_EQUAL(Name) Rtl->RtlEqualUnicodeString(Arg, &Name, FALSE)

//
// Helper macros for toggling the given flag if the current argument matches
// the given UNICODE_STRING.
//

#define SET_FLAG_AND_RETURN_IF_EQUAL(Name) \
    if (IS_EQUAL(Name)) {                  \
        Flags->Name = TRUE;                \
        return S_OK;                       \
    }

#define CLEAR_FLAG_AND_RETURN_IF_EQUAL(Name, FlagName) \
    if (IS_EQUAL(Name)) {                              \
        Flags->FlagName = FALSE;                       \
        return S_OK;                                   \
    }

//
// Method implementations.
//

TRY_EXTRACT_ARG_CONTEXT_BULK_CREATE_FLAGS TryExtractArgContextBulkCreateFlags;

_Use_decl_annotations_
HRESULT
TryExtractArgContextBulkCreateFlags(
    PRTL Rtl,
    PALLOCATOR Allocator,
    PCUNICODE_STRING Argument,
    PPERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS Flags
    )
{
    PCUNICODE_STRING Arg = Argument;
    DECL_ARG(SkipTestAfterCreate);
    DECL_ARG(Compile);
    DECL_ARG(MonitorLowMemory);
    DECL_ARG(TextKeys);

    UNREFERENCED_PARAMETER(Allocator);

    SET_FLAG_AND_RETURN_IF_EQUAL(SkipTestAfterCreate);
    SET_FLAG_AND_RETURN_IF_EQUAL(Compile);
    SET_FLAG_AND_RETURN_IF_EQUAL(MonitorLowMemory);
    SET_FLAG_AND_RETURN_IF_EQUAL(TextKeys);

    return S_FALSE;
}


TRY_EXTRACT_ARG_CONTEXT_TABLE_CREATE_FLAGS TryExtractArgContextTableCreateFlags;

_Use_decl_annotations_
HRESULT
TryExtractArgContextTableCreateFlags(
    PRTL Rtl,
    PALLOCATOR Allocator,
    PCUNICODE_STRING Argument,
    PPERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS Flags
    )
{
    PCUNICODE_STRING Arg = Argument;
    DECL_ARG(SkipTestAfterCreate);
    DECL_ARG(Compile);
    DECL_ARG(MonitorLowMemory);

    UNREFERENCED_PARAMETER(Allocator);

    SET_FLAG_AND_RETURN_IF_EQUAL(SkipTestAfterCreate);
    SET_FLAG_AND_RETURN_IF_EQUAL(Compile);
    SET_FLAG_AND_RETURN_IF_EQUAL(MonitorLowMemory);

    return S_FALSE;
}


TRY_EXTRACT_ARG_KEYS_LOAD_FLAGS TryExtractArgKeysLoadFlags;

_Use_decl_annotations_
HRESULT
TryExtractArgKeysLoadFlags(
    PRTL Rtl,
    PALLOCATOR Allocator,
    PCUNICODE_STRING Argument,
    PPERFECT_HASH_KEYS_LOAD_FLAGS Flags
    )
{
    PCUNICODE_STRING Arg = Argument;
    DECL_ARG(TryLargePagesForKeysData);
    DECL_ARG(SkipKeysVerification);
    DECL_ARG(DisableImplicitKeyDownsizing);
    DECL_ARG(TryInferKeySizeFromKeysFilename);

    UNREFERENCED_PARAMETER(Allocator);

    SET_FLAG_AND_RETURN_IF_EQUAL(TryLargePagesForKeysData);
    SET_FLAG_AND_RETURN_IF_EQUAL(SkipKeysVerification);
    SET_FLAG_AND_RETURN_IF_EQUAL(DisableImplicitKeyDownsizing);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryInferKeySizeFromKeysFilename);

    return S_FALSE;
}


TRY_EXTRACT_ARG_TABLE_CREATE_FLAGS TryExtractArgTableCreateFlags;

_Use_decl_annotations_
HRESULT
TryExtractArgTableCreateFlags(
    PRTL Rtl,
    PALLOCATOR Allocator,
    PCUNICODE_STRING Argument,
    PPERFECT_HASH_TABLE_CREATE_FLAGS Flags
    )
{
    PCUNICODE_STRING Arg = Argument;
    DECL_ARG(FirstGraphWins);
    DECL_ARG(FindBestGraph);
    DECL_ARG(TuneBestGraph);
    DECL_ARG(TuneBestGraphWithScore);
    DECL_ARG(SkipGraphVerification);
    DECL_ARG(CreateOnly);
    DECL_ARG(TryLargePagesForTableData);
    DECL_ARG(TryLargePagesForValuesArray);
    DECL_ARG(IncludeNumberOfTableElementsInOutputPath);
    DECL_ARG(NoFileIo);
    DECL_ARG(BinaryOnly);
    DECL_ARG(Silent);
    DECL_ARG(Paranoid);
    DECL_ARG(SkipMemoryCoverageInFirstGraphWinsMode);
    DECL_ARG(TryLargePagesForGraphTableData);
    DECL_ARG(TryLargePagesForGraphEdgeAndVertexArrays);
    DECL_ARG(OmitCsvRowIfTableCreateFailed);
    DECL_ARG(OmitCsvRowIfTableCreateSucceeded);
    DECL_ARG(IndexOnly);
    DECL_ARG(UseRwsSectionForTableValues);
    DECL_ARG(DoNotUseRwsSectionForTableValues);
    DECL_ARG(UseNonTemporalAvx2Routines);
    DECL_ARG(DisableCsvOutputFile);
    DECL_ARG(ClampNumberOfEdges);
    DECL_ARG(UseOriginalSeededHashRoutines);
    DECL_ARG(HashAllKeysFirst);
    DECL_ARG(DoNotHashAllKeysFirst);
    DECL_ARG(EnableWriteCombineForVertexPairs);
    DECL_ARG(RemoveWriteCombineAfterSuccessfulHashKeys);
    DECL_ARG(TryLargePagesForVertexPairs);
    DECL_ARG(TryUsePredictedAttemptsToLimitMaxConcurrency);
    DECL_ARG(RngUseRandomStartSeed);
    DECL_ARG(TryUseAvx2HashFunction);
    DECL_ARG(DoNotTryUseAvx2HashFunction);
    DECL_ARG(TryUseAvx512HashFunction);
    DECL_ARG(DoNotTryUseAvx512HashFunction);
    DECL_ARG(DoNotTryUseNeonHashFunction);
    DECL_ARG(TryUseJitHashFunction);
    DECL_ARG(DoNotTryUseJitHashFunction);
    DECL_ARG(DoNotTryUseAvx2MemoryCoverageFunction);
    DECL_ARG(IncludeKeysInCompiledDll);
    DECL_ARG(DoNotIncludeKeysInCompiledDll);
    DECL_ARG(DisableSavingCallbackTableValues);
    DECL_ARG(Quiet);
    DECL_ARG(DoNotTryUseHash16Impl);
    DECL_ARG(AlwaysRespectCuKernelRuntimeLimit);
    DECL_ARG(WaitForGdb);
    DECL_ARG(WaitForCudaGdb);
    DECL_ARG(UseGdbForHostDebugging);
    DECL_ARG(CompareGpuAndCpuGraphs);
    DECL_ARG(UseBipartiteGraph);
    DECL_ARG(Bipartite);
    DECL_ARG(UseFastRange);
    DECL_ARG(UseCacheSkew);
    DECL_ARG(DisableCacheSkew);
    DECL_ARG(UseKeyDeltaPreFilter);
    DECL_ARG(UseFixedSeed1Contraction);
    DECL_ARG(FastRange);
    DECL_ARG(DisableOddSeeds);
    DECL_ARG(UseRawSeeds);

    UNREFERENCED_PARAMETER(Allocator);

    if (IS_EQUAL(TuneBestGraphWithScore)) {
        Flags->TuneBestGraphWithScore = TRUE;
        Flags->TuneBestGraph = TRUE;
        Flags->FindBestGraph = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(TuneBestGraph)) {
        Flags->TuneBestGraph = TRUE;
        Flags->FindBestGraph = TRUE;
        return S_OK;
    }

    SET_FLAG_AND_RETURN_IF_EQUAL(FirstGraphWins);
    SET_FLAG_AND_RETURN_IF_EQUAL(FindBestGraph);
    SET_FLAG_AND_RETURN_IF_EQUAL(SkipGraphVerification);
    SET_FLAG_AND_RETURN_IF_EQUAL(CreateOnly);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryLargePagesForTableData);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryLargePagesForValuesArray);
    SET_FLAG_AND_RETURN_IF_EQUAL(IncludeNumberOfTableElementsInOutputPath);
    SET_FLAG_AND_RETURN_IF_EQUAL(NoFileIo);
    SET_FLAG_AND_RETURN_IF_EQUAL(BinaryOnly);
    SET_FLAG_AND_RETURN_IF_EQUAL(UseCacheSkew);
    SET_FLAG_AND_RETURN_IF_EQUAL(DisableCacheSkew);
    SET_FLAG_AND_RETURN_IF_EQUAL(UseKeyDeltaPreFilter);
    SET_FLAG_AND_RETURN_IF_EQUAL(UseFixedSeed1Contraction);
    SET_FLAG_AND_RETURN_IF_EQUAL(Silent);
    SET_FLAG_AND_RETURN_IF_EQUAL(Paranoid);
    SET_FLAG_AND_RETURN_IF_EQUAL(SkipMemoryCoverageInFirstGraphWinsMode);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryLargePagesForGraphTableData);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryLargePagesForGraphEdgeAndVertexArrays);
    SET_FLAG_AND_RETURN_IF_EQUAL(OmitCsvRowIfTableCreateFailed);
    SET_FLAG_AND_RETURN_IF_EQUAL(OmitCsvRowIfTableCreateSucceeded);
    SET_FLAG_AND_RETURN_IF_EQUAL(IndexOnly);
    SET_FLAG_AND_RETURN_IF_EQUAL(UseRwsSectionForTableValues);
    SET_FLAG_AND_RETURN_IF_EQUAL(UseNonTemporalAvx2Routines);
    SET_FLAG_AND_RETURN_IF_EQUAL(DisableCsvOutputFile);
    SET_FLAG_AND_RETURN_IF_EQUAL(ClampNumberOfEdges);
    SET_FLAG_AND_RETURN_IF_EQUAL(UseOriginalSeededHashRoutines);
    SET_FLAG_AND_RETURN_IF_EQUAL(HashAllKeysFirst);
    SET_FLAG_AND_RETURN_IF_EQUAL(EnableWriteCombineForVertexPairs);
    SET_FLAG_AND_RETURN_IF_EQUAL(RemoveWriteCombineAfterSuccessfulHashKeys);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryLargePagesForVertexPairs);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryUsePredictedAttemptsToLimitMaxConcurrency);
    SET_FLAG_AND_RETURN_IF_EQUAL(RngUseRandomStartSeed);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryUseAvx2HashFunction);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryUseAvx512HashFunction);
    SET_FLAG_AND_RETURN_IF_EQUAL(DoNotTryUseNeonHashFunction);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryUseJitHashFunction);
    SET_FLAG_AND_RETURN_IF_EQUAL(DoNotTryUseAvx2MemoryCoverageFunction);
    SET_FLAG_AND_RETURN_IF_EQUAL(IncludeKeysInCompiledDll);
    SET_FLAG_AND_RETURN_IF_EQUAL(DisableSavingCallbackTableValues);
    SET_FLAG_AND_RETURN_IF_EQUAL(Quiet);
    SET_FLAG_AND_RETURN_IF_EQUAL(DoNotTryUseHash16Impl);
    SET_FLAG_AND_RETURN_IF_EQUAL(AlwaysRespectCuKernelRuntimeLimit);
    SET_FLAG_AND_RETURN_IF_EQUAL(WaitForGdb);
    SET_FLAG_AND_RETURN_IF_EQUAL(WaitForCudaGdb);
    SET_FLAG_AND_RETURN_IF_EQUAL(UseGdbForHostDebugging);
    SET_FLAG_AND_RETURN_IF_EQUAL(CompareGpuAndCpuGraphs);
    SET_FLAG_AND_RETURN_IF_EQUAL(UseBipartiteGraph);

    if (IS_EQUAL(Bipartite)) {
        Flags->UseBipartiteGraph = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(UseFastRange) || IS_EQUAL(FastRange)) {
        Flags->UseFastRange = TRUE;
        Flags->UseBipartiteGraph = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(DisableOddSeeds) || IS_EQUAL(UseRawSeeds)) {
        Flags->DisableOddSeeds = TRUE;
        return S_OK;
    }

    //
    // Handle inverting default flags.  --DoNotHashAllKeysFirst needs
    // to be handled specially due to its relationship with the TryAvx2
    // and TryAvx512 flags.
    //

    if (IS_EQUAL(DoNotHashAllKeysFirst)) {
        Flags->HashAllKeysFirst = FALSE;
        Flags->TryUseAvx2HashFunction = FALSE;
        Flags->TryUseAvx512HashFunction = FALSE;
        Flags->TryUseJitHashFunction = FALSE;
        return S_OK;
    }

    CLEAR_FLAG_AND_RETURN_IF_EQUAL(DoNotTryUseAvx2HashFunction,
                                   TryUseAvx2HashFunction);
    CLEAR_FLAG_AND_RETURN_IF_EQUAL(DoNotTryUseAvx512HashFunction,
                                   TryUseAvx512HashFunction);
    CLEAR_FLAG_AND_RETURN_IF_EQUAL(DoNotTryUseJitHashFunction,
                                   TryUseJitHashFunction);
    CLEAR_FLAG_AND_RETURN_IF_EQUAL(DoNotIncludeKeysInCompiledDll,
                                   IncludeKeysInCompiledDll);
    CLEAR_FLAG_AND_RETURN_IF_EQUAL(DoNotUseRwsSectionForTableValues,
                                   UseRwsSectionForTableValues);

    return S_FALSE;
}


TRY_EXTRACT_ARG_TABLE_LOAD_FLAGS TryExtractArgTableLoadFlags;

_Use_decl_annotations_
HRESULT
TryExtractArgTableLoadFlags(
    PRTL Rtl,
    PALLOCATOR Allocator,
    PCUNICODE_STRING Argument,
    PPERFECT_HASH_TABLE_LOAD_FLAGS Flags
    )
{
    PCUNICODE_STRING Arg = Argument;
    DECL_ARG(TryLargePagesForTableData);
    DECL_ARG(TryLargePagesForValuesArray);

    UNREFERENCED_PARAMETER(Allocator);

    SET_FLAG_AND_RETURN_IF_EQUAL(TryLargePagesForTableData);
    SET_FLAG_AND_RETURN_IF_EQUAL(TryLargePagesForValuesArray);

    return S_FALSE;
}


TRY_EXTRACT_ARG_TABLE_COMPILE_FLAGS TryExtractArgTableCompileFlags;

_Use_decl_annotations_
HRESULT
TryExtractArgTableCompileFlags(
    PRTL Rtl,
    PALLOCATOR Allocator,
    PCUNICODE_STRING Argument,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS Flags
    )
{
    PCUNICODE_STRING Arg = Argument;
    DECL_ARG(Jit);
    DECL_ARG(JitRawDog);
    DECL_ARG(JitIndex64);
    DECL_ARG(JitIndex32x2);
    DECL_ARG(JitIndex32x4);
    DECL_ARG(JitIndex32x8);
    DECL_ARG(JitIndex32x16);
    DECL_ARG(JitVectorIndex32x2);
    DECL_ARG(JitVectorIndex32x4);
    DECL_ARG(JitVectorIndex32x8);
    DECL_ARG(JitHashEx);
    DECL_ARG(JitHashEx32x4);
    DECL_ARG(JitHashEx32x8);
    DECL_ARG(JitHashEx32x16);
    DECL_ARG(JitVectorHashEx32x4);
    DECL_ARG(JitVectorHashEx32x8);
    DECL_ARG(JitVectorHashEx32x16);
    DECL_ARG(JitHash16Ex);
    DECL_ARG(JitHash16Ex32x4);
    DECL_ARG(JitHash16Ex32x8);
    DECL_ARG(JitHash16Ex32x16);
    DECL_ARG(JitVectorHash16Ex32x4);
    DECL_ARG(JitVectorHash16Ex32x8);
    DECL_ARG(JitVectorHash16Ex32x16);
    DECL_ARG(JitIndex2);
    DECL_ARG(JitIndex4);
    DECL_ARG(JitIndex8);
    DECL_ARG(JitVectorIndex2);
    DECL_ARG(JitVectorIndex4);
    DECL_ARG(JitVectorIndex8);
    DECL_ARG(JitMaxIsa);
    DECL_ARG(Auto);
    DECL_ARG(Avx);
    DECL_ARG(Avx2);
    DECL_ARG(Avx512);
    DECL_ARG(Neon);
    DECL_ARG(Sve);
    DECL_ARG(Sve2);

    UNREFERENCED_PARAMETER(Allocator);

    if (IS_EQUAL(Jit)) {
        Flags->Jit = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitRawDog)) {
        Flags->Jit = TRUE;
        Flags->JitBackendRawDog = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitIndex64)) {
        Flags->Jit = TRUE;
        Flags->JitIndex64 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitIndex32x2)) {
        Flags->Jit = TRUE;
        Flags->JitIndex32x2 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitIndex32x4)) {
        Flags->Jit = TRUE;
        Flags->JitIndex32x4 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitIndex32x8)) {
        Flags->Jit = TRUE;
        Flags->JitIndex32x8 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitIndex32x16)) {
        Flags->Jit = TRUE;
        Flags->JitIndex32x16 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorIndex32x2)) {
        Flags->Jit = TRUE;
        Flags->JitVectorIndex32x2 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorIndex32x4)) {
        Flags->Jit = TRUE;
        Flags->JitVectorIndex32x4 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorIndex32x8)) {
        Flags->Jit = TRUE;
        Flags->JitVectorIndex32x8 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitHashEx)) {
        Flags->Jit = TRUE;
        Flags->JitHashEx = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitHashEx32x4)) {
        Flags->Jit = TRUE;
        Flags->JitHashEx32x4 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitHashEx32x8)) {
        Flags->Jit = TRUE;
        Flags->JitHashEx32x8 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitHashEx32x16)) {
        Flags->Jit = TRUE;
        Flags->JitHashEx32x16 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorHashEx32x4)) {
        Flags->Jit = TRUE;
        Flags->JitVectorHashEx32x4 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorHashEx32x8)) {
        Flags->Jit = TRUE;
        Flags->JitVectorHashEx32x8 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorHashEx32x16)) {
        Flags->Jit = TRUE;
        Flags->JitVectorHashEx32x16 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitHash16Ex)) {
        Flags->Jit = TRUE;
        Flags->JitHash16Ex = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitHash16Ex32x4)) {
        Flags->Jit = TRUE;
        Flags->JitHash16Ex32x4 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitHash16Ex32x8)) {
        Flags->Jit = TRUE;
        Flags->JitHash16Ex32x8 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitHash16Ex32x16)) {
        Flags->Jit = TRUE;
        Flags->JitHash16Ex32x16 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorHash16Ex32x4)) {
        Flags->Jit = TRUE;
        Flags->JitVectorHash16Ex32x4 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorHash16Ex32x8)) {
        Flags->Jit = TRUE;
        Flags->JitVectorHash16Ex32x8 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorHash16Ex32x16)) {
        Flags->Jit = TRUE;
        Flags->JitVectorHash16Ex32x16 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitIndex2)) {
        Flags->Jit = TRUE;
        Flags->JitIndex32x2 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitIndex4)) {
        Flags->Jit = TRUE;
        Flags->JitIndex32x4 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitIndex8)) {
        Flags->Jit = TRUE;
        Flags->JitIndex32x8 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorIndex2)) {
        Flags->Jit = TRUE;
        Flags->JitVectorIndex32x2 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorIndex4)) {
        Flags->Jit = TRUE;
        Flags->JitVectorIndex32x4 = TRUE;
        return S_OK;
    }

    if (IS_EQUAL(JitVectorIndex8)) {
        Flags->Jit = TRUE;
        Flags->JitVectorIndex32x8 = TRUE;
        return S_OK;
    }

    if (Arg->Length > JitMaxIsa.Length &&
        Arg->Buffer[JitMaxIsa.Length / sizeof(WCHAR)] == L'=') {
        USHORT ValueOffset;
        UNICODE_STRING PrefixString;
        UNICODE_STRING ValueString;

        ValueOffset = JitMaxIsa.Length;
        PrefixString.Buffer = Arg->Buffer;
        PrefixString.Length = ValueOffset;
        PrefixString.MaximumLength = ValueOffset;

        if (!Rtl->RtlEqualUnicodeString(&PrefixString, &JitMaxIsa, FALSE)) {
            return S_FALSE;
        }

        if (Arg->Length <= (ValueOffset + sizeof(WCHAR)) ||
            Arg->Buffer[ValueOffset / sizeof(WCHAR)] != L'=') {
            return PH_E_COMMANDLINE_ARG_MISSING_VALUE;
        }

        ValueString.Buffer = Arg->Buffer + (ValueOffset / sizeof(WCHAR) + 1);
        ValueString.Length = Arg->Length - (ValueOffset + sizeof(WCHAR));
        ValueString.MaximumLength = ValueString.Length;

        if (ValueString.Length == 0) {
            return PH_E_COMMANDLINE_ARG_MISSING_VALUE;
        }

        if (Rtl->RtlEqualUnicodeString(&ValueString, &Auto, FALSE)) {
            Flags->JitMaxIsa = PerfectHashJitMaxIsaAuto;
        } else if (Rtl->RtlEqualUnicodeString(&ValueString, &Avx, FALSE)) {
            Flags->JitMaxIsa = PerfectHashJitMaxIsaAvx;
        } else if (Rtl->RtlEqualUnicodeString(&ValueString, &Avx2, FALSE)) {
            Flags->JitMaxIsa = PerfectHashJitMaxIsaAvx2;
        } else if (Rtl->RtlEqualUnicodeString(&ValueString, &Avx512, FALSE)) {
            Flags->JitMaxIsa = PerfectHashJitMaxIsaAvx512;
        } else if (Rtl->RtlEqualUnicodeString(&ValueString, &Neon, FALSE)) {
            Flags->JitMaxIsa = PerfectHashJitMaxIsaNeon;
        } else if (Rtl->RtlEqualUnicodeString(&ValueString, &Sve, FALSE)) {
            Flags->JitMaxIsa = PerfectHashJitMaxIsaSve;
        } else if (Rtl->RtlEqualUnicodeString(&ValueString, &Sve2, FALSE)) {
            Flags->JitMaxIsa = PerfectHashJitMaxIsaSve2;
        } else {
            return PH_E_INVALID_TABLE_COMPILE_FLAGS;
        }

        Flags->Jit = TRUE;
        return S_OK;
    }

    return S_FALSE;
}

typedef enum _EXTRACT_VALUE_ARRAY_STATE {
    LookingForValue,
    LookingForComma,
} EXTRACT_VALUE_ARRAY_STATE;

TRY_EXTRACT_VALUE_ARRAY TryExtractValueArray;

_Use_decl_annotations_
HRESULT
TryExtractValueArray(
    PRTL Rtl,
    PALLOCATOR Allocator,
    PCUNICODE_STRING InputString,
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Param,
    BOOLEAN EnsureSortedAndUnique
    )
{
    USHORT Index;
    USHORT NumberOfInputStringChars;
    ULONG Commas = 0;
    ULONG NumberOfValues;
    ULONG NumberOfValidValues;
    PWCHAR Wide;
    PWCHAR ValueStart = NULL;
    ULONG LocalValue;
    PULONG Value;
    PULONG Values = NULL;
    UNICODE_STRING ValueString;
    EXTRACT_VALUE_ARRAY_STATE State;
    BOOLEAN IsLastChar;
    NTSTATUS Status;
    HRESULT Result = S_OK;
    PVALUE_ARRAY ValueArray;
    PRTL_UNICODE_STRING_TO_INTEGER RtlUnicodeStringToInteger;

    //
    // Initialize aliases.
    //

    RtlUnicodeStringToInteger = Rtl->RtlUnicodeStringToInteger;

    //
    // Loop through the string and count the number of commas we see.
    //

    Wide = InputString->Buffer;
    NumberOfInputStringChars = InputString->Length / sizeof(WCHAR);

    for (Index = 0; Index < NumberOfInputStringChars; Index++, Wide++) {
        if (*Wide == L',') {
            Commas++;
        }

    }

    if (Commas == 0) {

        //
        // Not seeing any commas isn't an error, it just means we possibly
        // have a single value.
        //

        NOTHING;
    }

    //
    // Allocate memory to contain an array of ULONGs whose length matches the
    // number of commas we saw, plus 1.
    //

    NumberOfValues = Commas + 1;
    Value = Values = Allocator->Vtbl->Calloc(Allocator,
                                             NumberOfValues,
                                             sizeof(ULONG));
    if (!Values) {
        return E_OUTOFMEMORY;
    }

    State = LookingForValue;
    NumberOfValidValues = 0;
    ValueStart = NULL;

    Wide = InputString->Buffer;

    for (Index = 0; Index < NumberOfInputStringChars; Index++, Wide++) {

        IsLastChar = (Index == (NumberOfInputStringChars - 1));

        if (IsLastChar) {
            if (*Wide == L',') {
                break;
            }
            if (!ValueStart) {
                ValueStart = Wide;
            }
            Wide++;
            goto ProcessValue;
        }

        if (State == LookingForValue) {

            ASSERT(ValueStart == NULL);

            if (*Wide != L',') {
                ValueStart = Wide;
                State = LookingForComma;
            }

            continue;

        } else {

            ASSERT(State == LookingForComma);
            ASSERT(ValueStart != NULL);

            if (*Wide != L',') {
                continue;
            }

ProcessValue:

            ValueString.Buffer = ValueStart;
            ValueString.Length = (USHORT)RtlPointerToOffset(ValueStart, Wide);
            ValueString.MaximumLength = ValueString.Length;

            Status = RtlUnicodeStringToInteger(&ValueString, 0, &LocalValue);
            if (!SUCCEEDED(Status)) {
                Result = E_FAIL;
                goto Error;
            }

            *Value = LocalValue;

            if (EnsureSortedAndUnique && Value != Values) {
                ULONG Previous;
                ULONG This;

                Previous = *(Value - 1);
                This = *Value;

                if (Previous > This) {
                    Result = PH_E_NOT_SORTED;
                    goto Error;
                } else if (Previous == This) {
                    Result = PH_E_DUPLICATE_DETECTED;
                    goto Error;
                }
            }

            Value++;
            ValueStart = NULL;
            NumberOfValidValues++;
            State = LookingForValue;

            continue;
        }
    }

    if (NumberOfValidValues == 0) {
        Result = E_FAIL;
        goto Error;
    } else if (NumberOfValidValues != NumberOfValues) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(TryExtractValueArray_NumValidValuesMismatch, Result);
        goto Error;
    }

    //
    // We've successfully extracted the array.  Update the parameter and return
    // success.
    //

    ValueArray = &Param->AsValueArray;
    ValueArray->Values = Values;
    ValueArray->NumberOfValues = NumberOfValidValues;
    ValueArray->ValueSizeInBytes = sizeof(ULONG);

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    if (Values) {
        Allocator->Vtbl->FreePointer(Allocator, &Values);
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

//
// Count, then fill from the same private buffer. No sentinel is required.
// A comma needs a value on both sides, even across whitespace or comments.
//

static
ULONG
ParseKeysSubsetText(
    _In_reads_bytes_(Length) const BYTE *Input,
    _In_ ULONG Length,
    _Out_opt_ PULONG Values
    )
{
    BYTE Character;
    ULONG Base;
    ULONG Digit;
    ULONG Start;
    ULONG Value;
    ULONG Previous = 0;
    ULONG Offset = 0;
    ULONG Count = 0;
    BOOLEAN AfterComma = FALSE;

    while (Offset < Length) {
        Character = Input[Offset];
        if (Character == ' ' || (Character >= '\t' && Character <= '\r')) {
            Offset++;
            continue;
        }
        if (Character == '#') {
            while (Offset < Length &&
                   Input[Offset] != '\r' && Input[Offset] != '\n') {
                Offset++;
            }
            continue;
        }
        if (Character == ',') {
            if (!Count || AfterComma) {
                return 0;
            }
            AfterComma = TRUE;
            Offset++;
            continue;
        }

        Base = 10;
        if (Length - Offset >= 2 && Character == '0' &&
            (Input[Offset + 1] == 'x' || Input[Offset + 1] == 'X')) {
            Base = 16;
            Offset += 2;
        }
        Start = Offset;
        Value = 0;
        while (Offset < Length) {
            Character = Input[Offset];
            if (Character >= '0' && Character <= '9') {
                Digit = Character - '0';
            } else if (Base == 16 && Character >= 'a' && Character <= 'f') {
                Digit = Character - 'a' + 10;
            } else if (Base == 16 && Character >= 'A' && Character <= 'F') {
                Digit = Character - 'A' + 10;
            } else {
                break;
            }
            if (Value > (UINT32_MAX - Digit) / Base) {
                return 0;
            }
            Value = Value * Base + Digit;
            Offset++;
        }
        if (Offset == Start || (Count && Value <= Previous)) {
            return 0;
        }
        if (Values) {
            Values[Count] = Value;
        }
        Count++;
        Previous = Value;
        AfterComma = FALSE;
    }

    return AfterComma ? 0 : Count;
}

//
// Read at most one ULONG-sized byte count. Windows builds without the
// CRT use native file APIs. Preserve POSIX argv byte escapes in paths.
//

static
HRESULT
ExtractKeysSubsetFile(
    _In_ PALLOCATOR Allocator,
    _In_z_ PCWSTR Path,
    _In_ SIZE_T PathLength,
    _Out_ PKEYS_SUBSET Subset
    )
{
    BOOLEAN Binary;
    LARGE_INTEGER Size;
    ULONG Length;
    ULONG Count;
    ULONG Index;
    PULONG Values;
    PBYTE Input = NULL;
    ULONG Offset = 0;
    HRESULT Result = PH_E_SYSTEM_CALL_FAILED;
#ifdef PH_WINDOWS
    HANDLE File;
#else
    INT File;
    PSTR Name;
    struct stat Status;
#endif

    if (!PathLength) {
        return PH_E_INVALID_KEYS_SUBSET;
    }
    Binary = (PathLength >= 5 &&
              Path[PathLength - 5] == L'.' &&
              (Path[PathLength - 4] | 0x20) == L'k' &&
              (Path[PathLength - 3] | 0x20) == L'e' &&
              (Path[PathLength - 2] | 0x20) == L'y' &&
              (Path[PathLength - 1] | 0x20) == L's');

#ifdef PH_WINDOWS
    File = CreateFileW(Path, GENERIC_READ, FILE_SHARE_READ, NULL,
                       OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (File == INVALID_HANDLE_VALUE) {
        return Result;
    }
    if (!GetFileSizeEx(File, &Size)) {
        goto End;
    }
#else
    Name = CreateStringFromWide(Path);
    if (!Name) {
        return Result;
    }
    File = open(Name, O_RDONLY | O_NONBLOCK);
    free(Name);
    if (File < 0) {
        return Result;
    }
    if (fstat(File, &Status) || !S_ISREG(Status.st_mode)) {
        goto End;
    }
    Size.QuadPart = Status.st_size;
#endif

    if (Size.QuadPart <= 0 || Size.HighPart ||
        (Binary && Size.LowPart % sizeof(ULONG))) {
        Result = PH_E_INVALID_KEYS_SUBSET;
        goto End;
    }
    Length = Size.LowPart;
    Input = Allocator->Vtbl->Malloc(Allocator, Length);
    if (!Input) {
        Result = E_OUTOFMEMORY;
        goto End;
    }

    while (Offset < Length) {
        ULONG Chunk = min(Length - Offset, 1u << 20);
#ifdef PH_WINDOWS
        DWORD BytesRead;

        if (!ReadFile(File, Input + Offset, Chunk, &BytesRead, NULL) ||
            !BytesRead) {
            goto End;
        }
#else
        ssize_t BytesRead = read(File, Input + Offset, Chunk);

        if (BytesRead < 0 && errno == EINTR) {
            continue;
        }
        if (BytesRead <= 0) {
            goto End;
        }
#endif
        Offset += (ULONG)BytesRead;
    }

    Result = PH_E_INVALID_KEYS_SUBSET;
    if (Binary) {
        Count = (ULONG)(Length / sizeof(ULONG));
        Values = (PULONG)Input;
        for (Index = 0; Index < Count; Index++) {
            PBYTE Bytes = Input + Index * sizeof(ULONG);
            ULONG Value = ((ULONG)Bytes[0]       | (ULONG)Bytes[1] << 8 |
                           (ULONG)Bytes[2] << 16 | (ULONG)Bytes[3] << 24);

            if (Index && Value <= Values[Index - 1]) {
                goto End;
            }
            Values[Index] = Value;
        }
        Input = NULL;
    } else {
        Count = ParseKeysSubsetText(Input, Length, NULL);
        if (!Count || Count > UINT32_MAX / sizeof(ULONG)) {
            goto End;
        }
        Values = Allocator->Vtbl->Calloc(Allocator, Count, sizeof(ULONG));
        if (!Values) {
            Result = E_OUTOFMEMORY;
            goto End;
        }
        ParseKeysSubsetText(Input, Length, Values);
    }

    Subset->Values = Values;
    Subset->NumberOfValues = Count;
    Subset->ValueSizeInBytes = sizeof(ULONG);
    Result = S_OK;

End:
#ifdef PH_WINDOWS
    CloseHandle(File);
#else
    close(File);
#endif
    Allocator->Vtbl->FreePointer(Allocator, (PVOID *)&Input);
    return Result;
}

TRY_EXTRACT_SEED_MASK_COUNTS TryExtractSeedMaskCounts;

_Use_decl_annotations_
HRESULT
TryExtractSeedMaskCounts(
    PRTL Rtl,
    PALLOCATOR Allocator,
    PCUNICODE_STRING InputString,
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Param,
    BYTE SeedNumber,
    BYTE ByteNumber,
    BYTE NumberOfCounts
    )
{
    HRESULT Result;
    USHORT Index;
    ULONG Count;
    ULONG Cumulative;
    ULONGLONG Total;
    ULARGE_INTEGER Large;
    PSEED_MASK_COUNTS SeedMaskCounts = NULL;
    USHORT NumberOfInputStringChars;
    WCHAR Wide;
    PWCHAR Source;
    PWCHAR Dest;
    PVOID Buffer;

    if (NumberOfCounts != 32) {

        //
        // All our seed masks are 0x1f (31), so the only permitted value for
        // counts at the moment is 32.
        //

        return PH_E_INVALID_NUMBER_OF_SEED_MASK_COUNTS;
    }

    //
    // Try and extract the raw VALUE_ARRAY first.
    //

    Result = TryExtractValueArray(Rtl,
                                  Allocator,
                                  InputString,
                                  Param,
                                  FALSE);

    if (FAILED(Result)) {

        //
        // If we failed, nothing more to do, go straight to the end.
        //

        goto Error;
    }

    //
    // We extracted a VALUE_ARRAY successfully.  Ensure the correct number of
    // elements are present.
    //

    SeedMaskCounts = &Param->AsSeedMaskCounts;

    if (SeedMaskCounts->NumberOfValues != NumberOfCounts) {
        Result = PH_E_INVALID_NUMBER_OF_SEED_MASK_COUNT_ELEMENTS;
        goto Error;
    }

    //
    // We found the required number of elements.  Fill out the seed number and
    // byte number as per the function parameters, then loop over the provided
    // value array and calculate the total.
    //

    SeedMaskCounts->SeedNumber = SeedNumber;
    SeedMaskCounts->ByteNumber = ByteNumber;
    Total = 0;
    Cumulative = 0;

    for (Index = 0; Index < NumberOfCounts; Index++) {
        Count = SeedMaskCounts->Values[Index];
        Total += Count;
        if (Index == 0) {
            Cumulative = Count;
        } else {
            Cumulative += Count;
        }

        SeedMaskCounts->Cumulative[Index] = Cumulative;
    }

    //
    // Verify total is greater than 0 and less than MAX_ULONG.
    //

    if (Total == 0) {
        Result = PH_E_SEED_MASK_COUNT_TOTAL_IS_ZERO;
        goto Error;
    }

    Large.QuadPart = Total;
    if (Large.HighPart != 0) {
        Result = PH_E_SEED_MASK_COUNT_TOTAL_EXCEEDS_MAX_ULONG;
        goto Error;
    }

    SeedMaskCounts->Total = Large.LowPart;
    ASSERT(SeedMaskCounts->Cumulative[Index-1] == SeedMaskCounts->Total);

    //
    // Copy the input string, which will be comma separated, and convert all
    // the commas to spaces.  This allows us to dump it directly in CSV output
    // without botching up all the columns.
    //

    Buffer = Allocator->Vtbl->Calloc(Allocator,
                                     1,
                                     InputString->MaximumLength);
    if (Buffer == NULL) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    Source = InputString->Buffer;
    Dest = (PWCHAR)Buffer;
    NumberOfInputStringChars = InputString->Length / sizeof(WCHAR);

    for (Index = 0; Index < NumberOfInputStringChars; Index++) {
        Wide = Source[Index];
        if (Wide == L',') {
            Wide = L' ';
        }
        Dest[Index] = Wide;
    }

    SeedMaskCounts->CountsString.Length = InputString->Length;
    SeedMaskCounts->CountsString.MaximumLength = InputString->MaximumLength;
    SeedMaskCounts->CountsString.Buffer = Dest;

    //
    // We're done, finish up.
    //

    ASSERT(Result == S_OK);
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Free the underlying pointers if applicable.
    //

    if (SeedMaskCounts != NULL) {
        Allocator->Vtbl->FreePointer(Allocator,
                                     &SeedMaskCounts->Values);
        Allocator->Vtbl->FreePointer(Allocator,
                                     &SeedMaskCounts->CountsString.Buffer);
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;

}

FORCEINLINE
VOID
MaybeDeallocateTableCreateParameter(
    _In_ PALLOCATOR Allocator,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETER Param
    )
{
    if (DoesTableCreateParameterRequireDeallocation(Param->Id)) {
        if (IsSeedMaskCountParameter(Param->Id)) {
            Allocator->Vtbl->FreePointer(
                Allocator,
                &Param->AsSeedMaskCounts.CountsString.Buffer
            );
        }
        Param->Id = PerfectHashNullTableCreateParameterId;
        Allocator->Vtbl->FreePointer(Allocator,
                                     (PVOID *)&Param->AsVoidPointer);
    }
}

//
// Processing table create parameters is more involved than the flag-oriented
// routines above as we need to allocate or reallocate the parameters array
// when we find a match.
//

TRY_EXTRACT_ARG_TABLE_CREATE_PARAMETERS TryExtractArgTableCreateParameters;

_Use_decl_annotations_
HRESULT
TryExtractArgTableCreateParameters(
    PRTL Rtl,
    PCUNICODE_STRING Argument,
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    )
/*++

Routine Description:

    This routine tries to extract table create parameters from a given argument
    string.

    Table create parameters must adhere to the format "<Name>=<Value>"; i.e.
    an equal sign must be present and a valid value must trail it.

Arguments:

    Rtl - Supplies a pointer to an Rtl instance.

    Allocator - Supplies a pointer to an Allocator instance that will be used
        for all memory allocations.

        N.B. The same allocator should always be passed when parsing a command
             line string, as previous allocations may need to be reallocated if
             additional table create parameters are detected.

    Argument - Supplies a pointer to a UNICODE_STRING structure capturing the
        argument to process.  The string should *not* include leading dashes,
        e.g. if the command line argument was "--Seeds=0,0,15" the Argument
        parameter should be adjusted to point to "Seeds=0,0,15" by the time
        this routine is called.

    TableCreateParameters - Supplies a pointer to the table create parameters
        structure to be used for capturing params.

Return Value:

    Success codes:

    S_OK - A table create parameter was successfully extracted.

    S_FALSE - No table create parameter was detected.

    Error codes (note that these are not exhaustive):

    PH_E_COMMANDLINE_ARG_MISSING_VALUE - A table create parameter or best
        coverage type was detected, however, no equal sign or value was
        detected.

    E_OUTOFMEMORY - Out of memory.

    PH_E_INVALID_TABLE_CREATE_PARAMETERS - Invalid table create parameters.

    PH_E_KEYS_SUBSET_NOT_SORTED - The keys subset list of values was not sorted
        in ascending order.

    PH_E_DUPLICATE_VALUE_DETECTED_IN_KEYS_SUBSET - Duplicate value detected in
        keys subset.

    PH_E_INVALID_KEYS_SUBSET - Invalid keys subset value provided.

    PH_E_INVALID_MAIN_WORK_THREADPOOL_PRIORITY - Invalid main work threadpool
        priority.

    PH_E_INVALID_FILE_WORK_THREADPOOL_PRIORITY - Invalid file work threadpool
        priority.

    PH_E_INVALID_SEEDS - Invalid seeds.

--*/
{
    USHORT Count;
    USHORT Index;
    ULONG Value = 0;
    ULONGLONG TargetULongLong = 0;
    PWSTR Source;
    DOUBLE Double;
    PCHAR Buffer;
    PWSTR End;
    PWSTR Expected;
    PALLOCATOR Allocator;
    BOOLEAN ValueIsInteger = FALSE;
    BOOLEAN EqualSignFound = FALSE;
    BOOLEAN TableParamFound = FALSE;
    HRESULT Result = S_FALSE;
    PSTRING LocalStringA;
    PUNICODE_STRING Arg;
    UNICODE_STRING LocalArg = { 0 };
    UNICODE_STRING Temp = { 0 };
    PUNICODE_STRING ValueString;
    PUNICODE_STRING LocalString;
    ULONG NumberOfTableCreateParameters;
    PERFECT_HASH_TABLE_CREATE_PARAMETER_ID ParamId;
    PERFECT_HASH_TABLE_CREATE_PARAMETER LocalParam;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Param;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Existing;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER NewParams;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType;

    //
    // Use two X-macro expansions for declaring local variables for the table
    // create parameters and best coverage types.
    //

#define EXPAND_AS_TABLE_PARAM_DECL_ARG(Name) \
    DECL_ARG(Name);

    TABLE_CREATE_PARAMETER_TABLE_ENTRY(EXPAND_AS_TABLE_PARAM_DECL_ARG)
    DECL_ARG(KeysSubsetFile);

#define EXPAND_AS_BEST_COVERAGE_DECL_ARG(Name, Comparison, Comparator) \
    DECL_ARG(Comparison##Name);

    BEST_COVERAGE_TYPE_TABLE_ENTRY(EXPAND_AS_BEST_COVERAGE_DECL_ARG)

    //
    // Declare local variables for the threadpool priority values.
    //

    DECL_ARG(High);
    DECL_ARG(None);
    DECL_ARG(Auto);
    DECL_ARG(Sorted);
    DECL_ARG(Random);
    DECL_ARG(L1);
    DECL_ARG(L2);
    DECL_ARG(L3);
    DECL_ARG(Normal);
    DECL_ARG(Low);

    //
    // Invariant check: if number of table create parameters is 0, the array
    // pointer should be null, and vice versa.
    //

    NumberOfTableCreateParameters = TableCreateParameters->NumberOfElements;
    if (NumberOfTableCreateParameters == 0) {
        if (TableCreateParameters->Params != NULL) {
            return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
        }
    } else {
        if (TableCreateParameters->Params == NULL) {
            return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
        }
    }

    Allocator = TableCreateParameters->Allocator;

    ZeroStructInline(LocalParam);

    //
    // Find where the equals sign occurs, if at all.
    //

    Source = Argument->Buffer;
    Count = Argument->Length / sizeof(WCHAR);

    for (Index = 0; Index < Count; Index++) {
        if (*Source == L'=') {
            Source++;
            EqualSignFound = TRUE;
            break;
        }
        Source++;
    }

    //
    // Wire up LocalArg to Argument, and point the Arg pointer at it.
    // This allows us to fiddle with the length if we see an equal sign.
    //

    LocalArg.Length = Argument->Length;
    LocalArg.MaximumLength = Argument->MaximumLength;
    LocalArg.Buffer = Argument->Buffer;
    Arg = &LocalArg;

    if (EqualSignFound) {
        LocalArg.Length = (USHORT)RtlPointerToOffset(LocalArg.Buffer, Source-1);
        LocalArg.MaximumLength = LocalArg.Length;
        ASSERT(RTL_LAST_CHAR(&LocalArg) == L'=');
    }

    //
    // Initially, when this routine was first written, it didn't report an
    // error if a table create parameter or best coverage type name was
    // detected but no equal sign was present.  We've got a sloppy fix in
    // place for now: we check the incoming argument string against known
    // parameters and set a boolean flag if we find a match.  Then, if no
    // equal sign is found but we've found a param match, we can report this
    // error code back to the user in a more friendly manner.
    //
    // It's sloppy as we then repeat all the string comparisons later as part
    // of the macros (e.g. ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER()).
    //
    // This routine is only called at the start of the program in order to
    // parse command line arguments, so, eh, we can live with some sloppiness
    // for now.
    //

    //
    // Determine if the incoming argument matches any of our known parameters.
    //

#define EXPAND_AS_IS_TABLE_CREATE_PARAM(Name)                       \
    if (IS_EQUAL(Name)) {                                           \
        TableParamFound = IsValidPerfectHashTableCreateParameterId( \
            TableCreateParameter##Name##Id                          \
        );                                                          \
        break;                                                      \
    }

    do {
        TABLE_CREATE_PARAMETER_TABLE_ENTRY(EXPAND_AS_IS_TABLE_CREATE_PARAM)
    } while (0);

    if (IS_EQUAL(KeysSubsetFile)) {
        TableParamFound = TRUE;
    }

    if (!EqualSignFound) {

        //
        // No equal sign was found.  If a table create parameter *was* found,
        // report an error, otherwise, return S_FALSE, indicating that no param
        // was detected.
        //

        if (TableParamFound) {
            return PH_E_COMMANDLINE_ARG_MISSING_VALUE;
        } else {
            return S_FALSE;
        }
    }

    //
    // If no table parameter was found, return.
    //

    if (!TableParamFound) {
        return S_FALSE;
    }

    //
    // Verify our equal sign is in the right spot based on our
    // pointer arithmetic.
    //

    ASSERT(*(Source - 1) == L'=');
    ASSERT(Argument->Buffer[Index] == L'=');

    //
    // Wire up the ValueString variable to point immediately after the equals
    // sign.  The +1 in (Index + 1) accounts for (subtracts) the NULL.
    //

    ValueString = &Temp;
    ValueString->Buffer = Source;
    ValueString->Length = Argument->Length - (USHORT)(
        ((USHORT)(Index + 1) * (USHORT)sizeof(WCHAR))
    );
    ValueString->MaximumLength = ValueString->Length + sizeof(WCHAR);

    //
    // An oversized option can wrap the counted length and leave a
    // valid-looking prefix. Reject it before interpreting the value.
    //

    if (RTL_LAST_CHAR(ValueString) != L'\0') {
        return E_INVALIDARG;
    }

    //
    // Both file spellings use the existing KeysSubset parameter. Check
    // for duplicates before opening a second file or parsing its contents.
    //

    if (IS_EQUAL(KeysSubset) || IS_EQUAL(KeysSubsetFile)) {
        Result = GetTableCreateParameterForId(TableCreateParameters,
                                              TableCreateParameterKeysSubsetId,
                                              &Existing);
        if (Result == S_OK) {
            return PH_E_DUPLICATE_TABLE_CREATE_PARAMETER_DETECTED;
        }
        if (FAILED(Result)) {
            return Result;
        }

        if (IS_EQUAL(KeysSubsetFile) || *Source == L'@') {
            SIZE_T Skip = IS_EQUAL(KeysSubset) ? 1 : 0;
            SIZE_T Length = ValueString->Length / sizeof(WCHAR);

            Result = ExtractKeysSubsetFile(Allocator,
                                           Source + Skip,
                                           Length - Skip,
                                           &LocalParam.AsKeysSubset);
            if (FAILED(Result)) {
                return Result;
            }
            LocalParam.Id = TableCreateParameterKeysSubsetId;
            goto AddParam;
        }
    }

    if (IS_EQUAL(BestGraphShortlistCount)) {
        if (ValueString->Length != sizeof(WCHAR) ||
            (*Source != L'3' && *Source != L'5')) {
            return E_INVALIDARG;
        }
        LocalParam.Id = TableCreateParameterBestGraphShortlistCountId;
        LocalParam.AsULong = (ULONG)(*Source - L'0');
        goto AddParam;
    }

    if (IS_EQUAL(BestCoverageDtlbEntries)) {
        ULONGLONG Entries;

        if (!TryParseULongLongFromUnicodeString(ValueString, &Entries) ||
            Entries < MIN_BEST_COVERAGE_DTLB_ENTRIES ||
            Entries > MAX_BEST_COVERAGE_DTLB_ENTRIES) {
            return E_INVALIDARG;
        }
        LocalParam.Id = TableCreateParameterBestCoverageDtlbEntriesId;
        LocalParam.AsULong = (ULONG)Entries;
        goto AddParam;
    }

    if (IS_EQUAL(FastRangeBank1Elements) || IS_EQUAL(FastRangeBank2Elements)) {
        ULONGLONG Elements;

        if (!TryParseULongLongFromUnicodeString(ValueString, &Elements) ||
            !Elements || Elements > 0xffffffffULL) {
            return E_INVALIDARG;
        }
        LocalParam.Id = IS_EQUAL(FastRangeBank1Elements) ?
            TableCreateParameterFastRangeBank1ElementsId :
            TableCreateParameterFastRangeBank2ElementsId;
        LocalParam.AsULong = (ULONG)Elements;
        goto AddParam;
    }

    if (IS_EQUAL(FastRangeBank1Ratio) || IS_EQUAL(FastRangeBank2Ratio)) {
        //
        // The CRT-free converter accumulates a signed integer exponent
        // and accepts an empty one.  Bound it before conversion.
        //

        Count = ValueString->Length / sizeof(WCHAR);
        for (Index = 0; Index < Count; Index++) {
            if (Source[Index] == L'e' || Source[Index] == L'E') {
                Index++;
                if (Index < Count &&
                    (Source[Index] == L'+' || Source[Index] == L'-')) {
                    Index++;
                }
                if (Index == Count || Count - Index > 3) {
                    return E_INVALIDARG;
                }
                break;
            }
        }
        Double = wstrtod(ValueString->Buffer, &End);
        if (End != ValueString->Buffer + ValueString->Length / sizeof(WCHAR) ||
            !(Double > 0.0 && Double <= 4294967295.0)) {
            return E_INVALIDARG;
        }
        LocalParam.Id = IS_EQUAL(FastRangeBank1Ratio) ?
            TableCreateParameterFastRangeBank1RatioId :
            TableCreateParameterFastRangeBank2RatioId;
        LocalParam.AsDouble = Double;
        goto AddParam;
    }

    //
    // This pair has fixed length. Parse directly into the parameter
    // instead of allocating an array. A partial parse or wrap could
    // silently assign two workers the same shard.
    //

    if (IS_EQUAL(CuAttemptShard)) {
        ULONG Part = 0;
        ULONG Digit;
        PULONG Pair = LocalParam.AsCuAttemptShard;

        Count = ValueString->Length / sizeof(WCHAR);
        for (Index = 0; Index < Count; Index++) {
            if (Source[Index] == L',' && Index != 0 && Part == 0) {
                Part++;
                continue;
            }
            Digit = (ULONG)(Source[Index] - L'0');
            if (Digit > 9 || Pair[Part] > (0xFFFFFFFFu - Digit) / 10) {
                return E_INVALIDARG;
            }
            Pair[Part] = Pair[Part] * 10 + Digit;
        }
        if (Pair[0] >= Pair[1]) {
            return E_INVALIDARG;
        }
        LocalParam.Id = TableCreateParameterCuAttemptShardId;
        goto AddParam;
    }

    //
    // Attempt to convert the value string into an integer representation.  We
    // use 0 as the base in order to leverage the automatic hex/octal/decimal
    // parsing logic.
    //

    Result = Rtl->RtlUnicodeStringToInteger(ValueString, 0, &Value);
    if (SUCCEEDED(Result)) {
        ValueIsInteger = TRUE;
    }

#define SET_PARAM_ID(Name)                         \
    LocalParam.Id = TableCreateParameter##Name##Id

#define ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(Name) \
    if (IS_EQUAL(Name) && ValueIsInteger) {           \
        SET_PARAM_ID(Name);                           \
        LocalParam.AsULong = Value;                   \
        goto AddParam;                                \
    }

//
// A second decimal conversion can silently replace a hexadecimal seed or
// subsequence with zero. Parse the entire RNG value once, checking overflow.
//

#define ADD_RNG_PARAMETER(Name)                                             \
    if (IS_EQUAL(Name)) {                                                   \
        if (!TryParseULongLongFromUnicodeString(ValueString,                \
                                                &LocalParam.AsULongLong)) { \
            return E_INVALIDARG;                                            \
        }                                                                   \
        SET_PARAM_ID(Name);                                                 \
        goto AddParam;                                                      \
    }

    if (IS_EQUAL(MaxSolveAttempts) || IS_EQUAL(TableElements)) {
        ULONGLONG Limit;

        if (!TryParseULongLongFromUnicodeString(ValueString, &Limit) ||
            !Limit || Limit > 0xffffffffULL) {
            return E_INVALIDARG;
        }
        LocalParam.Id = IS_EQUAL(MaxSolveAttempts) ?
            TableCreateParameterMaxSolveAttemptsId :
            TableCreateParameterTableElementsId;
        LocalParam.AsULongLong = Limit;
        goto AddParam;
    }

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(MaxNumberOfEqualBestGraphs);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(MinAttempts);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(MaxAttempts);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(FixedAttempts);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(TargetNumberOfSolutions);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(BestCoverageAttempts);

    //
    // A wrapped width or a partially parsed option could reinterpret all
    // binary input or relax the caller's explicit text key limit.
    //

    if (IS_EQUAL(KeySizeInBytes)) {
        ULONGLONG Width;

        if (!TryParseULongLongFromUnicodeString(ValueString, &Width) ||
            (Width != 1 && Width != 2 && Width != 4 && Width != 8)) {
            return PH_E_INVALID_KEY_SIZE;
        }
        SET_PARAM_ID(KeySizeInBytes);
        LocalParam.AsULong = (ULONG)Width;
        goto AddParam;
    }

    if (IS_EQUAL(ValueSizeInBytes)) {
        ULONGLONG Width;

        if (!TryParseULongLongFromUnicodeString(ValueString, &Width) ||
            (Width != 4 && Width != 8)) {
            return PH_E_INVALID_VALUE_SIZE_IN_BYTES_PARAMETER;
        }
        SET_PARAM_ID(ValueSizeInBytes);
        LocalParam.AsULong = (ULONG)Width;
        goto AddParam;
    }

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(GraphImpl);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(MinNumberOfKeysForFindBestGraph);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(MaxSolveTimeInSeconds);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(FunctionHookCallbackIgnoreRip);

#define IS_VALUE_EQUAL(ValueName)                              \
    Rtl->RtlEqualUnicodeString(ValueString, &ValueName, FALSE)

    if (IS_EQUAL(TuneBestGraphOrder)) {
        SET_PARAM_ID(TuneBestGraphOrder);
        if (IS_VALUE_EQUAL(Auto)) {
            LocalParam.AsTuneBestGraphOrder = TuneBestGraphOrderAuto;
        } else if (IS_VALUE_EQUAL(Sorted)) {
            LocalParam.AsTuneBestGraphOrder = TuneBestGraphOrderSorted;
        } else if (IS_VALUE_EQUAL(Random)) {
            LocalParam.AsTuneBestGraphOrder = TuneBestGraphOrderRandom;
        } else {
            return E_INVALIDARG;
        }
        goto AddParam;
    }

    if (IS_EQUAL(FastRangeAsymmetryPreset)) {
        SET_PARAM_ID(FastRangeAsymmetryPreset);
        if (IS_VALUE_EQUAL(None)) {
            LocalParam.AsULong = FastRangePresetNone;
        } else if (IS_VALUE_EQUAL(Auto)) {
            LocalParam.AsULong = FastRangePresetAuto;
        } else if (IS_VALUE_EQUAL(L1)) {
            LocalParam.AsULong = FastRangePresetL1;
        } else if (IS_VALUE_EQUAL(L2)) {
            LocalParam.AsULong = FastRangePresetL2;
        } else if (IS_VALUE_EQUAL(L3)) {
            LocalParam.AsULong = FastRangePresetL3;
        } else {
            return E_INVALIDARG;
        }
        goto AddParam;
    }

#define ADD_PARAM_IF_EQUAL_AND_VALUE_EQUAL(Name, ValueName) \
    if (IS_EQUAL(Name) && IS_VALUE_EQUAL(ValueName)) {      \
        SET_PARAM_ID(Name);                                 \
        LocalParam.AsULongLong = Name##ValueName##Id;       \
        goto AddParam;                                      \
    }

#define EXPAND_AS_ADD_PARAM(Name, Comparison, Comparator) \
    ADD_PARAM_IF_EQUAL_AND_VALUE_EQUAL(BestCoverageType,  \
                                       Comparison##Name);

    BEST_COVERAGE_TYPE_TABLE_ENTRY(EXPAND_AS_ADD_PARAM);

#define ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV_OF_ASCENDING_INTEGERS(Name,  \
                                                                  Upper) \
    if (IS_EQUAL(Name)) {                                                \
        Result = TryExtractValueArray(Rtl,                               \
                                      Allocator,                         \
                                      ValueString,                       \
                                      &LocalParam,                       \
                                      TRUE);                             \
                                                                         \
        if (Result == S_OK) {                                            \
            SET_PARAM_ID(Name);                                          \
            goto AddParam;                                               \
        } else {                                                         \
            if (Result == PH_E_NOT_SORTED) {                             \
                Result = PH_E_##Upper##_NOT_SORTED;                      \
            } else if (Result == PH_E_DUPLICATE_DETECTED) {              \
                Result = PH_E_DUPLICATE_VALUE_DETECTED_IN_##Upper;       \
            } else if (Result != E_OUTOFMEMORY) {                        \
                Result = PH_E_INVALID_##Upper;                           \
            }                                                            \
            goto Error;                                                  \
        }                                                                \
    }

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV_OF_ASCENDING_INTEGERS(
        KeysSubset,
        KEYS_SUBSET
    );

#define ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV(Name, Upper) \
    if (IS_EQUAL(Name)) {                                \
        Result = TryExtractValueArray(Rtl,               \
                                      Allocator,         \
                                      ValueString,       \
                                      &LocalParam,       \
                                      FALSE);            \
                                                         \
        if (Result == S_OK) {                            \
            SET_PARAM_ID(Name);                          \
            goto AddParam;                               \
        } else {                                         \
            if (Result != E_OUTOFMEMORY) {               \
                Result = PH_E_INVALID_##Upper;           \
            }                                            \
            goto Error;                                  \
        }                                                \
    }

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV(Seeds, SEEDS);

#define ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV_SEED_MASK_COUNTS(Name,           \
                                                             Upper,          \
                                                             SeedNumber,     \
                                                             ByteNumber,     \
                                                             NumberOfCounts) \
    if (IS_EQUAL(Name)) {                                                    \
        Result = TryExtractSeedMaskCounts(Rtl,                               \
                                          Allocator,                         \
                                          ValueString,                       \
                                          &LocalParam,                       \
                                          SeedNumber,                        \
                                          ByteNumber,                        \
                                          NumberOfCounts);                   \
                                                                             \
        if (Result == S_OK) {                                                \
            SET_PARAM_ID(Name);                                              \
            TableCreateParameters->Flags.HasSeedMaskCounts = TRUE;           \
            goto AddParam;                                                   \
        } else {                                                             \
            if (Result != E_OUTOFMEMORY) {                                   \
                Result = PH_E_INVALID_##Upper;                               \
            }                                                                \
            goto Error;                                                      \
        }                                                                    \
    }

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV_SEED_MASK_COUNTS(
        Seed3Byte1MaskCounts,
        SEED3_BYTE1_MASK_COUNTS,
        3,
        1,
        32
    );

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV_SEED_MASK_COUNTS(
        Seed3Byte2MaskCounts,
        SEED3_BYTE2_MASK_COUNTS,
        3,
        2,
        32
    );

    if (IS_EQUAL(Rng)) {
        Result = PerfectHashLookupIdForName(Rtl,
                                            PerfectHashRngEnumId,
                                            ValueString,
                                            (PULONG)&LocalParam.AsRngId);
        if (SUCCEEDED(Result)) {
            SET_PARAM_ID(Rng);
            goto AddParam;
        } else {
            Result = PH_E_INVALID_RNG_NAME;
            goto Error;
        }
    }

    ADD_RNG_PARAMETER(RngSeed);

    ADD_RNG_PARAMETER(RngSubsequence);

    ADD_RNG_PARAMETER(RngOffset);

    //
    // CUDA-related arguments.
    //

    if (IS_EQUAL(CuRng)) {
        Result = PerfectHashLookupIdForName(Rtl,
                                            PerfectHashCuRngEnumId,
                                            ValueString,
                                            (PULONG)&LocalParam.AsCuRngId);
        if (SUCCEEDED(Result)) {
            SET_PARAM_ID(CuRng);
            goto AddParam;
        } else {
            Result = PH_E_INVALID_CU_RNG_NAME;
            goto Error;
        }
    }

    ADD_RNG_PARAMETER(CuRngSeed);

    ADD_RNG_PARAMETER(CuRngSubsequence);

    ADD_RNG_PARAMETER(CuRngOffset);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(CuConcurrency);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV(CuDevices, CU_DEVICES);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV(CuDevicesBlocksPerGrid,
                                        CU_DEVICES_BLOCKS_PER_GRID);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV(CuDevicesThreadsPerBlock,
                                        CU_DEVICES_THREADS_PER_BLOCK);

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_CSV(
        CuDevicesKernelRuntimeTargetInMilliseconds,
        CU_DEVICES_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS
    );

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_INTEGER(CuNumberOfRandomHostSeeds);

    if (IS_EQUAL(CuPtxPath)) {
        SET_PARAM_ID(CuPtxPath);
        LocalParam.AsUnicodeString.Length = ValueString->Length;
        LocalParam.AsUnicodeString.MaximumLength = ValueString->MaximumLength;
        LocalParam.AsUnicodeString.Buffer = ValueString->Buffer;
        goto AddParam;
    }

    if (IS_EQUAL(CuCudaDevRuntimeLibPath)) {
        SET_PARAM_ID(CuCudaDevRuntimeLibPath);
        LocalParam.AsUnicodeString.Length = ValueString->Length;
        LocalParam.AsUnicodeString.MaximumLength = ValueString->MaximumLength;
        LocalParam.AsUnicodeString.Buffer = ValueString->Buffer;
        goto AddParam;
    }


#define ADD_PARAM_IF_EQUAL_AND_VALUE_IS_TP_PRIORITY(Name, Upper)           \
    if (IS_EQUAL(Name##ThreadpoolPriority)) {                              \
        if (IS_VALUE_EQUAL(High)) {                                        \
            SET_PARAM_ID(Name##ThreadpoolPriority);                        \
            LocalParam.AsTpCallbackPriority = TP_CALLBACK_PRIORITY_HIGH;   \
            goto AddParam;                                                 \
        } else if (IS_VALUE_EQUAL(Normal)) {                               \
            SET_PARAM_ID(Name##ThreadpoolPriority);                        \
            LocalParam.AsTpCallbackPriority = TP_CALLBACK_PRIORITY_NORMAL; \
            goto AddParam;                                                 \
        } else if (IS_VALUE_EQUAL(Low)) {                                  \
            SET_PARAM_ID(Name##ThreadpoolPriority);                        \
            LocalParam.AsTpCallbackPriority = TP_CALLBACK_PRIORITY_LOW;    \
            goto AddParam;                                                 \
        } else {                                                           \
            Result = PH_E_INVALID_##Upper##_THREADPOOL_PRIORITY;           \
            goto Error;                                                    \
        }                                                                  \
    }

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_TP_PRIORITY(MainWork, MAIN_WORK);
    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_TP_PRIORITY(FileWork, FILE_WORK);

#define ADD_PARAM_IF_EQUAL_AND_VALUE_IS_DOUBLE(Name, Upper)                   \
    if (IS_EQUAL(Name)) {                                                     \
        End = NULL;                                                           \
        Expected = ValueString->Buffer + (ValueString->Length/sizeof(WCHAR)); \
        Double = wstrtod(ValueString->Buffer, &End);                          \
        if (End == Expected) {                                                \
            SET_PARAM_ID(Name);                                               \
            LocalParam.AsDouble = Double;                                     \
            goto AddParam;                                                    \
        }                                                                     \
        Result = PH_E_INVALID_##Upper;                                        \
        goto Error;                                                           \
    }

    ADD_PARAM_IF_EQUAL_AND_VALUE_IS_DOUBLE(SolutionsFoundRatio,
                                           SOLUTIONS_FOUND_RATIO);

    //
    // Best coverage target value will have a variable type (either an integer
    // or double) depending on the best coverage target type.
    //

    if (IS_EQUAL(BestCoverageTargetValue)) {

        //
        // Determine the best coverage type, as this will dictate the data type
        // used by the underlying target value.  If no best coverage type param
        // has been provided yet, return an error indicating to the user that it
        // must come before the --BestCoverageTargetValue param.
        //

        ParamId = TableCreateParameterBestCoverageTypeId;
        Result = GetTableCreateParameterForId(TableCreateParameters,
                                              ParamId,
                                              &Existing);
        if (FAILED(Result)) {
            goto Error;
        }

        if (Result == PH_S_TABLE_CREATE_PARAMETER_NOT_FOUND) {
            Result = PH_E_BEST_COVERAGE_TYPE_MUST_COME_BEFORE_BEST_COVERAGE_TARGET_VALUE;
            goto Error;
        }

        ASSERT(Result == S_OK);
        ASSERT(Existing != NULL);
        ASSERT(Existing->Id == ParamId);

        CoverageType = Existing->AsBestCoverageType;
        if (DoesBestCoverageTypeUseDouble(CoverageType)) {
            TableCreateParameters->Flags.HasBestCoverageTargetValue = TRUE;
            TableCreateParameters->Flags.BestCoverageTargetValueIsULongLong =
                FALSE;
            ADD_PARAM_IF_EQUAL_AND_VALUE_IS_DOUBLE(BestCoverageTargetValue,
                                                   BEST_COVERAGE_TARGET_VALUE);
        } else if (DoesBestCoverageTypeUseULongLong(CoverageType)) {
            if (!TryParseULongLongFromUnicodeString(ValueString,
                                                    &TargetULongLong)) {
                Result = PH_E_INVALID_BEST_COVERAGE_TARGET_VALUE;
                goto Error;
            }
            TableCreateParameters->Flags.HasBestCoverageTargetValue = TRUE;
            TableCreateParameters->Flags.BestCoverageTargetValueIsULongLong =
                TRUE;
            SET_PARAM_ID(BestCoverageTargetValue);
            LocalParam.AsULongLong = TargetULongLong;
            goto AddParam;
        } else {
            if (!TryParseULongLongFromUnicodeString(ValueString,
                                                    &TargetULongLong) ||
                TargetULongLong > (ULONGLONG)0xFFFFFFFFUL) {
                Result = PH_E_INVALID_BEST_COVERAGE_TARGET_VALUE;
                goto Error;
            }
            TableCreateParameters->Flags.HasBestCoverageTargetValue = TRUE;
            TableCreateParameters->Flags.BestCoverageTargetValueIsULongLong =
                FALSE;
            SET_PARAM_ID(BestCoverageTargetValue);
            LocalParam.AsULong = (ULONG)TargetULongLong;
            goto AddParam;
        }
    }

    if (IS_EQUAL(Remark)) {

        //
        // Wide callers may supply a saved command line independently
        // of the argument vector. Reject line breaks here as well.
        //

        Count = ValueString->Length / sizeof(WCHAR);
        for (Index = 0; Index < Count; Index++) {
            WCHAR Character = ValueString->Buffer[Index];

            if (Character == L'\r' || Character == L'\n') {
                Result = E_INVALIDARG;
                goto Error;
            }
            if (Character == L',') {
                Result = PH_E_INVALID_REMARK;
                goto Error;
            }
        }

        SET_PARAM_ID(Remark);
        LocalString = &LocalParam.AsUnicodeString;
        LocalString->Length = ValueString->Length;
        LocalString->MaximumLength = ValueString->MaximumLength;
        LocalString->Buffer = ValueString->Buffer;
        goto AddParam;
    }

    if (IS_EQUAL(FunctionHookCallbackDllPath)) {
        SET_PARAM_ID(FunctionHookCallbackDllPath);
        LocalString = &LocalParam.AsUnicodeString;
        LocalString->Length = ValueString->Length;
        LocalString->MaximumLength = ValueString->MaximumLength;
        LocalString->Buffer = ValueString->Buffer;
        goto AddParam;
    }

    if (IS_EQUAL(FunctionHookCallbackFunctionName)) {

        //
        // Do an inline conversion of the wide character function name to a
        // normal ASCII representation.  (GetProcAddress() only works for
        // ASCII names.)
        //

        SET_PARAM_ID(FunctionHookCallbackFunctionName);
        LocalStringA = &LocalParam.AsString;
        LocalStringA->Length = ValueString->Length / sizeof(WCHAR);
        LocalStringA->MaximumLength = ValueString->MaximumLength / sizeof(WCHAR);
        LocalStringA->Buffer = (PCHAR)ValueString->Buffer;
        Buffer = LocalStringA->Buffer;
        AppendWStrToCharBufferFast(&Buffer, ValueString->Buffer);
        LocalStringA->Buffer[LocalStringA->Length] = '\0';
        goto AddParam;
    }

    //
    // We shouldn't ever get here; we've already determined that a valid param
    // was detected earlier in the routine.
    //

    Result = PH_E_UNREACHABLE_CODE;
    PH_ERROR(TryExtractArgTableCreateParameters, Result);
    PH_RAISE(Result);

AddParam:

    //
    // If there are already table create parameters, we may have already seen
    // a parameter with the same ID.  Loop through all the existing ones and
    // see if we can find a match.  If so, return a duplicate error.
    //

    Param = TableCreateParameters->Params;

    for (Index = 0; Index < NumberOfTableCreateParameters; Index++, Param++) {
        if (Param->Id == LocalParam.Id) {
            Result = PH_E_DUPLICATE_TABLE_CREATE_PARAMETER_DETECTED;
            goto Error;
        }
    }

    //
    // If no parameters have been allocated yet, allocate from scratch.
    // Otherwise, reallocate.
    //

    if (NumberOfTableCreateParameters == 0) {

        ASSERT(TableCreateParameters->Params == NULL);

        NewParams = Allocator->Vtbl->Calloc(Allocator, 1, sizeof(*Param));

    } else {

        ASSERT(TableCreateParameters->Params != NULL);

        NewParams = (
            Allocator->Vtbl->ReCalloc(
                Allocator,
                TableCreateParameters->Params,
                (ULONG_PTR)NumberOfTableCreateParameters + 1,
                sizeof(*Param)
            )
        );

    }

    if (!NewParams) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    //
    // Write our new parameter to the end of the array.
    //

    Param = &NewParams[NumberOfTableCreateParameters];
    CopyMemory(Param, &LocalParam, sizeof(*Param));

    //
    // Update the structure and finish up.
    //

    TableCreateParameters->NumberOfElements++;
    TableCreateParameters->Params = NewParams;

    Result = S_OK;
    goto End;

Error:

    //
    // Ownership only transfers once the parameter is appended.
    //

    MaybeDeallocateTableCreateParameter(Allocator, &LocalParam);

    if (Result == S_FALSE) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

CLEANUP_TABLE_CREATE_PARAMETERS CleanupTableCreateParameters;

_Use_decl_annotations_
HRESULT
CleanupTableCreateParameters(
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    )
/*++

Routine Description:

    Walks the array of individual table create parameter pointers and, if
    applicable for the given parameter type, releases any memory that was
    allocated for the parameter.

Arguments:

    TableCreateParameters - Supplies a pointer to the table create parameters
        structure for which the cleanup is to be performed.

Return Value:

    S_OK - Success.

    E_POINTER - TableCreateParameters was NULL.

    PH_E_INVALID_TABLE_CREATE_PARAMETERS - Invalid table create parameters.

--*/
{
    ULONG Index;
    ULONG Count;
    PALLOCATOR Allocator;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Param;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Params;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(TableCreateParameters)) {
        return E_POINTER;
    }

    Count = TableCreateParameters->NumberOfElements;
    Param = Params = TableCreateParameters->Params;

    //
    // Invariant checks: if count is 0, params should be NULL, and vice versa.
    //

    if (Count == 0) {

        if (Params != NULL) {
            return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
        }

        //
        // There are no parameters, nothing to clean up.
        //

        goto End;
    }

    if (Params == NULL) {
        return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
    }

    //
    // Argument validation complete; there is at least one or more table create
    // parameter that needs to be checked for potential deallocation.
    //

    Allocator = TableCreateParameters->Allocator;

    for (Index = 0; Index < Count; Index++, Param++) {
        MaybeDeallocateTableCreateParameter(Allocator, Param);
    }

    Allocator->Vtbl->FreePointer(Allocator, &TableCreateParameters->Params);

    //
    // Intentional follow-on to End.
    //

End:

    //
    // Explicitly clear the number of elements and params pointer before
    // returning success to the caller.
    //

    TableCreateParameters->NumberOfElements = 0;
    TableCreateParameters->Params = NULL;

    return S_OK;
}

GET_TABLE_CREATE_PARAMETER_FOR_ID GetTableCreateParameterForId;

_Use_decl_annotations_
HRESULT
GetTableCreateParameterForId(
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters,
    PERFECT_HASH_TABLE_CREATE_PARAMETER_ID ParameterId,
    PPERFECT_HASH_TABLE_CREATE_PARAMETER *Parameter
    )
/*++

Routine Description:

    Returns the table create parameter for the given ID if one is present.

Arguments:

    TableCreateParameters - Supplies a pointer to the table create parameters
        structure for which the cleanup is to be performed.

Return Value:

    S_OK - Successfully found parametr.

    PH_S_TABLE_CREATE_PARAMETER_NOT_FOUND - No parameter found matching ID.

    E_POINTER - TableCreateParameters was NULL.

    PH_E_INVALID_TABLE_CREATE_PARAMETERS - Invalid table create parameters.

--*/
{
    ULONG Index;
    ULONG Count;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Param;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Params;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(TableCreateParameters)) {
        return E_POINTER;
    }

    Count = TableCreateParameters->NumberOfElements;
    Param = Params = TableCreateParameters->Params;

    //
    // Invariant checks: if count is 0, params should be NULL, and vice versa.
    //

    if (Count == 0) {

        if (Params != NULL) {
            return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
        }

        //
        // There are no parameters, nothing to search.
        //

        return PH_S_TABLE_CREATE_PARAMETER_NOT_FOUND;
    }

    if (Params == NULL) {
        return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
    }

    //
    // Argument validation complete.  Try and find the parameter.
    //

    for (Index = 0; Index < Count; Index++, Param++) {
        if (Param->Id == ParameterId) {

            //
            // We found the parameter we were looking for.  Update the caller's
            // pointer and return success.
            //

            *Parameter = Param;
            return S_OK;
        }
    }

    //
    // No parameter found.
    //

    return PH_S_TABLE_CREATE_PARAMETER_NOT_FOUND;

}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
