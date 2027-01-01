/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashContextTableCreate.c

Abstract:

    This module implements the context's table create routine for the perfect
    hash library.  It is analogous to the bulk create functionality, except it
    operates on a single keys file instead of a directory of keys.

--*/

#include "stdafx.h"

#ifndef PH_ONLINE_ONLY

#include "PerfectHashTls.h"

//
// Method implementations.
//

PERFECT_HASH_CONTEXT_TABLE_CREATE PerfectHashContextTableCreate;

_Use_decl_annotations_
HRESULT
PerfectHashContextTableCreate(
    PPERFECT_HASH_CONTEXT Context,
    PCUNICODE_STRING KeysPath,
    PCUNICODE_STRING BaseOutputDirectory,
    PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    PPERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS ContextTableCreateFlagsPointer,
    PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlagsPointer,
    PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlagsPointer,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlagsPointer,
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    )
/*++

Routine Description:

    Attempts to create perfect hash table for the given keys file.

Arguments:

    Context - Supplies an instance of PERFECT_HASH_CONTEXT.

    KeysPath - Supplies a pointer to a UNICODE_STRING structure that represents
        a fully-qualified path of the keys directory.

    BaseOutputDirectory - Supplies a pointer to a UNICODE_STRING structure that
        represents a fully-qualified path of the directory where the perfect
        hash table files generated as part of this routine will be saved.

    AlgorithmId - Supplies the algorithm to use.

    HashFunctionId - Supplies the hash function to use.

    MaskFunctionId - Supplies the type of masking to use.

    ContextTableCreateFlags - Optionally supplies a pointer to a context
        table create flags structure that can be used to customize behavior.

    KeysLoadFlags - Optionally supplies a pointer to a key loading flags
        structure that can be used to customize key loading behavior.

    TableCreateFlags - Optionally supplies a pointer to a table create flags
        structure that can be used to customize table creation behavior.

    TableCompileFlags - Optionally supplies a pointer to a compile table flags
        structure that can be used to customize table compilation behavior.

    TableCreateParameters - Optionally supplies a pointer to table create
        parameters that can be used to further customize table creation
        behavior.

Return Value:

    S_OK - Success.

    The following error codes may also be returned.  Note that this list is not
    guaranteed to be exhaustive; that is, error codes other than the ones listed
    below may also be returned.

    E_POINTER - One or more mandatory parameters were NULL pointers.

    E_INVALIDARG - KeysPath or BaseOutputDirectory were invalid.

    PH_E_INVALID_ALGORITHM_ID - Invalid algorithm ID.

    PH_E_INVALID_HASH_FUNCTION_ID - Invalid hash function ID.

    PH_E_INVALID_MASK_FUNCTION_ID - Invalid mask function ID.

    PH_E_INVALID_MAXIMUM_CONCURRENCY - Invalid maximum concurrency.

    PH_E_INVALID_KEYS_LOAD_FLAGS - Invalid keys load flags.

    PH_E_INVALID_TABLE_CREATE_FLAGS - Invalid table create flags.

    PH_E_INVALID_TABLE_LOAD_FLAGS - Invalid table load flags.

    PH_E_INVALID_TABLE_COMPILE_FLAGS - Invalid table compile flags.

--*/
{
    PERFECT_HASH_CREATE_OUTPUT CreateOutput = { 0 };
    BOOLEAN Silent;
    BOOLEAN MonitorLowMemory;
    HRESULT Result = S_OK;
    HRESULT CleanupResult;
    HANDLE OutputHandle = NULL;
    ULONG BytesWritten = 0;
    ULONG KeySizeInBytes = 0;
    PPERFECT_HASH_KEYS Keys = NULL;
    PPERFECT_HASH_TABLE Table = NULL;
    PPERFECT_HASH_DIRECTORY BaseOutputDir = NULL;
    PERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS ContextTableCreateFlags;
    PERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    PERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags;
    PERFECT_HASH_CPU_ARCH_ID CpuArchId;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Context)) {
        return E_POINTER;
    }

    VALIDATE_FLAGS(ContextTableCreate, CONTEXT_TABLE_CREATE, ULong);
    VALIDATE_FLAGS(KeysLoad, KEYS_LOAD, ULong);
    VALIDATE_FLAGS(TableCompile, TABLE_COMPILE, ULong);

    //
    // IsValidTableCreateFlags() returns a more specific error code than the
    // other validation routines invoked above (which would be converted into
    // PH_E_INVALID_TABLE_CREATE_FLAGS if we used the VALIDATE_FLAGS macro).
    //

    if (ARGUMENT_PRESENT(TableCreateFlagsPointer)) {
        Result = IsValidTableCreateFlags(TableCreateFlagsPointer);
        if (FAILED(Result)) {
            return Result;
        } else {
            TableCreateFlags.AsULongLong = TableCreateFlagsPointer->AsULongLong;
        }
    } else {
        TableCreateFlags.AsULongLong = 0;
    }

    Result = PerfectHashContextPrepareTableCreateFlags(
        &TableCreateFlags,
        ContextTableCreateFlags.SkipTestAfterCreate,
        ContextTableCreateFlags.Compile,
        TableCompileFlags.Jit
    );
    if (FAILED(Result)) {
        return Result;
    }

    if (!ARGUMENT_PRESENT(KeysPath)) {
        return E_POINTER;
    } else if (!IsValidMinimumDirectoryUnicodeString(KeysPath)) {
        return E_INVALIDARG;
    }

    if (!IsSupportedPerfectHashMaskFunctionId(MaskFunctionId)) {
        return PH_E_INVALID_MASK_FUNCTION_ID;
    }

    if (!ARGUMENT_PRESENT(BaseOutputDirectory)) {
        return E_POINTER;
    } else if (!IsValidMinimumDirectoryUnicodeString(BaseOutputDirectory)) {
        return E_INVALIDARG;
    }
    else {
        Result = Context->Vtbl->SetBaseOutputDirectory(Context,
                                                       BaseOutputDirectory);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashContextSetBaseOutputDirectory, Result);
            return Result;
        }

        Result = Context->Vtbl->GetBaseOutputDirectory(Context, &BaseOutputDir);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashContextGetBaseOutputDirectory, Result);
            return Result;
        }
        RELEASE(BaseOutputDir);
    }

    if (!IsValidPerfectHashAlgorithmId(AlgorithmId)) {
        return E_INVALIDARG;
    }

    if (!IsValidPerfectHashHashFunctionId(HashFunctionId)) {
        return E_INVALIDARG;
    }

    //
    // Arguments have been validated, proceed.
    //

    MonitorLowMemory = (ContextTableCreateFlags.MonitorLowMemory != FALSE);
    Result = PerfectHashContextInitializeLowMemoryMonitor(
        Context,
        MonitorLowMemory
    );
    if (FAILED(Result)) {
        PH_ERROR(PerfectHashContextInitializeLowMemoryMonitor, Result);
        return Result;
    }

    AcquireSRWLockShared(&Context->CommandLineLock);

#ifdef PH_WINDOWS
    Result = PerfectHashContextTryPrepareCallbackTableValuesFile(
        Context,
        TableCreateFlags
    );

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashContextTryPrepareCallbackTableValuesFile, Result);
        goto Error;
    }
#endif

    SetContextTableCreate(Context);

    Result = PerfectHashContextPrepareCreateOutput(Context,
                                                   &CreateOutput,
                                                   TableCreateParameters,
                                                   &TableCreateFlags);
    if (FAILED(Result)) {
        goto Error;
    }
    Silent = (TableCreateFlags.Silent != FALSE);

    //
    // Get a reference to the stdout handle.
    //

    if (!Context->OutputHandle) {
        Context->OutputHandle = GetStdHandle(STD_OUTPUT_HANDLE);
        if (!Context->OutputHandle) {
            SYS_ERROR(GetStdHandle);
            goto Error;
        }
    }

    OutputHandle = Context->OutputHandle;

    CpuArchId = PerfectHashGetCurrentCpuArch();

    //
    // Initialize the key size based on keys load flags or table create params.
    // We pass this value to Keys->Vtbl->Load().
    //

    Result = PerfectHashContextInitializeKeySize(&KeysLoadFlags,
                                                 TableCreateParameters,
                                                 IsTextKeysPath(KeysPath),
                                                 &KeySizeInBytes);
    if (FAILED(Result)) {
        PH_ERROR(PerfectHashContextInitializeKeySize, Result);
        goto Error;
    }

    //
    // Create a keys instance.
    //

    Result = Context->Vtbl->CreateInstance(Context,
                                           NULL,
                                           &IID_PERFECT_HASH_KEYS,
                                           &Keys);

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashKeysCreateInstance, Result);
        goto Error;
    }

    //
    // Load the keys.
    //

    Result = Keys->Vtbl->Load(Keys,
                              &KeysLoadFlags,
                              KeysPath,
                              KeySizeInBytes);

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashKeysLoad, Result);
        goto Error;
    }

    Result = PerfectHashContextEnsureCreateOutputOpen(&CreateOutput,
                                                      Context,
                                                      KeysPath,
                                                      NULL,
                                                      FALSE);
    if (FAILED(Result)) {
        goto Error;
    }

    //
    // Proceed with table creation.
    //

    ASSERT(Table == NULL);

    Result = Context->Vtbl->CreateInstance(Context,
                                           NULL,
                                           &IID_PERFECT_HASH_TABLE,
                                           &Table);

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashTableCreateInstance, Result);
        goto Error;
    }

    //
    // Match Table->Create's default for omitted flags after the loader
    // has resolved this file's key width.
    //

    if (!ARGUMENT_PRESENT(TableCreateFlagsPointer)) {
        TableCreateFlags.HashAllKeysFirst = (
            Keys->KeySizeInBytes == sizeof(ULONGLONG)
        );
    }

    Table->DeferResultsCallback = TRUE;
    Result = Table->Vtbl->Create(Table,
                                 Context,
                                 AlgorithmId,
                                 HashFunctionId,
                                 MaskFunctionId,
                                 Keys,
                                 &TableCreateFlags,
                                 TableCreateParameters);

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashTableCreate, Result);
        goto Error;
    }

    if (CtrlCPressed) {
        Result = PH_E_CTRL_C_PRESSED;
        goto Error;
    }

    PRINT_CHAR_FOR_TABLE_CREATE_RESULT(Result);
    NEWLINE();

    if (Result != S_OK) {

        if (Result == PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION &&
            Context->State.FixedAttemptsReached) {
            Result = S_OK;
        }

    } else {

        //
        // Test the table, if applicable.
        //

        if (!ContextTableCreateFlags.SkipTestAfterCreate) {

            Result = Table->Vtbl->Test(Table, Keys, FALSE);

            if (FAILED(Result)) {
                PH_ERROR(PerfectHashTableTest, Result);
                goto Error;
            }
        }

        //
        // Compile the table.
        //

        if (ContextTableCreateFlags.Compile) {

            Result = Table->Vtbl->Compile(Table,
                                          &TableCompileFlags,
                                          CpuArchId);

            if (FAILED(Result)) {
                PH_ERROR(PerfectHashTableCompile, Result);
                goto Error;
            }
        }
    }

    CleanupResult = PerfectHashContextCommitCreateResult(&CreateOutput,
                                                         Context,
                                                         KeysPath,
                                                         Table,
                                                         FALSE);
    if (FAILED(CleanupResult)) {
        Result = CleanupResult;
    }

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    //
    // Release all references.
    //

    RELEASE(Keys);
    RELEASE(Table);

    ClearContextTableCreate(Context);

    CleanupResult = CloseTelemetryJson(&CreateOutput.Json,
                                       FAILED(Result) || CtrlCPressed);
    if (FAILED(CleanupResult) && SUCCEEDED(Result)) {
        Result = CleanupResult;
    }

    ReleaseSRWLockShared(&Context->CommandLineLock);

    return Result;
}

//
// Helper macros for argument extraction.  Copy-and-pasted from the bulk
// create implementation; we should look at cleaning this up down the track.
//

#define GET_LENGTH(Name) (USHORT)(wcslen(Name->Buffer) * sizeof(WCHAR))
#define GET_MAX_LENGTH(Name) Name->Length + sizeof(WCHAR)

#define VALIDATE_ID(Name, Upper)                                       \
    if (FAILED(Rtl->RtlUnicodeStringToInteger(String,                  \
                                              10,                      \
                                              (PULONG)Name##Id))) {    \
        return PH_E_INVALID_##Upper##_ID;                              \
    } else if (*Name##Id == 0) {                                       \
        Result = PerfectHashLookupIdForName(Rtl,                       \
                                            PerfectHash##Name##EnumId, \
                                            String,                    \
                                            (PULONG)Name##Id);         \
        if (FAILED(Result)) {                                          \
            return PH_E_INVALID_##Upper##_ID;                          \
        }                                                              \
    }                                                                  \
    if (!IsValidPerfectHash##Name##Id(*Name##Id)) {                    \
        return PH_E_INVALID_##Upper##_ID;                              \
    }

#define EXTRACT_ID(Name, Upper)                     \
    CurrentArg++;                                   \
    String->Buffer = *ArgW++;                       \
    String->Length = GET_LENGTH(String);            \
    String->MaximumLength = GET_MAX_LENGTH(String); \
    VALIDATE_ID(Name, Upper)

PERFECT_HASH_CONTEXT_EXTRACT_TABLE_CREATE_ARGS_FROM_ARGVW
    PerfectHashContextExtractTableCreateArgsFromArgvW;

_Use_decl_annotations_
HRESULT
PerfectHashContextExtractTableCreateArgsFromArgvW(
    PPERFECT_HASH_CONTEXT Context,
    ULONG NumberOfArguments,
    LPWSTR *ArgvW,
    LPWSTR CommandLineW,
    PUNICODE_STRING KeysPath,
    PUNICODE_STRING BaseOutputDirectory,
    PPERFECT_HASH_ALGORITHM_ID AlgorithmId,
    PPERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    PPERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    PULONG MaximumConcurrency,
    PPERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS ContextTableCreateFlags,
    PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags,
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    )
/*++

Routine Description:

    Extracts arguments for the table create functionality from an argument
    vector array, typically obtained from a commandline invocation.

Arguments:

    Context - Supplies a pointer to the PERFECT_HASH_CONTEXT instance
        for which the arguments are to be extracted.

    NumberOfArguments - Supplies the number of elements in the ArgvW array.

    ArgvW - Supplies a pointer to an array of wide C string arguments.

    CommandLineW - Supplies a pointer to the original command line used to
        construct the ArgvW array above. Telemetry and generated source
        include this text without checking it against ArgvW.

    KeysPath - Supplies a pointer to a UNICODE_STRING structure that will be
        filled out with the keys path.

    BaseOutputDirectory - Supplies a pointer to a UNICODE_STRING structure that
        will be filled out with the output directory.

    AlgorithmId - Supplies the address of a variable that will receive the
        algorithm ID.

    HashFunctionId - Supplies the address of a variable that will receive the
        hash function ID.

    MaskFunctionId - Supplies the address of a variable that will receive the
        mask function ID.

    MaximumConcurrency - Supplies the address of a variable that will receive
        the maximum concurrency.

    ContextTableCreateFlags - Supplies the address of a variable that will
        receive the context table-create flags.

    TableCreateFlags - Supplies the address of a variable that will receive the
        bulk-create flags.

    KeysLoadFlags - Supplies the address of a variable that will receive
        the keys load flags.

    TableCreateFlags - Supplies the address of a variable that will receive
        the table create flags.

    TableLoadFlags - Supplies the address of a variable that will receive the
        the load table flags.

    TableCompileFlags - Supplies the address of a variable that will receive
        the table compile flags.

    TableCreateParameters - Supplies the address of a table create params
        structure that will receive any extracted params.

Return Value:

    S_OK - Arguments extracted successfully.

    E_POINTER - One or more mandatory parameters were NULL pointers.

    E_INVALIDARG - An argument was missing or too long.

    PH_E_CONTEXT_TABLE_CREATE_INVALID_NUM_ARGS - Invalid number of arguments.

    PH_E_INVALID_ALGORITHM_ID - Invalid algorithm ID.

    PH_E_INVALID_HASH_FUNCTION_ID - Invalid hash function ID.

    PH_E_INVALID_MASK_FUNCTION_ID - Invalid mask function ID.

    PH_E_INVALID_MAXIMUM_CONCURRENCY - Invalid maximum concurrency.

--*/
{
    PRTL Rtl;
    LPWSTR *ArgW;
    LPWSTR Arg;
    HRESULT Result = S_OK;
    HRESULT CleanupResult;
    HRESULT DebuggerResult;
    ULONG CurrentArg = 1;
    PALLOCATOR Allocator;
    UNICODE_STRING Temp;
    PUNICODE_STRING String;
    BOOLEAN InvalidPrefix;
    DEBUGGER_CONTEXT_FLAGS Flags;
    BOOLEAN ValidNumberOfArguments;
    PDEBUGGER_CONTEXT DebuggerContext;

    String = &Temp;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Context)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(ArgvW)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(CommandLineW)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(KeysPath)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(BaseOutputDirectory)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(AlgorithmId)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(HashFunctionId)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(MaskFunctionId)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(MaximumConcurrency)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(ContextTableCreateFlags)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(KeysLoadFlags)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(TableCreateFlags)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(TableCompileFlags)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(TableCreateParameters)) {
        return E_POINTER;
    }

    ValidNumberOfArguments = (NumberOfArguments >= 7);

    if (!ValidNumberOfArguments) {
        return PH_E_CONTEXT_TABLE_CREATE_INVALID_NUM_ARGS;
    }

    if (!PhCreateArgumentsFit(NumberOfArguments, ArgvW)) {
        return E_INVALIDARG;
    }

    //
    // Argument validation complete, continue.
    //

    ArgW = &ArgvW[1];
    Rtl = Context->Rtl;
    Allocator = Context->Allocator;

    //
    // Extract keys path.
    //

    CurrentArg++;
    KeysPath->Buffer = *ArgW++;
    KeysPath->Length = GET_LENGTH(KeysPath);
    KeysPath->MaximumLength = GET_MAX_LENGTH(KeysPath);

    //
    // Extract base output directory.
    //

    CurrentArg++;
    BaseOutputDirectory->Buffer = *ArgW++;
    BaseOutputDirectory->Length = GET_LENGTH(BaseOutputDirectory);
    BaseOutputDirectory->MaximumLength = GET_MAX_LENGTH(BaseOutputDirectory);

    //
    // Extract algorithm ID, hash function and mask function.
    //

    EXTRACT_ID(Algorithm, ALGORITHM);
    EXTRACT_ID(HashFunction, HASH_FUNCTION);
    EXTRACT_ID(MaskFunction, MASK_FUNCTION);

    //
    // Extract maximum concurrency.
    //

    CurrentArg++;
    String->Buffer = *ArgW++;
    String->Length = GET_LENGTH(String);
    String->MaximumLength = GET_MAX_LENGTH(String);

    if (FAILED(Rtl->RtlUnicodeStringToInteger(String,
                                              10,
                                              MaximumConcurrency))) {
        return PH_E_INVALID_MAXIMUM_CONCURRENCY;
    }

    //
    // Zero all flags (except for table create flags, as these may have
    // default values) and table create parameters.
    //

    KeysLoadFlags->AsULong = 0;
    TableCompileFlags->AsULong = 0;

    for (; CurrentArg < NumberOfArguments; CurrentArg++, ArgW++) {

        String->Buffer = Arg = *ArgW;
        String->Length = GET_LENGTH(String);
        String->MaximumLength = GET_MAX_LENGTH(String);

        //
        // If the argument doesn't start with two dashes, report it.
        //

        InvalidPrefix = (
            (String->Length <= 2 * sizeof(WCHAR)) ||
            (!(*Arg++ == L'-' && *Arg++ == L'-'))
        );

        if (InvalidPrefix) {
            goto InvalidArg;
        }

        //
        // Advance the buffer past the two dashes and update lengths
        // accordingly.
        //

        String->Buffer += 2;
        String->Length -= (sizeof(WCHAR) * 2);
        String->MaximumLength -= (sizeof(WCHAR) * 2);

        //
        // Try each argument extraction routine for this argument; if it
        // indicates an error, report it and break out of the loop.  If it
        // indicates it successfully extracted the argument (Result == S_OK),
        // continue onto the next argument.  Otherwise, verify it indicates
        // that no argument was extracted (S_FALSE), then try the next routine.
        //

#define TRY_EXTRACT_ARG(Name)                                                 \
    Result = TryExtractArg##Name##Flags(Rtl, Allocator, String, Name##Flags); \
    if (FAILED(Result)) {                                                     \
        PH_ERROR(ExtractTableCreateArgs_TryExtractArg##Name##Flags, Result);  \
        break;                                                                \
    } else if (Result == S_OK) {                                              \
        continue;                                                             \
    } else {                                                                  \
        ASSERT(Result == S_FALSE);                                            \
    }

        TRY_EXTRACT_ARG(ContextTableCreate);
        TRY_EXTRACT_ARG(KeysLoad);
        TRY_EXTRACT_ARG(TableCreate);
        TRY_EXTRACT_ARG(TableCompile);

        //
        // If we get here, none of the previous extraction routines claimed the
        // argument, so, provide the table create parameters extraction routine
        // an opportunity to run.
        //

        Result = TryExtractArgTableCreateParameters(Rtl,
                                                    String,
                                                    TableCreateParameters);

        if (Result == S_OK) {
            continue;
        }

        if (Result == PH_E_COMMANDLINE_ARG_MISSING_VALUE) {
            PH_MESSAGE_ARGS(Result, String);
            break;
        }

        if (FAILED(Result)) {
            PH_ERROR(ExtractBulkCreateArgs_TryExtractTableCreateParams, Result);
            break;
        }

        ASSERT(Result == S_FALSE);

InvalidArg:

        //
        // If we get here, we don't recognize the argument.
        //


        Result = PH_E_INVALID_COMMANDLINE_ARG;
        PH_MESSAGE_ARGS(Result, String);
        break;
    }

    if (SUCCEEDED(Result)) {

        //
        // Initialize the debugger flags from the table create flags, initialize
        // the debugger context, then, maybe wait for a debugger attach.  This
        // is a no-op on Windows, or if no debugger has been requested.
        //

        Flags.AsULong = 0;
        Flags.WaitForGdb = (TableCreateFlags->WaitForGdb != FALSE);
        Flags.WaitForCudaGdb = (TableCreateFlags->WaitForCudaGdb != FALSE);
        Flags.UseGdbForHostDebugging = (
            TableCreateFlags->UseGdbForHostDebugging != FALSE
        );

        //
        // Initialize the debugger context.  It's a singleton stashed in the
        // RTL structure.  We capture the result in DebuggerResult, not Result,
        // as we don't want to overwrite the error code before a debugger has
        // had a chance to attach.
        //

        DebuggerContext = &Rtl->DebuggerContext;
        DebuggerResult = InitializeDebuggerContext(DebuggerContext, &Flags);

        if (FAILED(DebuggerResult)) {

            PH_ERROR(InitializeDebuggerContext, DebuggerResult);

            //
            // *Now* we can propagate the debugger result back as the primary
            // result, which ensures the cleanup code below runs.
            //

            Result = DebuggerResult;

        } else {

            //
            // Debugger context was successfully initialized, so, maybe wait for
            // a debugger to attach (depending on what flags were supplied).
            //

            Result = MaybeWaitForDebuggerAttach(DebuggerContext);
            if (FAILED(Result)) {
                PH_ERROR(MaybeWaitForDebuggerAttach, Result);
            }

        }
    }

    if (SUCCEEDED(Result)) {
        CleanupResult = PerfectHashContextSaveCommandLine(Context,
                                                          CommandLineW);
        if (SUCCEEDED(CleanupResult)) {
            CleanupResult = PerfectHashContextSaveKeysSubsetPath(
                Context,
                NumberOfArguments,
                ArgvW
            );
        }
        if (FAILED(CleanupResult)) {
            Result = CleanupResult;
        }
    }

    //
    // If we failed, clean up the table create parameters.  If that fails,
    // report the error, then replace our return value error code with that
    // error code.
    //

    if (FAILED(Result)) {
        CleanupResult = CleanupTableCreateParameters(TableCreateParameters);
        if (FAILED(CleanupResult)) {
            PH_ERROR(CleanupTableCreateParameters, CleanupResult);
            Result = CleanupResult;
        }
    }

    return Result;
}


PERFECT_HASH_CONTEXT_TABLE_CREATE_ARGVW PerfectHashContextTableCreateArgvW;

_Use_decl_annotations_
HRESULT
PerfectHashContextTableCreateArgvW(
    PPERFECT_HASH_CONTEXT Context,
    ULONG NumberOfArguments,
    LPWSTR *ArgvW,
    LPWSTR CommandLineW
    )
/*++

Routine Description:

    Extracts arguments for the table create functionality from an argument
    vector array and then invokes the context table create functionality.

Arguments:

    Context - Supplies a pointer to the PERFECT_HASH_CONTEXT instance
        for which the arguments are to be extracted.

    NumberOfArguments - Supplies the number of elements in the ArgvW array.

    ArgvW - Supplies a pointer to an array of wide C string arguments.

Return Value:

    S_OK - Arguments extracted successfully.

    E_POINTER - One or more mandatory parameters were NULL pointers.

    PH_E_CONTEXT_TABLE_CREATE_INVALID_NUM_ARGS - Invalid number of arguments.

    PH_E_INVALID_ALGORITHM_ID - Invalid algorithm ID.

    PH_E_INVALID_HASH_FUNCTION_ID - Invalid hash function ID.

    PH_E_INVALID_MASK_FUNCTION_ID - Invalid mask function ID.

    PH_E_INVALID_MAXIMUM_CONCURRENCY - Invalid maximum concurrency.

    PH_E_INVALID_CONTEXT_TABLE_CREATE_FLAGS - Invalid table create flags.

    PH_E_INVALID_KEYS_LOAD_FLAGS - Invalid keys load flags.

    PH_E_INVALID_TABLE_LOAD_FLAGS - Invalid table load flags.

    PH_E_INVALID_TABLE_COMPILE_FLAGS - Invalid table compile flags.

--*/
{
    HRESULT Result;
    HRESULT CleanupResult;
    ULONG MaximumConcurrency = 0;
    UNICODE_STRING KeysPath = { 0 };
    UNICODE_STRING BaseOutputDirectory = { 0 };
    PERFECT_HASH_ALGORITHM_ID AlgorithmId = 0;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId = 0;
    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId = 0;
    PERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS ContextTableCreateFlags = { 0 };
    PERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags = { 0 };
    PERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags = { 0 };
    PPERFECT_HASH_CONTEXT_EXTRACT_TABLE_CREATE_ARGS_FROM_ARGVW
        ExtractTableCreateArgs;
    PERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters = { 0 };
    PPERFECT_HASH_TLS_CONTEXT TlsContext;
    PERFECT_HASH_TLS_CONTEXT LocalTlsContext = { 0 };

    Result = LoadDefaultTableCreateFlags(&TableCreateFlags);
    if (FAILED(Result)) {
        return Result;
    }

    TableCreateParameters.SizeOfStruct = sizeof(TableCreateParameters);
    TableCreateParameters.Allocator = Context->Allocator;

    ExtractTableCreateArgs = Context->Vtbl->ExtractTableCreateArgsFromArgvW;
    Result = ExtractTableCreateArgs(Context,
                                    NumberOfArguments,
                                    ArgvW,
                                    CommandLineW,
                                    &KeysPath,
                                    &BaseOutputDirectory,
                                    &AlgorithmId,
                                    &HashFunctionId,
                                    &MaskFunctionId,
                                    &MaximumConcurrency,
                                    &ContextTableCreateFlags,
                                    &KeysLoadFlags,
                                    &TableCreateFlags,
                                    &TableCompileFlags,
                                    &TableCreateParameters);

    if (FAILED(Result)) {
        return Result;
    }

#ifdef PH_WINDOWS
    Result = PerfectHashContextInitializeFunctionHookCallbackDll(
        Context,
        &TableCreateFlags,
        &TableCreateParameters
    );

    if (FAILED(Result)) {
        PH_ERROR(
            PerfectHashContextTableCreateArgvW_InitFunctionHookCallbackDll,
            Result
        );
        goto Cleanup;
    }
#endif

    if (MaximumConcurrency > 0) {
        Result = Context->Vtbl->SetMaximumConcurrency(Context,
                                                      MaximumConcurrency);
        if (FAILED(Result)) {
            Result = PH_E_SET_MAXIMUM_CONCURRENCY_FAILED;
            PH_ERROR(PerfectHashContextTableCreateArgvW, Result);
            goto Cleanup;
        }
    }

    PerfectHashContextApplyThreadpoolPriorities(Context,
                                                &TableCreateParameters);

    Result = PerfectHashContextInitializeRng(Context,
                                             &TableCreateFlags,
                                             &TableCreateParameters);
    if (FAILED(Result)) {
        PH_ERROR(PerfectHashContextTableCreateArgvW_InitRng, Result);
        goto Cleanup;
    }

    //
    // Set the active context via TLS.
    //

    TlsContext = PerfectHashTlsGetOrSetContext(&LocalTlsContext);
    TlsContext->Context = Context;

    Result = Context->Vtbl->TableCreate(Context,
                                        &KeysPath,
                                        &BaseOutputDirectory,
                                        AlgorithmId,
                                        HashFunctionId,
                                        MaskFunctionId,
                                        &ContextTableCreateFlags,
                                        &KeysLoadFlags,
                                        &TableCreateFlags,
                                        &TableCompileFlags,
                                        &TableCreateParameters);

    if (FAILED(Result)) {

        //
        // There's is nothing we can do here.  We don't PH_ERROR() the return
        // code as TableCreate() will have done that multiple times each time
        // the error bubbled back up the stack.
        //

        NOTHING;
    }

    PerfectHashTlsClearContextIfActive(&LocalTlsContext);

Cleanup:
#ifdef PH_WINDOWS
    //
    // The hook path borrows a string descriptor from the parameter array.
    //
    Context->CallbackDllPath = NULL;
#endif
    PerfectHashContextClearCommandLine(Context);
    CleanupResult = CleanupTableCreateParameters(&TableCreateParameters);
    if (FAILED(CleanupResult)) {
        PH_ERROR(BulkCreateArgvW_CleanupTableCreateParams, CleanupResult);
        Result = CleanupResult;
    }

    return Result;
}

#ifndef PH_WINDOWS
PERFECT_HASH_CONTEXT_TABLE_CREATE_ARGVA PerfectHashContextTableCreateArgvA;

_Use_decl_annotations_
HRESULT
PerfectHashContextTableCreateArgvA(
    PPERFECT_HASH_CONTEXT Context,
    ULONG NumberOfArguments,
    LPSTR *ArgvA
    )
/*++

Routine Description:

    This is a helper routine that converts the argument array into a wide
    version, and then calls PerfectHashContextTableCreateArgvW().

Arguments:

    Context - Supplies a pointer to the PERFECT_HASH_CONTEXT instance
        for which the arguments are to be extracted.

    NumberOfArguments - Supplies the number of elements in the ArgvA array.

    ArgvA - Supplies a pointer to an array of C string arguments.

Return Value:

    S_OK or an appropriate error code.

--*/
{
    PWSTR *ArgvW;
    PWSTR CommandLineW;
    HRESULT Result;

    CommandLineW = CommandLineArgvAToStringW(NumberOfArguments, ArgvA);
    if (!CommandLineW) {
        return E_OUTOFMEMORY;
    }

    ArgvW = CommandLineArgvAToArgvW(NumberOfArguments, ArgvA);
    if (!ArgvW) {
        FREE_PTR(&CommandLineW);
        return E_OUTOFMEMORY;
    }

    Result = PerfectHashContextTableCreateArgvW(Context,
                                                NumberOfArguments,
                                                ArgvW,
                                                CommandLineW);

    FREE_PTR(&ArgvW);
    FREE_PTR(&CommandLineW);

    return Result;
}
#endif // PH_WINDOWS
#endif // PH_ONLINE_ONLY


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
