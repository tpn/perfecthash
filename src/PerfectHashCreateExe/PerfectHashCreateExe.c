/*++

Copyright (c) 2018-2023 Trent Nelson <trent@trent.me>

Module Name:

    PerfectHashCreateExe.c

Abstract:

    This module implements the main entry point for the perfect hash library's
    table create functionality.  It loads the perfect hash library, obtains a
    class factory, creates a context, then calls the table create function with
    the current executable's command line parameters.

--*/

#include "stdafx.h"

//
// Main entry point.
//

#ifdef PH_WINDOWS

#define PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS 4
#define PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION 1u
#define PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED 0x1u

typedef struct _PH_CLI_POWER_THROTTLING_STATE {
    ULONG Version;
    ULONG ControlMask;
    ULONG StateMask;
} PH_CLI_POWER_THROTTLING_STATE, *PPH_CLI_POWER_THROTTLING_STATE;

typedef BOOL (WINAPI *PPH_CLI_GET_PROCESS_INFORMATION)(
    _In_ HANDLE Process,
    _In_ INT ProcessInformationClass,
    _Out_writes_bytes_(ProcessInformationSize) PVOID ProcessInformation,
    _In_ DWORD ProcessInformationSize
    );

typedef BOOL (WINAPI *PPH_CLI_SET_PROCESS_INFORMATION)(
    _In_ HANDLE Process,
    _In_ INT ProcessInformationClass,
    _In_reads_bytes_(ProcessInformationSize) PVOID ProcessInformation,
    _In_ DWORD ProcessInformationSize
    );

static
VOID
EnableCliExecutionSpeedHighQos(
    VOID
    )
{
    WCHAR EnvBuffer[16] = { 0 };
    DWORD EnvLength;
    HMODULE KernelModule;
    PPH_CLI_GET_PROCESS_INFORMATION GetProcessInformationFn = NULL;
    PPH_CLI_SET_PROCESS_INFORMATION SetProcessInformationFn = NULL;
    PH_CLI_POWER_THROTTLING_STATE ThrottlingState;

    EnvLength = GetEnvironmentVariableW(L"PERFECT_HASH_KEEP_OS_QOS",
                                        EnvBuffer,
                                        ARRAYSIZE(EnvBuffer));
    if (EnvLength > 0 &&
        !(EnvLength == 1 && EnvBuffer[0] == L'0')) {
        return;
    }

    KernelModule = GetModuleHandleW(L"kernel32.dll");
    if (KernelModule == NULL) {
        KernelModule = GetModuleHandleW(L"KernelBase.dll");
    }
    if (KernelModule == NULL) {
        return;
    }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
    GetProcessInformationFn = (PPH_CLI_GET_PROCESS_INFORMATION)(
        GetProcAddress(KernelModule, "GetProcessInformation")
    );
    SetProcessInformationFn = (PPH_CLI_SET_PROCESS_INFORMATION)(
        GetProcAddress(KernelModule, "SetProcessInformation")
    );
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    if (GetProcessInformationFn == NULL || SetProcessInformationFn == NULL) {
        return;
    }

    ThrottlingState.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    ThrottlingState.ControlMask = 0u;
    ThrottlingState.StateMask = 0u;

    if (GetProcessInformationFn(GetCurrentProcess(),
                                PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                                &ThrottlingState,
                                (DWORD)sizeof(ThrottlingState)) == FALSE) {
        return;
    }

    if ((ThrottlingState.ControlMask &
         PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED) != 0u &&
        (ThrottlingState.StateMask &
         PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED) != 0u) {
        return;
    }

    ThrottlingState.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    ThrottlingState.ControlMask |=
        PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    ThrottlingState.StateMask &=
        ~PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    (VOID)SetProcessInformationFn(GetCurrentProcess(),
                                  PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                                  &ThrottlingState,
                                  (DWORD)sizeof(ThrottlingState));
}

DECLSPEC_NORETURN
VOID
WINAPI
mainCRTStartup(
    VOID
    )
{
    HMODULE Module = NULL;
    HRESULT Result = S_OK;
    LPWSTR *ArgvW;
    LPWSTR CommandLineW;
    PICLASSFACTORY ClassFactory;
    PPERFECT_HASH_CONTEXT Context;
    PPERFECT_HASH_PRINT_ERROR PerfectHashPrintError = NULL;
    PPERFECT_HASH_PRINT_MESSAGE PerfectHashPrintMessage;
    PICLASSFACTORY_CREATE_INSTANCE CreateInstance;
    INT NumberOfArguments = 0;

    EnableCliExecutionSpeedHighQos();

    CommandLineW = GetCommandLineW();
    ArgvW = CommandLineToArgvW(CommandLineW, &NumberOfArguments);

    Result = PerfectHashBootstrap(&ClassFactory,
                                  &PerfectHashPrintError,
                                  &PerfectHashPrintMessage,
                                  &Module);

    if (FAILED(Result)) {

        //
        // We can only use PH_ERROR() if PerfectHashPrintError is available.
        //

        if (PerfectHashPrintError != NULL) {
            PH_ERROR(PerfectHashBootstrap, Result);
        }

        goto Error;
    }

    CreateInstance = ClassFactory->Vtbl->CreateInstance;

    Result = CreateInstance(ClassFactory,
                            NULL,
                            &IID_PERFECT_HASH_CONTEXT,
                            &Context);

    if (FAILED(Result)) {
        if (PerfectHashPrintError != NULL) {
            PH_ERROR(PerfectHashContextCreateInstance, Result);
        }
        goto Error;
    }

    Result = Context->Vtbl->TableCreateArgvW(Context,
                                             NumberOfArguments,
                                             ArgvW,
                                             CommandLineW);

    //
    // Print the usage string if the create routine failed due to invalid number
    // of arguments.  Otherwise, as long as we were able to resolve the error
    // routine, print an error message.
    //

    if (FAILED(Result)) {
        if (Result == PH_E_CONTEXT_TABLE_CREATE_INVALID_NUM_ARGS) {
            PH_USAGE();
        } else if (PerfectHashPrintError != NULL) {
            PH_ERROR(TableCreate, Result);
        }
    }

    Context->Vtbl->Release(Context);

    ClassFactory->Vtbl->Release(ClassFactory);

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    if (Module) {
        FreeLibrary(Module);
    }

    ExitProcess((ULONG)Result);
}

#else // PH_WINDOWS

int
main(
    int NumberOfArguments,
    char **ArgvA
    )
{
    HMODULE Module = NULL;
    HRESULT Result = S_OK;
    LPWSTR *ArgvW;
    LPWSTR CommandLineW;
    PICLASSFACTORY ClassFactory;
    PPERFECT_HASH_CONTEXT Context;
    PPERFECT_HASH_PRINT_ERROR PerfectHashPrintError = NULL;
    PPERFECT_HASH_PRINT_MESSAGE PerfectHashPrintMessage;
    PICLASSFACTORY_CREATE_INSTANCE CreateInstance;

    Result = PerfectHashBootstrap(&ClassFactory,
                                  &PerfectHashPrintError,
                                  &PerfectHashPrintMessage,
                                  &Module);

    if (FAILED(Result)) {

        //
        // We can only use PH_ERROR() if PerfectHashPrintError is available.
        //

        if (PerfectHashPrintError != NULL) {
            PH_ERROR(PerfectHashBootstrap, Result);
        }

        goto Error;
    }

    CreateInstance = ClassFactory->Vtbl->CreateInstance;

    Result = CreateInstance(ClassFactory,
                            NULL,
                            &IID_PERFECT_HASH_CONTEXT,
                            &Context);

    if (FAILED(Result)) {
        if (PerfectHashPrintError != NULL) {
            PH_ERROR(PerfectHashContextCreateInstance, Result);
        }
        goto Error;
    }

    Result = Context->Vtbl->TableCreateArgvA(Context,
                                             NumberOfArguments,
                                             ArgvA);

    //
    // Print the usage string if the create routine failed due to invalid number
    // of arguments.  Otherwise, as long as we were able to resolve the error
    // routine, print an error message.
    //

    if (FAILED(Result)) {
        if (Result == PH_E_CONTEXT_TABLE_CREATE_INVALID_NUM_ARGS) {
            PH_USAGE();
        } else if (PerfectHashPrintError != NULL) {
            PH_ERROR(TableCreate, Result);
        }
    }

    Context->Vtbl->Release(Context);

    ClassFactory->Vtbl->Release(ClassFactory);

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    ExitProcess((ULONG)Result);
}
#endif // PH_WINDOWS

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
