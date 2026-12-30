/*++

Copyright (c) 2018-2023 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    dllmain.c

Abstract:

    This is the DLL main entry point for the PerfectHash component.  It hooks
    into process and thread attach and detach messages in order to provide TLS
    glue (see PerfectHashTls.c for more information). The full library also
    registers a console control handler to intercept Ctrl-C.

--*/

#include "stdafx.h"
#include "PerfectHashEventsPrivate.h"

//
// The solver checks this flag in all builds. Online libraries leave
// signal and console control handling to their host application.
//

volatile ULONG CtrlCPressed = 0;

#if defined(PH_COMPAT) && !defined(PH_ONLINE_ONLY)
VOID
SignalHandlerSigInt (
    INT Signal
    )
{
    printf("Received Ctrl-C, interrupting...\n");
    CtrlCPressed = 1;
    return;
}

__attribute__((constructor))
VOID
InstallSigIntSignalHandler (
    VOID
    )
{
    signal(SIGINT, SignalHandlerSigInt);
}
#endif

#ifdef PH_WINDOWS
HMODULE PerfectHashModule;
MODULEINFO PerfectHashModuleInfo;

#ifndef PH_WINDOWS_STATIC_ONLINE
//
// We need to define an _fltused INT symbol (matching MSVC's compiler-generated
// extern int _fltused declaration under /GL + /LTCG) as we're working with
// floats and doubles without linking the CRT.  Without this, linking fails with
// an unresolved external symbol (or C4744 under LTCG if typed unsigned).
//

INT _fltused = 0x9875;

#ifndef PH_ONLINE_ONLY
BOOL
RunSingleFunctionCtrlCHandler(
    ULONG ControlType
    )
{
    //
    // N.B. We consider all the signals as if Ctrl-C was pressed as it
    //      simplifies the downstream detection logic (and the behavior is
    //      the same for all signals; shutdown cleanly and earliest possible
    //      opportunity).
    //

    BOOLEAN IsCtrlC = (
        ControlType == CTRL_C_EVENT         ||
        ControlType == CTRL_BREAK_EVENT     ||
        ControlType == CTRL_CLOSE_EVENT     ||
        ControlType == CTRL_LOGOFF_EVENT    ||
        ControlType == CTRL_SHUTDOWN_EVENT
    );

    if (IsCtrlC) {
        CtrlCPressed = 1;
        return TRUE;
    }
    return FALSE;
}
#endif

BOOL
APIENTRY
_DllMainCRTStartup(
    _In_    HMODULE     Module,
    _In_    DWORD       Reason,
    _In_    LPVOID      Reserved
    )
{

    switch (Reason) {
        case DLL_PROCESS_ATTACH:
            __security_init_cookie();
            PerfectHashModule = Module;

            if (!GetModuleInformation(GetCurrentProcess(),
                                      PerfectHashModule,
                                      &PerfectHashModuleInfo,
                                      sizeof(PerfectHashModuleInfo))) {
                return FALSE;
            }

            if (!PerfectHashTlsProcessAttach(Module, Reason, Reserved)) {
                return FALSE;
            }

#ifndef PH_ONLINE_ONLY
            if (!SetConsoleCtrlHandler(RunSingleFunctionCtrlCHandler, TRUE)) {
                return FALSE;
            }
#endif

            if (EventRegisterPerfectHash() != ERROR_SUCCESS) {
                return FALSE;
            }

            break;
        case DLL_THREAD_ATTACH:
            break;
        case DLL_THREAD_DETACH:
            break;
        case DLL_PROCESS_DETACH:
#if defined(PH_HAS_ARM64_NEON) && defined(PH_HAS_RAWDOG_JIT)
            if (Reserved == NULL) {
                GraphDrainNeonCaches();
            }
#endif
            if (!PerfectHashTlsProcessDetach(Module, Reason, Reserved)) {
                NOTHING;
            }

            if (EventUnregisterPerfectHash() != ERROR_SUCCESS) {
                NOTHING;
            }
            break;
    }

    return TRUE;
}
#endif // !PH_WINDOWS_STATIC_ONLINE
#endif // PH_WINDOWS

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
