/*++

Copyright (c) 2023-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Debugger.c

Abstract:

    This module provides helper routines for attaching and detaching gdb and
    cuda-gdb instances to an instance of the perfect hash executable.  It is
    intended for Linux.

--*/

#include "stdafx.h"

#ifdef PH_WINDOWS
#error This file is not for Windows.
#endif

#ifndef PH_COMPAT
#error PH_COMPAT not defined.
#endif

const STRING GetTracerPidCommand = RTL_CONSTANT_STRING(
    "cat /proc/%d/status | "
        "grep -E \"^TracerPid:[[:space:]]*[1-9][0-9]*$\" | "
        "awk '{print $2}'"
);

const STRING GetNameCommand = RTL_CONSTANT_STRING(
    "cat /proc/%d/status | grep '^Name:' | awk '{ print $2 }'"
);

const STRING CopyToXClipCommand = RTL_CONSTANT_STRING(
    "printf \"%s\" | xclip -selection clipboard"
);

const STRING DebuggerAttachCommand = RTL_CONSTANT_STRING(
    "%s --pid=%d %s"
);

const STRING GdbExtraCommand = RTL_CONSTANT_STRING(
    ""
    //"--iex 'set pagination off' "
    //"--iex 'set non-stop on' "
    //"--iex 'set debug infrun 1'"
    //"--ex 'set scheduler-locking off' "
);

const STRING CudaGdbExtraCommand = RTL_CONSTANT_STRING(
    ""
    //"--iex 'set pagination off' "
    //"--iex 'set non-stop on' "
    //"--iex 'set debug infrun 1'"
    //"--ex 'set scheduler-locking off' "
);

HRESULT
InitializeDebuggerContext (
    _Out_ PDEBUGGER_CONTEXT Context,
    _In_ PDEBUGGER_CONTEXT_FLAGS Flags
    )
/*++

Routine Description:

    This routine initializes a DEBUGGER_CONTEXT structure from the supplied
    flags.

Arguments:

    Context - Supplies a pointer to a DEBUGGER_CONTEXT structure to
        initialize.

    Flags - Supplies a pointer to the flags used to initialize the structure.

Return Value:

    S_OK - Debugger context initialized successfully.

    E_POINTER - One or more of the supplied pointers was NULL.

    PH_E_INVALID_DEBUGGER_CONTEXT_FLAGS - The supplied flags were invalid.

--*/
{
    if (!ARGUMENT_PRESENT(Context) || !ARGUMENT_PRESENT(Flags)) {
        return E_POINTER;
    }

    if ((Flags->WaitForGdb && Flags->WaitForCudaGdb) ||
        (!Flags->WaitForCudaGdb && Flags->UseGdbForHostDebugging)) {
        return PH_E_INVALID_DEBUGGER_CONTEXT_FLAGS;
    }

    ZeroStructPointer(Context);
    Context->Flags.AsULong = Flags->AsULong;
    return S_OK;
}


HRESULT
CopyStringToClipboard (
    _In_ PSTR String
    )
/*++

Routine Description:

    This routine copies the supplied string to the clipboard using xclip.

Arguments:

    String - Supplies a pointer to a NULL-terminated string to copy to the
        clipboard.

Return Value:

    S_OK - The string was copied to the clipboard.

    Or, an appropriate error code.

--*/
{
    HRESULT Result;
    CHAR Command[MAX_PATH] = { 0, };

    sprintf(Command, CopyToXClipCommand.Buffer, String);

    if (system(Command) != 0) {
        Result = PH_E_SYSTEM_CALL_FAILED;
        PH_ERROR(CopyStringToClipboard_CopyToXClipCommandFailed, Result);
    } else {
        Result = S_OK;
    }

    return Result;
}


//
// A positive tracer PID requires a name. The tracer may exit before
// the second query, leaving an empty stream.
//

HRESULT
ReadTracerName(
    _In_opt_ FILE *Stream,
    _Out_ PDEBUGGER_TYPE DebuggerType
    )
{
    CHAR Buffer[MAX_PATH];

    *DebuggerType = DebuggerTypeNone;
    if (!Stream) {
        return PH_E_SYSTEM_CALL_FAILED;
    }
    if (!fgets(Buffer, sizeof(Buffer), Stream)) {
        return ferror(Stream) ? PH_E_SYSTEM_CALL_FAILED : S_FALSE;
    }

    //
    // Check cuda-gdb first because both names contain gdb.
    //

    if (strstr(Buffer, "cuda-gdb")) {
        *DebuggerType = DebuggerTypeCudaGdb;
    } else if (strstr(Buffer, "gdb")) {
        *DebuggerType = DebuggerTypeGdb;
    } else {
        *DebuggerType = DebuggerTypeUnknown;
        return PH_E_UNKNOWN_DEBUGGER;
    }

    return S_OK;
}


HRESULT
IsDebuggerAttached (
    _Out_ PDEBUGGER_TYPE DebuggerType
    )
/*++

Routine Description:

    This routine determines whether a debugger is attached to the current
    process.

Arguments:

    DebuggerType - Supplies a pointer to a variable that receives the debugger
        type, if a debugger is attached.  If no debugger is attached, this
        value will be set to DebuggerTypeNone.

Return Value:

    S_OK - A debugger is attached.

    S_FALSE - No debugger is attached.

    PH_E_SYSTEM_CALL_FAILED - A system call failed.

    PH_E_UNKNOWN_DEBUGGER - An unknown debugger was detected.

--*/
{
    HRESULT Result;
    FILE *Stdout;
    LONG TracingPid = 0;
    CHAR Command[MAX_PATH];
    CHAR Buffer[MAX_PATH];

    if (!ARGUMENT_PRESENT(DebuggerType)) {
        return E_POINTER;
    }

    *DebuggerType = DebuggerTypeNone;
    sprintf(Command, GetTracerPidCommand.Buffer, getpid());
    Stdout = popen(Command, "r");
    if (!Stdout) {
        return PH_E_SYSTEM_CALL_FAILED;
    }

    //
    // The PID query filters out zero, so EOF here means no debugger.
    //

    if (fgets(Buffer, sizeof(Buffer), Stdout)) {
        TracingPid = atoi(Buffer);
    } else if (ferror(Stdout)) {
        pclose(Stdout);
        return PH_E_SYSTEM_CALL_FAILED;
    }
    pclose(Stdout);
    if (!TracingPid) {
        return S_FALSE;
    }

    sprintf(Command, GetNameCommand.Buffer, TracingPid);
    Stdout = popen(Command, "r");
    Result = ReadTracerName(Stdout, DebuggerType);
    if (Stdout) {
        pclose(Stdout);
    }
    return Result;
}


HRESULT
WaitForDebuggerAttach (
    _Out_opt_ PDEBUGGER_TYPE DebuggerType
    )
/*++

Routine Description:

    This routine waits for a debugger to attach to the current process.

Arguments:

    DebuggerType - Supplies an optional pointer to a variable that receives
        the debugger type, if a debugger is attached.  If no debugger is
        attached, this value will be set to DebuggerTypeNone.

Return Value:

    S_OK - A debugger is attached to the current process.

    Or, an appropriate error code.

--*/
{
    HRESULT Result;
    BOOL First = TRUE;
    DEBUGGER_TYPE Type = DebuggerTypeNone;

    while (TRUE) {
        if (CtrlCPressed) {
            Result = PH_E_CTRL_C_PRESSED;
            break;
        }
        Result = IsDebuggerAttached(&Type);
        if (FAILED(Result) && Result != PH_E_UNKNOWN_DEBUGGER) {
            PH_ERROR(WaitForDebuggerAttach_IsDebuggerAttachedFailed, Result);
            break;
        }
        if (Type != DebuggerTypeNone) {
            Result = S_OK;
            break;
        } else if (First) {
            printf("Waiting for a debugger to attach.");
            fflush(stdout);
            First = FALSE;
        }
        sleep(1);
        printf(".");
        fflush(stdout);
    }

    if (!First) {
        printf("\n");
    }

    if (ARGUMENT_PRESENT(DebuggerType)) {
        *DebuggerType = Type;
    }

    return Result;
}


HRESULT
WaitForDebuggerDetach (
    _Out_opt_ PDEBUGGER_TYPE DebuggerType
    )
/*++

Routine Description:

    This routine waits for a debugger to detach from the current process.

Arguments:

    DebuggerType - Supplies an optional pointer to a variable that receives
        the debugger type, if a debugger was attached.  Otherwise, it will
        be set to DebuggerTypeNone.

Return Value:

    S_OK - No debugger is attached to the current process.

    Or, an appropriate error code.

--*/
{
    HRESULT Result;
    BOOL First = TRUE;
    DEBUGGER_TYPE Type = DebuggerTypeNone;
    DEBUGGER_TYPE FirstType = DebuggerTypeNone;

    while (TRUE) {
        if (CtrlCPressed) {
            Result = PH_E_CTRL_C_PRESSED;
            break;
        }
        Result = IsDebuggerAttached(&Type);
        if (FAILED(Result) && Result != PH_E_UNKNOWN_DEBUGGER) {
            PH_ERROR(WaitForDebuggerDetach_IsDebuggerAttachedFailed, Result);
            break;
        }
        if (Type == DebuggerTypeNone) {
            Result = S_OK;
            break;
        } else if (First) {
            printf("Waiting for debugger to detach.");
            fflush(stdout);
            First = FALSE;
            FirstType = Type;
        }
        sleep(1);
        printf(".");
        fflush(stdout);
    }

    if (!First) {
        printf("\n");
    }

    if (ARGUMENT_PRESENT(DebuggerType)) {
        *DebuggerType = FirstType;
    }

    return Result;
}


HRESULT
DoDebuggerAction (
    _Inout_ PDEBUGGER_CONTEXT Context,
    _In_ DEBUGGER_DISPOSITION Disposition
    )
/*++

Routine Description:

    This routine handles the various debugger actions that can be taken.

Arguments:

    Context - Supplies a pointer to an initialized DEBUGGER_CONTEXT structure.

    Disposition - Supplies the desired disposition of the debugger action.

Return Value:

    S_OK - The debugger action was successful.

    S_FALSE - The debugger action was not performed.

    PH_E_SYSTEM_CALL_FAILED - A system call failed.

    PH_E_UNKNOWN_DEBUGGER - An unknown debugger was detected.

    Or, an appropriate error code.

--*/
{
    INT Pid;
    HRESULT Result;
    CHAR Buffer[MAX_PATH] = { 0, };
    PSTR DebuggerName;
    PSTR DebuggerExtra;
    BOOLEAN SwitchBackToGdb;
    DEBUGGER_TYPE DebuggerType;
    DEBUGGER_TYPE CurrentDebuggerType;
    DEBUGGER_TYPE DesiredDebuggerType = DebuggerTypeNone;

    //
    // If the debugger context flags don't indicate that we should wait for a
    // debugger, return S_FALSE immediately.
    //

    if ((Context->Flags.WaitForGdb == FALSE) &&
        (Context->Flags.WaitForCudaGdb == FALSE)) {
        Result = S_FALSE;
        goto End;
    }

    //
    // Determine if a debugger is already attached.
    //

    Result = IsDebuggerAttached(&CurrentDebuggerType);
    if (FAILED(Result)) {
        PH_ERROR(DoDebuggerAction_IsDebuggerAttachedFailed, Result);
        goto End;
    }

    //
    // The only permissible return value here is S_OK or S_FALSE.
    //

    ASSERT(Result == S_OK || Result == S_FALSE);

    if (Result == S_FALSE) {

        //
        // No debugger was attached, this is probably the first time the
        // function was called.
        //

        ASSERT(CurrentDebuggerType == DebuggerTypeNone);

        if (Disposition != DebuggerMaybeWaitForAttachDisposition) {

            //
            // The disposition doesn't match the current debugger state.
            //

            return S_FALSE;

        } else {

            //
            // Determine which debugger to wait for, based on our flags.
            //

            if (Context->Flags.WaitForCudaGdb) {
                DesiredDebuggerType = DebuggerTypeCudaGdb;
            } else if (Context->Flags.WaitForGdb) {
                DesiredDebuggerType = DebuggerTypeGdb;
            } else {
                PH_RAISE(PH_E_UNREACHABLE_CODE);
            }
        }

    } else {

        //
        // A debugger is currently attached.  If we don't need to do any
        // switching, we can return now.
        //

        if (!WantsDebuggerSwitching(Context)) {
            Result = S_FALSE;
            goto End;
        }

        if (CurrentDebuggerType == DebuggerTypeGdb) {

            if (Disposition == DebuggerMaybeSwitchToCudaGdbDisposition) {
                DesiredDebuggerType = DebuggerTypeCudaGdb;
            }

        } else {

            if (Disposition == DebuggerMaybeSwitchBackToGdbDisposition) {
                DesiredDebuggerType = DebuggerTypeGdb;
            }

        }

        if (DesiredDebuggerType == DebuggerTypeNone) {

            //
            // The disposition doesn't match the current debugger state.
            //

            Result = S_FALSE;
            goto End;
        }

        printf("Detach existing debugger now (e.g. via `detach`).\n");
        Result = WaitForDebuggerDetach(NULL);
        if (FAILED(Result)) {
            goto End;
        }
        printf("Existing debugger detached, continuing.\n");
    }


    if (DesiredDebuggerType == DebuggerTypeGdb) {
        DebuggerName = "gdb";
        DebuggerExtra = CudaGdbExtraCommand.Buffer;
    } else if (DesiredDebuggerType == DebuggerTypeCudaGdb) {
        DebuggerName = "cuda-gdb";
        DebuggerExtra = CudaGdbExtraCommand.Buffer;
    } else {
        PH_RAISE(PH_E_UNREACHABLE_CODE);
    }

    //
    // Construct the desired debugger attach command and print it.
    //

    Pid = getpid();
    sprintf(Buffer,
            DebuggerAttachCommand.Buffer,
            DebuggerName,
            Pid,
            DebuggerExtra,
            Pid);

    printf("Attach %s debugger now: `%s`\n", DebuggerName, Buffer);

    if (SUCCEEDED(CopyStringToClipboard(Buffer))) {
        printf("N.B. Debugger attach command copied to clipboard.\n");
    }

    Result = WaitForDebuggerAttach(&DebuggerType);
    if (FAILED(Result)) {

        //
        // We can't do anything more here, and an error will have already been
        // printed.
        //

        NOTHING;

    } else {

        if (Context->State.FirstDebuggerAttach != FALSE) {
            printf("Debugger attached, continuing.\n");
        } else {

            //
            // This was the first attach.  If it's a cuda-gdb attach, and we've
            // been requested to facilitate host debugging via gdb, we'll need
            // to switch back now.
            //

            Context->State.FirstDebuggerAttach = TRUE;
            Context->FirstDebuggerType = DesiredDebuggerType;

            SwitchBackToGdb = (
                (Context->Flags.WaitForCudaGdb != FALSE) &&
                (Context->Flags.UseGdbForHostDebugging != FALSE) &&
                (DebuggerType == DebuggerTypeCudaGdb)
            );

            if (SwitchBackToGdb) {

                //
                // Recursive call to switch back to gdb.
                //

                Disposition = DebuggerMaybeSwitchBackToGdbDisposition;
                Result = DoDebuggerAction(Context, Disposition);
            }
        }
    }

End:

    return Result;
}

HRESULT
MaybeWaitForDebuggerAttach (
    _Inout_ PDEBUGGER_CONTEXT Context
    )
{
    return DoDebuggerAction(Context, DebuggerMaybeWaitForAttachDisposition);
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
