/*++

Copyright (c) 2020-2023 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCu.c

Abstract:

    This is the module for PerfectHash-specifc CUDA functionality.

--*/

#include "stdafx.h"

#ifndef PH_WINDOWS
#include <dlfcn.h>
#endif

CHAR JitInfoLogBuffer[PERFECT_HASH_CU_JIT_LOG_BUFFER_SIZE_IN_BYTES];
CHAR JitErrorLogBuffer[PERFECT_HASH_CU_JIT_LOG_BUFFER_SIZE_IN_BYTES];

#define EXPAND_AS_CU_KERNEL_NAME(Name,            \
                                 BlocksPerGrid,   \
                                 ThreadsPerBlock, \
                                 RuntimeTarget)   \
    RTL_CONSTANT_STRING(#Name),

const STRING PerfectHashCuKernelNames[] = {
    RTL_CONSTANT_STRING(""), // Null
    PERFECT_HASH_CUDA_KERNELS_TABLE(EXPAND_AS_CU_KERNEL_NAME,
                                    EXPAND_AS_CU_KERNEL_NAME,
                                    EXPAND_AS_CU_KERNEL_NAME)
    RTL_CONSTANT_STRING(""), // Invalid
};

//
// Forward decls.
//

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CuRuntimeContextProcessTableCreateParameters(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPH_CU_RUNTIME_CONTEXT CuRuntimeContext,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    );

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CuRuntimeContextProcessOrdinals(
    _In_ PPH_CU_RUNTIME_CONTEXT CuRuntimeContext
    );

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CuRuntimeContextInitializeDevices(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPH_CU_RUNTIME_CONTEXT CuRuntimeContext
    );

PERFECT_HASH_PRINT_CU_ERROR PerfectHashPrintCuError;

#ifdef PH_WINDOWS
_Use_decl_annotations_
HRESULT
PerfectHashPrintCuError(
    PCU Cu,
    PCSZ FunctionName,
    PCSZ FileName,
    ULONG LineNumber,
    CU_RESULT Error
    )
{
    BOOL Success;
    ULONG Flags;
    ULONG Count;
    PCHAR Buffer;
    PCHAR BaseBuffer;
    PCHAR EndBuffer;
    PCHAR CuErrorName;
    PCHAR CuErrorString;
    CU_RESULT CuResult;
    ULONG LanguageId;
    ULONG BytesWritten;
    HRESULT Result = S_OK;
    ULONG_PTR BytesToWrite;
    LONG_PTR SizeOfBufferInBytes;
    LONG_PTR SizeOfBufferInChars;
    CHAR LocalBuffer[1024];
    ULONG_PTR Args[7];
    const STRING Prefix = RTL_CONSTANT_STRING(
        "%1:%2!lu!: %3 failed with error: %4!lu! (0x%4!lx!): %5: %6\n"
    );

    CuResult = Cu->GetErrorName(Error, &CuErrorName);
    if (CU_FAILED(CuResult)) {
        OutputDebugStringA("PhPrintCuError: CuGetErrorName() failed.\n");
        goto Error;
    }

    CuResult = Cu->GetErrorString(Error, &CuErrorString);
    if (CU_FAILED(CuResult)) {
        OutputDebugStringA("PhPrintCuError: CuGetErrorString() failed.\n");
        goto Error;
    }

    Args[0] = (ULONG_PTR)FileName,
    Args[1] = (ULONG_PTR)LineNumber;
    Args[2] = (ULONG_PTR)FunctionName;
    Args[3] = (ULONG_PTR)Error;
    Args[4] = (ULONG_PTR)CuErrorName;
    Args[5] = (ULONG_PTR)CuErrorString;
    Args[6] = 0;

    SizeOfBufferInBytes = sizeof(LocalBuffer);
    BaseBuffer = Buffer = (PCHAR)&LocalBuffer;
    EndBuffer = Buffer + SizeOfBufferInBytes;

    //
    // The following is unnecessary when dealing with bytes, but will allow
    // easy conversion into a WCHAR version at a later date.
    //

    SizeOfBufferInChars = (LONG_PTR)(
        SizeOfBufferInBytes *
        (LONG_PTR)sizeof(*Buffer)
    );

    Flags = FORMAT_MESSAGE_FROM_STRING | FORMAT_MESSAGE_ARGUMENT_ARRAY;

    LanguageId = MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT);

    Count = FormatMessageA(Flags,
                           Prefix.Buffer,
                           0,
                           LanguageId,
                           (PSTR)Buffer,
                           (ULONG)SizeOfBufferInChars,
                           (va_list *)Args);

    if (!Count) {
        OutputDebugStringA("PhPrintCuError: FormatMessageA().\n");
        goto Error;
    }

    Buffer += Count;
    SizeOfBufferInChars -= Count;

    //
    // We want at least two characters left in the buffer for the \n and
    // trailing NULL.
    //

    ASSERT(SizeOfBufferInChars >= 2);
    ASSERT((ULONG_PTR)Buffer <= (ULONG_PTR)(EndBuffer - 2));

    *Buffer += '\n';
    *Buffer += '\0';

    ASSERT((ULONG_PTR)Buffer <= (ULONG_PTR)EndBuffer);

    BytesToWrite = RtlPointerToOffset(BaseBuffer, Buffer);
    ASSERT(BytesToWrite <= sizeof(LocalBuffer));

    Success = WriteFile(GetStdHandle(STD_ERROR_HANDLE),
                        BaseBuffer,
                        (ULONG)BytesToWrite,
                        &BytesWritten,
                        NULL);

    if (!Success) {
        OutputDebugStringA("PhPrintCuError: WriteFile() failed.\n");
        goto Error;
    }

    //
    // We're done, finish up and return.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

#else // PH_WINDOWS

_Use_decl_annotations_
HRESULT
PerfectHashPrintCuError(
    PCU Cu,
    PCSZ FunctionName,
    PCSZ FileName,
    ULONG LineNumber,
    CU_RESULT Error
    )
{
    PCHAR CuErrorName;
    PCHAR CuErrorString;
    CU_RESULT CuResult;
    HRESULT Result = PH_E_SYSTEM_CALL_FAILED;

    const STRING Prefix = RTL_CONSTANT_STRING(
        "%s:%u: %s failed with error: 0x%x: %s: %s\n"
    );

    CuResult = Cu->GetErrorName(Error, &CuErrorName);
    if (CU_FAILED(CuResult)) {
        OutputDebugStringA("PhPrintCuError: CuGetErrorName() failed.\n");
        goto Error;
    }

    CuResult = Cu->GetErrorString(Error, &CuErrorString);
    if (CU_FAILED(CuResult)) {
        OutputDebugStringA("PhPrintCuError: CuGetErrorString() failed.\n");
        goto Error;
    }

    fprintf(stderr,
            Prefix.Buffer,
            FileName,
            LineNumber,
            FunctionName,
            Error,
            CuErrorName,
            CuErrorString);

    //
    // We're done, finish up and return.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

#endif // !PH_WINDOWS

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CreatePerfectHashCuDevices(
    _In_ PCU Cu,
    _In_ PALLOCATOR Allocator,
    _Inout_ PPH_CU_DEVICES Devices
    )
/*++

Routine Description:

    Allocates and initializes an array of CU devices.

Arguments:

    Cu - Supplies the CU instance.

    Allocator - Supplies the allocator.

    Devices - Supplies a pointer to the devices to update.  Caller is
        responsible for freeing Devices->Devices.

Return Value:

    S_OK - Success.

    E_OUTOFMEMORY - Out of memory.

--*/
{
    LONG Index;
    HRESULT Result;
    PPH_CU_DEVICE Device;
    CU_RESULT CuResult;
    PVOID Address = NULL;
    PSTRING Name;
    PCHAR Buffer;
    LONG Attribute;

    //
    // Get the number of devices.
    //

    CuResult = Cu->DeviceGetCount(&Devices->NumberOfDevices);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(CuDeviceGetCount, CuResult);
        Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        goto End;
    }

    if (Devices->NumberOfDevices <= 0) {
        Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        goto End;
    }

    Address = Allocator->Vtbl->Calloc(Allocator,
                                      Devices->NumberOfDevices,
                                      sizeof(Devices->Devices[0]));
    if (!Address) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    Devices->Devices = (PPH_CU_DEVICE)Address;
    for (Index = 0; Index < Devices->NumberOfDevices; Index++) {
        Device = &Devices->Devices[Index];

        //
        // Initialize the ordinal to the current index.
        //

        Device->Ordinal = Index;

        //
        // Obtain the device identifier.
        //

        CuResult = Cu->DeviceGet(&Device->Handle, Device->Ordinal);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(CreatePerfectHashCuDevices_DeviceGet, CuResult);
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            goto Error;
        }

        //
        // Load the device name.
        //

        Name = &Device->Name;
        Buffer = (PCHAR)&Device->NameBuffer;
        Name->Length = 0;
        Name->MaximumLength = sizeof(Device->NameBuffer);
        CuResult = Cu->DeviceGetName(Buffer,
                                     (LONG)Name->MaximumLength,
                                     Device->Handle);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(CuDeviceGetName, CuResult);
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            goto Error;
        }

        Name->Length = (USHORT)strlen(Buffer);
        Name->Buffer = Buffer;

        //
        // Only the legacy linker needs the full device attributes.
        // The CUDA plugin checks optional decompression support when
        // a consumer requests a plan.
        //

        CuResult = Cu->DeviceGetAttribute(
            &Attribute,
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            Device->Handle
        );
        CU_CHECK(CuResult, DeviceGetAttribute);
        Device->Attributes.MultiprocessorCount = (ULONG)Attribute;

        CuResult = Cu->DeviceGetAttribute(
            &Attribute,
            CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,
            Device->Handle
        );
        CU_CHECK(CuResult, DeviceGetAttribute);
        Device->Attributes.CooperativeLaunch = (ULONG)Attribute;
    }

    //
    // We're done, indicate success and finish up.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    Allocator->Vtbl->FreePointer(Allocator, &Devices->Devices);

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

//
// Disable `warning C6001: Using uninitialized memory '*CuPointer'.`; I can't
// figure out why it's being reported for this function.
//

#pragma warning(push)
#pragma warning(disable: 6001)

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CreateCuInstance(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _COM_Outptr_ PCU *CuPointer
    )
/*++

Routine Description:

    This routine creates an instance of the CU component.

Arguments:

    Context - Supplies a pointer to a PERFECT_HASH_CONTEXT structure.

    CuPointer - Supplies a pointer to a variable that receives a pointer to the
        newly-created CU instance.

Return Value:

    S_OK if successful, or an appropriate error code otherwise.

--*/
{
    PCU Cu;
    HRESULT Result;

    //
    // Clear the caller's pointer up-front.
    //

    *CuPointer = NULL;

    Result = Context->Vtbl->CreateInstance(Context,
                                           NULL,
                                           &IID_PERFECT_HASH_CU,
                                           PPV(&Cu));

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashCuCreateInstance, Result);
        return Result;
    }

    //
    // Each solver context owns a CU instance. Sharing one here would
    // overwrite the allocator and leak both references on every solve.
    //

    Cu->Rtl = Context->Rtl;
    Cu->Rtl->Vtbl->AddRef(Cu->Rtl);

    Cu->Allocator = Context->Allocator;
    Cu->Allocator->Vtbl->AddRef(Cu->Allocator);

    //
    // Copy the instance to the caller's pointer and return success.
    //

    *CuPointer = Cu;

    return S_OK;
}
#pragma warning(pop)

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CreateCuRuntimeContext(
    _In_ PCU Cu,
    _Out_ PPH_CU_RUNTIME_CONTEXT *CuRuntimeContextInstance
    )
{
    HRESULT Result;
    PPH_CU_RUNTIME_CONTEXT CuRuntimeContext;

    //
    // Clear the caller's pointer up-front.
    //

    *CuRuntimeContextInstance = NULL;

    //
    // Create the runtime context.
    //

    CuRuntimeContext = Cu->Allocator->Vtbl->Calloc(Cu->Allocator,
                                                   1,
                                                   sizeof(*CuRuntimeContext));
    if (!CuRuntimeContext) {
        return E_OUTOFMEMORY;
    }

    //
    // Copy the CU instance pointer and add a reference.
    //

    CuRuntimeContext->Cu = Cu;
    CuRuntimeContext->Flags.HasLink64Context = TRUE;
    Cu->Vtbl->AddRef(Cu);

    //
    // Resolve the matching release before retaining any primary context.
    //

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
    CuRuntimeContext->LaunchBatch = (PPH_CU_LAUNCH_BATCH)(
        GetProcAddress(Cu->PerfectHashCudaModule, "GraphCuBatchV1")
    );

    //
    // Older libraries are supported. The POSIX GetProcAddress wrapper
    // reports missing symbols as system errors. Probe optional exports
    // directly instead.
    //

#ifdef PH_WINDOWS
    CuRuntimeContext->GetLocality = (PPH_CU_LOCALITY_GET_INTERFACE)(
        GetProcAddress(Cu->PerfectHashCudaModule, "PhCuLocalityGetInterfaceV2")
    );
    CuRuntimeContext->PrepareLink64 = (PPH_CU_PREPARE_LINK64)(
        GetProcAddress(Cu->PerfectHashCudaModule, "GraphCuPrepareLink64V1")
    );
    CuRuntimeContext->ReleaseLink64 = (PPH_CU_RELEASE_LINK64)(
        GetProcAddress(Cu->PerfectHashCudaModule, "GraphCuReleaseLink64V1")
    );
    CuRuntimeContext->LaunchWideBatch = (PPH_CU_LAUNCH_BATCH)(
        GetProcAddress(Cu->PerfectHashCudaModule, "GraphCuBatchV2")
    );
    CuRuntimeContext->LaunchShardBatch = (PPH_CU_LAUNCH_BATCH)(
        GetProcAddress(Cu->PerfectHashCudaModule, "GraphCuBatchV3")
    );
    CuRuntimeContext->RankSubset = (PPH_CU_RANK_SUBSET)(
        GetProcAddress(Cu->PerfectHashCudaModule, "GraphCuRankSubsetV1")
    );
    CuRuntimeContext->SearchFixedSeed1Contraction =
        (PPH_CU_SEARCH_FIXED_SEED1_CONTRACTION)(
            GetProcAddress(Cu->PerfectHashCudaModule,
                           "GraphCuSearchFixedSeed1Contraction")
        );
#else
    CuRuntimeContext->GetLocality = (PPH_CU_LOCALITY_GET_INTERFACE)(
        dlsym(Cu->PerfectHashCudaModule, "PhCuLocalityGetInterfaceV2")
    );
    CuRuntimeContext->PrepareLink64 = (PPH_CU_PREPARE_LINK64)(
        dlsym(Cu->PerfectHashCudaModule, "GraphCuPrepareLink64V1")
    );
    CuRuntimeContext->ReleaseLink64 = (PPH_CU_RELEASE_LINK64)(
        dlsym(Cu->PerfectHashCudaModule, "GraphCuReleaseLink64V1")
    );
    CuRuntimeContext->LaunchWideBatch = (PPH_CU_LAUNCH_BATCH)(
        dlsym(Cu->PerfectHashCudaModule, "GraphCuBatchV2")
    );
    CuRuntimeContext->LaunchShardBatch = (PPH_CU_LAUNCH_BATCH)(
        dlsym(Cu->PerfectHashCudaModule, "GraphCuBatchV3")
    );
    CuRuntimeContext->RankSubset = (PPH_CU_RANK_SUBSET)(
        dlsym(Cu->PerfectHashCudaModule, "GraphCuRankSubsetV1")
    );
    CuRuntimeContext->SearchFixedSeed1Contraction =
        (PPH_CU_SEARCH_FIXED_SEED1_CONTRACTION)(
            dlsym(Cu->PerfectHashCudaModule,
                  "GraphCuSearchFixedSeed1Contraction")
        );
    if (!CuRuntimeContext->GetLocality || !CuRuntimeContext->PrepareLink64 ||
        !CuRuntimeContext->ReleaseLink64 ||
        !CuRuntimeContext->LaunchWideBatch ||
        !CuRuntimeContext->LaunchShardBatch ||
        !CuRuntimeContext->RankSubset ||
        !CuRuntimeContext->SearchFixedSeed1Contraction) {
        (VOID)dlerror();
    }
#endif

    CuRuntimeContext->MemoryInfo = (PPH_CU_MEMORY_INFO)(
        GetProcAddress(Cu->NvCudaModule, "cuMemGetInfo_v2")
    );
    CuRuntimeContext->PointerGetAttributes = (PPH_CU_POINTER_GET_ATTRIBUTES)(
        GetProcAddress(Cu->NvCudaModule, "cuPointerGetAttributes")
    );
    CuRuntimeContext->PrimaryRetain = (PPH_CU_PRIMARY_RETAIN)(
        GetProcAddress(Cu->NvCudaModule, "cuDevicePrimaryCtxRetain")
    );
    CuRuntimeContext->PrimaryRelease = (PPH_CU_PRIMARY_RELEASE)(
        GetProcAddress(Cu->NvCudaModule, "cuDevicePrimaryCtxRelease_v2")
    );
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    if (!CuRuntimeContext->PrimaryRetain || !CuRuntimeContext->PrimaryRelease) {
        DestroyCuRuntimeContext(&CuRuntimeContext);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    //
    // Create the array of PH_CU_DEVICE structs.
    //

    Result = CreatePerfectHashCuDevices(Cu,
                                        Cu->Allocator,
                                        &CuRuntimeContext->CuDevices);
    if (FAILED(Result)) {
        PH_ERROR(CreatePerfectHashCuDevices, Result);
        DestroyCuRuntimeContext(&CuRuntimeContext);
        return Result;
    }

    *CuRuntimeContextInstance = CuRuntimeContext;

    return S_OK;
}

//
// Use four attempts per pool activation and two at graph rundown.
// Recover transient failures while the owning thread and
// allocation identity are known. A persistently failing driver can
// prevent cleanup. Never spin indefinitely or reset a shared primary.
//

#define CHM02_CLEANUP_ATTEMPTS 4

//
// A driver error can surface on a later query. Keep the original
// caller on this thread through recovery. Resolve the top frame
// before another device can push above it. Graph destruction and
// pool teardown may visit devices in the same order, so postponing
// this check until teardown can unwind frames in the wrong order.
//

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_CONTEXT_GET_ID)(
    _In_opt_ PCU_CONTEXT Context,
    _Out_ PULONGLONG Id
    );

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_STREAM_GET_CONTEXT)(
    _In_opt_ CU_STREAM Stream,
    _Out_ PPCU_CONTEXT Context
    );

static
BOOLEAN
QueryChm02ContextAfterError(
    _In_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _Out_ PPCU_CONTEXT Current
    )
{
    PCU Cu = DeviceContext->Cu;
    ULONG Attempt;
    ULONGLONG TargetId;
    ULONGLONG CurrentId;
    PH_CU_CONTEXT_GET_ID *GetId;
    PH_CU_STREAM_GET_CONTEXT *GetStreamContext;

    for (Attempt = 0; Attempt < CHM02_CLEANUP_ATTEMPTS; Attempt++) {
        if (CU_SUCCEEDED(Cu->CtxGetCurrent(Current))) {
            return TRUE;
        }
    }

    //
    // A failed push may still have installed our frame. On newer
    // drivers cuCtxGetId(NULL) names the current context independently
    // of cuCtxGetCurrent. Never infer identity from a device ordinal.
    //

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
    GetId = (PH_CU_CONTEXT_GET_ID *)(
        GetProcAddress(Cu->NvCudaModule, "cuCtxGetId")
    );
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    if (GetId &&
        CU_SUCCEEDED(GetId(DeviceContext->Context, &TargetId)) &&
        CU_SUCCEEDED(GetId(NULL, &CurrentId)) &&
        CurrentId == TargetId) {
        *Current = DeviceContext->Context;
        return TRUE;
    }

    //
    // A different or empty stack needs the actual caller handle before
    // another push is safe. Ignore all outputs from failed queries.
    //

    if (CU_SUCCEEDED(Cu->CtxGetCurrent(Current))) {
        return TRUE;
    }

    //
    // Drivers predating context IDs can still identify the current
    // frame via the null stream. The solver's explicit stream would
    // identify its creator instead. An error cannot prove an empty
    // stack. Use the original two-argument entry point here.
    //

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
    GetStreamContext = (PH_CU_STREAM_GET_CONTEXT *)(
        GetProcAddress(Cu->NvCudaModule, "cuStreamGetCtx")
    );
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    return (GetStreamContext &&
            CU_SUCCEEDED(GetStreamContext(NULL, Current)) && *Current);
}

//
// Never add a second frame for a context that is already current.
// Otherwise a failed pop cannot distinguish our frame from the caller's.
// Each call keeps its own previous context, including nested batch work.
//

_Use_decl_annotations_
HRESULT
PopChm02Context(
    PPH_CU_DEVICE_CONTEXT DeviceContext,
    PPH_CU_CALLER_FRAME Caller
    )
{
    PCU Cu = DeviceContext->Cu;
    PCU_CONTEXT Previous = Caller->Previous;
    ULONG Attempt;
    CU_RESULT CuResult;
    PCU_CONTEXT Current;
    PCU_CONTEXT Popped;
    HRESULT Result = S_OK;

    if (Previous == DeviceContext->Context) {
        return S_OK;
    }

    for (Attempt = 1; ; Attempt++) {
        Popped = NULL;
        CuResult = Cu->CtxPopCurrent(&Popped);
        if (CU_SUCCEEDED(CuResult)) {
            break;
        }

        CU_ERROR(CtxPopCurrent, CuResult);
        Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;

        //
        // A failed call provides no reliable output. Only retry if our
        // distinct frame is demonstrably still on top of this thread.
        //

        if (!QueryChm02ContextAfterError(DeviceContext, &Current)) {
            Caller->Pending = DeviceContext;
            return Result;
        }
        if (Current != DeviceContext->Context) {
            return Result;
        }
        if (Attempt == CHM02_CLEANUP_ATTEMPTS) {

            //
            // cuCtxSetCurrent(NULL) unbinds the top frame. Do this
            // on the owning thread while we know it is ours. A pool
            // destructor on a different thread cannot unwind it.
            //

            CuResult = Cu->CtxSetCurrent(NULL);
            if (CU_FAILED(CuResult)) {
                CU_ERROR(CtxSetCurrent, CuResult);
                if (!QueryChm02ContextAfterError(DeviceContext, &Current) ||
                    Current == DeviceContext->Context) {
                    Caller->Pending = DeviceContext;
                }
            }
            return Result;
        }
    }

    if (Popped == DeviceContext->Context) {
        return Result;
    }
    if (Popped) {
        CuResult = Cu->CtxPushCurrent(Popped);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(CtxPushCurrent, CuResult);
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    }

    return FAILED(Result) ? Result : PH_E_INVARIANT_CHECK_FAILED;
}

_Use_decl_annotations_
CU_RESULT
PushChm02Context(
    PPH_CU_DEVICE_CONTEXT DeviceContext,
    PPH_CU_CALLER_FRAME Caller
    )
{
    PCU Cu = DeviceContext->Cu;
    CU_RESULT CuResult;
    PCU_CONTEXT Current;
    PPCU_CONTEXT Previous = &Caller->Previous;

    if (!RestoreChm02CallerContext(Caller)) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    CuResult = Cu->CtxGetCurrent(Previous);
    if (CU_FAILED(CuResult) || *Previous == DeviceContext->Context) {
        return CuResult;
    }

    CuResult = Cu->CtxPushCurrent(DeviceContext->Context);
    if (CU_FAILED(CuResult)) {
        if (QueryChm02ContextAfterError(DeviceContext, &Current)) {
            if (Current == DeviceContext->Context) {
                PopChm02Context(DeviceContext, Caller);
            }
        } else {
            Caller->Pending = DeviceContext;
        }
    }

    return CuResult;
}

//
// Coordinator calls are synchronous. A failed push or pop ends the
// solve and releases its pool on this thread. Keep the original caller
// through that boundary in case all immediate observations failed.
// Workers and nested batch calls use independent snapshots.
//

_Use_decl_annotations_
CU_RESULT
PushChm02CallerContext(
    PPH_CU_DEVICE_CONTEXT DeviceContext
    )
{
    return PushChm02Context(DeviceContext, DeviceContext->Caller);
}

_Use_decl_annotations_
HRESULT
PopChm02CallerContext(
    PPH_CU_DEVICE_CONTEXT DeviceContext
    )
{
    return PopChm02Context(DeviceContext, DeviceContext->Caller);
}

//
// No new activation is allowed until the original caller is accounted
// for. Even a failed pop may have restored it. If identity is still
// unavailable leave the snapshot for the next synchronous teardown
// step. Pool destruction reports terminal failure before balancing
// the primary retains. Reusing this record after returning to the
// caller could detach a new frame for the same context.
//

_Use_decl_annotations_
BOOLEAN
RestoreChm02CallerContext(
    PPH_CU_CALLER_FRAME Caller
    )
{
    PCU_CONTEXT Current;
    PPH_CU_DEVICE_CONTEXT Device = Caller->Pending;

    if (!Device) {
        return TRUE;
    }
    if (!QueryChm02ContextAfterError(Device, &Current)) {
        return FALSE;
    }
    if (Current == Device->Context) {
        Caller->Pending = NULL;
        PopChm02Context(Device, Caller);
        return (Caller->Pending == NULL);
    } else if (Current != Caller->Previous) {
        return FALSE;
    }
    Caller->Pending = NULL;
    return TRUE;
}

//
// A caller may keep the primary alive after we release our reference.
// Keep the same caller snapshot across all teardown attempts. Retrying
// on another pass after visiting a different device could mistake a
// solver frame for the caller's. Keep the first failure visible.
//

_Use_decl_annotations_
BOOLEAN
PushChm02RundownContext(
    PPH_CU_DEVICE_CONTEXT DeviceContext,
    ULONG Attempts
    )
{
    PCU Cu = DeviceContext->Cu;
    ULONG Attempt;
    CU_RESULT CuResult;
    PCU_CONTEXT Current;
    BOOLEAN Unresolved = FALSE;
    PPH_CU_CALLER_FRAME Caller = DeviceContext->Caller;
    PPCU_CONTEXT Previous = &Caller->Previous;

    if (!RestoreChm02CallerContext(Caller)) {
        DeviceContext->RundownFailed = TRUE;
        return FALSE;
    }

    for (Attempt = 1; ; Attempt++) {
        CuResult = Cu->CtxGetCurrent(Previous);
        if (CU_SUCCEEDED(CuResult)) {
            break;
        }
        CU_ERROR(CtxGetCurrent, CuResult);
        DeviceContext->RundownFailed = TRUE;
        if (Attempt >= Attempts) {
            return FALSE;
        }
    }
    if (*Previous == DeviceContext->Context) {
        return TRUE;
    }

    //
    // A push that installed our frame despite an error can be used for
    // cleanup. If the observation also failed, spend the next attempt
    // establishing identity before issuing another push. Never borrow
    // the newly installed frame without its matching pop.
    //

    for (Attempt = 0; Attempt < Attempts; Attempt++) {
        if (!Unresolved) {
            CuResult = Cu->CtxPushCurrent(DeviceContext->Context);
            if (CU_SUCCEEDED(CuResult)) {
                return TRUE;
            }
            CU_ERROR(PushChm02RundownContext, CuResult);
            DeviceContext->RundownFailed = TRUE;
        }
        Unresolved = !QueryChm02ContextAfterError(DeviceContext, &Current);
        if (Unresolved) {
            continue;
        }
        if (Current == DeviceContext->Context) {
            return TRUE;
        }
        if (Current != *Previous) {
            return FALSE;
        }
    }
    if (Unresolved) {
        Caller->Pending = DeviceContext;
    }
    return FALSE;
}

//
// CUmemPoolProps_v1. The fields following win32SecurityAttributes
// occupy 64 bytes across the supported driver versions. Leave them
// zero for unrestricted size, ordinary use and no special capabilities.
//

typedef struct _PH_CU_POOL_PROPERTIES {
    ULONG AllocationType;
    ULONG HandleTypes;
    ULONG LocationType;
    LONG Ordinal;
    PVOID SecurityAttributes;
    BYTE Reserved[64];
} PH_CU_POOL_PROPERTIES, *PPH_CU_POOL_PROPERTIES;
C_ASSERT(sizeof(PVOID) != 8 || sizeof(PH_CU_POOL_PROPERTIES) == 88);

#define PH_CU_MEMORY_POOLS_SUPPORTED ((CU_DEVICE_ATTRIBUTE)115)
#define PH_CU_MEM_ALLOCATION_TYPE_PINNED 1
#define PH_CU_MEM_LOCATION_TYPE_DEVICE 1

typedef
CU_RESULT
(STDAPICALLTYPE PH_CU_CREATE_POOL)(
    _Out_ PVOID *Pool,
    _In_ PPH_CU_POOL_PROPERTIES Properties
    );

//
// Freeing a legacy allocation can block on unrelated streams in the
// caller's primary. Use a pool private to the worker so reuse cannot
// introduce dependencies on allocations from the application's pool.
// Use MemAlloc only if an entry point or device capability is
// absent. Propagate setup errors on supported systems. As with
// module loading, work on other streams must be able to complete
// without waiting for this synchronous solve to return.
//

_Use_decl_annotations_
CU_RESULT
InitializeChm02MemoryPool(
    PPH_CU_DEVICE_CONTEXT DeviceContext
    )
{
    LONG Supported;
    PVOID Pool;
    CU_RESULT CuResult;
    PCU Cu = DeviceContext->Cu;
    PH_CU_CREATE_POOL *Create;
    PH_CU_POOL_PROPERTIES Properties = { 0 };

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
    Create = (PH_CU_CREATE_POOL *)(
        GetProcAddress(Cu->NvCudaModule, "cuMemPoolCreate")
    );
    DeviceContext->DestroyPool = (PPH_CU_DESTROY_POOL)(
        GetProcAddress(Cu->NvCudaModule, "cuMemPoolDestroy")
    );
    DeviceContext->AllocateAsync = (PPH_CU_ALLOCATE_ASYNC)(
        GetProcAddress(Cu->NvCudaModule, "cuMemAllocFromPoolAsync")
    );
    DeviceContext->FreeAsync = (PPH_CU_FREE_ASYNC)(
        GetProcAddress(Cu->NvCudaModule, "cuMemFreeAsync")
    );
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    if (!Create || !DeviceContext->DestroyPool ||
        !DeviceContext->AllocateAsync || !DeviceContext->FreeAsync) {
        return CUDA_SUCCESS;
    }

    CuResult = Cu->DeviceGetAttribute(&Supported,
                                      PH_CU_MEMORY_POOLS_SUPPORTED,
                                      DeviceContext->Handle);
    if (CU_FAILED(CuResult) || !Supported) {
        return CuResult;
    }

    Properties.AllocationType = PH_CU_MEM_ALLOCATION_TYPE_PINNED;
    Properties.LocationType = PH_CU_MEM_LOCATION_TYPE_DEVICE;
    Properties.Ordinal = DeviceContext->Ordinal;
    CuResult = Create(&Pool, &Properties);
    if (CU_SUCCEEDED(CuResult)) {
        DeviceContext->MemoryPool = Pool;
    }
    return CuResult;
}

//
// The driver assigns a process-unique buffer ID to each allocation.
// The plural attribute query gives a null value for a freed pointer.
// Without an identity we cannot safely retry an ambiguous free.
//

static
BOOLEAN
QueryChm02BufferId(
    _In_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _In_ CU_DEVICE_POINTER Address,
    _Out_ PULONGLONG Id
    )
{
    ULONGLONG Value = 0;
    PVOID Data = &Value;
    ULONG Attribute = PH_CU_POINTER_ATTRIBUTE_BUFFER_ID;
    PPH_CU_POINTER_GET_ATTRIBUTES Query = DeviceContext->PointerGetAttributes;

    if (!Query || CU_FAILED(Query(1, &Attribute, &Data, Address))) {
        *Id = 0;
        return FALSE;
    }
    *Id = Value;
    return TRUE;
}

//
// Retry a transient query failure at the two ownership boundaries.
// A successful query with no live allocation needs no second call.
//

static
BOOLEAN
ReadChm02BufferId(
    _In_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _In_ CU_DEVICE_POINTER Address,
    _Out_ PULONGLONG Id
    )
{
    return (QueryChm02BufferId(DeviceContext, Address, Id) ||
            (DeviceContext->PointerGetAttributes &&
             QueryChm02BufferId(DeviceContext, Address, Id)));
}

//
// Only the worker that owns this stream can change it. A mapping can
// fail even when the device has enough memory overall. Finish submitted
// work before moving the worker and its borrower to the ordinary stream.
// Existing mappings remain valid there until their normal release.
//

_Use_decl_annotations_
CU_RESULT
DisableChm02Partition(
    PPH_CU_DEVICE_CONTEXT DeviceContext
    )
{
    CU_RESULT CuResult;

    if (!DeviceContext->Domain.NumberOfPartitions) {
        return CUDA_SUCCESS;
    }

    CuResult = DeviceContext->Cu->StreamSynchronize(DeviceContext->Stream);
    if (CU_FAILED(CuResult)) {
        return CuResult;
    }
    ReleaseChm02Retry(&DeviceContext->Retry);
    DeviceContext->Stream = DeviceContext->DefaultStream;
    if (DeviceContext->WorkerStream) {
        *DeviceContext->WorkerStream = DeviceContext->Stream;
    }
    DeviceContext->DefaultStream = NULL;
    DeviceContext->Locality->PartitionDestroy(&DeviceContext->Domain);
    return CUDA_SUCCESS;
}

//
// Capture identity at allocation, before asynchronous work can cause
// subsequent queries to fail. A live record owns its address until
// release. An ambiguous free reserves that slot for ID checks only.
//

_Use_decl_annotations_
CU_RESULT
AllocateChm02Buffer(
    PPH_CU_DEVICE_CONTEXT DeviceContext,
    PCU_DEVICE_POINTER Address,
    SIZE_T Bytes
    )
{
    ULONG Index;
    CU_RESULT CuResult;
    PPH_CU_BUFFER Buffer;

    for (Index = 0; Index < ARRAYSIZE(DeviceContext->Buffers); Index++) {
        Buffer = &DeviceContext->Buffers[Index];
        if (Buffer->Address) {
            continue;
        }

        if (DeviceContext->Domain.NumberOfPartitions) {
            PPH_CU_LARGE_ALLOCATION Mapping = &DeviceContext->Mappings[Index];

            if (DeviceContext->Locality->PartitionAllocate(
                    &DeviceContext->Domain, 0, Bytes, Mapping) == S_OK) {
                *Address = Buffer->Address = (CU_DEVICE_POINTER)Mapping->Address;
                Buffer->Deferred = FALSE;
                return CUDA_SUCCESS;
            }
            CuResult = DisableChm02Partition(DeviceContext);
            if (CU_FAILED(CuResult)) {
                return CuResult;
            }
        }
        if (DeviceContext->MemoryPool) {
            CuResult = DeviceContext->AllocateAsync(Address,
                                                     Bytes,
                                                     DeviceContext->MemoryPool,
                                                     DeviceContext->Stream);
        } else {
            CuResult = DeviceContext->Cu->MemAlloc(Address, Bytes);
        }
        if (CU_SUCCEEDED(CuResult)) {
            Buffer->Address = *Address;
            Buffer->Deferred = FALSE;
            ReadChm02BufferId(DeviceContext, *Address, &Buffer->Id);
        }
        return CuResult;
    }

    PH_ERROR(AllocateChm02Buffer_Overflow, PH_E_INVARIANT_CHECK_FAILED);
    DeviceContext->RundownFailed = TRUE;
    return CUDA_ERROR_INVALID_VALUE;
}

static
CU_RESULT
ReleaseChm02Buffer(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _Inout_ PPH_CU_BUFFER Buffer
    )
{
    PCU Cu = DeviceContext->Cu;
    ULONG Attempt;
    ULONGLONG Current;
    CU_RESULT CuResult;
    CU_DEVICE_POINTER Address = Buffer->Address;
    PPH_CU_LARGE_ALLOCATION Mapping;

    Mapping = &DeviceContext->Mappings[Buffer - DeviceContext->Buffers];
    if (Mapping->Address) {
        if (FAILED(DeviceContext->Locality->LargeFree(Mapping))) {
            //
            // Leave both slots occupied. Rundown retries with the owning
            // context current, even after a failed graph cleanup.
            //

            DeviceContext->RundownFailed = TRUE;
            return CUDA_ERROR_UNKNOWN;
        }
        Buffer->Address = 0;
        return CUDA_SUCCESS;
    }

    //
    // Fill in a missing ID only before the first free. A later ID
    // might belong to a replacement at the same address.
    //

    if (!Buffer->Id) {
        ReadChm02BufferId(DeviceContext, Address, &Buffer->Id);
    }

    CuResult = Cu->MemFree(Address);
    if (CU_SUCCEEDED(CuResult) || !Buffer->Id) {
        Buffer->Address = 0;
        return CuResult;
    }

    //
    // A caller may have already reused the address. Only retry if
    // this exact allocation survived. Always return the first error.
    //

    for (Attempt = 1; ; Attempt++) {
        CU_RESULT Retry;

        if (!QueryChm02BufferId(DeviceContext, Address, &Current)) {
            break;
        }
        if (Current != Buffer->Id) {
            Buffer->Address = 0;
            return CuResult;
        }
        if (Attempt == CHM02_CLEANUP_ATTEMPTS) {
            break;
        }

        Retry = Cu->MemFree(Address);
        if (CU_SUCCEEDED(Retry)) {
            Buffer->Address = 0;
            return CuResult;
        }
        CU_ERROR(FreeChm02Buffer_MemFree, Retry);
    }

    //
    // A failed query is inconclusive. Keep the original ID for the
    // final drain, which must prove ownership again before freeing.
    //

    DeviceContext->RundownFailed = TRUE;
    Buffer->Deferred = TRUE;
    return CuResult;
}

static
CU_RESULT
ReleaseChm02Address(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _In_ CU_DEVICE_POINTER Address
    )
{
    ULONG Index;
    PPH_CU_BUFFER Buffer;

    for (Index = 0; Index < ARRAYSIZE(DeviceContext->Buffers); Index++) {
        Buffer = &DeviceContext->Buffers[Index];
        if (!Buffer->Deferred && Buffer->Address == Address && Address) {
            return ReleaseChm02Buffer(DeviceContext, Buffer);
        }
    }

    PH_ERROR(FreeChm02Buffer_NotOwned, PH_E_INVARIANT_CHECK_FAILED);
    DeviceContext->RundownFailed = TRUE;
    return CUDA_ERROR_INVALID_VALUE;
}

//
// cuMemFree does not synchronize a pool allocation. Verify completion
// even after a partial load or declined launch. Keep ownership for pool
// teardown on an inconclusive wait.
//

_Use_decl_annotations_
CU_RESULT
FreeChm02Buffer(
    PPH_CU_DEVICE_CONTEXT DeviceContext,
    CU_DEVICE_POINTER Address
    )
{
    CU_RESULT CuResult;
    PCU Cu = DeviceContext->Cu;

    if (DeviceContext->MemoryPool) {
        CuResult = Cu->StreamQuery(DeviceContext->Stream);
        if (CuResult == CUDA_ERROR_NOT_READY) {
            CuResult = Cu->StreamSynchronize(DeviceContext->Stream);
        }
        if (CU_FAILED(CuResult)) {
            DeviceContext->RundownFailed = TRUE;
            return CuResult;
        }
    }
    return ReleaseChm02Address(DeviceContext, Address);
}

//
// Graph rundown has already confirmed stream completion for pooled
// allocations. Release the entire group without repeating the query.
//

_Use_decl_annotations_
VOID
FreeChm02Buffers(
    PPH_CU_DEVICE_CONTEXT DeviceContext,
    ULONG Count,
    PCU_DEVICE_POINTER Buffers
    )
{
    ULONG Index;
    CU_RESULT CuResult;
    PCU Cu = DeviceContext->Cu;

    for (Index = 0; Index < Count; Index++) {
        if (Buffers[Index]) {
            CuResult = ReleaseChm02Address(DeviceContext, Buffers[Index]);
            Buffers[Index] = 0;
            if (CU_FAILED(CuResult)) {
                CU_ERROR(FreeChm02Buffers_MemFree, CuResult);
                DeviceContext->RundownFailed = TRUE;
            }
        }
    }
}

//
// A free may take effect despite reporting an error. Leave ambiguous
// entries for the next pass. Each pass must independently confirm the
// original allocation before a retry. Retire missing or reused addresses.
//

static
VOID
DrainChm02DeferredFrees(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext
    )
{
    PCU Cu = DeviceContext->Cu;
    ULONG Index;
    ULONGLONG Id;
    CU_RESULT CuResult;
    PPH_CU_BUFFER Buffer;

    for (Index = 0; Index < ARRAYSIZE(DeviceContext->Buffers); Index++) {
        Buffer = &DeviceContext->Buffers[Index];
        if (!Buffer->Address || !Buffer->Deferred ||
            !ReadChm02BufferId(DeviceContext, Buffer->Address, &Id)) {
            continue;
        }
        if (Id == Buffer->Id) {
            CuResult = Cu->MemFree(Buffer->Address);
            if (CU_FAILED(CuResult)) {
                CU_ERROR(DrainChm02DeferredFrees_MemFree, CuResult);
                continue;
            }
        }
        Buffer->Address = 0;
    }
}

static
BOOLEAN
HasChm02PendingTransfers(
    _In_ PPH_CU_DEVICE_CONTEXT Device
    )
{
    return ((Device->StagedKeys && !Device->KeysInPlace) ||
            Device->PendingKeys || Device->PendingAttributes ||
            Device->PendingGraphInfo || Device->PendingOutput ||
            Device->PendingBatch ||
            Device->PendingHost[0].Allocator ||
            Device->PendingHost[1].Allocator);
}

static
CU_RESULT
ReleaseChm02PendingTransfers(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext
    )
{
    ULONG Index;
    ULONG Array;
    PALLOCATOR Allocator;
    PPH_CU_HOST_ARRAYS Host;
    CU_RESULT Result = CUDA_SUCCESS;

    RELEASE(DeviceContext->PendingKeys);
    if (DeviceContext->StagedKeys && !DeviceContext->KeysInPlace) {
        if (DeviceContext->KeysRegistered) {
            Result = DeviceContext->Cu->MemHostUnregister(
                DeviceContext->StagedKeys
            );
        }
        if (CU_FAILED(Result)) {
            //
            // Keep the registration and its backing pages together.
            // HasChm02PendingTransfers will request another cleanup pass.
            //

            DeviceContext->RundownFailed = TRUE;
        } else {
            DeviceContext->Locality->FreeHost(DeviceContext->StagedKeys,
                                               DeviceContext->StagedBytes);
            DeviceContext->StagedKeys = NULL;
            DeviceContext->StagedBytes = 0;
            DeviceContext->KeysRegistered = FALSE;
        }
    }
    if (DeviceContext->PendingAttributes) {
        free(DeviceContext->PendingAttributes);
        DeviceContext->PendingAttributes = NULL;
    }
    if (DeviceContext->PendingGraphInfo) {
        free(DeviceContext->PendingGraphInfo);
        DeviceContext->PendingGraphInfo = NULL;
    }
    DeviceContext->PendingBatch = FALSE;
    if (DeviceContext->PendingOutput) {
        if (!VirtualFree(DeviceContext->PendingOutput,
                         VFS(DeviceContext->PendingOutputSize),
                         MEM_RELEASE)) {
            SYS_ERROR(VirtualFree);
            PH_RAISE(E_UNEXPECTED);
        }
        DeviceContext->PendingOutput = NULL;
        DeviceContext->PendingOutputSize = 0;
    }
    for (Index = 0; Index < ARRAYSIZE(DeviceContext->PendingHost); Index++) {
        Host = &DeviceContext->PendingHost[Index];
        Allocator = Host->Allocator;
        if (Allocator) {
            for (Array = 0; Array < ARRAYSIZE(Host->Addresses); Array++) {
                Allocator->Vtbl->AlignedFreePointer(Allocator,
                                                     &Host->Addresses[Array]);
            }
            RELEASE(Host->Allocator);
        }
    }
    return Result;
}

//
// If neither stream wait nor query works, fence just this stream
// before destroying it. A fresh event can report completion even
// when recording failed, so require an acknowledged record first.
//

static
BOOLEAN
FenceChm02PendingOutput(
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext
    )
{
    PCU Cu = DeviceContext->Cu;
    PCU_EVENT Event = NULL;
    CU_RESULT CuResult;
    BOOLEAN Complete = FALSE;
    PPH_CU_RECORD_EVENT Record;

    CuResult = Cu->EventCreate(&Event, CU_EVENT_DISABLE_TIMING);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(FenceChm02PendingOutput_EventCreate, CuResult);
        return FALSE;
    }
    if (!Event) {
        return FALSE;
    }

    //
    // The legacy Cu.h declaration has one level of indirection too
    // many for the stream. cuEventRecord takes the handle by value.
    //

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
    Record = (PPH_CU_RECORD_EVENT)Cu->EventRecord;
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    CuResult = Record(Event, DeviceContext->Stream);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(FenceChm02PendingOutput_EventRecord, CuResult);
    } else {
        CuResult = Cu->EventSynchronize(Event);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(FenceChm02PendingOutput_EventSynchronize, CuResult);
            CuResult = Cu->EventQuery(Event);
        }
        if (CU_SUCCEEDED(CuResult)) {
            (void)ReleaseChm02PendingTransfers(DeviceContext);
            Complete = TRUE;
        }
    }

    CuResult = Cu->EventDestroy(Event);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(FenceChm02PendingOutput_EventDestroy, CuResult);
    }
    return Complete;
}

//
// Upload completion and both rundown paths hold the owning context. A
// failed synchronization alone is not proof that the DMA stopped.
// Preserve the error even if a separate query confirms completion.
//

_Use_decl_annotations_
CU_RESULT
DrainChm02RundownStream(
    PPH_CU_DEVICE_CONTEXT DeviceContext,
    PBOOLEAN Drained
    )
{
    PCU Cu = DeviceContext->Cu;
    CU_STREAM Stream = DeviceContext->Stream;
    CU_RESULT Result = Cu->StreamSynchronize(Stream);
    BOOLEAN Complete = (CU_SUCCEEDED(Result) ||
                        CU_SUCCEEDED(Cu->StreamQuery(Stream)));

    if (Drained) {
        *Drained = Complete;
    }
    if (Complete && HasChm02PendingTransfers(DeviceContext)) {
        CU_RESULT Cleanup = ReleaseChm02PendingTransfers(DeviceContext);

        if (CU_SUCCEEDED(Result)) {
            Result = Cleanup;
        }
    }
    return Result;
}

static
HRESULT
FreeCuDeviceContextBuffers(
    _In_ PCU Cu,
    _Inout_ PPH_CU_DEVICE_CONTEXT DeviceContext
    )
{
    ULONG Index;
    CU_RESULT CuResult;
    HRESULT Result = S_OK;
    BOOLEAN Drained = FALSE;
    PPH_CU_BUFFER Buffer;

    //
    // The caller has made this worker's primary current. Solver graphs
    // only borrow these allocations. Drain pending copies before freeing
    // buffers, including when setup only partially succeeded.
    //

    if (DeviceContext->Stream) {
        CuResult = DrainChm02RundownStream(DeviceContext, &Drained);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(FreeCuDeviceContextBuffers_StreamSynchronize, CuResult);
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }

        if ((DeviceContext->MemoryPool || DeviceContext->KeysInPlace ||
             DeviceContext->Domain.NumberOfPartitions) && !Drained) {
            ULONG Attempt;

            //
            // An event can fail before or after draining the stream.
            // Retain every address for two independent wait and fence
            // attempts. Once drained we can use synchronous frees
            // with identity-checked recovery.
            //

            for (Attempt = 0; Attempt < 2 && !Drained; Attempt++) {
                CuResult = DrainChm02RundownStream(DeviceContext, &Drained);
                if (CU_FAILED(CuResult)) {
                    CU_ERROR(FreeCuDeviceContextBuffers_Drain, CuResult);
                }
                if (!Drained) {
                    Drained = FenceChm02PendingOutput(DeviceContext);
                }
            }
        }
    }

    if (Drained && DeviceContext->KeysInPlace) {
        DeviceContext->Locality->FreeHost(DeviceContext->StagedKeys,
                                           DeviceContext->StagedBytes);
        DeviceContext->StagedKeys = NULL;
        DeviceContext->StagedBytes = 0;
        DeviceContext->KeysInPlace = FALSE;
    }

    //
    // A failed graph push leaves all its addresses for this last drain.
    //

    ReleaseChm02Retry(&DeviceContext->Retry);

    //
    // Release all allocations still owned by this worker.
    //

    for (Index = 0; Index < ARRAYSIZE(DeviceContext->Buffers); Index++) {
        Buffer = &DeviceContext->Buffers[Index];
        if (Buffer->Address && !Buffer->Deferred) {
            if (!Drained && DeviceContext->Mappings[Index].Address) {
                //
                // A VMM range cannot be released by cuMemFreeAsync.
                //

                Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
                continue;
            }
            if (!DeviceContext->MemoryPool || Drained) {
                CuResult = ReleaseChm02Buffer(DeviceContext, Buffer);
            } else if (!DeviceContext->Stream) {
                //
                // Never enqueue an asynchronous free on an unrelated stream.
                //

                Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
                continue;
            } else {
                //
                // Without proof of completion only a free enqueued on
                // the owning stream is safe. Even a reported failure
                // could have queued it. CUDA forbids later attribute
                // queries on this address, even after another wait.
                // A refusal before dispatch can strand this buffer.
                //

                CuResult = DeviceContext->FreeAsync(Buffer->Address,
                                                     DeviceContext->Stream);
                Buffer->Address = 0;
                if (CU_FAILED(CuResult)) {
                    //
                    // The failed submission may be the last error
                    // on this stream. Try to recover the remaining
                    // allocations without risking a second enqueue.
                    //

                    DrainChm02RundownStream(DeviceContext, &Drained);
                    if (!Drained) {
                        Drained = FenceChm02PendingOutput(DeviceContext);
                    }
                }
            }
            if (CU_FAILED(CuResult)) {
                CU_ERROR(FreeCuDeviceContextBuffers_MemFree, CuResult);
                Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
                if (Drained && DeviceContext->Mappings[Index].Address) {
                    //
                    // Retry a partial VMM release once before teardown.
                    // Preserve the first failure even on recovery.
                    //

                    (void)ReleaseChm02Buffer(DeviceContext, Buffer);
                }
            }
        }
    }

    DrainChm02DeferredFrees(DeviceContext);

    if (DeviceContext->Module) {
        CuResult = Cu->ModuleUnload(DeviceContext->Module);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(FreeCuDeviceContextBuffers_ModuleUnload, CuResult);
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    }

    if (DeviceContext->Stream) {
        //
        // A preceding free may have drained the stream. If even the
        // last wait and query fail, use an independent event. Leave
        // host storage intact if CUDA cannot confirm completion at all.
        //

        if (HasChm02PendingTransfers(DeviceContext)) {
            CuResult = DrainChm02RundownStream(DeviceContext, NULL);
            if (CU_FAILED(CuResult)) {
                CU_ERROR(FreeCuDeviceContextBuffers_Drain, CuResult);
            }
            if (HasChm02PendingTransfers(DeviceContext)) {
                FenceChm02PendingOutput(DeviceContext);
            }
        }
        //
        // A failed destroy can still retire the stream. Even querying
        // the ID of an invalid handle has undefined behavior. Do not
        // risk destroying a caller's stream that reused the handle.
        //

        if (DeviceContext->Domain.NumberOfPartitions) {
            DeviceContext->Locality->PartitionDestroy(&DeviceContext->Domain);
            DeviceContext->Stream = DeviceContext->DefaultStream;
        }
        CuResult = Cu->StreamDestroy(DeviceContext->Stream);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(FreeCuDeviceContextBuffers_StreamDestroy, CuResult);
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    }

    //
    // Recheck inconclusive IDs and failed frees once after stream and
    // module teardown, while the same primary context is still current.
    //

    DrainChm02DeferredFrees(DeviceContext);
    return Result;
}

HRESULT
DestroyCuRuntimeContext(
    _Inout_ PPH_CU_RUNTIME_CONTEXT *CuRuntimeContextPointer
    )
{
    PCU Cu;
    HRESULT Result = S_OK;
    HRESULT Cleanup;
    BOOLEAN KeepBatch = FALSE;
    BOOLEAN Progress;
    BOOLEAN Skipped;
    BOOLEAN Retried = FALSE;
    LONG Index;
    LONG WorkerIndex;
    CU_RESULT CuResult;
    PALLOCATOR Allocator;
    PPH_CU_DEVICE_CONTEXT Worker;
    PPH_CU_DEVICE_CONTEXT DeviceContext;
    PPH_CU_DEVICE_CONTEXTS DeviceContexts;
    PPH_CU_RUNTIME_CONTEXT CuRuntimeContext;

    if (!ARGUMENT_PRESENT(CuRuntimeContextPointer)) {
        return S_OK;
    }

    CuRuntimeContext = *CuRuntimeContextPointer;
    if (CuRuntimeContext == NULL) {
        return S_OK;
    }

    Cu = CuRuntimeContext->Cu;
    Allocator = Cu->Allocator;

    //
    // Graph rundown has finished. Free the device buffers first, then
    // balance each primary retain even if a driver operation failed.
    // Initialization may have stopped after creating only some contexts.
    //

    DeviceContexts = CuRuntimeContext->CuDeviceContexts;
    if (DeviceContexts) {

RetryWorkers:
        Progress = FALSE;
        Skipped = FALSE;
        for (Index = 0;
             Index < DeviceContexts->NumberOfDeviceContexts;
             Index++) {
            DeviceContext = &DeviceContexts->DeviceContexts[Index];
            if (!DeviceContext->Context || DeviceContext->BuffersProcessed) {
                continue;
            }

            if (!PushChm02RundownContext(DeviceContext,
                                          CHM02_CLEANUP_ATTEMPTS)) {
                Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
                Skipped = TRUE;
                continue;
            }

            //
            // Repeated ordinals have separate streams and allocations
            // but share a primary. Drain every matching worker while
            // its context is current, including earlier workers whose
            // activation failed. Never repeat a partial teardown.
            //

            for (WorkerIndex = 0;
                 WorkerIndex < DeviceContexts->NumberOfDeviceContexts;
                 WorkerIndex++) {
                Worker = &DeviceContexts->DeviceContexts[WorkerIndex];
                if (Worker->Context != DeviceContext->Context) {
                    continue;
                }

                Worker->BuffersProcessed = TRUE;
                Cleanup = FreeCuDeviceContextBuffers(Cu, Worker);
                if (Cleanup != S_OK || Worker->RundownFailed) {
                    Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
                }
            }

            Progress = TRUE;
            if (FAILED(PopChm02CallerContext(DeviceContext))) {
                Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            }
        }

        if (!RestoreChm02CallerContext(&CuRuntimeContext->Caller)) {
            //
            // A failed mutation may already have restored the caller.
            // A leaked retain cannot repair the stack. Do not pop a
            // frame without proof that it is ours.
            //

            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            PH_ERROR(DestroyCuRuntimeContext_UnresolvedCaller, Result);
        } else if (Skipped && (Progress || !Retried)) {
            //
            // Retry every skipped activation, including pushes that
            // failed before taking effect. Each successful activation
            // permanently retires at least one worker, even on a
            // partial drain. Allow only one retry without progress.
            //

            Retried = !Progress;
            goto RetryWorkers;
        }

        for (Index = 0;
             Index < DeviceContexts->NumberOfDeviceContexts;
             Index++) {
            DeviceContext = &DeviceContexts->DeviceContexts[Index];
            if (!DeviceContext->Context) {
                continue;
            }
            if (DeviceContext->PendingBatch) {
                KeepBatch = TRUE;
            }
            if (DeviceContext->MemoryPool) {
                CuResult = DeviceContext->DestroyPool(
                    DeviceContext->MemoryPool
                );
                if (CU_FAILED(CuResult)) {
                    CU_ERROR(DestroyCuRuntimeContext_MemoryPool, CuResult);
                    Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
                }
            }
            CuResult = CuRuntimeContext->PrimaryRelease(DeviceContext->Handle);
            DeviceContext->Context = NULL;
            if (CU_FAILED(CuResult)) {
                CU_ERROR(DestroyCuRuntimeContext_PrimaryRelease, CuResult);
                Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            }
        }
    }

    //
    // Free the array of PH_CU_DEVICE structs.
    //

    Allocator->Vtbl->FreePointer(Allocator,
                                 PPV(&CuRuntimeContext->CuDevices.Devices));

    //
    // The candidate result arrays are embedded in the device records.
    // If even the final fence failed, keep their backing heap alive.
    //

    if (KeepBatch) {
        Allocator->Vtbl->AddRef(Allocator);
    } else {
        Allocator->Vtbl->FreePointer(Allocator,
                                     PPV(&CuRuntimeContext->CuDeviceContexts));
    }

    RELEASE(CuRuntimeContext->PtxPath);
    RELEASE(CuRuntimeContext->RuntimeLibPath);

    //
    // Release the runtime record while its component still owns the allocator.
    //

    Allocator->Vtbl->FreePointer(Allocator, (PVOID *)CuRuntimeContextPointer);
    RELEASE(Cu);
    return Result;
}

static
BOOLEAN
CuPathsMatch(
    _In_ PRTL Rtl,
    _In_opt_ PUNICODE_STRING Requested,
    _In_opt_ PUNICODE_STRING Active
    )
{
    if (!Requested || !Active) {
        return (Requested == Active);
    }

    return (IsValidUnicodeString(Requested) &&
            Rtl->RtlEqualUnicodeString(Requested, Active, FALSE));
}

//
// Validate a new request without changing the active worker counts or
// dereferencing any caller-owned arrays from the previous solve. S_FALSE
// asks the caller to rebuild the pool with the validated configuration.
//

_Use_decl_annotations_
HRESULT
CheckChm02WorkerLayout(
    PPERFECT_HASH_CONTEXT Context,
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS Parameters
    )
{
    ULONG Index;
    LONG Ordinal = 0;
    HRESULT Result;
    PH_CU_RUNTIME_CONTEXT Requested = { 0 };
    PPH_CU_RUNTIME_CONTEXT Active = Context->CuRuntimeContext;
    PPH_CU_SOLVE_CONTEXTS Workers = Context->CuSolveContexts;

    Requested.Cu = Active->Cu;
    Requested.CuDevices = Active->CuDevices;
    Result = CuRuntimeContextProcessTableCreateParameters(Context,
                                                         &Requested,
                                                         Parameters);
    if (FAILED(Result)) {
        return Result;
    }
    Result = CuRuntimeContextProcessOrdinals(&Requested);
    if (FAILED(Result)) {
        return Result;
    }

    if (Requested.NumberOfContexts != Workers->NumberOfSolveContexts ||
        Context->MaximumConcurrency - Requested.NumberOfContexts !=
            Context->NumberOfCpuThreads ||
        Requested.LaunchOverrides != Active->LaunchOverrides ||
        Requested.CuRngId != Active->CuRngId ||
        Requested.CuRngSeed != Active->CuRngSeed ||
        Requested.CuRngSubsequence != Active->CuRngSubsequence ||
        Requested.CuRngOffset != Active->CuRngOffset ||
        !CuPathsMatch(Context->Rtl, Requested.CuPtxPath, Active->CuPtxPath) ||
        !CuPathsMatch(Context->Rtl,
                      Requested.CuCudaDevRuntimeLibPath,
                      Active->CuCudaDevRuntimeLibPath)) {
        return S_FALSE;
    }

    for (Index = 0; Index < Requested.NumberOfContexts; Index++) {
        if (Requested.Ordinals && Index < Requested.Ordinals->NumberOfValues) {
            Ordinal = (LONG)Requested.Ordinals->Values[Index];
        }
        if (Ordinal != Workers->SolveContexts[Index].DeviceContext->Ordinal) {
            return S_FALSE;
        }
    }

    return S_OK;
}

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
InitializeCuRuntimeContext(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters,
    _Inout_ PPH_CU_RUNTIME_CONTEXT CuRuntimeContext
    )
/**

Routine Description:

    Initializes a CU_RUNTIME_CONTEXT structure from the supplied
    PERFECT_HASH_TABLE_CREATE_PARAMETERS structure.

Arguments:

    Context - Supplies a pointer to a PERFECT_HASH_CONTEXT structure.

    TableCreateParameters - Supplies a pointer to a
        PERFECT_HASH_TABLE_CREATE_PARAMETERS structure.

    CuRuntimeContext - Supplies a pointer to a CU_RUNTIME_CONTEXT structure
        that will be initialized.

Return Value:

    HRESULT - S_OK on success, appropriate HRESULT otherwise.

--*/

{
    PRTL Rtl;
    HRESULT Result;

    ASSERT(CuRuntimeContext->Flags.Initialized == FALSE);

    Rtl = Context->Rtl;

    //
    // Process the table create parameters.
    //

    Result = CuRuntimeContextProcessTableCreateParameters(
        Context,
        CuRuntimeContext,
        TableCreateParameters
    );
    if (FAILED(Result)) {
        PH_ERROR(CuRuntimeContextProcessTableCreateParameters, Result);
        goto Error;
    }

    //
    // Process the ordinals supplied via --CuDevices, if applicable.
    //

    Result = CuRuntimeContextProcessOrdinals(CuRuntimeContext);
    if (FAILED(Result)) {
        PH_ERROR(CuRuntimeContextProcessOrdinals, Result);
        goto Error;
    }

    Context->CuConcurrency = CuRuntimeContext->NumberOfContexts;

    //
    // Calculate the number of CPU solving threads; this may be zero.
    //

    Context->NumberOfCpuThreads = (
        Context->MaximumConcurrency -
        Context->CuConcurrency
    );

    //
    // Initialize the number of graphs to use for CPU/GPU solving.  Initially,
    // this will match the desired respective concurrency level.
    //

    Context->NumberOfGpuGraphs = Context->CuConcurrency;
    Context->NumberOfCpuGraphs = Context->NumberOfCpuThreads;

    if (CHM02_NEEDS_SPARE_GRAPHS(Context)) {

        //
        // Each CUDA worker needs its own spare on the same solve stream.
        //

        Context->NumberOfGpuGraphs *= 2;

        //
        // Only increment the number of CPU graphs if the number of CPU threads
        // is greater than zero.  (We only need one extra spare graph for all
        // CPU solver threads; this is a side-effect of the original Chm01 CPu
        // solver implementation.)
        //

        if (Context->NumberOfCpuThreads > 0) {
            Context->NumberOfCpuGraphs += 1;
        }
    }

    //
    // Initialize the device contexts.
    //

    Result = CuRuntimeContextInitializeDevices(Context,
                                               CuRuntimeContext);
    if (FAILED(Result)) {
        PH_ERROR(CuRuntimeContextInitializeDeviceContexts, Result);
        goto Error;
    }

    //
    // These input arrays belong to the caller of this create, not the pool.
    //

    CuRuntimeContext->Ordinals = NULL;
    CuRuntimeContext->BlocksPerGrid = NULL;
    CuRuntimeContext->ThreadsPerBlock = NULL;
    CuRuntimeContext->KernelRuntimeTarget = NULL;

    //
    // We're done, indicate success and finish up.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CuRuntimeContextProcessTableCreateParameters(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPH_CU_RUNTIME_CONTEXT CuRuntimeContext,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    )
/*++

Routine Description:

    Processes the Cu-related table create parameters supplied via the command
    line and updates the CuRuntimeContext structure accordingly.

Arguments:

    CuRuntimeContext - Supplies a pointer to a CU_RUNTIME_CONTEXT structure.

    TableCreateParameters - Supplies a pointer to a
        PERFECT_HASH_TABLE_CREATE_PARAMETERS structure.

Return Value:

    HRESULT - S_OK on success, appropriate HRESULT otherwise.

--*/
{
    PRTL Rtl;
    ULONG Index;
    ULONG Count;
    HRESULT Result;
    BOOLEAN SawCuRngSeed;
    BOOLEAN SawCuConcurrency;
    BOOLEAN IsRngImplemented;
    BOOLEAN WantsRandomHostSeeds;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Param;

    Rtl = Context->Rtl;

    //
    // Disable "enum not handled in switch statement" warning.
    //

#pragma warning(push)
#pragma warning(disable: 4061)

    //
    // Loop through the table create parameters and process CU-related ones.
    //

    SawCuRngSeed = FALSE;
    SawCuConcurrency = FALSE;
    WantsRandomHostSeeds = FALSE;

    Count = TableCreateParameters->NumberOfElements;
    Param = TableCreateParameters->Params;

    for (Index = 0; Index < Count; Index++, Param++) {

        switch (Param->Id) {

            case TableCreateParameterCuRngId:
                CuRuntimeContext->CuRngId = Param->AsCuRngId;
                break;

            case TableCreateParameterCuRngSeedId:
                CuRuntimeContext->CuRngSeed = Param->AsULongLong;
                SawCuRngSeed = TRUE;
                break;

            case TableCreateParameterCuRngSubsequenceId:
                CuRuntimeContext->CuRngSubsequence = Param->AsULongLong;
                break;

            case TableCreateParameterCuRngOffsetId:
                CuRuntimeContext->CuRngOffset = Param->AsULongLong;
                break;

            case TableCreateParameterCuConcurrencyId:
                CuRuntimeContext->NumberOfContexts = Param->AsULong;
                SawCuConcurrency = TRUE;
                break;

            case TableCreateParameterCuDevicesId:
                CuRuntimeContext->Ordinals = &Param->AsValueArray;
                break;

            case TableCreateParameterCuDevicesBlocksPerGridId:
                CuRuntimeContext->BlocksPerGrid = &Param->AsValueArray;
                break;

            case TableCreateParameterCuDevicesThreadsPerBlockId:
                CuRuntimeContext->ThreadsPerBlock = &Param->AsValueArray;
                break;

            case TableCreateParameterCuDevicesKernelRuntimeTargetInMillisecondsId:
                CuRuntimeContext->KernelRuntimeTarget = &Param->AsValueArray;
                break;

            case TableCreateParameterCuPtxPathId:
                CuRuntimeContext->CuPtxPath = &Param->AsUnicodeString;
                break;

            case TableCreateParameterCuCudaDevRuntimeLibPathId:
                CuRuntimeContext->CuCudaDevRuntimeLibPath =
                    &Param->AsUnicodeString;
                break;

            case TableCreateParameterCuNumberOfRandomHostSeedsId:
                CuRuntimeContext->NumberOfRandomHostSeeds = Param->AsULong;
                WantsRandomHostSeeds = TRUE;
                break;

            default:
                break;
        }
    }

#pragma warning(pop)

    //
    // Validate --CuRng.  We only implement a subset of algorithms.
    //

    if (!IsValidPerfectHashCuRngId(CuRuntimeContext->CuRngId)) {
        CuRuntimeContext->CuRngId = PERFECT_HASH_CU_RNG_DEFAULT;
    }

    Result = PerfectHashLookupNameForId(Rtl,
                                        PerfectHashCuRngEnumId,
                                        CuRuntimeContext->CuRngId,
                                        &CuRuntimeContext->CuRngName);
    if (FAILED(Result)) {
        PH_ERROR(InitializeCuRuntimeContext_LookupNameForId, Result);
        goto Error;
    }

    IsRngImplemented = FALSE;

#define EXPAND_AS_CU_RNG_ID_CASE(Name, Upper, Implemented) \
    case PerfectHashCuRng##Name##Id:                       \
        IsRngImplemented = Implemented;                    \
        break;

    switch (CuRuntimeContext->CuRngId) {

        case PerfectHashNullCuRngId:
        case PerfectHashInvalidCuRngId:
            PH_RAISE(PH_E_UNREACHABLE_CODE);
            break;

        PERFECT_HASH_CU_RNG_TABLE_ENTRY(EXPAND_AS_CU_RNG_ID_CASE);

        default:
            PH_RAISE(PH_E_UNREACHABLE_CODE);
            break;
    }

    if (!IsRngImplemented) {
        Result = PH_E_UNIMPLEMENTED_CU_RNG_ID;
        goto Error;
    }

    //
    // If no seed has been supplied, use the default.
    //

    if (!SawCuRngSeed) {
        CuRuntimeContext->CuRngSeed = RNG_DEFAULT_SEED;
    }

    //
    // Validate --CuConcurrency.  It's mandatory, it must be greater than zero,
    // and less than or equal to the maximum concurrency.  (When CuConcurrency
    // is less than max concurrency, the difference between the two will be the
    // number of CPU solving threads launched.  E.g. if --CuConcurrency=16 and
    // max concurrency is 18; there will be two CPU solving threads launched in
    // addition to the 16 GPU solver threads.)
    //

    if (!SawCuConcurrency) {
        Result = PH_E_CU_CONCURRENCY_MANDATORY_FOR_SELECTED_ALGORITHM;
        goto Error;
    }

    if (CuRuntimeContext->NumberOfContexts == 0) {
        Result = PH_E_INVALID_CU_CONCURRENCY;
        goto Error;
    }

    if (CuRuntimeContext->NumberOfContexts > Context->MaximumConcurrency) {
        Result = PH_E_CU_CONCURRENCY_EXCEEDS_MAX_CONCURRENCY;
        goto Error;
    }

    //
    // We're done, indicate success and finish up.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CuRuntimeContextProcessOrdinals(
    _In_ PPH_CU_RUNTIME_CONTEXT CuRuntimeContext
    )
/*++

Routine Description:

    Process the device ordinals optionally supplied via --CuDevices.

    Each ordinal selects the device for a GPU solver, in command-line order.
    If fewer ordinals are supplied than solvers, the remaining solvers use the
    last ordinal.  Without --CuDevices, all solvers use device zero.

    Additionally, if more than one ordinal is supplied, the dependent params
    like --CuDevicesBlocksPerGrid and --CuDevicesThreadsPerBlock must have
    the same number of values supplied.  E.g.:

         Valid:      --CuDevices=0,1 --CuDevicesBlocksPerGrid=32,16
         Invalid:    --CuDevices=0,1 --CuDevicesBlocksPerGrid=32

    In this situation, the order of the device ordinal in the value list will
    be correlated with the identically-offset value in the dependent list.
    In the example above, the CUDA contexts for devices 0 and 1 will use 32
    and 16 respectively as their blocks-per-grid value.


Arguments:

    CuRuntimeContext - Supplies a pointer to a CU_RUNTIME_CONTEXT structure.

Return Value:

    HRESULT - S_OK on success, appropriate HRESULT otherwise.

--*/
{
    PCU Cu;
    ULONG Index;
    CU_DEVICE Device;
    CU_RESULT CuResult;
    PVALUE_ARRAY Ordinals;
    PVALUE_ARRAY BlocksPerGrid;
    PVALUE_ARRAY ThreadsPerBlock;
    PVALUE_ARRAY KernelRuntimeTarget;

    //
    // Initialize local aliases.
    //

    Ordinals = CuRuntimeContext->Ordinals;
    BlocksPerGrid = CuRuntimeContext->BlocksPerGrid;
    ThreadsPerBlock = CuRuntimeContext->ThreadsPerBlock;
    KernelRuntimeTarget = CuRuntimeContext->KernelRuntimeTarget;

    if (Ordinals == NULL) {
        if (BlocksPerGrid != NULL) {
            return PH_E_CU_BLOCKS_PER_GRID_REQUIRES_CU_DEVICES;
        }
        if (ThreadsPerBlock != NULL) {
            return PH_E_CU_THREADS_PER_BLOCK_REQUIRES_CU_DEVICES;
        }
        if (KernelRuntimeTarget != NULL) {
            return PH_E_CU_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS_REQUIRES_CU_DEVICES;
        }
    } else {
        if (Ordinals->NumberOfValues == 0 ||
            Ordinals->NumberOfValues > CuRuntimeContext->NumberOfContexts) {
            return PH_E_CU_DEVICES_COUNT_MUST_MATCH_CU_CONCONCURRENCY;
        }
        if (BlocksPerGrid != NULL &&
            BlocksPerGrid->NumberOfValues != Ordinals->NumberOfValues) {
            return PH_E_CU_BLOCKS_PER_GRID_COUNT_MUST_MATCH_CU_DEVICES_COUNT;
        }
        if (ThreadsPerBlock != NULL &&
            ThreadsPerBlock->NumberOfValues != Ordinals->NumberOfValues) {
            return PH_E_CU_THREADS_PER_BLOCK_COUNT_MUST_MATCH_CU_DEVICES_COUNT;
        }
        if (KernelRuntimeTarget != NULL &&
            KernelRuntimeTarget->NumberOfValues != Ordinals->NumberOfValues) {
            return PH_E_CU_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS_COUNT_MUST_MATCH_CU_DEVICES_COUNT;
        }

        if (!Ordinals->Values) {
            return PH_E_INVALID_CU_DEVICES;
        }
        Cu = CuRuntimeContext->Cu;
        for (Index = 0; Index < Ordinals->NumberOfValues; Index++) {
            if (Ordinals->Values[Index] >=
                (ULONG)CuRuntimeContext->CuDevices.NumberOfDevices) {
                return PH_E_INVALID_CU_DEVICES;
            }
            CuResult = Cu->DeviceGet(&Device, (LONG)Ordinals->Values[Index]);
            if (CU_FAILED(CuResult)) {
                CU_ERROR(CuDeviceGet, CuResult);
                return PH_E_INVALID_CU_DEVICES;
            }
        }
    }

    CuRuntimeContext->LaunchOverrides = (BOOLEAN)(
        BlocksPerGrid || ThreadsPerBlock || KernelRuntimeTarget
    );
    CuRuntimeContext->NumberOfDevices =
        CuRuntimeContext->CuDevices.NumberOfDevices;
    return S_OK;
}

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CuRuntimeContextInitializeDevices(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPH_CU_RUNTIME_CONTEXT CuRuntimeContext
    )
/*++

Routine Description:

    Initializes the devices for the supplied CU_RUNTIME_CONTEXT structure.

Arguments:

    Context - Supplies a pointer to a PERFECT_HASH_CONTEXT structure.

    CuRuntimeContext - Supplies a pointer to a CU_RUNTIME_CONTEXT structure.

Return Value:

    HRESULT - S_OK on success, appropriate HRESULT otherwise.

--*/
{
    PRTL Rtl;
    ULONG Index;
    HRESULT Result;
    PALLOCATOR Allocator;
    PVALUE_ARRAY Ordinals;
    ULONG NumberOfContexts;
    ULARGE_INTEGER AllocSizeInBytes;
    PPH_CU_DEVICE_CONTEXT DeviceContext;
    PPH_CU_DEVICE_CONTEXTS DeviceContexts = NULL;

    //
    // Initialize local aliases.
    //

    Rtl = Context->Rtl;
    Allocator = CuRuntimeContext->Cu->Allocator;
    NumberOfContexts = CuRuntimeContext->NumberOfContexts;

    //
    // Allocate memory for the device contexts structs.
    //

    AllocSizeInBytes.QuadPart = sizeof(*CuRuntimeContext->CuDeviceContexts);

    if (NumberOfContexts > 1) {

        //
        // Account for additional device context structures if we're creating
        // more than one.  (We get one for free via ANYSIZE_ARRAY.)
        //

        AllocSizeInBytes.QuadPart += (
            (NumberOfContexts - 1) *
            sizeof(CuRuntimeContext->CuDeviceContexts->DeviceContexts[0])
        );

        if (CHM02_NEEDS_SPARE_GRAPHS(Context)) {

            //
            // Sanity check our graph counts line up.
            //

            ASSERT((NumberOfContexts * 2) == Context->NumberOfGpuGraphs);
        }
    }

    //
    // Sanity check we haven't overflowed.
    //

    if (AllocSizeInBytes.HighPart > 0) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(CuRuntimeContextInitializeDevices_Overflow, Result);
        PH_RAISE(Result);
    }

    DeviceContexts = Allocator->Vtbl->Calloc(Allocator,
                                             1,
                                             AllocSizeInBytes.LowPart);
    if (DeviceContexts == NULL) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    CuRuntimeContext->CuDeviceContexts = DeviceContexts;
    DeviceContexts->NumberOfDeviceContexts = NumberOfContexts;

    Ordinals = CuRuntimeContext->Ordinals;

    //
    // There is one device context per solve context. Preserve the ordinal order
    // and repeat the last supplied device for any additional solvers.
    //

    for (Index = 0; Index < NumberOfContexts; Index++) {
        DeviceContext = &DeviceContexts->DeviceContexts[Index];
        DeviceContext->Rtl = Rtl;
        if (Ordinals != NULL) {
            ULONG OrdinalIndex = min(Index, Ordinals->NumberOfValues - 1);
            DeviceContext->Ordinal = (LONG)Ordinals->Values[OrdinalIndex];
        } else {
            DeviceContext->Ordinal = 0;
        }
    }

    //
    // We're done, indicate success and finish up.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // With the way this routine is currently written, we shouldn't hit this
    // code with a non-NULL DeviceContexts pointer.  Assert this, but also
    // include the free logic in case the situation changes.
    //

    if (DeviceContexts != NULL) {
        ASSERT(DeviceContexts == NULL);
        Allocator->Vtbl->FreePointer(Allocator, &DeviceContexts);
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
CuDeviceContextInitializeKernels(
    _In_ PPH_CU_DEVICE_CONTEXT DeviceContext
    )
{
    PCU Cu;
    HRESULT Result;
    CU_RESULT CuResult;
    PPH_CU_KERNEL Kernel;
    PCU_OCCUPANCY Occupancy;

    Cu = DeviceContext->Cu;

#ifdef PH_WINDOWS
    //
    // Required for DO_OUTPUT/PRINT_CSTR.
    //

    BOOLEAN Silent = FALSE;
    DWORD BytesWritten = 0;
    HANDLE OutputHandle = DeviceContext->Rtl->SysErrorOutputHandle;
#endif

#define EXPAND_AS_INIT_CUDA_KERNEL(Name_, BlocksPerGrid_, ThreadsPerBlock_, \
                                   RuntimeTargetInMilliseconds_)            \
    Kernel = &DeviceContext->Name_##Kernel;                                 \
    Kernel->Id = PerfectHashCudaKernel##Name_##Id;                          \
    Kernel->Name = PerfectHashGetCudaKernelName(Kernel->Id);                \
    Kernel->BlocksPerGrid = BlocksPerGrid_;                                 \
    Kernel->ThreadsPerBlock = ThreadsPerBlock_;                             \
    Kernel->RuntimeTargetInMilliseconds = RuntimeTargetInMilliseconds_;     \
    CuResult = Cu->ModuleGetFunction(&Kernel->Function,                     \
                                     DeviceContext->Module,                 \
                                     Kernel->Name->Buffer);                 \
    CU_LINK_CHECK(CuResult, CuModuleGetFunction_##Name_);                   \
                                                                            \
    Occupancy = &Kernel->Occupancy;                                         \
    CuResult = Cu->OccupancyMaxPotentialBlockSizeWithFlags(                 \
        &Occupancy->MinimumGridSize,                                        \
        &Occupancy->BlockSize,                                              \
        Kernel->Function,                                                   \
        NULL,                                                               \
        0,                                                                  \
        0,                                                                  \
        0                                                                   \
    );                                                                      \
    CU_CHECK(CuResult,                                                      \
             OccupancyMaxPotentialBlockSizeWithFlags_##Name_);              \
                                                                            \
    CuResult = Cu->OccupancyMaxActiveBlocksPerMultiprocessorWithFlags(      \
        &Occupancy->NumBlocks,                                              \
        Kernel->Function,                                                   \
        Occupancy->BlockSize,                                               \
        0,                                                                  \
        0                                                                   \
    );                                                                      \
    CU_CHECK(CuResult,                                                      \
             OccupancyMaxActiveBlocksPerMultiprocessorWithFlags_##Name_);   \
                                                                            \
    Kernel->Stream = DeviceContext->Stream;

    PERFECT_HASH_CUDA_KERNELS_TABLE_ENTRY(EXPAND_AS_INIT_CUDA_KERNEL)

    //
    // We're done, indicate success and finish up.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
