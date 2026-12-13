/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    ChmOnline01.c

Abstract:

    This module implements the online JIT compilation routines for CHM01
    perfect hash tables.

--*/

#include "stdafx.h"
#include <string.h>

PERFECT_HASH_TABLE_COMPILE_JIT PerfectHashTableCompileJit;
PERFECT_HASH_TABLE_JIT_RUNDOWN PerfectHashTableJitRundown;
PERFECT_HASH_TABLE_COMPILE_HASH_JIT PerfectHashTableCompileHashJit;
PERFECT_HASH_TABLE_HASH_JIT_RUNDOWN PerfectHashTableHashJitRundown;

typedef
ULONG
(PH_JIT_INDEX32_FUNCTION)(
    _In_ ULONG Key
    );
typedef PH_JIT_INDEX32_FUNCTION *PPH_JIT_INDEX32_FUNCTION;

typedef
ULONGLONG
(PH_JIT_HASH_FUNCTION)(
    _In_ ULONG Key
    );
typedef PH_JIT_HASH_FUNCTION *PPH_JIT_HASH_FUNCTION;

typedef
VOID
(PH_JIT_HASH32X4_FUNCTION)(
    _In_reads_(4) PULONG Keys,
    _Out_writes_(4) PULONGLONG VertexPairs
    );
typedef PH_JIT_HASH32X4_FUNCTION *PPH_JIT_HASH32X4_FUNCTION;

typedef
VOID
(PH_JIT_HASH32X8_FUNCTION)(
    _In_reads_(8) PULONG Keys,
    _Out_writes_(8) PULONGLONG VertexPairs
    );
typedef PH_JIT_HASH32X8_FUNCTION *PPH_JIT_HASH32X8_FUNCTION;

typedef
VOID
(PH_JIT_HASH32X16_FUNCTION)(
    _In_reads_(16) PULONG Keys,
    _Out_writes_(16) PULONGLONG VertexPairs
    );
typedef PH_JIT_HASH32X16_FUNCTION *PPH_JIT_HASH32X16_FUNCTION;

PERFECT_HASH_TABLE_INDEX PerfectHashTableIndexJit;
PERFECT_HASH_TABLE_QUERY_INTERFACE PerfectHashTableQueryInterfaceJit;

PERFECT_HASH_TABLE_HASH_JIT_INTERFACE_QUERY_INTERFACE
    PerfectHashTableHashJitInterfaceQueryInterface;
PERFECT_HASH_TABLE_HASH_JIT_INTERFACE_ADD_REF
    PerfectHashTableHashJitInterfaceAddRef;
PERFECT_HASH_TABLE_HASH_JIT_INTERFACE_RELEASE
    PerfectHashTableHashJitInterfaceRelease;
PERFECT_HASH_TABLE_HASH_JIT_INTERFACE_CREATE_INSTANCE
    PerfectHashTableHashJitInterfaceCreateInstance;
PERFECT_HASH_TABLE_HASH_JIT_INTERFACE_LOCK_SERVER
    PerfectHashTableHashJitInterfaceLockServer;
PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX
    PerfectHashTableHashJitInterfaceBindHashEx;
PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X4
    PerfectHashTableHashJitInterfaceBindHashEx32x4;
PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X8
    PerfectHashTableHashJitInterfaceBindHashEx32x8;
PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X16
    PerfectHashTableHashJitInterfaceBindHashEx32x16;
PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX
    PerfectHashTableHashJitInterfaceBindHash16Ex;
PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X4
    PerfectHashTableHashJitInterfaceBindHash16Ex32x4;
PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X8
    PerfectHashTableHashJitInterfaceBindHash16Ex32x8;
PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X16
    PerfectHashTableHashJitInterfaceBindHash16Ex32x16;

static PERFECT_HASH_TABLE_HASH_JIT_INTERFACE_VTBL
    PerfectHashTableHashJitInterfaceVtbl = {
    &PerfectHashTableHashJitInterfaceQueryInterface,
    &PerfectHashTableHashJitInterfaceAddRef,
    &PerfectHashTableHashJitInterfaceRelease,
    &PerfectHashTableHashJitInterfaceCreateInstance,
    &PerfectHashTableHashJitInterfaceLockServer,
    &PerfectHashTableHashJitInterfaceBindHashEx,
    &PerfectHashTableHashJitInterfaceBindHashEx32x4,
    &PerfectHashTableHashJitInterfaceBindHashEx32x8,
    &PerfectHashTableHashJitInterfaceBindHashEx32x16,
    &PerfectHashTableHashJitInterfaceBindHash16Ex,
    &PerfectHashTableHashJitInterfaceBindHash16Ex32x4,
    &PerfectHashTableHashJitInterfaceBindHash16Ex32x8,
    &PerfectHashTableHashJitInterfaceBindHash16Ex32x16,
};

#if defined(PH_HAS_LLVM)

#include <llvm-c/Analysis.h>
#include <llvm-c/Core.h>
#include <llvm-c/ExecutionEngine.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>
#include <llvm/Config/llvm-config.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PH_JIT_VECTOR_MAX_LANES 16

static
BOOLEAN
CanCompileJit32x16(
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID MaxIsa,
    _In_opt_ const char *HostFeatures
    )
{
    if (PerfectHashGetCurrentCpuArch() == PerfectHashArm64CpuArchId) {
        // LLVM legalizes fixed-width vectors to the selected ARM64 ISA.
        return (MaxIsa == PerfectHashJitMaxIsaAuto ||
                MaxIsa == PerfectHashJitMaxIsaNeon ||
                MaxIsa == PerfectHashJitMaxIsaSve ||
                MaxIsa == PerfectHashJitMaxIsaSve2);
    }

    return ((MaxIsa == PerfectHashJitMaxIsaAuto ||
             MaxIsa == PerfectHashJitMaxIsaAvx512) &&
            HostFeatures && strstr(HostFeatures, "+avx512f") != NULL);
}

static
VOID
SetJitFunctionTargets(
    _In_ LLVMModuleRef Module,
    _In_ const char *Cpu,
    _In_ const char *Features
    )
{
    LLVMValueRef Function;

    // MCJIT creates its own target machine. Record the selected ISA in the
    // module as well so it applies to the code that actually runs.
    for (Function = LLVMGetFirstFunction(Module);
         Function;
         Function = LLVMGetNextFunction(Function)) {
        if (*Cpu) {
            LLVMAddTargetDependentFunctionAttr(Function, "target-cpu", Cpu);
        }
        if (*Features) {
            LLVMAddTargetDependentFunctionAttr(Function,
                                               "target-features",
                                               Features);
        }
    }
}

static
const char *
GetJitDumpPrefix(VOID)
{
    const char *Value;

    Value = getenv("PH_JIT_DUMP");
    if (!Value || *Value == '\0') {
        return NULL;
    }

    return Value;
}

static
VOID
DumpJitModuleIfEnabled(
    _In_ LLVMModuleRef Module,
    _In_ LLVMTargetMachineRef TargetMachine
    )
{
    const char *Prefix;
    char Path[512];
    char *ErrorMessage = NULL;

    Prefix = GetJitDumpPrefix();
    if (!Prefix) {
        return;
    }

    if (snprintf(Path, sizeof(Path), "%s.ll", Prefix) > 0) {
        if (LLVMPrintModuleToFile(Module, Path, &ErrorMessage) != 0) {
            if (ErrorMessage) {
                LLVMDisposeMessage(ErrorMessage);
                ErrorMessage = NULL;
            }
        }
    }

    if (snprintf(Path, sizeof(Path), "%s.s", Prefix) > 0) {
        if (LLVMTargetMachineEmitToFile(TargetMachine,
                                        Module,
                                        Path,
                                        LLVMAssemblyFile,
                                        &ErrorMessage) != 0) {
            if (ErrorMessage) {
                LLVMDisposeMessage(ErrorMessage);
            }
        }
    }
}

FORCEINLINE
BOOLEAN
IsSupportedJitHashFunctionId(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    )
{
#pragma warning(push)
#pragma warning(disable: 4061)
    switch (HashFunctionId) {
        case PerfectHashHashMultiplyShiftRFunctionId:
        case PerfectHashHashMultiplyShiftRMultiplyFunctionId:
        case PerfectHashHashMultiplyShiftR2FunctionId:
        case PerfectHashHashMultiplyShiftRXFunctionId:
        case PerfectHashHashMultiplyShiftLRFunctionId:
        case PerfectHashHashMulshrolate1RXFunctionId:
        case PerfectHashHashMulshrolate2RXFunctionId:
        case PerfectHashHashMulshrolate3RXFunctionId:
        case PerfectHashHashMulshrolate4RXFunctionId:
            return TRUE;
        default:
            return FALSE;
    }
#pragma warning(pop)
}

FORCEINLINE
LLVMValueRef
BuildSplatVectorConstant(
    _In_ LLVMTypeRef VectorType,
    _In_ LLVMValueRef ScalarConstant,
    _In_ ULONG Lanes
    )
{
    LLVMValueRef Values[PH_JIT_VECTOR_MAX_LANES];
    ULONG Index;

    UNREFERENCED_PARAMETER(VectorType);

    if (Lanes > PH_JIT_VECTOR_MAX_LANES) {
        return NULL;
    }

    for (Index = 0; Index < Lanes; Index++) {
        Values[Index] = ScalarConstant;
    }

    return LLVMConstVector(Values, Lanes);
}

FORCEINLINE
LLVMValueRef
BuildConstIntLike(
    _In_ LLVMValueRef Like,
    _In_ ULONG Value
    )
{
    LLVMTypeRef Type;

    Type = LLVMTypeOf(Like);

    if (LLVMGetTypeKind(Type) == LLVMVectorTypeKind) {
        LLVMTypeRef ElementType;
        LLVMValueRef Element;
        LLVMValueRef Values[PH_JIT_VECTOR_MAX_LANES];
        ULONG Lanes;
        ULONG Index;

        ElementType = LLVMGetElementType(Type);
        Element = LLVMConstInt(ElementType, Value, FALSE);
        Lanes = LLVMGetVectorSize(Type);

        if (Lanes > PH_JIT_VECTOR_MAX_LANES) {
            return NULL;
        }

        for (Index = 0; Index < Lanes; Index++) {
            Values[Index] = Element;
        }

        return LLVMConstVector(Values, Lanes);
    }

    return LLVMConstInt(Type, Value, FALSE);
}

static
HRESULT
BuildClampedHostFeatures(
    _In_opt_ const char *HostFeatures,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID MaxIsa,
    _Outptr_result_maybenull_ char **ClampedFeatures
    )
{
    BOOLEAN DisableAvx2;
    BOOLEAN DisableAvx512;
    BOOLEAN DisableSve;
    BOOLEAN DisableSve2;
    const char *FinalDisable = "";
    size_t Length;
    char *Buffer;
    char *Cursor;
    char *Next;

    *ClampedFeatures = NULL;
    if (MaxIsa == PerfectHashJitMaxIsaAuto ||
        MaxIsa == PerfectHashJitMaxIsaAvx512) {
        return S_OK;
    }

    // Apply the upper bound last: the CPU model or another enabled feature
    // can imply the extension even when LLVM omits it from the host list.
    if (PerfectHashGetCurrentCpuArch() == PerfectHashArm64CpuArchId) {
        if (MaxIsa == PerfectHashJitMaxIsaNeon) {
            FinalDisable = "-sme,-sve";
        } else if (MaxIsa == PerfectHashJitMaxIsaSve) {
            FinalDisable = "-sme,-sve2";
        } else if (MaxIsa == PerfectHashJitMaxIsaSve2) {
#if LLVM_VERSION_MAJOR >= 16
            FinalDisable = "-sme,-sve2p1";
#else
            FinalDisable = "-sme";
#endif
        }
    }
    if (!HostFeatures) {
        HostFeatures = "";
    }
    Length = strlen(HostFeatures);
    Buffer = (char *)malloc(Length + strlen(FinalDisable) + 2);
    if (!Buffer) {
        return E_OUTOFMEMORY;
    }

    memcpy(Buffer, HostFeatures, Length + 1);

    DisableAvx512 = (MaxIsa == PerfectHashJitMaxIsaAvx ||
                     MaxIsa == PerfectHashJitMaxIsaAvx2);
    DisableAvx2 = (MaxIsa == PerfectHashJitMaxIsaAvx);
    DisableSve = (MaxIsa == PerfectHashJitMaxIsaNeon);
    DisableSve2 = (MaxIsa == PerfectHashJitMaxIsaNeon ||
                   MaxIsa == PerfectHashJitMaxIsaSve);

    Cursor = Buffer;
    while (Cursor && *Cursor) {
        size_t TokenLength;

        Next = strchr(Cursor, ',');
        TokenLength = Next ? (size_t)(Next - Cursor) : strlen(Cursor);

        if (Cursor[0] == '+') {
            if (DisableAvx2 &&
                TokenLength == 5 &&
                strncmp(Cursor + 1, "avx2", 4) == 0) {
                Cursor[0] = '-';
            } else if (DisableAvx512 &&
                       TokenLength >= 7 &&
                       strncmp(Cursor + 1, "avx512", 6) == 0) {
                Cursor[0] = '-';
            } else if (DisableSve2 &&
                       TokenLength >= 5 &&
                       strncmp(Cursor + 1, "sve2", 4) == 0) {
                Cursor[0] = '-';
            } else if (DisableSve &&
                       TokenLength >= 4 &&
                       strncmp(Cursor + 1, "sve", 3) == 0) {
                Cursor[0] = '-';
            } else if (*FinalDisable && TokenLength >= 4 &&
                       strncmp(Cursor + 1, "sme", 3) == 0) {
                Cursor[0] = '-';
            } else if (MaxIsa == PerfectHashJitMaxIsaSve2 &&
                       TokenLength >= 6 &&
                       strncmp(Cursor + 1, "sve2p", 5) == 0) {
                Cursor[0] = '-';
            }
        }

        if (!Next) {
            break;
        }

        Cursor = Next + 1;
    }

    if (*FinalDisable) {
        if (Length) {
            Buffer[Length++] = ',';
        }
        strcpy(Buffer + Length, FinalDisable);
    }
    *ClampedFeatures = Buffer;
    return S_OK;
}

FORCEINLINE
LLVMValueRef
BuildRotateRight32(
    _In_ LLVMBuilderRef Builder,
    _In_ LLVMValueRef Value,
    _In_ LLVMValueRef Shift
    )
{
    LLVMTypeRef Type;
    LLVMValueRef Mask;
    LLVMValueRef ShiftMasked;
    LLVMValueRef ShiftInverse;
    LLVMValueRef ShiftInverseMasked;
    LLVMValueRef Right;
    LLVMValueRef Left;

    Type = LLVMTypeOf(Value);
    Mask = BuildConstIntLike(Value, 31);
    ShiftMasked = LLVMBuildAnd(Builder, Shift, Mask, "shift");

    ShiftInverse = LLVMBuildSub(Builder,
                                BuildConstIntLike(Value, 32),
                                ShiftMasked,
                                "shift_inv");

    ShiftInverseMasked = LLVMBuildAnd(Builder,
                                      ShiftInverse,
                                      Mask,
                                      "shift_inv_masked");

    Right = LLVMBuildLShr(Builder, Value, ShiftMasked, "rotr.right");
    Left = LLVMBuildShl(Builder, Value, ShiftInverseMasked, "rotr.left");

    return LLVMBuildOr(Builder, Right, Left, "rotr");
}

FORCEINLINE
LLVMValueRef
BuildTableDataLoad(
    _In_ LLVMBuilderRef Builder,
    _In_ LLVMTypeRef ElementType,
    _In_ LLVMTypeRef IndexType,
    _In_ LLVMValueRef BasePointer,
    _In_ LLVMValueRef Index
    )
{
    LLVMValueRef Index64;
    LLVMValueRef Ptr;

    Index64 = LLVMBuildZExt(Builder, Index, IndexType, "idx64");
    Ptr = LLVMBuildInBoundsGEP2(Builder,
                                ElementType,
                                BasePointer,
                                &Index64,
                                1,
                                "table_ptr");

    return LLVMBuildLoad2(Builder, ElementType, Ptr, "table_value");
}

typedef struct _CHM01_JIT_CONTEXT {
    LLVMContextRef Context;
    LLVMModuleRef Module;
    LLVMBuilderRef Builder;
    LLVMTypeRef I1;
    LLVMTypeRef I16;
    LLVMTypeRef I32;
    LLVMTypeRef I64;
    LLVMTypeRef I32Ptr;
    LLVMTypeRef TableElementType;
    LLVMValueRef Seed1Const;
    LLVMValueRef Seed2Const;
    LLVMValueRef Seed3Byte1Const;
    LLVMValueRef Seed3Byte2Const;
    LLVMValueRef Seed3Byte3Const;
    LLVMValueRef Seed3Byte4Const;
    LLVMValueRef Seed4Const;
    LLVMValueRef Seed5Const;
    LLVMValueRef HashMaskConst;
    LLVMValueRef IndexMaskConst;
    LLVMValueRef TableDataConst;
    LLVMValueRef Seed1Pointer;
    LLVMValueRef Seed2Pointer;
    LLVMValueRef Seed3Byte1Pointer;
    LLVMValueRef Seed3Byte2Pointer;
    LLVMValueRef Seed3Byte3Pointer;
    LLVMValueRef Seed3Byte4Pointer;
    LLVMValueRef Seed4Pointer;
    LLVMValueRef Seed5Pointer;
    LLVMValueRef HashMaskPointer;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    BOOLEAN UseAssigned16;
    BYTE Padding1[3];
} CHM01_JIT_CONTEXT;
typedef CHM01_JIT_CONTEXT *PCHM01_JIT_CONTEXT;

static
LLVMValueRef
BuildSplatVectorValue(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ LLVMTypeRef VectorType,
    _In_ LLVMValueRef Scalar,
    _In_ ULONG Lanes
    )
{
    LLVMValueRef Result;
    LLVMValueRef LaneConst;
    ULONG Index;

    Result = LLVMGetUndef(VectorType);

    for (Index = 0; Index < Lanes; Index++) {
        LaneConst = LLVMConstInt(Ctx->I32, Index, FALSE);
        Result = LLVMBuildInsertElement(Ctx->Builder,
                                        Result,
                                        Scalar,
                                        LaneConst,
                                        "splat");
    }

    return Result;
}

FORCEINLINE
LLVMValueRef
BuildTableDataLoadAndExtend(
    _In_ LLVMBuilderRef Builder,
    _In_ LLVMTypeRef ElementType,
    _In_ LLVMTypeRef IndexType,
    _In_ LLVMTypeRef ResultType,
    _In_ LLVMValueRef BasePointer,
    _In_ LLVMValueRef Index
    )
{
    LLVMValueRef Value;

    Value = BuildTableDataLoad(Builder,
                               ElementType,
                               IndexType,
                               BasePointer,
                               Index);

    if (ElementType != ResultType) {
        Value = LLVMBuildZExt(Builder, Value, ResultType, "table_value_ext");
    }

    return Value;
}

static
LLVMValueRef
BuildDownsizeKeyFunction(
    _In_ LLVMModuleRef Module,
    _In_ LLVMBuilderRef Builder,
    _In_ LLVMContextRef Context,
    _In_ ULONGLONG DownsizeBitmap,
    _In_ BOOLEAN Contiguous,
    _In_ BYTE TrailingZeros,
    _In_ ULONGLONG ShiftedMask
    )
{
    LLVMTypeRef I32;
    LLVMTypeRef I64;
    LLVMTypeRef FunctionType;
    LLVMValueRef Function;
    LLVMValueRef Key;
    LLVMBasicBlockRef Entry;

    I32 = LLVMInt32TypeInContext(Context);
    I64 = LLVMInt64TypeInContext(Context);

    FunctionType = LLVMFunctionType(I32, &I64, 1, FALSE);
    Function = LLVMAddFunction(Module,
                               "PerfectHashJitDownsizeKey",
                               FunctionType);

    Entry = LLVMAppendBasicBlockInContext(Context, Function, "entry");
    LLVMPositionBuilderAtEnd(Builder, Entry);

    Key = LLVMGetParam(Function, 0);

    if (Contiguous) {
        LLVMValueRef ShiftConst;
        LLVMValueRef MaskConst;
        LLVMValueRef Shifted;
        LLVMValueRef Masked;
        LLVMValueRef Result;

        ShiftConst = LLVMConstInt(I64, TrailingZeros, FALSE);
        MaskConst = LLVMConstInt(I64, ShiftedMask, FALSE);

        Shifted = LLVMBuildLShr(Builder, Key, ShiftConst, "key_shift");
        Masked = LLVMBuildAnd(Builder, Shifted, MaskConst, "key_mask");
        Result = LLVMBuildTrunc(Builder, Masked, I32, "key_downsized");

        LLVMBuildRet(Builder, Result);
        return Function;
    }

    //
    // Non-contiguous downsize bitmap; implement the equivalent of ExtractBits64
    // via a simple loop.
    //

    {
        LLVMValueRef One;
        LLVMValueRef Zero;
        LLVMValueRef ResultAlloca;
        LLVMValueRef BitPosAlloca;
        LLVMValueRef MaskAlloca;
        LLVMValueRef ValueAlloca;
        LLVMValueRef MaskConst;
        LLVMBasicBlockRef Loop;
        LLVMBasicBlockRef Body;
        LLVMBasicBlockRef SetBit;
        LLVMBasicBlockRef SkipSetBit;
        LLVMBasicBlockRef Done;

        One = LLVMConstInt(I64, 1, FALSE);
        Zero = LLVMConstInt(I64, 0, FALSE);
        MaskConst = LLVMConstInt(I64, DownsizeBitmap, FALSE);

        ResultAlloca = LLVMBuildAlloca(Builder, I64, "downsize.result");
        BitPosAlloca = LLVMBuildAlloca(Builder, I64, "downsize.bitpos");
        MaskAlloca = LLVMBuildAlloca(Builder, I64, "downsize.mask");
        ValueAlloca = LLVMBuildAlloca(Builder, I64, "downsize.value");

        LLVMBuildStore(Builder, Zero, ResultAlloca);
        LLVMBuildStore(Builder, Zero, BitPosAlloca);
        LLVMBuildStore(Builder, MaskConst, MaskAlloca);
        LLVMBuildStore(Builder, Key, ValueAlloca);

        Loop = LLVMAppendBasicBlockInContext(Context, Function, "downsize.loop");
        Body = LLVMAppendBasicBlockInContext(Context, Function, "downsize.body");
        SetBit = LLVMAppendBasicBlockInContext(Context,
                                               Function,
                                               "downsize.setbit");
        SkipSetBit = LLVMAppendBasicBlockInContext(
            Context,
            Function,
            "downsize.skipsetbit");
        Done = LLVMAppendBasicBlockInContext(Context, Function, "downsize.done");

        LLVMBuildBr(Builder, Loop);

        //
        // Loop condition: while (mask != 0).
        //

        LLVMPositionBuilderAtEnd(Builder, Loop);
        {
            LLVMValueRef MaskValue;
            LLVMValueRef MaskNotZero;

            MaskValue = LLVMBuildLoad2(Builder,
                                       I64,
                                       MaskAlloca,
                                       "mask_value");

            MaskNotZero = LLVMBuildICmp(Builder,
                                        LLVMIntNE,
                                        MaskValue,
                                        Zero,
                                        "mask_not_zero");

            LLVMBuildCondBr(Builder, MaskNotZero, Body, Done);
        }

        //
        // Loop body.
        //

        LLVMPositionBuilderAtEnd(Builder, Body);
        {
            LLVMValueRef MaskValue;
            LLVMValueRef Value;
            LLVMValueRef MaskLsb;
            LLVMValueRef MaskHasBit;

            MaskValue = LLVMBuildLoad2(Builder,
                                       I64,
                                       MaskAlloca,
                                       "mask_value");
            Value = LLVMBuildLoad2(Builder,
                                   I64,
                                   ValueAlloca,
                                   "value");

            MaskLsb = LLVMBuildAnd(Builder, MaskValue, One, "mask_lsb");
            MaskHasBit = LLVMBuildICmp(Builder,
                                       LLVMIntNE,
                                       MaskLsb,
                                       Zero,
                                       "mask_has_bit");

            LLVMBuildCondBr(Builder, MaskHasBit, SetBit, SkipSetBit);
        }

        //
        // If the mask has a bit set, emit the corresponding bit.
        //

        LLVMPositionBuilderAtEnd(Builder, SetBit);
        {
            LLVMValueRef ResultValue;
            LLVMValueRef Value;
            LLVMValueRef ValueBit;
            LLVMValueRef BitPos;
            LLVMValueRef ShiftedBit;
            LLVMValueRef NewResult;
            LLVMValueRef NewBitPos;

            ResultValue = LLVMBuildLoad2(Builder,
                                         I64,
                                         ResultAlloca,
                                         "result");
            Value = LLVMBuildLoad2(Builder,
                                   I64,
                                   ValueAlloca,
                                   "value");

            ValueBit = LLVMBuildAnd(Builder, Value, One, "value_bit");
            BitPos = LLVMBuildLoad2(Builder,
                                    I64,
                                    BitPosAlloca,
                                    "bitpos");

            ShiftedBit = LLVMBuildShl(Builder,
                                      ValueBit,
                                      BitPos,
                                      "value_bit_shift");

            NewResult = LLVMBuildOr(Builder,
                                    ResultValue,
                                    ShiftedBit,
                                    "result_new");

            NewBitPos = LLVMBuildAdd(Builder,
                                     BitPos,
                                     One,
                                     "bitpos_new");

            LLVMBuildStore(Builder, NewResult, ResultAlloca);
            LLVMBuildStore(Builder, NewBitPos, BitPosAlloca);

            LLVMBuildBr(Builder, SkipSetBit);
        }

        //
        // Update mask/value and continue looping.
        //

        LLVMPositionBuilderAtEnd(Builder, SkipSetBit);
        {
            LLVMValueRef MaskValue;
            LLVMValueRef Value;
            LLVMValueRef MaskShifted;
            LLVMValueRef ValueShifted;

            MaskValue = LLVMBuildLoad2(Builder,
                                       I64,
                                       MaskAlloca,
                                       "mask_value");
            Value = LLVMBuildLoad2(Builder,
                                   I64,
                                   ValueAlloca,
                                   "value");

            MaskShifted = LLVMBuildLShr(Builder,
                                        MaskValue,
                                        One,
                                        "mask_shifted");
            ValueShifted = LLVMBuildLShr(Builder,
                                         Value,
                                         One,
                                         "value_shifted");

            LLVMBuildStore(Builder, MaskShifted, MaskAlloca);
            LLVMBuildStore(Builder, ValueShifted, ValueAlloca);

            LLVMBuildBr(Builder, Loop);
        }

        //
        // Done.  Return the result.
        //

        LLVMPositionBuilderAtEnd(Builder, Done);
        {
            LLVMValueRef ResultValue;
            LLVMValueRef Result;

            ResultValue = LLVMBuildLoad2(Builder,
                                         I64,
                                         ResultAlloca,
                                         "result");

            Result = LLVMBuildTrunc(Builder,
                                    ResultValue,
                                    I32,
                                    "key_downsized");

            LLVMBuildRet(Builder, Result);
        }

        return Function;
    }
}

static
LLVMValueRef
BuildChm01IndexFunction(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ LLVMTypeRef KeyType,
    _In_opt_ LLVMValueRef DownsizeFunction
    )
{
    LLVMTypeRef FunctionType;
    LLVMValueRef Function;
    LLVMValueRef Key;
    LLVMValueRef Key32;
    LLVMValueRef Index;
    LLVMValueRef Vertex1;
    LLVMValueRef Vertex2;
    LLVMValueRef MaskedLow;
    LLVMValueRef MaskedHigh;

    FunctionType = LLVMFunctionType(Ctx->I32, &KeyType, 1, FALSE);
    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    Key = LLVMGetParam(Function, 0);

    if (KeyType == Ctx->I64) {
        if (DownsizeFunction) {
            LLVMTypeRef DownsizeType;
            DownsizeType = LLVMFunctionType(Ctx->I32, &Ctx->I64, 1, FALSE);
            Key32 = LLVMBuildCall2(Ctx->Builder,
                                   DownsizeType,
                                   DownsizeFunction,
                                   &Key,
                                   1,
                                   "key_downsized");
        } else {
            Key32 = LLVMBuildTrunc(Ctx->Builder, Key, Ctx->I32, "key32");
        }
    } else {
        Key32 = Key;
    }

#pragma warning(push)
#pragma warning(disable: 4061)
    switch (Ctx->HashFunctionId) {

        case PerfectHashHashMultiplyShiftRFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed1Const,
                                   "v1.mul");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Ctx->Seed3Byte1Const,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed2Const,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Ctx->Seed3Byte2Const,
                                    "v2.shr");

            MaskedLow = LLVMBuildAnd(Ctx->Builder,
                                     Vertex1,
                                     Ctx->HashMaskConst,
                                     "masked_low");

            MaskedHigh = LLVMBuildAnd(Ctx->Builder,
                                      Vertex2,
                                      Ctx->HashMaskConst,
                                      "masked_high");

            Vertex1 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  MaskedLow);

            Vertex2 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  MaskedHigh);
            break;

        case PerfectHashHashMultiplyShiftRMultiplyFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed1Const,
                                   "v1.mul1");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Ctx->Seed3Byte1Const,
                                    "v1.shr1");
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Ctx->Seed2Const,
                                   "v1.mul2");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed4Const,
                                   "v2.mul1");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Ctx->Seed3Byte2Const,
                                    "v2.shr1");
            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Vertex2,
                                   Ctx->Seed5Const,
                                   "v2.mul2");

            MaskedLow = LLVMBuildAnd(Ctx->Builder,
                                     Vertex1,
                                     Ctx->HashMaskConst,
                                     "masked_low");

            MaskedHigh = LLVMBuildAnd(Ctx->Builder,
                                      Vertex2,
                                      Ctx->HashMaskConst,
                                      "masked_high");

            Vertex1 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  MaskedLow);

            Vertex2 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  MaskedHigh);
            break;

        case PerfectHashHashMultiplyShiftR2FunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed1Const,
                                   "v1.mul1");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Ctx->Seed3Byte1Const,
                                    "v1.shr1");
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Ctx->Seed2Const,
                                   "v1.mul2");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Ctx->Seed3Byte2Const,
                                    "v1.shr2");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed4Const,
                                   "v2.mul1");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Ctx->Seed3Byte3Const,
                                    "v2.shr1");
            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Vertex2,
                                   Ctx->Seed5Const,
                                   "v2.mul2");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Ctx->Seed3Byte4Const,
                                    "v2.shr2");

            MaskedLow = LLVMBuildAnd(Ctx->Builder,
                                     Vertex1,
                                     Ctx->HashMaskConst,
                                     "masked_low");

            MaskedHigh = LLVMBuildAnd(Ctx->Builder,
                                      Vertex2,
                                      Ctx->HashMaskConst,
                                      "masked_high");

            Vertex1 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  MaskedLow);

            Vertex2 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  MaskedHigh);
            break;

        case PerfectHashHashMultiplyShiftRXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed1Const,
                                   "v1.mul");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Ctx->Seed3Byte1Const,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed2Const,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Ctx->Seed3Byte1Const,
                                    "v2.shr");

            Vertex1 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  Vertex1);

            Vertex2 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  Vertex2);
            break;

        case PerfectHashHashMultiplyShiftLRFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed1Const,
                                   "v1.mul");
            Vertex1 = LLVMBuildShl(Ctx->Builder,
                                   Vertex1,
                                   Ctx->Seed3Byte1Const,
                                   "v1.shl");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed2Const,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Ctx->Seed3Byte2Const,
                                    "v2.shr");

            MaskedLow = LLVMBuildAnd(Ctx->Builder,
                                     Vertex1,
                                     Ctx->HashMaskConst,
                                     "masked_low");

            MaskedHigh = LLVMBuildAnd(Ctx->Builder,
                                      Vertex2,
                                      Ctx->HashMaskConst,
                                      "masked_high");

            Vertex1 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  MaskedLow);

            Vertex2 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  MaskedHigh);
            break;

        case PerfectHashHashMulshrolate1RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed1Const,
                                   "v1.mul");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Ctx->Seed3Byte2Const);
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Ctx->Seed3Byte1Const,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed2Const,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Ctx->Seed3Byte1Const,
                                    "v2.shr");

            Vertex1 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  Vertex1);

            Vertex2 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  Vertex2);
            break;

        case PerfectHashHashMulshrolate2RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed1Const,
                                   "v1.mul");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Ctx->Seed3Byte2Const);
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Ctx->Seed3Byte1Const,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed2Const,
                                   "v2.mul");
            Vertex2 = BuildRotateRight32(Ctx->Builder,
                                         Vertex2,
                                         Ctx->Seed3Byte3Const);
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Ctx->Seed3Byte1Const,
                                    "v2.shr");

            Vertex1 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  Vertex1);

            Vertex2 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  Vertex2);
            break;

        case PerfectHashHashMulshrolate3RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed1Const,
                                   "v1.mul1");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Ctx->Seed3Byte2Const);
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Ctx->Seed4Const,
                                   "v1.mul2");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Ctx->Seed3Byte1Const,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed2Const,
                                   "v2.mul");
            Vertex2 = BuildRotateRight32(Ctx->Builder,
                                         Vertex2,
                                         Ctx->Seed3Byte3Const);
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Ctx->Seed3Byte1Const,
                                    "v2.shr");

            Vertex1 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  Vertex1);

            Vertex2 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  Vertex2);
            break;

        case PerfectHashHashMulshrolate4RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed1Const,
                                   "v1.mul1");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Ctx->Seed3Byte2Const);
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Ctx->Seed4Const,
                                   "v1.mul2");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Ctx->Seed3Byte1Const,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Ctx->Seed2Const,
                                   "v2.mul1");
            Vertex2 = BuildRotateRight32(Ctx->Builder,
                                         Vertex2,
                                         Ctx->Seed3Byte3Const);
            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Vertex2,
                                   Ctx->Seed5Const,
                                   "v2.mul2");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Ctx->Seed3Byte1Const,
                                    "v2.shr");

            Vertex1 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  Vertex1);

            Vertex2 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                                  Ctx->TableElementType,
                                                  Ctx->I64,
                                                  Ctx->I32,
                                                  Ctx->TableDataConst,
                                                  Vertex2);
            break;

        default:
            return NULL;
    }
#pragma warning(pop)

    Index = LLVMBuildAdd(Ctx->Builder, Vertex1, Vertex2, "index_add");
    Index = LLVMBuildAnd(Ctx->Builder,
                         Index,
                         Ctx->IndexMaskConst,
                         "index_masked");
    LLVMBuildRet(Ctx->Builder, Index);

    return Function;
}

//
// Every hash routine takes a PERFECT_HASH_HASH_JIT_SEEDS pointer as its final
// parameter, so that each caller hashes with its own seeds.  Point the context
// at that parameter's fields before emitting the loads.
//

static
LLVMValueRef
BuildHashSeedPointer(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ LLVMValueRef Seeds,
    _In_ ULONG FieldOffset,
    _In_ PCSTR Name
    )
{
    LLVMValueRef Index;

    Index = LLVMConstInt(Ctx->I64, FieldOffset / sizeof(ULONG), FALSE);

    return LLVMBuildInBoundsGEP2(Ctx->Builder,
                                 Ctx->I32,
                                 Seeds,
                                 &Index,
                                 1,
                                 Name);
}

static
VOID
SetHashSeedPointers(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ LLVMValueRef Function
    )
{
    LLVMValueRef Seeds;

    Seeds = LLVMGetLastParam(Function);

#define SEED_POINTER(Name)                                            \
    Ctx->Name##Pointer = BuildHashSeedPointer(                        \
        Ctx,                                                          \
        Seeds,                                                        \
        (ULONG)FIELD_OFFSET(PERFECT_HASH_HASH_JIT_SEEDS, Name),       \
        #Name ".ptr"                                                  \
    )

    SEED_POINTER(Seed1);
    SEED_POINTER(Seed2);
    SEED_POINTER(Seed3Byte1);
    SEED_POINTER(Seed3Byte2);
    SEED_POINTER(Seed3Byte3);
    SEED_POINTER(Seed3Byte4);
    SEED_POINTER(Seed4);
    SEED_POINTER(Seed5);
    SEED_POINTER(HashMask);

#undef SEED_POINTER
}

static
LLVMValueRef
BuildChm01HashFunction(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ LLVMTypeRef KeyType
    )
{
    LLVMTypeRef FunctionType;
    LLVMTypeRef Params[2];
    LLVMValueRef Function;
    LLVMValueRef Key;
    LLVMValueRef Key32;
    LLVMValueRef Seed1;
    LLVMValueRef Seed2;
    LLVMValueRef Seed3Byte1;
    LLVMValueRef Seed3Byte2;
    LLVMValueRef Seed3Byte3;
    LLVMValueRef Seed3Byte4;
    LLVMValueRef Seed4;
    LLVMValueRef Seed5;
    LLVMValueRef HashMask;
    LLVMValueRef Vertex1;
    LLVMValueRef Vertex2;
    LLVMValueRef Pair;
    LLVMValueRef Vertex1Ext;
    LLVMValueRef Vertex2Ext;
    LLVMValueRef Vertex2Shifted;
    LLVMValueRef Shift32;
    BOOLEAN UseHashMask;

    Params[0] = KeyType;
    Params[1] = Ctx->I32Ptr;
    FunctionType = LLVMFunctionType(Ctx->I64,
                                    Params,
                                    ARRAYSIZE(Params),
                                    FALSE);
    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    Key = LLVMGetParam(Function, 0);
    SetHashSeedPointers(Ctx, Function);

    if (KeyType == Ctx->I64) {
        Key32 = LLVMBuildTrunc(Ctx->Builder, Key, Ctx->I32, "key32");
    } else {
        Key32 = Key;
    }

    Seed1 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed1Pointer,
                           "seed1");
    Seed2 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed2Pointer,
                           "seed2");
    Seed3Byte1 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte1Pointer,
                                "seed3_b1");
    Seed3Byte2 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte2Pointer,
                                "seed3_b2");
    Seed3Byte3 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte3Pointer,
                                "seed3_b3");
    Seed3Byte4 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte4Pointer,
                                "seed3_b4");
    Seed4 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed4Pointer,
                           "seed4");
    Seed5 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed5Pointer,
                           "seed5");
    HashMask = LLVMBuildLoad2(Ctx->Builder,
                              Ctx->I32,
                              Ctx->HashMaskPointer,
                              "hash_mask");

    UseHashMask = FALSE;

#pragma warning(push)
#pragma warning(disable: 4061)
    switch (Ctx->HashFunctionId) {

        case PerfectHashHashMultiplyShiftRFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte2,
                                    "v2.shr");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftRMultiplyFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul1");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr1");
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Seed2,
                                   "v1.mul2");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed4,
                                   "v2.mul1");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte2,
                                    "v2.shr1");
            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Vertex2,
                                   Seed5,
                                   "v2.mul2");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftR2FunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul1");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr1");
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Seed2,
                                   "v1.mul2");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte2,
                                    "v1.shr2");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed4,
                                   "v2.mul1");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte3,
                                    "v2.shr1");
            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Vertex2,
                                   Seed5,
                                   "v2.mul2");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte4,
                                    "v2.shr2");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftRXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte1,
                                    "v2.shr");
            break;

        case PerfectHashHashMultiplyShiftLRFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul");
            Vertex1 = LLVMBuildShl(Ctx->Builder,
                                   Vertex1,
                                   Seed3Byte1,
                                   "v1.shl");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte2,
                                    "v2.shr");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMulshrolate1RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Seed3Byte2);
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte1,
                                    "v2.shr");
            break;

        case PerfectHashHashMulshrolate2RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Seed3Byte2);
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = BuildRotateRight32(Ctx->Builder,
                                         Vertex2,
                                         Seed3Byte3);
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte1,
                                    "v2.shr");
            break;

        case PerfectHashHashMulshrolate3RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul1");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Seed3Byte2);
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Seed4,
                                   "v1.mul2");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = BuildRotateRight32(Ctx->Builder,
                                         Vertex2,
                                         Seed3Byte3);
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte1,
                                    "v2.shr");
            break;

        case PerfectHashHashMulshrolate4RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul1");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Seed3Byte2);
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Seed4,
                                   "v1.mul2");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul1");
            Vertex2 = BuildRotateRight32(Ctx->Builder,
                                         Vertex2,
                                         Seed3Byte3);
            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Vertex2,
                                   Seed5,
                                   "v2.mul2");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte1,
                                    "v2.shr");
            break;

        default:
            return NULL;
    }
#pragma warning(pop)

    if (UseHashMask) {
        Vertex1 = LLVMBuildAnd(Ctx->Builder,
                               Vertex1,
                               HashMask,
                               "masked_low");
        Vertex2 = LLVMBuildAnd(Ctx->Builder,
                               Vertex2,
                               HashMask,
                               "masked_high");
    }

    Vertex1Ext = LLVMBuildZExt(Ctx->Builder, Vertex1, Ctx->I64, "v1_64");
    Vertex2Ext = LLVMBuildZExt(Ctx->Builder, Vertex2, Ctx->I64, "v2_64");
    Shift32 = LLVMConstInt(Ctx->I64, 32, FALSE);
    Vertex2Shifted = LLVMBuildShl(Ctx->Builder,
                                  Vertex2Ext,
                                  Shift32,
                                  "v2_shl");
    Pair = LLVMBuildOr(Ctx->Builder,
                       Vertex1Ext,
                       Vertex2Shifted,
                       "pair");

    LLVMBuildRet(Ctx->Builder, Pair);

    return Function;
}

static
LLVMValueRef
BuildChm01HashGroupFunction(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ LLVMValueRef HashFunction,
    _In_ LLVMTypeRef HashFunctionType,
    _In_ ULONG Lanes
    )
{
    LLVMTypeRef FunctionType;
    LLVMTypeRef Params[3];
    LLVMTypeRef I64Ptr;
    LLVMValueRef Function;
    LLVMValueRef KeysPtr;
    LLVMValueRef PairsPtr;
    LLVMValueRef KeyPtr;
    LLVMValueRef PairPtr;
    LLVMValueRef Key;
    LLVMValueRef Args[2];
    LLVMValueRef Pair;
    LLVMValueRef LaneConst;
    ULONG Index;

    if (Lanes != 4 && Lanes != 8 && Lanes != 16) {
        return NULL;
    }

    I64Ptr = LLVMPointerType(Ctx->I64, 0);
    Params[0] = Ctx->I32Ptr;
    Params[1] = I64Ptr;
    Params[2] = Ctx->I32Ptr;

    FunctionType = LLVMFunctionType(LLVMVoidTypeInContext(Ctx->Context),
                                    Params,
                                    ARRAYSIZE(Params),
                                    FALSE);

    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    KeysPtr = LLVMGetParam(Function, 0);
    PairsPtr = LLVMGetParam(Function, 1);
    Args[1] = LLVMGetParam(Function, 2);

    for (Index = 0; Index < Lanes; Index++) {
        LaneConst = LLVMConstInt(Ctx->I64, Index, FALSE);

        KeyPtr = LLVMBuildInBoundsGEP2(Ctx->Builder,
                                       Ctx->I32,
                                       KeysPtr,
                                       &LaneConst,
                                       1,
                                       "key_ptr");
        Key = LLVMBuildLoad2(Ctx->Builder, Ctx->I32, KeyPtr, "key");
        Args[0] = Key;
        Pair = LLVMBuildCall2(Ctx->Builder,
                              HashFunctionType,
                              HashFunction,
                              Args,
                              ARRAYSIZE(Args),
                              "pair");
        PairPtr = LLVMBuildInBoundsGEP2(Ctx->Builder,
                                        Ctx->I64,
                                        PairsPtr,
                                        &LaneConst,
                                        1,
                                        "pair_ptr");
        LLVMBuildStore(Ctx->Builder, Pair, PairPtr);
    }

    LLVMBuildRetVoid(Ctx->Builder);

    return Function;
}

static
LLVMValueRef
BuildChm01HashVectorFunction(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ ULONG Lanes
    )
{
    LLVMTypeRef FunctionType;
    LLVMTypeRef VecType;
    LLVMTypeRef Params[3];
    LLVMTypeRef I64Ptr;
    LLVMValueRef Function;
    LLVMValueRef KeysPtr;
    LLVMValueRef PairsPtr;
    LLVMValueRef KeyVec;
    LLVMValueRef KeyPtr;
    LLVMValueRef Key;
    LLVMValueRef Seed1;
    LLVMValueRef Seed2;
    LLVMValueRef Seed3Byte1;
    LLVMValueRef Seed3Byte2;
    LLVMValueRef Seed3Byte3;
    LLVMValueRef Seed3Byte4;
    LLVMValueRef Seed4;
    LLVMValueRef Seed5;
    LLVMValueRef HashMask;
    LLVMValueRef Seed1Vec;
    LLVMValueRef Seed2Vec;
    LLVMValueRef Seed3Byte1Vec;
    LLVMValueRef Seed3Byte2Vec;
    LLVMValueRef Seed3Byte3Vec;
    LLVMValueRef Seed3Byte4Vec;
    LLVMValueRef Seed4Vec;
    LLVMValueRef Seed5Vec;
    LLVMValueRef HashMaskVec;
    LLVMValueRef Vertex1Vec;
    LLVMValueRef Vertex2Vec;
    LLVMValueRef Vertex1;
    LLVMValueRef Vertex2;
    LLVMValueRef Vertex1Ext;
    LLVMValueRef Vertex2Ext;
    LLVMValueRef Vertex2Shifted;
    LLVMValueRef Pair;
    LLVMValueRef Shift32;
    LLVMValueRef PairPtr;
    LLVMValueRef LaneConst;
    BOOLEAN UseHashMask;
    ULONG IndexLane;

    if (Lanes != 4 && Lanes != 8 && Lanes != 16) {
        return NULL;
    }

    I64Ptr = LLVMPointerType(Ctx->I64, 0);
    Params[0] = Ctx->I32Ptr;
    Params[1] = I64Ptr;
    Params[2] = Ctx->I32Ptr;

    FunctionType = LLVMFunctionType(LLVMVoidTypeInContext(Ctx->Context),
                                    Params,
                                    ARRAYSIZE(Params),
                                    FALSE);

    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    KeysPtr = LLVMGetParam(Function, 0);
    PairsPtr = LLVMGetParam(Function, 1);
    SetHashSeedPointers(Ctx, Function);

    VecType = LLVMVectorType(Ctx->I32, Lanes);
    KeyVec = LLVMGetUndef(VecType);

    for (IndexLane = 0; IndexLane < Lanes; IndexLane++) {
        LaneConst = LLVMConstInt(Ctx->I64, IndexLane, FALSE);
        KeyPtr = LLVMBuildInBoundsGEP2(Ctx->Builder,
                                       Ctx->I32,
                                       KeysPtr,
                                       &LaneConst,
                                       1,
                                       "key_ptr");
        Key = LLVMBuildLoad2(Ctx->Builder, Ctx->I32, KeyPtr, "key");
        LaneConst = LLVMConstInt(Ctx->I32, IndexLane, FALSE);
        KeyVec = LLVMBuildInsertElement(Ctx->Builder,
                                        KeyVec,
                                        Key,
                                        LaneConst,
                                        "key_lane");
    }

    Seed1 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed1Pointer,
                           "seed1");
    Seed2 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed2Pointer,
                           "seed2");
    Seed3Byte1 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte1Pointer,
                                "seed3_b1");
    Seed3Byte2 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte2Pointer,
                                "seed3_b2");
    Seed3Byte3 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte3Pointer,
                                "seed3_b3");
    Seed3Byte4 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte4Pointer,
                                "seed3_b4");
    Seed4 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed4Pointer,
                           "seed4");
    Seed5 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed5Pointer,
                           "seed5");
    HashMask = LLVMBuildLoad2(Ctx->Builder,
                              Ctx->I32,
                              Ctx->HashMaskPointer,
                              "hash_mask");

    Seed1Vec = BuildSplatVectorValue(Ctx, VecType, Seed1, Lanes);
    Seed2Vec = BuildSplatVectorValue(Ctx, VecType, Seed2, Lanes);
    Seed3Byte1Vec = BuildSplatVectorValue(Ctx, VecType, Seed3Byte1, Lanes);
    Seed3Byte2Vec = BuildSplatVectorValue(Ctx, VecType, Seed3Byte2, Lanes);
    Seed3Byte3Vec = BuildSplatVectorValue(Ctx, VecType, Seed3Byte3, Lanes);
    Seed3Byte4Vec = BuildSplatVectorValue(Ctx, VecType, Seed3Byte4, Lanes);
    Seed4Vec = BuildSplatVectorValue(Ctx, VecType, Seed4, Lanes);
    Seed5Vec = BuildSplatVectorValue(Ctx, VecType, Seed5, Lanes);
    HashMaskVec = BuildSplatVectorValue(Ctx, VecType, HashMask, Lanes);

    UseHashMask = FALSE;

#pragma warning(push)
#pragma warning(disable: 4061)
    switch (Ctx->HashFunctionId) {

        case PerfectHashHashMultiplyShiftRFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte2Vec,
                                       "v2.shr");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftRMultiplyFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr1");
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed2Vec,
                                      "v1.mul2");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed4Vec,
                                      "v2.mul1");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte2Vec,
                                       "v2.shr1");
            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex2Vec,
                                      Seed5Vec,
                                      "v2.mul2");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftR2FunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr1");
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed2Vec,
                                      "v1.mul2");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte2Vec,
                                       "v1.shr2");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed4Vec,
                                      "v2.mul1");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte3Vec,
                                       "v2.shr1");
            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex2Vec,
                                      Seed5Vec,
                                      "v2.mul2");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte4Vec,
                                       "v2.shr2");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftRXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMultiplyShiftLRFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = LLVMBuildShl(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed3Byte1Vec,
                                      "v1.shl");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte2Vec,
                                       "v2.shr");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMulshrolate1RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMulshrolate2RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex2Vec,
                                            Seed3Byte3Vec);
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMulshrolate3RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed4Vec,
                                      "v1.mul2");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex2Vec,
                                            Seed3Byte3Vec);
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMulshrolate4RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed4Vec,
                                      "v1.mul2");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul1");
            Vertex2Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex2Vec,
                                            Seed3Byte3Vec);
            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex2Vec,
                                      Seed5Vec,
                                      "v2.mul2");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        default:
            return NULL;
    }
#pragma warning(pop)

    if (UseHashMask) {
        Vertex1Vec = LLVMBuildAnd(Ctx->Builder,
                                  Vertex1Vec,
                                  HashMaskVec,
                                  "masked_low");
        Vertex2Vec = LLVMBuildAnd(Ctx->Builder,
                                  Vertex2Vec,
                                  HashMaskVec,
                                  "masked_high");
    }

    Shift32 = LLVMConstInt(Ctx->I64, 32, FALSE);

    for (IndexLane = 0; IndexLane < Lanes; IndexLane++) {
        LaneConst = LLVMConstInt(Ctx->I32, IndexLane, FALSE);
        Vertex1 = LLVMBuildExtractElement(Ctx->Builder,
                                          Vertex1Vec,
                                          LaneConst,
                                          "v1_lane");
        Vertex2 = LLVMBuildExtractElement(Ctx->Builder,
                                          Vertex2Vec,
                                          LaneConst,
                                          "v2_lane");

        Vertex1Ext = LLVMBuildZExt(Ctx->Builder,
                                   Vertex1,
                                   Ctx->I64,
                                   "v1_64");
        Vertex2Ext = LLVMBuildZExt(Ctx->Builder,
                                   Vertex2,
                                   Ctx->I64,
                                   "v2_64");
        Vertex2Shifted = LLVMBuildShl(Ctx->Builder,
                                      Vertex2Ext,
                                      Shift32,
                                      "v2_shl");
        Pair = LLVMBuildOr(Ctx->Builder,
                           Vertex1Ext,
                           Vertex2Shifted,
                           "pair");
        LaneConst = LLVMConstInt(Ctx->I64, IndexLane, FALSE);
        PairPtr = LLVMBuildInBoundsGEP2(Ctx->Builder,
                                        Ctx->I64,
                                        PairsPtr,
                                        &LaneConst,
                                        1,
                                        "pair_ptr");
        LLVMBuildStore(Ctx->Builder, Pair, PairPtr);
    }

    LLVMBuildRetVoid(Ctx->Builder);

    return Function;
}

static
LLVMValueRef
BuildChm01Hash16Function(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ LLVMTypeRef KeyType
    )
{
    LLVMTypeRef FunctionType;
    LLVMTypeRef Params[2];
    LLVMValueRef Function;
    LLVMValueRef Key;
    LLVMValueRef Key32;
    LLVMValueRef Seed1;
    LLVMValueRef Seed2;
    LLVMValueRef Seed3Byte1;
    LLVMValueRef Seed3Byte2;
    LLVMValueRef Seed3Byte3;
    LLVMValueRef Seed3Byte4;
    LLVMValueRef Seed4;
    LLVMValueRef Seed5;
    LLVMValueRef HashMask;
    LLVMValueRef Vertex1;
    LLVMValueRef Vertex2;
    LLVMValueRef Vertex1Trunc;
    LLVMValueRef Vertex2Trunc;
    LLVMValueRef Vertex1Ext;
    LLVMValueRef Vertex2Ext;
    LLVMValueRef Vertex2Shifted;
    LLVMValueRef Pair;
    LLVMValueRef Shift16;
    BOOLEAN UseHashMask;

    Params[0] = KeyType;
    Params[1] = Ctx->I32Ptr;
    FunctionType = LLVMFunctionType(Ctx->I32,
                                    Params,
                                    ARRAYSIZE(Params),
                                    FALSE);
    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    Key = LLVMGetParam(Function, 0);
    SetHashSeedPointers(Ctx, Function);

    if (KeyType == Ctx->I64) {
        Key32 = LLVMBuildTrunc(Ctx->Builder, Key, Ctx->I32, "key32");
    } else {
        Key32 = Key;
    }

    Seed1 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed1Pointer,
                           "seed1");
    Seed2 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed2Pointer,
                           "seed2");
    Seed3Byte1 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte1Pointer,
                                "seed3_b1");
    Seed3Byte2 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte2Pointer,
                                "seed3_b2");
    Seed3Byte3 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte3Pointer,
                                "seed3_b3");
    Seed3Byte4 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte4Pointer,
                                "seed3_b4");
    Seed4 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed4Pointer,
                           "seed4");
    Seed5 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed5Pointer,
                           "seed5");
    HashMask = LLVMBuildLoad2(Ctx->Builder,
                              Ctx->I32,
                              Ctx->HashMaskPointer,
                              "hash_mask");

    UseHashMask = FALSE;

#pragma warning(push)
#pragma warning(disable: 4061)
    switch (Ctx->HashFunctionId) {

        case PerfectHashHashMultiplyShiftRFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte2,
                                    "v2.shr");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftRMultiplyFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul1");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr1");
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Seed2,
                                   "v1.mul2");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed4,
                                   "v2.mul1");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte2,
                                    "v2.shr1");
            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Vertex2,
                                   Seed5,
                                   "v2.mul2");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftR2FunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul1");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr1");
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Seed2,
                                   "v1.mul2");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte2,
                                    "v1.shr2");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed4,
                                   "v2.mul1");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte3,
                                    "v2.shr1");
            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Vertex2,
                                   Seed5,
                                   "v2.mul2");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte4,
                                    "v2.shr2");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftRXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte1,
                                    "v2.shr");
            break;

        case PerfectHashHashMultiplyShiftLRFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul");
            Vertex1 = LLVMBuildShl(Ctx->Builder,
                                   Vertex1,
                                   Seed3Byte1,
                                   "v1.shl");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte2,
                                    "v2.shr");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMulshrolate1RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Seed3Byte2);
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte1,
                                    "v2.shr");
            break;

        case PerfectHashHashMulshrolate2RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Seed3Byte2);
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = BuildRotateRight32(Ctx->Builder,
                                         Vertex2,
                                         Seed3Byte3);
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte1,
                                    "v2.shr");
            break;

        case PerfectHashHashMulshrolate3RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul1");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Seed3Byte2);
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Seed4,
                                   "v1.mul2");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul");
            Vertex2 = BuildRotateRight32(Ctx->Builder,
                                         Vertex2,
                                         Seed3Byte3);
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte1,
                                    "v2.shr");
            break;

        case PerfectHashHashMulshrolate4RXFunctionId:
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed1,
                                   "v1.mul1");
            Vertex1 = BuildRotateRight32(Ctx->Builder,
                                         Vertex1,
                                         Seed3Byte2);
            Vertex1 = LLVMBuildMul(Ctx->Builder,
                                   Vertex1,
                                   Seed4,
                                   "v1.mul2");
            Vertex1 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex1,
                                    Seed3Byte1,
                                    "v1.shr");

            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Key32,
                                   Seed2,
                                   "v2.mul1");
            Vertex2 = BuildRotateRight32(Ctx->Builder,
                                         Vertex2,
                                         Seed3Byte3);
            Vertex2 = LLVMBuildMul(Ctx->Builder,
                                   Vertex2,
                                   Seed5,
                                   "v2.mul2");
            Vertex2 = LLVMBuildLShr(Ctx->Builder,
                                    Vertex2,
                                    Seed3Byte1,
                                    "v2.shr");
            break;

        default:
            return NULL;
    }
#pragma warning(pop)

    if (UseHashMask) {
        Vertex1 = LLVMBuildAnd(Ctx->Builder,
                               Vertex1,
                               HashMask,
                               "masked_low");
        Vertex2 = LLVMBuildAnd(Ctx->Builder,
                               Vertex2,
                               HashMask,
                               "masked_high");
    }

    Vertex1Trunc = LLVMBuildTrunc(Ctx->Builder,
                                  Vertex1,
                                  Ctx->I16,
                                  "v1_16");
    Vertex2Trunc = LLVMBuildTrunc(Ctx->Builder,
                                  Vertex2,
                                  Ctx->I16,
                                  "v2_16");
    Vertex1Ext = LLVMBuildZExt(Ctx->Builder,
                               Vertex1Trunc,
                               Ctx->I32,
                               "v1_32");
    Vertex2Ext = LLVMBuildZExt(Ctx->Builder,
                               Vertex2Trunc,
                               Ctx->I32,
                               "v2_32");
    Shift16 = LLVMConstInt(Ctx->I32, 16, FALSE);
    Vertex2Shifted = LLVMBuildShl(Ctx->Builder,
                                  Vertex2Ext,
                                  Shift16,
                                  "v2_shl");
    Pair = LLVMBuildOr(Ctx->Builder,
                       Vertex1Ext,
                       Vertex2Shifted,
                       "pair");

    LLVMBuildRet(Ctx->Builder, Pair);

    return Function;
}

static
LLVMValueRef
BuildChm01Hash16GroupFunction(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ LLVMValueRef HashFunction,
    _In_ LLVMTypeRef HashFunctionType,
    _In_ ULONG Lanes
    )
{
    LLVMTypeRef FunctionType;
    LLVMTypeRef Params[3];
    LLVMValueRef Function;
    LLVMValueRef KeysPtr;
    LLVMValueRef PairsPtr;
    LLVMValueRef KeyPtr;
    LLVMValueRef PairPtr;
    LLVMValueRef Key;
    LLVMValueRef Args[2];
    LLVMValueRef Pair;
    LLVMValueRef LaneConst;
    ULONG Index;

    if (Lanes != 4 && Lanes != 8 && Lanes != 16) {
        return NULL;
    }

    Params[0] = Ctx->I32Ptr;
    Params[1] = Ctx->I32Ptr;
    Params[2] = Ctx->I32Ptr;

    FunctionType = LLVMFunctionType(LLVMVoidTypeInContext(Ctx->Context),
                                    Params,
                                    ARRAYSIZE(Params),
                                    FALSE);

    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    KeysPtr = LLVMGetParam(Function, 0);
    PairsPtr = LLVMGetParam(Function, 1);
    Args[1] = LLVMGetParam(Function, 2);

    for (Index = 0; Index < Lanes; Index++) {
        LaneConst = LLVMConstInt(Ctx->I64, Index, FALSE);

        KeyPtr = LLVMBuildInBoundsGEP2(Ctx->Builder,
                                       Ctx->I32,
                                       KeysPtr,
                                       &LaneConst,
                                       1,
                                       "key_ptr");
        Key = LLVMBuildLoad2(Ctx->Builder, Ctx->I32, KeyPtr, "key");
        Args[0] = Key;
        Pair = LLVMBuildCall2(Ctx->Builder,
                              HashFunctionType,
                              HashFunction,
                              Args,
                              ARRAYSIZE(Args),
                              "pair");
        PairPtr = LLVMBuildInBoundsGEP2(Ctx->Builder,
                                        Ctx->I32,
                                        PairsPtr,
                                        &LaneConst,
                                        1,
                                        "pair_ptr");
        LLVMBuildStore(Ctx->Builder, Pair, PairPtr);
    }

    LLVMBuildRetVoid(Ctx->Builder);

    return Function;
}

static
LLVMValueRef
BuildChm01Hash16VectorFunction(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ ULONG Lanes
    )
{
    LLVMTypeRef FunctionType;
    LLVMTypeRef VecType;
    LLVMTypeRef Params[3];
    LLVMValueRef Function;
    LLVMValueRef KeysPtr;
    LLVMValueRef PairsPtr;
    LLVMValueRef KeyVec;
    LLVMValueRef KeyPtr;
    LLVMValueRef Key;
    LLVMValueRef Seed1;
    LLVMValueRef Seed2;
    LLVMValueRef Seed3Byte1;
    LLVMValueRef Seed3Byte2;
    LLVMValueRef Seed3Byte3;
    LLVMValueRef Seed3Byte4;
    LLVMValueRef Seed4;
    LLVMValueRef Seed5;
    LLVMValueRef HashMask;
    LLVMValueRef Seed1Vec;
    LLVMValueRef Seed2Vec;
    LLVMValueRef Seed3Byte1Vec;
    LLVMValueRef Seed3Byte2Vec;
    LLVMValueRef Seed3Byte3Vec;
    LLVMValueRef Seed3Byte4Vec;
    LLVMValueRef Seed4Vec;
    LLVMValueRef Seed5Vec;
    LLVMValueRef HashMaskVec;
    LLVMValueRef Vertex1Vec;
    LLVMValueRef Vertex2Vec;
    LLVMValueRef Vertex1;
    LLVMValueRef Vertex2;
    LLVMValueRef Vertex1Trunc;
    LLVMValueRef Vertex2Trunc;
    LLVMValueRef Vertex1Ext;
    LLVMValueRef Vertex2Ext;
    LLVMValueRef Vertex2Shifted;
    LLVMValueRef Pair;
    LLVMValueRef Shift16;
    LLVMValueRef PairPtr;
    LLVMValueRef LaneConst;
    BOOLEAN UseHashMask;
    ULONG IndexLane;

    if (Lanes != 4 && Lanes != 8 && Lanes != 16) {
        return NULL;
    }

    Params[0] = Ctx->I32Ptr;
    Params[1] = Ctx->I32Ptr;
    Params[2] = Ctx->I32Ptr;

    FunctionType = LLVMFunctionType(LLVMVoidTypeInContext(Ctx->Context),
                                    Params,
                                    ARRAYSIZE(Params),
                                    FALSE);

    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    KeysPtr = LLVMGetParam(Function, 0);
    PairsPtr = LLVMGetParam(Function, 1);
    SetHashSeedPointers(Ctx, Function);

    VecType = LLVMVectorType(Ctx->I32, Lanes);
    KeyVec = LLVMGetUndef(VecType);

    for (IndexLane = 0; IndexLane < Lanes; IndexLane++) {
        LaneConst = LLVMConstInt(Ctx->I64, IndexLane, FALSE);
        KeyPtr = LLVMBuildInBoundsGEP2(Ctx->Builder,
                                       Ctx->I32,
                                       KeysPtr,
                                       &LaneConst,
                                       1,
                                       "key_ptr");
        Key = LLVMBuildLoad2(Ctx->Builder, Ctx->I32, KeyPtr, "key");
        LaneConst = LLVMConstInt(Ctx->I32, IndexLane, FALSE);
        KeyVec = LLVMBuildInsertElement(Ctx->Builder,
                                        KeyVec,
                                        Key,
                                        LaneConst,
                                        "key_lane");
    }

    Seed1 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed1Pointer,
                           "seed1");
    Seed2 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed2Pointer,
                           "seed2");
    Seed3Byte1 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte1Pointer,
                                "seed3_b1");
    Seed3Byte2 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte2Pointer,
                                "seed3_b2");
    Seed3Byte3 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte3Pointer,
                                "seed3_b3");
    Seed3Byte4 = LLVMBuildLoad2(Ctx->Builder,
                                Ctx->I32,
                                Ctx->Seed3Byte4Pointer,
                                "seed3_b4");
    Seed4 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed4Pointer,
                           "seed4");
    Seed5 = LLVMBuildLoad2(Ctx->Builder,
                           Ctx->I32,
                           Ctx->Seed5Pointer,
                           "seed5");
    HashMask = LLVMBuildLoad2(Ctx->Builder,
                              Ctx->I32,
                              Ctx->HashMaskPointer,
                              "hash_mask");

    Seed1Vec = BuildSplatVectorValue(Ctx, VecType, Seed1, Lanes);
    Seed2Vec = BuildSplatVectorValue(Ctx, VecType, Seed2, Lanes);
    Seed3Byte1Vec = BuildSplatVectorValue(Ctx, VecType, Seed3Byte1, Lanes);
    Seed3Byte2Vec = BuildSplatVectorValue(Ctx, VecType, Seed3Byte2, Lanes);
    Seed3Byte3Vec = BuildSplatVectorValue(Ctx, VecType, Seed3Byte3, Lanes);
    Seed3Byte4Vec = BuildSplatVectorValue(Ctx, VecType, Seed3Byte4, Lanes);
    Seed4Vec = BuildSplatVectorValue(Ctx, VecType, Seed4, Lanes);
    Seed5Vec = BuildSplatVectorValue(Ctx, VecType, Seed5, Lanes);
    HashMaskVec = BuildSplatVectorValue(Ctx, VecType, HashMask, Lanes);

    UseHashMask = FALSE;

#pragma warning(push)
#pragma warning(disable: 4061)
    switch (Ctx->HashFunctionId) {

        case PerfectHashHashMultiplyShiftRFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte2Vec,
                                       "v2.shr");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftRMultiplyFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr1");
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed2Vec,
                                      "v1.mul2");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed4Vec,
                                      "v2.mul1");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte2Vec,
                                       "v2.shr1");
            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex2Vec,
                                      Seed5Vec,
                                      "v2.mul2");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftR2FunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr1");
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed2Vec,
                                      "v1.mul2");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte2Vec,
                                       "v1.shr2");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed4Vec,
                                      "v2.mul1");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte3Vec,
                                       "v2.shr1");
            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex2Vec,
                                      Seed5Vec,
                                      "v2.mul2");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte4Vec,
                                       "v2.shr2");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftRXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMultiplyShiftLRFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = LLVMBuildShl(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed3Byte1Vec,
                                      "v1.shl");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte2Vec,
                                       "v2.shr");
            UseHashMask = TRUE;
            break;

        case PerfectHashHashMulshrolate1RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMulshrolate2RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex2Vec,
                                            Seed3Byte3Vec);
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMulshrolate3RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed4Vec,
                                      "v1.mul2");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex2Vec,
                                            Seed3Byte3Vec);
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMulshrolate4RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed4Vec,
                                      "v1.mul2");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul1");
            Vertex2Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex2Vec,
                                            Seed3Byte3Vec);
            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex2Vec,
                                      Seed5Vec,
                                      "v2.mul2");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        default:
            return NULL;
    }
#pragma warning(pop)

    if (UseHashMask) {
        Vertex1Vec = LLVMBuildAnd(Ctx->Builder,
                                  Vertex1Vec,
                                  HashMaskVec,
                                  "masked_low");
        Vertex2Vec = LLVMBuildAnd(Ctx->Builder,
                                  Vertex2Vec,
                                  HashMaskVec,
                                  "masked_high");
    }

    Shift16 = LLVMConstInt(Ctx->I32, 16, FALSE);

    for (IndexLane = 0; IndexLane < Lanes; IndexLane++) {
        LaneConst = LLVMConstInt(Ctx->I32, IndexLane, FALSE);
        Vertex1 = LLVMBuildExtractElement(Ctx->Builder,
                                          Vertex1Vec,
                                          LaneConst,
                                          "v1_lane");
        Vertex2 = LLVMBuildExtractElement(Ctx->Builder,
                                          Vertex2Vec,
                                          LaneConst,
                                          "v2_lane");

        Vertex1Trunc = LLVMBuildTrunc(Ctx->Builder,
                                      Vertex1,
                                      Ctx->I16,
                                      "v1_16");
        Vertex2Trunc = LLVMBuildTrunc(Ctx->Builder,
                                      Vertex2,
                                      Ctx->I16,
                                      "v2_16");
        Vertex1Ext = LLVMBuildZExt(Ctx->Builder,
                                   Vertex1Trunc,
                                   Ctx->I32,
                                   "v1_32");
        Vertex2Ext = LLVMBuildZExt(Ctx->Builder,
                                   Vertex2Trunc,
                                   Ctx->I32,
                                   "v2_32");
        Vertex2Shifted = LLVMBuildShl(Ctx->Builder,
                                      Vertex2Ext,
                                      Shift16,
                                      "v2_shl");
        Pair = LLVMBuildOr(Ctx->Builder,
                           Vertex1Ext,
                           Vertex2Shifted,
                           "pair");
        LaneConst = LLVMConstInt(Ctx->I64, IndexLane, FALSE);
        PairPtr = LLVMBuildInBoundsGEP2(Ctx->Builder,
                                        Ctx->I32,
                                        PairsPtr,
                                        &LaneConst,
                                        1,
                                        "pair_ptr");
        LLVMBuildStore(Ctx->Builder, Pair, PairPtr);
    }

    LLVMBuildRetVoid(Ctx->Builder);

    return Function;
}

static
LLVMValueRef
BuildChm01Index2Function(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ LLVMValueRef IndexFunction,
    _In_ LLVMTypeRef IndexFunctionType,
    _In_ LLVMTypeRef KeyType
    )
{
    LLVMTypeRef FunctionType;
    LLVMTypeRef Params[4];
    LLVMValueRef Function;
    LLVMValueRef Key1;
    LLVMValueRef Key2;
    LLVMValueRef Index1Ptr;
    LLVMValueRef Index2Ptr;
    LLVMValueRef Index1;
    LLVMValueRef Index2;

    Params[0] = KeyType;
    Params[1] = KeyType;
    Params[2] = Ctx->I32Ptr;
    Params[3] = Ctx->I32Ptr;

    FunctionType = LLVMFunctionType(LLVMVoidTypeInContext(Ctx->Context),
                                    Params,
                                    ARRAYSIZE(Params),
                                    FALSE);

    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    Key1 = LLVMGetParam(Function, 0);
    Key2 = LLVMGetParam(Function, 1);
    Index1Ptr = LLVMGetParam(Function, 2);
    Index2Ptr = LLVMGetParam(Function, 3);

    Index1 = LLVMBuildCall2(Ctx->Builder,
                            IndexFunctionType,
                            IndexFunction,
                            &Key1,
                            1,
                            "index1");

    Index2 = LLVMBuildCall2(Ctx->Builder,
                            IndexFunctionType,
                            IndexFunction,
                            &Key2,
                            1,
                            "index2");

    LLVMBuildStore(Ctx->Builder, Index1, Index1Ptr);
    LLVMBuildStore(Ctx->Builder, Index2, Index2Ptr);
    LLVMBuildRetVoid(Ctx->Builder);

    return Function;
}

static
LLVMValueRef
BuildChm01IndexVectorFunction(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ LLVMTypeRef KeyType,
    _In_opt_ LLVMValueRef DownsizeFunction,
    _In_ ULONG Lanes
    )
{
    LLVMTypeRef FunctionType;
    LLVMTypeRef VecType;
    LLVMTypeRef Params[PH_JIT_VECTOR_MAX_LANES * 2];
    LLVMValueRef Function;
    LLVMValueRef KeyParams[PH_JIT_VECTOR_MAX_LANES];
    LLVMValueRef IndexPtrs[PH_JIT_VECTOR_MAX_LANES];
    LLVMValueRef KeyVec;
    LLVMValueRef Seed1Vec;
    LLVMValueRef Seed2Vec;
    LLVMValueRef Seed3Byte1Vec;
    LLVMValueRef Seed3Byte2Vec;
    LLVMValueRef Seed3Byte3Vec;
    LLVMValueRef Seed3Byte4Vec;
    LLVMValueRef Seed4Vec;
    LLVMValueRef Seed5Vec;
    LLVMValueRef HashMaskVec;
    LLVMValueRef Vertex1Vec;
    LLVMValueRef Vertex2Vec;
    LLVMValueRef IndexVec1;
    LLVMValueRef IndexVec2;
    LLVMValueRef LaneConst;
    LLVMValueRef Key;
    LLVMValueRef Key32;
    LLVMValueRef Index1;
    LLVMValueRef Index2;
    LLVMValueRef Vertex1;
    LLVMValueRef Vertex2;
    LLVMValueRef Index;
    BOOLEAN UseHashMask;
    ULONG IndexLane;

    if (Lanes != 2 && Lanes != 4 && Lanes != 8 && Lanes != 16) {
        return NULL;
    }

    for (IndexLane = 0; IndexLane < Lanes; IndexLane++) {
        Params[IndexLane] = KeyType;
    }
    for (IndexLane = 0; IndexLane < Lanes; IndexLane++) {
        Params[Lanes + IndexLane] = Ctx->I32Ptr;
    }

    FunctionType = LLVMFunctionType(LLVMVoidTypeInContext(Ctx->Context),
                                    Params,
                                    Lanes * 2,
                                    FALSE);

    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    for (IndexLane = 0; IndexLane < Lanes; IndexLane++) {
        KeyParams[IndexLane] = LLVMGetParam(Function, IndexLane);
        IndexPtrs[IndexLane] = LLVMGetParam(Function, Lanes + IndexLane);
    }

    VecType = LLVMVectorType(Ctx->I32, Lanes);
    KeyVec = LLVMGetUndef(VecType);

    for (IndexLane = 0; IndexLane < Lanes; IndexLane++) {
        Key = KeyParams[IndexLane];

        if (KeyType == Ctx->I64) {
            if (DownsizeFunction) {
                LLVMTypeRef DownsizeType;
                DownsizeType = LLVMFunctionType(Ctx->I32, &Ctx->I64, 1, FALSE);
                Key32 = LLVMBuildCall2(Ctx->Builder,
                                       DownsizeType,
                                       DownsizeFunction,
                                       &Key,
                                       1,
                                       "key_downsized");
            } else {
                Key32 = LLVMBuildTrunc(Ctx->Builder,
                                       Key,
                                       Ctx->I32,
                                       "key32");
            }
        } else {
            Key32 = Key;
        }

        LaneConst = LLVMConstInt(Ctx->I32, IndexLane, FALSE);
        KeyVec = LLVMBuildInsertElement(Ctx->Builder,
                                        KeyVec,
                                        Key32,
                                        LaneConst,
                                        "key_lane");
    }

    Seed1Vec = BuildSplatVectorConstant(VecType, Ctx->Seed1Const, Lanes);
    Seed2Vec = BuildSplatVectorConstant(VecType, Ctx->Seed2Const, Lanes);
    Seed3Byte1Vec = BuildSplatVectorConstant(VecType,
                                             Ctx->Seed3Byte1Const,
                                             Lanes);
    Seed3Byte2Vec = BuildSplatVectorConstant(VecType,
                                             Ctx->Seed3Byte2Const,
                                             Lanes);
    Seed3Byte3Vec = BuildSplatVectorConstant(VecType,
                                             Ctx->Seed3Byte3Const,
                                             Lanes);
    Seed3Byte4Vec = BuildSplatVectorConstant(VecType,
                                             Ctx->Seed3Byte4Const,
                                             Lanes);
    Seed4Vec = BuildSplatVectorConstant(VecType, Ctx->Seed4Const, Lanes);
    Seed5Vec = BuildSplatVectorConstant(VecType, Ctx->Seed5Const, Lanes);
    HashMaskVec = BuildSplatVectorConstant(VecType,
                                           Ctx->HashMaskConst,
                                           Lanes);

    UseHashMask = FALSE;

#pragma warning(push)
#pragma warning(disable: 4061)
    switch (Ctx->HashFunctionId) {

        case PerfectHashHashMultiplyShiftRFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte2Vec,
                                       "v2.shr");

            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftRMultiplyFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr1");
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed2Vec,
                                      "v1.mul2");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed4Vec,
                                      "v2.mul1");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte2Vec,
                                       "v2.shr1");
            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex2Vec,
                                      Seed5Vec,
                                      "v2.mul2");

            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftR2FunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr1");
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed2Vec,
                                      "v1.mul2");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte2Vec,
                                       "v1.shr2");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed4Vec,
                                      "v2.mul1");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte3Vec,
                                       "v2.shr1");
            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex2Vec,
                                      Seed5Vec,
                                      "v2.mul2");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte4Vec,
                                       "v2.shr2");

            UseHashMask = TRUE;
            break;

        case PerfectHashHashMultiplyShiftRXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMultiplyShiftLRFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = LLVMBuildShl(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed3Byte1Vec,
                                      "v1.shl");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte2Vec,
                                       "v2.shr");

            UseHashMask = TRUE;
            break;

        case PerfectHashHashMulshrolate1RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMulshrolate2RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex2Vec,
                                            Seed3Byte3Vec);
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMulshrolate3RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed4Vec,
                                      "v1.mul2");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul");
            Vertex2Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex2Vec,
                                            Seed3Byte3Vec);
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        case PerfectHashHashMulshrolate4RXFunctionId:
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed1Vec,
                                      "v1.mul1");
            Vertex1Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex1Vec,
                                            Seed3Byte2Vec);
            Vertex1Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex1Vec,
                                      Seed4Vec,
                                      "v1.mul2");
            Vertex1Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex1Vec,
                                       Seed3Byte1Vec,
                                       "v1.shr");

            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      KeyVec,
                                      Seed2Vec,
                                      "v2.mul1");
            Vertex2Vec = BuildRotateRight32(Ctx->Builder,
                                            Vertex2Vec,
                                            Seed3Byte3Vec);
            Vertex2Vec = LLVMBuildMul(Ctx->Builder,
                                      Vertex2Vec,
                                      Seed5Vec,
                                      "v2.mul2");
            Vertex2Vec = LLVMBuildLShr(Ctx->Builder,
                                       Vertex2Vec,
                                       Seed3Byte1Vec,
                                       "v2.shr");
            break;

        default:
            return NULL;
    }
#pragma warning(pop)

    if (UseHashMask) {
        IndexVec1 = LLVMBuildAnd(Ctx->Builder,
                                 Vertex1Vec,
                                 HashMaskVec,
                                 "masked_low");
        IndexVec2 = LLVMBuildAnd(Ctx->Builder,
                                 Vertex2Vec,
                                 HashMaskVec,
                                 "masked_high");
    } else {
        IndexVec1 = Vertex1Vec;
        IndexVec2 = Vertex2Vec;
    }

    for (IndexLane = 0; IndexLane < Lanes; IndexLane++) {
        LaneConst = LLVMConstInt(Ctx->I32, IndexLane, FALSE);
        Index1 = LLVMBuildExtractElement(Ctx->Builder,
                                         IndexVec1,
                                         LaneConst,
                                         "index1");
        Index2 = LLVMBuildExtractElement(Ctx->Builder,
                                         IndexVec2,
                                         LaneConst,
                                         "index2");

        Vertex1 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                              Ctx->TableElementType,
                                              Ctx->I64,
                                              Ctx->I32,
                                              Ctx->TableDataConst,
                                              Index1);

        Vertex2 = BuildTableDataLoadAndExtend(Ctx->Builder,
                                              Ctx->TableElementType,
                                              Ctx->I64,
                                              Ctx->I32,
                                              Ctx->TableDataConst,
                                              Index2);

        Index = LLVMBuildAdd(Ctx->Builder, Vertex1, Vertex2, "index_add");
        Index = LLVMBuildAnd(Ctx->Builder,
                             Index,
                             Ctx->IndexMaskConst,
                             "index_masked");
        LLVMBuildStore(Ctx->Builder, Index, IndexPtrs[IndexLane]);
    }

    LLVMBuildRetVoid(Ctx->Builder);

    return Function;
}

static
LLVMValueRef
BuildChm01Index4Function(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ LLVMValueRef IndexFunction,
    _In_ LLVMTypeRef IndexFunctionType,
    _In_ LLVMTypeRef KeyType
    )
{
    LLVMTypeRef FunctionType;
    LLVMTypeRef Params[8];
    LLVMValueRef Function;
    LLVMValueRef Key1;
    LLVMValueRef Key2;
    LLVMValueRef Key3;
    LLVMValueRef Key4;
    LLVMValueRef Index1Ptr;
    LLVMValueRef Index2Ptr;
    LLVMValueRef Index3Ptr;
    LLVMValueRef Index4Ptr;
    LLVMValueRef Index1;
    LLVMValueRef Index2;
    LLVMValueRef Index3;
    LLVMValueRef Index4;

    Params[0] = KeyType;
    Params[1] = KeyType;
    Params[2] = KeyType;
    Params[3] = KeyType;
    Params[4] = Ctx->I32Ptr;
    Params[5] = Ctx->I32Ptr;
    Params[6] = Ctx->I32Ptr;
    Params[7] = Ctx->I32Ptr;

    FunctionType = LLVMFunctionType(LLVMVoidTypeInContext(Ctx->Context),
                                    Params,
                                    ARRAYSIZE(Params),
                                    FALSE);

    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    Key1 = LLVMGetParam(Function, 0);
    Key2 = LLVMGetParam(Function, 1);
    Key3 = LLVMGetParam(Function, 2);
    Key4 = LLVMGetParam(Function, 3);
    Index1Ptr = LLVMGetParam(Function, 4);
    Index2Ptr = LLVMGetParam(Function, 5);
    Index3Ptr = LLVMGetParam(Function, 6);
    Index4Ptr = LLVMGetParam(Function, 7);

    Index1 = LLVMBuildCall2(Ctx->Builder,
                            IndexFunctionType,
                            IndexFunction,
                            &Key1,
                            1,
                            "index1");

    Index2 = LLVMBuildCall2(Ctx->Builder,
                            IndexFunctionType,
                            IndexFunction,
                            &Key2,
                            1,
                            "index2");

    Index3 = LLVMBuildCall2(Ctx->Builder,
                            IndexFunctionType,
                            IndexFunction,
                            &Key3,
                            1,
                            "index3");

    Index4 = LLVMBuildCall2(Ctx->Builder,
                            IndexFunctionType,
                            IndexFunction,
                            &Key4,
                            1,
                            "index4");

    LLVMBuildStore(Ctx->Builder, Index1, Index1Ptr);
    LLVMBuildStore(Ctx->Builder, Index2, Index2Ptr);
    LLVMBuildStore(Ctx->Builder, Index3, Index3Ptr);
    LLVMBuildStore(Ctx->Builder, Index4, Index4Ptr);
    LLVMBuildRetVoid(Ctx->Builder);

    return Function;
}

static
LLVMValueRef
BuildChm01Index8Function(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ LLVMValueRef IndexFunction,
    _In_ LLVMTypeRef IndexFunctionType,
    _In_ LLVMTypeRef KeyType
    )
{
    LLVMTypeRef FunctionType;
    LLVMTypeRef Params[16];
    LLVMValueRef Function;
    LLVMValueRef KeyParams[8];
    LLVMValueRef IndexPtrs[8];
    LLVMValueRef IndexValue;
    ULONG Index;

    for (Index = 0; Index < 8; Index++) {
        Params[Index] = KeyType;
    }
    for (Index = 0; Index < 8; Index++) {
        Params[8 + Index] = Ctx->I32Ptr;
    }

    FunctionType = LLVMFunctionType(LLVMVoidTypeInContext(Ctx->Context),
                                    Params,
                                    ARRAYSIZE(Params),
                                    FALSE);

    Function = LLVMAddFunction(Ctx->Module, Name, FunctionType);

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Function, "entry")
    );

    for (Index = 0; Index < 8; Index++) {
        KeyParams[Index] = LLVMGetParam(Function, Index);
        IndexPtrs[Index] = LLVMGetParam(Function, 8 + Index);
    }

    for (Index = 0; Index < 8; Index++) {
        IndexValue = LLVMBuildCall2(Ctx->Builder,
                                    IndexFunctionType,
                                    IndexFunction,
                                    &KeyParams[Index],
                                    1,
                                    "index");
        LLVMBuildStore(Ctx->Builder, IndexValue, IndexPtrs[Index]);
    }

    LLVMBuildRetVoid(Ctx->Builder);

    return Function;
}

_Must_inspect_result_
static
LLVMBool
CreateOptimizedMcjitEngine(
    _Out_ LLVMExecutionEngineRef *Engine,
    _Inout_ LLVMModuleRef *Module,
    _Outptr_result_maybenull_ char **ErrorMessage
    )
{
    struct LLVMMCJITCompilerOptions Options = { 0 };
    LLVMModuleRef OwnedModule = *Module;

    // OptLevel is the first field. LLVM supplies defaults for omitted fields
    // and takes ownership as soon as it accepts this options prefix, even if
    // it subsequently fails to create the engine.
    Options.OptLevel = 3;
    *Module = NULL;
    return LLVMCreateMCJITCompilerForModule(Engine,
                                            OwnedModule,
                                            &Options,
                                            sizeof(Options.OptLevel),
                                            ErrorMessage);
}

_Must_inspect_result_
static
HRESULT
CompileChm01IndexJit(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PPERFECT_HASH_TABLE_JIT Jit,
    _In_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG Seed3;
    ULONG Seed4;
    ULONG Seed5;
    ULONG HashMask;
    ULONG IndexMask;
    ULONG Seed3Byte1;
    ULONG Seed3Byte2;
    ULONG Seed3Byte3;
    ULONG Seed3Byte4;
    PVOID TableData;
    BOOLEAN UseAssigned16;
    BOOLEAN KeysDownsized;
    BOOLEAN CompileIndex64;
    BOOLEAN CompileIndex32x2;
    BOOLEAN CompileIndex32x4;
    BOOLEAN CompileIndex32x8;
    BOOLEAN CompileIndex32x16;
    BOOLEAN CompileIndex64x2;
    BOOLEAN CompileIndex64x4;
    BOOLEAN CompileIndex64x8;
    BOOLEAN CompileIndex64x16;
    BOOLEAN CompileVectorIndex32x2;
    BOOLEAN CompileVectorIndex32x4;
    BOOLEAN CompileVectorIndex32x8;
    BOOLEAN CompileVectorIndex32x16;
    BOOLEAN CompileVectorIndex64x2;
    BOOLEAN CompileVectorIndex64x4;
    BOOLEAN CompileVectorIndex64x8;
    HRESULT Result = S_OK;
    PTABLE_INFO_ON_DISK TableInfo;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    PPERFECT_HASH_KEYS Keys;
    PRTL Rtl;
    ULONGLONG DownsizeBitmap = 0;
    ULONGLONG DownsizeShiftedMask = 0;
    BYTE DownsizeTrailingZeros = 0;
    BOOLEAN DownsizeContiguous = FALSE;

    char *ErrorMessage = NULL;
    char *TargetTriple = NULL;
    char *DataLayout = NULL;
    char *HostCpuName = NULL;
    char *HostCpuFeatures = NULL;
    char *TargetCpu = NULL;
    char *TargetFeatures = NULL;
    char *ClampedFeatures = NULL;

    LLVMTargetRef Target = NULL;
    LLVMContextRef Context = NULL;
    LLVMModuleRef Module = NULL;
    LLVMBuilderRef Builder = NULL;
    LLVMExecutionEngineRef Engine = NULL;
    LLVMTargetMachineRef TargetMachine = NULL;
    LLVMTargetDataRef TargetData = NULL;

    CHM01_JIT_CONTEXT JitContext;
    LLVMValueRef DownsizeFunction = NULL;
    LLVMValueRef IndexFunction = NULL;
    LLVMValueRef Index64Function = NULL;
    LLVMTypeRef IndexFunctionType = NULL;
    LLVMTypeRef Index64FunctionType = NULL;
    PERFECT_HASH_JIT_MAX_ISA_ID JitMaxIsa;

    //
    // Initialize aliases.
    //

    TableInfo = Table->TableInfoOnDisk;
    HashFunctionId = Table->HashFunctionId;
    Keys = Table->Keys;
    Rtl = Table->Rtl;
    UseAssigned16 = (Table->State.UsingAssigned16 != FALSE);
    KeysDownsized = (TableInfo->OriginalKeySizeInBytes >
                     TableInfo->KeySizeInBytes);

    if (Keys) {
        KeysDownsized = KeysWereDownsized(Keys);
    }

    TableData = UseAssigned16 ? (PVOID)Table->Assigned16 :
                                (PVOID)Table->TableData;

    Seed1 = TableInfo->Seed1;
    Seed2 = TableInfo->Seed2;
    Seed3 = TableInfo->Seed3;
    Seed4 = TableInfo->Seed4;
    Seed5 = TableInfo->Seed5;
    HashMask = TableInfo->HashMask;
    IndexMask = TableInfo->IndexMask;

    Seed3Byte1 = (Seed3 & 0xff);
    Seed3Byte2 = ((Seed3 >> 8) & 0xff);
    Seed3Byte3 = ((Seed3 >> 16) & 0xff);
    Seed3Byte4 = ((Seed3 >> 24) & 0xff);

    CompileVectorIndex32x2 = (CompileFlags->JitVectorIndex32x2 != FALSE);
    CompileVectorIndex32x4 = (CompileFlags->JitVectorIndex32x4 != FALSE);
    CompileVectorIndex32x8 = (CompileFlags->JitVectorIndex32x8 != FALSE);
    CompileVectorIndex32x16 = (CompileFlags->JitIndex32x16 != FALSE);
    JitMaxIsa = (PERFECT_HASH_JIT_MAX_ISA_ID)CompileFlags->JitMaxIsa;
    CompileIndex32x2 = (CompileFlags->JitIndex32x2 != FALSE) ||
                       (CompileVectorIndex32x2 != FALSE);
    CompileIndex32x4 = (CompileFlags->JitIndex32x4 != FALSE) ||
                       (CompileVectorIndex32x4 != FALSE);
    CompileIndex32x8 = (CompileFlags->JitIndex32x8 != FALSE) ||
                       (CompileVectorIndex32x8 != FALSE);
    CompileIndex32x16 = (CompileFlags->JitIndex32x16 != FALSE);

    if (CompileFlags->JitIndex64 && !KeysDownsized) {
        return PH_E_NOT_IMPLEMENTED;
    }

    CompileIndex64 = (KeysDownsized != FALSE) &&
                     (CompileFlags->JitIndex64 != FALSE);
    CompileIndex64x2 = (CompileIndex64 && CompileIndex32x2);
    CompileIndex64x4 = (CompileIndex64 && CompileIndex32x4);
    CompileIndex64x8 = (CompileIndex64 && CompileIndex32x8);
    CompileIndex64x16 = (CompileIndex64 && CompileIndex32x16);
    CompileVectorIndex64x2 = (CompileIndex64 && CompileVectorIndex32x2);
    CompileVectorIndex64x4 = (CompileIndex64 && CompileVectorIndex32x4);
    CompileVectorIndex64x8 = (CompileIndex64 && CompileVectorIndex32x8);

    if (KeysDownsized) {
        ULONGLONG One;
        ULONGLONG Mask;
        ULONGLONG Shifted;
        ULONGLONG Leading;
        ULONGLONG Trailing;
        ULONGLONG PopCount;

        if (Keys) {
            DownsizeBitmap = Keys->DownsizeBitmap;
        } else if (Table->State.DownsizeMetadataValid) {
            DownsizeBitmap = Table->DownsizeBitmap;
        } else {
            return PH_E_NOT_IMPLEMENTED;
        }

        One = 1;
        Leading = Rtl->LeadingZeros64(DownsizeBitmap);
        Trailing = Rtl->TrailingZeros64(DownsizeBitmap);
        PopCount = Rtl->PopulationCount64(DownsizeBitmap);
        Mask = (One << (64 - Leading - Trailing)) - One;

        DownsizeTrailingZeros = (BYTE)Trailing;

        if (PopCount == 64) {
            DownsizeContiguous = TRUE;
        } else if (Leading == 0) {
            DownsizeContiguous = FALSE;
        } else {
            Shifted = DownsizeBitmap;
            Shifted >>= Trailing;
            DownsizeContiguous = (Mask == Shifted);
        }

        if (DownsizeContiguous) {
            DownsizeShiftedMask = Mask;
        }
    }

    if (LLVMInitializeNativeTarget() != 0 ||
        LLVMInitializeNativeAsmPrinter() != 0 ||
        LLVMInitializeNativeAsmParser() != 0) {
        return PH_E_TABLE_COMPILATION_FAILED;
    }

    LLVMLinkInMCJIT();

    Context = LLVMContextCreate();
    Module = LLVMModuleCreateWithNameInContext("PerfectHashChm01Jit", Context);
    Builder = LLVMCreateBuilderInContext(Context);

    TargetTriple = LLVMGetDefaultTargetTriple();
    if (LLVMGetTargetFromTriple(TargetTriple, &Target, &ErrorMessage) != 0) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    HostCpuName = LLVMGetHostCPUName();
    HostCpuFeatures = LLVMGetHostCPUFeatures();
    TargetCpu = HostCpuName ? HostCpuName : "";
    TargetFeatures = HostCpuFeatures ? HostCpuFeatures : "";

    if (JitMaxIsa != PerfectHashJitMaxIsaAuto) {
        Result = BuildClampedHostFeatures(HostCpuFeatures,
                                          JitMaxIsa,
                                          &ClampedFeatures);
        if (FAILED(Result)) {
            goto Error;
        }
        if (ClampedFeatures) {
            TargetFeatures = ClampedFeatures;
        }
    }

    if (CompileIndex32x16 && !CanCompileJit32x16(JitMaxIsa, HostCpuFeatures)) {
        if (CompileFlags->JitRequireRequestedWidth) {
            Result = PH_E_NOT_IMPLEMENTED;
            goto Error;
        }
        CompileIndex32x16 = FALSE;
        CompileVectorIndex32x16 = FALSE;
    }

    CompileIndex64x16 = FALSE;

    Jit->JitMaxIsa = JitMaxIsa;
    ZeroInline(Jit->TargetCpu, sizeof(Jit->TargetCpu));
    ZeroInline(Jit->TargetFeatures, sizeof(Jit->TargetFeatures));
    if (TargetCpu && *TargetCpu) {
        strncpy(Jit->TargetCpu,
                TargetCpu,
                sizeof(Jit->TargetCpu) - 1);
        Jit->TargetCpu[sizeof(Jit->TargetCpu) - 1] = '\0';
    }
    if (TargetFeatures && *TargetFeatures) {
        strncpy(Jit->TargetFeatures,
                TargetFeatures,
                sizeof(Jit->TargetFeatures) - 1);
        Jit->TargetFeatures[sizeof(Jit->TargetFeatures) - 1] = '\0';
    }

    TargetMachine = LLVMCreateTargetMachine(Target,
                                            TargetTriple,
                                            TargetCpu,
                                            TargetFeatures,
                                            LLVMCodeGenLevelAggressive,
                                            LLVMRelocDefault,
                                            LLVMCodeModelJITDefault);

    if (!TargetMachine) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    TargetData = LLVMCreateTargetDataLayout(TargetMachine);
    if (!TargetData) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }
    DataLayout = LLVMCopyStringRepOfTargetData(TargetData);

    LLVMSetTarget(Module, TargetTriple);
    LLVMSetDataLayout(Module, DataLayout);

    ZeroStructInline(JitContext);
    JitContext.Context = Context;
    JitContext.Module = Module;
    JitContext.Builder = Builder;
    JitContext.I1 = LLVMInt1TypeInContext(Context);
    JitContext.I16 = LLVMInt16TypeInContext(Context);
    JitContext.I32 = LLVMInt32TypeInContext(Context);
    JitContext.I64 = LLVMInt64TypeInContext(Context);
    JitContext.I32Ptr = LLVMPointerType(JitContext.I32, 0);
    JitContext.TableElementType = UseAssigned16 ?
                                  JitContext.I16 :
                                  JitContext.I32;

    JitContext.HashFunctionId = HashFunctionId;
    JitContext.UseAssigned16 = UseAssigned16;

    JitContext.Seed1Const = LLVMConstInt(JitContext.I32, Seed1, FALSE);
    JitContext.Seed2Const = LLVMConstInt(JitContext.I32, Seed2, FALSE);
    JitContext.Seed3Byte1Const = LLVMConstInt(JitContext.I32,
                                              Seed3Byte1,
                                              FALSE);
    JitContext.Seed3Byte2Const = LLVMConstInt(JitContext.I32,
                                              Seed3Byte2,
                                              FALSE);
    JitContext.Seed3Byte3Const = LLVMConstInt(JitContext.I32,
                                              Seed3Byte3,
                                              FALSE);
    JitContext.Seed3Byte4Const = LLVMConstInt(JitContext.I32,
                                              Seed3Byte4,
                                              FALSE);
    JitContext.Seed4Const = LLVMConstInt(JitContext.I32, Seed4, FALSE);
    JitContext.Seed5Const = LLVMConstInt(JitContext.I32, Seed5, FALSE);
    JitContext.HashMaskConst = LLVMConstInt(JitContext.I32,
                                            HashMask,
                                            FALSE);
    JitContext.IndexMaskConst = LLVMConstInt(JitContext.I32,
                                             IndexMask,
                                             FALSE);

    JitContext.TableDataConst = LLVMConstIntToPtr(
        LLVMConstInt(JitContext.I64,
                     (ULONGLONG)(ULONG_PTR)TableData,
                     FALSE),
        LLVMPointerType(JitContext.TableElementType, 0)
    );

    if (KeysDownsized) {
        DownsizeFunction = BuildDownsizeKeyFunction(Module,
                                                    Builder,
                                                    Context,
                                                    DownsizeBitmap,
                                                    DownsizeContiguous,
                                                    DownsizeTrailingZeros,
                                                    DownsizeShiftedMask);
        if (!DownsizeFunction) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
    }

    IndexFunctionType = LLVMFunctionType(JitContext.I32,
                                         &JitContext.I32,
                                         1,
                                         FALSE);

    IndexFunction = BuildChm01IndexFunction(&JitContext,
                                            "PerfectHashJitIndex32",
                                            JitContext.I32,
                                            NULL);

    if (!IndexFunction) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    if (CompileIndex64) {
        Index64FunctionType = LLVMFunctionType(JitContext.I32,
                                               &JitContext.I64,
                                               1,
                                               FALSE);

        Index64Function = BuildChm01IndexFunction(&JitContext,
                                                  "PerfectHashJitIndex64",
                                                  JitContext.I64,
                                                  DownsizeFunction);

        if (!Index64Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
    }

    if (CompileIndex32x2) {
        if (CompileVectorIndex32x2) {
            if (!BuildChm01IndexVectorFunction(&JitContext,
                                               "PerfectHashJitIndex32x2Vector",
                                               JitContext.I32,
                                               NULL,
                                               2)) {
                CompileVectorIndex32x2 = FALSE;
            }
        }

        if (!CompileVectorIndex32x2) {
            if (!BuildChm01Index2Function(&JitContext,
                                          "PerfectHashJitIndex32x2",
                                          IndexFunction,
                                          IndexFunctionType,
                                          JitContext.I32)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    if (CompileIndex32x4) {
        if (CompileVectorIndex32x4) {
            if (!BuildChm01IndexVectorFunction(&JitContext,
                                               "PerfectHashJitIndex32x4Vector",
                                               JitContext.I32,
                                               NULL,
                                               4)) {
                CompileVectorIndex32x4 = FALSE;
            }
        }

        if (!CompileVectorIndex32x4) {
            if (!BuildChm01Index4Function(&JitContext,
                                          "PerfectHashJitIndex32x4",
                                          IndexFunction,
                                          IndexFunctionType,
                                          JitContext.I32)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    if (CompileIndex32x8) {
        if (CompileVectorIndex32x8) {
            if (!BuildChm01IndexVectorFunction(&JitContext,
                                               "PerfectHashJitIndex32x8Vector",
                                               JitContext.I32,
                                               NULL,
                                               8)) {
                CompileVectorIndex32x8 = FALSE;
            }
        }

        if (!CompileVectorIndex32x8) {
            if (!BuildChm01Index8Function(&JitContext,
                                          "PerfectHashJitIndex32x8",
                                          IndexFunction,
                                          IndexFunctionType,
                                          JitContext.I32)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    if (CompileIndex32x16) {
        if (!BuildChm01IndexVectorFunction(&JitContext,
                                           "PerfectHashJitIndex32x16Vector",
                                           JitContext.I32,
                                           NULL,
                                           16)) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
    }

    if (CompileIndex64x2) {
        if (CompileVectorIndex64x2) {
            if (!BuildChm01IndexVectorFunction(&JitContext,
                                               "PerfectHashJitIndex64x2Vector",
                                               JitContext.I64,
                                               DownsizeFunction,
                                               2)) {
                CompileVectorIndex64x2 = FALSE;
            }
        }

        if (!CompileVectorIndex64x2) {
            if (!BuildChm01Index2Function(&JitContext,
                                          "PerfectHashJitIndex64x2",
                                          Index64Function,
                                          Index64FunctionType,
                                          JitContext.I64)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    if (CompileIndex64x4) {
        if (CompileVectorIndex64x4) {
            if (!BuildChm01IndexVectorFunction(&JitContext,
                                               "PerfectHashJitIndex64x4Vector",
                                               JitContext.I64,
                                               DownsizeFunction,
                                               4)) {
                CompileVectorIndex64x4 = FALSE;
            }
        }

        if (!CompileVectorIndex64x4) {
            if (!BuildChm01Index4Function(&JitContext,
                                          "PerfectHashJitIndex64x4",
                                          Index64Function,
                                          Index64FunctionType,
                                          JitContext.I64)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    if (CompileIndex64x8) {
        if (CompileVectorIndex64x8) {
            if (!BuildChm01IndexVectorFunction(&JitContext,
                                               "PerfectHashJitIndex64x8Vector",
                                               JitContext.I64,
                                               DownsizeFunction,
                                               8)) {
                CompileVectorIndex64x8 = FALSE;
            }
        }

        if (!CompileVectorIndex64x8) {
            if (!BuildChm01Index8Function(&JitContext,
                                          "PerfectHashJitIndex64x8",
                                          Index64Function,
                                          Index64FunctionType,
                                          JitContext.I64)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    SetJitFunctionTargets(Module, TargetCpu, TargetFeatures);
    DumpJitModuleIfEnabled(Module, TargetMachine);

    if (LLVMVerifyModule(Module, LLVMReturnStatusAction, NULL) != 0) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    if (CreateOptimizedMcjitEngine(&Engine, &Module, &ErrorMessage)) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    Jit->Index32Function = (PVOID)(ULONG_PTR)
        LLVMGetFunctionAddress(Engine, "PerfectHashJitIndex32");

    if (!Jit->Index32Function) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    Jit->Flags.Index32Compiled = TRUE;

    if (CompileIndex64) {
        Jit->Index64Function = (PVOID)(ULONG_PTR)
            LLVMGetFunctionAddress(Engine, "PerfectHashJitIndex64");
        if (!Jit->Index64Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        Jit->Flags.Index64Compiled = TRUE;
    }

    if (CompileIndex32x2) {
        if (CompileVectorIndex32x2) {
            Jit->Index32x2Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitIndex32x2Vector");
        } else {
            Jit->Index32x2Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine, "PerfectHashJitIndex32x2");
        }
        if (!Jit->Index32x2Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        Jit->Flags.Index32x2Compiled = TRUE;
        Jit->Flags.Index32x2Vector = (CompileVectorIndex32x2 != FALSE);
    }

    if (CompileIndex32x4) {
        if (CompileVectorIndex32x4) {
            Jit->Index32x4Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitIndex32x4Vector");
        } else {
            Jit->Index32x4Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine, "PerfectHashJitIndex32x4");
        }
        if (!Jit->Index32x4Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        Jit->Flags.Index32x4Compiled = TRUE;
        Jit->Flags.Index32x4Vector = (CompileVectorIndex32x4 != FALSE);
    }

    if (CompileIndex32x8) {
        if (CompileVectorIndex32x8) {
            Jit->Index32x8Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitIndex32x8Vector");
        } else {
            Jit->Index32x8Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine, "PerfectHashJitIndex32x8");
        }
        if (!Jit->Index32x8Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        Jit->Flags.Index32x8Compiled = TRUE;
        Jit->Flags.Index32x8Vector = (CompileVectorIndex32x8 != FALSE);
    }

    if (CompileIndex32x16) {
        Jit->Index32x16Function = (PVOID)(ULONG_PTR)
            LLVMGetFunctionAddress(Engine, "PerfectHashJitIndex32x16Vector");
        if (!Jit->Index32x16Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        Jit->Flags.Index32x16Compiled = TRUE;
        Jit->Flags.Index32x16Vector = (CompileVectorIndex32x16 != FALSE);
    }

    if (CompileIndex64x2) {
        if (CompileVectorIndex64x2) {
            Jit->Index64x2Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitIndex64x2Vector");
        } else {
            Jit->Index64x2Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine, "PerfectHashJitIndex64x2");
        }
        if (!Jit->Index64x2Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        Jit->Flags.Index64x2Compiled = TRUE;
        Jit->Flags.Index64x2Vector = (CompileVectorIndex64x2 != FALSE);
    }

    if (CompileIndex64x4) {
        if (CompileVectorIndex64x4) {
            Jit->Index64x4Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitIndex64x4Vector");
        } else {
            Jit->Index64x4Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine, "PerfectHashJitIndex64x4");
        }
        if (!Jit->Index64x4Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        Jit->Flags.Index64x4Compiled = TRUE;
        Jit->Flags.Index64x4Vector = (CompileVectorIndex64x4 != FALSE);
    }

    if (CompileIndex64x8) {
        if (CompileVectorIndex64x8) {
            Jit->Index64x8Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitIndex64x8Vector");
        } else {
            Jit->Index64x8Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine, "PerfectHashJitIndex64x8");
        }
        if (!Jit->Index64x8Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        Jit->Flags.Index64x8Compiled = TRUE;
        Jit->Flags.Index64x8Vector = (CompileVectorIndex64x8 != FALSE);
    }

    Jit->ExecutionEngine = Engine;
    Jit->Context = Context;
    Engine = NULL;
    Context = NULL;

    Result = S_OK;

Error:

    if (ErrorMessage) {
        LLVMDisposeMessage(ErrorMessage);
        ErrorMessage = NULL;
    }

    if (Builder) {
        LLVMDisposeBuilder(Builder);
        Builder = NULL;
    }

    if (Engine) {
        LLVMDisposeExecutionEngine(Engine);
        Engine = NULL;
    }

    if (Module) {
        LLVMDisposeModule(Module);
        Module = NULL;
    }

    if (Context) {
        LLVMContextDispose(Context);
        Context = NULL;
    }

    if (TargetData) {
        LLVMDisposeTargetData(TargetData);
        TargetData = NULL;
    }

    if (TargetMachine) {
        LLVMDisposeTargetMachine(TargetMachine);
        TargetMachine = NULL;
    }

    if (ClampedFeatures) {
        free(ClampedFeatures);
        ClampedFeatures = NULL;
    }

    if (HostCpuFeatures) {
        LLVMDisposeMessage(HostCpuFeatures);
        HostCpuFeatures = NULL;
    }

    if (HostCpuName) {
        LLVMDisposeMessage(HostCpuName);
        HostCpuName = NULL;
    }

    if (DataLayout) {
        LLVMDisposeMessage(DataLayout);
        DataLayout = NULL;
    }

    if (TargetTriple) {
        LLVMDisposeMessage(TargetTriple);
        TargetTriple = NULL;
    }

    return Result;
}

//
// Build BoundName: the routine Name with the table-wide bound seeds supplied
// as its final argument.
//

static
BOOLEAN
BuildBoundHashFunction(
    _In_ PCHM01_JIT_CONTEXT Ctx,
    _In_ PCSTR Name,
    _In_ PCSTR BoundName,
    _In_ LLVMValueRef BoundSeeds
    )
{
    ULONG Index;
    ULONG NumberOfParams;
    LLVMTypeRef Type;
    LLVMTypeRef ReturnType;
    LLVMTypeRef Params[3];
    LLVMValueRef Args[3];
    LLVMValueRef Function;
    LLVMValueRef Bound;

    Function = LLVMGetNamedFunction(Ctx->Module, Name);
    if (!Function) {
        return FALSE;
    }

    Type = LLVMGlobalGetValueType(Function);
    NumberOfParams = LLVMCountParamTypes(Type);
    if (NumberOfParams < 2 || NumberOfParams > ARRAYSIZE(Params)) {
        return FALSE;
    }

    LLVMGetParamTypes(Type, Params);
    ReturnType = LLVMGetReturnType(Type);

    Bound = LLVMAddFunction(Ctx->Module,
                            BoundName,
                            LLVMFunctionType(ReturnType,
                                             Params,
                                             NumberOfParams - 1,
                                             FALSE));

    LLVMPositionBuilderAtEnd(
        Ctx->Builder,
        LLVMAppendBasicBlockInContext(Ctx->Context, Bound, "entry")
    );

    for (Index = 0; Index < NumberOfParams - 1; Index++) {
        Args[Index] = LLVMGetParam(Bound, Index);
    }

    Args[Index] = LLVMBuildBitCast(Ctx->Builder,
                                   BoundSeeds,
                                   Ctx->I32Ptr,
                                   "bound_seeds");

    if (LLVMGetTypeKind(ReturnType) == LLVMVoidTypeKind) {
        LLVMBuildCall2(Ctx->Builder, Type, Function, Args, NumberOfParams, "");
        LLVMBuildRetVoid(Ctx->Builder);
    } else {
        LLVMBuildRet(Ctx->Builder,
                     LLVMBuildCall2(Ctx->Builder,
                                    Type,
                                    Function,
                                    Args,
                                    NumberOfParams,
                                    "pair"));
    }

    return TRUE;
}

_Must_inspect_result_
static
HRESULT
CompileChm01HashJit(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PPERFECT_HASH_TABLE_HASH_JIT HashJit,
    _In_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags
    )
{
    BOOLEAN CompileHashEx;
    BOOLEAN CompileHashEx32x4;
    BOOLEAN CompileHashEx32x8;
    BOOLEAN CompileHashEx32x16;
    BOOLEAN CompileVectorHashEx32x4;
    BOOLEAN CompileVectorHashEx32x8;
    BOOLEAN CompileVectorHashEx32x16;
    BOOLEAN CompileHash16Ex;
    BOOLEAN CompileHash16Ex32x4;
    BOOLEAN CompileHash16Ex32x8;
    BOOLEAN CompileHash16Ex32x16;
    BOOLEAN CompileVectorHash16Ex32x4;
    BOOLEAN CompileVectorHash16Ex32x8;
    BOOLEAN CompileVectorHash16Ex32x16;
    HRESULT Result = S_OK;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    PRTL Rtl;

    char *ErrorMessage = NULL;
    char *TargetTriple = NULL;
    char *DataLayout = NULL;
    char *HostCpuName = NULL;
    char *HostCpuFeatures = NULL;
    char *TargetCpu = NULL;
    char *TargetFeatures = NULL;
    char *ClampedFeatures = NULL;

    LLVMTargetRef Target = NULL;
    LLVMContextRef Context = NULL;
    LLVMModuleRef Module = NULL;
    LLVMBuilderRef Builder = NULL;
    LLVMExecutionEngineRef Engine = NULL;
    LLVMTargetMachineRef TargetMachine = NULL;
    LLVMTargetDataRef TargetData = NULL;

    CHM01_JIT_CONTEXT JitContext;
    LLVMValueRef HashFunction = NULL;
    LLVMTypeRef HashFunctionType = NULL;
    LLVMValueRef Hash16Function = NULL;
    LLVMTypeRef Hash16FunctionType = NULL;
    LLVMTypeRef ScalarParams[2];
    LLVMTypeRef BoundSeedsType;
    LLVMValueRef BoundSeeds;
    PERFECT_HASH_JIT_MAX_ISA_ID JitMaxIsa;
    ULONG Index;
    ULONG NumberOfRoutines = 0;
    CHAR BoundName[64];
    struct {
        PCSTR Name;
        PVOID *BoundFunction;
    } Routines[8];

    HashFunctionId = Table->HashFunctionId;
    Rtl = Table->Rtl;

    CompileVectorHashEx32x4 = (CompileFlags->JitVectorHashEx32x4 != FALSE);
    CompileVectorHashEx32x8 = (CompileFlags->JitVectorHashEx32x8 != FALSE);
    CompileVectorHashEx32x16 = (CompileFlags->JitVectorHashEx32x16 != FALSE);
    CompileVectorHash16Ex32x4 =
        (CompileFlags->JitVectorHash16Ex32x4 != FALSE);
    CompileVectorHash16Ex32x8 =
        (CompileFlags->JitVectorHash16Ex32x8 != FALSE);
    CompileVectorHash16Ex32x16 =
        (CompileFlags->JitVectorHash16Ex32x16 != FALSE);

    CompileHashEx32x4 = (CompileFlags->JitHashEx32x4 != FALSE) ||
                        (CompileVectorHashEx32x4 != FALSE);
    CompileHashEx32x8 = (CompileFlags->JitHashEx32x8 != FALSE) ||
                        (CompileVectorHashEx32x8 != FALSE);
    CompileHashEx32x16 = (CompileFlags->JitHashEx32x16 != FALSE) ||
                         (CompileVectorHashEx32x16 != FALSE);
    CompileHashEx = (CompileFlags->JitHashEx != FALSE) ||
                    CompileHashEx32x4 ||
                    CompileHashEx32x8 ||
                    CompileHashEx32x16;

    CompileHash16Ex32x4 = (CompileFlags->JitHash16Ex32x4 != FALSE) ||
                          (CompileVectorHash16Ex32x4 != FALSE);
    CompileHash16Ex32x8 = (CompileFlags->JitHash16Ex32x8 != FALSE) ||
                          (CompileVectorHash16Ex32x8 != FALSE);
    CompileHash16Ex32x16 = (CompileFlags->JitHash16Ex32x16 != FALSE) ||
                           (CompileVectorHash16Ex32x16 != FALSE);
    CompileHash16Ex = (CompileFlags->JitHash16Ex != FALSE) ||
                      CompileHash16Ex32x4 ||
                      CompileHash16Ex32x8 ||
                      CompileHash16Ex32x16;

    if (!CompileHashEx && !CompileHash16Ex) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (LLVMInitializeNativeTarget() != 0 ||
        LLVMInitializeNativeAsmPrinter() != 0 ||
        LLVMInitializeNativeAsmParser() != 0) {
        return PH_E_TABLE_COMPILATION_FAILED;
    }

    LLVMLinkInMCJIT();

    Context = LLVMContextCreate();
    Module = LLVMModuleCreateWithNameInContext("PerfectHashChm01HashJit",
                                               Context);
    Builder = LLVMCreateBuilderInContext(Context);

    TargetTriple = LLVMGetDefaultTargetTriple();
    if (LLVMGetTargetFromTriple(TargetTriple, &Target, &ErrorMessage) != 0) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    HostCpuName = LLVMGetHostCPUName();
    HostCpuFeatures = LLVMGetHostCPUFeatures();
    TargetCpu = HostCpuName ? HostCpuName : "";
    TargetFeatures = HostCpuFeatures ? HostCpuFeatures : "";

    JitMaxIsa = (PERFECT_HASH_JIT_MAX_ISA_ID)CompileFlags->JitMaxIsa;
    if (JitMaxIsa != PerfectHashJitMaxIsaAuto) {
        Result = BuildClampedHostFeatures(HostCpuFeatures,
                                          JitMaxIsa,
                                          &ClampedFeatures);
        if (FAILED(Result)) {
            goto Error;
        }
        if (ClampedFeatures) {
            TargetFeatures = ClampedFeatures;
        }
    }

    if (!CanCompileJit32x16(JitMaxIsa, HostCpuFeatures)) {
        CompileHashEx32x16 = FALSE;
        CompileVectorHashEx32x16 = FALSE;
        CompileHash16Ex32x16 = FALSE;
        CompileVectorHash16Ex32x16 = FALSE;
    }

    HashJit->JitMaxIsa = JitMaxIsa;

    TargetMachine = LLVMCreateTargetMachine(Target,
                                            TargetTriple,
                                            TargetCpu,
                                            TargetFeatures,
                                            LLVMCodeGenLevelAggressive,
                                            LLVMRelocDefault,
                                            LLVMCodeModelDefault);
    if (!TargetMachine) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    TargetData = LLVMCreateTargetDataLayout(TargetMachine);
    DataLayout = LLVMCopyStringRepOfTargetData(TargetData);
    if (!DataLayout) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    LLVMSetDataLayout(Module, DataLayout);
    LLVMSetTarget(Module, TargetTriple);

    ZeroStruct(JitContext);
    JitContext.Context = Context;
    JitContext.Module = Module;
    JitContext.Builder = Builder;
    JitContext.I1 = LLVMInt1TypeInContext(Context);
    JitContext.I16 = LLVMInt16TypeInContext(Context);
    JitContext.I32 = LLVMInt32TypeInContext(Context);
    JitContext.I64 = LLVMInt64TypeInContext(Context);
    JitContext.I32Ptr = LLVMPointerType(JitContext.I32, 0);
    JitContext.HashFunctionId = HashFunctionId;
    JitContext.UseAssigned16 = FALSE;
    ScalarParams[0] = JitContext.I32;
    ScalarParams[1] = JitContext.I32Ptr;

    //
    // The Bind methods of the hash JIT interface apply the routines below to
    // this one table-wide copy of the seeds.  The solver passes its own.
    //

    BoundSeedsType = LLVMArrayType(
        JitContext.I32,
        sizeof(PERFECT_HASH_HASH_JIT_SEEDS) / sizeof(ULONG)
    );
    BoundSeeds = LLVMAddGlobal(Module,
                               BoundSeedsType,
                               "PerfectHashJitHashBoundSeeds");
    LLVMSetInitializer(BoundSeeds, LLVMConstNull(BoundSeedsType));

    if (CompileHashEx) {
        HashFunctionType = LLVMFunctionType(JitContext.I64,
                                            ScalarParams,
                                            ARRAYSIZE(ScalarParams),
                                            FALSE);
        HashFunction = BuildChm01HashFunction(&JitContext,
                                              "PerfectHashJitHashEx",
                                              JitContext.I32);
        if (!HashFunction) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
    }

    if (CompileHash16Ex) {
        Hash16FunctionType = LLVMFunctionType(JitContext.I32,
                                              ScalarParams,
                                              ARRAYSIZE(ScalarParams),
                                              FALSE);
        Hash16Function = BuildChm01Hash16Function(&JitContext,
                                                  "PerfectHashJitHash16Ex",
                                                  JitContext.I32);
        if (!Hash16Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
    }

    if (CompileHashEx32x4) {
        if (CompileVectorHashEx32x4) {
            if (!BuildChm01HashVectorFunction(&JitContext,
                                              "PerfectHashJitHashEx32x4Vector",
                                              4)) {
                CompileVectorHashEx32x4 = FALSE;
            }
        }

        if (!CompileVectorHashEx32x4) {
            if (!BuildChm01HashGroupFunction(&JitContext,
                                             "PerfectHashJitHashEx32x4",
                                             HashFunction,
                                             HashFunctionType,
                                             4)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    if (CompileHash16Ex32x4) {
        if (CompileVectorHash16Ex32x4) {
            if (!BuildChm01Hash16VectorFunction(
                    &JitContext,
                    "PerfectHashJitHash16Ex32x4Vector",
                    4)) {
                CompileVectorHash16Ex32x4 = FALSE;
            }
        }

        if (!CompileVectorHash16Ex32x4) {
            if (!BuildChm01Hash16GroupFunction(&JitContext,
                                               "PerfectHashJitHash16Ex32x4",
                                               Hash16Function,
                                               Hash16FunctionType,
                                               4)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    if (CompileHashEx32x8) {
        if (CompileVectorHashEx32x8) {
            if (!BuildChm01HashVectorFunction(&JitContext,
                                              "PerfectHashJitHashEx32x8Vector",
                                              8)) {
                CompileVectorHashEx32x8 = FALSE;
            }
        }

        if (!CompileVectorHashEx32x8) {
            if (!BuildChm01HashGroupFunction(&JitContext,
                                             "PerfectHashJitHashEx32x8",
                                             HashFunction,
                                             HashFunctionType,
                                             8)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    if (CompileHash16Ex32x8) {
        if (CompileVectorHash16Ex32x8) {
            if (!BuildChm01Hash16VectorFunction(
                    &JitContext,
                    "PerfectHashJitHash16Ex32x8Vector",
                    8)) {
                CompileVectorHash16Ex32x8 = FALSE;
            }
        }

        if (!CompileVectorHash16Ex32x8) {
            if (!BuildChm01Hash16GroupFunction(&JitContext,
                                               "PerfectHashJitHash16Ex32x8",
                                               Hash16Function,
                                               Hash16FunctionType,
                                               8)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    if (CompileHashEx32x16) {
        if (CompileVectorHashEx32x16) {
            if (!BuildChm01HashVectorFunction(&JitContext,
                                              "PerfectHashJitHashEx32x16Vector",
                                              16)) {
                CompileVectorHashEx32x16 = FALSE;
            }
        }

        if (!CompileVectorHashEx32x16) {
            if (!BuildChm01HashGroupFunction(&JitContext,
                                             "PerfectHashJitHashEx32x16",
                                             HashFunction,
                                             HashFunctionType,
                                             16)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    if (CompileHash16Ex32x16) {
        if (CompileVectorHash16Ex32x16) {
            if (!BuildChm01Hash16VectorFunction(
                    &JitContext,
                    "PerfectHashJitHash16Ex32x16Vector",
                    16)) {
                CompileVectorHash16Ex32x16 = FALSE;
            }
        }

        if (!CompileVectorHash16Ex32x16) {
            if (!BuildChm01Hash16GroupFunction(&JitContext,
                                               "PerfectHashJitHash16Ex32x16",
                                               Hash16Function,
                                               Hash16FunctionType,
                                               16)) {
                Result = PH_E_TABLE_COMPILATION_FAILED;
                goto Error;
            }
        }
    }

    //
    // Add the routine each Bind method hands out: the corresponding routine
    // above applied to the table-wide bound seeds.
    //

#define ADD_BOUND_ROUTINE(Compile, RoutineName, Field)                  \
    if (Compile) {                                                      \
        Routines[NumberOfRoutines].Name = RoutineName;                  \
        Routines[NumberOfRoutines].BoundFunction = &HashJit->Field;     \
        NumberOfRoutines++;                                             \
    }

#define BATCH_ROUTINE_NAME(Vector, BaseName) (                          \
    (Vector) ? BaseName "Vector" : BaseName                             \
)

    ADD_BOUND_ROUTINE(CompileHashEx,
                      "PerfectHashJitHashEx",
                      BoundHashExFunction);
    ADD_BOUND_ROUTINE(CompileHashEx32x4,
                      BATCH_ROUTINE_NAME(CompileVectorHashEx32x4,
                                         "PerfectHashJitHashEx32x4"),
                      BoundHashEx32x4Function);
    ADD_BOUND_ROUTINE(CompileHashEx32x8,
                      BATCH_ROUTINE_NAME(CompileVectorHashEx32x8,
                                         "PerfectHashJitHashEx32x8"),
                      BoundHashEx32x8Function);
    ADD_BOUND_ROUTINE(CompileHashEx32x16,
                      BATCH_ROUTINE_NAME(CompileVectorHashEx32x16,
                                         "PerfectHashJitHashEx32x16"),
                      BoundHashEx32x16Function);
    ADD_BOUND_ROUTINE(CompileHash16Ex,
                      "PerfectHashJitHash16Ex",
                      BoundHash16ExFunction);
    ADD_BOUND_ROUTINE(CompileHash16Ex32x4,
                      BATCH_ROUTINE_NAME(CompileVectorHash16Ex32x4,
                                         "PerfectHashJitHash16Ex32x4"),
                      BoundHash16Ex32x4Function);
    ADD_BOUND_ROUTINE(CompileHash16Ex32x8,
                      BATCH_ROUTINE_NAME(CompileVectorHash16Ex32x8,
                                         "PerfectHashJitHash16Ex32x8"),
                      BoundHash16Ex32x8Function);
    ADD_BOUND_ROUTINE(CompileHash16Ex32x16,
                      BATCH_ROUTINE_NAME(CompileVectorHash16Ex32x16,
                                         "PerfectHashJitHash16Ex32x16"),
                      BoundHash16Ex32x16Function);

#undef BATCH_ROUTINE_NAME
#undef ADD_BOUND_ROUTINE

    for (Index = 0; Index < NumberOfRoutines; Index++) {
        snprintf(BoundName,
                 sizeof(BoundName),
                 "%sBound",
                 Routines[Index].Name);
        if (!BuildBoundHashFunction(&JitContext,
                                    Routines[Index].Name,
                                    BoundName,
                                    BoundSeeds)) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
    }

    SetJitFunctionTargets(Module, TargetCpu, TargetFeatures);
    DumpJitModuleIfEnabled(Module, TargetMachine);

    if (LLVMVerifyModule(Module, LLVMReturnStatusAction, NULL) != 0) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    if (CreateOptimizedMcjitEngine(&Engine, &Module, &ErrorMessage)) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    if (CompileHashEx) {
        HashJit->HashExFunction = (PVOID)(ULONG_PTR)
            LLVMGetFunctionAddress(Engine, "PerfectHashJitHashEx");
        if (!HashJit->HashExFunction) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        HashJit->Flags.HashExCompiled = TRUE;
    }

    if (CompileHashEx32x4) {
        if (CompileVectorHashEx32x4) {
            HashJit->HashEx32x4Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHashEx32x4Vector");
        } else {
            HashJit->HashEx32x4Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHashEx32x4");
        }
        if (!HashJit->HashEx32x4Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        HashJit->Flags.HashEx32x4Compiled = TRUE;
        HashJit->Flags.HashEx32x4Vector = (CompileVectorHashEx32x4 != FALSE);
    }

    if (CompileHashEx32x8) {
        if (CompileVectorHashEx32x8) {
            HashJit->HashEx32x8Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHashEx32x8Vector");
        } else {
            HashJit->HashEx32x8Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHashEx32x8");
        }
        if (!HashJit->HashEx32x8Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        HashJit->Flags.HashEx32x8Compiled = TRUE;
        HashJit->Flags.HashEx32x8Vector = (CompileVectorHashEx32x8 != FALSE);
    }

    if (CompileHashEx32x16) {
        if (CompileVectorHashEx32x16) {
            HashJit->HashEx32x16Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHashEx32x16Vector");
        } else {
            HashJit->HashEx32x16Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHashEx32x16");
        }
        if (!HashJit->HashEx32x16Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        HashJit->Flags.HashEx32x16Compiled = TRUE;
        HashJit->Flags.HashEx32x16Vector =
            (CompileVectorHashEx32x16 != FALSE);
    }

    if (CompileHash16Ex) {
        HashJit->Hash16ExFunction = (PVOID)(ULONG_PTR)
            LLVMGetFunctionAddress(Engine, "PerfectHashJitHash16Ex");
        if (!HashJit->Hash16ExFunction) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        HashJit->Flags.Hash16ExCompiled = TRUE;
    }

    if (CompileHash16Ex32x4) {
        if (CompileVectorHash16Ex32x4) {
            HashJit->Hash16Ex32x4Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHash16Ex32x4Vector");
        } else {
            HashJit->Hash16Ex32x4Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHash16Ex32x4");
        }
        if (!HashJit->Hash16Ex32x4Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        HashJit->Flags.Hash16Ex32x4Compiled = TRUE;
        HashJit->Flags.Hash16Ex32x4Vector =
            (CompileVectorHash16Ex32x4 != FALSE);
    }

    if (CompileHash16Ex32x8) {
        if (CompileVectorHash16Ex32x8) {
            HashJit->Hash16Ex32x8Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHash16Ex32x8Vector");
        } else {
            HashJit->Hash16Ex32x8Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHash16Ex32x8");
        }
        if (!HashJit->Hash16Ex32x8Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        HashJit->Flags.Hash16Ex32x8Compiled = TRUE;
        HashJit->Flags.Hash16Ex32x8Vector =
            (CompileVectorHash16Ex32x8 != FALSE);
    }

    if (CompileHash16Ex32x16) {
        if (CompileVectorHash16Ex32x16) {
            HashJit->Hash16Ex32x16Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHash16Ex32x16Vector");
        } else {
            HashJit->Hash16Ex32x16Function = (PVOID)(ULONG_PTR)
                LLVMGetFunctionAddress(Engine,
                                       "PerfectHashJitHash16Ex32x16");
        }
        if (!HashJit->Hash16Ex32x16Function) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
        HashJit->Flags.Hash16Ex32x16Compiled = TRUE;
        HashJit->Flags.Hash16Ex32x16Vector =
            (CompileVectorHash16Ex32x16 != FALSE);
    }

    for (Index = 0; Index < NumberOfRoutines; Index++) {
        snprintf(BoundName,
                 sizeof(BoundName),
                 "%sBound",
                 Routines[Index].Name);
        *Routines[Index].BoundFunction = (PVOID)(ULONG_PTR)
            LLVMGetFunctionAddress(Engine, BoundName);
        if (!*Routines[Index].BoundFunction) {
            Result = PH_E_TABLE_COMPILATION_FAILED;
            goto Error;
        }
    }

    HashJit->BoundSeeds = (PPERFECT_HASH_HASH_JIT_SEEDS)(ULONG_PTR)
        LLVMGetGlobalValueAddress(Engine, "PerfectHashJitHashBoundSeeds");
    if (!HashJit->BoundSeeds) {
        Result = PH_E_TABLE_COMPILATION_FAILED;
        goto Error;
    }

    HashJit->ExecutionEngine = Engine;
    HashJit->Context = Context;
    Engine = NULL;
    Context = NULL;

    Result = S_OK;

Error:

    if (ErrorMessage) {
        LLVMDisposeMessage(ErrorMessage);
        ErrorMessage = NULL;
    }

    if (Builder) {
        LLVMDisposeBuilder(Builder);
        Builder = NULL;
    }

    if (Engine) {
        LLVMDisposeExecutionEngine(Engine);
        Engine = NULL;
    }

    if (Module) {
        LLVMDisposeModule(Module);
        Module = NULL;
    }

    if (Context) {
        LLVMContextDispose(Context);
        Context = NULL;
    }

    if (TargetData) {
        LLVMDisposeTargetData(TargetData);
        TargetData = NULL;
    }

    if (TargetMachine) {
        LLVMDisposeTargetMachine(TargetMachine);
        TargetMachine = NULL;
    }

    if (ClampedFeatures) {
        free(ClampedFeatures);
        ClampedFeatures = NULL;
    }

    if (HostCpuFeatures) {
        LLVMDisposeMessage(HostCpuFeatures);
        HostCpuFeatures = NULL;
    }

    if (HostCpuName) {
        LLVMDisposeMessage(HostCpuName);
        HostCpuName = NULL;
    }

    if (DataLayout) {
        LLVMDisposeMessage(DataLayout);
        DataLayout = NULL;
    }

    if (TargetTriple) {
        LLVMDisposeMessage(TargetTriple);
        TargetTriple = NULL;
    }

    return Result;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableCompileJit(
    PPERFECT_HASH_TABLE Table,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlagsPointer
    )
{
    HRESULT Result = S_OK;
    PALLOCATOR Allocator;
    PPERFECT_HASH_TABLE_JIT Jit;
    PERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(Table->TableInfoOnDisk)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    if (Table->State.UsingAssigned16) {
        if (!ARGUMENT_PRESENT(Table->Assigned16)) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
    } else if (!ARGUMENT_PRESENT(Table->TableData)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    if (Table->AlgorithmId != PerfectHashChm01AlgorithmId &&
        Table->AlgorithmId != PerfectHashChm02AlgorithmId) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (Table->TableInfoOnDisk->KeySizeInBytes != sizeof(ULONG)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (Table->MaskFunctionId != PerfectHashAndMaskFunctionId ||
        Table->State.UsingBipartite != FALSE ||
        Table->State.UsingFastRange != FALSE) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (!IsSupportedJitHashFunctionId(Table->HashFunctionId)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    //
    // Initialize local flags.
    //

    if (ARGUMENT_PRESENT(CompileFlagsPointer)) {
        Result = IsValidTableCompileFlags(CompileFlagsPointer);
        if (FAILED(Result)) {
            return PH_E_INVALID_TABLE_COMPILE_FLAGS;
        }
        CompileFlags.AsULong = CompileFlagsPointer->AsULong;
    } else {
        CompileFlags.AsULong = 0;
    }

    CompileFlags.Jit = TRUE;

    //
    // Reset any existing JIT state.
    //

    if (Table->Jit) {
        PerfectHashTableJitRundown(Table);
    }

    //
    // Allocate a new JIT state structure.
    //

    Allocator = Table->Allocator;
    Jit = (PPERFECT_HASH_TABLE_JIT)(
        Allocator->Vtbl->Calloc(
            Allocator,
            1,
            sizeof(*Jit)
        )
    );

    if (!Jit) {
        return E_OUTOFMEMORY;
    }

    Table->Jit = Jit;
    Jit->SizeOfStruct = sizeof(*Jit);
    Jit->AlgorithmId = Table->AlgorithmId;
    Jit->HashFunctionId = Table->HashFunctionId;
    Jit->MaskFunctionId = Table->MaskFunctionId;
    Jit->OriginalIndex = Table->Vtbl->Index;
    Jit->OriginalQueryInterface = Table->Vtbl->QueryInterface;
    Table->Vtbl->QueryInterface = PerfectHashTableQueryInterfaceJit;

    Result = CompileChm01IndexJit(Table, Jit, &CompileFlags);
    if (FAILED(Result)) {
        PerfectHashTableJitRundown(Table);
        return Result;
    }

    Jit->Flags.BackendLlvm = TRUE;
    Jit->Flags.Valid = TRUE;
    Table->Flags.JitEnabled = TRUE;
    Table->Vtbl->Index = PerfectHashTableIndexJit;

    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableCompileHashJit(
    PPERFECT_HASH_TABLE Table,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlagsPointer
    )
{
    HRESULT Result = S_OK;
    PALLOCATOR Allocator;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;
    PERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags;

    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(Table->TableInfoOnDisk)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    if (Table->AlgorithmId != PerfectHashChm01AlgorithmId) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (Table->TableInfoOnDisk->KeySizeInBytes != sizeof(ULONG)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (Table->MaskFunctionId != PerfectHashAndMaskFunctionId ||
        Table->State.UsingBipartite != FALSE ||
        Table->State.UsingFastRange != FALSE) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (!IsSupportedJitHashFunctionId(Table->HashFunctionId)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (ARGUMENT_PRESENT(CompileFlagsPointer)) {
        Result = IsValidTableCompileFlags(CompileFlagsPointer);
        if (FAILED(Result)) {
            return PH_E_INVALID_TABLE_COMPILE_FLAGS;
        }
        CompileFlags.AsULong = CompileFlagsPointer->AsULong;
    } else {
        CompileFlags.AsULong = 0;
    }

    CompileFlags.Jit = TRUE;
    if (!CompileFlags.JitBackendLlvm && !CompileFlags.JitBackendRawDog) {
        CompileFlags.JitBackendLlvm = TRUE;
    }

    //
    // Every graph requests the hash JIT as it is created.  The generated code
    // depends only on the request, so the first graph's compilation serves
    // them all; replacing it would free code other graphs still call.
    //

    HashJit = Table->HashJit;
    if (HashJit) {
        if (HashJit->Flags.Valid &&
            HashJit->CompileFlags.AsULong == CompileFlags.AsULong) {
            return S_OK;
        }
        PerfectHashTableHashJitRundown(Table);
    }

    Allocator = Table->Allocator;
    HashJit = (PPERFECT_HASH_TABLE_HASH_JIT)(
        Allocator->Vtbl->Calloc(
            Allocator,
            1,
            sizeof(*HashJit)
        )
    );

    if (!HashJit) {
        return E_OUTOFMEMORY;
    }

    Table->HashJit = HashJit;
    HashJit->SizeOfStruct = sizeof(*HashJit);
    HashJit->AlgorithmId = Table->AlgorithmId;
    HashJit->HashFunctionId = Table->HashFunctionId;
    HashJit->MaskFunctionId = Table->MaskFunctionId;
    HashJit->OriginalQueryInterface = Table->Vtbl->QueryInterface;
    if (!Table->HashJitInterface.Vtbl) {
        Table->HashJitInterface.Vtbl = &PerfectHashTableHashJitInterfaceVtbl;
    }
    Table->Vtbl->QueryInterface = PerfectHashTableQueryInterfaceJit;

    Result = CompileChm01HashJit(Table, HashJit, &CompileFlags);
    if (FAILED(Result)) {
        PerfectHashTableHashJitRundown(Table);
        return Result;
    }

    HashJit->CompileFlags.AsULong = CompileFlags.AsULong;
    HashJit->Flags.BackendLlvm = TRUE;
    HashJit->Flags.Valid = TRUE;

    return S_OK;
}

_Use_decl_annotations_
VOID
PerfectHashTableHashJitRundown(
    PPERFECT_HASH_TABLE Table
    )
{
    PALLOCATOR Allocator;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Table)) {
        return;
    }

    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit)) {
        return;
    }

    if (HashJit->OriginalQueryInterface) {
        Table->Vtbl->QueryInterface = HashJit->OriginalQueryInterface;
    }

    if (HashJit->ExecutionEngine) {
        LLVMDisposeExecutionEngine(
            (LLVMExecutionEngineRef)HashJit->ExecutionEngine
        );
        HashJit->ExecutionEngine = NULL;
    }

    if (HashJit->Context) {
        LLVMContextDispose((LLVMContextRef)HashJit->Context);
        HashJit->Context = NULL;
    }

    Allocator = Table->Allocator;
    Allocator->Vtbl->FreePointer(Allocator, (PVOID *)&Table->HashJit);
}

#else

_Use_decl_annotations_
HRESULT
PerfectHashTableCompileJit(
    PPERFECT_HASH_TABLE Table,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlagsPointer
    )
{
    UNREFERENCED_PARAMETER(Table);
    UNREFERENCED_PARAMETER(CompileFlagsPointer);

    return PH_E_NOT_IMPLEMENTED;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableCompileHashJit(
    PPERFECT_HASH_TABLE Table,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlagsPointer
    )
{
    UNREFERENCED_PARAMETER(Table);
    UNREFERENCED_PARAMETER(CompileFlagsPointer);

    return PH_E_NOT_IMPLEMENTED;
}

_Use_decl_annotations_
VOID
PerfectHashTableHashJitRundown(
    PPERFECT_HASH_TABLE Table
    )
{
    UNREFERENCED_PARAMETER(Table);
}

#endif

_Use_decl_annotations_
HRESULT
PerfectHashTableQueryInterfaceJit(
    PPERFECT_HASH_TABLE Table,
    REFIID InterfaceId,
    PVOID *Interface
    )
{
    BOOLEAN Match;
    PPERFECT_HASH_TABLE_JIT Jit;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Interface)) {
        return E_POINTER;
    }

    *Interface = NULL;

    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

#ifdef __cplusplus
    Match = InlineIsEqualGUID(InterfaceId,
                              IID_PERFECT_HASH_TABLE_JIT_INTERFACE);
#else
    Match = InlineIsEqualGUID(InterfaceId,
                              &IID_PERFECT_HASH_TABLE_JIT_INTERFACE);
#endif

    if (Match) {
        Jit = Table->Jit;
        if (!ARGUMENT_PRESENT(Jit) || !Jit->Flags.Valid) {
            return E_NOINTERFACE;
        }

        *Interface = &Table->JitInterface;
        Table->Vtbl->AddRef(Table);
        return S_OK;
    }

    //
    // Hash JIT interface.
    //

#ifdef __cplusplus
    Match = InlineIsEqualGUID(InterfaceId,
                              IID_PERFECT_HASH_TABLE_HASH_JIT_INTERFACE);
#else
    Match = InlineIsEqualGUID(InterfaceId,
                              &IID_PERFECT_HASH_TABLE_HASH_JIT_INTERFACE);
#endif

    if (Match) {
        HashJit = Table->HashJit;
        if (!ARGUMENT_PRESENT(HashJit) || !HashJit->Flags.Valid) {
            return E_NOINTERFACE;
        }

        *Interface = &Table->HashJitInterface;
        Table->Vtbl->AddRef(Table);
        return S_OK;
    }

    HashJit = Table->HashJit;
    if (ARGUMENT_PRESENT(HashJit) &&
        ARGUMENT_PRESENT(HashJit->OriginalQueryInterface)) {
        return HashJit->OriginalQueryInterface(Table, InterfaceId, Interface);
    }

    Jit = Table->Jit;
    if (ARGUMENT_PRESENT(Jit) &&
        ARGUMENT_PRESENT(Jit->OriginalQueryInterface)) {
        return Jit->OriginalQueryInterface(Table, InterfaceId, Interface);
    }

    return E_NOINTERFACE;
}

static
HRESULT
UpdateHashJitSeedsAndMask(
    _In_ PPERFECT_HASH_TABLE_HASH_JIT HashJit,
    _In_reads_(5) PULONG Seeds,
    _In_ ULONG Mask
    )
{
    if (!ARGUMENT_PRESENT(HashJit) ||
        !ARGUMENT_PRESENT(HashJit->BoundSeeds) ||
        !ARGUMENT_PRESENT(Seeds)) {
        return E_POINTER;
    }

    InitializeHashJitSeeds(HashJit->BoundSeeds, Seeds, Mask);

    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceQueryInterface(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    REFIID InterfaceId,
    PVOID *Interface
    )
{
    if (!ARGUMENT_PRESENT(Jit) ||
        !ARGUMENT_PRESENT(Jit->Table) ||
        !ARGUMENT_PRESENT(Interface)) {
        return E_POINTER;
    }

    return Jit->Table->Vtbl->QueryInterface(Jit->Table,
                                            InterfaceId,
                                            Interface);
}

_Use_decl_annotations_
ULONG
PerfectHashTableHashJitInterfaceAddRef(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit
    )
{
    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(Jit->Table)) {
        return 0;
    }

    return Jit->Table->Vtbl->AddRef(Jit->Table);
}

_Use_decl_annotations_
ULONG
PerfectHashTableHashJitInterfaceRelease(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit
    )
{
    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(Jit->Table)) {
        return 0;
    }

    return Jit->Table->Vtbl->Release(Jit->Table);
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceCreateInstance(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    PIUNKNOWN UnknownOuter,
    REFIID InterfaceId,
    PVOID *Interface
    )
{
    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(Jit->Table)) {
        return E_POINTER;
    }

    return Jit->Table->Vtbl->CreateInstance(Jit->Table,
                                            UnknownOuter,
                                            InterfaceId,
                                            Interface);
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceLockServer(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    BOOL Lock
    )
{
    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(Jit->Table)) {
        return E_POINTER;
    }

    return Jit->Table->Vtbl->LockServer(Jit->Table, Lock);
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceBindHashEx(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    PULONG Seeds,
    ULONG Mask,
    PPERFECT_HASH_SEEDED_HASH_EX_BOUND *HashEx
    )
{
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(HashEx)) {
        return E_POINTER;
    }

    *HashEx = NULL;

    Table = Jit->Table;
    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit) ||
        !HashJit->Flags.Valid ||
        !HashJit->Flags.HashExCompiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = UpdateHashJitSeedsAndMask(HashJit, Seeds, Mask);
    if (FAILED(Result)) {
        return Result;
    }

    *HashEx = (PPERFECT_HASH_SEEDED_HASH_EX_BOUND)(
        HashJit->BoundHashExFunction
    );
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceBindHashEx32x4(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    PULONG Seeds,
    ULONG Mask,
    PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X4 *HashEx32x4
    )
{
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(HashEx32x4)) {
        return E_POINTER;
    }

    *HashEx32x4 = NULL;

    Table = Jit->Table;
    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit) ||
        !HashJit->Flags.Valid ||
        !HashJit->Flags.HashEx32x4Compiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = UpdateHashJitSeedsAndMask(HashJit, Seeds, Mask);
    if (FAILED(Result)) {
        return Result;
    }

    *HashEx32x4 =
        (PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X4)(
            HashJit->BoundHashEx32x4Function
        );
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceBindHashEx32x8(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    PULONG Seeds,
    ULONG Mask,
    PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X8 *HashEx32x8
    )
{
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(HashEx32x8)) {
        return E_POINTER;
    }

    *HashEx32x8 = NULL;

    Table = Jit->Table;
    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit) ||
        !HashJit->Flags.Valid ||
        !HashJit->Flags.HashEx32x8Compiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = UpdateHashJitSeedsAndMask(HashJit, Seeds, Mask);
    if (FAILED(Result)) {
        return Result;
    }

    *HashEx32x8 =
        (PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X8)(
            HashJit->BoundHashEx32x8Function
        );
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceBindHashEx32x16(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    PULONG Seeds,
    ULONG Mask,
    PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X16 *HashEx32x16
    )
{
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(HashEx32x16)) {
        return E_POINTER;
    }

    *HashEx32x16 = NULL;

    Table = Jit->Table;
    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit) ||
        !HashJit->Flags.Valid ||
        !HashJit->Flags.HashEx32x16Compiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = UpdateHashJitSeedsAndMask(HashJit, Seeds, Mask);
    if (FAILED(Result)) {
        return Result;
    }

    *HashEx32x16 =
        (PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X16)(
            HashJit->BoundHashEx32x16Function
        );
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceBindHash16Ex(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    PULONG Seeds,
    ULONG Mask,
    PPERFECT_HASH_SEEDED_HASH16_EX_BOUND *Hash16Ex
    )
{
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(Hash16Ex)) {
        return E_POINTER;
    }

    *Hash16Ex = NULL;

    Table = Jit->Table;
    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit) ||
        !HashJit->Flags.Valid ||
        !HashJit->Flags.Hash16ExCompiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = UpdateHashJitSeedsAndMask(HashJit, Seeds, Mask);
    if (FAILED(Result)) {
        return Result;
    }

    *Hash16Ex =
        (PPERFECT_HASH_SEEDED_HASH16_EX_BOUND)(
            HashJit->BoundHash16ExFunction
        );
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceBindHash16Ex32x4(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    PULONG Seeds,
    ULONG Mask,
    PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X4 *Hash16Ex32x4
    )
{
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(Hash16Ex32x4)) {
        return E_POINTER;
    }

    *Hash16Ex32x4 = NULL;

    Table = Jit->Table;
    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit) ||
        !HashJit->Flags.Valid ||
        !HashJit->Flags.Hash16Ex32x4Compiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = UpdateHashJitSeedsAndMask(HashJit, Seeds, Mask);
    if (FAILED(Result)) {
        return Result;
    }

    *Hash16Ex32x4 = (PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X4)
        HashJit->BoundHash16Ex32x4Function;
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceBindHash16Ex32x8(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    PULONG Seeds,
    ULONG Mask,
    PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X8 *Hash16Ex32x8
    )
{
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(Hash16Ex32x8)) {
        return E_POINTER;
    }

    *Hash16Ex32x8 = NULL;

    Table = Jit->Table;
    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit) ||
        !HashJit->Flags.Valid ||
        !HashJit->Flags.Hash16Ex32x8Compiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = UpdateHashJitSeedsAndMask(HashJit, Seeds, Mask);
    if (FAILED(Result)) {
        return Result;
    }

    *Hash16Ex32x8 = (PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X8)
        HashJit->BoundHash16Ex32x8Function;
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashJitInterfaceBindHash16Ex32x16(
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    PULONG Seeds,
    ULONG Mask,
    PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X16 *Hash16Ex32x16
    )
{
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Jit) || !ARGUMENT_PRESENT(Hash16Ex32x16)) {
        return E_POINTER;
    }

    *Hash16Ex32x16 = NULL;

    Table = Jit->Table;
    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit) ||
        !HashJit->Flags.Valid ||
        !HashJit->Flags.Hash16Ex32x16Compiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = UpdateHashJitSeedsAndMask(HashJit, Seeds, Mask);
    if (FAILED(Result)) {
        return Result;
    }

    *Hash16Ex32x16 = (PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X16)
        HashJit->BoundHash16Ex32x16Function;
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableIndexJit(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    PULONG Index
    )
{
    PPERFECT_HASH_TABLE_JIT Jit;
    PPH_JIT_INDEX32_FUNCTION IndexFunction;

    if (!ARGUMENT_PRESENT(Table) || !ARGUMENT_PRESENT(Index)) {
        return E_POINTER;
    }

    Jit = Table->Jit;
    if (!ARGUMENT_PRESENT(Jit) ||
        !Jit->Flags.Valid ||
        !Jit->Flags.Index32Compiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    IndexFunction = (PPH_JIT_INDEX32_FUNCTION)Jit->Index32Function;
    if (!ARGUMENT_PRESENT(IndexFunction)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    *Index = IndexFunction(Key);
    return S_OK;
}

_Use_decl_annotations_
VOID
PerfectHashTableJitRundown(
    PPERFECT_HASH_TABLE Table
    )
{
    PALLOCATOR Allocator;
    PPERFECT_HASH_TABLE_JIT Jit;

    if (!ARGUMENT_PRESENT(Table)) {
        return;
    }

    Jit = Table->Jit;
    if (!ARGUMENT_PRESENT(Jit)) {
        return;
    }

    if (Jit->OriginalIndex) {
        Table->Vtbl->Index = Jit->OriginalIndex;
    }

    if (Jit->OriginalQueryInterface) {
        Table->Vtbl->QueryInterface = Jit->OriginalQueryInterface;
    }

    Table->Flags.JitEnabled = FALSE;

#if defined(PH_HAS_LLVM)
    if (Jit->ExecutionEngine) {
        LLVMDisposeExecutionEngine(
            (LLVMExecutionEngineRef)Jit->ExecutionEngine
        );
        Jit->ExecutionEngine = NULL;
    }

    if (Jit->Context) {
        LLVMContextDispose((LLVMContextRef)Jit->Context);
        Jit->Context = NULL;
    }
#endif

    Allocator = Table->Allocator;
    Allocator->Vtbl->FreePointer(Allocator, (PVOID *)&Table->Jit);
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
