/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHash.h

Abstract:

    This is the main public header file for the PerfectHash component.
    It defines structures and functions related to creating perfect hash
    tables, contexts, loading keys, testing and benchmarking.

--*/

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <PerfectHash/PerfectHashErrors.h>

#if defined(PH_WINDOWS) || (defined(_WIN32) && !defined(PH_COMPAT))
#ifndef PH_WINDOWS
#define PH_WINDOWS
#endif
#ifndef _PERFECT_HASH_INTERNAL_BUILD
#if defined(__cplusplus) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#endif

//
// N.B. The warning disable glue is necessary to get the system headers to
//      include with all errors enabled (/Wall).
//

//
// Disable the "function selected for inlining" and "function not inlined"
// warnings.
//

#pragma warning(disable: 4710 4711)

//
// 4255:
//      winuser.h(6502): warning C4255: 'EnableMouseInPointerForThread':
//          no function prototype given: converting '()' to '(void)'
//
// 4668:
//      winioctl.h(8910): warning C4668: '_WIN32_WINNT_WIN10_TH2'
//          is not defined as a preprocessor macro, replacing with
//          '0' for '#if/#elif'
//
//

#pragma warning(push)
#pragma warning(disable: 4255)
#pragma warning(disable: 4668)
#include <Windows.h>
#ifdef WIN32_LEAN_AND_MEAN
#include <unknwn.h>
#endif
#pragma warning(pop)
#include <sal.h>
#include <specstrings.h>

//
// Disable the anonymous union/struct warning.
//

#pragma warning(disable: 4201)

//
// Disable "bit field types other than int" warning.
//

#pragma warning(disable: 4214)

//
// Disable the (plethora!) of spectre warnings that get reported when compiling
// with Visual Studio 2019 (v142) toolset.
//

#pragma warning(disable: 5045)

//
// Disable (temporarily, hopefully) concurrency warnings being flagged after
// upgrading to Visual Studio 2019 (v142) toolset.
//
//      warning C26110: Caller failing to hold lock 'Graph->Lock' before
//                      calling function 'ReleaseSRWLockExclusive'.
//
//      warning C26167: Possibly releasing unheld lock 'Graph->Lock' in
//                      function 'CreatePerfectHashTableImplChm01'.
//
//      warning C26165: Possibly failing to release lock 'Graph->Lock' in
//                      function 'CreatePerfectHashTableImplChm01'.
//

#pragma warning(disable: 26110 26165 26167)

#else // PH_WINDOWS
#include <PerfectHash/PerfectHashCompat.h>
#endif

//
// Helper macro for casting to void **.
//

#define PPV(P) ((void **)(P))

//
// NT DDK types.
//

typedef struct _STRING {
    USHORT Length;
    USHORT MaximumLength;
#ifndef __CUDA_ARCH__
#ifdef _WIN64
    union {
        LONG Hash;
        LONG Padding;
    };
#else
    ULONG Padding;
#endif
#endif
    PCHAR Buffer;
} STRING, ANSI_STRING, *PSTRING, *PANSI_STRING, **PPSTRING, **PPANSI_STRING;
typedef const STRING *PCSTRING;

typedef struct _UNICODE_STRING {
    USHORT Length;
    USHORT MaximumLength;
#ifndef __CUDA_ARCH__
#ifdef _WIN64
    union {
        LONG Hash;
        LONG Padding;
    };
#else
    ULONG Padding;
#endif
#endif
    PWSTR Buffer;
} UNICODE_STRING, *PUNICODE_STRING, **PPUNICODE_STRING, ***PPPUNICODE_STRING;
typedef const UNICODE_STRING *PCUNICODE_STRING;
#define UNICODE_NULL ((WCHAR)0)

typedef _Null_terminated_ CONST CHAR *PCSZ;

typedef DOUBLE *PDOUBLE;

//
// Define a helper union that allows easy access to the bytes and shorts
// making up a ULONG.  This is predominantly used by the hash routines that
// have randomized shift/rotate instructions.
//

typedef union _ULONG_BYTES {
    struct _Struct_size_bytes_(sizeof(ULONG)) {
        BYTE Byte1;
        BYTE Byte2;
        BYTE Byte3;
        BYTE Byte4;
    };

    struct _Struct_size_bytes_(sizeof(ULONG)) {
        CHAR Char1;
        CHAR Char2;
        CHAR Char3;
        CHAR Char4;
    };

    struct _Struct_size_bytes_(sizeof(ULONG)) {
        SHORT Word1;
        SHORT Word2;
    };

    struct _Struct_size_bytes_(sizeof(ULONG)) {
        USHORT UWord1;
        USHORT UWord2;
    };

    LONG AsLong;
    BYTE Bytes[4];
    CHAR Chars[4];
    SHORT Words[2];
    USHORT UWords[2];
    ULONG AsULong;
    ULONG AsLargestIntegral;
} ULONG_BYTES;
C_ASSERT(sizeof(ULONG_BYTES) == sizeof(ULONG));
typedef ULONG_BYTES *PULONG_BYTES;

typedef union _ULONGLONG_BYTES {
    struct _Struct_size_bytes_(sizeof(ULONGLONG)) {
        BYTE Byte1;
        BYTE Byte2;
        BYTE Byte3;
        BYTE Byte4;
        BYTE Byte5;
        BYTE Byte6;
        BYTE Byte7;
        BYTE Byte8;
    };

    struct _Struct_size_bytes_(sizeof(ULONGLONG)) {
        CHAR Char1;
        CHAR Char2;
        CHAR Char3;
        CHAR Char4;
        CHAR Char5;
        CHAR Char6;
        CHAR Char7;
        CHAR Char8;
    };

    struct _Struct_size_bytes_(sizeof(ULONGLONG)) {
        SHORT Word1;
        SHORT Word2;
        SHORT Word3;
        SHORT Word4;
    };

    struct _Struct_size_bytes_(sizeof(ULONGLONG)) {
        USHORT UWord1;
        USHORT UWord2;
        USHORT UWord3;
        USHORT UWord4;
    };

    struct _Struct_size_bytes_(sizeof(ULONGLONG)) {
        LONG Long1;
        LONG Long2;
    };

    struct _Struct_size_bytes_(sizeof(ULONGLONG)) {
        ULONG ULong1;
        ULONG ULong2;
    };

    BYTE Bytes[8];
    CHAR Chars[8];
    SHORT Words[4];
    USHORT UWords[4];
    LONG Longs[2];
    ULONG ULongs[2];
    LONGLONG AsLongLong;
    ULONGLONG AsULongLong;
    ULONGLONG AsLargestIntegral;
} ULONGLONG_BYTES;
C_ASSERT(sizeof(ULONGLONG_BYTES) == sizeof(ULONGLONG));
typedef ULONGLONG_BYTES *PULONGLONG_BYTES;

typedef union _ULONG_INTEGER {
    struct {
        USHORT  LowPart;
        USHORT  HighPart;
    };
    union {
        ULONG LongPart;
        ULONG CombinedPart;
    };
} ULONG_INTEGER, *PULONG_INTEGER;

typedef union _LONG_INTEGER {
    struct {
        USHORT  LowPart;
        SHORT   HighPart;
    };
    union {
        LONG LongPart;
        LONG CombinedPart;
    };
} LONG_INTEGER, *PLONG_INTEGER;

typedef union _USHORT_INTEGER {
    struct {
        BYTE LowPart;
        BYTE HighPart;
    };
    union {
        USHORT ShortPart;
        USHORT CombinedPart;
    };
} USHORT_INTEGER, *PUSHORT_INTEGER;

typedef union _SHORT_INTEGER {
    struct {
        CHAR  LowPart;
        CHAR  HighPart;
    };
    union {
        SHORT ShortPart;
        SHORT CombinedPart;
    };
} SHORT_INTEGER, *PSHORT_INTEGER;

typedef union _FILETIME64 {
    FILETIME AsFileTime;
    LONGLONG AsLongLong;
    ULONGLONG AsULongLong;
} FILETIME64, *PFILETIME64;


#ifndef ARGUMENT_PRESENT
#define ARGUMENT_PRESENT(ArgumentPointer) (                  \
    (CHAR *)((ULONG_PTR)(ArgumentPointer)) != (CHAR *)(NULL) \
)
#endif

typedef HRESULT *PHRESULT;

#define IsValidHandle(Handle) (Handle != NULL && Handle != INVALID_HANDLE_VALUE)

#ifndef InterlockedIncrementULongPtr
#define InterlockedIncrementULongPtr(Ptr) InterlockedIncrement64((PLONG64)Ptr)
#endif
#ifndef InterlockedDecrementULongPtr
#define InterlockedDecrementULongPtr(Ptr) InterlockedDecrement64((PLONG64)Ptr)
#endif
#ifndef InterlockedAddULongPtr
#define InterlockedAddULongPtr(Ptr, Val)        \
    InterlockedAdd64((PLONG64)Ptr, (LONG64)Val)
#endif

//
// Bitmap macro helpers.  (Thanks ChatGPT!)
//

#define TestBit32(Address, Bit) (                                \
    (((((PULONG)(Address))[((Bit) >> 5)]) >> ((Bit) & 31)) & 1u) \
)

#define TestBit64(Address, Bit) (                                      \
    (((((PULONGLONG)(Address))[((Bit) >> 6)]) >> ((Bit) & 63)) & 1ULL) \
)

#define SetBit32(Address, Bit) (                                   \
    ((((PULONG)(Address))[((Bit) >> 5)] |= (1UL << ((Bit) & 31)))) \
)

#define SetBit64(Address, Bit) (                                        \
    ((((PULONGLONG)(Address))[((Bit) >> 6)] |= (1ULL << ((Bit) & 63)))) \
)

//
// Define start/end markers for IACA.
//

#if defined(_WIN32) && defined(_M_X64)
#define IACA_VC_START() __writegsbyte(111, 111)
#define IACA_VC_END()   __writegsbyte(222, 222)
#else
#define IACA_VC_START()
#define IACA_VC_END()
#endif

//
// Define an enumeration for identifying CPU architectures.
//

#define PERFECT_HASH_CPU_ARCH_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
    FIRST_ENTRY(x86, X86)                                           \
    ENTRY(x64, X64)                                                 \
    ENTRY(Arm, ARM)                                                 \
    ENTRY(Arm64, ARM64)                                             \
    LAST_ENTRY(Cuda, CUDA)

#define PERFECT_HASH_CPU_ARCH_TABLE_ENTRY(ENTRY)     \
    PERFECT_HASH_CPU_ARCH_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_CPU_ARCH_ID_ENUM(Name, Upper) \
    PerfectHash##Name##CpuArchId,

typedef enum PERFECT_HASH_CPU_ARCH_ID {

    //
    // Explicitly define a null ID to take the 0-index slot.  This makes enum
    // validation easier.
    //

    PerfectHashNullCpuArchId = 0,

    //
    // Begin valid CPU architectures.
    //

    PERFECT_HASH_CPU_ARCH_TABLE_ENTRY(EXPAND_AS_CPU_ARCH_ID_ENUM)

    //
    // End valid CPU architectures.
    //

    //
    // N.B. Keep the next value last.
    //

    PerfectHashInvalidCpuArchId

} PERFECT_HASH_CPU_ARCH_ID;
typedef PERFECT_HASH_CPU_ARCH_ID *PPERFECT_HASH_CPU_ARCH_ID;

//
// Provide a simple inline CPU architecture enum validation routine.
//

FORCEINLINE
BOOLEAN
IsValidPerfectHashCpuArchId(
    _In_ PERFECT_HASH_CPU_ARCH_ID CpuArchId
    )
{
    return (
        CpuArchId > PerfectHashNullCpuArchId &&
        CpuArchId < PerfectHashInvalidCpuArchId
    );
}

//
// Provide a simple inline routine for obtaining the current CPU architecture.
//

FORCEINLINE
PERFECT_HASH_CPU_ARCH_ID
PerfectHashGetCurrentCpuArch(
    VOID
    )
{
#if defined(_M_AMD64) || defined(__x86_64__)
    return PerfectHashx64CpuArchId;
#elif defined(_M_IX86) || defined(__i386__)
    return PerfectHashx86CpuArchId;
#elif defined(_M_ARM64) || defined(__aarch64__) || defined(__arm64__)
    return PerfectHashArm64CpuArchId;
#elif defined(_M_ARM) || defined(__arm__)
    return PerfectHashArmCpuArchId;
#elif defined(__CUDA_ARCH__)
    return PerfectHashCudaCpuArchId;
#elif defined(PH_CUDA)
    return PerfectHashCudaCpuArchId;
#else
    return PerfectHashInvalidCpuArchId;
#endif
}

//
// Define an X-macro for COM interfaces.  The ENTRY macros receive the following
// parameters: (Name, Upper, Guid).
//

#define GUID_EX(l, w1, w2, b1, b2, b3, b4, b5, b6, b7, b8)  \
    { l, w1, w2, { b1, b2,  b3,  b4,  b5,  b6,  b7,  b8 } }

#define PERFECT_HASH_INTERFACE_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
                                                                     \
    FIRST_ENTRY(                                                     \
        IUnknown,                                                    \
        IUNKNOWN,                                                    \
        GUID_EX(                                                     \
            0x00000000, 0x0000, 0x0000,                              \
            0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46           \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        IClassFactory,                                               \
        ICLASSFACTORY,                                               \
        GUID_EX(                                                     \
            0x00000001, 0x0000, 0x0000,                              \
            0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46           \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        Keys,                                                        \
        KEYS,                                                        \
        GUID_EX(                                                     \
            0x7e43ebea, 0x8671, 0x47ba,                              \
            0xb8, 0x44, 0x76, 0xb, 0x7a, 0x9e, 0xa9, 0x21            \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        Context,                                                     \
        CONTEXT,                                                     \
        GUID_EX(                                                     \
            0xd4b24571, 0x99d7, 0x44ba,                              \
            0x8a, 0x27, 0x63, 0xd8, 0x73, 0x9f, 0x9b, 0x81           \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        Table,                                                       \
        TABLE,                                                       \
        GUID_EX(                                                     \
            0xc265816f, 0xc6a9, 0x4b44,                              \
            0xbc, 0xee, 0xec, 0x5a, 0x12, 0xab, 0xe1, 0xef           \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        Rtl,                                                         \
        RTL,                                                         \
        GUID_EX(                                                     \
            0x9c05a3d6, 0xbc30, 0x45e6,                              \
            0xbe, 0xa6, 0x50, 0x4f, 0xcc, 0x92, 0x43, 0xa8           \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        Allocator,                                                   \
        ALLOCATOR,                                                   \
        GUID_EX(                                                     \
            0xf87564d2, 0xb3c7, 0x4cca,                              \
            0x90, 0x13, 0xeb, 0x59, 0xc1, 0xe2, 0x53, 0xb7           \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        File,                                                        \
        FILE,                                                        \
        GUID_EX(                                                     \
            0x27549274, 0x968a, 0x499a,                              \
            0x83, 0x49, 0x31, 0x33, 0xe3, 0xd5, 0xe6, 0x49           \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        Path,                                                        \
        PATH,                                                        \
        GUID_EX(                                                     \
            0x267623b1, 0xc5d, 0x47b1,                               \
            0xa2, 0x97, 0xdf, 0xe, 0x54, 0x67, 0xaf, 0xd1            \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        Directory,                                                   \
        DIRECTORY,                                                   \
        GUID_EX(                                                     \
            0x5d673839, 0x1686, 0x411e,                              \
            0x99, 0x2, 0x46, 0xc6, 0xe9, 0x7c, 0xa5, 0x67            \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        GuardedList,                                                 \
        GUARDED_LIST,                                                \
        GUID_EX(                                                     \
            0x14a25ba2, 0x3c18, 0x413f,                              \
            0x8c, 0x76, 0xa7, 0xa9, 0x1e, 0xc8, 0x8c, 0x2a           \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        Graph,                                                       \
        GRAPH,                                                       \
        GUID_EX(                                                     \
            0xb906f824, 0xcb59, 0x4696,                              \
            0x84, 0x77, 0x44, 0xd4, 0xba, 0x9, 0xda, 0x94            \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        GraphCu,                                                     \
        GRAPH_CU,                                                    \
        GUID_EX(                                                     \
            0x5067a808, 0xd72b, 0x4f7e,                              \
            0xb3, 0xd0, 0xa3, 0xe8, 0xcf, 0x6f, 0x23, 0xc7           \
                                                                     \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        Cu,                                                          \
        CU,                                                          \
        GUID_EX(                                                     \
            0x8e124a55, 0xf609, 0x45be,                              \
            0xa7, 0x2e, 0x96, 0x74, 0x2d, 0xbb, 0x1, 0xf5            \
        )                                                            \
    )                                                                \
                                                                     \
    ENTRY(                                                           \
        Rng,                                                         \
        RNG,                                                         \
        GUID_EX(                                                     \
            0xfd84eebe, 0x2571, 0x4517,                              \
            0xa5, 0x14, 0x7a, 0xe4, 0x50, 0x32, 0x7d, 0x48           \
        )                                                            \
    )                                                                \
                                                                     \
    LAST_ENTRY(                                                      \
        Online,                                                      \
        ONLINE,                                                      \
        GUID_EX(                                                     \
            0x22a8eb9b, 0xa421, 0x4634,                              \
            0x98, 0x76, 0xd0, 0x7b, 0xfa, 0xa4, 0x69, 0x22           \
        )                                                            \
    )

#define PERFECT_HASH_INTERFACE_TABLE_ENTRY(ENTRY)     \
    PERFECT_HASH_INTERFACE_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_INTERFACE_ENUM_FIRST(Name, Upper, Guid)         \
    PerfectHash##Name##InterfaceId,                               \
    PerfectHashFirstInterfaceId = PerfectHash##Name##InterfaceId,

#define EXPAND_AS_INTERFACE_ENUM(Name, Upper, Guid) \
    PerfectHash##Name##InterfaceId,

#define EXPAND_AS_INTERFACE_ENUM_LAST(Name, Upper, Guid)         \
    PerfectHash##Name##InterfaceId,                              \
    PerfectHashLastInterfaceId = PerfectHash##Name##InterfaceId,

typedef enum _PERFECT_HASH_INTERFACE_ID {

    //
    // Explicitly define a null ID to take the 0-index slot.  This makes enum
    // validation easier.
    //

    PerfectHashNullInterfaceId = 0,

    //
    // Begin valid interfaces.
    //

    PERFECT_HASH_INTERFACE_TABLE(EXPAND_AS_INTERFACE_ENUM_FIRST,
                                 EXPAND_AS_INTERFACE_ENUM,
                                 EXPAND_AS_INTERFACE_ENUM_LAST)

    //
    // End valid interfaces.
    //

    //
    // N.B. Keep the next value last.
    //

    PerfectHashInvalidInterfaceId,

} PERFECT_HASH_INTERFACE_ID;

//
// Provide a simple inline interface enum validation routine.
//

FORCEINLINE
BOOLEAN
IsValidPerfectHashInterfaceId(
    _In_ PERFECT_HASH_INTERFACE_ID InterfaceId
    )
{
    return (
        InterfaceId > PerfectHashNullInterfaceId &&
        InterfaceId < PerfectHashInvalidInterfaceId
    );
}

#define DEFINE_GUID_EX(Name, l, w1, w2, b1, b2, b3, b4, b5, b6, b7, b8) \
    static const GUID Name                                              \
        = { l, w1, w2, { b1, b2,  b3,  b4,  b5,  b6,  b7,  b8 } }

typedef GUID *PGUID;
typedef const GUID CGUID;
typedef GUID const *PCGUID;

//
// Define static const GUIDs for the perfect hash library's class ID, then all
// interface IDs.
//

//
// CLSID_PERFECT_HASH: 402045FD-72F4-4A05-902E-D22B7C1877B4
//

DEFINE_GUID_EX(CLSID_PERFECT_HASH, 0x402045fd, 0x72f4, 0x4a05,
               0x90, 0x2e, 0xd2, 0x2b, 0x7c, 0x18, 0x77, 0xb4);

#define EXPAND_AS_DEFINE_GUID_EX(Name, Upper, Guid)    \
    static const GUID IID_PERFECT_HASH_##Upper = Guid;

PERFECT_HASH_INTERFACE_TABLE_ENTRY(EXPAND_AS_DEFINE_GUID_EX);

//
// IID_PERFECT_HASH_TABLE_JIT_INTERFACE:
// 2F41C3CD-32FE-4FFA-94D5-36DCB5BE99A9
//

DEFINE_GUID_EX(IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
               0x2f41c3cd, 0x32fe, 0x4ffa,
               0x94, 0xd5, 0x36, 0xdc, 0xb5, 0xbe, 0x99, 0xa9);

//
// IID_PERFECT_HASH_TABLE_HASH_JIT_INTERFACE:
// 9F3E9CC1-9F72-4DF3-9F5A-3D073B2F5A61
//

DEFINE_GUID_EX(IID_PERFECT_HASH_TABLE_HASH_JIT_INTERFACE,
               0x9f3e9cc1, 0x9f72, 0x4df3,
               0x9f, 0x5a, 0x3d, 0x07, 0x3b, 0x2f, 0x5a, 0x61);

//
// GUID array.
//

#define EXPAND_AS_IID_ADDRESS(Name, Upper, Guid) &IID_PERFECT_HASH_##Upper,

static const PCGUID PerfectHashInterfaceGuids[] = {
    NULL,
    PERFECT_HASH_INTERFACE_TABLE_ENTRY(EXPAND_AS_IID_ADDRESS)
    NULL
};

#ifndef PH_CUDA
static const BYTE NumberOfPerfectHashInterfaceGuids =
    ARRAYSIZE(PerfectHashInterfaceGuids);

//
// Convert a GUID to an interface ID.
//

FORCEINLINE
PERFECT_HASH_INTERFACE_ID
PerfectHashInterfaceGuidToId(
    _In_ REFIID Guid
    )
{
    BYTE Index;
    BYTE Count;
    PERFECT_HASH_INTERFACE_ID Id = PerfectHashNullInterfaceId;

#ifndef __cplusplus
    if (!Guid) {
        return PerfectHashInvalidInterfaceId;
    }
#endif

    //
    // We start the index at 1 in order to skip the first NULL entry.
    //

    Count = NumberOfPerfectHashInterfaceGuids;

    for (Index = 1; Index < Count; Index++) {
#ifdef __cplusplus
        const GUID *Entry = PerfectHashInterfaceGuids[Index];
#ifdef PH_WINDOWS
        if (Entry && InlineIsEqualGUID(Guid, *Entry)) {
#else
        if (Entry && InlineIsEqualGUID(Guid, Entry)) {
#endif
            Id = (PERFECT_HASH_INTERFACE_ID)Index;
            break;
        }
#else
        if (PerfectHashInterfaceGuids[Index] &&
            InlineIsEqualGUID(Guid, PerfectHashInterfaceGuids[Index])) {
            Id = (PERFECT_HASH_INTERFACE_ID)Index;
            break;
        }
#endif
    }

    return Id;
}

#endif // PH_CUDA

//
// COM-related funtion pointer typedefs.
//

typedef
HRESULT
(CO_INITIALIZE_EX)(
    _In_opt_ LPVOID Reserved,
    _In_ DWORD CoInit
    );
typedef CO_INITIALIZE_EX *PCO_INITIALIZE_EX;

typedef
_Must_inspect_result_
HRESULT
(STDAPICALLTYPE DLL_GET_CLASS_OBJECT)(
    _In_ REFCLSID ClassId,
    _In_ REFIID InterfaceId,
    _COM_Outptr_ LPVOID *Interface
    );
typedef DLL_GET_CLASS_OBJECT *PDLL_GET_CLASS_OBJECT;

typedef
HRESULT
(STDAPICALLTYPE DLL_CAN_UNLOAD_NOW)(
    VOID
    );
typedef DLL_CAN_UNLOAD_NOW *PDLL_CAN_UNLOAD_NOW;


//
//
// Define helper macros to handle COM interface glue.
//
// N.B. We abuse the COM spec a bit here in that all of our components,
//      including IUnknown, actually implement IClassFactory.
//


#define DECLARE_COMPONENT(Name, Upper)                           \
    typedef struct _##Upper Upper;                               \
    typedef Upper *P##Upper;                                     \
    typedef const Upper *PC##Upper;                              \
                                                                 \
    typedef                                                      \
    _Must_inspect_result_                                        \
    _Success_(return >= 0)                                       \
    HRESULT                                                      \
    (STDAPICALLTYPE Upper##_QUERY_INTERFACE)(                    \
        _In_ P##Upper Name,                                      \
        _In_ REFIID InterfaceId,                                 \
        _COM_Outptr_ PVOID *Interface                            \
        );                                                       \
    typedef Upper##_QUERY_INTERFACE *P##Upper##_QUERY_INTERFACE; \
                                                                 \
    typedef                                                      \
    ULONG                                                        \
    (STDAPICALLTYPE Upper##_ADD_REF)(                            \
        _In_ P##Upper Name                                       \
        );                                                       \
    typedef Upper##_ADD_REF *P##Upper##_ADD_REF;                 \
                                                                 \
    typedef                                                      \
    ULONG                                                        \
    (STDAPICALLTYPE Upper##_RELEASE)(                            \
        _In_ P##Upper Name                                       \
        );                                                       \
    typedef Upper##_RELEASE *P##Upper##_RELEASE;                 \
                                                                 \
    typedef                                                      \
    _Must_inspect_result_                                        \
    _Success_(return >= 0)                                       \
    HRESULT                                                      \
    (STDAPICALLTYPE Upper##_CREATE_INSTANCE)(                    \
        _In_ P##Upper Name,                                      \
        _In_opt_ PIUNKNOWN UnknownOuter,                         \
        _In_ REFIID InterfaceId,                                 \
        _COM_Outptr_ PVOID *Interface                            \
        );                                                       \
    typedef Upper##_CREATE_INSTANCE *P##Upper##_CREATE_INSTANCE; \
                                                                 \
    typedef                                                      \
    _Must_inspect_result_                                        \
    _Success_(return >= 0)                                       \
    HRESULT                                                      \
    (STDAPICALLTYPE Upper##_LOCK_SERVER)(                        \
        _In_ P##Upper Name,                                      \
        _In_ BOOL Lock                                           \
        );                                                       \
    typedef Upper##_LOCK_SERVER *P##Upper##_LOCK_SERVER


#define DECLARE_COMPONENT_VTBL_HEADER(Upper)   \
    P##Upper##_QUERY_INTERFACE QueryInterface; \
    P##Upper##_ADD_REF AddRef;                 \
    P##Upper##_RELEASE Release;                \
    P##Upper##_CREATE_INSTANCE CreateInstance; \
    P##Upper##_LOCK_SERVER LockServer

//
// Define our COM interfaces.  We include IUnknown and IClassFactory just so
// we're consistent with our Cutler-Normal-Form naming scheme.
//

//
// IUnknown
//

DECLARE_COMPONENT(Unknown, IUNKNOWN);

typedef struct _IUNKNOWN_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(IUNKNOWN);
} IUNKNOWN_VTBL;
typedef IUNKNOWN_VTBL *PIUNKNOWN_VTBL;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _IUNKNOWN {
    PIUNKNOWN_VTBL Vtbl;
} IUNKNOWN;
typedef IUNKNOWN *PIUNKNOWN;
#endif

//
// IClassFactory
//

DECLARE_COMPONENT(ClassFactory, ICLASSFACTORY);

typedef struct _ICLASSFACTORY_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(ICLASSFACTORY);
} ICLASSFACTORY_VTBL;
typedef ICLASSFACTORY_VTBL *PICLASSFACTORY_VTBL;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _ICLASSFACTORY {
    PICLASSFACTORY_VTBL Vtbl;
} ICLASSFACTORY;
typedef ICLASSFACTORY *PICLASSFACTORY;
#endif

//
// Define the ALLOCATOR interface.
//

DECLARE_COMPONENT(Allocator, ALLOCATOR);

typedef
_Must_inspect_result_
_Ret_maybenull_
_Success_(return != 0)
_Post_writable_byte_size_(Size)
PVOID
(STDAPICALLTYPE ALLOCATOR_MALLOC)(
    _In_ PALLOCATOR Allocator,
    _In_ SIZE_T Size
    );
typedef ALLOCATOR_MALLOC *PALLOCATOR_MALLOC;

typedef
_Must_inspect_result_
_Ret_maybenull_
_Success_(return != 0)
_Post_writable_byte_size_(NumberOfElements * ElementSize)
PVOID
(STDAPICALLTYPE ALLOCATOR_CALLOC)(
    _In_ PALLOCATOR Allocator,
    _In_ SIZE_T NumberOfElements,
    _In_ SIZE_T ElementSize
    );
typedef ALLOCATOR_CALLOC *PALLOCATOR_CALLOC;

typedef
_Must_inspect_result_
_Ret_reallocated_bytes_(Address, Size)
PVOID
(STDAPICALLTYPE ALLOCATOR_REALLOC)(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Address,
    _In_ SIZE_T Size
    );
typedef ALLOCATOR_REALLOC *PALLOCATOR_REALLOC;

typedef
_Must_inspect_result_
_Ret_reallocated_bytes_(Address, NumberOfElements * ElementSize)
PVOID
(STDAPICALLTYPE ALLOCATOR_RECALLOC)(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Address,
    _In_ SIZE_T NumberOfElements,
    _In_ SIZE_T ElementSize
    );
typedef ALLOCATOR_RECALLOC *PALLOCATOR_RECALLOC;

typedef
VOID
(STDAPICALLTYPE ALLOCATOR_FREE)(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Address
    );
typedef ALLOCATOR_FREE *PALLOCATOR_FREE;

typedef
VOID
(STDAPICALLTYPE ALLOCATOR_FREE_POINTER)(
    _In_ PALLOCATOR Allocator,
    _Inout_ PVOID *AddressPointer
    );
typedef ALLOCATOR_FREE_POINTER *PALLOCATOR_FREE_POINTER;

typedef
VOID
(STDAPICALLTYPE ALLOCATOR_FREE_STRING_BUFFER)(
    _In_ PALLOCATOR Allocator,
    _In_ PSTRING String
    );
typedef ALLOCATOR_FREE_STRING_BUFFER
      *PALLOCATOR_FREE_STRING_BUFFER;

typedef
VOID
(STDAPICALLTYPE ALLOCATOR_FREE_UNICODE_STRING_BUFFER)(
    _In_ PALLOCATOR Allocator,
    _In_ PUNICODE_STRING String
    );
typedef ALLOCATOR_FREE_UNICODE_STRING_BUFFER
      *PALLOCATOR_FREE_UNICODE_STRING_BUFFER;

//
// Alignment must be a power of two at least as large as sizeof(void *).
// Offset variants align the returned address plus Offset.  Passing NULL to
// an aligned resize allocates a new buffer.  A successful resize preserves
// the common prefix, and ReCalloc zeros newly added bytes.  On failure the
// original buffer remains valid.
//

typedef
_Must_inspect_result_
_Success_(return != 0)
_Ret_maybenull_
_Post_writable_byte_size_(Size)
PVOID
(STDAPICALLTYPE ALLOCATOR_ALIGNED_MALLOC)(
    _In_ PALLOCATOR Allocator,
    _In_ SIZE_T Size,
    _In_ SIZE_T Alignment
    );
typedef ALLOCATOR_ALIGNED_MALLOC *PALLOCATOR_ALIGNED_MALLOC;

typedef
_Must_inspect_result_
_Success_(return != 0)
_Ret_maybenull_
_Post_writable_byte_size_(NumberOfElements * ElementSize)
PVOID
(STDAPICALLTYPE ALLOCATOR_ALIGNED_CALLOC)(
    _In_ PALLOCATOR Allocator,
    _In_ SIZE_T NumberOfElements,
    _In_ SIZE_T ElementSize,
    _In_ SIZE_T Alignment
    );
typedef ALLOCATOR_ALIGNED_CALLOC *PALLOCATOR_ALIGNED_CALLOC;

typedef
_Must_inspect_result_
_Ret_maybenull_
_Ret_reallocated_bytes_(Address, Size)
PVOID
(STDAPICALLTYPE ALLOCATOR_ALIGNED_REALLOC)(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Address,
    _In_ SIZE_T Size,
    _In_ SIZE_T Alignment
    );
typedef ALLOCATOR_ALIGNED_REALLOC *PALLOCATOR_ALIGNED_REALLOC;

typedef
_Must_inspect_result_
_Ret_maybenull_
_Ret_reallocated_bytes_(Address, NumberOfElements * ElementSize)
PVOID
(STDAPICALLTYPE ALLOCATOR_ALIGNED_RECALLOC)(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Address,
    _In_ SIZE_T NumberOfElements,
    _In_ SIZE_T ElementSize,
    _In_ SIZE_T Alignment
    );
typedef ALLOCATOR_ALIGNED_RECALLOC *PALLOCATOR_ALIGNED_RECALLOC;

typedef
VOID
(STDAPICALLTYPE ALLOCATOR_ALIGNED_FREE)(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Address
    );
typedef ALLOCATOR_ALIGNED_FREE *PALLOCATOR_ALIGNED_FREE;

typedef
VOID
(STDAPICALLTYPE ALLOCATOR_ALIGNED_FREE_POINTER)(
    _In_ PALLOCATOR Allocator,
    _Inout_ PVOID *AddressPointer
    );
typedef ALLOCATOR_ALIGNED_FREE_POINTER *PALLOCATOR_ALIGNED_FREE_POINTER;

typedef
_Must_inspect_result_
_Success_(return != 0)
_Ret_maybenull_
_Post_writable_byte_size_(Size)
PVOID
(STDAPICALLTYPE ALLOCATOR_ALIGNED_OFFSET_MALLOC)(
    _In_ PALLOCATOR Allocator,
    _In_ SIZE_T Size,
    _In_ SIZE_T Alignment,
    _In_ SIZE_T Offset
    );
typedef ALLOCATOR_ALIGNED_OFFSET_MALLOC *PALLOCATOR_ALIGNED_OFFSET_MALLOC;

typedef
_Must_inspect_result_
_Success_(return != 0)
_Ret_maybenull_
_Post_writable_byte_size_(NumberOfElements * ElementSize)
PVOID
(STDAPICALLTYPE ALLOCATOR_ALIGNED_OFFSET_CALLOC)(
    _In_ PALLOCATOR Allocator,
    _In_ SIZE_T NumberOfElements,
    _In_ SIZE_T ElementSize,
    _In_ SIZE_T Alignment,
    _In_ SIZE_T Offset
    );
typedef ALLOCATOR_ALIGNED_OFFSET_CALLOC *PALLOCATOR_ALIGNED_OFFSET_CALLOC;

typedef
_Must_inspect_result_
_Ret_maybenull_
_Ret_reallocated_bytes_(Address, Size)
PVOID
(STDAPICALLTYPE ALLOCATOR_ALIGNED_OFFSET_REALLOC)(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Address,
    _In_ SIZE_T Size,
    _In_ SIZE_T Alignment,
    _In_ SIZE_T Offset
    );
typedef ALLOCATOR_ALIGNED_OFFSET_REALLOC *PALLOCATOR_ALIGNED_OFFSET_REALLOC;

typedef
_Must_inspect_result_
_Ret_maybenull_
_Ret_reallocated_bytes_(Address, NumberOfElements * ElementSize)
PVOID
(STDAPICALLTYPE ALLOCATOR_ALIGNED_OFFSET_RECALLOC)(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Address,
    _In_ SIZE_T NumberOfElements,
    _In_ SIZE_T ElementSize,
    _In_ SIZE_T Alignment,
    _In_ SIZE_T Offset
    );
typedef ALLOCATOR_ALIGNED_OFFSET_RECALLOC *PALLOCATOR_ALIGNED_OFFSET_RECALLOC;

typedef struct _ALLOCATOR_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(ALLOCATOR);
    PALLOCATOR_MALLOC Malloc;
    PALLOCATOR_CALLOC Calloc;
    PALLOCATOR_REALLOC ReAlloc;
    PALLOCATOR_RECALLOC ReCalloc;
    PALLOCATOR_FREE Free;
    PALLOCATOR_FREE_POINTER FreePointer;
    PALLOCATOR_FREE_STRING_BUFFER FreeStringBuffer;
    PALLOCATOR_FREE_UNICODE_STRING_BUFFER FreeUnicodeStringBuffer;
    PALLOCATOR_ALIGNED_MALLOC AlignedMalloc;
    PALLOCATOR_ALIGNED_CALLOC AlignedCalloc;
    PALLOCATOR_ALIGNED_REALLOC AlignedReAlloc;
    PALLOCATOR_ALIGNED_RECALLOC AlignedReCalloc;
    PALLOCATOR_ALIGNED_FREE AlignedFree;
    PALLOCATOR_ALIGNED_FREE_POINTER AlignedFreePointer;
    PALLOCATOR_ALIGNED_OFFSET_MALLOC AlignedOffsetMalloc;
    PALLOCATOR_ALIGNED_OFFSET_CALLOC AlignedOffsetCalloc;
    PALLOCATOR_ALIGNED_OFFSET_REALLOC AlignedOffsetReAlloc;
    PALLOCATOR_ALIGNED_OFFSET_RECALLOC AlignedOffsetReCalloc;
} ALLOCATOR_VTBL;
typedef ALLOCATOR_VTBL *PALLOCATOR_VTBL;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _ALLOCATOR {
    PALLOCATOR_VTBL Vtbl;
} ALLOCATOR;
typedef ALLOCATOR *PALLOCATOR;
#endif

//
// Define the PERFECT_HASH_PATH interface.
//

DECLARE_COMPONENT(Path, PERFECT_HASH_PATH);

typedef struct _PERFECT_HASH_PATH_PARTS {

    //
    // Fully-qualified, NULL-terminated path of the file.  Path.Buffer is
    // owned by this component, and allocated via the Allocator.
    //

    UNICODE_STRING FullPath;

    //
    // N.B. The following path component fields all point within Path.Buffer.
    //

    //
    // Drive (e.g. "C" or "\\??\\...".
    //

    UNICODE_STRING Drive;

    //
    // Fully-qualified directory, including drive.
    //

    UNICODE_STRING Directory;

    //
    // Base name of the file (i.e. file name excluding extension).
    //

    UNICODE_STRING BaseName;

    //
    // File name (includes extension).
    //

    UNICODE_STRING FileName;

    //
    // File extension (e.g. ".keys").
    //

    UNICODE_STRING Extension;

    //
    // Stream name if applicable (e.g. ":Info").
    //

    UNICODE_STRING StreamName;

    //
    // If the base name (above) is a valid C identifier, an ASCII-encoded
    // version of the string will be available in the following field.  This
    // is guaranteed to only use ASCII (7-bit) characters and will be a valid
    // C identifier (only starts with _, a-z or A-Z, and only contains _, 0-9,
    // a-z and A-Z characters).
    //

    STRING BaseNameA;

    //
    // As above, but captures just the "table name" part of the file.  This
    // will exclude any additional suffix string data appended to the file name
    // during creation.  This buffer is identical to BaseNameA.Buffer, however,
    // the lengths differ.
    //

    STRING TableNameA;

    //
    // As above, but an uppercase version of the base name and table name if
    // applicable.
    //

    STRING BaseNameUpperA;
    STRING TableNameUpperA;

} PERFECT_HASH_PATH_PARTS;
typedef PERFECT_HASH_PATH_PARTS *PPERFECT_HASH_PATH_PARTS;
typedef const PERFECT_HASH_PATH_PARTS *PCPERFECT_HASH_PATH_PARTS;

typedef
_Must_inspect_result_
_Success_(return >= 0)
_Requires_lock_not_held_(Path->Lock)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_PATH_COPY)(
    _In_ PPERFECT_HASH_PATH Path,
    _In_ PCUNICODE_STRING Source,
    _Out_opt_ PCPERFECT_HASH_PATH_PARTS *Parts,
    _Reserved_ PVOID Reserved
    );
typedef PERFECT_HASH_PATH_COPY *PPERFECT_HASH_PATH_COPY;

//
// Define path creation method and supporting flags.
//

typedef union _PERFECT_HASH_PATH_CREATE_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, disables the logic that automatically replaces characters
        // like whitespace, comma, hyphen etc with underscores.
        //

        ULONG DisableCharReplacement:1;

        //
        // Unused bits.
        //

        ULONG Unused:31;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_PATH_CREATE_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_PATH_CREATE_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_PATH_CREATE_FLAGS *PPERFECT_HASH_PATH_CREATE_FLAGS;

FORCEINLINE
HRESULT
IsValidPathCreateFlags(
    _In_ PPERFECT_HASH_PATH_CREATE_FLAGS PathCreateFlags
    )
{

    if (!ARGUMENT_PRESENT(PathCreateFlags)) {
        return E_POINTER;
    }

    if (PathCreateFlags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

typedef
_Must_inspect_result_
_Success_(return >= 0)
_Requires_lock_not_held_(Path->Lock)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_PATH_CREATE)(
    _In_ PPERFECT_HASH_PATH Path,
    _In_ PPERFECT_HASH_PATH ExistingPath,
    _In_opt_ PCUNICODE_STRING NewDirectory,
    _In_opt_ PCUNICODE_STRING DirectorySuffix,
    _In_opt_ PCUNICODE_STRING NewBaseName,
    _In_opt_ PCUNICODE_STRING BaseNameSuffix,
    _In_opt_ PCUNICODE_STRING NewExtension,
    _In_opt_ PCUNICODE_STRING NewStreamName,
    _Out_opt_ PCPERFECT_HASH_PATH_PARTS *Parts,
    _In_opt_ PPERFECT_HASH_PATH_CREATE_FLAGS PathCreateFlags
    );
typedef PERFECT_HASH_PATH_CREATE *PPERFECT_HASH_PATH_CREATE;

typedef
_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Path->Lock)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_PATH_RESET)(
    _In_ PPERFECT_HASH_PATH Path
    );
typedef PERFECT_HASH_PATH_RESET *PPERFECT_HASH_PATH_RESET;

typedef
_Must_inspect_result_
_Success_(return >= 0)
_Requires_lock_not_held_(Path->Lock)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_PATH_GET_PARTS)(
    _In_ PPERFECT_HASH_PATH Path,
    _Out_ PCPERFECT_HASH_PATH_PARTS *Parts
    );
typedef PERFECT_HASH_PATH_GET_PARTS *PPERFECT_HASH_PATH_GET_PARTS;

//
// Define Visit() method and supporting flags.
//

typedef union _PERFECT_HASH_PATH_VISIT_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, only visit the intermediate (ancestor) directories
        // and not the final path.
        //

        ULONG VisitIntermediateDirectoriesOnly:1;

        //
        // Unused bits.
        //

        ULONG Unused:31;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_PATH_VISIT_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_PATH_VISIT_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_PATH_VISIT_FLAGS
      *PPERFECT_HASH_PATH_VISIT_FLAGS;

FORCEINLINE
HRESULT
IsValidPathVisitFlags(
    _In_ PPERFECT_HASH_PATH_VISIT_FLAGS PathVisitFlags
    )
{

    if (!ARGUMENT_PRESENT(PathVisitFlags)) {
        return E_POINTER;
    }

    if (PathVisitFlags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

typedef
_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Path->Lock)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_PATH_VISIT_CALLBACK)(
    _In_ PPERFECT_HASH_PATH Path,
    _In_ PUNICODE_STRING Part,
    _In_opt_ PVOID Context
    );
typedef PERFECT_HASH_PATH_VISIT_CALLBACK
      *PPERFECT_HASH_PATH_VISIT_CALLBACK;

typedef
_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Path->Lock)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_PATH_VISIT)(
    _In_ PPERFECT_HASH_PATH Path,
    _In_ PPERFECT_HASH_PATH_VISIT_CALLBACK Callback,
    _In_opt_ PPERFECT_HASH_PATH_VISIT_FLAGS PathVisitFlags,
    _In_opt_ PVOID Context
    );
typedef PERFECT_HASH_PATH_VISIT *PPERFECT_HASH_PATH_VISIT;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _PERFECT_HASH_PATH_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(PERFECT_HASH_PATH);
    PPERFECT_HASH_PATH_COPY Copy;
    PPERFECT_HASH_PATH_CREATE Create;
    PPERFECT_HASH_PATH_RESET Reset;
    PPERFECT_HASH_PATH_GET_PARTS GetParts;
    PPERFECT_HASH_PATH_VISIT Visit;
} PERFECT_HASH_PATH_VTBL;
typedef PERFECT_HASH_PATH_VTBL *PPERFECT_HASH_PATH_VTBL;

typedef struct _PERFECT_HASH_PATH {
    PPERFECT_HASH_PATH_VTBL Vtbl;
    SRWLOCK Lock;
} PERFECT_HASH_PATH;
typedef PERFECT_HASH_PATH *PPERFECT_HASH_PATH;
#endif

//
// Define helper macros for acquiring and releasing the perfect hash path lock
// in shared and exclusive mode.
//

#define TryAcquirePerfectHashPathLockExclusive(Path) \
    TryAcquireSRWLockExclusive(&Path->Lock)

#define AcquirePerfectHashPathLockExclusive(Path) \
    AcquireSRWLockExclusive(&Path->Lock)

#define ReleasePerfectHashPathLockExclusive(Path) \
    ReleaseSRWLockExclusive(&Path->Lock)

#define TryAcquirePerfectHashPathLockShared(Path) \
    TryAcquireSRWLockShared(&Path->Lock)

#define AcquirePerfectHashPathLockShared(Path) \
    AcquireSRWLockShared(&Path->Lock)

#define ReleasePerfectHashPathLockShared(Path) \
    ReleaseSRWLockShared(&Path->Lock)

//
// Define the PERFECT_HASH_DIRECTORY interface.
//

DECLARE_COMPONENT(Directory, PERFECT_HASH_DIRECTORY);

typedef union _PERFECT_HASH_DIRECTORY_OPEN_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // Unused bits.
        //

        ULONG Unused:32;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_DIRECTORY_OPEN_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_DIRECTORY_OPEN_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_DIRECTORY_OPEN_FLAGS *PPERFECT_HASH_DIRECTORY_OPEN_FLAGS;

FORCEINLINE
HRESULT
IsValidDirectoryOpenFlags(
    _In_ PPERFECT_HASH_DIRECTORY_OPEN_FLAGS DirectoryOpenFlags
    )
{

    if (!ARGUMENT_PRESENT(DirectoryOpenFlags)) {
        return E_POINTER;
    }

    if (DirectoryOpenFlags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_DIRECTORY_OPEN)(
    _In_ PPERFECT_HASH_DIRECTORY Directory,
    _In_ PPERFECT_HASH_PATH SourcePath,
    _In_opt_ PPERFECT_HASH_DIRECTORY_OPEN_FLAGS DirectoryOpenFlags
    );
typedef PERFECT_HASH_DIRECTORY_OPEN *PPERFECT_HASH_DIRECTORY_OPEN;

//
// Define Create() method and supporting flags.
//

typedef union _PERFECT_HASH_DIRECTORY_CREATE_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, does not attempt to create any intermediate directories.
        //

        ULONG DoNotCreateIntermediateDirectories:1;

        //
        // Unused bits.
        //

        ULONG Unused:31;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_DIRECTORY_CREATE_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_DIRECTORY_CREATE_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_DIRECTORY_CREATE_FLAGS
      *PPERFECT_HASH_DIRECTORY_CREATE_FLAGS;

FORCEINLINE
HRESULT
IsValidDirectoryCreateFlags(
    _In_ PPERFECT_HASH_DIRECTORY_CREATE_FLAGS DirectoryCreateFlags
    )
{

    if (!ARGUMENT_PRESENT(DirectoryCreateFlags)) {
        return E_POINTER;
    }

    if (DirectoryCreateFlags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_DIRECTORY_CREATE)(
    _In_ PPERFECT_HASH_DIRECTORY Directory,
    _In_ PPERFECT_HASH_PATH SourcePath,
    _In_opt_ PPERFECT_HASH_DIRECTORY_CREATE_FLAGS DirectoryCreateFlags
    );
typedef PERFECT_HASH_DIRECTORY_CREATE *PPERFECT_HASH_DIRECTORY_CREATE;

//
// Define the PERFECT_HASH_DIRECTORY_FLAGS structure.
//

typedef union _PERFECT_HASH_DIRECTORY_FLAGS {
    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, indicates the directory was initialized via Open().
        //
        // Invariant:
        //
        //      If Opened == TRUE:
        //          Assert Created == FALSE
        //

        ULONG Opened:1;

        //
        // When set, indicates the directory was initialized via Create().
        //
        // Invariant:
        //
        //      If Created == TRUE:
        //          Assert Loaded == FALSE
        //

        ULONG Created:1;

        //
        // Unused bits.
        //

        ULONG Unused:30;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_DIRECTORY_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_DIRECTORY_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_DIRECTORY_FLAGS *PPERFECT_HASH_DIRECTORY_FLAGS;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_DIRECTORY_GET_FLAGS)(
    _In_ PPERFECT_HASH_DIRECTORY Directory,
    _In_ ULONG SizeOfFlags,
    _Out_writes_bytes_(SizeOfFlags) PPERFECT_HASH_DIRECTORY_FLAGS Flags
    );
typedef PERFECT_HASH_DIRECTORY_GET_FLAGS *PPERFECT_HASH_DIRECTORY_GET_FLAGS;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_DIRECTORY_GET_PATH)(
    _In_ PPERFECT_HASH_DIRECTORY Directory,
    _Inout_opt_ PPERFECT_HASH_PATH *Path
    );
typedef PERFECT_HASH_DIRECTORY_GET_PATH *PPERFECT_HASH_DIRECTORY_GET_PATH;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _PERFECT_HASH_DIRECTORY_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(PERFECT_HASH_DIRECTORY);
    PPERFECT_HASH_DIRECTORY_OPEN Open;
    PPERFECT_HASH_DIRECTORY_CREATE Create;
    PPERFECT_HASH_DIRECTORY_GET_FLAGS GetFlags;
    PPERFECT_HASH_DIRECTORY_GET_PATH GetPath;
} PERFECT_HASH_DIRECTORY_VTBL;
typedef PERFECT_HASH_DIRECTORY_VTBL *PPERFECT_HASH_DIRECTORY_VTBL;

typedef struct _PERFECT_HASH_DIRECTORY {
    PPERFECT_HASH_DIRECTORY_VTBL Vtbl;
} PERFECT_HASH_DIRECTORY;
typedef PERFECT_HASH_DIRECTORY *PPERFECT_HASH_DIRECTORY;
#endif

//
// Define the PERFECT_HASH_FILE interface.
//

DECLARE_COMPONENT(File, PERFECT_HASH_FILE);

typedef union _PERFECT_HASH_FILE_LOAD_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, tries to allocate the file buffer using large pages.  The
        // caller is responsible for ensuring the process can create large pages
        // first by enabling the lock memory privilege.  If large pages can't be
        // allocated (because the lock memory privilege hasn't been enabled, or
        // there are insufficient large pages available to the system), the file
        // will be accessed via the normal memory-mapped address of the
        // underlying file.
        //
        // To determine whether or not the large page allocation was successful,
        // check the UsesLargePages bit of the PERFECT_HASH_FILE_FLAGS enum
        // enum (the flags can be obtained via the GetFlags() vtbl function).
        //

        ULONG TryLargePagesForFileData:1;

        //
        // Unused bits.
        //

        ULONG Unused:31;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_FILE_LOAD_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_FILE_LOAD_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_FILE_LOAD_FLAGS *PPERFECT_HASH_FILE_LOAD_FLAGS;

FORCEINLINE
HRESULT
IsValidFileLoadFlags(
    _In_ PPERFECT_HASH_FILE_LOAD_FLAGS FileLoadFlags
    )
{

    if (!ARGUMENT_PRESENT(FileLoadFlags)) {
        return E_POINTER;
    }

    if (FileLoadFlags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_FILE_LOAD)(
    _In_ PPERFECT_HASH_FILE File,
    _In_ PPERFECT_HASH_PATH SourcePath,
    _Out_opt_ PLARGE_INTEGER EndOfFile,
    _In_opt_ PPERFECT_HASH_FILE_LOAD_FLAGS FileLoadFlags
    );
typedef PERFECT_HASH_FILE_LOAD *PPERFECT_HASH_FILE_LOAD;

//
// Define Create() method and supporting flags.
//

typedef union _PERFECT_HASH_FILE_CREATE_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, tries to allocate the file buffer using large pages.  The
        // caller is responsible for ensuring the process can create large pages
        // first by enabling the lock memory privilege.  If large pages can't be
        // allocated (because the lock memory privilege hasn't been enabled, or
        // there are insufficient large pages available to the system), the file
        // will be accessed via the normal memory-mapped address of the
        // underlying file.
        //
        // To determine whether or not the large page allocation was successful,
        // check the UsesLargePages bit of the PERFECT_HASH_FILE_FLAGS enum
        // enum (the flags can be obtained via the GetFlags() vtbl function).
        //

        ULONG TryLargePagesForFileData:1;

        //
        // Normally, when files are opened via Create(), the file will be
        // truncated if it already exists.  When this bit is set, no truncation
        // will be performed.  Unless EndOfFileIsExtensionSizeIfFileExists bit
        // is set, the EndOfFile parameter passed to Create() will be ignored
        // on input (it will still receive the final mapping size used).
        //

        ULONG NoTruncate:1;

        //
        // Used in conjunction with NoTruncate, when set, indicates that the
        // EndOfFile parameter should be treated as the number of bytes to
        // extend the file if it already exists (aligned up to allocation
        // granularity boundaries as necessary).  Ignored if NoTruncate is
        // not also set.
        //

        ULONG EndOfFileIsExtensionSizeIfFileExists:1;

        //
        // Unused bits.
        //

        ULONG Unused:29;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_FILE_CREATE_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_FILE_CREATE_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_FILE_CREATE_FLAGS *PPERFECT_HASH_FILE_CREATE_FLAGS;

FORCEINLINE
HRESULT
IsValidFileCreateFlags(
    _In_ PPERFECT_HASH_FILE_CREATE_FLAGS FileCreateFlags
    )
{

    if (!ARGUMENT_PRESENT(FileCreateFlags)) {
        return E_POINTER;
    }

    if (FileCreateFlags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_FILE_CREATE)(
    _In_ PPERFECT_HASH_FILE File,
    _In_ PPERFECT_HASH_PATH SourcePath,
    _Inout_ PLARGE_INTEGER EndOfFile,
    _In_opt_ PPERFECT_HASH_DIRECTORY ParentDirectory,
    _In_opt_ PPERFECT_HASH_FILE_CREATE_FLAGS FileCreateFlags
    );
typedef PERFECT_HASH_FILE_CREATE *PPERFECT_HASH_FILE_CREATE;

//
// Define the PERFECT_HASH_FILE_FLAGS structure.
//

typedef union _PERFECT_HASH_FILE_FLAGS {
    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, indicates the file was initialized via Load().
        //
        // Invariant:
        //
        //      If Loaded == TRUE:
        //          Assert Created == FALSE
        //

        ULONG Loaded:1;

        //
        // When set, indicates the file was initialized via Create().
        //
        // Invariant:
        //
        //      If Created == TRUE:
        //          Assert Loaded == FALSE
        //

        ULONG Created:1;

        //
        // When set, indicates the caller did not set the relevant bit for
        // trying large pages in the create or load flags.
        //

        ULONG DoesNotWantLargePages:1;

        //
        // When set, indicates the file data resides in a memory allocation
        // backed by large pages.  In this case, BaseAddress represents the
        // large page address, and MappedAddress represents the original
        // address the file was mapped at.
        //

        ULONG UsesLargePages:1;

        //
        // Unused bits.
        //

        ULONG Unused:28;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_FILE_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_FILE_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_FILE_FLAGS *PPERFECT_HASH_FILE_FLAGS;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_FILE_GET_FLAGS)(
    _In_ PPERFECT_HASH_FILE File,
    _In_ ULONG SizeOfFlags,
    _Out_writes_bytes_(SizeOfFlags) PPERFECT_HASH_FILE_FLAGS Flags
    );
typedef PERFECT_HASH_FILE_GET_FLAGS *PPERFECT_HASH_FILE_GET_FLAGS;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_FILE_GET_PATH)(
    _In_ PPERFECT_HASH_FILE File,
    _Inout_opt_ PPERFECT_HASH_PATH *Path
    );
typedef PERFECT_HASH_FILE_GET_PATH *PPERFECT_HASH_FILE_GET_PATH;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_FILE_GET_RESOURCES)(
    _In_ PPERFECT_HASH_FILE File,
    _Out_opt_ PHANDLE FileHandle,
    _Out_opt_ PHANDLE MappingHandle,
    _Out_opt_ PVOID *BaseAddress,
    _Out_opt_ PVOID *MappedAddress,
    _Out_opt_ PLARGE_INTEGER EndOfFile
    );
typedef PERFECT_HASH_FILE_GET_RESOURCES
      *PPERFECT_HASH_FILE_GET_RESOURCES;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _PERFECT_HASH_FILE_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(PERFECT_HASH_FILE);
    PPERFECT_HASH_FILE_LOAD Load;
    PPERFECT_HASH_FILE_CREATE Create;
    PPERFECT_HASH_FILE_GET_FLAGS GetFlags;
    PPERFECT_HASH_FILE_GET_PATH GetPath;
    PPERFECT_HASH_FILE_GET_RESOURCES GetResources;
} PERFECT_HASH_FILE_VTBL;
typedef PERFECT_HASH_FILE_VTBL *PPERFECT_HASH_FILE_VTBL;

typedef struct _PERFECT_HASH_FILE {
    PPERFECT_HASH_FILE_VTBL Vtbl;
} PERFECT_HASH_FILE;
typedef PERFECT_HASH_FILE *PPERFECT_HASH_FILE;
#endif


//
// Define the PERFECT_HASH_KEYS interface and supporting structures.
//

typedef struct _VALUE_ARRAY {
    _Writable_elements_(NumberOfValues)
    PULONG Values;
    ULONG NumberOfValues;
    ULONG ValueSizeInBytes;
} VALUE_ARRAY;
typedef VALUE_ARRAY *PVALUE_ARRAY;
typedef const VALUE_ARRAY *PCVALUE_ARRAY;

typedef VALUE_ARRAY KEYS_SUBSET;
typedef KEYS_SUBSET *PKEYS_SUBSET;
typedef const KEYS_SUBSET *PCKEYS_SUBSET;

typedef union _PERFECT_HASH_KEYS_BITMAP_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, indicates the bitmap for the keys contains a single
        // contiguous run of set bits.  That is, between the highest set
        // bit and lowest set bit, all intermediate bits are set.  E.g.:
        //
        //  Contiguous:     00000000000111111111111111110000
        //  Not Contiguous: 00110000000111111111111111110000
        //

        ULONG Contiguous:1;

        //
        // When set, indicates that the key set contains a zero.
        //

        ULONG HasZero:1;

        //
        // Unused bits.
        //

        ULONG Unused:29;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_KEYS_BITMAP_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_KEYS_BITMAP_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_KEYS_BITMAP_FLAGS *PPERFECT_HASH_KEYS_BITMAP_FLAGS;

typedef struct _PERFECT_HASH_KEYS_BITMAP {

    PERFECT_HASH_KEYS_BITMAP_FLAGS Flags;

    BYTE LongestRunLength;
    BYTE LongestRunStart;
    BYTE TrailingZeros;
    BYTE LeadingZeros;
    BYTE NumberOfSetBits;
    BYTE Padding[7];

    ULONGLONG Bitmap;
    ULONGLONG ShiftedMask;

    CHAR String[64];

} PERFECT_HASH_KEYS_BITMAP;
typedef PERFECT_HASH_KEYS_BITMAP *PPERFECT_HASH_KEYS_BITMAP;

DECLARE_COMPONENT(Keys, PERFECT_HASH_KEYS);

typedef union _PERFECT_HASH_KEYS_LOAD_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, tries to allocate the keys buffer using large pages.  The
        // caller is responsible for ensuring the process can create large pages
        // first by enabling the lock memory privilege.  If large pages can't be
        // allocated (because the lock memory privilege hasn't been enabled, or
        // there are insufficient large pages available to the system), the keys
        // will be accessed via the normal memory-mapped address of the
        // underlying file.
        //
        // To determine whether or not the large page allocation was successful,
        // check the KeysDataUsesLargePages bit of the PERFECT_HASH_KEYS_FLAGS
        // enum (the flags can be obtained after loading via the GetFlags() vtbl
        // function).
        //

        ULONG TryLargePagesForKeysData:1;

        //
        // Skips checking key order and building the keys bitmap. For binary
        // files, the loader still scans for zero and may read every key.
        // For 8-byte binary keys, this flag also skips projection, so
        // Chm01 requires MultiplyShiftR or MultiplyShiftRX.
        // Text keys are always sorted and checked for duplicates.
        //

        ULONG SkipKeysVerification:1;

        //
        // Disable automatic extraction of 32-bit keys from 64-bit input.
        // By default, keep the original OR mask if it fits. Otherwise try
        // the varying positions and then the highest differing positions
        // of adjacent sorted keys. These projections preserve order and
        // uniqueness on the input set. Always check membership against
        // the original keys. A projected zero requires a bipartite graph
        // with the multiplicative hash functions.
        //

        ULONG DisableImplicitKeyDownsizing:1;

        //
        // For binary input, interpret the entire final run of digits
        // before the extension as a bit width if it is 8, 16, 32 or 64.
        // Other names default to 32 bits. For example, Ids1-64.keys
        // selects 64 bits and Ids164.keys selects 32. This flag takes
        // precedence over --KeySizeInBytes and has no effect on text.
        //

        ULONG TryInferKeySizeFromKeysFilename:1;

        //
        // When set, indicates the keys are already sorted in ascending order.
        //

        ULONG KeysAreSorted:1;

        //
        // When set, requests sorting keys into ascending order prior to load.
        //

        ULONG SortKeys:1;

        //
        // When set, preserves caller key order without requiring pre-sorted
        // inputs (while still checking for duplicates and computing key stats).
        //

        ULONG PreserveKeyOrder:1;

        //
        // Unused bits.
        //

        ULONG Unused:25;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_KEYS_LOAD_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_KEYS_LOAD_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_KEYS_LOAD_FLAGS *PPERFECT_HASH_KEYS_LOAD_FLAGS;

FORCEINLINE
HRESULT
IsValidKeysLoadFlags(
    _In_ PPERFECT_HASH_KEYS_LOAD_FLAGS LoadFlags
    )
{
    if (!ARGUMENT_PRESENT(LoadFlags)) {
        return E_POINTER;
    }

    if (LoadFlags->KeysAreSorted && LoadFlags->SortKeys) {
        return E_FAIL;
    }

    if (LoadFlags->PreserveKeyOrder &&
        (LoadFlags->SortKeys || LoadFlags->KeysAreSorted)) {
        return E_FAIL;
    }

    if (LoadFlags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_KEYS_LOAD)(
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_opt_ PPERFECT_HASH_KEYS_LOAD_FLAGS LoadFlags,
    _In_ PCUNICODE_STRING Path,
    _In_ ULONG KeySizeInBytes
    );
typedef PERFECT_HASH_KEYS_LOAD *PPERFECT_HASH_KEYS_LOAD;

//
// Define the keys flags union and get flags function.
//

typedef union _PERFECT_HASH_KEYS_FLAGS {
    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, indicates the keys were mapped using large pages.
        //

        ULONG KeysDataUsesLargePages:1;

        //
        // When set, indicates the keys are a sequential linear array of
        // values.
        //

        ULONG Linear:1;

        //
        // When set, indicates that key downsizing has occurred.  See the
        // DisableImplicitKeyDownsizing comment in the key load flags for more
        // information.
        //

        ULONG DownsizingOccurred:1;

        //
        // When set, indicates the key array was heap allocated and should be
        // freed during rundown.
        //

        ULONG KeyArrayIsHeapAllocated:1;

        //
        // Unused bits.
        //

        ULONG Unused:28;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_KEYS_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_KEYS_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_KEYS_FLAGS *PPERFECT_HASH_KEYS_FLAGS;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_KEYS_GET_FLAGS)(
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ ULONG SizeOfFlags,
    _Out_writes_bytes_(SizeOfFlags) PPERFECT_HASH_KEYS_FLAGS Flags
    );
typedef PERFECT_HASH_KEYS_GET_FLAGS *PPERFECT_HASH_KEYS_GET_FLAGS;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_KEYS_GET_ADDRESS)(
    _In_ PPERFECT_HASH_KEYS Keys,
    _Out_ PVOID *BaseAddress,
    _Out_ PULARGE_INTEGER NumberOfElements
    );
typedef PERFECT_HASH_KEYS_GET_ADDRESS *PPERFECT_HASH_KEYS_GET_ADDRESS;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_KEYS_GET_BITMAP)(
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ ULONG SizeOfBitmap,
    _Out_writes_bytes_(SizeOfBitmap) PPERFECT_HASH_KEYS_BITMAP Bitmap
    );
typedef PERFECT_HASH_KEYS_GET_BITMAP *PPERFECT_HASH_KEYS_GET_BITMAP;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_KEYS_GET_FILE)(
    _In_ PPERFECT_HASH_KEYS Keys,
    _Inout_ PPERFECT_HASH_FILE *File
    );
typedef PERFECT_HASH_KEYS_GET_FILE *PPERFECT_HASH_KEYS_GET_FILE;

typedef struct _PERFECT_HASH_KEYS_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(PERFECT_HASH_KEYS);
    PPERFECT_HASH_KEYS_LOAD Load;
    PPERFECT_HASH_KEYS_GET_FLAGS GetFlags;
    PPERFECT_HASH_KEYS_GET_ADDRESS GetAddress;
    PPERFECT_HASH_KEYS_GET_BITMAP GetBitmap;
    PPERFECT_HASH_KEYS_GET_FILE GetFile;
} PERFECT_HASH_KEYS_VTBL;
typedef PERFECT_HASH_KEYS_VTBL *PPERFECT_HASH_KEYS_VTBL;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _PERFECT_HASH_KEYS {
    PPERFECT_HASH_KEYS_VTBL Vtbl;
} PERFECT_HASH_KEYS;
typedef PERFECT_HASH_KEYS *PPERFECT_HASH_KEYS;
#endif

//
// Define an X-macro for algorithm IDs.  The ENTRY macro receives the following
// parameters: (Name, Upper).
//

#define PERFECT_HASH_ALGORITHM_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
    FIRST_ENTRY(Chm01, CHM01)                                        \
    LAST_ENTRY(Chm02, CHM02)

#define PERFECT_HASH_ALGORITHM_TABLE_ENTRY(ENTRY)     \
    PERFECT_HASH_ALGORITHM_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_ALGORITHM_ENUM(Name, Upper) \
    PerfectHash##Name##AlgorithmId,

typedef enum _PERFECT_HASH_ALGORITHM_ID {
    PerfectHashNullAlgorithmId = 0,
    PERFECT_HASH_ALGORITHM_TABLE_ENTRY(EXPAND_AS_ALGORITHM_ENUM)
    PerfectHashInvalidAlgorithmId,
} PERFECT_HASH_ALGORITHM_ID;
typedef PERFECT_HASH_ALGORITHM_ID *PPERFECT_HASH_ALGORITHM_ID;

//
// Provide a simple inline algorithm validation routine.
//

FORCEINLINE
BOOLEAN
IsValidPerfectHashAlgorithmId(
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId
    )
{
    return (
        AlgorithmId > PerfectHashNullAlgorithmId &&
        AlgorithmId < PerfectHashInvalidAlgorithmId
    );
}

//
// Define a seed masks structure.  The number of elements must match the maximum
// number of seeds used by all hash functions (currently 8).
//

#define MAX_NUMBER_OF_SEEDS 8

typedef struct _SEED_MASKS {
    LONG Mask1;
    LONG Mask2;
    LONG Mask3;
    LONG Mask4;
    LONG Mask5;
    LONG Mask6;
    LONG Mask7;
    LONG Mask8;
} SEED_MASKS;
typedef SEED_MASKS *PSEED_MASKS;
typedef const SEED_MASKS *PCSEED_MASKS;

FORCEINLINE
BOOLEAN
IsValidSeedMasks(
    _In_ PCSEED_MASKS Masks
    )
{
    return (Masks->Mask1 != -1);
}

//
// Define an X-macro for hash functions.  The ENTRY macros receive the following
// parameters: (Name, NumberOfSeeds, SeedMasks).
//

#define NO_SEED_MASKS { -1, }

#define DECL_SEED_MASKS(m1, m2, m3, m4, m5, m6, m7, m8) \
    { m1, m2, m3, m4, m5, m6, m7, m8 }

#define PERFECT_HASH_HASH_FUNCTION_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
    FIRST_ENTRY(                                                         \
        MultiplyShiftR,                                                  \
        3,                                                               \
        DECL_SEED_MASKS(0, 0, 0x1f1f, 0, 0, 0, 0, 0)                     \
    )                                                                    \
    ENTRY(                                                               \
        MultiplyShiftRX,                                                 \
        3,                                                               \
        DECL_SEED_MASKS(0, 0, 0x1f1f, 0, 0, 0, 0, 0)                     \
    )                                                                    \
    ENTRY(                                                               \
        Mulshrolate2RX,                                                  \
        3,                                                               \
        DECL_SEED_MASKS(0, 0, 0x1f1f1f1f, 0, 0, 0, 0, 0)                 \
    )                                                                    \
    ENTRY(                                                               \
        Mulshrolate4RX,                                                  \
        5,                                                               \
        DECL_SEED_MASKS(0, 0, 0x1f1f1f1f, 0, 0, 0, 0, 0)                 \
    )                                                                    \
    ENTRY(                                                               \
        XorShiftMultiplyRX,                                              \
        3,                                                               \
        DECL_SEED_MASKS(0, 0, 0x1f1f1f1f, 0, 0, 0, 0, 0)                 \
    )                                                                    \
    LAST_ENTRY(                                                          \
        MultiplyXorShiftMultiplyRX,                                      \
        5,                                                               \
        DECL_SEED_MASKS(0, 0, 0x1f1f1f1f, 0, 0, 0, 0, 0)                 \
    )

#define PERFECT_HASH_HASH_FUNCTION_TABLE_ENTRY(ENTRY)     \
    PERFECT_HASH_HASH_FUNCTION_TABLE(ENTRY, ENTRY, ENTRY)

#define PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(ENTRY) \
    ENTRY(MultiplyShiftR)                                  \
    ENTRY(MultiplyShiftRX)                                 \
    ENTRY(Mulshrolate2RX)                                  \
    ENTRY(Mulshrolate4RX)                                  \
    ENTRY(XorShiftMultiplyRX)                              \
    ENTRY(MultiplyXorShiftMultiplyRX)

//
// Architectural notes on the curated symmetric hash function set (and why
// retired/asymmetric variants must not be reintroduced):
//
// 1. Symmetric 2-leg execution & why odd-leg variants (Mulshrolate1RX and
//    Mulshrolate3RX) were permanently culled:
//
//    CHM 2-graph lookups evaluate two independent dataflow chains (Vertex1 and
//    Vertex2) in parallel across superscalar CPU ports, SIMD lanes, and GPU
//    warps before combining TABLE_DATA[Vertex1] + TABLE_DATA[Vertex2].  Lookup
//    latency is therefore governed by max(lat(Vertex1), lat(Vertex2)).
//
//    - MultiplyShiftRX acts as the symmetric "0RX" baseline (1 multiply +
//      shared >> HashShift per leg, zero AND mask).
//    - Asymmetric odd-step hashes (such as Mulshrolate1RX with 1 rotate on
//      Vertex1 while leaving Vertex2 unrotated, or Mulshrolate3RX with 2
//      multiplies on Vertex1 and 1 multiply on Vertex2) pay the full
//      critical-path latency of the deeper Vertex1 chain while leaving the
//      parallel execution pipe underutilized on Vertex2.  In Mulshrolate1RX,
//      Vertex2 degenerates to plain (Key * Seed2) >> s with zero downward
//      high-to-low bit mixing; in Mulshrolate3RX, Vertex2 lacks the second
//      post-rotate multiply, so for odd Seed2, rotr32(Key * Seed2, r) >> s
//      discards the top (32 - r) bits of Key whenever r >= 32 - s and rotates
//      low product bits (bit 0 has fixed parity (Key & 1)) into surviving
//      vertex bits whenever 1 <= r < 32 - s, paying 4RX critical-path latency
//      for 2RX Vertex2 mixing quality.  Do not reintroduce odd-leg variants.
//
// 2. Default odd multiplicands & normalized shift/rotate bytes:
//
//    Over Z / 2^32 Z, multiplication x -> (x * S) mod 2^32 is bijective iff S
//    is odd.  An even multiplier S = 2^k * u annihilates the top k bits of the
//    input and forces the bottom k bits of the product to 0; if followed by
//    rotr32(..., r) >> s (1 <= r <= 32 - s), those constant 0 bits rotate into
//    surviving bit-planes of the vertex index, rendering half (or more) of the
//    vertex array unreachable.  Likewise, a zero rotation count (r == 0) leaves
//    Key * S unrotated in 2RX and collapses (Key * S1) * S4 into
//    Key * (S1 * S4 mod 2^32) in 4RX by associativity, while a zero xorshift
//    count (r == 0) evaluates x ^ (x >> 0) == 0, collapsing the entire leg to
//    constant 0.  The solver therefore normalizes multiplicative seeds to odd
//    values (with an even-attempt singly-even alternation on one unpinned
//    multiplier in Classic non-bipartite mode on MultiplyShiftRX, or on
//    MultiplyShiftR / Mulshrolate2RX when both legs share the same 5-bit
//    shift/rotate count, avoiding guaranteed odd-multiplier 0x80000000
//    fixed-point self-loops whenever the shifted/rotated 0x80000000 bit
//    remains nonzero) and normalizes shift/rotate bytes into [1, 31] for
//    rotational/xorshift hashes and FastRange MultiplyShiftR, or
//    [0, HashShift] for power-of-two MultiplyShiftR.  After 64 attempts at a
//    given table size, every 4th attempt falls back to raw unfiltered RNG seed
//    draws so keysets requiring zero rotation or even multipliers remain
//    solvable (unless --DisableOddSeeds / DisableOddSeeds is
//    explicitly requested; the memory-safety Seed3.Byte1 >= HashShift clamp on
//    non-FastRange RX hashes always applies).
//
// 3. Why XorShiftMultiplyRX and MultiplyXorShiftMultiplyRX complement
//    Mulshrolate2RX and Mulshrolate4RX:
//
//    Pure rotate-multiply rotr32(Key * S1, r) * S4 cyclically permutes disjoint
//    bitfields without XORing them, remaining piecewise affine inside each
//    residue class Key === c (mod 2^r).  Alternating GF(2) bitwise XOR-shift
//    x ^ (x >> r) with Z / 2^32 Z carry multiplication mixes high bits directly
//    into low bit-planes before carry propagation, breaking linearity over both
//    rings simultaneously in both 1-multiply (XorShiftMultiplyRX) and
//    2-multiply (MultiplyXorShiftMultiplyRX) forms while vectorizing cleanly
//    with native logical shifts and XORs (avoiding variable-rotate emulation on
//    AVX2 and ARM64 NEON).
//
// 4. Legacy Crc32*, Jenkins*, Djb*, Fnv, and post-whitened Scratch (AESENC(Key,
//    Seed), where AddRoundKey runs after SubBytes/MixColumns and thus produces
//    isomorphic graphs across all seeds unless pre-whitened) were retired for
//    poor cross-platform portability or poor graph-solving performance.
//

#define EXPAND_AS_HASH_FUNCTION_ENUM(Name, NumberOfSeeds, SeedMasks) \
    PerfectHashHash##Name##FunctionId,

//
// Define an enumeration for identifying which hash function variant to use.
//

typedef enum _PERFECT_HASH_HASH_FUNCTION_ID {

    //
    // Explicitly define a null algorithm to take the 0-index slot.
    // This makes enum validation easier.
    //

    PerfectHashNullHashFunctionId               = 0,

    //
    // Begin valid hash functions.
    //

    PERFECT_HASH_HASH_FUNCTION_TABLE_ENTRY(EXPAND_AS_HASH_FUNCTION_ENUM)

    //
    // End valid hash functions.
    //

    //
    // N.B. Keep the next value last.
    //

    PerfectHashInvalidHashFunctionId,

} PERFECT_HASH_HASH_FUNCTION_ID;
typedef PERFECT_HASH_HASH_FUNCTION_ID *PPERFECT_HASH_HASH_FUNCTION_ID;

//
// Provide a simple inline hash function validation routine.
//

FORCEINLINE
BOOLEAN
IsValidPerfectHashHashFunctionId(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    )
{
    return (
        HashFunctionId > PerfectHashNullHashFunctionId &&
        HashFunctionId < PerfectHashInvalidHashFunctionId
    );
}

//
// The final 'AND' of a vertex value by a hash mask can be avoided for hash
// functions that right-shift their final value by "32 minus the number
// of trailing zeros of the number of vertices".  This yields slightly faster
// final compiled routines, as it avoids the need to do additional AND mask
// operations.
//
// E.g. HologramWorld-31016.keys has 32768 edges and 65536 vertices.  65536
//      has 16 trailing zeros, thus, if the final operation of a hash function
//      is the right-shift the final vertex value by 16 (32 - 16 = 16), there
//      is no need to then also do a logical AND 0xffff operation.  512 keys
//      would result in a final right-shift of 23 (1 << 9 = 512; 32 - 9 = 23).
//

FORCEINLINE
BOOLEAN
IsAndHashMaskRequired(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    )
{
    return !(
        HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId ||
        HashFunctionId == PerfectHashHashMulshrolate2RXFunctionId ||
        HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId ||
        HashFunctionId == PerfectHashHashXorShiftMultiplyRXFunctionId ||
        HashFunctionId == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId
    );
}

#define EXPAND_AS_GOOD_HASH_FUNCTION_CASE(Name) \
    case PerfectHashHash##Name##FunctionId:     \
        return TRUE;

FORCEINLINE
BOOLEAN
IsGoodPerfectHashHashFunctionId(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    )
{
    switch ((ULONG)HashFunctionId) {
        PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(
            EXPAND_AS_GOOD_HASH_FUNCTION_CASE
        );
        default:
            return FALSE;
    }
}

#undef EXPAND_AS_GOOD_HASH_FUNCTION_CASE


//
// Define the seed mask counts structure, which inherits from VALUE_ARRAY.
//

typedef struct _SEED_MASK_COUNTS {

    //
    // Begin VALUE_ARRAY.
    //

    _Writable_elements_(NumberOfValues)
    PULONG Values;
    ULONG NumberOfValues;
    ULONG ValueSizeInBytes;

    //
    // End VALUE_ARRAY.  SEED_MASK_COUNTS-specific fields start here.
    //

    _Field_range_(1, 8) BYTE SeedNumber;
    _Field_range_(1, 4) BYTE ByteNumber;

    USHORT Padding1;

    //
    // Total sum of all counts in the values array.
    //

    ULONG Total;

    //
    // Cumulative sum of counts in the values array.
    //

    ULONG Cumulative[32];

    //
    // String representation of the counts with spaces instead of commas.  The
    // struct owns the underlying Buffer pointer and must free it during param
    // deallocation.
    //

    UNICODE_STRING CountsString;

} SEED_MASK_COUNTS;
typedef SEED_MASK_COUNTS *PSEED_MASK_COUNTS;
typedef const SEED_MASK_COUNTS *PCSEED_MASK_COUNTS;

//
// Mask IDs are stored in .pht1 files and used by FFI callers.  Keep the
// retired Modulus name in the lookup table so And retains its ordinal.
//

#define PERFECT_HASH_MASK_FUNCTION_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
    FIRST_ENTRY(Modulus, MODULUS)                                        \
    LAST_ENTRY(And, AND)

#define PERFECT_HASH_MASK_FUNCTION_TABLE_ENTRY(ENTRY)     \
    PERFECT_HASH_MASK_FUNCTION_TABLE(ENTRY, ENTRY, ENTRY)

typedef enum _PERFECT_HASH_MASK_FUNCTION_ID {
    PerfectHashNullMaskFunctionId = 0,
    PerfectHashModulusMaskFunctionId = 1,  // Retired.  Do not reuse.
    PerfectHashAndMaskFunctionId = 2,
    PerfectHashInvalidMaskFunctionId,
} PERFECT_HASH_MASK_FUNCTION_ID;
typedef PERFECT_HASH_MASK_FUNCTION_ID
      *PPERFECT_HASH_MASK_FUNCTION_ID;

C_ASSERT(PerfectHashAndMaskFunctionId == 2);

//
// The former Modulus predicate has been removed.  Use this support
// check for dispatch.  To identify a retired record, compare its ID
// directly with PerfectHashModulusMaskFunctionId.
//

FORCEINLINE
BOOLEAN
IsSupportedPerfectHashMaskFunctionId(
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId
    )
{
    return MaskFunctionId == PerfectHashAndMaskFunctionId;
}

FORCEINLINE
BOOLEAN
IsValidPerfectHashMaskFunctionId(
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId
    )
{
    return IsSupportedPerfectHashMaskFunctionId(MaskFunctionId);
}

//
// Define the PERFECT_HASH_CONTEXT interface.  This interface is responsible for
// encapsulating threadpool resources and allows perfect hash table solutions to
// be found in parallel.  An instance of this interface must be provided to the
// PERFECT_HASH_TABLE interface's creation routine.
//

DECLARE_COMPONENT(Context, PERFECT_HASH_CONTEXT);

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_SET_MAXIMUM_CONCURRENCY)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG MaximumConcurrency
    );
typedef PERFECT_HASH_CONTEXT_SET_MAXIMUM_CONCURRENCY
      *PPERFECT_HASH_CONTEXT_SET_MAXIMUM_CONCURRENCY;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_GET_MAXIMUM_CONCURRENCY)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _Out_ PULONG MaximumConcurrency
    );
typedef PERFECT_HASH_CONTEXT_GET_MAXIMUM_CONCURRENCY
      *PPERFECT_HASH_CONTEXT_GET_MAXIMUM_CONCURRENCY;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_SET_BASE_OUTPUT_DIRECTORY)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PCUNICODE_STRING BaseOutputDirectory
    );
typedef PERFECT_HASH_CONTEXT_SET_BASE_OUTPUT_DIRECTORY
      *PPERFECT_HASH_CONTEXT_SET_BASE_OUTPUT_DIRECTORY;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_GET_BASE_OUTPUT_DIRECTORY)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _Inout_ PPERFECT_HASH_DIRECTORY *BaseOutputDirectory
    );
typedef PERFECT_HASH_CONTEXT_GET_BASE_OUTPUT_DIRECTORY
      *PPERFECT_HASH_CONTEXT_GET_BASE_OUTPUT_DIRECTORY;

//
// Define the context bulk-create flags.
//

typedef union _PERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // Normally, after a table has been successfully created, it is tested
        // (i.e. the table's Test() method is invoked).  When this bit is set,
        // testing is not performed.
        //

        ULONG SkipTestAfterCreate:1;

        //
        // When set, compiles each successfully-created table as part of the
        // bulk create operation (i.e. invokes the table's Compile() method).
        //
        // N.B. Requires msbuild.exe on the PATH; currently generates a cryptic
        //      error when this is not the case.
        //

        ULONG Compile:1;

        //
        // When set, creates a low-memory resource notification handle that
        // will be signaled when the system is running low on memory, which
        // will immediately terminate any table creation operation in progress
        // in order to relieve memory pressure.
        //
        // N.B. Windows only.
        //

        ULONG MonitorLowMemory:1;

        //
        // Enumerate only .txt inputs. The default scan selects .keys files.
        //

        ULONG TextKeys:1;

        //
        // Unused bits.
        //

        ULONG Unused:28;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS
      *PPERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS;

FORCEINLINE
HRESULT
IsValidContextBulkCreateFlags(
    _In_ PPERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS BulkCreateFlags
    )
{

    if (!ARGUMENT_PRESENT(BulkCreateFlags)) {
        return E_POINTER;
    }

    if (BulkCreateFlags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

//
// Define the context table-create flags.
//

typedef union _PERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // Normally, after a table has been successfully created, it is tested
        // (i.e. the table's Test() method is invoked).  When this bit is set,
        // testing is not performed.
        //

        ULONG SkipTestAfterCreate:1;

        //
        // When set, compiles the table after successful creation (i.e. invokes
        // the table's Compile() method).
        //
        // N.B. Requires msbuild.exe on the PATH; currently generates a cryptic
        //      error when this is not the case.
        //
        // N.B. Compilation can take anywhere from 5-15 seconds per table.
        //

        ULONG Compile:1;

        //
        // When set, creates a low-memory resource notification handle that
        // will be signaled when the system is running low on memory, which
        // will immediately terminate any table creation operation in progress
        // in order to relieve memory pressure.
        //
        // N.B. Windows only.
        //

        ULONG MonitorLowMemory:1;

        //
        // Unused bits.
        //

        ULONG Unused:29;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS
      *PPERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS;

FORCEINLINE
HRESULT
IsValidContextTableCreateFlags(
    _In_ PPERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS ContextTableCreateFlags
    )
{

    if (!ARGUMENT_PRESENT(ContextTableCreateFlags)) {
        return E_POINTER;
    }

    if (ContextTableCreateFlags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

//
// Define the table create flags.
//

typedef union _PERFECT_HASH_TABLE_CREATE_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONGLONG)) {

        //
        // When set, disables the default "first solved graph wins" behavior
        // and enables the "find best memory coverage" behavior.  This must
        // be used in conjunction with create table parameters that specify
        // the number of attempts at finding a best solution, as well as a
        // predicate for evaluating what constitutes "best" (e.g. highest
        // number of empty cache lines in the final assigned array).  This
        // option is considerably more CPU intensive than the "first graph
        // wins" behavior, as the create table routine will not return until
        // it has attempted the requested number of solutions.
        //
        // N.B. "Best" is being used in the relative sense here, i.e. there
        //      are no guarantees that the resulting table *is* actually the
        //      best (best what?  best performing?); only that it was the
        //      table with the highest/lowest value for a given predicate.
        //
        // N.B. See ../src/PerfectHash/Graph.h for some more information about
        //      the best memory coverage behavior.
        //

        ULONGLONG FindBestGraph:1;

        //
        // When set, skips the internal graph verfication check that ensures a
        // valid perfect hash solution has been found (i.e. with no collisions
        // across the entire key set).  This means that perfect hash tables
        // could be created that subsequently fail their self-test via the
        // Table->Vtbl->Test() routine, or their compiled perfect hash table
        // test .exe file fails.
        //
        // N.B. Once a given algorithm, hash function, and masking type have
        //      been observed to generate valid solutions, it is safe to assume
        //      all future solutions found will be valid, assuming no changes to
        //      the parameters or underlying implementations.
        //

        ULONGLONG SkipGraphVerification:1;

        //
        // When set, indicates that the resulting table will not be used after
        // creation.  That is, none of the table's hash methods (e.g. Index(),
        // Lookup(), Insert() etc) will be used after the table's Create()
        // method returns.
        //
        // Setting this flag allows the table creation routine to omit various
        // buffer allocations and memory copies in order to get the table into
        // a state where it can be used as if Load() were called on it.
        //
        // If this flag is set, any attempts at calling the hash vtbl methods
        // like Index() etc will result in an access violation.
        //

        ULONGLONG CreateOnly:1;

        //
        // When set, tries to allocate the table data using large pages.  This
        // only applies to the post-create instance of the table, assuming the
        // CreateOnly flag is not set.
        //
        // Analogous to TryLargePagesForTableData flag in table load flags.
        //

        ULONGLONG TryLargePagesForTableData:1;

        //
        // When set, tries to allocate the values array using large pages.
        // This only applies to the post-create instance of the table, assuming
        // the CreateOnly flag is not set.
        //
        // Analogous to TryLargePagesForValuesArray flag in table load flags.
        //

        ULONGLONG TryLargePagesForValuesArray:1;

        ULONGLONG Reserved:2;

        //
        // When set, incorporates the number of table elements (i.e. the size)
        // of the winning perfect hash solution into the final output name.
        //

        ULONGLONG IncludeNumberOfTableElementsInOutputPath:1;

        //
        // When set, skip generation of the .pht1 and supporting source
        // files. Opt-in --JsonOutput telemetry remains independent.
        //

        ULONGLONG NoFileIo:1;

        //
        // When set, does not print any console output related to table creation
        // (i.e. the normal dots, dashes etc., or any best graph output).
        //
        // N.B. Incompatible with flag Quiet.
        //

        ULONGLONG Silent:1;

        //
        // Enables redundant checks in the routine that determines whether or
        // not a generated graph is acyclic.  This shouldn't be necessary in
        // normal operation.  It may help identify bugs during development of
        // the graph solving logic, though.
        //

        ULONGLONG Paranoid:1;

        //
        // Skips calculating assigned memory coverage when in "first graph wins"
        // mode.
        //

        ULONGLONG SkipMemoryCoverageInFirstGraphWinsMode:1;

        //
        // When set, tries to allocate the edge and vertex arrays used by graphs
        // during solving using large pages.
        //

        ULONGLONG TryLargePagesForGraphEdgeAndVertexArrays:1;

        //
        // When set, tries to allocate the table data used by graphs during
        // solving using large pages.
        //

        ULONGLONG TryLargePagesForGraphTableData:1;

        //
        // Formerly omitted the CSV row when table creation failed.
        // Opt-in --JsonOutput JSONL telemetry replaces CSV output.
        // This bit is reserved and must be zero.
        //

        ULONGLONG ReservedOmitCsvRowIfTableCreateFailed:1;

        //
        // Formerly omitted the CSV row when table creation succeeded.
        // Opt-in --JsonOutput JSONL telemetry replaces CSV output.
        // This bit is reserved and must be zero.
        //

        ULONGLONG ReservedOmitCsvRowIfTableCreateSucceeded:1;

        //
        // When set, causes the C preprocessor macro CPH_INDEX_ONLY to be
        // defined, which has the effect of omitting the compiled perfect hash
        // routines that deal with the underlying table values array (i.e. any
        // routine other than Index(); Insert(), Lookup(), Delete(), etc), as
        // well as the array itself.  This will result in a size reduction of
        // the final compiled perfect hash binary.  It is intended to be used
        // if you only need the Index() routine and will be managing your own
        // table values independently.
        //

        ULONGLONG IndexOnly:1;

        //
        // When set, uses a shared read-write section for the table values
        // array in the compiled perfect hash table C files.  This will result
        // in the values array being visible across multiple processes.
        //
        // N.B. Has no effect if --IndexOnly is also specified.
        //

        ULONGLONG UseRwsSectionForTableValues:1;

        //
        // When set, uses implementations of RtlCopyPages and RtlFillPages that
        // use non-temporal hints.  Only applies when running on AMD64.  See
        // ../src/PerfectHash/RtlCopyPages_x64.asm and RtlFillPages_x64.asm for
        // more info.
        //

        ULONGLONG UseNonTemporalAvx2Routines:1;

        //
        // Formerly disabled the CSV output file.
        // Opt-in --JsonOutput JSONL telemetry replaces CSV output.
        // This bit is reserved and must be zero.
        //

        ULONGLONG ReservedDisableCsvOutputFile:1;

        //
        // When TableElements specifies a power-of-two table, use the
        // default edge count instead of half the requested vertex count.
        // FastRange ignores this flag and uses one edge per key.
        //

        ULONGLONG ClampNumberOfEdges:1;

        //
        // When set, uses the original (slower) seeded hash routines (the ones
        // that return an HRESULT return code and write the hash value to an
        // output parameter) -- as opposed to using the newer, faster, "Ex"
        // version of the hash routines.
        //
        // N.B. This flag is incompatible with HashAllKeysFirst.
        //

        ULONGLONG UseOriginalSeededHashRoutines:1;

        //
        // When set, changes the graph solving logic such that vertices (i.e.
        // hash values) are generated for all keys up-front, prior to graph
        // construction.  (Experimental.)
        //
        // N.B. This flag is incompatible with UseOriginalSeededHashRoutines.
        //

        ULONGLONG HashAllKeysFirst:1;

        //
        // When set, allocates the memory for the vertex pairs array with
        // write-combine page protection.
        //
        // N.B. Only applies when HashAllKeysFirst is set.  Incompatible with
        //      TryLargePagesForVertexPairs.
        //

        ULONGLONG EnableWriteCombineForVertexPairs:1;

        //
        // When set, automatically changes the page protection of the vertex
        // pairs array (after successful hashing of all keys without any vertex
        // collisions) from PAGE_READWRITE|PAGE_WRITECOMBINE to PAGE_READONLY.
        //
        // N.B. Only applies when the flags EnableWriteCombineForVertexPairs
        //      and HashAllKeysFirst is set.
        //

        ULONGLONG RemoveWriteCombineAfterSuccessfulHashKeys:1;

        //
        // When set, tries to allocate the array for vertex pairs using large
        // pages.
        //
        // N.B. Only applies when HashAllKeysFirst is set.  Incompatible with
        //      EnableWriteCombineForVertexPairs.
        //

        ULONGLONG TryLargePagesForVertexPairs:1;

        //
        // When set, if a non-zero value is available in the table's predicted
        // attempts field (which will be the case if a solutions-found ratio has
        // been supplied), use it to limit the maximum concurrency used when
        // dispatching parallel graph solving attempts.
        //

        ULONGLONG TryUsePredictedAttemptsToLimitMaxConcurrency:1;

        //
        // When set, if uses a random seed obtained from the operating system to
        // initialize the selected RNG.  Requires --Rng.
        //

        ULONGLONG RngUseRandomStartSeed:1;

        //
        // When set, tries to use optimized AVX2 routines for hashing keys, if
        // applicable.
        //
        // N.B. Only applies when HashAllKeysFirst is set.
        //
        // N.B. Currently only implemented for the MultiplyShiftR hash function.
        //

        ULONGLONG TryUseAvx2HashFunction:1;

        //
        // When set, tries to use optimized AVX512 routines for hashing keys, if
        // applicable.
        //
        // N.B. Only applies when HashAllKeysFirst is set.
        //
        // N.B. Currently only implemented for the MultiplyShiftR hash function.
        //

        ULONGLONG TryUseAvx512HashFunction:1;

        //
        // When set, tries to use the hash JIT interface for hashing keys.
        //
        // N.B. Only applies when HashAllKeysFirst is set.
        //

        ULONGLONG TryUseJitHashFunction:1;

        //
        // When set, disables automatically using the AVX2 version of the
        // calculate memory coverage routine.
        //

        ULONGLONG DoNotTryUseAvx2MemoryCoverageFunction:1;

        //
        // When set, disables the best graph console output and only prints the
        // normal dots and dashes etc.
        //
        // N.B. Incompatible with flag Silent.
        //

        ULONGLONG Quiet:1;

        //
        // When set, includes the table keys in the generated compiled perfect
        // hash table DLL.
        //

        ULONGLONG IncludeKeysInCompiledDll:1;

        //
        // When set, disables saving the table values if function hooking is
        // active and the callback DLL has a TableValues export (which it will
        // if it's a perfect hash compiled DLL).
        //

        ULONGLONG DisableSavingCallbackTableValues:1;

        //
        // When set, disables any attempt at using the 16-bit hashing mechanisms
        // if the right conditions exist.
        //

        ULONGLONG DoNotTryUseHash16Impl:1;

        //
        // When set, always try to respect the kernel runtime limit (supplied
        // via --CuDevicesKernelRuntimeTargetInMilliseconds), even if the
        // device indicates it has no kernel runtime limit (i.e. is in TCC
        // mode).  Only applies to GPU solver graphs.
        //

        ULONGLONG AlwaysRespectCuKernelRuntimeLimit:1;

        //
        // When set, waits for gdb to attach before attempting any graph
        // solving.  When this is set, prohibits cuda-gdb from being used.
        // If cuda-gdb is desired, see WaitForCudaGdb. flag.
        //

        ULONGLONG WaitForGdb:1;

        //
        // When set, waits for cuda-gdb to attach before attempting any graph
        // solving.  Incompatible with WaitForGdb flag.  If you want to use
        // gdb for debugging the non-CUDA kernel portions, also supply the
        // UseGdbForHostDebugging flag.
        //

        ULONGLONG WaitForCudaGdb:1;

        //
        // When set, indicates the desire to use gdb for debugging the non-CUDA
        // kernel portions of the graph solving process.  Only applies when the
        // WaitForCudaGdb flag is set.
        //

        ULONGLONG UseGdbForHostDebugging:1;

        //
        // For Chm02, check CPU key insertion, validate the GPU peel order
        // and run an independent CPU peel. Assignment and verification
        // stay on the GPU.
        //

        ULONGLONG CompareGpuAndCpuGraphs:1;

        //
        // Disable ARM64 NEON for the HashAllKeysFirst solver.
        //

        ULONGLONG DoNotTryUseNeonHashFunction:1;

        //
        // When set, partitions the CHM 2-graph into two disjoint vertex
        // halves [0, m/2) and [m/2, m), eliminating v1 == v2 self-loops,
        // enabling native zero-key solving for multiplicative/rotational
        // hash families, and improving solve probability with zero extra
        // lookup instructions.
        //

        ULONGLONG UseBipartiteGraph:1;

        //
        // When set, enables Lemire FastRange32 non-power-of-two bipartite
        // vertex sizing (implies UseBipartiteGraph), eliminating the 2x/4x
        // power-of-two memory cliff and extending 16-bit Assigned16 tables
        // up to 65,536 keys via modular wraparound addition.
        //

        ULONGLONG UseFastRange:1;

        //
        // When set, disables the default normalization of random multiplicative
        // seeds to odd 32-bit integers (with Classic even-attempt singly-even
        // alternation on MultiplyShiftRX and equal-5-bit-count MultiplyShiftR /
        // Mulshrolate2RX), shift/rotate bytes ([1, 31] for rotational/xorshift
        // hashes and FastRange MultiplyShiftR; [0, HashShift] for power-of-two
        // MultiplyShiftR), and the post-64-attempt 1-in-4 raw RNG fallback,
        // reverting all attempts to unfiltered RNG seed draws for A/B
        // benchmarking while retaining the non-FastRange RX
        // Seed3.Byte1 >= HashShift memory-safety clamp.
        //

        ULONGLONG DisableOddSeeds:1;

        //
        // Write the table and its :Info stream without generating source
        // or build files. JSONL telemetry and verification are independent.
        // Incompatible with NoFileIo.
        //

        ULONGLONG BinaryOnly:1;
        ULONGLONG UseCacheSkew:1;
        ULONGLONG DisableCacheSkew:1;

        //
        // After the first winner, use frequent sorted key deltas to skip
        // unlikely multiplier pairs for minimum windowed locality.
        //

        ULONGLONG UseKeyDeltaPreFilter:1;

        //
        // Time the distinct finalists on this CPU before saving a Chm01
        // table. TuneBestGraph implies FindBestGraph. Record an explicit
        // FirstGraphWins request so the two options conflict in either
        // order. A zero-initialized flags word still selects first-wins.
        //

        ULONGLONG TuneBestGraph:1;
        ULONGLONG FirstGraphWins:1;

        //
        // Use the assigned-array HighestScore winner as the second
        // finalist. Implies TuneBestGraph with the three-rule shortlist
        // and LowestWindowedEndpointCacheLines as the primary.
        //

        ULONGLONG TuneBestGraphWithScore:1;

        //
        // Use multi-GPU Fixed-Seed1 collision contraction for classic
        // power-of-two MultiplyShiftRX solving under Chm02.
        //

        ULONGLONG UseFixedSeed1Contraction:1;
        ULONGLONG Unused:11;
    };

    LONGLONG AsLongLong;
    ULONGLONG AsULongLong;
} PERFECT_HASH_TABLE_CREATE_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_CREATE_FLAGS) == sizeof(ULONGLONG));
typedef PERFECT_HASH_TABLE_CREATE_FLAGS
      *PPERFECT_HASH_TABLE_CREATE_FLAGS;

FORCEINLINE
HRESULT
LoadDefaultTableCreateFlags(
    _In_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags
    )
{

    if (!ARGUMENT_PRESENT(TableCreateFlags)) {
        return E_POINTER;
    }

    TableCreateFlags->HashAllKeysFirst = TRUE;
    TableCreateFlags->TryUseAvx2HashFunction = TRUE;
    TableCreateFlags->TryUseAvx512HashFunction = TRUE;
    TableCreateFlags->IncludeKeysInCompiledDll = TRUE;
    TableCreateFlags->UseRwsSectionForTableValues = TRUE;

    return S_OK;
}

FORCEINLINE
HRESULT
IsValidTableCreateFlags(
    _In_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags
    )
{

    if (!ARGUMENT_PRESENT(TableCreateFlags) ||
        TableCreateFlags->Reserved ||
        TableCreateFlags->ReservedOmitCsvRowIfTableCreateFailed ||
        TableCreateFlags->ReservedOmitCsvRowIfTableCreateSucceeded ||
        TableCreateFlags->ReservedDisableCsvOutputFile) {
        return PH_E_INVALID_TABLE_CREATE_FLAGS;
    }

    if ((TableCreateFlags->TuneBestGraph ||
         TableCreateFlags->TuneBestGraphWithScore) &&
        (TableCreateFlags->FirstGraphWins ||
         TableCreateFlags->UseOriginalSeededHashRoutines)) {
        return PH_E_INVALID_TABLE_CREATE_FLAGS;
    }

    if (TableCreateFlags->UseCacheSkew && TableCreateFlags->DisableCacheSkew) {
        return PH_E_INVALID_TABLE_CREATE_FLAGS;
    }

    if (TableCreateFlags->UseFixedSeed1Contraction &&
        (TableCreateFlags->UseFastRange ||
         TableCreateFlags->UseBipartiteGraph ||
         TableCreateFlags->UseOriginalSeededHashRoutines ||
         TableCreateFlags->DisableOddSeeds ||
         TableCreateFlags->FindBestGraph ||
         TableCreateFlags->TuneBestGraph ||
         TableCreateFlags->TuneBestGraphWithScore)) {
        return PH_E_INVALID_TABLE_CREATE_FLAGS;
    }

    if (TableCreateFlags->BinaryOnly && TableCreateFlags->NoFileIo) {
        return PH_E_INVALID_TABLE_CREATE_FLAGS;
    }

    if (TableCreateFlags->Silent && TableCreateFlags->Quiet) {
        return PH_E_SILENT_INCOMPATIBLE_WITH_QUIET;
    }

    if (TableCreateFlags->UseOriginalSeededHashRoutines &&
        TableCreateFlags->HashAllKeysFirst) {
        return PH_E_HASH_ALL_KEYS_FIRST_INCOMPAT_WITH_ORIG_SEEDED_HASH_ROUTINES;
    }

    if (!TableCreateFlags->HashAllKeysFirst) {

        //
        // The flags related to vertex pairs are not applicable when we're not
        // hashing all keys up-front (as that's the only time when we use a
        // vertex pair array).
        //

        if (TableCreateFlags->TryLargePagesForVertexPairs ||
            TableCreateFlags->EnableWriteCombineForVertexPairs ||
            TableCreateFlags->RemoveWriteCombineAfterSuccessfulHashKeys) {
            return PH_E_VERTEX_PAIR_FLAGS_REQUIRE_HASH_ALL_KEYS_FIRST;
        }

        //
        // Likewise for the flag related to AVX hash function routines.
        //

        if (TableCreateFlags->TryUseAvx2HashFunction) {
            return PH_E_TRY_USE_AVX2_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST;
        }

        if (TableCreateFlags->TryUseAvx512HashFunction) {
            return PH_E_TRY_USE_AVX512_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST;
        }

        if (TableCreateFlags->TryUseJitHashFunction) {
            return PH_E_TRY_USE_JIT_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST;
        }

    } else if (TableCreateFlags->TryLargePagesForVertexPairs) {

        //
        // We can't use write-combine page protection on vertex pairs if they're
        // backed by large pages.
        //

        if (TableCreateFlags->EnableWriteCombineForVertexPairs) {
            return PH_E_CANT_WRITE_COMBINE_VERTEX_PAIRS_WHEN_LARGE_PAGES;
        }

    } else if (TableCreateFlags->RemoveWriteCombineAfterSuccessfulHashKeys) {

        //
        // If write-combining hasn't been requested for vertex pairs, it makes
        // no sense to request automatic write-combine removal.
        //

        if (!TableCreateFlags->EnableWriteCombineForVertexPairs) {
            return PH_E_REMOVE_WRITE_COMBINE_REQUIRES_ENABLE_WRITE_COMBINE;
        }

    }

    return S_OK;
}

//
// Define the table load flags.
//

typedef union _PERFECT_HASH_TABLE_LOAD_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, tries to allocate the table data using large pages.  The
        // caller is responsible for ensuring the process can create large pages
        // first by enabling the lock memory privilege.  If large pages can't be
        // allocated (because the lock memory privilege hasn't been enabled, or
        // there are insufficient large pages available to the system), the
        // table data will be accessed via the normal memory-mapped address of
        // the underlying file.
        //
        // To determine whether or not the large page allocation was successful,
        // check the TableDataUsesLargePages bit of PERFECT_HASH_TABLE_FLAGS
        // enum (the flags can be obtained after loading via the GetFlags() vtbl
        // function).
        //

        ULONG TryLargePagesForTableData:1;

        //
        // As above, but for the values array (i.e. the memory used to save the
        // values inserted into the table via Insert()).  Corresponds to the
        // ValuesArrayUsesLargePages bit of PERFECT_HASH_TABLE_FLAGS.
        //

        ULONG TryLargePagesForValuesArray:1;

        //
        // Unused bits.
        //

        ULONG Unused:30;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_TABLE_LOAD_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_LOAD_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_TABLE_LOAD_FLAGS *PPERFECT_HASH_TABLE_LOAD_FLAGS;

FORCEINLINE
HRESULT
IsValidTableLoadFlags(
    _In_ PPERFECT_HASH_TABLE_LOAD_FLAGS LoadFlags
    )
{
    if (!ARGUMENT_PRESENT(LoadFlags)) {
        return E_POINTER;
    }

    if (LoadFlags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

//
// Define table compilation flags.
//

//
// Define max ISA for JIT compilation.
//

typedef enum _PERFECT_HASH_JIT_MAX_ISA_ID {

    //
    // Auto-select the host CPU features.
    //

    PerfectHashJitMaxIsaAuto = 0,

    //
    // Cap JIT code generation at AVX.
    //

    PerfectHashJitMaxIsaAvx,

    //
    // Cap JIT code generation at AVX2.
    //

    PerfectHashJitMaxIsaAvx2,

    //
    // Cap JIT code generation at AVX-512.
    //

    PerfectHashJitMaxIsaAvx512,

    //
    // Cap JIT code generation at NEON (AArch64 ASIMD).
    //

    PerfectHashJitMaxIsaNeon,

    //
    // Cap JIT code generation at SVE.
    //

    PerfectHashJitMaxIsaSve,

    //
    // Cap JIT code generation at SVE2.
    //

    PerfectHashJitMaxIsaSve2,

    //
    // N.B. Keep the next value last.
    //

    PerfectHashInvalidJitMaxIsa,

} PERFECT_HASH_JIT_MAX_ISA_ID;
typedef PERFECT_HASH_JIT_MAX_ISA_ID *PPERFECT_HASH_JIT_MAX_ISA_ID;

FORCEINLINE
BOOLEAN
IsValidPerfectHashJitMaxIsaId(
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID JitMaxIsa
    )
{
    return (
        JitMaxIsa >= PerfectHashJitMaxIsaAuto &&
        JitMaxIsa < PerfectHashInvalidJitMaxIsa
    );
}

typedef union _PERFECT_HASH_TABLE_COMPILE_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, ignores any optimized assembly routines available for
        // compilation and uses the standard C routines.  If no assembly
        // routine has been written for the given table configuration (i.e.
        // algorithm, hash function and masking type), setting this bit has no
        // effect.
        //

        ULONG IgnoreAssembly:1;

        //
        // When set, compiles an in-memory, online JIT representation of the
        // table using LLVM.
        //

        ULONG Jit:1;

        //
        // When set, indicates the LLVM backend should be used for JIT
        // compilation.
        //

        ULONG JitBackendLlvm:1;

        //
        // When set, indicates the RawDog backend should be used for JIT
        // compilation.
        //

        ULONG JitBackendRawDog:1;

        //
        // When set, compiles the Index64() routine (keys must have been
        // downsized from 64-bit to 32-bit for this to be valid).
        //

        ULONG JitIndex64:1;

        //
        // When set, compiles a 2-wide Index32() routine.
        //

        ULONG JitIndex32x2:1;

        //
        // When set, compiles a 4-wide Index32() routine.
        //

        ULONG JitIndex32x4:1;

        //
        // When set, compiles an 8-wide Index32() routine.
        //

        ULONG JitIndex32x8:1;

        //
        // When set, compiles a 16-wide Index32() routine.
        //

        ULONG JitIndex32x16:1;

        //
        // When set, compiles a vectorized 2-wide Index32() routine.
        //

        ULONG JitVectorIndex32x2:1;

        //
        // When set, compiles a vectorized 4-wide Index32() routine.
        //

        ULONG JitVectorIndex32x4:1;

        //
        // When set, compiles a vectorized 8-wide Index32() routine.
        //

        ULONG JitVectorIndex32x8:1;

        //
        // When set, compiles a bound SeededHashEx() routine.
        //

        ULONG JitHashEx:1;

        //
        // When set, compiles a 4-wide bound SeededHashEx() routine.
        //

        ULONG JitHashEx32x4:1;

        //
        // When set, compiles an 8-wide bound SeededHashEx() routine.
        //

        ULONG JitHashEx32x8:1;

        //
        // When set, compiles a 16-wide bound SeededHashEx() routine.
        //

        ULONG JitHashEx32x16:1;

        //
        // When set, compiles a vectorized 4-wide bound SeededHashEx() routine.
        //

        ULONG JitVectorHashEx32x4:1;

        //
        // When set, compiles a vectorized 8-wide bound SeededHashEx() routine.
        //

        ULONG JitVectorHashEx32x8:1;

        //
        // When set, compiles a vectorized 16-wide bound SeededHashEx() routine.
        //

        ULONG JitVectorHashEx32x16:1;

        //
        // When set, compiles a bound SeededHash16Ex() routine.
        //

        ULONG JitHash16Ex:1;

        //
        // When set, compiles a 4-wide bound SeededHash16Ex() routine.
        //

        ULONG JitHash16Ex32x4:1;

        //
        // When set, compiles an 8-wide bound SeededHash16Ex() routine.
        //

        ULONG JitHash16Ex32x8:1;

        //
        // When set, compiles a 16-wide bound SeededHash16Ex() routine.
        //

        ULONG JitHash16Ex32x16:1;

        //
        // When set, compiles a vectorized 4-wide bound SeededHash16Ex()
        // routine.
        //

        ULONG JitVectorHash16Ex32x4:1;

        //
        // When set, compiles a vectorized 8-wide bound SeededHash16Ex()
        // routine.
        //

        ULONG JitVectorHash16Ex32x8:1;

        //
        // When set, compiles a vectorized 16-wide bound SeededHash16Ex()
        // routine.
        //

        ULONG JitVectorHash16Ex32x16:1;

        //
        // Optionally caps the maximum ISA used by the JIT backend.
        //

        ULONG JitMaxIsa:3;

        //
        // Install the new index JIT only if every requested 32-bit batch
        // width is available. A failed compile preserves the previous index.
        //

        ULONG JitRequireRequestedWidth:1;

        //
        // Unused bits.
        //

        ULONG Unused:2;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_TABLE_COMPILE_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_COMPILE_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_TABLE_COMPILE_FLAGS *PPERFECT_HASH_TABLE_COMPILE_FLAGS;

FORCEINLINE
HRESULT
IsValidTableCompileFlags(
    _In_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags
    )
{
    if (!ARGUMENT_PRESENT(CompileFlags)) {
        return E_POINTER;
    }

    if (CompileFlags->Unused != 0) {
        return E_FAIL;
    }

    if (CompileFlags->JitBackendLlvm &&
        CompileFlags->JitBackendRawDog) {
        return E_FAIL;
    }

    if (!IsValidPerfectHashJitMaxIsaId(
        (PERFECT_HASH_JIT_MAX_ISA_ID)CompileFlags->JitMaxIsa)) {
        return E_FAIL;
    }

    return S_OK;
}

//
// Define an X-macro for random number generators.  The ENTRY macros receive
// the following parameters: (Name, Upper).
//

#define PERFECT_HASH_RNG_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
    FIRST_ENTRY(System, SYSTEM)                                \
    LAST_ENTRY(Philox43210, PHILOX43210)

#define PERFECT_HASH_RNG_TABLE_ENTRY(ENTRY)     \
    PERFECT_HASH_RNG_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_RNG_ENUM(Name, Upper) \
    PerfectHashRng##Name##Id,

//
// Define an enumeration for identifying which random number generator to use.
//

typedef enum _PERFECT_HASH_RNG_ID {

    //
    // Explicitly define a null ID to take the 0-index slot.
    //

    PerfectHashNullRngId = 0,

    //
    // Begin valid RNGs.
    //

    PERFECT_HASH_RNG_TABLE_ENTRY(EXPAND_AS_RNG_ENUM)

    //
    // End valid RNGs.
    //

    //
    // N.B.  Keep the next value last.
    //

    PerfectHashInvalidRngId,

} PERFECT_HASH_RNG_ID;
typedef PERFECT_HASH_RNG_ID *PPERFECT_HASH_RNG_ID;

//
// Provide a simple inline RNG validation routine.
//

FORCEINLINE
BOOLEAN
IsValidPerfectHashRngId(
    _In_ PERFECT_HASH_RNG_ID RngId
    )
{
    return (
        RngId > PerfectHashNullRngId &&
        RngId < PerfectHashInvalidRngId
    );
}

//
// Declare the RNG component.
//

DECLARE_COMPONENT(Rng, RNG);

//
// Define RNG function typedefs.
//

typedef union _RNG_FLAGS {
    struct {

        //
        // When set, indicates new seeds should be obtained from the system
        // random number generator during the RNG initialization routines (e.g.
        // InitializePseudo()).  This is set automatically when the command line
        // parameter --RngUseRandomStartSeed is supplied.
        //
        // Invariant: When set, UseDefaultStartSeed must not be set.
        //

        ULONG UseRandomStartSeed:1;

        //
        // When set, indicates the default random seed should be used.  This is
        // set automatically if both --RngSeed and --RngUseRandomStartSeed are
        // not present on the command line.
        //
        // Invariant: When set, UseRandomStartSeed must not be set.
        //

        ULONG UseDefaultStartSeed:1;

        //
        // Unused bits.
        //

        ULONG Unused:30;

    };
    LONG AsLong;
    ULONG AsULong;
} RNG_FLAGS;
C_ASSERT(sizeof(RNG_FLAGS) == sizeof(ULONG));
typedef RNG_FLAGS *PRNG_FLAGS;

FORCEINLINE
HRESULT
IsValidRngFlags(
    _In_ PRNG_FLAGS Flags
    )
{
    if (!ARGUMENT_PRESENT(Flags)) {
        return E_POINTER;
    }

    if (Flags->Unused != 0) {
        return E_FAIL;
    }

    if (Flags->UseRandomStartSeed != FALSE) {
        if (Flags->UseDefaultStartSeed != FALSE) {
            return E_INVALIDARG;
        }
    }

    return S_OK;
}

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE RNG_INITIALIZE_PSEUDO)(
    _In_ PRNG Rng,
    _In_ PERFECT_HASH_RNG_ID RngId,
    _In_ PRNG_FLAGS Flags,
    _In_ ULONGLONG Seed,
    _In_ ULONGLONG Subsequence,
    _In_ ULONGLONG Offset
    );
typedef RNG_INITIALIZE_PSEUDO *PRNG_INITIALIZE_PSEUDO;

typedef
_Must_inspect_result_
_Success_(return >= 0)
_At_(SizeOfBufferInBytes, _Pre_satisfies_(SizeOfBufferInBytes % 4 == 0))
HRESULT
(STDAPICALLTYPE RNG_GENERATE_RANDOM_BYTES)(
    _In_ PRNG Rng,
    _In_ SIZE_T SizeOfBufferInBytes,
    _Out_writes_(SizeOfBufferInBytes) PBYTE Buffer
    );
typedef RNG_GENERATE_RANDOM_BYTES *PRNG_GENERATE_RANDOM_BYTES;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE RNG_GET_CURRENT_OFFSET)(
    _In_ PRNG Rng,
    _Out_ PULONGLONG Offset
    );
typedef RNG_GET_CURRENT_OFFSET *PRNG_GET_CURRENT_OFFSET;

//
// Define the RNG vtable.
//

typedef struct _RNG_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(RNG);
    PRNG_INITIALIZE_PSEUDO InitializePseudo;
    PRNG_GENERATE_RANDOM_BYTES GenerateRandomBytes;
    PRNG_GET_CURRENT_OFFSET GetCurrentOffset;
} RNG_VTBL;
typedef RNG_VTBL *PRNG_VTBL;

//
// Define an X-macro for CURAND random number generators.  The ENTRY macros
// receive the following parameters: (Name, Upper, IsImplemented).
//

#define PERFECT_HASH_CU_RNG_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
    FIRST_ENTRY(Philox43210, PHILOX43210, TRUE)                   \
    ENTRY(XorWow, XORWOW, FALSE)                                  \
    ENTRY(MRG32k3a, MRG32K3A, FALSE)                              \
    ENTRY(MTGP32, MTGP32, FALSE)                                  \
    ENTRY(Sobol32, SOBOL32, FALSE)                                \
    ENTRY(Sobol64, SOBOL64, FALSE)                                \
    LAST_ENTRY(Scratch, SCRATCH, FALSE)

#define PERFECT_HASH_CU_RNG_TABLE_ENTRY(ENTRY)     \
    PERFECT_HASH_CU_RNG_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_CU_RNG_ENUM(Name, Upper, IsImplemented) \
    PerfectHashCuRng##Name##Id,

//
// Define an enumeration for identifying which CUDA random number generator
// to use.
//

typedef enum _PERFECT_HASH_CU_RNG_ID {

    //
    // Explicitly define a null ID to take the 0-index slot.
    //

    PerfectHashNullCuRngId = 0,

    //
    // Begin valid RNGs.
    //

    PERFECT_HASH_CU_RNG_TABLE_ENTRY(EXPAND_AS_CU_RNG_ENUM)

    //
    // End valid RNGs.
    //

    //
    // N.B.  Keep the next value last.
    //

    PerfectHashInvalidCuRngId,

} PERFECT_HASH_CU_RNG_ID;
typedef PERFECT_HASH_CU_RNG_ID *PPERFECT_HASH_CU_RNG_ID;

//
// Provide a simple inline RNG validation routine.
//

FORCEINLINE
BOOLEAN
IsValidPerfectHashCuRngId(
    _In_ PERFECT_HASH_CU_RNG_ID RngId
    )
{
    return (
        RngId > PerfectHashNullCuRngId &&
        RngId < PerfectHashInvalidCuRngId
    );
}

//
// Define the X-macro for table create parameters.
//

//
// Retain retired ordinals for callers built against older headers.
// Their names occupy slots in the lookup array, but the IDs are invalid.
//

#define TABLE_CREATE_PARAMETER_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
    FIRST_ENTRY(Reserved1)                                           \
    ENTRY(Reserved2)                                                 \
    ENTRY(Reserved3)                                                 \
    ENTRY(MinAttempts)                                               \
    ENTRY(MaxAttempts)                                               \
    ENTRY(FixedAttempts)                                             \
    ENTRY(TargetNumberOfSolutions)                                   \
    ENTRY(BestCoverageAttempts)                                      \
    ENTRY(BestCoverageType)                                          \
    ENTRY(MaxNumberOfEqualBestGraphs)                                \
    ENTRY(MinNumberOfKeysForFindBestGraph)                           \
    ENTRY(KeysSubset)                                                \
    ENTRY(MainWorkThreadpoolPriority)                                \
    ENTRY(FileWorkThreadpoolPriority)                                \
    ENTRY(Seeds)                                                     \
    ENTRY(ValueSizeInBytes)                                          \
    ENTRY(KeySizeInBytes)                                            \
    ENTRY(SolutionsFoundRatio)                                       \
    ENTRY(GraphImpl)                                                 \
    ENTRY(Rng)                                                       \
    ENTRY(RngSeed)                                                   \
    ENTRY(RngSubsequence)                                            \
    ENTRY(RngOffset)                                                 \
    ENTRY(Seed3Byte1MaskCounts)                                      \
    ENTRY(Seed3Byte2MaskCounts)                                      \
    ENTRY(MaxSolveTimeInSeconds)                                     \
    ENTRY(Reserved27)                                                \
    ENTRY(FunctionHookCallbackDllPath)                               \
    ENTRY(FunctionHookCallbackFunctionName)                          \
    ENTRY(FunctionHookCallbackIgnoreRip)                             \
    ENTRY(BestCoverageTargetValue)                                   \
    ENTRY(CuRng)                                                     \
    ENTRY(CuRngSeed)                                                 \
    ENTRY(CuRngSubsequence)                                          \
    ENTRY(CuRngOffset)                                               \
    ENTRY(CuConcurrency)                                             \
    ENTRY(CuPtxPath)                                                 \
    ENTRY(CuDevices)                                                 \
    ENTRY(CuDevicesBlocksPerGrid)                                    \
    ENTRY(CuDevicesThreadsPerBlock)                                  \
    ENTRY(CuDevicesKernelRuntimeTargetInMilliseconds)                \
    ENTRY(CuCudaDevRuntimeLibPath)                                   \
    ENTRY(CuNumberOfRandomHostSeeds)                                 \
    ENTRY(Remark)                                                    \
    ENTRY(CuAttemptShard)                                            \
    ENTRY(FastRangeBank1Ratio)                                       \
    ENTRY(FastRangeBank2Ratio)                                       \
    ENTRY(FastRangeBank1Elements)                                    \
    ENTRY(FastRangeBank2Elements)                                    \
    ENTRY(FastRangeAsymmetryPreset)                                  \
    ENTRY(BestCoverageDtlbEntries)                                   \
    ENTRY(TuneBestGraphOrder)                                        \
    ENTRY(BestGraphShortlistCount)                                   \
    ENTRY(MaxSolveAttempts)                                          \
    ENTRY(TableElements)                                             \
    ENTRY(JsonOutput)                                                \
    LAST_ENTRY(ResultsCallback)

#define MIN_BEST_COVERAGE_DTLB_ENTRIES 16u
#define DEFAULT_BEST_COVERAGE_DTLB_ENTRIES 64u
#define MAX_BEST_COVERAGE_DTLB_ENTRIES 256u

typedef enum _PERFECT_HASH_TUNE_BEST_GRAPH_ORDER {
    TuneBestGraphOrderAuto = 0,
    TuneBestGraphOrderSorted,
    TuneBestGraphOrderRandom
} PERFECT_HASH_TUNE_BEST_GRAPH_ORDER;

typedef enum _PERFECT_HASH_FAST_RANGE_ASYMMETRY_PRESET {
    FastRangePresetNone,
    FastRangePresetAuto,
    FastRangePresetL1,
    FastRangePresetL2,
    FastRangePresetL3
} PERFECT_HASH_FAST_RANGE_ASYMMETRY_PRESET;

#define TABLE_CREATE_PARAMETER_TABLE_ENTRY(ENTRY)     \
    TABLE_CREATE_PARAMETER_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_TABLE_CREATE_PARAMETER_ENUM(Name) \
    TableCreateParameter##Name##Id,                 \
    PerfectHashTableCreateParameter##Name##Id =     \
        TableCreateParameter##Name##Id,

//
// N.B. We need the PerfectHashTable prefix in order for certain X-macro
//      consumers to work, however, the final name is inconveniently long,
//      so we also export identical enum names with the prefix removed.
//

typedef enum _PERFECT_HASH_TABLE_CREATE_PARAMETER_ID {
    TableCreateParameterNullId = 0,
    PerfectHashNullTableCreateParameterId = TableCreateParameterNullId,

    TABLE_CREATE_PARAMETER_TABLE_ENTRY(EXPAND_AS_TABLE_CREATE_PARAMETER_ENUM)

    TableCreateParameterInvalidId,
    PerfectHashInvalidTableCreateParameterId = TableCreateParameterInvalidId,
} PERFECT_HASH_TABLE_CREATE_PARAMETER_ID;

FORCEINLINE
BOOLEAN
IsValidPerfectHashTableCreateParameterId(
    _In_ PERFECT_HASH_TABLE_CREATE_PARAMETER_ID TableCreateParameter
    )
{
    return (
        TableCreateParameter > TableCreateParameterReserved3Id &&
        TableCreateParameter != TableCreateParameterReserved27Id &&
        TableCreateParameter < TableCreateParameterInvalidId
    );
}

//
// Define an X-macro for the best coverage types.  The ENTRY macros receive
// (Name, Comparison, Comparator) as their arguments, e.g.:
//
//      (NumberOfEmptyPages,            Highest, >)
//      (NumberOfPagesUsedByKeysSubset, Lowest,  <)
//
// N.B. See GraphRegisterSolved() for how these predicates are used in
//      registering the best graph, which should give more clarity to the
//      role of the X-macro.
//

#define LEGACY_BEST_COVERAGE_TYPE_TABLE(FIRST_ENTRY, ENTRY)           \
    FIRST_ENTRY(NumberOfEmptyPages, Highest, >)                       \
    ENTRY(NumberOfEmptyLargePages, Highest, >)                        \
    ENTRY(NumberOfEmptyCacheLines, Highest, >)                        \
    ENTRY(NumberOfEmptyPages, Lowest, <)                              \
    ENTRY(NumberOfEmptyLargePages, Lowest, <)                         \
    ENTRY(NumberOfEmptyCacheLines, Lowest, <)                         \
    ENTRY(NumberOfUsedPages, Highest, >)                              \
    ENTRY(NumberOfUsedLargePages, Highest, >)                         \
    ENTRY(NumberOfUsedCacheLines, Highest, >)                         \
    ENTRY(NumberOfUsedPages, Lowest, <)                               \
    ENTRY(NumberOfUsedLargePages, Lowest, <)                          \
    ENTRY(NumberOfUsedCacheLines, Lowest, <)                          \
    ENTRY(MaxGraphTraversalDepth, Highest, >)                         \
    ENTRY(MaxGraphTraversalDepth, Lowest, <)                          \
    ENTRY(TotalGraphTraversals, Highest, >)                           \
    ENTRY(TotalGraphTraversals, Lowest, <)                            \
    ENTRY(NumberOfEmptyVertices, Highest, >)                          \
    ENTRY(NumberOfEmptyVertices, Lowest, <)                           \
    ENTRY(NumberOfCollisionsDuringAssignment, Highest, >)             \
    ENTRY(NumberOfCollisionsDuringAssignment, Lowest, <)              \
    ENTRY(MaxAssignedPerCacheLineCount, Highest, >)                   \
    ENTRY(MaxAssignedPerCacheLineCountForKeysSubset, Highest, >)      \
    ENTRY(MaxAssignedPerCacheLineCount, Lowest, <)                    \
    ENTRY(MaxAssignedPerCacheLineCountForKeysSubset, Lowest, <)       \
    ENTRY(NumberOfPagesUsedByKeysSubset, Lowest, <)                   \
    ENTRY(NumberOfLargePagesUsedByKeysSubset, Lowest, <)              \
    ENTRY(NumberOfCacheLinesUsedByKeysSubset, Lowest, <)              \
    ENTRY(NumberOfPagesUsedByKeysSubset, Highest, >)                  \
    ENTRY(NumberOfLargePagesUsedByKeysSubset, Highest, >)             \
    ENTRY(NumberOfCacheLinesUsedByKeysSubset, Highest, >)             \
    ENTRY(PredictedNumberOfFilledCacheLines, Lowest, <)               \
    ENTRY(PredictedNumberOfFilledCacheLines, Highest, >)              \
    ENTRY(Slope, Lowest, <)                                           \
    ENTRY(Slope, Highest, >)                                          \
    ENTRY(Score, Lowest , <)                                          \
    ENTRY(Score, Highest , >)                                         \
    ENTRY(Rank, Lowest , <)                                           \
    ENTRY(Rank, Highest , >)                                          \
    ENTRY(NumberOfEmptyGpuSectors, Highest, >)                        \
    ENTRY(NumberOfEmptyGpuCacheLines, Highest, >)                     \
    ENTRY(NumberOfEmptyGpuSectors, Lowest, <)                         \
    ENTRY(NumberOfEmptyGpuCacheLines, Lowest, <)                      \
    ENTRY(NumberOfUsedGpuSectors, Highest, >)                         \
    ENTRY(NumberOfUsedGpuCacheLines, Highest, >)                      \
    ENTRY(NumberOfUsedGpuSectors, Lowest, <)                          \
    ENTRY(NumberOfUsedGpuCacheLines, Lowest, <)                       \
    ENTRY(MaxAssignedPerGpuSectorCount, Highest, >)                   \
    ENTRY(MaxAssignedPerGpuSectorCountForKeysSubset, Highest, >)      \
    ENTRY(MaxAssignedPerGpuSectorCount, Lowest, <)                    \
    ENTRY(MaxAssignedPerGpuSectorCountForKeysSubset, Lowest, <)       \
    ENTRY(MaxAssignedPerGpuCacheLineCount, Highest, >)                \
    ENTRY(MaxAssignedPerGpuCacheLineCountForKeysSubset, Highest, >)   \
    ENTRY(MaxAssignedPerGpuCacheLineCount, Lowest, <)                 \
    ENTRY(MaxAssignedPerGpuCacheLineCountForKeysSubset, Lowest, <)    \
    ENTRY(NumberOfGpuSectorsUsedByKeysSubset, Lowest, <)              \
    ENTRY(NumberOfGpuCacheLinesUsedByKeysSubset, Lowest, <)           \
    ENTRY(NumberOfGpuSectorsUsedByKeysSubset, Highest, >)             \
    ENTRY(NumberOfGpuCacheLinesUsedByKeysSubset, Highest, >)          \
    ENTRY(GpuSectorScore, Lowest, <)                                  \
    ENTRY(GpuSectorScore, Highest, >)                                 \
    ENTRY(GpuSectorRank, Lowest, <)                                   \
    ENTRY(GpuSectorRank, Highest, >)                                  \
    ENTRY(NumberOfEndpointUsedCacheLines, Lowest, <)                  \
    ENTRY(NumberOfEndpointUsedCacheLines, Highest, >)                 \
    ENTRY(NumberOfEndpointEmptyCacheLines, Highest, >)                \
    ENTRY(NumberOfEndpointEmptyCacheLines, Lowest, <)                 \
    ENTRY(NumberOfKeysWithVerticesMappingToSameCacheLine, Highest, >) \
    ENTRY(NumberOfKeysWithVerticesMappingToSameCacheLine, Lowest, <)  \
    ENTRY(WindowedEndpointCacheLines, Lowest, <)                      \
    ENTRY(WindowedEndpointCacheLines, Highest, >)                     \
    ENTRY(HardwareLocalityScore, Highest, >)                          \
    ENTRY(HardwareLocalityScore, Lowest, <)

#define EXTENDED_BEST_COVERAGE_TYPE_TABLE(ENTRY, LAST_ENTRY) \
    ENTRY(WindowedEndpointPages, Lowest, <)                  \
    ENTRY(WindowedEndpointPages, Highest, >)                 \
    ENTRY(EndpointReadConcentration, Highest, >)             \
    ENTRY(EndpointReadConcentration, Lowest, <)              \
    ENTRY(SimulatedDtlbMisses, Lowest, <)                    \
    ENTRY(SimulatedDtlbMisses, Highest, >)                   \
    LAST_ENTRY(GpuSectorsThenCacheLines, Lowest, <)

#define BEST_COVERAGE_TYPE_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
    LEGACY_BEST_COVERAGE_TYPE_TABLE(FIRST_ENTRY, ENTRY)          \
    EXTENDED_BEST_COVERAGE_TYPE_TABLE(ENTRY, LAST_ENTRY)

#define BEST_COVERAGE_TYPE_TABLE_ENTRY(ENTRY)     \
    BEST_COVERAGE_TYPE_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_BEST_COVERAGE_TYPE_ENUM(Name, Comparison, Comparator) \
    BestCoverageType##Comparison##Name##Id,                             \
    PerfectHashTableBestCoverageType##Comparison##Name##Id =            \
        BestCoverageType##Comparison##Name##Id,

//
// N.B. We need the PerfectHashTable prefix in order for certain X-macro
//      consumers to work, however, the final name is inconveniently long,
//      so we also export identical enum names with the prefix removed.
//

typedef enum _PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID {
    BestCoverageTypeNullId = 0,
    PerfectHashNullBestCoverageTypeId = BestCoverageTypeNullId,

    BEST_COVERAGE_TYPE_TABLE_ENTRY(EXPAND_AS_BEST_COVERAGE_TYPE_ENUM)

    BestCoverageTypeInvalidId,
    PerfectHashInvalidBestCoverageTypeId = BestCoverageTypeInvalidId,
} PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID;

FORCEINLINE
BOOLEAN
IsValidPerfectHashBestCoverageTypeId(
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType
    )
{
    return (
        CoverageType > BestCoverageTypeNullId &&
        CoverageType < BestCoverageTypeInvalidId
    );
}

FORCEINLINE
BOOLEAN
DoesBestCoverageTypeRequireKeysSubset(
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type
    )
{
    return (
        Type ==
          BestCoverageTypeHighestMaxAssignedPerCacheLineCountForKeysSubsetId ||
        Type ==
          BestCoverageTypeLowestMaxAssignedPerCacheLineCountForKeysSubsetId  ||
        Type ==
          BestCoverageTypeHighestMaxAssignedPerGpuSectorCountForKeysSubsetId ||
        Type ==
          BestCoverageTypeLowestMaxAssignedPerGpuSectorCountForKeysSubsetId  ||
        Type ==
          BestCoverageTypeHighestMaxAssignedPerGpuCacheLineCountForKeysSubsetId
                                                                             ||
        Type ==
          BestCoverageTypeLowestMaxAssignedPerGpuCacheLineCountForKeysSubsetId
                                                                             ||
        Type == BestCoverageTypeLowestNumberOfPagesUsedByKeysSubsetId        ||
        Type == BestCoverageTypeLowestNumberOfLargePagesUsedByKeysSubsetId   ||
        Type == BestCoverageTypeLowestNumberOfCacheLinesUsedByKeysSubsetId   ||
        Type == BestCoverageTypeLowestNumberOfGpuSectorsUsedByKeysSubsetId   ||
        Type == BestCoverageTypeLowestGpuSectorsThenCacheLinesId             ||
        Type == BestCoverageTypeLowestNumberOfGpuCacheLinesUsedByKeysSubsetId ||
        Type == BestCoverageTypeHighestNumberOfPagesUsedByKeysSubsetId       ||
        Type == BestCoverageTypeHighestNumberOfLargePagesUsedByKeysSubsetId  ||
        Type == BestCoverageTypeHighestNumberOfCacheLinesUsedByKeysSubsetId  ||
        Type == BestCoverageTypeHighestNumberOfGpuSectorsUsedByKeysSubsetId  ||
        Type == BestCoverageTypeHighestNumberOfGpuCacheLinesUsedByKeysSubsetId
    );
}

FORCEINLINE
BOOLEAN
IsSeedMaskCountParameter(
    _In_ PERFECT_HASH_TABLE_CREATE_PARAMETER_ID Id
    )
{
    return (
        Id == TableCreateParameterSeed3Byte1MaskCountsId ||
        Id == TableCreateParameterSeed3Byte2MaskCountsId
    );
}

FORCEINLINE
BOOLEAN
DoesTableCreateParameterRequireDeallocation(
    _In_ PERFECT_HASH_TABLE_CREATE_PARAMETER_ID Id
    )
{

    //
    // All parameters that accept comma-separated lists require deallocation.
    //

    return (
        Id == TableCreateParameterKeysSubsetId ||
        Id == TableCreateParameterSeedsId ||
        Id == TableCreateParameterCuDevicesId ||
        Id == TableCreateParameterCuDevicesBlocksPerGridId ||
        Id == TableCreateParameterCuDevicesThreadsPerBlockId ||
        Id == TableCreateParameterCuDevicesKernelRuntimeTargetInMillisecondsId ||
        IsSeedMaskCountParameter(Id)
    );
}

FORCEINLINE
BOOLEAN
DoesBestCoverageTypeUseValueArray(
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType
    )
{
    return (
        DoesBestCoverageTypeRequireKeysSubset(CoverageType)
    );
}

FORCEINLINE
BOOLEAN
DoesBestCoverageTypeUseDouble(
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type
    )
{
    return (
        Type == BestCoverageTypeLowestSlopeId                              ||
        Type == BestCoverageTypeHighestSlopeId                             ||
        Type == BestCoverageTypeLowestPredictedNumberOfFilledCacheLinesId  ||
        Type == BestCoverageTypeHighestPredictedNumberOfFilledCacheLinesId ||
        Type == BestCoverageTypeLowestRankId                               ||
        Type == BestCoverageTypeHighestRankId                              ||
        Type == BestCoverageTypeLowestGpuSectorRankId                      ||
        Type == BestCoverageTypeHighestGpuSectorRankId                     ||
        Type == BestCoverageTypeLowestWindowedEndpointCacheLinesId         ||
        Type == BestCoverageTypeHighestWindowedEndpointCacheLinesId        ||
        Type == BestCoverageTypeHighestHardwareLocalityScoreId             ||
        Type == BestCoverageTypeLowestHardwareLocalityScoreId              ||
        Type == BestCoverageTypeLowestWindowedEndpointPagesId              ||
        Type == BestCoverageTypeHighestWindowedEndpointPagesId
    );
}

FORCEINLINE
BOOLEAN
DoesBestCoverageTypeRequireHostVertexPairs(
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type
    )
{
    if (Type ==
        BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId)
    {
        return TRUE;
    }

    if (Type ==
        BestCoverageTypeLowestNumberOfKeysWithVerticesMappingToSameCacheLineId)
    {
        return TRUE;
    }

    return (
        Type == BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId   ||
        Type == BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId  ||
        Type == BestCoverageTypeHighestNumberOfEndpointEmptyCacheLinesId ||
        Type == BestCoverageTypeLowestNumberOfEndpointEmptyCacheLinesId  ||
        Type == BestCoverageTypeLowestWindowedEndpointCacheLinesId       ||
        Type == BestCoverageTypeHighestWindowedEndpointCacheLinesId      ||
        Type == BestCoverageTypeHighestHardwareLocalityScoreId           ||
        Type == BestCoverageTypeLowestHardwareLocalityScoreId            ||
        Type == BestCoverageTypeLowestWindowedEndpointPagesId            ||
        Type == BestCoverageTypeHighestWindowedEndpointPagesId           ||
        Type == BestCoverageTypeHighestEndpointReadConcentrationId       ||
        Type == BestCoverageTypeLowestEndpointReadConcentrationId        ||
        Type == BestCoverageTypeLowestSimulatedDtlbMissesId              ||
        Type == BestCoverageTypeHighestSimulatedDtlbMissesId
    );
}

FORCEINLINE
BOOLEAN
DoesBestCoverageTypeUseULongLong(
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type
    )
{
    return (
        Type == BestCoverageTypeLowestScoreId                      ||
        Type == BestCoverageTypeHighestScoreId                     ||
        Type == BestCoverageTypeLowestGpuSectorScoreId             ||
        Type == BestCoverageTypeHighestGpuSectorScoreId            ||
        Type == BestCoverageTypeHighestEndpointReadConcentrationId ||
        Type == BestCoverageTypeLowestEndpointReadConcentrationId  ||
        Type == BestCoverageTypeLowestSimulatedDtlbMissesId        ||
        Type == BestCoverageTypeHighestSimulatedDtlbMissesId
    );
}

//
// A completed create attempt may report an informational status even when
// it did not produce a usable table. Only SolutionFound makes Seeds and
// the winning graph metrics meaningful.
//

typedef union _PERFECT_HASH_TABLE_CREATE_RESULTS_FLAGS {
    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // The solve returned S_OK. The winning seeds and metrics are valid.
        //

        ULONG SolutionFound:1;

        //
        // The solver stopped at the first solution.
        //

        ULONG FirstGraphWins:1;

        //
        // The solver compared candidates using BestCoverageTypeId.
        //

        ULONG FindBestGraph:1;

        //
        // The coverage predicate scored only the requested keys subset.
        //

        ULONG FindBestMemoryCoverageForKeysSubset:1;

        //
        // The assigned array used 16-bit entries.
        //

        ULONG UsedAssigned16:1;

        //
        // The solver hashed keys with AVX2.
        //

        ULONG UsedAvx2HashFunction:1;

        //
        // The solver hashed keys with AVX-512.
        //

        ULONG UsedAvx512HashFunction:1;

        //
        // The solver hashed keys with NEON.
        //

        ULONG UsedNeonHashFunction:1;

        //
        // The solver used a JIT-compiled hash function.
        //

        ULONG UsedJitHashFunction:1;

        //
        // The solver measured memory coverage with AVX2.
        //

        ULONG UsedAvx2MemoryCoverageFunction:1;

        //
        // A low memory notification stopped the solve.
        //

        ULONG LowMemory:1;

        //
        // A host or device allocation exhausted available memory.
        //

        ULONG OutOfMemory:1;

        //
        // Allocation failed for the graphs or the table values array.
        //

        ULONG OtherMemoryIssue:1;

        //
        // The key set contains zero.
        //

        ULONG KeysBitmapHasZero:1;

        //
        // The set bits of the keys bitmap form a contiguous range.
        //

        ULONG KeysBitmapContiguous:1;

        //
        // Read BestCoverageValueAsDouble instead of BestCoverageValue.
        //

        ULONG BestCoverageValueIsDouble:1;

        //
        // Reserved for future use. Must be zero.
        //

        ULONG Unused:16;

    };
    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_TABLE_CREATE_RESULTS_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_CREATE_RESULTS_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_TABLE_CREATE_RESULTS_FLAGS
      *PPERFECT_HASH_TABLE_CREATE_RESULTS_FLAGS;
typedef const PERFECT_HASH_TABLE_CREATE_RESULTS_FLAGS
      *PCPERFECT_HASH_TABLE_CREATE_RESULTS_FLAGS;

FORCEINLINE
BOOLEAN
IsValidTableCreateResultsFlags(
    _In_ PCPERFECT_HASH_TABLE_CREATE_RESULTS_FLAGS Flags
    )
{
    return Flags->Unused == 0;
}

typedef
struct _Struct_size_bytes_(SizeOfStruct) _PERFECT_HASH_TABLE_CREATE_RESULTS {
    ULONG SizeOfStruct;
    HRESULT TableCreateResult;
    PERFECT_HASH_ALGORITHM_ID AlgorithmId;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId;
    PERFECT_HASH_RNG_ID RngId;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID BestCoverageTypeId;
    ULONG MaximumConcurrency;
    PERFECT_HASH_TABLE_CREATE_RESULTS_FLAGS Flags;
    RNG_FLAGS RngFlags;
    ULONG KeySizeInBytes;
    ULONG OriginalKeySizeInBytes;
    ULONG NumberOfSeeds;
    ULONG Seeds[8];
    ULONG NumberOfUserSeeds;
    ULONG UserSeeds[8];
    ULONGLONG NumberOfKeys;
    ULONGLONG NumberOfEdges;
    ULONGLONG NumberOfVertices;
    ULONGLONG NumberOfKeysInSubset;
    ULONGLONG RngStartSeed;
    ULONGLONG RngStartSubsequence;
    ULONGLONG RngStartOffset;
    ULONGLONG RngWinningSeed;
    ULONGLONG RngWinningSubsequence;
    ULONGLONG RngWinningOffset;
    ULONGLONG RngWinningCurrentOffset;
    ULONGLONG FixedAttempts;
    ULONGLONG MinAttempts;
    ULONGLONG MaxAttempts;
    ULONGLONG Attempts;
    ULONGLONG FailedAttempts;
    ULONGLONG NumberOfSolutionsFound;
    ULONGLONG FirstAttemptSolved;
    ULONGLONG AttemptThatFoundBestGraph;
    ULONGLONG NewBestGraphCount;
    ULONGLONG EqualBestGraphCount;
    ULONGLONG BestCoverageAttempts;
    ULONGLONG PredictedAttempts;
    DOUBLE SolutionsFoundRatio;
    DOUBLE SolveDurationInSeconds;
    ULONGLONG VertexCollisionFailures;
    ULONGLONG WarpVertexCollisionFailures;
    ULONGLONG CyclicGraphFailures;
    ULONGLONG HighestDeletedEdgesCount;
    ULONGLONG NumberOfTableResizeEvents;
    ULONGLONG NumberOfEmptyVertices;
    ULONGLONG NumberOfCollisionsDuringAssignment;
    ULONGLONG MaximumGraphTraversalDepth;
    ULONGLONG GpuAddKeysSuccessButCpuAddKeysFailures;
    ULONGLONG GpuIsAcyclicButCpuIsCyclicFailures;
    ULONGLONG GpuAndCpuAddKeysSuccess;
    ULONGLONG GpuAndCpuIsAcyclicSuccess;
    ULONGLONG AddKeysElapsedCycles;
    ULONGLONG HashKeysElapsedCycles;
    ULONGLONG AddHashedKeysElapsedCycles;
    ULONGLONG AddKeysElapsedMicroseconds;
    ULONGLONG HashKeysElapsedMicroseconds;
    ULONGLONG AddHashedKeysElapsedMicroseconds;
    ULONGLONG SolveMicroseconds;
    ULONGLONG VerifyMicroseconds;
    ULONGLONG CuAddKeysMicroseconds;
    ULONGLONG CuIsAcyclicMicroseconds;
    ULONGLONG CuAssignMicroseconds;
    ULONGLONG CuVerifyMicroseconds;
    ULONGLONG BestCoverageValue;
    DOUBLE BestCoverageValueAsDouble;
    ULONGLONG Score;
    DOUBLE Rank;
    DOUBLE Slope;
    DOUBLE Intercept;
    DOUBLE CorrelationCoefficient;
    DOUBLE PredictedNumberOfFilledCacheLines;
    ULONG TotalNumberOfPages;
    ULONG TotalNumberOfLargePages;
    ULONG TotalNumberOfCacheLines;
    ULONG NumberOfUsedPages;
    ULONG NumberOfUsedLargePages;
    ULONG NumberOfUsedCacheLines;
    ULONG NumberOfEmptyPages;
    ULONG NumberOfEmptyLargePages;
    ULONG NumberOfEmptyCacheLines;
    ULONG TotalNumberOfAssigned;
    DOUBLE WindowedEndpointCacheLines;
    DOUBLE WindowedEndpointPages;
    ULONGLONG EndpointReadConcentration;
    ULONGLONG SimulatedDtlbMisses;
} PERFECT_HASH_TABLE_CREATE_RESULTS;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_CREATE_RESULTS) == 648);
typedef PERFECT_HASH_TABLE_CREATE_RESULTS
      *PPERFECT_HASH_TABLE_CREATE_RESULTS;
typedef const PERFECT_HASH_TABLE_CREATE_RESULTS
      *PCPERFECT_HASH_TABLE_CREATE_RESULTS;

//
// The path and results are borrowed for the duration of the callback.
// In-memory key sets may have no path. Copy the results to retain them.
// TableCreateParameterJsonOutputId is honored only by
// Context->Vtbl->TableCreate and Context->Vtbl->BulkCreate; passing it
// directly to Table->Vtbl->Create returns E_INVALIDARG.
//

typedef
VOID
(STDAPICALLTYPE PERFECT_HASH_TABLE_CREATE_RESULTS_CALLBACK)(
    _In_opt_ PVOID CallbackContext,
    _In_opt_ PCUNICODE_STRING KeysPath,
    _In_ PCPERFECT_HASH_TABLE_CREATE_RESULTS Results
    );
typedef PERFECT_HASH_TABLE_CREATE_RESULTS_CALLBACK
      *PPERFECT_HASH_TABLE_CREATE_RESULTS_CALLBACK;

typedef struct _PERFECT_HASH_TABLE_CREATE_RESULTS_CALLBACK_PARAM {
    PPERFECT_HASH_TABLE_CREATE_RESULTS_CALLBACK Callback;
    PVOID CallbackContext;
} PERFECT_HASH_TABLE_CREATE_RESULTS_CALLBACK_PARAM;
typedef PERFECT_HASH_TABLE_CREATE_RESULTS_CALLBACK_PARAM
      *PPERFECT_HASH_TABLE_CREATE_RESULTS_CALLBACK_PARAM;

typedef struct _PERFECT_HASH_TABLE_CREATE_PARAMETER {
    PERFECT_HASH_TABLE_CREATE_PARAMETER_ID Id;
    ULONG Padding;
    union {
        PVOID AsVoidPointer;
        LONG AsLong;
        ULONG AsULong;
        DOUBLE AsDouble;
        STRING AsString;
        LONGLONG AsLongLong;
        ULONGLONG AsULongLong;
        LARGE_INTEGER AsLargeInteger;
        ULARGE_INTEGER AsULargeInteger;
        UNICODE_STRING AsUnicodeString;
        TP_CALLBACK_PRIORITY AsTpCallbackPriority;
        PERFECT_HASH_RNG_ID AsRngId;
        PERFECT_HASH_CU_RNG_ID AsCuRngId;
        PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID AsBestCoverageType;
        PERFECT_HASH_TUNE_BEST_GRAPH_ORDER AsTuneBestGraphOrder;
        VALUE_ARRAY AsValueArray;
        KEYS_SUBSET AsKeysSubset;
        ULONG AsCuAttemptShard[2];  // Zero-based rank and shard count.
        SEED_MASK_COUNTS AsSeedMaskCounts;
        PERFECT_HASH_TABLE_CREATE_RESULTS_CALLBACK_PARAM AsResultsCallback;
    };
} PERFECT_HASH_TABLE_CREATE_PARAMETER;
typedef PERFECT_HASH_TABLE_CREATE_PARAMETER
      *PPERFECT_HASH_TABLE_CREATE_PARAMETER;

//
// Define table create parameter flags.
//

typedef union _PERFECT_HASH_TABLE_CREATE_PARAMETERS_FLAGS {

    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, indicates at least one seed mask count parameter is
        // present.
        //

        ULONG HasSeedMaskCounts:1;

        //
        // When set, indicates a best coverage target value has been provided.
        //

        ULONG HasBestCoverageTargetValue:1;

        //
        // When set, indicates the integer best coverage target value parameter
        // was populated via AsULongLong rather than AsULong.
        //

        ULONG BestCoverageTargetValueIsULongLong:1;

        //
        // Unused bits.
        //

        ULONG Unused:29;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_TABLE_CREATE_PARAMETERS_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_CREATE_PARAMETERS_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_TABLE_CREATE_PARAMETERS_FLAGS
      *PPERFECT_HASH_TABLE_CREATE_PARAMETERS_FLAGS;

FORCEINLINE
HRESULT
IsValidTableCreateParametersFlags(
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS_FLAGS Flags
    )
{

    if (!ARGUMENT_PRESENT(Flags)) {
        return E_POINTER;
    }

    if (Flags->Unused != 0) {
        return E_FAIL;
    }

    return S_OK;
}

typedef
struct _Struct_size_bytes_(SizeOfStruct) _PERFECT_HASH_TABLE_CREATE_PARAMETERS {
    ULONG SizeOfStruct;
    ULONG NumberOfElements;
    PALLOCATOR Allocator;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Params;
    PERFECT_HASH_TABLE_CREATE_PARAMETERS_FLAGS Flags;
    ULONG Padding1;
} PERFECT_HASH_TABLE_CREATE_PARAMETERS;
typedef PERFECT_HASH_TABLE_CREATE_PARAMETERS
      *PPERFECT_HASH_TABLE_CREATE_PARAMETERS;

//
// Bulk Create
//

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_BULK_CREATE)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PCUNICODE_STRING KeysDirectory,
    _In_ PCUNICODE_STRING BaseOutputDirectory,
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _In_opt_ PPERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS ContextBulkCreateFlags,
    _In_opt_ PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    _In_opt_ PPERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    );
typedef PERFECT_HASH_CONTEXT_BULK_CREATE *PPERFECT_HASH_CONTEXT_BULK_CREATE;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_BULK_CREATE_ARGVW)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG NumberOfArguments,
    _In_ LPWSTR *ArgvW,
    _In_ LPWSTR CommandLineW
    );
typedef PERFECT_HASH_CONTEXT_BULK_CREATE_ARGVW
      *PPERFECT_HASH_CONTEXT_BULK_CREATE_ARGVW;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_EXTRACT_BULK_CREATE_ARGS_FROM_ARGVW)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG NumberOfArguments,
    _In_ LPWSTR *ArgvW,
    _In_ LPWSTR CommandLineW,
    _In_ PUNICODE_STRING KeysDirectory,
    _In_ PUNICODE_STRING BaseOutputDirectory,
    _Inout_ PPERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _Inout_ PPERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _Inout_ PPERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _Inout_ PULONG MaximumConcurrency,
    _Inout_ PPERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS ContextBulkCreateFlags,
    _Inout_ PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    _Inout_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    _Inout_ PPERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    );
typedef PERFECT_HASH_CONTEXT_EXTRACT_BULK_CREATE_ARGS_FROM_ARGVW
      *PPERFECT_HASH_CONTEXT_EXTRACT_BULK_CREATE_ARGS_FROM_ARGVW;

//
// Table Create
//

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_TABLE_CREATE)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PCUNICODE_STRING KeysPath,
    _In_ PCUNICODE_STRING BaseOutputDirectory,
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _In_opt_ PPERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS ContextTableCreateFlags,
    _In_opt_ PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    _In_opt_ PPERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    );
typedef PERFECT_HASH_CONTEXT_TABLE_CREATE *PPERFECT_HASH_CONTEXT_TABLE_CREATE;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_TABLE_CREATE_ARGVW)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG NumberOfArguments,
    _In_ LPWSTR *ArgvW,
    _In_ LPWSTR CommandLineW
    );
typedef PERFECT_HASH_CONTEXT_TABLE_CREATE_ARGVW
      *PPERFECT_HASH_CONTEXT_TABLE_CREATE_ARGVW;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_EXTRACT_TABLE_CREATE_ARGS_FROM_ARGVW)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG NumberOfArguments,
    _In_ LPWSTR *ArgvW,
    _In_ LPWSTR CommandLineW,
    _In_ PUNICODE_STRING KeysPath,
    _In_ PUNICODE_STRING BaseOutputDirectory,
    _Inout_ PPERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _Inout_ PPERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _Inout_ PPERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _Inout_ PULONG MaximumConcurrency,
    _Inout_ PPERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS ContextTableCreateFlags,
    _Inout_ PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    _Inout_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    _Inout_ PPERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    );
typedef PERFECT_HASH_CONTEXT_EXTRACT_TABLE_CREATE_ARGS_FROM_ARGVW
      *PPERFECT_HASH_CONTEXT_EXTRACT_TABLE_CREATE_ARGS_FROM_ARGVW;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_TABLE_CREATE_ARGVA)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG NumberOfArguments,
    _In_ LPSTR *ArgvA
    );
typedef PERFECT_HASH_CONTEXT_TABLE_CREATE_ARGVA
      *PPERFECT_HASH_CONTEXT_TABLE_CREATE_ARGVA;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_CONTEXT_BULK_CREATE_ARGVA)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG NumberOfArguments,
    _In_ LPSTR *ArgvA
    );
typedef PERFECT_HASH_CONTEXT_BULK_CREATE_ARGVA
      *PPERFECT_HASH_CONTEXT_BULK_CREATE_ARGVA;

typedef struct _PERFECT_HASH_CONTEXT_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(PERFECT_HASH_CONTEXT);

    PPERFECT_HASH_CONTEXT_SET_MAXIMUM_CONCURRENCY SetMaximumConcurrency;
    PPERFECT_HASH_CONTEXT_GET_MAXIMUM_CONCURRENCY GetMaximumConcurrency;
    PPERFECT_HASH_CONTEXT_SET_BASE_OUTPUT_DIRECTORY SetBaseOutputDirectory;
    PPERFECT_HASH_CONTEXT_GET_BASE_OUTPUT_DIRECTORY GetBaseOutputDirectory;

    PPERFECT_HASH_CONTEXT_BULK_CREATE BulkCreate;
    PPERFECT_HASH_CONTEXT_BULK_CREATE_ARGVW BulkCreateArgvW;
    PPERFECT_HASH_CONTEXT_EXTRACT_BULK_CREATE_ARGS_FROM_ARGVW
        ExtractBulkCreateArgsFromArgvW;

    PPERFECT_HASH_CONTEXT_TABLE_CREATE TableCreate;

    PPERFECT_HASH_CONTEXT_TABLE_CREATE_ARGVW TableCreateArgvW;
    PPERFECT_HASH_CONTEXT_EXTRACT_TABLE_CREATE_ARGS_FROM_ARGVW
        ExtractTableCreateArgsFromArgvW;

    //
    // N.B. These two routines will only be present on non-Windows platforms.
    //

    PPERFECT_HASH_CONTEXT_TABLE_CREATE_ARGVA TableCreateArgvA;
    PPERFECT_HASH_CONTEXT_BULK_CREATE_ARGVA BulkCreateArgvA;

} PERFECT_HASH_CONTEXT_VTBL;
typedef PERFECT_HASH_CONTEXT_VTBL *PPERFECT_HASH_CONTEXT_VTBL;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _PERFECT_HASH_CONTEXT {
    PPERFECT_HASH_CONTEXT_VTBL Vtbl;
} PERFECT_HASH_CONTEXT;
typedef PERFECT_HASH_CONTEXT *PPERFECT_HASH_CONTEXT;
#endif

//
// Define the PERFECT_HASH_TABLE interface.
//

DECLARE_COMPONENT(Table, PERFECT_HASH_TABLE);

typedef struct _PERFECT_HASH_TABLE PERFECT_HASH_TABLE;
typedef PERFECT_HASH_TABLE *PPERFECT_HASH_TABLE;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_CREATE)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    );
typedef PERFECT_HASH_TABLE_CREATE *PPERFECT_HASH_TABLE_CREATE;

//
// Load maps the table and its information stream.  Keep both files
// unchanged until all readers have released the table.
//

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_LOAD)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_opt_ PPERFECT_HASH_TABLE_LOAD_FLAGS LoadFlags,
    _In_ PCUNICODE_STRING Path,
    _In_opt_ PPERFECT_HASH_KEYS Keys
    );
typedef PERFECT_HASH_TABLE_LOAD *PPERFECT_HASH_TABLE_LOAD;

//
// Define the table flags enum and associated function pointer to obtain the
// flags from a created or loaded table.
//

typedef union _PERFECT_HASH_TABLE_FLAGS {
    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, indicates the table was created via a context.
        //
        // Invariant:
        //
        //      If Created == TRUE:
        //          Assert Loaded == FALSE
        //

        ULONG Created:1;

        //
        // When set, indicates the table was loaded from disk via a previously
        // created instance.
        //
        // Invariant:
        //
        //      If Loaded == TRUE:
        //          Assert Created == FALSE
        //

        ULONG Loaded:1;

        //
        // When set, indicates large pages are in use for the memory backing
        // the table data (e.g. the vertices array).  This will only ever be
        // set for loaded tables, not created ones.
        //

        ULONG TableDataUsesLargePages:1;

        //
        // When set, indicates the values array was allocated with large pages.
        // This will only ever be set for loaded tables, not created ones.
        //

        ULONG ValuesArrayUsesLargePages:1;

        //
        // When set, indicates the vertex pairs array was allocated with large
        // pages (at the individual graph level).  Only applies when the table
        // create flags --HashAllKeysFirst and --TryLargePagesForVertexPairs
        // are present.
        //

        ULONG VertexPairsArrayUsesLargePages:1;

        //
        // When set, indicates that the graph used an optimized AVX2 version
        // of the hash function during graph solving.
        //

        ULONG UsedAvx2HashFunction:1;

        //
        // When set, indicates that the graph used an optimized AVX512 version
        // of the hash function during graph solving.
        //

        ULONG UsedAvx512HashFunction:1;

        //
        // When set, indicates the AVX2 memory coverage function was used.
        //

        ULONG UsedAvx2MemoryCoverageFunction:1;

        //
        // When set, indicates a JIT-compiled online Index() routine is
        // available for the table.
        //

        ULONG JitEnabled:1;

        //
        // Encoded assigned element size in bytes (1, 2, 4, 8). To obtain
        // the size in bits, use `AssignedElementSizeInBits << 3`.
        // Zero indicates unknown or not initialized.
        //

        ULONG AssignedElementSizeInBits:4;

        //
        // The winning graph hashed its keys using ARM64 NEON.
        //

        ULONG UsedNeonHashFunction:1;

        //
        // The winning graph hashed its keys using JIT-compiled routines.
        //

        ULONG UsedJitHashFunction:1;
        ULONG Unused:17;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_TABLE_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_TABLE_FLAGS *PPERFECT_HASH_TABLE_FLAGS;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_GET_FLAGS)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG SizeOfFlags,
    _Out_writes_bytes_(SizeOfFlags) PPERFECT_HASH_TABLE_FLAGS Flags
    );
typedef PERFECT_HASH_TABLE_GET_FLAGS *PPERFECT_HASH_TABLE_GET_FLAGS;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_COMPILE)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_opt_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags,
    _In_ PERFECT_HASH_CPU_ARCH_ID CpuArchId
    );
typedef PERFECT_HASH_TABLE_COMPILE *PPERFECT_HASH_TABLE_COMPILE;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_TEST)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_opt_ PPERFECT_HASH_KEYS Keys,
    _In_ BOOLEAN DebugBreakOnFailure
    );
typedef PERFECT_HASH_TABLE_TEST *PPERFECT_HASH_TABLE_TEST;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_INSERT)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _In_ ULONG Value,
    _Out_opt_ PULONG PreviousValue
    );
typedef PERFECT_HASH_TABLE_INSERT *PPERFECT_HASH_TABLE_INSERT;

//
// Lookup, Insert and Delete require a key from the original set. COM
// checks the value slot, but a non-member can still alias another key.
// Compiled tables omit this bounds branch for throughput and may access
// memory outside the values array. Check membership externally before
// using untrusted keys with either API.
//

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_LOOKUP)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _Out_ PULONG Value
    );
typedef PERFECT_HASH_TABLE_LOOKUP *PPERFECT_HASH_TABLE_LOOKUP;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_DELETE)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _Out_opt_ PULONG PreviousValue
    );
typedef PERFECT_HASH_TABLE_DELETE *PPERFECT_HASH_TABLE_DELETE;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_INDEX)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _Out_ PULONG Index
    );
typedef PERFECT_HASH_TABLE_INDEX *PPERFECT_HASH_TABLE_INDEX;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_HASH)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _Out_ PULONGLONG Hash
    );
typedef PERFECT_HASH_TABLE_HASH *PPERFECT_HASH_TABLE_HASH;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_SEEDED_HASH)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _In_ ULONG NumberOfSeeds,
    _In_reads_(NumberOfSeeds) PULONG Seeds,
    _Out_ PULONGLONG Hash
    );
typedef PERFECT_HASH_TABLE_SEEDED_HASH *PPERFECT_HASH_TABLE_SEEDED_HASH;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_MASK_HASH)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _Out_ PULONG Masked
    );
typedef PERFECT_HASH_TABLE_MASK_HASH *PPERFECT_HASH_TABLE_MASK_HASH;

typedef
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_MASK_INDEX)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONGLONG Key,
    _Out_ PULONG Masked
    );
typedef PERFECT_HASH_TABLE_MASK_INDEX *PPERFECT_HASH_TABLE_MASK_INDEX;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_GET_ALGORITHM_NAME)(
    _In_ PPERFECT_HASH_TABLE Table,
    _Out_ PCUNICODE_STRING *Name
    );
typedef PERFECT_HASH_TABLE_GET_ALGORITHM_NAME
      *PPERFECT_HASH_TABLE_GET_ALGORITHM_NAME;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_GET_HASH_FUNCTION_NAME)(
    _In_ PPERFECT_HASH_TABLE Table,
    _Out_ PCUNICODE_STRING *Name
    );
typedef PERFECT_HASH_TABLE_GET_HASH_FUNCTION_NAME
      *PPERFECT_HASH_TABLE_GET_HASH_FUNCTION_NAME;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_GET_MASK_FUNCTION_NAME)(
    _In_ PPERFECT_HASH_TABLE Table,
    _Out_ PCUNICODE_STRING *Name
    );
typedef PERFECT_HASH_TABLE_GET_MASK_FUNCTION_NAME
      *PPERFECT_HASH_TABLE_GET_MASK_FUNCTION_NAME;

typedef
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_GET_FILE)(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_opt_ PPERFECT_HASH_FILE *File
    );
typedef PERFECT_HASH_TABLE_GET_FILE *PPERFECT_HASH_TABLE_GET_FILE;

typedef
ULONGLONG
(STDAPICALLTYPE PERFECT_HASH_TABLE_HASH_EX)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key
    );
typedef PERFECT_HASH_TABLE_HASH_EX *PPERFECT_HASH_TABLE_HASH_EX;

typedef
ULONGLONG
(STDAPICALLTYPE PERFECT_HASH_TABLE_SEEDED_HASH_EX)(
    _In_ ULONG Key,
    _In_ PULONG Seeds,
    _In_ ULONG Mask
    );
typedef PERFECT_HASH_TABLE_SEEDED_HASH_EX *PPERFECT_HASH_TABLE_SEEDED_HASH_EX;

typedef
ULONG
(STDAPICALLTYPE PERFECT_HASH_TABLE_SEEDED_HASH16_EX)(
    _In_ ULONG Key,
    _In_ PULONG Seeds,
    _In_ USHORT Mask
    );
typedef PERFECT_HASH_TABLE_SEEDED_HASH16_EX *PPERFECT_HASH_TABLE_SEEDED_HASH16_EX;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_GET_CREATE_RESULTS)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG SizeOfResults,
    _Out_writes_bytes_(SizeOfResults)
        PPERFECT_HASH_TABLE_CREATE_RESULTS Results
    );
typedef PERFECT_HASH_TABLE_GET_CREATE_RESULTS
      *PPERFECT_HASH_TABLE_GET_CREATE_RESULTS;

typedef struct _PERFECT_HASH_TABLE_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(PERFECT_HASH_TABLE);
    PPERFECT_HASH_TABLE_CREATE Create;
    PPERFECT_HASH_TABLE_LOAD Load;
    PPERFECT_HASH_TABLE_GET_FLAGS GetFlags;
    PPERFECT_HASH_TABLE_COMPILE Compile;
    PPERFECT_HASH_TABLE_TEST Test;
    PPERFECT_HASH_TABLE_INSERT Insert;
    PPERFECT_HASH_TABLE_LOOKUP Lookup;
    PPERFECT_HASH_TABLE_DELETE Delete;
    PPERFECT_HASH_TABLE_INDEX Index;
    PPERFECT_HASH_TABLE_HASH Hash;
    PPERFECT_HASH_TABLE_MASK_HASH MaskHash;
    PPERFECT_HASH_TABLE_MASK_INDEX MaskIndex;
    PPERFECT_HASH_TABLE_SEEDED_HASH SeededHash;
    PPERFECT_HASH_TABLE_INDEX FastIndex;
    PPERFECT_HASH_TABLE_INDEX SlowIndex;
    PPERFECT_HASH_TABLE_GET_ALGORITHM_NAME GetAlgorithmName;
    PPERFECT_HASH_TABLE_GET_HASH_FUNCTION_NAME GetHashFunctionName;
    PPERFECT_HASH_TABLE_GET_MASK_FUNCTION_NAME GetMaskFunctionName;
    PPERFECT_HASH_TABLE_GET_FILE GetFile;
    PPERFECT_HASH_TABLE_HASH_EX HashEx;
    PPERFECT_HASH_TABLE_SEEDED_HASH_EX SeededHashEx;
    PPERFECT_HASH_TABLE_SEEDED_HASH16_EX SeededHash16Ex;
    PPERFECT_HASH_TABLE_GET_CREATE_RESULTS GetCreateResults;
} PERFECT_HASH_TABLE_VTBL;
typedef PERFECT_HASH_TABLE_VTBL *PPERFECT_HASH_TABLE_VTBL;

//
// Define the PERFECT_HASH_TABLE_JIT_INTERFACE.
//

#define PERFECT_HASH_JIT_CPU_NAME_MAX_CHARS 64
#define PERFECT_HASH_JIT_CPU_FEATURES_MAX_CHARS 1024

typedef union _PERFECT_HASH_TABLE_JIT_INFO_FLAGS {
    struct _Struct_size_bytes_(sizeof(ULONG)) {
        ULONG Valid:1;
        ULONG BackendLlvm:1;
        ULONG BackendRawDog:1;
        ULONG Index32Compiled:1;
        ULONG Index64Compiled:1;
        ULONG Index32x2Compiled:1;
        ULONG Index32x4Compiled:1;
        ULONG Index32x8Compiled:1;
        ULONG Index32x16Compiled:1;
        ULONG Index64x2Compiled:1;
        ULONG Index64x4Compiled:1;
        ULONG Index64x8Compiled:1;
        ULONG Index64x16Compiled:1;
        ULONG Index32x2Vector:1;
        ULONG Index32x4Vector:1;
        ULONG Index32x8Vector:1;
        ULONG Index64x2Vector:1;
        ULONG Index64x4Vector:1;
        ULONG Index64x8Vector:1;
        ULONG Index32x16Vector:1;
        ULONG Index32BatchCompiled:1;
        ULONG Index32x4PtrCompiled:1;
        ULONG Index32x8PtrCompiled:1;
        ULONG Index32x16PtrCompiled:1;
        ULONG Unused:8;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_TABLE_JIT_INFO_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_JIT_INFO_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_TABLE_JIT_INFO_FLAGS *PPERFECT_HASH_TABLE_JIT_INFO_FLAGS;

typedef struct _Struct_size_bytes_(SizeOfStruct) _PERFECT_HASH_TABLE_JIT_INFO {
    ULONG SizeOfStruct;
    PERFECT_HASH_TABLE_JIT_INFO_FLAGS Flags;
    PERFECT_HASH_JIT_MAX_ISA_ID JitMaxIsa;
    CHAR TargetCpu[PERFECT_HASH_JIT_CPU_NAME_MAX_CHARS];
    CHAR TargetFeatures[PERFECT_HASH_JIT_CPU_FEATURES_MAX_CHARS];
} PERFECT_HASH_TABLE_JIT_INFO;
typedef PERFECT_HASH_TABLE_JIT_INFO *PPERFECT_HASH_TABLE_JIT_INFO;

DECLARE_COMPONENT(TableJitInterface, PERFECT_HASH_TABLE_JIT_INTERFACE);

typedef struct _PERFECT_HASH_TABLE_JIT_INTERFACE PERFECT_HASH_TABLE_JIT_INTERFACE;
typedef PERFECT_HASH_TABLE_JIT_INTERFACE *PPERFECT_HASH_TABLE_JIT_INTERFACE;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX32)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ ULONG Key,
    _Out_ PULONG Index
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX32 *PPERFECT_HASH_TABLE_JIT_INDEX32;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX64)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ ULONGLONG Key,
    _Out_ PULONG Index
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX64 *PPERFECT_HASH_TABLE_JIT_INDEX64;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX32X2)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ ULONG Key1,
    _In_ ULONG Key2,
    _Out_ PULONG Index1,
    _Out_ PULONG Index2
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX32X2 *PPERFECT_HASH_TABLE_JIT_INDEX32X2;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX32X4)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ ULONG Key1,
    _In_ ULONG Key2,
    _In_ ULONG Key3,
    _In_ ULONG Key4,
    _Out_ PULONG Index1,
    _Out_ PULONG Index2,
    _Out_ PULONG Index3,
    _Out_ PULONG Index4
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX32X4 *PPERFECT_HASH_TABLE_JIT_INDEX32X4;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX32X8)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ ULONG Key1,
    _In_ ULONG Key2,
    _In_ ULONG Key3,
    _In_ ULONG Key4,
    _In_ ULONG Key5,
    _In_ ULONG Key6,
    _In_ ULONG Key7,
    _In_ ULONG Key8,
    _Out_ PULONG Index1,
    _Out_ PULONG Index2,
    _Out_ PULONG Index3,
    _Out_ PULONG Index4,
    _Out_ PULONG Index5,
    _Out_ PULONG Index6,
    _Out_ PULONG Index7,
    _Out_ PULONG Index8
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX32X8 *PPERFECT_HASH_TABLE_JIT_INDEX32X8;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX32X16)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ ULONG Key1,
    _In_ ULONG Key2,
    _In_ ULONG Key3,
    _In_ ULONG Key4,
    _In_ ULONG Key5,
    _In_ ULONG Key6,
    _In_ ULONG Key7,
    _In_ ULONG Key8,
    _In_ ULONG Key9,
    _In_ ULONG Key10,
    _In_ ULONG Key11,
    _In_ ULONG Key12,
    _In_ ULONG Key13,
    _In_ ULONG Key14,
    _In_ ULONG Key15,
    _In_ ULONG Key16,
    _Out_ PULONG Index1,
    _Out_ PULONG Index2,
    _Out_ PULONG Index3,
    _Out_ PULONG Index4,
    _Out_ PULONG Index5,
    _Out_ PULONG Index6,
    _Out_ PULONG Index7,
    _Out_ PULONG Index8,
    _Out_ PULONG Index9,
    _Out_ PULONG Index10,
    _Out_ PULONG Index11,
    _Out_ PULONG Index12,
    _Out_ PULONG Index13,
    _Out_ PULONG Index14,
    _Out_ PULONG Index15,
    _Out_ PULONG Index16
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX32X16 *PPERFECT_HASH_TABLE_JIT_INDEX32X16;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX64X2)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ ULONGLONG Key1,
    _In_ ULONGLONG Key2,
    _Out_ PULONG Index1,
    _Out_ PULONG Index2
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX64X2 *PPERFECT_HASH_TABLE_JIT_INDEX64X2;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX64X4)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ ULONGLONG Key1,
    _In_ ULONGLONG Key2,
    _In_ ULONGLONG Key3,
    _In_ ULONGLONG Key4,
    _Out_ PULONG Index1,
    _Out_ PULONG Index2,
    _Out_ PULONG Index3,
    _Out_ PULONG Index4
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX64X4 *PPERFECT_HASH_TABLE_JIT_INDEX64X4;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX64X8)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ ULONGLONG Key1,
    _In_ ULONGLONG Key2,
    _In_ ULONGLONG Key3,
    _In_ ULONGLONG Key4,
    _In_ ULONGLONG Key5,
    _In_ ULONGLONG Key6,
    _In_ ULONGLONG Key7,
    _In_ ULONGLONG Key8,
    _Out_ PULONG Index1,
    _Out_ PULONG Index2,
    _Out_ PULONG Index3,
    _Out_ PULONG Index4,
    _Out_ PULONG Index5,
    _Out_ PULONG Index6,
    _Out_ PULONG Index7,
    _Out_ PULONG Index8
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX64X8 *PPERFECT_HASH_TABLE_JIT_INDEX64X8;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX64X16)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ ULONGLONG Key1,
    _In_ ULONGLONG Key2,
    _In_ ULONGLONG Key3,
    _In_ ULONGLONG Key4,
    _In_ ULONGLONG Key5,
    _In_ ULONGLONG Key6,
    _In_ ULONGLONG Key7,
    _In_ ULONGLONG Key8,
    _In_ ULONGLONG Key9,
    _In_ ULONGLONG Key10,
    _In_ ULONGLONG Key11,
    _In_ ULONGLONG Key12,
    _In_ ULONGLONG Key13,
    _In_ ULONGLONG Key14,
    _In_ ULONGLONG Key15,
    _In_ ULONGLONG Key16,
    _Out_ PULONG Index1,
    _Out_ PULONG Index2,
    _Out_ PULONG Index3,
    _Out_ PULONG Index4,
    _Out_ PULONG Index5,
    _Out_ PULONG Index6,
    _Out_ PULONG Index7,
    _Out_ PULONG Index8,
    _Out_ PULONG Index9,
    _Out_ PULONG Index10,
    _Out_ PULONG Index11,
    _Out_ PULONG Index12,
    _Out_ PULONG Index13,
    _Out_ PULONG Index14,
    _Out_ PULONG Index15,
    _Out_ PULONG Index16
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX64X16 *PPERFECT_HASH_TABLE_JIT_INDEX64X16;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_GET_INFO)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _Out_ PPERFECT_HASH_TABLE_JIT_INFO Info
    );
typedef PERFECT_HASH_TABLE_JIT_GET_INFO *PPERFECT_HASH_TABLE_JIT_GET_INFO;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX32_BATCH)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_reads_(Count) const ULONG *Keys,
    _Out_writes_(Count) PULONG Outputs,
    _In_ SIZE_T Count
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX32_BATCH
      *PPERFECT_HASH_TABLE_JIT_INDEX32_BATCH;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX32X4_PTR)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_reads_(4) const ULONG *Keys,
    _Out_writes_(4) PULONG Outputs
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX32X4_PTR
      *PPERFECT_HASH_TABLE_JIT_INDEX32X4_PTR;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX32X8_PTR)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_reads_(8) const ULONG *Keys,
    _Out_writes_(8) PULONG Outputs
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX32X8_PTR
      *PPERFECT_HASH_TABLE_JIT_INDEX32X8_PTR;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_JIT_INDEX32X16_PTR)(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_reads_(16) const ULONG *Keys,
    _Out_writes_(16) PULONG Outputs
    );
typedef PERFECT_HASH_TABLE_JIT_INDEX32X16_PTR
      *PPERFECT_HASH_TABLE_JIT_INDEX32X16_PTR;

typedef struct _PERFECT_HASH_TABLE_JIT_INTERFACE_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(PERFECT_HASH_TABLE_JIT_INTERFACE);
    PPERFECT_HASH_TABLE_JIT_INDEX32 Index32;
    PPERFECT_HASH_TABLE_JIT_INDEX64 Index64;
    PPERFECT_HASH_TABLE_JIT_INDEX32X2 Index32x2;
    PPERFECT_HASH_TABLE_JIT_INDEX32X4 Index32x4;
    PPERFECT_HASH_TABLE_JIT_INDEX32X8 Index32x8;
    PPERFECT_HASH_TABLE_JIT_INDEX32X16 Index32x16;
    PPERFECT_HASH_TABLE_JIT_INDEX64X2 Index64x2;
    PPERFECT_HASH_TABLE_JIT_INDEX64X4 Index64x4;
    PPERFECT_HASH_TABLE_JIT_INDEX64X8 Index64x8;
    PPERFECT_HASH_TABLE_JIT_INDEX64X16 Index64x16;
    PPERFECT_HASH_TABLE_JIT_GET_INFO GetInfo;
    PPERFECT_HASH_TABLE_JIT_INDEX32_BATCH Index32Batch;
    PPERFECT_HASH_TABLE_JIT_INDEX32X4_PTR Index32x4Ptr;
    PPERFECT_HASH_TABLE_JIT_INDEX32X8_PTR Index32x8Ptr;
    PPERFECT_HASH_TABLE_JIT_INDEX32X16_PTR Index32x16Ptr;
} PERFECT_HASH_TABLE_JIT_INTERFACE_VTBL;
typedef PERFECT_HASH_TABLE_JIT_INTERFACE_VTBL
      *PPERFECT_HASH_TABLE_JIT_INTERFACE_VTBL;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _PERFECT_HASH_TABLE_JIT_INTERFACE {
    PPERFECT_HASH_TABLE_JIT_INTERFACE_VTBL Vtbl;
} PERFECT_HASH_TABLE_JIT_INTERFACE;
typedef PERFECT_HASH_TABLE_JIT_INTERFACE
      *PPERFECT_HASH_TABLE_JIT_INTERFACE;
#endif

//
// Define the PERFECT_HASH_TABLE_HASH_JIT_INTERFACE.
//
// A table keeps one set of bound seeds.  Every Bind call replaces it, and
// every routine a Bind call returned then hashes with the new seeds, so the
// bound routines serve one caller at a time.  The solver does not use them;
// each of its graphs passes its own seeds to the compiled routines.
//

DECLARE_COMPONENT(TableHashJitInterface, PERFECT_HASH_TABLE_HASH_JIT_INTERFACE);

typedef struct _PERFECT_HASH_TABLE_HASH_JIT_INTERFACE
    PERFECT_HASH_TABLE_HASH_JIT_INTERFACE;
typedef PERFECT_HASH_TABLE_HASH_JIT_INTERFACE
      *PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE;

typedef
ULONGLONG
(STDAPICALLTYPE PERFECT_HASH_SEEDED_HASH_EX_BOUND)(
    _In_ ULONG Key
    );
typedef PERFECT_HASH_SEEDED_HASH_EX_BOUND *PPERFECT_HASH_SEEDED_HASH_EX_BOUND;

typedef
VOID
(STDAPICALLTYPE PERFECT_HASH_SEEDED_HASH_EX_BOUND32X4)(
    _In_reads_(4) PULONG Keys,
    _Out_writes_(4) PULONGLONG VertexPairs
    );
typedef PERFECT_HASH_SEEDED_HASH_EX_BOUND32X4
      *PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X4;

typedef
VOID
(STDAPICALLTYPE PERFECT_HASH_SEEDED_HASH_EX_BOUND32X8)(
    _In_reads_(8) PULONG Keys,
    _Out_writes_(8) PULONGLONG VertexPairs
    );
typedef PERFECT_HASH_SEEDED_HASH_EX_BOUND32X8
      *PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X8;

typedef
VOID
(STDAPICALLTYPE PERFECT_HASH_SEEDED_HASH_EX_BOUND32X16)(
    _In_reads_(16) PULONG Keys,
    _Out_writes_(16) PULONGLONG VertexPairs
    );
typedef PERFECT_HASH_SEEDED_HASH_EX_BOUND32X16
      *PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X16;

typedef
ULONG
(STDAPICALLTYPE PERFECT_HASH_SEEDED_HASH16_EX_BOUND)(
    _In_ ULONG Key
    );
typedef PERFECT_HASH_SEEDED_HASH16_EX_BOUND
      *PPERFECT_HASH_SEEDED_HASH16_EX_BOUND;

typedef
VOID
(STDAPICALLTYPE PERFECT_HASH_SEEDED_HASH16_EX_BOUND32X4)(
    _In_reads_(4) PULONG Keys,
    _Out_writes_(4) PULONG VertexPairs
    );
typedef PERFECT_HASH_SEEDED_HASH16_EX_BOUND32X4
      *PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X4;

typedef
VOID
(STDAPICALLTYPE PERFECT_HASH_SEEDED_HASH16_EX_BOUND32X8)(
    _In_reads_(8) PULONG Keys,
    _Out_writes_(8) PULONG VertexPairs
    );
typedef PERFECT_HASH_SEEDED_HASH16_EX_BOUND32X8
      *PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X8;

typedef
VOID
(STDAPICALLTYPE PERFECT_HASH_SEEDED_HASH16_EX_BOUND32X16)(
    _In_reads_(16) PULONG Keys,
    _Out_writes_(16) PULONG VertexPairs
    );
typedef PERFECT_HASH_SEEDED_HASH16_EX_BOUND32X16
      *PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X16;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX)(
    _In_ PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    _In_reads_(MAX_NUMBER_OF_SEEDS) PULONG Seeds,
    _In_ ULONG Mask,
    _Out_ PPERFECT_HASH_SEEDED_HASH_EX_BOUND *HashEx
    );
typedef PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX
      *PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X4)(
    _In_ PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    _In_reads_(MAX_NUMBER_OF_SEEDS) PULONG Seeds,
    _In_ ULONG Mask,
    _Out_ PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X4 *HashEx32x4
    );
typedef PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X4
      *PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X4;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X8)(
    _In_ PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    _In_reads_(MAX_NUMBER_OF_SEEDS) PULONG Seeds,
    _In_ ULONG Mask,
    _Out_ PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X8 *HashEx32x8
    );
typedef PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X8
      *PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X8;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X16)(
    _In_ PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    _In_reads_(MAX_NUMBER_OF_SEEDS) PULONG Seeds,
    _In_ ULONG Mask,
    _Out_ PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X16 *HashEx32x16
    );
typedef PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X16
      *PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X16;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX)(
    _In_ PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    _In_reads_(MAX_NUMBER_OF_SEEDS) PULONG Seeds,
    _In_ ULONG Mask,
    _Out_ PPERFECT_HASH_SEEDED_HASH16_EX_BOUND *Hash16Ex
    );
typedef PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX
      *PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X4)(
    _In_ PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    _In_reads_(MAX_NUMBER_OF_SEEDS) PULONG Seeds,
    _In_ ULONG Mask,
    _Out_ PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X4 *Hash16Ex32x4
    );
typedef PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X4
      *PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X4;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X8)(
    _In_ PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    _In_reads_(MAX_NUMBER_OF_SEEDS) PULONG Seeds,
    _In_ ULONG Mask,
    _Out_ PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X8 *Hash16Ex32x8
    );
typedef PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X8
      *PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X8;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X16)(
    _In_ PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE Jit,
    _In_reads_(MAX_NUMBER_OF_SEEDS) PULONG Seeds,
    _In_ ULONG Mask,
    _Out_ PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X16 *Hash16Ex32x16
    );
typedef PERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X16
      *PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X16;

typedef struct _PERFECT_HASH_TABLE_HASH_JIT_INTERFACE_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(PERFECT_HASH_TABLE_HASH_JIT_INTERFACE);
    PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX BindHashEx;
    PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X4 BindHashEx32x4;
    PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X8 BindHashEx32x8;
    PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH_EX32X16 BindHashEx32x16;
    PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX BindHash16Ex;
    PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X4 BindHash16Ex32x4;
    PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X8 BindHash16Ex32x8;
    PPERFECT_HASH_TABLE_HASH_JIT_BIND_HASH16_EX32X16 BindHash16Ex32x16;
} PERFECT_HASH_TABLE_HASH_JIT_INTERFACE_VTBL;
typedef PERFECT_HASH_TABLE_HASH_JIT_INTERFACE_VTBL
      *PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE_VTBL;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _PERFECT_HASH_TABLE_HASH_JIT_INTERFACE {
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE_VTBL Vtbl;
} PERFECT_HASH_TABLE_HASH_JIT_INTERFACE;
typedef PERFECT_HASH_TABLE_HASH_JIT_INTERFACE
      *PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE;
#endif

//
// Define the PERFECT_HASH_ONLINE interface.
//

DECLARE_COMPONENT(Online, PERFECT_HASH_ONLINE);

typedef struct _PERFECT_HASH_ONLINE PERFECT_HASH_ONLINE;
typedef PERFECT_HASH_ONLINE *PPERFECT_HASH_ONLINE;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_ONLINE_CREATE_TABLE_FROM_KEYS)(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _In_ ULONG KeySizeInBytes,
    _In_ ULONGLONG NumberOfKeys,
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) PVOID Keys,
    _In_opt_ PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters,
    _Outptr_ PPERFECT_HASH_TABLE *Table
    );
typedef PERFECT_HASH_ONLINE_CREATE_TABLE_FROM_KEYS
      *PPERFECT_HASH_ONLINE_CREATE_TABLE_FROM_KEYS;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_ONLINE_COMPILE_TABLE)(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ PPERFECT_HASH_TABLE Table,
    _In_opt_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags
    );
typedef PERFECT_HASH_ONLINE_COMPILE_TABLE
      *PPERFECT_HASH_ONLINE_COMPILE_TABLE;

typedef struct _PERFECT_HASH_ONLINE_VTBL {
    DECLARE_COMPONENT_VTBL_HEADER(PERFECT_HASH_ONLINE);
    PPERFECT_HASH_ONLINE_CREATE_TABLE_FROM_KEYS CreateTableFromKeys;
    PPERFECT_HASH_ONLINE_COMPILE_TABLE CompileTable;
} PERFECT_HASH_ONLINE_VTBL;
typedef PERFECT_HASH_ONLINE_VTBL *PPERFECT_HASH_ONLINE_VTBL;

#ifndef _PERFECT_HASH_INTERNAL_BUILD
typedef struct _PERFECT_HASH_ONLINE {
    PPERFECT_HASH_ONLINE_VTBL Vtbl;
} PERFECT_HASH_ONLINE;
typedef PERFECT_HASH_ONLINE *PPERFECT_HASH_ONLINE;

//
// Online helpers for sorted/unsorted key inputs.
//

FORCEINLINE
HRESULT
PerfectHashOnlineCreateTableFromSortedKeys(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _In_ ULONG KeySizeInBytes,
    _In_ ULONGLONG NumberOfKeys,
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) PVOID Keys,
    _In_opt_ PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters,
    _Outptr_ PPERFECT_HASH_TABLE *Table
    )
{
    PERFECT_HASH_KEYS_LOAD_FLAGS LocalFlags;

    if (ARGUMENT_PRESENT(KeysLoadFlags)) {
        LocalFlags.AsULong = KeysLoadFlags->AsULong;
    } else {
        LocalFlags.AsULong = 0;
    }

    LocalFlags.SortKeys = FALSE;
    LocalFlags.KeysAreSorted = TRUE;

    return Online->Vtbl->CreateTableFromKeys(Online,
                                             AlgorithmId,
                                             HashFunctionId,
                                             MaskFunctionId,
                                             KeySizeInBytes,
                                             NumberOfKeys,
                                             Keys,
                                             &LocalFlags,
                                             TableCreateFlags,
                                             TableCreateParameters,
                                             Table);
}

FORCEINLINE
HRESULT
PerfectHashOnlineCreateTableFromUnsortedKeys(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _In_ ULONG KeySizeInBytes,
    _In_ ULONGLONG NumberOfKeys,
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) PVOID Keys,
    _In_opt_ PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters,
    _Outptr_ PPERFECT_HASH_TABLE *Table
    )
{
    PERFECT_HASH_KEYS_LOAD_FLAGS LocalFlags;

    if (ARGUMENT_PRESENT(KeysLoadFlags)) {
        LocalFlags.AsULong = KeysLoadFlags->AsULong;
    } else {
        LocalFlags.AsULong = 0;
    }

    LocalFlags.SortKeys = TRUE;
    LocalFlags.KeysAreSorted = FALSE;

    return Online->Vtbl->CreateTableFromKeys(Online,
                                             AlgorithmId,
                                             HashFunctionId,
                                             MaskFunctionId,
                                             KeySizeInBytes,
                                             NumberOfKeys,
                                             Keys,
                                             &LocalFlags,
                                             TableCreateFlags,
                                             TableCreateParameters,
                                             Table);
}
#endif

//
// Helper functions for obtaining the string representation of enumeration IDs.
//

typedef
_Success_(return != 0)
BOOLEAN
(NTAPI GET_PERFECT_HASH_TABLE_ALGORITHM_NAME)(
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _Out_ PCUNICODE_STRING *Name
    );
typedef GET_PERFECT_HASH_TABLE_ALGORITHM_NAME
      *PGET_PERFECT_HASH_TABLE_ALGORITHM_NAME;

typedef
_Success_(return != 0)
BOOLEAN
(NTAPI GET_PERFECT_HASH_TABLE_HASH_FUNCTION_NAME)(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _Out_ PCUNICODE_STRING *Name
    );
typedef GET_PERFECT_HASH_TABLE_HASH_FUNCTION_NAME
      *PGET_PERFECT_HASH_TABLE_HASH_FUNCTION_NAME;

typedef
_Success_(return != 0)
BOOLEAN
(NTAPI GET_PERFECT_HASH_TABLE_MASK_FUNCTION_NAME)(
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _Out_ PCUNICODE_STRING *Name
    );
typedef GET_PERFECT_HASH_TABLE_MASK_FUNCTION_NAME
      *PGET_PERFECT_HASH_TABLE_MASK_FUNCTION_NAME;

#if (defined PH_WINDOWS && !defined PH_CUDA)

//
// Scaffolding required to support structured exception handling via __try
// blocks without having to link to the C runtime library.
//

typedef
EXCEPTION_DISPOSITION
(__cdecl __C_SPECIFIC_HANDLER)(
    PEXCEPTION_RECORD ExceptionRecord,
    ULONG_PTR Frame,
    PCONTEXT Context,
    struct _DISPATCHER_CONTEXT *Dispatch
    );
typedef __C_SPECIFIC_HANDLER *P__C_SPECIFIC_HANDLER;

typedef
EXCEPTION_DISPOSITION
(__cdecl RTL_EXCEPTION_HANDLER)(
    PEXCEPTION_RECORD ExceptionRecord,
    ULONG_PTR Frame,
    PCONTEXT Context,
    struct _DISPATCHER_CONTEXT *Dispatch
    );
typedef RTL_EXCEPTION_HANDLER *PRTL_EXCEPTION_HANDLER;

typedef RTL_EXCEPTION_HANDLER __C_SPECIFIC_HANDLER;
typedef __C_SPECIFIC_HANDLER *P__C_SPECIFIC_HANDLER;

typedef
VOID
(SET_C_SPECIFIC_HANDLER)(
    _In_ P__C_SPECIFIC_HANDLER Handler
    );
typedef SET_C_SPECIFIC_HANDLER *PSET_C_SPECIFIC_HANDLER;

typedef
VOID
(__cdecl __SECURITY_INIT_COOKIE)(
    VOID
    );
typedef __SECURITY_INIT_COOKIE *P__SECURITY_INIT_COOKIE;

extern __SECURITY_INIT_COOKIE __security_init_cookie;

#else

typedef
ULONG
(__cdecl __C_SPECIFIC_HANDLER)(
    PVOID ExceptionRecord,
    ULONG_PTR Frame,
    PVOID Context,
    PVOID Dispatch
    );
typedef __C_SPECIFIC_HANDLER *P__C_SPECIFIC_HANDLER;

#endif

//
// _penter function hooking scaffolding.
//

typedef
VOID
(NTAPI FUNCTION_ENTRY_CALLBACK)(
    _In_ PVOID ReturnRip,
    _In_ PVOID Context
    );
typedef FUNCTION_ENTRY_CALLBACK *PFUNCTION_ENTRY_CALLBACK;

typedef
VOID
(NTAPI SET_FUNCTION_ENTRY_CALLBACK)(
    _In_opt_ PFUNCTION_ENTRY_CALLBACK Callback,
    _In_opt_ PVOID Context,
    _In_opt_ PVOID ModuleBaseAddress,
    _In_ ULONG ModuleSizeInBytes,
    _In_ ULONG IgnoreRip
    );
typedef SET_FUNCTION_ENTRY_CALLBACK *PSET_FUNCTION_ENTRY_CALLBACK;

typedef
VOID
(NTAPI GET_FUNCTION_ENTRY_CALLBACK)(
    _Out_ PFUNCTION_ENTRY_CALLBACK *Callback,
    _Out_ PVOID *Context,
    _Out_ PVOID *ModuleBaseAddress,
    _Out_ ULONG *ModuleSizeInBytes,
    _Out_ ULONG *IgnoreRip
    );
typedef GET_FUNCTION_ENTRY_CALLBACK *PGET_FUNCTION_ENTRY_CALLBACK;

typedef
VOID
(NTAPI CLEAR_FUNCTION_ENTRY_CALLBACK)(
    _Out_opt_ PFUNCTION_ENTRY_CALLBACK *Callback,
    _Out_opt_ PVOID *Context,
    _Out_opt_ PVOID *ModuleBaseAddress,
    _Out_opt_ ULONG *ModuleSizeInBytes,
    _Out_opt_ ULONG *IgnoreRip
    );
typedef CLEAR_FUNCTION_ENTRY_CALLBACK *PCLEAR_FUNCTION_ENTRY_CALLBACK;

typedef
BOOLEAN
(NTAPI IS_FUNCTION_ENTRY_CALLBACK_ENABLED)(
    VOID
    );
typedef IS_FUNCTION_ENTRY_CALLBACK_ENABLED
      *PIS_FUNCTION_ENTRY_CALLBACK_ENABLED;

typedef
VOID
(_PENTER)(
    VOID
    );
typedef _PENTER *P_PENTER;

//
// Define bootstrap helpers.
//

typedef
_Success_(return >= 0)
HRESULT
(NTAPI PERFECT_HASH_PRINT_ERROR)(
    _In_ PCSZ FunctionName,
    _In_ PCSZ FileName,
    _In_ ULONG LineNumber,
    _In_ ULONG Error
    );
typedef PERFECT_HASH_PRINT_ERROR *PPERFECT_HASH_PRINT_ERROR;

typedef
_Success_(return >= 0)
HRESULT
(NTAPI PERFECT_HASH_PRINT_MESSAGE)(
    _In_ ULONG Code,
    ...
    );
typedef PERFECT_HASH_PRINT_MESSAGE *PPERFECT_HASH_PRINT_MESSAGE;

//
// Define an X-macro for the enum types used by the library.  The ENTRY macros
// receive (Name, Upper) as their arguments, e.g.: (CpuArch, CPU_ARCH)
//

#define PERFECT_HASH_ENUM_TABLE(FIRST_ENTRY, ENTRY, LAST_ENTRY) \
    FIRST_ENTRY(CpuArch, CPU_ARCH)                              \
    ENTRY(Interface, INTERFACE)                                 \
    ENTRY(Algorithm, ALGORITHM)                                 \
    ENTRY(HashFunction, HASH_FUNCTION)                          \
    ENTRY(MaskFunction, MASK_FUNCTION)                          \
    ENTRY(BestCoverageType, BEST_COVERAGE_TYPE)                 \
    ENTRY(TableCreateParameter, TABLE_CREATE_PARAMETER)         \
    ENTRY(CuRng, CU_RNG)                                        \
    LAST_ENTRY(Rng, RNG)

#define PERFECT_HASH_ENUM_TABLE_ENTRY(ENTRY)     \
    PERFECT_HASH_ENUM_TABLE(ENTRY, ENTRY, ENTRY)

#define EXPAND_AS_ENUM_ID_ENUM(Name, Upper) \
    PerfectHash##Name##EnumId,

//
// Define an enum of all enum types used by the library.
//

typedef enum _PERFECT_HASH_ENUM_ID {
    PerfectHashNullEnumId = 0,
    PERFECT_HASH_ENUM_TABLE_ENTRY(EXPAND_AS_ENUM_ID_ENUM)
    PerfectHashInvalidEnumId
} PERFECT_HASH_ENUM_ID;
typedef PERFECT_HASH_ENUM_ID *PPERFECT_HASH_ENUM_ID;

//
// Provide a simple inline CPU architecture enum validation routine.
//

FORCEINLINE
BOOLEAN
IsValidPerfectHashEnumId(
    _In_ PERFECT_HASH_ENUM_ID EnumId
    )
{
    return (
        EnumId > PerfectHashNullEnumId &&
        EnumId < PerfectHashInvalidEnumId
    );
}

//
// Static inline C versions of rotate and bit extraction.
//

//
// Equivalent to _rotl intrinsic on x64.
//

static inline
ULONG
RotateLeft32_C(
    ULONG a,
    ULONG b
    )
{
    b &= 31;
    return (a << b) | (a >> (32 - b));
}

//
// Equivalent to _rotr intrinsic on x64.
//

static inline
ULONG
RotateRight32_C(
    ULONG a,
    ULONG b
    )
{
    b &= 31;
    return (a >> b) | (a << (32 - b));
}

//
// Equivalent to _rotl64 intrinsic on x64.
//

static inline
ULONGLONG
RotateLeft64_C(
    ULONGLONG a,
    ULONGLONG b
    )
{
    b &= 63;
    return (a << b) | (a >> (64 - b));
}

//
// Equivalent to _rotr64 intrinsic on x64.
//

static inline
ULONGLONG
RotateRight64_C(
    ULONGLONG a,
    ULONGLONG b
    )
{
    b &= 63;
    return (a >> b) | (a << (64 - b));
}

//
// Equivalent to _pext_u64 intrinsic on x64.
//

static inline
ULONGLONG
ExtractBits64_C(
    ULONGLONG Value,
    ULONGLONG Mask
    )
{
    ULONGLONG Result = 0;
    ULONGLONG BitPosition = 0;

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

#ifndef PH_CUDA
#define RotateRight32 _rotr
#define RotateLeft32  _rotl
#define RotateRight64 _rotr64
#define RotateLeft64  _rotl64
#define ExtractBits64 _pext_u64
#define Crc32u32      _mm_crc32_u32
#else
#undef RotateRight32
#undef RotateLeft32
#undef RotateRight64
#undef RotateLeft64
#define RotateRight32 RotateRight32_C
#define RotateLeft32  RotateLeft32_C
#define RotateRight64 RotateRight64_C
#define RotateLeft64  RotateLeft64_C
#define ExtractBits64 ExtractBits64_C
#endif

//
// Define helper macros for printing errors to stdout.  Requires the symbol
// PerfectHashPrintError to be in scope.
//

#ifndef PH_CUDA
#define SYS_ERROR(Name)                                              \
    PerfectHashPrintError(#Name, __FILE__, __LINE__, GetLastError())

#define PH_ERROR(Name, Result)           \
    PerfectHashPrintError(#Name,         \
                          __FILE__,      \
                          __LINE__,      \
                          (ULONG)Result)

#define PH_MESSAGE(Result)                 \
    PerfectHashPrintMessage((ULONG)Result)

#define PH_MESSAGE_ARGS(Result, ...)                    \
    PerfectHashPrintMessage((ULONG)Result, __VA_ARGS__)

//
// Our usage text has exceeded the maximum message limit of 64k, so we have
// to use multiple messages.
//

#define PH_USAGE()                                                         \
    PerfectHashPrintMessage((ULONG)PH_MSG_PERFECT_HASH_USAGE);             \
    PerfectHashPrintMessage((ULONG)PH_MSG_PERFECT_HASH_USAGE_CONTINUED_1);

#define PH_BREAK() __debugbreak()
#endif // ifndef __CUDA_ARCH__

//
// Helper inline that decorates RaiseException() with _Analysis_noreturn_,
// which we need for SAL to grok our PH_RAISE() calls correctly.
//

_Analysis_noreturn_
FORCEINLINE
VOID
PhRaiseException(
    _In_ DWORD dwExceptionCode,
    _In_ DWORD dwExceptionFlags,
    _In_ DWORD nNumberOfArguments,
    _In_reads_opt_(nNumberOfArguments) CONST ULONG_PTR* lpArguments
    )
{
#if (defined PH_WINDOWS && !defined PH_CUDA)
    RaiseException(dwExceptionCode,
                   dwExceptionFlags,
                   nNumberOfArguments,
                   lpArguments);
#else
    __debugbreak();
    exit(dwExceptionCode);
#endif
}

//
// Helper macro for raising non-continuable exceptions.
//

#ifdef _DEBUG
#define PH_RAISE(Result)                                               \
    __debugbreak();                                                    \
    PhRaiseException((DWORD)Result, EXCEPTION_NONCONTINUABLE, 0, NULL)
#else
#define PH_RAISE(Result)                                               \
    __debugbreak();                                                    \
    PhRaiseException((DWORD)Result, EXCEPTION_NONCONTINUABLE, 0, NULL)
#endif

//
// Build type static strings.
//

#ifdef PERFECT_HASH_CMAKE

#ifndef STRINGAFY
#define STRINGAFY(x) #x
#endif

static const char PerfectHashBuildConfigString[] =
    STRINGAFY(PERFECT_HASH_BUILD_CONFIG);

#else

#ifdef PERFECT_HASH_BUILD_CONFIG_PGI
static const char PerfectHashBuildConfigString[] = "PGInstrument";
#elif defined(PERFECT_HASH_BUILD_CONFIG_PGU)
static const char PerfectHashBuildConfigString[] = "PGUpdate";
#elif defined(PERFECT_HASH_BUILD_CONFIG_PGO)
static const char PerfectHashBuildConfigString[] = "PGOptimize";
#elif defined(PERFECT_HASH_BUILD_CONFIG_RELEASE)
static const char PerfectHashBuildConfigString[] = "Release";
#elif defined(PERFECT_HASH_BUILD_CONFIG_DEBUG)
static const char PerfectHashBuildConfigString[] = "Debug";
#elif defined(__CUDA_ARCH__)
static const char PerfectHashBuildConfigString[] = "CUDA";
#else
#error Unknown build config type.
#endif

#endif // PERFECT_HASH_CMAKE

#ifndef __CUDA_ARCH__
#ifndef _PERFECT_HASH_INTERNAL_BUILD
#ifdef PH_WINDOWS
FORCEINLINE
_Success_(return >= 0)
HRESULT
PerfectHashBootstrap(
    _Out_ PICLASSFACTORY *ClassFactoryPointer,
    _Out_ PPERFECT_HASH_PRINT_ERROR *PrintErrorPointer,
    _Out_ PPERFECT_HASH_PRINT_MESSAGE *PrintMessagePointer,
    _Out_ HMODULE *ModulePointer
    )
/*++

Routine Description:

    This is a simple helper routine that loads the PerfectHash.dll library,
    obtains an IClassFactory interface, and an error handling function pointer.
    It is useful for using the library without needing any underlying system
    COM support (e.g. CoCreateInstance).

Arguments:

    ClassFactoryPointer - Supplies the address of a variable that will receive
        an instance of an ICLASSFACTORY interface if the routine is successful.
        Caller is responsible for calling ClassFactory->Vtbl->Release() when
        finished with the instance.

    PrintErrorPointer - Supplies the address of a variable that will receive the
        function pointer to the PerfectHashPrintError error handling routine.

    PrintMessagePointer - Supplies the address of a variable that will receive
        the function pointer to the PerfectHashPrintMessage routine.

    ModulePointer - Supplies the address of a variable that will receive the
        handle of the loaded module.  Callers can call FreeLibrary() against
        this handle when finished with the library.

Return Value:

    S_OK - Routine completed successfully.

    The following error codes may also be returned.  This is not an exhaustive
    list.

    E_FAIL - Failed to load PerfectHash.dll.

    E_UNEXPECTED - Failed to resolve symbol from loaded PerfectHash.dll.

--*/
{
    PVOID Proc;
    HRESULT Result;
    HMODULE Module;
    PPERFECT_HASH_PRINT_ERROR PerfectHashPrintError;
    PPERFECT_HASH_PRINT_MESSAGE PerfectHashPrintMessage;
    PDLL_GET_CLASS_OBJECT PhDllGetClassObject;
    PICLASSFACTORY ClassFactory;

    *ClassFactoryPointer = NULL;
    *PrintErrorPointer = NULL;
    *ModulePointer = NULL;

    Module = LoadLibraryA("PerfectHash.dll");
    if (!Module) {
        return E_FAIL;
    }

    Proc = (PVOID)GetProcAddress(Module, "PerfectHashPrintError");
    if (!Proc) {
        FreeLibrary(Module);
        return E_UNEXPECTED;
    }
    PerfectHashPrintError = (PPERFECT_HASH_PRINT_ERROR)Proc;

    Proc = (PVOID)GetProcAddress(Module, "PerfectHashPrintMessage");
    if (!Proc) {
        FreeLibrary(Module);
        return E_UNEXPECTED;
    }
    PerfectHashPrintMessage = (PPERFECT_HASH_PRINT_MESSAGE)Proc;

    Proc = (PVOID)GetProcAddress(Module, "PerfectHashDllGetClassObject");
    if (!Proc) {
        PerfectHashPrintError("GetProcAddress",
                              __FILE__,
                              __LINE__,
                              GetLastError());
        FreeLibrary(Module);
        return E_UNEXPECTED;
    }
    PhDllGetClassObject = (PDLL_GET_CLASS_OBJECT)Proc;

#ifdef __cplusplus
    Result = PhDllGetClassObject(CLSID_PERFECT_HASH,
                                 IID_PERFECT_HASH_ICLASSFACTORY,
                                 (PVOID *)&ClassFactory);
#else
    Result = PhDllGetClassObject(&CLSID_PERFECT_HASH,
                                 &IID_PERFECT_HASH_ICLASSFACTORY,
                                 (PVOID *)&ClassFactory);
#endif

    if (FAILED(Result)) {
        FreeLibrary(Module);
        return Result;
    }

    *ClassFactoryPointer = ClassFactory;
    *PrintErrorPointer = PerfectHashPrintError;
    *PrintMessagePointer = PerfectHashPrintMessage;
    *ModulePointer = Module;

    return S_OK;
}
#else // ifdef PH_WINDOWS

extern PERFECT_HASH_PRINT_ERROR PerfectHashPrintError;
extern PERFECT_HASH_PRINT_MESSAGE PerfectHashPrintMessage;
extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

FORCEINLINE
_Success_(return >= 0)
HRESULT
PerfectHashBootstrap(
    _Out_ PICLASSFACTORY *ClassFactoryPointer,
    _Out_ PPERFECT_HASH_PRINT_ERROR *PrintErrorPointer,
    _Out_ PPERFECT_HASH_PRINT_MESSAGE *PrintMessagePointer,
    _Out_ HMODULE *ModulePointer
    )
/*++

Routine Description:

    This is a simple helper routine that loads the PerfectHash.dll library,
    obtains an IClassFactory interface, and an error handling function pointer.
    It is useful for using the library without needing any underlying system
    COM support (e.g. CoCreateInstance).

Arguments:

    ClassFactoryPointer - Supplies the address of a variable that will receive
        an instance of an ICLASSFACTORY interface if the routine is successful.
        Caller is responsible for calling ClassFactory->Vtbl->Release() when
        finished with the instance.

    PrintErrorPointer - Supplies the address of a variable that will receive the
        function pointer to the PerfectHashPrintError error handling routine.

    PrintMessagePointer - Supplies the address of a variable that will receive
        the function pointer to the PerfectHashPrintMessage routine.

    ModulePointer - Supplies the address of a variable that will receive the
        handle of the loaded module.  Callers can call FreeLibrary() against
        this handle when finished with the library.

Return Value:

    S_OK - Routine completed successfully.

    The following error codes may also be returned.  This is not an exhaustive
    list.

    E_FAIL - Failed to load PerfectHash.dll.

    E_UNEXPECTED - Failed to resolve symbol from loaded PerfectHash.dll.

--*/
{
    HRESULT Result;
    PICLASSFACTORY ClassFactory;

    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          PPV(&ClassFactory));

    if (FAILED(Result)) {
        PerfectHashPrintError("PerfectHashDllGetClassObject",
                              __FILE__,
                              __LINE__,
                              (ULONG)Result);
        return Result;
    }

    *ClassFactoryPointer = ClassFactory;
    *PrintErrorPointer = PerfectHashPrintError;
    *PrintMessagePointer = PerfectHashPrintMessage;
    *ModulePointer = NULL;

    return S_OK;
}
#endif // PH_WINDOWS
#endif // _PERFECT_HASH_INTERNAL_BUILD
#endif // __CUDA_ARCH__

#ifdef PH_CUDA
#include <PerfectHash/PerfectHashCuda.h>
#endif

#ifdef __cplusplus
} // extern "C"
#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
