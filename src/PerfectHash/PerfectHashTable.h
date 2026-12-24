/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    PerfectHashTable.h

Abstract:

    This is the private header file for the PerfectHashTable component.  It
    defines function typedefs and function declarations for all major (i.e. not
    local to the module) functions available for use by individual modules
    within this component.

--*/

#ifndef _PERFECT_HASH_INTERNAL_BUILD
#error PerfectHashTablePrivate.h being included but _PERFECT_HASH_INTERNAL_BUILD not set.
#endif

#pragma once

#include "stdafx.h"

#include "GraphCounters.h"

//
// Define the PERFECT_HASH_TABLE_STATE structure.
//

typedef union _PERFECT_HASH_TABLE_STATE {
    struct {

        //
        // When set, indicates the table is in a valid state.
        //

        ULONG Valid:1;

        //
        // When set, indicates the Table->TableInfoOnDisk structure is backed
        // by heap-allocated memory obtained from the allocator, and thus, must
        // be free'd by the allocator during rundown.
        //

        ULONG TableInfoOnDiskWasHeapAllocated:1;

        //
        // As above, but for the Assigned/TableDataBaseAddress pointer.
        //

        ULONG TableDataWasHeapAllocated:1;

        //
        // When set, indicates an auto-resize has been requested if keys to
        // edges ratio exceeds a given amount.
        //

        ULONG AutoResize:1;

        //
        // When set, indicates the 16-bit hash/assigned infrastructure is
        // active.
        //

        ULONG UsingAssigned16:1;

        //
        // When set, indicates downsize metadata is available on the table.
        //

        ULONG DownsizeMetadataValid:1;

        //
        // When set, indicates bipartite 2-graph vertex partitioning is active.
        //

        ULONG UsingBipartite:1;

        //
        // When set, indicates Lemire FastRange32 non-power-of-two vertex
        // sizing and modular wraparound index addition are active.
        //

        ULONG UsingFastRange:1;

        //
        // When set, indicates Table->Coverage16 holds a native 16-bit
        // ASSIGNED16_MEMORY_COVERAGE snapshot rather than 32-bit
        // ASSIGNED_MEMORY_COVERAGE.
        //

        ULONG CoverageUsesAssigned16:1;

        ULONG UsingCacheSkew:1;
        ULONG UsingAsymmetricBipartite:1;
        ULONG Unused:21;
    };
    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_TABLE_STATE;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_STATE) == sizeof(ULONG));
typedef PERFECT_HASH_TABLE_STATE *PPERFECT_HASH_TABLE_STATE;

#define IsValidTable(Table) ((Table)->State.Valid == TRUE)
#define IsTableCreateOnly(Table) ((Table)->TableCreateFlags.CreateOnly == TRUE)

//
// Define the PERFECT_HASH_TABLE_JIT_FLAGS structure.
//

typedef union _PERFECT_HASH_TABLE_JIT_FLAGS {
    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, indicates the JIT state is initialized and usable.
        //

        ULONG Valid:1;

        //
        // When set, indicates the LLVM backend was used for JIT compilation.
        //

        ULONG BackendLlvm:1;

        //
        // When set, indicates the RawDog backend was used for JIT compilation.
        //

        ULONG BackendRawDog:1;

        //
        // When set, indicates the Index32() routine has been compiled.
        //

        ULONG Index32Compiled:1;

        //
        // When set, indicates the Index64() routine has been compiled.
        //

        ULONG Index64Compiled:1;

        //
        // When set, indicates the Index32x2() routine has been compiled.
        //

        ULONG Index32x2Compiled:1;

        //
        // When set, indicates the Index32x4() routine has been compiled.
        //

        ULONG Index32x4Compiled:1;

        //
        // When set, indicates the Index32x8() routine has been compiled.
        //

        ULONG Index32x8Compiled:1;

        //
        // When set, indicates the Index32x16() routine has been compiled.
        //

        ULONG Index32x16Compiled:1;

        //
        // When set, indicates the Index64x2() routine has been compiled.
        //

        ULONG Index64x2Compiled:1;

        //
        // When set, indicates the Index64x4() routine has been compiled.
        //

        ULONG Index64x4Compiled:1;

        //
        // When set, indicates the Index64x8() routine has been compiled.
        //

        ULONG Index64x8Compiled:1;

        //
        // When set, indicates the Index64x16() routine has been compiled.
        //

        ULONG Index64x16Compiled:1;

        //
        // When set, indicates the Index32x2() routine uses vector IR.
        //

        ULONG Index32x2Vector:1;

        //
        // When set, indicates the Index32x4() routine uses vector IR.
        //

        ULONG Index32x4Vector:1;

        //
        // When set, indicates the Index32x8() routine uses vector IR.
        //

        ULONG Index32x8Vector:1;

        //
        // When set, indicates the Index64x2() routine uses vector IR.
        //

        ULONG Index64x2Vector:1;

        //
        // When set, indicates the Index64x4() routine uses vector IR.
        //

        ULONG Index64x4Vector:1;

        //
        // When set, indicates the Index64x8() routine uses vector IR.
        //

        ULONG Index64x8Vector:1;

        //
        // When set, indicates the Index32x16() routine uses vector IR.
        //

        ULONG Index32x16Vector:1;
        ULONG Index32BatchCompiled:1;
        ULONG Index32x4PtrCompiled:1;
        ULONG Index32x8PtrCompiled:1;
        ULONG Index32x16PtrCompiled:1;

        //
        // Unused bits.
        //

        ULONG Unused:8;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_TABLE_JIT_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_JIT_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_TABLE_JIT_FLAGS *PPERFECT_HASH_TABLE_JIT_FLAGS;

//
// Define the PERFECT_HASH_TABLE_HASH_JIT_FLAGS structure.
//

typedef union _PERFECT_HASH_TABLE_HASH_JIT_FLAGS {
    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, indicates the hash JIT state is initialized and usable.
        //

        ULONG Valid:1;

        //
        // When set, indicates the LLVM backend was used for JIT compilation.
        //

        ULONG BackendLlvm:1;

        //
        // When set, indicates the RawDog backend was used for JIT compilation.
        //

        ULONG BackendRawDog:1;

        //
        // When set, indicates the bound HashEx() routine has been compiled.
        //

        ULONG HashExCompiled:1;

        //
        // When set, indicates the bound HashEx32x4() routine has been compiled.
        //

        ULONG HashEx32x4Compiled:1;

        //
        // When set, indicates the bound HashEx32x8() routine has been compiled.
        //

        ULONG HashEx32x8Compiled:1;

        //
        // When set, indicates the bound HashEx32x16() routine has been compiled.
        //

        ULONG HashEx32x16Compiled:1;

        //
        // When set, indicates the HashEx32x4() routine uses vector IR.
        //

        ULONG HashEx32x4Vector:1;

        //
        // When set, indicates the HashEx32x8() routine uses vector IR.
        //

        ULONG HashEx32x8Vector:1;

        //
        // When set, indicates the HashEx32x16() routine uses vector IR.
        //

        ULONG HashEx32x16Vector:1;

        //
        // When set, indicates the bound Hash16Ex() routine has been compiled.
        //

        ULONG Hash16ExCompiled:1;

        //
        // When set, indicates the bound Hash16Ex32x4() routine has been
        // compiled.
        //

        ULONG Hash16Ex32x4Compiled:1;

        //
        // When set, indicates the bound Hash16Ex32x8() routine has been
        // compiled.
        //

        ULONG Hash16Ex32x8Compiled:1;

        //
        // When set, indicates the bound Hash16Ex32x16() routine has been
        // compiled.
        //

        ULONG Hash16Ex32x16Compiled:1;

        //
        // When set, indicates the Hash16Ex32x4() routine uses vector IR.
        //

        ULONG Hash16Ex32x4Vector:1;

        //
        // When set, indicates the Hash16Ex32x8() routine uses vector IR.
        //

        ULONG Hash16Ex32x8Vector:1;

        //
        // When set, indicates the Hash16Ex32x16() routine uses vector IR.
        //

        ULONG Hash16Ex32x16Vector:1;

        //
        // Unused bits.
        //

        ULONG Unused:15;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_TABLE_HASH_JIT_FLAGS;
C_ASSERT(sizeof(PERFECT_HASH_TABLE_HASH_JIT_FLAGS) == sizeof(ULONG));
typedef PERFECT_HASH_TABLE_HASH_JIT_FLAGS
      *PPERFECT_HASH_TABLE_HASH_JIT_FLAGS;

//
// Define the PERFECT_HASH_TABLE_JIT_INTERFACE structure used for QueryInterface
// exposure of JIT-compiled routines.
//

typedef struct _PERFECT_HASH_TABLE_JIT_INTERFACE {
    PPERFECT_HASH_TABLE_JIT_INTERFACE_VTBL Vtbl;
    struct _PERFECT_HASH_TABLE *Table;
} PERFECT_HASH_TABLE_JIT_INTERFACE;
typedef PERFECT_HASH_TABLE_JIT_INTERFACE
      *PPERFECT_HASH_TABLE_JIT_INTERFACE;

extern PERFECT_HASH_TABLE_JIT_INTERFACE_VTBL PerfectHashTableJitInterfaceVtbl;

//
// Define the PERFECT_HASH_TABLE_HASH_JIT_INTERFACE structure used for
// QueryInterface exposure of hash JIT-compiled routines.
//

typedef struct _PERFECT_HASH_TABLE_HASH_JIT_INTERFACE {
    PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE_VTBL Vtbl;
    struct _PERFECT_HASH_TABLE *Table;
} PERFECT_HASH_TABLE_HASH_JIT_INTERFACE;
typedef PERFECT_HASH_TABLE_HASH_JIT_INTERFACE
      *PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE;

//
// Define the PERFECT_HASH_TABLE_JIT structure.
//

typedef struct _PERFECT_HASH_TABLE_JIT {
    ULONG SizeOfStruct;
    PERFECT_HASH_TABLE_JIT_FLAGS Flags;
    PERFECT_HASH_JIT_MAX_ISA_ID JitMaxIsa;
    PERFECT_HASH_ALGORITHM_ID AlgorithmId;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId;
    //
    // Pad out to an 8-byte boundary.
    //
    ULONGLONG Padding;
    PVOID ExecutionEngine;
    PVOID Context;
    PVOID Index32Function;
    PVOID Index64Function;
    PVOID Index32x2Function;
    PVOID Index32x4Function;
    PVOID Index32x8Function;
    PVOID Index32x16Function;
    PVOID Index64x2Function;
    PVOID Index64x4Function;
    PVOID Index64x8Function;
    PVOID Index64x16Function;
    PVOID Assigned16Padded;
    ULONGLONG Assigned16PaddedSize;
    PPERFECT_HASH_TABLE_INDEX OriginalIndex;
    PPERFECT_HASH_TABLE_QUERY_INTERFACE OriginalQueryInterface;
    CHAR TargetCpu[PERFECT_HASH_JIT_CPU_NAME_MAX_CHARS];
    CHAR TargetFeatures[PERFECT_HASH_JIT_CPU_FEATURES_MAX_CHARS];
#if defined(PH_WINDOWS) && defined(_M_ARM64)
    // One OS function table per separately allocated RawDog batch routine.
    RUNTIME_FUNCTION RawDogBatchUnwind[3];
#endif
    // Append RawDog pointer-batch routines here to preserve LLVM plugin offsets.
    PVOID Index32BatchFunction;
    PVOID Index32x4PtrFunction;
    PVOID Index32x8PtrFunction;
    PVOID Index32x16PtrFunction;
#if defined(PH_WINDOWS) && defined(_M_X64)
    RUNTIME_FUNCTION RawDogX64Unwind[4];
#endif
} PERFECT_HASH_TABLE_JIT;
typedef PERFECT_HASH_TABLE_JIT *PPERFECT_HASH_TABLE_JIT;

//
// Seeds and mask for one caller of the JIT-compiled hash routines.  The layout
// is shared with the generated code, which indexes it as an array of ULONGs.
//

typedef struct _PERFECT_HASH_HASH_JIT_SEEDS {
    ULONG Seed1;
    ULONG Seed2;
    ULONG Seed3Byte1;
    ULONG Seed3Byte2;
    ULONG Seed3Byte3;
    ULONG Seed3Byte4;
    ULONG Seed4;
    ULONG Seed5;
    ULONG HashMask;
} PERFECT_HASH_HASH_JIT_SEEDS;
typedef PERFECT_HASH_HASH_JIT_SEEDS *PPERFECT_HASH_HASH_JIT_SEEDS;
typedef const PERFECT_HASH_HASH_JIT_SEEDS *PCPERFECT_HASH_HASH_JIT_SEEDS;

FORCEINLINE
VOID
InitializeHashJitSeeds(
    _Out_ PPERFECT_HASH_HASH_JIT_SEEDS JitSeeds,
    _In_reads_(5) const ULONG *Seeds,
    _In_ ULONG Mask
    )
{
    ULONG Seed3 = Seeds[2];

    JitSeeds->Seed1 = Seeds[0];
    JitSeeds->Seed2 = Seeds[1];
    JitSeeds->Seed3Byte1 = (Seed3 & 31u);
    JitSeeds->Seed3Byte2 = ((Seed3 >> 8) & 31u);
    JitSeeds->Seed3Byte3 = ((Seed3 >> 16) & 31u);
    JitSeeds->Seed3Byte4 = ((Seed3 >> 24) & 31u);
    JitSeeds->Seed4 = Seeds[3];
    JitSeeds->Seed5 = Seeds[4];
    JitSeeds->HashMask = Mask;
}

//
// Signatures of the JIT-compiled hash routines that take the caller's seeds.
// The 16-bit routines pack both vertices into one ULONG per key.
//

typedef
ULONGLONG
(PERFECT_HASH_JIT_HASH_EX)(
    _In_ ULONG Key,
    _In_ PCPERFECT_HASH_HASH_JIT_SEEDS Seeds
    );
typedef PERFECT_HASH_JIT_HASH_EX *PPERFECT_HASH_JIT_HASH_EX;

typedef
VOID
(PERFECT_HASH_JIT_HASH_EX_BATCH)(
    _In_ PULONG Keys,
    _Out_ PULONGLONG VertexPairs,
    _In_ PCPERFECT_HASH_HASH_JIT_SEEDS Seeds
    );
typedef PERFECT_HASH_JIT_HASH_EX_BATCH *PPERFECT_HASH_JIT_HASH_EX_BATCH;

typedef
ULONG
(PERFECT_HASH_JIT_HASH16_EX)(
    _In_ ULONG Key,
    _In_ PCPERFECT_HASH_HASH_JIT_SEEDS Seeds
    );
typedef PERFECT_HASH_JIT_HASH16_EX *PPERFECT_HASH_JIT_HASH16_EX;

typedef
VOID
(PERFECT_HASH_JIT_HASH16_EX_BATCH)(
    _In_ PULONG Keys,
    _Out_ PULONG VertexPairs,
    _In_ PCPERFECT_HASH_HASH_JIT_SEEDS Seeds
    );
typedef PERFECT_HASH_JIT_HASH16_EX_BATCH *PPERFECT_HASH_JIT_HASH16_EX_BATCH;

//
// Define the PERFECT_HASH_TABLE_HASH_JIT structure.
//

typedef struct _PERFECT_HASH_TABLE_HASH_JIT {
    ULONG SizeOfStruct;
    PERFECT_HASH_TABLE_HASH_JIT_FLAGS Flags;
    PERFECT_HASH_JIT_MAX_ISA_ID JitMaxIsa;
    PERFECT_HASH_ALGORITHM_ID AlgorithmId;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId;
    ULONGLONG Padding;
    PVOID ExecutionEngine;
    PVOID Context;

    //
    // The request this JIT was compiled for.  An identical request reuses it.
    //

    PERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags;
    ULONG Padding2;

    //
    // Routines that take the caller's seeds as their final parameter.  The
    // solver calls these, with each graph supplying its own seeds.
    //

    PVOID HashExFunction;
    PVOID HashEx32x4Function;
    PVOID HashEx32x8Function;
    PVOID HashEx32x16Function;
    PVOID Hash16ExFunction;
    PVOID Hash16Ex32x4Function;
    PVOID Hash16Ex32x8Function;
    PVOID Hash16Ex32x16Function;

    //
    // Routines returned by the Bind methods of the hash JIT interface.  They
    // all read BoundSeeds, which every Bind call overwrites.
    //

    PPERFECT_HASH_HASH_JIT_SEEDS BoundSeeds;
    PVOID BoundHashExFunction;
    PVOID BoundHashEx32x4Function;
    PVOID BoundHashEx32x8Function;
    PVOID BoundHashEx32x16Function;
    PVOID BoundHash16ExFunction;
    PVOID BoundHash16Ex32x4Function;
    PVOID BoundHash16Ex32x8Function;
    PVOID BoundHash16Ex32x16Function;
    PPERFECT_HASH_TABLE_QUERY_INTERFACE OriginalQueryInterface;
} PERFECT_HASH_TABLE_HASH_JIT;
typedef PERFECT_HASH_TABLE_HASH_JIT *PPERFECT_HASH_TABLE_HASH_JIT;

#define NoFileIo(Table) ((Table)->TableCreateFlags.NoFileIo == TRUE)
#define IsParanoid(Table) ((Table)->TableCreateFlags.Paranoid == TRUE)
#define IsDisableOddSeeds(Table) \
    ((Table)->TableCreateFlags.DisableOddSeeds != FALSE)
#define IsIndexOnly(Table) ((Table)->TableCreateFlags.IndexOnly != FALSE)
#define UseRwsSectionForTableValues(Table) \
    ((Table)->TableCreateFlags.UseRwsSectionForTableValues != FALSE)

#define UseNonTemporalAvx2Routines(Table) \
    ((Table)->TableCreateFlags.UseNonTemporalAvx2Routines != FALSE)

#define WasTableInfoOnDiskHeapAllocated(Table) \
    ((Table)->State.TableInfoOnDiskWasHeapAllocated == TRUE)

#define WasTableDataHeapAllocated(Table) \
    ((Table)->State.TableDataWasHeapAllocated == TRUE)

#define WantsAutoResizeIfKeysToEdgesRatioExceedsLimit(Table) \
    ((Table)->State.AutoResize != FALSE)

#define IncludeNumberOfTableResizeEventsInOutputPath(Table) (                  \
    ((Table)->TableCreateFlags.IncludeNumberOfTableResizeEventsInOutputPath == \
     TRUE)                                                                     \
)

#define IncludeNumberOfTableElementsInOutputPath(Table) (                  \
    ((Table)->TableCreateFlags.IncludeNumberOfTableElementsInOutputPath == \
     TRUE)                                                                 \
)

#define TableResizeRequiresRename(Table) (                 \
    IncludeNumberOfTableResizeEventsInOutputPath(Table) || \
    IncludeNumberOfTableElementsInOutputPath(Table)        \
)

FORCEINLINE
BOOLEAN
SkipWritingCsvRow(
    _In_ PERFECT_HASH_TABLE_CREATE_FLAGS Flags,
    _In_ HRESULT TableCreateResult
    )
{
    return (
        (Flags.OmitCsvRowIfTableCreateFailed && TableCreateResult != S_OK) ||
        (Flags.OmitCsvRowIfTableCreateSucceeded && TableCreateResult == S_OK)
    );
}


#ifdef PH_LINUX
//
// BulkCreate lends a single ordered solver the shared minimum for one
// input. Only Winner points into shared memory. Wave and Stop are the
// bounds observed when admitting a wave and retiring the worker.
//

typedef struct _PH_BULK_BOUND {
    PULONGLONG Winner;
    ULONGLONG Wave;
    ULONGLONG Stop;
    ULONG Width;
} PH_BULK_BOUND, *PPH_BULK_BOUND;
#endif

//
// Define the PERFECT_HASH_TABLE structure.
//

typedef struct _Struct_size_bytes_(SizeOfStruct) _PERFECT_HASH_TABLE {

    COMMON_COMPONENT_HEADER(PERFECT_HASH_TABLE);

    //
    // Capture any flags provided during table creation, loading and
    // compilation.
    //

    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    PERFECT_HASH_TABLE_LOAD_FLAGS TableLoadFlags;
    PERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags;

    //
    // Type to use for the table data/assigned array when generating the C files
    // for the compiled perfect hash table.
    //

    TYPE TableDataArrayType;

    //
    // Type to use for the table values when generating the C files for the
    // compiled perfect hash table.
    //

    TYPE ValueType;

    //
    // Size of an individual value in the hash table, in bytes.  (Must be
    // either 4 or 8 bytes.)
    //

    SIZE_T ValueSizeInBytes;

    //
    // Optional table creation parameters specified to Create().
    //

    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters;

    //
    // Pointer to the active on-disk structure describing the table.  This may
    // be backed by stack-allocated memory (during creation), heap-allocated
    // memory (after creation), or memory mapped memory (if loaded from disk).
    //

    struct _TABLE_INFO_ON_DISK *TableInfoOnDisk;

    //
    // If keys were downsized during load, capture the metadata required to
    // downsize 64-bit keys at runtime (e.g. for JIT Index64 routines).
    //

    ULONGLONG DownsizeBitmap;
    ULONGLONG DownsizeShiftedMask;
    BYTE DownsizeTrailingZeros;
    BYTE DownsizeContiguous;
    BYTE DownsizePadding[6];

    //
    // If we're in "find best coverage" mode, a pointer to an assigned memory
    // coverage structure that reflects the coverage of the winning graph.
    //

    union {
        struct _ASSIGNED_MEMORY_COVERAGE *Coverage;
        struct _ASSIGNED16_MEMORY_COVERAGE *Coverage16;
    };

    //
    // Pointer to a string representation of the Index() routine's
    // implementation in C.
    //

    PCSTRING IndexImplString;

    //
    // If a table is loaded or created successfully, an array will be allocated
    // for storing values (as part of the Insert()/Lookup() API), the base
    // address for which is captured by the next field.
    //

    union {
        PVOID ValuesBaseAddress;
        PULONG Values;
    };

    ULONGLONG ValuesArraySizeInBytes;

    //
    // Pointer to the base address of the table data.  During creation, this
    // is referred to as the "Assigned" array.  During the load phase, it is
    // referred to as "table data".
    //

    union {
        PULONG Assigned;
        PUSHORT Assigned16;
        PULONG TableData;
        PVOID TableDataBaseAddress;
    };

    ULONGLONG TableDataSizeInBytes;

    //
    // Capture the number of elements in the underlying perfect hash table.
    // This refers to the number of vertices for the CHM algorithm, or can
    // mean the rounded-up power-of-2 size.  The masking implementations need
    // an agnostic way to access this value, which is why it is provided here
    // at the table level (despite being obtainable from things like the number
    // of vertices or Keys->NumberOfKeys).
    //

    ULONG HashSize;
    ULONG IndexSize;

    //
    // Similarly, provide a convenient way to access the table "shift" amount
    // if a shifting mask routine is active.  This value is the number of
    // trailing zeros of the Size above for tables whose size is a power of 2.
    //

    ULONG HashShift;
    ULONG IndexShift;

    //
    // FastRange stores a bank size in the hash mask slot.
    //

    union {
        ULONG HashMask;
        ULONG Bank2Elements;
    };
    ULONG IndexMask;

    //
    // The following value represents how many times we need to XOR the high
    // part of a word with the low part of a word -- where word is being used
    // in the general computer word sense (i.e. not a 2-byte short) -- such
    // that the final value is within the bounds of the table mask.  It is
    // also the value of log2(Table->Shift).
    //

    ULONG HashFold;
    ULONG IndexFold;

    //
    // Bank1Elements is V for ClassicPow2, V / 2 for BipartitePow2,
    // and M1 for FastRange.  Only bipartite layouts use it as the
    // offset of the second bank.
    //

    union {
        ULONG Bank1Elements;
        ULONG SecondOffset;
    };
    ULONG NumberOfEdges;

    //
    // If a resize event is triggered, this field will capture the new number
    // of vertices to use in search of a perfect hash table solution.  (This
    // will always be at least equal to or greater than the number of keys.)
    //

    ULARGE_INTEGER RequestedNumberOfTableElements;

    //
    // The solutions found ratio obtained from prior runs.  This is essentially
    // the probability of the graph being solved based on prior observations of
    // how many attempts it took before a solution was found.
    //

    DOUBLE PriorSolutionsFoundRatio;

    //
    // The solutions found ratio (number of solutions found divided by the
    // number of attempts) of this current run, assuming a solution was found
    // (set after table creation has completed successfully).
    //

    DOUBLE SolutionsFoundRatio;

    //
    // If a keys to edges ratio exceeds this value, an initial table resize will
    // be done prior to starting solving.
    //

    DOUBLE AutoResizeWhenKeysToEdgesRatioExceeds;

    //
    // If PriorSolutionsFoundRatio has been supplied, PredictedAttempts will
    // capture the predicted number of attempts required before a successful
    // graph will be obtained.
    //

    ULONG PriorPredictedAttempts;

    //
    // If a solution was found (i.e. we have a solutions found ratio), this
    // will capture the predicted attempts for the given solutions found ratio
    // after solving has completed.
    //

    ULONG PredictedAttempts;

    //
    // The algorithm in use.
    //

    PERFECT_HASH_ALGORITHM_ID AlgorithmId;

    //
    // The hash function in use.
    //

    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;

    //
    // The masking type in use.
    //

    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId;

    //
    // Maximum recursion depth observed by the graph traversal function.
    //

    ULONG MaximumGraphTraversalDepth;

    //
    // Number of empty vertices encountered during graph assignment step.
    //

    ULONG NumberOfEmptyVertices;

    //
    // Number of collisions encountered during graph assignment step.
    //

    ULONG NumberOfCollisionsDuringAssignment;

    //
    // Backend GraphImpl version (i.e. 1 == GraphImpl1.c).  Defaults to
    // DEFAULT_GRAPH_IMPL_VERSION.
    //

    ULONG GraphImpl;

    //
    // Pad out to an 8-byte boundary.
    //

    ULONG Padding1;

    //
    // Pointer to the path for the output directory (below).
    //

    PPERFECT_HASH_PATH OutputPath;

    //
    // Pointer to the output directory for this table.
    //

    PPERFECT_HASH_DIRECTORY OutputDirectory;

    //
    // Pointer to the keys corresponding to this perfect hash table.  May be
    // NULL.
    //

    PPERFECT_HASH_KEYS Keys;

    //
    // Pointer to the PERFECT_HASH_CONTEXT structure in use.
    //

    PPERFECT_HASH_CONTEXT Context;

    //
    // Timestamp of instance creation.  The STRING structure's Buffer is wired
    // up to the address of the TimestampBuffer variable.
    //

    FILETIME64 FileTime;
    SYSTEMTIME SystemTime;
    CHAR TimestampBuffer[RTL_TIMESTAMP_FORMAT_LENGTH];
    STRING TimestampString;

    //
    // Pointers to STRINGs representing the type names to use for primitive
    // variables (index, keys, seeds, values etc).
    //

    PCSTRING SeedTypeName;
    PCSTRING IndexTypeName;
    PCSTRING KeySizeTypeName;
    PCSTRING KeysArrayTypeName;
    PCSTRING TableDataArrayTypeName;
    PCSTRING OriginalKeySizeTypeName;
    union {
        PCSTRING ValueTypeName;
        PCSTRING TableValuesArrayTypeName;
    };

    //
    // Pointer to the array of C type names based on enum TYPE values.  Defaults
    // to the global constant CTypeNames.
    //

    PCSTRING CTypeNames;

    //
    // Pointer to an optional remark supplied on the command line.
    //

    PCUNICODE_STRING Remark;

    //
    // Pointers to files associated with the table.
    //

#define EXPAND_AS_FILE(             \
    Verb, VUpper, Name, Upper,      \
    EofType, EofValue,              \
    Suffix, Extension, Stream, Base \
)                                   \
    PPERFECT_HASH_FILE Name;

#define EXPAND_AS_FIRST_FILE(         \
    Verb, VUpper, Name, Upper,        \
    EofType, EofValue,                \
    Suffix, Extension, Stream, Base   \
)                                     \
    union {                           \
        PPERFECT_HASH_FILE Name;      \
        PPERFECT_HASH_FILE FirstFile; \
    };

#define EXPAND_AS_LAST_FILE(         \
    Verb, VUpper, Name, Upper,       \
    EofType, EofValue,               \
    Suffix, Extension, Stream, Base  \
)                                    \
    union {                          \
        PPERFECT_HASH_FILE Name;     \
        PPERFECT_HASH_FILE LastFile; \
    };

    //
    // The V2 LLVM plugin addresses Jit and HashJit by offset.  Keep the
    // original 48 file pointers' space plus the space freed by moving
    // SlowIndexTimestamp to the end.  This fits all 64 file IDs without
    // shifting the plugin's fields when a new file type is added.
    //

    union {
        struct {
            FILE_WORK_TABLE(EXPAND_AS_FIRST_FILE,
                            EXPAND_AS_FILE,
                            EXPAND_AS_LAST_FILE)
        };
        BYTE V2FileStorage[48 * sizeof(PPERFECT_HASH_FILE) + sizeof(TIMESTAMP)];
    };

    //
    // Benchmarking timestamps.
    //

    ULONG BenchmarkWarmups;
    ULONG BenchmarkAttempts;
    ULONG BenchmarkIterations;

    ULONG MaxSolveTimeInSeconds;
    FILETIME64 RelativeMaxSolveTimeInFiletime;

    TIMESTAMP SeededHashTimestamp;
    TIMESTAMP NullSeededHashTimestamp;

    //
    // Cycle counters and elapsed microseconds copied from the winning graph.
    //

    DECL_GRAPH_COUNTERS_WITHIN_STRUCT();

    LARGE_INTEGER CuAddKeysElapsedMicroseconds;
    LARGE_INTEGER CuIsAcyclicElapsedMicroseconds;
    LARGE_INTEGER CuAssignElapsedMicroseconds;
    LARGE_INTEGER CuVerifyElapsedMicroseconds;

    //
    // Rng details from the winning graph.
    //

    ULONGLONG RngSeed;
    ULONGLONG RngSubsequence;
    ULONGLONG RngOffset;
    ULONGLONG RngCurrentOffset;

    //
    // Time it took to solve the graph, in seconds.
    //

    DOUBLE SolveDurationInSeconds;

    //
    // Ratios between keys, edges and vertices, assuming the graph was solved.
    //

    DOUBLE KeysToEdgesRatio;
    DOUBLE KeysToVerticesRatio;

    //
    // Backing vtbl.
    //

    PERFECT_HASH_TABLE_VTBL Interface;

    //
    // Optional JIT state (online compilation).
    //

    PPERFECT_HASH_TABLE_JIT Jit;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;
    // QueryInterface retains the table, so the interface must outlive each
    // individual set of compiled functions.
    PERFECT_HASH_TABLE_JIT_INTERFACE JitInterface;
    PERFECT_HASH_TABLE_HASH_JIT_INTERFACE HashJitInterface;

    // Append reporting fields here to preserve existing JIT field offsets.
    LONGLONG WinningGraphAttempt;

    ULONG CuAttemptRank;
    ULONG CuAttemptStride;
#ifdef PH_LINUX
    PPH_BULK_BOUND BulkBound;
#endif

    TIMESTAMP SlowIndexTimestamp;

} PERFECT_HASH_TABLE;
typedef PERFECT_HASH_TABLE *PPERFECT_HASH_TABLE;

C_ASSERT(FIELD_OFFSET(PERFECT_HASH_TABLE, Bank2Elements) ==
         FIELD_OFFSET(PERFECT_HASH_TABLE, HashSize) + 4 * sizeof(ULONG));
C_ASSERT(FIELD_OFFSET(PERFECT_HASH_TABLE, Bank1Elements) ==
         FIELD_OFFSET(PERFECT_HASH_TABLE, HashSize) + 8 * sizeof(ULONG));
C_ASSERT(FIELD_OFFSET(PERFECT_HASH_TABLE, SecondOffset) ==
         FIELD_OFFSET(PERFECT_HASH_TABLE, Bank1Elements));
C_ASSERT(FIELD_OFFSET(PERFECT_HASH_TABLE, NumberOfEdges) ==
         FIELD_OFFSET(PERFECT_HASH_TABLE, HashSize) + 9 * sizeof(ULONG));
C_ASSERT(NUMBER_OF_FILES * sizeof(PPERFECT_HASH_FILE) <=
         RTL_FIELD_SIZE(PERFECT_HASH_TABLE, V2FileStorage));

//
// V2 plugins use these offsets directly.  The common component header
// embeds a pthread lock, so pin only the measured x86-64 glibc ABI.
//

#if defined(PH_LINUX) && defined(__x86_64__) && defined(__LP64__) && \
    defined(__GLIBC__)
C_ASSERT(FIELD_OFFSET(PERFECT_HASH_TABLE, Jit) == 1808);
C_ASSERT(FIELD_OFFSET(PERFECT_HASH_TABLE, HashJit) == 1816);
C_ASSERT(FIELD_OFFSET(PERFECT_HASH_TABLE, JitInterface) == 1824);
C_ASSERT(FIELD_OFFSET(PERFECT_HASH_TABLE, HashJitInterface) == 1840);
C_ASSERT(FIELD_OFFSET(PERFECT_HASH_TABLE, SlowIndexTimestamp) == 1880);
C_ASSERT(sizeof(PERFECT_HASH_TABLE) == 2032);
#endif

//
// Reservation, budget and reporting counters stay local. Only seed
// selection and normalization use the original one-based attempt.
//

FORCEINLINE
ULONGLONG
GetSeedAttempt(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONGLONG Attempt
    )
{
    if (!Table->CuAttemptStride) {
        return Attempt;
    }
    return 1ULL + Table->CuAttemptRank +
           (Attempt - 1) * Table->CuAttemptStride;
}

#define TryAcquirePerfectHashTableLockExclusive(Table) \
    TryAcquireSRWLockExclusive(&Table->Lock)

#define AcquirePerfectHashTableLockExclusive(Table) \
    AcquireSRWLockExclusive(&Table->Lock)

#define ReleasePerfectHashTableLockExclusive(Table) \
    ReleaseSRWLockExclusive(&Table->Lock)

#define TryAcquirePerfectHashTableLockShared(Table) \
    TryAcquireSRWLockShared(&Table->Lock)

#define AcquirePerfectHashTableLockShared(Table) \
    AcquireSRWLockShared(&Table->Lock)

#define ReleasePerfectHashTableLockShared(Table) \
    ReleaseSRWLockShared(&Table->Lock)

#define PerfectHashTableName(Table) \
    &Table->TableFile->Path->BaseNameA

//
// Helper macro for representing a table create return code as a single char.
//

#define PRINT_CHAR_FOR_TABLE_CREATE_RESULT(Result)               \
                                                                 \
    UnknownTableCreateResult = FALSE;                            \
                                                                 \
    switch (Result) {                                            \
                                                                 \
        case S_OK:                                               \
            DOT();                                               \
            break;                                               \
                                                                 \
        case PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS:      \
            ASTERISK();                                          \
            break;                                               \
                                                                 \
        case PH_I_OUT_OF_MEMORY:                                 \
            EXCLAMATION();                                       \
            break;                                               \
                                                                 \
        case PH_I_LOW_MEMORY:                                    \
            BIGL();                                              \
            break;                                               \
                                                                 \
        case PH_I_TABLE_CREATED_BUT_VALUES_ARRAY_ALLOC_FAILED:   \
            BIGV();                                              \
            break;                                               \
                                                                 \
        case PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED: \
            CROSS();                                             \
            break;                                               \
                                                                 \
        case PH_I_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE:  \
            BIGT();                                              \
            break;                                               \
                                                                 \
        case PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION:  \
            BIGF();                                              \
            break;                                               \
                                                                 \
        case PH_I_CREATE_TABLE_ROUTINE_RECEIVED_SHUTDOWN_EVENT:  \
            BIGS();                                              \
            break;                                               \
                                                                 \
        case PH_I_SOLVE_TIMEOUT_EXPIRED:                         \
            LITTLET();                                           \
            break;                                               \
                                                                 \
        default:                                                 \
            QUESTION();                                          \
            UnknownTableCreateResult = TRUE;                     \
            break;                                               \
    }

//
// Internal method typedefs.
//

typedef
HRESULT
(NTAPI PERFECT_HASH_TABLE_INITIALIZE)(
    _In_ PPERFECT_HASH_TABLE Table
    );
typedef PERFECT_HASH_TABLE_INITIALIZE *PPERFECT_HASH_TABLE_INITIALIZE;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PERFECT_HASH_TABLE_INITIALIZE_TABLE_SUFFIX)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PUNICODE_STRING Suffix,
    _In_opt_ PULONG NumberOfResizeEvents,
    _In_opt_ PULARGE_INTEGER NumberOfTableElements,
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _In_opt_ PCUNICODE_STRING AdditionalSuffix,
    _Out_ PUSHORT AlgorithmOffset
    );
typedef PERFECT_HASH_TABLE_INITIALIZE_TABLE_SUFFIX
      *PPERFECT_HASH_TABLE_INITIALIZE_TABLE_SUFFIX;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PERFECT_HASH_TABLE_CREATE_PATH)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PPERFECT_HASH_PATH ExistingPath,
    _In_opt_ PULONG NumberOfResizeEvents,
    _In_opt_ PULARGE_INTEGER NumberOfTableElements,
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _In_opt_ PCUNICODE_STRING NewDirectory,
    _In_opt_ PCUNICODE_STRING NewBaseName,
    _In_opt_ PCUNICODE_STRING AdditionalSuffix,
    _In_opt_ PCUNICODE_STRING NewExtension,
    _In_opt_ PCUNICODE_STRING NewStreamName,
    _Inout_opt_ PPERFECT_HASH_PATH *Path,
    _Inout_opt_ PPERFECT_HASH_PATH_PARTS *Parts
    );
typedef PERFECT_HASH_TABLE_CREATE_PATH *PPERFECT_HASH_TABLE_CREATE_PATH;

typedef
_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Table->Lock)
HRESULT
(NTAPI PERFECT_HASH_TABLE_CREATE_VALUES_ARRAY)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG ValueSizeInBytes
    );
typedef PERFECT_HASH_TABLE_CREATE_VALUES_ARRAY
      *PPERFECT_HASH_TABLE_CREATE_VALUES_ARRAY;

typedef
VOID
(NTAPI PERFECT_HASH_TABLE_RUNDOWN)(
    _In_ _Post_ptr_invalid_ PPERFECT_HASH_TABLE Table
    );
typedef PERFECT_HASH_TABLE_RUNDOWN *PPERFECT_HASH_TABLE_RUNDOWN;

//
// Function decls.
//

extern PERFECT_HASH_TABLE_INITIALIZE PerfectHashTableInitialize;
extern PERFECT_HASH_TABLE_INITIALIZE_TABLE_SUFFIX
    PerfectHashTableInitializeTableSuffix;
extern PERFECT_HASH_TABLE_CREATE_PATH PerfectHashTableCreatePath;
extern PERFECT_HASH_TABLE_CREATE_VALUES_ARRAY
    PerfectHashTableCreateValuesArray;
extern PERFECT_HASH_TABLE_RUNDOWN PerfectHashTableRundown;
VOID PerfectHashTableReleaseOwnedData(_In_ PPERFECT_HASH_TABLE Table);
VOID PerfectHashTablePublishOwnedData(_In_ PPERFECT_HASH_TABLE Table,
                                     _In_ BOOLEAN IsTableInfo);
VOID PerfectHashTableReleaseFiles(_In_ PPERFECT_HASH_TABLE Table);
extern PERFECT_HASH_TABLE_CREATE PerfectHashTableCreate;
extern PERFECT_HASH_TABLE_LOAD PerfectHashTableLoad;
extern PERFECT_HASH_TABLE_GET_FLAGS PerfectHashTableGetFlags;
extern PERFECT_HASH_TABLE_COMPILE PerfectHashTableCompile;
extern PERFECT_HASH_TABLE_TEST PerfectHashTableTest;
extern PERFECT_HASH_TABLE_INSERT PerfectHashTableInsert;
extern PERFECT_HASH_TABLE_LOOKUP PerfectHashTableLookup;
extern PERFECT_HASH_TABLE_DELETE PerfectHashTableDelete;
extern PERFECT_HASH_TABLE_INDEX PerfectHashTableIndex;
extern PERFECT_HASH_TABLE_GET_ALGORITHM_NAME
    PerfectHashTableGetAlgorithmName;
extern PERFECT_HASH_TABLE_GET_HASH_FUNCTION_NAME
    PerfectHashTableGetHashFunctionName;
extern PERFECT_HASH_TABLE_GET_MASK_FUNCTION_NAME
    PerfectHashTableGetMaskFunctionName;
extern PERFECT_HASH_TABLE_GET_FILE PerfectHashTableGetFile;

//
// Add some helper macros that improve the aesthetics of using the index,
// hash and mask COM-style routines.  All macros assume a Table variable is
// in scope, as well as an Error: label that can be jumped to if the method
// fails.
//

#define INDEX(Key, Result)                                \
    if (FAILED(Table->Vtbl->Index(Table, Key, Result))) { \
        goto Error;                                       \
    }

#define HASH(Key, Result)                                \
    if (FAILED(Table->Vtbl->Hash(Table, Key, Result))) { \
        goto Error;                                      \
    }

#define MASK_HASH(Hash, Result)                               \
    if (FAILED(Table->Vtbl->MaskHash(Table, Hash, Result))) { \
        goto Error;                                           \
    }

#define MASK_INDEX(Hash, Result)                               \
    if (FAILED(Table->Vtbl->MaskIndex(Table, Hash, Result))) { \
        goto Error;                                            \
    }

//
// Declare the functions.
//

#define EXPAND_AS_HASH_FUNC_DECL(Name, NumberOfSeeds, SeedMasks) \
    PERFECT_HASH_TABLE_HASH PerfectHashTableHash##Name;

PERFECT_HASH_HASH_FUNCTION_TABLE_ENTRY(EXPAND_AS_HASH_FUNC_DECL);

#define EXPAND_AS_SEEDED_HASH_FUNC_DECL(Name, NumberOfSeeds, SeedMasks) \
    PERFECT_HASH_TABLE_SEEDED_HASH PerfectHashTableSeededHash##Name;

PERFECT_HASH_HASH_FUNCTION_TABLE_ENTRY(EXPAND_AS_SEEDED_HASH_FUNC_DECL);

PERFECT_HASH_TABLE_MASK_HASH PerfectHashTableMaskHashAnd;

PERFECT_HASH_TABLE_MASK_INDEX PerfectHashTableMaskIndexAnd;

//
// "Ex" versions of hash and seeded hash routines.
//

#define EXPAND_AS_HASH_EX_FUNC_DECL(Name, NumberOfSeeds, SeedMasks) \
    PERFECT_HASH_TABLE_HASH_EX PerfectHashTableHashEx##Name;

PERFECT_HASH_HASH_FUNCTION_TABLE_ENTRY(EXPAND_AS_HASH_EX_FUNC_DECL);

#define EXPAND_AS_SEEDED_HASH_EX_FUNC_DECL(Name, NumberOfSeeds, SeedMasks) \
    PERFECT_HASH_TABLE_SEEDED_HASH_EX PerfectHashTableSeededHashEx##Name;

PERFECT_HASH_HASH_FUNCTION_TABLE_ENTRY(EXPAND_AS_SEEDED_HASH_EX_FUNC_DECL);

//
// 16-bit "Ex" versions of hash and seeded hash routines.
//

#define EXPAND_AS_SEEDED_HASH16_EX_FUNC_DECL(Name, NumberOfSeeds, SeedMasks) \
    PERFECT_HASH_TABLE_SEEDED_HASH16_EX PerfectHashTableSeededHash16Ex##Name;

PERFECT_HASH_HASH_FUNCTION_TABLE_ENTRY(EXPAND_AS_SEEDED_HASH16_EX_FUNC_DECL);

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
