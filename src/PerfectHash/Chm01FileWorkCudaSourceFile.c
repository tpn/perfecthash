/*++

Copyright (c) 2025-2026 Trent Nelson <trent@trent.me>

Module Name:

    Chm01FileWorkCudaSourceFile.c

Abstract:

    This module implements the save file work callback routine for the CUDA
    source file as part of the CHM v1 algorithm implementation for the
    perfect hash library.

--*/

#include "stdafx.h"

#define MAX_CUDA_DOWNSIZE_INLINE_RUNS 8u

typedef struct _CUDA_DOWNSIZE_BIT_RUN {
    ULONG StartBit;
    ULONG RunLength;
    ULONG OutOffset;
} CUDA_DOWNSIZE_BIT_RUN;
typedef CUDA_DOWNSIZE_BIT_RUN *PCUDA_DOWNSIZE_BIT_RUN;

static
VOID
EmitCudaDownsizeKeyRoutine(
    _Inout_ PCHAR *OutputPointer,
    _In_ ULONGLONG DownsizeBitmap
    )
{
    PCHAR Output;
    ULONG Bit;
    ULONG Stage;
    ULONG Shift;
    ULONG RunCount;
    ULONG RunIndex;
    ULONG StartBit;
    ULONG RunLength;
    ULONG OutOffset;
    ULONG RightShift;
    ULONGLONG Mask;
    ULONGLONG Mk;
    ULONGLONG Mp;
    ULONGLONG Mv;
    ULONGLONG RunMask;
    ULONGLONG ShiftedMask;
    ULONGLONG MoveMasks[6];
    CUDA_DOWNSIZE_BIT_RUN Runs[64];

    Output = *OutputPointer;

    OUTPUT_RAW("__host__ __device__ __forceinline__ key_type "
               "downsize_key(std::uint64_t key) noexcept {\n");
    OUTPUT_RAW("    key &= original_key_mask;\n");

    if (DownsizeBitmap == 0ULL) {
        OUTPUT_RAW("    return static_cast<key_type>(key & key_mask);\n");
        OUTPUT_RAW("}\n\n");
        *OutputPointer = Output;
        return;
    }

    //
    // Decompose DownsizeBitmap into contiguous 1-bit runs.  When the bitmap
    // consists of at most MAX_CUDA_DOWNSIZE_INLINE_RUNS contiguous runs, emit
    // fused right-shift + mask + OR expressions (StartBit >= OutOffset holds
    // for every run).  Otherwise emit a 6-stage constant-mask parallel prefix
    // compress (Hacker's Delight 7-4) with zero loops and zero branches.
    //

    Bit = 0;
    RunCount = 0;
    OutOffset = 0;

    while (Bit < 64u) {
        if (((DownsizeBitmap >> Bit) & 1ULL) == 0ULL) {
            Bit++;
            continue;
        }
        StartBit = Bit;
        RunLength = 0;
        while (Bit < 64u && ((DownsizeBitmap >> Bit) & 1ULL) != 0ULL) {
            RunLength++;
            Bit++;
        }
        Runs[RunCount].StartBit = StartBit;
        Runs[RunCount].RunLength = RunLength;
        Runs[RunCount].OutOffset = OutOffset;
        OutOffset += RunLength;
        RunCount++;
    }

    if (RunCount <= MAX_CUDA_DOWNSIZE_INLINE_RUNS) {
        OUTPUT_RAW("    std::uint64_t result = ");
        for (RunIndex = 0; RunIndex < RunCount; RunIndex++) {
            StartBit = Runs[RunIndex].StartBit;
            RunLength = Runs[RunIndex].RunLength;
            OutOffset = Runs[RunIndex].OutOffset;
            RightShift = StartBit - OutOffset;
            if (RunLength >= 64u) {
                ShiftedMask = ~0ULL;
            } else {
                RunMask = (1ULL << RunLength) - 1ULL;
                ShiftedMask = RunMask << OutOffset;
            }
            if (RunIndex > 0u) {
                OUTPUT_RAW(" |\n        ");
            }
            if (RightShift == 0u) {
                OUTPUT_RAW("(key & ");
                OUTPUT_HEX64(ShiftedMask);
                OUTPUT_RAW("ULL)");
            } else {
                OUTPUT_RAW("((key >> ");
                OUTPUT_INT(RightShift);
                OUTPUT_RAW("u) & ");
                OUTPUT_HEX64(ShiftedMask);
                OUTPUT_RAW("ULL)");
            }
        }
        OUTPUT_RAW(";\n");
        OUTPUT_RAW("    return static_cast<key_type>(result & key_mask);\n");
        OUTPUT_RAW("}\n\n");
        *OutputPointer = Output;
        return;
    }

    Mask = DownsizeBitmap;
    Mk = (~Mask) << 1;

    for (Stage = 0; Stage < 6u; Stage++) {
        Mp = Mk ^ (Mk << 1);
        Mp = Mp ^ (Mp << 2);
        Mp = Mp ^ (Mp << 4);
        Mp = Mp ^ (Mp << 8);
        Mp = Mp ^ (Mp << 16);
        Mp = Mp ^ (Mp << 32);
        Mv = Mp & Mask;
        MoveMasks[Stage] = Mv;
        Shift = (1u << Stage);
        Mask = (Mask ^ Mv) | (Mv >> Shift);
        Mk = Mk & (~Mp);
    }

    OUTPUT_RAW("    std::uint64_t x = key & downsize_bitmap;\n");
    OUTPUT_RAW("    std::uint64_t t;\n");

    for (Stage = 0; Stage < 6u; Stage++) {
        if (MoveMasks[Stage] == 0ULL) {
            continue;
        }
        Shift = (1u << Stage);
        OUTPUT_RAW("    t = x & ");
        OUTPUT_HEX64(MoveMasks[Stage]);
        OUTPUT_RAW("ULL;\n");
        OUTPUT_RAW("    x = (x ^ t) | (t >> ");
        OUTPUT_INT(Shift);
        OUTPUT_RAW("u);\n");
    }

    OUTPUT_RAW("    return static_cast<key_type>(x & key_mask);\n");
    OUTPUT_RAW("}\n\n");

    *OutputPointer = Output;
    return;
}

_Use_decl_annotations_
HRESULT
PrepareCudaSourceFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    )
{
    HRESULT Result = S_OK;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_KEYS Keys;
    PPERFECT_HASH_FILE File;
    PTABLE_INFO_ON_DISK TableInfo;
    ULONGLONG NumberOfKeys;
    ULONGLONG NumberOfTableElements;
    ULONGLONG KeyElementBytes;
    ULONGLONG TableElementBytes;
    ULONGLONG BaseSize;
    ULONGLONG RequiredSize;
    ULONGLONG AlignedSize;
    LARGE_INTEGER EndOfFile;

    //
    // Initialize aliases.
    //

    Table = Context->Table;
    Keys = Table->Keys;
    File = *Item->FilePointer;
    TableInfo = &Context->GraphInfoOnDisk->TableInfoOnDisk;

    if (!File) {
        return E_UNEXPECTED;
    }

    NumberOfKeys = Keys->NumberOfKeys.QuadPart;
    NumberOfTableElements = TableInfo->NumberOfTableElements.QuadPart;

    //
    // Estimate the required output size.  Use conservative per-element byte
    // counts to cover fixed-width hex output, separators, and indentation.
    //

    BaseSize = Context->SystemAllocationGranularity;
    TableElementBytes = 64;
    KeyElementBytes = 40;

    RequiredSize = (
        BaseSize +
        (1024 * 1024) +
        (NumberOfTableElements * TableElementBytes) +
        (NumberOfKeys * KeyElementBytes)
    );

    AlignedSize = ALIGN_UP(RequiredSize,
                           Context->SystemAllocationGranularity);

    if (AlignedSize > (ULONGLONG)File->FileInfo.EndOfFile.QuadPart) {
        EndOfFile.QuadPart = (LONGLONG)AlignedSize;
        AcquirePerfectHashFileLockExclusive(File);
        Result = File->Vtbl->Extend(File, &EndOfFile);
        ReleasePerfectHashFileLockExclusive(File);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashFileExtend, Result);
        }
    }

    return Result;
}

_Use_decl_annotations_
HRESULT
SaveCudaSourceFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    )
{
    PRTL Rtl;
    PCHAR Base;
    PCHAR Output;
    ULONG Count;
    PULONG Long;
    ULONGLONG Index;
    PCSTRING Name;
    ULONG Seed1;
    ULONG Seed2;
    ULONG Seed3;
    ULONG Seed4;
    ULONG Seed5;
    ULONG Seed3Byte1;
    ULONG Seed3Byte2;
    ULONG Seed3Byte3;
    ULONG Seed3Byte4;
    PULONG Source;
    PUSHORT Source16;
    ULONGLONG NumberOfKeys;
    ULONG NumberOfSeeds;
    BOOLEAN UsingAssigned16;
    BOOLEAN Supported;
    HRESULT Result = S_OK;
    PPERFECT_HASH_KEYS Keys;
    PPERFECT_HASH_PATH Path;
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_TABLE Table;
    PGRAPH Graph;
    PTABLE_INFO_ON_DISK TableInfo;
    ULONGLONG TotalNumberOfElements;
    const ULONG Indent = 0x20202020;

    //
    // Initialize aliases.
    //

    Rtl = Context->Rtl;
    Table = Context->Table;
    Keys = Table->Keys;
    File = *Item->FilePointer;
    Path = GetActivePath(File);
    Name = &Path->TableNameA;
    TableInfo = &Context->GraphInfoOnDisk->TableInfoOnDisk;
    Graph = (PGRAPH)Context->SolvedContext;
    TotalNumberOfElements = TableInfo->NumberOfTableElements.QuadPart;
    // File save callbacks run concurrently.  The metadata stream may not
    // have published the winning seeds yet; use the solved graph directly.
    NumberOfSeeds = Graph->NumberOfSeeds;
    NumberOfKeys = Keys->NumberOfKeys.QuadPart;
    UsingAssigned16 = (
        Table->State.UsingAssigned16 != FALSE ||
        TableInfo->AssignedElementSizeInBytes == sizeof(USHORT)
    );
    Supported = (
        Table->MaskFunctionId == PerfectHashAndMaskFunctionId &&
        IsGoodPerfectHashHashFunctionId(Table->HashFunctionId)
    );

    Base = (PCHAR)File->BaseAddress;
    Output = Base;

    //
    // Write header and includes.
    //

    OUTPUT_RAW("// Auto-generated by Perfect Hash.\n");
    OUTPUT_RAW("// Define PERFECTHASH_GENERATED_CUDA_LIBRARY_ONLY to omit the\n");
    OUTPUT_RAW("// host-side smoke-test harness and emit only reusable lookup\n");
    OUTPUT_RAW("// code suitable for downstream compilation or runtime JIT.\n");
    OUTPUT_RAW("#include <cuda_runtime.h>\n");
    OUTPUT_RAW("#include <cstdint>\n");
    OUTPUT_RAW("#include <cstddef>\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_GENERATED_CUDA_LIBRARY_ONLY\n");
    OUTPUT_RAW("#include <cstdio>\n");
    OUTPUT_RAW("#include <vector>\n");
    OUTPUT_RAW("#include <cstdlib>\n");
    OUTPUT_RAW("#endif\n\n");

    OUTPUT_RAW("namespace perfecthash::generated::");
    OUTPUT_STRING(Name);
    OUTPUT_RAW(" {\n\n");

    OUTPUT_RAW("inline constexpr std::uint32_t algorithm_id = ");
    OUTPUT_INT(Table->AlgorithmId);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t hash_function_id = ");
    OUTPUT_INT(Table->HashFunctionId);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t mask_function_id = ");
    OUTPUT_INT(Table->MaskFunctionId);
    OUTPUT_RAW("u;\n\n");

    OUTPUT_RAW("inline constexpr std::uint32_t key_size_bytes = ");
    OUTPUT_INT(Keys->KeySizeInBytes);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t original_key_size_bytes = ");
    OUTPUT_INT(Keys->OriginalKeySizeInBytes);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::size_t number_of_keys = ");
    OUTPUT_INT((ULONG)NumberOfKeys);
    OUTPUT_RAW(";\n");
    OUTPUT_RAW("inline constexpr std::size_t number_of_table_elements = ");
    OUTPUT_INT((ULONG)TotalNumberOfElements);
    OUTPUT_RAW(";\n\n");

    OUTPUT_RAW("inline constexpr std::uint32_t hash_mask = ");
    OUTPUT_HEX(TableInfo->HashMask);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t index_mask = ");
    OUTPUT_HEX(TableInfo->IndexMask);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint64_t downsize_bitmap = ");
    if (KeysWereDownsized(Keys)) {
        OUTPUT_HEX64(Keys->DownsizeBitmap);
        OUTPUT_RAW("ULL");
    } else {
        OUTPUT_RAW("0ULL");
    }
    OUTPUT_RAW(";\n\n");

    if (Keys->KeySizeInBytes <= 4) {
        OUTPUT_RAW("using key_type = std::uint32_t;\n");
    } else {
        OUTPUT_RAW("using key_type = std::uint64_t;\n");
    }

    if (Keys->OriginalKeySizeInBytes <= 4) {
        OUTPUT_RAW("using original_key_type = std::uint32_t;\n");
    } else {
        OUTPUT_RAW("using original_key_type = std::uint64_t;\n");
    }

    if (UsingAssigned16) {
        OUTPUT_RAW("using table_data_type = std::uint16_t;\n\n");
    } else {
        OUTPUT_RAW("using table_data_type = std::uint32_t;\n\n");
    }

    OUTPUT_RAW("inline constexpr std::uint32_t key_bits = "
               "key_size_bytes * 8u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t original_key_bits = "
               "original_key_size_bytes * 8u;\n");
    OUTPUT_RAW("constexpr std::uint64_t mask_from_bits("
               "std::uint32_t bits) noexcept {\n");
    OUTPUT_RAW("    return (bits >= 64u) ? ~0ULL : ((1ULL << bits) - 1ULL);\n");
    OUTPUT_RAW("}\n");
    OUTPUT_RAW("inline constexpr std::uint64_t key_mask = "
               "mask_from_bits(key_bits);\n");
    OUTPUT_RAW("inline constexpr std::uint64_t original_key_mask = "
               "mask_from_bits(original_key_bits);\n\n");

    OUTPUT_RAW("inline constexpr bool kSupported = ");
    if (Supported) {
        OUTPUT_RAW("true");
    } else {
        OUTPUT_RAW("false");
    }
    OUTPUT_RAW(";\n\n");

    //
    // Write seed data.
    //

    OUTPUT_RAW("inline constexpr std::uint32_t number_of_seeds = ");
    OUTPUT_INT(NumberOfSeeds);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t seed1 = ");
    OUTPUT_HEX((NumberOfSeeds >= 1) ? Graph->Seeds[0] : 0);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t seed2 = ");
    OUTPUT_HEX((NumberOfSeeds >= 2) ? Graph->Seeds[1] : 0);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t seed3 = ");
    OUTPUT_HEX((NumberOfSeeds >= 3) ? Graph->Seeds[2] : 0);
    OUTPUT_RAW("u;\n\n");
    OUTPUT_RAW("inline constexpr std::uint32_t seed4 = ");
    OUTPUT_HEX((NumberOfSeeds >= 4) ? Graph->Seeds[3] : 0);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t seed5 = ");
    OUTPUT_HEX((NumberOfSeeds >= 5) ? Graph->Seeds[4] : 0);
    OUTPUT_RAW("u;\n\n");

    Seed1 = (NumberOfSeeds >= 1 ? Graph->Seeds[0] : 0);
    Seed2 = (NumberOfSeeds >= 2 ? Graph->Seeds[1] : 0);
    Seed3 = (NumberOfSeeds >= 3 ? Graph->Seeds[2] : 0);
    Seed4 = (NumberOfSeeds >= 4 ? Graph->Seeds[3] : 0);
    Seed5 = (NumberOfSeeds >= 5 ? Graph->Seeds[4] : 0);
    Seed3Byte1 = (Seed3 & 0xff);
    Seed3Byte2 = ((Seed3 >> 8) & 0xff);
    Seed3Byte3 = ((Seed3 >> 16) & 0xff);
    Seed3Byte4 = ((Seed3 >> 24) & 0xff);

    OUTPUT_RAW("inline constexpr std::uint32_t seed3_byte1 = ");
    OUTPUT_HEX(Seed3Byte1);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t seed3_byte2 = ");
    OUTPUT_HEX(Seed3Byte2);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t seed3_byte3 = ");
    OUTPUT_HEX(Seed3Byte3);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr std::uint32_t seed3_byte4 = ");
    OUTPUT_HEX(Seed3Byte4);
    OUTPUT_RAW("u;\n\n");

    //
    // Write the table data array.
    //

    OUTPUT_RAW("static const table_data_type table_data[");
    OUTPUT_RAW("number_of_table_elements] = {\n");

    if (UsingAssigned16) {
        if (Graph && !IsUsingAssigned16(Graph)) {
            Source = Graph->Assigned;
            if (!ARGUMENT_PRESENT(Source)) {
                return E_POINTER;
            }
            for (Index = 0, Count = 0;
                 Index < TotalNumberOfElements;
                 Index++) {
                USHORT Narrowed;
                if (Count == 0) {
                    INDENT();
                }
                Narrowed = (USHORT)*Source++;
                OUTPUT_HEX(Narrowed);
                *Output++ = ',';
                if (++Count == 4) {
                    Count = 0;
                    *Output++ = '\n';
                } else {
                    *Output++ = ' ';
                }
            }
        } else {
            Source16 = (Graph && Graph->Assigned16) ? Graph->Assigned16 : Table->Assigned16;
            if (!ARGUMENT_PRESENT(Source16)) {
                return E_POINTER;
            }
            for (Index = 0, Count = 0;
                 Index < TotalNumberOfElements;
                 Index++) {
                if (Count == 0) {
                    INDENT();
                }
                OUTPUT_HEX(*Source16++);
                *Output++ = ',';
                if (++Count == 4) {
                    Count = 0;
                    *Output++ = '\n';
                } else {
                    *Output++ = ' ';
                }
            }
        }
    } else {
        Source = (Graph && Graph->Assigned) ? Graph->Assigned : Table->Assigned;
        if (!ARGUMENT_PRESENT(Source)) {
            return E_POINTER;
        }

        for (Index = 0, Count = 0;
             Index < TotalNumberOfElements;
             Index++) {

            if (Count == 0) {
                INDENT();
            }

            OUTPUT_HEX(*Source++);

            *Output++ = ',';

            if (++Count == 4) {
                Count = 0;
                *Output++ = '\n';
            } else {
                *Output++ = ' ';
            }
        }
    }

    if (*(Output - 1) == ' ') {
        *(Output - 1) = '\n';
    }

    OUTPUT_RAW("};\n\n");

    //
    // Write the keys array.
    //

    OUTPUT_RAW("static const original_key_type keys[number_of_keys] = {\n");

    if (Keys->OriginalKeySizeType == LongType) {

        PULONG SourceKeys;

        SourceKeys = (PULONG)Keys->KeyArrayBaseAddress;

        for (Index = 0, Count = 0; Index < NumberOfKeys; Index++) {

            if (Count == 0) {
                INDENT();
            }

            OUTPUT_HEX(*SourceKeys++);

            *Output++ = ',';

            if (++Count == 4) {
                Count = 0;
                *Output++ = '\n';
            } else {
                *Output++ = ' ';
            }
        }

    } else if (Keys->OriginalKeySizeType == LongLongType) {

        PULONGLONG SourceKeys;

        SourceKeys = (PULONGLONG)Keys->File->BaseAddress;

        for (Index = 0, Count = 0; Index < NumberOfKeys; Index++) {

            if (Count == 0) {
                INDENT();
            }

            OUTPUT_HEX64(*SourceKeys++);

            *Output++ = ',';

            if (++Count == 4) {
                Count = 0;
                *Output++ = '\n';
            } else {
                *Output++ = ' ';
            }
        }

    } else {

        Result = PH_E_UNREACHABLE_CODE;
        PH_ERROR(SaveCudaSourceFileChm01_UnknownKeyType, Result);
        PH_RAISE(Result);
    }

    if (*(Output - 1) == ' ') {
        *(Output - 1) = '\n';
    }

    OUTPUT_RAW("};\n\n");

    //
    // Write helpers and kernels.
    //

    OUTPUT_RAW("inline constexpr std::size_t table_data_bytes = "
               "sizeof(table_data_type) * number_of_table_elements;\n");
    OUTPUT_RAW("inline constexpr bool fits_in_default_smem = "
               "(table_data_bytes > 0u && table_data_bytes <= 48u * 1024u);\n\n");

    OUTPUT_RAW("__host__ __device__ __forceinline__ std::uint64_t "
               "extract_bits64(std::uint64_t value, "
               "std::uint64_t bitmap) noexcept {\n");
    OUTPUT_RAW("    std::uint64_t x = value & bitmap;\n");
    OUTPUT_RAW("    std::uint64_t mk = (~bitmap) << 1u;\n");
    OUTPUT_RAW("    for (unsigned stage = 0u; stage < 6u; ++stage) {\n");
    OUTPUT_RAW("        std::uint64_t mp = mk ^ (mk << 1u);\n");
    OUTPUT_RAW("        mp ^= (mp << 2u);\n");
    OUTPUT_RAW("        mp ^= (mp << 4u);\n");
    OUTPUT_RAW("        mp ^= (mp << 8u);\n");
    OUTPUT_RAW("        mp ^= (mp << 16u);\n");
    OUTPUT_RAW("        mp ^= (mp << 32u);\n");
    OUTPUT_RAW("        const std::uint64_t mv = mp & bitmap;\n");
    OUTPUT_RAW("        bitmap = (bitmap ^ mv) | (mv >> (1u << stage));\n");
    OUTPUT_RAW("        const std::uint64_t t = x & mv;\n");
    OUTPUT_RAW("        x = (x ^ t) | (t >> (1u << stage));\n");
    OUTPUT_RAW("        mk &= ~mp;\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    return x;\n");
    OUTPUT_RAW("}\n\n");

    EmitCudaDownsizeKeyRoutine(
        &Output,
        KeysWereDownsized(Keys) ? Keys->DownsizeBitmap : 0ULL
    );

    OUTPUT_RAW("__host__ __device__ __forceinline__ std::uint32_t "
               "rotr32(std::uint32_t value, std::uint32_t shift) noexcept {\n");
    OUTPUT_RAW("    shift &= 31u;\n");
    OUTPUT_RAW("    if (shift == 0u) {\n");
    OUTPUT_RAW("        return value;\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    return (value >> shift) | (value << (32u - shift));\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("struct slot_pair_type {\n");
    OUTPUT_RAW("    std::uint32_t first;\n");
    OUTPUT_RAW("    std::uint32_t second;\n");
    OUTPUT_RAW("};\n\n");

    OUTPUT_RAW("__host__ __device__ __forceinline__ std::uint32_t "
               "load_table_value(const table_data_type* table, "
               "std::uint32_t index) noexcept {\n");
    OUTPUT_RAW("#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)\n");
    OUTPUT_RAW("    return static_cast<std::uint32_t>(__ldg(table + index));\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("    return static_cast<std::uint32_t>(table[index]);\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__host__ __device__ __forceinline__ slot_pair_type "
               "slot_pair_from_key(original_key_type key) noexcept {\n");
    OUTPUT_RAW("    if constexpr (kSupported) {\n");
    OUTPUT_RAW("        const key_type downsized = "
               "downsize_key(static_cast<std::uint64_t>(key));\n");
    if (Table->State.UsingFastRange != FALSE) {
        OUTPUT_RAW("        const std::uint32_t d32 = static_cast<std::uint32_t>(downsized);\n");
        if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
            OUTPUT_RAW("        const std::uint32_t u1 = rotr32(d32 * seed1, seed3_byte1);\n");
            OUTPUT_RAW("        const std::uint32_t u2 = rotr32(d32 * seed2, seed3_byte2);\n");
        } else if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId) {
            OUTPUT_RAW("        const std::uint32_t u1 = d32 * seed1;\n");
            OUTPUT_RAW("        const std::uint32_t u2 = d32 * seed2;\n");
        } else if (Table->HashFunctionId == PerfectHashHashMulshrolate1RXFunctionId) {
            OUTPUT_RAW("        const std::uint32_t u1 = rotr32(d32 * seed1, seed3_byte2);\n");
            OUTPUT_RAW("        const std::uint32_t u2 = d32 * seed2;\n");
        } else if (Table->HashFunctionId == PerfectHashHashMulshrolate2RXFunctionId) {
            OUTPUT_RAW("        const std::uint32_t u1 = rotr32(d32 * seed1, seed3_byte2);\n");
            OUTPUT_RAW("        const std::uint32_t u2 = rotr32(d32 * seed2, seed3_byte3);\n");
        } else if (Table->HashFunctionId == PerfectHashHashMulshrolate3RXFunctionId) {
            OUTPUT_RAW("        const std::uint32_t u1 = rotr32(d32 * seed1, seed3_byte2) * seed4;\n");
            OUTPUT_RAW("        const std::uint32_t u2 = rotr32(d32 * seed2, seed3_byte3);\n");
        } else {
            OUTPUT_RAW("        const std::uint32_t u1 = rotr32(d32 * seed1, seed3_byte2) * seed4;\n");
            OUTPUT_RAW("        const std::uint32_t u2 = rotr32(d32 * seed2, seed3_byte3) * seed5;\n");
        }
        OUTPUT_RAW("        const std::uint32_t v1 = static_cast<std::uint32_t>("
                   "(static_cast<std::uint64_t>(u1) * static_cast<std::uint64_t>(hash_mask)) >> 32u);\n");
        OUTPUT_RAW("        const std::uint32_t v2 = hash_mask + static_cast<std::uint32_t>("
                   "(static_cast<std::uint64_t>(u2) * static_cast<std::uint64_t>(hash_mask)) >> 32u);\n");
        OUTPUT_RAW("        return slot_pair_type{v1, v2};\n");
    } else if (Table->State.UsingBipartite != FALSE) {
        OUTPUT_RAW("        constexpr std::uint32_t half_elements = hash_mask + 1u;\n");
        if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
            OUTPUT_RAW("        const std::uint32_t v1 = static_cast<std::uint32_t>("
                       "((downsized * static_cast<key_type>(seed1)) >> seed3_byte1) & hash_mask);\n");
            OUTPUT_RAW("        const std::uint32_t v2 = half_elements + static_cast<std::uint32_t>("
                       "((downsized * static_cast<key_type>(seed2)) >> seed3_byte2) & hash_mask);\n");
        } else if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId) {
            OUTPUT_RAW("        const std::uint32_t v1 = static_cast<std::uint32_t>("
                       "(downsized * static_cast<key_type>(seed1)) >> seed3_byte1);\n");
            OUTPUT_RAW("        const std::uint32_t v2 = half_elements + static_cast<std::uint32_t>("
                       "(downsized * static_cast<key_type>(seed2)) >> seed3_byte1);\n");
        } else if (Table->HashFunctionId == PerfectHashHashMulshrolate1RXFunctionId) {
            OUTPUT_RAW("        const std::uint32_t d32 = static_cast<std::uint32_t>(downsized);\n");
            OUTPUT_RAW("        const std::uint32_t v1 = rotr32(d32 * seed1, seed3_byte2) >> seed3_byte1;\n");
            OUTPUT_RAW("        const std::uint32_t v2 = half_elements + ((d32 * seed2) >> seed3_byte1);\n");
        } else if (Table->HashFunctionId == PerfectHashHashMulshrolate2RXFunctionId) {
            OUTPUT_RAW("        const std::uint32_t d32 = static_cast<std::uint32_t>(downsized);\n");
            OUTPUT_RAW("        const std::uint32_t v1 = rotr32(d32 * seed1, seed3_byte2) >> seed3_byte1;\n");
            OUTPUT_RAW("        const std::uint32_t v2 = half_elements + (rotr32(d32 * seed2, seed3_byte3) >> seed3_byte1);\n");
        } else if (Table->HashFunctionId == PerfectHashHashMulshrolate3RXFunctionId) {
            OUTPUT_RAW("        const std::uint32_t d32 = static_cast<std::uint32_t>(downsized);\n");
            OUTPUT_RAW("        const std::uint32_t v1 = (rotr32(d32 * seed1, seed3_byte2) * seed4) >> seed3_byte1;\n");
            OUTPUT_RAW("        const std::uint32_t v2 = half_elements + (rotr32(d32 * seed2, seed3_byte3) >> seed3_byte1);\n");
        } else {
            OUTPUT_RAW("        const std::uint32_t d32 = static_cast<std::uint32_t>(downsized);\n");
            OUTPUT_RAW("        const std::uint32_t v1 = (rotr32(d32 * seed1, seed3_byte2) * seed4) >> seed3_byte1;\n");
            OUTPUT_RAW("        const std::uint32_t v2 = half_elements + ((rotr32(d32 * seed2, seed3_byte3) * seed5) >> seed3_byte1);\n");
        }
        OUTPUT_RAW("        return slot_pair_type{v1, v2};\n");
    } else if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
        OUTPUT_RAW("        key_type vertex1 = static_cast<key_type>(\n");
        OUTPUT_RAW("            downsized * static_cast<key_type>(seed1));\n");
        OUTPUT_RAW("        vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("        key_type vertex2 = static_cast<key_type>(\n");
        OUTPUT_RAW("            downsized * static_cast<key_type>(seed2));\n");
        OUTPUT_RAW("        vertex2 >>= seed3_byte2;\n");
        OUTPUT_RAW("        return slot_pair_type{"
                   "static_cast<std::uint32_t>(vertex1 & hash_mask), "
                   "static_cast<std::uint32_t>(vertex2 & hash_mask)};\n");
    } else if (Table->HashFunctionId ==
               PerfectHashHashMultiplyShiftLRFunctionId) {
        OUTPUT_RAW("        key_type vertex1 = static_cast<key_type>(\n");
        OUTPUT_RAW("            downsized * static_cast<key_type>(seed1));\n");
        OUTPUT_RAW("        vertex1 = static_cast<key_type>(\n");
        OUTPUT_RAW("            vertex1 << seed3_byte1);\n");
        OUTPUT_RAW("        key_type vertex2 = static_cast<key_type>(\n");
        OUTPUT_RAW("            downsized * static_cast<key_type>(seed2));\n");
        OUTPUT_RAW("        vertex2 >>= seed3_byte2;\n");
        OUTPUT_RAW("        return slot_pair_type{"
                   "static_cast<std::uint32_t>(vertex1 & hash_mask), "
                   "static_cast<std::uint32_t>(vertex2 & hash_mask)};\n");
    } else if (Table->HashFunctionId ==
               PerfectHashHashMultiplyShiftRMultiplyFunctionId) {
        OUTPUT_RAW("        key_type vertex1 = static_cast<key_type>(\n");
        OUTPUT_RAW("            downsized * static_cast<key_type>(seed1));\n");
        OUTPUT_RAW("        vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("        vertex1 = static_cast<key_type>(\n");
        OUTPUT_RAW("            vertex1 * static_cast<key_type>(seed2));\n");
        OUTPUT_RAW("        key_type vertex2 = static_cast<key_type>(\n");
        OUTPUT_RAW("            downsized * static_cast<key_type>(seed4));\n");
        OUTPUT_RAW("        vertex2 >>= seed3_byte2;\n");
        OUTPUT_RAW("        vertex2 = static_cast<key_type>(\n");
        OUTPUT_RAW("            vertex2 * static_cast<key_type>(seed5));\n");
        OUTPUT_RAW("        return slot_pair_type{"
                   "static_cast<std::uint32_t>(vertex1 & hash_mask), "
                   "static_cast<std::uint32_t>(vertex2 & hash_mask)};\n");
    } else if (Table->HashFunctionId ==
               PerfectHashHashMultiplyShiftR2FunctionId) {
        OUTPUT_RAW("        key_type vertex1 = static_cast<key_type>(\n");
        OUTPUT_RAW("            downsized * static_cast<key_type>(seed1));\n");
        OUTPUT_RAW("        vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("        vertex1 = static_cast<key_type>(\n");
        OUTPUT_RAW("            vertex1 * static_cast<key_type>(seed2));\n");
        OUTPUT_RAW("        vertex1 >>= seed3_byte2;\n");
        OUTPUT_RAW("        key_type vertex2 = static_cast<key_type>(\n");
        OUTPUT_RAW("            downsized * static_cast<key_type>(seed4));\n");
        OUTPUT_RAW("        vertex2 >>= seed3_byte3;\n");
        OUTPUT_RAW("        vertex2 = static_cast<key_type>(\n");
        OUTPUT_RAW("            vertex2 * static_cast<key_type>(seed5));\n");
        OUTPUT_RAW("        vertex2 >>= seed3_byte4;\n");
        OUTPUT_RAW("        return slot_pair_type{"
                   "static_cast<std::uint32_t>(vertex1 & hash_mask), "
                   "static_cast<std::uint32_t>(vertex2 & hash_mask)};\n");
    } else if (Table->HashFunctionId ==
               PerfectHashHashMultiplyShiftRXFunctionId) {
        OUTPUT_RAW("        key_type vertex1 = static_cast<key_type>(\n");
        OUTPUT_RAW("            downsized * static_cast<key_type>(seed1));\n");
        OUTPUT_RAW("        vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("        key_type vertex2 = static_cast<key_type>(\n");
        OUTPUT_RAW("            downsized * static_cast<key_type>(seed2));\n");
        OUTPUT_RAW("        vertex2 >>= seed3_byte1;\n");
        OUTPUT_RAW("        return slot_pair_type{"
                   "static_cast<std::uint32_t>(vertex1), "
                   "static_cast<std::uint32_t>(vertex2)};\n");
    } else if (Table->HashFunctionId ==
               PerfectHashHashMulshrolate1RXFunctionId) {
        OUTPUT_RAW("        const std::uint32_t downsized32 = "
                   "static_cast<std::uint32_t>(downsized);\n");
        OUTPUT_RAW("        std::uint32_t vertex1 = downsized32 * seed1;\n");
        OUTPUT_RAW("        vertex1 = rotr32(vertex1, seed3_byte2);\n");
        OUTPUT_RAW("        vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("        std::uint32_t vertex2 = downsized32 * seed2;\n");
        OUTPUT_RAW("        vertex2 >>= seed3_byte1;\n");
        OUTPUT_RAW("        return slot_pair_type{vertex1, vertex2};\n");
    } else if (Table->HashFunctionId ==
               PerfectHashHashMulshrolate2RXFunctionId) {
        OUTPUT_RAW("        const std::uint32_t downsized32 = "
                   "static_cast<std::uint32_t>(downsized);\n");
        OUTPUT_RAW("        std::uint32_t vertex1 = downsized32 * seed1;\n");
        OUTPUT_RAW("        vertex1 = rotr32(vertex1, seed3_byte2);\n");
        OUTPUT_RAW("        vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("        std::uint32_t vertex2 = downsized32 * seed2;\n");
        OUTPUT_RAW("        vertex2 = rotr32(vertex2, seed3_byte3);\n");
        OUTPUT_RAW("        vertex2 >>= seed3_byte1;\n");
        OUTPUT_RAW("        return slot_pair_type{vertex1, vertex2};\n");
    } else if (Table->HashFunctionId ==
               PerfectHashHashMulshrolate3RXFunctionId) {
        OUTPUT_RAW("        const std::uint32_t downsized32 = "
                   "static_cast<std::uint32_t>(downsized);\n");
        OUTPUT_RAW("        std::uint32_t vertex1 = downsized32 * seed1;\n");
        OUTPUT_RAW("        vertex1 = rotr32(vertex1, seed3_byte2);\n");
        OUTPUT_RAW("        vertex1 = vertex1 * seed4;\n");
        OUTPUT_RAW("        vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("        std::uint32_t vertex2 = downsized32 * seed2;\n");
        OUTPUT_RAW("        vertex2 = rotr32(vertex2, seed3_byte3);\n");
        OUTPUT_RAW("        vertex2 >>= seed3_byte1;\n");
        OUTPUT_RAW("        return slot_pair_type{vertex1, vertex2};\n");
    } else if (Table->HashFunctionId ==
               PerfectHashHashMulshrolate4RXFunctionId) {
        OUTPUT_RAW("        const std::uint32_t downsized32 = "
                   "static_cast<std::uint32_t>(downsized);\n");
        OUTPUT_RAW("        std::uint32_t vertex1 = downsized32 * seed1;\n");
        OUTPUT_RAW("        vertex1 = rotr32(vertex1, seed3_byte2);\n");
        OUTPUT_RAW("        vertex1 = vertex1 * seed4;\n");
        OUTPUT_RAW("        vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("        std::uint32_t vertex2 = downsized32 * seed2;\n");
        OUTPUT_RAW("        vertex2 = rotr32(vertex2, seed3_byte3);\n");
        OUTPUT_RAW("        vertex2 = vertex2 * seed5;\n");
        OUTPUT_RAW("        vertex2 >>= seed3_byte1;\n");
        OUTPUT_RAW("        return slot_pair_type{vertex1, vertex2};\n");
    } else {
        OUTPUT_RAW("        (void)downsized;\n");
        OUTPUT_RAW("        return slot_pair_type{0u, 0u};\n");
    }
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    (void)key;\n");
    OUTPUT_RAW("    return slot_pair_type{0u, 0u};\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__host__ __device__ __forceinline__ std::uint32_t "
               "index_from_key(original_key_type key, "
               "const table_data_type* table) noexcept {\n");
    OUTPUT_RAW("    if constexpr (kSupported) {\n");
    OUTPUT_RAW("        const slot_pair_type slots = slot_pair_from_key(key);\n");
    OUTPUT_RAW("        const std::uint32_t value_low = "
               "load_table_value(table, slots.first);\n");
    OUTPUT_RAW("        const std::uint32_t value_high = "
               "load_table_value(table, slots.second);\n");
    OUTPUT_RAW("        return static_cast<std::uint32_t>("
               "(value_low + value_high) & index_mask);\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    (void)key;\n");
    OUTPUT_RAW("    (void)table;\n");
    OUTPUT_RAW("    return 0u;\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__device__ __forceinline__ void "
               "load_table_to_smem(table_data_type* smem_table, "
               "const table_data_type* global_table) noexcept {\n");
    OUTPUT_RAW("    for (std::size_t idx = threadIdx.x; "
               "idx < number_of_table_elements; idx += blockDim.x) {\n");
    OUTPUT_RAW("        smem_table[idx] = static_cast<table_data_type>("
               "load_table_value(global_table, static_cast<std::uint32_t>(idx)));\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    __syncthreads();\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__device__ __forceinline__ std::uint32_t "
               "index_from_key_smem(original_key_type key, "
               "const table_data_type* smem_table) noexcept {\n");
    OUTPUT_RAW("    if constexpr (kSupported) {\n");
    OUTPUT_RAW("        const slot_pair_type slots = slot_pair_from_key(key);\n");
    OUTPUT_RAW("        const std::uint32_t value_low = "
               "static_cast<std::uint32_t>(smem_table[slots.first]);\n");
    OUTPUT_RAW("        const std::uint32_t value_high = "
               "static_cast<std::uint32_t>(smem_table[slots.second]);\n");
    OUTPUT_RAW("        return static_cast<std::uint32_t>("
               "(value_low + value_high) & index_mask);\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    (void)key;\n");
    OUTPUT_RAW("    (void)smem_table;\n");
    OUTPUT_RAW("    return 0u;\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__host__ __device__ __forceinline__ "
               "original_key_type lookup_key(original_key_type key, "
               "const table_data_type* table, "
               "const original_key_type* key_table) noexcept {\n");
    OUTPUT_RAW("    const std::uint32_t idx = index_from_key(key, table);\n");
    OUTPUT_RAW("    return key_table[idx];\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__global__ void index_kernel("
               "const original_key_type* key_table, "
               "std::uint32_t* out, std::size_t count, "
               "const table_data_type* table) {\n");
    OUTPUT_RAW("    constexpr std::size_t kItemsPerThread = 4u;\n");
    OUTPUT_RAW("    const std::size_t tile_items = "
               "static_cast<std::size_t>(blockDim.x) * kItemsPerThread;\n");
    OUTPUT_RAW("    const std::size_t grid_stride = "
               "static_cast<std::size_t>(gridDim.x) * tile_items;\n");
    OUTPUT_RAW("    std::size_t tile_base = "
               "static_cast<std::size_t>(blockIdx.x) * tile_items;\n");
    OUTPUT_RAW("    while (tile_base < count) {\n");
    OUTPUT_RAW("        if constexpr (!kSupported) {\n");
    OUTPUT_RAW("            for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("                const std::size_t idx = tile_base + item * blockDim.x + threadIdx.x;\n");
    OUTPUT_RAW("                if (idx < count) { out[idx] = 0u; }\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("        } else if (count - tile_base >= tile_items) {\n");
    OUTPUT_RAW("            original_key_type local_keys[kItemsPerThread];\n");
    OUTPUT_RAW("            slot_pair_type local_slots[kItemsPerThread];\n");
    OUTPUT_RAW("            std::uint32_t low_vals[kItemsPerThread];\n");
    OUTPUT_RAW("            std::uint32_t high_vals[kItemsPerThread];\n");
    OUTPUT_RAW("            #pragma unroll\n");
    OUTPUT_RAW("            for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("                local_keys[item] = key_table[tile_base + item * blockDim.x + threadIdx.x];\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("            #pragma unroll\n");
    OUTPUT_RAW("            for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("                local_slots[item] = slot_pair_from_key(local_keys[item]);\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("            #pragma unroll\n");
    OUTPUT_RAW("            for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("                low_vals[item] = load_table_value(table, local_slots[item].first);\n");
    OUTPUT_RAW("                high_vals[item] = load_table_value(table, local_slots[item].second);\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("            #pragma unroll\n");
    OUTPUT_RAW("            for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("                out[tile_base + item * blockDim.x + threadIdx.x] =\n");
    OUTPUT_RAW("                    static_cast<std::uint32_t>((low_vals[item] + high_vals[item]) & index_mask);\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("        } else {\n");
    OUTPUT_RAW("            #pragma unroll\n");
    OUTPUT_RAW("            for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("                const std::size_t idx = tile_base + item * blockDim.x + threadIdx.x;\n");
    OUTPUT_RAW("                if (idx < count) {\n");
    OUTPUT_RAW("                    out[idx] = index_from_key(key_table[idx], table);\n");
    OUTPUT_RAW("                }\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("        if (count - tile_base <= grid_stride) { break; }\n");
    OUTPUT_RAW("        tile_base += grid_stride;\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__global__ void index_smem_kernel("
               "const original_key_type* key_table, "
               "std::uint32_t* out, std::size_t count, "
               "const table_data_type* table) {\n");
    OUTPUT_RAW("    constexpr std::size_t kItemsPerThread = 8u;\n");
    OUTPUT_RAW("    const std::size_t tile_items = "
               "static_cast<std::size_t>(blockDim.x) * kItemsPerThread;\n");
    OUTPUT_RAW("    const std::size_t grid_stride = "
               "static_cast<std::size_t>(gridDim.x) * tile_items;\n");
    OUTPUT_RAW("    std::size_t tile_base = "
               "static_cast<std::size_t>(blockIdx.x) * tile_items;\n");
    OUTPUT_RAW("    if (tile_base >= count) {\n");
    OUTPUT_RAW("        return;\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    extern __shared__ std::uint64_t ph_dynamic_smem_u64[];\n");
    OUTPUT_RAW("    table_data_type* smem_table = "
               "reinterpret_cast<table_data_type*>(ph_dynamic_smem_u64);\n");
    OUTPUT_RAW("    if constexpr (kSupported) {\n");
    OUTPUT_RAW("        load_table_to_smem(smem_table, table);\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    while (tile_base < count) {\n");
    OUTPUT_RAW("        if constexpr (!kSupported) {\n");
    OUTPUT_RAW("            for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("                const std::size_t idx = tile_base + item * blockDim.x + threadIdx.x;\n");
    OUTPUT_RAW("                if (idx < count) { out[idx] = 0u; }\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("        } else if (count - tile_base >= tile_items) {\n");
    OUTPUT_RAW("            original_key_type local_keys[kItemsPerThread];\n");
    OUTPUT_RAW("            #pragma unroll\n");
    OUTPUT_RAW("            for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("                local_keys[item] = key_table[tile_base + item * blockDim.x + threadIdx.x];\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("            #pragma unroll\n");
    OUTPUT_RAW("            for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("                out[tile_base + item * blockDim.x + threadIdx.x] =\n");
    OUTPUT_RAW("                    index_from_key_smem(local_keys[item], smem_table);\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("        } else {\n");
    OUTPUT_RAW("            #pragma unroll\n");
    OUTPUT_RAW("            for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("                const std::size_t idx = tile_base + item * blockDim.x + threadIdx.x;\n");
    OUTPUT_RAW("                if (idx < count) {\n");
    OUTPUT_RAW("                    out[idx] = index_from_key_smem(key_table[idx], smem_table);\n");
    OUTPUT_RAW("                }\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("        if (count - tile_base <= grid_stride) { break; }\n");
    OUTPUT_RAW("        tile_base += grid_stride;\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__global__ void lookup_kernel("
               "const original_key_type* query_keys, "
               "original_key_type* out, std::size_t count, "
               "const table_data_type* table, "
               "const original_key_type* key_table) {\n");
    OUTPUT_RAW("    constexpr std::size_t kItemsPerThread = 4u;\n");
    OUTPUT_RAW("    const std::size_t tile_items = "
               "static_cast<std::size_t>(blockDim.x) * kItemsPerThread;\n");
    OUTPUT_RAW("    const std::size_t grid_stride = "
               "static_cast<std::size_t>(gridDim.x) * tile_items;\n");
    OUTPUT_RAW("    std::size_t tile_base = "
               "static_cast<std::size_t>(blockIdx.x) * tile_items;\n");
    OUTPUT_RAW("    while (tile_base < count) {\n");
    OUTPUT_RAW("        #pragma unroll\n");
    OUTPUT_RAW("        for (std::size_t item = 0u; item < kItemsPerThread; ++item) {\n");
    OUTPUT_RAW("            const std::size_t idx = tile_base + item * blockDim.x + threadIdx.x;\n");
    OUTPUT_RAW("            if (idx < count) {\n");
    OUTPUT_RAW("                out[idx] = lookup_key(query_keys[idx], table, key_table);\n");
    OUTPUT_RAW("            }\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("        if (count - tile_base <= grid_stride) { break; }\n");
    OUTPUT_RAW("        tile_base += grid_stride;\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("} // namespace perfecthash::generated::");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("\n\n");

    //
    // Host-side test entry point.
    //

    OUTPUT_RAW("#ifndef PERFECTHASH_GENERATED_CUDA_LIBRARY_ONLY\n\n");

    OUTPUT_RAW("namespace {\n\n");
    OUTPUT_RAW("inline void check_cuda(cudaError_t err, const char* what) {\n");
    OUTPUT_RAW("    if (err != cudaSuccess) {\n");
    OUTPUT_RAW("        std::fprintf(stderr, \"%s: %s\\n\", "
               "what, cudaGetErrorString(err));\n");
    OUTPUT_RAW("        std::exit(1);\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("}\n\n");
    OUTPUT_RAW("} // anonymous namespace\n\n");

    OUTPUT_RAW("int main() {\n");
    OUTPUT_RAW("    using namespace perfecthash::generated::");
    OUTPUT_STRING(Name);
    OUTPUT_RAW(";\n");
    OUTPUT_RAW("    if constexpr (!kSupported) {\n");
    OUTPUT_RAW("        std::printf(\"unsupported\\n\");\n");
    OUTPUT_RAW("        return 0;\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    if (number_of_keys == 0) {\n");
    OUTPUT_RAW("        std::printf(\"ok\\n\");\n");
    OUTPUT_RAW("        return 0;\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    original_key_type* d_keys = nullptr;\n");
    OUTPUT_RAW("    table_data_type* d_table = nullptr;\n");
    OUTPUT_RAW("    std::uint32_t* d_indices = nullptr;\n");
    OUTPUT_RAW("    original_key_type* d_lookup = nullptr;\n");
    OUTPUT_RAW("    const std::size_t keys_bytes = sizeof(keys);\n");
    OUTPUT_RAW("    const std::size_t table_bytes = sizeof(table_data);\n");
    OUTPUT_RAW("    const std::size_t index_bytes = "
               "sizeof(std::uint32_t) * number_of_keys;\n");
    OUTPUT_RAW("    const std::size_t lookup_bytes = "
               "sizeof(original_key_type) * number_of_keys;\n");
    OUTPUT_RAW("    check_cuda(cudaMalloc(&d_keys, keys_bytes), "
               "\"cudaMalloc keys\");\n");
    OUTPUT_RAW("    check_cuda(cudaMalloc(&d_table, table_bytes), "
               "\"cudaMalloc table\");\n");
    OUTPUT_RAW("    check_cuda(cudaMalloc(&d_indices, index_bytes), "
               "\"cudaMalloc indices\");\n");
    OUTPUT_RAW("    check_cuda(cudaMalloc(&d_lookup, lookup_bytes), "
               "\"cudaMalloc lookup\");\n");
    OUTPUT_RAW("    check_cuda(cudaMemcpy(d_keys, keys, keys_bytes, "
               "cudaMemcpyHostToDevice), \"cudaMemcpy keys\");\n");
    OUTPUT_RAW("    check_cuda(cudaMemcpy(d_table, table_data, table_bytes, "
               "cudaMemcpyHostToDevice), \"cudaMemcpy table\");\n");
    OUTPUT_RAW("    const std::size_t threads = 256u;\n");
    OUTPUT_RAW("    const std::size_t tile_items = threads * 4u;\n");
    OUTPUT_RAW("    const std::size_t blocks = "
               "(number_of_keys + tile_items - 1u) / tile_items;\n");
    OUTPUT_RAW("    int device = 0;\n");
    OUTPUT_RAW("    int max_smem_default = 0;\n");
    OUTPUT_RAW("    int max_smem_optin = 0;\n");
    OUTPUT_RAW("    check_cuda(cudaGetDevice(&device), \"cudaGetDevice\");\n");
    OUTPUT_RAW("    check_cuda(cudaDeviceGetAttribute(&max_smem_default, "
               "cudaDevAttrMaxSharedMemoryPerBlock, device), "
               "\"cudaDevAttrMaxSharedMemoryPerBlock\");\n");
    OUTPUT_RAW("    check_cuda(cudaDeviceGetAttribute(&max_smem_optin, "
               "cudaDevAttrMaxSharedMemoryPerBlockOptin, device), "
               "\"cudaDevAttrMaxSharedMemoryPerBlockOptin\");\n");
    OUTPUT_RAW("    const std::size_t smem_limit = static_cast<std::size_t>("
               "(max_smem_optin > max_smem_default) ? max_smem_optin : max_smem_default);\n");
    OUTPUT_RAW("    const std::size_t smem_alloc_bytes = "
               "(table_bytes + 7u) & ~static_cast<std::size_t>(7u);\n");
    OUTPUT_RAW("    const bool run_smem_test = "
               "(table_bytes > 0u && smem_alloc_bytes <= smem_limit);\n");
    OUTPUT_RAW("    std::vector<std::uint32_t> smem_indices;\n");
    OUTPUT_RAW("    if (run_smem_test) {\n");
    OUTPUT_RAW("        if (smem_alloc_bytes > static_cast<std::size_t>(max_smem_default)) {\n");
    OUTPUT_RAW("            check_cuda(cudaFuncSetAttribute("
               "index_smem_kernel, "
               "cudaFuncAttributeMaxDynamicSharedMemorySize, "
               "static_cast<int>(smem_alloc_bytes)), "
               "\"cudaFuncSetAttribute index_smem_kernel\");\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("        const std::size_t smem_tile = threads * 8u;\n");
    OUTPUT_RAW("        const std::size_t smem_blocks = "
               "(number_of_keys + smem_tile - 1u) / smem_tile;\n");
    OUTPUT_RAW("        index_smem_kernel<<<smem_blocks, threads, smem_alloc_bytes>>>("
               "d_keys, d_indices, number_of_keys, d_table);\n");
    OUTPUT_RAW("        check_cuda(cudaGetLastError(), \"index_smem_kernel\");\n");
    OUTPUT_RAW("        check_cuda(cudaDeviceSynchronize(), "
               "\"index_smem_kernel sync\");\n");
    OUTPUT_RAW("        smem_indices.resize(number_of_keys);\n");
    OUTPUT_RAW("        check_cuda(cudaMemcpy(smem_indices.data(), d_indices, "
               "index_bytes, cudaMemcpyDeviceToHost), "
               "\"cudaMemcpy smem_indices\");\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    index_kernel<<<blocks, threads>>>(d_keys, d_indices, "
               "number_of_keys, d_table);\n");
    OUTPUT_RAW("    check_cuda(cudaGetLastError(), \"index_kernel\");\n");
    OUTPUT_RAW("    check_cuda(cudaDeviceSynchronize(), "
               "\"index_kernel sync\");\n");
    OUTPUT_RAW("    lookup_kernel<<<blocks, threads>>>(d_keys, d_lookup, "
               "number_of_keys, d_table, d_keys);\n");
    OUTPUT_RAW("    check_cuda(cudaGetLastError(), \"lookup_kernel\");\n");
    OUTPUT_RAW("    check_cuda(cudaDeviceSynchronize(), "
               "\"lookup_kernel sync\");\n");
    OUTPUT_RAW("    std::vector<std::uint32_t> indices(number_of_keys);\n");
    OUTPUT_RAW("    std::vector<original_key_type> looked_up(number_of_keys);\n");
    OUTPUT_RAW("    check_cuda(cudaMemcpy(indices.data(), d_indices, "
               "index_bytes, cudaMemcpyDeviceToHost), "
               "\"cudaMemcpy indices\");\n");
    OUTPUT_RAW("    check_cuda(cudaMemcpy(looked_up.data(), d_lookup, "
               "lookup_bytes, cudaMemcpyDeviceToHost), "
               "\"cudaMemcpy lookup\");\n");
    OUTPUT_RAW("    check_cuda(cudaFree(d_lookup), \"cudaFree lookup\");\n");
    OUTPUT_RAW("    check_cuda(cudaFree(d_indices), \"cudaFree indices\");\n");
    OUTPUT_RAW("    check_cuda(cudaFree(d_table), \"cudaFree table\");\n");
    OUTPUT_RAW("    check_cuda(cudaFree(d_keys), \"cudaFree keys\");\n");
    if (Table->State.UsingFastRange != FALSE) {
        OUTPUT_RAW("    std::vector<std::uint8_t> seen(number_of_keys, 0);\n");
    } else {
        OUTPUT_RAW("    std::vector<std::uint8_t> seen("
                   "static_cast<std::size_t>(index_mask) + 1u, 0);\n");
    }
    OUTPUT_RAW("    for (std::size_t i = 0; i < number_of_keys; ++i) {\n");
    OUTPUT_RAW("        const std::uint32_t idx = indices[i];\n");
    OUTPUT_RAW("        if (static_cast<std::size_t>(idx) >= seen.size()) {\n");
    OUTPUT_RAW("            std::fprintf(stderr, "
               "\"index out of range: %u\\n\", idx);\n");
    OUTPUT_RAW("            return 1;\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("        if (seen[idx]) {\n");
    OUTPUT_RAW("            std::fprintf(stderr, "
               "\"collision at %u\\n\", idx);\n");
    OUTPUT_RAW("            return 1;\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("        seen[idx] = 1;\n");
    OUTPUT_RAW("        const std::uint32_t host_idx = "
               "index_from_key(keys[i], table_data);\n");
    OUTPUT_RAW("        if (host_idx != idx) {\n");
    OUTPUT_RAW("            std::fprintf(stderr, "
               "\"mismatch: host %u vs gpu %u\\n\", host_idx, idx);\n");
    OUTPUT_RAW("            return 1;\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("        if (run_smem_test && smem_indices[i] != idx) {\n");
    OUTPUT_RAW("            std::fprintf(stderr, "
               "\"smem mismatch: %u vs %u\\n\", smem_indices[i], idx);\n");
    OUTPUT_RAW("            return 1;\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("        if (looked_up[i] != keys[i]) {\n");
    OUTPUT_RAW("            std::fprintf(stderr, "
               "\"lookup mismatch at %zu\\n\", i);\n");
    OUTPUT_RAW("            return 1;\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    std::printf(\"ok\\n\");\n");
    OUTPUT_RAW("    return 0;\n");
    OUTPUT_RAW("}\n");
    OUTPUT_RAW("\n#endif  // PERFECTHASH_GENERATED_CUDA_LIBRARY_ONLY\n");

    //
    // Update the number of bytes written.
    //

    File->NumberOfBytesWritten.QuadPart = RtlPointerToOffset(Base, Output);

    return Result;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
