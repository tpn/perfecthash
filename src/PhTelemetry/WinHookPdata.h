/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookPdata.h

Abstract:

    Portable XorShiftMultiplyRX indexes for unwind and hook addresses.
    Builders return nonzero on success. No allocation or synchronization
    during lookup.

--*/

#pragma once

#include <stddef.h>
#include <stdint.h>
#if defined(_MSC_VER)
#include <sal.h>
#elif !defined(_In_)
#define _In_
#define _In_opt_
#define _Inout_
#define _Inout_opt_
#define _Out_
#define _In_reads_(Count)
#define _In_reads_bytes_(Size)
#endif

//
// Each multiplier encodes its own XOR distance in bits 36..40 plus
// one. Seed selects the bucket, Pilots[Bucket] selects the slot.
// Keys[Slots[Slot]] must match the entire input, even for ASLR deltas.
//

typedef struct _PH_PILOT_TABLE {
    uint64_t Seed;
    uint64_t *Pilots;
    uint64_t *Keys;
    uint32_t *Slots;
    uint32_t BucketShift;
    uint32_t SlotShift;
} PH_PILOT_TABLE, *PPH_PILOT_TABLE;
typedef const PH_PILOT_TABLE *PCPH_PILOT_TABLE;

int
PhBuildPilot(
    _Out_ PPH_PILOT_TABLE Table,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ uint32_t Count
    );

uint32_t
PhLookupPilot(
    _In_ PCPH_PILOT_TABLE Table,
    _In_ uint64_t Key
    );

void
PhFreePilot(
    _Inout_ PPH_PILOT_TABLE Table
    );

//
// A mapped PE can contain guarded or inaccessible pages. Supply a
// cached range check for live images. Fully readable buffers omit it.
//

typedef
int
(*PPH_PDATA_READABLE)(
    _Inout_ void *Context,
    _In_ const void *Address,
    _In_ size_t Size
    );

typedef struct _PH_PDATA_READER {
    PPH_PDATA_READABLE Readable;
    void *Context;

    //
    // Only x64 stores the end in the table.
    //

    int X64TableReadable;
} PH_PDATA_READER, *PPH_PDATA_READER;
typedef const PH_PDATA_READER *PCPH_PDATA_READER;

typedef struct _PH_PDATA_INDEX {
    PH_PILOT_TABLE Starts;
    const uint8_t *Image;
    const uint8_t *Records;
    uint32_t *Ends;
    uint32_t *Directory;
    uint32_t Size;
    uint32_t Count;
    int Arm64;
} PH_PDATA_INDEX, *PPH_PDATA_INDEX;
typedef const PH_PDATA_INDEX *PCPH_PDATA_INDEX;

int
PhBuildPdata(
    _Out_ PPH_PDATA_INDEX Index,
    _In_reads_bytes_(Size) const uint8_t *Image,
    _In_ size_t Size,
    _Inout_opt_ PPH_PDATA_READER Reader
    );

const void *
PhLookupPdata(
    _In_ PCPH_PDATA_INDEX Index,
    _In_ uint32_t Rva
    );

uint32_t
PhPdataPad(
    _In_ PCPH_PDATA_INDEX Index,
    _In_ uint32_t Rva,
    _In_ size_t Available
    );

void
PhFreePdata(
    _Inout_ PPH_PDATA_INDEX Index
    );

//
// Reserve space for all candidates before suspending threads. Add each
// successfully installed range once, then publish the immutable index.
//

typedef struct _PH_CODE_RANGE {
    uint64_t Address;
    uint64_t Size;
} PH_CODE_RANGE, *PPH_CODE_RANGE;
typedef const PH_CODE_RANGE *PCPH_CODE_RANGE;

typedef struct _PH_CODE_LINK PH_CODE_LINK, *PPH_CODE_LINK;
typedef const PH_CODE_LINK *PCPH_CODE_LINK;

typedef struct _PH_CODE_INDEX {
    PH_PILOT_TABLE Lines;
    PPH_CODE_LINK Links;
    uint32_t *Heads;
    uint32_t Shift;
    uint32_t Used;
} PH_CODE_INDEX, *PPH_CODE_INDEX;
typedef const PH_CODE_INDEX *PCPH_CODE_INDEX;

int
PhBuildCodeIndex(
    _Out_ PPH_CODE_INDEX Index,
    _In_reads_(Count) PCPH_CODE_RANGE Ranges,
    _In_ uint32_t Count,
    _In_ uint32_t Shift
    );

void
PhAddCodeRange(
    _Inout_ PPH_CODE_INDEX Index,
    _In_ PCPH_CODE_RANGE Range,
    _In_ uint32_t Owner
    );

uint32_t
PhLookupCode(
    _In_ PCPH_CODE_INDEX Index,
    _In_ uint64_t Rip
    );

void
PhFreeCodeIndex(
    _Inout_ PPH_CODE_INDEX Index
    );
