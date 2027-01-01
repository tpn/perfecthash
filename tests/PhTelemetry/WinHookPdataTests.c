/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookPdataTests.c

Abstract:

    Compare the XorShiftMultiplyRX indexes with known extents in synthetic
    PE32+ images and with a set of virtual addresses. No code is executed
    from the images or the indexed ranges.

--*/

#include "WinHookPdata.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(Expression)                           \
    do {                                            \
        if (!(Expression)) {                        \
            fprintf(stderr, "Line %d failed: %s\n", \
                    __LINE__, #Expression);         \
            return 1;                               \
        }                                           \
    } while (0)

#define KEY_COUNT 50021u
#define OPTIONAL_HEADER 0x98u
#define EXCEPTION (OPTIONAL_HEADER + 112 + 3 * 8)
#define LOAD_CONFIG (OPTIONAL_HEADER + 112 + 10 * 8)
#define CONFIG 0x400u
#define METADATA 0x500u
#define PDATA 0x100000u
#define XDATA 0x1f0000u
#define IMAGE_BYTES 0x200000u
#define PREFERRED UINT64_C(0x140000000)

static uint8_t Image[IMAGE_BYTES];

static
int
TestPilot(
    void
    )
{
    PH_PILOT_TABLE Table = { 0 };
    uint64_t *Keys;
    uint32_t Index;

    CHECK(PhBuildPilot(&Table, NULL, 0));
    CHECK(PhLookupPilot(&Table, 0) == UINT32_MAX);
    PhFreePilot(&Table);
    Keys = malloc(KEY_COUNT * sizeof(*Keys));
    CHECK(Keys);
    for (Index = 0; Index < KEY_COUNT; Index++) {
        Keys[Index] = ((uint64_t)(Index & 1) << 48) |
                      ((uint64_t)(Index >> 1) << 4);
    }
    Keys[KEY_COUNT - 1] = UINT64_MAX;
    CHECK(PhBuildPilot(&Table, Keys, 1));
    CHECK(PhLookupPilot(&Table, 0) == 0);
    CHECK(PhLookupPilot(&Table, 1) == UINT32_MAX);
    PhFreePilot(&Table);
    CHECK(PhBuildPilot(&Table, Keys, KEY_COUNT));
    for (Index = 0; Index < KEY_COUNT; Index++) {
        CHECK(PhLookupPilot(&Table, Keys[Index]) == Index);
        CHECK(PhLookupPilot(&Table, Keys[Index] ^ 1) == UINT32_MAX);
    }
    PhFreePilot(&Table);
    Keys[1] = Keys[0];
    CHECK(!PhBuildPilot(&Table, Keys, 2));
    PhFreePilot(&Table);
    Keys[0] = Keys[1] = 0x11000;
    CHECK(!PhBuildPilot(&Table, Keys, 2));
    CHECK(PhLookupPilot(&Table, Keys[0]) == UINT32_MAX);
    PhFreePilot(&Table);
    free(Keys);
    return 0;
}

//
// Recompute both levels independently of the lookup routine. First use
// a dense set of 64 KiB aligned RVAs, then repeat the same low RVAs
// with differences confined to high address bits, including bit 63.
//

static
int
TestXorShiftMultiplyRX(
    void
    )
{
    PH_PILOT_TABLE Table = { 0 };
    uint64_t *Keys;
    uint64_t Key;
    uint64_t Seed;
    uint64_t Folded;
    uint32_t Pass;
    uint32_t Index;
    uint32_t Bucket;
    uint32_t Slot;
    uint32_t Distances;

    Keys = malloc(KEY_COUNT * sizeof(*Keys));
    CHECK(Keys);
    for (Pass = 0; Pass < 2; Pass++) {
        for (Index = 0; Index < KEY_COUNT; Index++) {
            Key = (uint64_t)Index << 16;
            if (Pass) {
                Key = ((uint64_t)(Index / 32) << 16) |
                      (UINT64_C(1) << (32 + Index % 32));
            }
            Keys[Index] = Key;
        }
        CHECK(PhBuildPilot(&Table, Keys, KEY_COUNT));
        Seed = Table.Seed;
        CHECK(Seed & 1);
        Distances = 0;
        for (Index = 0; Index < KEY_COUNT; Index++) {
            uint64_t Pilot;
            uint32_t Bits;

            Key = Keys[Index];
            Folded = Key ^ (Key >> (1 + ((Seed >> 36) & 31)));
            Bucket = (uint32_t)((Folded * Seed) >> Table.BucketShift);
            Pilot = Table.Pilots[Bucket];
            CHECK(!Key || (Pilot & 1));
            Bits = (uint32_t)(Pilot >> 36) & 31;
            Distances |= 1u << Bits;
            Folded = Key ^ (Key >> (1 + Bits));
            Slot = (uint32_t)((Folded * (Pilot | 1)) >> Table.SlotShift);
            CHECK(Table.Slots[Slot] == Index);
            CHECK(PhLookupPilot(&Table, Key) == Index);
            CHECK(PhLookupPilot(&Table, Key | 1) == UINT32_MAX);
        }
        CHECK(Distances & (Distances - 1));
        PhFreePilot(&Table);
    }
    free(Keys);
    return 0;
}

static
void
Put(
    _In_ uint32_t Offset,
    _In_ uint32_t Value
    )
{
    Image[Offset] = (uint8_t)Value;
    Image[Offset + 1] = (uint8_t)(Value >> 8);
    Image[Offset + 2] = (uint8_t)(Value >> 16);
    Image[Offset + 3] = (uint8_t)(Value >> 24);
}

static
void
MakeImage(
    _In_ uint32_t Machine,
    _In_ uint32_t DirectorySize
    )
{
    memset(Image, 0, sizeof(Image));
    Put(0, 0x5a4d);
    Put(0x3c, 0x80);
    Put(0x80, 0x4550);
    Put(0x84, Machine);
    Put(0x94, 240);
    Put(OPTIONAL_HEADER, 0x20b);
    Put(OPTIONAL_HEADER + 24, (uint32_t)PREFERRED);
    Put(OPTIONAL_HEADER + 28, (uint32_t)(PREFERRED >> 32));
    Put(OPTIONAL_HEADER + 56, IMAGE_BYTES);
    Put(OPTIONAL_HEADER + 108, 16);
    Put(EXCEPTION, PDATA);
    Put(EXCEPTION + 4, DirectorySize);
}

static
int
TestX64(
    void
    )
{
    PH_PDATA_INDEX Index = { 0 };
    uint32_t Item;
    uint32_t Rva;
    uint32_t Record;
    uint32_t Gap;
    uint32_t Offset;
    uint32_t Expected;
    const uint8_t *Function;

    //
    // One long function, then successive 17-byte intervals with gaps of
    // 0..16 bytes. Every alignment relative to a 256-byte block occurs.
    // The first short record chains to the long function.
    //

    MakeImage(0x8664, 12 * (KEY_COUNT + 1));
    Put(PDATA, 0x1000);
    Put(PDATA + 4, 0x2000);
    Put(PDATA + 8, XDATA);
    Put(XDATA, 1);
    Put(XDATA + 4, 0x21);
    memcpy(Image + XDATA + 8, Image + PDATA, 12);
    memset(Image + 0x1000, 0xcc, PDATA - 0x1000);
    for (Item = 0; Item < KEY_COUNT; Item++) {
        Rva = 0x2000 + Item * 17;
        Record = PDATA + 12 * (Item + 1);
        Gap = Item % 17;
        Put(Record, Rva);
        Put(Record + 4, Rva + 17 - Gap);
        Put(Record + 8, Item ? XDATA : XDATA + 4);
        Image[Rva + 16 - Gap] = (Item & 1) ? 0xcc : 0x90;
    }
    CHECK(PhBuildPdata(&Index, Image, sizeof(Image), NULL));
    CHECK(!Index.Arm64 && Index.Count == KEY_COUNT + 1);
    CHECK(!PhLookupPdata(&Index, 0xfff));
    CHECK(!PhLookupPdata(&Index, UINT32_MAX));
    for (Rva = 0x1000; Rva < 0x2000; Rva++) {
        CHECK(PhLookupPdata(&Index, Rva) == Image + PDATA);
        CHECK(!PhPdataPad(&Index, Rva, Rva));
    }
    for (Item = 0; Item < KEY_COUNT; Item++) {
        Rva = 0x2000 + Item * 17;
        Gap = Item % 17;
        CHECK(PhLookupPilot(&Index.Starts, Rva) == Item + 1);
        for (Offset = 0; Offset < 17; Offset++) {
            Function = Offset < 17 - Gap ?
                       Image + PDATA + 12 * (Item + 1) : NULL;
            CHECK(PhLookupPdata(&Index, Rva + Offset) == Function);
        }
        Rva += 17;
        Expected = Gap >= 5 && Gap <= 15 ? 5 : 0;
        CHECK(PhPdataPad(&Index, Rva, Gap + 1) == Expected);
        CHECK(!PhPdataPad(&Index, Rva, Gap));
        CHECK(!PhPdataPad(&Index, Rva - Gap, Rva));
    }

    //
    // In a 15-byte gap only the last five bytes can be NOPs. A leaf
    // entry in that same gap may also have a valid pre-pad.
    //

    Rva = 0x2000 + 16 * 17;
    CHECK(PhPdataPad(&Index, Rva - 10, 6) == 5);
    for (Offset = 1; Offset <= 15; Offset++) {
        Image[Rva - Offset] = 0x90;
        CHECK(PhPdataPad(&Index, Rva, 16) == (Offset <= 5 ? 5u : 0u));
        Image[Rva - Offset] = 0x55;
        CHECK(!PhPdataPad(&Index, Rva, 16));
        Image[Rva - Offset] = 0xcc;
    }
    PhFreePdata(&Index);
    return 0;
}

static
int
CheckReadable(
    _Inout_ void *Context,
    _In_ const void *Address,
    _In_ size_t Size
    )
{
    return (uintptr_t)Context - (uintptr_t)Address >= Size;
}

static
int
TestArm64(
    _In_ int Hybrid,
    _In_ uint64_t Base
    )
{
    PH_PDATA_INDEX Index = { 0 };
    PH_PDATA_READER Reader = { CheckReadable, Image + XDATA, 0 };
    uint32_t Rva;
    const uint8_t *Function;

    MakeImage(Hybrid ? 0x8664 : 0xaa64, 24);
    if (Hybrid) {
        //
        // Supply a separate, valid x64 directory so a reader that uses
        // it instead of ExtraRFETable will produce different bounds.
        //

        Put(EXCEPTION, PDATA + 24);
        Put(EXCEPTION + 4, 12);
        Put(PDATA + 24, 0x4000);
        Put(PDATA + 28, 0x4008);
        Put(PDATA + 32, XDATA + 8);
        Put(XDATA + 8, 1);
        Put(LOAD_CONFIG, CONFIG);
        Put(LOAD_CONFIG + 4, 208);
        Put(CONFIG, 208);
        Put(CONFIG + 200, (uint32_t)(Base + METADATA));
        Put(CONFIG + 204, (uint32_t)((Base + METADATA) >> 32));
        Put(METADATA, 2);
        Put(METADATA + 64, PDATA);
        Put(METADATA + 68, 24);
    }
    Put(PDATA, 0x1000);
    Put(PDATA + 4, 0x2000 | 1 | (8 << 2));
    Put(PDATA + 8, 0x1020);
    Put(PDATA + 12, 2 | (4 << 2));
    Put(PDATA + 16, 0x1100);
    Put(PDATA + 20, XDATA);
    Put(XDATA, (1u << 27) | 0x300);
    Put(XDATA + 4, 0xe4);
    CHECK(PhBuildPdata(&Index, Image, sizeof(Image), NULL));
    CHECK(Index.Arm64 && Index.Count == 3);
    for (Rva = 0x1000; Rva < 0x4100; Rva++) {
        Function = NULL;
        if (Rva < 0x1020) {
            Function = Image + PDATA;
        } else if (Rva < 0x1030) {
            Function = Image + PDATA + 8;
        } else if (Rva >= 0x1100 && Rva < 0x1d00) {
            Function = Image + PDATA + 16;
        }
        CHECK(PhLookupPdata(&Index, Rva) == Function);
    }
    PhFreePdata(&Index);
    CHECK(!PhBuildPdata(&Index, Image, sizeof(Image), &Reader));
    CHECK(!Reader.X64TableReadable);
    Put(PDATA + 16, 0x1101);
    CHECK(!PhBuildPdata(&Index, Image, sizeof(Image), NULL));
    Put(PDATA + 16, 0x1100);
    Put(PDATA + 20, IMAGE_BYTES);
    CHECK(!PhBuildPdata(&Index, Image, sizeof(Image), NULL));
    PhFreePdata(&Index);
    if (Hybrid) {
        Put(PDATA + 20, XDATA);
        Put(CONFIG, 200);
        CHECK(!PhBuildPdata(&Index, Image, sizeof(Image), NULL));
        Put(CONFIG, 208);
        Put(METADATA + 68, 25);
        CHECK(!PhBuildPdata(&Index, Image, sizeof(Image), NULL));
        PhFreePdata(&Index);
        Put(METADATA + 68, 24);
        Put(METADATA, 1);
        CHECK(!PhBuildPdata(&Index, Image, sizeof(Image), NULL));
        PhFreePdata(&Index);
    }
    return 0;
}

static
int
TestInvalid(
    void
    )
{
    static const uint32_t Invalid[][2] = {
        { 0x3c, UINT32_MAX },
        { 0x94, 120 },
        { OPTIONAL_HEADER, 0x10b },
        { OPTIONAL_HEADER + 56, IMAGE_BYTES + 1 },
        { EXCEPTION, IMAGE_BYTES - 12 },
        { EXCEPTION + 4, 0 },
        { EXCEPTION + 4, 23 },
        { PDATA + 4, 0x1000 },
        { PDATA + 12, 0xff0 },
        { PDATA + 12, 0x100f },
        { PDATA + 16, UINT32_MAX },
        { PDATA + 20, IMAGE_BYTES },
        { PDATA + 20, IMAGE_BYTES - 4 },
        { PDATA + 20, IMAGE_BYTES - 8 }
    };
    PH_PDATA_INDEX Index = { 0 };
    PH_PDATA_READER Reader = { CheckReadable, NULL, 0 };
    size_t Item;
    uint32_t Offset;
    uint8_t Saved[4];

    MakeImage(0x8664, 24);
    Put(PDATA, 0x1000);
    Put(PDATA + 4, 0x1010);
    Put(PDATA + 8, XDATA);
    Put(PDATA + 12, 0x1020);
    Put(PDATA + 16, 0x1030);
    Put(PDATA + 20, XDATA);
    Put(XDATA, 1);

    //
    // Leave only eight bytes for a chained record and four for a
    // header that specifies two unwind codes.
    //

    Put(IMAGE_BYTES - 8, 0x21);
    Put(IMAGE_BYTES - 4, 1 | (2 << 16));
    CHECK(PhBuildPdata(&Index, Image, sizeof(Image), NULL));
    PhFreePdata(&Index);
    Reader.Context = Image + PDATA + 23;
    CHECK(!PhBuildPdata(&Index, Image, sizeof(Image), &Reader));
    CHECK(!Reader.X64TableReadable);
    Reader.Context = Image + XDATA + 3;
    CHECK(!PhBuildPdata(&Index, Image, sizeof(Image), &Reader));
    CHECK(Reader.X64TableReadable);
    Reader.Context = Image + XDATA + 4;
    CHECK(PhBuildPdata(&Index, Image, sizeof(Image), &Reader));
    PhFreePdata(&Index);
    for (Item = 0; Item < sizeof(Invalid) / sizeof(Invalid[0]); Item++) {
        Offset = Invalid[Item][0];
        memcpy(Saved, Image + Offset, 4);
        Put(Offset, Invalid[Item][1]);
        CHECK(!PhBuildPdata(&Index, Image, sizeof(Image), NULL));
        PhFreePdata(&Index);
        memcpy(Image + Offset, Saved, 4);
    }
    return 0;
}

static
int
TestHookCode(
    void
    )
{
    static const PH_CODE_RANGE Slab = { UINT64_C(0x170000000), 0x20011 };
    PH_CODE_INDEX Code = { 0 };
    PPH_CODE_RANGE Pads;
    uint32_t Item;
    uint32_t Offset;
    uint32_t Expected;

    CHECK(PhBuildCodeIndex(&Code, NULL, 0, 4));
    CHECK(PhLookupCode(&Code, Slab.Address) == UINT32_MAX);
    PhFreeCodeIndex(&Code);
    CHECK(PhBuildCodeIndex(&Code, &Slab, 1, 16));
    PhAddCodeRange(&Code, &Slab, 0);
    CHECK(PhLookupCode(&Code, Slab.Address - 1) == UINT32_MAX);
    for (Offset = 0; Offset < Slab.Size; Offset++) {
        CHECK(PhLookupCode(&Code, Slab.Address + Offset) == 0);
    }
    CHECK(PhLookupCode(&Code, Slab.Address + Slab.Size) == UINT32_MAX);
    PhFreeCodeIndex(&Code);

    //
    // Two candidate pads per line. The second straddles the next line.
    // Leave some candidates uninstalled, as on a failed exchange.
    //

    Pads = malloc(KEY_COUNT * sizeof(*Pads));
    CHECK(Pads);
    for (Item = 0; Item < KEY_COUNT; Item++) {
        Pads[Item].Address = UINT64_C(0x7ff700000000) + (Item / 2) * 32 +
                             (Item / 2) % 4 + ((Item & 1) ? 12 : 3);
        Pads[Item].Size = 5;
    }
    CHECK(PhBuildCodeIndex(&Code, Pads, KEY_COUNT, 4));
    for (Item = KEY_COUNT; Item; Item--) {
        if (Item % 7) {
            PhAddCodeRange(&Code, &Pads[Item - 1], Item - 1);
        }
    }
    for (Item = 0; Item < KEY_COUNT; Item++) {
        for (Offset = 0; Offset < 7; Offset++) {
            Expected = Offset && Offset <= 5 && (Item + 1) % 7 ?
                       Item : UINT32_MAX;
            CHECK(PhLookupCode(&Code, Pads[Item].Address + Offset - 1) ==
                  Expected);
        }
    }
    PhFreeCodeIndex(&Code);
    free(Pads);
    return 0;
}

int
main(
    void
    )
{
    CHECK(!TestPilot());
    CHECK(!TestXorShiftMultiplyRX());
    CHECK(!TestX64());
    CHECK(!TestArm64(0, 0));
    CHECK(!TestArm64(1, PREFERRED));
    CHECK(!TestArm64(1, (uintptr_t)Image));
    CHECK(!TestInvalid());
    CHECK(!TestHookCode());
    return 0;
}
