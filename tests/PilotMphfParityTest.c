/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotMphfParityTest.c

Abstract:

    Check CPU pilot construction and all lookup paths against the C solver.

--*/

#include "PilotMphf.h"
#include <stdio.h>
#include <string.h>

typedef struct _PH_PILOT_REFERENCE {
    uint32_t Count;
    uint64_t Digest32;
    uint64_t Digest64;
} PH_PILOT_REFERENCE, *PPH_PILOT_REFERENCE;

//
// Reference bytes from PilotMphf.c at 697f2323, except for the 67 and
// 117 key cases from PilotMphf.cpp before the root degree cutoff.  The
// 67-key wide case scans all pilots without reaching the lower bound.
// At 117 keys both widths reinsert a larger bucket whose own squared
// size would stop the search too early and change the table.
//
// The first two-shard case is 262144.  Base seed 111 forces a retry on
// the million-key 64-bit input.
//

static const PH_PILOT_REFERENCE References[] = {
    {        1u, 0xA197BC13619A487AULL, 0xA197BC13619A487AULL },
    {       17u, 0x52CE46C75081F5FEULL, 0x5BE161124CD529A0ULL },
    {       67u, 0x8E1A4B5DF647959AULL, 0x03369CBA2F2BB738ULL },
    {      117u, 0xCE7AB9BEE4706411ULL, 0xB0BC5B1BCBE09031ULL },
    {    31016u, 0xE953FBF2AC9B47E0ULL, 0x5EE6C0DAB3A63240ULL },
    {   100000u, 0x190C0CB5208F9BF9ULL, 0x1A8F1C6FA82D36D3ULL },
    {   131072u, 0xFF8A3778B6C5DB03ULL, 0xFEA4CF168C859A31ULL },
    {   250000u, 0xFE2A33790500668AULL, 0x8B0030003CCE7BC8ULL },
    {   262144u, 0x2E0A1045B096F136ULL, 0x957CB6C8410F875BULL },
    {  1000000u, 0xC96CCAEB9ECB9410ULL, 0x4CE96C77524B76C0ULL },
};

//
// FNV-1a over little-endian fields, independent of padding, pointers and
// processor group placement.
//

static
uint64_t
DigestValue(
    _In_ uint64_t Digest,
    _In_ uint64_t Value,
    _In_ size_t Bytes
    )
{
    size_t Index;

    for (Index = 0; Index < Bytes; Index++) {
        Digest = (Digest ^ (uint8_t)Value) * 1099511628211ULL;
        Value >>= 8;
    }
    return Digest;
}

static
uint64_t
DigestTable(
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    uint64_t Digest = 14695981039346656037ULL;
    uint64_t Index;

    Digest = DigestValue(Digest, Table->GlobalSeed, 8);
    Digest = DigestValue(Digest, Table->Attempts, 8);
    Digest = DigestValue(Digest, Table->TotalBuckets, 8);
    Digest = DigestValue(Digest, Table->RemapCount, 4);
    for (Index = 0; Index < Table->TotalBuckets; Index++) {
        Digest = DigestValue(Digest, Table->Pilots[Index], 1);
    }
    for (Index = 0; Index < Table->RemapCount; Index++) {
        Digest = DigestValue(Digest, Table->Remap[Index], 4);
    }
    return Digest;
}

static
BOOLEAN
CheckLookups(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ const VOID *Keys,
    _In_ uint32_t Count,
    _In_ uint64_t Expected
    )
{
    PH_PILOT_RING_ENTRY Ring[257];
    uint32_t Scalar[257];
    uint32_t Prefetched[257];
    uint32_t Resolved[257];
    uint32_t Start;
    uint64_t Digest = DigestTable(Table);
    const BOOLEAN Wide = Table->KeySizeInBytes == sizeof(uint64_t);

    for (Start = 0; Start < Count; Start += 257u) {
        uint32_t Index;
        uint32_t Length = Count - Start;
        const VOID *Block = (const BYTE *)Keys + Start * Table->KeySizeInBytes;

        if (Length > 257u) {
            Length = 257u;
        }
        PhPilotLocateBatch(Table, Block, Length, Ring);
        PhPilotResolveBatch(Table, Ring, Length, Resolved);
        if (Wide) {
            PhPilotMphfIndex64BatchScalar(Table, Block, Length, Scalar);
            PhPilotMphfIndex64BatchPrefetch(Table, Block, Length, Prefetched);
        } else {
            PhPilotMphfIndex32BatchScalar(Table, Block, Length, Scalar);
            PhPilotMphfIndex32BatchPrefetch(Table, Block, Length, Prefetched);
        }
        for (Index = 0; Index < Length; Index++) {
            uint32_t Slot = Wide ?
                PhPilotMphfIndex64(Table, ((const uint64_t *)Block)[Index]) :
                PhPilotMphfIndex32(Table, ((const uint32_t *)Block)[Index]);

            if (Slot >= Count || Slot != Scalar[Index] ||
                Slot != Prefetched[Index] || Slot != Resolved[Index]) {
                fprintf(stderr, "Lookup mismatch at %u\n", Start + Index);
                return FALSE;
            }
            Digest = DigestValue(Digest, Slot, 4);
        }
    }

    if (Digest != Expected) {
        fprintf(stderr, "Expected %016llx, got %016llx\n",
                (unsigned long long)Expected, (unsigned long long)Digest);
        return FALSE;
    }
    return TRUE;
}

static
BOOLEAN
CheckAesParity(
    _In_reads_bytes_(Count * Width) const VOID *Keys,
    _In_ uint32_t Count,
    _In_ uint32_t Width
    )
{
    PPH_PILOT_MPHF_TABLE Serial = NULL;
    PPH_PILOT_MPHF_TABLE Parallel = NULL;
    HRESULT Result;
    BOOLEAN Passed;

    //
    // Ten shards split unevenly among seven workers. Compare the
    // complete pilot and remap arrays for the AES hash path as well.
    //

    Result = PhPilotMphfCreateEx(Keys, Width, Count, 1u, 111,
                                 PhPilotPagesDisabled, TRUE, &Serial);
    if (Result == S_OK) {
        Result = PhPilotMphfCreateEx(Keys, Width, Count, 7u, 111,
                                     PhPilotPagesDisabled, TRUE, &Parallel);
    }
    Passed = Result == S_OK && Serial && Parallel &&
             Serial->Flags.UseAes && Parallel->Flags.UseAes &&
             Serial->NumParts == 10u && Parallel->NumParts == 10u &&
             Serial->GlobalSeed == Parallel->GlobalSeed &&
             Serial->Attempts == Parallel->Attempts &&
             Serial->TotalBuckets == Parallel->TotalBuckets &&
             Serial->RemapCount == Parallel->RemapCount &&
             memcmp(Serial->Pilots, Parallel->Pilots,
                    (size_t)Serial->TotalBuckets) == 0 &&
             memcmp(Serial->Remap, Parallel->Remap,
                    (size_t)Serial->RemapCount * sizeof(*Serial->Remap)) == 0;
    PhPilotMphfDestroy(Serial);
    PhPilotMphfDestroy(Parallel);
    return Passed;
}

static
BOOLEAN
CheckCase(
    _In_ const PH_PILOT_REFERENCE *Reference,
    _In_ BOOLEAN Wide,
    _In_ uint32_t Threads
    )
{
    const uint32_t Count = Reference->Count;
    const uint32_t Width = Wide ? sizeof(uint64_t) : sizeof(uint32_t);
    const uint64_t Expected = Wide ? Reference->Digest64 : Reference->Digest32;
    VOID *Keys = malloc(Count * Width);
    uint32_t Index;
    PPH_PILOT_MPHF_TABLE Table = NULL;
    HRESULT Result;
    BOOLEAN Passed;

    if (!Keys) {
        return FALSE;
    }
    for (Index = 0; Index < Count; Index++) {
        if (Wide) {
            ((uint64_t *)Keys)[Index] = Index * 0x9E3779B97F4A7C15ULL;
        } else {
            ((uint32_t *)Keys)[Index] = Index * 0x9E3779B1u;
        }
    }

    if (Count == 1000000u && Threads == 1u &&
        !CheckAesParity(Keys, Count, Width)) {
        fprintf(stderr, "AES parity failed for %u-bit keys\n", Width * 8u);
        free(Keys);
        return FALSE;
    }

    Result = Wide ? PhPilotMphfCreate64(Keys, Count, Threads, 111, &Table) :
                    PhPilotMphfCreate32(Keys, Count, Threads, 111, &Table);
    Passed = Result == S_OK && Table && Table->KeySizeInBytes == Width &&
             Table->NumberOfKeys == Count &&
             CheckLookups(Table, Keys, Count, Expected);
    PhPilotMphfDestroy(Table);

    //
    // Repeated zeros trigger the small-bucket duplicate check or exhaust
    // all shard histograms and exercise the final duplicate diagnosis.
    //

    if (Passed && (Count == 17u || Count == 262144u)) {
        memset(Keys, 0, Count * Width);
        Table = NULL;
        Result = Wide ? PhPilotMphfCreate64(Keys, Count, Threads, 111, &Table) :
                        PhPilotMphfCreate32(Keys, Count, Threads, 111, &Table);
        Passed = Result == PH_E_DUPLICATE_KEYS_DETECTED && Table == NULL;
        PhPilotMphfDestroy(Table);
    }
    if (!Passed) {
        fprintf(stderr, "Pilot parity failed for %u x %u-bit, %uT (0x%08x)\n",
                Count, Width * 8u, Threads, (unsigned)Result);
    }
    free(Keys);
    return Passed;
}

int
main(
    VOID
    )
{
    size_t Index;

    for (Index = 0; Index < ARRAYSIZE(References); Index++) {
        const PH_PILOT_REFERENCE *Reference = &References[Index];

        if (!CheckCase(Reference, FALSE, 1u) ||
            !CheckCase(Reference, FALSE, 8u) ||
            !CheckCase(Reference, TRUE, 1u) ||
            !CheckCase(Reference, TRUE, 8u)) {
            return 1;
        }
    }
    return 0;
}
