/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    Philox.c

Abstract:

    Check the shared native Philox stream and word offsets.

--*/

#include <PerfectHash/stdafx.h>
#include <stdio.h>
#include <string.h>

static
BOOLEAN
CheckPhiloxStream(
    _In_ ULONGLONG Seed,
    _In_ ULONGLONG Subsequence,
    _In_reads_(8) const ULONG *Expected
    )
{
    static const ULONG Offsets[] = { 1, 4 };
    RNG Rng = { 0 };
    PRNG_STATE_PHILOX43210 State;
    ULONG Combined[8] = { 0 };
    ULONG Split[8] = { 0 };
    ULONG Window[4];
    ULONG Index;
    HRESULT Result;

    State = &Rng.Philox43210;
    Rng.Seed = Seed;
    Rng.Subsequence = Subsequence;
    RngPhilox43210Init(State);
    Result = RngPhilox43210GenerateRandomBytes(State,
                                              sizeof(Combined),
                                              (PBYTE)Combined);
    if (Result != S_OK || memcmp(Combined, Expected, sizeof(Combined))) {
        fprintf(stderr, "Philox known-answer mismatch\n");
        return FALSE;
    }

    //
    // Leave one word in the first block for the second request.
    //

    RngPhilox43210Init(State);
    Result = RngPhilox43210GenerateRandomBytes(State,
                                              3 * sizeof(ULONG),
                                              (PBYTE)Split);
    if (Result != S_OK) {
        fprintf(stderr, "Philox first split request failed\n");
        return FALSE;
    }

    Result = RngPhilox43210GenerateRandomBytes(State,
                                              5 * sizeof(ULONG),
                                              (PBYTE)&Split[3]);
    if (Result != S_OK || memcmp(Split, Combined, sizeof(Split))) {
        fprintf(stderr, "Philox split stream mismatch\n");
        return FALSE;
    }

    for (Index = 0; Index < ARRAYSIZE(Offsets); Index++) {
        Rng.Offset = Offsets[Index];
        RngPhilox43210Init(State);
        ZeroMemory(Window, sizeof(Window));
        Result = RngPhilox43210GenerateRandomBytes(State,
                                                  sizeof(Window),
                                                  (PBYTE)Window);
        if (Result != S_OK ||
            memcmp(Window, &Expected[Offsets[Index]], sizeof(Window))) {
            fprintf(stderr, "Philox mismatch at offset %u\n",
                    (unsigned)Offsets[Index]);
            return FALSE;
        }
    }

    return TRUE;
}

static
BOOLEAN
CheckCounterCarry(
    VOID
    )
{
    RNG Rng = { 0 };
    PRNG_STATE_PHILOX43210 State;
    ULONG Values[2];
    HRESULT Result;

    //
    // Start on the last word of block 0x4ffffffff. The next block
    // carries into the upper half of the block number.
    //

    Rng.Offset = (5ULL << 34) - 1;
    State = &Rng.Philox43210;
    RngPhilox43210Init(State);
    Result = RngPhilox43210GenerateRandomBytes(State,
                                              sizeof(Values),
                                              (PBYTE)Values);
    if (Result != S_OK || Values[0] != 0x76C80478U ||
        Values[1] != 0x68BC134EU ||
        State->Counter.X != 0 || State->Counter.Y != 5 ||
        State->CurrentCount != 1 || State->TotalCount != 2 ||
        State->TotalBytes != 8) {
        fprintf(stderr, "Philox counter carry mismatch\n");
        return FALSE;
    }

    return TRUE;
}

static
BOOLEAN
CheckSkippedZero(
    VOID
    )
{
    RNG Rng = { 0 };
    PRNG_STATE_PHILOX43210 State;
    ULONG Value;
    HRESULT Result;

    //
    // The reference stream has a zero at this word offset. One output
    // word consumes two stream words, including the rejected zero.
    //

    Rng.Seed = 0x2019090319811025ULL;
    Rng.Subsequence = 2;
    Rng.Offset = 119835461;
    State = &Rng.Philox43210;
    RngPhilox43210Init(State);
    Result = RngPhilox43210GenerateRandomBytes(State,
                                              sizeof(Value),
                                              (PBYTE)&Value);
    if (Result != S_OK || Value != 0xD383C6BFU ||
        State->CurrentCount != 3 || State->TotalCount != 2 ||
        State->TotalBytes != 8 || State->NumberOfZeroLongsEncountered != 1) {
        fprintf(stderr, "Philox zero rejection mismatch\n");
        return FALSE;
    }

    //
    // A long stream can contain more than nine zeros. Count the
    // tenth rejection and continue at the next word.
    //

    RngPhilox43210Init(State);
    State->NumberOfZeroLongsEncountered = 9;
    Result = RngPhilox43210GenerateRandomBytes(State,
                                              sizeof(Value),
                                              (PBYTE)&Value);
    if (Result != S_OK || Value != 0xD383C6BFU ||
        State->NumberOfZeroLongsEncountered != 10) {
        fprintf(stderr, "Philox repeated zero rejection mismatch\n");
        return FALSE;
    }

    return TRUE;
}

int
main(
    void
    )
{
    //
    // The first block is the Random123 philox4x32-10 zero vector from
    // tests/kat_vectors. The other blocks and the counter carry pair
    // come from the original native PerfectHash solver.
    //

    static const ULONG ZeroStream[] = {
        0x6627E8D5U, 0xE169C58DU, 0xBC57AC4CU, 0x9B00DBD8U,
        0xF8E4CCA4U, 0x5CB200DBU, 0xB1A574EBU, 0x097EFF67U
    };
    static const ULONG SeededStream[] = {
        0xE70C3625U, 0xABE42B87U, 0x7FAB9BAFU, 0x14C2EB87U,
        0x1E17878FU, 0xBF525EA1U, 0x2B8CC723U, 0x16A618EBU
    };

    if (!CheckCounterCarry() ||
        !CheckSkippedZero() ||
        !CheckPhiloxStream(0, 0, ZeroStream) ||
        !CheckPhiloxStream(0x2019090319811025ULL,
                           0x4567891234567890ULL,
                           SeededStream)) {
        return 1;
    }

    return 0;
}
