/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    RngPhilox4x32.c

Abstract:

    Generate solver seeds using Philox-4x32-10 as described in section 4.3
    of Salmon et al., "Parallel Random Numbers: As Easy as 1, 2, 3" (SC11).

--*/

#include "stdafx.h"
#include <string.h>

static
VOID
PhiloxGenerateBlock(
    _Inout_ PRNG_STATE_PHILOX43210 State
    )
{
    UINT2 Key;
    UINT4 Block;
    ULONG Round;
    ULONGLONG ProductX;
    ULONGLONG ProductZ;

    Key = State->Key;
    Block = State->Counter;
    for (Round = 0; Round < 10; Round++) {
        ProductX = 0xD2511F53ULL * Block.X;
        ProductZ = 0xCD9E8D57ULL * Block.Z;

        Block.X = (ULONG)(ProductZ >> 32) ^ Block.Y ^ Key.X;
        Block.Y = (ULONG)ProductZ;
        Block.Z = (ULONG)(ProductX >> 32) ^ Block.W ^ Key.Y;
        Block.W = (ULONG)ProductX;

        Key.X += 0x9E3779B9U;
        Key.Y += 0xBB67AE85U;
    }

    State->Output = Block;
}

VOID
RngPhilox43210Init(
    _Out_ PRNG_STATE_PHILOX43210 State
    )
{
    PRNG Rng;

    //
    // Offset counts 32-bit words.  Each subsequence starts on a block
    // boundary and each block supplies four words.
    //

    Rng = STATE_TO_RNG(State);
    memset(State, 0, sizeof(*State));
    State->Key.X = (ULONG)Rng->Seed;
    State->Key.Y = (ULONG)(Rng->Seed >> 32);
    State->Counter.X = (ULONG)(Rng->Offset >> 2);
    State->Counter.Y = (ULONG)(Rng->Offset >> 34);
    State->Counter.Z = (ULONG)Rng->Subsequence;
    State->Counter.W = (ULONG)(Rng->Subsequence >> 32);
    State->CurrentCount = (ULONG)(Rng->Offset & 3);
    PhiloxGenerateBlock(State);
}

HRESULT
RngPhilox43210GenerateRandomBytes(
    _Inout_ PRNG_STATE_PHILOX43210 State,
    _In_ SIZE_T SizeOfBufferInBytes,
    _Out_writes_(SizeOfBufferInBytes) PBYTE Buffer
    )
{
    ULONG Value;
    SIZE_T Remaining;
    PBYTE Output;

    //
    // RngGenerateRandomBytes validates the buffer and its size.  Count
    // every word consumed, including zeros discarded by the solver.
    // A zero anywhere in a long stream is valid. Keep counting and
    // retrying even after ten such draws.
    //

    Remaining = SizeOfBufferInBytes / sizeof(Value);
    Output = (PBYTE)&State->Output;
    while (Remaining != 0) {
        memcpy(&Value, Output + State->CurrentCount * sizeof(Value),
               sizeof(Value));
        State->TotalCount++;
        State->TotalBytes += sizeof(Value);

        if (++State->CurrentCount == 4) {
            State->CurrentCount = 0;
            if (++State->Counter.X == 0 &&
                ++State->Counter.Y == 0 &&
                ++State->Counter.Z == 0) {
                State->Counter.W++;
            }
            PhiloxGenerateBlock(State);
        }

        if (Value == 0) {
            State->NumberOfZeroLongsEncountered++;
            continue;
        }

        memcpy(Buffer, &Value, sizeof(Value));
        Buffer += sizeof(Value);
        Remaining--;
    }

    return S_OK;
}
