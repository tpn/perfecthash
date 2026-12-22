/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    Entropy.c

Abstract:

    Check the Unix random byte provider with a deterministic system
    call substitute, including interruption and permanent failure.

--*/

#include <PerfectHash/stdafx.h>
#include <errno.h>
#include <string.h>
#include <sys/random.h>

static ULONG Calls;
static BOOL Fail;

int
__wrap_getentropy(
    _Out_writes_bytes_(Count) PVOID Buffer,
    _In_ SIZE_T Count
    )
{
    Calls++;
    if (Fail || !Count || Count > 256) {
        errno = EIO;
        return -1;
    }
    if (Calls == 1) {
        errno = EINTR;
        return -1;
    }
    memset(Buffer, 0x5A, Count);
    return 0;
}

int
main(
    void
    )
{
    RTL Rtl = { 0 };
    BYTE Bytes[516];
    ULONG Size;
    ULONG Index;

    if (RtlGenerateRandomBytes(NULL, 1, Bytes) != E_POINTER ||
        RtlGenerateRandomBytes(&Rtl, 1, NULL) != E_POINTER ||
        RtlGenerateRandomBytes(&Rtl, 0, Bytes) != E_INVALIDARG ||
        Calls != 0) {
        return 1;
    }

    for (Size = 1; Size <= 514; Size++) {
        Calls = 0;
        memset(Bytes, 0xCC, sizeof(Bytes));
        if (RtlGenerateRandomBytes(&Rtl, Size, Bytes + 1) != S_OK ||
            Calls != 1 + (Size + 255) / 256 ||
            Bytes[0] != 0xCC || Bytes[Size + 1] != 0xCC) {
            return 1;
        }
        for (Index = 1; Index <= Size; Index++) {
            if (Bytes[Index] != 0x5A) {
                return 1;
            }
        }
    }

    Calls = 0;
    Fail = TRUE;
    if (RtlGenerateRandomBytes(&Rtl, 513, Bytes) !=
        PH_E_FAILED_TO_GENERATE_RANDOM_BYTES || Calls != 1) {
        return 1;
    }
    return 0;
}
