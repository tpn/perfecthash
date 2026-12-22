/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    Random.c

Abstract:

    Obtain random bytes for the bundled Unix solver without changing
    the host application's C library random sequence.

--*/

#include <PerfectHash/stdafx.h>
#include <errno.h>
#include <sys/random.h>

HRESULT
RtlGenerateRandomBytes(
    _In_ PRTL Rtl,
    _In_ ULONG SizeOfBufferInBytes,
    _Inout_updates_bytes_(SizeOfBufferInBytes) PBYTE Buffer
    )
{
    ULONG Count;

    if (!Rtl || !Buffer) {
        return E_POINTER;
    }
    if (!SizeOfBufferInBytes) {
        return E_INVALIDARG;
    }

    //
    // getentropy fills the entire request or fails. Each request is
    // limited to 256 bytes.
    //

    while (SizeOfBufferInBytes != 0) {
        Count = SizeOfBufferInBytes > 256 ? 256 : SizeOfBufferInBytes;
        if (getentropy(Buffer, Count) != 0) {
            if (errno == EINTR) {
                continue;
            }
            return PH_E_FAILED_TO_GENERATE_RANDOM_BYTES;
        }
        Buffer += Count;
        SizeOfBufferInBytes -= Count;
    }

    return S_OK;
}
