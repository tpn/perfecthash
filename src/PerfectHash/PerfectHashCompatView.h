/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCompatView.h

Abstract:

    Linux file view length checks when fstatfs is unavailable.

--*/

#pragma once

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static
inline
BOOLEAN
PhCanUseViewLength(
    _In_ INT FileDescriptor,
    _In_ const struct stat *Stat,
    _In_ off_t Offset,
    _In_ SIZE_T Size
    )
{
    PVOID Probe;
    SIZE_T PageSize = (SIZE_T)getpagesize();
    SIZE_T BlockSize = (SIZE_T)Stat->st_blksize;

    //
    // hugetlbfs reports the huge page size as st_blksize and requires
    // aligned offsets.  A file extended by fallocate can have a short
    // logical length.  The file length cannot establish page alignment.
    //

    if (!S_ISREG(Stat->st_mode) || BlockSize <= PageSize ||
        (BlockSize & (BlockSize - 1)) != 0 ||
        Offset % BlockSize != 0 || Size % BlockSize == 0) {
        return TRUE;
    }

    //
    // A regular file on a filesystem such as FUSE can report the same
    // preferred I/O size.  Test a private view at an offset of one base
    // page.  A larger hugetlb page cannot accept this offset.  Never
    // access the probe, which may be beyond EOF, or round an ordinary
    // view up to a guessed size that could unmap an adjacent region.
    //

    Probe = mmap(NULL, PageSize, PROT_NONE, MAP_PRIVATE,
                 FileDescriptor, (off_t)PageSize);
    if (Probe == MAP_FAILED) {
        return FALSE;
    }
    return (munmap(Probe, PageSize) == 0);
}
