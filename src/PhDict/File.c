/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    File.c

Abstract:

    Map immutable dictionaries and publish complete images by replacement.
    Never truncate a file that may back a live dictionary.

--*/

#ifdef _WIN32
#include <windows.h>
#include <wchar.h>
#else
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "PhDictInternal.h"

#define PH_DICT_TEMP_CAPACITY 12

#if defined(_WIN32) || !(defined(__linux__) || defined(PH_DICT_HAVE_MKOSTEMP))
//
// Advance the candidate on every attempt, including the first. An odd
// stride visits the whole 32-bit space. Exclusive creation resolves
// collisions with other processes and leftover files.
//
static
uint32_t
PhDictNextTempId(
    void
    )
{
#ifdef _WIN32
    static volatile LONG Serial;
    uint32_t Next = (uint32_t)InterlockedIncrement(&Serial);
    uint32_t Process = GetCurrentProcessId();
#else
    static atomic_uint Serial;
    uint32_t Next = atomic_fetch_add_explicit(&Serial, 1,
                                              memory_order_relaxed) + 1u;
    uint32_t Process = (uint32_t)getpid();
#endif

    return Process + 0x9e3779b9u * Next;
}
#endif

#ifdef _WIN32

//
// Allocate the destination and optional staging path in a single block.
//

static
_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictWidePath(
    _In_z_ const char *Path,
    _Out_ wchar_t **Name,
    _Out_opt_ wchar_t **Temp
    )
{
    int Count;
    size_t Length;
    size_t Capacity;
    wchar_t *Buffer;

    Count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                Path, -1, NULL, 0);
    if (!Count) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    Length = (size_t)Count;
    if (Length > (SIZE_MAX / sizeof(wchar_t) - PH_DICT_TEMP_CAPACITY) / 2) {
        return PH_DICT_NO_MEMORY;
    }
    Capacity = Temp ? 2 * Length + PH_DICT_TEMP_CAPACITY : Length;
    Buffer = (wchar_t *)malloc(Capacity * sizeof(wchar_t));
    if (!Buffer) {
        return PH_DICT_NO_MEMORY;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, Path, -1,
                            Buffer, Count) != Count) {
        free(Buffer);
        return PH_DICT_INVALID_ARGUMENT;
    }
    if (Temp) {
        *Temp = Buffer + Length;
        memcpy(*Temp, Buffer, Length * sizeof(wchar_t));
    }
    *Name = Buffer;
    return PH_DICT_SUCCESS;
}
#endif

void
PhDictUnmap(
    _In_ const void *Bytes,
    _In_ size_t Size
    )
{
#ifdef _WIN32
    (void)Size;
    UnmapViewOfFile(Bytes);
#else
    munmap((void *)Bytes, Size);
#endif
}

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictOpenFile(
    _In_z_ const char *Path,
    _Outptr_result_nullonfailure_ PPH_DICT *DictPointer
    )
{
    const void *Bytes;
    size_t Size;
    int32_t Status;
#ifdef _WIN32
    wchar_t *Name;
    LARGE_INTEGER Length;
    HANDLE File;
    HANDLE Mapping;
#else
    int File;
    struct stat Info;
#endif

    if (!DictPointer) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    *DictPointer = NULL;
    if (!Path || !*Path) {
        return PH_DICT_INVALID_ARGUMENT;
    }

#ifdef _WIN32
    Status = PhDictWidePath(Path, &Name, NULL);
    if (Status != PH_DICT_SUCCESS) {
        return Status;
    }
    File = CreateFileW(Name, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                       NULL, OPEN_EXISTING, 0, NULL);
    free(Name);
    if (File == INVALID_HANDLE_VALUE) {
        return PH_DICT_IO_ERROR;
    }
    if (GetFileType(File) != FILE_TYPE_DISK ||
        !GetFileSizeEx(File, &Length)) {
        CloseHandle(File);
        return PH_DICT_IO_ERROR;
    }
    if (Length.QuadPart <= 0 || Length.QuadPart > PTRDIFF_MAX) {
        CloseHandle(File);
        return PH_DICT_INVALID_IMAGE;
    }
    Size = (size_t)Length.QuadPart;
    Mapping = CreateFileMappingW(File, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(File);
    if (!Mapping) {
        return PH_DICT_IO_ERROR;
    }
    Bytes = MapViewOfFile(Mapping, FILE_MAP_READ, 0, 0, Size);
    CloseHandle(Mapping);
    if (!Bytes) {
        return PH_DICT_IO_ERROR;
    }
#else
    File = open(Path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (File < 0) {
        return PH_DICT_IO_ERROR;
    }
    if (fstat(File, &Info) || !S_ISREG(Info.st_mode)) {
        close(File);
        return PH_DICT_IO_ERROR;
    }
    if (Info.st_size <= 0 || Info.st_size > PTRDIFF_MAX) {
        close(File);
        return PH_DICT_INVALID_IMAGE;
    }
    Size = (size_t)Info.st_size;
    Bytes = mmap(NULL, Size, PROT_READ, MAP_PRIVATE, File, 0);
    close(File);
    if (Bytes == MAP_FAILED) {
        return PH_DICT_IO_ERROR;
    }
#endif

    Status = PhDictOpenBuffer(Bytes, Size, DictPointer);
    if (Status == PH_DICT_SUCCESS) {
        (*DictPointer)->Mapped = 1;
    } else {
        PhDictUnmap(Bytes, Size);
    }
    return Status;
}

int32_t
PhDictWriteFile(
    _In_ PCPH_DICT Dict,
    _In_z_ const char *Path
    )
{
    const uint8_t *Data;
    size_t Remaining;
    size_t Count;
    int32_t Status;
#ifdef _WIN32
    wchar_t *Name;
    wchar_t *Temp;
    wchar_t *Base;
    DWORD Written;
    HANDLE File;
    unsigned Index;
#else
    struct stat Info;
    const char *Base;
    size_t Length;
    char *Temp;
    int File;
    ssize_t Written;
#endif

    if (!Dict || !Path || !*Path) {
        return PH_DICT_INVALID_ARGUMENT;
    }

#ifdef _WIN32
    Status = PhDictWidePath(Path, &Name, &Temp);
    if (Status != PH_DICT_SUCCESS) {
        return Status;
    }
    //
    // Use a short sibling name even for maximum-length components.
    // Pick a different initial character so we never stage at Path.
    //
    Base = Temp + wcslen(Temp);
    while (Base > Temp && Base[-1] != L'\\' && Base[-1] != L'/') {
        --Base;
    }
    if (Base == Temp && Base[1] == L':') {
        Base += 2;
    }
    *Base = *Base == L'.' ? L'-' : L'.';
    File = INVALID_HANDLE_VALUE;
    for (Index = 0; Index < 64; ++Index) {
        if (swprintf_s(Base + 1, PH_DICT_TEMP_CAPACITY - 1,
                       L"ph%08x", (unsigned)PhDictNextTempId()) < 0) {
            break;
        }
        File = CreateFileW(Temp, GENERIC_WRITE, 0, NULL, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL, NULL);
        if (File != INVALID_HANDLE_VALUE ||
            GetLastError() != ERROR_FILE_EXISTS) {
            break;
        }
    }
    if (File == INVALID_HANDLE_VALUE) {
        free(Name);
        return PH_DICT_IO_ERROR;
    }
#else
    if (lstat(Path, &Info) == 0) {
        if (!S_ISREG(Info.st_mode)) {
            return PH_DICT_IO_ERROR;
        }
    } else if (errno != ENOENT) {
        return PH_DICT_IO_ERROR;
    }
    Base = strrchr(Path, '/');
    Base = Base ? Base + 1 : Path;
    Length = (size_t)(Base - Path);
    if (Length > SIZE_MAX - PH_DICT_TEMP_CAPACITY) {
        return PH_DICT_NO_MEMORY;
    }
    Temp = (char *)malloc(Length + PH_DICT_TEMP_CAPACITY);
    if (!Temp) {
        return PH_DICT_NO_MEMORY;
    }
    memcpy(Temp, Path, Length);
    Temp[Length++] = *Base == '.' ? '-' : '.';
#if defined(__linux__) || defined(PH_DICT_HAVE_MKOSTEMP)
    memcpy(Temp + Length, "phXXXXXX", sizeof("phXXXXXX"));
    File = mkostemp(Temp, O_CLOEXEC);
#else
    {
        unsigned Index;
        int Result;

        // Create and mark close-on-exec atomically, even without mkostemp.
        File = -1;
        for (Index = 0; Index < 64; Index++) {
            Result = snprintf(Temp + Length, PH_DICT_TEMP_CAPACITY - 1,
                              "ph%08x", (unsigned)PhDictNextTempId());
            if (Result < 0 || Result >= PH_DICT_TEMP_CAPACITY - 1) {
                break;
            }
            File = open(Temp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (File >= 0 || errno != EEXIST) {
                break;
            }
        }
    }
#endif
    if (File < 0) {
        free(Temp);
        return PH_DICT_IO_ERROR;
    }
#endif

    Data = Dict->Bytes;
    Remaining = Dict->Size;
    while (Remaining) {
        // Stay below the signed 32-bit request limit on macOS.
        Count = Remaining > (1u << 30) ? (1u << 30) : Remaining;
#ifdef _WIN32
        if (!WriteFile(File, Data, (DWORD)Count, &Written, NULL) || !Written) {
            break;
        }
#else
        Written = write(File, Data, Count);
        if (Written < 0 && errno == EINTR) {
            continue;
        }
        if (Written <= 0) {
            break;
        }
#endif
        Data += Written;
        Remaining -= (size_t)Written;
    }

    Status = PH_DICT_IO_ERROR;
#ifdef _WIN32
    if (CloseHandle(File) && !Remaining &&
        MoveFileExW(Temp, Name, MOVEFILE_REPLACE_EXISTING)) {
        Status = PH_DICT_SUCCESS;
    } else {
        DeleteFileW(Temp);
    }
    free(Name);
#else
    if (!close(File) && !Remaining && !rename(Temp, Path)) {
        Status = PH_DICT_SUCCESS;
    } else {
        unlink(Temp);
    }
    free(Temp);
#endif
    return Status;
}
