/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    File.c

Abstract:

    Read-only file mappings and same-directory atomic publication.

--*/

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <stdlib.h>
#include <string.h>
#include "PhTelemetryInternal.h"

#ifdef _WIN32
static
wchar_t *
PhWidePath(
    _In_z_ const char *Path
    )
{
    int Length;
    wchar_t *Wide;

    Length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                 Path, -1, NULL, 0);
    if (!Length) {
        return NULL;
    }
    Wide = calloc((size_t)Length, sizeof(*Wide));
    if (Wide && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                     Path, -1, Wide, Length)) {
        free(Wide);
        return NULL;
    }
    return Wide;
}
#endif

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhMapFile(
    _In_z_ const char *Path,
    _Out_ const void **Base,
    _Out_ size_t *Size
    )
{
#ifdef _WIN32
    HANDLE File;
    HANDLE Mapping;
    LARGE_INTEGER Length;
    wchar_t *Name;

    Name = PhWidePath(Path);
    if (!Name) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    File = CreateFileW(Name, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                       NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(Name);
    if (File == INVALID_HANDLE_VALUE) {
        return PH_TELEMETRY_IO_ERROR;
    }
    if (!GetFileSizeEx(File, &Length) || Length.QuadPart <= 0 ||
        (uint64_t)Length.QuadPart > SIZE_MAX) {
        CloseHandle(File);
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    *Size = (size_t)Length.QuadPart;
    Mapping = CreateFileMappingW(File, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(File);
    if (!Mapping) {
        return PH_TELEMETRY_IO_ERROR;
    }
    *Base = MapViewOfFile(Mapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(Mapping);
    if (!*Base) {
        return PH_TELEMETRY_IO_ERROR;
    }
#else
    int File;
    struct stat Info;

    File = open(Path, O_RDONLY | O_CLOEXEC);
    if (File < 0) {
        return PH_TELEMETRY_IO_ERROR;
    }
    if (fstat(File, &Info) || !S_ISREG(Info.st_mode) || Info.st_size <= 0 ||
        (uint64_t)Info.st_size > SIZE_MAX) {
        close(File);
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    *Size = (size_t)Info.st_size;
    *Base = mmap(NULL, *Size, PROT_READ, MAP_PRIVATE, File, 0);
    close(File);
    if (*Base == MAP_FAILED) {
        return PH_TELEMETRY_IO_ERROR;
    }
#endif
    return PH_TELEMETRY_SUCCESS;
}

void
PhUnmapFile(
    _In_ const void *Base,
    _In_ size_t Size
    )
{
#ifdef _WIN32
    (void)Size;
    UnmapViewOfFile(Base);
#else
    munmap((void *)Base, Size);
#endif
}

_Success_(return != NULL)
FILE *
PhCreateTemporary(
    _In_z_ const char *Path,
    _Out_ char **Temporary
    )
{
    FILE *File = NULL;
    size_t Size = strlen(Path);
    char *Name;
#ifdef _WIN32
    static volatile LONG Sequence;
    wchar_t *Wide;
#else
    int Descriptor;
#endif

    if (Size > SIZE_MAX - 40) {
        return NULL;
    }
    Size += 40;
    Name = malloc(Size);
    if (!Name) {
        return NULL;
    }
#ifdef _WIN32
    snprintf(Name, Size, "%s.%lu.%lu.tmp", Path, GetCurrentProcessId(),
             (unsigned long)InterlockedIncrement(&Sequence));
    Wide = PhWidePath(Name);
    if (Wide) {
        _wfopen_s(&File, Wide, L"wbx");
        free(Wide);
    }
#else
    snprintf(Name, Size, "%s.XXXXXX", Path);
    Descriptor = mkstemp(Name);
    if (Descriptor >= 0) {
        File = fdopen(Descriptor, "wb");
        if (!File) {
            close(Descriptor);
            unlink(Name);
        }
    }
#endif
    if (!File) {
        free(Name);
        return NULL;
    }
    *Temporary = Name;
    return File;
}

int32_t
PhPublishFile(
    _In_ FILE *File,
    _In_ char *Temporary,
    _In_z_ const char *Path,
    _In_ int Success
    )
{
#ifdef _WIN32
    wchar_t *Name = PhWidePath(Path);
    wchar_t *Stage = PhWidePath(Temporary);
#endif

    if (fclose(File)) {
        Success = 0;
    }
#ifdef _WIN32
    Success = Success && Name && Stage &&
              MoveFileExW(Stage, Name, MOVEFILE_REPLACE_EXISTING);
    if (!Success && Stage) {
        DeleteFileW(Stage);
    }
    free(Stage);
    free(Name);
#else
    Success = Success && !rename(Temporary, Path);
    if (!Success) {
        unlink(Temporary);
    }
#endif
    free(Temporary);
    return Success ? PH_TELEMETRY_SUCCESS : PH_TELEMETRY_IO_ERROR;
}
