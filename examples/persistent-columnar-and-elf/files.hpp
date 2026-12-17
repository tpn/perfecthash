// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "index.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <filesystem>
#include <string>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <vector>

namespace persistent {

#ifdef _WIN32
// The Python publisher's staging files can exceed MAX_PATH even when
// both final names fit. Extended paths require absolute backslash names.
inline std::wstring NativePath(const char *Name)
{
    const std::filesystem::path Input(Name);
    const auto &Text = Input.native();
    if (Text.rfind(LR"(\\?\)", 0) == 0 || Text.rfind(LR"(\\.\)", 0) == 0) {
        return Text;
    }
    auto Full = std::filesystem::absolute(Input).lexically_normal();
    const auto &Path = Full.make_preferred().native();
    if (Path.size() < MAX_PATH && Text.size() < MAX_PATH) {
        return Text;
    }
    if (Path.rfind(LR"(\\)", 0) == 0) {
        return LR"(\\?\UNC\)" + Path.substr(2);
    }
    return LR"(\\?\)" + Path;
}
#endif

struct Mapping {
    const uint8_t *Data;
#ifndef _WIN32
    int Fd;
#endif
    size_t Size;

    explicit Mapping(const char *Name)
    {
#ifdef _WIN32
        const auto File = CreateFileW(NativePath(Name).c_str(), GENERIC_READ,
                                      FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                      0, nullptr);
        Require(File != INVALID_HANDLE_VALUE, "Cannot open input");
        LARGE_INTEGER Length{};
        if (GetFileType(File) != FILE_TYPE_DISK ||
            !GetFileSizeEx(File, &Length) || Length.QuadPart <= 0) {
            CloseHandle(File);
            throw std::runtime_error("Expected a nonempty file");
        }
        Size = size_t(Length.QuadPart);
        const auto Section = CreateFileMappingA(File, nullptr, PAGE_READONLY,
                                                0, 0, nullptr);
        CloseHandle(File);
        Require(Section != nullptr, "Cannot create file mapping");
        Data = static_cast<const uint8_t *>(
            MapViewOfFile(Section, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(Section);
        Require(Data != nullptr, "Cannot map file");
#else
        Fd = open(Name, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        Require(Fd >= 0, "Cannot open input");
        struct stat Info{};
        if (fstat(Fd, &Info) || !S_ISREG(Info.st_mode) || Info.st_size <= 0) {
            close(Fd);
            throw std::runtime_error("Expected a nonempty file");
        }
        Size = size_t(Info.st_size);
        auto *Address = mmap(nullptr, Size, PROT_READ, MAP_PRIVATE, Fd, 0);
        if (Address == MAP_FAILED) {
            close(Fd);
            throw std::runtime_error("Cannot map file");
        }
        Data = static_cast<const uint8_t *>(Address);
#endif
    }

#ifndef _WIN32
    void CloseDescriptor() noexcept
    {
        if (Fd >= 0) {
            close(Fd);
            Fd = -1;
        }
    }
#endif

    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
    ~Mapping()
    {
#ifdef _WIN32
        UnmapViewOfFile(Data);
#else
        munmap(const_cast<uint8_t *>(Data), Size);
        CloseDescriptor();
#endif
    }
};

template<class T>
std::vector<T> Load(const char *Name, size_t Limit = SIZE_MAX)
{
    CheckHost();
    Mapping File(Name);
    Require(File.Size % sizeof(T) == 0, "Partial array element");
    const size_t Count = File.Size / sizeof(T);
    Require(Count <= Limit, "Too many array elements");
    std::vector<T> Values(Count);
    std::memcpy(Values.data(), File.Data, File.Size);
    return Values;
}

// Keep each request below the signed 32-bit limit on macOS.
constexpr uint32_t WriteSize(size_t Remaining)
{
    constexpr uint32_t Limit = 1u << 30;
    return Remaining > Limit ? Limit : static_cast<uint32_t>(Remaining);
}

template<class Sink>
bool WriteAll(const uint8_t *Data, size_t Remaining, Sink Put)
{
    while (Remaining) {
        const auto Chunk = WriteSize(Remaining);
        const auto Written = Put(Data, Chunk);
#ifndef _WIN32
        if (Written < 0 && errno == EINTR) {
            continue;
        }
#endif
        if (Written <= 0 || size_t(Written) > Chunk) {
            return false;
        }
        Data += Written;
        Remaining -= Written;
    }
    return true;
}

template<class T>
void Save(const char *Name, const std::vector<T> &Values)
{
    // Never truncate a file that might already be mapped.
#ifdef _WIN32
    const auto File = CreateFileW(NativePath(Name).c_str(), GENERIC_WRITE,
                                  0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL,
                                  nullptr);
    Require(File != INVALID_HANDLE_VALUE, "Expected an unused output path");
    const auto Put = [File](const uint8_t *Data, uint32_t Chunk) {
        DWORD Written = 0;
        return WriteFile(File, Data, Chunk, &Written, nullptr) ? Written : 0UL;
    };
#else
    const int Fd = open(Name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    Require(Fd >= 0, "Expected an unused output path");
    const auto Put = [Fd](const uint8_t *Data, uint32_t Chunk) {
        return write(Fd, Data, Chunk);
    };
#endif
    const auto *Data = reinterpret_cast<const uint8_t *>(Values.data());
    const bool Complete = WriteAll(Data, sizeof(T) * Values.size(), Put);
#ifdef _WIN32
    const int Status = !CloseHandle(File);
#else
    const int Status = close(Fd);
#endif
    Require(!Status && Complete, "Incomplete output. Discard the file.");
}

} // namespace persistent
