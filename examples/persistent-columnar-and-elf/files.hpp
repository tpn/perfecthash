// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "index.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace persistent {

struct Mapping {
    const uint8_t *Data;
    int Fd;
    size_t Size;

    explicit Mapping(const char *Name)
    {
        Fd = open(Name, O_RDONLY | O_CLOEXEC);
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
    }

    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
    ~Mapping()
    {
        munmap(const_cast<uint8_t *>(Data), Size);
        close(Fd);
    }
};

template<class T>
std::vector<T> Load(const char *Name)
{
    CheckHost();
    Mapping File(Name);
    Require(File.Size % sizeof(T) == 0, "Partial array element");
    std::vector<T> Values(File.Size / sizeof(T));
    std::memcpy(Values.data(), File.Data, File.Size);
    return Values;
}

template<class T>
void Save(const char *Name, const std::vector<T> &Values)
{
    // Never truncate a file that might already be mapped.
    const int Fd = open(Name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    Require(Fd >= 0, "Expected an unused output path");
    auto *Data = reinterpret_cast<const uint8_t *>(Values.data());
    size_t Remaining = sizeof(T) * Values.size();
    while (Remaining) {
        const auto Written = write(Fd, Data, Remaining);
        if (Written <= 0) {
            break;
        }
        Data += Written;
        Remaining -= Written;
    }
    const int Status = close(Fd);
    Require(!Status && !Remaining, "Incomplete output. Discard the file.");
}

} // namespace persistent
