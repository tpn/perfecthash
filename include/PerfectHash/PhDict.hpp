/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhDict.hpp

Abstract:

    C++17 move-only dictionary handle and borrowed image span.

--*/

#pragma once

#include <PerfectHash/PhDict.h>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace perfect_hash {

class PhDict {
public:
    struct Span {
        const uint8_t *Data;
        size_t Size;
    };

    class Error : public std::runtime_error {
    public:
        explicit Error(int32_t Code)
            : std::runtime_error("PhDict operation failed"), Status(Code) {}
        const int32_t Status;
    };

    static constexpr uint32_t Miss = PH_DICT_MISS;

    template<class Key>
    static PhDict Build(const Key *Keys, size_t Count,
                        uint32_t Layout = PH_DICT_LAYOUT_SPLIT,
                        const uint32_t *Rows = nullptr)
    {
        PH_DICT *Dict;
        if constexpr (std::is_same_v<Key, uint32_t>) {
            Check(PhDictBuild32(Keys, Rows, Count, Layout, &Dict));
        } else {
            static_assert(std::is_same_v<Key, uint64_t>,
                          "Use uint32_t or uint64_t keys");
            Check(PhDictBuild64(Keys, Rows, Count, Layout, &Dict));
        }
        return PhDict(Dict);
    }

    // Borrows the span. Keep it immutable and alive until destruction.
    static PhDict OpenBuffer(const void *Data, size_t Size)
    {
        PH_DICT *Dict;
        Check(PhDictOpenBuffer(Data, Size, &Dict));
        return PhDict(Dict);
    }

    static PhDict OpenBuffer(Span Image)
    {
        return OpenBuffer(Image.Data, Image.Size);
    }

    static PhDict OpenFile(const char *Path)
    {
        PH_DICT *Dict;
        Check(PhDictOpenFile(Path, &Dict));
        return PhDict(Dict);
    }

    void WriteFile(const char *Path) const
    {
        Check(PhDictWriteFile(Get(), Path));
    }

    bool Compile() noexcept { return PhDictCompile(Get()) == PH_DICT_SUCCESS; }
    PH_DICT *Get() const noexcept { return Handle.get(); }

    Span Bytes() const noexcept
    {
        Span Image;
        Image.Data = static_cast<const uint8_t *>(PhDictBytes(Get(), &Image.Size));
        return Image;
    }

    uint32_t Find(uint32_t Key) const noexcept { return PhDictFind32(Get(), Key); }
    uint32_t Find(uint64_t Key) const noexcept { return PhDictFind64(Get(), Key); }

    void FindBatch(const uint32_t *Keys, size_t Count, uint32_t *Rows) const
    {
        Check(PhDictFindBatch32(Get(), Keys, Count, Rows));
    }

    void FindBatch(const uint64_t *Keys, size_t Count, uint32_t *Rows) const
    {
        Check(PhDictFindBatch64(Get(), Keys, Count, Rows));
    }

private:
    explicit PhDict(PH_DICT *Dict) noexcept : Handle(Dict, PhDictClose) {}
    std::unique_ptr<PH_DICT, decltype(&PhDictClose)> Handle;

    static void Check(int32_t Status)
    {
        if (Status != PH_DICT_SUCCESS) {
            throw Error(Status);
        }
    }
};

} // namespace perfect_hash
