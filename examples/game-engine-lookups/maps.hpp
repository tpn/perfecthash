// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "shader.hpp"
#include <memory>
#include <stdexcept>
#include <unordered_map>
#ifdef GAME_ABSL
#include <absl/container/flat_hash_map.h>
#endif

namespace game {

// Count the map's live allocations, including control bytes or buckets.
template<class T>
struct CountingAllocator {
    using value_type = T;
    size_t *Bytes;

    explicit CountingAllocator(size_t *Count) : Bytes(Count) {}

    template<class U>
    CountingAllocator(const CountingAllocator<U> &Other) : Bytes(Other.Bytes) {}

    T *allocate(size_t N)
    {
        auto *P = std::allocator<T>{}.allocate(N);
        *Bytes += N * sizeof(T);
        return P;
    }

    void deallocate(T *P, size_t N)
    {
        *Bytes -= N * sizeof(T);
        std::allocator<T>{}.deallocate(P, N);
    }

    template<class U>
    bool operator==(const CountingAllocator<U> &Other) const
    {
        return Bytes == Other.Bytes;
    }

    template<class U>
    bool operator!=(const CountingAllocator<U> &Other) const
    {
        return !(*this == Other);
    }
};

struct ShaderEqual {
    bool operator()(PH_KEY128 A, PH_KEY128 B) const
    {
        return A.Low == B.Low && A.High == B.High;
    }
};

struct ShaderHash {
    size_t operator()(PH_KEY128 K) const
    {
        return static_cast<size_t>(PhFoldKey128(K, 0x9e3779b97f4a7c15ULL));
    }
};

template<class K>
using Alloc = CountingAllocator<std::pair<const K, Value>>;
using Standard = std::unordered_map<Key, Value, std::hash<Key>,
                                    std::equal_to<Key>, Alloc<Key>>;
using WideStandard = std::unordered_map<PH_KEY128, Value, ShaderHash,
                                        ShaderEqual, Alloc<PH_KEY128>>;
#ifdef GAME_ABSL
using Flat = absl::flat_hash_map<Key, Value, absl::Hash<Key>,
                                std::equal_to<Key>, Alloc<Key>>;
using WideFlat = absl::flat_hash_map<PH_KEY128, Value, ShaderHash,
                                    ShaderEqual, Alloc<PH_KEY128>>;
#endif

template<class Map>
struct Dictionary {
    size_t Bytes = 0;
    Map Entries;

    Dictionary(const Dictionary &) = delete;
    template<class Input>
    explicit Dictionary(const Input &Data)
        : Entries(typename Map::allocator_type(&Bytes))
    {
        Entries.reserve(Data.Keys.size());
        for (size_t I = 0; I < Data.Keys.size(); ++I) {
            if (!Entries.emplace(Data.Keys[I], Data.Payloads[I]).second) {
                throw std::runtime_error("duplicate input");
            }
        }
    }

    Value Find(typename Map::key_type Input) const
    {
        auto It = Entries.find(Input);
        return It == Entries.end() ? MissingValue : It->second;
    }
};

} // namespace game
