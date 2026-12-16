// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "workload.hpp"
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

using Alloc = CountingAllocator<std::pair<const Key, Value>>;
using Standard = std::unordered_map<Key, Value, std::hash<Key>,
                                    std::equal_to<Key>, Alloc>;
#ifdef GAME_ABSL
using Flat = absl::flat_hash_map<Key, Value, absl::Hash<Key>,
                                std::equal_to<Key>, Alloc>;
#endif

template<class Map>
struct Dictionary {
    size_t Bytes = 0;
    Map Entries;

    Dictionary(const Dictionary &) = delete;
    explicit Dictionary(const Workload &Data) : Entries(Alloc(&Bytes))
    {
        Entries.reserve(Data.Keys.size());
        for (size_t I = 0; I < Data.Keys.size(); ++I) {
            if (!Entries.emplace(Data.Keys[I], Data.Payloads[I]).second) {
                throw std::runtime_error("duplicate input");
            }
        }
    }

    Value Find(Key Input) const
    {
        auto It = Entries.find(Input);
        return It == Entries.end() ? Miss : It->second;
    }
};

} // namespace game
