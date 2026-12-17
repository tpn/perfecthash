// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "symbols.hpp"
#include <absl/container/flat_hash_map.h>
#include <ankerl/unordered_dense.h>
#include <tsl/robin_map.h>
#include <algorithm>
#include <memory>
#include <utility>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace hft {

// Each case owns exactly one map. Count all allocator rebinds, including
// control and bucket arrays, and exclude released construction scratch.
inline std::size_t retained = 0;

template<class T>
struct Count {
    using value_type = T;
    Count() = default;
    template<class U> Count(const Count<U>&) {}
    template<class U> bool operator==(const Count<U>&) const { return true; }
    template<class U> bool operator!=(const Count<U>&) const { return false; }
    T* allocate(std::size_t n) {
        auto p = std::allocator<T>{}.allocate(n);
        retained += n * sizeof(T);
        return p;
    }
    void deallocate(T* p, std::size_t n) {
        retained -= n * sizeof(T);
        std::allocator<T>{}.deallocate(p, n);
    }
};

using Entry = std::pair<Key, Book>;
using Equal = std::equal_to<Key>;
using Mix = ankerl::unordered_dense::hash<Key>;
using Flat = absl::flat_hash_map<Key, Book, absl::Hash<Key>, Equal,
                                 Count<std::pair<const Key, Book>>>;
using Dense = ankerl::unordered_dense::map<Key, Book, Mix, Equal, Count<Entry>>;
using Robin = tsl::robin_map<Key, Book, Mix, Equal, Count<Entry>>;

template<class Map>
struct Dictionary {
    Map map;
    explicit Dictionary(const Keys& keys) {
        map.reserve(keys.size());
        for (Book i = 0; i < keys.size(); ++i) map.emplace(keys[i], i);
    }
    Book operator()(Key key) const {
        const auto it = map.find(key);
        return it == map.end() ? miss : it->second;
    }
    std::size_t bytes() const { return retained; }
};

struct Sorted {
    std::vector<Entry> entries;
    explicit Sorted(const Keys& keys) {
        entries.reserve(keys.size());
        for (Book i = 0; i < keys.size(); ++i) entries.emplace_back(keys[i], i);
        std::sort(entries.begin(), entries.end());
    }
    Book operator()(Key key) const {
        auto it = std::lower_bound(entries.begin(), entries.end(), key,
                                   [](const Entry& e, Key k) { return e.first < k; });
        return it == entries.end() || it->first != key ? miss : it->second;
    }
    std::size_t bytes() const { return entries.capacity() * sizeof(Entry); }
};

#if defined(__x86_64__)
class Direct {
    Key mask;
    Keys tags;
    std::vector<Book> books;
public:
    explicit Direct(const Keys& keys, bool options)
        : mask(options ? option_mask : equity_mask),
          tags(std::size_t{1} << __builtin_popcountll(mask)), books(tags.size(), miss) {
        for (Book i = 0; i < keys.size(); ++i) {
            const auto slot = extract(keys[i]);
            if (books[slot] != miss) throw std::runtime_error("PEXT collision");
            tags[slot] = keys[i];
            books[slot] = i;
        }
    }
    __attribute__((target("bmi2"))) std::size_t extract(Key key) const {
        return _pext_u64(key, mask);
    }
    __attribute__((target("bmi2"))) Book operator()(Key key) const {
        const auto slot = extract(key);
        return tags[slot] == key ? books[slot] : miss;
    }
    std::size_t bytes() const {
        return tags.capacity() * sizeof(Key) + books.capacity() * sizeof(Book);
    }
};
#endif

} // namespace hft
