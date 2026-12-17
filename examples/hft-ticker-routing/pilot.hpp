// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "router.hpp"
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <array>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace hft {

constexpr std::size_t packet_size = 8;

inline void prefetch(const void* address) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(address, 0, 3);
#elif defined(_MSC_VER) && defined(_M_X64)
    _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T0);
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __prefetch(address);
#else
    (void)address;
#endif
}

// Own the SDK snapshot. static_mphf_ref::make is ordinary C++ and checks
// the descriptor ABI, dimensions, key width, alignment and packing.
class PilotIndex {
    using View = perfecthash::cuda::static_mphf_ref<Key>;
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
        image{nullptr, PhOnlineJitFreeCudaTableData};
    View view{};
    std::size_t bytes = 0;

    Book remap(std::size_t i) const {
        const auto* p = static_cast<const unsigned char*>(image.get()) + 4 * i;
        return Book(p[0]) | (Book(p[1]) << 8) | (Book(p[2]) << 16) |
               (Book(p[3]) << 24);
    }

    static Book scale(Book x, Book n) {
        return Book((Key(x) * n) >> 32);
    }

    static Key fold(Key x, Key y) {
#if defined(_MSC_VER) && defined(_M_X64)
        Key high;
        const Key low = _umul128(x, y, &high);
        return low ^ high;
#elif defined(_MSC_VER) && defined(_M_ARM64)
        return (x * y) ^ __umulh(x, y);
#else
        const auto product = static_cast<unsigned __int128>(x) * y;
        return Key(product) ^ Key(product >> 64);
#endif
    }

public:
    explicit PilotIndex(const Solved& table, std::size_t count) {
        PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d{};
        d.SizeOfStruct = sizeof(d);
        check(PhOnlineJitGetCudaTableDescriptor(table.handle(), &d), "descriptor");
        void* data = nullptr;
        std::size_t elements;
        std::uint32_t width;
        check(PhOnlineJitGetCudaTableData(table.handle(), &data, &bytes,
                                          &width, &elements), "export");
        image.reset(data);
        if (d.Info.NumberOfKeys != count || width != 1 || elements != bytes ||
            d.TableDataSizeInBytes != bytes || !View::make(view, d, data)) {
            throw std::runtime_error("invalid CompactPilot image");
        }
        // After validation every slot, including a miss, is safe to prefetch.
        for (std::uint32_t i = 0; i < d.RemapCount; ++i) {
            if (remap(i) >= count) throw std::runtime_error("invalid remap");
        }
    }

    std::size_t index_bytes() const { return bytes; }

    Book index(Key key) const { return resolve(locate(key)); }

private:
    template<class> friend class InlinePilot;

    struct Probe {
        Key hash;
        std::size_t bucket;
        Book part;
    };

    // Scalar equivalent of static_mphf_ref::lookup_tile. Split the two
    // address calculations so packets can overlap independent reads.
    Probe locate(Key key) const {
        Key x = key ^ view.Seed;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= x >> 31;
        const Key product = (x >> 32) * view.NumParts;
        const Book part = Book(product >> 32);
        const Book r = Book(product);
        const Book square = scale(r, r);
        const Book skew = square - (square >> 2) + (r >> 2);
        return {x, std::size_t(part) * view.BucketsPerPart +
                   scale(skew, view.BucketsPerPart), part};
    }

    void hint(Probe p) const { prefetch(view.Pilots + p.bucket); }

    Book resolve(Probe p) const {
        Key c = (Key(view.Pilots[p.bucket]) + 1) * 0x9e3779b97f4a7c15ULL;
        c = ((c ^ (c >> 30)) * 0xbf58476d1ce4e5b9ULL) | 1;
        const Key v = fold(p.hash ^ c, c);
        const Book mix = Book(v) ^ Book(v >> 32);
        const Key slot = Key(p.part) * view.SlotsPerPart +
                         scale(mix, view.SlotsPerPart);
        return slot < view.Count ? Book(slot) : remap(slot - view.Count);
    }
};

struct PackedSlots {
    struct alignas(16) Entry {
        Key key = 0;
        Book book = miss;
    };
    std::vector<Entry> entries;
    explicit PackedSlots(std::size_t n) : entries(n) {}
    Book get(Book i, Key key) const {
        return entries[i].key == key ? entries[i].book : miss;
    }
    void put(Book i, Key key, Book book) {
        if (entries[i].book != miss) throw std::runtime_error("collision");
        entries[i] = {key, book};
    }
    void hint(Book i) const { prefetch(&entries[i]); }
    std::size_t bytes() const { return entries.capacity() * sizeof(Entry); }
};

struct SplitSlots {
    Keys tags;
    std::vector<Book> books;
    explicit SplitSlots(std::size_t n) : tags(n), books(n, miss) {}
    void hint(Book i) const {
        prefetch(&tags[i]);
        prefetch(&books[i]);
    }
    Book get(Book i, Key key) const { return tags[i] == key ? books[i] : miss; }
    void put(Book i, Key key, Book book) {
        if (books[i] != miss) throw std::runtime_error("collision");
        tags[i] = key;
        books[i] = book;
    }
    std::size_t bytes() const {
        return tags.capacity() * sizeof(Key) + books.capacity() * sizeof(Book);
    }
};

template<class Storage>
class InlinePilot {
    PilotIndex table;
    Storage slots;

public:
    explicit InlinePilot(const Keys& keys)
        : InlinePilot(keys, Solved(keys, true, true)) {}

    InlinePilot(const Keys& keys, const Solved& solver)
        : table(solver, keys.size()), slots(keys.size()) {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            slots.put(index(keys[i]), keys[i], Book(i));
        }
    }

    Book index(Key key) const { return table.index(key); }
    Book operator()(Key key) const { return slots.get(index(key), key); }
    std::size_t index_bytes() const { return table.index_bytes(); }
    std::size_t bytes() const { return index_bytes() + slots.bytes(); }

    void packet(const Key* keys, Book* out, std::size_t n) const {
        if (n > packet_size) throw std::invalid_argument("oversized packet");
        std::array<PilotIndex::Probe, packet_size> probes;
        std::array<Book, packet_size> ids;
        for (std::size_t i = 0; i < n; ++i) {
            probes[i] = table.locate(keys[i]);
            table.hint(probes[i]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            ids[i] = table.resolve(probes[i]);
            slots.hint(ids[i]);
        }
        for (std::size_t i = 0; i < n; ++i) out[i] = slots.get(ids[i], keys[i]);
    }
};

} // namespace hft
