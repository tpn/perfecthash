// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "fixture.cuh"

namespace bench {

constexpr unsigned threads = 128;
enum class Mode { Direct, Packed, Split, Tag16, IndexOnly, Direct23 };

// Stretch the slot range uniformly across the available sectors. The
// fraction is a Q0.32 value, calculated once on the host for each layout.
struct Stride {
    Book whole, fraction;

    Stride(size_t n, size_t capacity) {
        const Key step = ((Key(capacity - 1) << 32) + n - 2) / (n - 1);
        whole = Book(step >> 32);
        fraction = Book(step);
    }
    __host__ __device__ Book operator()(Book slot) const {
        return slot * whole + Book((Key(slot) * fraction) >> 32);
    }
};

// Grid-specific 23-bit projection from the option fixture.
__host__ __device__ inline Book direct23(Key key) {
    return Book(((key >> 44) & 4095) << 11) | Book(((key >> 28) & 15) << 7) |
           Book(((key >> 27) & 1) << 6) | Book((key >> 3) & 63);
}

struct Tables {
    Index index;
    const ulonglong2* entries;
    const Key* ordered;
    const Book* payload;
    const uint16_t* tags;
    Stride stride;
};

__device__ inline ulonglong2 load_pair(const ulonglong2* ptr) {
    ulonglong2 pair;
    asm("ld.global.v2.u64 {%0, %1}, [%2];"
        : "=l"(pair.x), "=l"(pair.y) : "l"(ptr) : "memory");
    return pair;
}

template<Mode M, unsigned Items, bool Matched>
__global__ void lookup(Tables table, const Key* probes, const ulonglong2* pairs,
                       Book count, Book* results, Key* checked) {
    const Book base = blockIdx.x * blockDim.x * Items + threadIdx.x;
    Key keys[Items]{};
    Book slots[Items]{};
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        const Book i = base + j * blockDim.x;
        if (i < count) {
            if constexpr (Matched) {
                const auto pair = load_pair(pairs + i);
                // Consume both halves even in the pilot variants. Otherwise
                // the compiler can narrow their probe loads to 64 bits.
                keys[j] = pair.x ^ pair.y;
                if constexpr (M == Mode::Direct) {
                    slots[j] = Book(pair.y);
                }
            } else {
                keys[j] = probes[i];
            }
        }
    }
    if constexpr (M != Mode::Direct && M != Mode::Direct23) {
        table.index.lookup_tile<Items>(keys, slots);
    }
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        const Book i = base + j * blockDim.x;
        if (i >= count) {
            continue;
        }
        const Key key = keys[j];
        const Book slot = M == Mode::Direct23 ? direct23(key) : slots[j];
        Book book = miss;
        if constexpr (M == Mode::IndexOnly) {
            book = slot;
        } else if constexpr (M == Mode::Split) {
            if (table.ordered[slot] == key) {
                // Keep the payload load conditional on the full key.
                asm volatile("ld.global.u32 %0, [%1];" : "=r"(book)
                    : "l"(table.payload + table.stride(slot)) : "memory");
            }
        } else {
            if (M != Mode::Tag16 || table.tags[slot] == tag(key)) {
                const Book pos = Matched ? table.stride(slot) : slot;
                const auto entry = load_pair(table.entries + pos);
                if (entry.x == key) {
                    book = Book(entry.y);
                }
            }
        }
        if constexpr (Matched) {
            checked[i] = (Key(slot) << 32) | book;
        } else {
            results[i] = book;
        }
    }
}

template<class T>
uint64_t verify(const std::vector<T>& actual, const Fixture& f, bool index_only = false) {
    uint64_t digest = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const Book value = index_only ? f.slots[i] : f.expected[i];
        const Key reference = sizeof(T) == 8 ? (Key(f.slots[i]) << 32) | value : value;
        if (actual[i] != reference) {
            throw std::runtime_error("incorrect lookup at " + std::to_string(i));
        }
        digest = digest * 31 + actual[i];
    }
    return digest;
}

struct Workload {
    const Options& opt;
    const Fixture& f;
    cudaStream_t stream;
    Buffer<uint8_t> image;
    Buffer<Key> probes;
    Buffer<Book> results;
    Index index{};
    cudaDeviceProp prop{};
    bool can_persist = false;
    bool active = false;

    Workload(const Options& options, const Fixture& data, cudaStream_t s)
        : opt(options), f(data), stream(s), image(f.image, s),
          probes(f.probes, s), results(f.probes.size()) {
        if (!Index::make(index, f.descriptor, image.data())) {
            throw std::runtime_error("device index");
        }
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        can_persist = prop.persistingL2CacheMaxSize && prop.accessPolicyMaxWindowSize;
        std::cerr << prop.name << " L2=" << prop.l2CacheSize
                  << " max_persist=" << prop.persistingL2CacheMaxSize
                  << " max_window=" << prop.accessPolicyMaxWindowSize
                  << " parts=" << index.NumParts
                  << " buckets_per_part=" << index.BucketsPerPart
                  << " slots_per_part=" << index.SlotsPerPart
                  << " pilots=" << size_t(index.NumParts) * index.BucketsPerPart
                  << " remaps=" << f.descriptor.RemapCount << " seed=" << index.Seed << '\n';
    }

    // A runtime can advertise nonzero limits yet reject policy changes.
    // Once a window is live, any failure to reset it must stop the run.
    bool policy(cudaError_t rc) const {
        if (!active && (rc == cudaErrorNotSupported || rc == cudaErrorUnsupportedLimit)) {
            const auto last = cudaGetLastError();
            if (last != rc) {
                CUDA_CHECK(last);
            }
            return false;
        }
        check_cuda(rc, "configure persisting L2");
        return true;
    }

    void reset() {
        if (can_persist) {
            cudaStreamAttrValue disabled{};
            can_persist = policy(cudaStreamSetAttribute(
                stream, cudaStreamAttributeAccessPolicyWindow, &disabled)) &&
                policy(cudaCtxResetPersistingL2Cache()) &&
                policy(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
            active = false;
        }
    }

    bool persist() {
        const size_t bytes = f.image.size();
        constexpr auto limit = cudaLimitPersistingL2CacheSize;
        if (!can_persist || bytes > size_t(prop.persistingL2CacheMaxSize) ||
            bytes > size_t(prop.accessPolicyMaxWindowSize) ||
            !policy(cudaDeviceSetLimit(limit, bytes))) {
            return false;
        }
        size_t reserved = 0;
        cudaStreamAttrValue attr{};
        auto& w = attr.accessPolicyWindow;
        w.base_ptr = image.data();
        w.num_bytes = bytes;
        w.hitRatio = 1;
        w.hitProp = cudaAccessPropertyPersisting;
        w.missProp = cudaAccessPropertyNormal;
        active = policy(cudaDeviceGetLimit(&reserved, limit)) && reserved >= bytes &&
            policy(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow,
                                          &attr));
        std::cerr << "reserved=" << reserved << " window=" << bytes << '\n';
        if (!active) {
            CUDA_CHECK(cudaDeviceSetLimit(limit, 0));
        }
        return active;
    }

    bool want(const std::string& method, const std::string& group) const {
        return opt.method == "all" || opt.method == method || opt.method == group;
    }

    template<Mode M, unsigned Items, bool Matched = false>
    void run(const std::string& name, const std::string& group, bool pin = false) {
        const bool baseline = opt.method == "probes" && name == "packed";
        if ((!want(name, group) && !baseline) || (opt.items && Items != opt.items)) {
            return;
        }
        const size_t n = opt.n, count = f.probes.size();
        constexpr bool direct = M == Mode::Direct, grid = M == Mode::Direct23;
        constexpr bool split = M == Mode::Split, tagged = M == Mode::Tag16;
        constexpr bool only = M == Mode::IndexOnly;
        const auto round32 = [](size_t x) { return (x + 31) & ~size_t(31); };
        const size_t index_bytes = round32(f.image.size());
        const size_t budget = index_bytes + round32(16 * n) + round32(2 * n);
        const size_t available = budget - (direct ? 0 : index_bytes) -
            (split ? round32(8 * n) : tagged ? round32(2 * n) : 0);
        const size_t capacity = grid ? (1u << 23) :
            Matched ? available / (split ? 4 : 16) : n;
        const Stride stride(n, capacity);
        const size_t bytes = Matched ? budget : grid ? 16 * capacity :
            f.image.size() + (only ? 0 : n * (tagged ? 18 : 16));

        reset();
        if ((grid && (opt.equities || n > 1500000)) || (pin && !persist())) {
            reset();
            report(name, Items, count, -1, 0, 0, 0);
            return;
        }
        std::vector<ulonglong2> pairs(Matched ? count : 1);
        if constexpr (Matched) {
            for (size_t i = 0; i < count; ++i) {
                pairs[i] = make_ulonglong2(f.probes[i] ^ f.slots[i], f.slots[i]);
            }
        }
        std::vector<ulonglong2> entries(split || only ? 1 : capacity, {0, miss});
        std::vector<Book> payload(split ? capacity : 1);
        std::vector<uint16_t> tags(tagged ? n : 1);
        for (Book slot = 0; slot < n && !only; ++slot) {
            const Key key = f.ordered[slot];
            if constexpr (split) {
                payload[stride(slot)] = f.payload[slot];
            } else {
                auto& e = entries[grid ? direct23(key) : stride(slot)];
                if (e.y != miss) {
                    throw std::runtime_error("layout collision");
                }
                e = make_ulonglong2(key, f.payload[slot]);
            }
            if constexpr (tagged) {
                tags[slot] = tag(key);
            }
        }

        Buffer<ulonglong2> input(pairs, stream), packed(entries, stream);
        Buffer<Book> books(payload, stream);
        Buffer<Key> ordered(split ? n : 1), checked(Matched ? count : 1);
        Buffer<uint16_t> filters(tags, stream);
        if constexpr (split) {
            CUDA_CHECK(cudaMemcpyAsync(ordered.data(), f.ordered.data(),
                                       n * sizeof(Key), cudaMemcpyHostToDevice, stream));
        }
        const Tables t{index, packed.data(), ordered.data(), books.data(),
                       filters.data(), stride};
        const unsigned blocks = unsigned((count + threads * Items - 1) / (threads * Items));
        // A stale result from another method must fail the oracle.
        if constexpr (Matched) {
            CUDA_CHECK(cudaMemsetAsync(checked.data(), 0xaa, count * sizeof(Key), stream));
        } else {
            CUDA_CHECK(cudaMemsetAsync(results.data(), 0xaa, count * sizeof(Book), stream));
        }
        const double ms = measure(opt.repeats, [&] {
            lookup<M, Items, Matched><<<blocks, threads, 0, stream>>>(
                t, probes.data(), input.data(), Book(count), results.data(), checked.data());
        }, stream);
        reset();
        const auto digest = Matched ? verify(checked.read(), f) : verify(results.read(), f, only);
        report(name, Items, count, ms, 0, bytes, digest);
    }

    template<unsigned Items>
    void tile() {
        run<Mode::Direct, Items, true>("hop1", "hops");
        run<Mode::Packed, Items, true>("hop2", "hops");
        run<Mode::Split, Items, true>("hop3", "hops");
        run<Mode::Tag16, Items, true>("hop-tag16", "hops");
        run<Mode::Packed, Items>("packed", "cache");
        run<Mode::Packed, Items>("persist", "cache", true);
        run<Mode::IndexOnly, Items>("index", "cache");
        run<Mode::IndexOnly, Items>("index-persist", "cache", true);
        run<Mode::Tag16, Items>("tag16", "probes");
        run<Mode::Direct23, Items>("direct23-grid", "probes");
    }
};

} // namespace bench
