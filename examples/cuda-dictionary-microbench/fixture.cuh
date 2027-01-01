// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common.cuh"
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <random>

namespace bench {

using Key = uint64_t;
using Book = uint32_t;
using Index = perfecthash::cuda::static_mphf_ref<Key>;
constexpr Book miss = UINT32_MAX;

struct Options {
    std::string method = "all";
    unsigned n = 16384, queries = 262144, repeats = 5, items = 0, percent = 0;
    bool zipf = false, equities = false, check = false;
};

__host__ __device__ inline uint16_t tag(Key key) {
    return uint16_t(((key ^ (key >> 31)) * 0xa0761d6478bd642fULL) >> 48);
}

// Same directory order as hft-ticker-routing. The OSI ladder can extend
// the sequence of three-letter roots beyond the reference 1,500.
inline Key symbol(Book book, bool equities) {
    if (equities) {
        Key key = 0x2020202000000000ULL;
        unsigned code = book * 7919 % 456976;
        for (unsigned i = 0; i < 4; ++i, code /= 26) {
            key |= Key('A' + code % 26) << (8 * i);
        }
        return key;
    }
    unsigned id = 0, root = book / 1000;
    for (unsigned i = 0; i < 3; ++i, root /= 26) {
        id = id * 27 + 1 + root % 26;
    }
    // 2027-01-15, then nine weekly expiries. Days since 2000-01-01.
    const unsigned days = 27 * 365 + 7 + 14 + (book / 100 % 10) * 7;
    return (Key(id) << 44) | (Key(days) << 28) | (Key(book & 1) << 27) |
           ((50 + book / 2 % 50) * 1000);
}

inline void require_ok(int32_t rc, const char* op) {
    if (rc < 0) {
        throw std::runtime_error(std::string(op) + " failed " + std::to_string(rc));
    }
}

struct Fixture {
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        context{nullptr, PhOnlineJitClose};
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table{nullptr, PhOnlineJitReleaseTable};
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR descriptor{};
    std::vector<uint8_t> image;
    std::vector<Key> keys, ordered, probes;
    std::vector<Book> payload, expected, slots;

    Book index(Key key) const {
        Book slot;
        require_ok(PhOnlineJitIndex64(table.get(), key, &slot), "index");
        if (slot >= keys.size()) {
            throw std::runtime_error("slot out of range");
        }
        return slot;
    }

    explicit Fixture(const Options& o)
        : keys(o.n), ordered(o.n), payload(o.n, miss) {
        for (Book i = 0; i < o.n; ++i) {
            keys[i] = symbol(i, o.equities);
        }
        const char* solver = std::getenv("PERFECT_HASH_PILOT_CUDA");
        if (solver && std::string(solver) == "1") {
            throw std::runtime_error("CPU fixture requires PERFECT_HASH_PILOT_CUDA=0");
        }
        if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
            throw std::runtime_error("PerfectHash OnlineJit ABI mismatch");
        }
        PH_ONLINE_JIT_CONTEXT* ctx = nullptr;
        require_ok(PhOnlineJitOpen(&ctx), "open");
        context.reset(ctx);
        require_ok(PhOnlineJitSetMaxConcurrency(ctx, 1), "concurrency");
        require_ok(PhOnlineJitSetDeterministicRngSeed(ctx, 123, 1), "seed");
        PH_ONLINE_JIT_TABLE* t = nullptr;
        PH_ONLINE_JIT_CREATE_FLAGS flags{};
        flags.CompactPilot = 1;
        require_ok(PhOnlineJitCreateTable64Ex(ctx, PhOnlineJitHashMultiplyShiftR,
            keys.data(), keys.size(), &flags, &t), "solve");
        table.reset(t);
        descriptor.SizeOfStruct = sizeof(descriptor);
        require_ok(PhOnlineJitGetCudaTableDescriptor(t, &descriptor), "descriptor");
        void* raw = nullptr;
        size_t bytes, count;
        uint32_t width;
        require_ok(PhOnlineJitGetCudaTableData(t, &raw, &bytes, &width, &count),
                   "export");
        std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
            owner(raw, PhOnlineJitFreeCudaTableData);
        Index view{};
        if (width != 1 || bytes != count || bytes != descriptor.TableDataSizeInBytes ||
            !Index::make(view, descriptor, raw) || view.Count != o.n) {
            throw std::runtime_error("invalid CompactPilot image");
        }
        const auto* start = static_cast<const uint8_t*>(raw);
        image.assign(start, start + bytes);
        for (Book i = 0; i < o.n; ++i) {
            const Book slot = index(keys[i]);
            if (payload[slot] != miss) {
                throw std::runtime_error("duplicate slot");
            }
            ordered[slot] = keys[i];
            payload[slot] = i;
        }
        queries(o);
    }

    void add(Key key, Book book) {
        const Book slot = index(key);
        if (key == UINT64_MAX || (ordered[slot] == key ? payload[slot] : miss) != book) {
            throw std::runtime_error("bad oracle");
        }
        probes.push_back(key);
        slots.push_back(slot);
        expected.push_back(book);
    }

    void queries(const Options& o) {
        std::mt19937_64 rng(42);
        std::vector<Book> ranks(o.n);
        std::iota(ranks.begin(), ranks.end(), 0u);
        std::shuffle(ranks.begin(), ranks.end(), rng);
        std::vector<double> cdf;
        if (o.zipf) {
            double sum = 0;
            for (unsigned i = 1; i <= o.n; ++i) {
                cdf.push_back(sum += 1.0 / i);
            }
        }
        std::vector<uint8_t> absent(o.queries);
        std::fill_n(absent.begin(), size_t(o.queries) * o.percent / 100, 1);
        std::shuffle(absent.begin(), absent.end(), rng);
        for (bool negative : absent) {
            Book i = std::uniform_int_distribution<Book>(0, o.n - 1)(rng);
            if (o.zipf) {
                const double ticket = std::generate_canonical<double, 53>(rng) * cdf.back();
                i = ranks[std::lower_bound(cdf.begin(), cdf.end(), ticket) - cdf.begin()];
            }
            // One absent tick for options. The high bit is never set in ASCII.
            const Key delta = o.equities ? Key{1} << 63 : 1;
            add(keys[i] + (negative ? delta : 0), negative ? miss : i);
        }
        if (o.check) {
            for (Book i = 0; i < o.n; ++i) {
                add(keys[i], i);
            }
            add(0, miss);
            for (Key i = 1; i <= 2000000; ++i) {
                const Key candidate = (Key{1} << 63) | i;
                if (tag(candidate) == tag(ordered[index(candidate)])) {
                    add(candidate, miss);
                    return;
                }
            }
            throw std::runtime_error("missing directed Tag16 collision");
        }
    }
};

} // namespace bench
