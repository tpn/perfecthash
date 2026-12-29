// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "unwind.hpp"
#include "unwind_hash.hpp"
#include "unwind_simd.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace unwind {

constexpr uint32_t miss = UINT32_MAX;
using PCs = std::vector<uint64_t>;
using Ordinals = std::vector<uint32_t>;

// Keep the input in image order. The ordinal of a record is its position in
// the concatenation of the original tables, even when a child clips a parent.
struct Directory {
    struct Interval { uint64_t begin, end; };
    const Images& images;
    Ordinals offsets, prefix_end;
    PCs prefix_va;
    std::vector<Interval> flat;
    PCs returns;

    explicit Directory(const Images& input);
    uint32_t oracle(uint64_t pc) const;
    uint32_t owner(uint64_t pc) const;
    uint32_t local(uint32_t id, uint64_t pc) const;
    uint32_t two_level(uint64_t pc) const { return local(owner(pc), pc); }
    uint32_t global(uint64_t pc) const;
};

// Put payloads in pilot slot order. Nonmembers also produce in-range
// slots, so all three users compare the full key before reporting a hit.
template<class Payload, unsigned Shift>
class Pilot {
    Hash hash{nullptr, PhOnlineJitReleaseTable};
    std::vector<Payload> records;

public:
    void build(const PCs& keys, const std::vector<Payload>& values)
    {
        hash = pilot(keys);
        records.resize(keys.size());
        std::vector<bool> taken(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            uint32_t slot;
            if (PhOnlineJitIndex64(hash.get(), keys[i], &slot) ||
                slot >= keys.size() || taken[slot]) {
                throw std::runtime_error("invalid pilot permutation");
            }
            records[slot] = values[i];
            taken[slot] = true;
        }
    }

    const Payload& get(uint64_t pc) const
    {
        uint32_t slot;
        if (PhOnlineJitIndex64(hash.get(), pc >> Shift, &slot)) {
            throw std::runtime_error("unwind index failed");
        }
        return records[slot];
    }

    template<class Resolve>
    void batch(const uint64_t* pcs, size_t count, uint32_t* out, Resolve resolve) const
    {
        constexpr size_t chunk = 256;
        uint64_t keys[chunk];
        uint32_t slots[chunk];
        for (size_t first = 0; first < count; first += chunk) {
            const auto n = std::min(chunk, count - first);
            for (size_t i = 0; i < n; ++i) {
                keys[i] = pcs[first + i] >> Shift;
            }
            if (PhOnlineJitIndex64Batch(hash.get(), keys, n, slots)) {
                throw std::runtime_error("unwind batch failed");
            }
            for (size_t i = 0; i < n; ++i) {
                out[first + i] = resolve(records[slots[i]], pcs[first + i]);
            }
        }
    }
};

class Blocks {
    struct Slice {
        uint64_t key, base;
        uint32_t first, count;
    };
    Pilot<Slice, 8> index;
    std::vector<Leaf> leaves;
    std::vector<std::array<uint32_t, 8>> owners;
    uint32_t resolve(const Slice& slice, uint64_t pc, CheckLeaf check) const;

public:
    explicit Blocks(const Directory& data);
    uint32_t lookup(uint64_t pc, CheckLeaf check) const
    {
        return resolve(index.get(pc), pc, check);
    }
    void batch(const uint64_t* pcs, size_t n, uint32_t* out, CheckLeaf check) const
    {
        index.batch(pcs, n, out, [&](const Slice& slice, uint64_t pc) {
            return resolve(slice, pc, check);
        });
    }
};

class Returns {
    struct Site { uint64_t va; uint32_t ordinal; };
    Pilot<Site, 0> index;
    const Blocks& blocks;
    CheckLeaf check;

    static uint32_t exact(const Site& site, uint64_t pc)
    {
        return site.va == pc ? site.ordinal : miss;
    }

public:
    Returns(const Directory& data, const Blocks& fallback, CheckLeaf simd);
    uint32_t probe(uint64_t pc) const { return exact(index.get(pc), pc); }
    void probe_batch(const uint64_t* pcs, size_t n, uint32_t* out) const
    {
        index.batch(pcs, n, out, exact);
    }
    uint32_t lookup(uint64_t pc) const
    {
        const auto result = probe(pc);
        return result == miss ? blocks.lookup(pc, check) : result;
    }
    void batch(const uint64_t* pcs, size_t n, uint32_t* out) const;
};

class Slabs {
    struct Slab { uint64_t key; uint32_t image; };
    Pilot<Slab, 16> index;
    const Directory& data;

    uint32_t resolve(const Slab& slab, uint64_t pc) const
    {
        return slab.key == (pc >> 16) ? data.local(slab.image, pc) : miss;
    }

public:
    explicit Slabs(const Directory& directory);
    uint32_t lookup(uint64_t pc) const { return resolve(index.get(pc), pc); }
    void batch(const uint64_t* pcs, size_t n, uint32_t* out) const
    {
        index.batch(pcs, n, out, [&](const Slab& slab, uint64_t pc) {
            return resolve(slab, pc);
        });
    }
};

// Patch planning already knows the owning image. Reuse the same RVA hash
// across DLL copies or slabs with identical start offsets.
class Boundaries {
    const Directory& data;
    std::vector<Hash> tables;
    std::vector<PH_ONLINE_JIT_INDEX32_FN> probes;

public:
    explicit Boundaries(const Directory& directory);
    uint32_t entry(uint32_t id, uint32_t rva) const;
};

} // namespace unwind
