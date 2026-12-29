// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "unwind_index.hpp"

#include <map>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace unwind {

Directory::Directory(const Images& input) : images(input)
{
    uint64_t limit = 0;
    for (const auto& image : images) {
        if (image.base < limit || image.base % 65536 || image.ranges.empty()) {
            throw std::runtime_error("expected disjoint aligned images");
        }
        uint32_t previous = 0, high = 0;
        offsets.push_back(static_cast<uint32_t>(flat.size()));
        for (auto range : image.ranges) {
            if (range.begin <= previous || range.end <= range.begin) {
                throw std::runtime_error("invalid unwind records");
            }
            previous = range.begin;
            high = std::max(high, range.end);
            prefix_end.push_back(high);
            prefix_va.push_back(image.base + high);
            flat.push_back({image.base + range.begin, image.base + range.end});
        }
        limit = image.base + high;
        for (auto rva : image.returns) {
            returns.push_back(image.base + rva);
        }
    }
    std::sort(returns.begin(), returns.end());
}

// Reference uses a reverse linear scan within an image. The latest
// containing start wins. Resume a parent after leaving a nested range.
uint32_t Directory::oracle(uint64_t pc) const
{
    const auto id = owner(pc);
    if (id != miss) {
        const auto& image = images[id];
        const auto rva = pc - image.base;
        for (auto i = image.ranges.size(); i; --i) {
            const auto range = image.ranges[i - 1];
            if (range.begin <= rva && rva < range.end) {
                return offsets[id] + static_cast<uint32_t>(i - 1);
            }
        }
    }
    return miss;
}

uint32_t Directory::owner(uint64_t pc) const
{
    const auto it = std::upper_bound(images.begin(), images.end(), pc,
        [](uint64_t key, const Image& image) { return key < image.base; });
    return it == images.begin() ? miss : static_cast<uint32_t>(it - images.begin() - 1);
}

uint32_t Directory::local(uint32_t id, uint64_t pc) const
{
    if (id == miss) return miss;
    const auto& image = images[id];
    const auto rva = pc - image.base;
    const auto& ranges = image.ranges;
    auto it = std::upper_bound(ranges.begin(), ranges.end(), rva,
        [](uint64_t key, Range range) { return key < range.begin; });
    while (it != ranges.begin()) {
        --it;
        const auto slot = offsets[id] + static_cast<uint32_t>(it - ranges.begin());
        if (rva < it->end) return slot;
        if (rva >= prefix_end[slot]) break;
    }
    return miss;
}

uint32_t Directory::global(uint64_t pc) const
{
    auto it = std::upper_bound(flat.begin(), flat.end(), pc,
        [](uint64_t key, Interval range) { return key < range.begin; });
    while (it != flat.begin()) {
        --it;
        const auto slot = static_cast<uint32_t>(it - flat.begin());
        if (pc < it->end) return slot;
        // Nested records are absent from normal PE directories.
        if (pc >= prefix_va[slot]) break;
    }
    return miss;
}

Blocks::Blocks(const Directory& data)
{
    PCs keys;
    std::vector<Slice> slices;
    // Resolve overlaps once at construction. Carry the original ordinal
    // into every block a run touches, including blocks with no starts.
    for (uint32_t id = 0; id < data.images.size(); ++id) {
        const auto& image = data.images[id];
        const auto& ranges = image.ranges;
        Ordinals active;
        uint32_t pc = 0, next = 0;
        while (next < ranges.size() || !active.empty()) {
            if (active.empty()) pc = ranges[next].begin;
            if (next < ranges.size() && pc == ranges[next].begin) {
                active.push_back(next++);
            }
            const auto current = active.back();
            auto end = ranges[current].end;
            if (next < ranges.size()) end = std::min(end, ranges[next].begin);
            for (auto block = pc >> 8; block <= (end - 1) >> 8; ++block) {
                const auto key = (image.base >> 8) + block;
                if (keys.empty() || keys.back() != key) {
                    keys.push_back(key);
                    const auto first = static_cast<uint32_t>(leaves.size());
                    slices.push_back({key, image.base, first, 0});
                }
                const auto lane = slices.back().count++ % 8;
                if (lane == 0) {
                    leaves.emplace_back();
                    owners.emplace_back();
                }
                leaves.back().begin[lane] = pc;
                leaves.back().end[lane] = end;
                owners.back()[lane] = data.offsets[id] + current;
            }
            pc = end;
            while (!active.empty() && pc >= ranges[active.back()].end) {
                active.pop_back();
            }
        }
    }
    index.build(keys, slices);
}

uint32_t Blocks::resolve(const Slice& slice, uint64_t pc, CheckLeaf check) const
{
    if (slice.key != (pc >> 8)) return miss;
    const auto rva = static_cast<uint32_t>(pc - slice.base);
    for (uint32_t i = 0; i < slice.count; i += 8) {
        const auto group = slice.first + i / 8;
        const auto mask = check(leaves[group], rva);
        if (mask) {
            // A single bit can match in the disjoint runs.
#ifdef _MSC_VER
            unsigned long lane;
            _BitScanForward(&lane, mask);
#else
            const auto lane = __builtin_ctz(mask);
#endif
            return owners[group][lane];
        }
    }
    return miss;
}

Returns::Returns(const Directory& data, const Blocks& fallback, CheckLeaf simd)
    : blocks(fallback), check(simd)
{
    std::vector<Site> sites;
    for (auto pc : data.returns) {
        const auto ordinal = data.oracle(pc);
        if (ordinal == miss) throw std::runtime_error("return outside unwind range");
        sites.push_back({pc, ordinal});
    }
    index.build(data.returns, sites);
}

void Returns::batch(const uint64_t* pcs, size_t n, uint32_t* out) const
{
    probe_batch(pcs, n, out);
    for (size_t i = 0; i < n; ++i) {
        if (out[i] == miss) out[i] = blocks.lookup(pcs[i], check);
    }
}

Slabs::Slabs(const Directory& directory) : data(directory)
{
    PCs keys;
    std::vector<Slab> slabs;
    for (uint32_t id = 0; id < data.images.size(); ++id) {
        const auto& image = data.images[id];
        if (data.prefix_end[data.offsets[id] + image.ranges.size() - 1] > 65536) {
            throw std::runtime_error("slab extent exceeded");
        }
        keys.push_back(image.base >> 16);
        slabs.push_back({keys.back(), id});
    }
    index.build(keys, slabs);
}

Boundaries::Boundaries(const Directory& directory) : data(directory)
{
    std::map<Ordinals, PH_ONLINE_JIT_INDEX32_FN> layouts;
    for (const auto& image : data.images) {
        Ordinals keys;
        for (auto range : image.ranges) keys.push_back(range.begin);
        auto& probe = layouts[keys];
        if (!probe) {
            tables.push_back(fast_range(keys));
            if (PhOnlineJitGetScalarIndex32Function(tables.back().get(), &probe)) {
                throw std::runtime_error("no compiled boundary probe");
            }
        }
        probes.push_back(probe);
    }
}

uint32_t Boundaries::entry(uint32_t id, uint32_t rva) const
{
    const auto slot = probes[id](rva);
    const auto& ranges = data.images[id].ranges;
    return slot < ranges.size() && ranges[slot].begin == rva ?
           data.offsets[id] + slot : miss;
}

} // namespace unwind
