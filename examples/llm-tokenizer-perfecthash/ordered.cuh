// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <unordered_set>

namespace bpe {

// Chm02 consumes 32-bit inputs. Search for a projection that is one-to-one
// on these rules, then verify the original 36 bits on every lookup.
__host__ __device__ inline Id project(Key key, Key seed)
{
    key += seed;
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
    return Id(key ^ (key >> 31));
}

struct Ordered {
    Descriptor d{};
    Key seed = 0;
    const Id *vertices = nullptr;
    const Key *keys = nullptr;

    __host__ __device__ Id operator()(Key key) const
    {
        const auto &info = d.Info;
        const Id x = project(key, seed);
        const Id a = ((x * info.Seed1) >> (info.Seed3 & 31)) & info.HashMask;
        const Id b = ((x * info.Seed2) >> ((info.Seed3 >> 8) & 31)) & info.HashMask;
        const Id slot = (vertices[a] + vertices[d.SecondOffset + b]) & info.IndexMask;
        return slot < info.NumberOfKeys && keys[slot] == key ? slot + 256 : miss;
    }

    std::vector<Id> build(std::vector<Key> &rules, int ordinal)
    {
        std::sort(rules.begin(), rules.end());
        for (size_t i = 0; i < rules.size(); ++i) {
            if (rules[i] >> 36 != i + 256) {
                throw std::invalid_argument("ordered mode requires dense BPE ranks");
            }
            rules[i] &= key_mask;
        }
        std::unordered_set<Id> seen;
        seen.reserve(rules.size());
        std::vector<Id> input(rules.size());
        for (seed = 0; seed < 2048; ++seed) {
            seen.clear();
            for (size_t i = 0; i < rules.size(); ++i) {
                input[i] = project(rules[i], seed);
                if (!seen.insert(input[i]).second) {
                    break;
                }
            }
            if (seen.size() == rules.size()) {
                break;
            }
        }
        if (seen.size() != rules.size()) {
            throw std::runtime_error("no injective 32-bit projection found");
        }
        Context ctx;
        check(PhOnlineJitSetCudaSolveOptions(ctx.value, ordinal, 1, 128));
        PH_ONLINE_JIT_TABLE *raw = nullptr;
        constexpr Id flags = PH_ONLINE_JIT_CREATE_FLAG_PRESERVE_KEY_ORDER |
                             PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE |
                             PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16 |
                             PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE;
        check(PhOnlineJitCreateTable32Ex(ctx.value, PhOnlineJitHashMultiplyShiftR,
                                         input.data(), input.size(), flags, &raw));
        Index table;
        table.table.reset(raw);
        d.SizeOfStruct = sizeof(d);
        check(PhOnlineJitGetCudaTableDescriptor(raw, &d));
        if (d.Info.AssignedElementSizeInBytes != sizeof(Id) ||
            d.Flags != PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE) {
            throw std::runtime_error("unexpected Chm02 layout");
        }
        void *data = nullptr;
        size_t size = 0;
        check(PhOnlineJitGetCudaTableData(raw, &data, &size, nullptr, nullptr));
        const std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
            snapshot(data, PhOnlineJitFreeCudaTableData);
        const auto *begin = static_cast<const Id *>(data);
        const auto range = uint64_t(d.Info.HashMask) + 1;
        if (d.SecondOffset != range || size != 2 * range * sizeof(Id) ||
            d.Info.NumberOfKeys != rules.size()) {
            throw std::runtime_error("unexpected Chm02 partition size");
        }
        // Check the kernel's own projection, vertex math and rank mapping
        // against every rule before publishing device pointers.
        auto host = *this;
        host.vertices = begin;
        host.keys = rules.data();
        for (Id i = 0; i < rules.size(); ++i) {
            if (host(rules[i]) != i + 256) {
                throw std::runtime_error("unexpected Chm02 order");
            }
        }
        return {begin, begin + size / sizeof(Id)};
    }
};

} // namespace bpe
