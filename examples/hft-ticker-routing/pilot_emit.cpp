// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "pilot.hpp"
#include <fstream>
#include <iostream>

using namespace hft;

// High byte of this value is also the 8-bit image. Do not take bits
// conditioned on the bucket, pilot or slot.
static std::uint16_t fingerprint(Key key) {
    return std::uint16_t(((key ^ (key >> 31)) * 0xa0761d6478bd642fULL) >> 48);
}

int main() try {
    const Keys keys = directory(true);
    const Solved table(keys, true, true);
    const PilotIndex reference(table, keys.size());
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d{};
    d.SizeOfStruct = sizeof(d);
    check(PhOnlineJitGetCudaTableDescriptor(table.handle(), &d), "descriptor");
    void* data = nullptr;
    std::size_t bytes, elements;
    std::uint32_t width;
    check(PhOnlineJitGetCudaTableData(table.handle(), &data, &bytes, &width,
                                      &elements), "export");
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
        owner(data, PhOnlineJitFreeCudaTableData);
    perfecthash::cuda::static_mphf_ref<Key> view{};
    if (width != 1 || bytes != elements || bytes != d.TableDataSizeInBytes ||
        !decltype(view)::make(view, d, data) || view.Count != keys.size()) {
        throw std::runtime_error("invalid CompactPilot export");
    }

    // Keep the AXI/HBM-style records in final slot order. Validate every
    // index against the independent inline implementation of this solve.
    auto index = [&](Key key) {
        const Book slot = table.index(key);
        if (slot >= keys.size() || slot != reference.index(key)) {
            throw std::runtime_error("index mismatch");
        }
        return slot;
    };
    PackedSlots slots(keys.size());
    for (Book i = 0; i < keys.size(); ++i) slots.put(index(keys[i]), keys[i], i);

    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open("pilot.bin", std::ios::binary);
    auto put = [&](Key value, unsigned size) {
        unsigned char word[8];
        for (unsigned i = 0; i < size; ++i) word[i] = static_cast<unsigned char>(value >> (8 * i));
        file.write(reinterpret_cast<const char*>(word), size);
    };
    // PHO1, little-endian dimensions and seed, SDK remap words then pilots.
    file.write("PHO1", 4);
    put(view.Count, 4);
    put(view.NumParts, 4);
    put(view.BucketsPerPart, 4);
    put(view.SlotsPerPart, 4);
    put(view.Seed, 8);
    file.write(static_cast<const char*>(data), bytes);
    for (const auto& entry : slots.entries) {
        put(fingerprint(entry.key), 2);
        put(entry.key, 8);
        put(entry.book, 4);
    }
    auto query = [&](Key key, bool hit) {
        const auto slot = index(key);
        const Key stored = slots.entries[slot].key;
        if ((stored == key) != hit) throw std::runtime_error("bad oracle");
        put(key, 8);
        put(slot, 4);
        return fingerprint(stored) == fingerprint(key);
    };
    for (Key key : keys) query(key, true);
    for (Key key : keys) query(key + 1, false); // one absent strike tick
    query(0, false);
    query(UINT64_MAX, false);
    // Use the high bit to guarantee absence and find a real Tag16 collision.
    for (Key n = 0; n < 1000000; ++n) {
        if (query((Key{1} << 63) | n, false)) {
            file.close();
            std::cout << "keys=" << keys.size() << " seed=" << view.Seed
                      << " parts=" << view.NumParts
                      << " buckets/part=" << view.BucketsPerPart
                      << " slots/part=" << view.SlotsPerPart
                      << " remap=" << d.RemapCount
                      << " forced tag collision at probe " << n << '\n';
            return 0;
        }
    }
    throw std::runtime_error("no directed collision");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
