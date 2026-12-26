// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sbe_router_pipeline.hpp"
#include "cuda_utils.cuh"
#include <cstring>
#include <stdexcept>

namespace sbe {

using Keys = std::vector<uint64_t>;

// Same synthetic directories and ordinal order as hft-ticker-routing.
// 2027-01-15 is day 9876 from 2000-01-01. The root uses radix 27
// (A = 1), with the first letter changing fastest.
inline Keys directory(unsigned roots) {
    Keys keys;
    if (!roots) {
        for (unsigned i = 0; i < 10000; ++i) {
            unsigned n = (i * 7919) % 456976;
            uint64_t key = 0x2020202000000000ULL;
            for (unsigned j = 0; j < 4; ++j, n /= 26) {
                key |= uint64_t('A' + n % 26) << (8 * j);
            }
            keys.push_back(key);
        }
    } else {
        keys.reserve(roots * 1000);
        for (unsigned i = 0; i < roots; ++i) {
            uint64_t id = 0;
            unsigned n = i;
            for (unsigned j = 0; j < 3; ++j, n /= 26) {
                id = id * 27 + 1 + n % 26;
            }
            for (uint64_t week = 0; week < 10; ++week) {
                for (unsigned strike = 50; strike < 100; ++strike) {
                    for (unsigned side : {0u, 1u}) {
                        keys.push_back((id << 44) | ((9876 + week * 7) << 28) |
                                       (side << 27) | (strike * 1000));
                    }
                }
            }
        }
    }
    return keys;
}

template<class T>
void put(uint8_t* dest, T value) {
    std::memcpy(dest, &value, sizeof(value));
}

// Synthetic session on a little-endian host.
constexpr uint64_t DAY = 1'800'057'600'000'000'000ULL;

struct Batch {
    std::vector<uint8_t> slots;
    std::vector<uint32_t> lengths;

    explicit Batch(uint32_t packets)
        : slots(size_t(packets) * SLOT_BYTES), lengths(packets) {}

    uint8_t* packet(uint32_t i, uint64_t seq, uint16_t n,
                    uint16_t version = 1, uint16_t stride = 56) {
        auto* p = slots.data() + size_t(i) * SLOT_BYTES;
        lengths[i] = 24u + uint32_t(n) * stride;
        if (lengths[i] > SLOT_BYTES) {
            throw std::invalid_argument("Fixture exceeds slot");
        }
        put(p, uint16_t{12});
        put(p+2, uint16_t{1});
        put(p+4, uint16_t{18502});
        put(p+6, version);
        put(p+8, seq);
        put(p+20, stride);
        put(p+22, n);
        return p+24;
    }
};

inline void entry(uint8_t* e, uint64_t key, uint64_t time, int64_t bid = 999900,
                  int64_t ask = 1000100, uint8_t kind = 1, uint8_t status = 255,
                  uint16_t dense = UINT16_MAX) {
    put(e, time);
    put(e+8, kind == 1 ? bid : INT64_MIN);
    put(e+16, kind == 1 ? ask : INT64_MIN);
    put(e+24, kind == 2 ? bid : INT64_MIN);
    put(e+32, kind == 1 ? 100u : UINT32_MAX);
    put(e+36, kind == 1 ? 101u : UINT32_MAX);
    put(e+40, kind == 2 ? 7u : UINT32_MAX);
    put(e+44, dense);
    e[46] = kind;
    e[47] = status;
    if (dense == UINT16_MAX) {
        put(e+48, key);
    }
}

struct Input {
    DeviceBuffer<uint8_t> slots;
    DeviceBuffer<uint32_t> lengths;

    explicit Input(const Batch& batch)
        : slots(batch.slots.size()), lengths(batch.lengths.size()) {
        check(cudaMemcpy(slots.get(), batch.slots.data(), batch.slots.size(),
                         cudaMemcpyHostToDevice));
        check(cudaMemcpy(lengths.get(), batch.lengths.data(),
                         batch.lengths.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        // The consumer uses a separate non-blocking stream.
        check(cudaStreamSynchronize(nullptr));
    }
};

} // namespace sbe
