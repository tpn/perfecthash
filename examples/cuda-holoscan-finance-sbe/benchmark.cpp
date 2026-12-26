// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "replay.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>

namespace sbe {
namespace {

constexpr unsigned PACKETS = 4096;
constexpr unsigned PER_PACKET = 25;
constexpr unsigned ROWS = PACKETS * PER_PACKET;
constexpr unsigned WARMUP = 22;

struct Variant {
    const char* name;
    Method method;
    bool dense;
};

// Every bar updates the first 4096 books, then draws a heavy-tailed
// mix of duplicates and a uniform tail across the entire directory.
void populate(Batch& batch, const Keys& keys, bool dense, unsigned bar,
              std::mt19937& random) {
    const uint16_t stride = dense ? 48 : 56;
    for (unsigned i = 0; i < PACKETS; ++i) {
        const uint64_t seq = 1 + bar * ROWS + i * PER_PACKET;
        auto* p = batch.packet(i, seq, PER_PACKET, dense ? 0 : 1, stride);
        for (unsigned j = 0; j < PER_PACKET; ++j) {
            const unsigned row = i * PER_PACKET + j;
            const unsigned rank = row < 4096 ? row : random() % keys.size();
            const uint32_t id = row < 4096 || row % 2 ? rank % keys.size() :
                uint32_t(uint64_t(rank) * rank / keys.size());
            const int64_t bid = 1000000 + id + (bar * 79 + id) % 113;
            entry(p + j * stride, keys[id], DAY + bar * BAR_NS + row,
                  bid, bid+2, 1, 255, dense ? uint16_t(id) : UINT16_MAX);
        }
    }
}

void measure(Pipeline& gpu, const Keys& keys, Variant variant, unsigned repeats) {
    gpu.reset();
    Batch batch(PACKETS);
    std::mt19937 random(173);
    double decode = 0, analytics = 0, lookup = 0;
    for (unsigned bar = 0; bar < WARMUP + repeats; ++bar) {
        populate(batch, keys, variant.dense, bar, random);
        Input input(batch);
        const auto r = gpu.run(input.slots.get(), input.lengths.get(), PACKETS, variant.method);
        if (r.observations != ROWS || r.rejected_packets || r.gaps ||
            r.bars != unsigned(bar != 0)) {
            throw std::runtime_error("Incomplete benchmark batch");
        }
        if (bar >= WARMUP) {
            decode += r.decode_ms;
            analytics += r.analytics_ms;
            lookup += r.lookup_ms;
        }
    }
    if (!(gpu.snapshot({0})[0].volatility > 0)) {
        throw std::runtime_error("Benchmark did not produce volatility");
    }
    decode /= repeats;
    analytics /= repeats;
    const double total = decode + analytics;
    const double bytes = PACKETS * (24 + PER_PACKET * (variant.dense ? 48 : 56));
    std::cout << keys.size() << ',' << variant.name << ',' << repeats << ','
              << decode << ',' << lookup / repeats << ',' << analytics << ','
              << ROWS / (1000 * decode) << ',' << PACKETS / (1000 * total) << ','
              << ROWS / (1000 * total) << ',' << bytes * 8 / (1e6 * total) << '\n';
}

} // namespace

void benchmark(const Keys& keys, unsigned repeats) {
    Pipeline gpu(keys, PACKETS, DAY);
    std::cout << std::fixed << std::setprecision(6)
              << "books,method,repeats,decode_route_ms,separate_lookup_ms,analytics_ms,"
                 "decode_Mobs_s,total_Mpkt_s,total_Mobs_s,payload_Gbps\n";
    if (keys.size() <= UINT16_MAX) {
        measure(gpu, keys, {"dense-v0", Method::Fused, true}, repeats);
    } else {
        std::cerr << "dense-v0 N/A: directory exceeds uint16 capacity\n";
    }
    measure(gpu, keys, {"compact-v1", Method::Fused, false}, repeats);
    measure(gpu, keys, {"two-stage-v1", Method::TwoStage, false}, repeats);
#ifdef PH_WITH_CUCO
    measure(gpu, keys, {"cuco-v1", Method::Cuco, false}, repeats);
#endif
}

} // namespace sbe
