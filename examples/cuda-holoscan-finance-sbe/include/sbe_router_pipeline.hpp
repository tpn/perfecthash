// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace sbe {

constexpr uint32_t SLOT_BYTES = 2048;
constexpr uint32_t MAX_ENTRIES = 30;
constexpr uint64_t BAR_NS = 5'000'000'000;
constexpr uint64_t DAY_NS = 86'400'000'000'000;
constexpr unsigned WINDOW = 60;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

enum class Unknown { RejectPacket, DropUnknownObservation };
enum class Method { Fused, TwoStage, Cuco };

struct Observation {
    uint64_t wire_seq, time;
    uint32_t book;
    uint8_t kind, status;
    uint16_t valid_quote;  // 0 or 1, completes the word for host copies.
    double bid, ask, last, bid_size, ask_size, qty;
};

struct State {
    uint64_t quote_time = 0;
    uint64_t volume = 0;
    double mid = missing;
    double trade = missing;
    double previous = missing;
    double volatility = missing;
    double returns[WINDOW];

    #ifdef __CUDACC__
    __host__ __device__
    #endif
    State() {
        for (auto& r : returns) {
            r = missing;
        }
    }
};

struct Report {
    uint32_t observations = 0;
    uint32_t rejected_packets = 0;
    uint32_t unknown_symbol_drops = 0;
    uint32_t gaps = 0;
    uint32_t bars = 0;
    float decode_ms = 0;
    float lookup_ms = 0;
    float analytics_ms = 0;
};

// One ordered session per object. Keep the same CUDA device current.
// Both inputs must be ready device arrays and stay alive until run returns.
class Pipeline {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    Pipeline(const std::vector<uint64_t>& keys, uint32_t capacity,
             uint64_t midnight_ns, Unknown policy = Unknown::RejectPacket);
    ~Pipeline();
    Report run(const uint8_t* device_slots, const uint32_t* device_lengths,
               uint32_t packets, Method method = Method::Fused);
    std::vector<State> snapshot(const std::vector<uint32_t>& books) const;
    std::vector<Observation> decoded() const;
    void reset();
    void reload(const std::vector<uint64_t>& keys);
};

} // namespace sbe
