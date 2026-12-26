// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "decode.cuh"
#include "math.hpp"

namespace sbe {

// rank = packet * 30 + compacted lane + 1. Within an accepted batch
// this is strictly increasing in wire_seq, even across unknowns and gaps.
// Zero means untouched. The highest ranked quote OR halt wins.
constexpr uint32_t ACTIVE = 1;   // Session list, for closes and gaps.
constexpr uint32_t TOUCHED = 2;  // Segment list, for apply.

struct Pending {
    uint32_t flags, quote, trade;
    unsigned long long volume;
};

struct Books {
    State* states;
    Pending* pending;
    uint32_t *active, *count, *touched, *touched_count;
};

__device__ uint32_t physical(const Packet* packets, uint32_t rank) {
    const auto pos = rank - 1;
    return packets[pos / MAX_ENTRIES].offset + pos % MAX_ENTRIES;
}

__global__ void scatter(Books books, const Packet* packets, Columns c,
                        uint32_t begin, uint32_t end) {
    const uint32_t offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= end - begin) {
        return;
    }
    const uint32_t pos = begin + offset;
    const auto& packet = packets[pos / MAX_ENTRIES];
    const uint32_t lane = pos % MAX_ENTRIES;
    if (lane >= packet.kept) {
        return;
    }
    const uint32_t row = packet.offset + lane;
    const auto id = c.book[row];
    auto& pending = books.pending[id];
    const auto prior = atomicOr(&pending.flags, TOUCHED);
    if (!(prior & TOUCHED)) {
        books.touched[atomicAdd(books.touched_count, 1u)] = id;
        if (!(prior & ACTIVE)) {
            books.active[atomicAdd(books.count, 1u)] = id;
        }
    }
    const auto f = c.flags[row];
    if (f.kind == 1 || (f.kind == 3 && f.status == 2)) {
        atomicMax(&pending.quote, pos + 1);
    } else if (f.kind == 2 && c.last[row] > 0) {
        atomicMax(&pending.trade, pos + 1);
        if (c.qty[row] > 0) {
            atomicAdd(&pending.volume, static_cast<unsigned long long>(c.qty[row]));
        }
    }
}

__global__ void apply(Books books, const Packet* packets, Columns c) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *books.touched_count) {
        return;
    }
    const auto id = books.touched[idx];
    auto& p = books.pending[id];
    auto& state = books.states[id];
    if (!(p.flags & ACTIVE)) {
        state = State{};
    }
    p.flags = ACTIVE;
    if (p.quote) {
        const auto row = physical(packets, p.quote);
        state.mid = c.flags[row].valid ? (c.bid[row] + c.ask[row]) * 0.5 : missing;
        state.quote_time = c.time[row];
        p.quote = 0;
    }
    if (p.trade) {
        state.trade = c.last[physical(packets, p.trade)];
        state.volume += p.volume;
        p.trade = 0;
        p.volume = 0;
    }
}

__device__ double annualized(const State& state, unsigned k) {
    const unsigned n = k < WINDOW ? k : WINDOW;
    if (n < 20) {
        return missing;
    }
    double sum = 0;
    const unsigned start = k + 1 - n;
    for (unsigned j = 0; j < n; ++j) {
        const double value = state.returns[(start + j) % WINDOW];
        if (!isfinite(value)) {
            return missing;
        }
        sum += value;
    }
    const double mean = sum / n;
    double ss = 0;
    for (unsigned j = 0; j < n; ++j) {
        const double d = state.returns[(start + j) % WINDOW] - mean;
        ss += d * d;
    }
    const double variance = ss / (n - 1);
    return variance > 1e-20 ? sqrt(variance * 1179360.0) : missing;
}

// A gap invalidates both endpoints before advancing the event clock.
// A jump beyond six stale intervals plus the window erases every return.
__global__ void advance(Books books, bool gap, uint64_t boundary,
                        unsigned closed, unsigned steps) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *books.count) {
        return;
    }
    auto& state = books.states[books.active[idx]];
    if (gap) {
        state.mid = state.previous = missing;
    }
    if (steps > WINDOW + 6) {
        state.previous = state.volatility = missing;
        for (double& value : state.returns) {
            value = missing;
        }
        return;
    }
    for (unsigned j = 0; j < steps; ++j, boundary += BAR_NS) {
        const double mark = boundary - state.quote_time <= 6 * BAR_NS ? state.mid : missing;
        state.returns[(closed + j) % WINDOW] = mark > 0 && state.previous > 0
            ? natural_log(mark / state.previous) : missing;
        state.previous = mark;
    }
    if (steps) {
        state.volatility = annualized(state, closed + steps - 1);
    }
}

} // namespace sbe
