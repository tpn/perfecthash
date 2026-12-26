// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "reference.hpp"
#include "math.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace sbe {
namespace {

// Replay hosts are little endian. Do not assume alignment of the byte buffer.
template<class T>
T read(const uint8_t* p) {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

bool valid_spread(int64_t bid, int64_t ask) {
    if (bid <= 0 || ask < bid) {
        return false;
    }
#ifdef __SIZEOF_INT128__
    return 200 * __int128(ask - bid) <= __int128(ask) + bid;
#else
    // Both positive signed prices fit in an unsigned sum.
    return uint64_t(ask - bid) <= (uint64_t(ask) + uint64_t(bid)) / 200;
#endif
}

double price(int64_t value) {
    return value == INT64_MIN ? missing : double(value) / 10000.0;
}

double quantity(uint32_t value) {
    return value == UINT32_MAX ? missing : double(value);
}

void close_bar(State& state, uint64_t boundary, uint32_t k) {
    const double mark = boundary - state.quote_time <= 6 * BAR_NS ? state.mid : missing;
    state.returns[k % WINDOW] = mark > 0 && state.previous > 0
        ? natural_log(mark / state.previous) : missing;
    state.previous = mark;
    state.volatility = missing;

    // The first bar can only seed the previous endpoint.
    const unsigned n = std::min(k, WINDOW);
    if (n < 20) {
        return;
    }
    double sum = 0;
    for (unsigned j = k + 1 - n; j <= k; ++j) {
        const double r = state.returns[j % WINDOW];
        if (!std::isfinite(r)) {
            return;
        }
        sum += r;
    }
    const double mean = sum / n;
    double squares = 0;
    for (unsigned j = k + 1 - n; j <= k; ++j) {
        const double delta = state.returns[j % WINDOW] - mean;
        squares += delta * delta;
    }
    const double variance = squares / (n - 1);
    if (variance > 1e-20) {
        state.volatility = std::sqrt(variance * 1179360.0);
    }
}

} // namespace

Reference::Reference(const std::vector<uint64_t>& keys, uint64_t midnight_ns,
                     Unknown unknown_policy)
    : midnight(midnight_ns), policy(unknown_policy) {
    if (midnight > UINT64_MAX - DAY_NS - BAR_NS || keys.empty() ||
        keys.size() > UINT32_MAX) {
        throw std::invalid_argument("Invalid reference session");
    }
    directory.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] == UINT64_MAX || !directory.emplace(keys[i], uint32_t(i)).second) {
            throw std::invalid_argument("Invalid reference directory");
        }
    }
}

Report Reference::run(const uint8_t* slots, const uint32_t* lengths, uint32_t packets) {
    if (packets > UINT32_MAX / MAX_ENTRIES || (packets && (!slots || !lengths))) {
        throw std::invalid_argument("Invalid reference batch");
    }
    Report report{};
    rows.clear();
    for (uint32_t i = 0; i < packets; ++i) {
        if (!packet(slots + size_t(i) * SLOT_BYTES, lengths[i], report)) {
            ++report.rejected_packets;
        }
    }
    report.observations = static_cast<uint32_t>(rows.size());
    return report;
}

bool Reference::packet(const uint8_t* data, uint32_t length, Report& report) {
    if (length < 24 || length > SLOT_BYTES || read<uint16_t>(data) != 12 ||
        read<uint16_t>(data + 2) != 1 || read<uint16_t>(data + 4) != 18502) {
        return false;
    }
    const bool sparse = read<uint16_t>(data + 6) != 0;
    const auto seq = read<uint64_t>(data + 8);
    const uint32_t stride = read<uint16_t>(data + 20);
    const uint32_t count = read<uint16_t>(data + 22);
    if ((sparse ? stride < 56 || stride % 8 : stride != 48) ||
        count > MAX_ENTRIES || length != 24 + count * stride) {
        return false;
    }
    if (!count) {
        return true;
    }
    if (!seq || seq > uint64_t(INT64_MAX) - count) {
        return false;
    }

    // Stage the entire packet before committing even its first observation.
    Observation pending[MAX_ENTRIES];
    uint32_t used = 0;
    uint64_t previous_time = midnight;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* p = data + 24 + i * stride;
        const auto time = read<uint64_t>(p);
        const auto id = read<uint16_t>(p + 44);
        const uint8_t kind = p[46], status = p[47];
        if (time < previous_time || time - midnight >= DAY_NS ||
            kind < 1 || kind > 3 ||
            (status != 2 && status != 17 && !(status == 255 && kind != 3))) {
            return false;
        }
        previous_time = time;
        uint32_t book = id;
        if (sparse) {
            const auto key = read<uint64_t>(p + 48);
            if (id != UINT16_MAX || key == UINT64_MAX) {
                return false;
            }
            const auto match = directory.find(key);
            if (match == directory.end()) {
                if (policy == Unknown::RejectPacket) {
                    return false;
                }
                continue;
            }
            book = match->second;
        } else if (id == UINT16_MAX || id >= directory.size()) {
            return false;
        }

        const bool quote = kind == 1, trade = kind == 2;
        const auto bid = read<int64_t>(p + 8), ask = read<int64_t>(p + 16);
        const auto bid_size = quantity(read<uint32_t>(p + 32));
        const auto ask_size = quantity(read<uint32_t>(p + 36));
        pending[used++] = {
            seq + i, time, book, kind, status,
            quote && status != 2 && bid_size > 0 && ask_size > 0 &&
                valid_spread(bid, ask),
            quote ? price(bid) : missing, quote ? price(ask) : missing,
            trade ? price(read<int64_t>(p + 24)) : missing,
            quote ? bid_size : missing, quote ? ask_size : missing,
            trade ? quantity(read<uint32_t>(p + 40)) : missing
        };
    }
    report.unknown_symbol_drops += count - used;
    if (seq < expected || (used && pending[0].time < last_time)) {
        return false;
    }
    if (expected && seq != expected) {
        ++report.gaps;
        for (auto& pair : active) {
            pair.second.mid = pair.second.previous = missing;
        }
    }
    expected = seq + count;
    for (uint32_t i = 0; i < used; ++i) {
        observe(pending[i], report);
    }
    rows.insert(rows.end(), pending, pending + used);
    return true;
}

void Reference::observe(const Observation& row, Report& report) {
    last_time = row.time;
    if (!boundary) {
        boundary = (last_time / BAR_NS + 1) * BAR_NS;
    }
    while (last_time >= boundary) {
        for (auto& pair : active) {
            close_bar(pair.second, boundary, closed);
        }
        ++report.bars;
        ++closed;
        boundary += BAR_NS;
    }

    State& state = active[row.book];
    if (row.kind == 1 || (row.kind == 3 && row.status == 2)) {
        state.quote_time = row.time;
        state.mid = row.valid_quote ? (row.bid + row.ask) * 0.5 : missing;
    } else if (row.kind == 2 && row.last > 0) {
        state.trade = row.last;
        if (row.qty > 0) {
            state.volume += uint64_t(row.qty);
        }
    }
}

std::vector<State> Reference::snapshot(const std::vector<uint32_t>& books) const {
    std::vector<State> result;
    result.reserve(books.size());
    for (auto book : books) {
        const auto it = active.find(book);
        result.push_back(it == active.end() ? State{} : it->second);
    }
    return result;
}

} // namespace sbe
