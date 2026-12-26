// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "replay.hpp"
#include "reference.hpp"
#include "math.hpp"
#include <algorithm>
#include <iostream>

namespace sbe {
namespace {

constexpr Method methods[] = {
    Method::Fused, Method::TwoStage,
#ifdef PH_WITH_CUCO
    Method::Cuco,
#endif
};

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void same(double a, double b) {
    if (std::memcmp(&a, &b, sizeof(double))) {
        std::cerr << std::hexfloat << a << " vs " << b << '\n';
        throw std::runtime_error("binary64 mismatch");
    }
}

void compare(const State& a, const State& b) {
    require(a.volume == b.volume && a.quote_time == b.quote_time, "book mismatch");
    same(a.mid, b.mid);
    same(a.previous, b.previous);
    same(a.trade, b.trade);
    same(a.volatility, b.volatility);
    for (unsigned j = 0; j < WINDOW; ++j) {
        same(a.returns[j], b.returns[j]);
    }
}

void compare(const Observation& a, const Observation& b) {
    require(a.wire_seq == b.wire_seq && a.time == b.time && a.book == b.book &&
            a.kind == b.kind && a.status == b.status && a.valid_quote == b.valid_quote,
            "observation mismatch");
    same(a.bid, b.bid);
    same(a.ask, b.ask);
    same(a.bid_size, b.bid_size);
    same(a.ask_size, b.ask_size);
    same(a.last, b.last);
    same(a.qty, b.qty);
}

Report replay(const Batch& batch, Pipeline& gpu, Reference& cpu, Method method,
              const std::vector<uint32_t>& ids) {
    const auto n = uint32_t(batch.lengths.size());
    Input input(batch);
    const auto a = gpu.run(input.slots.get(), input.lengths.get(), n, method);
    const auto b = cpu.run(batch.slots.data(), batch.lengths.data(), n);
    require(a.observations == b.observations && a.rejected_packets == b.rejected_packets &&
            a.unknown_symbol_drops == b.unknown_symbol_drops &&
            a.bars == b.bars && a.gaps == b.gaps, "accounting mismatch");
    const auto rows = gpu.decoded();
    require(rows.size() == b.observations, "row count");
    for (size_t i = 0; i < rows.size(); ++i) {
        compare(rows[i], cpu.decoded()[i]);
    }
    const auto device = gpu.snapshot(ids);
    const auto host = cpu.snapshot(ids);
    for (size_t i = 0; i < ids.size(); ++i) {
        compare(device[i], host[i]);
    }
    return a;
}

// Probe every key, including ordinals above the dense wire limit.
void all_keys(Pipeline& gpu, const Keys& keys) {
    constexpr uint32_t chunk = 4096 * 25;
    for (uint32_t first = 0; first < keys.size(); first += chunk) {
        const auto count = std::min(chunk, uint32_t(keys.size()) - first);
        Batch batch(count / 25);
        for (uint32_t i = 0; i < count; i += 25) {
            auto* e = batch.packet(i / 25, 1 + first + i, 25);
            for (uint32_t j = 0; j < 25; ++j) {
                entry(e+j*56, keys[first+i+j], DAY);
            }
        }
        Input input(batch);
        const auto r = gpu.run(input.slots.get(), input.lengths.get(), count / 25);
        require(r.observations == count && !r.gaps, "directory coverage");
        const auto rows = gpu.decoded();
        require(rows.size() == count, "directory count");
        for (uint32_t i = 0; i < count; ++i) {
            require(rows[i].book == first+i && rows[i].wire_seq == 1+first+i,
                    "incorrect directory ordinal");
        }
    }
    gpu.reset();
}

void malformed(Pipeline& gpu, const Keys& keys) {
    Batch batch(22);
    for (unsigned i = 0; i < batch.lengths.size(); ++i) {
        auto* e = batch.packet(i, 1, 2);
        entry(e, keys[0], DAY+1);
        entry(e+56, keys[1], DAY+2);
        auto* d = e-24;
        auto* last = e+56;
        switch (i) {
            case 0: put(d, uint16_t{11}); break;
            case 1: put(d+2, uint16_t{2}); break;
            case 2: put(d+4, uint16_t{1}); break;
            case 3: put(d+6, uint16_t{0}); break;
            case 4: put(d+8, uint64_t{0}); break;
            case 5: put(d+8, INT64_MAX); break;
            case 6: put(d+20, uint16_t{48}); batch.lengths[i] = 120; break;
            case 7: put(d+20, uint16_t{57}); batch.lengths[i] = 138; break;
            case 8: put(d+22, uint16_t{UINT16_MAX}); break;
            case 9: --batch.lengths[i]; break;
            case 10: ++batch.lengths[i]; break;
            case 11: batch.lengths[i] = 7; break;
            case 12: batch.lengths[i] = UINT32_MAX; break;
            case 13: put(last, DAY); break;
            case 14: put(last, DAY+DAY_NS); break;
            case 15: last[46] = 4; break;
            case 16: last[47] = 0; break;
            case 17: last[46] = 3; break;
            case 18: put(last+44, uint16_t{0}); break;
            case 19: put(last+48, UINT64_MAX); break;
            case 20: batch.packet(i, 1, 31); break;
            case 21:
                e = batch.packet(i, 1, 1, 0, 48);
                entry(e, 0, DAY, 10, 10, 1, 255, 0);
                put(e+44, uint16_t{UINT16_MAX});
                break;
        }
    }
    Reference cpu(keys, DAY);
    for (auto method : methods) {
        const auto r = replay(batch, gpu, cpu, method, {0, 1});
        require(r.rejected_packets == batch.lengths.size() && !r.observations,
                "partial or missing packet rejection");
    }
}

uint16_t tag(uint64_t key) {
    return uint16_t(((key ^ (key >> 31)) * 0xa0761d6478bd642fULL) >> 48);
}

// A single resident key forces the Tag16 collision to target its own
// record. An all-miss packet consumes sequence without moving the clock.
void collision_and_drops(uint64_t key) {
    const Keys keys{key};
    constexpr auto policy = Unknown::DropUnknownObservation;
    Pipeline gpu(keys, 4, DAY, policy);
    uint64_t collision = 1;
    while (tag(collision) != tag(key) || collision == key) {
        ++collision;
    }
    Batch batch(4);
    entry(batch.packet(0, 1, 1), key, DAY);
    entry(batch.packet(1, 2, 1), collision, DAY + 9*BAR_NS);
    entry(batch.packet(2, 3, 1), key, DAY + BAR_NS);
    auto* e = batch.packet(3, 3, 2);
    entry(e, collision, DAY + BAR_NS);
    entry(e+56, key, DAY + BAR_NS);
    for (auto method : methods) {
        gpu.reset();
        Reference cpu(keys, DAY, policy);
        const auto r = replay(batch, gpu, cpu, method, {0});
        require(r.unknown_symbol_drops == 2 && r.rejected_packets == 1 &&
                r.bars == 1 && !r.gaps && r.observations == 2 &&
                gpu.decoded().back().wire_seq == 3, "all-miss or overlap handling");
    }
}

void membership(const Keys& keys, Unknown policy) {
    Pipeline gpu(keys, 4, DAY, policy);
    // Bit 63 is outside both fixture projection masks.
    Batch batch(4);
    auto* e = batch.packet(0, 1, 5, 2);
    entry(e, keys.back(), DAY);
    entry(e+56, keys[0] ^ (1ULL << 63), DAY);
    entry(e+112, keys.back() ^ (1ULL << 63), DAY);
    entry(e+168, 0, DAY);
    entry(e+224, keys[0], DAY);
    entry(batch.packet(1, 6, 1), keys[1], DAY+1);
    e = batch.packet(2, 7, 1, 0, 48);
    entry(e, 0, DAY+2, 10, 10, 1, 255, 1);
    if (keys.size() < UINT16_MAX) {
        put(e+44, uint16_t(keys.size()));
    } else {
        put(e+44, uint16_t{65534});
    }
    batch.packet(3, 0, 0);
    const std::vector<uint32_t> ids{0, 1, uint32_t(keys.size()-1)};
    for (auto method : methods) {
        gpu.reset();
        Reference cpu(keys, DAY, policy);
        const auto r = replay(batch, gpu, cpu, method, ids);
        const bool drop = policy == Unknown::DropUnknownObservation;
        require(r.rejected_packets == unsigned(!drop) + (keys.size() < UINT16_MAX) &&
                r.unknown_symbol_drops == (drop ? 3u : 0u), "unknown policy");
        if (drop) {
            require(gpu.decoded()[1].wire_seq == 5, "compaction changed wire sequence");
        }
    }
}

uint64_t transitions(Pipeline& gpu, const Keys& keys, Method method) {
    gpu.reset();
    Reference cpu(keys, DAY);
    std::vector<uint32_t> ids{0, 1, 2, uint32_t(keys.size()-1)};
    Batch prices(2);
    auto* e = prices.packet(0, 1, 7, 0, 48);
    entry(e, 0, DAY, 199, 201, 1, 255, 0);
    entry(e+48, 0, DAY, 199, 202, 1, 255, 1);
    entry(e+96, 0, DAY, INT64_MIN, 1, 1, 255, 1);
    entry(e+144, 0, DAY, INT64_MAX-1, INT64_MAX, 1, 255, 1);
    entry(e+192, 0, DAY, 1, INT64_MAX, 1, 255, 1);
    entry(e+240, 0, DAY, 5, 5, 1, 255, 1);
    put(e+240+32, UINT32_MAX);
    entry(e+288, 0, DAY, -1, 1, 1, 255, 1);
    entry(prices.packet(1, 8, 1, 2, 64), keys.back(), DAY+1);
    replay(prices, gpu, cpu, method, ids);
    const auto rows = gpu.decoded();
    require(rows[0].valid_quote && !rows[1].valid_quote && std::isnan(rows[2].bid) &&
            rows[3].valid_quote && !rows[4].valid_quote && !rows[5].valid_quote &&
            !rows[6].valid_quote && rows[7].book == ids.back(), "price validity");

    Batch clock(1);
    entry(clock.packet(0, 9, 1), keys[2], DAY + 6*BAR_NS, 101, 0, 2);
    require(replay(clock, gpu, cpu, method, ids).bars == 6, "bar count");
    same(gpu.snapshot({0})[0].previous, (0.0199 + 0.0201) * 0.5);
    entry(clock.packet(0, 10, 1), keys[2], DAY + 7*BAR_NS, 0, 0, 3, 17);
    replay(clock, gpu, cpu, method, ids);
    same(gpu.snapshot({0})[0].previous, missing);

    // Repeated books within a warp and across warps. A halt wins over
    // earlier quotes, a resume cannot revive them, a new quote can.
    Batch burst(32);
    uint64_t seq = 11;
    for (unsigned i = 0; i < 32; ++i) {
        e = burst.packet(i, seq, 30, 2);
        for (unsigned j = 0; j < 30; ++j) {
            entry(e + j*56, keys[j % 2], DAY + 8*BAR_NS, 20000+seq+j, 20002+seq+j,
                  j == 5 ? 2 : 1);
        }
        seq += 30;
    }
    entry(e+28*56, keys[0], DAY + 8*BAR_NS, 0, 0, 3, 2);
    entry(e+29*56, keys[0], DAY + 8*BAR_NS, 0, 0, 3, 17);
    replay(burst, gpu, cpu, method, ids);
    const auto halted = gpu.snapshot(ids);
    same(halted[0].mid, missing);
    require(halted[1].volume == 32*7, "lost trades");

    // 80 bar closes, including packet-internal cuts and ring wrap.
    Batch history(4);
    for (unsigned i = 0; i < 4; ++i) {
        e = history.packet(i, seq, 20, 2, 64);
        for (unsigned j = 0; j < 20; ++j) {
            const int64_t bid = 1000000 + int64_t((seq+j) * 137 % 997);
            entry(e+j*64, keys[0], DAY + (9 + i*20 + j)*BAR_NS, bid, bid+3);
        }
        seq += 20;
    }
    require(replay(history, gpu, cpu, method, ids).bars == 80, "straddling bars");
    require(gpu.snapshot({0})[0].volatility > 0, "missing rolling volatility");
    Batch gap(4);
    entry(gap.packet(0, seq+1, 1), keys[1], DAY + 89*BAR_NS);
    entry(gap.packet(1, seq+1, 1), keys[2], DAY + 89*BAR_NS);
    entry(gap.packet(2, seq+2, 1), keys[2], DAY);
    entry(gap.packet(3, seq+2, 1), keys[2], DAY + 90*BAR_NS);
    const auto r = replay(gap, gpu, cpu, method, ids);
    require(r.gaps == 1 && r.rejected_packets == 2, "sequence or time order");
    same(gpu.snapshot({0})[0].previous, missing);
    entry(clock.packet(0, seq+3, 1), keys[1], DAY + 210*BAR_NS);
    require(replay(clock, gpu, cpu, method, ids).bars == 120, "long jump");
    return seq + 4;
}

} // namespace

void validate(const Keys& keys) {
    for (int e = -63; e <= 63; ++e) {
        for (int i = 0; i <= 100; ++i) {
            const double x = std::ldexp(1.0+i/100.0, e);
            const double y = std::log(x);
            require(std::abs(natural_log(x) - y) <= 5e-16 * std::abs(y), "log accuracy");
        }
    }

    collision_and_drops(keys[0]);
    membership(keys, Unknown::RejectPacket);
    membership(keys, Unknown::DropUnknownObservation);
    Pipeline gpu(keys, 4096, DAY);
    all_keys(gpu, keys);
    malformed(gpu, keys);
    uint64_t next = 0;
    for (auto method : methods) {
        next = transitions(gpu, keys, method);
    }
    const auto before = gpu.snapshot({1})[0];
    auto replacement = keys;
    replacement[2] = 0;
    gpu.reload(replacement);
    compare(before, gpu.snapshot({1})[0]);
    compare(State{}, gpu.snapshot({2})[0]);
    Batch update(4);
    entry(update.packet(0, next-1, 1), keys[1], DAY + 211*BAR_NS);
    entry(update.packet(1, next, 1), keys[1], DAY + 209*BAR_NS);
    entry(update.packet(2, next, 1), keys[2], DAY + 211*BAR_NS);
    entry(update.packet(3, next, 1), 0, DAY + 211*BAR_NS);
    Input input(update);
    const auto result = gpu.run(input.slots.get(), input.lengths.get(), 4);
    require(result.rejected_packets == 3 && result.observations == 1 &&
            !result.gaps && result.bars == 1 && gpu.decoded().front().book == 2,
            "reload membership or session clock");
    std::cout << "PASS CPU/GPU bit parity, directory size " << keys.size() << '\n';
}

} // namespace sbe
