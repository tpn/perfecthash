// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "Vpilot_router.h"
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Word = std::uint32_t;
using Key = std::uint64_t;
constexpr Word count = 1500000;
constexpr Word parts = 15, buckets = 27473, slots = 101440;
constexpr Word pilots = parts * buckets, remaps = parts * slots - count;
constexpr Word delay = 8;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static Word tag16(Key key) {
    const Key product = (key ^ (key >> 31)) * 0xa0761d6478bd642fULL;
    return Word(product >> 48);
}

struct Record {
    Key key;
    Word book, tag;
};
struct Query {
    Key key;
    Word slot;
};

struct Image {
    Key seed;
    std::vector<Word> remap, pilot;
    std::vector<Record> records;
    std::vector<Query> queries;

    Image() {
        std::ifstream file("pilot.bin", std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        auto get = [&](unsigned n) {
            unsigned char bytes[8];
            file.read(reinterpret_cast<char*>(bytes), n);
            Key value = 0;
            while (n) value = (value << 8) | bytes[--n];
            return value;
        };
        require(get(4) == 0x314f4850 && get(4) == count && get(4) == parts &&
                get(4) == buckets && get(4) == slots, "wrong image geometry");
        seed = get(8);
        for (Word i = 0; i < remaps; ++i) {
            remap.push_back(Word(get(4)));
            require(remap.back() < count, "invalid remap");
        }
        for (Word i = 0; i < pilots; ++i) pilot.push_back(Word(get(1)));
        for (Word i = 0; i < count; ++i) {
            const Word tag = Word(get(2));
            const Key key = get(8);
            records.push_back({key, Word(get(4)), tag});
        }
        while (file.peek() != std::char_traits<char>::eof()) {
            queries.push_back({get(8), Word(get(4))});
            require(queries.back().slot < count, "invalid oracle slot");
        }
        require(queries.size() > 2 * count + 2 && !queries[2 * count].key &&
                queries[2 * count + 1].key == UINT64_MAX, "incomplete trace");
        for (Word i = 0; i < count; ++i) {
            const auto& q = queries[i];
            const auto& r = records[q.slot];
            require(r.key == q.key && r.book == i, "misaligned external books");
        }
    }
};

struct Token {
    Word id, cycle;
    Query query;
};
enum class Test {
    Hits, Unknowns, Directed, Stalls, BusError, BadId, BadEpoch, Replacement
};

class Simulation {
    const Image& image;
    const Word tag_width;
    Vpilot_router dut;
    Word epoch = 0, next_id = 0;
    void edge() {
        dut.clk = 1;
        dut.eval();
        dut.clk = 0;
        dut.eval();
    }

    void reset() {
        dut.reset = 1;
        dut.in_valid = dut.load_valid = dut.rsp_valid = 0;
        dut.req_ready = dut.out_ready = 0;
        dut.clk = 0;
        dut.eval();
        edge();
        dut.reset = 0;
        dut.load_epoch = ++epoch;
        next_id = 0;
        edge();
        require(dut.load_ready && !dut.active && !dut.out_valid &&
                !dut.candidate_valid && !dut.req_valid && !dut.in_ready &&
                !dut.protocol_error && !dut.load_error, "reset");
    }

    void load(Key data, bool last = false) {
        require(dut.load_ready && !dut.active && !dut.in_ready &&
                !dut.candidate_valid && !dut.out_valid, "unexpected load state");
        dut.load_data = data;
        dut.load_last = last;
        dut.load_valid = 1;
        edge();
    }

    Word tag(Key key) const {
        return tag16(key) >> (16 - tag_width);
    }

public:
    Simulation(const Image& data, Word width) : image(data), tag_width(width) {
        dut.eval();
        require(dut.tag_width == width, "compiled tag width mismatch");
    }
    ~Simulation() { dut.final(); }

    void invalid_images() {
        reset();
        load(image.seed, true);
        require(dut.load_error && !dut.load_ready, "early last accepted");
        reset();
        load(image.seed);
        load(256);
        require(dut.load_error, "wide pilot accepted");
        reset();
        load(image.seed);
        for (Word p : image.pilot) load(p);
        load(count);
        require(dut.load_error, "bad remap accepted");
    }

    void start() {
        reset();
        load(image.seed);
        for (Word p : image.pilot) load(p);
        for (Word r : image.remap) load(r);
        for (Word i = 0; i < count; ++i) {
            const auto& r = image.records[i];
            const Word stored = r.tag >> (16 - tag_width);
            require(tag(r.key) == stored, "incorrect stored tag");
            load(stored, i == count - 1);
        }
        require(!dut.active && !dut.load_ready, "early activation");
        dut.load_valid = 0;
        edge();
        require(dut.active && dut.idle && !dut.load_ready, "activation");
    }

    void abort_pending() {
        // Occupy the pipeline and hold a verifier request over reset.
        dut.in_valid = 1;
        for (Word i = 0; i < 128; ++i) {
            dut.key_in = image.queries[i].key;
            edge();
        }
        require(dut.req_valid && !dut.idle, "reset test needs a stalled read");
        reset();
        for (Word i = 0; i < 128; ++i) {
            edge();
            require(!dut.req_valid && !dut.candidate_valid && !dut.out_valid,
                    "stale token after reset");
        }
    }

    void run(Test mode, Word start, Word n) {
        const bool stalls = mode == Test::Stalls;
        const bool poison = mode == Test::BadId || mode == Test::BadEpoch;
        const bool fault = poison || mode == Test::BusError;
        std::deque<Token> pipeline, requests, replies, retire;
        Word accepted = 0, checked = 0, sent = 0, answered = 0, misses = 0;
        Word remapped = 0, blocked = 0, cycle = 0;
        bool holding_in = false, holding_req = false, holding_out = false;
        auto check = [&](bool ok, const char* what) {
            if (!ok) throw std::runtime_error(std::string(what) + " at cycle " +
                std::to_string(cycle) + ", accepted " + std::to_string(accepted) +
                ", checked " + std::to_string(checked));
        };
        // For BadId, let four reads through and stall the fifth until
        // the malformed first reply retires. A joint reset cancels the tail.
        const bool queued_fault = mode == Test::BadId;
        while (checked != (queued_fault ? 1 : n)) {
            check(cycle < 4*n + 1024, "timeout");
            // Stall request issue long enough to fill the entire window.
            // Alternate true members, natural misses and a forced collision.
            Word probe = start + accepted;
            if (stalls) {
                if (accepted % 3 == 1) probe += count;
                if (accepted % 3 == 2) probe = Word(image.queries.size() - 1);
            }
            dut.in_valid = accepted < n && (!stalls || holding_in || cycle % 13 != 3);
            dut.key_in = dut.in_valid ? image.queries[probe].key : 0;
            dut.req_ready = queued_fault ? sent < 4 :
                            !stalls || (cycle > 400 && cycle % 7 != 1);
            dut.out_ready = !stalls || cycle % 5 > 1;
            dut.rsp_valid = !replies.empty() && replies.front().cycle <= cycle;
            if (dut.rsp_valid) {
                const auto& t = replies.front();
                const auto& r = image.records[t.query.slot];
                dut.rsp_epoch = epoch + (mode == Test::BadEpoch);
                dut.rsp_id = t.id + (mode == Test::BadId);
                dut.rsp_key = r.key;
                dut.rsp_book = r.book;
                dut.rsp_error = mode == Test::BusError;
            }
            dut.eval();
            check(!holding_req || dut.req_valid, "dropped request");
            check(!holding_out || dut.out_valid, "dropped result");
            holding_in = dut.in_valid && !dut.in_ready;
            holding_req = dut.req_valid && !dut.req_ready;
            holding_out = dut.out_valid && !dut.out_ready;
            if (dut.in_valid && dut.in_ready) {
                Token t{next_id++, cycle, image.queries[probe]};
                ++accepted;
                pipeline.push_back(t);
                retire.push_back(t);
            } else if (dut.in_valid) {
                check(stalls && retire.size() == 256, "unexpected backpressure");
                ++blocked;
            }

            if (dut.req_valid) {
                check(!requests.empty(), "spurious read");
                auto t = requests.front();
                check(dut.req_epoch == epoch && dut.req_id == t.id &&
                      dut.req_slot == t.query.slot, "wrong read");
                if (mode == Test::Hits) check(cycle == t.cycle + 92, "request II");
                if (dut.req_ready) {
                    t.cycle = cycle + delay + (stalls && t.id % 17 == 0 ? 13 : 0);
                    replies.push_back(t);
                    requests.pop_front();
                    ++sent;
                }
            }
            if (dut.rsp_valid && dut.rsp_ready) {
                replies.pop_front();
                ++answered;
            }
            if (dut.out_valid) {
                check(!retire.empty(), "spurious result");
                const auto& t = retire.front();
                const auto& r = image.records[t.query.slot];
                const bool hit = t.query.key == r.key && !fault;
                check(dut.out_id == t.id && dut.out_slot == t.query.slot &&
                      dut.out_hit == hit && dut.out_error == fault &&
                      dut.out_book == (hit ? r.book : UINT32_MAX), "result");
                if (mode == Test::Hits)
                    check(cycle == t.cycle + 94 + delay, "result latency/II");
                if (dut.out_ready) {
                    misses += !hit;
                    ++checked;
                    retire.pop_front();
                }
            }

            edge();
            const bool due = !pipeline.empty() && pipeline.front().cycle + 90 == cycle;
            check(dut.candidate_valid == due, "candidate latency");
            if (due) {
                const auto& t = pipeline.front();
                const auto& r = image.records[t.query.slot];
                const bool verify = tag(t.query.key) == tag(r.key);
                check(dut.candidate_slot == t.query.slot &&
                      dut.candidate_verify == verify, "candidate value");
                if (verify) requests.push_back(t);
                remapped += dut.candidate_overflow;
                pipeline.pop_front();
            }
            ++cycle;
        }
        if (queued_fault) {
            check(holding_req && requests.size() > 1 && replies.size() == 3 &&
                  !pipeline.empty() && accepted == n, "fault coverage");
            const auto& held = requests.front();
            dut.req_ready = 1;
            dut.eval();
            check(dut.req_valid && dut.req_id == held.id &&
                  dut.req_slot == held.query.slot && dut.req_epoch == epoch,
                  "changed stalled read after fault");
            edge();
            for (Word i = 0; i < 128; ++i) {
                check(dut.protocol_error && !dut.in_ready && !dut.req_valid &&
                      !dut.rsp_ready && !dut.out_valid, "traffic after fault");
                edge();
            }
            return;
        }
        check(dut.idle && pipeline.empty() && retire.empty() && requests.empty()
              && replies.empty() && sent == answered && accepted == n &&
              !dut.out_valid && !dut.req_valid, "incomplete drain");
        check(dut.protocol_error == poison && dut.in_ready != poison, "fault state");
        if (stalls) check(blocked != 0, "window never full");
        if (mode == Test::Hits) {
            check(!misses && sent == n && remapped && remapped < n, "hit coverage");
            std::cout << "Tag" << unsigned(dut.tag_width) << ": " << n
                      << " consecutive hits, II=1, " << remapped
                      << " remapped, candidate +90, output transfer +"
                      << 94 + delay << '\n';
        }
        if (mode == Test::Unknowns) {
            check(misses == n, "false positive");
            std::cout << sent << " verifier reads for " << n
                      << " distinct unknown strikes, 0 false hits\n";
        }
        if (mode == Test::Replacement)
            check(misses == 1 && sent == 1, "replacement coverage");
        if (mode == Test::Directed)
            check(misses == n && sent && tag(image.queries.back().key) ==
                  tag(image.records[image.queries.back().slot].key), "collision");
    }
};

int main(int argc, char** argv) try {
    const std::string width = argc == 2 ? argv[1] : "";
    require(width == "8" || width == "16", "usage: Vpilot_router 8|16");
    Image image;
    Verilated::randSeed(123);
    Verilated::randReset(2);
    auto sim = std::make_unique<Simulation>(image, width == "8" ? 8 : 16);
    sim->invalid_images();
    sim->start();
    sim->abort_pending();
    sim->start();
    sim->run(Test::Hits, 0, count);
    sim->run(Test::Unknowns, count, count);
    sim->run(Test::Directed, 2 * count, Word(image.queries.size()) - 2 * count);
    sim->run(Test::Stalls, 0, 4096);
    sim->run(Test::BusError, 0, 1);
    sim->run(Test::BadId, 0, 100);

    // Replace a member with an absent strike mapped by the C oracle
    // to that same slot. Choose distinct tags at both widths.
    const Word first = Word(image.queries.size());
    for (Word i = count; i < 2 * count; ++i) {
        const Query added = image.queries[i];
        auto& record = image.records[added.slot];
        const Word next = tag16(added.key);
        if ((next >> 8) == (record.tag >> 8)) continue;
        image.queries.push_back(added);
        image.queries.push_back({record.key, added.slot});
        record = {added.key, record.book, next};
        break;
    }
    require(image.queries.size() == first + 2, "no replacement pair");
    sim->start();
    sim->run(Test::Replacement, first, 2);
    sim->run(Test::BadEpoch, first, 1);
    std::cout << "Collision, backpressure, reload and verifier fault checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
