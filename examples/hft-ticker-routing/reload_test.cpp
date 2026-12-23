// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "Vreload_router.h"
#include <array>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Word = std::uint32_t;
using Key = std::uint64_t;
struct Probe {
    Key key;
    Word slot;
    bool hit;
};

struct Image {
    Word mode, mask;
    std::array<Word, 5> seeds;
    Key bitmap;
    std::array<std::vector<Key>, 3> banks;
    std::vector<Probe> queries;

    explicit Image(std::istream& in) {
        Word n, m1, m2, count;
        in >> std::hex >> mode >> n >> mask;
        for (auto& seed : seeds) in >> seed;
        in >> m1 >> m2 >> bitmap >> count;
        if (!count || !n || !m1 || !m2 || m1 > 65536 || m2 > 65536 || n > 65536) {
            throw std::runtime_error("invalid reload dimensions");
        }
        banks[0].resize(m1);
        banks[1].resize(m2);
        banks[2].resize(n);
        for (auto& bank : banks) {
            for (auto& word : bank) in >> word;
        }
        queries.resize(count);
        for (auto& q : queries) in >> q.key >> q.slot >> q.hit;
    }
};

enum Command { Freeze = 1, Begin = 2, Seal = 4, Activate = 8, Resume = 16, ReadWord = 32 };
enum State { Empty, Run, Drain, Quiet, Config, Validate, Load, Complete };

class Bench {
    Vreload_router dut;
    struct Expected {
        unsigned due;
        Word epoch;
        Probe probe;
    };
    std::deque<Expected> pending;
    const Image* source = nullptr;
    unsigned cycle = 0, latency = 0, next = 0, serial = 0;
    Word epoch = 0;

    void require(bool ok, const std::string& reason) const {
        if (!ok) throw std::runtime_error("cycle " + std::to_string(cycle) +
                                         " epoch " + std::to_string(epoch) + " " + reason);
    }

    // Check every edge, including all AXI and loader handshakes. A source
    // enabled during freeze must hold its first key until reactivation.
    void tick() {
        dut.valid_in = source && next < source->queries.size();
        dut.key_in = dut.valid_in ? source->queries[next].key : ~Key(cycle);
        dut.clk = 0;
        dut.eval();
        if (dut.reset) {
            pending.clear();
        } else if (dut.valid_in) {
            require(!next || dut.ready_in, "gap in query stream");
            if (dut.ready_in) {
                pending.push_back({cycle + latency, epoch, source->queries[next++]});
            }
        }
        dut.clk = 1;
        dut.eval();
        const bool due = !pending.empty() && pending.front().due == cycle;
        require(dut.valid_out == due && (due || !dut.hit_out), "valid, bubble or reset");
        if (due) {
            const auto& want = pending.front();
            if (dut.hit_out != want.probe.hit || dut.index_out != want.probe.slot ||
                dut.epoch_out != want.epoch) {
                std::cerr << "key=" << std::hex << want.probe.key << std::dec
                          << " expected epoch/slot/hit " << want.epoch << '/'
                          << want.probe.slot << '/' << want.probe.hit << " got "
                          << dut.epoch_out << '/' << dut.index_out << '/'
                          << unsigned(dut.hit_out) << '\n';
                require(false, "incorrect query result");
            }
            pending.pop_front();
            ++checked;
            hits += dut.hit_out;
        }
        ++cycle;
    }

    void reset() {
        source = nullptr;
        dut.reset = 1;
        tick();
        dut.reset = 0;
        dut.eval();
        require(!dut.s_axi_bvalid && !dut.s_axi_rvalid, "stale bus response");
    }

    void write(Word address, Word data, bool error = false, Word strobes = 15) {
        // Vary the order of address and data. Present both simultaneously
        // for FREEZE so it executes on the last query of a full pipeline.
        const auto order = address == 4 && data == Freeze ? 0u : ++serial % 3;
        dut.s_axi_awaddr = address;
        dut.s_axi_wdata = data;
        dut.s_axi_wstrb = strobes;
        bool aw = false, w = false;
        for (unsigned i = 0; !aw || !w; ++i) {
            require(i < 32 && !dut.s_axi_bvalid, "write handshake");
            dut.s_axi_awvalid = !aw && (order != 1 || i >= 2);
            dut.s_axi_wvalid = !w && (order != 2 || i >= 2);
            aw |= dut.s_axi_awvalid && dut.s_axi_awready;
            w |= dut.s_axi_wvalid && dut.s_axi_wready;
            tick();
        }
        dut.s_axi_awvalid = dut.s_axi_wvalid = 0;
        for (unsigned i = 0; !dut.s_axi_bvalid; ++i) {
            require(i < 32, "B timeout");
            tick();
        }
        for (unsigned i = 0; i < serial % 3; ++i) {
            require(dut.s_axi_bvalid && dut.s_axi_bresp == (error ? 2 : 0), "B stall");
            tick();
        }
        require(dut.s_axi_bvalid && dut.s_axi_bresp == (error ? 2 : 0),
                "write response at " + std::to_string(address));
        dut.s_axi_bready = 1;
        tick();
        dut.s_axi_bready = 0;
    }

    Word read(Word address, bool error = false) {
        dut.s_axi_araddr = address;
        dut.s_axi_arvalid = 1;
        for (unsigned i = 0; !dut.s_axi_arready; ++i) {
            require(i < 32, "AR timeout");
            tick();
        }
        const auto busy = pending.size();
        tick();
        dut.s_axi_arvalid = 0;
        for (unsigned i = 0; !dut.s_axi_rvalid; ++i) {
            require(i < 32, "R timeout");
            tick();
        }
        const Word result = dut.s_axi_rdata;
        tick();
        require(dut.s_axi_rvalid && dut.s_axi_rdata == result &&
                dut.s_axi_rresp == (error ? 2 : 0), "read response");
        if (address == 0x14) require(busy == result, "busy count");
        dut.s_axi_rready = 1;
        tick();
        dut.s_axi_rready = 0;
        return result;
    }

    void wait(State state) {
        for (unsigned i = 0; i < 128; ++i) {
            if ((read(8) & 15u) == state) return;
        }
        require(false, "state timeout waiting for " + std::to_string(state));
    }

    void configure(const Image& img, Word generation, Word loader) {
        write(4, Begin);
        write(0x30, generation);
        write(0x34, img.mode);
        write(0x38, img.banks[2].size());
        write(0x3c, img.mask);
        for (Word i = 0; i < 5; ++i) write(0x40 + i * 4, img.seeds[i]);
        require(read(0x54) == img.seeds[2], "shift alias");
        for (Word i = 0; i < 2; ++i) {
            const Word size = img.banks[i].size();
            write(0x58 + i * 4, size);
            write(0x60 + i * 4, (img.mode & 8) ? 0 : size - 1);
        }
        write(0x68, Word(img.bitmap));
        write(0x6c, Word(img.bitmap >> 32));
        write(0x70, loader);
        require(read(0x98) == 0xffff, "config coverage");
    }

    void stream(Word bank, Word address, Key data) {
        dut.wr_bank_sel = bank;
        dut.wr_addr = address;
        dut.wr_data = data;
        dut.wr_en = 1;
        for (unsigned i = 0; !dut.wr_ready; ++i) {
            require(i < 32, "stream timeout");
            tick();
        }
        tick();
        dut.wr_en = 0;
    }

    // A read of the write-only command register must veto ACTIVATE
    // whether AR is accepted on the permission check or the commit edge.
    void activation_faults() {
        const Word previous = read(0x10);
        for (bool on_execute : {false, true}) {
            dut.s_axi_awaddr = 4;
            dut.s_axi_wdata = Activate;
            dut.s_axi_wstrb = 15;
            dut.s_axi_awvalid = dut.s_axi_wvalid = 1;
            require(dut.s_axi_awready && dut.s_axi_wready, "ACTIVATE handshake");
            tick();
            dut.s_axi_awvalid = dut.s_axi_wvalid = 0;
            dut.s_axi_araddr = 4;
            require(dut.s_axi_arready, "fault read during decode");
            dut.s_axi_arvalid = !on_execute;
            tick();
            require(!dut.s_axi_bvalid && dut.s_axi_arready == on_execute,
                    "ACTIVATE decode timing");
            dut.s_axi_arvalid = on_execute;
            tick();
            dut.s_axi_arvalid = 0;
            require(dut.s_axi_rvalid && dut.s_axi_rresp == 2 &&
                    dut.s_axi_bvalid && dut.s_axi_bresp == 2, "ACTIVATE fault responses");
            dut.s_axi_bready = dut.s_axi_rready = 1;
            tick();
            dut.s_axi_bready = dut.s_axi_rready = 0;
            require((read(0x0c) & 1) && (read(8) & 15) == Complete &&
                    read(0x10) == previous && !dut.ready_in && (read(0x0c) & 1),
                    "ACTIVATE ignored sticky bus error");
            write(0x0c, 0x3ff);
            require(!read(0x0c), "ACTIVATE error clear");
        }
    }

    void load(const Image& img, Word generation, Word loader) {
        configure(img, generation, loader);
        write(4, Seal);
        wait(Load);
        for (Word bank = 0; bank < 3; ++bank) {
            if (loader != 1) {
                write(0x74, bank);
                write(0x78, 0);
            }
            Word address = 0;
            for (Key word : img.banks[bank]) {
                if (loader == 1) {
                    stream(bank, address++, word);
                } else {
                    write(0x7c, Word(word));
                    if (bank == 2) write(0x80, Word(word >> 32));
                }
            }
        }
        wait(Complete);
        for (Word bank = 0; bank < 3; ++bank) {
            const Word size = img.banks[bank].size();
            require(read(0x84 + bank * 4) == size, "written count");
            write(0x74, bank);
            for (Word addr : {0u, size - 1}) {
                write(0x78, addr);
                write(4, ReadWord);
                for (unsigned i = 0; !(read(8) & (1u << 9)); ++i) {
                    require(i < 32, "readback timeout");
                }
                const Word low = read(0x90);
                const Key word = low | (Key(read(0x94)) << 32);
                require(word == img.banks[bank][addr], "readback mismatch");
            }
        }
        require(!read(0x0c), "load error");
        if (generation == 2) activation_faults();
        write(4, Activate);
        wait(Run);
        require(read(0x10) == generation, "activation");
    }

    void start(const Image& img, Word generation) {
        source = &img;
        next = 0;
        epoch = generation;
    }

    void finish() {
        const auto count = source->queries.size();
        for (unsigned i = 0; next + 3 < count; ++i) {
            require(i < count, "admission timeout");
            tick();
        }
        write(4, Freeze);
        require(next == count && !dut.ready_in, "freeze edge");
        source = nullptr;
    }

    void drain() {
        require(read(0x14) > 0, "empty pipeline at freeze");
        while (read(0x14)) require(!dut.ready_in, "early admission");
        wait(Quiet);
        require(pending.empty() && !next && !dut.ready_in, "drain");
    }

    // Failure paths run before either equity epoch and end in reset.
    void negatives(const Image& img) {
        write(0x10, 1, true);
        write(0x04, Begin, true, 3);
        read(0x01, true);
        read(0x10000, true);
        // Accept only AW, complete a simultaneous read, then cancel the
        // pending half-write on reset. The next transaction starts afresh.
        dut.s_axi_awvalid = 1;
        dut.s_axi_awaddr = 4;
        tick();
        dut.s_axi_awvalid = 0;
        require(!dut.s_axi_awready && !read(0x14), "split write");
        reset();
        write(4, Begin);
        write(4, Seal);
        wait(Config);
        require(read(0x0c) != 0, "accepted incomplete configuration");
        configure(img, 2, 1);
        write(4, Seal);
        wait(Config);
        require(read(0x0c) != 0, "accepted wrong epoch");
        configure(img, 1, 1);
        write(0x68, UINT32_MAX);
        write(0x6c, UINT32_MAX);
        write(4, Seal);
        wait(Config);
        require(read(0x0c) != 0, "accepted overfull bitmap");
        configure(img, 1, 1);
        write(4, Seal);
        wait(Load);
        write(4, Activate, true);
        write(0x0c, 0x3ff);
        stream(0, 0x10000, 0); // bit 16 cannot alias address zero
        require(read(0x0c) && !read(0x84), "out of order stream");
        write(0x0c, 0x3ff);
        require(!dut.wr_ready, "failed stream did not stop");
        reset();

        // An out-of-bounds candidate for zero reads safe address zero.
        // Its matching zero tag must not override the failed bounds check.
        std::istringstream padding("30 1 3 1 1 0 0 0 2 2 0 1 "
                                   "1 0 0 0 0 "
                                   "0 1 0");
        Image tiny(padding);
        configure(tiny, 1, 0);
        write(0x60, 3);
        write(4, Seal);
        wait(Config);
        require(read(0x0c) != 0, "accepted wrong mask");
        configure(tiny, 1, 0);
        write(4, Seal);
        wait(Load);
        for (Word bank : {0u, 1u}) {
            write(0x74, bank);
            write(0x78, 0);
            write(0x7c, 0);
            write(0x7c, 0);
        }
        write(0x74, 2);
        write(0x78, 0);
        write(0x80, 0, true);
        write(0x7c, 42);
        write(0x78, 0, true);
        write(4, Activate, true);
        require(!read(0x8c), "torn tag");
        reset();
        load(tiny, 1, 0);
        write(0x40, 1, true);
        start(tiny, 1);
        for (unsigned i = 0; i <= latency; ++i) tick();
        require(checked == 1 && !hits, "padding");
        checked = 0;
        write(4, Freeze);
        wait(Quiet);
        write(4, Resume);
        wait(Run);
        start(tiny, 1);
        tick();
        require(next == 1, "resume");
        reset();
        for (unsigned i = 0; i <= latency; ++i) tick();
        require(!read(0x14) && !dut.ready_in, "reset with query in flight");
    }

public:
    unsigned checked = 0, hits = 0;

    Bench() {
        dut.s_axi_awvalid = dut.s_axi_wvalid = dut.s_axi_arvalid = 0;
        dut.s_axi_bready = dut.s_axi_rready = dut.wr_en = 0;
        reset();
        require(read(0) == 0x50480001, "ABI");
        latency = read(0x18);
        require(latency > 0 && latency < 256, "latency");
    }

    void run(std::istream& in, bool single) {
        Image current(in);
        if (single) {
            load(current, 1, 1);
            start(current, 1);
            for (unsigned i = 0; i < current.queries.size() + latency; ++i) tick();
            require(checked == current.queries.size() && pending.empty(), "coverage");
        } else {
            negatives(current);
            load(current, 1, 0);
            start(current, 1);
            const bool tdp = (read(0x1c) & (1u << 11)) != 0;
            for (Word generation = 1; generation <= 14; ++generation) {
                finish();
                const auto count = current.queries.size();
                next = 0;
                if (generation < 14) {
                    current = Image(in);
                    start(current, generation + 1);
                }
                drain();
                if (generation <= 2) {
                    require(count == 25000 && checked == generation * 25000 &&
                            hits == generation * 10000, "equity coverage");
                    std::cout << "epoch " << generation << " 25000 consecutive outputs, "
                              << "10000 hits, 15000 misses, II=1\n";
                }
                if (generation < 14) {
                    load(current, generation + 1, generation == 2 && tdp ? 2 : 1);
                }
            }
            require(checked == 50000 + 12 * 3117, "matrix coverage");
        }
        dut.final();
        std::cout << checked << " checked, " << hits << " hits, latency=" << latency << '\n';
    }
};

int main(int argc, char** argv) try {
    Verilated::commandArgs(argc, argv);
    const bool single = argc == 3 && std::string(argv[1]) == "--image";
    if (!single && argc > 1 && std::string(argv[1]).rfind("+verilator+", 0) != 0)
        throw std::invalid_argument("expected [--image file]");
    std::ifstream in;
    in.exceptions(std::ios::failbit | std::ios::badbit);
    in.open(single ? argv[2] : "reload.txt");
    Bench bench;
    bench.run(in, single);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
