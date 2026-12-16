// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "Vrouter.h"
#include <algorithm>
#include <string>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

struct Vector {
    std::uint64_t key;
    unsigned index;
    bool hit;
};

int main(int argc, char** argv) try {
    Vrouter dut;
    unsigned cycle = 0, checked = 0, hits = 0, run = 0, longest = 0;
    struct Expected { unsigned due; Vector value; };
    std::deque<Expected> pending;
    auto tick = [&](bool reset, const Vector* in) {
        dut.reset = reset;
        dut.valid_in = in != nullptr;
        dut.key_in = in ? in->key : ~std::uint64_t(cycle);
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
        if (reset) pending.clear();
        else if (in) pending.push_back({cycle + 5, *in});
        const bool due = !pending.empty() && pending.front().due == cycle;
        if (dut.valid_out != due || (!due && dut.hit)) {
            throw std::runtime_error("valid or reset mismatch at " + std::to_string(cycle));
        }
        if (due) {
            const auto& want = pending.front().value;
            if (dut.hit != want.hit || dut.index_out != want.index) {
                throw std::runtime_error("hit or index mismatch at " + std::to_string(cycle));
            }
            ++checked;
            hits += dut.hit;
            longest = std::max(longest, ++run);
            pending.pop_front();
        } else {
            run = 0;
        }
        ++cycle;
    };
    tick(true, nullptr);
    if (argc == 2 && std::string(argv[1]) == "--padding") {
        const Vector padding{0, 10000, false};
        tick(false, &padding);
        for (unsigned i = 0; i < 5; ++i) tick(false, nullptr);
        if (checked != 1 || hits) throw std::runtime_error("padding mismatch");
        dut.final();
        return 0;
    }
    std::ifstream input("vectors.txt");
    std::vector<Vector> vectors;
    Vector v{};
    while (input >> std::hex >> v.key >> v.index >> v.hit) vectors.push_back(v);
    if (vectors.size() != 40000) throw std::runtime_error("bad vectors");

    for (unsigned i = 0; i < 5; ++i) tick(false, &vectors[i]);
    tick(true, &vectors[5]);
    for (const auto& x : vectors) tick(false, &x);
    for (unsigned i = 0; i < 100; ++i) {
        tick(false, nullptr);
        tick(false, &vectors[i % 2 ? i : 10000 + i]);
    }
    for (unsigned i = 0; i < 6; ++i) tick(false, nullptr);
    if (!pending.empty() || checked != 40100 || hits != 10050 || longest != 40000) {
        throw std::runtime_error("coverage mismatch");
    }
    std::cout << checked << " checked, " << hits << " hits, " << longest
              << " consecutive outputs, II=1, latency=5 clocks\n";
    dut.final();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
