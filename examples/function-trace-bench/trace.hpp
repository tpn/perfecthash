// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "lookup.hpp"
#include "workload.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <unordered_map>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Counts = std::vector<uint64_t>;

inline Keys readKeys(const std::string &path)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    auto size = input.tellg();
    if (size <= 0 || size % 4 || size / 4 > 1048576) {
        throw std::runtime_error("expected 1..1048576 little-endian uint32 keys");
    }
    Keys keys(size / 4);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(keys.data()), size) ||
        std::adjacent_find(keys.begin(), keys.end(), std::greater_equal<>()) != keys.end()) {
        throw std::runtime_error("expected sorted unique keys");
    }
    return keys;
}

struct Trace {
    struct Window {
        size_t start;
        uint32_t phase;
        Clock::duration stamp;
    };

    Keys events;
    std::vector<Window> windows;
    Clock::time_point start = Clock::now();

    void phase(unsigned id)
    {
        windows.push_back({events.size(), id, Clock::now() - start});
    }

    void record(uint32_t rva)
    {
        if (events.size() - windows.back().start == 65536) {
            phase(windows.back().phase);
        }
        events.push_back(rva);
    }

    void zipf(const Keys &keys, unsigned count)
    {
        std::mt19937 random(13);
        unsigned octaves = 1;
        for (auto n = keys.size(); n > 1; n >>= 1) {
            ++octaves;
        }
        for (unsigned i = 0; i < 4; ++i) {
            phase(i);
            for (unsigned j = 0; j < count; ++j) {
                unsigned width, rank;
                do {
                    width = 1u << (random() % octaves);
                    rank = width - 1 + (random() & (width - 1));
                } while (rank >= keys.size());
                record(keys[(rank + i * keys.size() / 4) % keys.size()]);
            }
        }
    }

    // Keep the hot replay loop over a contiguous uint32_t vector.
    void load(const std::string &path)
    {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        auto bytes = input.tellg();
        if (bytes <= 0 || bytes % 6) {
            throw std::runtime_error("missing, empty or truncated <IH trace");
        }
        input.seekg(0);
        events.reserve(bytes / 6);
        int last = -1;
        char block[6 * 8192];
        while (input) {
            input.read(block, sizeof(block));
            for (std::streamsize pos = 0; pos + 6 <= input.gcount(); pos += 6) {
                uint32_t rva;
                uint16_t id;
                std::memcpy(&rva, block + pos, 4);
                std::memcpy(&id, block + pos + 4, 2);
                if (id != last && id != last + 1) {
                    throw std::runtime_error("invalid trace window");
                }
                last = id;
                events.push_back(rva);
            }
        }
        if (events.size() != static_cast<size_t>(bytes / 6)) {
            throw std::runtime_error("incomplete trace");
        }
    }

    void save(const fs::path &path) const
    {
        auto sidecar = path.parent_path() / "windows.csv";
        if (path == sidecar || windows.size() > 65536) {
            throw std::runtime_error("invalid capture path or window count");
        }
        if (fs::exists(path) || fs::exists(sidecar)) {
            throw std::runtime_error("choose a fresh capture path and windows.csv");
        }
        std::ofstream output(path, std::ios::binary);
        // The new file can also be visible as windows.csv on a caseless volume.
        if (!output || fs::exists(sidecar)) {
            throw std::runtime_error("cannot create separate capture files");
        }
        std::ofstream times(sidecar);
        if (!times) {
            throw std::runtime_error("cannot create windows.csv");
        }
        times << "window,phase,timestamp_ns\n";
        for (size_t i = 0; i < windows.size(); ++i) {
            uint16_t id = static_cast<uint16_t>(i);
            auto &w = windows[i];
            times << id << ',' << w.phase << ','
                  << std::chrono::duration_cast<std::chrono::nanoseconds>(w.stamp).count()
                  << '\n';
            size_t end = i+1 < windows.size() ? windows[i+1].start : events.size();
            for (size_t j = w.start; j < end; ++j) {
                output.write(reinterpret_cast<const char*>(&events[j]), 4);
                output.write(reinterpret_cast<const char*>(&id), 2);
            }
        }
        output.close();
        times.close();
        if (!output || !times) {
            throw std::runtime_error("failed to write capture");
        }
    }
};

struct Profile {
    Counts hits;
    Keys rank, hot;

    Profile(const Keys &keys, const Keys &events)
        : hits(keys.size()), rank(keys.size())
    {
        std::unordered_map<uint32_t, uint32_t> index;
        for (uint32_t i = 0; i < keys.size(); ++i) {
            index.emplace(keys[i], i);
        }
        if (events.empty()) {
            throw std::runtime_error("empty trace");
        }
        for (auto key : events) {
            auto pos = index.find(key);
            if (pos == index.end()) {
                throw std::runtime_error("unknown RVA " + std::to_string(key));
            }
            ++hits[pos->second];
        }
        std::iota(rank.begin(), rank.end(), 0u);
        std::stable_sort(rank.begin(), rank.end(),
            [&](auto a, auto b) { return hits[a] > hits[b]; });
        for (auto slot : rank) {
            hot.push_back(keys[slot]);
        }
        std::cerr << keys.size() << " keys, " << events.size() << " calls";
        for (auto percent : {1, 5, 10}) {
            auto n = (keys.size() * percent + 99) / 100;
            uint64_t total = 0;
            for (size_t j = 0; j < n; ++j) {
                total += hits[rank[j]];
            }
            std::cerr << ", top " << percent << "%=" << total;
        }
        std::cerr << '\n';
    }
};
