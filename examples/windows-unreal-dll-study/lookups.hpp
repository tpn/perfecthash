// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct Module {
    uint64_t base;
    uint32_t size;
    std::vector<uint32_t> keys;
};

enum class Method { Pdata, Flat, Rva32, Downsize64, CompactPilot };
const char* method_name(Method method);

// Modules and flat must remain alive and immutable. They describe the same
// strictly ordered set, with non-overlapping images and nonempty RVA arrays.
// Subset contains sorted unique members, in the original VA domain.
class Lookup {
public:
    Lookup(Method method, const std::vector<Module>& modules,
           const std::vector<uint64_t>& flat,
           const std::vector<uint64_t>& subset = {},
           unsigned preset = 1, bool large_pages = false);
    ~Lookup();

    bool available() const;
    std::string report() const;

    // Only query an available index with known members. Every method
    // returns the same zero-based position in flat, including CompactPilot.
    uint32_t scalar(uint64_t va) const;
    void batch(const uint64_t* keys, uint32_t count, uint32_t* ordinals) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
