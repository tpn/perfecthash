// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

// Discover the actual scheduler and cache groups before requesting affinity.
// This study targets Windows workstations with one processor group.
struct Placement {
    uint64_t producers = 0, consumer = 0;
    unsigned cache_mib = 0;

    explicit Placement(const std::string& policy)
    {
        if (policy.empty()) return;
#ifdef _WIN32
        DWORD_PTR allowed, system;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) ||
            GetActiveProcessorGroupCount() != 1) {
            throw std::runtime_error("single processor group required");
        }
        DWORD bytes = 0;
        GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes);
        std::vector<unsigned char> buffer(bytes);
        using Record = PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
        if (!bytes || !GetLogicalProcessorInformationEx(
                RelationAll, reinterpret_cast<Record>(buffer.data()), &bytes)) {
            throw std::runtime_error("processor enumeration failed");
        }
        uint64_t performance = 0, efficient = 0, cache_mask = 0, freq_mask = 0;
        unsigned maximum = 0, minimum = UINT32_MAX, least = UINT32_MAX, most = 0;
        for (DWORD pos = 0; pos < bytes;) {
            auto record = reinterpret_cast<Record>(buffer.data() + pos);
            pos += record->Size;
            if (record->Relationship == RelationProcessorCore) {
                const unsigned level = record->Processor.EfficiencyClass;
                auto mask = record->Processor.GroupMask[0].Mask & allowed;
                if (level > most) { most = level; performance = 0; }
                if (level < least) { least = level; efficient = 0; }
                if (level == most) performance |= mask;
                if (level == least) efficient |= mask;
            } else if (record->Relationship == RelationCache &&
                       record->Cache.Level == 3) {
                const unsigned size = record->Cache.CacheSize;
                auto mask = record->Cache.GroupMask.Mask & allowed;
                if (size > maximum) { maximum = size; cache_mask = mask; }
                if (size < minimum) { minimum = size; freq_mask = mask; }
            }
        }
        if ((policy == "e-core" || policy == "p-core") && least < most) {
            producers = performance;
            consumer = policy == "e-core" ? efficient : performance;
        } else if ((policy == "vcache" || policy == "freq") && minimum < maximum) {
            producers = freq_mask;
            consumer = policy == "vcache" ? cache_mask : freq_mask;
            cache_mib = (policy == "vcache" ? maximum : minimum) >> 20;
        }
        consumer &= ~consumer + 1;
        producers &= ~consumer;
#endif
        if (!producers || !consumer) {
            throw std::runtime_error("requested CPU placement unavailable");
        }
    }
};

class Pin {
#ifdef _WIN32
    DWORD_PTR original = 0;
#endif
public:
    explicit Pin(uint64_t mask)
    {
#ifdef _WIN32
        if (mask && !(original = SetThreadAffinityMask(GetCurrentThread(), mask))) {
            throw std::runtime_error("could not set affinity");
        }
#else
        (void)mask;
#endif
    }

    ~Pin()
    {
#ifdef _WIN32
        if (original) SetThreadAffinityMask(GetCurrentThread(), original);
#endif
    }
};
