// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sbe_router_pipeline.hpp"
#include <unordered_map>

namespace sbe {

// A serial replay oracle. The directory maps full keys to ordinals and only
// books observed on the tape have a history.
class Reference {
public:
    Reference(const std::vector<uint64_t>& keys, uint64_t midnight_ns,
              Unknown policy = Unknown::RejectPacket);
    Report run(const uint8_t* slots, const uint32_t* lengths, uint32_t packets);
    std::vector<State> snapshot(const std::vector<uint32_t>& books) const;
    const std::vector<Observation>& decoded() const { return rows; }

private:
    bool packet(const uint8_t* data, uint32_t length, Report& report);
    void observe(const Observation& row, Report& report);

    uint64_t midnight, expected = 0, last_time = 0, boundary = 0;
    uint32_t closed = 0;
    Unknown policy;
    std::unordered_map<uint64_t, uint32_t> directory;
    std::unordered_map<uint32_t, State> active;
    std::vector<Observation> rows;
};

} // namespace sbe
