// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "wire.hpp"
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingest {

// Same order as hft-ticker-routing's OSI directory. Three letters, least
// significant first, then ten Fridays from 2027-01-15, strikes 50..99, C/P.
constexpr uint64_t option_key(uint32_t book) {
    unsigned root = book / 1000;
    uint64_t id = 0;
    for (unsigned i = 0; i < 3; ++i) {
        id = id * 27 + 1 + root % 26;
        root /= 26;
    }
    const uint64_t days = 9876 + 7 * ((book / 100) % 10);
    const unsigned strike = (50 + (book / 2) % 50) * 1000;
    return (id << 44) | (days << 28) | ((book & 1) << 27) | strike;
}

inline std::vector<uint64_t> directory(unsigned roots) {
    std::vector<uint64_t> keys(roots * 1000);
    for (unsigned i = 0; i < keys.size(); ++i) {
        keys[i] = option_key(i);
    }
    return keys;
}

struct Feed {
    unsigned entries;
    unsigned roots;

    uint32_t book(unsigned seq, unsigned entry) const {
        const uint64_t index = uint64_t(seq) * entries + entry;
        // Advance the permutation only for hits. A miss must never
        // displace the same subset of books on every trip through it.
        if (index % 32 == 31) return book_miss;
        const auto hit = index - index / 32;
        return uint32_t(hit * 7919 % (1000 * roots));
    }

    void write(Slot& slot, uint32_t seq, unsigned offset = 0) const {
        auto* p = slot.bytes + offset;
        const Header h{seq, uint16_t(entries), magic};
        std::memcpy(p, &h, sizeof(h));
        for (unsigned i = 0; i < entries; ++i) {
            const auto id = book(seq, i);
            // Alternate a zero key and an unknown strike on miss probes.
            const auto key = id != book_miss ? option_key(id) :
                ((uint64_t(seq) * entries + i) & 32 ? option_key(0) + 1 : 0);
            std::memcpy(p + sizeof(h) + 8 * i, &key, sizeof(key));
        }
    }

    void verify(uint32_t seq, const uint32_t* books) const {
        for (unsigned i = 0; i < entries; ++i) {
            if (books[i] != book(seq, i)) {
                throw std::runtime_error("BookId mismatch at packet " +
                                         std::to_string(seq));
            }
        }
    }
};

// Count unique sequence numbers over the entire offered range, including
// leading and trailing losses. A reordered arrival can fill an earlier gap.
class Sequence {
    std::vector<uint8_t> seen;
public:
    unsigned unique = 0;
    unsigned duplicates = 0;

    explicit Sequence(unsigned count) : seen(count) {}

    bool record(uint32_t seq) {
        if (seq >= seen.size()) {
            throw std::runtime_error("Sequence outside trial");
        }
        if (seen[seq]) {
            ++duplicates;
            return false;
        }
        seen[seq] = 1;
        ++unique;
        return true;
    }

    unsigned gaps() const { return unsigned(seen.size()) - unique; }
};

} // namespace ingest
