// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ingest {

constexpr unsigned slot_bytes = 2048;
constexpr unsigned max_entries = 60;
constexpr unsigned socket_batch = 64;
constexpr unsigned batch_size = 128;
#ifdef PH_INGEST_WITH_IBVERBS
constexpr unsigned route_batch_size = 256;
#else
constexpr unsigned route_batch_size = batch_size;
#endif
constexpr unsigned ud_ring_size = 4096;
constexpr unsigned ring_size = 1024;
constexpr uint32_t book_miss = UINT32_MAX;
constexpr uint16_t magic = 0x5048;

struct alignas(8) Slot {
    uint8_t bytes[slot_bytes];
};

// Little-endian wire header followed by entry_count packed uint64_t keys.
struct Header {
    uint32_t seq_num;
    uint16_t entry_count;
    uint16_t signature;
};
static_assert(sizeof(Header) == 8 && sizeof(Slot) == slot_bytes);

constexpr unsigned payload_bytes(unsigned entries) {
    return sizeof(Header) + 8 * entries;
}

enum class Status : uint32_t { ready, routed, invalid };

struct Descriptor {
    uint64_t rx_timestamp_ns;
    uint32_t seq_num;
    uint16_t payload_offset;
    uint16_t payload_len;
    uint16_t entry_count;
    Status status;
};

struct Result {
    Descriptor desc;
    uint32_t books[max_entries];
};

static_assert(std::is_trivially_copyable_v<Descriptor> &&
              sizeof(Descriptor) == 24 &&
              offsetof(Descriptor, rx_timestamp_ns) == 0 &&
              offsetof(Descriptor, seq_num) == 8 &&
              offsetof(Descriptor, payload_offset) == 12 &&
              offsetof(Descriptor, payload_len) == 14 &&
              offsetof(Descriptor, entry_count) == 16 &&
              offsetof(Descriptor, status) == 20);
static_assert(std::is_trivially_copyable_v<Result> &&
              offsetof(Result, books) == 24 && sizeof(Result) == 264);

inline uint64_t now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

} // namespace ingest
