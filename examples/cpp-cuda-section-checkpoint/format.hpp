// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace checkpoint {

// The table builder bounds the input to five sections and 2^22 keys.
// All file offsets are absolute. Raw chunks are contiguous. Compressed
// chunks begin at 256-byte boundaries within a sector-aligned extent.
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
struct Header {
    char magic[8];
    uint32_t version, sections, chunks, blockBytes;
    uint32_t nvcompVersion, algorithm;
    uint64_t indexBytes, fileBytes, reserved[2];
};
struct Record {
    char name[16];
    uint64_t offset, logical, stored;
    uint32_t width, codec, type, first, count, reserved;
};
struct Chunk {
    uint64_t offset;
    uint32_t stored, logical;
};
static_assert(sizeof(Header) == 64 && sizeof(Record) == 64 && sizeof(Chunk) == 16);

} // namespace checkpoint
