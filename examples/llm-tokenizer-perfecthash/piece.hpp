// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "index.hpp"

#if defined(__CUDACC__) || defined(__CUDA__)
#define BPE_HD __host__ __device__
#else
#define BPE_HD
#endif

namespace bpe {

constexpr Id miss = UINT32_MAX;
constexpr Id limit = 1u << 18;
constexpr Key key_mask = (Key{1} << 36) - 1;

BPE_HD inline Key pair_key(Id a, Id b)
{
    return (Key{a} << 18) | b;
}

BPE_HD inline Id verify(Key rule, Key key)
{
    return (rule & key_mask) == key ? Id(rule >> 36) : miss;
}

BPE_HD inline Key digest(const char *bytes, Id length)
{
    Key hash = 14695981039346656037ULL;
    for (Id i = 0; i < length; ++i) {
        hash = (hash ^ static_cast<unsigned char>(bytes[i])) * 1099511628211ULL;
    }
    return hash;
}

struct Piece {
    Key ids;
    Id offset, length;

    BPE_HD Id unpack(const char *pool, const char *text, Id size, Id *out) const
    {
        if (size != length) {
            return 0;
        }
        for (Id i = 0; i < size; ++i) {
            if (pool[offset + i] != text[i]) {
                return 0;
            }
        }
        const Id count = Id(ids >> 60) & 3u;
        for (Id i = 0; i < count; ++i) {
            out[i] = (ids >> (20 * i)) & 0xfffff;
        }
        return count;
    }
};

} // namespace bpe
#undef BPE_HD
