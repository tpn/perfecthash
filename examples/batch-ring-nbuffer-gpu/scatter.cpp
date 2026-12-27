// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "scatter.hpp"

#include <algorithm>
#include <stdexcept>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#define NBUF_NEON
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#else
#include <immintrin.h>
#if defined(__AVX512F__) && defined(__AVX512CD__)
#define NBUF_CONFLICT
#endif
#endif

namespace nbuf {

const char *name(Method method)
{
    switch (method) {
    case Method::Scalar: return "scalar-unrolled";
    case Method::Gather: return "simd-gather-scatter";
    case Method::Conflict: return "simd-conflict-dedup";
    case Method::Banks: return "multi-bank-simd-merge";
    case Method::Radix: return "l1-radix-partition";
    case Method::Sort: return "simd-sort-rle";
    }
    return "unknown";
}

Method parse_method(const std::string& value)
{
    for (Method method : methods) {
        if (value == name(method)) {
            return method;
        }
    }
    throw std::invalid_argument("unknown scatter method");
}

const char *isa()
{
#ifdef NBUF_CONFLICT
#if defined(__AVX512VPOPCNTDQ__) || defined(NBUF_VPOPCNTDQ)
    return "avx512cd-vpopcntdq";
#else
    return "avx512cd";
#endif
#elif defined(__AVX2__)
    return "avx2-scalar-store";
#elif defined(NBUF_NEON)
    return "neon-software-gather-scatter";
#else
    return "sse2-software-gather-scatter";
#endif
}

bool supported(Method method)
{
    return method >= Method::Scalar && method <= Method::Sort;
}

namespace {

unsigned firstBit(unsigned mask)
{
#ifdef _MSC_VER
    unsigned long bit;
    _BitScanForward(&bit, mask);
    return bit;
#else
    return __builtin_ctz(mask);
#endif
}

void scalar(uint32_t *counters, const uint32_t *ids, size_t n)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        ++counters[ids[i]];
        ++counters[ids[i + 1]];
        ++counters[ids[i + 2]];
        ++counters[ids[i + 3]];
    }
    for (; i < n; ++i) {
        ++counters[ids[i]];
    }
}

// Four-lane primitives for sorting, run detection and narrow targets.
#ifdef NBUF_NEON
using Quad = uint32x4_t;
Quad load(const uint32_t *p) { return vld1q_u32(p); }
void store(uint32_t *p, Quad x) { vst1q_u32(p, x); }
Quad splat(uint32_t x) { return vdupq_n_u32(x); }
Quad add(Quad a, Quad b) { return vaddq_u32(a, b); }
Quad lower(Quad a, Quad b) { return vminq_u32(a, b); }
Quad upper(Quad a, Quad b) { return vmaxq_u32(a, b); }
Quad swapPairs(Quad x) { return vrev64q_u32(x); }
Quad swapHalves(Quad x) { return vextq_u32(x, x, 2); }
Quad alternate(Quad a, Quad b) { return vzip1q_u32(vuzp1q_u32(a, a), vuzp2q_u32(b, b)); }
Quad halves(Quad a, Quad b) { return vcombine_u32(vget_low_u32(a), vget_high_u32(b)); }
unsigned equal(Quad a, Quad b)
{
    const uint32_t bits[] = {1, 2, 4, 8};
    return vaddvq_u32(vandq_u32(vceqq_u32(a, b), load(bits)));
}
#else
using Quad = __m128i;
Quad load(const uint32_t *p) { return _mm_loadu_si128(reinterpret_cast<const Quad *>(p)); }
void store(uint32_t *p, Quad x) { _mm_storeu_si128(reinterpret_cast<Quad *>(p), x); }
#ifndef __AVX2__
Quad splat(uint32_t x) { return _mm_set1_epi32(x); }
#endif
Quad add(Quad a, Quad b) { return _mm_add_epi32(a, b); }
Quad choose(Quad mask, Quad a, Quad b)
{
    return _mm_or_si128(_mm_and_si128(a, mask), _mm_andnot_si128(mask, b));
}
// Canonical ordinals fit the signed offsets required by x86 gathers.
Quad lower(Quad a, Quad b) { return choose(_mm_cmpgt_epi32(a, b), b, a); }
Quad upper(Quad a, Quad b) { return choose(_mm_cmpgt_epi32(a, b), a, b); }
Quad swapPairs(Quad x) { return _mm_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1)); }
Quad swapHalves(Quad x) { return _mm_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2)); }
Quad alternate(Quad a, Quad b) { return choose(_mm_set_epi32(0, -1, 0, -1), a, b); }
Quad halves(Quad a, Quad b) { return choose(_mm_set_epi32(0, 0, -1, -1), a, b); }
unsigned equal(Quad a, Quad b)
{
    return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b)));
}
#endif

#ifdef NBUF_CONFLICT
void gather(uint32_t *counters, const uint32_t *ids, size_t n)
{
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        auto key = _mm512_loadu_si512(ids + i);
        auto prior = _mm512_conflict_epi32(key);
        unsigned pending = 0xffff;
        do {
            // Only the first pending occurrence of each key may scatter.
            auto ready = _mm512_mask_testn_epi32_mask(
                static_cast<__mmask16>(pending), prior, _mm512_set1_epi32(pending));
            auto values = _mm512_mask_i32gather_epi32(
                _mm512_setzero_si512(), ready, key, counters, 4);
            auto next = _mm512_add_epi32(values, _mm512_set1_epi32(1));
            _mm512_mask_i32scatter_epi32(counters, ready, key, next, 4);
            pending ^= ready;
        } while (pending);
    }
    scalar(counters, ids + i, n - i);
}

__m512i countPrior(__m512i x)
{
#if defined(__AVX512VPOPCNTDQ__) || defined(NBUF_VPOPCNTDQ)
    return _mm512_popcnt_epi32(x);
#else
    // AVX-512CD also exists without vector popcount. Each mask has 16 bits.
    auto pairs = _mm512_and_si512(_mm512_srli_epi32(x, 1), _mm512_set1_epi32(0x5555));
    x = _mm512_sub_epi32(x, pairs);
    auto even = _mm512_set1_epi32(0x3333);
    x = _mm512_add_epi32(_mm512_and_si512(x, even),
                         _mm512_and_si512(_mm512_srli_epi32(x, 2), even));
    x = _mm512_and_si512(_mm512_add_epi32(x, _mm512_srli_epi32(x, 4)),
                         _mm512_set1_epi32(0x0f0f));
    return _mm512_and_si512(_mm512_add_epi32(x, _mm512_srli_epi32(x, 8)),
                            _mm512_set1_epi32(0x1f));
#endif
}

void conflict(uint32_t *counters, const uint32_t *ids, size_t n)
{
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        auto key = _mm512_loadu_si512(ids + i);
        auto prior = _mm512_conflict_epi32(key);
        // The union of predecessor masks identifies every non-final lane.
        auto last = static_cast<__mmask16>(~_mm512_reduce_or_epi32(prior));
        auto counts = _mm512_add_epi32(countPrior(prior), _mm512_set1_epi32(1));
        uint32_t unique[16], weights[16];
        _mm512_mask_compressstoreu_epi32(unique, last, key);
        _mm512_mask_compressstoreu_epi32(weights, last, counts);
        for (int lane = 0; lane < _mm_popcnt_u32(last); ++lane) {
            counters[unique[lane]] += weights[lane];
        }
    }
    scalar(counters, ids + i, n - i);
}
#else
// AVX2 loads eight values in hardware. NEON and SSE2 have no gather, so
// expose the scalar-load cost explicitly in isa(). All use scalar stores.
#ifdef __AVX2__
constexpr unsigned width = 8;
using Vec = __m256i;
Vec readIds(const uint32_t *p) { return _mm256_loadu_si256(reinterpret_cast<const Vec *>(p)); }
unsigned matches(Vec v, uint32_t key)
{
    auto cmp = _mm256_cmpeq_epi32(v, _mm256_set1_epi32(key));
    return _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
}
void increment(uint32_t *out, const uint32_t *counters, Vec ids)
{
    auto v = _mm256_i32gather_epi32(reinterpret_cast<const int *>(counters), ids, 4);
    _mm256_storeu_si256(reinterpret_cast<Vec *>(out), _mm256_add_epi32(v, _mm256_set1_epi32(1)));
}
unsigned population(unsigned mask) { return _mm_popcnt_u32(mask); }
#else
constexpr unsigned width = 4;
using Vec = Quad;
Vec readIds(const uint32_t *p) { return load(p); }
unsigned matches(Vec v, uint32_t key) { return equal(v, splat(key)); }
void increment(uint32_t *out, const uint32_t *counters, Vec ids)
{
    uint32_t lane[4];
    store(lane, ids);
    uint32_t v[] = {counters[lane[0]], counters[lane[1]], counters[lane[2]], counters[lane[3]]};
    store(out, add(load(v), splat(1)));
}
unsigned population(unsigned mask)
{
    constexpr unsigned sizes[] = {0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4};
    return sizes[mask];
}
#endif

void gather(uint32_t *counters, const uint32_t *ids, size_t n)
{
    size_t i = 0;
    for (; i + width <= n; i += width) {
        auto v = readIds(ids + i);
        uint32_t next[width];
        increment(next, counters, v);
        for (unsigned lane = 0; lane < width; ++lane) {
            auto key = ids[i + lane];
            // All loads saw the same old count. Correct for each earlier
            // store to this key, retaining one scalar store per lane.
            auto prior = matches(v, key) & ((1u << lane) - 1);
            counters[key] = next[lane] + population(prior);
        }
    }
    scalar(counters, ids + i, n - i);
}

void conflict(uint32_t *counters, const uint32_t *ids, size_t n)
{
    size_t i = 0;
    for (; i + width <= n; i += width) {
        auto v = readIds(ids + i);
        unsigned pending = (1u << width) - 1;
        do {
            auto key = ids[i + firstBit(pending)];
            auto same = matches(v, key);
            counters[key] += population(same);
            pending ^= same;
        } while (pending);
    }
    scalar(counters, ids + i, n - i);
}
#endif

// A bitonic sequence becomes two ordered pairs, then four sorted lanes.
Quad bitonic(Quad x)
{
    auto y = swapHalves(x);
    x = halves(lower(x, y), upper(x, y));
    y = swapPairs(x);
    return alternate(lower(x, y), upper(x, y));
}

void mergeRuns(const uint32_t *left, const uint32_t *mid,
               const uint32_t *end, uint32_t *out)
{
    const uint32_t *right = mid;
    auto carry = load(left);
    left += 4;
    while (left < mid || right < end) {
        // Reverse the smaller-headed input vector to form a bitonic
        // sequence with carry. Emit the lower half and keep the upper.
        auto &next = right == end || (left < mid && *left <= *right) ? left : right;
        auto other = swapHalves(swapPairs(load(next)));
        next += 4;
        store(out, bitonic(lower(carry, other)));
        carry = bitonic(upper(carry, other));
        out += 4;
    }
    store(out, carry);
}

void sortRle(uint32_t *counters, uint32_t *ids, size_t n, uint32_t *tmp)
{
    const size_t full = n - n % 4;
    for (size_t i = 0; i < full; i += 4) {
        auto a = load(ids + i);
        auto b = swapPairs(a);
        auto pairs = alternate(lower(a, b), upper(a, b));
        store(ids + i, bitonic(halves(pairs, swapPairs(pairs))));
    }
    std::copy(ids + full, ids + n, tmp + full);
    for (size_t span = 4; span < full; span *= 2) {
        for (size_t i = 0; i < full; i += 2 * span) {
            mergeRuns(ids + i, ids + std::min(i + span, full),
                      ids + std::min(i + 2 * span, full), tmp + i);
        }
        std::swap(ids, tmp);
    }
    if (full != n) {
        std::sort(ids + full, ids + n);
        std::merge(ids, ids + full, ids + full, ids + n, tmp);
        ids = tmp;
    }

    size_t start = 0, i = 0;
    for (; i + 4 < n; i += 4) {
        auto ends = 15u ^ equal(load(ids + i), load(ids + i + 1));
        while (ends) {
            auto stop = i + firstBit(ends) + 1;
            counters[ids[start]] += static_cast<uint32_t>(stop - start);
            start = stop;
            ends &= ends - 1;
        }
    }
    for (; i < n; ++i) {
        if (i + 1 == n || ids[i] != ids[i + 1]) {
            counters[ids[start]] += static_cast<uint32_t>(i + 1 - start);
            start = i + 1;
        }
    }
}

void mergeBanks(uint32_t *out, uint32_t *tmp, size_t keys)
{
    auto a = tmp, b = tmp + keys, c = tmp + keys * 2;
    size_t i = 0;
    for (; i + 4 <= keys; i += 4) {
        auto ab = add(load(a + i), load(b + i));
        auto cd = add(load(c + i), load(out + i));
        store(out + i, add(ab, cd));
    }
    for (; i < keys; ++i) {
        out[i] += a[i] + b[i] + c[i];
    }
    std::fill_n(tmp, 3 * keys, 0u);
}

// Group random writes into 32 KiB counter slices. Each bucket has 8 KiB
// of staging space, retained across chunks while the same epoch is active.
constexpr unsigned shift = 13;
constexpr size_t capacity = 2048;

} // namespace

Scatter::Scatter(Method method, size_t keys, size_t chunk)
    : method_(method), keys_(keys), chunk_(chunk)
{
    if (!supported(method) || !keys || keys > INT32_MAX || !chunk || chunk > UINT32_MAX) {
        throw std::invalid_argument("invalid scatter dimensions or method");
    }
    if (method == Method::Banks) {
        scratch_.resize(3 * keys);
    } else if (method == Method::Radix) {
        used_.resize(((keys - 1) >> shift) + 1);
        scratch_.resize(used_.size() * capacity);
    } else if (method == Method::Sort) {
        scratch_.resize(chunk);
    }
}

void Scatter::update(uint32_t *counters, uint32_t *ids, size_t n)
{
    if (n == 0) return;
    if (n > chunk_) throw std::invalid_argument("oversized scatter input");
    switch (method_) {
    case Method::Scalar:
        return scalar(counters, ids, n);
    case Method::Gather:
        return gather(counters, ids, n);
    case Method::Conflict:
        return conflict(counters, ids, n);
    case Method::Banks: {
        uint32_t *bank[] = {counters, scratch_.data(), scratch_.data() + keys_,
                            scratch_.data() + 2 * keys_};
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            ++bank[0][ids[i]];
            ++bank[1][ids[i + 1]];
            ++bank[2][ids[i + 2]];
            ++bank[3][ids[i + 3]];
        }
        for (; i < n; ++i) {
            ++bank[i % 4][ids[i]];
        }
        return;
    }
    case Method::Radix:
        for (size_t i = 0; i < n; ++i) {
            auto bucket = ids[i] >> shift;
            auto *pending = scratch_.data() + capacity * bucket;
            auto &used = used_[bucket];
            pending[used++] = ids[i];
            if (used == capacity) {
                scalar(counters, pending, capacity);
                used = 0;
            }
        }
        return;
    case Method::Sort:
        return sortRle(counters, ids, n, scratch_.data());
    }
}

void Scatter::finish(uint32_t *counters)
{
    if (method_ == Method::Banks) {
        mergeBanks(counters, scratch_.data(), keys_);
    } else if (method_ == Method::Radix) {
        for (size_t b = 0; b < used_.size(); ++b) {
            scalar(counters, scratch_.data() + b * capacity, used_[b]);
            used_[b] = 0;
        }
    }
}

} // namespace nbuf
