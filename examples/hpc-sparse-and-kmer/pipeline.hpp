// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "bench.hpp"
#include <algorithm>
#include <omp.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace hpc {

inline void Prefetch(const void *Address)
{
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(Address, 0, 3);
#elif defined(_MSC_VER) && defined(_M_X64)
    _mm_prefetch(static_cast<const char *>(Address), _MM_HINT_T0);
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __prefetch(Address);
#else
    (void)Address;
#endif
}

// The product can exceed 32 bits even if every slice fits in size_t.
// Count is at most 600M and Workers is a positive OpenMP team size.
constexpr size_t SliceBoundary(size_t Count, size_t Worker, size_t Workers)
{
    return size_t(uint64_t(Count) * Worker / Workers);
}
static_assert(SliceBoundary(70000000, 62, 64) == 67812500);

// The SDK shares the compiled slot producer across packed and split exact
// lookups. Only pilot-packed-2 calls PhOnlineJitLookupExact64 here. The
// other controls use PhOnlineJitIndex64Batch and verify slots locally.
// D32 stays native across the 63/64-key cutoff for ordinary SVE2 prefetch.
// The SDK primes the first 32 records. Here pilot-split-2 prefetches the
// key and row for probe 32 while verifying probe 0.
template<bool Packed, bool Warm>
int32_t Probe(PH_ONLINE_JIT_TABLE *Table, const PH_ONLINE_JIT_VERIFY &Verify,
              const Key *Input, size_t Count, Row *Output)
{
    if (!Count) {
        return 0;
    }
    if constexpr (Packed && Warm) {
        return PhOnlineJitLookupExact64(Table, Input, Count, &Verify, Output);
    }
    const auto *Entries = static_cast<const PH_ONLINE_JIT_ENTRY64 *>(Verify.Entries);
    const auto *Keys = static_cast<const Key *>(Verify.Keys);
    constexpr size_t Chunk = 512;
    constexpr size_t Distance = 32;
    Row Slots[Chunk];
    for (size_t Begin = 0; Begin < Count; Begin += Chunk) {
        const size_t Length = std::min(Chunk, Count-Begin);
        const auto Status = PhOnlineJitIndex64Batch(Table, Input+Begin, Length, Slots);
        if (Status) {
            return Status;
        }
        // Check nonmember slots before forming any verification address.
        for (size_t I = 0; I < Length; ++I) {
            if constexpr (Warm && !Packed) {
                if (I + Distance < Length) {
                    const auto Ahead = Slots[I+Distance];
                    if (Ahead < Verify.NumberOfSlots) {
                        Prefetch(Keys + Ahead);
                        Prefetch(Verify.Rows + Ahead);
                    }
                }
            }
            const auto Slot = Slots[I];
            if (Slot >= Verify.NumberOfSlots) {
                Output[Begin+I] = Miss;
                continue;
            }
            const Key Stored = Packed ? Entries[Slot].Key : Keys[Slot];
            Output[Begin+I] = Input[Begin+I] == Stored ?
                (Packed ? Entries[Slot].Row : Verify.Rows[Slot]) : Miss;
        }
    }
    return 0;
}

template<bool Packed>
void Sweep(const Run &B, PH_ONLINE_JIT_TABLE *Table, Sample S,
           const PH_ONLINE_JIT_VERIFY &Verify, std::vector<Row> &Out)
{
    const auto &W = B.W;
    for (bool Warm : {false, true}) {
        S.Method = Packed ? "pilot-packed-" : "pilot-split-";
        S.Method += Warm ? "2" : "1";
        for (size_t I = 0; I < Out.size(); ++I) {
            Out[I] = ~W.Expected[I];
        }
        B.Measure(S, [&] {
            int Failed = 0;
#pragma omp parallel reduction(|:Failed)
            {
                const size_t Worker = omp_get_thread_num();
                const size_t Workers = omp_get_num_threads();
                const auto First = SliceBoundary(Out.size(), Worker, Workers);
                const auto Last = SliceBoundary(Out.size(), Worker+1, Workers);
                const auto RunProbe = Warm ? Probe<Packed, true> : Probe<Packed, false>;
                Failed |= RunProbe(Table, Verify, W.Probes.data()+First,
                                   Last-First, Out.data()+First) != 0;
            }
            Require(!Failed, "pipeline lookup failed");
        }, [&] { Require(Out == W.Expected, "pipeline output mismatch"); });
    }
}

} // namespace hpc
