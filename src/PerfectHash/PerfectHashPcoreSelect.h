/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    PerfectHashPcoreSelect.h

Abstract:

    Pure heterogeneous performance-core candidate ranking helpers shared by
    perfecthash_benchmarks (--pin-pcore) and unit tests.

--*/

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4820)
#endif

typedef struct _PH_WIN_PERMITTED_CPU {
    uint32_t FlatIndex;
    uint16_t Group;
    uint8_t LpIndex;
    uint8_t Efficiency;
    uint8_t Scheduling;
} PH_WIN_PERMITTED_CPU;

typedef struct _PH_LINUX_PCORE_CANDIDATE {
    int Cpu;
    int TypeTier;
    uint64_t Capacity;
    uint64_t MaxFreq;
    uint64_t HighestPerf;
} PH_LINUX_PCORE_CANDIDATE;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

static inline
const PH_WIN_PERMITTED_CPU *
PhSelectBestWindowsPcore(
    const PH_WIN_PERMITTED_CPU *Candidates,
    size_t Count
    )
{
    const PH_WIN_PERMITTED_CPU *Chosen;
    size_t Index;

    if (!Candidates || Count == 0u) {
        return NULL;
    }

    Chosen = &Candidates[0];
    for (Index = 1u; Index < Count; Index++) {
        const PH_WIN_PERMITTED_CPU *Cur = &Candidates[Index];
        if (Cur->Efficiency > Chosen->Efficiency ||
            (Cur->Efficiency == Chosen->Efficiency &&
             Cur->Scheduling > Chosen->Scheduling) ||
            (Cur->Efficiency == Chosen->Efficiency &&
             Cur->Scheduling == Chosen->Scheduling &&
             Cur->FlatIndex > Chosen->FlatIndex)) {
            Chosen = Cur;
        }
    }

    return Chosen;
}

static inline
const PH_LINUX_PCORE_CANDIDATE *
PhSelectBestLinuxPcore(
    const PH_LINUX_PCORE_CANDIDATE *Candidates,
    size_t Count,
    int AllHaveCapacity,
    int AllHaveMaxFreq,
    int AllHaveHighestPerf
    )
{
    const PH_LINUX_PCORE_CANDIDATE *Best;
    size_t Index;

    if (!Candidates || Count == 0u) {
        return NULL;
    }

    Best = &Candidates[0];
    for (Index = 1u; Index < Count; Index++) {
        const PH_LINUX_PCORE_CANDIDATE *Cur = &Candidates[Index];
        const uint64_t CurCap = AllHaveCapacity ? Cur->Capacity : 0u;
        const uint64_t BestCap = AllHaveCapacity ? Best->Capacity : 0u;
        const uint64_t CurFreq = AllHaveMaxFreq ? Cur->MaxFreq : 0u;
        const uint64_t BestFreq = AllHaveMaxFreq ? Best->MaxFreq : 0u;
        const uint64_t CurCppc = AllHaveHighestPerf ? Cur->HighestPerf : 0u;
        const uint64_t BestCppc = AllHaveHighestPerf ? Best->HighestPerf : 0u;

        if (Cur->TypeTier > Best->TypeTier ||
            (Cur->TypeTier == Best->TypeTier && CurCap > BestCap) ||
            (Cur->TypeTier == Best->TypeTier && CurCap == BestCap &&
             CurFreq > BestFreq) ||
            (Cur->TypeTier == Best->TypeTier && CurCap == BestCap &&
             CurFreq == BestFreq && CurCppc > BestCppc) ||
            (Cur->TypeTier == Best->TypeTier && CurCap == BestCap &&
             CurFreq == BestFreq && CurCppc == BestCppc &&
             Cur->Cpu > Best->Cpu)) {
            Best = Cur;
        }
    }

    return Best;
}

#ifdef __cplusplus
}
#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
