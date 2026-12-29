/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    HookStripe.h

Abstract:

    Thread-local counts shared by the instrumentation shims. A zero count
    denotes an unused slot. No pointer, address or site index is reserved.

--*/

#pragma once

#include <stdint.h>
#include <stdlib.h>
#include <PerfectHash/no_sal2.h>

typedef struct _PH_HOOK_SLOT {
    uint64_t Target;
    void *Data;
    uint64_t Count;
    uint32_t Site;
    uint32_t Ordinal;
} PH_HOOK_SLOT, *PPH_HOOK_SLOT;
typedef const PH_HOOK_SLOT *PCPH_HOOK_SLOT;

typedef struct _PH_HOOK_STRIPE {
    PPH_HOOK_SLOT Slots;
    size_t Capacity;
    size_t Used;
} PH_HOOK_STRIPE, *PPH_HOOK_STRIPE;
typedef const PH_HOOK_STRIPE *PCPH_HOOK_STRIPE;

static
inline
PPH_HOOK_SLOT
PhFindSlot(
    _In_ PPH_HOOK_STRIPE Stripe,
    _In_ uint64_t Target,
    _In_opt_ void *Data,
    _In_ uint32_t Site
    )
{
    uint64_t Hash;
    size_t Index;
    PPH_HOOK_SLOT Slot;

    Hash = (Target ^ (uintptr_t)Data) * UINT64_C(0x9e3779b97f4a7c15);
    Index = (Hash ^ (Hash >> 32) ^ Site) & (Stripe->Capacity - 1);
    for (;;) {
        Slot = &Stripe->Slots[Index];
        if (!Slot->Count || (Slot->Target == Target && Slot->Data == Data &&
                             Slot->Site == Site)) {
            return Slot;
        }
        Index = (Index + 1) & (Stripe->Capacity - 1);
    }
}

static
int
PhGrowStripe(
    _Inout_ PPH_HOOK_STRIPE Stripe
    )
{
    PH_HOOK_STRIPE New;
    size_t Index;
    PPH_HOOK_SLOT Slot;

    New.Capacity = Stripe->Capacity ? Stripe->Capacity * 2 : 256;
    New.Used = Stripe->Used;
    New.Slots = calloc(New.Capacity, sizeof(*New.Slots));
    if (!New.Slots) {
        return 0;
    }
    for (Index = 0; Index < Stripe->Capacity; Index++) {
        Slot = &Stripe->Slots[Index];
        if (Slot->Count) {
            *PhFindSlot(&New, Slot->Target, Slot->Data, Slot->Site) = *Slot;
        }
    }
    free(Stripe->Slots);
    *Stripe = New;
    return 1;
}

static
inline
int
PhCountSlot(
    _Inout_ PPH_HOOK_STRIPE Stripe,
    _In_ uint64_t Target,
    _In_opt_ void *Data,
    _In_ uint32_t Site,
    _In_ uint64_t Count
    )
{
    PPH_HOOK_SLOT Slot;

    if (Stripe->Used >= Stripe->Capacity / 2 && !PhGrowStripe(Stripe)) {
        return 0;
    }
    Slot = PhFindSlot(Stripe, Target, Data, Site);
    if (!Slot->Count) {
        Slot->Data = Data;
        Slot->Site = Site;
        Slot->Target = Target;
        Stripe->Used++;
    }
    if (Count > UINT64_MAX - Slot->Count) {
        return 0;
    }
    Slot->Count += Count;
    return 1;
}
