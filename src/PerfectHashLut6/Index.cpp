/*++
    Copyright (c) 2026 Trent Nelson
    SPDX-License-Identifier: Apache-2.0

    Refine each prefix into two equal groups. At depth d each group of
    N >> d keys agrees on exactly the same d output decisions. After
    log2(N) decisions, each output code belongs to exactly one key.
--*/
#include <algorithm>
#include <random>
#include <stdexcept>

#include "Index.h"

static
uint32_t
Append(
    _Inout_ CIRCUIT &Net,
    _In_ const GATE &Gate
    )
{
    Net.Gates.push_back(Gate);
    return 31 + uint32_t(Net.Gates.size());
}

static
uint32_t
Evaluate(
    _In_ const CIRCUIT &Net,
    _In_ uint32_t Key,
    _Inout_ std::vector<uint8_t> &Values
    )
{
    uint32_t Index;
    uint32_t Slot = 0;

    Values.resize(32 + Net.Gates.size());
    for (Index = 0; Index < 32; ++Index) {
        Values[Index] = (Key >> Index) & 1;
    }
    for (const GATE &Gate : Net.Gates) {
        uint32_t Pin;
        uint32_t Address = 0;

        for (Pin = 0; Pin < 6; ++Pin) {
            Address |= Values[Gate.Pins[Pin]] << Pin;
        }
        Values[Index++] = (Gate.Init >> Address) & 1;
    }
    for (Index = 0; Index < Net.Outputs.size(); ++Index) {
        Slot |= Values[Net.Outputs[Index]] << Index;
    }
    return Slot;
}

//
// Tables are ordered by prefix with the earliest decision most
// significant. Consume the last one or two decisions first. Only
// private, freshly allocated LUT6 outputs can drive a hard mux.
//
static
uint32_t
Select(
    _Inout_ CIRCUIT &Net,
    _Inout_ WIRES &Tables,
    _In_ uint32_t Bits,
    _In_ bool HardMux
    )
{
    while (Bits) {
        uint32_t Shift = std::min(Bits, 2u);
        uint32_t Radix = 1u << Shift;
        uint32_t Index;
        GATE Gate{};

        Gate.HardMux = HardMux ? Radix : 0;
        Gate.Pins[Radix] = Net.Outputs[Bits-1];
        if (Shift == 2) {
            Gate.Pins[5] = Net.Outputs[Bits-2];
        }
        for (Index = 0; Index < 64; ++Index) {
            uint32_t Source = (Index >> Radix) & (Radix - 1);

            Gate.Init |= uint64_t((Index >> Source) & 1) << Index;
        }
        for (Index = 0; Index < Tables.size(); Index += Radix) {
            std::copy_n(&Tables[Index], Radix, Gate.Pins.begin());
            Tables[Index / Radix] = Append(Net, Gate);
        }
        Tables.resize(Tables.size() / Radix);
        Bits -= Shift;
        HardMux = false;
    }
    return Tables.front();
}

//
// If the bounded search fails, a median comparison always splits a
// group of distinct keys exactly in half. Each LUT extends an unsigned
// comparison by five more significant bits and consumes the previous
// result to break ties. This path can cost substantially more area.
//
static
uint32_t
Fallback(
    _Inout_ CIRCUIT &Net,
    _In_ const std::vector<uint32_t> &Keys,
    _In_ uint32_t Level,
    _In_ uint32_t Size
    )
{
    WIRES Tables;
    uint32_t Base;

    for (Base = 0; Base < Keys.size(); Base += Size) {
        std::vector<uint32_t> Group(Keys.begin() + Base,
                                    Keys.begin() + Base + Size);
        uint32_t Median;
        uint32_t Bit;
        uint32_t Wire = 0;

        std::nth_element(Group.begin(), Group.begin() + Size/2, Group.end());
        Median = Group[Size/2];
        for (Bit = 0; Bit < 32; Bit += 5) {
            GATE Gate{};
            uint32_t Width = std::min(5u, 32 - Bit);
            uint32_t Mask = (1u << Width) - 1;
            uint32_t Target = (Median >> Bit) & Mask;
            uint32_t Index;

            Gate.Pins[5] = Wire;
            for (Index = 0; Index < Width; ++Index) {
                Gate.Pins[Index] = Bit + Index;
            }
            for (Index = 0; Index < 64; ++Index) {
                uint32_t Value = Index & Mask;

                if (Value > Target ||
                    (Value == Target && (Bit == 0 || (Index & 32)))) {
                    Gate.Init |= uint64_t(1) << Index;
                }
            }
            Wire = Append(Net, Gate);
        }
        Tables.push_back(Wire);
    }
    return Select(Net, Tables, Level, false);
}

//
// Share a projection across groups with a common prefix. A few more
// prefix decisions may select disjoint portions of the same truth table.
// Leave more groups together as they shrink, up to 64 pairs per LUT.
//
static
bool
Search(
    _Inout_ CIRCUIT &Net,
    _In_ const std::vector<uint32_t> &Keys,
    _In_ uint32_t Level,
    _In_ uint32_t Size,
    _Inout_ std::mt19937 &Random
    )
{
    uint32_t Count = uint32_t(Keys.size());
    uint32_t Outer = 0;
    uint32_t Inner = 0;
    uint32_t Section;
    uint32_t Base;
    WIRES Tables;

    if (Level < 4) {
        uint8_t Pins[6];
        GATE Gate{};

        if (Anchor(Count, 1u << Level, Keys.data(), Random(),
                   Pins, &Gate.Init)) {
            std::copy_n(Pins, 6, Gate.Pins.begin());
            Net.Outputs.push_back(Append(Net, Gate));
            return true;
        }
    } else if (Size <= 16) {
        uint32_t Shared = Size == 2 ? 6 : (Size == 4 ? 5 : 4);

        Outer = Level - std::min(Level, Shared);
    } else if (Count <= 1024) {
        Outer = 1;
        Inner = 2;
    } else {
        Outer = Level - 3;
        Inner = Size == 32 ? (Outer < 4) : (Level == 4 ? 2 : 1);
    }

    Section = Count >> Outer;
    for (Base = 0; Base < Count; Base += Section) {
        uint8_t Pins[6];
        GATE Gate{};
        uint32_t Bits = Inner;
        uint32_t Index;

        while (!Prefix(Section, Section / Size, &Keys[Base], Bits,
                       Random(), Pins, &Gate.Init)) {
            if (!Bits) {
                return false;
            }
            --Bits;
        }
        std::copy_n(Pins, 6 - Bits, Gate.Pins.begin());
        for (Index = 0; Index < Bits; ++Index) {
            Gate.Pins[5-Index] = Net.Outputs[Outer+Index];
        }
        Tables.push_back(Append(Net, Gate));
    }
    Net.Outputs.push_back(Select(Net, Tables, Outer, true));
    return true;
}

static
bool
UseKeyBit(
    _Inout_ CIRCUIT &Net,
    _In_ const std::vector<uint32_t> &Keys,
    _In_ uint32_t Size
    )
{
    uint32_t Bit;
    uint32_t Base;

    for (Bit = 0; Bit < 32; ++Bit) {
        for (Base = 0; Base < Keys.size(); Base += Size) {
            uint32_t Index;
            uint32_t Ones = 0;

            for (Index = Base; Index < Base + Size; ++Index) {
                Ones += (Keys[Index] >> Bit) & 1;
            }
            if (Ones != Size/2) {
                break;
            }
        }
        if (Base == Keys.size()) {
            Net.Outputs.push_back(Bit);
            return true;
        }
    }
    return false;
}

CIRCUIT
BuildIndex(
    _In_ const std::vector<uint32_t> &Keys,
    _In_ uint32_t Seed,
    _In_ bool FallbackOnly,
    _Out_ std::vector<uint32_t> &Slots
    )
{
    CIRCUIT Net;
    std::mt19937 Random(Seed);
    std::vector<uint32_t> Ordered = Keys;
    std::vector<uint8_t> Values;
    std::vector<bool> Seen(Keys.size());
    uint32_t Size;
    uint32_t Level;

    for (Size = uint32_t(Keys.size()), Level = 0; Size > 1; Size /= 2, ++Level) {
        size_t Start = Net.Gates.size();
        uint32_t Base;

        if (!UseKeyBit(Net, Ordered, Size) &&
            (FallbackOnly || !Search(Net, Ordered, Level, Size, Random))) {
            Net.Gates.resize(Start);
            Net.Outputs.push_back(Fallback(Net, Ordered, Level, Size));
        }

        for (Base = 0; Base < Keys.size(); Base += Size) {
            auto First = Ordered.begin() + Base;
            auto Middle = std::stable_partition(
                First, First + Size, [&](uint32_t Key) {
                    return !(Evaluate(Net, Key, Values) & (1u << Level));
                });

            if (Middle - First != Size/2) {
                throw std::logic_error("unbalanced LUT split");
            }
        }
    }

    //
    // Independently replay the final network in original input order.
    // Emit nothing until every slot has exactly one owner.
    //
    Slots.clear();
    for (uint32_t Key : Keys) {
        uint32_t Slot = Evaluate(Net, Key, Values);

        if (Slot >= Keys.size() || Seen[Slot]) {
            throw std::logic_error("invalid slot permutation");
        }
        Seen[Slot] = true;
        Slots.push_back(Slot);
    }
    return Net;
}
