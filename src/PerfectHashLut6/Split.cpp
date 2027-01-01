/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Split.cpp

Abstract:

    Choose LUT inputs and truth bits for exact group splits. Use a
    meet-in-the-middle search for the leading bits, then solve parity
    constraints and check integer counts on smaller slices.

--*/

#include "Split.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

static
uint32_t
LowestBit(
    _In_ uint64_t Value
    )
{
#if defined(__GNUC__) || defined(__clang__)
    return uint32_t(__builtin_ctzll(Value));
#else
    uint32_t Index = 0;

    while (!(Value & 1)) {
        Value >>= 1;
        ++Index;
    }
    return Index;
#endif
}

static
uint32_t
PopCount(
    _In_ uint64_t Value
    )
{
#if defined(__GNUC__) || defined(__clang__)
    return uint32_t(__builtin_popcountll(Value));
#else
    uint32_t Count = 0;

    while (Value) {
        Value &= Value - 1;
        ++Count;
    }
    return Count;
#endif
}

static
uint32_t
VaryingPins(
    _In_ uint32_t N,
    _In_reads_(N) const uint32_t *Keys,
    _Out_writes_to_(32, return) uint8_t *Pins
    )
{
    uint32_t Mask = 0;
    uint32_t Count = 0;
    uint32_t Index;

    for (Index = 1; Index < N; ++Index) {
        Mask |= Keys[0] ^ Keys[Index];
    }
    while (Mask) {
        Pins[Count++] = uint8_t(LowestBit(Mask));
        Mask &= Mask - 1;
    }
    return Count;
}

static
uint8_t
Project(
    _In_ uint32_t Key,
    _In_ uint32_t Width,
    _In_reads_(Width) const uint8_t *Pins
    )
{
    uint32_t Address = 0;
    uint32_t Bit;

    for (Bit = 0; Bit < Width; ++Bit) {
        Address |= ((Key >> Pins[Bit]) & 1) << Bit;
    }
    return uint8_t(Address);
}

typedef struct _SPLIT_ENTRY {
    uint64_t Key;
    uint32_t Choice;
} SPLIT_ENTRY, *PSPLIT_ENTRY;

//
// Leave two sets of Bits cells free. Of the remaining cells, set half
// to one. After repeated failures prefer suffixes with smaller imbalances
// so the free cells need to compensate for less skew in each group.
//

static
void
ChooseSuffix(
    _In_ uint32_t Groups,
    _In_ const uint32_t Count[64][8],
    _In_ uint32_t Bits,
    _In_ uint32_t Used,
    _Inout_updates_(Used) uint8_t *Cells,
    _Inout_ std::mt19937_64 &Random
    )
{
    uint8_t Best[64];
    uint64_t Lowest = UINT64_MAX;
    uint32_t Trial;

    for (Trial = 0; Trial < 128; ++Trial) {
        uint64_t Score = 0;
        uint32_t Group;

        std::shuffle(Cells + 2 * Bits, Cells + Used, Random);
        for (Group = 0; Group < Groups; ++Group) {
            int64_t Delta = 0;
            uint32_t Index;

            for (Index = 2 * Bits; Index < Used; ++Index) {
                const int64_t Value = Count[Cells[Index]][Group];

                Delta += Index < Bits + Used / 2 ? Value : -Value;
            }
            Score += uint64_t(Delta * Delta);
        }
        if (Score < Lowest) {
            std::copy_n(Cells, Used, Best);
            Lowest = Score;
        }
    }
    std::copy_n(Best, Used, Cells);
}

static
uint64_t
Scatter(
    _In_ uint32_t Bits,
    _In_reads_(Bits) const uint8_t *Cells,
    _In_ uint32_t Choice
    )
{
    uint64_t Result = 0;
    uint32_t Bit;

    for (Bit = 0; Bit < Bits; ++Bit) {
        Result |= uint64_t((Choice >> Bit) & 1) << Cells[Bit];
    }
    return Result;
}

static
bool
Balanced(
    _In_ uint32_t Groups,
    _In_ uint32_t Size,
    _In_ const uint32_t Count[64][8],
    _In_ uint64_t Init
    )
{
    uint32_t Group;

    for (Group = 0; Group < Groups; ++Group) {
        uint64_t Cells = Init;
        uint32_t Ones = 0;

        while (Cells) {
            Ones += Count[LowestBit(Cells)][Group];
            Cells &= Cells - 1;
        }
        if (Ones != Size / 2) {
            return false;
        }
    }
    return true;
}

_Success_(return)
bool
Anchor(
    _In_ uint32_t N,
    _In_ uint32_t Groups,
    _In_reads_(N) const uint32_t *Keys,
    _In_ uint32_t Seed,
    _Out_writes_(6) uint8_t *Pins,
    _Out_ uint64_t *Table
    )
{
    std::mt19937_64 Random(Seed);
    std::vector<SPLIT_ENTRY> Map;
    uint8_t Candidates[32];
    const uint32_t Available = VaryingPins(N, Keys, Candidates);
    const uint32_t Size = N / Groups;
    const double HalfPi = 1.5707963267948966;
    const double Entropy = 0.5 * Groups * std::log2(HalfPi * Size);
    const uint32_t TargetBits = std::min(20u, uint32_t(std::ceil(
        5.0 + Entropy / 2)));
    uint32_t Attempt;

    if (Available < 6) {
        return false;
    }
    for (Attempt = 0; Attempt < 480; ++Attempt) {
        uint32_t Count[64][8] = {};
        uint64_t Weight[64] = {};
        uint8_t Cells[64];
        uint32_t Used = 0;
        uint32_t Bits;
        uint32_t Limit;
        uint32_t Mask;
        uint32_t Group;
        uint32_t Cell;
        uint32_t Side;
        uint32_t Index;
        uint64_t Goal = 0;
        uint64_t Fixed = 0;

        std::shuffle(Candidates, Candidates + Available, Random);
        for (Index = 0; Index < N; ++Index) {
            uint32_t CellIndex = Project(Keys[Index], 6, Candidates);

            if (++Count[CellIndex][Index / Size] > Size / 2) {
                break;
            }
        }
        if (Index != N) {
            continue;
        }

        //
        // Project group counts onto a single sum modulo 2^64. A match
        // only nominates a candidate. Recount each group before success.
        //

        for (Group = 0; Group < Groups; ++Group) {
            const uint64_t Coefficient = Random() | 1;

            Goal += Coefficient * (Size / 2);
            for (Cell = 0; Cell < 64; ++Cell) {
                Weight[Cell] += Coefficient * Count[Cell][Group];
            }
        }
        for (Cell = 0; Cell < 64; ++Cell) {
            if (Weight[Cell]) {
                Cells[Used++] = uint8_t(Cell);
            }
        }
        std::shuffle(Cells, Cells + Used, Random);
        Bits = std::min(TargetBits, Used / 2);
        if (Attempt >= 96 && Used > 2 * Bits) {
            ChooseSuffix(Groups, Count, Bits, Used, Cells, Random);
        }
        for (Index = 2 * Bits; Index < Bits + Used / 2; ++Index) {
            Fixed |= uint64_t(1) << Cells[Index];
            Goal -= Weight[Cells[Index]];
        }

        //
        // Store the left sums and probe for the complement of each right
        // sum. Gray order toggles just one cell per step. Keep at least
        // half the map empty so linear probing always terminates.
        //

        Limit = 1u << Bits;
        Mask = 2 * Limit - 1;
        Map.assign(Mask + 1, {0, UINT32_MAX});
        for (Side = 0; Side < 2; ++Side) {
            uint64_t Sum = 0;

            for (Index = 0; Index < Limit; ++Index) {
                const uint32_t Gray = Index ^ (Index >> 1);
                uint64_t Key;
                uint32_t Slot;

                if (Index) {
                    const uint32_t Toggle = LowestBit(Index);
                    const uint64_t Term = Weight[Cells[Side * Bits + Toggle]];

                    Sum = (Gray >> Toggle) & 1 ? Sum + Term : Sum - Term;
                }
                Key = Side ? Goal - Sum : Sum;
                Slot = uint32_t(Key >> (63 - Bits));
                while (Map[Slot].Choice != UINT32_MAX && Map[Slot].Key != Key) {
                    Slot = (Slot + 1) & Mask;
                }
                if (!Side) {
                    Map[Slot] = {Key, Gray};
                } else if (Map[Slot].Choice != UINT32_MAX) {
                    const uint64_t Init =
                        Fixed | Scatter(Bits, Cells, Map[Slot].Choice) |
                        Scatter(Bits, Cells + Bits, Gray);

                    if (Balanced(Groups, Size, Count, Init)) {
                        std::copy_n(Candidates, 6, Pins);
                        *Table = Init;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

//
// One slice of a prefix LUT. Plane[Group][Bit] is a bitset of cells
// whose occupancy in that group has Bit set. This gives us both the
// parity equations and exact counts without revisiting the keys.
//

static
_Success_(return)
bool
SplitSlice(
    _In_ uint32_t Size,
    _In_ uint32_t Groups,
    _In_ uint32_t Width,
    _In_reads_(Size * Groups) const uint8_t *Addresses,
    _Inout_ std::mt19937_64 &Random,
    _Out_ uint64_t *Table
    )
{
    const uint32_t Variables = 1u << Width;
    uint64_t Equations[64] = {};
    uint64_t Plane[64][16] = {};
    uint64_t Basis[64] = {};
    uint32_t Value[64] = {};
    uint32_t High[64] = {};
    uint64_t Offset = 0;
    uint64_t Free = UINT64_MAX >> (64 - Variables);
    uint32_t Count = 0;
    uint32_t Group;
    uint32_t Index;
    uint32_t Steps;
    uint32_t Limit;
    uint32_t Trial;

    for (Group = 0; Group < Groups; ++Group) {
        uint32_t Target = (Size / 2) & 1;
        uint32_t Occupancy[64] = {};
        uint64_t Row;

        for (Index = 0; Index < Size; ++Index) {
            const uint32_t Address = *Addresses++;
            const uint64_t Cell = uint64_t(1) << Address;
            uint32_t Bit = 0;

            //
            // All keys in one cell receive the same output. Neither half
            // can accommodate a cell larger than the target group size.
            //
            if (++Occupancy[Address] > Size / 2) {
                return false;
            }
            while (Plane[Group][Bit] & Cell) {
                Plane[Group][Bit++] ^= Cell;
            }
            Plane[Group][Bit] |= Cell;
            High[Group] = std::max(High[Group], Bit);
        }

        //
        // Half of this group must select ones. Reduce this constraint
        // modulo two and insert it at the first unused pivot.
        //

        Row = Plane[Group][0];
        while (Row) {
            const uint32_t Pivot = LowestBit(Row);

            if (!Equations[Pivot]) {
                Equations[Pivot] = Row;
                Value[Pivot] = Target;
                Free &= ~(uint64_t(1) << Pivot);
                break;
            }
            Row ^= Equations[Pivot];
            Target ^= Value[Pivot];
        }
        if (!Row && Target) {
            return false;
        }
    }

    //
    // Complementing a balanced table preserves every split. Fix one
    // free bit to zero, then back-substitute to get a particular solution
    // and one homogeneous solution for each remaining free bit.
    //

    if (Free) {
        Free &= Free - 1;
    }
    while (Free) {
        Basis[Count++] = uint64_t(1) << LowestBit(Free);
        Free &= Free - 1;
    }
    for (Index = Variables; Index-- > 0;) {
        const uint64_t Row = Equations[Index];
        uint32_t Parity;
        uint32_t Bit;

        if (!Row) {
            continue;
        }
        Parity = PopCount(Offset & Row) & 1;
        Offset |= uint64_t(Parity ^ Value[Index]) << Index;
        for (Bit = 0; Bit < Count; ++Bit) {
            Parity = PopCount(Basis[Bit] & Row) & 1;
            Basis[Bit] |= uint64_t(Parity) << Index;
        }
    }

    //
    // Walk at most 16 free bits per trial in Gray order. For a larger
    // basis, shuffle the directions and randomize the remaining bits.
    // The tight 16-by-16 case needs a larger search budget.
    //

    Steps = 1u << std::min(Count, 16u);
    Limit = Count <= 16 ? 1 : (Groups >= 24 ? 16 : 2);
    if (Groups == 16 && Size == 16 && Count > 16) {
        Limit = 96;
    }
    for (Trial = 0; Trial < Limit; ++Trial) {
        const uint64_t Bits = Random();
        uint64_t Current = Offset;
        uint32_t Step;

        std::shuffle(Basis, Basis + Count, Random);
        for (Index = 16; Index < Count; ++Index) {
            if ((Bits >> Index) & 1) {
                Current ^= Basis[Index];
            }
        }
        for (Step = 0; Step < Steps; ++Step) {
            if (Step) {
                Current ^= Basis[LowestBit(Step)];
            }
            for (Group = 0; Group < Groups; ++Group) {
                uint32_t Ones = 0;
                uint32_t Bit;

                for (Bit = 0; Bit <= High[Group]; ++Bit) {
                    Ones += PopCount(Current & Plane[Group][Bit]) << Bit;
                }
                if (Ones != Size / 2) {
                    break;
                }
            }
            if (Group == Groups) {
                *Table = Current;
                return true;
            }
        }
    }
    return false;
}

_Success_(return)
bool
Prefix(
    _In_ uint32_t N,
    _In_ uint32_t Groups,
    _In_reads_(N) const uint32_t *Keys,
    _In_ uint32_t Inner,
    _In_ uint32_t Seed,
    _Out_writes_(6 - Inner) uint8_t *Pins,
    _Out_ uint64_t *Table
    )
{
    std::mt19937_64 Random(Seed);
    std::vector<uint8_t> Addresses(N);
    uint8_t Candidates[32];
    const uint32_t Available = VaryingPins(N, Keys, Candidates);
    const uint32_t Width = 6 - Inner;
    const uint32_t Slices = 1u << Inner;
    const uint32_t Size = N / Groups;
    const uint32_t Trials = Size == 2 ? 250000 : (Inner == 2 ? 2048 : 128);
    uint32_t Trial;

    if (Available < Width) {
        return false;
    }
    for (Trial = 0; Trial < Trials; ++Trial) {
        uint64_t Init = 0;
        uint32_t Index;
        uint32_t Slice;

        std::shuffle(Candidates, Candidates + Available, Random);
        for (Index = 0; Index < N; ++Index) {
            Addresses[Index] = Project(Keys[Index], Width, Candidates);
        }
        for (Slice = 0; Slice < Slices; ++Slice) {
            const uint8_t *First = Addresses.data() + Slice * (N / Slices);
            uint64_t Partial;

            if (!SplitSlice(Size, Groups / Slices, Width, First, Random,
                            &Partial)) {
                break;
            }
            Init |= Partial << (Slice << Width);
        }
        if (Slice == Slices) {
            std::copy_n(Candidates, Width, Pins);
            *Table = Init;
            return true;
        }
    }
    return false;
}
