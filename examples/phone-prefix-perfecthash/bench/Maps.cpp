/*++
Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:
    Maps.cpp

Abstract:
    Keep Google's generated description pointers and input conventions.
    The integer control is intentionally specific to the +1 workload.
--*/
#include "Maps.hpp"
#include <phonenumbers/phonenumber.pb.h>
#include <phonenumbers/stringutil.h>
#include <algorithm>
#include <stdexcept>

namespace i18n::phonenumbers {
void PhMap::ReadAreaCodeMap(const PrefixDescriptions *Data)
{
    Entries = Data;
    std::vector<std::string> Text;
    std::vector<std::string_view> Keys;
    Text.reserve(Data->prefixes_size);
    Keys.reserve(Data->prefixes_size);
    for (int I = 0; I < Data->prefixes_size; ++I) {
        Text.push_back(SimpleItoa(Data->prefixes[I]));
        Keys.emplace_back(Text.back());
    }
    Table = std::make_unique<perfect_hash::PhPrefix>(Keys);
    if (!Table->UsesChm()) {
        throw std::runtime_error("Expected a solved graph");
    }
}

const char *PhMap::Lookup(const PhoneNumber &Number) const
{
    std::string National;
    Util.GetNationalSignificantNumber(Number, &National);
    const auto Id = Table->Longest(SimpleItoa(Number.country_code()) + National);
    return Id == perfect_hash::PhPrefix::Miss ? nullptr : Entries->descriptions[Id];
}

void NumericMap::ReadAreaCodeMap(const PrefixDescriptions *Data)
{
    Entries = Data;
    const int Lengths[] = {4, 5, 6, 7};
    if (Data->possible_lengths_size != 4 ||
        !std::equal(Lengths, Lengths + 4, Data->possible_lengths)) {
        throw std::runtime_error("Unexpected prefix lengths");
    }
}

const char *NumericMap::Lookup(const PhoneNumber &Number) const
{
    // For a ten-digit national number with no leading zeros, discard
    // the synthetic last four digits, then prepend the country code.
    int Key = 1000000 + static_cast<int>(Number.national_number() / 10000);
    auto Begin = Entries->prefixes;
    auto End = Begin + Entries->prefixes_size;
    for (int Length = 7; Length >= 4; --Length, Key /= 10) {
        auto Pos = std::lower_bound(Begin, End, Key);
        if (Pos != End && *Pos == Key) {
            return Entries->descriptions[Pos - Begin];
        }
        if (Pos == Begin) {
            break;
        }
        End = Pos;
    }
    return nullptr;
}
}
