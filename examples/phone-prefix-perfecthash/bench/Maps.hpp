/*++
Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:
    Maps.hpp

Abstract:
    Two experimental maps for libphonenumber's English +1 table.
--*/
#pragma once
#include <PerfectHash/PhString.hpp>
#include <phonenumbers/geocoding/geocoding_data.h>
#include <phonenumbers/phonenumberutil.h>

namespace i18n::phonenumbers {
class PhMap {
public:
    void ReadAreaCodeMap(const PrefixDescriptions *Data);
    const char *Lookup(const PhoneNumber &Number) const;
    size_t Bytes() const { return Table->ResidentBytes(); }

private:
    const PhoneNumberUtil &Util = *PhoneNumberUtil::GetInstance();
    const PrefixDescriptions *Entries = nullptr;
    std::unique_ptr<perfect_hash::PhPrefix> Table;
};

class NumericMap {
public:
    void ReadAreaCodeMap(const PrefixDescriptions *Data);
    const char *Lookup(const PhoneNumber &Number) const;

private:
    const PrefixDescriptions *Entries = nullptr;
};
}
