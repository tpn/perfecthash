/*++
Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:
    Probe.cpp

Abstract:
    Time the map, a full geocoder call and parsing plus geocoding.
    Compare every description outside the timed interval.
--*/
#include "Maps.hpp"
#include "PhGeocoder.h"
#include "NumericGeocoder.h"
#include <phonenumbers/phonenumber.pb.h>
#include <phonenumbers/geocoding/area_code_map.h>
#include <phonenumbers/geocoding/phonenumber_offline_geocoder.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace i18n::phonenumbers;
using Clock = std::chrono::steady_clock;
using std::string;
using std::vector;

void Check(bool Ok, const char *Message)
{
    if (!Ok) {
        throw std::runtime_error(Message);
    }
}

auto Since(Clock::time_point Start)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - Start).count();
}

const PrefixDescriptions *English()
{
    for (int I = 0; I < get_prefix_language_code_pairs_size(); ++I) {
        if (string(get_prefix_language_code_pairs()[I]) == "1_en") {
            return get_prefix_descriptions(I);
        }
    }
    throw std::runtime_error("English +1 table missing");
}

struct Fixture {
    const PhoneNumberUtil *Util = PhoneNumberUtil::GetInstance();
    const Locale &Language = Locale::getEnglish();
    vector<string> Text;
    vector<PhoneNumber> Parsed;
    vector<const char *> Oracle;
    vector<string> Expected;

    void Parse(const string &Value, PhoneNumber *Result) const
    {
        Check(Util->Parse(Value, "ZZ", Result) == PhoneNumberUtil::NO_PARSING_ERROR,
              "parse failure");
    }

    Fixture(const PrefixDescriptions *Data, const char *Path)
    {
        std::map<string, const char *> ByPrefix;
        for (int I = 0; I < Data->prefixes_size; ++I) {
            auto Key = std::to_string(Data->prefixes[I]);
            Check(Key[0] == '1' && Key.size() >= 4 && Key.size() <= 7,
                  "wrong table");
            ByPrefix.emplace(Key, Data->descriptions[I]);
        }
        Check(ByPrefix.size() == 32498, "unexpected key count");
        std::map<string, uint32_t> Id;
        for (const auto &Entry : ByPrefix) {
            Id.emplace(Entry.first, Id.size());
        }
        std::ifstream In(Path);
        string Digits;
        uint32_t Want;
        size_t Misses = 0;
        while (In >> Want >> Digits) {
            Check(Digits.size() == 7 && Digits[0] == '1' &&
                  Digits.find_first_not_of("0123456789") == string::npos,
                  "bad exchange");
            Text.push_back("+" + Digits + "0000");
            Parsed.emplace_back();
            Parse(Text.back(), &Parsed.back());
            Check(Parsed.back().country_code() == 1 &&
                  Parsed.back().national_number() ==
                      std::stoull(Digits.substr(1)) * 10000 &&
                  Parsed.back().national_number() >= 1000000000ULL,
                  "unexpected parsed number");
            while (!Digits.empty() && !ByPrefix.count(Digits)) {
                Digits.pop_back();
            }
            Check(Want == (Digits.empty() ? UINT32_MAX : Id.at(Digits)),
                  "oracle mismatch");
            Misses += Digits.empty();
            Oracle.push_back(Digits.empty() ? nullptr : ByPrefix.at(Digits));
        }
        Check(In.eof() && Text.size() == 198011 && Misses == 1354,
              "unexpected fixture");
    }
};

void VerifyRows(const PrefixDescriptions *Data, const char *Path)
{
    // Repeated descriptions can share a pointer. Give each row a
    // distinct label and replay every query to verify row identity.
    PrefixDescriptions Tagged = *Data;
    vector<string> Labels(Data->prefixes_size);
    vector<const char *> Tags;
    for (int I = 0; I < Data->prefixes_size; ++I) {
        Labels[I] = std::to_string(Data->prefixes[I]);
        Tags.push_back(Labels[I].c_str());
    }
    Tagged.descriptions = Tags.data();
    Fixture Input(&Tagged, Path);
    AreaCodeMap Stock;
    PhMap Indexed;
    NumericMap Numeric;
    Stock.ReadAreaCodeMap(&Tagged);
    Indexed.ReadAreaCodeMap(&Tagged);
    Numeric.ReadAreaCodeMap(&Tagged);
    std::set<const char *> Seen;
    for (size_t I = 0; I < Input.Parsed.size(); ++I) {
        const auto &Number = Input.Parsed[I];
        const auto Expected = Input.Oracle[I];
        Check(Stock.Lookup(Number) == Expected &&
              Indexed.Lookup(Number) == Expected &&
              Numeric.Lookup(Number) == Expected, "wrong prefix row");
        if (Expected) {
            Seen.insert(Expected);
        }
    }
    Check(Seen.size() == 29673, "unexpected prefix coverage");
    std::cout << Input.Parsed.size() << " queries matched, "
              << Seen.size() << " distinct prefixes hit\n";
}

template<typename Map>
auto Setup(Map &Table, const PrefixDescriptions *Data)
{
    const auto Start = Clock::now();
    Table.ReadAreaCodeMap(Data);
    return Since(Start);
}

struct Benchmark {
    Fixture &Input;
    vector<const char *> MapOutput;
    vector<string> Output;
    string Stage;
    bool Reverse;

    Benchmark(Fixture &F, const char *Name, bool Backwards) :
        Input(F), MapOutput(F.Text.size()), Output(F.Text.size()),
        Stage(Name), Reverse(Backwards)
    {
    }

    template<typename Map, typename Geocoder>
    void Run(int Pass, const char *Method, const Map &Lookup,
             const Geocoder &Geo)
    {
        const auto Count = Input.Parsed.size();
        const bool MapOnly = Stage == "map";
        const bool Parse = Stage == "parse";
        const auto Start = Clock::now();
        if (MapOnly) {
            for (size_t I = 0; I < Count; ++I) {
                MapOutput[I] = Lookup.Lookup(Input.Parsed[I]);
            }
        } else if (Parse) {
            for (size_t I = 0; I < Count; ++I) {
                PhoneNumber Number;
                Input.Parse(Input.Text[I], &Number);
                Output[I] = Geo.GetDescriptionForNumber(Number, Input.Language);
            }
        } else {
            for (size_t I = 0; I < Count; ++I) {
                Output[I] = Geo.GetDescriptionForNumber(Input.Parsed[I],
                                                        Input.Language);
            }
        }
        const auto Ns = Since(Start);
        size_t Nonempty = 0;
        size_t Bytes = 0;
        if (MapOnly) {
            // All maps must return the same generated description pointer
            // or null, preserving even the null / empty distinction.
            Check(MapOutput == Input.Oracle, "map output mismatch");
            for (auto Result : MapOutput) {
                if (Result && *Result) {
                    ++Nonempty;
                    Bytes += std::char_traits<char>::length(Result);
                }
            }
        } else {
            Check(Output == Input.Expected, "geocoder output mismatch");
            for (const auto &Result : Output) {
                Nonempty += !Result.empty();
                Bytes += Result.size();
            }
        }
        std::cout << Stage << ',' << (Reverse ? "reverse" : "forward")
                  << ',' << Pass << ',' << Method << ',' << Count << ','
                  << Ns << ',' << Nonempty << ',' << Bytes << std::endl;
    }
};
}

int main(int Argc, char **Argv)
try {
    Check(Argc == 4,
          "Usage: phone-bench FILE.tsv check|map|geo|parse forward|reverse");
    const string Stage = Argv[2];
    const bool Reverse = string(Argv[3]) == "reverse";
    Check(Stage == "check" || Stage == "map" || Stage == "geo" ||
          Stage == "parse", "bad stage");
    Check(Reverse || string(Argv[3]) == "forward", "bad order");
    const auto Data = English();
    if (Stage == "check") {
        VerifyRows(Data, Argv[1]);
        return 0;
    }
    Fixture Input(Data, Argv[1]);
    AreaCodeMap Stock, Control;
    PhMap Indexed;
    NumericMap Numeric;
    const auto StockNs = Setup(Stock, Data);
    const auto ControlNs = Setup(Control, Data);
    const auto PhNs = Setup(Indexed, Data);
    const auto NumericNs = Setup(Numeric, Data);
    std::cerr << "setup_ns stock=" << StockNs << " control="
              << ControlNs << " ph=" << PhNs
              << " numeric=" << NumericNs << " ph_index_bytes="
              << Indexed.Bytes() << std::endl;

    PhoneNumberOfflineGeocoder Original, Repeat;
    PhGeocoder Modified;
    NumericGeocoder Specialized;
    if (Stage != "map") {
        for (const auto &Number : Input.Parsed) {
            Input.Expected.push_back(
                Original.GetDescriptionForNumber(Number, Input.Language));
        }
    }
    Benchmark Test(Input, Argv[2], Reverse);
    std::cout << "stage,order,pass,method,count,ns,nonempty,bytes" << std::endl;
    for (int Pass = -2; Pass < 7; ++Pass) {
        if (Reverse) {
            Test.Run(Pass, "control", Control, Repeat);
            Test.Run(Pass, "numeric", Numeric, Specialized);
            Test.Run(Pass, "ph", Indexed, Modified);
            Test.Run(Pass, "stock", Stock, Original);
        } else {
            Test.Run(Pass, "stock", Stock, Original);
            Test.Run(Pass, "ph", Indexed, Modified);
            Test.Run(Pass, "numeric", Numeric, Specialized);
            Test.Run(Pass, "control", Control, Repeat);
        }
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << std::endl;
    return 1;
}
