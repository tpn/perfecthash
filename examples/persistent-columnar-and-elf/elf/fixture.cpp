// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "section.hpp"
#include <dlfcn.h>
#include <iostream>

int main(int Argc, char **Argv)
{
    using symbols::Require;
    Require(Argc == 2, "Expected fixture path");
    const char *File = Argv[1];
    const symbols::Object Dso(File);
    const auto Exports = Dso.Exports();
    const symbols::Section Packed(Dso);
    Packed.Verify();
    Require(Packed.Groups() < Packed.Count(), "Missing collision fixture");
    const std::string End(128, 'a');
    for (const char C : {'X', 'Y', 'Z'}) {
        const auto Name = End + C + End + std::string(64, 'a');
        const auto Id = Packed.Find(Name.c_str(), Name.size());
        Require(Id == (C == 'Z' ? 0 : Exports.at(Name)), "Projection alias");
    }
    auto Handle = dlopen(File, RTLD_NOW | RTLD_LOCAL);
    Require(Handle, "dlopen failed");
    for (const char *Name : {"Versioned", "Weak", "Protected", "_ZN4Demo4NameEi",
                             "Older", "Latest", "Hidden", "Historic",
                             "NonDefault", "V1", "V2", "NotAnExport", ""}) {
        dlerror();
        (void)dlsym(Handle, Name);
        const bool Found = dlerror() == nullptr;
        const auto Index = Dso.Find(Name, symbols::Hash(Name));
        std::cout << Name << "," << Index << "," << Found << '\n';
        Require(Packed.Find(Name, std::strlen(Name)) == Index, "Wrong PH id");
        Require(bool(Index) == Found, "Different membership");
        if (Index) {
            Require(Exports.at(Name) == Index, "Different symbol");
        }
    }
    const auto New = reinterpret_cast<int (*)()>(dlsym(Handle, "Versioned"));
    const auto Old = reinterpret_cast<int (*)()>(dlvsym(Handle, "Versioned", "V1"));
    Require(New && Old && New() == 2 && Old() == 1, "Versions not distinct");
    const auto Only = reinterpret_cast<int (*)()>(
        dlvsym(Handle, "NonDefault", "V1"));
    Require(Only && Only() == 9, "Missing non-default version");
    dlclose(Handle);
}
