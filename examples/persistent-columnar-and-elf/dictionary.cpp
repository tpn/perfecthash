// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "build.hpp"
#include "files.hpp"
#include <iostream>
#include <string_view>

using namespace persistent;

int main(int Argc, char **Argv)
try {
    if (Argc == 4 && std::string_view(Argv[1]) == "build") {
        const auto Keys = Load<Key>(Argv[2], UINT32_MAX);
        Save(Argv[3], Build(Keys));
    } else if (Argc == 5 && std::string_view(Argv[1]) == "probe") {
        const Mapping File(Argv[2]);
        const View Index(File.Data, File.Size);
        const auto Probes = Load<Key>(Argv[3]);
        std::vector<Row> Rows(Probes.size());
        for (size_t I = 0; I < Probes.size(); ++I) {
            Rows[I] = Index.Find(Probes[I]);
        }
        Save(Argv[4], Rows);
    } else {
        std::cerr << "dictionary build keys.u64 index.ph\n"
                     "dictionary probe index.ph probes.u64 rows.u32\n";
        return 2;
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}
