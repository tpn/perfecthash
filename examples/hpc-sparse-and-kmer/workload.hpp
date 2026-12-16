// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hpc {

using Key = uint64_t;
using Row = uint32_t;
constexpr Row Miss = UINT32_MAX;

inline void Require(bool Ok, const char *Message)
{
    if (!Ok) {
        throw std::runtime_error(Message);
    }
}

inline Key Pair(Row R, Row C)
{
    return (Key(R) << 32) | C;
}

// A permutation modulo 2^62. The odd multipliers and xor-shifts are
// invertible, so the two disjoint input ranges cannot intersect.
inline Key Permute(Key K)
{
    constexpr Key Mask = (Key(1) << 62) - 1;
    K = ((K ^ (K >> 30)) * 0xbf58476d1ce4e5b9ULL) & Mask;
    K = ((K ^ (K >> 27)) * 0x94d049bb133111ebULL) & Mask;
    return K ^ (K >> 31);
}

struct Workload {
    std::vector<Key> Keys, Probes;
    std::vector<Row> Expected, Starts, Columns;
    bool Assembly = false;
    Row Misses = 0;

    void Mesh(Row N, bool Tet)
    {
        Require(N <= 160, "mesh side exceeds limit");
        const Row S = N + 1;
        Probes.reserve(size_t(N) * N * N * (Tet ? 96 : 64));
        for (Row Z = 0; Z < N; ++Z) {
            for (Row Y = 0; Y < N; ++Y) {
                for (Row X = 0; X < N; ++X) {
                    const Row Base = (Z * S + Y) * S + X;
                    const auto Element = [&](std::initializer_list<Row> Nodes) {
                        for (Row R : Nodes) {
                            for (Row C : Nodes) {
                                Probes.push_back(Pair(Base + R, Base + C));
                            }
                        }
                    };
                    const Row Far = S*S + S + 1;
                    if (Tet) {
                        // Six tetrahedra share the body diagonal.
                        std::array<Row, 3> D{1, S, S*S};
                        do {
                            Element({0, D[0], D[0]+D[1], Far});
                        } while (std::next_permutation(D.begin(), D.end()));
                    } else {
                        Element({0, 1, S, S+1, S*S, S*S+1, S*S+S, Far});
                    }
                }
            }
        }
    }

    void Matrix(const std::string &Path)
    {
        std::ifstream In(Path);
        std::string Line, Field, Shape;
        std::getline(In, Line);
        constexpr auto Header = "%%MatrixMarket matrix coordinate ";
        Require(Line.rfind(Header, 0) == 0, "expected coordinate Matrix Market");
        std::istringstream Meta(Line.substr(std::string(Header).size()));
        Meta >> Field >> Shape;
        Require((Shape == "general" || Shape == "symmetric") &&
                (Field == "pattern" || Field == "real" || Field == "integer"),
                "unsupported Matrix Market type");
        while (std::getline(In, Line) && !Line.empty() && Line[0] == '%') {}
        size_t Rows, Cols, Count;
        std::istringstream Size(Line);
        Require((Size >> Rows >> Cols >> Count) && Rows && Rows == Cols &&
                Rows <= 50000000 && Count && Count <= 50000000,
                "invalid matrix dimensions");
        for (size_t I = 0; I < Count; ++I) {
            size_t R, C;
            Require(bool(std::getline(In, Line)), "truncated matrix");
            std::istringstream Entry(Line);
            Require((Entry >> R >> C) && R && C && R <= Rows && C <= Cols,
                    "invalid matrix coordinate");
            Probes.push_back(Pair(R-1, C-1));
            if (Shape == "symmetric" && R != C) {
                Probes.push_back(Pair(C-1, R-1));
            }
        }
    }

    void Csr()
    {
        Starts.resize((Keys.back() >> 32) + 2);
        Columns.reserve(Keys.size());
        for (Key K : Keys) {
            ++Starts[(K >> 32) + 1];
            Columns.push_back(Row(K));
        }
        std::partial_sum(Starts.begin(), Starts.end(), Starts.begin());
    }

    void Assemble()
    {
        Assembly = true;
        Keys = Probes;
        std::sort(Keys.begin(), Keys.end());
        Keys.erase(std::unique(Keys.begin(), Keys.end()), Keys.end());
        Expected.resize(Keys.size());
        for (Key K : Probes) {
            ++Expected[std::lower_bound(Keys.begin(), Keys.end(), K) - Keys.begin()];
        }
        Csr();
    }

    void Dictionary(Row N, Row Q, Row MissPercent)
    {
        Keys.resize(N);
        for (Row I = 0; I < N; ++I) {
            Keys[I] = Permute(I);
        }
        std::sort(Keys.begin(), Keys.end());
        Queries(Q, MissPercent, true);
    }

    void Queries(Row Q, Row Percent, bool RandomKeys)
    {
        std::mt19937_64 Rng(649);
        Misses = Key(Q) * Percent / 100;
        Probes.resize(Q);
        Expected.resize(Q);
        std::fill_n(Expected.begin(), Misses, Miss);
        for (Row I = Misses; I < Q; ++I) {
            Expected[I] = Rng() % Keys.size();
        }
        std::shuffle(Expected.begin(), Expected.end(), Rng);
        for (Row I = 0; I < Q; ++I) {
            const Row Id = Expected[I];
            if (Id != Miss) {
                Probes[I] = Keys[Id];
            } else if (RandomKeys) {
                Probes[I] = Permute(Keys.size() + I);
            } else {
                Probes[I] = Keys[Rng() % Keys.size()] ^ 1;
            }
        }
    }
};

} // namespace hpc
