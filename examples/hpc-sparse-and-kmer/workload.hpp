// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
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
    size_t MatrixRows = 0;

    // Match ordered streams across C++ and Rust outside the timed region.
    uint64_t Fingerprint() const
    {
        uint64_t Hash = 14695981039346656037ull;
        const auto Mix = [&](Key Word) {
            Hash = (Hash ^ Word) * 1099511628211ull;
        };
        Mix(Keys.size());
        Mix(Probes.size());
        if (!Starts.empty()) {
            Mix(Starts.size()-1);  // Include trailing empty rows.
        }
        for (Key K : Keys) {
            Mix(K);
        }
        for (Key K : Probes) {
            Mix(K);
        }
        return Hash;
    }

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
        Require(In.is_open(), "cannot open matrix file");
        std::string Line, Field, Shape;
        std::getline(In, Line);
        for (char &Ch : Line) {
            Ch = static_cast<char>(std::tolower(static_cast<unsigned char>(Ch)));
        }
        std::istringstream Meta(Line);
        std::string Banner, Object, Format;
        Require(bool(Meta >> Banner >> Object >> Format >> Field >> Shape) &&
                Banner == "%%matrixmarket" && Object == "matrix" &&
                Format == "coordinate", "expected coordinate Matrix Market");
        Meta >> std::ws;
        Require(Meta.eof(), "invalid matrix header");
        Require((Shape == "general" || Shape == "symmetric") &&
                (Field == "pattern" || Field == "real" || Field == "integer"),
                "unsupported Matrix Market type");
        // Consume blank lines and indentation without joining records.
        const auto Next = [&]() {
            return bool(std::getline(In >> std::ws, Line));
        };
        const auto Number = [](std::istringstream &Entry, Row Limit,
                               const char *Error) {
            std::string Text;
            Entry >> Text;
            Row Value = 0;
            const auto End = Text.data()+Text.size();
            const auto Begin = Text.data() + (Text.rfind('+', 0) == 0);
            const auto Parsed = std::from_chars(Begin, End, Value);
            Require(Parsed.ec == std::errc{} && Parsed.ptr == End &&
                    Value > 0 && Value <= Limit, Error);
            return Value;
        };
        constexpr auto Dimensions = "invalid matrix dimensions";
        do {
            Require(Next(), Dimensions);
        } while (Line.front() == '%');
        std::istringstream Size(Line);
        const Row Rows = Number(Size, 50000000, Dimensions);
        const Row Cols = Number(Size, 50000000, Dimensions);
        const Row Count = Number(Size, 50000000, Dimensions);
        Size >> std::ws;
        Require(Size.eof() && Rows == Cols, Dimensions);
        MatrixRows = Rows;
        for (size_t I = 0; I < Count; ++I) {
            Require(Next(), "truncated matrix");
            std::istringstream Entry(Line);
            const Row R = Number(Entry, Rows, "invalid matrix coordinate");
            const Row C = Number(Entry, Cols, "invalid matrix coordinate");
            if (Field == "real") {
                double Value;
                Require(bool(Entry >> Value), "invalid matrix value");
            } else if (Field == "integer") {
                int64_t Value;
                Require(bool(Entry >> Value), "invalid matrix value");
            }
            Entry >> std::ws;
            Require(Entry.eof(), "extra matrix field");
            Probes.push_back(Pair(R-1, C-1));
            if (Shape == "symmetric" && R != C) {
                Probes.push_back(Pair(C-1, R-1));
            }
        }
        while (Next()) {
            Require(Line.front() == '%', "extra matrix entry");
        }
        Require(In.eof() && !In.bad(), "matrix read failed");
    }

    void Csr()
    {
        Starts.resize(MatrixRows ? MatrixRows+1 : (Keys.back() >> 32)+2);
        Columns.reserve(Keys.size());
        for (Key K : Keys) {
            ++Starts[(K >> 32) + 1];
            Columns.push_back(Row(K));
        }
        std::partial_sum(Starts.begin(), Starts.end(), Starts.begin());
    }

    void Assemble()
    {
        Require(!Probes.empty(), "empty assembly workload");
        Assembly = true;
        // Release duplicate coordinates before allocating CSR and indexes.
        {
            auto Sorted = Probes;
            std::sort(Sorted.begin(), Sorted.end());
            size_t Unique = 1;
            for (size_t I = 1; I < Sorted.size(); ++I) {
                Unique += Sorted[I] != Sorted[I-1];
            }
            if (Unique == Sorted.size()) {
                Keys.swap(Sorted);
                Expected.assign(Unique, 1);
            } else {
                Keys.reserve(Unique);
                Expected.reserve(Unique);
                for (Key K : Sorted) {
                    if (Keys.empty() || Keys.back() != K) {
                        Keys.push_back(K);
                        Expected.push_back(0);
                    }
                    ++Expected.back();
                }
            }
        }
        Csr();
    }

    // Row degrees follow a truncated power law. Graph columns are
    // larger than the canonical source, even after a low-bit flip.
    // A tensor row packs two 16-bit coordinates, as does its suffix.
    void Sparse(bool Graph, Row Hub, Row Q, Row Percent)
    {
        constexpr Row Rows = 65536;
        constexpr Row Total = 1u << 22;
        Row Extra = Total;
        for (Row R = 0; R < Rows; ++R) {
            Extra -= Hub / (R+1);
        }
        Keys.reserve(Total);
        for (Row R = 0; R < Rows; ++R) {
            const Row Prefix = Graph ? R : ((R >> 12) << 16) | (R & 4095);
            const Row Degree = Extra / Rows + (R < Extra % Rows) + Hub / (R+1);
            for (Row J = 0; J < Degree; ++J) {
                const Row P = J*2654435761u + R*2246822519u;
                const Row C = Graph ? (R+1)*2 + 2*(P & 0xfffffu) : P*2;
                Keys.push_back(Pair(Prefix,C));
            }
        }
        std::sort(Keys.begin(), Keys.end());
        Csr();
        Queries(Q, Percent, false);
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

struct Padding {
    Row Width = 0;
    std::vector<Row> Padded;

    explicit Padding(const Workload &W)
    {
        for (size_t I = 1; I < W.Starts.size(); ++I) {
            Width = std::max(Width, W.Starts[I]-W.Starts[I-1]);
        }
        const size_t Size = size_t(Width)*(W.Starts.size()-1);
        if (Size > 8*W.Keys.size()) {
            return;
        }
        Padded.resize(Size, Miss);
        for (size_t R = 0; R+1 < W.Starts.size(); ++R) {
            std::copy_n(W.Columns.data()+W.Starts[R],
                        W.Starts[R+1]-W.Starts[R], Padded.data()+R*Width);
        }
    }
};

} // namespace hpc
