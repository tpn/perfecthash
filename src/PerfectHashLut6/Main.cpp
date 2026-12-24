/*++
    Copyright (c) 2026 Trent Nelson
    SPDX-License-Identifier: Apache-2.0

    Generate a one-cycle XC7 indexer for a static stream of known keys.
    A separate slot file describes how to permute application payloads.
--*/
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#endif

#include "Index.h"

static
std::vector<uint32_t>
ReadKeys(
    _In_z_ const char *Path
    )
{
    std::ifstream Input(Path, std::ios::binary | std::ios::ate);
    std::streamoff Bytes = Input.tellg();
    std::vector<uint32_t> Keys;
    std::vector<uint32_t> Sorted;

    if (!Input || Bytes < 0) {
        throw std::runtime_error(std::string("cannot open or size ") + Path);
    }
    if (Bytes < 8 || Bytes > 8192 * 4 || (Bytes & (Bytes - 1))) {
        throw std::runtime_error("expected a power of two, 2..8192 uint32 keys");
    }
    Input.seekg(0);
    Keys.resize(size_t(Bytes / 4));
    for (uint32_t &Key : Keys) {
        unsigned char Data[4];

        if (!Input.read(reinterpret_cast<char *>(Data), sizeof(Data))) {
            throw std::runtime_error("error reading keys");
        }
        Key = Data[0] | (Data[1] << 8) | (Data[2] << 16) |
              (uint32_t(Data[3]) << 24);
    }
    Sorted = Keys;
    std::sort(Sorted.begin(), Sorted.end());
    if (std::adjacent_find(Sorted.begin(), Sorted.end()) != Sorted.end()) {
        throw std::runtime_error("duplicate key");
    }
    return Keys;
}

static
std::string
Wire(
    _In_ uint32_t Number
    )
{
    if (Number < 32) {
        return "key_q[" + std::to_string(Number) + "]";
    }
    return "g" + std::to_string(Number);
}

static
std::string
Emit(
    _In_ const CIRCUIT &Net
    )
{
    std::ostringstream Output;
    uint32_t Number = 32;
    uint32_t Index;

    Output.exceptions(std::ios::badbit | std::ios::failbit);
    Output << R"(// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
// Known members only. valid_out indicates timing. Misses may alias any slot.
module PerfectHashLut6Index (
    input wire clk, reset, valid_in,
    input wire [31:0] key_in,
    output logic valid_out,
    output logic [31:0] index_out
);
    logic valid_q;
    logic [31:0] key_q;
)";

    for (const GATE &Gate : Net.Gates) {
        const auto &Pins = Gate.Pins;
        std::string Result = Wire(Number);
        uint32_t Pin;

        Output << "    wire " << Result << ";\n";
        if (!Gate.HardMux) {
            Output << "    LUT6 #(.INIT(64'h" << std::hex << std::setw(16)
                   << std::setfill('0') << Gate.Init << std::dec
                   << ")) u" << Number << " (";
            for (Pin = 0; Pin < 6; ++Pin) {
                Output << ".I" << Pin << "(" << Wire(Pins[Pin]) << "), ";
            }
            Output << ".O(" << Result << "));\n";
        } else {
            if (Gate.HardMux == 4) {
                Output << "    wire " << Result << "_0, " << Result << "_2;\n";
            }
            for (Pin = 0; Pin < Gate.HardMux; Pin += 2) {
                std::string Suffix = "_" + std::to_string(Pin);

                Output << "    MUXF7 m" << Number << Suffix
                       << " (.I0(" << Wire(Pins[Pin])
                       << "), .I1(" << Wire(Pins[Pin+1])
                       << "), .S(" << Wire(Pins[Gate.HardMux])
                       << "), .O(" << Result
                       << (Gate.HardMux == 4 ? Suffix : "") << "));\n";
            }
            if (Gate.HardMux == 4) {
                Output << "    MUXF8 m" << Number << " (.I0(" << Result
                       << "_0), .I1(" << Result << "_2), .S("
                       << Wire(Pins[5]) << "), .O(" << Result << "));\n";
            }
        }
        ++Number;
    }
    Output << R"(
    always_ff @(posedge clk) begin
        key_q <= key_in;
        valid_q <= !reset && valid_in;
        valid_out <= !reset && valid_q;
        index_out <= {)" << 32 - Net.Outputs.size() << "'b0";
    for (Index = uint32_t(Net.Outputs.size()); Index > 0; --Index) {
        Output << ", " << Wire(Net.Outputs[Index-1]);
    }
    Output << "};\n    end\nendmodule\n";
    return Output.str();
}

static
void
WriteNewFile(
    _In_z_ const char *Path,
    _In_ const std::string &Data
    )
{
    FILE *File;
    size_t Written;
#ifdef _WIN32
    int Descriptor;

    //
    // Older Windows runtimes do not honor the exclusive fopen mode.
    //
    Descriptor = _open(Path, _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY,
                       _S_IREAD | _S_IWRITE);
    if (Descriptor < 0) {
        throw std::runtime_error(std::string("cannot create ") + Path);
    }
    File = _fdopen(Descriptor, "wb");
    if (!File) {
        _close(Descriptor);
        std::remove(Path);
    }
#else
    File = std::fopen(Path, "wbx");
#endif
    if (!File) {
        throw std::runtime_error(std::string("cannot create ") + Path);
    }
    Written = std::fwrite(Data.data(), 1, Data.size(), File);
    if (std::fclose(File) || Written != Data.size()) {
        std::remove(Path);
        throw std::runtime_error(std::string("cannot write ") + Path);
    }
}

int
main(
    _In_ int Argc,
    _In_reads_(Argc) char **Argv
    )
{
    try {
        uint32_t Seed = 220;
        bool FallbackOnly = false;
        int Index = 1;
        std::vector<uint32_t> Keys;
        std::vector<uint32_t> Slots;
        CIRCUIT Net;
        std::ostringstream Map;

        if (Argc < 5 || std::string(Argv[Index++]) != "--known-members-only") {
            throw std::runtime_error(
                "usage: PerfectHashLut6 --known-members-only [--seed N] "
                "[--fallback-only] keysfile output.sv slots.txt");
        }
        while (Index < Argc - 3) {
            std::string Option = Argv[Index++];

            if (Option == "--fallback-only") {
                FallbackOnly = true;
            } else if (Option == "--seed" && Index < Argc - 3) {
                std::string Value = Argv[Index++];
                const char *End = Value.data() + Value.size();
                auto Result = std::from_chars(Value.data(), End, Seed);

                if (Result.ec != std::errc{} || Result.ptr != End) {
                    throw std::runtime_error("expected a decimal uint32 seed");
                }
            } else {
                throw std::runtime_error("invalid option or missing argument");
            }
        }
        Keys = ReadKeys(Argv[Index]);
        Net = BuildIndex(Keys, Seed, FallbackOnly, Slots);
        Map.exceptions(std::ios::badbit | std::ios::failbit);
        for (uint32_t Slot : Slots) {
            Map << Slot << '\n';
        }
        WriteNewFile(Argv[Index+1], Emit(Net));
        try {
            WriteNewFile(Argv[Index+2], Map.str());
        } catch (...) {
            std::remove(Argv[Index+1]);
            throw;
        }
    } catch (const std::exception &Error) {
        std::cerr << "PerfectHashLut6: " << Error.what() << '\n';
        return 1;
    }
    return 0;
}
