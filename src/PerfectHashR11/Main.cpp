/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Main.cpp

Abstract:

    Build and verify a self-contained, immutable R11 SystemVerilog image.

--*/

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../PerfectHash/PilotMphf.h"
#include "R11.h"
#include "R11Source.h"

#ifdef PH_R11_CUDA
#include "PilotMphfCuda.cuh"
extern "C" PH_CUDA_BUILD_PILOT_MPHF PhCudaBuildR11PilotMphf;
#endif

using std::filesystem::path;
using std::vector;

static constexpr uint64_t BaseSeed = 12345;

static
vector<uint32_t>
ReadKeys(
    _In_z_ const char *Name
    )
{
    std::ifstream Input(Name, std::ios::binary | std::ios::ate);
    std::streamoff Size = Input.tellg();
    vector<uint32_t> Keys;
    vector<uint32_t> Sorted;
    uint32_t Index;

    if (!Input || Size < 0) {
        throw std::runtime_error(std::string("could not open or size ") + Name);
    }
    if (Size == 0 || Size % 4 || Size > R11_MAX_KEYS * 4) {
        throw std::runtime_error("expected 1..32440 little-endian uint32 keys");
    }
    Input.seekg(0);
    Keys.resize((size_t)Size / 4);
    for (Index = 0; Index < Keys.size(); Index++) {
        unsigned char Bytes[4];

        if (!Input.read((char *)Bytes, sizeof(Bytes))) {
            throw std::runtime_error(std::string("could not read ") + Name);
        }
        Keys[Index] = Bytes[0] | ((uint32_t)Bytes[1] << 8) |
                      ((uint32_t)Bytes[2] << 16) | ((uint32_t)Bytes[3] << 24);
    }
    Sorted = Keys;
    std::sort(Sorted.begin(), Sorted.end());
    if (std::adjacent_find(Sorted.begin(), Sorted.end()) != Sorted.end()) {
        throw std::runtime_error("duplicate key");
    }
    return Keys;
}

template<typename Word>
static
void
WriteRom(
    _In_ const path &Name,
    _In_reads_(Count) const Word *Values,
    _In_ uint32_t Count,
    _In_ uint32_t Depth = 1
    )
{
    std::ofstream Output;
    uint32_t Index;

    while (Depth < Count) {
        Depth *= 2;
    }
    Output.exceptions(std::ios::badbit | std::ios::failbit);
    Output.open(Name);
    Output << std::hex << std::setfill('0');
    for (Index = 0; Index < Depth; Index++) {
        Output << std::setw(sizeof(Word) * 2)
               << (Index < Count ? (uint64_t)Values[Index] : 0) << '\n';
    }
    Output.close();
}

static
void
ExportImage(
    _In_ const path &Directory,
    _In_ const vector<uint32_t> &Keys,
    _In_ const PH_PILOT_MPHF_TABLE &Table
    )
{
    const uint32_t Count = (uint32_t)Keys.size();
    vector<uint32_t> Ordered(Count);
    vector<uint8_t> Seen(Count);
    vector<uint16_t> Remap(R11_SLOTS - Count);
    uint32_t Index;

    if (Table.NumParts != 1 || Table.SlotsPerPart != R11_SLOTS) {
        throw std::runtime_error("unexpected R11 geometry");
    }
    for (Index = 0; Index < Remap.size(); Index++) {
        if (Table.Remap[Index] >= Count) {
            throw std::runtime_error("invalid R11 remap");
        }
        Remap[Index] = (uint16_t)Table.Remap[Index];
    }
    for (Index = 0; Index < Count; Index++) {
        const uint32_t Dense = PhPilotMphfIndex32(&Table, Keys[Index]);

        if (Dense >= Count || Seen[Dense]) {
            throw std::runtime_error("R11 verification failed");
        }
        Seen[Dense] = 1;
        Ordered[Dense] = Keys[Index];
    }

    if (!std::filesystem::create_directory(Directory)) {
        throw std::runtime_error("output directory already exists");
    }
    try {
        std::ofstream Output;

        WriteRom(Directory / "R11Pilots.hex", Table.Pilots, Table.BucketsPerPart);
        WriteRom(Directory / "R11Remap.hex", Remap.data(), R11_SLOTS - Count);
        WriteRom(Directory / "R11Keys.hex", Ordered.data(), Count, R11_SLOTS);
        WriteRom(Directory / "R11Weights.hex", R11Matrix.Values, 256);
        Output.exceptions(std::ios::badbit | std::ios::failbit);
        Output.open(Directory / "R11Config.svh");
        Output << "`define PH_R11_VERSION 1\n"
               << "`define PH_R11_COUNT " << Count << "\n"
               << "`define PH_R11_BUCKETS " << Table.BucketsPerPart << "\n"
               << "`define PH_R11_SEED 64'h" << std::hex << std::setw(16)
               << std::setfill('0') << Table.GlobalSeed << "\n";
        Output.close();
        Output.open(Directory / "R11.sv", std::ios::binary);
        Output << R11Source;
        Output.close();
    } catch (...) {
        std::error_code Error;

        std::filesystem::remove_all(Directory, Error);
        throw;
    }
}

#ifdef PH_R11_CUDA
static
void
ExportCuda(
    _In_ const path &Directory,
    _In_ const vector<uint32_t> &Keys
    )
{
    PH_PILOT_CUDA_BUILD Build = {};
    PH_PILOT_MPHF_TABLE Table = {};
    vector<uint32_t> Packed;
    int32_t Status;

    Build.Keys = Keys.data();
    Build.NumberOfKeys = Keys.size();
    Build.KeySizeInBytes = sizeof(uint32_t);
    Build.BaseSeed = BaseSeed;
    if (PhCudaBuildR11PilotMphf(&Build) != PhPilotCudaSuccess) {
        throw std::runtime_error("CUDA size query failed");
    }
    Packed.resize((Build.PackedSize + 3) / 4);
    Build.Packed = (uint8_t *)Packed.data();
    Status = PhCudaBuildR11PilotMphf(&Build);
    if (Status != PhPilotCudaSuccess) {
        throw std::runtime_error("CUDA construction failed with status " +
                                 std::to_string(Status));
    }

    Table.NumberOfKeys = Build.NumberOfKeys;
    Table.KeySizeInBytes = Build.KeySizeInBytes;
    Table.GlobalSeed = Build.GlobalSeed;
    Table.NumParts = Build.NumParts;
    Table.BucketsPerPart = Build.BucketsPerPart;
    Table.SlotsPerPart = Build.SlotsPerPart;
    Table.Remap = Packed.data();
    Table.Pilots = (uint8_t *)(Table.Remap + (R11_SLOTS - Keys.size()));
    ExportImage(Directory, Keys, Table);
}
#endif

int
main(
    _In_ int Argc,
    _In_reads_(Argc) char **Argv
    )
{
    try {
        vector<uint32_t> Keys;
        PPH_PILOT_MPHF_TABLE Table = nullptr;

        if ((Argc != 3 && Argc != 4) ||
            Argv[1][0] == '-' || Argv[2][0] == '-' ||
            (Argc == 4 && std::strcmp(Argv[3], "--cuda"))) {
            throw std::runtime_error(
                "usage: PerfectHashR11 INPUT.keys OUTPUT_DIR [--cuda]"
            );
        }
        Keys = ReadKeys(Argv[1]);
        if (Argc == 4) {
#ifdef PH_R11_CUDA
            ExportCuda(Argv[2], Keys);
            return 0;
#else
            throw std::runtime_error("CUDA support is disabled in this build");
#endif
        }
        if (PhPilotMphfCreate32(Keys.data(), Keys.size(), 1, BaseSeed,
                                &Table) != S_OK) {
            throw std::runtime_error("CPU construction failed");
        }
        {
            std::unique_ptr<PH_PILOT_MPHF_TABLE, decltype(&PhPilotMphfDestroy)>
                Owner(Table, PhPilotMphfDestroy);

            ExportImage(Argv[2], Keys, *Owner);
        }
        return 0;

    } catch (const std::exception &Error) {
        std::cerr << "PerfectHashR11: " << Error.what() << '\n';
        return 1;
    }
}
