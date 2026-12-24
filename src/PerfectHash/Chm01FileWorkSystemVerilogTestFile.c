/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Chm01FileWorkSystemVerilogTestFile.c

Abstract:

    Emit a cycle-accurate Verilator scoreboard for a CHM v1 lookup module.
    Use the generated C++23 index routine as the reference for every probe.

--*/

#include "stdafx.h"

_Use_decl_annotations_
HRESULT
SaveSystemVerilogTestFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    )
{
    PCHAR Base;
    PCHAR Output;
    PCSTRING Name;
    ULONG Latency;
    ULONG Mode;
    PTABLE_INFO_ON_DISK Info;
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_TABLE Table;

    Table = Context->Table;
    File = *Item->FilePointer;
    if (!File || !File->BaseAddress) {
        return PH_E_ERROR_DURING_PREPARE_SYSTEM_VERILOG_TEST_FILE;
    }
    Name = &GetActivePath(File)->TableNameA;
    Base = (PCHAR)File->BaseAddress;
    Output = Base;

    //
    // Count edges after the input sampling edge. Check the expected latency
    // with a single pulse before testing consecutive lookups.
    //

    Latency = 2;
    if (Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId ||
        Table->HashFunctionId ==
            PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId) {
        Latency++;
    }
    if (Context->GraphInfoOnDisk->TableInfoOnDisk.Flags.UsingFastRange) {
        Latency++;
    }

    OUTPUT_RAW(SYSTEM_VERILOG_BANNER "scoreboard.\n"
               "#include \"");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_CppHeaderOnly.hpp\"\n"
               "#ifdef PH_RELOAD_IMAGE\n");

    //
    // Use the online hash ordinals on the wire.  They differ from the
    // offline PERFECT_HASH_HASH_FUNCTION_ID values.
    //

    Info = &Context->GraphInfoOnDisk->TableInfoOnDisk;
    switch (Table->HashFunctionId) {
        case PerfectHashHashMultiplyShiftRFunctionId:
            Mode = 0;
            break;
        case PerfectHashHashMultiplyShiftRXFunctionId:
            Mode = 1;
            break;
        case PerfectHashHashMulshrolate2RXFunctionId:
            Mode = 2;
            break;
        case PerfectHashHashMulshrolate4RXFunctionId:
            Mode = 3;
            break;
        case PerfectHashHashXorShiftMultiplyRXFunctionId:
            Mode = 4;
            break;
        case PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId:
            Mode = 5;
            break;
        case PerfectHashNullHashFunctionId:
        case PerfectHashInvalidHashFunctionId:
        default:
            Mode = 0xffffffffu;
            break;
    }
    if (Mode == 0xffffffffu || !Info->Flags.UsingBipartite ||
        Table->Keys->KeySizeInBytes != 4 ||
        Table->MaskFunctionId != PerfectHashAndMaskFunctionId) {
        OUTPUT_RAW("#error Reload requires bipartite 32-bit hash inputs\n");
    } else {
        if (Info->Flags.UsingFastRange) {
            Mode |= 8;
        }
        if (Info->Flags.UsingAssigned16) {
            Mode |= 16;
        }

        //
        // The singleton zero key can downsize with an empty bitmap.
        // Match the static lookup's low-word path in that case.
        //

        if (!KeysWereDownsized(Table->Keys) || !Table->Keys->DownsizeBitmap) {
            Mode |= 32;
        }
        OUTPUT_RAW("#include <iostream>\n"
                   "int main() {\n"
                   "    using namespace perfecthash::generated::");
        OUTPUT_STRING(Name);
        OUTPUT_RAW(";\n"
                   "    std::cout << std::hex << ");
        OUTPUT_INT(Mode);
        OUTPUT_RAW(" << ' ' << number_of_keys << ' ' << index_mask\n"
                   "              << ' ' << seed1 << ' ' << seed2\n"
                   "              << ' ' << seed3 << ' ' << seed4\n"
                   "              << ' ' << seed5 << ' ' << ");
        if (Info->Flags.UsingFastRange) {
            OUTPUT_RAW("bank1_elements << ' ' << bank2_elements");
        } else {
            OUTPUT_RAW("hash_mask + 1 << ' ' << hash_mask + 1");
        }
        OUTPUT_RAW("\n              << ' ' << downsize_bitmap << ' '\n"
                   "              << number_of_keys << '\\n';\n"
                   "    for (auto Word : table_data) {\n"
                   "        std::cout << (Word & index_mask) << '\\n';\n"
                   "    }\n"
                   "    for (auto Key : keys) {\n"
                   "        std::cout << Key << '\\n';\n"
                   "    }\n"
                   "    for (auto Key : keys) {\n"
                   "        std::cout << Key << ' ' << index(Key)"
                   " << \" 1\\n\";\n"
                   "    }\n"
                   "    return !std::cout.flush();\n"
                   "}\n");
    }
    OUTPUT_RAW("#else\n"
               "#include \"VPerfectHashSv.h\"\n"
               "#include <verilated.h>\n"
               "#include <algorithm>\n"
               "#include <cstdint>\n"
               "#include <deque>\n"
               "#include <iostream>\n"
               "#include <span>\n"
               "#include <stdexcept>\n"
               "#include <string>\n"
               "#include <vector>\n\n"
               "#ifndef PH_SV_CHECK_KEY\n"
               "#define PH_SV_CHECK_KEY 1\n"
               "#endif\n\n"
               "namespace Table = perfecthash::generated::");
    OUTPUT_STRING(Name);
    OUTPUT_RAW(";\n"
               "using Key = Table::original_key_type;\n"
               "constexpr bool CheckKey = PH_SV_CHECK_KEY != 0;\n"
               "constexpr unsigned Latency = ");
    OUTPUT_INT(Latency);
    OUTPUT_RAW(" + CheckKey;\n\n"
               "int main(int Argc, char **Argv) try {\n"
               "    VerilatedContext Context;\n"
               "    Context.threads(1);\n"
               "    Context.commandArgs(Argc, Argv);\n"
               "    VPerfectHashSv Model{&Context};\n"
               "    auto Clock = [&](bool Reset, bool Valid, Key Input) {\n"
               "        Model.rst = Reset;\n"
               "        Model.valid_in = Valid;\n"
               "        Model.key_in = Input;\n"
               "        Model.clk = 0;\n"
               "        Model.eval();\n"
               "        Model.clk = 1;\n"
               "        Model.eval();\n"
               "    };\n\n"
               "    Clock(true, true, 0);\n"
               "    if (Model.valid_out || Model.hit_out) {\n"
               "        throw std::runtime_error(\"startup reset\");\n"
               "    }\n"
               "    if constexpr (!Table::kSupported) {\n"
               "        for (unsigned I = 0; I < 4; ++I) {\n"
               "            const bool Valid = (I % 2 == 0);\n"
               "            Clock(false, Valid, I);\n"
               "            if (Model.valid_out != Valid ||\n"
               "                Model.hit_out || Model.index_out) {\n"
               "                throw std::runtime_error(\"stub output\");\n"
               "            }\n"
               "        }\n"
               "        Model.final();\n"
               "        std::cout << \"unsupported\\n\";\n"
               "        return 0;\n"
               "    }\n\n");

    OUTPUT_RAW("    struct Expected {\n"
               "        std::uint64_t Due;\n"
               "        Key Input;\n"
               "        std::uint32_t Index;\n"
               "        bool Hit;\n"
               "    };\n"
               "    std::deque<Expected> Pending;\n"
               "    std::uint64_t Cycle = 0;\n"
               "    std::size_t Run = 0, LongestRun = 0, Misses = 0;\n"
               "    enum Step { Reset, Bubble, Member, Miss };\n"
               "    auto Tick = [&](Step Op, Key Input = 0) {\n"
               "        Clock(Op == Reset, Op != Bubble, Input);\n"
               "        if (Op == Reset) {\n"
               "            Pending.clear();\n"
               "        } else if (Op != Bubble) {\n"
               "            Pending.push_back({Cycle + Latency, Input,\n"
               "                Table::index(Input), !CheckKey || "
               "Op == Member});\n"
               "            Misses += Op == Miss;\n"
               "        }\n"
               "        const bool Due = !Pending.empty() &&\n"
               "                         Pending.front().Due == Cycle;\n"
               "        if (Model.valid_out != Due || "
               "(!Due && Model.hit_out)) {\n"
               "            throw std::runtime_error(\"valid/hit at cycle \""
               " +\n"
               "                                     std::to_string(Cycle));\n"
               "        }\n"
               "        if (Due) {\n"
               "            const auto &Want = Pending.front();\n"
               "            if (Model.index_out != Want.Index ||\n"
               "                Model.hit_out != Want.Hit) {\n"
               "                std::cerr << \"cycle \" << Cycle << \" key \"\n"
               "                          << Want.Input << \" expected \"\n"
               "                          << Want.Index << '/' << Want.Hit\n"
               "                          << \" got \" << Model.index_out\n"
               "                          << '/' << +Model.hit_out << '\\n';\n"
               "                throw std::runtime_error(\"index/hit\");\n"
               "            }\n"
               "            Pending.pop_front();\n"
               "            LongestRun = std::max(LongestRun, ++Run);\n"
               "        } else {\n"
               "            Run = 0;\n"
               "        }\n"
               "        ++Cycle;\n"
               "    };\n"
               "    auto Drain = [&] {\n"
               "        for (unsigned I = 0; I <= Latency; ++I) {\n"
               "            Tick(Bubble);\n"
               "        }\n"
               "    };\n\n");

    OUTPUT_RAW("    const auto &Keys = Table::keys;\n"
               "    Tick(Member, Keys.front());\n"
               "    Drain();\n"
               "    for (unsigned I = 0; I < 4; ++I) {\n"
               "        Tick(Member, Keys[I % Keys.size()]);\n"
               "    }\n"
               "    Tick(Reset);\n"
               "    Drain();\n\n"
               "    LongestRun = 0;\n"
               "    for (Key Input : Keys) {\n"
               "        Tick(Member, Input);\n"
               "    }\n"
               "    Drain();\n"
               "    if (LongestRun != Table::number_of_keys) {\n"
               "        throw std::runtime_error(\"member throughput\");\n"
               "    }\n\n"
               "    // Preserve the original key order for the oracle.\n"
               "    std::span<const Key> Sorted = Keys;\n"
               "    std::vector<Key> Copy;\n"
               "    if (!std::is_sorted(Keys.begin(), Keys.end())) {\n"
               "        Copy.assign(Keys.begin(), Keys.end());\n"
               "        std::sort(Copy.begin(), Copy.end());\n"
               "        Sorted = Copy;\n"
               "    }\n"
               "    auto TryMiss = [&](Key Input) {\n"
               "        Input &= Table::original_key_mask;\n"
               "        if (!std::binary_search(Sorted.begin(), "
               "Sorted.end(), Input)) {\n"
               "            Tick(Miss, Input);\n"
               "        }\n"
               "    };\n"
               "    TryMiss(0);\n"
               "    TryMiss(Table::original_key_mask);\n"
               "    constexpr auto Free = Table::downsize_bitmap ?\n"
               "        Table::original_key_mask & ~Table::downsize_bitmap"
               " : 0ULL;\n"
               "    constexpr Key AliasBit = Free & (0ULL - Free);\n"
               "    constexpr Key Mix = static_cast<Key>("
               "0x9e3779b97f4a7c15ULL);\n"
               "    for (std::size_t I = 0; I < Keys.size() && I < 4096; "
               "++I) {\n"
               "        if constexpr (AliasBit != 0) {\n"
               "            TryMiss(Keys[I] ^ AliasBit);\n"
               "        }\n"
               "        TryMiss(Keys[I] ^ Mix);\n"
               "    }\n\n");

    OUTPUT_RAW("    // Find a guaranteed non-member for the bubble test.\n"
               "    Key Gap = 0;\n"
               "    for (Key Input : Sorted) {\n"
               "        if (Input != Gap) {\n"
               "            break;\n"
               "        }\n"
               "        ++Gap;\n"
               "    }\n"
               "    for (unsigned I = 0; I < 128; ++I) {\n"
               "        Tick(Bubble);\n"
               "        Tick(Member, Keys[I % Keys.size()]);\n"
               "        if (Gap <= Table::original_key_mask) {\n"
               "            Tick(Miss, Gap);\n"
               "        }\n"
               "    }\n"
               "    Drain();\n"
               "    Model.final();\n"
               "    std::cout << Table::number_of_keys << \" members, \"\n"
               "              << Misses << \" non-members, II=1, latency=\"\n"
               "              << Latency << \", CHECK_KEY=\" << CheckKey\n"
               "              << \" ok\\n\";\n"
               "    return 0;\n"
               "} catch (const std::exception &Error) {\n"
               "    std::cerr << Error.what() << '\\n';\n"
               "    return 1;\n"
               "}\n"
               "#endif\n");

    File->NumberOfBytesWritten.QuadPart = RtlPointerToOffset(Base, Output);
    return S_OK;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
