// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "unwind_windows.hpp"

#ifdef _WIN32
#include <algorithm>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace unwind {
namespace {
namespace fs = std::filesystem;

constexpr size_t granule = 65536;

void check(bool success, const char* message)
{
    if (!success) {
        throw std::runtime_error(message);
    }
}

uint32_t word(uint64_t address)
{
    uint32_t value;
    std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
    return value;
}

// Only for the fixed test DLL. Match direct calls to the exported callee,
// including the target, rather than treating opcode bytes alone as calls.
void callsites(Image& image, Range range, uint64_t target)
{
    const auto base = image.base;
#if defined(_M_ARM64) || defined(__aarch64__)
    for (auto pc = range.begin; range.end - pc > 4; pc += 4) {
        const auto inst = word(base + pc);
        if ((inst >> 26) == 0x25 &&
            (inst & 0x03ffffff) == (((target - base - pc) >> 2) & 0x03ffffff)) {
            image.returns.push_back(pc + 4);
        }
    }
#else
    for (auto pc = range.begin; range.end - pc > 5; ++pc) {
        if (*reinterpret_cast<const uint8_t*>(base + pc) == 0xe8 &&
            word(base + pc + 1) == uint32_t(target - base - pc - 5)) {
            image.returns.push_back(pc + 5);
        }
    }
#endif
}

struct Table {
    uint64_t address;
    uint32_t count, first;
};

Table read_fixture(Image& image, uint32_t first)
{
    const auto base = image.base;
    const auto target = GetProcAddress(reinterpret_cast<HMODULE>(base),
                                       "UnwindTarget");
    check(target != nullptr, "missing fixture target");
    const auto dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    const auto& pe = nt->OptionalHeader;
    const auto& dir = pe.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    check(dir.Size && dir.Size % sizeof(RUNTIME_FUNCTION) == 0 &&
          uint64_t(dir.VirtualAddress) + dir.Size <= pe.SizeOfImage,
          "invalid fixture exception directory");
    const auto count = static_cast<uint32_t>(dir.Size / sizeof(RUNTIME_FUNCTION));
    const auto entries = reinterpret_cast<PRUNTIME_FUNCTION>(base + dir.VirtualAddress);
    for (uint32_t i = 0; i < count; ++i) {
        const auto& entry = entries[i];
        const uint32_t begin = entry.BeginAddress;
#if defined(_M_ARM64) || defined(__aarch64__)
        const uint32_t data = entry.UnwindData;
        check((data & 3) != 3 && ((data & 3) || uint64_t(data) + 4 <= pe.SizeOfImage),
              "invalid ARM64 unwind data");
        const uint32_t words = (data & 3) ? ((data >> 2) & 0x7ff)
                                          : (word(base + data) & 0x3ffff);
        const uint32_t end = begin + words * 4;
#else
        const uint32_t end = entry.EndAddress;
#endif
        check(begin < end && end <= pe.SizeOfImage &&
              (!i || image.ranges.back().end <= begin), "invalid fixture range");
        image.ranges.push_back({begin, end});
        callsites(image, {begin, end}, reinterpret_cast<uint64_t>(target));
    }
    check(image.returns.size() == 128, "expected 128 direct fixture calls");
    return {base + dir.VirtualAddress, count, first};
}

} // namespace

struct Native::State {
    decltype(&RtlLookupFunctionEntry) lookup = nullptr;
    fs::path directory;
    std::vector<HMODULE> loaded;
    std::unordered_map<uint64_t, Table> tables;
    uint8_t* arena = nullptr;
    std::vector<RUNTIME_FUNCTION> functions;
    std::vector<PRUNTIME_FUNCTION> registered;
    uint64_t gap = 0;

    ~State()
    {
        for (auto table : registered) {
            // Never release memory still referenced by the unwinder.
            if (!RtlDeleteFunctionTable(table)) {
                std::terminate();
            }
        }
        if (arena) {
            VirtualFree(arena, 0, MEM_RELEASE);
        }
        for (auto module : loaded) {
            FreeLibrary(module);
        }
        if (!directory.empty()) {
            std::error_code error;
            fs::remove_all(directory, error);
            if (error) {
                std::cerr << "fixture cleanup failed: " << error.message() << '\n';
            }
        }
    }

    void load(Images& images)
    {
        wchar_t path[32768];
        auto size = GetModuleFileNameW(nullptr, path, 32768);
        check(size && size < 32768, "cannot find executable");
        const auto fixture = fs::path(path).parent_path() / L"unwind_fixture.dll";
        auto temp = fs::temp_directory_path() /
                    ("unwind-" + std::to_string(GetCurrentProcessId()) + "-" +
                     std::to_string(GetTickCount64()));
        check(fs::create_directory(temp), "cannot create fixture directory");
        directory = std::move(temp);
        loaded.reserve(images.size());
        for (size_t i = 0; i < images.size(); ++i) {
            auto file = directory / ("fixture-" + std::to_string(i) + ".dll");
            fs::copy_file(fixture, file);
            auto module = LoadLibraryW(file.c_str());
            check(module != nullptr, "cannot load fixture DLL");
            loaded.push_back(module);
            images[i].base = reinterpret_cast<uint64_t>(module);
        }
        std::sort(images.begin(), images.end(),
                  [](const auto& a, const auto& b) { return a.base < b.base; });
        uint32_t first = 0;
        for (auto& image : images) {
            auto table = read_fixture(image, first);
            check(tables.emplace(image.base, table).second, "duplicate DLL mapping");
            first += table.count;
        }
        // Use free address space between images where available. The loader
        // can pack every image into consecutive allocation granules.
        for (size_t i = 1; i < images.size(); ++i) {
            const auto candidate = images[i - 1].base + granule;
            MEMORY_BASIC_INFORMATION info{};
            if (candidate < images[i].base &&
                VirtualQuery(reinterpret_cast<void*>(candidate), &info, sizeof(info)) &&
                info.State == MEM_FREE) {
                gap = candidate;
                return;
            }
        }
        arena = static_cast<uint8_t*>(VirtualAlloc(nullptr, granule, MEM_RESERVE,
                                                   PAGE_NOACCESS));
        check(arena != nullptr, "cannot reserve gap");
        gap = reinterpret_cast<uint64_t>(arena);
    }

    void slabs(Images& images)
    {
        // Leave every other granule reserved and uncommitted. The synthetic
        // instruction bytes are never executable. Only lookup is measured.
        arena = static_cast<uint8_t*>(VirtualAlloc(nullptr, images.size() * 2 * granule,
                                                   MEM_RESERVE, PAGE_NOACCESS));
        check(arena != nullptr, "cannot reserve slabs");
        gap = reinterpret_cast<uint64_t>(arena + granule);
        size_t total = 0;
        for (const auto& image : images) {
            total += image.ranges.size();
        }
        functions.reserve(total);
        registered.reserve(images.size());
        for (size_t i = 0; i < images.size(); ++i) {
            auto& image = images[i];
            auto bytes = arena + i * 2 * granule;
            check(VirtualAlloc(bytes, granule, MEM_COMMIT, PAGE_READWRITE) == bytes,
                  "cannot commit slab");
            image.base = reinterpret_cast<uint64_t>(bytes);
            std::memset(bytes, 0xcc, granule);
            // x64 version 1, no flags, prolog, unwind codes or frame register.
            constexpr uint32_t xdata = 256;
            const uint32_t header = 1;
            std::memcpy(bytes + xdata, &header, sizeof(header));
            const auto first = functions.size();
            uint32_t previous = 4096;
            for (size_t j = 0; j < image.ranges.size(); ++j) {
                const auto [begin, end] = image.ranges[j];
                check(previous <= begin && begin < end && end <= granule,
                      "invalid slab range");
                if ((j & 1) && begin - previous >= 5) {
                    std::memset(bytes + begin - 5, 0x90, 5);
                }
                previous = end;
                RUNTIME_FUNCTION entry{};
                entry.BeginAddress = begin;
#if defined(_M_ARM64) || defined(__aarch64__)
                check(((begin | end) & 3) == 0 && end - begin <= 0x7ff * 4,
                      "invalid packed ARM64 range");
                entry.UnwindData = 1 | (end - begin); // flag 1, length in words << 2
#else
                entry.EndAddress = end;
                entry.UnwindData = xdata;
#endif
                functions.push_back(entry);
            }
            auto table = functions.data() + first;
            check(RtlAddFunctionTable(table, static_cast<DWORD>(image.ranges.size()),
                                      image.base) != FALSE, "RtlAddFunctionTable failed");
            registered.push_back(table);
        }
    }
};

Native::Native(Images& images, bool slabs) : state(std::make_unique<State>())
{
    const auto entry = GetProcAddress(GetModuleHandleW(L"ntdll.dll"),
                                      "RtlLookupFunctionEntry");
    static_assert(sizeof(entry) == sizeof(state->lookup));
    std::memcpy(&state->lookup, &entry, sizeof(entry));
    check(state->lookup != nullptr, "missing ntdll lookup");
    if (slabs) {
        state->slabs(images);
    } else {
        state->load(images);
    }
}

Native::~Native() = default;
uint64_t Native::unmapped() const { return state->gap; }

NativeCursor::NativeCursor(const Native& tables, bool use_history)
    : state(*tables.state), history(use_history) {}

uint32_t NativeCursor::operator()(uint64_t pc)
{
    DWORD64 base;
    auto entry = state.lookup(pc, &base, history ? &cache : nullptr);
    if (!entry) {
        return UINT32_MAX;
    }
    Table table;
    if (state.functions.empty()) {
        table = state.tables.at(base);
    } else {
        check(base == (pc & ~(granule - 1)), "incorrect native slab base");
        table = {reinterpret_cast<uint64_t>(state.functions.data()),
                 static_cast<uint32_t>(state.functions.size()), 0};
    }
    const auto delta = reinterpret_cast<uint64_t>(entry) - table.address;
    check(delta % sizeof(*entry) == 0 && delta / sizeof(*entry) < table.count,
          "incorrect native function pointer");
    return table.first + static_cast<uint32_t>(delta / sizeof(*entry));
}

} // namespace unwind
#endif
