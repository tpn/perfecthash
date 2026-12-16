/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    replay.cpp

Abstract:

    Run only the locally built fixture classifiers in the uBPF interpreter.
    No interface, kernel program or kernel map is created.

--*/

#include <ubpf.h>
#include <linux/bpf.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using Bytes = std::vector<uint8_t>;

Bytes Read(const char *Path)
{
    std::ifstream In(Path, std::ios::binary | std::ios::ate);
    const auto Size = In.tellg();
    if (Size <= 0 || Size > 256 * 1024 * 1024) {
        throw std::runtime_error("invalid fixture size");
    }
    Bytes Result(static_cast<size_t>(Size));
    if (!In.seekg(0).read(reinterpret_cast<char *>(Result.data()), Size)) {
        throw std::runtime_error("short read");
    }
    return Result;
}

constexpr size_t FrameSize = 34;
constexpr size_t WithPayload = FrameSize + 8;
constexpr size_t FullFrame = WithPayload + 256;
constexpr uint64_t Handle = 1;
Bytes Image;
uint8_t *Frame;
size_t Length;
bool Missing;
alignas(16) std::array<uint8_t, UBPF_EBPF_STACK_SIZE> Stack;

bool Contains(const uint8_t *Base, size_t Size, uint64_t Address, uint64_t Count)
{
    return Count <= Size && Address - uintptr_t(Base) <= Size - Count;
}

bool Bounds(void *, uint64_t Address, uint64_t Count)
{
    return Contains(Image.data(), Image.size(), Address, Count) ||
           Contains(Frame, Length, Address, Count);
}

uint64_t Relocate(void *, const uint8_t *, uint64_t, const char *Name,
                  uint64_t, uint64_t)
{
    return std::strcmp(Name, "Rules") == 0 ? Handle : 0;
}

uint64_t Lookup(uint64_t Map, uint64_t Key, uint64_t, uint64_t, uint64_t)
{
    uint32_t Index;
    if (Missing || Map != Handle ||
        !Contains(Stack.data(), Stack.size(), Key, sizeof(Index))) {
        return 0;
    }
    std::memcpy(&Index, reinterpret_cast<const void *>(Key), sizeof(Index));
    return Index == 0 ? uintptr_t(Image.data()) : 0;
}

void Replay(ubpf_vm *Vm, const Bytes &Input)
{
    if (Image.size() < 4 || Input.size() % 4 || Input.size() < 8) {
        throw std::runtime_error("invalid input");
    }
    std::vector<uint32_t> Keys;
    for (size_t Pos = 0; Pos < Input.size(); Pos += 4) {
        Keys.push_back((uint32_t(Input[Pos]) << 24) |
                       (uint32_t(Input[Pos + 1]) << 16) |
                       (uint32_t(Input[Pos + 2]) << 8) | Input[Pos + 3]);
    }
    std::sort(Keys.begin(), Keys.end());
    Frame[12] = 8;
    Frame[14] = 0x45;
    Frame[17] = 20;
    size_t Checks = 0;
    size_t Misses = 0;
    auto Run = [&](uint32_t Key, size_t Size, uint64_t Expected) {
        for (unsigned I = 0; I < 4; ++I) {
            Frame[26 + I] = static_cast<uint8_t>(Key >> (24 - I * 8));
        }
        Length = Size;
        xdp_md Context{};
        Context.data = static_cast<uint32_t>(uintptr_t(Frame));
        Context.data_end = Context.data + static_cast<uint32_t>(Size);
        uint64_t Actual{};
        if (ubpf_exec_ex(Vm, &Context, sizeof(Context), &Actual,
                         Stack.data(), Stack.size()) != 0 || Actual != Expected) {
            throw std::runtime_error("unexpected verdict for " +
                                     std::to_string(Key));
        }
        ++Checks;
    };
    for (auto Key : Keys) {
        Run(Key, FrameSize, XDP_DROP);
    }
    std::mt19937 Random(42);
    for (unsigned I = 0; I < 10000; ++I) {
        const uint32_t Key = I == 0 ? 0 : I == 1 ? UINT32_MAX : Random();
        const bool Hit = std::binary_search(Keys.begin(), Keys.end(), Key);
        Run(Key, FrameSize, Hit ? XDP_DROP : XDP_PASS);
        Misses += !Hit;
    }
    // All sampled addresses might be present. The input byte limit
    // guarantees a gap before UINT32_MAX even in a consecutive fixture.
    uint32_t Absent = 0;
    for (auto Key : Keys) {
        if (Key > Absent) {
            break;
        }
        if (Key == Absent) {
            ++Absent;
        }
    }
    Run(Absent, FrameSize, XDP_PASS);
    ++Misses;
    const auto Hit = Keys.front();
    for (size_t Size = 0; Size < FrameSize; ++Size) {
        Run(Hit, Size, XDP_PASS);
    }
    auto Change = [&](size_t Pos, uint8_t Value) {
        const auto Old = Frame[Pos];
        Frame[Pos] = Value;
        Run(Hit, FrameSize, XDP_PASS);
        Frame[Pos] = Old;
    };
    Change(12, 0x81);
    Change(13, 1);
    Change(14, 0x65);
    Change(14, 0x46);
    Change(17, 19);
    Change(17, 21);
    Change(20, 0x80);  // Reserved flag.
    Change(20, 0x20);  // More fragments.
    Change(20, 0x01);  // Nonzero high fragment offset.
    Change(21, 1);
    Frame[20] = 0x40;  // Don't Fragment alone still allows classification.
    Run(Hit, FrameSize, XDP_DROP);
    Frame[20] = 0;
    Frame[17] = 28;
    Run(Hit, WithPayload, XDP_DROP);
    Run(Hit, WithPayload - 1, XDP_PASS);
    Frame[16] = 1;
    Run(Hit, FullFrame, XDP_DROP);
    Run(Hit, WithPayload, XDP_PASS);
    Frame[16] = 0;
    Frame[17] = 20;
    Missing = true;
    Run(Hit, FrameSize, XDP_PASS);
    Missing = false;
    std::fill(Image.begin(), Image.end(), 0);
    Run(0, FrameSize, XDP_PASS);
    std::cout << "checks=" << Checks << " verified_misses=" << Misses << '\n';
}

} // namespace

int main(int argc, char **argv)
try {
    if (argc != 4) {
        throw std::invalid_argument("usage: replay-ipv4 elf map keys");
    }
    std::unique_ptr<ubpf_vm, decltype(&ubpf_destroy)>
        Vm(ubpf_create(), ubpf_destroy);
    if (!Vm || ubpf_register(Vm.get(), 1, "bpf_map_lookup_elem", Lookup) ||
        ubpf_register_data_relocation(Vm.get(), nullptr, Relocate) ||
        ubpf_register_data_bounds_check(Vm.get(), nullptr, Bounds) ||
        ubpf_set_instruction_limit(Vm.get(), 4096, nullptr)) {
        throw std::runtime_error("uBPF setup failed");
    }
    auto Object = Read(argv[1]);
    char *Error = nullptr;
    if (ubpf_load_elf_ex(Vm.get(), Object.data(), Object.size(), "Classify",
                         &Error)) {
        std::string Message = Error ? Error : "uBPF load failed";
        std::free(Error);
        throw std::runtime_error(Message);
    }

    // The XDP context has 32-bit data pointers. Use ordinary mmap hints
    // so an existing mapping is never replaced. If the preferred page
    // is taken and Linux returns a high address, try other low pages.
    auto Unmap = [](uint8_t *Ptr) { munmap(Ptr, FullFrame); };
    std::unique_ptr<uint8_t, decltype(Unmap)> Mapping(nullptr, Unmap);
    const auto Page = sysconf(_SC_PAGESIZE);
    if (Page <= 0) {
        throw std::runtime_error("cannot determine the page size");
    }
    const auto Step = static_cast<uintptr_t>(Page);
    for (uintptr_t Offset = 0; Offset <= UINT32_MAX - FullFrame; Offset += Step) {
        const auto Hint = Offset == 0 ? uintptr_t{0x10000000} : Offset;
        auto Base = mmap(reinterpret_cast<void *>(Hint), FullFrame,
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
                         -1, 0);
        if (Base == MAP_FAILED) {
            continue;
        }
        if (Base && uintptr_t(Base) <= UINT32_MAX - FullFrame) {
            Mapping.reset(static_cast<uint8_t *>(Base));
            break;
        }
        munmap(Base, FullFrame);
    }
    if (!Mapping) {
        throw std::runtime_error("need a low address for the XDP fixture");
    }
    Frame = Mapping.get();
    Image = Read(argv[2]);
    Replay(Vm.get(), Read(argv[3]));
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}
