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
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "table.h"

namespace {

using Bytes = std::vector<uint8_t>;

Bytes Read(const char *Path, std::streamoff Limit = 256 * 1024 * 1024)
{
    std::ifstream In(Path, std::ios::binary | std::ios::ate);
    const auto Size = In.tellg();
    if (Size <= 0 || Size > Limit) {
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
constexpr size_t FrameCapacity = 2048;
constexpr uint64_t ActiveHandle = 1;
constexpr uint64_t InnerHandle = 2;
constexpr uint64_t CounterHandle = 3;
std::array<uint64_t, 4> Counters{};
static_assert(sizeof(Counters) == sizeof(VERDICTS));
Bytes Image;
uint8_t *Frame;
size_t Length;
bool Missing;
alignas(16) std::array<uint8_t, UBPF_EBPF_STACK_SIZE> Stack;

bool Contains(const void *Base, size_t Size, uint64_t Address, uint64_t Count)
{
    return Count <= Size && Address - uintptr_t(Base) <= Size - Count;
}

bool Bounds(void *, uint64_t Address, uint64_t Count)
{
    return Contains(Image.data(), Image.size(), Address, Count) ||
           Contains(Counters.data(), sizeof(Counters), Address, Count) ||
           Contains(Frame, Length, Address, Count);
}

uint64_t Relocate(void *, const uint8_t *, uint64_t, const char *Name,
                  uint64_t, uint64_t)
{
    if (!std::strcmp(Name, "Active")) {
        return ActiveHandle;
    }
    return !std::strcmp(Name, "Counters") ? CounterHandle : 0;
}

uint64_t Lookup(uint64_t Map, uint64_t Key, uint64_t, uint64_t, uint64_t)
{
    uint32_t Index;
    if (!Contains(Stack.data(), Stack.size(), Key, sizeof(Index))) {
        return 0;
    }
    std::memcpy(&Index, reinterpret_cast<const void *>(Key), sizeof(Index));
    if (Index != 0) {
        return 0;
    }
    if (Map == CounterHandle) {
        return uintptr_t(Counters.data());
    }
    if (Map == ActiveHandle) {
        return Missing ? 0 : InnerHandle;
    }
    return Map == InnerHandle ? uintptr_t(Image.data()) : 0;
}

XDP_HEADER ReadHeader()
{
    XDP_HEADER Header;
    if (Image.size() < sizeof(Header)) {
        throw std::invalid_argument("short map header");
    }
    std::memcpy(&Header, Image.data(), sizeof(Header));
    if (!XdpValid(&Header) || Image.size() != XdpImageBytes(&Header)) {
        throw std::invalid_argument("invalid map size");
    }
    return Header;
}

uint64_t Execute(ubpf_vm *Vm, size_t Size)
{
    Length = Size;
    xdp_md Context{};
    Context.data = static_cast<uint32_t>(uintptr_t(Frame));
    Context.data_end = Context.data + static_cast<uint32_t>(Size);
    uint64_t Actual{};
    if (ubpf_exec_ex(Vm, &Context, sizeof(Context), &Actual,
                     Stack.data(), Stack.size()) != 0) {
        throw std::runtime_error("uBPF execution failed");
    }
    return Actual;
}

void ReplayPackets(ubpf_vm *Vm, const Bytes &Input)
{
    // Each record holds a little-endian length and verdict followed by
    // exactly that many packet bytes. Expose only those bytes to uBPF.
    size_t Checks = 0;
    for (size_t Pos = 0; Pos < Input.size(); ++Checks) {
        uint32_t Record[2];
        if (Input.size() - Pos < sizeof(Record)) {
            throw std::invalid_argument("short packet header");
        }
        std::memcpy(Record, Input.data() + Pos, sizeof(Record));
        Pos += sizeof(Record);
        const auto Size = Record[0];
        const auto Expected = Record[1];
        if (Size > FrameCapacity || Size > Input.size() - Pos ||
            (Expected != XDP_PASS && Expected != XDP_DROP && Expected != XDP_TX)) {
            throw std::invalid_argument("invalid packet fixture");
        }
        std::memcpy(Frame, Input.data() + Pos, Size);
        Pos += Size;
        auto After = Counters;
        ++After[Expected];
        if (Execute(Vm, Size) != Expected || Counters != After) {
            throw std::runtime_error("unexpected verdict or counters at packet " +
                                     std::to_string(Checks));
        }
    }
    std::cout << "packet_checks=" << Checks << '\n';
}

void Replay(ubpf_vm *Vm, XDP_HEADER Header, const Bytes &Input, bool AllHits)
{
    if (Header.Kind != XDP_SOURCE || Input.size() % 4 || Input.size() < 8) {
        throw std::runtime_error("invalid input");
    }
    if (Header.Count != Input.size() / 4) {
        throw std::invalid_argument("rule count mismatch");
    }
    std::vector<uint32_t> Keys;
    for (size_t Pos = 0; Pos < Input.size(); Pos += 4) {
        Keys.push_back((uint32_t(Input[Pos]) << 24) |
                       (uint32_t(Input[Pos + 1]) << 16) |
                       (uint32_t(Input[Pos + 2]) << 8) | Input[Pos + 3]);
    }
    std::sort(Keys.begin(), Keys.end());
    if (std::adjacent_find(Keys.begin(), Keys.end()) != Keys.end()) {
        throw std::invalid_argument("duplicate address");
    }
    Frame[12] = 8;
    Frame[14] = 0x45;
    Frame[17] = 20;
    size_t Checks = 0;
    size_t Misses = 0;
    auto Run = [&](uint32_t Key, size_t Size, uint64_t Expected) {
        for (unsigned I = 0; I < 4; ++I) {
            Frame[26 + I] = static_cast<uint8_t>(Key >> (24 - I * 8));
        }
        if (Execute(Vm, Size) != Expected) {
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
        const uint32_t Key = AllHits ? Keys[I % Keys.size()]
                                     : I == 0 ? 0 : I == 1 ? UINT32_MAX : Random();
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
    if (AllHits && (Misses != 1 || Checks != Keys.size() + 10001)) {
        throw std::runtime_error("expected one verified miss after all-hit sampling");
    }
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
    // Check both consumers of the same bytes. Invalid geometry must
    // fail open in the classifier and fail validation in the reader.
    auto Reject = [&] {
        std::memcpy(Image.data(), &Header, sizeof(Header));
        Run(Hit, FrameSize, XDP_PASS);
        try {
            ReadHeader();
        } catch (const std::invalid_argument &) {
            return;
        }
        throw std::runtime_error("accepted malformed XDP header");
    };
    for (auto Field : {&Header.Count, &Header.IndexWords, &Header.Magic,
                       &Header.Algorithm, &Header.Kind, &Header.HashId,
                       &Header.MaxVertices, &Header.MaxSlots,
                       &Header.MaxRemaps, &Header.Reserved}) {
        const auto Saved = *Field;
        *Field = UINT32_MAX;
        Reject();
        *Field = Saved;
    }
    // Keep both the file size and the key count intact. Each fixture
    // exercises its own bank or pilot constraints independently.
    for (auto Field : {&Header.Bank1, &Header.Bank2, &Header.Parts,
                       &Header.Buckets, &Header.Slots, &Header.Remaps,
                       &Header.Mask1, &Header.Mask2}) {
        *Field ^= 1;
        Reject();
        *Field ^= 1;
    }
    Header.DownsizeBitmap = 1;
    Reject();
    std::fill(Image.begin(), Image.end(), 0);
    Run(0, FrameSize, XDP_PASS);
    std::cout << "checks=" << Checks << " verified_misses=" << Misses << '\n';
}

// The XDP context has 32-bit data pointers. A hint never replaces an
// existing page, even if another thread takes the address first.
struct Unmap {
    void operator()(uint8_t *Ptr) const { munmap(Ptr, FrameCapacity); }
};

using Region = std::unique_ptr<uint8_t, Unmap>;
constexpr uintptr_t Stride = 0x10000000;
constexpr uintptr_t Last = UINT32_MAX - FrameCapacity;

Region TryPage(uintptr_t Hint)
{
    auto Base = mmap(reinterpret_cast<void *>(Hint), FrameCapacity,
                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
                     -1, 0);
    if (Base == MAP_FAILED) {
        return {};
    }
    if (!Base || uintptr_t(Base) > Last) {
        munmap(Base, FrameCapacity);
        return {};
    }
    return Region(static_cast<uint8_t *>(Base));
}

template<class ProbeType = decltype(&TryPage)>
Region FindGap(std::istream &Maps, ProbeType Probe = TryPage)
{
    // The first page of a gap can be below the kernel's address floor.
    // Try later pages too, skipping entire occupied ranges.
    // The map is a snapshot. Always check the actual returned address.
    const auto Size = sysconf(_SC_PAGESIZE);
    if (Size <= 0) {
        return {};
    }
    uintptr_t Next = static_cast<uintptr_t>(Size);
    std::string Line;
    while (Next <= Last && std::getline(Maps, Line)) {
        std::istringstream Range(Line);
        uintptr_t Start, End;
        char Dash;
        if (!(Range >> std::hex >> Start >> Dash >> End) || Dash != '-') {
            continue;
        }
        while (Next <= Last && Start >= Next + FrameCapacity) {
            if (auto Page = Probe(Next)) {
                return Page;
            }
            Next += static_cast<uintptr_t>(Size);
        }
        Next = std::max(Next, End);
    }
    // Without a complete map (for example in a chroot without procfs)
    // check individual pages after the ranges already visited.
    for (; Next <= Last; Next += static_cast<uintptr_t>(Size)) {
        if (auto Page = Probe(Next)) {
            return Page;
        }
    }
    return {};
}

Region MapFrame()
{
    for (uintptr_t Hint = Stride; Hint <= Last; Hint += Stride) {
        if (auto Page = TryPage(Hint)) {
            return Page;
        }
    }
    std::ifstream Maps("/proc/self/maps");
    return FindGap(Maps);
}

} // namespace

int main(int argc, char **argv)
try {
    const bool MissingHint = argc == 5 &&
        !std::strcmp(argv[4], "--test-missing-hint");
    const bool Reserve = MissingHint ||
        (argc == 5 && !std::strcmp(argv[4], "--reserve-hints"));
    const bool AllHits = argc == 5 && !std::strcmp(argv[4], "--all-hits");
    const bool Packets = argc == 5 && !std::strcmp(argv[4], "--packets");
    if (argc != 4 && !Reserve && !AllHits && !Packets) {
        throw std::invalid_argument(
            "usage: replay-ipv4 elf map keys "
            "[--reserve-hints|--test-missing-hint|--all-hits] "
            "or replay-ipv4 elf map packets --packets");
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

    std::vector<Region> Reservations;
    if (Reserve) {
        // A readable synthetic map covers the whole 32-bit range. The
        // scanner must stop without probing a page, even without procfs.
        std::istringstream Full("0-100000000 ---p 00000000 00:00 0\n");
        auto RejectProbe = [](uintptr_t) -> Region {
            throw std::runtime_error("probed a page inside a full mapping");
        };
        if (FindGap(Full, RejectProbe) || Full.eof()) {
            throw std::runtime_error("expected the low address range to be full");
        }
        const uintptr_t Size = sysconf(_SC_PAGESIZE);
        std::stringstream Gap;
        Gap << std::hex << 3 * Size << "-100000000 ---p 00000000 00:00 0\n";
        std::vector<uintptr_t> Seen;
        FindGap(Gap, [&](uintptr_t Hint) {
            Seen.push_back(Hint);
            return Region{};
        });
        if (Seen != std::vector<uintptr_t>{Size, 2 * Size}) {
            throw std::runtime_error("skipped a candidate after a rejected hint");
        }
        for (uintptr_t Hint = Stride; Hint <= Last; Hint += Stride) {
            // Force a short reservation for the skip-report test.
            if (MissingHint && Hint == Stride) {
                continue;
            }
            auto Page = TryPage(Hint);
            if (uintptr_t(Page.get()) == Hint) {
                std::memset(Page.get(), 0xA5, FrameCapacity);
                Reservations.push_back(std::move(Page));
            }
        }
        if (Reservations.size() != Last / Stride) {
            std::cout << "Skipping occupied replay. Reserved "
                      << Reservations.size() << " of " << Last / Stride
                      << " preferred addresses.\n";
            if (!std::cout.flush()) {
                throw std::runtime_error("failed to write XDP skip report");
            }
            return 77;
        }
    }
    auto Exercise = [&](Region Mapping) {
        if (!Mapping) {
            throw std::runtime_error("need a low address for the XDP fixture");
        }
        Frame = Mapping.get();
        Image = Read(argv[2]);
        const auto Header = ReadHeader();
        if (Packets) {
            ReplayPackets(Vm.get(), Read(argv[3]));
        } else {
            Replay(Vm.get(), Header, Read(argv[3], XDP_MAX_SLOTS * 4), AllHits);
        }
        Frame = nullptr;
    };
    Exercise(MapFrame());
    if (Reserve) {
        // An unopened stream exercises the fallback without procfs.
        std::ifstream Unavailable;
        Exercise(FindGap(Unavailable));
    }
    for (const auto &Page : Reservations) {
        if (!std::all_of(Page.get(), Page.get() + FrameCapacity,
                         [](uint8_t Byte) { return Byte == 0xA5; })) {
            throw std::runtime_error("replay disturbed a reserved frame page");
        }
    }
    if (Reserve) {
        std::cout << "reserved_hints=" << Reservations.size() << '\n';
    }
    if (!std::cout.flush()) {
        throw std::runtime_error("failed to write XDP report");
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}
