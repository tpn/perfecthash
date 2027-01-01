/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    emit.cpp

Abstract:

    Emit a runtime table image for the XDP classifier. The same program
    accepts new rule sets without recompilation.

--*/

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <linux/bpf.h>
#include "table.h"

#include <algorithm>
#include <charconv>
#include <csignal>
#include <cstdint>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

void Check(int32_t Code)
{
    if (Code < 0) {
        throw std::runtime_error("PerfectHash error " + std::to_string(Code));
    }
}

uint32_t Decode(const uint8_t *Bytes)
{
    return (uint32_t(Bytes[0]) << 24) | (uint32_t(Bytes[1]) << 16) |
           (uint32_t(Bytes[2]) << 8) | Bytes[3];
}

struct WideRule {
    uint32_t Words[4];
    uint32_t Action;

    uint64_t Fold() const
    {
        return XdpFold(Words[0], Words[1], Words[2], Words[3]);
    }
};

// Keep the full wide keys in input order. Sorting their projections
// independently detects aliases before the solver sees a duplicate.
template<typename Key>
std::vector<Key> ReadKeys(const char *Path, uint32_t Kind,
                          std::vector<WideRule> &Rules)
{
    constexpr bool Wide = sizeof(Key) == 8;
    const size_t Size = Wide ? (Kind == XDP_FLOW ? 14 : 17) : 4;
    std::ifstream File(Path, std::ios::binary);
    std::vector<Key> Keys;
    uint8_t Bytes[17];
    while (File.read(reinterpret_cast<char *>(Bytes), Size)) {
        if (Keys.size() == XDP_MAX_SLOTS) {
            throw std::length_error("at most five million rules");
        }
        if constexpr (Wide) {
            if (Kind == XDP_FLOW && Bytes[12] != 6 && Bytes[12] != 17) {
                throw std::invalid_argument("expected a TCP or UDP rule");
            }
            const auto Action = Bytes[Size - 1];
            if (Action != XDP_DROP && Action != XDP_PASS && Action != XDP_TX) {
                throw std::invalid_argument("invalid XDP action");
            }
            WideRule Rule{{Decode(Bytes), Decode(Bytes + 4), Decode(Bytes + 8),
                           Kind == XDP_FLOW ? Bytes[12] : Decode(Bytes + 12)},
                          Action};
            Rules.push_back(Rule);
            Keys.push_back(Rule.Fold());
        } else {
            Keys.push_back(Decode(Bytes));
        }
    }
    if (File.bad() || !File.eof() || File.gcount() || Keys.size() < 2) {
        throw std::runtime_error(Wide ? "invalid wide fixture" :
                                        "invalid IPv4 fixture");
    }
    std::sort(Keys.begin(), Keys.end());
    if (std::adjacent_find(Keys.begin(), Keys.end()) != Keys.end()) {
        throw std::invalid_argument(Wide ? "duplicate or folded collision" :
                                           "duplicate address");
    }
    return Keys;
}

// Keep incomplete output unnamed on the destination filesystem. Closing
// the descriptor reclaims a failed write even if no space remains for a
// rename or a cleanup process moves the output directory.
class StagedFile {
    std::string Directory = ".";
    const char *Leaf = nullptr;
    struct stat Parent{};
    int ParentFd = -1;
    int File = -1;

    // Delegation ensures cleanup on exceptions during staging.
    StagedFile() = default;

public:
    StagedFile(const char *Name, const void *Data, size_t Bytes) : StagedFile()
    {
        Leaf = Name;
        if (const auto Slash = std::strrchr(Name, '/')) {
            Leaf = Slash + 1;
            Directory.assign(Name, Leaf);
        }
        if (!*Leaf || !std::strcmp(Leaf, ".") || !std::strcmp(Leaf, "..")) {
            throw std::invalid_argument("expected an output file name");
        }
        ParentFd = open(Directory.c_str(), O_DIRECTORY | O_PATH | O_CLOEXEC);
        if (ParentFd < 0 || fstat(ParentFd, &Parent)) {
            throw std::runtime_error("cannot inspect output directory");
        }
        struct stat Existing{};
        if (!fstatat(ParentFd, Leaf, &Existing, AT_SYMLINK_NOFOLLOW) ||
            errno != ENOENT) {
            throw std::runtime_error("expected a new output file");
        }
        File = openat(ParentFd, ".", O_TMPFILE | O_WRONLY | O_CLOEXEC, 0666);
        if (File < 0) {
            throw std::runtime_error("cannot create O_TMPFILE in output directory");
        }
        struct stat Staged{};
        if ((Parent.st_mode & S_ISGID) &&
            (fstat(File, &Staged) || Staged.st_gid != Parent.st_gid)) {
            throw std::runtime_error("staged output group changed");
        }
        // The largest supported map is smaller than a single Linux
        // write limit. Reject a short write, including a file size limit.
        if (write(File, Data, Bytes) != static_cast<ssize_t>(Bytes) ||
            fsync(File)) {
            throw std::runtime_error("failed to write output");
        }
    }

    StagedFile(const StagedFile &) = delete;
    StagedFile &operator=(const StagedFile &) = delete;
    ~StagedFile()
    {
        if (File >= 0) {
            close(File);
        }
        if (ParentFd >= 0) {
            close(ParentFd);
        }
    }

    void CheckParent() const
    {
        struct stat Current{};
        if (stat(Directory.c_str(), &Current) ||
            Current.st_dev != Parent.st_dev || Current.st_ino != Parent.st_ino) {
            throw std::runtime_error("output directory changed");
        }
    }

    bool SameDestination(const StagedFile &Other) const
    {
        if (Parent.st_dev != Other.Parent.st_dev ||
            Parent.st_ino != Other.Parent.st_ino) {
            return false;
        }
        // Avoid Unicode normalization and folding aliases without
        // creating a named probe on the destination filesystem.
        for (const auto Name : { Leaf, Other.Leaf }) {
            for (auto Byte = Name; *Byte; ++Byte) {
                if (static_cast<unsigned char>(*Byte) > 127) {
                    throw std::invalid_argument("use ASCII output names in one directory");
                }
            }
        }
        return !strcasecmp(Leaf, Other.Leaf);
    }

    void Publish()
    {
        CheckParent();
        if (linkat(File, "", ParentFd, Leaf, AT_EMPTY_PATH)) {
            if (errno != ENOENT && errno != EINVAL &&
                errno != EPERM && errno != EACCES) {
                throw std::runtime_error("cannot link unnamed output to a new file");
            }
            // Some kernels require a descriptor link for an unprivileged
            // caller. Follow only the link to this open, unnamed file.
            char Link[64];
            std::snprintf(Link, sizeof(Link), "/proc/self/fd/%d", File);
            if (linkat(AT_FDCWD, Link, ParentFd, Leaf, AT_SYMLINK_FOLLOW)) {
                throw std::runtime_error("cannot link unnamed output to a new file");
            }
        }
        const auto Result = close(File);
        File = -1;
        if (Result) {
            throw std::runtime_error("failed to close output");
        }
        CheckParent();
    }
};

template<typename Key>
void Emit(bool Pilot, uint32_t Kind, const char *Input, const char *Report,
          const char *Output, uint64_t Seed)
{
    constexpr bool Wide = sizeof(Key) == 8;
    constexpr size_t KeyWords = Wide ? 4 : 1;
    std::vector<WideRule> Rules;
    const auto Keys = ReadKeys<Key>(Input, Kind, Rules);
    PH_ONLINE_JIT_CONTEXT *Context{};
    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
        throw std::runtime_error("OnlineJit ABI mismatch");
    }
    Check(PhOnlineJitOpen(&Context));
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Owner(Context, PhOnlineJitClose);
    Check(PhOnlineJitSetMaxConcurrency(Context, 1));
    Check(PhOnlineJitSetDeterministicRngSeed(Context, Seed, 1));

    PH_ONLINE_JIT_TABLE *Table{};
    PH_ONLINE_JIT_CREATE_FLAGS Mode{};
    Mode.CompactPilot = Pilot;
    Mode.Bipartite = !Pilot;
    auto Flags = Mode;
    Flags.KeysAreSorted = 1;
    Flags.NoAssigned16 = !Pilot;
    constexpr auto Hash = PhOnlineJitHashXorShiftMultiplyRX;
    if constexpr (Wide) {
        Check(PhOnlineJitCreateTable64Ex(Context, Hash, Keys.data(), Keys.size(),
                                         &Flags, &Table));
    } else {
        Check(PhOnlineJitCreateTable32Ex(Context, Hash, Keys.data(), Keys.size(),
                                         &Flags, &Table));
    }
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Release(Table, PhOnlineJitReleaseTable);

    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
    D.SizeOfStruct = sizeof(D);
    Check(PhOnlineJitGetCudaTableDescriptor(Table, &D));
    void *Data{};
    size_t Bytes{};
    Check(PhOnlineJitGetCudaTableData(Table, &Data, &Bytes, nullptr, nullptr));
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
        Free(Data, PhOnlineJitFreeCudaTableData);
    const auto &Info = D.Info;
    if (D.HashAbiVersion != PH_ONLINE_JIT_HASH_ABI_VERSION ||
        std::memcmp(&D.Flags, &Mode, sizeof(Mode)) != 0 ||
        Info.KeySizeInBytes != sizeof(Key) ||
        Info.NumberOfKeys != Keys.size() || Bytes != D.TableDataSizeInBytes ||
        !Data || !Bytes || Bytes > sizeof(RULE_SET::Words) ||
        Info.AssignedElementSizeInBytes != (Pilot ? 1u : 4u)) {
        throw std::runtime_error("unsupported table representation");
    }
    // XdpValid checks dimensions in padded words. Also verify the
    // exact unpadded byte count before copying the exported index.
    if (Pilot ? uint64_t(D.NumParts) * Info.HashMask +
                    4ull * D.RemapCount != Bytes
              : Bytes % 4 != 0) {
        throw std::runtime_error("unexpected index length");
    }

    XDP_HEADER Header{};
    Header.Count = static_cast<uint32_t>(Keys.size());
    Header.IndexWords = static_cast<uint32_t>((Bytes + 3) / 4);
    Header.Magic = XDP_MAGIC;
    Header.Algorithm = Pilot ? XDP_PILOT : XDP_CHM;
    Header.HashId = Info.HashFunctionId;
    Header.Kind = Kind;
    Header.Bank2 = D.SecondOffset;
    Header.Parts = D.NumParts;
    Header.Buckets = Pilot ? Info.HashMask : 0;
    Header.Slots = D.SlotsPerPart;
    Header.Remaps = D.RemapCount;
    Header.Seed1 = Info.Seed1;
    Header.Seed2 = Info.Seed2;
    Header.Seed3 = Info.Seed3;
    Header.Seed4 = Info.Seed4;
    Header.Mask1 = Info.HashMask;
    Header.Mask2 = Info.IndexMask;
    Header.MaxVertices = XDP_MAX_VERTICES;
    Header.MaxSlots = XDP_MAX_SLOTS;
    Header.MaxRemaps = XDP_MAX_REMAPS;
    Header.DownsizeBitmap = Info.DownsizeBitmap;
    if (!XdpValid(&Header)) {
        throw std::runtime_error("unsupported XDP table geometry");
    }

    // Round the index up to a whole word. The kernel loader pads the
    // compact image to the fixed map capacity before publishing it.
    constexpr size_t HeaderWords = sizeof(Header) / sizeof(uint32_t);
    const size_t KeyBase = HeaderWords + Header.IndexWords;
    const size_t ActionBase = KeyBase + KeyWords * Keys.size();
    std::vector<uint32_t> Image(ActionBase + Keys.size());
    std::memcpy(Image.data(), &Header, sizeof(Header));
    std::memcpy(Image.data() + HeaderWords, Data, Bytes);
    std::vector<bool> Seen(Keys.size());
    for (size_t Index = 0; Index < Keys.size(); ++Index) {
        uint32_t Slot{};
        if constexpr (Wide) {
            Check(PhOnlineJitIndex64(Table, Rules[Index].Fold(), &Slot));
        } else {
            Check(PhOnlineJitIndex32(Table, Keys[Index], &Slot));
        }
        if (Slot >= Keys.size() || Seen[Slot]) {
            throw std::logic_error("non-unique member slot");
        }
        Seen[Slot] = true;
        if constexpr (Wide) {
            std::copy_n(Rules[Index].Words, KeyWords,
                        Image.data() + KeyBase + KeyWords * Slot);
            Image[ActionBase + Slot] = Rules[Index].Action;
        } else {
            Image[KeyBase + Slot] = Keys[Index];
            Image[ActionBase + Slot] = XDP_DROP;
        }
    }

    std::ostringstream Summary;
    Summary.exceptions(std::ios::badbit | std::ios::failbit);
    Summary << "rules=" << Header.Count << '\n'
            << "parts=" << Header.Parts << '\n'
            << "index_words=" << Header.IndexWords << '\n'
            << "seed1=" << Header.Seed1 << '\n'
            << "seed2=" << Header.Seed2 << '\n';
    const auto Text = Summary.str();
    StagedFile Description(Report, Text.data(), Text.size());
    StagedFile Map(Output, Image.data(), Image.size() * 4);
    if (Description.SameDestination(Map)) {
        throw std::invalid_argument("expected distinct output files");
    }
    // A final name may be replaced immediately after link(). Never
    // unlink a published path, even when the second link fails.
    Map.CheckParent();
    Description.Publish();
    Map.Publish();
    Description.CheckParent();
    std::cout << "rules=" << Keys.size() << " index_bytes=" << Bytes
              << " image_bytes=" << Image.size() * 4 << '\n';
}

} // namespace

int main(int argc, char **argv)
try {
    const std::string Mode = argc > 1 ? argv[1] : "";
    if ((argc != 5 && argc != 6) ||
        (Mode != "pilot" && Mode != "chm" && Mode != "dest" &&
         Mode != "ipv6" && Mode != "flow")) {
        throw std::invalid_argument(
            "usage: emit-ipv4 chm|pilot|dest|ipv6|flow keys report map [seed]");
    }
    uint64_t Seed = 43;
    if (argc == 6) {
        const auto End = argv[5] + std::strlen(argv[5]);
        const auto Result = std::from_chars(argv[5], End, Seed);
        if (Result.ec != std::errc{} || Result.ptr != End) {
            throw std::invalid_argument("expected an unsigned decimal seed");
        }
    }
    // Let stdio report EFBIG so staging can remove partial outputs.
    if (std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR) {
        throw std::runtime_error("cannot handle file size limits");
    }
    if (Mode == "ipv6" || Mode == "flow") {
        Emit<uint64_t>(true, Mode == "ipv6" ? XDP_IPV6 : XDP_FLOW,
                       argv[2], argv[3], argv[4], Seed);
    } else {
        Emit<uint32_t>(Mode != "chm", Mode == "dest" ? XDP_DEST : XDP_SOURCE,
                       argv[2], argv[3], argv[4], Seed);
    }
    if (!std::cout.flush()) {
        throw std::runtime_error("failed to write XDP report");
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}
