/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    emit.cpp

Abstract:

    Specialize an offline classifier for one static IPv4 rule set.
    Write its compile-time constants and the contents of array entry zero.

--*/

#include <PerfectHash/PerfectHashOnlineJit.h>

#include <algorithm>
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

std::vector<uint32_t> ReadKeys(const char *Path)
{
    std::ifstream File(Path, std::ios::binary);
    std::vector<uint32_t> Keys;
    uint8_t Bytes[4];
    while (File.read(reinterpret_cast<char *>(Bytes), sizeof(Bytes))) {
        if (Keys.size() == 5000000) {
            throw std::length_error("at most five million IPv4 rules");
        }
        Keys.push_back((uint32_t(Bytes[0]) << 24) |
                       (uint32_t(Bytes[1]) << 16) |
                       (uint32_t(Bytes[2]) << 8) | Bytes[3]);
    }
    if (File.bad() || !File.eof() || File.gcount() || Keys.size() < 2) {
        throw std::runtime_error("invalid IPv4 fixture");
    }
    std::sort(Keys.begin(), Keys.end());
    if (std::adjacent_find(Keys.begin(), Keys.end()) != Keys.end()) {
        throw std::invalid_argument("duplicate address");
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

void Emit(bool Pilot, const std::vector<uint32_t> &Keys,
          const char *Header, const char *Output)
{
    PH_ONLINE_JIT_CONTEXT *Context{};
    Check(PhOnlineJitOpen(&Context));
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Owner(Context, PhOnlineJitClose);
    Check(PhOnlineJitSetMaxConcurrency(Context, 1));
    Check(PhOnlineJitSetDeterministicRngSeed(Context, 43, 1));

    PH_ONLINE_JIT_TABLE *Table{};
    const uint32_t Mode = Pilot ? PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT
                                : PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE;
    const uint32_t Flags = Mode | PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED |
        (Pilot ? 0 : PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16);
    Check(PhOnlineJitCreateTable32Ex(Context, PhOnlineJitHashXorShiftMultiplyRX,
                                     Keys.data(), Keys.size(), Flags, &Table));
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
        D.Flags != Mode || Info.KeySizeInBytes != 4 ||
        Info.NumberOfKeys != Keys.size() || Bytes != D.TableDataSizeInBytes ||
        !Bytes || Bytes > (1u << 27) || Info.AssignedElementSizeInBytes !=
            (Pilot ? 1u : 4u)) {
        throw std::runtime_error("unsupported table representation");
    }
    if (Pilot) {
        if (!D.NumParts || !Info.HashMask ||
            uint64_t(D.NumParts) * Info.HashMask + 4ull * D.RemapCount != Bytes ||
            uint64_t(D.NumParts) * D.SlotsPerPart != Keys.size() + D.RemapCount ||
            Keys.size() + D.RemapCount > UINT32_MAX) {
            throw std::runtime_error("unexpected CompactPilot dimensions");
        }
    } else if (Info.HashFunctionId != PhOnlineJitHashXorShiftMultiplyRX ||
               uint64_t(D.SecondOffset) + Info.HashMask >= Bytes / 4) {
        throw std::runtime_error("unexpected Chm01 representation");
    }

    // A zero count denotes an uninitialized map. Pad the pilot byte
    // array to the next word before the verification keys.
    const size_t Words = (Bytes + 3) / 4;
    std::vector<uint32_t> Image(2 + Words + Keys.size());
    Image[0] = static_cast<uint32_t>(Keys.size());
    Image[1] = static_cast<uint32_t>(Words);
    std::memcpy(Image.data() + 2, Data, Bytes);
    std::vector<bool> Seen(Keys.size());
    for (auto Key : Keys) {
        uint32_t Slot{};
        Check(PhOnlineJitIndex32(Table, Key, &Slot));
        if (Slot >= Keys.size() || Seen[Slot]) {
            throw std::logic_error("non-unique member slot");
        }
        Seen[Slot] = true;
        Image[2 + Words + Slot] = Key;
    }

    std::ostringstream Constants;
    Constants.exceptions(std::ios::badbit | std::ios::failbit);
    Constants << "/*++\nCopyright (c) 2026 Trent Nelson\n"
              << "SPDX-License-Identifier: Apache-2.0\n--*/\n";
    auto Define = [&](const char *Name, uint32_t Value) {
        Constants << "#define " << Name << ' ' << Value << "U\n";
    };
    Define("USE_PILOT", Pilot);
    Define("RULE_COUNT", static_cast<uint32_t>(Keys.size()));
    Define("INDEX_WORDS", static_cast<uint32_t>(Words));
    Define("SEED_ONE", Info.Seed1);
    Define("SEED_TWO", Info.Seed2);
    if (Pilot) {
        Define("PARTS", D.NumParts);
        Define("BUCKETS", Info.HashMask);
        Define("SLOTS", D.SlotsPerPart);
        Define("REMAPS", D.RemapCount);
    } else {
        Define("SHIFT", Info.Seed3 & 31);
        Define("FIRST_XOR", (Info.Seed3 >> 8) & 31);
        Define("SECOND_XOR", (Info.Seed3 >> 16) & 31);
        Define("HASH_MASK", Info.HashMask);
        Define("SECOND_OFFSET", D.SecondOffset);
        Define("INDEX_MASK", Info.IndexMask);
    }
    const auto Text = Constants.str();
    StagedFile Definitions(Header, Text.data(), Text.size());
    StagedFile Map(Output, Image.data(), Image.size() * 4);
    if (Definitions.SameDestination(Map)) {
        throw std::invalid_argument("expected distinct output files");
    }
    // A final name may be replaced immediately after link(). Never
    // unlink a published path, even when the second link fails.
    Map.CheckParent();
    Definitions.Publish();
    Map.Publish();
    Definitions.CheckParent();
    std::cout << "rules=" << Keys.size() << " index_bytes=" << Bytes
              << " map_value_bytes=" << Image.size() * 4 << '\n';
}

} // namespace

int main(int argc, char **argv)
try {
    if (argc != 5 || (std::string(argv[1]) != "pilot" &&
                      std::string(argv[1]) != "chm")) {
        throw std::invalid_argument("usage: emit-ipv4 chm|pilot keys header map");
    }
    // Let stdio report EFBIG so staging can remove partial outputs.
    if (std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR) {
        throw std::runtime_error("cannot handle file size limits");
    }
    Emit(std::string(argv[1]) == "pilot", ReadKeys(argv[2]), argv[3], argv[4]);
    if (!std::cout.flush()) {
        throw std::runtime_error("failed to write XDP report");
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}
