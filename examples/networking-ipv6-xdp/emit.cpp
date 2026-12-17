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
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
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

// A default ACL can restrict even mkdirat's owner permissions. Bind the
// repair to the directory we inspected and retain its inherited group.
bool PrivateDirectory(int Fd, const struct stat &Info)
{
    // Staging needs write and search. Adding unnecessary read access
    // can silently clear setgid when the parent group is not ours.
    const auto Access = Info.st_mode & 0777;
    if (Access == 0300 || Access == 0700) {
        return true;
    }
    struct stat Current{};
    const auto Mode = S_IRWXU | (Info.st_mode & S_ISGID);
    // Linux requires a descriptor link for chmod on an O_PATH handle.
    char Link[64];
    std::snprintf(Link, sizeof(Link), "/proc/self/fd/%d", Fd);
    const int Result = (Info.st_mode & S_IRUSR) ? fchmod(Fd, Mode)
                                               : chmod(Link, Mode);
    return !Result && !fstat(Fd, &Current) &&
        (Current.st_mode & 07777) == Mode;
}

// Keep incomplete output private, even if the process dies during a write.
// The staging file and its final link must be on the same filesystem.
class StagedFile {
    std::string Directory = ".";
    const char *Leaf;
    struct stat Parent{};
    int ParentFd = -1;
    int Stage = -1;
    char Scratch[32]{};
    char Trash[32]{};
    struct stat Original{};
    bool Created = false;
    bool OwnFile = false;

    // Delegation ensures cleanup on exceptions during staging.
    StagedFile() = default;

    bool Matches(const char *Name) const
    {
        struct stat Current{};
        return !fstatat(ParentFd, Name, &Current, AT_SYMLINK_NOFOLLOW) &&
            Original.st_dev == Current.st_dev && Original.st_ino == Current.st_ino;
    }

    // A concurrent move of the scratch directory can win the rename.
    // Never delete a replacement, even if it is an empty directory.
    void Discard() const
    {
        if (!Matches(Scratch) ||
            renameat2(ParentFd, Scratch, ParentFd, Trash, RENAME_NOREPLACE)) {
            return;
        }
        if (!Matches(Trash)) {
            renameat2(ParentFd, Trash, ParentFd, Scratch, RENAME_NOREPLACE);
            return;
        }
        if (OwnFile) {
            unlinkat(Stage, Leaf, 0);
        }
        if (Matches(Trash)) {
            unlinkat(ParentFd, Trash, AT_REMOVEDIR);
        }
    }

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
        std::random_device Draw;
        std::snprintf(Scratch, sizeof(Scratch), ".xp%08x%08x", Draw(), Draw());
        std::snprintf(Trash, sizeof(Trash), ".xd%08x%08x", Draw(), Draw());
        // This single-threaded tool needs owner access to the scratch
        // directory even with a restrictive mask. A later chmod can
        // silently clear an inherited setgid bit on Linux.
        const auto Mask = umask(0077);
        const auto Result = mkdirat(ParentFd, Scratch, 0700);
        umask(Mask);
        if (Result || fstatat(ParentFd, Scratch, &Original, AT_SYMLINK_NOFOLLOW) ||
            !S_ISDIR(Original.st_mode)) {
            throw std::runtime_error("cannot stage output");
        }
        Created = true;
        const auto Access = (Original.st_mode & S_IRUSR) ? O_RDONLY : O_PATH;
        Stage = openat(ParentFd, Scratch, O_DIRECTORY | O_NOFOLLOW |
                       Access | O_CLOEXEC);
        struct stat Current{};
        if (Stage < 0 || fstat(Stage, &Current) ||
            Current.st_dev != Original.st_dev || Current.st_ino != Original.st_ino ||
            !PrivateDirectory(Stage, Original)) {
            throw std::runtime_error("cannot open staging directory");
        }
        const auto Fd = openat(Stage, Leaf, O_CREAT | O_EXCL | O_WRONLY |
                               O_CLOEXEC, 0666);
        OwnFile = Fd >= 0;
        auto File = OwnFile ? fdopen(Fd, "wb") : nullptr;
        if (!File) {
            if (OwnFile) {
                close(Fd);
            }
            throw std::runtime_error("cannot open staged output");
        }
        struct stat Staged{};
        const bool WrongGroup = (Parent.st_mode & S_ISGID) &&
            (fstat(fileno(File), &Staged) || Staged.st_gid != Parent.st_gid);
        const auto Written = WrongGroup ? 0 : std::fwrite(Data, 1, Bytes, File);
        if (std::fclose(File) || WrongGroup || Written != Bytes) {
            throw std::runtime_error("failed to write output");
        }
    }

    StagedFile(const StagedFile &) = delete;
    StagedFile &operator=(const StagedFile &) = delete;
    ~StagedFile()
    {
        if (Created) {
            Discard();
        }
        if (Stage >= 0) {
            close(Stage);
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
        // Probe in the private staging directory so filesystem name
        // comparisons, including inherited case folding, apply.
        struct stat Info{};
        if (!fstatat(Stage, Other.Leaf, &Info, AT_SYMLINK_NOFOLLOW)) {
            return true;
        }
        if (errno != ENOENT) {
            throw std::runtime_error("cannot compare output names");
        }
        return false;
    }

    void Publish() const
    {
        CheckParent();
        if (linkat(Stage, Leaf, ParentFd, Leaf, 0)) {
            throw std::runtime_error("expected a new output file");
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

    // Zero-filled maps fail open until the ready word is set. Padding rounds
    // the pilot byte array up to the next word before the verification keys.
    const size_t Words = (Bytes + 3) / 4;
    std::vector<uint32_t> Image(1 + Words + Keys.size());
    Image[0] = 1;
    std::memcpy(Image.data() + 1, Data, Bytes);
    std::vector<bool> Seen(Keys.size());
    for (auto Key : Keys) {
        uint32_t Slot{};
        Check(PhOnlineJitIndex32(Table, Key, &Slot));
        if (Slot >= Keys.size() || Seen[Slot]) {
            throw std::logic_error("non-unique member slot");
        }
        Seen[Slot] = true;
        Image[1 + Words + Slot] = Key;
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
    const StagedFile Definitions(Header, Text.data(), Text.size());
    const StagedFile Map(Output, Image.data(), Image.size() * 4);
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
