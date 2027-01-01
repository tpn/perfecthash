/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Test.cpp

Abstract:

    Verify the wire format independently of the SDK parser and exercise
    owned, borrowed, mapped and optionally compiled dictionaries.

--*/

#include <PerfectHash/PhDict.hpp>
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" int TestPhDictC(void);

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#ifdef PH_DICT_TEST_RETRY
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>

// The C compiler may redirect lstat even if the C++ compiler does not.
// Observe which entry point the writer actually called.
static bool MetadataIntercepted;
static bool FailMetadata;
extern "C" int __real_lstat(const char *, struct stat *);
extern "C" int __wrap_lstat(const char *Path, struct stat *Info)
{
    MetadataIntercepted = true;
    if (FailMetadata) {
        FailMetadata = false;
        errno = EIO;
        return -1;
    }
    return __real_lstat(Path, Info);
}

static bool FailWrite;
static bool CloseOnExec;
extern "C" ssize_t __real_write(int, const void *, size_t);
extern "C" ssize_t __wrap_write(int File, const void *Data, size_t Size)
{
    if (FailWrite) {
        const int Flags = fcntl(File, F_GETFD);
        CloseOnExec = Flags >= 0 && (Flags & FD_CLOEXEC);
        errno = EIO;
        return -1;
    }
    return __real_write(File, Data, Size);
}

static bool FailOpen;
extern "C" int32_t __real_PhOnlineJitOpen(PH_ONLINE_JIT_CONTEXT **);
extern "C" int32_t __wrap_PhOnlineJitOpen(PH_ONLINE_JIT_CONTEXT **Context)
{
    if (FailOpen) {
        *Context = nullptr;
        return PH_ONLINE_JIT_CUDA_E_OUT_OF_MEMORY;
    }
    return __real_PhOnlineJitOpen(Context);
}

// Inject a partial failure in the second block during build or lookup.
// Use the real batch routine for other blocks.
static bool TestRetry;
static bool CorruptSlots;
static unsigned BatchCalls;
extern "C" int32_t __real_PhOnlineJitIndex64Batch(
    PH_ONLINE_JIT_TABLE *, const uint64_t *, size_t, uint32_t *);

extern "C" int32_t __wrap_PhOnlineJitIndex64Batch(
    PH_ONLINE_JIT_TABLE *Table, const uint64_t *Keys, size_t Count,
    uint32_t *Slots)
{
    int32_t Status;

    if (TestRetry && ++BatchCalls == 2 && Count) {
        Slots[0] = UINT32_MAX;
        return -1;
    }
    Status = __real_PhOnlineJitIndex64Batch(Table, Keys, Count, Slots);
    if (CorruptSlots && !Status && Count > 1) {
        Slots[0] = Slots[1];
    }
    return Status;
}
#endif

namespace {

using perfect_hash::PhDict;
using Image = std::vector<uint8_t>;

#define CHECK(Condition) do {                                                \
    if (!(Condition)) {                                                      \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #Condition); \
        throw std::runtime_error("PhDict test failed");                      \
    }                                                                        \
} while (false)

void CheckStagingCollision(const std::string &Directory)
{
#ifdef _WIN32
    const unsigned Process = static_cast<unsigned>(_getpid());
#else
    const unsigned Process = static_cast<unsigned>(getpid());
#endif
    // Windows and the POSIX fallback use this per-process sequence.
    // With mkostemp these names are unrelated siblings to preserve.
    const auto Candidate = [&](unsigned Serial) {
        char Name[32];
        std::snprintf(Name, sizeof(Name), ".ph%08x",
                      Process + 0x9e3779b9u * Serial);
        return Directory + "/" + Name;
    };
    const auto Path = Directory + "/index";
    const uint32_t Keys[] = {42, 99};
    CHECK(std::ofstream(Candidate(1)) << "reserved");
    PhDict::Build(Keys, 1).WriteFile(Path.c_str());
    CHECK(PhDict::OpenFile(Path.c_str()).Find(Keys[0]) == 0);

    // A writer restarting at 1 would now exhaust all 64 retries.
    for (unsigned Serial = 2; Serial <= 64; ++Serial) {
        CHECK(std::ofstream(Candidate(Serial)) << "reserved");
    }
    PhDict::Build(Keys, 2).WriteFile(Path.c_str());
    CHECK(PhDict::OpenFile(Path.c_str()).Find(Keys[1]) == 1);
    for (unsigned Serial = 1; Serial <= 64; ++Serial) {
        const auto Sibling = Candidate(Serial);
        std::string Contents;
        CHECK(std::ifstream(Sibling) >> Contents);
        CHECK(Contents == "reserved" && std::filesystem::file_size(Sibling) == 8);
        CHECK(std::filesystem::remove(Sibling));
    }
    CHECK(std::filesystem::remove(Path));
}

template<class T>
T Read(const void *Bytes)
{
    T Value;
    std::memcpy(&Value, Bytes, sizeof(Value));
    return Value;
}

template<class T>
void Put(Image &Data, size_t Offset, T Value)
{
    std::memcpy(Data.data() + Offset, &Value, sizeof(Value));
}

void Sign(Image &Data, size_t Header)
{
    uint64_t Sum = 14695981039346656037ull;
    for (size_t Index = 0; Index < Header - 8; ++Index) {
        Sum = (Sum ^ Data[Index]) * 1099511628211ull;
    }
    Put(Data, Header - 8, Sum);
}

void Reject(const uint8_t *Bytes, size_t Size)
{
    PH_DICT *Dict = nullptr;
    CHECK(PhDictOpenBuffer(Bytes, Size, &Dict) != 0 && !Dict);
}

void CheckHeader(Image Data, size_t Header)
{
    // Bound each allocation so sanitizers also catch reads past a
    // truncated header, even if its declared file length matches.
    for (size_t Size = 0; Size < Header; ++Size) {
        Image Short(Data.begin(), Data.begin() + Size);
        if (Size >= 56) {
            Put(Short, 48, uint64_t(Size));
        }
        Reject(Short.data(), Size);
    }
    for (size_t Size = Header; Size < Data.size(); ++Size) {
        Reject(Data.data(), Size);
    }
    for (size_t Bit = 0; Bit < Header * 8; ++Bit) {
        const auto Flip = uint8_t(1u << (Bit & 7));
        Data[Bit / 8] ^= Flip;
        Reject(Data.data(), Data.size());
        Data[Bit / 8] ^= Flip;
    }

    // Recompute the checksum so each check reaches the parser's invariants.
    auto RejectField = [&](size_t Offset, uint32_t Value) {
        Image Copy = Data;
        Put(Copy, Offset, Value);
        Sign(Copy, Header);
        Reject(Copy.data(), Copy.size());
    };
    RejectField(0, 0);            // Magic
    RejectField(8, 4);            // Version
    RejectField(12, 0x04030201);  // Endian
    RejectField(16, 1);           // Hash ABI
    for (size_t Offset : {20, 24, 28, 32, 36, 48}) {
        RejectField(Offset, 0);
        RejectField(Offset, UINT32_MAX);
    }
    if (Header == 128) {
        RejectField(56, UINT32_MAX);  // Unknown layout
        if (Read<uint32_t>(Data.data() + 8) == 3) {
            const auto Width = Data[6] == '3' ? 4u : 8u;
            RejectField(8, 2);
            RejectField(56, PH_DICT_LAYOUT_QUOTIENT_TAG8);
            RejectField(60, Width);
            RejectField(60, UINT32_MAX);
            RejectField(64, 0);
            RejectField(64, 5);
            if (Width == 4) {
                RejectField(72, 1);
            }
            {
                Image Copy = Data;
                Put(Copy, 68, Width == 4 ? uint64_t(UINT32_MAX) : UINT64_MAX);
                Sign(Copy, Header);
                Reject(Copy.data(), Copy.size());
            }
            RejectField(76, UINT32_MAX);
            for (size_t Offset = 80; Offset < 120; Offset += 4) {
                RejectField(Offset, 1);
            }
        } else {
            RejectField(8, 3);
            RejectField(56, PH_DICT_LAYOUT_BYTEPACKED);
            RejectField(60, 1);           // Reserved
        }
    } else {
        RejectField(4, 0x32335443);   // No PHDICT32 v1
        // The two-part fixture would have identical array lengths if
        // either product wrapped in 32 bits.
        RejectField(28, 0x80000001u);
        RejectField(32, 0x80000002u);
    }
    // A self-consistent length and checksum do not prove section bounds.
    Data.resize(Data.size() - 1);
    Put(Data, 48, uint64_t(Data.size()));
    Sign(Data, Header);
    Reject(Data.data(), Data.size());
}

void CheckLegacy(bool D32)
{
    auto VerifyBatches = [D32](PhDict &Dict) {
        // Exercise native blocks and a short tail on both v1 geometries.
        const uint64_t Keys[] = {0, 1, UINT64_MAX};
        std::vector<uint64_t> Queries(515);
        std::vector<uint32_t> Expected, Output(Queries.size());
        for (size_t Index = 0; Index < Queries.size(); ++Index) {
            Queries[Index] = Keys[Index % 3];
            Expected.push_back(Dict.Find(Queries[Index]));
        }
        Dict.FindBatch(Queries.data(), Queries.size(), Output.data());
        CHECK(Output == Expected);
        const auto Status = PhDictCompile(Dict.Get());
        CHECK(Status == (D32 ? PH_DICT_SUCCESS : PH_DICT_JIT_UNAVAILABLE));
        std::fill(Output.begin(), Output.end(), 23u);
        Dict.FindBatch(Queries.data(), Queries.size(), Output.data());
        CHECK(Output == Expected);
    };

    // Independent PHDICT64 v1 fixture. Seed zero and pilots 1 and 3
    // place key zero at slot zero and UINT64_MAX at slot 3, remapped to 1.
    Image Data(4096);
    std::memcpy(Data.data(), "PHDICT64", 8);
    Put(Data, 8, 1u);
    Put(Data, 12, 0x01020304u);
    Put(Data, 16, 2u);
    Put(Data, 20, 2u);
    Put(Data, 24, 2u);
    Put(Data, 28, 1u);
    Put(Data, 32, 2u);
    Put(Data, 36, 2u);
    Put(Data, 48, uint64_t(Data.size()));
    Sign(Data, 64);
    Put(Data, 68, 1u);
    Data[72] = 1;
    Data[73] = 3;
    Put(Data, 136, UINT64_MAX);
    Put(Data, 192, 1u);
    CheckHeader(Data, 64);
    {
        auto Dict = PhDict::OpenBuffer(Data.data(), Data.size());
        CHECK(Dict.Find(uint64_t{0}) == 1);
        CHECK(Dict.Find(uint64_t{1}) == PhDict::Miss);
        CHECK(Dict.Find(UINT64_MAX) == 0);
        VerifyBatches(Dict);
    }
    Put(Data, 196, 2u);
    CHECK(PhDict::OpenBuffer(Data.data(), Data.size()).Find(UINT64_MAX) ==
          UINT32_MAX);
    Put(Data, 196, 0u);
    Put(Data, 68, UINT32_MAX);
    auto Bad = PhDict::OpenBuffer(Data.data(), Data.size());
    CHECK(PhDictCompile(Bad.Get()) == PH_DICT_INVALID_IMAGE);
    CHECK(Bad.Find(UINT64_MAX) == PhDict::Miss);

    // One key, one pilot and no remap words. A direct probe must
    // ignore the pilot byte when selecting the final slot.
    Image Single = Data;
    Put(Single, 20, 1u);
    Put(Single, 24, 1u);
    Put(Single, 32, 1u);
    Put(Single, 36, 0u);
    Sign(Single, 64);
    std::fill(Single.begin() + 64, Single.end(), 0);
    Single[64] = 255;
    auto Direct = PhDict::OpenBuffer(Single.data(), Single.size());
    CHECK(Direct.Find(uint64_t(0)) == 0);
    CHECK(Direct.Find(uint64_t(1)) == PhDict::Miss);
    VerifyBatches(Direct);
}

template<class Key>
void CheckSnapshot(const PhDict &Dict, const std::vector<Key> &Keys)
{
    PH_DICT_SPLIT_VIEW View{};
    CHECK(PhDictGetSplitView(Dict.Get(), &View) == 0);
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Table{};
    Table.SizeOfStruct = sizeof(Table);
    Table.Descriptor = View.Descriptor;
    Table.TableData = View.Table;
    Table.OrderedKeys = View.Keys;
    perfecthash::cuda::device_view<Key> Device{};
    CHECK(decltype(Device)::make(Device, Table));

    CHECK(View.Descriptor.TableDataSizeInBytes > 0 &&
          View.Descriptor.TableDataSizeInBytes < SIZE_MAX);
    const auto Size = static_cast<size_t>(View.Descriptor.TableDataSizeInBytes);
    Image Data(Size + 1);
    std::memcpy(Data.data() + 1, View.Table, Size);
    PH_ONLINE_JIT_TABLE *Imported = nullptr;
    auto Import = [&](const auto &Descriptor, size_t Bytes) {
        return PhOnlineJitImportCompactPilot(&Descriptor, Data.data() + 1,
                                             Bytes, &Imported);
    };
    const auto &D = View.Descriptor;
    CHECK(Import(D, Size - 1) != 0 && !Imported);
    auto RejectDescriptor = [&](auto Change) {
        auto Invalid = D;
        Change(Invalid);
        CHECK(Import(Invalid, Size) != 0 && !Imported);
    };
    RejectDescriptor([](auto &X) { X.SizeOfStruct = 0; });
    RejectDescriptor([](auto &X) { X.HashAbiVersion = 0; });
    RejectDescriptor([](auto &X) { X.Flags = {}; });
    RejectDescriptor([](auto &X) { X.DownsizeMode = 1; });
    RejectDescriptor([](auto &X) { X.Info.HashFunctionId = UINT32_MAX; });
    RejectDescriptor([](auto &X) { X.Info.OriginalKeySizeInBytes = 2; });
    RejectDescriptor([](auto &X) { X.Info.KeySizeInBytes = 2; });
    RejectDescriptor([](auto &X) { X.Info.NumberOfKeys = UINT64_MAX; });
    RejectDescriptor([](auto &X) { X.NumParts = UINT32_MAX; });
    RejectDescriptor([](auto &X) { X.SlotsPerPart = UINT32_MAX; });
    RejectDescriptor([](auto &X) { X.RemapCount = UINT32_MAX; });
    RejectDescriptor([](auto &X) { X.TableDataSizeInBytes = UINT64_MAX; });

    // The imported index owns a copy even for misaligned input.
    CHECK(Import(D, Size) == 0 && Imported);
    std::fill(Data.begin(), Data.end(), 0xff);
    const auto *Ordered = static_cast<const uint8_t *>(View.Keys);
    for (Key Value : Keys) {
        uint32_t Slot;
        if constexpr (sizeof(Key) == 4) {
            CHECK(PhOnlineJitIndex32(Imported, Value, &Slot) == 0);
        } else {
            CHECK(PhOnlineJitIndex64(Imported, Value, &Slot) == 0);
        }
        CHECK(Slot < Keys.size());
        CHECK(Read<Key>(Ordered + Slot * sizeof(Key)) == Value);
        CHECK(Read<uint32_t>(View.Rows + Slot) == Dict.Find(Value));
    }
    PhOnlineJitReleaseTable(Imported);
    Imported = nullptr;
    CHECK(D.RemapCount && Import(D, Size) != 0 && !Imported);
}

// Probe D32 independently so a failed PhDictCompile is visible on
// machines with native support. Both paths must preserve exact lookup.
template<class Key>
bool CheckImportAndD32(const std::vector<Key> &Keys)
{
    PH_ONLINE_JIT_CONTEXT *Context;
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    CHECK(PhOnlineJitOpen(&Context) == 0);
    const auto [Create, IndexBatch] = [] {
        if constexpr (sizeof(Key) == 4) {
            return std::pair{&PhOnlineJitCreateTable32Ex,
                             &PhOnlineJitIndex32Batch};
        } else {
            return std::pair{&PhOnlineJitCreateTable64Ex,
                             &PhOnlineJitIndex64Batch};
        }
    }();
    PH_ONLINE_JIT_CREATE_FLAGS CreateFlags{};
    CreateFlags.CompactPilot = 1;
    CHECK(Create(Context, PhOnlineJitHashMultiplyShiftR, Keys.data(),
                 Keys.size(), &CreateFlags,
                 &Table) == 0 && Table);

    // Use the solver's own export, independent of PhDict's split view.
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor{};
    Descriptor.SizeOfStruct = sizeof(Descriptor);
    void *Data;
    size_t Size;
    PH_ONLINE_JIT_TABLE *Imported;
    CHECK(PhOnlineJitGetCudaTableDescriptor(Table, &Descriptor) == 0);
    CHECK(Descriptor.Info.KeySizeInBytes == sizeof(Key));
    CHECK(PhOnlineJitGetCudaTableData(Table, &Data, &Size,
                                     nullptr, nullptr) == 0);
    CHECK(PhOnlineJitImportCompactPilot(&Descriptor, Data, Size,
                                       &Imported) == 0);
    PhOnlineJitFreeCudaTableData(Data);
    std::vector<uint32_t> Original(Keys.size()), Copy(Keys.size());
    CHECK(IndexBatch(Table, Keys.data(), Keys.size(), Original.data()) == 0);
    CHECK(IndexBatch(Imported, Keys.data(), Keys.size(), Copy.data()) == 0);
    CHECK(Copy == Original);
    PhOnlineJitReleaseTable(Imported);

    PH_ONLINE_JIT_COMPILE_FLAGS CompileFlags{};
    CompileFlags.DeepPrefetchBatch = 1;
    const bool Available = PhOnlineJitCompileTableEx(
        Context, Table, PhOnlineJitBackendRawDogJit, 16, PhOnlineJitMaxIsaAuto,
        &CompileFlags, nullptr, nullptr) == 0;
    PhOnlineJitReleaseTable(Table);
    PhOnlineJitClose(Context);
    return Available;
}

//
// Reconstruct the on-disk permutation independently of the reader.
//
uint64_t
MixedDelta(
    _In_ uint64_t Delta,
    _In_ uint64_t Seed,
    _In_ size_t Bytes
    )
{
    const auto Mask = UINT64_MAX >> (64 - 8 * Bytes);
    const auto Shift = 4 * Bytes;
    const auto X = (Delta ^ Seed) & Mask;
    const auto Y = ((X ^ (X >> Shift)) * 0xbf58476d1ce4e5b9ull) & Mask;
    return Y ^ (Y >> Shift);
}

//
// Fuzz the remaps and pilots without touching the verification arrays.
// Even a corrupt index must never return another key's row.
//

template<class Key>
void
CheckDamagedIndex(
    _In_ PhDict::Span Bytes,
    _In_ size_t Tags,
    _In_ const std::vector<Key> &Keys,
    _In_ bool Ordinals
    )
{
    Image Copy(Bytes.Data, Bytes.Data + Bytes.Size);
    uint32_t State = 1;
    for (size_t Index = 128; Index < Tags; ++Index) {
        State = State * 1664525u + 1013904223u;
        Copy[Index] = uint8_t(State >> 24);
    }
    {
        auto Mutated = PhDict::OpenBuffer(Copy.data(), Copy.size());
        std::vector<uint32_t> Result(Keys.size());
        Mutated.FindBatch(Keys.data(), Keys.size(), Result.data());
        for (size_t Index = 0; Index < Keys.size(); ++Index) {
            CHECK(Mutated.Find(Keys[Index]) == Result[Index]);
            const auto Expected = Ordinals ? Index : UINT32_MAX - 1 - Index;
            CHECK(Result[Index] == PhDict::Miss || Result[Index] == Expected);
        }
    }
}

template<class Key>
void CheckWire(PhDict::Span Bytes, uint32_t Layout,
               const std::vector<Key> &Keys)
{
    const auto *Base = Bytes.Data;
    const bool Narrow = Layout == PH_DICT_LAYOUT_BYTEPACKED;
    CHECK(Bytes.Size >= 128);
    CHECK(reinterpret_cast<uintptr_t>(Base) % 64 == 0);
    CHECK(!std::memcmp(Base, sizeof(Key) == 4 ? "PHDICT32" : "PHDICT64", 8));
    CHECK(Read<uint32_t>(Base + 8) == (Narrow ? 3u : 2u));
    CHECK(Read<uint32_t>(Base + 20) == Keys.size());
    CHECK(Read<uint64_t>(Base + 48) == Bytes.Size);
    CHECK(Read<uint32_t>(Base + 56) == Layout);
    const bool Split = Layout == PH_DICT_LAYOUT_QUOTIENT_TAG8 ||
                       Layout == PH_DICT_LAYOUT_SPLIT;
    const bool Tagged = Narrow || Layout == PH_DICT_LAYOUT_QUOTIENT_TAG8;
    const size_t Width = Narrow ? Read<uint32_t>(Base + 60) : sizeof(Key);
    const auto Minimum = *std::min_element(Keys.begin(), Keys.end());
    if (Narrow) {
        auto Delta = *std::max_element(Keys.begin(), Keys.end()) - Minimum;
        size_t Expected = 0;
        while (Delta > UINT8_MAX) {
            Delta >>= 8;
            Expected++;
        }
        CHECK(Width == Expected);
        CHECK(Read<uint32_t>(Base + 64) == 4);
        CHECK(Read<uint64_t>(Base + 68) == Minimum);
        CHECK(Read<uint32_t>(Base + 76) == 0);
    }
    const size_t Stride = Split ? Width :
        (Layout == PH_DICT_LAYOUT_PACKED ? 2 * Width : Width + 4);
    const size_t Parts = Read<uint32_t>(Base + 24);
    const size_t Buckets = Read<uint32_t>(Base + 28);
    const size_t Remaps = Read<uint32_t>(Base + 36);
    auto Align = [](size_t Size) { return (Size + 63) & ~size_t(63); };
    const size_t Tags = Align(128 + 4 * Remaps + Parts * Buckets);
    const size_t Start = Tagged ? Align(Tags + Keys.size()) : Tags;
    const size_t End = Start + Stride * Keys.size();
    const size_t Rows = Split ? Align(End) : Start + Width;
    const size_t Length = Split ? Rows + 4 * Keys.size() : End;
    CHECK(Bytes.Size == ((Length + 4095) & ~size_t(4095)));
    for (size_t Index = 0; Index < Keys.size(); ++Index) {
        const auto *Record = Base + Start + Stride * Index;
        const size_t RowOffset = Rows + (Split ? 4 : Stride) * Index;
        const auto Row = Read<uint32_t>(Base + RowOffset);
        const auto Id = UINT32_MAX - 1 - Row;
        CHECK(Id < Keys.size());
        if (Narrow) {
            const auto Seed = Read<uint64_t>(Base + 40);
            const auto Mixed = MixedDelta(Keys[Id] - Minimum, Seed, Width + 1);
            uint64_t Stored = 0;
            std::memcpy(&Stored, Record, Width);
            CHECK(Base[Tags + Index] == uint8_t(Mixed));
            CHECK(Stored == (Mixed >> 8));
        } else {
            CHECK(Read<Key>(Record) == Keys[Id]);
            if (Tagged) {
                CHECK(Base[Tags + Index] == PH_ONLINE_JIT_TAG8(Keys[Id]));
            }
        }
    }
    CheckDamagedIndex(Bytes, Tags, Keys, false);
    if (Tagged && Width) {
        // Even a matching tag cannot substitute for full verification.
        const Key First = Keys[UINT32_MAX - 1 - Read<uint32_t>(Base + Rows)];
        Image Copy(Base, Base + Bytes.Size);
        Copy[Start] ^= 1;
        CHECK(PhDict::OpenBuffer(Copy.data(), Copy.size()).Find(First) ==
              PhDict::Miss);
        Copy[Start] ^= 1;
        Copy[Tags] ^= 1;
        CHECK(PhDict::OpenBuffer(Copy.data(), Copy.size()).Find(First) ==
              PhDict::Miss);
    }
}

template<class Key>
void
CheckByteWidths(
    void
    )
{
    const Key Base = Key(0x100000017ull);

    for (uint32_t Count : {1u, 2u, 31u, 32u, 33u, 255u, 256u, 257u,
                           4096u, 100000u}) {
        for (unsigned Bytes = 1; Bytes <= sizeof(Key); ++Bytes) {
            const auto Mask = UINT64_MAX >> (64 - Bytes * 8);
            std::vector<Key> Keys(Count);
            std::vector<uint32_t> Output(Count);
            const Key Misses[] = {
                Key(Base - 1),
                Bytes < sizeof(Key) ? Key(Base + Mask + 1) : Key(-1)
            };
            uint32_t MissRows[2];

            if (Count - 1 > Mask || (Count == 1 && Bytes > 1)) {
                continue;
            }
            //
            // Populate the upper half of each span after the minimum.
            // With 256 one-byte keys every possible tag must be usable.
            //
            for (uint32_t Index = 0; Index < Count; ++Index) {
                const auto Bias = Index && Bytes > 1 ? Mask / 2 : 0;
                Keys[Index] = Key(Base + Bias + Index);
            }
            for (uint32_t Limit : {0u, 255u, 65535u, 16777215u,
                                   UINT32_MAX - 1}) {
                const auto Max = Limit ? Limit : Count - 1;
                const auto RowBytes = Max <= 255 ? 1u : Max <= 65535 ? 2u :
                                      Max <= 16777215 ? 3u : 4u;

                const auto Expected = [=] {
                    std::vector<uint32_t> Rows(Count);

                    for (uint32_t Index = 0; Index < Count; ++Index) {
                        Rows[Index] = Limit ? Limit - Index % (Limit + 1) :
                                              Index;
                    }
                    return Rows;
                }();
                auto Dict = PhDict::Build(Keys.data(), Count,
                                          PH_DICT_LAYOUT_BYTEPACKED,
                                          Limit ? Expected.data() : nullptr);
                const auto *Data = Dict.Bytes().Data;
                CHECK(Read<uint32_t>(Data + 8) == 3);
                CHECK(Read<uint32_t>(Data + 56) == PH_DICT_LAYOUT_BYTEPACKED);
                CHECK(Read<uint32_t>(Data + 60) == Bytes - 1);
                CHECK(Read<uint32_t>(Data + 64) == RowBytes);
                CHECK(Read<uint64_t>(Data + 68) == Base);
                CHECK(Read<uint32_t>(Data + 76) == 0);
                Dict.FindBatch(Keys.data(), Count, Output.data());
                CHECK(Output == Expected);
                for (uint32_t Index = 0; Index < Count; ++Index) {
                    CHECK(Dict.Find(Keys[Index]) == Expected[Index]);
                }
                Dict.FindBatch(Misses, 2, MissRows);
                CHECK(MissRows[0] == PhDict::Miss);
                CHECK(MissRows[1] == PhDict::Miss);
                CHECK(Dict.Find(Misses[0]) == PhDict::Miss);
                CHECK(Dict.Find(Misses[1]) == PhDict::Miss);
            }
        }
    }
}

//
// Import only the index to prove that each absent query really does hit
// a slot of the requested kind with an identical tag.
//
template<class Key>
void
CheckCollisions(
    _In_ const PhDict &Dict
    )
{
    const auto *Data = Dict.Bytes().Data;
    const auto Base = Read<uint64_t>(Data + 68);
    const auto Seed = Read<uint64_t>(Data + 40);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    Key Misses[4]{};
    uint32_t Output[4];

    D.SizeOfStruct = sizeof(D);
    D.Flags.CompactPilot = 1;
    D.HashAbiVersion = PH_ONLINE_JIT_HASH_ABI_VERSION;
    D.Info.KeySizeInBytes = D.Info.OriginalKeySizeInBytes = sizeof(Key);
    D.Info.AssignedElementSizeInBytes = 1;
    D.Info.NumberOfKeys = Read<uint32_t>(Data + 20);
    D.NumParts = Read<uint32_t>(Data + 24);
    D.Info.HashMask = Read<uint32_t>(Data + 28);
    D.SlotsPerPart = Read<uint32_t>(Data + 32);
    D.RemapCount = Read<uint32_t>(Data + 36);
    D.Info.Seed1 = uint32_t(Seed);
    D.Info.Seed2 = uint32_t(Seed >> 32);
    D.TableDataSizeInBytes = 4 * D.RemapCount + D.NumParts * D.Info.HashMask;
    D.Info.NumberOfTableElements = D.TableDataSizeInBytes;
    CHECK(PhOnlineJitImportCompactPilot(&D, Data + 128,
                                       D.TableDataSizeInBytes, &Table) == 0);

    const auto Align = [](size_t N) { return (N + 63) & ~size_t(63); };
    const auto Rem = Read<uint32_t>(Data + 60);
    const auto Cases = Rem == 1 ? 1u : 4u;
    const auto Stride = Rem + Read<uint32_t>(Data + 64);
    const auto Tags = Align(128 + D.TableDataSizeInBytes);
    const auto Records = Align(Tags + D.Info.NumberOfKeys);
    const auto Bitmap = Records + Align(Stride * D.Info.NumberOfKeys);

    //
    // Search both sides of the three-byte frame for each slot kind.
    // Its stored in-band deltas are even, so odd deltas must miss.
    // The two-byte fixture targets only out-of-frame false positives.
    //

    for (unsigned Case = 0; Case < Cases; ++Case) {
        const unsigned Kind = Rem == 1 ? 2 : Case;
        const bool Outside = Kind >= 2;

        for (unsigned Index = 0; Index < 1000000; ++Index) {
            const auto Query = Outside ? Key(Key(-1) - 100000 - Index) :
                                         Key(Base + 2 * Index + 1);
            const auto Mixed = MixedDelta(Query - Base, Seed, Rem + 1);
            const auto Tag = Outside ? PH_ONLINE_JIT_TAG8(Query) :
                                       uint8_t(Mixed);
            uint32_t Slot;

            if constexpr (sizeof(Key) == 4) {
                CHECK(PhOnlineJitIndex32(Table, Query, &Slot) == 0);
            } else {
                CHECK(PhOnlineJitIndex64(Table, Query, &Slot) == 0);
            }
            CHECK(Slot < D.Info.NumberOfKeys);
            const auto Flag = (Data[Bitmap + Slot / 8] >> (Slot % 8)) & 1u;
            if (Flag != (Kind & 1u) || Data[Tags + Slot] != Tag) {
                continue;
            }

            //
            // In the two-byte fixture require a collision on the
            // truncated remainder too. Only the out-of-frame marker
            // can reject this query at an ordinary slot.
            //

            if (Rem == 1 && Kind == 2 &&
                Data[Records + Slot * Stride] != (Mixed >> 8)) {
                continue;
            }
            Misses[Case] = Query;
            break;
        }
    }
    PhOnlineJitReleaseTable(Table);
    Dict.FindBatch(Misses, Cases, Output);
    for (unsigned Index = 0; Index < Cases; ++Index) {
        CHECK(Misses[Index] && Dict.Find(Misses[Index]) == PhDict::Miss);
        CHECK(Output[Index] == PhDict::Miss);
    }
}

template<class Key>
void
CheckExceptions(
    _In_ uint32_t Outliers
    )
{
    constexpr uint32_t Count = 100000;
    constexpr Key Base = Key(0x1234000000000017ull);
    const auto Keys = [=] {
        std::vector<Key> Input(Count);

        for (uint32_t Index = 0; Index < Count; ++Index) {
            Input[Index] = Index < Outliers ? Key(-1) - Index :
                                              Base + 2 * (Index - Outliers);
        }
        return Input;
    }();
    std::vector<uint32_t> Output(Count);
    auto Dict = PhDict::Build(Keys.data(), Count, PH_DICT_LAYOUT_BYTEPACKED);
    const auto ImageBytes = Dict.Bytes();
    const auto *Data = ImageBytes.Data;
    const auto Seed = Read<uint64_t>(Data + 40);
    const auto Align = [](size_t N) { return (N + 63) & ~size_t(63); };
    const size_t Tags = Align(128 + 4 * Read<uint32_t>(Data + 36) +
                              Read<uint32_t>(Data + 24) *
                              Read<uint32_t>(Data + 28));
    const size_t Payload = Align(Tags + Count);
    const size_t Bitmap = Align(Payload + 5 * Count);
    const size_t Table = Bitmap + 8 * ((Count + 63) / 64);
    const size_t End = Table + Outliers * (4 + sizeof(Key));
    size_t Patch = Table;
    Image Copy(ImageBytes.Size);

    Copy.push_back(0);

    CHECK(Read<uint32_t>(Data + 60) == 2);
    CHECK(Read<uint32_t>(Data + 64) == 3);
    CHECK(Read<uint64_t>(Data + 68) == Base);
    CHECK(Read<uint32_t>(Data + 76) == Outliers);
    CHECK(ImageBytes.Size == ((End + 4095) & ~size_t(4095)));
    for (uint32_t Slot = 0; Slot < Count; ++Slot) {
        const auto *Record = Data + Payload + Slot * 5;
        const auto Flag = (Data[Bitmap + Slot / 8] >> (Slot % 8)) & 1u;
        uint32_t Row = 0;
        std::memcpy(&Row, Record + 2, 3);
        CHECK(Row < Count && Flag == (Row < Outliers));
        if (Flag) {
            CHECK(Patch < End && Read<uint32_t>(Data + Patch) == Slot);
            CHECK(Read<Key>(Data + Patch + 4) == Keys[Row]);
            CHECK(Data[Tags + Slot] == PH_ONLINE_JIT_TAG8(Keys[Row]));
            Patch += 4 + sizeof(Key);
        } else {
            const auto Mixed = MixedDelta(Keys[Row] - Base, Seed, 3);
            CHECK(Data[Tags + Slot] == uint8_t(Mixed));
            CHECK(Read<uint16_t>(Record) == (Mixed >> 8));
        }
    }
    CHECK(Patch == End);
    CHECK(Read<uint32_t>(Data + 36) > 0);
    CheckDamagedIndex(ImageBytes, Tags, Keys, true);

    std::memcpy(Copy.data() + 1, Data, ImageBytes.Size);
    {
        auto Borrowed = PhDict::OpenBuffer(Copy.data() + 1, ImageBytes.Size);
        for (bool Compile : {false, true}) {
            if (Compile) {
                CHECK(Borrowed.Compile() == CheckImportAndD32(Keys));
            }
            Borrowed.FindBatch(Keys.data(), Count, Output.data());
            for (uint32_t Index = 0; Index < Count; ++Index) {
                CHECK(Output[Index] == Index);
                CHECK(Borrowed.Find(Keys[Index]) == Index);
            }
            if (Outliers == 2000) {
                CheckCollisions<Key>(Borrowed);
            }
        }
    }

    Copy.assign(Data, Data + ImageBytes.Size);
    Put(Copy, 76, Outliers - 1);
    Sign(Copy, 128);
    Reject(Copy.data(), Copy.size());
    Copy.assign(Data, Data + ImageBytes.Size);
    Copy[Bitmap] ^= 1;
    Reject(Copy.data(), Copy.size());
    Copy[Bitmap] ^= 1;
    // Padding after the last bitmap bit must be clear.
    Copy[Table - 1] ^= 0x80;
    Reject(Copy.data(), Copy.size());
    Copy[Table - 1] ^= 0x80;
    Copy[Tags + Read<uint32_t>(Data + Table)] ^= 1;
    Reject(Copy.data(), Copy.size());
    Copy.assign(Data, Data + ImageBytes.Size);
    Put(Copy, Table + 4, Base);
    Reject(Copy.data(), Copy.size());
    Copy.assign(Data, Data + ImageBytes.Size);
    Put(Copy, Table, Count);
    Reject(Copy.data(), Copy.size());
    Put(Copy, Table, Read<uint32_t>(Data + Table + 4 + sizeof(Key)));
    Reject(Copy.data(), Copy.size());
    Copy.assign(Data, Data + ImageBytes.Size);
    {
        const auto First = Copy.begin() + Table;
        const auto Second = First + 4 + sizeof(Key);
        std::swap_ranges(First, Second, Second);
        Reject(Copy.data(), Copy.size());
    }
    {
        Image Short(Data, Data + End - 1);
        Put(Short, 48, uint64_t(Short.size()));
        Sign(Short, 128);
        Reject(Short.data(), Short.size());
    }
}

//
// A smaller unrounded length does not justify an exception section
// that saves no pages. Also check both sides of the outlier limit.
//

void
CheckFrameChoice(
    void
    )
{
    for (unsigned Count : {100u, 4096u}) {
        std::vector<uint64_t> Keys(Count);
        std::vector<uint32_t> Rows(Count);
        std::vector<uint32_t> Output(Count);

        for (unsigned Tail : {Count / 20, Count / 20 + 1}) {
            for (unsigned Index = 0; Index < Count; Index++) {
                Keys[Index] = Index < Tail ? UINT64_MAX - Index : Index;
                Rows[Index] = UINT32_MAX - 1 - Index;
            }
            auto Dict = PhDict::Build(Keys.data(), Count,
                                      PH_DICT_LAYOUT_BYTEPACKED, Rows.data());
            const auto *Data = Dict.Bytes().Data;
            const bool Patched = Count == 4096 && Tail <= Count / 20;
            CHECK(Read<uint32_t>(Data + 76) == (Patched ? Tail : 0));
            CHECK(Read<uint32_t>(Data + 60) == (Patched ? 1u : 7u));
            CHECK(Read<uint32_t>(Data + 64) == 4);
            if (Patched) {
                for (bool Compile : {false, true}) {
                    if (Compile && !Dict.Compile()) {
                        break;
                    }
                    CheckCollisions<uint64_t>(Dict);
                    Dict.FindBatch(Keys.data(), Count, Output.data());
                    CHECK(Output == Rows);
                    for (unsigned Index = 0; Index < Count; Index++) {
                        CHECK(Dict.Find(Keys[Index]) == Rows[Index]);
                    }
                }
            }
        }
    }
}

//
// Exercise the large-image scatter, including a partial final group.
// Even a successful index batch can return the next key's valid slot.
//

void
CheckScatter(
    void
    )
{
    constexpr size_t Count = 400003;
    std::vector<uint64_t> Keys(Count);
    std::vector<uint32_t> Output(Count);

    for (size_t Index = 0; Index < Count; Index++) {
        Keys[Index] = Index * UINT64_C(0x9e3779b97f4a7c15);
    }
    auto Dict = PhDict::Build(Keys.data(), Count, PH_DICT_LAYOUT_BYTEPACKED);
    CHECK(Dict.Bytes().Size > 4u * 1024u * 1024u);
    Dict.FindBatch(Keys.data(), Count, Output.data());
    for (size_t Index = 0; Index < Count; Index++) {
        CHECK(Output[Index] == Index);
    }
#ifdef PH_DICT_TEST_RETRY
    PH_DICT *Bad = nullptr;
    CorruptSlots = true;
    CHECK(PhDictBuild64(Keys.data(), nullptr, Count,
                        PH_DICT_LAYOUT_BYTEPACKED, &Bad) ==
          PH_DICT_BUILD_FAILED && !Bad);
    CorruptSlots = false;
#endif
}

template<class Key>
void RoundTrip(const char *Path)
{
    // Cross the small-image boundary for every layout and leave a tail.
    constexpr size_t Count = 4099;
    std::vector<Key> Keys;
    std::vector<uint32_t> Rows;
    std::vector<Key> Queries;
    std::vector<uint32_t> Expected;
    for (size_t Index = 0; Index < Count; ++Index) {
        constexpr Key Step = Key(0x9e3779b97f4a7c15ull);
        Keys.push_back(Index == Count - 1 ? Key(-1) : Key(Index * Step));
        Rows.push_back(UINT32_MAX - 1 - uint32_t(Index));
        Queries.push_back(Keys.back());
        Queries.push_back(Key((Index + Count) * Step));
        Expected.push_back(Rows.back());
        Expected.push_back(PhDict::Miss);
    }
    auto Verify = [&](const PhDict &Dict) {
        for (size_t Index = 0; Index < Queries.size(); ++Index) {
            CHECK(Dict.Find(Queries[Index]) == Expected[Index]);
        }
        for (size_t Size : {1u, 31u, 32u, 33u, 63u, 64u, 65u, 255u, 256u,
                            257u, unsigned(Queries.size())}) {
            std::vector<uint32_t> Output(Size + 1, 0);
            Dict.FindBatch(Queries.data(), Size, Output.data());
            CHECK(Output[Size] == 0);
            CHECK(std::equal(Output.begin(), Output.end() - 1, Expected.begin()));
        }
    };
#ifdef PH_DICT_TEST_RETRY
    if constexpr (sizeof(Key) == 8) {
        PH_DICT *Bad = nullptr;
        BatchCalls = 0;
        TestRetry = true;
        const auto Status = PhDictBuild64(Keys.data(), Rows.data(), Count,
                                          PH_DICT_LAYOUT_SPLIT, &Bad);
        TestRetry = false;
        CHECK(Status == PH_DICT_BUILD_FAILED && !Bad && BatchCalls == 2);
    }
#endif
    const bool D32 = CheckImportAndD32(Keys);
    for (uint32_t Layout : {PH_DICT_LAYOUT_SPLIT, PH_DICT_LAYOUT_PACKED,
                            PH_DICT_LAYOUT_COMPACT12,
                            PH_DICT_LAYOUT_QUOTIENT_TAG8,
                            PH_DICT_LAYOUT_BYTEPACKED}) {
        auto Built = PhDict::Build(Keys.data(), Count, Layout, Rows.data());
        Verify(Built);
        const auto Bytes = Built.Bytes();
        CheckWire(Bytes, Layout, Keys);
        CheckHeader(Image(Bytes.Data, Bytes.Data + Bytes.Size), 128);
        Image Data(Bytes.Size + 1);
        std::memcpy(Data.data() + 1, Bytes.Data, Bytes.Size);
        auto Borrowed = PhDict::OpenBuffer({Data.data() + 1, Bytes.Size});
        CHECK(Borrowed.Bytes().Data == Data.data() + 1);
        PH_DICT_SPLIT_VIEW View{};
        CHECK(PhDictGetSplitView(Built.Get(), &View) ==
              (Layout == PH_DICT_LAYOUT_SPLIT ? PH_DICT_SUCCESS :
                                                PH_DICT_INVALID_ARGUMENT));
        CHECK(PhDictGetSplitView(Borrowed.Get(), &View) ==
              PH_DICT_INVALID_ARGUMENT);
        Verify(Borrowed);
        CHECK(Borrowed.Compile() == D32);
        Verify(Borrowed);

        const auto Name = std::filesystem::u8path(Path);
        CHECK(!std::filesystem::exists(Name));
        const auto MissingParent = std::string(Path) + "/items.bin";
        CHECK(PhDictWriteFile(Built.Get(), MissingParent.c_str()) ==
              PH_DICT_IO_ERROR);
#ifndef _WIN32
        // A dangling symlink is an existing directory entry.
        std::filesystem::create_symlink("absent", Name);
#ifdef PH_DICT_TEST_RETRY
        MetadataIntercepted = false;
#endif
        CHECK(PhDictWriteFile(Built.Get(), Path) == PH_DICT_IO_ERROR);
#ifdef PH_DICT_TEST_RETRY
        const bool CanInject = MetadataIntercepted;
#endif
        CHECK(std::filesystem::read_symlink(Name) == "absent");
        CHECK(std::filesystem::remove(Name));
#endif
        std::ofstream(Name, std::ios::binary) << "PHDICT";
        PH_DICT *Bad = Built.Get();
        CHECK(PhDictOpenFile(Path, &Bad) != 0 && !Bad);
#ifdef PH_DICT_TEST_RETRY
        if (CanInject) {
            // The regular file is replaceable. Check both that the error
            // was injected and that the writer stopped before replacement.
            FailMetadata = true;
            CHECK(PhDictWriteFile(Built.Get(), Path) == PH_DICT_IO_ERROR);
            CHECK(!FailMetadata);
        }
        CloseOnExec = false;
        FailWrite = true;
        CHECK(PhDictWriteFile(Built.Get(), Path) == PH_DICT_IO_ERROR);
        FailWrite = false;
        CHECK(CloseOnExec);
        std::string Original;
        CHECK(std::ifstream(Name, std::ios::binary) >> Original);
        CHECK(Original == "PHDICT");
        // Directory removal below also checks for leaked staging files.
#endif
#ifndef _WIN32
        using Perms = std::filesystem::perms;
        constexpr auto Shared = Perms::group_read | Perms::others_read;
        std::filesystem::permissions(Name, Shared, std::filesystem::perm_options::add);
#endif
        Built.WriteFile(Path);
#ifndef _WIN32
        CHECK((std::filesystem::status(Name).permissions() & Shared) == Perms::none);
#endif
        {
            auto Mapped = PhDict::OpenFile(Path);
            CHECK(Mapped.Bytes().Size == Bytes.Size);
            CHECK(!std::memcmp(Mapped.Bytes().Data, Bytes.Data, Bytes.Size));
            Verify(Mapped);
            if (Layout == PH_DICT_LAYOUT_SPLIT) {
                CheckSnapshot(Mapped, Keys);
            }
#ifndef _WIN32
            // A live source mapping must survive publication to its own path.
            Mapped.WriteFile(Path);
            Verify(Mapped);
#endif
            CHECK(Mapped.Compile() == D32);
            Verify(Mapped);
#ifdef PH_DICT_TEST_RETRY
            if (D32 && sizeof(Key) == 8) {
                std::vector<uint32_t> Output(Queries.size());
                BatchCalls = 0;
                TestRetry = true;
                Mapped.FindBatch(Queries.data(), Queries.size(), Output.data());
                CHECK(Output == Expected && BatchCalls == 2);
                Mapped.FindBatch(Queries.data(), Queries.size(), Output.data());
                CHECK(Output == Expected && BatchCalls > 2);
                TestRetry = false;
            }
#endif
        }
        CHECK(std::filesystem::remove(Name));
        CHECK(PhDictOpenFile(Path, &Bad) != 0 && !Bad);

        // Build the smallest image with a non-ordinal payload.
        auto Single = PhDict::Build(Keys.data(), 1, Layout, Rows.data());
        CheckWire<Key>(Single.Bytes(), Layout, {Keys.front()});
        Single.WriteFile(Path);
        {
            auto Mapped = PhDict::OpenFile(Path);
            uint32_t Output[2]{};
            CHECK(Mapped.Find(Queries[0]) == Rows[0]);
            CHECK(Mapped.Find(Queries[1]) == PhDict::Miss);
            Mapped.FindBatch(Queries.data(), 2, Output);
            CHECK(Output[0] == Rows[0] && Output[1] == PhDict::Miss);
        }
        CHECK(std::filesystem::remove(Name));
    }
}

} // namespace

int main() try
{
    CHECK(TestPhDictC() == 0);
    CheckByteWidths<uint32_t>();
    CheckByteWidths<uint64_t>();
    CheckFrameChoice();
    CheckScatter();
    for (uint32_t Count : {100u, 2000u}) {
        CheckExceptions<uint32_t>(Count);
        CheckExceptions<uint64_t>(Count);
    }
#ifdef PH_DICT_TEST_RETRY
    {
        const uint32_t Keys[] = {7, 23, 42};
        auto Dict = PhDict::Build(Keys, 3);
        PH_DICT *Bad = Dict.Get();
        FailOpen = true;
        CHECK(PhDictBuild32(Keys, nullptr, 3, PH_DICT_LAYOUT_SPLIT, &Bad) ==
              PH_DICT_NO_MEMORY && !Bad);
        CHECK(PhDictCompile(Dict.Get()) == PH_DICT_NO_MEMORY);
        CHECK(Dict.Find(uint32_t{42}) == 2);
        FailOpen = false;
    }
#endif
    // A 64-bit solver input retains its width even when all high words are zero.
    CheckLegacy(CheckImportAndD32<uint64_t>({0, 1, 42, UINT32_MAX}));

    // Reserve a fresh directory atomically in CTest's working directory.
    std::random_device Random;
    for (unsigned Attempt = 0; Attempt < 32; ++Attempt) {
        const auto Directory = "phdict-test-" + std::to_string(Random());
        if (!std::filesystem::create_directory(Directory)) {
            continue;
        }
        try {
            CheckStagingCollision(Directory);
            const auto Path = Directory + "/phdict-\xc3\xa9.bin";
            RoundTrip<uint32_t>(Path.c_str());
            RoundTrip<uint64_t>(Path.c_str());
#ifndef _WIN32
            // A staging suffix appended to this basename would exceed NAME_MAX.
            if (pathconf(Directory.c_str(), _PC_NAME_MAX) == 255) {
                const auto Long = Directory + "/." + std::string(254, 'a');
                const uint32_t Key = 42;
                PhDict::Build(&Key, 1).WriteFile(Long.c_str());
                CHECK(PhDict::OpenFile(Long.c_str()).Find(Key) == 0);
                CHECK(std::filesystem::remove(Long));
            }
#endif
            CHECK(std::filesystem::remove(Directory));
            return 0;
        } catch (...) {
            std::error_code Ignored;
            std::filesystem::remove_all(Directory, Ignored);
            throw;
        }
    }
    throw std::runtime_error("Could not reserve a PhDict test directory");
} catch (const std::exception &Error) {
    std::fprintf(stderr, "%s\n", Error.what());
    return 1;
}
