// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
// Offline exact classification of IPv6 hosts and network-order flow keys.

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#ifdef _WIN32
#include <filesystem>
#endif
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <type_traits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef NETWORKING_ABSL
#include <absl/container/flat_hash_map.h>
#define XXH_INLINE_ALL
#include <xxhash.h>
#endif

namespace {
using Key = PH_KEY128;
using Keys = std::vector<Key>;
using Rows = std::vector<uint32_t>;
using Clock = std::chrono::steady_clock;
using Table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>;
constexpr size_t MaxKeys = 5000000;

bool Equal(Key A, Key B)
{
    return A.High == B.High && A.Low == B.Low;
}

bool Less(Key A, Key B)
{
    return A.High == B.High ? A.Low < B.Low : A.High < B.High;
}

// 104-bit tuples get three leading zero bytes. The 128-bit tuple format
// uses those bytes for a tenant ID. Do not reinterpret a packed wire struct.
Key Decode(const uint8_t *Data, size_t Size)
{
    Key Result{};
    for (size_t I = 0; I < Size; ++I) {
        Result.High = (Result.High << 8) | (Result.Low >> 56);
        Result.Low = (Result.Low << 8) | Data[I];
    }
    return Result;
}

#ifdef _WIN32
using FilePath = std::filesystem::path;
#else
using FilePath = const char *;
#endif

Keys Read(FilePath Path, size_t Size)
{
    std::ifstream File(Path, std::ios::binary);
    uint8_t Buffer[16];
    Keys Input;
    while (File.read(reinterpret_cast<char *>(Buffer), Size)) {
        if (Input.size() == MaxKeys) {
            throw std::length_error("at most five million keys");
        }
        Input.push_back(Decode(Buffer, Size));
    }
    if (!File.eof() || File.bad() || File.gcount() || Input.size() < 2) {
        throw std::runtime_error("invalid or incomplete key file");
    }
    return Input;
}

void Check(int32_t Status)
{
    if (Status < 0) {
        throw std::runtime_error("PerfectHash status " + std::to_string(Status));
    }
}

struct NoProjection {};
struct NoChmSolution : std::runtime_error {
    NoChmSolution() : std::runtime_error("CHM search exhausted") {}
};

// The public header documents CHM search failures and attempt limits.
constexpr uint32_t NoSolution = 0xe0040081u;
constexpr uint32_t AttemptLimit =
    uint32_t(PH_ONLINE_JIT_E_MAXIMUM_SOLVE_ATTEMPTS_REACHED);

void CheckCreation(int32_t Status, bool Pilot)
{
    if (Status == PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED) {
        throw NoProjection{};
    }
    if (!Pilot && (uint32_t(Status) == NoSolution ||
                   uint32_t(Status) == AttemptLimit)) {
        throw NoChmSolution{};
    }
    Check(Status);
}

// Only documented failures of the optional CHM trial are recoverable.
template<class Trial>
void RunPerfectTrials(Trial Measure, std::ostream &Log)
{
    try {
        Measure(false);
    } catch (const NoProjection &) {
        Log << "32-bit projection exhausted, no Chm01 result\n";
    } catch (const NoChmSolution &) {
        Log << "CHM search exhausted, no Chm01 result\n";
    }
    Measure(true);
}

class Perfect {
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Context{nullptr, PhOnlineJitClose};
    Table Index{nullptr, PhOnlineJitReleaseTable};
    Rows Payload;

public:
    PH_DOWNSIZE_PLAN128 Plan{};
    PH_ONLINE_JIT_BACKEND Backend = PhOnlineJitBackendAuto;

    Perfect(const Keys &Input, bool Pilot)
    {
        PH_ONLINE_JIT_CONTEXT *Ctx{};
        if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
            throw std::runtime_error("OnlineJit ABI mismatch");
        }
        Check(PhOnlineJitOpen(&Ctx));
        Context.reset(Ctx);
        Check(PhOnlineJitSetMaxConcurrency(Ctx, 1));
        Check(PhOnlineJitSetDeterministicRngSeed(Ctx, 43, 1));
        PH_ONLINE_JIT_TABLE *Raw{};
        PH_ONLINE_JIT_CREATE_FLAGS Flags{};
        Flags.CompactPilot = Pilot;
        const auto Status = PhOnlineJitCreateTable128Ex(
            Ctx, PhOnlineJitHashMultiplyShiftRX, Input.data(), Input.size(),
            &Flags, &Raw);
        Index.reset(Raw);
        CheckCreation(Status, Pilot);
        Check(PhOnlineJitGetDownsizePlan128(Raw, &Plan));
        // Bipartite CHM supports portable lookup even in LLVM-only
        // SDKs where compilation of that layout is unavailable.
        if (Pilot) {
            uint32_t Width{};
            Check(PhOnlineJitCompileTableEx(Ctx, Raw, PhOnlineJitBackendAuto,
                                            1, PhOnlineJitMaxIsaAuto, nullptr,
                                            &Backend, &Width));
        }

        // CompactPilot slots and sorted CHM ordinals need not equal input IDs.
        Payload.resize(Input.size());
        Rows Slots(Input.size());
        Check(PhOnlineJitFind128Batch(Raw, Input.data(), Input.size(), Slots.data()));
        for (size_t I = 0; I < Slots.size(); ++I) {
            auto &Row = Payload.at(Slots[I]);
            if (Row) {
                throw std::logic_error("duplicate member slot");
            }
            Row = static_cast<uint32_t>(I + 1);
        }
    }

    uint64_t Bytes() const
    {
        PH_ONLINE_JIT_TABLE_METRICS M{};
        M.SizeOfStruct = sizeof(M);
        Check(PhOnlineJitGetTableMetrics(Index.get(), &M));
        return M.TableDataSizeInBytes + sizeof(Plan) +
               Payload.size() * sizeof(Key) + Payload.capacity() * sizeof(uint32_t);
    }

    void Lookup(const Keys &Input, Rows &Out) const
    {
        Check(PhOnlineJitFind128Batch(Index.get(), Input.data(), Input.size(),
                                      Out.data()));
        for (auto &Slot : Out) {
            Slot = Slot == UINT32_MAX ? 0 : Payload.at(Slot);
        }
    }

    uint32_t Find(Key Query) const
    {
        uint32_t Slot;
        Check(PhOnlineJitFind128(Index.get(), Query, &Slot));
        return Slot == UINT32_MAX ? 0 : Payload.at(Slot);
    }
};

class Chains {
    struct Entry {
        Key Address;
        uint32_t Row, Next;
    };
    Rows Heads;
    std::vector<Entry> Entries;

    size_t Bucket(Key Address) const
    {
        return PhFoldKey128(Address, 0xd6e8feb86659fd93ULL) & (Heads.size() - 1);
    }

public:
    explicit Chains(const Keys &Input)
    {
        size_t Count = 1;
        while (Count < Input.size()) {
            Count *= 2;
        }
        Heads.resize(Count);
        Entries.reserve(Input.size());
        for (const auto K : Input) {
            auto &Head = Heads[Bucket(K)];
            const auto Id = static_cast<uint32_t>(Entries.size() + 1);
            Entries.push_back({K, Id, Head});
            Head = Id;
        }
    }

    size_t Bytes() const
    {
        return Heads.capacity() * sizeof(uint32_t) + Entries.capacity() * sizeof(Entry);
    }

    void Lookup(const Keys &Input, Rows &Out) const
    {
        for (size_t I = 0; I < Input.size(); ++I) {
            Out[I] = 0;
            for (auto Id = Heads[Bucket(Input[I])]; Id;) {
                const auto &Entry = Entries[Id - 1];
                if (Equal(Entry.Address, Input[I])) {
                    Out[I] = Entry.Row;
                    break;
                }
                Id = Entry.Next;
            }
        }
    }
};

#ifdef NETWORKING_ABSL
class Flat {
    struct Hash {
        size_t operator()(const Key &K) const { return XXH3_64bits(&K, sizeof(K)); }
    };
    struct Same {
        bool operator()(Key A, Key B) const { return Equal(A, B); }
    };
    absl::flat_hash_map<Key, uint32_t, Hash, Same> Map;

public:
    explicit Flat(const Keys &Input)
    {
        Map.reserve(Input.size());
        uint32_t Id = 0;
        for (const auto K : Input) {
            Map.emplace(K, ++Id);
        }
    }

    size_t Bytes() const
    {
        return Map.capacity() * (sizeof(decltype(Map)::value_type) + 1);
    }

    void Lookup(const Keys &Input, Rows &Out) const
    {
        for (size_t I = 0; I < Input.size(); ++I) {
            const auto Found = Map.find(Input[I]);
            Out[I] = Found == Map.end() ? 0 : Found->second;
        }
    }
};
#endif

struct Batch {
    std::string Name;
    Keys Queries;
    Rows Expected;
};

std::vector<Batch> Workloads(const Keys &Input, bool Host, size_t Count)
{
    Keys Sorted(Input);
    std::sort(Sorted.begin(), Sorted.end(), Less);
    if (std::adjacent_find(Sorted.begin(), Sorted.end(), Equal) != Sorted.end()) {
        throw std::invalid_argument("duplicate key");
    }
    std::mt19937 Random(179);
    std::uniform_int_distribution<uint32_t> Pick(0, uint32_t(Input.size() - 1));
    std::vector<double> Weights(Input.size());
    for (size_t I = 0; I < Input.size(); ++I) {
        Weights[I] = 1.0 / (I + 1);
    }
    std::discrete_distribution<uint32_t> Zipf(Weights.begin(), Weights.end());
    std::vector<Batch> Batches;
    for (std::string Name : {"uniform", "zipf", "miss"}) {
        Batch B{Name, Keys(Count), Rows(Count)};
        for (size_t I = 0; I < Count; ++I) {
            const auto Row = Name == "zipf" ? Zipf(Random) : Pick(Random);
            auto K = Input[Row];
            if (Name == "miss") {
                // Flip a network bit or change the IP protocol. Verify absence
                // independently, including for user-supplied fixtures.
                if (Host) {
                    K.High ^= 1ULL << 63;
                } else {
                    K.Low ^= 1;
                }
                if (std::binary_search(Sorted.begin(), Sorted.end(), K, Less)) {
                    throw std::invalid_argument("near-miss control is a member");
                }
            } else {
                B.Expected[I] = Row + 1;
            }
            B.Queries[I] = K;
        }
        Batches.push_back(std::move(B));
    }
    return Batches;
}

int64_t Elapsed(Clock::time_point Start)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - Start).count();
}

struct Run {
    std::ostream &Csv;
    std::string Platform, Family;
    const Keys &Input;
    const std::vector<Batch> &Batches;
    size_t Repetitions;

    template<class Index, class... Args>
    void Measure(const char *Name, Args... Options) const
    {
        const auto Start = Clock::now();
        Index Table(Input, Options...);
        const auto Setup = Elapsed(Start);
        const auto Bytes = Table.Bytes();
        if constexpr (std::is_same_v<Index, Perfect>) {
            const auto &Plan = Table.Plan;
            std::cerr << Family << ' ' << Name << " bits=" << Plan.OutputBits
                      << " mask_high=" << std::hex << Plan.Mask.High
                      << " mask_low=" << Plan.Mask.Low << std::dec
                      << " seed=" << Plan.Seed << " installed_backend="
                      << (Table.Backend == PhOnlineJitBackendRawDogJit
                          ? "RawDog" : "portable") << '\n';
        }
        for (const auto &B : Batches) {
            Rows Output(B.Queries.size());
            std::vector<int64_t> Samples;
            for (size_t I = 0; I <= Repetitions; ++I) {
                const auto Begin = Clock::now();
                Table.Lookup(B.Queries, Output);
                const auto Pass = Elapsed(Begin);
                if (Output != B.Expected) {
                    throw std::logic_error("incorrect payload");
                }
                if (I) {
                    Samples.push_back(Pass);
                }
            }
            std::sort(Samples.begin(), Samples.end());
            uint64_t Sum = 14695981039346656037ULL;
            for (auto Row : Output) {
                Sum = (Sum ^ Row) * 1099511628211ULL;
            }
            Csv << Platform << ',' << Family << ',' << B.Name << ','
                      << Name << ',' << Input.size() << ',' << Output.size()
                      << ',' << std::count(Output.begin(), Output.end(), 0u)
                      << ',' << Setup << ',' << Samples[Repetitions / 2]
                      << ',' << Bytes << ',' << Sum << '\n';
        }
    }
};

void SelfTest()
{
    for (auto Status : {NoSolution, AttemptLimit}) {
        std::ostringstream Log;
        std::vector<bool> Trials;
        RunPerfectTrials([&](bool Pilot) {
            Trials.push_back(Pilot);
            CheckCreation(Pilot ? 0 : static_cast<int32_t>(Status), Pilot);
        }, Log);
        if (Trials != std::vector<bool>{false, true} ||
            Log.str().find("CHM search exhausted") == std::string::npos) {
            throw std::logic_error("lost trial after CHM exhaustion");
        }
    }
    const uint8_t Wire[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const auto Full = Decode(Wire, 16);
    const auto Flow = Decode(Wire + 3, 13);
    if (Full.High != 0x0102030405060708ULL || Full.Low != 0x090a0b0c0d0e0f10ULL ||
        Flow.High != 0x0405060708ULL || Flow.Low != Full.Low) {
        throw std::logic_error("network order");
    }

    // Neither half alone is unique. All low bits vary, but four selected
    // bits suffice to distinguish the 16 hosts within each subnet.
    Keys Input;
    for (uint64_t I = 0; I < 4096; ++I) {
        Input.push_back({(I & 15) * 0x9e3779b97f4a7c15ULL,
                         0x20010db800000000ULL | (I >> 4)});
    }
    std::reverse(Input.begin(), Input.end());
    for (bool Pilot : {false, true}) {
        Perfect Table(Input, Pilot);
        const auto &Plan = Table.Plan;
        if (Plan.Seed || !Plan.Mask.High || !Plan.Mask.Low ||
            Plan.OutputBits != (Pilot ? 64u : 32u)) {
            throw std::logic_error("expected a two-word mask");
        }
        const auto Dropped = ~Plan.Mask.High;
        Keys Probes;
        Rows Expected;
        for (size_t I = 0; I < Input.size(); ++I) {
            auto Miss = Input[I];
            Miss.High ^= Dropped & (0ULL - Dropped);
            if (Table.Find(Input[I]) != I + 1 || Table.Find(Miss)) {
                throw std::logic_error("projected alias");
            }
            Probes.push_back(Input[I]);
            Expected.push_back(static_cast<uint32_t>(I + 1));
            Probes.push_back(Miss);
            Expected.push_back(0);
        }
        Probes.push_back(Input.front());
        Expected.push_back(1);
        Rows Actual(Probes.size());
        Table.Lookup(Probes, Actual);
        if (Actual != Expected) {
            throw std::logic_error("batch verification or tail");
        }
    }
}

size_t Number(const std::string &Arg, size_t Max)
{
    size_t Value{};
    const auto End = Arg.data() + Arg.size();
    const auto Parsed = std::from_chars(Arg.data(), End, Value);
    if (Parsed.ec != std::errc{} || Parsed.ptr != End || !Value || Value > Max) {
        throw std::invalid_argument("invalid benchmark count");
    }
    return Value;
}
// Validate every input ordinal and an equal-sized miss stream without timing.
void Verify(const Keys &Input, bool Host)
{
    Keys Sorted(Input);
    std::sort(Sorted.begin(), Sorted.end(), Less);
    if (std::adjacent_find(Sorted.begin(), Sorted.end(), Equal) != Sorted.end()) {
        throw std::invalid_argument("duplicate key");
    }
    const Perfect Table(Input, true);
    Rows Output(Input.size());
    Table.Lookup(Input, Output);
    Keys Misses(Input);
    for (size_t I = 0; I < Input.size(); ++I) {
        if (Output[I] != I + 1) {
            throw std::logic_error("incorrect member row");
        }
        if (Host) {
            Misses[I].High ^= 1ULL << 63;
        } else {
            Misses[I].Low ^= 1;
        }
        if (std::binary_search(Sorted.begin(), Sorted.end(), Misses[I], Less)) {
            throw std::invalid_argument("near-miss control is a member");
        }
    }
    Table.Lookup(Misses, Output);
    if (std::any_of(Output.begin(), Output.end(), [](uint32_t Id) { return Id != 0; })) {
        throw std::logic_error("false positive");
    }
    std::cout << "members=" << Input.size() << " misses=" << Input.size() << '\n';
}

template<class Char>
std::string Argument(const Char *Text)
{
    std::string Result;
    for (; *Text; ++Text) {
        if (*Text < 32 || *Text > 126) {
            throw std::invalid_argument("invalid argument");
        }
        Result.push_back(static_cast<char>(*Text));
    }
    return Result;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv)
#else
int main(int argc, char **argv)
#endif
try {
    if (argc == 1) {
        SelfTest();
        return 0;
    }
    if (argc != 3 && (argc != 7 || Argument(argv[3]) != "--bench")) {
        throw std::invalid_argument(
            "wide-check host128|flow104|flow128 FILE [--bench PLATFORM QUERIES REPS]");
    }
    // Match the SDK's exact opt-in. CPU setup costs include solving.
    const auto Cuda = std::getenv("PERFECT_HASH_PILOT_CUDA");
    if (argc == 7 && Cuda && std::string(Cuda) == "1") {
        throw std::invalid_argument("set PERFECT_HASH_PILOT_CUDA=0 for CPU measurements");
    }
    const auto Family = Argument(argv[1]);
    if (Family != "host128" && Family != "flow104" && Family != "flow128") {
        throw std::invalid_argument("unknown family");
    }
    const auto Input = Read(argv[2], Family == "flow104" ? 13 : 16);
    if (argc == 3) {
        Verify(Input, Family == "host128");
        if (!std::cout.flush()) {
            throw std::runtime_error("failed to write verification result");
        }
        return 0;
    }
    const auto Platform = Argument(argv[4]);
    const auto Count = Number(Argument(argv[5]), 1000000);
    const auto Reps = Number(Argument(argv[6]), 101);
    if (Platform.empty() || Platform.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.") !=
            std::string::npos || !(Reps & 1)) {
        throw std::invalid_argument("expected a platform and an odd repetition count");
    }
    const auto Batches = Workloads(Input, Family == "host128", Count);
    std::ostringstream Csv;
    Csv.exceptions(std::ios::badbit | std::ios::failbit);
    Run Trial{Csv, Platform, Family, Input, Batches, Reps};
    Csv << "platform,family,workload,method,keys,queries,misses,build_ns,"
                 "pass_ns,bytes,checksum\n";
    Trial.Measure<Chains>("chain");
#ifdef NETWORKING_ABSL
    Trial.Measure<Flat>("AbseilXXH3");
#endif
    RunPerfectTrials([&](bool Pilot) {
        Trial.Measure<Perfect>(Pilot ? "CompactPilot" : "Chm01Portable", Pilot);
    }, std::cerr);
    if (!(std::cout << Csv.str() << std::flush)) {
        throw std::runtime_error("failed to write benchmark CSV");
    }
    return 0;
} catch (const NoProjection &) {
    std::cerr << "64-bit projection exhausted\n";
    return 1;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}
