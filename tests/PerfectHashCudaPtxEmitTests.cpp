/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaPtxEmitTests.cpp

Abstract:

    Exercise direct PTX emission in CPU builds. With --gpu, load the
    generated modules and compare them and AOT lookup to the CPU index.
    Reuse the same parameterized PTX or offline cubin across distinct tables.

--*/

#include <PerfectHash/PerfectHashOnlineJit.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#ifdef PH_TEST_CUDA_PTX
#include <cuda.h>
#include <cuda_runtime_api.h>

extern "C" int SelectChm02TestDevice(int Workers, int *Ordinal);
void VerifyAot(const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &Descriptor,
               const void *Table, const void *Keys, const void *OrderedKeys,
               uint32_t *Out, const std::vector<uint32_t> &Expected,
               bool FitsShared, const char *Label);
#endif

namespace {

using Options = PH_ONLINE_JIT_CUDA_PTX_OPTIONS;
using Descriptor = PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR;
constexpr auto Bake = PH_ONLINE_JIT_CUDA_PTX_FLAG_BAKE_DEVICE_POINTERS;
constexpr auto Check = PH_ONLINE_JIT_CUDA_PTX_FLAG_CHECK_MEMBERSHIP;
constexpr auto Stream = PH_ONLINE_JIT_CUDA_PTX_FLAG_STREAM_IO;
constexpr auto Omit = PH_ONLINE_JIT_CUDA_PTX_FLAG_OMIT_KERNELS;
constexpr auto Parameterized = PH_ONLINE_JIT_CUDA_PTX_FLAG_PARAMETERIZED;
constexpr auto Direct = PH_ONLINE_JIT_CUDA_PTX_FLAG_DIRECT_ONLY;
constexpr auto Pilot = PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT;
constexpr auto Fast = PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE;
constexpr auto Wide = PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16;
constexpr auto GpuSolve = PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE;
std::string Label = "PTX options";

#define REQUIRE(Expression)                                              \
    do {                                                                 \
        if (!(Expression)) {                                             \
            std::fprintf(stderr, "[%s] line %d: %s\n", Label.c_str(),     \
                         __LINE__, #Expression);                          \
            std::exit(1);                                                \
        }                                                                \
    } while (false)

std::string
Emit(PH_ONLINE_JIT_TABLE *Table, const Options *Settings)
{
    char *Text = nullptr;
    size_t Size = 0;
    REQUIRE(PhOnlineJitGetCudaPtxEx(Table, Settings, &Text, &Size) == 0);
    REQUIRE(Text && Size && std::strlen(Text) == Size);
    std::string Ptx(Text, Size);
    PhOnlineJitFreeCudaPtx(Text);
    return Ptx;
}

void
TestOptions(PH_ONLINE_JIT_CONTEXT *Context)
{
    const uint32_t Keys[] = {1, 2, 3, 4, 5};
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    REQUIRE(PhOnlineJitCreateTable32Ex(Context, PhOnlineJitHashMultiplyShiftRX,
                                      Keys, 5, Pilot, &Table) == 0);
    char *Text = nullptr;
    REQUIRE(PhOnlineJitGetCudaPtxSupportedFlags() ==
            (Bake | Check | Stream | Omit | Parameterized | Direct));
    REQUIRE(PhOnlineJitGetCudaPtxEx(nullptr, nullptr, &Text, nullptr) < 0);
    REQUIRE(PhOnlineJitGetCudaPtxEx(Table, nullptr, nullptr, nullptr) < 0);
    REQUIRE(PhOnlineJitGetCudaPtxEx(Table, nullptr, &Text, nullptr) == 0);
    PhOnlineJitFreeCudaPtx(Text);
    PhOnlineJitFreeCudaPtx(nullptr);

    Options Settings{};
    auto Reject = [&]() {
        Text = nullptr;
        REQUIRE(PhOnlineJitGetCudaPtxEx(Table, &Settings, &Text, nullptr) ==
                PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT);
        REQUIRE(!Text);
    };
    Reject();
    Settings.SizeOfStruct = sizeof(Settings);
    auto Default = Emit(Table, nullptr);
    REQUIRE(Default == Emit(Table, &Settings));
    REQUIRE(Default.find(".target sm_80") != std::string::npos);
    REQUIRE(Default.find("ph_index_kernel") != std::string::npos);
    REQUIRE(Default.find("ph_index_smem_kernel") != std::string::npos);
    REQUIRE(Default.find("%dynamic_smem_size") != std::string::npos);
    REQUIRE(Default.find("cp.async") != std::string::npos);

    Settings.SizeOfStruct += 8;
    REQUIRE(Default == Emit(Table, &Settings));
    Settings.SizeOfStruct = sizeof(Settings);
    Settings.ItemsPerThread = 3;
    Reject();
    Settings.ItemsPerThread = 0x10001u;
    Reject();
    Settings.ItemsPerThread = 8;
    Settings.Flags = 0x80000000u;
    Reject();
    Settings.Flags = Bake | Check;
    Reject();
    Settings.TableDataDeviceVa = 0x1234567800000000ULL;
    Reject();
    Settings.OrderedKeysDeviceVa = 0x8765432100000001ULL;
    Reject();
    Settings.OrderedKeysDeviceVa--;
    Settings.SymbolPrefix = "";
    Reject();
    Settings.SymbolPrefix = "1prefix";
    Reject();
    Settings.SymbolPrefix = "bad;ret";
    Reject();
    std::string TooLong(129, 'a');
    Settings.SymbolPrefix = TooLong.c_str();
    Reject();
    Settings.SymbolPrefix = "ph_dim0";
    Settings.TargetSmMajor = 7;
    Settings.TargetSmMinor = 10;
    Reject();
    Settings.TargetSmMinor = 5;
    Settings.Flags |= Stream;
    auto Sync = Emit(Table, &Settings);
    REQUIRE(Sync.find(".target sm_75") != std::string::npos);
    REQUIRE(Sync.find("cp.async") == std::string::npos);
    REQUIRE(Sync.find("ld.global.cs") != std::string::npos);
    REQUIRE(Sync.find("st.global.cs") != std::string::npos);

    Settings.Flags = Bake | Check | Omit;
    auto Fragment = Emit(Table, &Settings);
    REQUIRE(Fragment.find(".version") == std::string::npos);
    REQUIRE(Fragment.find(".entry") == std::string::npos);
    REQUIRE(Fragment.find(".func") != std::string::npos);
    REQUIRE(Fragment.find("ph_dim0_lookup") != std::string::npos);
    REQUIRE(Fragment.find("TableData") == std::string::npos);
    REQUIRE(Fragment.find("OrderedKeys") == std::string::npos);
    REQUIRE(Fragment.find("0x1234567800000000") != std::string::npos);
    REQUIRE(Fragment.find("0x8765432100000000") != std::string::npos);
    Settings.Flags = Bake | Parameterized;
    Reject();
    Settings.Flags = Omit | Parameterized;
    Reject();
    Settings.Flags = Omit | Direct;
    Reject();
    Settings.Flags = Bake | Direct;
    auto DirectPtx = Emit(Table, &Settings);
    REQUIRE(DirectPtx.find("ph_dim0_index_kernel") != std::string::npos);
    REQUIRE(DirectPtx.find("_index_smem_kernel") == std::string::npos);
    REQUIRE(DirectPtx.find(".shared") == std::string::npos);
    PhOnlineJitReleaseTable(Table);
}

using ImageShape = std::array<uint32_t, 7>;

struct Image {
    ImageShape Shape{};
    uint32_t Flags = 0;
#ifdef PH_TEST_CUDA_PTX
    CUmodule Module = nullptr;
#endif
};

using Variants = std::array<const Image *, 4>;
int Major = 8;

#ifdef PH_TEST_CUDA_PTX

// Keep the CPU test runnable on toolkit-only machines without a driver.
template<typename Function>
Function
Driver(const char *Name)
{
    void *Address = nullptr;
#if CUDART_VERSION >= 12050
    REQUIRE(cudaGetDriverEntryPointByVersion(Name, &Address, 11030,
                                            cudaEnableDefault) == cudaSuccess);
#else
    REQUIRE(cudaGetDriverEntryPoint(Name, &Address, cudaEnableDefault) ==
            cudaSuccess);
#endif
    REQUIRE(Address);
    return reinterpret_cast<Function>(Address);
}

int DefaultShared, MaxShared;

CUmodule
Load(const std::string &Ptx)
{
    static auto LoadData = Driver<decltype(&cuModuleLoadDataEx)>(
        "cuModuleLoadDataEx");
    CUmodule Module = nullptr;
    char Log[2048]{};
    CUjit_option Keys[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void *Values[] = {Log, reinterpret_cast<void *>(sizeof(Log))};
    auto Result = LoadData(&Module, Ptx.c_str(), 2, Keys, Values);
    if (Result != CUDA_SUCCESS) {
        std::fprintf(stderr, "[%s] PTX load error %d: %s\n%s\n",
                     Label.c_str(), int(Result), Log, Ptx.c_str());
        std::exit(1);
    }
    return Module;
}

void
Launch(CUmodule Module, const char *Name, unsigned Blocks, unsigned Threads,
       unsigned Shared, void **Arguments)
{
    static auto Get = Driver<decltype(&cuModuleGetFunction)>("cuModuleGetFunction");
    static auto Set = Driver<decltype(&cuFuncSetAttribute)>("cuFuncSetAttribute");
    static auto Run = Driver<decltype(&cuLaunchKernel)>("cuLaunchKernel");
    CUfunction Function = nullptr;
    REQUIRE(Get(&Function, Module, Name) == CUDA_SUCCESS);
    if (Shared > unsigned(DefaultShared)) {
        REQUIRE(Set(Function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    int(Shared)) == CUDA_SUCCESS);
    }
    REQUIRE(Run(Function, Blocks, 1, 1, Threads, 1, 1, Shared, nullptr,
                Arguments, nullptr) == CUDA_SUCCESS);
}

void
Unload(CUmodule Module)
{
    static auto Free = Driver<decltype(&cuModuleUnload)>("cuModuleUnload");
    REQUIRE(Free(Module) == CUDA_SUCCESS);
}

void *
Upload(const void *Source, size_t Bytes)
{
    void *Device = nullptr;
    REQUIRE(cudaMalloc(&Device, Bytes) == cudaSuccess);
    if (Source) {
        REQUIRE(cudaMemcpy(Device, Source, Bytes, cudaMemcpyHostToDevice) ==
                cudaSuccess);
    }
    return Device;
}

void *
UploadTable(PH_ONLINE_JIT_TABLE *Table)
{
    void *Data = nullptr;
    size_t Bytes = 0;
    REQUIRE(PhOnlineJitGetCudaTableData(Table, &Data, &Bytes, nullptr, nullptr) == 0);
    void *Device = Upload(Data, Bytes);
    PhOnlineJitFreeCudaTableData(Data);
    return Device;
}

void
TestFusion(PH_ONLINE_JIT_CONTEXT *Context)
{
    Label = "stitched PTX";
    const uint32_t Keys[] = {1, 2, 3, 4, 5};
    const uint64_t Full[] = {1, 2, 3, 4, 0x8000000000000005ULL};
    PH_ONLINE_JIT_TABLE *A = nullptr, *B = nullptr;
    REQUIRE(PhOnlineJitCreateTable32(Context, PhOnlineJitHashMultiplyShiftRX,
                                     Keys, 5, &A) == 0);
    REQUIRE(PhOnlineJitCreateTable64Ex(Context, PhOnlineJitHashMultiplyShiftRX,
                                      Full, 5, Pilot, &B) == 0);
    uint32_t First, Second, Actual[2];
    REQUIRE(PhOnlineJitIndex32(A, Keys[3], &First) == 0);
    REQUIRE(PhOnlineJitIndex64(B, Full[4], &Second) == 0);
    void *DataA = UploadTable(A);
    void *DataB = UploadTable(B);
    void *Out = Upload(nullptr, sizeof(Actual));

    Options Settings{};
    Settings.SizeOfStruct = sizeof(Settings);
    Settings.TargetSmMajor = Major >= 8 ? 8 : 7;
    Settings.Flags = Omit;
    Settings.SymbolPrefix = "dim0";
    std::string Ptx = ".version 7.0\n.target sm_" +
        std::to_string(Settings.TargetSmMajor * 10) + "\n.address_size 64\n";
    Ptx += Emit(A, &Settings);
    Settings.SymbolPrefix = "dim1";
    Settings.Flags |= Bake;
    Settings.TableDataDeviceVa = reinterpret_cast<uintptr_t>(DataB);
    Ptx += Emit(B, &Settings);
    Ptx += R"(
.visible .entry fused(.param .b64 Data, .param .b64 Out)
{
    .reg .b64 ptr, dst;
    .reg .b32 x, y;
    ld.param.b64 ptr, [Data];
    ld.param.b64 dst, [Out];
    {
        .param .b32 key;
        .param .b32 result;
        .param .b64 table;
        st.param.b32 [key], 4;
        st.param.b64 [table], ptr;
        call.uni (result), dim0_lookup, (key, table);
        ld.param.b32 x, [result];
    }
    {
        .param .b64 key;
        .param .b32 result;
        st.param.b64 [key], 0x8000000000000005;
        call.uni (result), dim1_lookup, (key);
        ld.param.b32 y, [result];
    }
    st.global.v2.b32 [dst], {x,y};
    ret;
}
)";
    PhOnlineJitReleaseTable(A);
    PhOnlineJitReleaseTable(B);
    auto Module = Load(Ptx);
    void *Arguments[] = {&DataA, &Out};
    Launch(Module, "fused", 1, 1, 0, Arguments);
    REQUIRE(cudaMemcpy(Actual, Out, sizeof(Actual), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    REQUIRE(Actual[0] == First && Actual[1] == Second);
    Unload(Module);
    REQUIRE(cudaFree(DataA) == cudaSuccess);
    REQUIRE(cudaFree(DataB) == cudaSuccess);
    REQUIRE(cudaFree(Out) == cudaSuccess);
}

template<typename Key>
void
VerifyGpu(PH_ONLINE_JIT_TABLE *Table, Descriptor &D,
          std::vector<Key> Probes, Key Miss, const Variants &Images)
{
    const size_t Members = Probes.size();
    std::vector<uint32_t> Expected(Members);
    if constexpr (sizeof(Key) == 4) {
        REQUIRE(PhOnlineJitIndex32Batch(Table, Probes.data(), Members,
                                        Expected.data()) == 0);
    } else {
        REQUIRE(PhOnlineJitIndex64Batch(Table, Probes.data(), Members,
                                        Expected.data()) == 0);
    }

    // Build the membership column from the CPU permutation. Never call
    // the unchecked index API on nonmembers. Zero is absent in all cases.
    std::vector<Key> Ordered(Members);
    for (size_t Index = 0; Index < Members; ++Index) {
        auto Slot = Expected[Index];
        REQUIRE(Slot < Members && !Ordered[Slot]);
        Ordered[Slot] = Probes[Index];
    }
    Probes.push_back(0);
    Probes.push_back(Miss);
    const auto Bytes = Probes.size() * sizeof(uint32_t);
    std::vector<uint32_t> Actual(Probes.size());
    void *Data = UploadTable(Table);
    void *Input = Upload(Probes.data(), Probes.size() * sizeof(Key));
    void *Column = Upload(Ordered.data(), Members * sizeof(Key));
    auto *Out = static_cast<uint32_t *>(Upload(nullptr, Bytes));
    const auto Shared = unsigned((D.TableDataSizeInBytes + 7) & ~uint64_t(7));
    bool Fits = Shared <= unsigned(MaxShared);
    const auto Case = Label;
    size_t Variant = 0;
    for (auto Membership : {0u, Check}) {
        if (Membership) {
            Expected.resize(Probes.size(), UINT32_MAX);
        }
        VerifyAot(D, Data, Input, Membership ? Column : nullptr, Out,
                  Expected, Fits, Case.c_str());

        for (bool Alternate : {false, true}) {
            const Image *Cached = Images[Variant++];
            auto Baked = !Cached && Alternate ? Bake : 0u;
            Options Settings{};
            Settings.SizeOfStruct = sizeof(Settings);
            Settings.TargetSmMajor = Major >= 8 ? 8 : 7;
            if (!Membership && !Baked && Major >= 8) {
                // Exercise synchronous staging on newer devices too.
                Settings.TargetSmMajor = 7;
                Settings.TargetSmMinor = 5;
            }
            Settings.ItemsPerThread = (Membership ? 2u : 1u) * (Baked ? 4u : 1u);
            Settings.Flags = Membership | Baked;
            if (bool(Baked) != bool(Membership)) {
                Settings.Flags |= Stream;
            }
            if (Baked) {
                Settings.TableDataDeviceVa = reinterpret_cast<uintptr_t>(Data);
                if (Membership) {
                    Settings.OrderedKeysDeviceVa = reinterpret_cast<uintptr_t>(Column);
                }
            }
            Label = Case + " variant=" + std::to_string(Variant);
            auto Module = Cached ? Cached->Module : Load(Emit(Table, &Settings));
            uint64_t Count = Expected.size();
            void *Arguments[] = {&Input, &Out, &Count,
                                 Baked ? nullptr : &Data,
                                 Baked || !Membership ? nullptr : &Column,
                                 nullptr};
            if (Cached) {
                Arguments[Membership ? 5 : 4] = &D;
            }
            auto Run = [&](const char *Name, unsigned Allocation, bool Guard) {
                REQUIRE(cudaMemset(Out, 0xa5, Bytes) == cudaSuccess);
                // An odd CTA and undersubscribed grid force partial warps,
                // a second grid stride and a partial tile even at 8 items.
                Launch(Module, Name, 2, 65, Allocation, Arguments);
                REQUIRE(cudaMemcpy(Actual.data(), Out, Bytes,
                                   cudaMemcpyDeviceToHost) == cudaSuccess);
                for (size_t Index = 0; Index < Actual.size(); ++Index) {
                    auto Want = Index >= Count ? 0xa5a5a5a5u :
                                Guard ? UINT32_MAX : Expected[Index];
                    if (Actual[Index] != Want) {
                        std::fprintf(stderr,
                                     "[%s] %s shared=%u index=%zu: got %u expected %u\n",
                                     Label.c_str(), Name, Allocation, Index,
                                     Actual[Index], Want);
                        std::exit(1);
                    }
                }
            };
            Run("ph_index_kernel", 0, false);
            if (!Cached || !(Cached->Flags & Direct)) {
                if (Fits) {
                    Run("ph_index_smem_kernel", Shared, false);
                }
                Run("ph_index_smem_kernel", 0, true);
            }
            Count = 0;
            Run("ph_index_kernel", 0, false);
            if (!Cached) {
                Unload(Module);
            }
        }
    }
    REQUIRE(cudaFree(Data) == cudaSuccess);
    REQUIRE(cudaFree(Input) == cudaSuccess);
    REQUIRE(cudaFree(Column) == cudaSuccess);
    REQUIRE(cudaFree(Out) == cudaSuccess);
}

#endif // PH_TEST_CUDA_PTX

// Use the PTX bytes as the cache key. A second index independently checks
// which tables must share code. The first table per shape is CPU-solved in
// both the offline generator and the driver test, so numbering is stable.
struct ReuseCache {
    std::string Directory;
    std::map<std::string, Image> Images;
    std::map<ImageShape, const Image *> Shapes;

    const Image *
    Get(PH_ONLINE_JIT_TABLE *Table, const Options &Settings,
        const ImageShape &Shape, bool Gpu)
    {
        auto Text = Emit(Table, &Settings);
        bool Shared = !(Settings.Flags & Direct);
        REQUIRE((Text.find("_index_smem_kernel") != std::string::npos) == Shared);
        REQUIRE((Text.find("%dynamic_smem_size") != std::string::npos) == Shared);
        auto [Entry, New] = Images.try_emplace(Text);
        auto &Item = Entry->second;
        if (New) {
            Item.Shape = Shape;
            Item.Flags = Settings.Flags;
            auto Base = Directory + "/" + std::to_string(Images.size());
            if (!Directory.empty() && !Gpu) {
                std::ofstream Output(Base + ".ptx", std::ios::binary);
                Output << Text;
                Output.close();
                REQUIRE(Output);
            }
#ifdef PH_TEST_CUDA_PTX
            if (Gpu) {
                if (!Directory.empty()) {
                    auto Read = [](const std::string &Path) {
                        std::ifstream Input(Path, std::ios::binary);
                        REQUIRE(Input);
                        return std::string(std::istreambuf_iterator<char>(Input), {});
                    };
                    REQUIRE(Read(Base + ".ptx") == Text);
                    Text = Read(Base + ".cubin");
                    REQUIRE(Text.compare(0, 4, "\177ELF") == 0);
                }
                Item.Module = Load(Text);
            }
#endif
        }
        REQUIRE(Item.Shape == Shape);
        REQUIRE(Shapes.emplace(Shape, &Item).first->second == &Item);
        return &Item;
    }

    Variants
    Prepare(PH_ONLINE_JIT_TABLE *Table, const Descriptor &D, bool Gpu)
    {
        // Plain and bipartite And differ only in SecondOffset. All
        // bitmaps with more than four runs use the same prefix plan.
        Variants Result{};
        unsigned Index = 0;
        for (auto Membership : {0u, Check}) {
            for (auto DirectOnly : {0u, Direct}) {
                Options Settings{};
                Settings.SizeOfStruct = sizeof(Settings);
                Settings.TargetSmMajor = Major >= 8 ? 8 : 7;
                Settings.ItemsPerThread = 1u << Index;
                Settings.Flags = Parameterized | Membership | DirectOnly;
                if (Membership) {
                    Settings.Flags |= Stream;
                }
                ImageShape Shape = {
                    D.Info.OriginalKeySizeInBytes,
                    D.Info.AssignedElementSizeInBytes,
                    D.Info.HashFunctionId,
                    D.Flags & (Pilot | Fast),
                    D.RunCount > 4 ? 5u : D.RunCount,
                    D.NumParts > 1,
                    Settings.Flags
                };
                Result[Index] = Get(Table, Settings, Shape, Gpu);
                ++Index;
            }
        }
        return Result;
    }

    void
    Finish()
    {
        std::printf("%zu distinct parameterized images\n", Images.size());
#ifdef PH_TEST_CUDA_PTX
        for (auto &Entry : Images) {
            if (Entry.second.Module) {
                Unload(Entry.second.Module);
            }
        }
#endif
    }
};

template<typename Key>
void
TestTable(PH_ONLINE_JIT_CONTEXT *Context, PH_ONLINE_JIT_HASH_FUNCTION Hash,
          uint32_t Flags, const std::vector<Key> &Keys, unsigned Runs, bool Gpu,
          ReuseCache *Cache = nullptr)
{
    Label = "hash=" + std::to_string(Hash) + " flags=" + std::to_string(Flags) +
            " width=" + std::to_string(sizeof(Key)) + " runs=" +
            std::to_string(Runs) + " count=" + std::to_string(Keys.size());
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    if constexpr (sizeof(Key) == 4) {
        REQUIRE(PhOnlineJitCreateTable32Ex(Context, Hash, Keys.data(), Keys.size(),
                                           Flags, &Table) == 0);
    } else {
        REQUIRE(PhOnlineJitCreateTable64Ex(Context, Hash, Keys.data(), Keys.size(),
                                           Flags, &Table) == 0);
    }
    Descriptor D{};
    D.SizeOfStruct = sizeof(D);
    REQUIRE(PhOnlineJitGetCudaTableDescriptor(Table, &D) == 0);
    REQUIRE(D.Info.OriginalKeySizeInBytes == sizeof(Key));
    REQUIRE(D.RunCount == Runs);
    auto Ptx = Emit(Table, nullptr);
    if (Flags & Pilot) {
        REQUIRE((D.NumParts > 1) == (Keys.size() >= 262144));
        REQUIRE(Ptx.find("ld.global.nc.u8") != std::string::npos);
        REQUIRE(Ptx.find("ld.shared.u8") != std::string::npos);
        REQUIRE(Ptx.find("mul.hi.u64") != std::string::npos);
        REQUIRE((Ptx.find("%part") != std::string::npos) == (D.NumParts > 1));
    } else {
        REQUIRE(D.Info.HashFunctionId == uint32_t(Hash));
        REQUIRE(bool(D.Flags & Fast) == bool(Flags & Fast));
        REQUIRE(bool(D.SecondOffset) ==
                bool(Flags & (Fast | PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE)));
        REQUIRE(D.Info.AssignedElementSizeInBytes == (Flags & Wide ? 4u : 2u));
        REQUIRE(Ptx.find(Flags & Wide ? "ld.global.nc.u32" : "ld.global.nc.u16") !=
                std::string::npos);
        if (Runs == 8) {
            REQUIRE(Ptx.find("bfe.u64") != std::string::npos);
        } else if (Runs > 8) {
            REQUIRE(Ptx.find("bfe.u64") == std::string::npos);
        }
        if (Flags & Fast) {
            REQUIRE(Ptx.find("mul.hi.u32") != std::string::npos);
        }
    }
    Variants Images{};
    if (Cache) {
        Images = Cache->Prepare(Table, D, Gpu);
    }
#ifdef PH_TEST_CUDA_PTX
    if (Gpu) {
        // For downsized keys, change a discarded bit. Membership must
        // reject the alias even though it hashes to the same slot.
        auto Unused = ~D.Info.DownsizeBitmap;
        Key Miss = Runs ? Key(Keys[0] ^ (Unused & (~Unused + 1))) :
                          Keys[0] * Key(Keys.size() + 1);
        VerifyGpu(Table, D, Keys, Miss, Images);
    }
#else
    (void)Images;
#endif
    PhOnlineJitReleaseTable(Table);
}

void
TestMatrix(PH_ONLINE_JIT_CONTEXT *Context, bool Gpu, ReuseCache *Cache,
           bool Second = false)
{
    // Rebuild every shape with new seeds, dimensions and bit positions.
    // The second GPU pass also switches the CHM solver from CPU to CUDA.
    if (Second) {
        REQUIRE(PhOnlineJitSetDeterministicRngSeed(
            Context, 0x3187bce5490216dfULL, 1) == 0);
    }
    std::vector<uint32_t> Keys;
    std::vector<uint64_t> TwoRuns, FourRuns;
    std::vector<uint64_t> Runs, Scattered;
    const unsigned Size = Second ? 521u : 1049u;
    for (uint32_t Index = 1; Index <= Size; ++Index) {
        uint32_t Value = Index * 2654435761u;
        uint64_t Groups = 0, Bits = 0;
        for (unsigned Bit = 0; Bit < 32; ++Bit) {
            auto Mask = uint64_t((Value >> Bit) & 1u);
            Groups |= Mask << ((Bit / 4) * 8 + (Bit % 4) + (Bit >= 28 ? 4 : 0));
            Bits |= Mask << (2 * Bit + 1);
        }
        Keys.push_back(Value);
        auto Two = (uint64_t(Value & 0xffff0000u) << 16) | (Value & 0xffffu);
        auto Four = (uint64_t(Value & 0xff000000u) << 24) |
                    (uint64_t(Value & 0x00ff0000u) << 16) |
                    (uint64_t(Value & 0x0000ff00u) << 8) | (Value & 0xffu);
        TwoRuns.push_back(Two << (Second ? 16 : 0));
        FourRuns.push_back(Four << (Second ? 8 : 0));
        Runs.push_back(Groups);
        Scattered.push_back(Bits);
    }

    for (auto Solve : {0u, GpuSolve}) {
        if ((Solve && !Gpu) || (Gpu && Cache && bool(Solve) != Second)) {
            continue;
        }
        for (auto Hash : {PhOnlineJitHashMultiplyShiftR,
                          PhOnlineJitHashMultiplyShiftRX,
                          PhOnlineJitHashMulshrolate2RX,
                          PhOnlineJitHashMulshrolate4RX,
                          PhOnlineJitHashXorShiftMultiplyRX,
                          PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
            for (auto Mode : {0u, PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE, Fast}) {
                for (auto Width : {0u, Wide}) {
                    auto Flags = Solve | Mode | Width;
                    TestTable(Context, Hash, Flags, Keys, 0, Gpu, Cache);
                    if (Cache) {
                        TestTable(Context, Hash, Flags, TwoRuns, 2, Gpu, Cache);
                        TestTable(Context, Hash, Flags, FourRuns, 4, Gpu, Cache);
                    }
                    if (!Cache || !Second) {
                        TestTable(Context, Hash, Flags, Runs, 8, Gpu, Cache);
                    }
                    if (!Cache || Second) {
                        TestTable(Context, Hash, Flags, Scattered, 32, Gpu, Cache);
                    }
                }
            }
        }
    }

    std::vector<uint64_t> Full;
    for (auto Count : {Size, Second ? 294913u : 262145u}) {
        Keys.clear();
        Full.clear();
        for (uint32_t Index = 1; Index <= Count; ++Index) {
            Keys.push_back(Index * 2654435761u);
            Full.push_back(Index * 0x9e3779b97f4a7c15ULL);
        }
        TestTable(Context, PhOnlineJitHashMultiplyShiftRX, Pilot, Keys, 0, Gpu, Cache);
        TestTable(Context, PhOnlineJitHashMultiplyShiftRX, Pilot, Full, 0, Gpu, Cache);
    }
}

} // namespace

int
main(int Argc, char **Argv)
{
    const std::string Mode = Argc > 1 ? Argv[1] : "";
    bool Generate = Mode == "--emit-reuse" && (Argc == 3 || Argc == 4);
    bool Cubin = Mode == "--gpu-cubin" && Argc == 3;
    bool Gpu = Cubin || (Argc == 2 && (Mode == "--gpu" ||
                         Mode == "--gpu-reuse" || Mode == "--gpu-arch"));
    REQUIRE(Argc == 1 || Gpu || Generate);
    if (Argc == 4) {
        REQUIRE(std::strcmp(Argv[3], "--sm70") == 0);
        Major = 7;
    }
#ifdef PH_TEST_CUDA_PTX
    int Ordinal = 0;
    if (Gpu) {
        int Result = SelectChm02TestDevice(1, &Ordinal);
        if (Result) {
            return Result;
        }
        REQUIRE(cudaSetDevice(Ordinal) == cudaSuccess);
        // Older runtimes can defer context creation until the first
        // allocation. The reuse tests load driver modules before then.
        REQUIRE(cudaFree(nullptr) == cudaSuccess);
        REQUIRE(cudaDeviceGetAttribute(&Major, cudaDevAttrComputeCapabilityMajor,
                                       Ordinal) == cudaSuccess);
        if (Mode == "--gpu-arch") {
            int Minor = 0;
            REQUIRE(cudaDeviceGetAttribute(&Minor, cudaDevAttrComputeCapabilityMinor,
                                           Ordinal) == cudaSuccess);
            std::printf("sm_%d%d\n", Major, Minor);
            return 0;
        }
        REQUIRE(cudaDeviceGetAttribute(&DefaultShared, cudaDevAttrMaxSharedMemoryPerBlock,
                                       Ordinal) == cudaSuccess);
        REQUIRE(cudaDeviceGetAttribute(&MaxShared, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                       Ordinal) == cudaSuccess);
    }
#else
    REQUIRE(!Gpu);
#endif
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    REQUIRE(PhOnlineJitOpen(&Context) == 0);
    REQUIRE(PhOnlineJitSetMaxConcurrency(Context, 1) == 0);
    REQUIRE(PhOnlineJitSetDeterministicRngSeed(Context, 0x2019090319811024ULL, 1) == 0);
    TestOptions(Context);
#ifdef PH_TEST_CUDA_PTX
    if (Gpu) {
        REQUIRE(PhOnlineJitSetCudaSolveOptions(Context, Ordinal, 1,
                    PH_ONLINE_JIT_CUDA_DEFAULT_ATTEMPTS_BEFORE_RESIZE) == 0);
        if (Mode == "--gpu") {
            TestFusion(Context);
        }
    }
#endif
    if (Mode == "--gpu") {
        TestMatrix(Context, true, nullptr);
    } else {
        ReuseCache Cache;
        if (Generate || Cubin) {
            Cache.Directory = Argv[2];
            REQUIRE(!Cache.Directory.empty());
        }
        TestMatrix(Context, Gpu, &Cache);
        auto Count = Cache.Images.size();
        TestMatrix(Context, Gpu, &Cache, true);
        REQUIRE(Cache.Images.size() == Count);
        Cache.Finish();
    }
    PhOnlineJitClose(Context);
    std::puts(Gpu ? "PTX, AOT and CPU checks passed" : "PTX emission checks passed");
    return 0;
}
