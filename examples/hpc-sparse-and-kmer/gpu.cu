// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "bench.hpp"
#include <PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh>
#include <cuda_runtime.h>
#include <cstring>
#include <memory>
#ifdef WITH_CUCO
#include <cuco/static_map.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#endif

namespace hpc {

namespace ph = perfecthash::cuda;
using Index = ph::static_mphf_ref<Key>;
constexpr Row Block = 256;

void Cuda(cudaError_t Status)
{
    if (Status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(Status));
    }
}

void Sync()
{
    Cuda(cudaGetLastError());
    Cuda(cudaDeviceSynchronize());
}

template<class T>
struct Buffer {
    T *Data = nullptr;
    Buffer(const Buffer &) = delete;
    explicit Buffer(size_t N)
    {
        if (N) {
            Cuda(cudaMalloc(&Data, sizeof(T)*N));
        }
    }

    explicit Buffer(const std::vector<T> &V) : Buffer(V.size())
    {
        Cuda(cudaMemcpy(Data, V.data(), V.size()*sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> Read(size_t Count) const
    {
        std::vector<T> Host(Count);
        Cuda(cudaMemcpy(Host.data(), Data, sizeof(T)*Count, cudaMemcpyDeviceToHost));
        return Host;
    }

    ~Buffer() { cudaFree(Data); }
};

struct Binary {
    const Row *Starts, *Columns;

    __device__ Row operator()(Key K) const
    {
        const Row R = K >> 32;
        Row L = Starts[R];
        const Row End = Starts[R+1];
        Row H = End;
        while (L < H) {
            const Row M = L + (H-L)/2;
            if (Columns[M] < Row(K)) {
                L = M+1;
            } else {
                H = M;
            }
        }
        return L < End && Columns[L] == Row(K) ? L : Miss;
    }
};

struct Ell {
    const Row *Starts, *Padded;
    Row Width;

    __device__ Row operator()(Key K) const
    {
        const Row R = K >> 32;
        for (Row I = 0; I < Width; ++I) {
            if (Padded[size_t(R)*Width + I] == Row(K)) {
                return Starts[R]+I;
            }
        }
        return Miss;
    }
};

struct Direct {
    ph::DESCRIPTOR D;
    const Row *Assigned;

    __device__ Row operator()(Key K) const
    {
        const Row Input = D.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS ?
            ph::detail::Downsize<PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS>(D,K) :
            ph::detail::Downsize<PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX>(D,K);
        const auto V = ph::detail::Vertices<PhOnlineJitHashMultiplyXorShiftMultiplyRX,
                                           false>(D,Input);
        return (Assigned[V.x] + Assigned[V.y]) & D.Info.IndexMask;
    }
};

struct Pilot {
    Index Slots;
    const Row *Rows;
    const Key *Ordered;

    __device__ Row operator()(Key K) const
    {
        const Row Slot = Slots.lookup(K);
        if (Slot >= Slots.Count || (Ordered && Ordered[Slot] != K)) {
            return Miss;
        }
        return Rows ? Rows[Slot] : Slot;
    }
};

struct Packed {
    Index Slots;
    const ulonglong2 *Entries;

    __device__ Row operator()(Key K) const
    {
        const Row Slot = Slots.lookup(K);
        if (Slot >= Slots.Count) {
            return Miss;
        }
        const auto E = Entries[Slot];
        return E.x == K ? Row(E.y) : Miss;
    }
};

__global__ void Pack(Index Slots, const Key *Keys, Row N, Row *Rows,
                     Key *Ordered, ulonglong2 *Entries)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < N) {
        const Key K = Keys[I];
        const Row Slot = Slots.lookup(K);
        if (Entries) {
            Entries[Slot] = {K,I};
        } else {
            Rows[Slot] = I;
            if (Ordered) {
                Ordered[Slot] = K;
            }
        }
    }
}

#ifdef WITH_CUCO
struct Input {
    const Key *Keys;
    __device__ cuco::pair<Key,Row> operator()(Row I) const
    {
        return {Keys[I], I};
    }
};

template<class Ref>
struct Cuco {
    Ref Map;

    __device__ Row operator()(Key K) const
    {
        const auto It = Map.find(K);
        return It == Map.end() ? Miss : It->second;
    }
};
#endif

// Report the capability of the selected image, including PTX fallback.
__device__ __constant__ int HasMatch =
#if __CUDA_ARCH__ >= 700
    1;
#else
    0;
#endif

template<bool Assembly, bool Group, class Resolve>
__global__ void Probe(Resolve Lookup, const Key *Probes, Row Q, Row *Out, Row N)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    const Row Id = I < Q ? Lookup(Probes[I]) : Miss;
    if constexpr (!Assembly) {
        if (I < Q) {
            Out[I] = Id;
        }
    } else if constexpr (Group) {
#if __CUDA_ARCH__ >= 700
        // Blocks contain whole warps. Tail lanes match the sentinel
        // and participate in the vote without contributing an update.
        static_assert(Block % 32 == 0);
        const unsigned Peers = __match_any_sync(0xffffffffu, Id);
        if (Id < N && int(threadIdx.x % 32) == __ffs(Peers)-1) {
            atomicAdd(Out+Id, __popc(Peers));
        }
#endif
    } else if (Id < N) {
        atomicAdd(Out+Id, 1u);
    }
}

__global__ void Cached(const Row *Scatter, Row Q, Row *Out, Row N)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < Q && Scatter[I] < N) {
        atomicAdd(Out+Scatter[I], 1u);
    }
}

inline Row Blocks(Row Count) { return (Count + Block-1) / Block; }

struct Device {
    const Run &B;
    const Workload &W;
    Row N, Q;
    Buffer<Key> Keys, Probes;
    Buffer<Row> Out;

    explicit Device(const Run &Test)
        : B(Test), W(B.W), N(W.Keys.size()), Q(W.Probes.size()),
          Keys(W.Keys), Probes(W.Probes), Out(W.Assembly ? N : std::max(N,Q))
    {
        // Exclude completion of pageable uploads from the first build timer.
        Sync();
    }

    void Validate() const
    {
        Require(Out.Read(W.Expected.size()) == W.Expected, "device output mismatch");
    }

    template<class Resolve>
    void Compare(Sample S, Resolve Lookup, bool Aggregate = false)
    {
        Probe<false,false><<<Blocks(N),Block>>>(Lookup, Keys.Data, N, Out.Data, N);
        Sync();
        {
            const auto Values = Out.Read(N);
            for (Row I = 0; I < N; ++I) {
                Require(Values[I] == I, "incorrect device build row");
            }
        }
        const auto Pass = [&](bool Group) {
            if (W.Assembly) {
                Cuda(cudaMemset(Out.Data, 0, size_t(N)*4));
                if (Group) {
                    Probe<true,true><<<Blocks(Q),Block>>>(Lookup, Probes.Data, Q, Out.Data, N);
                } else {
                    Probe<true,false><<<Blocks(Q),Block>>>(Lookup, Probes.Data, Q, Out.Data, N);
                }
            } else {
                Probe<false,false><<<Blocks(Q),Block>>>(Lookup, Probes.Data, Q, Out.Data, N);
            }
            Sync();
        };
        B.Measure(S, [&] { Pass(false); }, [&] { Validate(); });
        if (Aggregate) {
            int Supported = 0;
            Cuda(cudaMemcpyFromSymbol(&Supported, HasMatch, sizeof(Supported)));
            if (Supported) {
                S.Method += "-warp";
                B.Measure(S, [&] { Pass(true); }, [&] { Validate(); });
            }
        }
    }

    void Sparse()
    {
        Buffer<Row> Starts(W.Starts), Columns(W.Columns);
        const Binary Csr{Starts.Data, Columns.Data};
        const size_t Payload = W.Assembly ? size_t(N)*4 : 0;
        const size_t Directory = 4*W.Starts.size();
        Compare({"csr-gpu", W.Assembly ? "assembly" : "checked",
                 Directory + 4*size_t(N), 0, Payload}, Csr);
        if (!W.Assembly) {
            return;
        }
        {
            Timer T;
            Buffer<Row> Scatter(Q);
            Probe<false,false><<<Blocks(Q),Block>>>(Csr, Probes.Data, Q, Scatter.Data, N);
            Sync();
            const auto Setup = T.Ns();
            B.Measure({"scatter-gpu", "assembly", size_t(Q)*4, 0,
                       Payload, Setup, Setup}, [&] {
                Cuda(cudaMemset(Out.Data, 0, Payload));
                Cached<<<Blocks(Q),Block>>>(Scatter.Data, Q, Out.Data, N);
                Sync();
            }, [&] { Validate(); });
        }
        Timer T;
        const Padding Layout(W);
        if (!Layout.Padded.empty()) {
            Buffer<Row> Padded(Layout.Padded);
            // A pageable host copy can return while the device transfer runs.
            Sync();
            const auto Setup = T.Ns();
            Compare({"ell-gpu", "assembly", Directory+4*Layout.Padded.size(), 0, Payload, Setup, Setup},
                    Ell{Starts.Data, Padded.Data, Layout.Width});
        }
    }

    void Chm()
    {
        // Each packed coordinate contributes at most two contiguous
        // 16-bit fields for square patterns with at most 65536 nodes.
        if (W.Starts.size() > 65537 || N < 1024) {
            return;
        }
        Timer Start;
        Table T;
        T.Build(W, 1, true);
        const auto Build = Start.Ns();
        ph::DESCRIPTOR D{};
        D.SizeOfStruct = sizeof(D);
        Check(PhOnlineJitGetCudaTableDescriptor(T.Handle, &D));
        PH_ONLINE_JIT_CREATE_FLAGS Expected{};
        Expected.Bipartite = 1;
        Require((D.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS ||
                 D.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX) &&
                D.Info.HashFunctionId == PhOnlineJitHashMultiplyXorShiftMultiplyRX &&
                std::memcmp(&D.Flags, &Expected, sizeof(Expected)) == 0 &&
                D.Info.AssignedElementSizeInBytes == 4 &&
                D.HashAbiVersion == PH_ONLINE_JIT_HASH_ABI_VERSION,
                "unexpected direct descriptor");
        size_t Bytes, Count;
        Row Width;
        void *Data = nullptr;
        Check(PhOnlineJitGetCudaTableData(T.Handle, &Data, &Bytes, &Width, &Count));
        std::unique_ptr<void,decltype(&PhOnlineJitFreeCudaTableData)>
            Host(Data, PhOnlineJitFreeCudaTableData);
        Buffer<Row> Assigned(Count);
        Require(Width == 4 && Bytes == Count*4, "invalid assigned size");
        Cuda(cudaMemcpy(Assigned.Data, Data, Bytes, cudaMemcpyHostToDevice));
        Sync();
        Compare({"chm02", "assembly", Bytes, 0, size_t(N)*4, Start.Ns(), Build},
                Direct{D, Assigned.Data});
    }

    void Compact()
    {
        PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
        Options.SizeOfStruct = sizeof(Options);
        Options.BaseSeed = 23;
        PH_ONLINE_JIT_CUDA_TABLE *Raw = nullptr;
        Timer Start;
        Check(PhOnlineJitCreateTableFromDeviceKeys64Ex(Keys.Data,N,&Options,&Raw));
        const auto Release = [](auto *T) { PhOnlineJitReleaseCudaTable(T,nullptr); };
        std::unique_ptr<PH_ONLINE_JIT_CUDA_TABLE,decltype(Release)> Owner(Raw,Release);
        PH_ONLINE_JIT_CUDA_DEVICE_TABLE Table{};
        Table.SizeOfStruct = sizeof(Table);
        Check(PhOnlineJitGetCudaDeviceTable(Raw,&Table));
        Index Slots;
        Require(Index::make(Slots, Table) && Slots.Count == N,
                "invalid Pilot descriptor");
        Sync();
        const auto Build = Start.Ns();
        const size_t Bytes = Table.Descriptor.TableDataSizeInBytes;
        const Pilot Bare{Slots,nullptr,nullptr};
        Probe<false,false><<<Blocks(N),Block>>>(Bare, Keys.Data, N, Out.Data, N);
        Sync();
        {
            const auto Values = Out.Read(N);
            std::vector<bool> Seen(N);
            for (Row Id : Values) {
                Require(Id < N && !Seen[Id], "invalid device permutation");
                Seen[Id] = true;
            }
            if (!W.Assembly && !W.Misses) {
                B.Measure({"pilot-gpu","index",Bytes,0,0,Build,Build}, [&] {
                    Probe<false,false><<<Blocks(Q),Block>>>(Bare, Probes.Data, Q, Out.Data, N);
                    Sync();
                }, [&] {
                    const auto Result = Out.Read(Q);
                    for (Row I = 0; I < Q; ++I) {
                        Require(Result[I] == Values[W.Expected[I]], "incorrect slot");
                    }
                });
            }
        }
        {
            Timer Layout;
            Buffer<Row> Rows(N);
            Buffer<Key> Ordered(W.Assembly ? 0 : N);
            Pack<<<Blocks(N),Block>>>(Slots, Keys.Data, N, Rows.Data, Ordered.Data, nullptr);
            Sync();
            Compare({"pilot-gpu", W.Assembly ? "assembly" : "checked",
                     Bytes+(W.Assembly ? 4ull*N : 0), W.Assembly ? 0 : 8ull*N,
                     4ull*N, Build+Layout.Ns(), Build},
                    Pilot{Slots,Rows.Data,Ordered.Data}, W.Assembly);
        }
        if (!W.Assembly) {
            Timer Layout;
            Buffer<ulonglong2> Entries(N);
            Pack<<<Blocks(N),Block>>>(Slots, Keys.Data, N, nullptr, nullptr, Entries.Data);
            Sync();
            Compare({"pilot-packed","checked",Bytes+4ull*N,8ull*N,4ull*N,
                     Build+Layout.Ns(),Build}, Packed{Slots,Entries.Data});
        }
        Check(PhOnlineJitReleaseCudaTable(Owner.release(),nullptr));
        Sync();
    }

#ifdef WITH_CUCO
    void Map()
    {
        using PairType = cuco::pair<Key,Row>;
        Timer Start;
        auto Map = cuco::static_map{size_t(N), 0.75, cuco::empty_key{Key(-1)},
                                    cuco::empty_value{Miss}, cuda::std::equal_to<Key>{},
                                    cuco::linear_probing<1,cuco::default_hash_function<Key>>{}};
        const auto First = thrust::make_transform_iterator(
            thrust::make_counting_iterator(Row(0)),Input{Keys.Data});
        Map.insert(First,First+N);
        Sync();
        const auto Setup = Start.Ns();
        const auto Ref = Map.ref(cuco::find);
        const size_t Capacity = Map.capacity();
        // Assembly needs the stored row to route each contribution.
        // Only the CSR counters are application payload in that mode.
        const size_t Padding = Capacity * (sizeof(PairType) - 12);
        const size_t Routing = W.Assembly ? Capacity * 4 : 0;
        Compare({"cuco", W.Assembly ? "assembly" : "checked",
                 Padding + Routing, Capacity * 8,
                 (W.Assembly ? size_t(N) : Capacity) * 4, Setup, Setup},
                Cuco<decltype(Ref)>{Ref});
    }
#endif
};

void Gpu(const Run &B)
{
    Device D(B);
    if (!B.W.Starts.empty()) {
        D.Sparse();
    }
    D.Compact();
#ifdef WITH_CUCO
    D.Map();
#endif
    if (B.W.Assembly) {
        D.Chm();
    }
}

} // namespace hpc
