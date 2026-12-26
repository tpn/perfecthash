/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    packets.cuh

Abstract:

    One host producer and one warp. Publish prepacked requests and exact
    replies with system-scope stores to naturally aligned mapped words.
    Only loads and stores cross the link. No atomic RMW is required.

--*/

#pragma once

#include "pilot.cuh"
#include <cuda/atomic>
#include <chrono>
#include <memory>
#include <new>

namespace hft {

namespace packets {

constexpr unsigned Depth = 64;
constexpr uint64_t Shutdown = UINT64_MAX;
using Clock = std::chrono::steady_clock;
using Word = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>;

__host__ __device__ inline uint64_t Acquire(uint64_t &Value)
{
    return Word(Value).load(cuda::std::memory_order_acquire);
}

__host__ __device__ inline void Publish(uint64_t &Value, uint64_t Data)
{
    Word(Value).store(Data, cuda::std::memory_order_release);
}

struct Packet {
    alignas(64) uint64_t Ready;
    Key Input[32];
    alignas(64) uint64_t Complete;
    unsigned Epoch;
    Book Output[32];
};

struct Ring {
    alignas(64) uint64_t Generation;
    alignas(64) uint64_t Running;
    uint64_t Timeout;
    Packet Slots[Depth];
};

__device__ inline void Reply(Packet &P, unsigned Width, PackedMap Map,
                             unsigned Epoch, uint64_t Sequence)
{
    if (threadIdx.x < Width) {
        Book Id = Miss;
        Map.try_get(P.Input[threadIdx.x], Id);
        P.Output[threadIdx.x] = Id;
    }
    // All result writes happen before lane zero publishes the completion.
    __syncwarp();
    if (threadIdx.x == 0) {
        P.Epoch = Epoch;
        Publish(P.Complete, Sequence);
    }
}

__global__ void Launch(Packet *P, unsigned Width, PackedMap Map, uint64_t Sequence)
{
    Reply(*P, Width, Map, 0, Sequence);
}

__device__ inline uint64_t DeviceNs()
{
    uint64_t Value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(Value));
    return Value;
}

__global__ void Consume(Ring *Queue, unsigned First, unsigned Width,
                        PackedMap A, PackedMap B, bool Watchdog)
{
    const auto Start = DeviceNs();
    if (threadIdx.x == 0) {
        Publish(Queue->Running, 1);
    }
    for (uint64_t I = First; ; ++I) {
        auto &P = Queue->Slots[I % Depth];
        unsigned Epoch = 0;
        if (threadIdx.x == 0) {
            const auto WaitStart = DeviceNs();
            for (;;) {
                const auto Ready = Acquire(P.Ready);
                const auto Now = DeviceNs();
                if (Ready == Shutdown) {
                    Epoch = 2;
                    break;
                }
                // With a watchdog, cap the whole kernel, even with a busy queue.
                if (Watchdog ? Now - Start > 150000000ULL :
                               Now - WaitStart > 3000000000ULL) {
                    Publish(Queue->Timeout, 1);
                    Epoch = 2;
                    break;
                }
                if (Ready == I + 1) {
                    // An already queued packet keeps its original epoch,
                    // even if publication overtook the GPU's first read.
                    const auto Generation = Acquire(Queue->Generation);
                    Epoch = (Generation & 1) && I >= (Generation >> 1);
                    break;
                }
            }
        }
        Epoch = __shfl_sync(0xffffffff, Epoch, 0);
        if (Epoch == 2) {
            return;
        }
        __syncwarp(); // Carry the acquire to all lanes before loading keys.
        Reply(P, Width, Epoch ? B : A, Epoch, I + 1);
    }
}

struct ReleaseRing {
    void operator()(Ring *Host) const
    {
        // Also covers exceptions while a bounded consumer is still active.
        cudaStreamSynchronize(nullptr);
        cudaFreeHost(Host);
    }
};

inline void CheckLaunch()
{
    CHECK_CUDA(cudaGetLastError());
#ifdef _WIN32
    // Prompt WDDM to submit a buffered launch before polling mapped memory.
    const auto Status = cudaStreamQuery(nullptr);
    if (Status != cudaErrorNotReady) {
        CHECK_CUDA(Status);
    }
#endif
}

enum class Path { Cpu, Launch, Persistent };

// Put the flip halfway through a four-packet burst so old work can
// remain in flight when the first new packet is submitted.
inline unsigned SwitchAt(unsigned Count)
{
    return (Count / 8) * 4 + 2;
}

struct Samples {
    std::vector<uint64_t> Ns;
    size_t Peak = 0;
    size_t Blocked = 0;

    void Submit(unsigned Outstanding, bool Backpressure)
    {
        Peak = std::max(Peak, size_t(Outstanding));
        Blocked += Backpressure;
    }
};

inline void Replay(Ring &Host, Ring *Gpu, const Trace &Input, unsigned Width,
                   unsigned Count, const Pilot &A, const Pilot &B, Path Method,
                   bool Open, bool Reload, bool Watchdog, bool CheckOnly)
{
    const bool Persistent = Method == Path::Persistent;
    const unsigned Cutover = SwitchAt(Count);
    const unsigned Radius = std::min({1024u, Cutover, Count - Cutover});
    auto InWindow = [&](unsigned I) {
        return Reload && I >= Cutover - Radius && I < Cutover + Radius;
    };
    bool Drained = false;
    Samples All, Window, Flip;
    All.Ns.reserve(Count);
    Window.Ns.reserve(2 * Radius);
    Clock::time_point Origin, Start[Depth];
    Host = {};
    for (unsigned First = 0; First < Count; ) {
        unsigned End = Count;
        if (Persistent && Watchdog) {
            End = std::min(Count, First + 512);
            // The cutover is two packets into a burst, never at a
            // 512-packet watchdog boundary.
        }
        if (Persistent) {
            Host.Running = 0;
            Consume<<<1, 32>>>(Gpu, First, Width, A.Map, B.Map, Watchdog);
            CheckLaunch();
            const auto Deadline = Clock::now() + std::chrono::seconds(5);
            while (!Acquire(Host.Running)) {
                if (Clock::now() > Deadline) {
                    throw std::runtime_error("Consumer failed to start");
                }
            }
        }

        if (First == 0) {
            Origin = Clock::now();
        }
        unsigned Sent = First, Received = First;
        bool Blocked = false;
        while (Received < End) {
            auto &Head = Host.Slots[Received % Depth];
            if (Received < Sent && Acquire(Head.Complete) == Received + 1) {
                const auto Elapsed = Clock::now() - Start[Received % Depth];
                const auto Ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Elapsed).count();
                All.Ns.push_back(Ns);
                if (InWindow(Received)) {
                    Window.Ns.push_back(Ns);
                }
                const auto *Expected = Input.Expected.data() + size_t(Received) * Width;
                if (Head.Epoch != unsigned(Reload && Received >= Cutover) ||
                    !std::equal(Expected, Expected + Width, Head.Output)) {
                    throw std::runtime_error("Invalid packet or epoch at " +
                                             std::to_string(Received));
                }
                // In-order acknowledgments are the grace period. Only now
                // may the host retire A, without blocking submission of B.
                if (++Received == Cutover) {
                    Drained = true;
                }
            }
            const auto Now = Clock::now();
            if (Received < Sent && (Acquire(Host.Timeout) ||
                Now - Start[Received % Depth] > std::chrono::seconds(5))) {
                throw std::runtime_error("Packet completion timeout");
            }

            // Burst arrivals follow the host clock independently of service.
            // Time spent waiting for a free slot precedes the doorbell.
            if (Sent == End || (!Open && Sent != Received)) {
                continue;
            }
            if (Open && Now < Origin + std::chrono::microseconds(
                                           uint64_t(Sent / 4) * 40)) {
                continue;
            }
            if (Sent - Received == Depth) {
                Blocked = true;
                continue;
            }

            const unsigned Slot = Sent % Depth;
            auto &Tail = Host.Slots[Slot];
            std::copy_n(Input.Queries.data() + size_t(Sent) * Width, Width, Tail.Input);
            std::fill_n(Tail.Output, Width, 0xababababu);
            Start[Slot] = Clock::now();
            if (Reload && Sent == Cutover) {
                Publish(Host.Generation, (uint64_t(Cutover) << 1) | 1);
            }
            if (Persistent) {
                Publish(Tail.Ready, Sent + 1);
            } else if (Method == Path::Launch) {
                Launch<<<1, 32>>>(Gpu->Slots + Slot, Width, A.Map, Sent + 1);
                CheckLaunch();
            } else {
                for (unsigned Lane = 0; Lane < Width; ++Lane) {
                    Tail.Output[Lane] = A.Host(Tail.Input[Lane]);
                }
                Tail.Epoch = 0;
                Publish(Tail.Complete, Sent + 1);
            }
            All.Submit(Sent + 1 - Received, Blocked);
            if (InWindow(Sent)) {
                Window.Submit(Sent + 1 - Received, Blocked);
                if (Sent == Cutover) {
                    Flip.Submit(Sent + 1 - Received, Blocked);
                }
            }
            Blocked = false;
            ++Sent;
        }
        if (Persistent) {
            auto &Stop = Host.Slots[End % Depth].Ready;
            Publish(Stop, Shutdown);
            CHECK_CUDA(cudaStreamSynchronize(nullptr));
            Require(!Acquire(Host.Timeout), "Consumer timed out before shutdown");
            Stop = 0;
        } else if (Method == Path::Launch) {
            CHECK_CUDA(cudaStreamSynchronize(nullptr));
        }
        First = End;
    }
    Require(Drained && All.Ns.size() == Count, "Incomplete packet drain");
    if (!CheckOnly) {
        const char *Name = Persistent ? "pilot-packed16-ring" :
            Method == Path::Launch ? "pilot-packed16-launch" : "cpu-inline-packed";
        const char *Mode = Reload ? "reload-open" : Open ? "open" : "closed";
        if (Reload) {
            ReportPackets(Name, "reload-cutover", Width, {All.Ns[Cutover]},
                          Flip.Peak, Flip.Blocked);
        }
        ReportPackets(Name, Mode, Width, std::move(All.Ns), All.Peak, All.Blocked);
        if (Reload) {
            ReportPackets(Name, "reload-window", Width, std::move(Window.Ns),
                          Window.Peak, Window.Blocked);
        }
    }
}

} // namespace packets

inline void Packets(const cudaDeviceProp &Device, const Trace &Input,
                    unsigned Width, unsigned Count, const Pilot &A, const Pilot &B,
                    const Keys &Old, const Keys &Next, bool CheckOnly)
{
    using namespace packets;
    const size_t Size = size_t(Width) * Count;
    Require(Count >= 4 && (Width == 8 || Width == 30) &&
            Input.Queries.size() >= Size && Input.Expected.size() >= Size,
            "Invalid packet trace");
    int Timeout;
    CHECK_CUDA(cudaDeviceGetAttribute(&Timeout, cudaDevAttrKernelExecTimeout, 0));
#ifdef _WIN32
    const bool Watchdog = Timeout || !Device.tccDriver;
#else
    (void)Device;
    const bool Watchdog = Timeout != 0;
#endif
    Ring *Memory = nullptr, *Gpu = nullptr;
    CHECK_CUDA(cudaHostAlloc(&Memory, sizeof(Ring),
                             cudaHostAllocPortable | cudaHostAllocMapped));
    std::unique_ptr<Ring, ReleaseRing> Host(new (Memory) Ring{});
    CHECK_CUDA(cudaHostGetDevicePointer(&Gpu, Memory, 0));

    for (bool Open : {false, true}) {
        for (auto Method : {Path::Cpu, Path::Launch, Path::Persistent}) {
            Replay(*Host, Gpu, Input, Width, Count, A, B, Method, Open, false,
                   Watchdog, CheckOnly);
        }
    }

    // Include one retired key, one replacement and one survivor in every
    // packet. The remaining probes follow the baseline trace. Generated
    // misses stay absent in both grids. A retired hit becomes a B miss.
    Trace Changed;
    Changed.Queries.assign(Input.Queries.begin(), Input.Queries.begin() + Size);
    Changed.Expected.assign(Input.Expected.begin(), Input.Expected.begin() + Size);
    for (unsigned I = 0; I < Count; ++I) {
        const auto Base = size_t(I) * Width;
        const auto Id = Book(100 * ((I / 2) % (Old.size() / 100)) + (I & 1));
        const bool New = I >= SwitchAt(Count);
        Changed.Queries[Base] = Old[Id];
        Changed.Queries[Base + 1] = Next[Id];
        Changed.Queries[Base + 2] = Old[Id + 2];
        Changed.Expected[Base] = New ? Miss : Id;
        Changed.Expected[Base + 1] = New ? Id : Miss;
        Changed.Expected[Base + 2] = Id + 2;
        if (New) {
            for (unsigned Lane = 3; Lane < Width; ++Lane) {
                auto &BookId = Changed.Expected[Base + Lane];
                if (BookId != Miss && Old[BookId] != Next[BookId]) {
                    BookId = Miss;
                }
            }
        }
    }
    Replay(*Host, Gpu, Changed, Width, Count, A, B, Path::Persistent, true, true,
           Watchdog, CheckOnly);
}

} // namespace hft
