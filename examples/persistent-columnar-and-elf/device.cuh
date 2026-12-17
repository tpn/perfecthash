// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "files.hpp"
#include <cuda_runtime.h>

#ifdef PH_WITH_CUFILE
#include <cufile.h>
#endif

namespace persistent {

inline void Check(cudaError_t Error)
{
    if (Error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(Error));
    }
}

struct Stream {
    cudaStream_t Handle;

    Stream() { Check(cudaStreamCreateWithFlags(&Handle, cudaStreamNonBlocking)); }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
    ~Stream() { cudaStreamDestroy(Handle); }
};

template<class T>
struct Buffer {
    T *Data = nullptr;
    explicit Buffer(size_t Count)
    {
        Require(Count && Count <= SIZE_MAX / sizeof(T), "Bad allocation size");
        Check(cudaMalloc(&Data, Count * sizeof(T)));
    }

    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { cudaFree(Data); }
};

struct DeviceIndex {
    perfecthash::cuda::device_view<Key> Dictionary;
    const Row *Rows;

    DeviceIndex(const View &Host, const uint8_t *Base)
    {
        const auto &H = Host.H;
        const auto *Packed = Base + sizeof(Header);
        Dictionary.Index = {reinterpret_cast<const Row *>(Packed),
                            Packed + 4ull * H.Remaps, H.Seed, H.Count,
                            H.Parts, H.Buckets, H.Slots};
        Dictionary.OrderedKeys = reinterpret_cast<const Key *>(Base + Host.L.Keys);
        Rows = reinterpret_cast<const Row *>(Base + Host.L.Rows);
    }

    __device__ Row Find(Key Input) const
    {
        const Row Slot = Dictionary.find(Input);
        if (Slot == Miss) {
            return Miss;
        }
        const Row Id = Rows[Slot];
        return Id < Dictionary.Index.Count ? Id : Miss;
    }
};

template<class Map>
__global__ void Probe(Map Index, const Key *Probes, Row *Output, size_t Count)
{
    const size_t Start = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (size_t I = Start; I < Count; I += size_t(gridDim.x) * blockDim.x) {
        Output[I] = Index.Find(Probes[I]);
    }
}

template<class Map>
void Launch(Map Index, const Key *Probes, Row *Output, size_t Count,
            cudaStream_t Queue)
{
    const size_t Blocks = (Count + 255) / 256;
    Probe<<<unsigned(Blocks < 65535 ? Blocks : 65535), 256, 0, Queue>>>(
        Index, Probes, Output, Count);
    Check(cudaGetLastError());
}

#ifdef PH_WITH_CUFILE
// Use the same immutable file that supplied the host header. The driver
// may select compatibility mode depending on the device and filesystem.
inline void ReadFile(int Fd, uint8_t *Dest, size_t Size)
{
    // The nonblocking open lets Mapping reject FIFOs. cuFile requires
    // blocking mode on this private descriptor for a regular file.
    const int Flags = fcntl(Fd, F_GETFL);
    Require(Flags >= 0 && fcntl(Fd, F_SETFL, Flags & ~O_NONBLOCK) == 0,
            "Cannot set blocking mode for cuFile");
    CUfileDescr_t Info{};
    Info.handle.fd = Fd;
    Info.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    CUfileHandle_t Handle{};
    Require(cuFileDriverOpen().err == CU_FILE_SUCCESS, "cuFileDriverOpen");
    const auto Status = cuFileHandleRegister(&Handle, &Info);
    if (Status.err != CU_FILE_SUCCESS) {
        cuFileDriverClose();
        throw std::runtime_error("cuFileHandleRegister");
    }
    const auto Result = cuFileRead(Handle, Dest, Size, 0, 0);
    cuFileHandleDeregister(Handle);
    const auto Closed = cuFileDriverClose();
    Require(Result == ssize_t(Size) && Closed.err == CU_FILE_SUCCESS,
            "Incomplete cuFile read or close failure");
}
#endif

} // namespace persistent
