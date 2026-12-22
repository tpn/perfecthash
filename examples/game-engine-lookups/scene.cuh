// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <iostream>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace game {

using Key = uint64_t;
using Row = uint32_t;
using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;
constexpr Row Miss = UINT32_MAX;
constexpr Row Steps = 64;
constexpr Row Threads = 128;
constexpr Key KeyMask = (Key(1) << 36) - 1;

inline Row Blocks(Row N) { return (N + Threads - 1) / Threads; }

inline void Check(cudaError_t Error)
{
    if (Error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(Error));
    }
}

inline int64_t Ready(Clock::time_point Start)
{
    Check(cudaDeviceSynchronize());
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - Start).count();
}

struct Event {
    cudaEvent_t Handle;
    Event() { Check(cudaEventCreate(&Handle)); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    ~Event() { cudaEventDestroy(Handle); }
};

template<class T>
struct Buffer {
    T *Data = nullptr;
    size_t Bytes;

    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    explicit Buffer(size_t Count) : Bytes(Count * sizeof(T))
    {
        Check(cudaMalloc(&Data, Bytes));
    }

    explicit Buffer(const std::vector<T> &Values) : Buffer(Values.size())
    {
        Check(cudaMemcpy(Data, Values.data(), Bytes, cudaMemcpyHostToDevice));
    }

    ~Buffer() { cudaFree(Data); }
};

template<class T>
void Read(std::ifstream &File, T *Dst, size_t Count)
{
    if (!File.read(reinterpret_cast<char *>(Dst), Count * sizeof(T))) {
        throw std::runtime_error("missing or truncated scene");
    }
}

__host__ __device__ inline Key Spread(Key X)
{
    X = (X | X << 16) & 0x1f0000ff0000ffULL;
    X = (X | X << 8)  & 0x100f00f00f00f00fULL;
    X = (X | X << 4)  & 0x10c30c30c30c30c3ULL;
    return (X | X << 2) & 0x1249249249249249ULL;
}

__host__ __device__ inline Row Payload(Row Id)
{
    // A nontrivial 28-bit brick attribute, leaving 36 bits for a packed key.
    return (Id * 2654435761u + 317u) & 0x0fffffffu;
}

struct Ray {
    int3 Start;
    int3 Delta;

    __host__ __device__ Key Sample(int Step) const
    {
        const int X = Start.x + (Delta.x * Step) / 4096;
        const int Y = Start.y + (Delta.y * Step) / 4096;
        const int Z = Start.z + (Delta.z * Step) / 4096;
        return Spread(X) | (Spread(Y) << 1) | (Spread(Z) << 2);
    }
};

struct Scene {
    Path Root;
    Row Dim;
    std::vector<Key> Keys;

    explicit Scene(const Path &Directory) : Root(Directory)
    {
        std::ifstream Header(Root / "first.bin", std::ios::binary);
        Row Count;
        Read(Header, &Dim, 1);
        Read(Header, &Count, 1);
        if ((Dim != 256 && Dim != 1024 && Dim != 4096) ||
            !Count || Count > 10000000) {
            throw std::runtime_error("invalid dimensions");
        }
        std::ifstream File(Root / "morton.bin", std::ios::binary);
        Keys.resize(Count);
        Read(File, Keys.data(), Count);
        if (Keys.back() >= Key(Dim) * Dim * Dim ||
            std::adjacent_find(Keys.begin(), Keys.end(),
                std::greater_equal<Key>{}) != Keys.end()) {
            throw std::runtime_error("invalid Morton keys");
        }
    }

    // Replay runs of adjacent Morton ranks from across the scene. Use a
    // separate input buffer so no method can reuse a verification pointer.
    std::vector<Key> Hits(Row Count) const
    {
        std::vector<Key> Input(Count * Steps);
        std::mt19937 Random(123);
        for (size_t I = 0; I < Input.size(); I += 256) {
            const size_t Start = Random() % Keys.size();
            const size_t Length = std::min(size_t(256), Input.size() - I);
            for (size_t J = 0; J < Length; ++J) {
                Input[I + J] = Keys[(Start + J) % Keys.size()];
            }
        }
        return Input;
    }

    std::vector<Ray> Rays(Row Count, bool Diffuse) const
    {
        std::vector<Ray> Result(Count);
        std::mt19937 Random(123);
        const int Half = int(Dim / 2);
        const int Front = Half - int(Dim / 6);
        // Keep even a 63-voxel secondary path inside the volume.
        const int Radius = std::min(Half - int(Steps), int(std::sqrt(45 * Dim)));
        const int Width = 2 * Radius;
        for (Row I = 0; I < Count; ++I) {
            if (!Diffuse) {
                const int X = int(I % Width) - Radius;
                const int Y = int((I / Width) % Width) - Radius;
                Result[I] = {{Half + X, Half + Y, Front - 16}, {0, 0, 4096}};
            } else {
                const int X = int(Random() % Width) - Radius;
                const int Y = int(Random() % Width) - Radius;
                const int Z = Front + (X * X + Y * Y) / int(3 * Dim);
                const double Phi = Random() * (6.283185307179586 / 4294967296.);
                const double Cos = Random() / 2147483648. - 1.;
                const double R = std::sqrt(1. - Cos * Cos);
                Result[I] = {{Half + X, Half + Y, Z},
                             {int(4096 * R * std::cos(Phi)),
                              int(4096 * R * std::sin(Phi)), int(4096 * Cos)}};
            }
        }
        return Result;
    }
};

template<class Probe>
struct Trace {
    std::string Name;
    Buffer<Probe> Queries;
    std::vector<Row> Expected;
    Row Misses = 0;

    Trace(const Scene &S, const std::vector<Probe> &Input, const char *Kind)
        : Name(std::string(Kind) + "-" + std::to_string(S.Dim)),
          Queries(Input),
          Expected(std::is_same_v<Probe, Ray> ? Input.size() * Steps
                                              : Input.size(), Miss)
    {
        const Row Count = Row(Expected.size() / Steps);
        for (Row Step = 0; Step < Steps; ++Step) {
            for (Row I = 0; I < Count; ++I) {
                Key K;
                if constexpr (std::is_same_v<Probe, Ray>) {
                    K = Input[I].Sample(Step);
                } else {
                    K = Input[Step * Count + I];
                }
                const auto It = std::lower_bound(S.Keys.begin(), S.Keys.end(), K);
                if (It != S.Keys.end() && *It == K) {
                    Expected[Step * Count + I] = Payload(Row(It - S.Keys.begin()));
                } else {
                    ++Misses;
                }
            }
        }
    }
};

} // namespace game
