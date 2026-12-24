/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    R11Cuda.cuh

Abstract:

    Private CUDA implementation of the R11 two-group pilot. Each pilot
    selects eight byte weights from a 2 KiB read-only device table.

--*/

#pragma once

#include <assert.h>
#include <cuda_runtime.h>
#ifdef _WIN32
#include <sal.h>
#else
#include <PerfectHash/no_sal2.h>
#endif
#include "R11.h"
#include "PilotMphfCuda.cuh"

#define R11_CUDA_RAW_KEYS 32768u

extern "C" PH_CUDA_BUILD_PILOT_MPHF PhCudaBuildR11PilotMphf;

//
// Pilots vary across lanes. Use a cached global load to avoid
// serializing distinct pilot addresses through constant memory.
//

static __device__ const R11_MATRIX R11Weights = R11MakeMatrix();

static __device__ __forceinline__
uint32_t
R11CudaSlot(
    _In_ uint64_t Hash,
    _In_ uint32_t Pilot,
    _In_ uint32_t Slots
    )
{
    uint64_t Weight = R11Weights.Values[Pilot];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    uint32_t Low = (uint32_t)Hash;
    uint32_t High = (uint32_t)(Hash >> 32) ^ Low;
    uint32_t Upper = __dp4a(High, (uint32_t)(Weight >> 32), 0u);
    uint32_t Dot = __dp4a(Low, (uint32_t)Weight, (Upper << 11) + Pilot);
#else
    uint32_t Dot = Pilot;
    uint32_t Shift;

    Hash ^= Hash << 32;
#pragma unroll
    for (Shift = 0; Shift < 64; Shift += 8) {
        uint32_t Byte = (uint8_t)(Hash >> Shift);
        uint32_t Factor = (uint8_t)(Weight >> Shift);

        Dot += (Byte * Factor) << (Shift < 32 ? 0 : 11);
    }
#endif
    return __umulhi(Dot * 0x9E3779B1u, Slots);
}

//
// This member-only view can only be populated by a synchronous R11 build
// into caller-owned device memory. Keep the packed buffer alive and
// unchanged until all lookups complete. A Fold descriptor cannot be
// attached to this view. Non-members have no defined lookup result.
//

class R11_CUDA_RAW_VIEW {
    const uint32_t *Remap = nullptr;
    const uint8_t *Pilots = nullptr;
    uint64_t Seed = 0;
    uint32_t Count = 0;
    uint32_t Buckets = 0;
    uint32_t Slots = 0;

public:
    int32_t
    Build(
        _Inout_ PH_PILOT_CUDA_BUILD &Image
        )
    {
        int32_t Result;
        size_t Prefix;

        *this = {};
        if (Image.KeySizeInBytes != sizeof(uint64_t) ||
            Image.NumberOfKeys != R11_CUDA_RAW_KEYS ||
            Image.DevicePointers != 1 || !Image.Packed) {
            return PhPilotCudaInvalidArgument;
        }
        Result = PhCudaBuildR11PilotMphf(&Image);
        if (Result != PhPilotCudaSuccess) {
            return Result;
        }
        Prefix = (Image.SlotsPerPart - Image.NumberOfKeys) * sizeof(uint32_t);
        if (Image.NumParts != 1 || Image.SlotsPerPart != 33099 ||
            Image.BucketsPerPart != 9610 ||
            Image.PackedSize != Prefix + Image.BucketsPerPart) {
            return PhPilotCudaInvariantFailed;
        }
        Remap = reinterpret_cast<const uint32_t *>(Image.Packed);
        Pilots = Image.Packed + Prefix;
        Seed = Image.GlobalSeed;
        Count = (uint32_t)Image.NumberOfKeys;
        Buckets = Image.BucketsPerPart;
        Slots = Image.SlotsPerPart;
        return PhPilotCudaSuccess;
    }

    __host__ __device__
    bool
    IsValid() const
    {
        return Remap != nullptr;
    }

    //
    // Require IsValid() and four members of the set passed to Build().
    // A failed build invalidates the view, including any prior result.
    //

    __device__ __forceinline__
    void
    Lookup(
        _In_ const uint64_t (&Input)[4],
        _Out_ uint32_t (&Results)[4]
        ) const
    {
        uint64_t Hashes[4];
        uint32_t Indices[4];
        uint8_t Bytes[4];
        uint32_t Index;

        assert(IsValid());

#pragma unroll
        for (Index = 0; Index < 4; Index++) {
            uint64_t Hash = Input[Index] ^ Seed;
            uint32_t High;
            uint32_t Square;
            uint32_t Skew;

            Hash = (Hash ^ (Hash >> 30)) * 0xBF58476D1CE4E5B9ULL;
            Hash = (Hash ^ (Hash >> 27)) * 0x94D049BB133111EBULL;
            Hash ^= Hash >> 31;
            High = (uint32_t)(Hash >> 32);
            Square = __umulhi(High, High);
            Skew = Square - (Square >> 2) + (High >> 2);
            Hashes[Index] = Hash;
            Indices[Index] = __umulhi(Skew, Buckets);
        }
#pragma unroll
        for (Index = 0; Index < 4; Index++) {
            Bytes[Index] = __ldg(Pilots + Indices[Index]);
        }
#pragma unroll
        for (Index = 0; Index < 4; Index++) {
            uint32_t Slot = R11CudaSlot(Hashes[Index], Bytes[Index], Slots);

            Results[Index] = Slot < Count ? Slot :
                             __ldg(Remap + (Slot - Count));
        }
    }
};
