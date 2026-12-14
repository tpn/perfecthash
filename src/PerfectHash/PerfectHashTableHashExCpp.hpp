/*++

Copyright (c) 2023-2026 Trent Nelson <trent@trent.me>

Module Name:

    PerfectHashTableHashExCpp.hpp

Abstract:

    This module implements templated C++ hash routines suitable for both host
    and CUDA device execution across the curated symmetric hash function set.

--*/

#pragma once

#include "stdafx.h"

#define SEEDS GraphSeeds.Seeds

#define SEED1 GraphSeeds.Seed1
#define SEED2 GraphSeeds.Seed2
#define SEED3 GraphSeeds.Seed3
#define SEED4 GraphSeeds.Seed4
#define SEED5 GraphSeeds.Seed5

#define SEED3_BYTE1 GraphSeeds.Seed3Bytes.Byte1
#define SEED3_BYTE2 GraphSeeds.Seed3Bytes.Byte2
#define SEED3_BYTE3 GraphSeeds.Seed3Bytes.Byte3
#define SEED3_BYTE4 GraphSeeds.Seed3Bytes.Byte4

#define DOWNSIZE_KEY(Key) ((KeyType)(Key))

template<typename ValueType,
         typename ShiftType>
FORCEINLINE
DEVICE
ValueType
RotateRight(
    _In_ ValueType Value,
    _In_ ShiftType Shift
    )
{
    constexpr ShiftType Bits = sizeof(ValueType) * 8;

    Shift %= Bits;
    if (Shift == 0) {
        return Value;
    }

    return (Value >> Shift) | (Value << (Bits - Shift));
}

template<typename ValueType,
         typename ShiftType>
FORCEINLINE
DEVICE
ValueType
RotateLeft(
    _In_ ValueType Value,
    _In_ ShiftType Shift
    )
{
    constexpr ShiftType Bits = sizeof(ValueType) * 8;

    Shift %= Bits;
    if (Shift == 0) {
        return Value;
    }

    return (Value << Shift) | (Value >> (Bits - Shift));
}

template<typename ResultType,
         typename KeyType,
         typename VertexType>
FORCEINLINE
DEVICE
ResultType
PerfectHashTableSeededHashExCppNull(
    _In_ KeyType Key,
    _In_ VertexType Mask,
    const GRAPH_SEEDS &GraphSeeds
    )
{
    ResultType Result;
    UNREFERENCED_PARAMETER(Key);
    UNREFERENCED_PARAMETER(Mask);
    UNREFERENCED_PARAMETER(GraphSeeds);
    Result.AsPair = 0;
    return Result;
}

template<typename ResultType,
         typename KeyType,
         typename VertexType>
FORCEINLINE
DEVICE
ResultType
PerfectHashTableSeededHashExCppMultiplyShiftR(
    KeyType Key,
    VertexType Mask,
    const GRAPH_SEEDS &GraphSeeds
    )
{
    VertexType Vertex1;
    VertexType Vertex2;
    KeyType DownsizedKey;
    ResultType Result;

    DownsizedKey = DOWNSIZE_KEY(Key);

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = Vertex1 >> (SEED3_BYTE1 & 31u);

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = Vertex2 >> (SEED3_BYTE2 & 31u);

    Result.LowPart = (decltype(Result.LowPart))(Vertex1 & Mask);
    Result.HighPart = (decltype(Result.HighPart))(Vertex2 & Mask);

    return Result;
}

template<typename ResultType,
         typename KeyType,
         typename VertexType>
FORCEINLINE
DEVICE
ResultType
PerfectHashTableSeededHashExCppMultiplyShiftRX(
    KeyType Key,
    VertexType Mask,
    const GRAPH_SEEDS &GraphSeeds
    )
{
    VertexType Vertex1;
    VertexType Vertex2;
    KeyType DownsizedKey;
    ResultType Result;

    UNREFERENCED_PARAMETER(Mask);

    DownsizedKey = DOWNSIZE_KEY(Key);

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = Vertex1 >> (SEED3_BYTE1 & 31u);

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = Vertex2 >> (SEED3_BYTE1 & 31u);

    Result.LowPart = (decltype(Result.LowPart))Vertex1;
    Result.HighPart = (decltype(Result.HighPart))Vertex2;

    return Result;
}

template<typename ResultType,
         typename KeyType,
         typename VertexType>
FORCEINLINE
DEVICE
ResultType
PerfectHashTableSeededHashExCppMulshrolate2RX(
    KeyType Key,
    VertexType Mask,
    const GRAPH_SEEDS &GraphSeeds
    )
{
    VertexType Vertex1;
    VertexType Vertex2;
    KeyType DownsizedKey;
    ResultType Result;

    UNREFERENCED_PARAMETER(Mask);

    DownsizedKey = DOWNSIZE_KEY(Key);

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = RotateRight(Vertex1, (uint32_t)(SEED3_BYTE2 & 31u));
    Vertex1 = Vertex1 >> (SEED3_BYTE1 & 31u);

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = RotateRight(Vertex2, (uint32_t)(SEED3_BYTE3 & 31u));
    Vertex2 = Vertex2 >> (SEED3_BYTE1 & 31u);

    Result.LowPart = (decltype(Result.LowPart))Vertex1;
    Result.HighPart = (decltype(Result.HighPart))Vertex2;

    return Result;
}

template<typename ResultType,
         typename KeyType,
         typename VertexType>
FORCEINLINE
DEVICE
ResultType
PerfectHashTableSeededHashExCppMulshrolate4RX(
    KeyType Key,
    VertexType Mask,
    const GRAPH_SEEDS &GraphSeeds
    )
{
    VertexType Vertex1;
    VertexType Vertex2;
    KeyType DownsizedKey;
    ResultType Result;

    UNREFERENCED_PARAMETER(Mask);

    DownsizedKey = DOWNSIZE_KEY(Key);

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = RotateRight(Vertex1, (uint32_t)(SEED3_BYTE2 & 31u));
    Vertex1 = Vertex1 * SEED4;
    Vertex1 = Vertex1 >> (SEED3_BYTE1 & 31u);

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = RotateRight(Vertex2, (uint32_t)(SEED3_BYTE3 & 31u));
    Vertex2 = Vertex2 * SEED5;
    Vertex2 = Vertex2 >> (SEED3_BYTE1 & 31u);

    Result.LowPart = (decltype(Result.LowPart))Vertex1;
    Result.HighPart = (decltype(Result.HighPart))Vertex2;

    return Result;
}

template<typename ResultType,
         typename KeyType,
         typename VertexType>
FORCEINLINE
DEVICE
ResultType
PerfectHashTableSeededHashExCppXorShiftMultiplyRX(
    KeyType Key,
    VertexType Mask,
    const GRAPH_SEEDS &GraphSeeds
    )
{
    VertexType Vertex1;
    VertexType Vertex2;
    KeyType DownsizedKey;
    ResultType Result;

    UNREFERENCED_PARAMETER(Mask);

    DownsizedKey = DOWNSIZE_KEY(Key);

    Vertex1 = (DownsizedKey ^ (DownsizedKey >> (SEED3_BYTE2 & 31u))) * SEED1;
    Vertex1 = Vertex1 >> (SEED3_BYTE1 & 31u);

    Vertex2 = (DownsizedKey ^ (DownsizedKey >> (SEED3_BYTE3 & 31u))) * SEED2;
    Vertex2 = Vertex2 >> (SEED3_BYTE1 & 31u);

    Result.LowPart = (decltype(Result.LowPart))Vertex1;
    Result.HighPart = (decltype(Result.HighPart))Vertex2;

    return Result;
}

template<typename ResultType,
         typename KeyType,
         typename VertexType>
FORCEINLINE
DEVICE
ResultType
PerfectHashTableSeededHashExCppMultiplyXorShiftMultiplyRX(
    KeyType Key,
    VertexType Mask,
    const GRAPH_SEEDS &GraphSeeds
    )
{
    VertexType Vertex1;
    VertexType Vertex2;
    KeyType DownsizedKey;
    ResultType Result;

    UNREFERENCED_PARAMETER(Mask);

    DownsizedKey = DOWNSIZE_KEY(Key);

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = (Vertex1 ^ (Vertex1 >> (SEED3_BYTE2 & 31u))) * SEED4;
    Vertex1 = Vertex1 >> (SEED3_BYTE1 & 31u);

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = (Vertex2 ^ (Vertex2 >> (SEED3_BYTE3 & 31u))) * SEED5;
    Vertex2 = Vertex2 >> (SEED3_BYTE1 & 31u);

    Result.LowPart = (decltype(Result.LowPart))Vertex1;
    Result.HighPart = (decltype(Result.HighPart))Vertex2;

    return Result;
}

template<typename ResultType,
         typename VertexType,
         typename KeyType>
FORCEINLINE
DEVICE
auto
GetHashFunctionForId(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    )
{
    switch (HashFunctionId) {
        case PerfectHashHashMultiplyShiftRFunctionId:
            return PerfectHashTableSeededHashExCppMultiplyShiftR<
                ResultType,
                KeyType,
                VertexType>;

        case PerfectHashHashMultiplyShiftRXFunctionId:
            return PerfectHashTableSeededHashExCppMultiplyShiftRX<
                ResultType,
                KeyType,
                VertexType>;

        case PerfectHashHashMulshrolate2RXFunctionId:
            return PerfectHashTableSeededHashExCppMulshrolate2RX<
                ResultType,
                KeyType,
                VertexType>;

        case PerfectHashHashMulshrolate4RXFunctionId:
            return PerfectHashTableSeededHashExCppMulshrolate4RX<
                ResultType,
                KeyType,
                VertexType>;

        case PerfectHashHashXorShiftMultiplyRXFunctionId:
            return PerfectHashTableSeededHashExCppXorShiftMultiplyRX<
                ResultType,
                KeyType,
                VertexType>;

        case PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId:
            return PerfectHashTableSeededHashExCppMultiplyXorShiftMultiplyRX<
                ResultType,
                KeyType,
                VertexType>;

        default:
            return PerfectHashTableSeededHashExCppNull<
                ResultType,
                KeyType,
                VertexType>;
    }
}

template<typename GraphType>
FORCEINLINE
DEVICE
auto
GraphGetHashFunction(
    _In_ GraphType *Graph
    )
{
    using ResultType = typename GraphType::VertexPairType;
    using VertexType = typename GraphType::HashVertexType;
    using KeyType = typename GraphType::KeyType;

    return GetHashFunctionForId<ResultType,
                                VertexType,
                                KeyType>(Graph->HashFunctionId);
}

template <typename GraphType>
FORCEINLINE
DEVICE
HOST
bool
GraphIsHashFunctionSupported(
    _In_ GraphType *Graph
    )
{
    switch (Graph->HashFunctionId) {
        case PerfectHashHashMultiplyShiftRFunctionId:
        case PerfectHashHashMultiplyShiftRXFunctionId:
        case PerfectHashHashMulshrolate2RXFunctionId:
        case PerfectHashHashMulshrolate4RXFunctionId:
        case PerfectHashHashXorShiftMultiplyRXFunctionId:
        case PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId:
            return true;
        default:
            return false;
    }
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
