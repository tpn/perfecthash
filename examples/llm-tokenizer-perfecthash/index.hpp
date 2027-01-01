// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bpe {

using Id = uint32_t;
using Key = uint64_t;
using Descriptor = PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR;

inline void check(int32_t result)
{
    if (result < 0) {
        throw std::runtime_error("PerfectHash status " + std::to_string(result));
    }
}

struct Context {
    PH_ONLINE_JIT_CONTEXT *value = nullptr;

    Context()
    {
        if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
            throw std::runtime_error("PerfectHash OnlineJit ABI mismatch");
        }
        check(PhOnlineJitOpen(&value));
    }
    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;
    ~Context() { PhOnlineJitClose(value); }
};

struct Index {
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table{nullptr, PhOnlineJitReleaseTable};
    Descriptor descriptor{};

    void build(Context &ctx, const std::vector<Key> &keys, bool jit)
    {
        if (keys.empty()) {
            return;
        }
        PH_ONLINE_JIT_TABLE *raw = nullptr;
        PH_ONLINE_JIT_CREATE_FLAGS flags{};
        flags.CompactPilot = 1;
        check(PhOnlineJitCreateTable64Ex(
            ctx.value, PhOnlineJitHashMultiplyShiftR, keys.data(), keys.size(),
            &flags, &raw));
        table.reset(raw);
        if (jit) {
            PH_ONLINE_JIT_BACKEND backend{};
            Id width = 0;
            check(PhOnlineJitCompileTableEx(
                ctx.value, raw, PhOnlineJitBackendRawDogJit, 0,
                PhOnlineJitMaxIsaAuto, nullptr, &backend, &width));
        }
        descriptor.SizeOfStruct = sizeof(descriptor);
        check(PhOnlineJitGetCudaTableDescriptor(raw, &descriptor));
    }

    Id operator()(Key key) const
    {
        if (!table) {
            return UINT32_MAX;
        }
        Id slot;
        check(PhOnlineJitIndex64(table.get(), key, &slot));
        return slot;
    }
};

} // namespace bpe
