// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "symbols.hpp"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <memory>

namespace hft {

inline void check(std::int32_t rc, const char* operation) {
    if (rc < 0) {
        throw std::runtime_error(std::string(operation) + " failed " +
                                 std::to_string(rc));
    }
}

class Solved {
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        context{nullptr, PhOnlineJitClose};
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table{nullptr, PhOnlineJitReleaseTable};
    Key mask;

public:
    Solved(const Keys& keys, bool options, bool pilot)
        : mask(options && !pilot ? option_mask : UINT64_MAX) {
        PH_ONLINE_JIT_CONTEXT* ctx = nullptr;
        if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
            throw std::runtime_error("OnlineJit ABI mismatch");
        }
        check(PhOnlineJitOpen(&ctx), "open");
        context.reset(ctx);
        check(PhOnlineJitSetMaxConcurrency(ctx, 1), "concurrency");
        check(PhOnlineJitSetDeterministicRngSeed(ctx, 123, 1), "seed");
        Keys projected;
        if (mask != UINT64_MAX) {
            projected.reserve(keys.size());
            for (Key key : keys) projected.push_back(key & mask);
        }
        const auto hash = options && !pilot ?
            PhOnlineJitHashMultiplyXorShiftMultiplyRX : PhOnlineJitHashMultiplyShiftR;
        PH_ONLINE_JIT_CREATE_FLAGS flags{};
        flags.CompactPilot = pilot;
        flags.Bipartite = !pilot;
        PH_ONLINE_JIT_TABLE* t = nullptr;
        check(PhOnlineJitCreateTable64Ex(ctx, hash,
              projected.empty() ? keys.data() : projected.data(),
              keys.size(), &flags, &t), "solve");
        table.reset(t);
    }

    void compile() {
        check(PhOnlineJitCompileTable(context.get(), table.get(),
              PhOnlineJitBackendRawDogJit, 1, PhOnlineJitMaxIsaAuto), "RawDog");
    }

    Book index(Key key) const {
        Book slot;
        check(PhOnlineJitIndex64(table.get(), key & mask, &slot), "index");
        return slot;
    }

    PH_ONLINE_JIT_TABLE* handle() const { return table.get(); }
};

class Router : public Solved {
    Keys tags;
    std::vector<Book> books;

public:
    Router(const Keys& keys, bool options, bool pilot)
        : Solved(keys, options, pilot), tags(keys.size()), books(keys.size(), miss) {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const Book slot = index(keys[i]);
            if (slot >= keys.size() || books[slot] != miss) {
                throw std::runtime_error("invalid slot or collision");
            }
            tags[slot] = keys[i];
            books[slot] = static_cast<Book>(i);
        }
    }

    Book operator()(Key key) const {
        const auto slot = index(key);
        return slot < tags.size() && tags[slot] == key ? books[slot] : miss;
    }

    const Keys& verification() const { return tags; }
};

} // namespace hft
